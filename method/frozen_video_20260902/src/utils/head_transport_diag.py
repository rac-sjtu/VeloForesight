import os
import json
from pathlib import Path
from types import SimpleNamespace

import torch


# Frozen VRAA Hunyuan NFE10 schedule.
ANCHORS = {0, 1, 2, 3, 4, 5, 7, 12, 19, 30}


def _gradient_metrics(v_pred, v_true):
    pred = v_pred
    true = v_true

    # Temporal derivative.
    dp = pred[:, :, 1:] - pred[:, :, :-1]
    dt = true[:, :, 1:] - true[:, :, :-1]

    de = dp.float() - dt.float()

    temporal_err2 = de.pow(2).sum()
    temporal_pred2 = dp.float().pow(2).sum()
    temporal_true2 = dt.float().pow(2).sum().clamp_min(1e-20)

    temporal_rel = torch.sqrt(
        temporal_err2 / temporal_true2
    )

    temporal_ratio = torch.sqrt(
        temporal_pred2 / temporal_true2
    )

    del dp, dt, de

    # Width derivative.
    px = pred[..., 1:] - pred[..., :-1]
    tx = true[..., 1:] - true[..., :-1]

    ex = (
        px.float() - tx.float()
    ).pow(2).sum()

    px2 = px.float().pow(2).sum()
    tx2 = tx.float().pow(2).sum()

    del px, tx

    # Height derivative.
    py = pred[..., 1:, :] - pred[..., :-1, :]
    ty = true[..., 1:, :] - true[..., :-1, :]

    ey = (
        py.float() - ty.float()
    ).pow(2).sum()

    py2 = py.float().pow(2).sum()
    ty2 = ty.float().pow(2).sum()

    spatial_true2 = (
        tx2 + ty2
    ).clamp_min(1e-20)

    spatial_rel = torch.sqrt(
        (ex + ey) / spatial_true2
    )

    spatial_ratio = torch.sqrt(
        (px2 + py2) / spatial_true2
    )

    return {
        "spatial_grad_rel_l2":
            float(spatial_rel.cpu()),

        "spatial_grad_norm_ratio":
            float(spatial_ratio.cpu()),

        "temporal_grad_rel_l2":
            float(temporal_rel.cpu()),

        "temporal_grad_norm_ratio":
            float(temporal_ratio.cpu()),
    }



def _make_velocity_proxy(transformer):
    """
    Independent SCCV state used only for teacher-forced diagnosis.
    It never modifies the real sampler state.
    """
    proxy = SimpleNamespace()

    for name in dir(transformer):
        if not name.startswith("velocity_skip_"):
            continue
        if name in ("velocity_skip_state", "velocity_skip_trace"):
            continue
        try:
            setattr(proxy, name, getattr(transformer, name))
        except Exception:
            pass

    proxy.velocity_skip_enabled = True
    proxy.velocity_skip_state = None
    proxy.velocity_skip_trace = []

    return proxy


class HeadTransportState:
    def __init__(self, transformer):
        self.vel_proxy = _make_velocity_proxy(transformer)

        self.anchor_step = None
        self.anchor_hidden = None
        self.anchor_velocity = None

        self.rows = []
        self.dot_sum = 0.0
        self.d2_sum = 0.0

    @torch.no_grad()
    def set_anchor_hidden(self, step, hidden_states):
        self.anchor_step = int(step)

        # Only keep the most recent real-anchor representation.
        self.anchor_hidden = (
            hidden_states
            .detach()
            .to(torch.bfloat16)
            .clone()
        )

    @torch.no_grad()
    def transport_with_current_head(self, transformer, temb):
        """
        Evaluate g_t(h_a):
        same anchor representation h_a,
        but CURRENT timestep-conditioned output head.
        """
        if self.anchor_hidden is None:
            raise RuntimeError("No anchor hidden state available.")

        h = self.anchor_hidden.to(
            device=temb.device,
        )

        out = transformer.norm_out(h, temb)
        out = transformer.proj_out(out)

        return out

    @torch.no_grad()
    def set_anchor_velocity(self, step, true_velocity):
        from pipelines.hunyuan_pipeline import _velocity_skip_calibrate

        self.anchor_velocity = (
            true_velocity.detach().to(torch.float32).clone()
        )

        _velocity_skip_calibrate(
            self.vel_proxy,
            true_velocity.detach(),
            int(step),
            coord=float(step),
        )

        state = getattr(
            self.vel_proxy,
            "velocity_skip_state",
            None,
        )

        if state is None or len(state.get("history", [])) == 0:
            raise RuntimeError(
                "SCCV diagnostic history was not populated."
            )

    @torch.no_grad()
    def evaluate_skip(
        self,
        step,
        true_velocity,
        transported_velocity,
    ):
        from pipelines.hunyuan_pipeline import _velocity_skip_predict

        if self.anchor_velocity is None:
            raise RuntimeError("No anchor velocity available.")

        v_true = true_velocity.detach().to(torch.float32)

        # Frozen Velo/SCCV forecast.
        v_vel = _velocity_skip_predict(
            self.vel_proxy,
            int(step),
            dtype=true_velocity.dtype,
            device=true_velocity.device,
            coord=float(step),
        ).detach().to(torch.float32)

        # g_t(h_a)
        v_transport = transported_velocity.detach().to(torch.float32)

        # g_a(h_a) is exactly the true output recorded at the anchor.
        v_anchor = self.anchor_velocity.to(
            device=v_true.device,
            dtype=torch.float32,
        )

        # SCCV error:
        # e = v_true - v_vel
        e = v_true - v_vel

        # Pure head-conditioned transport:
        # d_head = g_t(h_a) - g_a(h_a)
        d = v_transport - v_anchor

        ef = e.reshape(-1)
        df = d.reshape(-1)

        dot = torch.dot(ef, df)
        e2 = torch.dot(ef, ef)
        d2 = torch.dot(df, df)
        true_flat = v_true.reshape(-1)
        vel_flat = v_vel.reshape(-1)

        true2 = torch.dot(
            true_flat,
            true_flat,
        ).clamp_min(1e-20)

        pred2 = torch.dot(
            vel_flat,
            vel_flat,
        ).clamp_min(1e-20)

        true_pred_dot = torch.dot(
            true_flat,
            vel_flat,
        )

        # Geometry of the SCCV prediction itself.
        velocity_cosine = (
            true_pred_dot
            / torch.sqrt(true2 * pred2)
        )

        velocity_norm_ratio = torch.sqrt(
            pred2 / true2
        )

        # Best scalar g for g * v_pred -> v_true.
        optimal_scalar = (
            true_pred_dot / pred2
        )

        # Decompose SCCV error into component parallel to
        # predicted velocity and orthogonal component.
        parallel_dot = true_pred_dot - pred2

        parallel_e2 = (
            parallel_dot * parallel_dot
            / pred2
        )

        perpendicular_e2 = (
            e2 - parallel_e2
        ).clamp_min(0.0)

        parallel_fraction = torch.sqrt(
            parallel_e2 / e2.clamp_min(1e-20)
        )

        perpendicular_fraction = torch.sqrt(
            perpendicular_e2 / e2.clamp_min(1e-20)
        )

        # Per-step oracle scalar diagnostic.
        scaled_e2 = (
            true2
            - 2.0 * optimal_scalar * true_pred_dot
            + optimal_scalar * optimal_scalar * pred2
        ).clamp_min(0.0)

        scalar_oracle_rel_l2 = torch.sqrt(
            scaled_e2 / true2
        )

        cosine = dot / torch.sqrt(
            e2.clamp_min(1e-20)
            * d2.clamp_min(1e-20)
        )

        lam_step = (
            dot / d2.clamp_min(1e-20)
        ).clamp(0.0, 1.0)

        hybrid2 = (
            e2
            - 2.0 * lam_step * dot
            + lam_step * lam_step * d2
        ).clamp_min(0.0)

        grads = _gradient_metrics(
            v_vel,
            v_true,
        )

        row = {
            "step": int(step),
            "anchor_step": int(self.anchor_step),
            "gap": int(step) - int(self.anchor_step),

            "cosine": float(cosine.cpu()),

            "dot": float(dot.cpu()),
            "e2": float(e2.cpu()),
            "d2": float(d2.cpu()),
            "true2": float(true2.cpu()),

            "vel_rel_l2": float(
                torch.sqrt(e2 / true2).cpu()
            ),

            # SCCV velocity geometry.
            "velocity_cosine": float(
                velocity_cosine.cpu()
            ),

            "velocity_norm_ratio": float(
                velocity_norm_ratio.cpu()
            ),

            "optimal_scalar_to_true": float(
                optimal_scalar.cpu()
            ),

            "parallel_error_fraction": float(
                parallel_fraction.cpu()
            ),

            "perpendicular_error_fraction": float(
                perpendicular_fraction.cpu()
            ),

            "scalar_oracle_rel_l2": float(
                scalar_oracle_rel_l2.cpu()
            ),

            "true_pred_dot": float(
                true_pred_dot.cpu()
            ),

            "pred2": float(
                pred2.cpu()
            ),

            "head_delta_rel_l2": float(
                torch.sqrt(d2 / true2).cpu()
            ),

            "oracle_lambda_step": float(
                lam_step.cpu()
            ),

            "oracle_hybrid_rel_l2": float(
                torch.sqrt(hybrid2 / true2).cpu()
            ),
        }

        row.update(grads)

        self.rows.append(row)

        self.dot_sum += row["dot"]
        self.d2_sum += row["d2"]

    def summary(self):
        if not self.rows:
            return {"num_skip_steps": 0, "rows": []}

        rows = self.rows
        cos = sorted(r["cosine"] for r in rows)
        n = len(rows)

        if n % 2:
            median_cos = cos[n // 2]
        else:
            median_cos = 0.5 * (
                cos[n // 2 - 1] + cos[n // 2]
            )

        positive_frac = sum(
            r["cosine"] > 0.0 for r in rows
        ) / n

        lam = (
            self.dot_sum
            / max(self.d2_sum, 1e-20)
        )
        lam = max(0.0, min(1.0, lam))

        # Closed-form GLOBAL scalar for SCCV magnitude.
        global_scalar = (
            sum(r["true_pred_dot"] for r in rows)
            / max(sum(r["pred2"] for r in rows), 1e-20)
        )

        global_scalar_error = []

        for r in rows:
            scaled2 = (
                r["true2"]
                - 2.0 * global_scalar * r["true_pred_dot"]
                + global_scalar * global_scalar * r["pred2"]
            )
            scaled2 = max(scaled2, 0.0)

            global_scalar_error.append(
                (scaled2 / max(r["true2"], 1e-20)) ** 0.5
            )

        global_hybrid = []

        for r in rows:
            h2 = (
                r["e2"]
                - 2.0 * lam * r["dot"]
                + lam * lam * r["d2"]
            )
            h2 = max(h2, 0.0)

            global_hybrid.append(
                (h2 / max(r["true2"], 1e-20)) ** 0.5
            )

        # Also summarize each rollout segment following an anchor.
        by_anchor = {}

        for a in sorted(ANCHORS):
            rs = [
                r for r in rows
                if r["anchor_step"] == a
            ]

            if not rs:
                continue

            seg_dot = sum(r["dot"] for r in rs)
            seg_d2 = sum(r["d2"] for r in rs)

            seg_lam = (
                seg_dot / max(seg_d2, 1e-20)
            )
            seg_lam = max(0.0, min(1.0, seg_lam))

            by_anchor[str(a)] = {
                "count": len(rs),
                "mean_cosine": sum(
                    r["cosine"] for r in rs
                ) / len(rs),
                "positive_fraction": sum(
                    r["cosine"] > 0.0 for r in rs
                ) / len(rs),
                "closed_form_lambda": seg_lam,
                "mean_vel_rel_l2": sum(
                    r["vel_rel_l2"] for r in rs
                ) / len(rs),
            }

        return {
            "num_skip_steps": n,

            "median_cosine": float(median_cos),

            "mean_cosine": float(
                sum(r["cosine"] for r in rows) / n
            ),

            "positive_cosine_fraction": float(
                positive_frac
            ),

            "closed_form_lambda": float(lam),

            "mean_vel_rel_l2": float(
                sum(r["vel_rel_l2"] for r in rows) / n
            ),

            "mean_velocity_cosine": float(
                sum(r["velocity_cosine"] for r in rows) / n
            ),

            "mean_velocity_norm_ratio": float(
                sum(r["velocity_norm_ratio"] for r in rows) / n
            ),

            "mean_optimal_scalar_to_true": float(
                sum(r["optimal_scalar_to_true"] for r in rows) / n
            ),

            "fraction_scalar_gt_1": float(
                sum(
                    r["optimal_scalar_to_true"] > 1.0
                    for r in rows
                ) / n
            ),

            "mean_parallel_error_fraction": float(
                sum(r["parallel_error_fraction"] for r in rows) / n
            ),

            "mean_perpendicular_error_fraction": float(
                sum(r["perpendicular_error_fraction"] for r in rows) / n
            ),

            "mean_scalar_oracle_rel_l2": float(
                sum(r["scalar_oracle_rel_l2"] for r in rows) / n
            ),

            "global_optimal_scalar": float(
                global_scalar
            ),

            "mean_global_scalar_rel_l2": float(
                sum(global_scalar_error) / n
            ),

            "mean_spatial_grad_rel_l2": float(
                sum(
                    r["spatial_grad_rel_l2"]
                    for r in rows
                ) / n
            ),

            "mean_spatial_grad_norm_ratio": float(
                sum(
                    r["spatial_grad_norm_ratio"]
                    for r in rows
                ) / n
            ),

            "mean_temporal_grad_rel_l2": float(
                sum(
                    r["temporal_grad_rel_l2"]
                    for r in rows
                ) / n
            ),

            "mean_temporal_grad_norm_ratio": float(
                sum(
                    r["temporal_grad_norm_ratio"]
                    for r in rows
                ) / n
            ),

            "mean_head_delta_rel_l2": float(
                sum(
                    r["head_delta_rel_l2"]
                    for r in rows
                ) / n
            ),

            "mean_global_hybrid_rel_l2": float(
                sum(global_hybrid) / n
            ),

            "mean_oracle_hybrid_rel_l2": float(
                sum(
                    r["oracle_hybrid_rel_l2"]
                    for r in rows
                ) / n
            ),

            "by_anchor": by_anchor,
            "rows": rows,
        }


def _enabled():
    return (
        os.environ.get(
            "VELO_HEAD_TRANSPORT_DIAG",
            "0",
        ) == "1"
    )


@torch.no_grad()
def pre_head(
    transformer,
    hidden_states,
    temb,
    step,
):
    """
    Called after Transformer blocks,
    immediately before norm_out/proj_out.
    """
    if not _enabled():
        return None

    step = int(step)

    if (
        step == 0
        or not hasattr(
            transformer,
            "_head_transport_diag_state",
        )
    ):
        transformer._head_transport_diag_state = (
            HeadTransportState(transformer)
        )

    state = transformer._head_transport_diag_state

    if step in ANCHORS:
        state.set_anchor_hidden(
            step,
            hidden_states,
        )
        return None

    # Same anchor h_a, but current timestep head g_t.
    return state.transport_with_current_head(
        transformer,
        temb,
    )


@torch.no_grad()
def post_output(
    transformer,
    true_velocity,
    transported_velocity,
    step,
):
    """
    Called after unpatchification.
    """
    if not _enabled():
        return

    step = int(step)
    state = transformer._head_transport_diag_state

    if step in ANCHORS:
        state.set_anchor_velocity(
            step,
            true_velocity,
        )

    else:
        if transported_velocity is None:
            raise RuntimeError(
                f"Missing head transport at step {step}"
            )

        state.evaluate_skip(
            step,
            true_velocity,
            transported_velocity,
        )

    num_steps = int(
        getattr(transformer, "num_steps", 50)
    )

    if step == num_steps - 1:
        summary = state.summary()

        sample_idx = int(
            getattr(
                transformer,
                "_head_transport_sample_idx",
                0,
            )
        )

        transformer._head_transport_sample_idx = (
            sample_idx + 1
        )

        summary["sample_index"] = sample_idx
        summary["anchors"] = sorted(ANCHORS)
        summary["pid"] = os.getpid()

        out_dir = Path(
            os.environ.get(
                "VELO_HEAD_TRANSPORT_OUT_DIR",
                "/root/autodl-tmp/Spectrum/"
                "head_transport_diag",
            )
        )

        out_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        path = (
            out_dir
            / f"diag_pid{os.getpid()}.jsonl"
        )

        with path.open("a") as f:
            f.write(
                json.dumps(summary) + "\n"
            )

        print(
            "[HEAD-TRANSPORT]",
            f"sample={sample_idx}",
            f"median_cos={summary['median_cosine']:.4f}",
            f"positive={summary['positive_cosine_fraction']:.3f}",
            f"lambda={summary['closed_form_lambda']:.4f}",
            f"velo={summary['mean_vel_rel_l2']:.5f}",
            f"hybrid={summary['mean_global_hybrid_rel_l2']:.5f}",
            flush=True,
        )
