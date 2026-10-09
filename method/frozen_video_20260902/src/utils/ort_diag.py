import os
import json
from pathlib import Path
from types import SimpleNamespace

import torch


ANCHORS = {0, 1, 2, 3, 4, 5, 7, 12, 19, 30}


def _make_velocity_proxy(transformer):
    proxy = SimpleNamespace()

    for name in dir(transformer):
        if not name.startswith("velocity_skip_"):
            continue

        if name in (
            "velocity_skip_state",
            "velocity_skip_trace",
        ):
            continue

        try:
            setattr(proxy, name, getattr(transformer, name))
        except Exception:
            pass

    proxy.velocity_skip_enabled = True
    proxy.velocity_skip_state = None
    proxy.velocity_skip_trace = []

    return proxy


def _project_perp(x, base):
    xf = x.float()
    bf = base.float()

    dot = (xf * bf).sum()
    b2 = (bf * bf).sum().clamp_min(1e-20)

    return xf - (dot / b2) * bf


class ORTState:
    def __init__(self, transformer):
        self.proxy = _make_velocity_proxy(transformer)

        self.last_residual = None
        self.last_anchor_pred_norm = None
        self.last_anchor_step = None

        self.rows = []

        self.dot_sum = 0.0
        self.d2_sum = 0.0

    @torch.no_grad()
    def anchor(self, step, true_velocity):
        from pipelines.hunyuan_pipeline import (
            _velocity_skip_predict,
            _velocity_skip_calibrate,
        )

        step = int(step)

        state = getattr(
            self.proxy,
            "velocity_skip_state",
            None,
        )

        history = (
            state.get("history", [])
            if state is not None
            else []
        )

        # Only construct an anchor residual once sufficient
        # SCCV history already exists.
        if step >= 5 and len(history) >= 2:
            pred = _velocity_skip_predict(
                self.proxy,
                step,
                dtype=true_velocity.dtype,
                device=true_velocity.device,
                coord=float(step),
            ).detach().float()

            true = true_velocity.detach().float()

            residual = true - pred

            residual_perp = _project_perp(
                residual,
                pred,
            )

            self.last_residual = (
                residual_perp.detach().clone()
            )

            self.last_anchor_pred_norm = float(
                torch.linalg.vector_norm(
                    pred.reshape(-1)
                ).cpu()
            )

            self.last_anchor_step = step

        # IMPORTANT:
        # true anchor only enters history after the leave-one-out
        # residual has been measured.
        _velocity_skip_calibrate(
            self.proxy,
            true_velocity.detach(),
            step,
            coord=float(step),
        )

    @torch.no_grad()
    def skip(self, step, true_velocity):
        from pipelines.hunyuan_pipeline import (
            _velocity_skip_predict,
        )

        if self.last_residual is None:
            return

        step = int(step)

        true = true_velocity.detach().float()

        pred = _velocity_skip_predict(
            self.proxy,
            step,
            dtype=true_velocity.dtype,
            device=true_velocity.device,
            coord=float(step),
        ).detach().float()

        error = true - pred

        pred_norm = float(
            torch.linalg.vector_norm(
                pred.reshape(-1)
            ).cpu()
        )

        scale = (
            pred_norm
            / max(self.last_anchor_pred_norm, 1e-20)
        )

        transported = (
            self.last_residual.to(pred.device)
            * scale
        )

        # Keep correction orthogonal to CURRENT SCCV velocity.
        transported = _project_perp(
            transported,
            pred,
        )

        ef = error.reshape(-1)
        df = transported.reshape(-1)

        e2 = torch.dot(ef, ef)
        d2 = torch.dot(df, df).clamp_min(1e-20)
        dot = torch.dot(ef, df)

        true2 = torch.dot(
            true.reshape(-1),
            true.reshape(-1),
        ).clamp_min(1e-20)

        cosine = dot / torch.sqrt(
            e2.clamp_min(1e-20) * d2
        )

        oracle_lambda = (
            dot / d2
        ).clamp(0.0, 2.0)

        oracle_e2 = (
            e2
            - 2.0 * oracle_lambda * dot
            + oracle_lambda * oracle_lambda * d2
        ).clamp_min(0.0)

        fixed1_e2 = (
            e2
            - 2.0 * dot
            + d2
        ).clamp_min(0.0)

        row = {
            "step": step,
            "anchor_step": int(
                self.last_anchor_step
            ),
            "gap": step - int(
                self.last_anchor_step
            ),

            "cosine": float(cosine.cpu()),

            "dot": float(dot.cpu()),
            "d2": float(d2.cpu()),
            "e2": float(e2.cpu()),
            "true2": float(true2.cpu()),

            "baseline_rel_l2": float(
                torch.sqrt(e2 / true2).cpu()
            ),

            "correction_rel_norm": float(
                torch.sqrt(d2 / true2).cpu()
            ),

            "oracle_lambda": float(
                oracle_lambda.cpu()
            ),

            "oracle_rel_l2": float(
                torch.sqrt(
                    oracle_e2 / true2
                ).cpu()
            ),

            "fixed_lambda1_rel_l2": float(
                torch.sqrt(
                    fixed1_e2 / true2
                ).cpu()
            ),
        }

        self.rows.append(row)

        self.dot_sum += row["dot"]
        self.d2_sum += row["d2"]

    def summary(self):
        rows = self.rows
        n = len(rows)

        if n == 0:
            return {
                "num_skip_steps": 0,
                "rows": [],
            }

        cosines = sorted(
            r["cosine"] for r in rows
        )

        if n % 2:
            median_cos = cosines[n // 2]
        else:
            median_cos = 0.5 * (
                cosines[n // 2 - 1]
                + cosines[n // 2]
            )

        lam = (
            self.dot_sum
            / max(self.d2_sum, 1e-20)
        )

        lam = max(0.0, min(2.0, lam))

        global_errors = []

        for r in rows:
            h2 = (
                r["e2"]
                - 2.0 * lam * r["dot"]
                + lam * lam * r["d2"]
            )

            h2 = max(h2, 0.0)

            global_errors.append(
                (
                    h2
                    / max(r["true2"], 1e-20)
                ) ** 0.5
            )

        by_anchor = {}

        for a in sorted(ANCHORS):
            rs = [
                r for r in rows
                if r["anchor_step"] == a
            ]

            if not rs:
                continue

            sd = sum(r["dot"] for r in rs)
            s2 = sum(r["d2"] for r in rs)

            sl = sd / max(s2, 1e-20)
            sl = max(0.0, min(2.0, sl))

            by_anchor[str(a)] = {
                "count": len(rs),

                "mean_cosine": sum(
                    r["cosine"]
                    for r in rs
                ) / len(rs),

                "positive_fraction": sum(
                    r["cosine"] > 0
                    for r in rs
                ) / len(rs),

                "optimal_lambda": sl,

                "baseline_rel_l2": sum(
                    r["baseline_rel_l2"]
                    for r in rs
                ) / len(rs),

                "oracle_rel_l2": sum(
                    r["oracle_rel_l2"]
                    for r in rs
                ) / len(rs),
            }

        return {
            "num_skip_steps": n,

            "median_cosine": median_cos,

            "mean_cosine": sum(
                r["cosine"]
                for r in rows
            ) / n,

            "positive_fraction": sum(
                r["cosine"] > 0
                for r in rows
            ) / n,

            "closed_form_lambda": lam,

            "mean_baseline_rel_l2": sum(
                r["baseline_rel_l2"]
                for r in rows
            ) / n,

            "mean_global_ort_rel_l2": (
                sum(global_errors) / n
            ),

            "mean_oracle_ort_rel_l2": sum(
                r["oracle_rel_l2"]
                for r in rows
            ) / n,

            "mean_fixed_lambda1_rel_l2": sum(
                r["fixed_lambda1_rel_l2"]
                for r in rows
            ) / n,

            "by_anchor": by_anchor,

            "rows": rows,
        }


def _enabled():
    return (
        os.environ.get(
            "VELO_ORT_DIAG",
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
    if not _enabled():
        return None

    step = int(step)

    if (
        step == 0
        or not hasattr(
            transformer,
            "_ort_diag_state",
        )
    ):
        transformer._ort_diag_state = (
            ORTState(transformer)
        )

    return None


@torch.no_grad()
def post_output(
    transformer,
    true_velocity,
    unused,
    step,
):
    if not _enabled():
        return

    step = int(step)

    state = transformer._ort_diag_state

    if step in ANCHORS:
        state.anchor(
            step,
            true_velocity,
        )
    else:
        state.skip(
            step,
            true_velocity,
        )

    if step == 49:
        summary = state.summary()

        sample_idx = int(
            getattr(
                transformer,
                "_ort_diag_sample_idx",
                0,
            )
        )

        transformer._ort_diag_sample_idx = (
            sample_idx + 1
        )

        summary["sample_index"] = sample_idx
        summary["anchors"] = sorted(ANCHORS)
        summary["pid"] = os.getpid()

        out_dir = Path(
            os.environ.get(
                "VELO_ORT_OUT_DIR",
                "/root/autodl-tmp/"
                "Spectrum/ort_diag",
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
            "[ORT]",
            f"sample={sample_idx}",
            f"cos={summary['median_cosine']:.4f}",
            f"positive={summary['positive_fraction']:.3f}",
            f"lambda={summary['closed_form_lambda']:.4f}",
            f"base={summary['mean_baseline_rel_l2']:.6f}",
            f"ort={summary['mean_global_ort_rel_l2']:.6f}",
            flush=True,
        )
