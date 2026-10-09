import os
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from utils.basis_utils import (
    ChebyshevForecaster,
    Spectrum as SpectrumForecaster,
)


# Frozen Hunyuan NFE10 VRAA schedule.
ANCHORS = {0, 1, 2, 3, 4, 5, 7, 12, 19, 30}


def _make_velocity_proxy(transformer):
    """
    Separate SCCV state used ONLY for diagnosis.
    It copies frozen Velo parameters but does not touch the real sampler state.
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


class DualSpaceState:
    def __init__(self, transformer, hidden_example):
        device = hidden_example.device

        # Match Spectrum's published/local setup:
        # degree M=4, ridge lambda=0.1, pure Chebyshev w=1.0.
        cheb = ChebyshevForecaster(
            M=4,
            K=100,
            lam=0.1,
            device=device,
            feature_shape=hidden_example.shape[1:],
        )

        self.hidden_forecaster = SpectrumForecaster(
            cheb,
            taylor_order=1,
            enable_blend=True,
            prefer="cheb",
            w=1.0,
        )

        self.vel_proxy = _make_velocity_proxy(transformer)

        self.rows = []
        self.dot_sum = 0.0
        self.d2_sum = 0.0

    @torch.no_grad()
    def update_hidden(self, step, hidden):
        # Match Spectrum's native implementation exactly:
        # cache the original shape, but fit on flattened hidden features.
        h = hidden.detach().reshape(-1)
        self.hidden_forecaster.update(
            float(step),
            h,
        )

    @torch.no_grad()
    def predict_hidden_head(self, transformer, step, hidden_shape, temb):
        h_hat = self.hidden_forecaster.predict(float(step))
        h_hat = h_hat.reshape(hidden_shape)

        # Important:
        # use the CURRENT timestep-conditioned Hunyuan output head.
        h_hat = h_hat.to(
            device=temb.device,
            dtype=temb.dtype,
        )

        out = transformer.norm_out(h_hat, temb)
        out = transformer.proj_out(out)
        return out

    @torch.no_grad()
    def update_velocity_anchor(self, step, true_velocity):
        # Lazy import prevents circular import at module load time.
        from pipelines.hunyuan_pipeline import _velocity_skip_calibrate

        _velocity_skip_calibrate(
            self.vel_proxy,
            true_velocity.detach(),
            int(step),
            coord=float(step),
        )

        state = getattr(self.vel_proxy, "velocity_skip_state", None)
        history = [] if state is None else state.get("history", [])

        if len(history) == 0:
            raise RuntimeError(
                "Diagnostic SCCV calibration did not populate history."
            )

    @torch.no_grad()
    def evaluate_skip(self, step, true_velocity, head_velocity):
        from pipelines.hunyuan_pipeline import _velocity_skip_predict

        v_true = true_velocity.detach().to(torch.float32)

        v_vel = _velocity_skip_predict(
            self.vel_proxy,
            int(step),
            dtype=true_velocity.dtype,
            device=true_velocity.device,
            coord=float(step),
        ).detach().to(torch.float32)

        v_head = head_velocity.detach().to(torch.float32)

        # Velo error.
        e = v_true - v_vel

        # Direction supplied by hidden-head branch relative to Velo.
        d = v_head - v_vel

        e_flat = e.reshape(-1)
        d_flat = d.reshape(-1)

        dot = torch.dot(e_flat, d_flat)
        e2 = torch.dot(e_flat, e_flat)
        d2 = torch.dot(d_flat, d_flat)

        denom = torch.sqrt(e2.clamp_min(1e-20) * d2.clamp_min(1e-20))
        cosine = dot / denom

        true_norm = v_true.norm().clamp_min(1e-8)

        vel_rel = (v_true - v_vel).norm() / true_norm
        head_rel = (v_true - v_head).norm() / true_norm

        lambda_step = (
            dot / d2.clamp_min(1e-20)
        ).clamp(0.0, 1.0)

        hybrid = v_vel + lambda_step * d
        hybrid_rel = (v_true - hybrid).norm() / true_norm

        row = {
            "step": int(step),
            "cosine": float(cosine.cpu()),
            "dot": float(dot.cpu()),
            "d2": float(d2.cpu()),
            "vel_rel_l2": float(vel_rel.cpu()),
            "head_rel_l2": float(head_rel.cpu()),
            "oracle_lambda_step": float(lambda_step.cpu()),
            "oracle_hybrid_rel_l2": float(hybrid_rel.cpu()),
        }

        self.rows.append(row)
        self.dot_sum += row["dot"]
        self.d2_sum += row["d2"]

    def summary(self):
        if not self.rows:
            return {
                "num_skip_steps": 0,
                "rows": [],
            }

        cos = sorted(r["cosine"] for r in self.rows)
        n = len(cos)

        if n % 2:
            median_cos = cos[n // 2]
        else:
            median_cos = 0.5 * (cos[n // 2 - 1] + cos[n // 2])

        positive = sum(x > 0.0 for x in cos) / n

        lambda_global = self.dot_sum / max(self.d2_sum, 1e-20)
        lambda_global = max(0.0, min(1.0, lambda_global))

        return {
            "num_skip_steps": n,
            "median_cosine": float(median_cos),
            "mean_cosine": float(sum(cos) / n),
            "positive_cosine_fraction": float(positive),
            "lambda_numerator": float(self.dot_sum),
            "lambda_denominator": float(self.d2_sum),
            "closed_form_lambda": float(lambda_global),
            "mean_vel_rel_l2": float(
                sum(r["vel_rel_l2"] for r in self.rows) / n
            ),
            "mean_head_rel_l2": float(
                sum(r["head_rel_l2"] for r in self.rows) / n
            ),
            "mean_oracle_hybrid_rel_l2": float(
                sum(r["oracle_hybrid_rel_l2"] for r in self.rows) / n
            ),
            "rows": self.rows,
        }


def _enabled():
    return os.environ.get("VELO_DUALSPACE_DIAG", "0") == "1"


@torch.no_grad()
def pre_head(transformer, hidden_states, temb, step):
    """
    Called AFTER all transformer blocks, BEFORE norm_out/proj_out.

    Returns projected hidden-head tokens for skipped diagnostic steps.
    Does not modify the real hidden_states.
    """
    if not _enabled():
        return None

    step = int(step)

    if step == 0 or not hasattr(transformer, "_dualspace_diag_state"):
        transformer._dualspace_diag_state = DualSpaceState(
            transformer,
            hidden_states,
        )

    state = transformer._dualspace_diag_state

    if step in ANCHORS:
        state.update_hidden(step, hidden_states)
        return None

    return state.predict_hidden_head(
        transformer,
        step,
        hidden_states.shape,
        temb,
    )


@torch.no_grad()
def post_output(transformer, true_velocity, head_velocity, step):
    """
    Called AFTER unpatchification, where true_velocity has exactly the same
    representation consumed by the sampler.
    """
    if not _enabled():
        return

    step = int(step)
    state = transformer._dualspace_diag_state

    if step in ANCHORS:
        state.update_velocity_anchor(step, true_velocity)
    else:
        if head_velocity is None:
            raise RuntimeError(
                f"Missing hidden-head prediction at skip step {step}"
            )
        state.evaluate_skip(
            step,
            true_velocity,
            head_velocity,
        )

    num_steps = int(getattr(transformer, "num_steps", 50))

    if step == num_steps - 1:
        summary = state.summary()

        sample_idx = int(
            getattr(transformer, "_dualspace_sample_idx", 0)
        )
        transformer._dualspace_sample_idx = sample_idx + 1

        summary["sample_index"] = sample_idx
        summary["anchors"] = sorted(ANCHORS)
        summary["pid"] = os.getpid()

        out_dir = Path(
            os.environ.get(
                "VELO_DUALSPACE_OUT_DIR",
                "/root/autodl-tmp/Spectrum/dualspace_diag",
            )
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        path = out_dir / f"diag_pid{os.getpid()}.jsonl"

        with path.open("a") as f:
            f.write(json.dumps(summary) + "\n")

        print(
            "[DUALSPACE]",
            f"sample={sample_idx}",
            f"median_cos={summary.get('median_cosine')}",
            f"positive={summary.get('positive_cosine_fraction')}",
            f"lambda={summary.get('closed_form_lambda')}",
            flush=True,
        )
