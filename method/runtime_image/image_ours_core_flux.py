"""Zero-modification FLUX interface for the frozen video unified core.

Components are intentionally limited to SCCV, StateCons, CGA-B and a fixed
scheduler-aligned anchor schedule.  This module is isolated from both the
official Spectrum checkout and the frozen video pipeline.

The mathematics and constants are byte-for-byte inherited from the accepted
SDXL image analogue.  Only the pipeline interface and scheduler-coordinate
mapping are adapted from UNet/EulerDiscreteScheduler to
FluxTransformer2DModel/FlowMatchEulerDiscreteScheduler.
"""

from __future__ import annotations

import types
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class FrozenCoreConfig:
    sccv_blend: float = 0.30
    sccv_history: int = 3
    sccv_forecast_clip_ratio: float = 0.12
    sccv_curvature_gain: float = 0.35
    sccv_curvature_clip_ratio: float = 0.012
    sccv_curvature_decay: float = 12.0
    sccv_residual_clip_ratio: float = 0.018
    sccv_residual_gain: float = 0.28
    sccv_residual_beta: float = 0.82
    sccv_residual_decay: float = 8.0
    sccv_min_alignment: float = -0.05
    statecons_strength: float = 0.35
    statecons_clip_ratio: float = 0.05
    cga_boost: float = 0.45
    cga_drop: float = 0.35
    cga_min_gain: float = 0.65
    cga_max_gain: float = 1.40
    cga_max_relative: float = 0.065


def _relative_clip(
    delta: torch.Tensor,
    reference: torch.Tensor,
    ratio: float,
) -> Tuple[torch.Tensor, float, bool]:
    work = delta.to(torch.float32)
    base = reference.to(torch.float32)
    denom = base.norm(p=2).clamp_min(1e-6)
    rel_t = work.norm(p=2) / denom
    rel = float(rel_t.detach().cpu())
    if ratio <= 0.0 or rel <= ratio:
        return delta, rel, False
    scale = torch.as_tensor(
        ratio, device=work.device, dtype=work.dtype
    ) / rel_t.clamp_min(1e-8)
    return (work * scale).to(delta.dtype), float(ratio), True


class UnifiedFluxCore:
    """One fixed, prompt-agnostic SCCV + StateCons + CGA-B core."""

    def __init__(
        self,
        pipeline: Any,
        actual_steps: Sequence[int],
        total_steps: int = 50,
        config: FrozenCoreConfig | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.transformer = pipeline.transformer
        self.scheduler = pipeline.scheduler
        self.original_forward = self.transformer.forward
        self.actual_steps = tuple(sorted({int(x) for x in actual_steps}))
        self.total_steps = int(total_steps)
        self.config = config or FrozenCoreConfig()
        if not self.actual_steps or self.actual_steps[0] != 0:
            raise ValueError("The fixed schedule must start at step zero.")
        if self.actual_steps[-1] >= self.total_steps:
            raise ValueError("Fixed schedule is outside the denoising trajectory.")
        if self.scheduler.__class__.__name__ != "FlowMatchEulerDiscreteScheduler":
            raise RuntimeError(
                "This FLUX interface is defined only for "
                "FlowMatchEulerDiscreteScheduler, "
                f"got {self.scheduler.__class__.__name__}."
            )
        self.reset()

    def manifest(self) -> Dict[str, Any]:
        return {
            "method": "SCCV+StateCons+CGA-B+fixed_schedule",
            "actual_forward_indices": list(self.actual_steps),
            "actual_forward_budget": len(self.actual_steps),
            "scheduler_steps": self.total_steps,
            "scheduler_class": self.scheduler.__class__.__name__,
            "parameters": asdict(self.config),
            "forbidden_components": {
                "router": False,
                "adapter": False,
                "prompt_specific_rule": False,
                "HTS": False,
                "HTR": False,
                "TMR": False,
                "RAVR": False,
                "motion_bypass": False,
            },
        }

    def install(self) -> None:
        core = self

        def patched_forward(_transformer: Any, *args: Any, **kwargs: Any) -> Any:
            return core.forward(*args, **kwargs)

        self.transformer.forward = types.MethodType(
            patched_forward, self.transformer
        )

    def uninstall(self) -> None:
        self.transformer.forward = self.original_forward

    def reset(self) -> None:
        self.step = 0
        self.history: List[Tuple[int, float, torch.Tensor]] = []
        self.x0_history: List[Tuple[float, torch.Tensor]] = []
        self.residual_ema: torch.Tensor | None = None
        self.reliability = 0.0
        self.last_actual_step: int | None = None
        self.actual_forward_indices: List[int] = []
        self.sccv_predict_count = 0
        self.statecons_apply_count = 0
        self.cga_apply_count = 0
        self.trace: List[Dict[str, Any]] = []
        self._coordinates: List[float] | None = None

    def _ensure_coordinates(self) -> List[float]:
        if self._coordinates is not None:
            return self._coordinates
        sigmas = self.scheduler.sigmas[: self.total_steps].detach().to(
            device="cpu", dtype=torch.float64
        )
        if sigmas.numel() != self.total_steps or not torch.isfinite(sigmas).all():
            raise RuntimeError("Scheduler did not expose the expected 50 finite sigmas.")
        first, last = sigmas[0], sigmas[-1]
        span = last - first
        if abs(float(span)) <= 1e-12:
            coords = torch.linspace(0.0, 1.0, self.total_steps, dtype=torch.float64)
        else:
            coords = ((sigmas - first) / span).clamp(0.0, 1.0)
            coords = torch.cummax(coords, dim=0).values
            coords[0], coords[-1] = 0.0, 1.0
        self._coordinates = [float(x) for x in coords.tolist()]
        return self._coordinates

    def _sigma(self, step: int) -> float:
        return float(
            self.scheduler.sigmas[int(step)].detach().float().cpu().item()
        )

    def _raw_latents(self, model_input: torch.Tensor, sigma: float) -> torch.Tensor:
        # FluxPipeline passes the packed flow state directly to the transformer;
        # FlowMatchEulerDiscreteScheduler does not apply Euler sigma scaling.
        del sigma
        return model_input.to(torch.float32)

    def _predict_sccv(self, step: int, coord: float) -> Tuple[torch.Tensor, Dict[str, Any]]:
        cfg = self.config
        if not self.history:
            raise RuntimeError("SCCV skip requested before a real anchor.")
        if len(self.history) == 1:
            return self.history[-1][2], {"mode": "hold", "k": 0.0}

        s0, c0, y0 = self.history[-2]
        s1, c1, y1 = self.history[-1]
        source_gap_coord = max(float(c1 - c0), 1e-8)
        target_gap_coord = max(float(coord - c1), 0.0)
        source_gap_steps = max(int(s1) - int(s0), 1)
        target_gap_steps = max(int(step) - int(s1), 0)
        k = target_gap_coord / source_gap_coord

        current_slope = (y1 - y0) / source_gap_coord
        linear_delta = cfg.sccv_blend * target_gap_coord * current_slope
        linear_delta, linear_rel, linear_clipped = _relative_clip(
            linear_delta, y1, cfg.sccv_forecast_clip_ratio
        )
        pred = y1 + linear_delta.to(y1.dtype)
        info: Dict[str, Any] = {
            "mode": "scheduler_normalized_linear",
            "k": float(k),
            "source_gap": source_gap_steps,
            "source_gap_coord": source_gap_coord,
            "target_gap_coord": target_gap_coord,
            "forecast_rel_l2": linear_rel,
            "forecast_clipped": linear_clipped,
            "curvature_rel_l2": 0.0,
            "curvature_clipped": False,
        }

        if len(self.history) >= 3:
            _sp, cp, yp = self.history[-3]
            previous_gap_coord = max(float(c0 - cp), 1e-8)
            previous_slope = (y0 - yp) / previous_gap_coord
            mean_gap = max(0.5 * (previous_gap_coord + source_gap_coord), 1e-8)
            second_derivative = (current_slope - previous_slope) / mean_gap
            curvature_delta = 0.5 * (target_gap_coord ** 2) * second_derivative
            decay = 1.0 / (
                1.0 + float(target_gap_steps) / cfg.sccv_curvature_decay
            )
            curvature_delta = curvature_delta * cfg.sccv_curvature_gain * decay
            curvature_delta, curvature_rel, curvature_clipped = _relative_clip(
                curvature_delta, pred, cfg.sccv_curvature_clip_ratio
            )
            pred = pred + curvature_delta.to(pred.dtype)
            info.update(
                {
                    "mode": "scheduler_normalized_sccv",
                    "previous_gap_coord": previous_gap_coord,
                    "curvature_rel_l2": curvature_rel,
                    "curvature_clipped": curvature_clipped,
                }
            )
        return pred, info

    def _calibrate_sccv(self, actual: torch.Tensor, step: int, coord: float) -> None:
        cfg = self.config
        base = actual.detach().to(torch.float32)
        if self.history:
            predicted, _ = self._predict_sccv(step, coord)
            residual = base - predicted.to(device=base.device, dtype=torch.float32)
            denom = base.norm(p=2).clamp_min(1e-6)
            rel = float((residual.norm(p=2) / denom).detach().cpu())
            state_clip = cfg.sccv_residual_clip_ratio / max(
                cfg.sccv_residual_gain * 0.75, 1e-6
            )
            value = residual
            if rel > state_clip:
                value = residual * (state_clip / rel)

            alignment = 1.0
            if self.residual_ema is not None:
                alignment = float(
                    F.cosine_similarity(
                        value.reshape(1, -1),
                        self.residual_ema.to(base.device).reshape(1, -1),
                        dim=1,
                    )
                    .detach()
                    .cpu()
                )
            if alignment >= cfg.sccv_min_alignment:
                if self.residual_ema is None:
                    self.residual_ema = value.detach()
                    self.reliability = 0.5
                else:
                    align_score = max(0.0, min(1.0, 0.5 * (alignment + 1.0)))
                    self.residual_ema = (
                        cfg.sccv_residual_beta * self.residual_ema.to(base.device)
                        + (1.0 - cfg.sccv_residual_beta) * value
                    ).detach()
                    self.reliability = (
                        cfg.sccv_residual_beta * self.reliability
                        + (1.0 - cfg.sccv_residual_beta) * align_score
                    )
            else:
                self.reliability *= cfg.sccv_residual_beta

        self.history.append((int(step), float(coord), base.detach()))
        if len(self.history) > cfg.sccv_history:
            del self.history[: -cfg.sccv_history]
        self.last_actual_step = int(step)

    def _apply_residual_feedback(self, pred: torch.Tensor, step: int) -> torch.Tensor:
        cfg = self.config
        if (
            self.residual_ema is None
            or self.last_actual_step is None
            or self.reliability <= 0.0
        ):
            return pred
        gap = max(int(step) - self.last_actual_step, 0)
        decay = 1.0 / (1.0 + float(gap) / cfg.sccv_residual_decay)
        gain = cfg.sccv_residual_gain * min(max(self.reliability, 0.0), 1.0) * decay
        delta = self.residual_ema.to(pred.device) * gain
        delta, _rel, _clipped = _relative_clip(
            delta, pred, cfg.sccv_residual_clip_ratio
        )
        return pred.to(torch.float32) + delta.to(torch.float32)

    def _record_x0(self, raw_latents: torch.Tensor, actual: torch.Tensor, sigma: float) -> None:
        if sigma <= 1e-7:
            return
        x0 = (
            raw_latents.to(torch.float32)
            - float(sigma) * actual.detach().to(torch.float32)
        ).detach()
        self.x0_history.append((float(sigma), x0))
        if len(self.x0_history) > 2:
            del self.x0_history[:-2]

    def _statecons_cgab(
        self,
        base: torch.Tensor,
        raw_latents: torch.Tensor,
        sigma: float,
        step: int,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        cfg = self.config
        if not self.x0_history or sigma <= 1e-7:
            return base, {"applied": False}

        s1, x1 = self.x0_history[-1]
        target = x1
        if len(self.x0_history) >= 2:
            s0, x0 = self.x0_history[-2]
            denom = float(s1 - s0)
            if abs(denom) > 1e-8:
                k = float(sigma - s1) / denom
                target = x1 + k * (x1 - x0)

        base32 = base.to(torch.float32)
        v_state = (
            raw_latents.to(torch.float32)
            - target.to(device=base.device, dtype=torch.float32)
        ) / max(float(sigma), 1e-7)
        delta = (
            cfg.statecons_strength
            * max(0.0, min(1.0, 1.0 - float(sigma)))
            * (v_state - base32)
        )
        delta, rel_before, clipped = _relative_clip(
            delta, base32, cfg.statecons_clip_ratio
        )

        base_norm = torch.linalg.vector_norm(base32.flatten(1), dim=1).clamp_min(1e-8).mean()
        delta_norm = torch.linalg.vector_norm(delta.flatten(1), dim=1).mean()
        rel = float((delta_norm / base_norm).detach().cpu())
        rel_frac = min(max(rel / max(cfg.statecons_clip_ratio, 1e-8), 0.0), 1.0)

        previous = [x for x in self.actual_steps if x < int(step)]
        following = [x for x in self.actual_steps if x > int(step)]
        anchor = previous[-1] if previous else int(step)
        gap = int(step) - anchor if previous else 0
        if following:
            phase = min(max(float(gap) / float(max(following[0] - anchor, 1)), 0.0), 1.0)
        else:
            phase = min(float(gap) / 4.0, 1.0)
        confidence = 1.0 - rel_frac
        risk = phase * rel_frac
        gain = 1.0 + cfg.cga_boost * confidence - cfg.cga_drop * risk
        gain = min(max(gain, cfg.cga_min_gain), cfg.cga_max_gain)
        delta = delta * gain

        new_norm = torch.linalg.vector_norm(delta.flatten(1), dim=1).mean()
        new_rel = new_norm / base_norm
        if float(new_rel.detach().cpu()) > cfg.cga_max_relative:
            delta = delta * (cfg.cga_max_relative / new_rel.clamp_min(1e-8))

        self.statecons_apply_count += 1
        self.cga_apply_count += 1
        return (base32 + delta).to(base.dtype), {
            "applied": True,
            "statecons_rel_before_clip": rel_before,
            "statecons_clipped": clipped,
            "statecons_rel": rel,
            "cga_phase": phase,
            "cga_gain": gain,
        }

    def _extract_sample(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> torch.Tensor:
        if args:
            return args[0]
        if "hidden_states" in kwargs:
            return kwargs["hidden_states"]
        raise RuntimeError("Unable to locate the FLUX transformer hidden_states input.")

    def _extract_prediction(self, output: Any) -> torch.Tensor:
        if isinstance(output, tuple):
            return output[0]
        if hasattr(output, "sample"):
            return output.sample
        raise RuntimeError(f"Unexpected transformer output type: {type(output)!r}")

    def _format_prediction(self, prediction: torch.Tensor, return_dict: bool) -> Any:
        if not return_dict:
            return (prediction,)
        from diffusers.models.modeling_outputs import Transformer2DModelOutput

        return Transformer2DModelOutput(sample=prediction)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        step = int(self.step)
        if step >= self.total_steps:
            raise RuntimeError(
                f"Unexpected transformer call beyond step {self.total_steps - 1}."
            )
        coords = self._ensure_coordinates()
        coord = float(coords[step])
        sigma = self._sigma(step)
        model_input = self._extract_sample(args, kwargs)
        raw_latents = self._raw_latents(model_input, sigma)
        return_dict = bool(kwargs.get("return_dict", True))

        if step in self.actual_steps:
            output = self.original_forward(*args, **kwargs)
            actual = self._extract_prediction(output)
            self._calibrate_sccv(actual, step, coord)
            self._record_x0(raw_latents, actual, sigma)
            self.actual_forward_indices.append(step)
            self.trace.append(
                {"step": step, "event": "actual", "coord": coord, "sigma": sigma}
            )
            result = output
        else:
            pred, info = self._predict_sccv(step, coord)
            pred = self._apply_residual_feedback(pred.to(model_input.device), step)
            pred, sc_info = self._statecons_cgab(pred, raw_latents, sigma, step)
            self.sccv_predict_count += 1
            self.trace.append(
                {
                    "step": step,
                    "event": "forecast",
                    "coord": coord,
                    "sigma": sigma,
                    "sccv": info,
                    "statecons_cgab": sc_info,
                }
            )
            result = self._format_prediction(pred.to(model_input.dtype), return_dict)

        self.step += 1
        return result
