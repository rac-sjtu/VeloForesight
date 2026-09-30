#!/usr/bin/env python3
"""Pure, CPU-testable kernels for the P0 FastFlow/SCOPE-v2 extension.

These functions are an isolated diagnostic adaptation.  They never call a
model or scheduler and never mutate the supplied anchor history.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Sequence

import torch


EPS = 1e-8


@dataclass(frozen=True)
class CoordAnchor:
    step: int
    sigma: float
    value: torch.Tensor

    @property
    def q(self) -> float:
        # FastFlow flow time: source/noise -> data, increasing from 0 to 1.
        return 1.0 - float(self.sigma)


def tensor_sha256(value: torch.Tensor) -> str:
    tensor = value.detach().contiguous().to(device="cpu")
    header = f"{tensor.dtype}|{tuple(tensor.shape)}|".encode()
    return hashlib.sha256(header + tensor.view(torch.uint8).numpy().tobytes()).hexdigest()


def _validate(history: Sequence[CoordAnchor], target_step: int) -> None:
    if not history:
        raise ValueError("empty exact-anchor history")
    steps = [int(item.step) for item in history]
    if steps != sorted(set(steps)):
        raise ValueError("exact-anchor history must be ordered and unique")
    if any(step >= int(target_step) for step in steps):
        raise ValueError("current/future value leaked into predictor history")


def fastflow_eq_adaptation(
    history: Sequence[CoordAnchor], target_step: int, target_q: float
) -> tuple[torch.Tensor, dict]:
    """FastFlow Eq. (4) in true flow-time q with fixed exact anchors."""
    _validate(history, target_step)
    recent = history[-1]
    meta = {
        "paper_label": "FastFlow Eq. (4), fixed-anchor adaptation",
        "coordinate": "q=1-raw_runtime_scheduler_sigma",
        "coordinate_direction": "source_to_data_increasing",
        "target_q": float(target_q),
        "anchor_ids": [int(item.step) for item in history[-2:]],
        "mab_enabled": False,
        "adaptive_skip_policy_enabled": False,
        "fallback": False,
        "fallback_reason": None,
    }
    if len(history) < 2:
        meta["fallback"] = True
        meta["fallback_reason"] = "fewer_than_two_exact_anchors"
        return recent.value.clone(), meta
    older = history[-2]
    denom = recent.q - older.q
    meta.update({"q_a": recent.q, "q_b": older.q, "denominator": float(denom)})
    if abs(denom) < EPS:
        meta["fallback"] = True
        meta["fallback_reason"] = "abs_q_a_minus_q_b_lt_1e-8"
        return recent.value.clone(), meta
    ratio = (float(target_q) - recent.q) / denom
    meta["extrapolation_ratio"] = float(ratio)
    value = recent.value + float(ratio) * (recent.value - older.value)
    return value, meta


def integer_two_anchor_linear(
    history: Sequence[CoordAnchor], target_step: int
) -> torch.Tensor:
    """Reference implementation of the frozen integer-step linear control."""
    _validate(history, target_step)
    if len(history) < 2:
        return history[-1].value.clone()
    older, recent = history[-2:]
    denom = int(recent.step) - int(older.step)
    if denom <= 0:
        raise ValueError("non-positive integer anchor interval")
    ratio = (int(target_step) - int(recent.step)) / float(denom)
    return recent.value + ratio * (recent.value - older.value)


def _to_frames(value: torch.Tensor) -> tuple[torch.Tensor, tuple]:
    """Map official video layouts to SCOPE's [frame,C,H,W] batch layout."""
    if value.ndim == 5:  # Runtime Wan/Hunyuan layout [B,C,T,H,W].
        b, c, t, h, w = value.shape
        return value.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w), (
            "BCTHW", b, c, t, h, w
        )
    if value.ndim == 4:  # Official predictor batch layout [N,C,H,W].
        return value, ("NCHW",) + tuple(value.shape)
    if value.ndim == 3:  # Official single-frame layout [C,H,W].
        return value.unsqueeze(0), ("CHW",) + tuple(value.shape)
    raise ValueError(f"unsupported scheduler-output layout {tuple(value.shape)}")


def _from_frames(value: torch.Tensor, layout: tuple) -> torch.Tensor:
    if layout[0] == "BCTHW":
        _, b, c, t, h, w = layout
        return value.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
    if layout[0] == "NCHW":
        return value
    if layout[0] == "CHW":
        return value[0]
    raise ValueError(f"unknown layout tag {layout[0]}")


def relative_clip(
    predicted: torch.Tensor, anchor: torch.Tensor, gradient_clip: float = 2.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact SCOPE elementwise relative clip and per-frame change mask."""
    anchor_norm = anchor.abs().mean(
        dim=tuple(range(1, anchor.ndim)), keepdim=True
    )
    max_change = float(gradient_clip) * anchor_norm
    active = anchor_norm > EPS
    clipped = torch.where(
        active,
        torch.clamp(predicted, min=anchor - max_change, max=anchor + max_change),
        predicted,
    )
    changed = (clipped != predicted).reshape(predicted.shape[0], -1).any(dim=1)
    return clipped, changed


def scope_v2_predictor_adaptation(
    history: Sequence[CoordAnchor],
    target_step: int,
    target_sigma: float,
    gradient_clip: float = 2.0,
) -> tuple[torch.Tensor, dict]:
    """SCOPE-v2 Taylor kernel in native scheduler sigma coordinates.

    The official predictor treats video frames as independent batch items.
    Wan/Hunyuan [B,C,T,H,W] tensors are therefore reshaped to [B*T,C,H,W],
    with clip and curvature gates reduced only over C,H,W for each frame.
    """
    _validate(history, target_step)
    meta = {
        "paper_label": "SCOPE-v2 Taylor predictor, fixed-anchor adaptation",
        "coordinate": "raw_runtime_scheduler_sigma",
        "gradient_clip": float(gradient_clip),
        "dynamic_routing_enabled": False,
        "selective_frame_computation_enabled": False,
        "max_skip_recompute_enabled": False,
        "predict_decay_applied_to_velocity": False,
        "anchor_ids": [int(item.step) for item in history[-3:]],
        "fallback": False,
        "fallback_reason": None,
    }
    recent = history[-1]
    if len(history) < 2:
        meta["fallback"] = True
        meta["fallback_reason"] = "fewer_than_two_exact_anchors"
        meta.update({
            "first_clip_changed_frames": 0,
            "second_clip_changed_frames": 0,
            "second_order_eligible_frames": 0,
            "second_order_used_frames": 0,
        })
        return recent.value.clone(), meta

    older = history[-2]
    v1, layout = _to_frames(recent.value)
    v2, layout2 = _to_frames(older.value)
    if layout != layout2:
        raise ValueError("anchor layouts differ")
    original_dtype = recent.value.dtype
    v1f, v2f = v1.to(torch.float32), v2.to(torch.float32)
    nframes = int(v1f.shape[0])
    ds_prev_value = float(recent.sigma) - float(older.sigma)
    ds_value = float(target_sigma) - float(recent.sigma)
    meta.update({
        "target_sigma": float(target_sigma),
        "sigma_1": float(recent.sigma),
        "sigma_2": float(older.sigma),
        "ds": ds_value,
        "ds_prev": ds_prev_value,
        "frame_count": nframes,
        "official_reduction_axes_after_layout": [1, 2, 3],
    })
    if abs(ds_prev_value) < EPS:
        meta["fallback"] = True
        meta["fallback_reason"] = "abs_sigma_1_minus_sigma_2_lt_1e-8"
        meta.update({
            "first_clip_changed_frames": 0,
            "second_clip_changed_frames": 0,
            "second_order_eligible_frames": 0,
            "second_order_used_frames": 0,
        })
        return recent.value.clone(), meta

    ds_prev = torch.full(
        (nframes, 1, 1, 1), ds_prev_value, device=v1f.device, dtype=torch.float32
    )
    ds = torch.full_like(ds_prev, ds_value)
    dv_ds = (v1f - v2f) / ds_prev
    first_order_delta = dv_ds * ds
    predicted, first_changed = relative_clip(
        v1f + first_order_delta, v1f, gradient_clip
    )
    meta.update({
        "first_clip_changed_frames": int(first_changed.sum().item()),
        "second_clip_changed_frames": 0,
        "second_order_eligible_frames": 0,
        "second_order_used_frames": 0,
        "step_ratio": abs(ds_value) / max(abs(ds_prev_value), EPS),
    })

    if len(history) >= 3:
        oldest = history[-3]
        v3, layout3 = _to_frames(oldest.value)
        if layout != layout3:
            raise ValueError("anchor layouts differ")
        v3f = v3.to(torch.float32)
        ds_prev2_value = float(older.sigma) - float(oldest.sigma)
        denom_value = 0.5 * (ds_prev_value + ds_prev2_value)
        meta.update({
            "sigma_3": float(oldest.sigma),
            "ds_prev2": ds_prev2_value,
            "second_order_denominator": denom_value,
        })
        if abs(ds_prev2_value) > EPS and abs(denom_value) > EPS:
            ds_prev2 = torch.full_like(ds_prev, ds_prev2_value)
            denom = torch.full_like(ds_prev, denom_value)
            dv_ds_prev = (v2f - v3f) / ds_prev2
            second_order_delta = 0.5 * ((dv_ds - dv_ds_prev) / denom) * ds.square()
            axes = tuple(range(1, first_order_delta.ndim))
            first_mag = first_order_delta.abs().mean(dim=axes)
            second_mag = second_order_delta.abs().mean(dim=axes)
            curvature_ratio = second_mag / torch.clamp(first_mag, min=EPS)
            step_ok = (ds.abs() / torch.clamp(ds_prev.abs(), min=EPS)).view(-1) <= 1.25
            curve_ok = curvature_ratio <= 0.35
            use_second = step_ok & curve_ok
            meta.update({
                "curvature_ratio_min": float(curvature_ratio.min().item()),
                "curvature_ratio_max": float(curvature_ratio.max().item()),
                "second_order_eligible_frames": nframes,
                "step_gate_pass_frames": int(step_ok.sum().item()),
                "curvature_gate_pass_frames": int(curve_ok.sum().item()),
                "second_order_used_frames": int(use_second.sum().item()),
            })
            if bool(use_second.any()):
                second_candidate, second_changed = relative_clip(
                    predicted + second_order_delta, v1f, gradient_clip
                )
                predicted = torch.where(
                    use_second.view(-1, 1, 1, 1), second_candidate, predicted
                )
                meta["second_clip_changed_frames"] = int(
                    (second_changed & use_second).sum().item()
                )

    if not bool(torch.isfinite(predicted).all()):
        raise FloatingPointError("SCOPE-v2 adaptation produced non-finite output")
    return _from_frames(predicted.to(original_dtype), layout), meta

