#!/usr/bin/env python3
"""Pure kernels for the preregistered unified velocity-mechanism rerun."""

from __future__ import annotations

from typing import Sequence

import torch

from extended_predictors import CoordAnchor, EPS, _from_frames, _to_frames, _validate, relative_clip


def _radial_cap(delta: torch.Tensor, base: torch.Tensor, ratio: float):
    d = delta.to(torch.float32)
    b = base.to(torch.float32)
    dn = torch.linalg.vector_norm(d)
    bn = torch.linalg.vector_norm(b)
    rel = float((dn / torch.clamp(bn, min=EPS)).detach().cpu())
    scale = min(1.0, float(ratio) / max(rel, EPS)) if ratio > 0 else 1.0
    return (d * scale).to(delta.dtype), rel, bool(scale < 1.0), float(scale)


def sccv_family(history, target_step: int):
    """Return A0--A7 and raw step-coordinate T/C sufficient tensors."""
    if not history:
        raise ValueError("empty exact-anchor history")
    steps = [int(x.step) for x in history]
    if steps != sorted(set(steps)) or steps[-1] >= int(target_step):
        raise ValueError("non-causal or unordered anchor history")
    recent = history[-1].value.to(torch.float32)
    tau = float(int(target_step) - int(history[-1].step))
    if len(history) < 2:
        T = torch.zeros_like(recent)
    else:
        older = history[-2]
        gap1 = max(float(history[-1].step - older.step), EPS)
        T = tau * (recent - older.value.to(torch.float32)) / gap1
    C = torch.zeros_like(recent)
    if len(history) >= 3:
        oldest, older = history[-3], history[-2]
        gap0 = max(float(older.step - oldest.step), EPS)
        gap1 = max(float(history[-1].step - older.step), EPS)
        slope0 = (older.value.to(torch.float32) - oldest.value.to(torch.float32)) / gap0
        slope1 = (recent - older.value.to(torch.float32)) / gap1
        second = (slope1 - slope0) / max(0.5 * (gap0 + gap1), EPS)
        C = 0.5 * tau * tau * second
    decay = 1.0 / (1.0 + tau / 12.0)
    trend = 0.30 * T
    curv = 0.35 * decay * C
    trend_b, trend_rel, trend_clip, trend_scale = _radial_cap(trend, recent, 0.12)
    after_trend = recent + trend_b.to(recent)
    curv_b, curv_rel, curv_clip, curv_scale = _radial_cap(curv, after_trend, 0.012)
    values = {
        "HOLD_LAST": recent,
        "FULL_FIRST_ORDER": recent + T,
        "SHRUNK_FIRST_ORDER": recent + 0.30 * T,
        "FULL_QUADRATIC": recent + T + C,
        "SHRUNK_TREND_CONST_CURV": recent + 0.30 * T + 0.35 * C,
        "SHRUNK_TREND_DECAY_CURV": recent + trend + curv,
        "SCCV_NO_CAP": recent + trend + curv,
        "SCCV_FROZEN": after_trend + curv_b.to(recent),
    }
    meta = {
        "tau": tau,
        "trend_effective_gain": 0.30 * trend_scale,
        "curvature_effective_gain": 0.35 * decay * curv_scale,
        "trend_nominal_gain": 0.30,
        "curvature_nominal_gain": 0.35 * decay,
        "trend_raw_relative_l2": trend_rel,
        "curvature_raw_relative_l2": curv_rel,
        "trend_cap_triggered": trend_clip,
        "curvature_cap_triggered": curv_clip,
        "trend_cap_scale": trend_scale,
        "curvature_cap_scale": curv_scale,
        "T_norm": float(torch.linalg.vector_norm(T).detach().cpu()),
        "C_norm": float(torch.linalg.vector_norm(C).detach().cpu()),
        "A5_A6_bit_exact": bool(torch.equal(values["SHRUNK_TREND_DECAY_CURV"], values["SCCV_NO_CAP"])),
    }
    return values, T, C, meta


def scope_v2_and_order_shrink(
    history: Sequence[CoordAnchor], target_step: int, target_sigma: float, gradient_clip: float = 2.0
):
    """Official SCOPE-v2 and B1 sharing raw terms, gates and two clips."""
    _validate(history, target_step)
    recent = history[-1]
    base, layout = _to_frames(recent.value)
    base32 = base.to(torch.float32)
    nframes = int(base32.shape[0])
    zero = torch.zeros_like(base32)
    tau = float(int(target_step) - int(recent.step))
    meta = {
        "coordinate": "raw_runtime_scheduler_sigma",
        "gradient_clip": float(gradient_clip),
        "tau": tau,
        "first_clip_changed_frames": 0,
        "second_clip_changed_frames": 0,
        "second_order_used_frames": 0,
        "bridge_first_clip_changed_frames": 0,
        "bridge_second_clip_changed_frames": 0,
        "bridge_second_order_used_frames": 0,
        "fallback": False,
    }
    if len(history) < 2:
        meta["fallback"] = True
        meta["fallback_reason"] = "fewer_than_two_exact_anchors"
        out = _from_frames(base32.to(recent.value.dtype), layout)
        return out, out.clone(), meta
    older = history[-2]
    v2, layout2 = _to_frames(older.value)
    if layout2 != layout:
        raise ValueError("anchor layouts differ")
    ds_prev_value = float(recent.sigma) - float(older.sigma)
    ds_value = float(target_sigma) - float(recent.sigma)
    if abs(ds_prev_value) < EPS:
        meta["fallback"] = True
        meta["fallback_reason"] = "zero_first_sigma_gap"
        out = _from_frames(base32.to(recent.value.dtype), layout)
        return out, out.clone(), meta
    ds_prev = torch.full((nframes,1,1,1), ds_prev_value, device=base32.device)
    ds = torch.full_like(ds_prev, ds_value)
    first = (base32 - v2.to(torch.float32)) / ds_prev * ds
    official, ch1 = relative_clip(base32 + first, base32, gradient_clip)
    bridge, bch1 = relative_clip(base32 + 0.30 * first, base32, gradient_clip)
    meta.update({
        "ds": ds_value,
        "ds_prev": ds_prev_value,
        "step_ratio": abs(ds_value) / max(abs(ds_prev_value), EPS),
        "first_clip_changed_frames": int(ch1.sum().item()),
        "bridge_first_clip_changed_frames": int(bch1.sum().item()),
    })
    second = zero
    use_second = torch.zeros(nframes, dtype=torch.bool, device=base32.device)
    if len(history) >= 3:
        oldest = history[-3]
        v3, layout3 = _to_frames(oldest.value)
        if layout3 != layout:
            raise ValueError("anchor layouts differ")
        ds_prev2_value = float(older.sigma) - float(oldest.sigma)
        denom_value = 0.5 * (ds_prev_value + ds_prev2_value)
        if abs(ds_prev2_value) > EPS and abs(denom_value) > EPS:
            dv1 = (base32 - v2.to(torch.float32)) / ds_prev
            dv0 = (v2.to(torch.float32) - v3.to(torch.float32)) / ds_prev2_value
            second = 0.5 * ((dv1 - dv0) / denom_value) * ds.square()
            axes = tuple(range(1, first.ndim))
            curve_ratio = second.abs().mean(dim=axes) / torch.clamp(first.abs().mean(dim=axes), min=EPS)
            step_ok = (ds.abs() / torch.clamp(ds_prev.abs(), min=EPS)).view(-1) <= 1.25
            use_second = step_ok & (curve_ratio <= 0.35)
            meta.update({
                "second_order_used_frames": int(use_second.sum().item()),
                "bridge_second_order_used_frames": int(use_second.sum().item()),
                "curvature_ratio_min": float(curve_ratio.min().item()),
                "curvature_ratio_max": float(curve_ratio.max().item()),
            })
            if bool(use_second.any()):
                official2, ch2 = relative_clip(official + second, base32, gradient_clip)
                official = torch.where(use_second.view(-1,1,1,1), official2, official)
                bridge_second = (0.35 / (1.0 + tau / 12.0)) * second
                bridge2, bch2 = relative_clip(bridge + bridge_second, base32, gradient_clip)
                bridge = torch.where(use_second.view(-1,1,1,1), bridge2, bridge)
                meta["second_clip_changed_frames"] = int((ch2 & use_second).sum().item())
                meta["bridge_second_clip_changed_frames"] = int((bch2 & use_second).sum().item())
    if not bool(torch.isfinite(official).all() and torch.isfinite(bridge).all()):
        raise FloatingPointError("non-finite SCOPE predictor")
    return (
        _from_frames(official.to(recent.value.dtype), layout),
        _from_frames(bridge.to(recent.value.dtype), layout),
        meta,
    )


def gram_stats(anchor, truth, T, C):
    e0 = anchor.to(torch.float32) - truth.to(torch.float32)
    T = T.to(torch.float32)
    C = C.to(torch.float32)
    true = truth.to(torch.float32)
    def dot(a, b):
        return float(torch.sum(a * b, dtype=torch.float64).detach().cpu())
    return {
        "e0_e0": dot(e0,e0), "T_T": dot(T,T), "C_C": dot(C,C),
        "e0_T": dot(e0,T), "e0_C": dot(e0,C), "T_C": dot(T,C),
        "v_true_v_true": dot(true,true),
    }
