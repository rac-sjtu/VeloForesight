#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lightweight causal velocity predictor zoo for HunyuanVideo fixed-NFE ablation.

Methods
-------
hold_last
    Zero-order hold of the latest exact-anchor velocity.

linear
    Non-uniform first-order extrapolation from the latest two exact anchors.

taylor2
    TaylorSeer-inspired non-uniform quadratic Newton/Taylor extrapolation.
    This is an independent velocity adaptation. TaylorSeer itself forecasts
    intermediate diffusion features, not scheduler velocity.

d2
    D2Cache-inspired second-order residual-delta velocity extrapolation.
    This is an independent velocity adaptation. D2Cache itself corrects cached
    feature residuals and dynamically scales second-order deltas.

ab3
    AB-Cache-inspired variable-step three-history Adams-Bashforth extrapolation
    of the velocity trajectory. AB-Cache itself derives cached model-output
    relations; this is not an official repository port.

The module is training-free and only uses exact-anchor velocity history.
Predicted skipped velocities must NOT be appended as exact anchors in the first
fair-comparison experiment.

Supported history formats
-------------------------
A state dictionary may contain state["history"] with entries such as:
    {"step": 4, "velocity": tensor}
    {"step_index": 4, "noise_pred": tensor}
    (4, tensor)
    tensor

If bare tensors are used, state["actual_steps"] or
state["velocity_skip_actual_steps_taken"] should supply their step indices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence

import torch

Tensor = torch.Tensor


@dataclass(frozen=True)
class HistoryPoint:
    step: float
    value: Tensor


_VALUE_KEYS = (
    "velocity",
    "noise_pred",
    "model_pred",
    "pred",
    "value",
    "tensor",
    "v",
    "output",
    "actual_velocity",
    "true_velocity",
)
_STEP_KEYS = (
    "step",
    "step_index",
    "index",
    "i",
    "cnt",
    "timestep_index",
)


def _scalar_float(x: Any) -> Optional[float]:
    try:
        if torch.is_tensor(x):
            if x.numel() != 1:
                return None
            x = x.detach().cpu().item()
        return float(x)
    except (TypeError, ValueError):
        return None


def _extract_mapping_value(entry: Mapping[str, Any]) -> Optional[Tensor]:
    for key in _VALUE_KEYS:
        value = entry.get(key)
        if torch.is_tensor(value):
            return value
    return None


def _extract_mapping_step(entry: Mapping[str, Any]) -> Optional[float]:
    for key in _STEP_KEYS:
        if key in entry:
            step = _scalar_float(entry[key])
            if step is not None:
                return step
    return None


def coerce_history(state_or_history: Any) -> List[HistoryPoint]:
    """Convert common project history formats to sorted HistoryPoint objects."""
    actual_steps = None
    if isinstance(state_or_history, Mapping):
        history = state_or_history.get("history", [])
        actual_steps = state_or_history.get(
            "actual_steps",
            state_or_history.get(
                "velocity_skip_actual_steps_taken",
                state_or_history.get("steps", None),
            ),
        )
    else:
        history = state_or_history

    if history is None:
        history = []
    history = list(history)

    points: List[HistoryPoint] = []
    for idx, entry in enumerate(history):
        step: Optional[float] = None
        value: Optional[Tensor] = None

        if isinstance(entry, Mapping):
            step = _extract_mapping_step(entry)
            value = _extract_mapping_value(entry)
        elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
            first, second = entry[0], entry[1]
            if torch.is_tensor(second):
                step = _scalar_float(first)
                value = second
            elif torch.is_tensor(first):
                step = _scalar_float(second)
                value = first
        elif torch.is_tensor(entry):
            value = entry

        if value is None:
            continue

        if step is None and actual_steps is not None and idx < len(actual_steps):
            step = _scalar_float(actual_steps[idx])

        if step is None:
            # Keeps the module usable when the project stores only ordered
            # tensors. Real non-uniform anchor indices are strongly preferred.
            step = float(idx)

        points.append(HistoryPoint(float(step), value))

    if not points:
        raise ValueError(
            "No tensor-valued exact velocity history was found. Expected "
            "state['history'] entries such as {'step': i, 'velocity': tensor}, "
            "(i, tensor), or tensors plus state['actual_steps']."
        )

    # Keep latest value for duplicate steps.
    dedup = {}
    for p in points:
        dedup[p.step] = p.value
    return [HistoryPoint(step, dedup[step]) for step in sorted(dedup)]


def _safe(x: float, eps: float = 1e-8) -> float:
    if abs(x) >= eps:
        return x
    return eps if x >= 0 else -eps


def hold_last(points: Sequence[HistoryPoint], target_step: float) -> Tensor:
    del target_step
    return points[-1].value


def linear(points: Sequence[HistoryPoint], target_step: float) -> Tensor:
    """Non-uniform first-order extrapolation."""
    if len(points) < 2:
        return hold_last(points, target_step)
    p0, p1 = points[-2], points[-1]
    slope = (p1.value - p0.value) / _safe(p1.step - p0.step)
    return p1.value + (float(target_step) - p1.step) * slope


def taylor2(points: Sequence[HistoryPoint], target_step: float) -> Tensor:
    """
    Non-uniform quadratic Newton/Taylor extrapolation.

    With three exact anchors (x0,v0), (x1,v1), (x2,v2):
      d01  = (v1-v0)/(x1-x0)
      d12  = (v2-v1)/(x2-x1)
      d012 = (d12-d01)/(x2-x0)
      v(x) = v2 + (x-x2)d12 + (x-x2)(x-x1)d012
    """
    if len(points) < 3:
        return linear(points, target_step)

    p0, p1, p2 = points[-3], points[-2], points[-1]
    d01 = (p1.value - p0.value) / _safe(p1.step - p0.step)
    d12 = (p2.value - p1.value) / _safe(p2.step - p1.step)
    d012 = (d12 - d01) / _safe(p2.step - p0.step)
    x = float(target_step)
    return p2.value + (x - p2.step) * d12 + (x - p2.step) * (x - p1.step) * d012


def d2_velocity(
    points: Sequence[HistoryPoint],
    target_step: float,
    *,
    gain: float = 1.0,
    max_ratio: float = 2.0,
) -> Tensor:
    """
    D2Cache-inspired second-order residual-delta velocity predictor.

    On non-uniform anchors:
      slope_prev = (v1-v0)/(x1-x0)
      slope_last = (v2-v1)/(x2-x1)
      delta2     = slope_last - slope_prev
      q          = clip((x*-x2)/(x2-x1), 0, max_ratio)
      v*         = v2 + (x*-x2) [slope_last + gain*q*delta2]

    This keeps D2Cache's core second-order correction idea, but changes the
    predicted object from cached hidden residuals to scheduler velocity.
    """
    if len(points) < 3:
        return linear(points, target_step)

    p0, p1, p2 = points[-3], points[-2], points[-1]
    h0 = _safe(p1.step - p0.step)
    h1 = _safe(p2.step - p1.step)
    slope_prev = (p1.value - p0.value) / h0
    slope_last = (p2.value - p1.value) / h1
    delta2 = slope_last - slope_prev

    dx = float(target_step) - p2.step
    q = max(0.0, min(float(max_ratio), dx / h1))
    return p2.value + dx * (slope_last + float(gain) * q * delta2)


def _poly_mul(a: Sequence[float], b: Sequence[float]) -> List[float]:
    out = [0.0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] += ai * bj
    return out


def _lagrange_integral_weights(
    nodes: Sequence[float],
    lower: float,
    upper: float,
) -> List[float]:
    """Integrate scalar Lagrange bases exactly over [lower, upper]."""
    if len(set(float(x) for x in nodes)) != len(nodes):
        raise ValueError(f"Duplicate AB nodes: {nodes}")

    weights: List[float] = []
    for j, xj in enumerate(nodes):
        coeff = [1.0]  # ascending powers
        denom = 1.0
        for m, xm in enumerate(nodes):
            if m == j:
                continue
            coeff = _poly_mul(coeff, [-float(xm), 1.0])
            denom *= float(xj) - float(xm)
        coeff = [c / _safe(denom) for c in coeff]

        integral = 0.0
        for power, c in enumerate(coeff):
            k = power + 1
            integral += c * (upper**k - lower**k) / k
        weights.append(integral)
    return weights


def ab3_velocity(points: Sequence[HistoryPoint], target_step: float) -> Tensor:
    """
    AB-Cache-inspired variable-step AB3 velocity extrapolation.

    We regard dv/ds as a smooth signal. Four exact velocities provide three
    interval slopes. A quadratic Lagrange interpolant of those slopes is
    integrated from the latest exact anchor to the target step.

    Variable-step weights are used because the selected HunyuanVideo anchors
    are highly non-uniform. This is a scheduler-aligned adaptation, not the
    official AB-Cache feature recurrence.
    """
    if len(points) < 4:
        return taylor2(points, target_step)

    p0, p1, p2, p3 = points[-4], points[-3], points[-2], points[-1]
    a1 = (p1.value - p0.value) / _safe(p1.step - p0.step)
    a2 = (p2.value - p1.value) / _safe(p2.step - p1.step)
    a3 = (p3.value - p2.value) / _safe(p3.step - p2.step)

    nodes = [p1.step, p2.step, p3.step]
    weights = _lagrange_integral_weights(nodes, p3.step, float(target_step))
    return p3.value + weights[0] * a1 + weights[1] * a2 + weights[2] * a3


def _rms(x: Tensor) -> Tensor:
    return torch.sqrt(torch.mean(x.float().square()) + 1e-12)


def clip_delta(predicted: Tensor, last_exact: Tensor, ratio: float) -> Tensor:
    """Optional global RMS clipping of forecast delta; ratio<=0 disables it."""
    ratio = float(ratio)
    if ratio <= 0:
        return predicted
    delta = predicted - last_exact
    allowed = ratio * (_rms(last_exact) + 1e-12)
    scale = torch.clamp(allowed / (_rms(delta) + 1e-12), max=1.0)
    return last_exact + delta * scale.to(delta.device, delta.dtype)


def predict_velocity(
    method: str,
    points: Sequence[HistoryPoint],
    target_step: float,
    *,
    d2_gain: float = 1.0,
    d2_max_ratio: float = 2.0,
    clip_ratio: float = 0.0,
) -> Tensor:
    name = str(method).strip().lower().replace("-", "_")
    aliases = {
        "hold": "hold_last",
        "last": "hold_last",
        "zero_order": "hold_last",
        "taylor_2": "taylor2",
        "quadratic": "taylor2",
        "d2cache": "d2",
        "d2_velocity": "d2",
        "adams_bashforth": "ab3",
        "adams_bashforth_3": "ab3",
    }
    name = aliases.get(name, name)

    if name == "hold_last":
        out = hold_last(points, target_step)
    elif name == "linear":
        out = linear(points, target_step)
    elif name == "taylor2":
        out = taylor2(points, target_step)
    elif name == "d2":
        out = d2_velocity(
            points,
            target_step,
            gain=d2_gain,
            max_ratio=d2_max_ratio,
        )
    elif name == "ab3":
        out = ab3_velocity(points, target_step)
    else:
        raise ValueError(
            f"Unknown external predictor {method!r}; supported methods are "
            "hold_last, linear, taylor2, d2, ab3."
        )

    last = points[-1].value
    out = out.to(device=last.device, dtype=last.dtype)
    return clip_delta(out, last, clip_ratio)


def predict_from_state(
    method: str,
    state_or_history: Any,
    target_step: float,
    *,
    d2_gain: float = 1.0,
    d2_max_ratio: float = 2.0,
    clip_ratio: float = 0.0,
) -> Tensor:
    return predict_velocity(
        method,
        coerce_history(state_or_history),
        target_step,
        d2_gain=d2_gain,
        d2_max_ratio=d2_max_ratio,
        clip_ratio=clip_ratio,
    )
