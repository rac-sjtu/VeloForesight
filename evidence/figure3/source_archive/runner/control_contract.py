#!/usr/bin/env python3
"""Pure protocol contract and CPU-testable predictor controls for P0.

This module intentionally contains no model invocation. Runtime integration must
consume the exact archived donor state and the frozen component tensors.  The
pure controls here are used by the runner and by the pre-GPU static audit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import torch

ANCHORS = (0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 26, 33, 41)
NATIVE_STEPS = 50
SKIPPED = tuple(step for step in range(NATIVE_STEPS) if step not in ANCHORS)


@dataclass(frozen=True)
class AnchorObservation:
    step: int
    value: torch.Tensor


def validate_causal_history(history: Sequence[AnchorObservation], target_step: int) -> None:
    if not history:
        raise ValueError("empty anchor history")
    steps = [int(item.step) for item in history]
    if steps != sorted(set(steps)):
        raise ValueError("anchor history must be strictly ordered and unique")
    if any(step >= int(target_step) for step in steps):
        raise ValueError("future or current observation leaked into predictor")
    if any(step not in ANCHORS for step in steps):
        raise ValueError("non-anchor observation in causal history")


def hold_last(history: Sequence[AnchorObservation], target_step: int) -> torch.Tensor:
    validate_causal_history(history, target_step)
    return history[-1].value.clone()


def two_anchor_linear(history: Sequence[AnchorObservation], target_step: int) -> torch.Tensor:
    """Unclipped full-vector extrapolation in the frozen integer-step coordinate."""
    validate_causal_history(history, target_step)
    if len(history) < 2:
        return hold_last(history, target_step)
    older, recent = history[-2:]
    denom = int(recent.step) - int(older.step)
    if denom <= 0:
        raise ValueError("non-positive anchor interval")
    ratio = (int(target_step) - int(recent.step)) / float(denom)
    return recent.value + ratio * (recent.value - older.value)


def three_anchor_linear_no_curvature(history: Sequence[AnchorObservation], target_step: int) -> torch.Tensor:
    """Least-squares affine fit to the latest three anchors; no quadratic term."""
    validate_causal_history(history, target_step)
    if len(history) < 3:
        return two_anchor_linear(history, target_step)
    selected = history[-3:]
    coords = torch.tensor([item.step for item in selected], dtype=torch.float64)
    design = torch.stack((torch.ones_like(coords), coords), dim=1)
    pinv = torch.linalg.pinv(design)
    weights = torch.tensor([1.0, float(target_step)], dtype=torch.float64) @ pinv
    out = torch.zeros_like(selected[0].value)
    for weight, item in zip(weights.tolist(), selected):
        out = out + float(weight) * item.value
    return out


def validate_registry(names: Iterable[str]) -> None:
    required = {
        "FEATURE_CHEB_OFFICIAL", "VELOCITY_CHEB_MATCHED", "HOLD_LAST",
        "TWO_ANCHOR_LINEAR", "THREE_ANCHOR_NO_CURVATURE",
        "CURVATURE_NO_RESIDUAL", "SCCV_NO_L2_BOUND", "SCCV_FULL", "VF_FINAL",
        "ZEUS_EQUATION_ADAPTATION", "VDE_EQUATION_ADAPTATION",
    }
    missing = required.difference(names)
    if missing:
        raise ValueError(f"missing required predictors: {sorted(missing)}")
