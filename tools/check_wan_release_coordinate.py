#!/usr/bin/env python3
"""CPU-only numerical gate for the post-submission Wan coordinate wiring.

This does not stand in for a model-generation smoke test. It exercises the
release scheduler coordinate and the actual Wan predictor on a nonuniform
sigma path where a step-index predictor gives a different answer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "method" / "runtime_video" / "src"))

from pipelines.velocity_schedule import prepare_velocity_schedule  # noqa: E402
from pipelines.wan_pipeline import _velocity_skip_predict_raw  # noqa: E402


def main() -> None:
    # Sigma values are deliberately nonlinear in sampling-step index.
    sigma = torch.tensor([1.0, 0.85, 0.55, 0.10, 0.0], dtype=torch.float64)
    scheduler = SimpleNamespace(sigmas=sigma)
    transformer = SimpleNamespace(
        velocity_skip_scheduler_coordinate_mode="sigma",
        velocity_skip_anchor_template=None,
        velocity_skip_actual_steps={0, 1, 2, 4},
    )
    coords, anchors, source = prepare_velocity_schedule(
        transformer, scheduler, list(range(5))
    )
    assert source == "sigma" and anchors == [0, 1, 2, 4]
    expected_coords = [0.0, 0.15, 0.45, 0.90, 1.0]
    assert all(abs(a - b) < 1e-12 for a, b in zip(coords, expected_coords))

    # A quadratic guided velocity has a known divided difference on this grid.
    def velocity(zeta: float) -> torch.Tensor:
        return torch.tensor([2.0 + 3.0 * zeta + 4.0 * zeta * zeta], dtype=torch.float64)

    history = [(i, coords[i], velocity(coords[i])) for i in range(3)]
    kwargs = dict(
        blend=0.30,
        predictor="sccv",
        forecast_clip_ratio=0.0,
        curvature_gain=0.35,
        curvature_clip_ratio=0.0,
        curvature_decay=12.0,
        forecast_low_freq_ratio=1.0,
    )
    predicted, info = _velocity_skip_predict_raw(
        history, 3, coord=coords[3], **kwargs
    )
    assert info["mode"] == "scheduler_normalized_sccv"

    g0 = coords[1] - coords[0]
    g1 = coords[2] - coords[1]
    d = coords[3] - coords[2]
    m0 = (velocity(coords[1]) - velocity(coords[0])) / g0
    m1 = (velocity(coords[2]) - velocity(coords[1])) / g1
    mean_interval = 0.5 * (g0 + g1)
    trend = 0.30 * d * m1
    curvature = (0.35 / (1.0 + 1.0 / 12.0)) * (
        0.5 * d * d * (m1 - m0) / mean_interval
    )
    expected = velocity(coords[2]) + trend + curvature
    assert predicted is not None and torch.allclose(predicted, expected, rtol=0, atol=1e-12)
    assert abs(info["previous_gap_coord"] - g0) < 1e-12
    assert abs(info["source_gap_coord"] - g1) < 1e-12
    assert abs(info["target_gap_coord"] - d) < 1e-12

    step_history = [(i, float(i), velocity(coords[i])) for i in range(3)]
    step_prediction, _ = _velocity_skip_predict_raw(
        step_history, 3, coord=3.0, **kwargs
    )
    difference = float(torch.abs(predicted - step_prediction).item())
    assert difference > 0.1, "nonuniform sigma must affect the predictor"
    print(json.dumps({
        "status": "PASS",
        "coordinate_source": source,
        "coordinates": coords,
        "expected_anchors": anchors,
        "predicted": float(predicted.item()),
        "paper_formula": float(expected.item()),
        "step_coordinate_difference": difference,
        "scope": "CPU synthetic tensor; no checkpoint or video generation",
    }, indent=2))


if __name__ == "__main__":
    main()
