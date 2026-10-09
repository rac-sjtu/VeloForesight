"""Scheduler-aware anchor and time-coordinate utilities for VeloForesight.

The module is intentionally independent from the model architecture.  It turns a
scheduler trajectory into a monotonically increasing progress coordinate and
maps a normalized anchor template to an exact number of discrete denoising
steps.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import torch


_EPS = 1e-12


def _as_1d_float_tensor(values, *, limit: Optional[int] = None) -> torch.Tensor:
    if torch.is_tensor(values):
        out = values.detach().to(device="cpu", dtype=torch.float64).flatten()
    else:
        out = torch.as_tensor(list(values), dtype=torch.float64).flatten()
    if limit is not None:
        out = out[: int(limit)]
    return out


def _normalise_monotone(values: torch.Tensor) -> torch.Tensor:
    """Convert a monotone trajectory to progress in [0, 1]."""
    if values.numel() == 0:
        raise ValueError("Cannot normalise an empty scheduler trajectory.")
    if values.numel() == 1:
        return torch.zeros_like(values)

    first = values[0]
    last = values[-1]
    span = last - first
    if abs(float(span)) <= _EPS:
        return torch.linspace(0.0, 1.0, values.numel(), dtype=torch.float64)

    progress = (values - first) / span
    progress = torch.clamp(progress, 0.0, 1.0)
    # Numerical noise in a scheduler should not create a backwards coordinate.
    progress = torch.cummax(progress, dim=0).values
    progress[0] = 0.0
    progress[-1] = 1.0
    return progress


def build_scheduler_coordinates(
    scheduler,
    timesteps,
    mode: str = "sigma",
) -> Tuple[List[float], str]:
    """Return one increasing coordinate per model evaluation.

    Priority for ``mode='sigma'``:
      1. scheduler.sigmas, when available;
      2. the actual scheduler timesteps;
      3. a uniform index coordinate.

    The output always starts at 0 and ends at 1.  It describes *denoising
    progress*, not raw diffusion time, so it increases as sampling proceeds.
    """
    n = int(len(timesteps))
    if n <= 0:
        raise ValueError("The scheduler produced no timesteps.")

    requested = str(mode or "sigma").lower()
    if requested in {"sigma", "sigmas", "scheduler", "scheduler_progress"}:
        sigmas = getattr(scheduler, "sigmas", None)
        if sigmas is not None:
            raw = _as_1d_float_tensor(sigmas, limit=n)
            if raw.numel() == n and torch.isfinite(raw).all():
                return _normalise_monotone(raw).tolist(), "sigma"

    if requested not in {"index", "uniform"}:
        raw_t = _as_1d_float_tensor(timesteps, limit=n)
        if raw_t.numel() == n and torch.isfinite(raw_t).all():
            return _normalise_monotone(raw_t).tolist(), "timestep"

    return torch.linspace(0.0, 1.0, n, dtype=torch.float64).tolist(), "index"


def validate_anchor_steps(
    steps: Iterable[int],
    num_steps: int,
    *,
    expected_count: Optional[int] = None,
    require_first: bool = True,
) -> List[int]:
    result = sorted({int(x) for x in steps})
    if not result:
        raise ValueError("At least one anchor step is required.")
    if result[0] < 0 or result[-1] >= int(num_steps):
        raise ValueError(
            f"Anchor steps must lie in [0, {int(num_steps) - 1}], got {result}."
        )
    if require_first and result[0] != 0:
        raise ValueError(f"The first anchor must be step 0, got {result[0]}.")
    if expected_count is not None and len(result) != int(expected_count):
        raise ValueError(
            f"Expected exactly {int(expected_count)} unique anchors, got {len(result)}: {result}"
        )
    return result


def resolve_anchor_template(
    template: Sequence[float],
    coordinates: Sequence[float],
    *,
    require_first: bool = True,
) -> List[int]:
    """Map a normalized template to distinct, strictly increasing step indices.

    A constrained nearest-neighbour rule is used so that a K-element template
    always resolves to exactly K discrete anchors when K <= number of steps.
    """
    q = [float(x) for x in template]
    coords = [float(x) for x in coordinates]
    k = len(q)
    n = len(coords)
    if k == 0:
        raise ValueError("The normalized anchor template is empty.")
    if k > n:
        raise ValueError(f"Cannot place {k} anchors into only {n} denoising steps.")
    if any(not math_isfinite(x) or x < 0.0 or x > 1.0 for x in q):
        raise ValueError(f"Template values must be finite and inside [0, 1], got {q}.")
    if any(q[i] > q[i + 1] for i in range(k - 1)):
        raise ValueError(f"Template must be non-decreasing, got {q}.")
    if any(coords[i] > coords[i + 1] + 1e-10 for i in range(n - 1)):
        raise ValueError("Scheduler coordinates must be non-decreasing.")

    resolved: List[int] = []
    for j, target in enumerate(q):
        lo = 0 if j == 0 else resolved[-1] + 1
        hi = n - (k - j)  # inclusive upper bound, preserving future slots
        if require_first and j == 0:
            idx = 0
        else:
            idx = min(range(lo, hi + 1), key=lambda i: (abs(coords[i] - target), i))
        resolved.append(int(idx))

    return validate_anchor_steps(
        resolved,
        n,
        expected_count=k,
        require_first=require_first,
    )


def math_isfinite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))


def template_from_steps(
    steps: Iterable[int],
    coordinates: Sequence[float],
    *,
    require_first: bool = True,
) -> List[float]:
    checked = validate_anchor_steps(
        steps,
        len(coordinates),
        require_first=require_first,
    )
    return [float(coordinates[i]) for i in checked]


def prepare_velocity_schedule(transformer, scheduler, timesteps):
    """Resolve and store the runtime schedule on ``transformer``.

    Backward compatibility:
      - With ``velocity_skip_anchor_template`` set, the normalized template wins.
      - Otherwise the existing ``velocity_skip_actual_steps`` are validated.
    """
    mode = str(
        getattr(transformer, "velocity_skip_scheduler_coordinate_mode", "sigma")
        or "sigma"
    )
    coordinates, source = build_scheduler_coordinates(scheduler, timesteps, mode=mode)
    transformer.velocity_skip_scheduler_coords = list(coordinates)
    transformer.velocity_skip_scheduler_coordinate_source = source

    template = getattr(transformer, "velocity_skip_anchor_template", None)
    raw_steps = getattr(transformer, "velocity_skip_actual_steps", None)
    if template is not None:
        resolved = resolve_anchor_template(template, coordinates, require_first=True)
    elif raw_steps is not None:
        resolved = validate_anchor_steps(raw_steps, len(coordinates), require_first=True)
    else:
        resolved = list(range(len(coordinates)))

    transformer.velocity_skip_resolved_actual_steps = list(resolved)
    transformer.velocity_skip_actual_steps = set(resolved)
    return list(coordinates), list(resolved), source
