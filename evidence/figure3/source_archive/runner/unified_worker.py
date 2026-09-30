#!/usr/bin/env python3
"""Isolated same-state worker for the unified velocity-mechanism rerun.

The frozen runtime is imported, not edited.  Every candidate is evaluated from
one donor pre-step state by an independent cloned scheduler.  Candidate output
never enters the donor history or rollout.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import control_worker as cw  # noqa: E402
from extended_predictors import CoordAnchor, fastflow_eq_adaptation  # noqa: E402
from unified_predictors import gram_stats, sccv_family, scope_v2_and_order_shrink  # noqa: E402


PREDICTORS = frozenset({
    "FASTFLOW_EQ_ADAPTATION",
    "SCOPE_V2_PREDICTOR_ADAPTATION",
    "VDE_EQUATION_ADAPTATION",
    "SCCV_FROZEN",
    "HOLD_LAST",
    "FULL_FIRST_ORDER",
    "SHRUNK_FIRST_ORDER",
    "FULL_QUADRATIC",
    "SHRUNK_TREND_CONST_CURV",
    "SHRUNK_TREND_DECAY_CURV",
    "SCCV_NO_CAP",
    "SCOPE_ORDER_SHRINK",
    "VDE_DELTA_SHRINK",
})

ANCHOR_SIGMAS: dict[int, float] = {}
STEP_META: dict[int, dict] = {}
ORIGINAL_APPEND = cw._append_anchor
ORIGINAL_COUNTERFACTUALS = cw._counterfactuals
ORIGINAL_COMMON_RECORD = cw._common_record


def _sigma(step: int) -> float:
    scheduler = cw.CURRENT_PIPELINE.scheduler
    return float(cw.ss._sigma_value(scheduler, scheduler.timesteps[int(step)], int(step)))


def _append(history, step: int, value: torch.Tensor) -> None:
    ORIGINAL_APPEND(history, step, value)
    if history is cw.JOINT_HISTORY:
        ANCHOR_SIGMAS[int(step)] = _sigma(int(step))


def _coord_history():
    return [CoordAnchor(int(x.step), ANCHOR_SIGMAS[int(x.step)], x.value) for x in cw.JOINT_HISTORY]


def _history_identity():
    return [
        (int(x.step), float(ANCHOR_SIGMAS[int(x.step)]), cw.ss._tensor_sha256(x.value))
        for x in cw.JOINT_HISTORY
    ]


def _cosine(a: torch.Tensor, b: torch.Tensor):
    af, bf = a.to(torch.float32).reshape(-1), b.to(torch.float32).reshape(-1)
    den = torch.linalg.vector_norm(af) * torch.linalg.vector_norm(bf)
    if float(den.detach().cpu()) <= 1e-8:
        return None
    return float(torch.dot(af, bf).div(den).detach().cpu())


def _candidates(pipeline, backbone: str, step: int, sample, model_output, truth_v):
    history = _coord_history()
    if not history:
        raise RuntimeError("unified predictor has no exact true anchor")
    sigma = _sigma(int(step))
    latent_before = cw.ss._tensor_sha256(sample)
    truth_before = cw.ss._tensor_sha256(truth_v)
    history_before = _history_identity()
    scheduler_before = cw.ss._canonical_state(pipeline.scheduler)
    cache_before = cw.ss._mutable_transformer_fingerprint(pipeline.transformer)

    with torch.no_grad():
        family, T, C, sccv_meta = sccv_family(cw.JOINT_HISTORY, int(step))
        fast, fast_meta = fastflow_eq_adaptation(history, int(step), 1.0 - sigma)
        scope, scope_shrink, scope_meta = scope_v2_and_order_shrink(history, int(step), sigma)
        vde, vde_meta = cw._vde_prediction(pipeline, backbone, sample, int(step))
        vde_shrink = history[-1].value.to(vde) + 0.30 * (vde - history[-1].value.to(vde))

    candidates = {name: value.to(model_output) for name, value in family.items()}
    candidates.update({
        "FASTFLOW_EQ_ADAPTATION": fast.to(model_output),
        "SCOPE_V2_PREDICTOR_ADAPTATION": scope.to(model_output),
        "SCOPE_ORDER_SHRINK": scope_shrink.to(model_output),
        "VDE_EQUATION_ADAPTATION": vde.to(model_output),
        "VDE_DELTA_SHRINK": vde_shrink.to(model_output),
    })
    if set(candidates) != set(PREDICTORS):
        raise RuntimeError(f"predictor registry mismatch: {sorted(candidates)}")

    scheduler_errors = cw.ss._equal_value(
        scheduler_before, cw.ss._canonical_state(pipeline.scheduler), "unified_predictors"
    )
    isolation = {
        "donor_latent_bit_exact": latent_before == cw.ss._tensor_sha256(sample),
        "true_velocity_bit_exact": truth_before == cw.ss._tensor_sha256(truth_v),
        "exact_anchor_history_bit_exact": history_before == _history_identity(),
        "scheduler_state_bit_exact": not scheduler_errors,
        "donor_cache_bit_exact": cache_before == cw.ss._mutable_transformer_fingerprint(pipeline.transformer),
    }
    if not all(isolation.values()):
        raise RuntimeError(f"unified predictor isolation failure step={step}: {isolation}")

    recent = history[-1].value.to(torch.float32)
    true_change = truth_v.to(torch.float32) - recent
    activation = {}
    for name, pred in candidates.items():
        activation[name] = {
            "prediction_delta_true_change_cosine": _cosine(pred.to(torch.float32) - recent, true_change),
        }
    activation["SCCV_FROZEN"].update({
        "trend_cap_triggered": sccv_meta["trend_cap_triggered"],
        "curvature_cap_triggered": sccv_meta["curvature_cap_triggered"],
    })
    activation["SCOPE_V2_PREDICTOR_ADAPTATION"].update({
        "first_clip_changed_frames": scope_meta["first_clip_changed_frames"],
        "second_clip_changed_frames": scope_meta["second_clip_changed_frames"],
        "second_order_used_frames": scope_meta["second_order_used_frames"],
    })
    activation["SCOPE_ORDER_SHRINK"].update({
        "first_clip_changed_frames": scope_meta["bridge_first_clip_changed_frames"],
        "second_clip_changed_frames": scope_meta["bridge_second_clip_changed_frames"],
        "second_order_used_frames": scope_meta["bridge_second_order_used_frames"],
    })
    STEP_META[int(step)] = {
        "tau": sccv_meta["tau"],
        "anchor_steps": [int(x.step) for x in history],
        "anchor_sigmas": [float(x.sigma) for x in history],
        "runtime_sigma": sigma,
        "sccv": sccv_meta,
        "scope": scope_meta,
        "fastflow": fast_meta,
        "vde": vde_meta,
        "gram": gram_stats(recent, truth_v, T, C),
        "activation": activation,
        "isolation": isolation,
    }
    return candidates, STEP_META[int(step)]


def _counterfactuals(scheduler, timestep, sample, truth_v, candidates):
    selected = {name: candidates[name] for name in sorted(PREDICTORS)}
    rows, clone = ORIGINAL_COUNTERFACTUALS(scheduler, timestep, sample, truth_v, selected)
    true_rms = float(torch.sqrt(torch.mean(truth_v.to(torch.float32).square())).detach().cpu())
    scale = max(true_rms, 1e-8)
    recent = cw.JOINT_HISTORY[-1].value.to(torch.float32)
    true_change = truth_v.to(torch.float32) - recent
    for name, metrics in rows.items():
        pred = selected[name].to(torch.float32)
        error = (pred - truth_v.to(torch.float32)).abs().reshape(-1) / scale
        q = torch.quantile(error, torch.tensor([0.50, 0.90, 0.95], device=error.device))
        metrics.update({
            "cosine_error": None if metrics.get("cosine_true") is None else 1.0 - float(metrics["cosine_true"]),
            "normalized_abs_error_p50": float(q[0].detach().cpu()),
            "normalized_abs_error_p90": float(q[1].detach().cpu()),
            "normalized_abs_error_p95": float(q[2].detach().cpu()),
            "prediction_delta_true_change_cosine": _cosine(pred - recent, true_change),
        })
    return rows, clone


def _record(backbone, donor, step, donor_payload, rows, clone, meta):
    if set(rows) != set(PREDICTORS):
        raise RuntimeError(f"emitted predictor mismatch: {sorted(rows)}")
    record = ORIGINAL_COMMON_RECORD(backbone, donor, step, donor_payload, rows, clone, {})
    record["schema"] = "unified_velocity_mechanism_step_v1"
    record.pop("vde", None)
    record["mechanism"] = meta
    record["validity"].update({
        "frozen_sccv_integer_step_coordinate": True,
        "residual_disabled_in_all_shadow_predictors": True,
        "statecons_disabled_in_all_shadow_predictors": True,
        "cgab_disabled_in_all_shadow_predictors": True,
        "gram_sufficient_statistics_preserved": True,
        "registered_predictor_set_exact": True,
    })
    return record


def install():
    cw._append_anchor = _append
    cw._control_candidates = _candidates
    cw._counterfactuals = _counterfactuals
    cw._common_record = _record


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    install()
    cw.main()
