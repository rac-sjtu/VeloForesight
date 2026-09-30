#!/usr/bin/env python3
"""Unified P0 same-state target/predictor-control worker.

This file is an isolated instrumentation layer.  It imports the already
validated target-only and scheduler-clone workers, never edits the frozen
runtime, and never writes any shadow result into a donor trajectory.

Phases
------
``spectrum_vf_shadow`` evaluates every output-level control while the frozen
VF path is locked to a previously recorded official-Spectrum donor state.
``vf_donor`` records a frozen-VF closed-loop donor and evaluates every
output-level control on that donor state.
``vf_spectrum_shadow`` locks official Spectrum to that VF donor and evaluates
the target-only A/B pair.  The three phase outputs are joined by the offline
aggregator; no old metric row is substituted.
"""

from __future__ import annotations

from collections import defaultdict
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import hydra
import torch

import control_contract as cc
import same_state_worker as ss
import target_only_worker as to
import vde_direction_worker as vd


base = ss.base
ANCHORS = tuple(cc.ANCHORS)
ANCHOR_SET = frozenset(ANCHORS)
EPS = 1e-8

CURRENT_PIPELINE = None
JOINT_HISTORY: list[cc.AnchorObservation] = []
BRANCH_OUTPUTS: dict[tuple[int, str], torch.Tensor] = {}
VDE_HISTORY: dict[str, list[dict[str, Any]]] = defaultdict(list)
UNBOUNDED = None
ANCHOR_OBSERVER = None


def _object_sha256(value: Any) -> str:
    buffer = io.BytesIO()
    torch.save(ss._cpu_clone(value), buffer)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def _atomic_json(payload: Any, path: Path) -> None:
    ss._atomic_json(payload, path)


def _trace_dir(transformer) -> Path:
    return ss._trace_dir(transformer)


def _extract_tensor(output: Any) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
        return output[0]
    sample = getattr(output, "sample", None)
    if torch.is_tensor(sample):
        return sample
    raise RuntimeError(f"cannot extract transformer tensor from {type(output).__name__}")


def _append_anchor(history: list[cc.AnchorObservation], step: int, value: torch.Tensor) -> None:
    item = cc.AnchorObservation(int(step), value.detach().clone())
    if history and history[-1].step == int(step):
        history[-1] = item
    else:
        history.append(item)


def _install_branch_anchor_capture(pipeline, backbone: str) -> None:
    """Capture true branch outputs only at real anchors; observer output is excluded."""
    transformer = pipeline.transformer
    cls = type(transformer)
    if getattr(cls, "_p0_branch_anchor_capture_installed", False):
        return
    original_forward = cls.forward

    def captured_forward(self, *args, **kwargs):
        output = original_forward(self, *args, **kwargs)
        if bool(getattr(self, "_target_only_observer", False)):
            return output
        step = to._runtime_step(kwargs)
        if int(step) in ANCHOR_SET:
            branch = to._branch_name(backbone, kwargs)
            BRANCH_OUTPUTS[(int(step), branch)] = _extract_tensor(output).detach().clone()
        return output

    cls.forward = captured_forward
    setattr(cls, "_p0_branch_anchor_capture_installed", True)


class UnboundedSCCV:
    """Frozen SCCV arithmetic with all relative-L2 bounds removed.

    This is the pre-registered L2-bound control.  Blend, curvature gain/decay,
    residual gain/beta/decay, alignment rule and three-anchor history remain
    frozen.  Only forecast, curvature, residual-application and residual-state
    relative-L2 bounds are disabled.
    """

    def __init__(self) -> None:
        self.history: list[cc.AnchorObservation] = []
        self.residual_ema: torch.Tensor | None = None
        self.reliability = 0.0
        self.last_anchor: int | None = None

    @staticmethod
    def _raw(history: list[cc.AnchorObservation], step: int) -> torch.Tensor:
        if len(history) == 1:
            return history[-1].value.to(torch.float32)
        older, recent = history[-2:]
        gap = max(float(recent.step - older.step), EPS)
        pred = recent.value.to(torch.float32) + 0.30 * float(step - recent.step) * (
            recent.value.to(torch.float32) - older.value.to(torch.float32)
        ) / gap
        if len(history) >= 3:
            previous = history[-3]
            gap0 = max(float(older.step - previous.step), EPS)
            slope0 = (older.value.to(torch.float32) - previous.value.to(torch.float32)) / gap0
            slope1 = (recent.value.to(torch.float32) - older.value.to(torch.float32)) / gap
            second = (slope1 - slope0) / max(0.5 * (gap0 + gap), EPS)
            horizon = float(max(step - recent.step, 0))
            decay = 1.0 / (1.0 + horizon / 12.0)
            pred = pred + 0.5 * horizon * horizon * second * 0.35 * decay
        return pred

    def observe(self, step: int, truth: torch.Tensor) -> None:
        truth32 = truth.detach().to(torch.float32)
        if self.history:
            residual = truth32 - self._raw(self.history, int(step))
            alignment = 1.0
            if self.residual_ema is not None:
                alignment = float(torch.nn.functional.cosine_similarity(
                    residual.reshape(1, -1), self.residual_ema.to(residual).reshape(1, -1), dim=1
                ).detach().cpu())
            if alignment >= -0.05:
                if self.residual_ema is None:
                    self.residual_ema = residual.detach()
                    self.reliability = 0.5
                else:
                    align_score = max(0.0, min(1.0, 0.5 * (alignment + 1.0)))
                    self.residual_ema = (0.82 * self.residual_ema.to(residual) + 0.18 * residual).detach()
                    self.reliability = 0.82 * self.reliability + 0.18 * align_score
            else:
                self.reliability *= 0.82
        _append_anchor(self.history, int(step), truth32)
        if len(self.history) > 3:
            del self.history[:-3]
        self.last_anchor = int(step)

    def predict(self, step: int, reference: torch.Tensor) -> torch.Tensor:
        if not self.history:
            raise RuntimeError("unbounded SCCV has no causal anchor")
        pred = self._raw(self.history, int(step))
        if self.residual_ema is not None and self.last_anchor is not None and self.reliability > 0.0:
            decay = 1.0 / (1.0 + float(max(int(step) - self.last_anchor, 0)) / 8.0)
            pred = pred + self.residual_ema.to(pred) * (0.28 * self.reliability * decay)
        return pred.to(device=reference.device, dtype=reference.dtype)


def _guidance_scale(pipeline) -> float:
    for name in ("guidance_scale", "_guidance_scale"):
        value = getattr(pipeline, name, None)
        if value is not None:
            return float(value)
    raise RuntimeError("Wan guidance scale is not exposed by the active frozen pipeline")


def _observe_vde_branches(backbone: str, sample: torch.Tensor, step: int) -> None:
    branches = ("cond", "uncond") if backbone == "wan" else ("main",)
    for branch in branches:
        output = BRANCH_OUTPUTS.pop((int(step), branch), None)
        if not torch.is_tensor(output):
            raise RuntimeError(f"missing true {branch} anchor output step={step}")
        item = vd._decompose(sample, output.to(sample))
        item["step"] = int(step)
        VDE_HISTORY[branch].append(item)


def _vde_branch(history: list[dict[str, Any]], sample: torch.Tensor, step: int) -> torch.Tensor:
    if not history or any(int(item["step"]) >= int(step) for item in history):
        raise RuntimeError(f"invalid VDE causal history for step={step}")
    if len(history) < 2:
        latest = history[-1]
        return vd._synthesise(sample, latest["alpha"], latest["beta"], latest["u"], sample.dtype)
    older, recent = history[-2:]
    alpha = vd._linear_scalar(older["alpha"], recent["alpha"], older["step"], recent["step"], int(step))
    beta = vd._linear_scalar(older["beta"], recent["beta"], older["step"], recent["step"], int(step))
    return vd._synthesise(sample, alpha, beta, recent["u"], sample.dtype)


def _vde_prediction(pipeline, backbone: str, sample: torch.Tensor, step: int) -> tuple[torch.Tensor, dict[str, Any]]:
    if backbone == "wan":
        for branch in ("cond", "uncond"):
            if not VDE_HISTORY[branch]:
                raise RuntimeError(f"empty Wan VDE {branch} history")
        cond = _vde_branch(VDE_HISTORY["cond"], sample, int(step))
        uncond = _vde_branch(VDE_HISTORY["uncond"], sample, int(step))
        scale = _guidance_scale(pipeline)
        return uncond + scale * (cond - uncond), {
            "wan_branch_semantics": "cond/uncond separately decomposed and extrapolated, then native CFG",
            "guidance_scale": scale,
        }
    return _vde_branch(VDE_HISTORY["main"], sample, int(step)), {
        "hunyuan_guidance_semantics": "native joint scheduler-output path"
    }


def _zeus(history: list[cc.AnchorObservation], step: int) -> torch.Tensor:
    cc.validate_causal_history(history, int(step))
    if len(history) < 2:
        return history[-1].value.clone()
    older, recent = history[-2:]
    # Exact official FlowMatchEuler patched-solver output equation:
    # f_1 = prev_f[-2] + (prev_f[-2] - prev_f[-3]).
    return recent.value + (recent.value - older.value)


def _counterfactuals(
    scheduler, timestep, sample: torch.Tensor, truth_v: torch.Tensor,
    candidates: dict[str, torch.Tensor],
) -> tuple[dict[str, Any], dict[str, Any]]:
    truth_a = ss._clone_scheduler_without_instance_wrapper(scheduler)
    truth_b = ss._clone_scheduler_without_instance_wrapper(scheduler)
    with torch.no_grad():
        ra = truth_a.step(truth_v, timestep, sample.clone(), return_dict=False)
        rb = truth_b.step(truth_v, timestep, sample.clone(), return_dict=False)
    xa = ra[0] if isinstance(ra, tuple) else ra.prev_sample
    xb = rb[0] if isinstance(rb, tuple) else rb.prev_sample
    pa = ss._canonical_state(truth_a)
    pb = ss._canonical_state(truth_b)
    truth_state_errors = ss._equal_value(pa, pb, "truth_truth")
    max_abs = float((xa.to(torch.float32) - xb.to(torch.float32)).abs().max().cpu())
    bit_exact = torch.equal(xa.detach(), xb.detach()) and not truth_state_errors
    if not bit_exact and max_abs > 1e-6:
        raise RuntimeError(f"truth/truth scheduler clones diverged max_abs={max_abs} state={truth_state_errors[:8]}")
    rows: dict[str, Any] = {}
    for name, velocity in candidates.items():
        branch = ss._clone_scheduler_without_instance_wrapper(scheduler)
        with torch.no_grad():
            result = branch.step(velocity, timestep, sample.clone(), return_dict=False)
        latent = result[0] if isinstance(result, tuple) else result.prev_sample
        rows[name] = to._metric_bundle(
            velocity, latent, truth_v, xa, ss._canonical_state(branch), pa
        ) | {
            "shape": list(velocity.shape),
            "dtype": str(velocity.dtype),
            "norm_ratio": float(
                torch.linalg.vector_norm(velocity.to(torch.float32)).cpu()
                / max(float(torch.linalg.vector_norm(truth_v.to(torch.float32)).cpu()), EPS)
            ),
        }
    return rows, {
        "truth_truth_bit_exact": bool(bit_exact),
        "truth_truth_fp32_max_abs": max_abs,
        "truth_truth_scheduler_state_equal": not truth_state_errors,
        "scheduler_clone_count": int(len(candidates) + 2),
    }


def _control_candidates(pipeline, backbone: str, step: int, sample, model_output, truth_v) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    global UNBOUNDED
    ctx = getattr(pipeline.transformer, "_velo_component_ctx", None) or {}
    missing = [name for name in ("M0", "M1", "M2", "M3") if not torch.is_tensor(ctx.get(name))]
    if missing:
        raise RuntimeError(f"frozen VF component context missing {missing} at skipped step={step}")
    reference = model_output.detach()
    hold = cc.hold_last(JOINT_HISTORY, int(step)).to(reference)
    linear = cc.two_anchor_linear(JOINT_HISTORY, int(step)).to(reference)
    three = cc.three_anchor_linear_no_curvature(JOINT_HISTORY, int(step)).to(reference)
    vde_value, vde_meta = _vde_prediction(pipeline, backbone, sample, int(step))
    candidates = {
        "HOLD_LAST": hold,
        "TWO_ANCHOR_LINEAR": linear,
        "THREE_ANCHOR_NO_CURVATURE": three,
        "CURVATURE_NO_RESIDUAL": ctx["M2"].detach().to(reference),
        "SCCV_NO_L2_BOUND": UNBOUNDED.predict(int(step), reference),
        "SCCV_FULL": ctx["M3"].detach().to(reference),
        "VF_FINAL": reference,
        "ZEUS_EQUATION_ADAPTATION": _zeus(JOINT_HISTORY, int(step)).to(reference),
        "VDE_EQUATION_ADAPTATION": vde_value.to(reference),
    }
    return candidates, vde_meta


def _common_record(backbone: str, donor: str, step: int, donor_payload: dict[str, Any], rows, clone, vde_meta) -> dict[str, Any]:
    return {
        "schema": "vf_target_predictor_control_step_v1",
        "backbone": backbone,
        "donor": donor,
        "step": int(step),
        "is_anchor": False,
        "timestep": float(donor_payload["timestep"]),
        "sigma": float(donor_payload["sigma"]),
        "schedule": list(ANCHORS),
        "actual_nfe": 13,
        "skipped_steps": 37,
        "predictors": rows,
        "vde": vde_meta,
        "clone_control": clone,
        "validity": {
            "same_donor_pre_latent": True,
            "same_solver_history": True,
            "same_true_anchors": True,
            "same_schedule": True,
            "same_true_diagnostic_dit_output": True,
            "observer_isolation_valid": True,
            "no_future_information": True,
            "shadow_writeback": False,
            "extra_predictor_dit_calls": 0,
        },
    }


def _install_spectrum_donor_vf_shadow_step(pipeline, backbone: str) -> None:
    """Extended target-only VF replay on the saved Spectrum donor."""
    scheduler = pipeline.scheduler
    original_step = scheduler.step
    counter = {"step": 0}

    def step_fn(model_output, timestep, sample, *args, **kwargs):
        global UNBOUNDED
        step = counter["step"]
        counter["step"] += 1
        trace_dir = _trace_dir(pipeline.transformer)
        donor = to._load_donor(trace_dir, step, sample.device)
        if not torch.equal(sample.detach(), donor["latent_pre"].to(dtype=sample.dtype)):
            raise RuntimeError(f"Spectrum-donor VF replay latent mismatch step={step}")
        state_errors = ss._equal_value(ss._canonical_state(scheduler), ss._cpu_clone(donor["scheduler_state_pre"]), "pre")
        if state_errors:
            raise RuntimeError(f"Spectrum-donor VF scheduler mismatch step={step}: {state_errors[:8]}")
        truth_v = donor["v_true"].to(device=sample.device, dtype=model_output.dtype)
        if step in ANCHOR_SET:
            if not torch.equal(model_output.detach(), truth_v):
                raise RuntimeError(f"Spectrum-donor VF anchor mismatch step={step}")
            if ANCHOR_OBSERVER is not None:
                ANCHOR_OBSERVER(backbone, step, sample, truth_v, scheduler, timestep)
            _append_anchor(JOINT_HISTORY, step, truth_v)
            _observe_vde_branches(backbone, sample, step)
            UNBOUNDED.observe(step, truth_v)
        else:
            candidates, vde_meta = _control_candidates(pipeline, backbone, step, sample, model_output, truth_v)
            minimal_donor = bool(donor.get("ecvp_minimal_donor", False))
            if not minimal_donor:
                candidates["FEATURE_CHEB_OFFICIAL"] = donor["v_a_feature_cheb"].to(model_output)
                candidates["VELOCITY_CHEB_MATCHED"] = donor["v_b_velocity_cheb"].to(model_output)
            rows, clone = _counterfactuals(scheduler, timestep, sample, truth_v, candidates)
            record = _common_record(backbone, "SPECTRUM_CLOSED_LOOP", step, donor, rows, clone, vde_meta)
            if minimal_donor:
                record["target_only"] = {
                    "excluded_from_ecvp_protocol": True,
                    "minimal_donor_payload": True,
                }
            else:
                official = ss._clone_scheduler_without_instance_wrapper(scheduler)
                with torch.no_grad():
                    rr = official.step(candidates["FEATURE_CHEB_OFFICIAL"], timestep, sample.clone(), return_dict=False)
                xx = rr[0] if isinstance(rr, tuple) else rr.prev_sample
                replay_state = ss._equal_value(ss._canonical_state(official), ss._cpu_clone(donor["scheduler_state_post"]), "official")
                if replay_state or not torch.equal(xx.detach(), donor["latent_next_donor"].to(dtype=xx.dtype)):
                    raise RuntimeError(f"official Spectrum donor replay mismatch step={step}: {replay_state[:8]}")
                record["target_only"] = donor["shared_cheb"] | {
                    "TARGET_ONLY_VALID": True,
                    "feature_relative_l2": donor["feature_relative_l2_a"],
                    "native_output_head": True,
                }
            _atomic_json(record, trace_dir / f"control_step_{step:02d}.json")
        result = original_step(model_output, timestep, sample, *args, **kwargs)
        if step == 49:
            (trace_dir / "spectrum_donor_full_smoke.complete").write_text("PASS\n")
        return result

    scheduler.step = step_fn


def _install_vf_donor_step(pipeline, backbone: str) -> None:
    scheduler = pipeline.scheduler
    original_step = scheduler.step
    counter = {"step": 0}

    def step_fn(model_output, timestep, sample, *args, **kwargs):
        global UNBOUNDED
        step = counter["step"]
        counter["step"] += 1
        trace_dir = _trace_dir(pipeline.transformer)
        key = (str(trace_dir), int(step))
        oracle = to.ORACLE_TENSORS.get(key)
        truth_v = model_output.detach().clone() if step in ANCHOR_SET else (
            None if oracle is None else oracle["v_true"].to(device=sample.device, dtype=model_output.dtype)
        )
        if not torch.is_tensor(truth_v):
            raise RuntimeError(f"VF donor missing diagnostic truth step={step}")
        pre_state = ss._canonical_state(scheduler)
        minimal_donor = os.environ.get("ECVP_MINIMAL_DONOR", "0") == "1"
        payload = {
            "schema": "vf_closed_loop_donor_step_v1",
            "step": int(step),
            "is_anchor": step in ANCHOR_SET,
            "timestep": float(timestep.detach().to(torch.float32).cpu()) if torch.is_tensor(timestep) else float(timestep),
            "sigma": ss._sigma_value(scheduler, timestep, step),
            "scheduler_class": type(scheduler).__name__,
            "scheduler_state_keys": sorted(pre_state),
            "scheduler_state_pre_sha256": _object_sha256(pre_state),
            "observer_isolation_records": to.OBSERVER_RECORDS.get(key, []),
            "ecvp_minimal_donor": bool(minimal_donor),
        }
        if not minimal_donor:
            payload.update({
                "latent_pre": ss._cpu_clone(sample),
                "v_true": ss._cpu_clone(truth_v),
                "v_donor": ss._cpu_clone(model_output),
                "scheduler_state_pre": pre_state,
            })
        if step in ANCHOR_SET:
            if ANCHOR_OBSERVER is not None:
                ANCHOR_OBSERVER(backbone, step, sample, truth_v, scheduler, timestep)
            _append_anchor(JOINT_HISTORY, step, truth_v)
            _observe_vde_branches(backbone, sample, step)
            UNBOUNDED.observe(step, truth_v)
        else:
            observer = payload["observer_isolation_records"]
            if not observer or not all(all(bool(item.get(flag)) for flag in (
                "scheduler_unchanged", "donor_transformer_mutable_state_unchanged", "rng_unchanged", "oracle_input_unchanged"
            )) for item in observer):
                raise RuntimeError(f"VF donor observer isolation invalid step={step}")
            candidates, vde_meta = _control_candidates(pipeline, backbone, step, sample, model_output, truth_v)
            rows, clone = _counterfactuals(scheduler, timestep, sample, truth_v, candidates)
            _atomic_json(
                _common_record(backbone, "VF_CLOSED_LOOP", step, payload, rows, clone, vde_meta),
                trace_dir / f"control_step_{step:02d}.json",
            )
        result = original_step(model_output, timestep, sample, *args, **kwargs)
        latent_next = result[0] if isinstance(result, tuple) else result.prev_sample
        post_state = ss._canonical_state(scheduler)
        if minimal_donor:
            payload.update({
                "latent_pre_sha256": ss._tensor_sha256(sample),
                "latent_next_donor_sha256": ss._tensor_sha256(latent_next),
                "v_true_sha256": ss._tensor_sha256(truth_v),
                "v_donor_sha256": ss._tensor_sha256(model_output),
                "scheduler_state_post_sha256": _object_sha256(post_state),
            })
            _atomic_json(payload, trace_dir / f"vf_donor_step_{step:02d}.json")
        else:
            payload["latent_next_donor"] = ss._cpu_clone(latent_next)
            payload["scheduler_state_post"] = post_state
            for name in ("latent_pre", "latent_next_donor", "v_true", "v_donor"):
                payload[f"{name}_sha256"] = ss._tensor_sha256(payload[name])
            ss._atomic_torch_save(payload, trace_dir / f"vf_donor_step_{step:02d}.pt")
        if step == 49:
            (trace_dir / "vf_donor.complete").write_text("PASS\n")
        return result

    scheduler.step = step_fn


def _load_vf_donor(trace_dir: Path, step: int, device: torch.device) -> dict[str, Any]:
    root = Path(os.environ["P0_VF_DONOR_ROOT"])
    path = root / trace_dir.name / f"vf_donor_step_{int(step):02d}.pt"
    if not path.is_file():
        raise RuntimeError(f"missing VF donor state: {path}")
    return ss._to_device(torch.load(path, map_location="cpu", weights_only=False), device)


def _install_vf_donor_spectrum_shadow_step(pipeline, backbone: str) -> None:
    scheduler = pipeline.scheduler
    original_step = scheduler.step
    counter = {"step": 0}

    def step_fn(model_output, timestep, sample, *args, **kwargs):
        step = counter["step"]
        counter["step"] += 1
        trace_dir = _trace_dir(pipeline.transformer)
        donor = _load_vf_donor(trace_dir, step, sample.device)
        if not torch.equal(sample.detach(), donor["latent_pre"].to(dtype=sample.dtype)):
            raise RuntimeError(f"VF-donor Spectrum latent mismatch step={step}")
        state_errors = ss._equal_value(ss._canonical_state(scheduler), ss._cpu_clone(donor["scheduler_state_pre"]), "pre")
        if state_errors:
            raise RuntimeError(f"VF-donor Spectrum scheduler mismatch step={step}: {state_errors[:8]}")
        truth_v = donor["v_true"].to(device=sample.device, dtype=model_output.dtype)
        if step in ANCHOR_SET:
            item = (int(step), truth_v.detach().clone())
            if to.VELOCITY_HISTORY and int(to.VELOCITY_HISTORY[-1][0]) == int(step):
                to.VELOCITY_HISTORY[-1] = item
            else:
                to.VELOCITY_HISTORY.append(item)
            for branch in (("cond", "uncond") if backbone == "wan" else ("main",)):
                to.FEATURES.pop(("donor", int(step), branch), None)
        else:
            oracle = to.ORACLE_TENSORS.get((str(trace_dir), int(step)))
            if oracle is None or not torch.equal(model_output.detach(), oracle["v_spec_at_write"]):
                raise RuntimeError(f"VF-donor official Spectrum output capture mismatch step={step}")
            weights, meta = to._weights_for_step(backbone, step)
            v_b = to._velocity_cheb(weights, model_output)
            feature = to._feature_metrics(backbone, step)
            candidates = {
                "FEATURE_CHEB_OFFICIAL": model_output.detach(),
                "VELOCITY_CHEB_MATCHED": v_b,
            }
            rows, clone = _counterfactuals(scheduler, timestep, sample, truth_v, candidates)
            record = _common_record(backbone, "VF_CLOSED_LOOP", step, donor, rows, clone, {})
            record["target_only"] = {
                "degree": 4,
                "ridge": 0.1,
                "history_steps_a": meta["history_steps"],
                "history_steps_b": [float(s) for s, _ in to.VELOCITY_HISTORY],
                "weights": weights,
                "weights_sha256_a": meta["weights_sha256"],
                "weights_sha256_b": hashlib.sha256(torch.as_tensor(weights, dtype=torch.float32).numpy().tobytes()).hexdigest(),
                "identical_fitter_and_coordinate": True,
                "only_fitted_tensor_changes": True,
                "TARGET_ONLY_VALID": True,
                "feature_relative_l2": feature,
                "native_output_head": True,
            }
            _atomic_json(record, trace_dir / f"target_only_step_{step:02d}.json")
        result = original_step(model_output, timestep, sample, *args, **kwargs)
        if step == 49:
            (trace_dir / "vf_donor_target_only.complete").write_text("PASS\n")
        return result

    scheduler.step = step_fn


def _wrap_call(original_call):
    def wrapped(self, *args, **kwargs):
        global CURRENT_PIPELINE, UNBOUNDED
        CURRENT_PIPELINE = self
        to.CURRENT_PIPELINE = self
        ss.CURRENT_PIPELINE = self
        UNBOUNDED = UnboundedSCCV()
        phase = os.environ["P0_PHASE"].strip().lower()
        backbone = os.environ["P0_BACKBONE"].strip().lower()
        if phase == "spectrum_vf_shadow":
            _install_branch_anchor_capture(self, backbone)
            _install_spectrum_donor_vf_shadow_step(self, backbone)
            donor_loader = to._load_donor
        elif phase == "vf_donor":
            to._patch_oracle_module(original_call)
            _install_branch_anchor_capture(self, backbone)
            _install_vf_donor_step(self, backbone)
            donor_loader = None
        elif phase == "vf_spectrum_shadow":
            to._install_feature_capture(self, backbone)
            to._patch_oracle_module(original_call)
            _install_vf_donor_spectrum_shadow_step(self, backbone)
            donor_loader = _load_vf_donor
        else:
            raise RuntimeError(f"invalid P0_PHASE={phase}")
        if donor_loader is not None:
            trace_dir = _trace_dir(self.transformer)
            device = self._execution_device
            first = donor_loader(trace_dir, 0, device)
            kwargs["latents"] = first["latent_pre"].to(device=device)
            ss._restore_canonical_state(self.scheduler, first["scheduler_state_pre"], device)
            original_callback = kwargs.get("callback_on_step_end")

            def state_callback(pipe, step_index, timestep, callback_kwargs):
                step = int(step_index)
                if step < 49:
                    next_donor = donor_loader(_trace_dir(pipe.transformer), step + 1, callback_kwargs["latents"].device)
                    callback_kwargs["latents"] = next_donor["latent_pre"].to(
                        device=callback_kwargs["latents"].device, dtype=callback_kwargs["latents"].dtype
                    )
                    ss._restore_canonical_state(pipe.scheduler, next_donor["scheduler_state_pre"], callback_kwargs["latents"].device)
                if original_callback is not None:
                    return original_callback(pipe, step_index, timestep, callback_kwargs)
                return callback_kwargs

            kwargs["callback_on_step_end"] = state_callback
            inputs = list(kwargs.get("callback_on_step_end_tensor_inputs") or [])
            if "latents" not in inputs:
                inputs.append("latents")
            kwargs["callback_on_step_end_tensor_inputs"] = inputs
        kwargs["output_type"] = "latent"
        try:
            return original_call(self, *args, **kwargs)
        finally:
            CURRENT_PIPELINE = None
            to.CURRENT_PIPELINE = None
            ss.CURRENT_PIPELINE = None

    return wrapped


@hydra.main(version_base=None, config_path="../configs", config_name="base")
def main(config) -> None:
    phase = os.environ["P0_PHASE"].strip().lower()
    backbone = os.environ["P0_BACKBONE"].strip().lower()
    if phase not in {"spectrum_vf_shadow", "vf_donor", "vf_spectrum_shadow"}:
        raise RuntimeError(f"invalid P0 phase={phase}")
    if backbone not in {"wan", "hunyuan"}:
        raise RuntimeError(f"invalid P0 backbone={backbone}")
    if int(config.total_prompt_num) != 1 or int(config.ngpu) != 1:
        raise RuntimeError("P0 worker requires one prompt and one visible GPU")
    base.our_wan_call = _wrap_call(base.our_wan_call)
    base.our_hunyuan_call = _wrap_call(base.our_hunyuan_call)
    prompt_start = int(config.get("prompt_start", 0))
    prompts = Path(config.prompt_file).read_text().splitlines()
    prompt = prompts[prompt_start]
    output_path = Path(config.output_base_path) / str(config.exp_name)
    output_path.mkdir(parents=True, exist_ok=True)
    base.worker(0, [(prompt_start, prompt)], str(output_path), config)


if __name__ == "__main__":
    main()
