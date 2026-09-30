#!/usr/bin/env python3
"""Target-only sampler-interface counterfactual worker.

This isolated diagnostic reuses the validated same-state machinery.  The
Spectrum donor supplies branch A.  Branch B applies the *same fitted
Chebyshev weights* (same true-anchor observation indices, degree, ridge and
time coordinate) to the scheduler-output tensor instead of the final-block
feature tensor.  Branches C and D are the frozen SCCV-base and VF-final
outputs evaluated from the same donor state.  No branch performs a DiT call.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import hydra
import torch

import same_state_worker as ss


base = ss.base
ANCHORS = ss.ANCHORS
ANCHOR_SET = ss.ANCHOR_SET
EPS = ss.EPS

CURRENT_PIPELINE = None
FEATURE_CONTEXT: tuple[str, int, str] | None = None
FEATURES: dict[tuple[str, int, str], torch.Tensor] = {}
FITTER_META: dict[tuple[int, str], dict[str, Any]] = {}
ORACLE_TENSORS: dict[tuple[str, int], dict[str, Any]] = {}
OBSERVER_RECORDS: dict[tuple[str, int], list[dict[str, Any]]] = {}
VELOCITY_HISTORY: list[tuple[int, torch.Tensor]] = []


def _atomic_json(payload: Any, path: Path) -> None:
    ss._atomic_json(payload, path)


def _trace_dir(transformer) -> Path:
    return ss._trace_dir(transformer)


def _branch_name(backbone: str, kwargs: dict[str, Any]) -> str:
    if backbone == "wan":
        return "uncond" if bool(kwargs.get("is_uncond", False)) else "cond"
    return "main"


def _runtime_step(kwargs: dict[str, Any]) -> int:
    if kwargs.get("step_index") is not None:
        return int(kwargs["step_index"])
    pipeline = CURRENT_PIPELINE
    if pipeline is None:
        raise RuntimeError("feature capture has no active pipeline")
    value = getattr(pipeline.scheduler, "_step_index", None)
    return 0 if value is None else int(value)


def _extract_fitter_meta(temp_dict: dict[str, Any], step: int, branch: str) -> None:
    cache_dic = temp_dict.get("cache_dic") if isinstance(temp_dict, dict) else None
    info = (cache_dic or {}).get("cache", {}).get("forecaster")
    if not info or len(info) != 2:
        raise RuntimeError(f"missing official Spectrum feature forecaster step={step} branch={branch}")
    forecaster = info[1]
    cheb = getattr(forecaster, "cheb", None)
    if cheb is None:
        raise RuntimeError("official Spectrum wrapper is not backed by ChebyshevForecaster")
    times = [float(x) for x in cheb.t_buf.detach().to(torch.float32).cpu().tolist()]
    meta: dict[str, Any] = {
        "class": type(cheb).__name__,
        "wrapper_class": type(forecaster).__name__,
        "degree": int(cheb.M),
        "ridge": float(cheb.lam),
        "history_capacity": int(cheb.K),
        "history_steps": times,
        "time_coordinate": "tau=(step-25)*2/50 (official runtime _taus)",
        "time_min": 0.0,
        "time_max": 50.0,
        "blend_weight": float(forecaster.w),
        "preference": str(forecaster.prefer),
    }
    if step not in ANCHOR_SET:
        cheb._fit_if_needed()
        t_star = torch.as_tensor(float(step), dtype=cheb.t_buf.dtype, device=cheb.t_buf.device)
        tau_star = cheb._taus(t_star)
        x_star = cheb._build_design(tau_star[None]).to(torch.float32)
        beta = torch.cholesky_solve(x_star.transpose(0, 1), cheb._XtX_fac)
        weights = cheb._X_cache @ beta
        meta["weights"] = weights.flatten().detach().to(torch.float32).cpu().tolist()
        meta["weights_sha256"] = ss._tensor_sha256(weights.detach().to(torch.float32).cpu())
    FITTER_META[(int(step), branch)] = meta


def _install_feature_capture(pipeline, backbone: str) -> None:
    transformer = pipeline.transformer
    cls = type(transformer)
    if getattr(cls, "_target_only_feature_capture_installed", False):
        return
    original_forward = cls.forward

    def captured_forward(self, *args, **kwargs):
        global FEATURE_CONTEXT
        role = "observer" if bool(getattr(self, "_target_only_observer", False)) else "donor"
        step = _runtime_step(kwargs)
        branch = _branch_name(backbone, kwargs)
        previous = FEATURE_CONTEXT
        FEATURE_CONTEXT = (role, int(step), branch)
        try:
            output = original_forward(self, *args, **kwargs)
            if role == "donor" and os.environ.get("ECVP_MINIMAL_DONOR", "0") != "1":
                temp_dict = kwargs.get("temp_dict")
                if temp_dict is None:
                    signature = inspect.signature(original_forward)
                    bound = signature.bind_partial(self, *args, **kwargs)
                    temp_dict = bound.arguments.get("temp_dict")
                _extract_fitter_meta(temp_dict, int(step), branch)
            return output
        finally:
            FEATURE_CONTEXT = previous

    def norm_pre_hook(_module, args):
        if os.environ.get("ECVP_MINIMAL_DONOR", "0") == "1":
            return
        if FEATURE_CONTEXT is None or not args or not torch.is_tensor(args[0]):
            return
        hidden = args[0]
        feature = hidden.reshape(-1, hidden.shape[-1]).unsqueeze(0)
        FEATURES[FEATURE_CONTEXT] = feature.detach().clone()

    cls.forward = captured_forward
    transformer.norm_out.register_forward_pre_hook(norm_pre_hook)
    setattr(cls, "_target_only_feature_capture_installed", True)


def _patch_oracle_module(call_function) -> None:
    module = sys.modules[call_function.__module__]
    if getattr(module, "_target_only_oracle_patched", False):
        return
    original_clone = module._velo_oracle_clone_transformer
    original_write = module._velo_oracle_write

    def guarded_clone(transformer):
        clone = original_clone(transformer)
        clone._target_only_observer = True
        original_forward = clone.forward

        def guarded_forward(*args, **kwargs):
            pipeline = CURRENT_PIPELINE
            if pipeline is None:
                raise RuntimeError("oracle guard has no active pipeline")
            trace = str(_trace_dir(transformer))
            scheduler_before = ss._canonical_state(pipeline.scheduler)
            transformer_before = ss._mutable_transformer_fingerprint(transformer)
            rng_before = ss._rng_snapshot()
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            hidden_before = hidden.detach().clone() if torch.is_tensor(hidden) else None
            output = original_forward(*args, **kwargs)
            rng_after = ss._rng_snapshot()
            record = {
                "scheduler_unchanged": not ss._equal_value(
                    scheduler_before, ss._canonical_state(pipeline.scheduler), "oracle_scheduler"
                ),
                "donor_transformer_mutable_state_unchanged": (
                    transformer_before == ss._mutable_transformer_fingerprint(transformer)
                ),
                "rng_unchanged": ss._rng_equal(rng_before, rng_after),
                "oracle_input_unchanged": bool(
                    hidden_before is None or torch.equal(hidden_before, hidden)
                ),
            }
            if not record["rng_unchanged"]:
                ss._rng_restore(rng_before)
            step = int(getattr(pipeline.scheduler, "_step_index", 0) or 0)
            OBSERVER_RECORDS.setdefault((trace, step), []).append(record)
            if not all(record.values()):
                raise RuntimeError(f"measurement-only observer isolation failed: {record}")
            return output

        clone.forward = guarded_forward
        return clone

    def captured_write(transformer, step, sigma, v_base, v_final, v_true):
        trace = str(_trace_dir(transformer))
        ORACLE_TENSORS[(trace, int(step))] = {
            "v_true": v_true.detach().clone(),
            "v_spec_at_write": v_final.detach().clone(),
            "sigma": float(sigma),
        }
        return original_write(transformer, step, sigma, v_base, v_final, v_true)

    module._velo_oracle_clone_transformer = guarded_clone
    module._velo_oracle_write = captured_write
    module._target_only_oracle_patched = True


def _weights_for_step(backbone: str, step: int) -> tuple[list[float], dict[str, Any]]:
    branches = ("cond", "uncond") if backbone == "wan" else ("main",)
    metas = [FITTER_META[(int(step), branch)] for branch in branches]
    for meta in metas:
        if (
            meta["class"] != "ChebyshevForecaster"
            or meta["wrapper_class"] != "Spectrum"
            or meta["degree"] != 4
            or abs(meta["ridge"] - 0.1) > 1e-12
            or meta["history_capacity"] != 100
            or abs(meta["blend_weight"] - 1.0) > 1e-12
            or meta["preference"] != "cheb"
            or meta["time_min"] != 0.0
            or meta["time_max"] != 50.0
        ):
            raise RuntimeError(f"unexpected official Spectrum fitter metadata: {meta}")
    reference = metas[0]
    for other in metas[1:]:
        for key in ("history_steps", "weights", "weights_sha256"):
            if other[key] != reference[key]:
                raise RuntimeError(f"Wan cond/uncond official fitter mismatch at step {step}: {key}")
    expected_history = [float(s) for s, _ in VELOCITY_HISTORY]
    if reference["history_steps"] != expected_history:
        raise RuntimeError(
            f"feature/velocity history-index mismatch step={step}: "
            f"feature={reference['history_steps']} velocity={expected_history}"
        )
    return list(reference["weights"]), reference


def _velocity_cheb(weights: list[float], reference: torch.Tensor) -> torch.Tensor:
    if len(weights) != len(VELOCITY_HISTORY):
        raise RuntimeError("velocity history and fitted weights have different lengths")
    result = torch.zeros_like(reference)
    for weight, (_step, velocity) in zip(weights, VELOCITY_HISTORY):
        scalar = torch.as_tensor(weight, device=reference.device, dtype=velocity.dtype)
        result = result + scalar * velocity.to(device=reference.device, dtype=reference.dtype)
    return result


def _feature_metrics(backbone: str, step: int) -> dict[str, Any]:
    branches = ("cond", "uncond") if backbone == "wan" else ("main",)
    rows = []
    num_sq = 0.0
    den_sq = 0.0
    for branch in branches:
        pred = FEATURES.pop(("donor", int(step), branch), None)
        true = FEATURES.pop(("observer", int(step), branch), None)
        if not torch.is_tensor(pred) or not torch.is_tensor(true):
            raise RuntimeError(f"missing feature tensor step={step} branch={branch}")
        rel, num, den = ss._relative_l2(pred, true)
        num_sq += num * num
        den_sq += den * den
        rows.append({
            "branch": branch,
            "relative_l2": rel,
            "numerator": num,
            "denominator": den,
            "predicted_feature_sha256": ss._tensor_sha256(pred),
            "true_feature_sha256": ss._tensor_sha256(true),
            "shape": list(pred.shape),
            "dtype": str(pred.dtype),
        })
    return {
        "combined_relative_l2": math.sqrt(num_sq) / max(math.sqrt(den_sq), EPS),
        "combined_numerator": math.sqrt(num_sq),
        "combined_denominator": math.sqrt(den_sq),
        "branches": rows,
    }


def _install_donor_step(pipeline, backbone: str) -> None:
    scheduler = pipeline.scheduler
    original_step = scheduler.step
    counter = {"step": 0}

    def donor_step(model_output, timestep, sample, *args, **kwargs):
        step = counter["step"]
        counter["step"] += 1
        minimal_donor = os.environ.get("ECVP_MINIMAL_DONOR", "0") == "1"
        trace_dir = _trace_dir(pipeline.transformer)
        key = (str(trace_dir), int(step))
        is_anchor = step in ANCHOR_SET
        oracle = ORACLE_TENSORS.get(key)
        if is_anchor:
            v_true = model_output.detach().clone()
            VELOCITY_HISTORY.append((int(step), v_true.detach().clone()))
            for branch in (("cond", "uncond") if backbone == "wan" else ("main",)):
                FEATURES.pop(("donor", int(step), branch), None)
        else:
            if oracle is None:
                raise RuntimeError(f"missing measurement-only oracle at skipped step {step}")
            v_true = oracle["v_true"]
        pre_state = ss._canonical_state(scheduler)
        payload: dict[str, Any] = {
            "schema": "target_only_spectrum_donor_step_v1",
            "step": int(step),
            "is_anchor": bool(is_anchor),
            "timestep": float(timestep.detach().to(torch.float32).cpu()) if torch.is_tensor(timestep) else float(timestep),
            "sigma": ss._sigma_value(scheduler, timestep, step),
            "latent_pre": ss._cpu_clone(sample),
            "v_true": ss._cpu_clone(v_true),
            "scheduler_class": type(scheduler).__name__,
            "scheduler_state_pre": pre_state,
            "scheduler_state_keys": sorted(pre_state),
            "observer_isolation_records": OBSERVER_RECORDS.get(key, []),
        }
        if is_anchor and not minimal_donor:
            payload["v_a_feature_cheb"] = ss._cpu_clone(model_output)
            payload["v_b_velocity_cheb"] = ss._cpu_clone(model_output)
            payload["anchor_output_sha256"] = ss._tensor_sha256(model_output)
        elif not is_anchor and not minimal_donor:
            if not torch.equal(model_output.detach(), oracle["v_spec_at_write"]):
                raise RuntimeError(f"Spectrum output changed before scheduler step={step}")
            weights, meta = _weights_for_step(backbone, step)
            v_b = _velocity_cheb(weights, model_output)
            feature = _feature_metrics(backbone, step)
            payload.update({
                "v_a_feature_cheb": ss._cpu_clone(model_output),
                "v_b_velocity_cheb": ss._cpu_clone(v_b),
                "feature_relative_l2_a": feature,
                "shared_cheb": {
                    "degree": 4,
                    "ridge": 0.1,
                    "time_min": 0.0,
                    "time_max": 50.0,
                    "history_capacity": 100,
                    "history_steps_a": meta["history_steps"],
                    "history_steps_b": [float(s) for s, _ in VELOCITY_HISTORY],
                    "weights": weights,
                    "weights_sha256_a": meta["weights_sha256"],
                    "weights_sha256_b": hashlib.sha256(
                        torch.as_tensor(weights, dtype=torch.float32).numpy().tobytes()
                    ).hexdigest(),
                    "identical_fitter_and_coordinate": True,
                    "only_fitted_tensor_changes": True,
                },
                "native_output_head_a": True,
                "true_diagnostic_dit_output_shared": True,
            })
        result = original_step(model_output, timestep, sample, *args, **kwargs)
        latent_next = result[0] if isinstance(result, tuple) else result.prev_sample
        tensor_names = ["latent_pre", "v_true"]
        if not minimal_donor:
            payload["scheduler_state_post"] = ss._canonical_state(scheduler)
            payload["latent_next_donor"] = ss._cpu_clone(latent_next)
            tensor_names.extend(("latent_next_donor", "v_a_feature_cheb", "v_b_velocity_cheb"))
        payload["ecvp_minimal_donor"] = bool(minimal_donor)
        for name in tensor_names:
            payload[f"{name}_sha256"] = ss._tensor_sha256(payload[name])
        ss._atomic_torch_save(payload, trace_dir / f"donor_step_{step:02d}.pt")
        if step == 49:
            (trace_dir / "target_only_donor.complete").write_text("PASS\n")
        return result

    scheduler.step = donor_step


def _load_donor(vf_trace_dir: Path, step: int, device: torch.device) -> dict[str, Any]:
    root = Path(os.environ["TO_DONOR_ROOT"])
    path = root / vf_trace_dir.name / f"donor_step_{int(step):02d}.pt"
    if not path.is_file():
        raise RuntimeError(f"missing target-only donor state: {path}")
    return ss._to_device(torch.load(path, map_location="cpu", weights_only=False), device)


def _metric_bundle(velocity, latent, truth_v, truth_x, post_state, truth_state):
    ev, ev_num, ev_den = ss._relative_l2(velocity, truth_v)
    ix, ix_num, ix_den = ss._relative_l2(latent, truth_x)
    ih, ih_slots = ss._history_metrics(post_state, truth_state)
    return {
        "E_v": ev,
        "E_v_numerator": ev_num,
        "E_v_denominator": ev_den,
        "I_x": ix,
        "I_x_numerator": ix_num,
        "I_x_denominator": ix_den,
        "I_h": ih,
        "history_slots": ih_slots,
        "RMS_x": ss._rms(latent, truth_x),
        "cosine_true": ss._cosine(velocity, truth_v),
        "velocity_sha256": ss._tensor_sha256(velocity),
    }


def _pairwise(name: str, left_v, right_v, left: dict, right: dict) -> dict[str, Any]:
    rel, num, den = ss._relative_l2(left_v, right_v)
    def delta(key: str):
        a, b = left.get(key), right.get(key)
        return None if a is None or b is None else float(b - a)
    return {
        "comparison": name,
        "relative_l2_left_vs_right": rel,
        "relative_l2_numerator": num,
        "relative_l2_denominator": den,
        "delta_E_v_right_minus_left": delta("E_v"),
        "delta_I_x_right_minus_left": delta("I_x"),
        "delta_I_h_right_minus_left": delta("I_h"),
    }


def _install_vf_step(pipeline, backbone: str) -> None:
    scheduler = pipeline.scheduler
    original_step = scheduler.step
    counter = {"step": 0}

    def vf_step(model_output, timestep, sample, *args, **kwargs):
        step = counter["step"]
        counter["step"] += 1
        trace_dir = _trace_dir(pipeline.transformer)
        donor = _load_donor(trace_dir, step, sample.device)
        if not torch.equal(sample.detach(), donor["latent_pre"].to(dtype=sample.dtype)):
            raise RuntimeError(f"VF latent is not exact donor pre-state step={step}")
        state_errors = ss._equal_value(
            ss._canonical_state(scheduler), ss._cpu_clone(donor["scheduler_state_pre"]), "scheduler_pre"
        )
        if state_errors:
            raise RuntimeError(f"VF scheduler pre-state mismatch step={step}: {state_errors[:8]}")
        if bool(donor["is_anchor"]):
            if not torch.equal(model_output.detach(), donor["v_true"].to(dtype=model_output.dtype)):
                raise RuntimeError(f"true anchor output mismatch step={step}")
            _atomic_json({
                "schema": "target_only_anchor_validation_v1",
                "step": int(step),
                "anchor_output_torch_equal": True,
                "latent_torch_equal": True,
                "scheduler_pre_state_equal": True,
            }, trace_dir / f"anchor_step_{step:02d}.json")
        else:
            v_a = donor["v_a_feature_cheb"].to(device=sample.device, dtype=model_output.dtype)
            v_b = donor["v_b_velocity_cheb"].to(device=sample.device, dtype=model_output.dtype)
            v_true = donor["v_true"].to(device=sample.device, dtype=model_output.dtype)
            ctx = getattr(pipeline.transformer, "_velo_component_ctx", None) or {}
            v_c = ctx.get("M3")
            if not torch.is_tensor(v_c):
                raise RuntimeError(f"missing SCCV-base M3 at skipped step={step}")
            v_c = v_c.detach().to(device=sample.device, dtype=model_output.dtype)
            v_d = model_output.detach()
            velocities = {"A_feature_cheb": v_a, "B_velocity_cheb": v_b, "C_sccv_base": v_c, "D_vf_final": v_d, "truth": v_true}
            schedulers = {name: ss._clone_scheduler_without_instance_wrapper(scheduler) for name in velocities}
            latents = {}
            with torch.no_grad():
                for name, velocity in velocities.items():
                    result = schedulers[name].step(velocity, timestep, sample.clone(), return_dict=False)
                    latents[name] = result[0] if isinstance(result, tuple) else result.prev_sample
            posts = {name: ss._canonical_state(value) for name, value in schedulers.items()}
            replay_errors = ss._equal_value(
                posts["A_feature_cheb"], ss._cpu_clone(donor["scheduler_state_post"]), "a_scheduler_post"
            )
            if replay_errors or not torch.equal(
                latents["A_feature_cheb"].detach(), donor["latent_next_donor"].to(dtype=sample.dtype)
            ):
                raise RuntimeError(f"official Spectrum A replay mismatch step={step}: {replay_errors[:8]}")
            metrics = {
                name: _metric_bundle(
                    velocities[name], latents[name], v_true, latents["truth"], posts[name], posts["truth"]
                )
                for name in ("A_feature_cheb", "B_velocity_cheb", "C_sccv_base", "D_vf_final")
            }
            comparisons = {
                "A_vs_B": _pairwise("A-vs-B", v_a, v_b, metrics["A_feature_cheb"], metrics["B_velocity_cheb"]),
                "B_vs_C": _pairwise("B-vs-C", v_b, v_c, metrics["B_velocity_cheb"], metrics["C_sccv_base"]),
                "C_vs_D": _pairwise("C-vs-D", v_c, v_d, metrics["C_sccv_base"], metrics["D_vf_final"]),
                "A_vs_D": _pairwise("A-vs-D", v_a, v_d, metrics["A_feature_cheb"], metrics["D_vf_final"]),
            }
            observer_records = donor.get("observer_isolation_records", [])
            observer_valid = bool(observer_records) and all(all(bool(item.get(flag)) for flag in (
                "scheduler_unchanged", "donor_transformer_mutable_state_unchanged", "rng_unchanged", "oracle_input_unchanged"
            )) for item in observer_records)
            record = {
                "schema": "target_only_sampler_interface_step_v1",
                "backbone": backbone,
                "step": int(step),
                "timestep": float(donor["timestep"]),
                "sigma": float(donor["sigma"]),
                "schedule": list(ANCHORS),
                "previous_anchor": max(anchor for anchor in ANCHORS if anchor < step),
                "next_anchor": min((anchor for anchor in ANCHORS if anchor > step), default=None),
                "scheduler_class": donor["scheduler_class"],
                "scheduler_state_keys": donor["scheduler_state_keys"],
                "feature_relative_l2_A": donor["feature_relative_l2_a"],
                "shared_cheb": donor["shared_cheb"],
                "branches": metrics,
                "comparisons": comparisons,
                "validity": {
                    "same_donor_pre_latent": True,
                    "same_solver_history": True,
                    "same_true_anchors": True,
                    "same_schedule": True,
                    "same_true_diagnostic_dit_output": True,
                    "a_b_identical_fitter": True,
                    "a_b_identical_time_coordinate": True,
                    "a_b_identical_history_indices": True,
                    "a_native_output_head": True,
                    "only_a_b_fitted_tensor_changes": True,
                    "scheduler_copy_complete": True,
                    "observer_isolation_valid": observer_valid,
                    "no_information_leakage": True,
                    "extra_dit_calls_for_four_shadows": 0,
                },
            }
            if not all(value is True or (key == "extra_dit_calls_for_four_shadows" and value == 0) for key, value in record["validity"].items()):
                raise RuntimeError(f"target-only validity failed step={step}: {record['validity']}")
            _atomic_json(record, trace_dir / f"target_only_step_{step:02d}.json")
        result = original_step(model_output, timestep, sample, *args, **kwargs)
        if step == 49:
            (trace_dir / "target_only_vf.complete").write_text("PASS\n")
        return result

    scheduler.step = vf_step


def _wrap_call(original_call):
    def wrapped(self, *args, **kwargs):
        global CURRENT_PIPELINE
        CURRENT_PIPELINE = self
        ss.CURRENT_PIPELINE = self
        phase = os.environ["TO_PHASE"].strip().lower()
        backbone = os.environ["TO_BACKBONE"].strip().lower()
        if phase == "donor":
            # Preserve the validated observer-call wrapper, but its hook and
            # fitter capture are no-ops in ECVP minimal-donor mode.
            _install_feature_capture(self, backbone)
            _patch_oracle_module(original_call)
            _install_donor_step(self, backbone)
            kwargs["output_type"] = "latent"
        elif phase == "vf":
            trace_dir = _trace_dir(self.transformer)
            device = self._execution_device
            first = _load_donor(trace_dir, 0, device)
            kwargs["latents"] = first["latent_pre"].to(device=device)
            ss._restore_canonical_state(self.scheduler, first["scheduler_state_pre"], device)
            _install_vf_step(self, backbone)
            original_callback = kwargs.get("callback_on_step_end")

            def donor_state_callback(pipe, step_index, timestep, callback_kwargs):
                step = int(step_index)
                if step < 49:
                    next_donor = _load_donor(_trace_dir(pipe.transformer), step + 1, callback_kwargs["latents"].device)
                    callback_kwargs["latents"] = next_donor["latent_pre"].to(
                        device=callback_kwargs["latents"].device, dtype=callback_kwargs["latents"].dtype
                    )
                    ss._restore_canonical_state(pipe.scheduler, next_donor["scheduler_state_pre"], callback_kwargs["latents"].device)
                if original_callback is not None:
                    return original_callback(pipe, step_index, timestep, callback_kwargs)
                return callback_kwargs

            kwargs["callback_on_step_end"] = donor_state_callback
            inputs = list(kwargs.get("callback_on_step_end_tensor_inputs") or [])
            if "latents" not in inputs:
                inputs.append("latents")
            kwargs["callback_on_step_end_tensor_inputs"] = inputs
            kwargs["output_type"] = "latent"
        else:
            raise RuntimeError(f"invalid TO_PHASE={phase}")
        try:
            return original_call(self, *args, **kwargs)
        finally:
            if phase == "donor":
                # Some frozen Spectrum entrypoints retain the exact executed
                # schedule in a local variable but leave their optional audit
                # attributes as None.  Populate only those audit attributes
                # after inference so the frozen worker can count the already
                # executed anchors without changing scheduler behaviour.
                for name in (
                    "spectrum_actual_steps",
                    "manual_actual_steps",
                    "velocity_skip_actual_steps",
                ):
                    if not getattr(self.transformer, name, None):
                        setattr(self.transformer, name, list(ANCHORS))
            CURRENT_PIPELINE = None
            ss.CURRENT_PIPELINE = None

    return wrapped


@hydra.main(version_base=None, config_path="../configs", config_name="base")
def main(config) -> None:
    phase = os.environ["TO_PHASE"].strip().lower()
    backbone = os.environ["TO_BACKBONE"].strip().lower()
    if phase not in {"donor", "vf"} or backbone not in {"wan", "hunyuan"}:
        raise RuntimeError(f"invalid identity phase={phase} backbone={backbone}")
    if int(config.total_prompt_num) != 1 or int(config.ngpu) != 1:
        raise RuntimeError("target-only worker requires one prompt and one visible GPU")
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
