#!/usr/bin/env python3
"""Independent, read-only Full50 donor replay for Wan six-arm Ev_final.

This runner intentionally reuses the frozen pipeline helpers. It does not
generate or write any of the six closed-loop videos. One exact donor target at
each scheduler step is shared by six isolated shadow controller states.
"""

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

from pipelines.velocity_schedule import build_scheduler_coordinates
from pipelines.wan_forward import our_wan_forward
from pipelines.wan_pipeline import (
    _reset_velocity_skip_runtime,
    _velo_sc_correct,
    _velo_sc_record,
    _velocity_skip_calibrate,
    _velocity_skip_predict,
    our_wan_call,
)
from utils import set_method
import pipelines.wan_forward as wan_forward_module
import pipelines.wan_pipeline as wan_pipeline_module


ANCHORS = (0, 1, 2, 3, 4, 7, 15, 27, 42)
ARMS = ("raw", "uniform", "horizon", "order", "structured", "structured_state")
TARGETS = tuple(i for i in range(50) if i not in ANCHORS)
STATE_ENV = {
    "VELO_STATECONS_MODE": "linear",
    "VELO_STATECONS_STRENGTH": "0.35",
    "VELO_STATECONS_CLIP": "0.05",
    "VELO_STATECONS_CGA_ENABLE": "1",
    "VELO_CGA_BOOST": "0.45",
    "VELO_CGA_DROP": "0.35",
    "VELO_CGA_MIN_GAIN": "0.65",
    "VELO_CGA_MAX_GAIN": "1.40",
    "VELO_CGA_MAX_REL": "0.065",
}
DISABLED_ENV = (
    "VELO_ATJP_ENABLE", "VELO_NARROW_RAVR_ENABLE", "VELO_TMR_ENABLE",
    "VELO_HTS_ENABLE", "VELO_HTR_ENABLE", "VELO_CAST_ENABLE",
    "VELO_SIAC_ENABLE", "VELO_TCTR_ENABLE", "VELO_PSTR_ENABLE",
    "VELO_AGTMR_ENABLE", "VELO_SEGTMR_ENABLE", "VELO_VASHRINK_ENABLE",
    "VELO_HASC_ENABLE", "VELO_MP_STATECONS_ENABLE", "VELO_GDSCCV_ENABLE",
    "VELO_GHSG_ENABLE", "VELO_AMTG_ENABLE", "VELO_MWCR_ENABLE",
    "VELO_STR_ENABLE", "VELO_CGA_GAP_AWARE", "VELO_CGA_BOOST_ATTEN_ENABLE",
    "VELO_CGA_TAIL_AWARE", "VELO_CGA_BYPASS_MOTION",
)


# The clone predates the frozen six-arm source snapshot. Keep its main pipeline
# untouched and install the exact six-arm core arithmetic only in this isolated
# observer process. The residual and StateCons helpers remain the pipeline's
# own implementations. This migration must pass golden old-observer core checks
# before its Ev_final result is eligible for Table 3.
_ORIGINAL_RAW = wan_pipeline_module._velocity_skip_predict_raw
_ORIGINAL_KWARGS = wan_pipeline_module._velocity_skip_raw_kwargs


def _six_arm_raw(
    history, step, coord=None, blend=0.35, predictor="linear",
    forecast_clip_ratio=0.0, curvature_gain=0.0, curvature_clip_ratio=0.0,
    curvature_decay=12.0, forecast_low_freq_ratio=1.0,
    ablation_arm="", ablation_alpha_t=0.30, ablation_alpha_c=0.35,
    ablation_h_c=12.0,
):
    arm = str(ablation_arm or "").lower()
    if not arm:
        return _ORIGINAL_RAW(
            history, step, coord=coord, blend=blend, predictor=predictor,
            forecast_clip_ratio=forecast_clip_ratio, curvature_gain=curvature_gain,
            curvature_clip_ratio=curvature_clip_ratio, curvature_decay=curvature_decay,
            forecast_low_freq_ratio=forecast_low_freq_ratio,
        )
    if arm not in ARMS:
        raise ValueError(f"unknown six-arm controller: {arm}")
    if not history:
        return None, None
    step = int(step)
    coord = float(step if coord is None else coord)
    if len(history) == 1:
        s1, c1, y1 = wan_pipeline_module._velocity_history_item(history[-1])
        return y1, {"k": 0.0, "source_gap": 0, "source_gap_coord": 0.0,
                    "target_gap_coord": max(coord - c1, 0.0), "mode": "hold"}
    s0, c0, y0 = wan_pipeline_module._velocity_history_item(history[-2])
    s1, c1, y1 = wan_pipeline_module._velocity_history_item(history[-1])
    source_gap_coord = max(float(c1 - c0), 1e-8)
    target_gap_coord = max(float(coord - c1), 0.0)
    source_gap_steps = max(int(s1) - int(s0), 1)
    tau = max(step - int(s1), 0)
    k = target_gap_coord / source_gap_coord
    slope = (y1 - y0) / source_gap_coord
    trend = wan_pipeline_module._latent_feedback_low_frequency(
        target_gap_coord * slope, forecast_low_freq_ratio
    )
    curvature = torch.zeros_like(trend)
    previous_gap_coord = None
    if len(history) >= 3:
        s_prev, c_prev, y_prev = wan_pipeline_module._velocity_history_item(history[-3])
        previous_gap_coord = max(float(c0 - c_prev), 1e-8)
        previous_slope = (y0 - y_prev) / previous_gap_coord
        mean_gap = max(0.5 * (previous_gap_coord + source_gap_coord), 1e-8)
        second_derivative = (slope - previous_slope) / mean_gap
        curvature = wan_pipeline_module._latent_feedback_low_frequency(
            0.5 * (target_gap_coord ** 2) * second_derivative,
            forecast_low_freq_ratio,
        )
    a_t = float(ablation_alpha_t)
    a_c = float(ablation_alpha_c)
    h_c = max(float(ablation_h_c), 1e-8)
    trend_clipped = curvature_clipped = False
    if arm == "raw":
        trend_scale = curvature_scale = 1.0
        pred = y1 + trend + curvature
    elif arm == "uniform":
        trend_scale = curvature_scale = a_t
        pred = y1 + a_t * (trend + curvature)
    elif arm == "horizon":
        trend_scale = curvature_scale = a_t / (1.0 + float(tau) / h_c)
        pred = y1 + trend_scale * (trend + curvature)
    elif arm == "order":
        trend_scale, curvature_scale = a_t, a_c
        pred = y1 + a_t * trend + a_c * curvature
    else:
        trend_scale, curvature_scale = a_t, a_c / (1.0 + float(tau) / h_c)
        trend_delta = trend_scale * trend
        trend_delta, _, trend_clipped = wan_pipeline_module._velocity_skip_clip_relative(
            trend_delta, y1, max(float(forecast_clip_ratio), 0.0)
        )
        trend_updated = y1 + trend_delta
        curvature_delta = curvature_scale * curvature
        curvature_delta, _, curvature_clipped = wan_pipeline_module._velocity_skip_clip_relative(
            curvature_delta, trend_updated, max(float(curvature_clip_ratio), 0.0)
        )
        pred = trend_updated + curvature_delta
    info = {
        "mode": "wan_formula_ablation", "ablation_arm": arm,
        "k": float(k), "source_gap": int(source_gap_steps),
        "source_gap_coord": float(source_gap_coord),
        "target_gap_coord": float(target_gap_coord),
        "previous_gap_coord": previous_gap_coord,
        "tau_sampling_steps": int(tau),
        "trend_scale": float(trend_scale), "curvature_scale": float(curvature_scale),
        "forecast_clipped": bool(trend_clipped),
        "curvature_clipped": bool(curvature_clipped),
        "core_caps_enabled": arm in ("structured", "structured_state"),
        "curvature_cap_reference": "trend_updated_velocity" if arm in ("structured", "structured_state") else None,
    }
    return pred, info


def _six_arm_kwargs(transformer):
    kwargs = _ORIGINAL_KWARGS(transformer)
    kwargs.update(
        ablation_arm=transformer.velocity_skip_ablation_arm,
        ablation_alpha_t=transformer.velocity_skip_ablation_alpha_t,
        ablation_alpha_c=transformer.velocity_skip_ablation_alpha_c,
        ablation_h_c=transformer.velocity_skip_ablation_h_c,
    )
    return kwargs


wan_pipeline_module._velocity_skip_predict_raw = _six_arm_raw
wan_pipeline_module._velocity_skip_raw_kwargs = _six_arm_kwargs


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tensor_sha256(tensor):
    data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    h = hashlib.sha256()
    h.update(str(tuple(tensor.shape)).encode())
    h.update(str(tensor.dtype).encode())
    h.update(data)
    return h.hexdigest()


@contextlib.contextmanager
def branch_env(enabled):
    keys = ("VELO_STATECONS_ENABLE", *STATE_ENV)
    before = {k: os.environ.get(k) for k in keys}
    try:
        os.environ["VELO_STATECONS_ENABLE"] = "1" if enabled else "0"
        os.environ["VELO_STATECONS_CGA_ENABLE"] = "1" if enabled else "0"
        for k, v in STATE_ENV.items():
            if k != "VELO_STATECONS_CGA_ENABLE":
                os.environ[k] = v
        yield
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def make_shadow(arm):
    structured = arm in ("structured", "structured_state")
    t = SimpleNamespace(
        velocity_skip_enabled=True,
        velocity_skip_history=3,
        velocity_skip_predictor="sccv",
        velocity_skip_blend=0.30,
        velocity_skip_forecast_clip_ratio=0.12 if structured else 0.0,
        velocity_skip_curvature_gain=0.35,
        velocity_skip_curvature_clip_ratio=0.012 if structured else 0.0,
        velocity_skip_curvature_decay=12.0,
        velocity_skip_forecast_low_freq_ratio=1.0,
        velocity_skip_ablation_arm=arm,
        velocity_skip_ablation_alpha_t=0.30,
        velocity_skip_ablation_alpha_c=0.35,
        velocity_skip_ablation_h_c=12.0,
        velocity_skip_low_freq_ratio=1.0,
        velocity_skip_residual_gain=0.28,
        velocity_skip_residual_beta=0.82,
        velocity_skip_decay=8.0,
        velocity_skip_clip_ratio=0.018,
        velocity_skip_min_alignment=-0.05,
        velocity_skip_detail_feedback=False,
        velocity_skip_trace_mode="summary",
        velocity_skip_actual_steps=list(ANCHORS),
    )
    _reset_velocity_skip_runtime(t)
    return t


def make_exact_pipe(model):
    set_method("spectrum")
    # Frozen donor path uses exact DiT at all 50 steps. Feature-cache writes
    # are irrelevant and unnecessarily consume model-sized GPU memory.
    wan_forward_module.step_derivative_approximation = lambda **kwargs: None
    vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32)
    sch = UniPCMultistepScheduler(
        prediction_type="flow_prediction", use_flow_sigmas=True,
        num_train_timesteps=1000, flow_shift=3.0,
    )
    pipe = WanPipeline.from_pretrained(model, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = sch
    pipe.transformer.__class__.forward = our_wan_forward
    pipe.__class__.__call__ = our_wan_call
    tr = pipe.transformer
    tr.velocity_skip_enabled = False
    tr.num_steps = 50
    tr.cnt = tr.cnt_uncond = 0
    tr.num_consecutive_cached_steps = tr.num_consecutive_cached_steps_uncond = 0
    tr.warmup_steps = 50
    tr.manual_actual_steps = tr.manual_actual_steps_uncond = set(range(50))
    tr.actual_forward_counter = tr.actual_forward_counter_uncond = 0
    return pipe


def run_one(pipe, idx, prompt, source_hashes):
    shadow = {arm: make_shadow(arm) for arm in ARMS}
    exact_history = []
    rows = []
    coord_ref = None
    coord_source = None
    initial_latent_hash = None
    orig_step = pipe.scheduler.step
    pipe.transformer.actual_forward_counter = 0
    pipe.transformer.actual_forward_counter_uncond = 0
    started = time.time()

    def observe_step(model_output, timestep, sample, *args, **kwargs):
        nonlocal coord_ref, coord_source, initial_latent_hash
        step = len(rows)
        if coord_ref is None:
            coord_ref, coord_source = build_scheduler_coordinates(
                pipe.scheduler, pipe.scheduler.timesteps, mode="sigma"
            )
            if coord_source != "sigma" or len(coord_ref) != 50:
                raise RuntimeError("scheduler coordinate/grid mismatch")
        if step >= 50 or abs(float(timestep) - float(pipe.scheduler.timesteps[step])) > 1e-6:
            raise RuntimeError("scheduler timestep mismatch")
        before_target = model_output.detach().clone()
        before_latent = sample.detach().clone()
        if step == 0:
            initial_latent_hash = tensor_sha256(before_latent)
        coord = float(coord_ref[step])
        if step in ANCHORS:
            exact_history.append((step, coord, model_output.detach()))
            del exact_history[:-3]
            for arm in ARMS:
                _velocity_skip_calibrate(shadow[arm], model_output, step, coord=coord)
                if arm == "structured_state":
                    with branch_env(True):
                        _velo_sc_record(shadow[arm], pipe.scheduler, step, sample, model_output)
            errors = None
            core_errors = None
        else:
            denom = torch.linalg.vector_norm(model_output.float()).clamp_min(1e-8)
            errors = {}
            core_errors = {}
            for arm in ARMS:
                core, _ = _six_arm_raw(
                    exact_history, step, coord=coord, **_six_arm_kwargs(shadow[arm])
                )
                core_errors[arm] = float(
                    (torch.linalg.vector_norm(core.float() - model_output.float()) / denom)
                    .detach().cpu()
                )
                with branch_env(arm == "structured_state"):
                    final = _velocity_skip_predict(
                        shadow[arm], step, pipe.transformer.dtype, model_output.device,
                        coord=coord,
                    )
                    if arm == "structured_state":
                        final = _velo_sc_correct(
                            shadow[arm], pipe.scheduler, step, sample, final
                        )
                errors[arm] = float(
                    (torch.linalg.vector_norm(final.float() - model_output.float()) / denom)
                    .detach().cpu()
                )
        if not torch.equal(model_output, before_target) or not torch.equal(sample, before_latent):
            raise RuntimeError("shadow observer wrote back into donor state")
        rows.append({
            "step": step, "scheduler_timestep": float(timestep),
            "sigma_coordinate": coord, "is_anchor": step in ANCHORS,
            "exact_target_sha256": tensor_sha256(before_target) if errors is not None else None,
            "Ev_core_replay": core_errors,
            "Ev_final": errors,
        })
        return orig_step(model_output, timestep, sample, *args, **kwargs)

    pipe.scheduler.step = observe_step
    try:
        pipe(
            prompt, height=480, width=832, num_frames=81,
            guidance_scale=5.0, num_inference_steps=50,
            generator=torch.Generator(device="cpu").manual_seed(42),
        )
    finally:
        pipe.scheduler.step = orig_step
    if len(rows) != 50 or [r["step"] for r in rows if not r["is_anchor"]] != list(TARGETS):
        raise RuntimeError("incomplete exact donor trajectory")
    cond = int(pipe.transformer.actual_forward_counter)
    uncond = int(pipe.transformer.actual_forward_counter_uncond)
    if (cond, uncond) != (50, 50):
        raise RuntimeError(f"donor CFG count mismatch: {cond}+{uncond}")
    for arm, t in shadow.items():
        state = t.velocity_skip_state
        if state["actual_steps"] != list(ANCHORS) or state["skipped_steps"] != list(TARGETS):
            raise RuntimeError(f"shadow state count mismatch: {arm}")
    targets = [r for r in rows if not r["is_anchor"]]
    if idx == 0:
        first = targets[0]["Ev_core_replay"]
        golden = {
            "raw": 0.5493742227554321,
            "uniform": 0.223880797624588,
            "horizon": 0.21448110044002533,
            "order": 0.23422156274318695,
            "structured": 0.17911039292812347,
            "structured_state": 0.17911039292812347,
        }
        for arm, expected in golden.items():
            if abs(first[arm] - expected) > 1e-4:
                raise RuntimeError(
                    f"old observer core golden mismatch at prompt0 step5 {arm}: "
                    f"{first[arm]} vs {expected}"
                )
    return {
        "schema": "wan.six_arm.Ev_final.same_state.v1",
        "occurrence_id": idx, "prompt": prompt, "seed": 42,
        "anchors": list(ANCHORS), "target_steps": list(TARGETS),
        "target_count": len(targets), "rows": targets,
        "per_arm_mean": {
            arm: sum(r["Ev_final"][arm] for r in targets) / len(targets)
            for arm in ARMS
        },
        "per_arm_core_replay_mean": {
            arm: sum(r["Ev_core_replay"][arm] for r in targets) / len(targets)
            for arm in ARMS
        },
        "old_observer_prompt0_step5_core_golden_pass": idx == 0,
        "donor_source": "isolated native-scheduler Full50 trajectory; same prompt and seed",
        "scheduler_coordinate_mode": coord_source,
        "donor_initial_latent_sha256": initial_latent_hash,
        "shadow_states_independent": True,
        "shadow_outputs_written_to_donor": False,
        "donor_cond_dit_calls": cond,
        "donor_uncond_dit_calls": uncond,
        "donor_physical_dit_calls": cond + uncond,
        "additional_observer_dit_calls": 0,
        "shadow_predictor_dit_calls": 0,
        "elapsed_sec": time.time() - started,
        "source_hashes": source_hashes,
        "status": "PASS",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--gpu", required=True)
    args = ap.parse_args()
    if args.start < 0 or args.end > 32 or args.start >= args.end:
        raise ValueError("expected a nonempty shard of the frozen 32 prompts")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable: exact Wan donor replay requires DiT calls")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be fixed before Python starts")
    for key in DISABLED_ENV:
        if os.environ.get(key, "0") != "0":
            raise RuntimeError(f"unfrozen optional controller enabled: {key}")
    if os.environ.get("VELO_STATECONS_ENABLE", "0") != "0":
        raise RuntimeError("donor StateCons must remain disabled")
    prompt_file = Path(args.prompt_file)
    prompts = [p.rstrip("\n") for p in prompt_file.read_text(encoding="utf8").splitlines() if p.strip()]
    if len(prompts) != 32:
        raise RuntimeError(f"frozen prompt count is {len(prompts)}, expected 32")
    manifest = json.loads(Path(args.manifest).read_text())
    if sha256(prompt_file) != manifest["prompt_file_sha256"]:
        raise RuntimeError("frozen prompt hash mismatch")
    pair_map = Path(manifest["full50_pair_map"])
    if not pair_map.is_file() or sha256(pair_map) != manifest["full50_pair_map_sha256"]:
        raise RuntimeError("frozen Full50 pairing map missing or changed")
    if list(manifest["anchors"]) != list(ANCHORS) or manifest["seed"] != 42:
        raise RuntimeError("frozen anchor/seed mismatch")
    if not Path(args.model).is_dir():
        raise RuntimeError("frozen Wan checkpoint directory is missing")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pipeline_source = Path(sys.modules[our_wan_call.__module__].__file__)
    source_hashes = {
        "replay_sha256": sha256(Path(__file__)),
        "pipeline_sha256": sha256(pipeline_source),
        "manifest_sha256": sha256(Path(args.manifest)),
        "prompt_file_sha256": sha256(prompt_file),
        "full50_pair_map_sha256": sha256(pair_map),
        "observer_port_identity": "six-arm formula migration on cloned pre-ablation Wan pipeline",
    }
    pipe = make_exact_pipe(args.model).to("cuda")
    for idx in range(args.start, args.end):
        path = out / f"{idx:04d}.json"
        if path.exists():
            old = json.loads(path.read_text())
            if old.get("status") != "PASS" or old.get("source_hashes") != source_hashes:
                raise RuntimeError(f"existing replay receipt differs: {path}")
            continue
        rec = run_one(pipe, idx, prompts[idx], source_hashes)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, indent=2) + "\n")
        tmp.replace(path)
        print(f"PASS occurrence={idx} targets=41 donor_DiT=100 extra_DiT=0", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
