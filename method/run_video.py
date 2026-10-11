#!/usr/bin/env python3
"""One-video offline VeloForesight entry for Wan2.1-14B or HunyuanVideo.

The release driver wires coordinates and uses only the direct-velocity path.
It is a post-submission implementation; exact historical main-table source
identity is not claimed. Default invocation prints a CPU-only plan.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path(__file__).resolve().parent / "runtime_video"
PROFILES = {"wan": "wan2_1_14b.json", "hunyuan": "hunyuanvideo.json"}
MODELS = {"wan": "wan14b", "hunyuan": "hunyuan"}
STATE_ENV = {
    "VELO_STATECONS_ENABLE": "1", "VELO_STATECONS_MODE": "linear",
    "VELO_STATECONS_STRENGTH": "0.35", "VELO_STATECONS_CLIP": "0.05",
    "VELO_STATECONS_CGA_ENABLE": "1", "VELO_CGA_BOOST": "0.45",
    "VELO_CGA_DROP": "0.35", "VELO_CGA_MIN_GAIN": "0.65",
    "VELO_CGA_MAX_GAIN": "1.40", "VELO_CGA_MAX_REL": "0.065",
    "VELO_NARROW_RAVR_ENABLE": "0", "VELO_TMR_ENABLE": "0",
    "VELO_HTS_ENABLE": "0", "VELO_HTR_ENABLE": "0",
    "VELO_GDS_ENABLE": "0", "VELO_VASHRINK_ENABLE": "0",
}
PREDICTOR = {
    "velocity_skip_predictor": "sccv", "velocity_skip_blend": 0.30,
    "velocity_skip_history": 3, "velocity_skip_forecast_clip_ratio": 0.12,
    "velocity_skip_forecast_low_freq_ratio": 1.0,
    "velocity_skip_curvature_gain": 0.35,
    "velocity_skip_curvature_clip_ratio": 0.012,
    "velocity_skip_curvature_decay": 12.0,
    "velocity_skip_clip_ratio": 0.018,
    "velocity_skip_residual_gain": 0.28,
    "velocity_skip_residual_beta": 0.82,
    "velocity_skip_decay": 8.0, "velocity_skip_low_freq_ratio": 1.0,
    "velocity_skip_min_alignment": -0.05,
    "velocity_skip_detail_feedback": False,
    "velocity_skip_dynamic_anchor_steps": [],
    "velocity_skip_trace_mode": "summary",
}


def plan(args: argparse.Namespace) -> dict:
    profile = json.loads((ROOT / "profiles" / PROFILES[args.backbone]).read_text(encoding="utf-8"))
    lines = args.prompt_file.read_text(encoding="utf-8").splitlines()
    if args.prompt_index < 0 or args.prompt_index >= len(lines) or not lines[args.prompt_index].strip():
        raise ValueError("selected prompt is missing or blank")
    full50 = bool(getattr(args, "full50", False))
    if not full50:
        anchors = profile["budgets"][str(args.budget)]["exact_indices"]
        if len(anchors) != args.budget or anchors != sorted(set(anchors)) or anchors[0] != 0:
            raise ValueError("invalid exact-anchor list")
    coordinate = "scheduler" if args.backbone == "wan" else "step"
    name = (f"full50_{args.backbone}_single" if full50
            else f"velof_{args.backbone}_nfe{args.budget}_single")
    overrides = [
        f"model={MODELS[args.backbone]}",
        "algo=nocache" if full50 else "algo=velocity_sccv_sf_9f_late",
        f"model.model_path={args.checkpoint.resolve()}",
        f"model.height={profile['resolution_width_height'][1]}",
        f"model.width={profile['resolution_width_height'][0]}",
        f"model.num_frames={profile['frames']}",
        f"model.fps={profile['fps']}",
        f"model.guidance_scale={profile['guidance_scale']}",
        "num_inference_steps=50", f"seed={args.seed}", "ngpu=1",
        "total_prompt_num=1", f"+prompt_start={args.prompt_index}",
        f"prompt_file={args.prompt_file.resolve()}",
        f"output_base_path={args.output.resolve()}", f"exp_name={name}",
        "+vbench_repeat=1", "+vbench_naming=False", "+skip_existing=True",
    ]
    if not full50:
        overrides.extend([
            "++algo.velocity_skip_actual_steps=" + json.dumps(anchors, separators=(",", ":")),
            f"++algo.velocity_skip_time_parameterization={coordinate}",
            "++algo.velocity_skip_scheduler_coordinate_mode=sigma",
            "++algo.velocity_skip_anchor_template=null",
        ])
        for key, value in PREDICTOR.items():
            if isinstance(value, bool):
                value = str(value).lower()
            elif isinstance(value, list):
                value = json.dumps(value, separators=(",", ":"))
            overrides.append(f"++algo.{key}={value}")
    spec = {
        "backbone": profile["backbone"],
        "historical_FULL946_identity": "unverified",
        "checkpoint": str(args.checkpoint.resolve()),
        "prompt_file": str(args.prompt_file.resolve()),
        "prompt_index": args.prompt_index, "prompt": lines[args.prompt_index].strip(),
        "seed": args.seed,
        "resolution_width_height": profile["resolution_width_height"],
        "frames": profile["frames"], "fps": profile["fps"],
        "scheduler": profile["scheduler"], "scheduler_updates": 50,
        "command": [sys.executable, str(RUNTIME / "src/text_to_video_full946_indexed.py"), *overrides],
    }
    if full50:
        spec.update({
            "mode": "full50", "implementation": "native Diffusers video pipeline without acceleration",
            "logical_nfe": 50, "exact_anchors": None,
            "expected_physical_calls": 100 if args.backbone == "wan" else 50,
            "prediction_coordinate": None, "curvature_normalization": None,
            "predictor": None, "residual_calibration": False,
            "state_feedback_environment": {},
        })
    else:
        spec.update({
            "implementation": "post-submission method-only driver from recovered adapters",
            "logical_nfe": args.budget, "exact_anchors": anchors,
            "expected_physical_calls": profile["budgets"][str(args.budget)].get(
                "expected_physical_dit_forwards",
                profile["budgets"][str(args.budget)].get("expected_physical_feature_calls")),
            "prediction_coordinate": profile["prediction_coordinate"],
            "curvature_normalization": profile["curvature_normalization"],
            "predictor": PREDICTOR, "state_feedback_environment": STATE_ENV,
        })
    return spec


def execute(args: argparse.Namespace, spec: dict) -> int:
    if args.gpu is None or args.gpu < 0:
        raise ValueError("--execute requires --gpu set to a verified idle device")
    if not (args.checkpoint / "model_index.json").is_file():
        raise ValueError("local checkpoint must contain model_index.json")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        raise ValueError("output directory must be new or empty")
    env = {k: v for k, v in os.environ.items() if not k.startswith("VELO_")}
    full50 = spec.get("mode") == "full50"
    if not full50:
        env.update(STATE_ENV)
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "DIFFUSERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": str(args.gpu),
                "PYTHONPATH": str(RUNTIME / "src"), "VELO_FIXED_SEED": "1"})
    if full50:
        env["VELO_FULL50_TRACE"] = "1"
    result = subprocess.run(spec["command"], cwd=RUNTIME, env=env, check=False)
    if result.returncode:
        return result.returncode
    sample_dir = args.output.resolve() / (f"full50_{args.backbone}_single" if full50
                                        else f"velof_{args.backbone}_nfe{args.budget}_single")
    videos = list(sample_dir.glob("*.mp4"))
    if len(videos) != 1 or not videos[0].with_suffix(".json").is_file():
        raise RuntimeError("expected exactly one video and matching metadata receipt")
    receipt = json.loads(videos[0].with_suffix(".json").read_text(encoding="utf-8"))
    if (receipt.get("prompt") != spec["prompt"] or receipt.get("seed") != args.seed
            or receipt.get("prompt_index") != args.prompt_index):
        raise RuntimeError("generated receipt does not match prompt, seed and index")
    if full50:
        if receipt.get("method") != "nocache" or receipt.get("velocity_skip"):
            raise RuntimeError("Full50 receipt indicates an accelerated method")
        if receipt.get("full50_scheduler_updates_actual") != 50:
            raise RuntimeError("Full50 receipt does not record 50 executed scheduler updates")
        if receipt.get("full50_physical_forward_calls_actual") != spec["expected_physical_calls"]:
            raise RuntimeError("Full50 receipt physical forward count is incorrect")
    else:
        if receipt.get("velocity_skip_actual_steps") != spec["exact_anchors"]:
            raise RuntimeError("generated receipt does not match the configured exact anchors")
        if receipt.get("actual_forward_count") is None:
            raise RuntimeError("generated receipt is missing physical forward count")
        total_calls = int(receipt["actual_forward_count"]) + int(receipt.get("actual_forward_count_uncond") or 0)
        if total_calls != spec["expected_physical_calls"]:
            raise RuntimeError(f"physical forward count {total_calls} != expected {spec['expected_physical_calls']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=sorted(PROFILES), required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--budget", type=int, choices=(9, 13), help="accelerated logical NFE")
    mode.add_argument("--full50", action="store_true", help="native, unaccelerated 50-step reference")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--prompt-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--execute", action="store_true", help="default prints a CPU-only execution plan")
    args = parser.parse_args()
    try:
        spec = plan(args)
        print(json.dumps(spec, indent=2, ensure_ascii=False))
        return execute(args, spec) if args.execute else 0
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
