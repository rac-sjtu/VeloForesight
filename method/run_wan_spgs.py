#!/usr/bin/env python3
"""One-prompt offline replay of the recovered, executed Wan SPGS NFE9/13 arm.

The frozen FULL946 shell command is preserved separately. This wrapper changes
only the population size, output name, and local paths for a safe smoke.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent / "frozen_video_20260902"
SRC = ROOT / "src"
MANIFEST = ROOT / "provenance" / "SPGS_SCHEDULES_PREQUALITY.json"
EXPECTED = {
    SRC / "text_to_video_full946_indexed.py": "a9204acfc1d772c6f3e4ebdcbae32d8868ba7e882ada2df0d1c87d495087135e",
    SRC / "pipelines" / "wan_pipeline.py": "92b8e4521f5a71ca03b6c164c69681cfbbe61cc3b08265d964a768b84b27c075",
    SRC / "pipelines" / "wan_forward.py": "d66dd0c5f87dbac012493ffd368c4c81e9c0671cadb46ffa6240379f826e60da",
    MANIFEST: "1c64ba5f1f28bf4bfc83132a4d0a8e449398911a17dfec0312eb5eca6c2efe93",
}
COMMON = [
    "model=wan14b", "algo=velocity_sccv_sf_9f_late", "algo.w=1.0",
    "algo.m=4", "algo.lam=0.1", "window_size=1", "flex_window=False",
    "num_inference_steps=50", "warmup_steps=5", "seed=42",
    "++algo.velocity_skip_predictor=sccv", "++algo.velocity_skip_blend=0.30",
    "++algo.velocity_skip_history=3",
    "++algo.velocity_skip_forecast_clip_ratio=0.12",
    "++algo.velocity_skip_forecast_low_freq_ratio=1.0",
    "++algo.velocity_skip_curvature_gain=0.35",
    "++algo.velocity_skip_curvature_clip_ratio=0.012",
    "++algo.velocity_skip_curvature_decay=12.0",
    "++algo.velocity_skip_clip_ratio=0.018",
    "++algo.velocity_skip_residual_gain=0.28",
    "++algo.velocity_skip_residual_beta=0.82",
    "++algo.velocity_skip_decay=8.0",
    "++algo.velocity_skip_low_freq_ratio=1.0",
    "++algo.velocity_skip_min_alignment=-0.05",
    "++algo.velocity_skip_detail_feedback=false",
    "++algo.velocity_skip_dynamic_anchor_steps=[]",
    "++algo.velocity_skip_time_parameterization=step",
    "++algo.velocity_skip_anchor_template=null",
    "++algo.velocity_skip_strict_nfe=true",
]


def plan(args: argparse.Namespace) -> dict:
    for path, expected in EXPECTED.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Frozen source mismatch: {path}")
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    anchors = data["backbones"]["wan"]["schedules"][str(args.budget)]["final_schedule"]
    if len(anchors) != args.budget or anchors != sorted(set(anchors)):
        raise RuntimeError("Invalid frozen anchor list")
    experiment = f"wan_spgs_nfe{args.budget}_smoke"
    command = [
        sys.executable, str(SRC / "text_to_video_full946_indexed.py"),
        f"model.model_path={args.checkpoint.resolve()}", *COMMON,
        "++algo.velocity_skip_actual_steps=" + json.dumps(anchors, separators=(",", ":")),
        f"exp_name={experiment}", "ngpu=1", "total_prompt_num=1",
        f"+prompt_start={args.prompt_index}",
        f"output_base_path={args.output.resolve()}",
        f"prompt_file={args.prompts.resolve()}", "+vbench_repeat=1",
        "+vbench_naming=False", "+skip_existing=True",
    ]
    return {
        "identity": "executed Wan SPGS FULL946 code; one-prompt smoke subset",
        "coordinate": "sampling step (explicit original launch override)",
        "budget": args.budget, "anchors": anchors, "command": command,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=(9, 13), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-index", type=int, default=0)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.prompt_index < 0:
        parser.error("--prompt-index must be nonnegative")
    spec = plan(args)
    print(json.dumps(spec, indent=2, ensure_ascii=False))
    if not args.execute:
        return 0
    if args.gpu is None or args.gpu < 0:
        parser.error("--execute requires a verified idle GPU index")
    if not (args.checkpoint / "model_index.json").is_file():
        parser.error("local checkpoint is missing model_index.json")
    if not args.prompts.is_file():
        parser.error("prompt file is missing")
    lines = args.prompts.read_text(encoding="utf-8").splitlines()
    if args.prompt_index >= len(lines) or not lines[args.prompt_index].strip():
        parser.error("selected prompt is missing or blank")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("output directory must be new or empty")
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("VELO_")}
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "DIFFUSERS_OFFLINE": "1", "VELO_FIXED_SEED": "1",
                "CUDA_VISIBLE_DEVICES": str(args.gpu), "PYTHONPATH": str(SRC)})
    env.update({
        "VELO_STATECONS_ENABLE": "1", "VELO_STATECONS_MODE": "linear",
        "VELO_STATECONS_STRENGTH": "0.35", "VELO_STATECONS_CLIP": "0.05",
        "VELO_STATECONS_CGA_ENABLE": "1", "VELO_CGA_BOOST": "0.45",
        "VELO_CGA_DROP": "0.35", "VELO_CGA_MIN_GAIN": "0.65",
        "VELO_CGA_MAX_GAIN": "1.40", "VELO_CGA_MAX_REL": "0.065",
        "VELO_CGA_TRACE": "0", "VELO_NARROW_RAVR_ENABLE": "0",
        "VELO_TMR_ENABLE": "0", "VELO_TMR_TRACE_ENABLE": "0",
        "VELO_HTS_ENABLE": "0", "VELO_HTR_ENABLE": "0",
        "VELO_CGA_BYPASS_MOTION": "0", "VELO_UNIFIED_ANCHOR_SCHEDULE": "0",
        "VELO_UNIFIED_BASE_MOTION_ADAPTER": "0",
        "VELO_CGA_GAP_AWARE": "0", "VELO_CGA_BOOST_ATTEN_ENABLE": "0",
        "VELO_CGA_TAIL_AWARE": "0", "VELO_VASHRINK_ENABLE": "0",
        "VELO_CAST_ENABLE": "0", "VELO_SIAC_ENABLE": "0",
        "VELO_TCTR_ENABLE": "0", "VELO_PSTR_ENABLE": "0",
        "VELO_AGTMR_ENABLE": "0", "VELO_SEGTMR_ENABLE": "0",
    })
    result = subprocess.run(spec["command"], cwd=ROOT, env=env, check=False)
    if result.returncode:
        return result.returncode
    sample = args.output.resolve() / f"wan_spgs_nfe{args.budget}_smoke"
    videos = list(sample.glob("*.mp4"))
    if len(videos) != 1 or not videos[0].with_suffix(".json").is_file():
        print("expected exactly one video/metadata pair", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
