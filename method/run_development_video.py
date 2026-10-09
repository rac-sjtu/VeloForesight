#!/usr/bin/env python3
"""Run one offline Wan/Hunyuan smoke from the unverified development snapshot.

This is an executable inspection aid, not the FULL946 production entry point.
Without --execute it prints the exact subprocess plan and touches no model.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "method" / "development_snapshot"
PROFILES = {"wan": "wan2_1_14b.json", "hunyuan": "hunyuanvideo.json"}
MODELS = {"wan": "wan14b", "hunyuan": "hunyuan"}
STATE_ENV = {
    "VELO_STATECONS_ENABLE": "1",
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


def build_plan(backbone: str, budget: int, checkpoint: Path, prompts: Path,
               output: Path, prompt_index: int, python: str) -> dict:
    profile = json.loads((ROOT / "profiles" / PROFILES[backbone]).read_text(encoding="utf-8"))
    anchors = profile["budgets"][str(budget)]["exact_indices"]
    if len(anchors) != budget or anchors != sorted(set(anchors)) or anchors[0] != 0:
        raise ValueError("Invalid exact-anchor profile")
    if profile["scheduler_updates"] != 50:
        raise ValueError("This candidate entry requires the saved 50-step grid")
    command = [
        python, str(SNAPSHOT / "src" / "text_to_video_full946_indexed.py"),
        "algo=velocity_sccv_sf_9f_late", f"model={MODELS[backbone]}",
        f"model.model_path={checkpoint.resolve()}",
        f"prompt_file={prompts.resolve()}",
        f"output_base_path={output.resolve()}",
        f"exp_name=development_{backbone}_nfe{budget}_smoke",
        "num_inference_steps=50", "ngpu=1", "total_prompt_num=1",
        f"+prompt_start={prompt_index}", "seed=42", "+vbench_repeat=1",
        f"algo.velocity_skip_actual_steps={json.dumps(anchors, separators=(',', ':'))}",
    ]
    return {
        "identity": "unverified development candidate; not a paper-result reproduction",
        "backbone": backbone,
        "logical_nfe": budget,
        "exact_indices": anchors,
        "prediction_coordinate_reported": profile["prediction_coordinate"],
        "curvature_normalization_reported": profile["curvature_normalization"],
        "state_feedback_environment": STATE_ENV,
        "command": command,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=sorted(PROFILES), required=True)
    parser.add_argument("--budget", type=int, choices=(9, 13), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-index", type=int, default=0)
    parser.add_argument("--gpu", type=int, help="Physical GPU index; required with --execute")
    parser.add_argument("--execute", action="store_true", help="Run one candidate smoke; default only prints the plan")
    args = parser.parse_args()
    if args.prompt_index < 0:
        parser.error("--prompt-index must be nonnegative")
    plan = build_plan(args.backbone, args.budget, args.checkpoint,
                      args.prompts, args.output, args.prompt_index, sys.executable)
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    if not args.execute:
        return 0
    if args.gpu is None or args.gpu < 0:
        parser.error("--execute requires a nonnegative --gpu index verified idle by the operator")
    if not args.checkpoint.is_dir():
        parser.error(f"local checkpoint directory does not exist: {args.checkpoint}")
    if not (args.checkpoint / "model_index.json").is_file():
        parser.error(f"local Diffusers checkpoint lacks model_index.json: {args.checkpoint}")
    if not args.prompts.is_file():
        parser.error(f"local prompt file does not exist: {args.prompts}")
    missing_packages = [name for name in ("torch", "diffusers", "hydra", "omegaconf")
                        if importlib.util.find_spec(name) is None]
    if missing_packages:
        parser.error("candidate runtime packages are missing: " + ", ".join(missing_packages))
    lines = args.prompts.read_text(encoding="utf-8").splitlines()
    if args.prompt_index >= len(lines) or not lines[args.prompt_index].strip():
        parser.error("selected prompt is missing or blank")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("output directory must be new or empty; existing outputs are never overwritten")
    env = os.environ.copy()
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "DIFFUSERS_OFFLINE": "1", "VELO_FIXED_SEED": "1",
                "PYTHONPATH": str(SNAPSHOT / "src"),
                "CUDA_VISIBLE_DEVICES": str(args.gpu)})
    env.update(STATE_ENV)
    result = subprocess.call(plan["command"], cwd=SNAPSHOT, env=env)
    if result:
        return result
    # The archived launcher joins child processes without propagating their
    # exit codes. Require the one requested video/receipt pair before success.
    sample_dir = args.output.resolve() / f"development_{args.backbone}_nfe{args.budget}_smoke"
    videos = list(sample_dir.glob("*.mp4"))
    if len(videos) != 1 or not videos[0].with_suffix(".json").is_file():
        print("candidate smoke did not produce exactly one video/metadata pair", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
