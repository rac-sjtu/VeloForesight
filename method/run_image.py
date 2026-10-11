#!/usr/bin/env python3
"""One-image offline VeloForesight entry for FLUX.1-dev and SD3.5 Large.

This release wrapper uses the recovered image predictor, without importing a
Spectrum, TaylorSeer, or VDE adapter. It is a post-submission runnable entry;
its identity with every historical DrawBench200 generation is unverified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = Path(__file__).resolve().parent / "runtime_image"
PROFILES = {"flux": "flux1_dev.json", "sd35": "sd35_large.json"}


def sample_prompt(args: argparse.Namespace) -> str:
    if args.prompt is not None:
        return args.prompt
    lines = args.prompt_file.read_text(encoding="utf-8").splitlines()
    if args.prompt_index < 0 or args.prompt_index >= len(lines):
        raise ValueError("prompt index is outside the prompt file")
    return lines[args.prompt_index].strip()


def plan(args: argparse.Namespace) -> dict:
    profile = json.loads((ROOT / "profiles" / PROFILES[args.backbone]).read_text(encoding="utf-8"))
    full50 = bool(getattr(args, "full50", False))
    if not full50:
        anchors = profile["budgets"][str(args.budget)]["exact_indices"]
        if len(anchors) != args.budget or anchors != sorted(set(anchors)) or anchors[0] != 0:
            raise ValueError("invalid image anchor schedule")
    prompt = sample_prompt(args)
    if not prompt:
        raise ValueError("selected prompt is blank")
    spec = {
        "backbone": profile["backbone"],
        "historical_DrawBench200_identity": "unverified",
        "checkpoint": str(args.checkpoint.resolve()),
        "expected_checkpoint_revision": profile["checkpoint_revision"],
        "prompt": prompt,
        "prompt_index": args.prompt_index,
        "seed": args.seed,
        "width_height": [args.width, args.height],
        "guidance_scale": args.guidance_scale,
        "scheduler": profile["scheduler"],
        "scheduler_updates": 50,
        "output": str(args.output.resolve()),
    }
    if full50:
        spec.update({
            "mode": "full50", "implementation": "native Diffusers pipeline without acceleration",
            "logical_nfe": 50, "exact_anchors": None,
            "prediction_coordinate": None, "curvature_normalization": None,
            "predictor": None, "residual_calibration": False, "state_feedback": False,
            "negative_prompt": None, "model_dtype": "bfloat16",
            "checkpoint_variant": "fp16" if args.backbone == "sd35" else None,
        })
    else:
        spec.update({
            "implementation": "post-submission image sprint core with standalone method interface",
            "logical_nfe": args.budget, "exact_anchors": anchors,
            "prediction_coordinate": "normalized scheduler sigma progress",
            "curvature_normalization": "mean interval of adjacent exact anchors",
        })
    return spec


def execute(args: argparse.Namespace, spec: dict) -> None:
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DIFFUSERS_OFFLINE"):
        if os.environ.get(name) != "1":
            raise RuntimeError(f"{name}=1 is required for offline execution")
    if args.gpu is None or args.gpu < 0:
        raise RuntimeError("--execute requires --gpu set to a verified idle device")
    if not (args.checkpoint / "model_index.json").is_file():
        raise RuntimeError("checkpoint must contain a local model_index.json")
    if args.output.exists():
        raise RuntimeError("output directory must be new; existing results are preserved")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from diffusers import DiffusionPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("requested CUDA GPU is unavailable")
    full50 = spec.get("mode") == "full50"
    if not full50:
        sys.path.insert(0, str(CORE_DIR))
        from image_ours_core_flux import FrozenCoreConfig, UnifiedFluxCore
    kwargs = {"torch_dtype": torch.bfloat16, "local_files_only": True, "use_safetensors": True}
    if args.backbone == "sd35":
        kwargs["variant"] = "fp16"
    pipe = DiffusionPipeline.from_pretrained(str(args.checkpoint.resolve()), **kwargs)
    expected_pipeline = "FluxPipeline" if args.backbone == "flux" else "StableDiffusion3Pipeline"
    if pipe.__class__.__name__ != expected_pipeline:
        raise RuntimeError(f"expected {expected_pipeline}, got {pipe.__class__.__name__}")
    if pipe.scheduler.__class__.__name__ != "FlowMatchEulerDiscreteScheduler":
        raise RuntimeError("image method requires FlowMatchEulerDiscreteScheduler")
    pipe.to("cuda:0")
    if not full50:
        core = UnifiedFluxCore(pipe, actual_steps=spec["exact_anchors"], total_steps=50,
                               config=FrozenCoreConfig())
        core.install()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    if full50:
        from full50_trace import Full50Trace
        with Full50Trace(pipe) as trace:
            start.record()
            image = pipe(spec["prompt"], height=args.height, width=args.width,
                         num_inference_steps=50, guidance_scale=args.guidance_scale,
                         generator=torch.Generator(device="cpu").manual_seed(args.seed)).images[0]
            end.record()
    else:
        start.record()
        image = pipe(spec["prompt"], height=args.height, width=args.width,
                     num_inference_steps=50, guidance_scale=args.guidance_scale,
                     generator=torch.Generator(device="cpu").manual_seed(args.seed)).images[0]
        end.record()
    torch.cuda.synchronize()
    elapsed = start.elapsed_time(end) / 1000.0
    if full50:
        trace.verify(50, 1)
    elif core.step != 50 or core.actual_forward_indices != spec["exact_anchors"]:
        raise RuntimeError("actual transformer forward trace differs from the frozen anchors")
    if image.size != (args.width, args.height):
        raise RuntimeError("generated image has the wrong dimensions")
    args.output.mkdir(parents=True, exist_ok=False)
    image_path = args.output / "image.png"
    image.save(image_path)
    if full50:
        spec.update({
            "actual_forward_indices": trace.forward_step_indices,
            "scheduler_updates_actual": trace.scheduler_updates,
            "logical_nfe_actual": trace.scheduler_updates,
            "physical_transformer_forward_calls": trace.physical_forward_calls,
            "predictor_calls": 0, "residual_calibration_calls": 0,
            "state_feedback_calls": 0,
            "generation_seconds_pipeline_only": elapsed,
            "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        })
    else:
        spec.update({
            "actual_forward_indices": core.actual_forward_indices,
            "physical_transformer_forward_calls": len(core.actual_forward_indices),
            "predictor_calls": core.sccv_predict_count,
            "state_feedback_calls": core.statecons_apply_count,
            "generation_seconds_pipeline_only": elapsed,
            "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            "core_manifest": core.manifest(),
            "trace": core.trace,
        })
    (args.output / "stats.json").write_text(json.dumps(spec, indent=2, default=str) + "\n", encoding="utf-8")
    if not full50:
        core.uninstall()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=sorted(PROFILES), required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--budget", type=int, choices=(10, 14), help="accelerated logical NFE")
    mode.add_argument("--full50", action="store_true", help="native, unaccelerated 50-step reference")
    parser.add_argument("--checkpoint", type=Path, required=True)
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt")
    prompts.add_argument("--prompt-file", type=Path)
    parser.add_argument("--prompt-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--execute", action="store_true", help="default prints a CPU-only execution plan")
    args = parser.parse_args()
    if args.guidance_scale is None:
        args.guidance_scale = 3.5 if args.backbone == "flux" else 7.0
    try:
        spec = plan(args)
        print(json.dumps(spec, indent=2, ensure_ascii=False))
        if args.execute:
            execute(args, spec)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
