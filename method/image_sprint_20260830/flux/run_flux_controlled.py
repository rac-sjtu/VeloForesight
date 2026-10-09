#!/usr/bin/env python3
"""Controlled FLUX runner for reference, Spectrum, and frozen Ours.

This runner is intentionally independent of Hydra's prompt-derived output
names.  It consumes explicit ``canonical_index<TAB>prompt`` shards, records
actual transformer forwards, and enforces the pinned/offline protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import torch
from diffusers import DiffusionPipeline

from image_ours_core_flux import FrozenCoreConfig, UnifiedFluxCore


SCHEDULES = {
    10: [0, 1, 2, 3, 4, 6, 11, 19, 30, 44],
    14: [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 25, 31, 38, 46],
    50: list(range(50)),
}
REQUIRED_OFFLINE = (
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "DIFFUSERS_OFFLINE",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_prompt_shard(path: Path) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    for line_no, raw in enumerate(path.read_text().splitlines(), start=1):
        if not raw:
            continue
        try:
            index_text, prompt = raw.split("\t", 1)
            index = int(index_text)
        except Exception as exc:
            raise RuntimeError(f"Invalid prompt shard line {line_no}: {raw!r}") from exc
        rows.append((index, prompt))
    if not rows or len({index for index, _ in rows}) != len(rows):
        raise RuntimeError("Prompt shard is empty or contains duplicate indices.")
    return rows


def install_reference_counter(transformer: Any) -> Any:
    original_forward = transformer.forward

    def tracked_forward(_transformer: Any, *args: Any, **kwargs: Any) -> Any:
        step = int(_transformer.sprint_step)
        result = original_forward(*args, **kwargs)
        _transformer.sprint_actual_forward_indices.append(step)
        _transformer.sprint_step += 1
        return result

    transformer.forward = types.MethodType(tracked_forward, transformer)
    return original_forward


def install_spectrum(
    transformer: Any,
    spectrum_source: Path,
    nfe: int,
) -> Any:
    sys.path.insert(0, str(spectrum_source / "src"))
    from pipelines.flux_forward import our_flux_forward
    from utils import set_lam, set_m, set_method, set_w

    set_method("spectrum")
    set_w(0.5)
    set_lam(0.1)
    set_m(4)

    flex_window = {14: 0.75, 10: 3.0}[nfe]
    transformer.flex_w = False
    transformer.cnt = 0
    transformer.num_consecutive_cached_steps = 0
    transformer.num_steps = 50
    transformer.warmup_steps = 5
    transformer.window_size = 2
    transformer.curr_ws = 2
    transformer.flex_window = flex_window
    original_forward = transformer.forward

    def tracked_spectrum_forward(
        _transformer: Any, *args: Any, **kwargs: Any
    ) -> Any:
        before = int(_transformer.actual_forward_counter)
        step = int(_transformer.sprint_step)
        result = our_flux_forward(_transformer, *args, **kwargs)
        after = int(_transformer.actual_forward_counter)
        if after == before + 1:
            _transformer.sprint_actual_forward_indices.append(step)
        elif after != before:
            raise RuntimeError(
                f"Unexpected Spectrum forward-counter transition {before}->{after}."
            )
        _transformer.sprint_step += 1
        return result

    transformer.forward = types.MethodType(tracked_spectrum_forward, transformer)
    return original_forward


def reset_tracking(transformer: Any) -> None:
    transformer.sprint_step = 0
    transformer.sprint_actual_forward_indices = []
    transformer.actual_forward_counter = 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("reference", "spectrum", "ours"), required=True)
    parser.add_argument("--nfe", type=int, choices=(10, 14, 50), required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--spectrum-source", type=Path, required=True)
    parser.add_argument("--prompt-shard", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    args = parser.parse_args()

    if any(os.environ.get(key) != "1" for key in REQUIRED_OFFLINE):
        raise RuntimeError("All three offline environment flags must equal 1.")
    if args.mode == "reference" and args.nfe != 50:
        raise RuntimeError("Reference mode requires NFE50.")
    if args.mode != "reference" and args.nfe not in (10, 14):
        raise RuntimeError("Accelerated modes require NFE10 or NFE14.")
    if not args.model_path.is_dir():
        raise RuntimeError(f"Missing local model directory: {args.model_path}")
    if not (args.model_path / "model_index.json").is_file():
        raise RuntimeError("Pinned model directory has no model_index.json.")
    if not (args.spectrum_source / "src/pipelines/flux_forward.py").is_file():
        raise RuntimeError("Spectrum source snapshot is incomplete.")

    prompts = read_prompt_shard(args.prompt_shard)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    pipe = DiffusionPipeline.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        use_safetensors=True,
    )
    if pipe.scheduler.__class__.__name__ != "FlowMatchEulerDiscreteScheduler":
        raise RuntimeError(
            f"Expected FlowMatchEulerDiscreteScheduler, got {pipe.scheduler.__class__.__name__}."
        )
    pipe.to("cuda:0")

    core: UnifiedFluxCore | None = None
    if args.mode == "reference":
        original_forward = install_reference_counter(pipe.transformer)
    elif args.mode == "spectrum":
        original_forward = install_spectrum(
            pipe.transformer, args.spectrum_source, args.nfe
        )
    else:
        original_forward = pipe.transformer.forward
        core = UnifiedFluxCore(
            pipe,
            actual_steps=SCHEDULES[args.nfe],
            total_steps=50,
            config=FrozenCoreConfig(),
        )
        core.install()

    for canonical_index, prompt in prompts:
        if core is not None:
            core.reset()
        else:
            reset_tracking(pipe.transformer)

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        image = pipe(
            prompt,
            height=args.height,
            width=args.width,
            num_inference_steps=50,
            guidance_scale=args.guidance_scale,
            generator=torch.Generator().manual_seed(args.seed),
        ).images[0]
        end.record()
        torch.cuda.synchronize()
        elapsed = start.elapsed_time(end) * 1e-3

        if core is not None:
            calls = int(core.step)
            actual_indices = list(core.actual_forward_indices)
            method_manifest = core.manifest()
            trace = core.trace
            sccv_predict_count = core.sccv_predict_count
            statecons_apply_count = core.statecons_apply_count
            cga_apply_count = core.cga_apply_count
        else:
            calls = int(pipe.transformer.sprint_step)
            actual_indices = list(pipe.transformer.sprint_actual_forward_indices)
            method_manifest = None
            trace = None
            sccv_predict_count = 0
            statecons_apply_count = 0
            cga_apply_count = 0

        expected = SCHEDULES[args.nfe]
        if calls != 50:
            raise RuntimeError(f"Expected 50 transformer calls, got {calls}.")
        if actual_indices != expected:
            raise RuntimeError(
                f"Actual forward schedule mismatch: {actual_indices} != {expected}"
            )

        sample_dir = args.output_dir / f"{canonical_index:04d}"
        sample_dir.mkdir(parents=True, exist_ok=False)
        image_path = sample_dir / "image.png"
        image.save(image_path)
        stats = {
            "schema_version": 1,
            "mode": args.mode,
            "nfe": args.nfe,
            "prompt": prompt,
            "canonical_prompt_index": canonical_index,
            "seed": args.seed,
            "height": args.height,
            "width": args.width,
            "guidance_scale": args.guidance_scale,
            "num_inference_steps": 50,
            "scheduler_class": pipe.scheduler.__class__.__name__,
            "scheduler_config": dict(pipe.scheduler.config),
            "model_path": str(args.model_path),
            "model_revision": args.model_revision,
            "image_sha256": sha256_file(image_path),
            "runtime_seconds": elapsed,
            "actual_forward_count": len(actual_indices),
            "actual_forward_indices": actual_indices,
            "method_manifest": method_manifest,
            "spectrum_parameters": (
                {
                    "w": 0.5,
                    "lam": 0.1,
                    "m": 4,
                    "warmup_steps": 5,
                    "window_size": 2,
                    "flex_window": {14: 0.75, 10: 3.0}[args.nfe],
                }
                if args.mode == "spectrum"
                else None
            ),
            "sccv_predict_count": sccv_predict_count,
            "statecons_apply_count": statecons_apply_count,
            "cga_apply_count": cga_apply_count,
            "trace": trace,
            "offline_environment": {
                key: os.environ.get(key) for key in REQUIRED_OFFLINE
            },
        }
        (sample_dir / "stats.json").write_text(
            json.dumps(stats, indent=2, default=str) + "\n"
        )
        print(
            json.dumps(
                {
                    "sample": str(sample_dir),
                    "mode": args.mode,
                    "nfe": args.nfe,
                    "canonical_prompt_index": canonical_index,
                    "runtime_seconds": elapsed,
                    "actual_forward_indices": actual_indices,
                }
            ),
            flush=True,
        )

    pipe.transformer.forward = original_forward


if __name__ == "__main__":
    main()
