#!/usr/bin/env python3
"""CPU checks for the post-submission method entry points and frozen plans."""

from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> None:
    video = load(ROOT / "method/run_video.py", "release_video")
    image = load(ROOT / "method/run_image.py", "release_image")
    prompt_file = ROOT / "examples/one_prompt.txt"
    checkpoint = ROOT / "checkpoints/placeholder"
    schedules = {
        ("wan", 9): [0, 1, 2, 3, 4, 7, 15, 27, 42],
        ("wan", 13): [0, 1, 2, 3, 4, 6, 9, 12, 17, 23, 30, 38, 45],
        ("hunyuan", 9): [0, 1, 2, 3, 4, 8, 18, 32, 45],
        ("hunyuan", 13): [0, 1, 2, 3, 4, 6, 10, 15, 21, 28, 35, 42, 47],
    }
    for (backbone, budget), anchors in schedules.items():
        args = SimpleNamespace(backbone=backbone, budget=budget, checkpoint=checkpoint,
                               prompt_file=prompt_file, prompt_index=0, seed=42,
                               output=ROOT / "output/unused")
        plan = video.plan(args)
        assert plan["exact_anchors"] == anchors
        assert plan["scheduler_updates"] == 50
        assert plan["prompt"] == prompt_file.read_text(encoding="utf-8").strip()
        assert plan["expected_physical_calls"] == budget * (2 if backbone == "wan" else 1)
        command = " ".join(plan["command"])
        assert f"++algo.velocity_skip_time_parameterization={'scheduler' if backbone == 'wan' else 'step'}" in command
        assert "++algo.velocity_skip_predictor=sccv" in command
        assert "++algo.velocity_skip_actual_steps=" in command

    image_schedules = {
        10: [0, 1, 2, 3, 4, 6, 11, 19, 30, 44],
        14: [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 25, 31, 38, 46],
    }
    for backbone in ("flux", "sd35"):
        for budget, anchors in image_schedules.items():
            args = SimpleNamespace(backbone=backbone, budget=budget,
                                   checkpoint=checkpoint, prompt="A red fox", prompt_file=None,
                                   prompt_index=0, seed=42, width=1024, height=1024,
                                   guidance_scale=3.5 if backbone == "flux" else 7.0,
                                   output=ROOT / "output/unused")
            plan = image.plan(args)
            assert plan["exact_anchors"] == anchors
            assert plan["scheduler_updates"] == 50
            assert plan["prompt"] == "A red fox"

    original = load(ROOT / "method/frozen_video_20260902/src/cache_functions/cache_init.py",
                    "archived_cache_init")
    released = load(ROOT / "method/runtime_video/src/cache_functions/cache_init.py",
                    "release_cache_init")
    for mode in (None, "original", "Taylor"):
        obj = SimpleNamespace(mode=mode, num_steps=50, order=1)
        assert released.cache_init(obj) == original.cache_init(obj)

    driver = (ROOT / "method/runtime_video/src/text_to_video_full946_indexed.py").read_text(encoding="utf-8")
    assert "pipeline.transformer.velocity_skip_time_parameterization = str(" in driver
    assert "pipeline.transformer.velocity_skip_scheduler_coordinate_mode = str(" in driver
    pipeline = (ROOT / "method/runtime_video/src/pipelines/wan_pipeline.py").read_text(encoding="utf-8")
    assert 'coordinate_source != "sigma"' in pipeline
    core = (ROOT / "method/runtime_image/image_ours_core_flux.py").read_bytes()
    for backbone in ("flux", "sd35"):
        assert core == (ROOT / f"method/image_sprint_20260830/{backbone}/image_ours_core_flux.py").read_bytes()
    vbench = load(ROOT / "method/evaluate_vbench.py", "release_vbench")
    with tempfile.TemporaryDirectory() as temporary:
        out = Path(temporary)
        for dimension, (low, high, _) in vbench.QUALITY.items():
            folder = out / dimension
            folder.mkdir()
            result = folder / "result.json"
            result.write_text("{}\n", encoding="utf-8")
            (folder / "RECEIPT.json").write_text(json.dumps({
                "status": "PASS", "dimension": dimension,
                "aggregate": (low + high) / 2,
                "input_count": 2, "output_count": 2,
                "info_sha256": "same-frozen-info", "result_sha256": vbench.sha(result),
            }), encoding="utf-8")
        vbench.aggregate(SimpleNamespace(out=out))
        summary = json.loads((out / "QUALITY_SUMMARY.json").read_text(encoding="utf-8"))
        assert abs(summary["quality_percent"] - 50.0) < 1e-10
    print(json.dumps({"status": "PASS", "video_plans": 4, "image_plans": 4,
                      "cache_modes_compared": 3, "image_core_source_bytes_identical": True,
                      "vbench_quality_aggregate": "synthetic_pass",
                      "gpu_smoke": "not_run"}))


if __name__ == "__main__":
    main()
