#!/usr/bin/env python3
"""Run one saved VBench Quality dimension or aggregate seven saved dimensions.

The scorer delegates to a supplied local VBench checkout and cached weights.
It never generates videos or downloads models. Input is a frozen VBench
full-info JSON with existing video paths; output must be a new directory.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path


QUALITY = {
    "subject_consistency": (0.1462, 1.0, 1.0),
    "background_consistency": (0.2615, 1.0, 1.0),
    "temporal_flickering": (0.6293, 1.0, 1.0),
    "motion_smoothness": (0.7060, 0.9975, 1.0),
    "dynamic_degree": (0.0, 1.0, 0.5),
    "aesthetic_quality": (0.0, 1.0, 1.0),
    "imaging_quality": (0.0, 1.0, 1.0),
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_new(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    if temporary.exists():
        raise FileExistsError(temporary)
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.rename(path)


def expected_paths(info: Path, dimension: str) -> list[str]:
    rows = json.loads(info.read_text(encoding="utf-8"))
    paths = []
    for row in rows:
        if dimension not in row.get("dimension", []):
            continue
        video_list = row.get("video_list")
        if not isinstance(video_list, list) or len(video_list) != 1:
            raise ValueError("each selected occurrence must have exactly one video")
        path = Path(video_list[0])
        if not path.is_file():
            raise FileNotFoundError(path)
        paths.append(str(path))
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("empty or duplicate VBench input population")
    return paths


def score(args: argparse.Namespace) -> None:
    dimension = args.dimension
    expected = expected_paths(args.info, dimension)
    if args.gpu is None or args.gpu < 0:
        raise ValueError("--gpu must name a verified idle GPU")
    if not (args.vbench_root / "vbench" / f"{dimension}.py").is_file():
        raise FileNotFoundError("supplied local VBench source is incomplete")
    if not args.cache_root.is_dir():
        raise FileNotFoundError("supplied offline VBench cache is missing")
    out = args.out / dimension
    if out.exists():
        raise FileExistsError(f"existing dimension output is preserved: {out}")
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "DIFFUSERS_OFFLINE": "1", "VBENCH_CACHE_DIR": str(args.cache_root.resolve()),
                       "CUDA_VISIBLE_DEVICES": str(args.gpu)})
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("selected CUDA GPU is unavailable")
    sys.path.insert(0, str(args.vbench_root.resolve()))
    from vbench.utils import init_submodules
    start = time.time()
    submodule = init_submodules([dimension], local=True, read_frame=False)[dimension]
    module = importlib.import_module(f"vbench.{dimension}")
    result = getattr(module, f"compute_{dimension}")(
        str(args.info.resolve()), torch.device("cuda:0"), submodule,
        imaging_quality_preprocessing_mode="longer")
    if not isinstance(result, (tuple, list)) or len(result) < 2:
        raise RuntimeError("unexpected VBench result shape")
    actual = [item["video_path"] for item in result[1]]
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise RuntimeError("VBench result paths do not match the frozen input population")
    aggregate = float(result[0])
    if not math.isfinite(aggregate):
        raise RuntimeError("non-finite VBench aggregate")
    save_new(out / "result.json", {dimension: result})
    save_new(out / "RECEIPT.json", {
        "status": "PASS", "dimension": dimension, "aggregate": aggregate,
        "input_count": len(expected), "output_count": len(actual),
        "info_sha256": sha(args.info), "result_sha256": sha(out / "result.json"),
        "source_module_sha256": sha(Path(module.__file__)),
        "elapsed_seconds": time.time() - start, "visible_gpu": args.gpu,
    })
    print(json.dumps({"status": "PASS", "dimension": dimension, "count": len(actual),
                      "aggregate": aggregate}))


def aggregate(args: argparse.Namespace) -> None:
    values, counts, info_hashes = {}, {}, set()
    for dimension in QUALITY:
        folder = args.out / dimension
        receipt = json.loads((folder / "RECEIPT.json").read_text(encoding="utf-8"))
        if receipt.get("status") != "PASS" or receipt.get("dimension") != dimension:
            raise ValueError(f"invalid receipt for {dimension}")
        if receipt["result_sha256"] != sha(folder / "result.json"):
            raise ValueError(f"result changed for {dimension}")
        values[dimension] = float(receipt["aggregate"])
        counts[dimension] = int(receipt["input_count"])
        if counts[dimension] != int(receipt["output_count"]):
            raise ValueError(f"input/output population mismatch for {dimension}")
        info_hashes.add(receipt["info_sha256"])
    if len(info_hashes) != 1:
        raise ValueError("dimensions were evaluated against different info files")
    weighted = sum(((values[k] - low) / (high - low)) * weight
                   for k, (low, high, weight) in QUALITY.items())
    quality = 100.0 * weighted / sum(item[2] for item in QUALITY.values())
    summary = {"status": "PASS", "formula": "official seven-dimension normalized Quality (%)",
               "quality_percent": quality, "raw_dimensions": values,
               "population_by_dimension": counts, "info_sha256": next(iter(info_hashes)),
               "normalization": QUALITY}
    save_new(args.out / "QUALITY_SUMMARY.json", summary)
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    scoring = sub.add_parser("score-dimension")
    scoring.add_argument("--info", type=Path, required=True)
    scoring.add_argument("--vbench-root", type=Path, required=True)
    scoring.add_argument("--cache-root", type=Path, required=True)
    scoring.add_argument("--dimension", choices=sorted(QUALITY), required=True)
    scoring.add_argument("--gpu", type=int, required=True)
    scoring.add_argument("--out", type=Path, required=True)
    pooling = sub.add_parser("aggregate")
    pooling.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    score(args) if args.action == "score-dimension" else aggregate(args)


if __name__ == "__main__":
    main()
