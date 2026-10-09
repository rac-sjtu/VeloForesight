#!/usr/bin/env python3
"""Freeze 200 DrawBench Full50/image pairs using the existing prompt/seed manifest.

Templates must contain {index:04d}; for example
  /data/full50/{index:04d}/image.png
Every source image is SHA256 recorded. No image is generated or changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--backbone", choices=("FLUX", "SD35"), required=True)
    parser.add_argument("--reference-template", required=True)
    parser.add_argument("--prediction-template", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists; choose a new manifest path")
    if "{index:04d}" not in args.reference_template or "{index:04d}" not in args.prediction_template:
        parser.error("both templates need the exact {index:04d} placeholder")
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    prompts = freeze["prompts_in_original_order"]
    seeds = freeze["backbones"][args.backbone]["seed_per_occurrence"]
    if len(prompts) != 200 or len(seeds) != 200:
        raise ValueError("expected the frozen DrawBench200 prompt/seed population")
    pairs = []
    for index, (prompt, seed) in enumerate(zip(prompts, seeds)):
        reference = Path(args.reference_template.format(index=index)).resolve()
        prediction = Path(args.prediction_template.format(index=index)).resolve()
        if not reference.is_file() or not prediction.is_file():
            raise FileNotFoundError(f"missing pair index {index}: {reference}, {prediction}")
        reference_hash, prediction_hash = sha(reference), sha(prediction)
        stats_path = prediction.with_name("stats.json")
        if stats_path.is_file():
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            if stats.get("prompt") != prompt or int(stats.get("seed", -1)) != seed:
                raise ValueError(f"generation receipt prompt/seed mismatch: {stats_path}")
            if stats.get("image_sha256") != prediction_hash:
                raise ValueError(f"generation receipt image SHA256 mismatch: {stats_path}")
        pairs.append({"index": index, "prompt": prompt, "seed": seed,
                      "reference_image": str(reference), "prediction_image": str(prediction),
                      "reference_sha256": reference_hash, "prediction_sha256": prediction_hash})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(pairs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "pairs": len(pairs),
                      "freeze_sha256": sha(args.freeze), "pairs_sha256": sha(args.out),
                      "output": str(args.out.resolve())}))


if __name__ == "__main__":
    main()
