#!/usr/bin/env python3
"""Offline Full50-paired video PSNR, SSIM and LPIPS from a frozen pair list.

Input JSON is a list of {index,prompt,seed,reference_video,prediction_video,
reference_sha256,prediction_sha256}. One occurrence produces one metric row.
The frame-wise metric formula follows the archived Hunyuan paired evaluator.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
from pathlib import Path


SIZES = {"wan": (81, 480, 832), "hunyuan": (61, 544, 960)}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def check_pairs(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows or len({r["index"] for r in rows}) != len(rows):
        raise ValueError("expected nonempty, unique-index pair list")
    for row in rows:
        if not isinstance(row["index"], int) or not isinstance(row["seed"], int) or not row["prompt"]:
            raise ValueError("each pair needs integer index/seed and a prompt")
        for stem in ("reference", "prediction"):
            video = Path(row[f"{stem}_video"])
            if not video.is_file() or sha(video) != row[f"{stem}_sha256"]:
                raise ValueError(f"missing or changed {stem} video for index {row['index']}")
    return sorted(rows, key=lambda row: row["index"])


def evaluate(reference: Path, prediction: Path, model, device, expected: tuple[int, int, int]):
    import cv2
    import numpy as np
    import torch
    from skimage.metrics import structural_similarity

    ref, pred = cv2.VideoCapture(str(reference)), cv2.VideoCapture(str(prediction))
    if not ref.isOpened() or not pred.isOpened():
        raise RuntimeError("video decoder failed")
    psnrs, ssims, perceptual, ref_batch, pred_batch = [], [], [], [], []

    def flush():
        if not ref_batch:
            return
        first = torch.from_numpy(np.stack(ref_batch)).permute(0, 3, 1, 2).float().to(device) / 127.5 - 1
        second = torch.from_numpy(np.stack(pred_batch)).permute(0, 3, 1, 2).float().to(device) / 127.5 - 1
        with torch.no_grad():
            perceptual.extend(map(float, model(first, second).flatten().cpu().numpy()))
        ref_batch.clear()
        pred_batch.clear()

    try:
        while True:
            ok_ref, a = ref.read()
            ok_pred, b = pred.read()
            if ok_ref != ok_pred:
                raise ValueError("reference and prediction have different frame counts")
            if not ok_ref:
                break
            if a.shape != b.shape or a.shape != (expected[1], expected[2], 3):
                raise ValueError("video frame size differs from backbone protocol")
            a, b = cv2.cvtColor(a, cv2.COLOR_BGR2RGB), cv2.cvtColor(b, cv2.COLOR_BGR2RGB)
            delta = a.astype(np.float64) - b.astype(np.float64)
            mse = float(np.mean(delta * delta))
            psnrs.append(100.0 if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse))
            ssims.append(float(structural_similarity(a, b, channel_axis=2, data_range=255)))
            ref_batch.append(a)
            pred_batch.append(b)
            if len(ref_batch) == 8:
                flush()
        flush()
    finally:
        ref.release()
        pred.release()
    if len(psnrs) != expected[0] or len(ssims) != expected[0] or len(perceptual) != expected[0]:
        raise ValueError("video does not contain the required number of valid frames")
    return {"PSNR": float(np.mean(psnrs)), "SSIM": float(np.mean(ssims)),
            "LPIPS": float(np.mean(perceptual)), "frames": len(psnrs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=sorted(SIZES), required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--torch-cache", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output directory must be new; existing results are preserved")
    rows = check_pairs(args.pairs)
    if not (args.torch_cache / "hub/checkpoints/alexnet-owt-7be5be79.pth").is_file():
        parser.error("cached LPIPS AlexNet weight is missing; offline evaluator will not download it")
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "TORCH_HOME": str(args.torch_cache.resolve()),
                       "CUDA_VISIBLE_DEVICES": str(args.gpu)})
    import lpips
    import torch
    if not torch.cuda.is_available():
        parser.error("selected CUDA GPU is unavailable")
    device = torch.device("cuda:0")
    model = lpips.LPIPS(net="alex").to(device).eval()
    results = []
    args.out.mkdir(parents=True, exist_ok=False)
    for row in rows:
        metrics = evaluate(Path(row["reference_video"]), Path(row["prediction_video"]),
                           model, device, SIZES[args.backbone])
        results.append({"index": row["index"], "prompt": row["prompt"],
                        "seed": row["seed"], "reference_sha256": row["reference_sha256"],
                        "prediction_sha256": row["prediction_sha256"], **metrics})
        print(f"PASS index={row['index']}", flush=True)
    with (args.out / "PER_VIDEO.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summary = {"status": "PASS", "backbone": args.backbone, "pairs": len(results),
               "pairs_manifest_sha256": sha(args.pairs),
               "aggregation": "arithmetic mean of per-video frame-mean metrics",
               "metric_formula_source": "archived Hunyuan provisional paired evaluator",
               **{key: statistics.mean(row[key] for row in results)
                  for key in ("PSNR", "SSIM", "LPIPS")}}
    (args.out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
