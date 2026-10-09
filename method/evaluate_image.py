#!/usr/bin/env python3
"""Offline DrawBench-style Full50-paired image and prompt metrics.

Pairs JSON is a list of index, prompt, seed, reference_image,
prediction_image, reference_sha256, prediction_sha256 records. It may be one
sample for a smoke or 200 samples for DrawBench200. Never regenerates images.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_pairs(path: Path, expected: int) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != expected or len({r["index"] for r in rows}) != expected:
        raise ValueError(f"expected {expected} unique indexed pairs")
    for row in rows:
        if not isinstance(row["index"], int) or not isinstance(row["seed"], int) or not row["prompt"]:
            raise ValueError("every pair needs integer index/seed and a prompt")
        for stem in ("reference", "prediction"):
            picture = Path(row[f"{stem}_image"])
            if not picture.is_file() or sha(picture) != row[f"{stem}_sha256"]:
                raise ValueError(f"missing or changed {stem} image for index {row['index']}")
    return sorted(rows, key=lambda row: row["index"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=200)
    parser.add_argument("--torch-cache", type=Path, required=True)
    parser.add_argument("--hf-cache", type=Path, help="local Hugging Face cache containing bert-base-uncased")
    parser.add_argument("--imagereward-weights", type=Path, required=True)
    parser.add_argument("--imagereward-config", type=Path, required=True)
    parser.add_argument("--clip-weights", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output directory must be new; existing results are preserved")
    rows = check_pairs(args.pairs, args.expected_count)
    hf_cache = args.hf_cache or (Path(os.environ["HF_HOME"]) if os.environ.get("HF_HOME") else None)
    if hf_cache is None or not (hf_cache / "hub/models--bert-base-uncased").is_dir():
        parser.error("local bert-base-uncased cache is missing; set --hf-cache or HF_HOME")
    required = (args.imagereward_weights, args.imagereward_config, args.clip_weights,
                args.torch_cache / "hub/checkpoints/alexnet-owt-7be5be79.pth")
    if any(not path.is_file() for path in required):
        parser.error("one or more explicitly required local evaluation models are missing")
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "HF_HOME": str(hf_cache.resolve()),
                       "TORCH_HOME": str(args.torch_cache.resolve()),
                       "CUDA_VISIBLE_DEVICES": str(args.gpu)})
    import clip
    import ImageReward
    import lpips
    import numpy as np
    import torch
    from PIL import Image
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    if not torch.cuda.is_available():
        parser.error("selected CUDA GPU is unavailable")
    device = "cuda:0"
    lpips_model = lpips.LPIPS(net="alex").to(device).eval()
    reward_model = ImageReward.load(str(args.imagereward_weights), device=device,
                                    med_config=str(args.imagereward_config))
    clip_model, preprocess = clip.load(str(args.clip_weights), device=device, jit=False)
    clip_model.eval()
    evaluated = []
    for row in rows:
        reference = np.asarray(Image.open(row["reference_image"]).convert("RGB"), dtype=np.float32) / 255
        prediction_pil = Image.open(row["prediction_image"]).convert("RGB")
        prediction = np.asarray(prediction_pil, dtype=np.float32) / 255
        if reference.shape != prediction.shape or reference.ndim != 3:
            raise ValueError(f"paired image shape mismatch for index {row['index']}")
        reference_t = torch.from_numpy(reference).permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1
        prediction_t = torch.from_numpy(prediction).permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1
        with torch.no_grad():
            perceptual = float(lpips_model(reference_t, prediction_t).item())
            text = clip.tokenize([row["prompt"]], truncate=True).to(device)
            text_embedding = clip_model.encode_text(text).float()
            image_embedding = clip_model.encode_image(
                preprocess(prediction_pil).unsqueeze(0).to(device)).float()
            text_embedding /= text_embedding.norm(dim=-1, keepdim=True)
            image_embedding /= image_embedding.norm(dim=-1, keepdim=True)
            clip_display = float((text_embedding * image_embedding).sum().item() * 100)
        evaluated.append({"index": row["index"], "prompt": row["prompt"],
                          "seed": row["seed"], "reference_sha256": row["reference_sha256"],
                          "prediction_sha256": row["prediction_sha256"],
                          "PSNR": float(peak_signal_noise_ratio(reference, prediction, data_range=1.0)),
                          "SSIM": float(structural_similarity(reference, prediction, data_range=1.0,
                                                                channel_axis=2)),
                          "LPIPS": perceptual,
                          "ImageReward": float(reward_model.score(row["prompt"], row["prediction_image"])),
                          "CLIPScore100Cosine": clip_display})
        print(f"PASS index={row['index']}", flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "PER_IMAGE.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(evaluated[0]))
        writer.writeheader()
        writer.writerows(evaluated)
    summary = {"status": "PASS", "pairs": len(evaluated),
               "pairs_manifest_sha256": sha(args.pairs),
               "aggregation": "equal-weight arithmetic mean over paired image occurrences",
               "clip_display_formula": "100 * cosine(normalized image embedding, normalized prompt embedding)",
               "models": {"lpips": "AlexNet", "imagereward": "ImageReward v1.0",
                          "clip": "OpenAI CLIP ViT-L/14"},
               "model_hashes": {"imagereward": sha(args.imagereward_weights),
                                "clip": sha(args.clip_weights)},
               **{key: statistics.mean(row[key] for row in evaluated)
                  for key in ("PSNR", "SSIM", "LPIPS", "ImageReward", "CLIPScore100Cosine")}}
    (args.out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
