#!/usr/bin/env python3
"""Rebuild the archived eight-row DrawBench200 baseline table from saved records.

This is a CPU-only aggregation. It does not decode images or run model scoring.
Image hashes are cross-checked between the original generation receipts and the
saved fidelity/semantic rows; the original image bytes remain on host 24928.
"""

import argparse
import csv
import hashlib
import json
import math
import statistics
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence" / "image_baselines"
SOURCE = ROOT / "baselines" / "image_drawbench200"
ARMS = {
    "taylor_n4": ("TaylorSeer_N4", 16, "TaylorSeer N4/O1/W5"),
    "taylor_n6": ("TaylorSeer_N6", 12, "TaylorSeer N6/O1/W5"),
    "vde_nfe14": ("VDE_VF_anchor_NFE14", 14, "VDE-core + VF image anchors NFE14"),
    "vde_nfe10": ("VDE_VF_anchor_NFE10", 10, "VDE-core + VF image anchors NFE10"),
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    keyed = {int(row["canonical_prompt_index"]): row for row in rows}
    if len(rows) != 200 or len(keyed) != 200 or set(keyed) != set(range(200)):
        raise ValueError(f"Expected 200 unique canonical prompt indices: {path}")
    return keyed


def check_mean(rows, key, expected):
    observed = statistics.mean(float(row[key]) for row in rows.values())
    if not math.isclose(observed, expected, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{key}: mean {observed} differs from archived {expected}")
    return observed


def rebuild(out):
    freeze_bytes = (SOURCE / "FREEZE.json").read_bytes()
    freeze = json.loads(freeze_bytes)
    archived = json.loads((EVIDENCE / "SUMMARY.json").read_text(encoding="utf-8"))
    freeze_hash = hashlib.sha256(freeze_bytes).hexdigest()
    if archived["status"] != "PASS" or freeze_hash != archived["freeze_sha256"]:
        raise ValueError("Frozen manifest does not match the archived summary")

    by_key = {(row["Backbone"], row["Method"]): row for row in archived["rows"]}
    if len(by_key) != 8:
        raise ValueError("Archived image table must contain exactly eight arms")
    tar_path = EVIDENCE / "velof_image_stats_24928.tar.gz"
    results = []
    with tarfile.open(tar_path, "r:gz") as bundle:
        members = [m for m in bundle.getmembers() if m.name.endswith("/stats.json")]
        if len(members) != 1600 or len({m.name for m in members}) != 1600:
            raise ValueError("Expected 1600 unique original generation receipts")
        for backbone in ("FLUX", "SD35"):
            bench_path = EVIDENCE / "runtime_receipts" / "BENCHMARK" / backbone / "MATCHED_10X3.json"
            bench = json.loads(bench_path.read_text(encoding="utf-8"))
            if bench["status"] != "PASS" or bench["freeze_sha256"] != freeze_hash:
                raise ValueError(f"Invalid matched timing: {bench_path}")
            full = bench["summary"]["full50"]
            if full["sample_count"] != 30 or full["paired_indices"] != list(range(10)):
                raise ValueError(f"Full50 timing is not first10 x 3: {bench_path}")
            for arm, (folder, refreshes, label) in ARMS.items():
                fid_path = EVIDENCE / "EVALUATION" / backbone / "FIDELITY" / f"{arm}_PER_IMAGE.csv"
                sem_path = EVIDENCE / "EVALUATION" / backbone / "SEMANTIC" / f"{arm}_PER_IMAGE.csv"
                fid = read_csv(fid_path)
                sem = read_csv(sem_path)
                stats = {}
                for i in range(200):
                    member = bundle.getmember(f"{backbone}/{folder}/{i:04d}/stats.json")
                    stats[i] = json.load(bundle.extractfile(member))
                    row = stats[i]
                    trace = row["trace"]
                    if (row["canonical_prompt_index"] != i or row["backbone"] != backbone
                            or row["arm"] != arm or row["prompt"] != freeze["prompts_in_original_order"][i]
                            or row["seed"] != freeze["backbones"][backbone]["seed_per_occurrence"][i]
                            or trace["full_refresh_count"] != refreshes or trace["scheduler_updates"] != 50
                            or trace["outer_transformer_calls"] != 50):
                        raise ValueError(f"Generation protocol mismatch: {backbone}/{arm}/{i}")
                    if (fid[i]["image_sha256"] != row["image_sha256"]
                            or sem[i]["image_sha256"] != row["image_sha256"]
                            or fid[i]["reference_sha256"] != row["reference_sha256"]
                            or sem[i]["prompt"] != row["prompt"]):
                        raise ValueError(f"Evaluation pairing mismatch: {backbone}/{arm}/{i}")
                    if arm.startswith("vde_"):
                        anchors = freeze["backbones"][backbone]["arms"][2 if arm == "vde_nfe14" else 3]["parameter"]["exact_anchors"]
                        if trace["full_refresh_indices"] != anchors:
                            raise ValueError(f"Anchor mismatch: {backbone}/{arm}/{i}")

                source_row = by_key[("FLUX.1-dev" if backbone == "FLUX" else "SD3.5 Large", label)]
                checks = {
                    "PSNR": check_mean(fid, "psnr", source_row["PSNR"]),
                    "SSIM": check_mean(fid, "ssim", source_row["SSIM"]),
                    "LPIPS": check_mean(fid, "lpips", source_row["LPIPS"]),
                    "ImageReward": check_mean(sem, "image_reward", source_row["ImageReward"]),
                    "CLIPScore100Cosine": check_mean(sem, "clip_score_100cosine", source_row["CLIPScore100Cosine"]),
                }
                latency = statistics.mean(stats[i]["runtime_seconds"] for i in range(200))
                if not math.isclose(latency, source_row["GenerationLatency200s"], rel_tol=1e-9, abs_tol=1e-9):
                    raise ValueError(f"Generation latency mismatch: {backbone}/{arm}")
                method = bench["summary"][arm]
                if method["sample_count"] != 30 or method["paired_indices"] != list(range(10)):
                    raise ValueError(f"Method timing is not first10 x 3: {bench_path}")
                speedup = full["mean_seconds"] / method["mean_seconds"]
                if not math.isclose(speedup, source_row["MeasuredSpeedup"], rel_tol=1e-9, abs_tol=1e-9):
                    raise ValueError(f"Matched speedup mismatch: {backbone}/{arm}")
                results.append({
                    "backbone": source_row["Backbone"], "method": label, "valid_pairs": 200,
                    **checks, "generation_latency_200_seconds": latency,
                    "matched_method_latency_10x3_seconds": method["mean_seconds"],
                    "matched_full50_latency_10x3_seconds": full["mean_seconds"],
                    "matched_timing_samples": 30, "speedup": speedup,
                    "full_refresh_count": refreshes, "generation_receipts": str(tar_path.relative_to(ROOT)),
                    "fidelity_rows": str(fid_path.relative_to(ROOT)),
                    "semantic_rows": str(sem_path.relative_to(ROOT)),
                    "matched_timing": str(bench_path.relative_to(ROOT)),
                })

    out.mkdir(parents=True, exist_ok=False)
    (out / "SUMMARY.json").write_text(json.dumps({"status": "PASS", "freeze_sha256": freeze_hash,
                                                  "aggregation": "equal-weight mean across 200 paired prompt indices; matched 10x3 Full50/method speedup",
                                                  "rows": results}, indent=2) + "\n", encoding="utf-8")
    with (out / "SUMMARY.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[k for k in results[0] if k not in ("generation_receipts", "fidelity_rows", "semantic_rows", "matched_timing")])
        writer.writeheader()
        writer.writerows({k: row[k] for k in writer.fieldnames} for row in results)
    lines = ["% Archived DrawBench200 baselines; speedup uses matched first10 x three rounds."]
    for row in results:
        lines.append(f"{row['method']} & {row['generation_latency_200_seconds']:.2f} & ${row['speedup']:.3f}\\times$ & {row['PSNR']:.3f} & {row['SSIM']:.4f} & {row['LPIPS']:.4f} & {row['ImageReward']:.2f} & {row['CLIPScore100Cosine']:.2f} \\\\")
    (out / "TABLE_ROWS.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"PASS: {len(results)} arms, 200 paired images per arm, output {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory; existing paths are rejected")
    args = parser.parse_args()
    rebuild(args.out)
