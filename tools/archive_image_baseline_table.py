"""Export the existing DrawBench200 aggregate without recomputing its metrics.

This is an archive-only path. Per-image fidelity and semantic scores must be
recomputed from the original per-image records when those records are available.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


FIELDS = (
    "Backbone", "Method", "ValidPairs", "PSNR", "SSIM", "LPIPS",
    "ImageReward", "CLIPScore100Cosine", "GenerationLatency200s",
    "MatchedMethodLatency10x3s", "MatchedFull50Latency10x3s",
    "MatchedTimingSamples", "MeasuredSpeedup", "FullRefreshCount",
    "OuterTransformerCalls", "Implementation", "OutputPath",
    "FidelitySource", "SemanticSource", "TimingSource",
)


def escape_latex(value: str) -> str:
    return value.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("&", r"\&")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=root / "evidence" / "image_baselines" / "SUMMARY.json"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    raw = args.input.read_bytes()
    summary = json.loads(raw)
    rows = summary["rows"]
    if summary.get("status") != "PASS" or len(rows) != 8:
        raise ValueError("Expected the archived PASS eight-row DrawBench200 summary")
    if len({(r["Backbone"], r["Method"]) for r in rows}) != 8:
        raise ValueError("Duplicate backbone/method row")
    for row in rows:
        if set(FIELDS) - set(row):
            raise ValueError(f"Missing fields for {row.get('Method')}")
        if row["ValidPairs"] != 200 or row["MatchedTimingSamples"] != 30:
            raise ValueError("Unexpected pair/timing sample count")
        if not all(math.isfinite(float(row[key])) for key in (
            "PSNR", "SSIM", "LPIPS", "ImageReward", "CLIPScore100Cosine",
            "GenerationLatency200s", "MeasuredSpeedup"
        )):
            raise ValueError("Non-finite archived metric")

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "SUMMARY.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    tex = [
        "% Archive-only export from an existing eight-row aggregate; no per-image recomputation.",
        "% Generation latency uses 200 images; speedup uses first10 x 3 matched timing.",
    ]
    for row in rows:
        tex.append(
            " & ".join((
                escape_latex(str(row["Backbone"])),
                escape_latex(str(row["Method"])),
                str(row["ValidPairs"]),
                f"{row['PSNR']:.3f}",
                f"{row['SSIM']:.4f}",
                f"{row['LPIPS']:.4f}",
                f"{row['ImageReward']:.3f}",
                f"{row['CLIPScore100Cosine']:.2f}",
                f"{row['GenerationLatency200s']:.2f}",
                f"${row['MeasuredSpeedup']:.2f}\\times$",
            )) + r" \\"
        )
    (args.out / "ROWS.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    receipt = {
        "schema": "veloforesight.archive-only-aggregate-export.v1",
        "recomputed_from_per_image": False,
        "source": args.input.resolve().relative_to(root.resolve()).as_posix()
        if args.input.resolve().is_relative_to(root.resolve())
        else str(args.input.resolve()),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "row_count": len(rows),
        "pair_count_per_row": 200,
        "matched_timing_samples_per_row": 30,
        "pairing_and_metric_formulas": "Inherited from source aggregate; not verified by this export",
    }
    (args.out / "PROVENANCE.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
