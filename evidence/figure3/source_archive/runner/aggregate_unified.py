#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import random
import statistics
import sys
import time
import zipfile
from collections import defaultdict


ROOT = pathlib.Path(sys.argv[1]).resolve()
BACKBONE = sys.argv[2]
SCHEDULE = {0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 26, 33, 41}
PREDICTORS = {
    "FASTFLOW_EQ_ADAPTATION", "SCOPE_V2_PREDICTOR_ADAPTATION",
    "VDE_EQUATION_ADAPTATION", "SCCV_FROZEN", "HOLD_LAST",
    "FULL_FIRST_ORDER", "SHRUNK_FIRST_ORDER", "FULL_QUADRATIC",
    "SHRUNK_TREND_CONST_CURV", "SHRUNK_TREND_DECAY_CURV",
    "SCCV_NO_CAP", "SCOPE_ORDER_SHRINK", "VDE_DELTA_SHRINK",
}
DONOR_DIRS = {
    "SPECTRUM_CLOSED_LOOP": "spectrum_control",
    "VF_CLOSED_LOOP": "vf_donor",
}


def write_csv(path, rows):
    if not rows:
        raise SystemExit("refusing to write empty table")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


observations = []
step_rows = []
for occurrence in range(8):
    prefix = f"{occurrence:04d}__"
    for donor, leaf in DONOR_DIRS.items():
        matches = list((ROOT / "traces" / BACKBONE / leaf).glob(prefix + "*"))
        if len(matches) != 1:
            raise SystemExit(
                f"{BACKBONE} occurrence={occurrence} donor={donor}: "
                f"expected one trace directory, got {len(matches)}"
            )
        paths = sorted(matches[0].glob("control_step_*.json"))
        if len(paths) != 37:
            raise SystemExit(f"{matches[0]}: expected 37 rows, got {len(paths)}")
        rows = [json.loads(path.read_text()) for path in paths]
        expected_steps = [step for step in range(50) if step not in SCHEDULE]
        if sorted(row["step"] for row in rows) != expected_steps:
            raise SystemExit(f"{matches[0]}: skipped-step mismatch")
        for row in rows:
            if set(row["predictors"]) != PREDICTORS:
                raise SystemExit(f"{matches[0]}: predictor mismatch")
            row["_occurrence"] = occurrence
            step_rows.append(row)
            mechanism = row["mechanism"]
            tau = float(mechanism["tau"])
            horizon = "1-2" if tau <= 2 else ("3-5" if tau <= 5 else ">=6")
            for predictor, metrics in row["predictors"].items():
                observations.append({
                    "backbone": BACKBONE,
                    "donor": donor,
                    "occurrence": occurrence,
                    "step": row["step"],
                    "timestep": row["timestep"],
                    "sigma": row["sigma"],
                    "tau": tau,
                    "horizon": horizon,
                    "predictor": predictor,
                    "E_v": metrics["E_v"],
                    "I_x": metrics["I_x"],
                    "I_h": metrics.get("I_h"),
                    "cosine_error": metrics.get("cosine_error"),
                    "norm_ratio": metrics.get("norm_ratio"),
                    "error_p50": metrics.get("normalized_abs_error_p50"),
                    "error_p90": metrics.get("normalized_abs_error_p90"),
                    "error_p95": metrics.get("normalized_abs_error_p95"),
                    "delta_true_change_cosine": metrics.get(
                        "prediction_delta_true_change_cosine"
                    ),
                    "T_norm": mechanism["sccv"]["T_norm"],
                    "C_norm": mechanism["sccv"]["C_norm"],
                    "trend_effective_gain": mechanism["sccv"][
                        "trend_effective_gain"
                    ],
                    "curvature_effective_gain": mechanism["sccv"][
                        "curvature_effective_gain"
                    ],
                    "trend_cap_triggered": mechanism["sccv"][
                        "trend_cap_triggered"
                    ],
                    "curvature_cap_triggered": mechanism["sccv"][
                        "curvature_cap_triggered"
                    ],
                    "scope_first_clip_frames": mechanism["scope"][
                        "first_clip_changed_frames"
                    ],
                    "scope_second_clip_frames": mechanism["scope"][
                        "second_clip_changed_frames"
                    ],
                    "scope_second_order_frames": mechanism["scope"][
                        "second_order_used_frames"
                    ],
                    "scope_bridge_first_clip_frames": mechanism["scope"][
                        "bridge_first_clip_changed_frames"
                    ],
                    "scope_bridge_second_clip_frames": mechanism["scope"][
                        "bridge_second_clip_changed_frames"
                    ],
                })

out = ROOT / "outputs" / BACKBONE
out.mkdir(parents=True, exist_ok=True)
write_csv(out / "OBSERVATIONS.csv", observations)

metrics = ["E_v", "I_x"] + (["I_h"] if BACKBONE == "wan" else [])
grouped = defaultdict(list)
for row in observations:
    grouped[(row["donor"], row["occurrence"], row["predictor"])].append(row)
prompt_means = []
for (donor, occurrence, predictor), rows in sorted(grouped.items()):
    record = {
        "backbone": BACKBONE,
        "donor": donor,
        "occurrence": occurrence,
        "predictor": predictor,
        "observation_count": len(rows),
    }
    for metric in metrics:
        values = [float(row[metric]) for row in rows if row[metric] is not None]
        record[metric] = statistics.fmean(values)
    prompt_means.append(record)
write_csv(out / "PROMPT_MEANS.csv", prompt_means)

aggregate = []
for donor in DONOR_DIRS:
    for predictor in sorted(PREDICTORS):
        rows = [
            row for row in prompt_means
            if row["donor"] == donor and row["predictor"] == predictor
        ]
        record = {
            "backbone": BACKBONE,
            "donor": donor,
            "predictor": predictor,
            "prompt_count": len(rows),
            "observation_count": sum(row["observation_count"] for row in rows),
            "validity": "PASS",
        }
        for metric in metrics:
            record[metric] = statistics.fmean(float(row[metric]) for row in rows)
        aggregate.append(record)
write_csv(out / "AGGREGATE_RESULTS.csv", aggregate)

pairs = [
    ("SHRUNK_FIRST_ORDER", "FULL_FIRST_ORDER", "A2_vs_A1"),
    ("SHRUNK_TREND_CONST_CURV", "SHRUNK_FIRST_ORDER", "A4_vs_A2"),
    ("SHRUNK_TREND_DECAY_CURV", "SHRUNK_TREND_CONST_CURV", "A5_vs_A4"),
    ("SCCV_FROZEN", "SCCV_NO_CAP", "A7_vs_A6"),
    ("SCOPE_ORDER_SHRINK", "SCOPE_V2_PREDICTOR_ADAPTATION", "B1_vs_SCOPE"),
    ("VDE_DELTA_SHRINK", "VDE_EQUATION_ADAPTATION", "C1_vs_VDE"),
    ("SCCV_FROZEN", "FASTFLOW_EQ_ADAPTATION", "SCCV_vs_FASTFLOW"),
    ("SCCV_FROZEN", "SCOPE_V2_PREDICTOR_ADAPTATION", "SCCV_vs_SCOPE"),
    ("SCCV_FROZEN", "VDE_EQUATION_ADAPTATION", "SCCV_vs_VDE"),
]
lookup = {
    (row["donor"], row["occurrence"], row["predictor"]): row
    for row in prompt_means
}
rng = random.Random(42)
bootstrap = []
for donor in DONOR_DIRS:
    for left, right, label in pairs:
        for metric in metrics:
            diffs = [
                float(lookup[(donor, index, left)][metric])
                - float(lookup[(donor, index, right)][metric])
                for index in range(8)
            ]
            replicates = [
                statistics.fmean(diffs[rng.randrange(8)] for _ in range(8))
                for _ in range(10000)
            ]
            replicates.sort()
            mean = statistics.fmean(diffs)
            right_mean = statistics.fmean(
                float(lookup[(donor, index, right)][metric])
                for index in range(8)
            )
            bootstrap.append({
                "backbone": BACKBONE,
                "donor": donor,
                "comparison": label,
                "left": left,
                "right": right,
                "metric": metric,
                "delta_left_minus_right": mean,
                "relative_improvement_percent": -100.0 * mean
                / max(abs(right_mean), 1e-12),
                "ci95_low": replicates[249],
                "ci95_high": replicates[9749],
                "prompt_count": 8,
                "replicates": 10000,
                "left_better_supported": replicates[9749] < 0,
            })
write_csv(out / "PAIRED_BOOTSTRAP.csv", bootstrap)

horizon_table = []
for donor in DONOR_DIRS:
    for predictor in sorted(PREDICTORS):
        for horizon in ("1-2", "3-5", ">=6"):
            rows = [
                row for row in observations
                if row["donor"] == donor
                and row["predictor"] == predictor
                and row["horizon"] == horizon
            ]
            record = {
                "backbone": BACKBONE,
                "donor": donor,
                "predictor": predictor,
                "horizon": horizon,
                "observation_count": len(rows),
            }
            for metric in metrics:
                values = [
                    float(row[metric]) for row in rows if row[metric] is not None
                ]
                record[metric] = statistics.fmean(values)
            horizon_table.append(record)
write_csv(out / "HORIZON_TABLE.csv", horizon_table)

activation = []
for donor in DONOR_DIRS:
    rows = [row for row in step_rows if row["donor"] == donor]
    activation.append({
        "backbone": BACKBONE,
        "donor": donor,
        "observation_count": len(rows),
        "trend_cap_steps": sum(
            bool(row["mechanism"]["sccv"]["trend_cap_triggered"]) for row in rows
        ),
        "curvature_cap_steps": sum(
            bool(row["mechanism"]["sccv"]["curvature_cap_triggered"])
            for row in rows
        ),
        "scope_first_clip_frames": sum(
            row["mechanism"]["scope"]["first_clip_changed_frames"] for row in rows
        ),
        "scope_second_clip_frames": sum(
            row["mechanism"]["scope"]["second_clip_changed_frames"] for row in rows
        ),
        "scope_second_order_frames": sum(
            row["mechanism"]["scope"]["second_order_used_frames"] for row in rows
        ),
        "bridge_first_clip_frames": sum(
            row["mechanism"]["scope"]["bridge_first_clip_changed_frames"]
            for row in rows
        ),
        "bridge_second_clip_frames": sum(
            row["mechanism"]["scope"]["bridge_second_clip_changed_frames"]
            for row in rows
        ),
    })
write_csv(out / "ACTIVATION_TABLE.csv", activation)

scan = []
for donor in DONOR_DIRS:
    for gamma1 in [index / 10 for index in range(11)]:
        for gamma2 in [index / 10 for index in range(11)]:
            for decay in [4.0, 8.0, 12.0, 16.0, 24.0, math.inf]:
                prompt_values = []
                for occurrence in range(8):
                    values = []
                    rows = [
                        row for row in step_rows
                        if row["donor"] == donor
                        and row["_occurrence"] == occurrence
                    ]
                    for row in rows:
                        gram = row["mechanism"]["gram"]
                        tau = float(row["mechanism"]["tau"])
                        gain2 = (
                            gamma2 if math.isinf(decay)
                            else gamma2 / (1.0 + tau / decay)
                        )
                        error2 = (
                            gram["e0_e0"]
                            + gamma1 * gamma1 * gram["T_T"]
                            + gain2 * gain2 * gram["C_C"]
                            + 2.0 * gamma1 * gram["e0_T"]
                            + 2.0 * gain2 * gram["e0_C"]
                            + 2.0 * gamma1 * gain2 * gram["T_C"]
                        )
                        values.append(
                            math.sqrt(
                                max(error2, 0.0)
                                / max(gram["v_true_v_true"], 1e-30)
                            )
                        )
                    prompt_values.append(statistics.fmean(values))
                scan.append({
                    "backbone": BACKBONE,
                    "donor": donor,
                    "gamma_1": gamma1,
                    "gamma_2": gamma2,
                    "decay": "INF" if math.isinf(decay) else decay,
                    "mean_of_prompt_mean_E_v": statistics.fmean(prompt_values),
                })
write_csv(out / "GRAM_OFFLINE_SCAN.csv", scan)
best = [
    min(
        (row for row in scan if row["donor"] == donor),
        key=lambda row: row["mean_of_prompt_mean_E_v"],
    )
    for donor in DONOR_DIRS
]
(out / "GRAM_SCAN_BEST.json").write_text(
    json.dumps(best, indent=2, sort_keys=True) + "\n"
)

decision = {
    "schema": "unified_velocity_claim_decision_v1",
    "backbone": BACKBONE,
    "validity": "PASS",
    "prompt_count": 8,
    "observations_per_donor": 296,
    "paired_bootstrap_replicates": 10000,
    "comparisons": [row for row in bootstrap if row["metric"] == "E_v"],
    "gram_scan_best": best,
    "generated_at_unix": time.time(),
}
(out / "CLAIM_DECISION.json").write_text(
    json.dumps(decision, indent=2, sort_keys=True) + "\n"
)
report = [
    f"# Unified velocity mechanism rerun — {BACKBONE}",
    "",
    "All cells: 8 prompts × 37 skipped steps = 296 observations, PASS.",
    "",
    "## Mean E_v",
]
for row in aggregate:
    report.append(
        f"- {row['donor']} / {row['predictor']}: {float(row['E_v']):.8f}"
    )
(out / "REPORT.md").write_text("\n".join(report) + "\n")

manifest = out / "SHA256SUMS.txt"
with manifest.open("w") as handle:
    for path in sorted(out.glob("*")):
        if path.is_file() and path.name != manifest.name:
            handle.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
zip_path = ROOT / "outputs" / f"UNIFIED_VELOCITY_{BACKBONE.upper()}_FINAL.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(out.glob("*")):
        archive.write(path, path.relative_to(ROOT / "outputs"))
with zipfile.ZipFile(zip_path) as archive:
    bad = archive.testzip()
    if bad:
        raise SystemExit(f"corrupt ZIP member: {bad}")
sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
zip_path.with_suffix(".zip.sha256").write_text(f"{sha}  {zip_path.name}\n")
print(json.dumps({
    "backbone": BACKBONE,
    "status": "PASS",
    "observations": len(observations),
    "zip": str(zip_path),
    "sha256": sha,
}, sort_keys=True))
