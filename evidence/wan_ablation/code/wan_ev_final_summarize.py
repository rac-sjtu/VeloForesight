#!/usr/bin/env python3
"""Validate 32 paired Wan donor replays and write independent Ev_final tables."""

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

ARMS = ("raw", "uniform", "horizon", "order", "structured", "structured_state")
ANCHORS = (0, 1, 2, 3, 4, 7, 15, 27, 42)
TARGETS = tuple(i for i in range(50) if i not in ANCHORS)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def bootstrap_ci(values, seed=42, replicates=20000):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(replicates))
    return [means[int(0.025 * replicates)], means[int(0.975 * replicates)]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-dir", required=True)
    ap.add_argument("--old-observer-dir")
    ap.add_argument("--old-table", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    replay = Path(args.replay_dir)
    old_obs = Path(args.old_observer_dir) if args.old_observer_dir else None
    old_table_path = Path(args.old_table)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in replay.glob("*.json"))
    expected = [f"{i:04d}.json" for i in range(32)]
    if names != expected:
        raise RuntimeError(f"missing/duplicate replay occurrence files: {names}")
    if old_obs is not None:
        old_names = sorted(p.name for p in old_obs.glob("*.json"))
        if old_names != expected:
            raise RuntimeError("old observer occurrence identity mismatch")
    old_table = json.loads(old_table_path.read_text())
    old_by_arm = {row["arm"]: row for row in old_table["rows"]}
    if set(old_by_arm) != set(ARMS):
        raise RuntimeError("old table arm set mismatch")

    per_prompt = []
    per_step = []
    source_hashes = None
    old_by_prompt_arm = {arm: [] for arm in ARMS}
    core_replay_by_prompt_arm = {arm: [] for arm in ARMS}
    for idx in range(32):
        rec = json.loads((replay / f"{idx:04d}.json").read_text())
        old = json.loads((old_obs / f"{idx:04d}.json").read_text()) if old_obs else None
        if rec["status"] != "PASS" or rec["occurrence_id"] != idx:
            raise RuntimeError(f"invalid occurrence identity/status: {idx}")
        if rec["seed"] != 42 or (old and (old["occurrence_id"] != idx or rec["prompt"] != old["prompt"] or rec["seed"] != old["seed"])):
            raise RuntimeError(f"prompt/seed mismatch: {idx}")
        if rec["anchors"] != list(ANCHORS) or (old and old["anchors"] != list(ANCHORS)):
            raise RuntimeError(f"anchor mismatch: {idx}")
        if rec["target_steps"] != list(TARGETS) or (old and old["target_steps"] != list(TARGETS)):
            raise RuntimeError(f"target step mismatch: {idx}")
        if rec["target_count"] != 41 or len(rec["rows"]) != 41:
            raise RuntimeError(f"target count mismatch: {idx}")
        if rec["donor_physical_dit_calls"] != 100 or rec["additional_observer_dit_calls"] != 0:
            raise RuntimeError(f"forward count mismatch: {idx}")
        if not rec["shadow_states_independent"] or rec["shadow_outputs_written_to_donor"]:
            raise RuntimeError(f"shadow isolation mismatch: {idx}")
        if [row["step"] for row in rec["rows"]] != list(TARGETS):
            raise RuntimeError(f"duplicate/missing step: {idx}")
        if old:
            if old.get("coordinate_mode") != "sigma" or len(old.get("coordinates", [])) != 50:
                raise RuntimeError(f"old observer coordinate protocol mismatch: {idx}")
            for row in rec["rows"]:
                if abs(float(row["sigma_coordinate"]) - float(old["coordinates"][row["step"]])) > 1e-7:
                    raise RuntimeError(f"scheduler coordinate drift: {idx} step={row['step']}")
        if source_hashes is None:
            source_hashes = rec["source_hashes"]
        elif rec["source_hashes"] != source_hashes:
            raise RuntimeError(f"mixed source/config hashes: {idx}")
        row_mean = {"occurrence_id": idx, "prompt": rec["prompt"], "seed": 42}
        for arm in ARMS:
            vals = [float(row["Ev_final"][arm]) for row in rec["rows"]]
            if not all(math.isfinite(v) and v >= 0 for v in vals):
                raise RuntimeError(f"nonfinite Ev_final: {idx} {arm}")
            row_mean[arm] = statistics.mean(vals)
            if abs(row_mean[arm] - rec["per_arm_mean"][arm]) > 1e-8:
                raise RuntimeError(f"prompt mean mismatch: {idx} {arm}")
            core_vals = [float(row["Ev_core_replay"][arm]) for row in rec["rows"]]
            if len(core_vals) != 41 or not all(math.isfinite(v) and v >= 0 for v in core_vals):
                raise RuntimeError(f"core replay target mismatch: {idx} {arm}")
            core_replay_by_prompt_arm[arm].append(statistics.mean(core_vals))
            if old:
                old_vals = old["per_arm_relative_velocity_error"][arm]["values"]
                if len(old_vals) != 41 or max(abs(a-b) for a,b in zip(core_vals,old_vals)) > 2e-4:
                    raise RuntimeError(f"old core observer mismatch: {idx} {arm}")
                old_by_prompt_arm[arm].append(statistics.mean(old_vals))
        per_prompt.append(row_mean)
        for row in rec["rows"]:
            per_step.append({"occurrence_id": idx, "prompt": rec["prompt"], "seed": 42,
                             "step": row["step"], "scheduler_timestep": row["scheduler_timestep"],
                             "sigma_coordinate": row["sigma_coordinate"],
                             **{arm: row["Ev_final"][arm] for arm in ARMS}})

    for arm in ARMS:
        core_replay_mean = statistics.mean(core_replay_by_prompt_arm[arm])
        if abs(core_replay_mean - float(old_by_arm[arm]["Ev"])) > 2e-4:
            raise RuntimeError(f"new core replay does not match old table: {arm}")
        if old_obs is not None:
            old_mean = statistics.mean(old_by_prompt_arm[arm])
            if abs(old_mean - float(old_by_arm[arm]["Ev"])) > 1e-8:
                raise RuntimeError(f"old Ev table does not match old observer: {arm}")

    delta = [row["structured_state"] - row["structured"] for row in per_prompt]
    table_rows = []
    for arm in ARMS:
        row = dict(old_by_arm[arm])
        row["Ev_core_pre_residual"] = row.pop("Ev")
        row["Ev_final"] = statistics.mean(p[arm] for p in per_prompt)
        row["Ev_final_prompt_bootstrap_95CI"] = bootstrap_ci([p[arm] for p in per_prompt])
        row["Ev_final_prompts"] = 32
        row["Ev_final_step_rows"] = 1312
        table_rows.append(row)
    result = {
        "schema": "wan.six_arm.table3.with_Ev_final.v1",
        "status": "PASS" if old_obs and old_table.get("status") != "UNVERIFIED_COPY" else "PRELIMINARY_ORIGINAL_RECEIPTS_UNAVAILABLE",
        "paper_eligible": bool(old_obs and old_table.get("status") != "UNVERIFIED_COPY"),
        "original_old_observer_receipts_verified": old_obs is not None,
        "old_table_unchanged": str(old_table_path),
        "old_table_sha256": sha256(old_table_path),
        "old_Ev_scope": "pre-residual core proposal, before StateCons/CGA",
        "Ev_final_scope": "scheduler-facing velocity on the same exact donor state",
        "donor_source": "isolated native-scheduler Full50 trajectory",
        "independent_prompt_clusters": 32,
        "same_state_step_rows_per_arm": 1312,
        "source_hashes": source_hashes,
        "structured_state_minus_structured_Ev_final": {
            "paired_prompt_mean": statistics.mean(delta),
            "prompt_bootstrap_95CI": bootstrap_ci(delta),
            "lower_is_better": True,
            "wins_structured_state": sum(d < 0 for d in delta),
            "ties": sum(d == 0 for d in delta),
            "wins_structured": sum(d > 0 for d in delta),
            "bootstrap_seed": 42,
            "bootstrap_replicates": 20000,
        },
        "rows": table_rows,
    }
    with open(out / "EV_FINAL_PER_STEP.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_step[0]))
        w.writeheader(); w.writerows(per_step)
    with open(out / "EV_FINAL_PER_PROMPT.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_prompt[0]))
        w.writeheader(); w.writerows(per_prompt)
    (out / "TABLE3_WITH_EV_FINAL.json").write_text(json.dumps(result, indent=2) + "\n")
    with open(out / "TABLE3_WITH_EV_FINAL.csv", "w", newline="") as f:
        cols = ["arm", "Ev_core_pre_residual", "Ev_final", "PSNR", "SSIM", "LPIPS",
                "logical_nfe", "physical_dit_calls", "valid_occurrences"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows({c: row.get(c) for c in cols} for row in table_rows)
    print(json.dumps(result["structured_state_minus_structured_Ev_final"], indent=2))


if __name__ == "__main__":
    main()
