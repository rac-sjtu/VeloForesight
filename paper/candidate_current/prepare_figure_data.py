"""Rebuild Appendix H Figure 3 points from archived NFE13 same-state records."""

from __future__ import annotations

import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "source_archive"
OUT = ROOT / "figure_data"
OUT.mkdir(exist_ok=True)
PREDICTORS = ("FULL_FIRST_ORDER", "SCCV_FROZEN")
BACKBONES = ("wan", "hunyuan")
DONORS = ("SPECTRUM_CLOSED_LOOP", "VF_CLOSED_LOOP")
BUCKETS = ("1-2", "3-5", ">=6")


def rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, data: list[dict]) -> None:
    assert data
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def number(value: str | None) -> float | None:
    return float(value) if value not in (None, "", "None", "null") else None


def bucket(tau: float) -> str:
    assert tau >= 1 and tau.is_integer(), tau
    return "1-2" if tau <= 2 else "3-5" if tau <= 5 else ">=6"


def key(row: dict, prompt_field: str = "prompt_id") -> tuple:
    return (row["backbone"], row["donor"], int(row[prompt_field]), int(row["step"]))


def indexed(data: list[dict], prompt_field: str = "prompt_id") -> dict[tuple, dict]:
    out = {}
    for row in data:
        k = (*key(row, prompt_field), row["predictor"])
        if k in out:
            raise AssertionError(f"duplicate {k}")
        out[k] = row
    return out


def norm_first_order_from_saved_ratios(hold: dict, shrunk: dict) -> float:
    """Quadratic norm identity for H+aT; a=.30 (BF16 rounding is audited)."""
    h = float(hold["norm_ratio"])
    s = float(shrunk["norm_ratio"])
    t2 = float(hold["T_T"]) / float(hold["v_true_v_true"])
    value = h * h + (s * s - h * h) / 0.30 + 0.70 * t2
    if value < 0:
        raise AssertionError(f"negative reconstructed squared ratio: {value}")
    return math.sqrt(value)


def main() -> None:
    per = indexed([r for r in rows(SRC / "PER_OBSERVATION_RESULTS.csv")
                   if r["predictor"] == "SCCV_FROZEN"])
    trace = indexed(rows(SRC / "TRACE_METRICS.csv"))
    hunyuan = indexed([r for r in rows(SRC / "unified_hunyuan/outputs/hunyuan/OBSERVATIONS.csv")
                       if r["predictor"] in PREDICTORS], "occurrence")
    expected = len(BACKBONES) * len(DONORS) * 8 * 37 * len(PREDICTORS)
    assert expected == 2368
    assert len(per) == expected // 2, len(per)
    assert len(trace) == len(BACKBONES) * len(DONORS) * 8 * 37 * 4
    assert len(hunyuan) == len(DONORS) * 8 * 37 * len(PREDICTORS)

    selected = []
    reconstruct_errors = []
    structured_ev_deltas = []
    structured_cos_deltas = []
    hunyuan_ev_deltas = []
    hunyuan_cos_deltas = []
    first_order_ev_reconstruction_errors = []
    hash_pair_checks = 0
    for backbone in BACKBONES:
        for donor in DONORS:
            for prompt_id in range(8):
                for step in range(50):
                    short = (backbone, donor, prompt_id, step)
                    if (*short, "SCCV_FROZEN") not in per:
                        continue
                    hold = trace[(*short, "HOLD_LAST")]
                    shrunk = trace[(*short, "SHRUNK_FIRST_ORDER")]
                    structured = trace[(*short, "SCCV_FROZEN")]
                    first = trace[(*short, "FULL_FIRST_ORDER")]
                    assert hold["trace_sha256"] == shrunk["trace_sha256"] == structured["trace_sha256"] == first["trace_sha256"]
                    assert hold["actual_nfe"] == "13"
                    assert hold["exact_anchor_ids"] not in ("", "null")
                    assert hold["donor_state_sha256"] and hold["exact_anchor_history_sha256"]
                    reconstructed = norm_first_order_from_saved_ratios(hold, shrunk)
                    for predictor in PREDICTORS:
                        record = structured if predictor == "SCCV_FROZEN" else first
                        if predictor == "SCCV_FROZEN":
                            old = per[(*short, predictor)]
                            assert old["donor_state_sha256"] == hold["donor_state_sha256"]
                            assert old["exact_anchor_history_sha256"] == hold["exact_anchor_history_sha256"]
                            hash_pair_checks += 1
                            ev = float(old["E_v"])
                            cos = number(old["change_cosine"])
                        else:
                            ev = float(first["E_v"])
                            cos = number(first["change_cosine"])
                        tau = float(record["tau"])
                        assert tau == float(hold["tau"])
                        if predictor == "SCCV_FROZEN":
                            ratio = float(structured["norm_ratio"])
                            ratio_source = "archived_step_trace_direct"
                            structured_ev_deltas.append(abs(ev - float(structured["E_v"])))
                            if cos is not None:
                                structured_cos_deltas.append(abs(cos - float(structured["change_cosine"])))
                        elif backbone == "hunyuan":
                            original = hunyuan[(*short, predictor)]
                            ratio = float(original["norm_ratio"])
                            ratio_source = "unified_original_observations_direct"
                            reconstruct_errors.append(abs(reconstructed - ratio))
                        else:
                            ratio = reconstructed
                            ratio_source = "saved_ratio_gram_identity_reconstruction"
                        if backbone == "hunyuan":
                            original = hunyuan[(*short, predictor)]
                            hunyuan_ev_deltas.append(abs(ev - float(original["E_v"])))
                            if cos is not None:
                                hunyuan_cos_deltas.append(abs(cos - float(original["delta_true_change_cosine"])))
                            if predictor == "FULL_FIRST_ORDER":
                                first_order_ev_reconstruction_errors.append(abs(ev - float(original["E_v"])))
                        selected.append(dict(backbone=backbone, donor=donor, prompt_id=prompt_id,
                                             step=step, tau=int(tau), horizon_bin=bucket(tau),
                                             predictor=predictor, relative_velocity_error=ev,
                                             velocity_change_cosine=cos, velocity_norm_ratio=ratio,
                                             norm_ratio_source=ratio_source,
                                             donor_state_sha256=hold["donor_state_sha256"],
                                             exact_anchor_history_sha256=hold["exact_anchor_history_sha256"],
                                             trace_sha256=hold["trace_sha256"]))
    assert len(selected) == expected
    assert hash_pair_checks == expected // 2
    assert max(structured_ev_deltas) < 1e-10, max(structured_ev_deltas)
    assert max(structured_cos_deltas) < 1e-6, max(structured_cos_deltas)
    assert max(hunyuan_ev_deltas) < 0.003, max(hunyuan_ev_deltas)
    assert max(hunyuan_cos_deltas) < 1e-6, max(hunyuan_cos_deltas)
    assert max(reconstruct_errors) < 0.003, max(reconstruct_errors)
    write_csv(OUT / "selected_per_step.csv", selected)

    prompt_groups = defaultdict(list)
    for row in selected:
        prompt_groups[(row["backbone"], row["donor"], row["prompt_id"],
                       row["predictor"], row["horizon_bin"])].append(row)
    prompt_means = []
    for (backbone, donor, prompt_id, predictor, bin_name), group in sorted(prompt_groups.items()):
        assert len(group) == {"1-2": 16, "3-5": 15, ">=6": 6}[bin_name]
        values = [row["velocity_change_cosine"] for row in group
                  if row["velocity_change_cosine"] is not None]
        prompt_means.append(dict(backbone=backbone, donor=donor, prompt_id=prompt_id,
                                 predictor=predictor, horizon_bin=bin_name,
                                 observation_count=len(group), defined_cosine_count=len(values),
                                 undefined_cosine_count=len(group) - len(values),
                                 relative_velocity_error=mean(r["relative_velocity_error"] for r in group),
                                 velocity_change_cosine=mean(values) if values else None,
                                 velocity_norm_ratio=mean(r["velocity_norm_ratio"] for r in group)))
    assert len(prompt_means) == 2 * 2 * 8 * 2 * 3
    write_csv(OUT / "prompt_bucket_means.csv", prompt_means)

    plot_groups = defaultdict(list)
    for row in prompt_means:
        plot_groups[(row["backbone"], row["predictor"], row["horizon_bin"])].append(row)
    plot_data = []
    for backbone in BACKBONES:
        for predictor in PREDICTORS:
            for bin_name in BUCKETS:
                group = plot_groups[(backbone, predictor, bin_name)]
                assert len(group) == 16
                cosine = [r["velocity_change_cosine"] for r in group
                          if r["velocity_change_cosine"] is not None]
                plot_data.append(dict(backbone=backbone, predictor=predictor,
                                      horizon_bin=bin_name, prompt_donor_cells=16,
                                      observation_count=sum(r["observation_count"] for r in group),
                                      defined_cosine_count=sum(r["defined_cosine_count"] for r in group),
                                      undefined_cosine_count=sum(r["undefined_cosine_count"] for r in group),
                                      relative_velocity_error=mean(r["relative_velocity_error"] for r in group),
                                      velocity_change_cosine=mean(cosine) if cosine else None,
                                      velocity_norm_ratio=mean(r["velocity_norm_ratio"] for r in group),
                                      norm_ratio_source=("Wan first-order algebraically reconstructed from saved step metrics"
                                                         if backbone == "wan" and predictor == "FULL_FIRST_ORDER"
                                                         else "archived direct per-step metric")))
    write_csv(OUT / "plot_data.csv", plot_data)

    archived_bins = rows(SRC / "HORIZON_BIN_RESULTS.csv")
    bin_deltas = []
    for archived in archived_bins:
        if archived["predictor"] not in PREDICTORS:
            continue
        name = {"short": "1-2", "medium": "3-5", "long": ">=6"}[archived["horizon_bin"]]
        group = prompt_groups
        matching = [r for r in prompt_means if r["backbone"] == archived["backbone"]
                    and r["donor"] == archived["donor"] and r["predictor"] == archived["predictor"]
                    and r["horizon_bin"] == name]
        assert len(matching) == 8
        bin_deltas.append(abs(mean(r["relative_velocity_error"] for r in matching) - float(archived["E_v"])))
        valid = [r["velocity_change_cosine"] for r in matching if r["velocity_change_cosine"] is not None]
        bin_deltas.append(abs(mean(valid) - float(archived["change_cosine"])))
    assert len(bin_deltas) == 2 * 2 * 1 * 3 * 2
    assert max(bin_deltas) < 1e-9, max(bin_deltas)

    source_files = [SRC / "PER_OBSERVATION_RESULTS.csv", SRC / "HORIZON_BIN_RESULTS.csv",
                    SRC / "TRACE_METRICS.csv", SRC / "unified_hunyuan/outputs/hunyuan/OBSERVATIONS.csv",
                    SRC / "unified_hunyuan/outputs/hunyuan/PROTOCOL.json", SRC / "runner/unified_predictors.py",
                    SRC / "runner/unified_worker.py", SRC / "runner/control_worker.py",
                    SRC / "runner/target_only_worker.py"]
    audit = dict(schema="figure3-step-coordinate-nfe13-reconstruction.v1",
                 status="PASS_WITH_DOCUMENTED_WAN_FIRST_ORDER_ERROR_AND_NORM_RECONSTRUCTION",
                 native_steps=50, logical_nfe=13,
                 anchors=[0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 26, 33, 41],
                 donors=list(DONORS), prompt_ids=list(range(8)), skipped_steps_per_prompt=37,
                 selected_step_rows=len(selected), prompt_bucket_rows=len(prompt_means), plot_rows=len(plot_data),
                 hash_pair_checks=hash_pair_checks,
                 max_structured_E_v_reproduction_error=max(structured_ev_deltas),
                 max_structured_change_cosine_reproduction_error=max(structured_cos_deltas),
                 max_hunyuan_original_E_v_difference=max(hunyuan_ev_deltas),
                 max_hunyuan_original_change_cosine_difference=max(hunyuan_cos_deltas),
                 wan_first_order_E_v_gram_reconstruction_validation_on_hunyuan=dict(
                     observations=len(first_order_ev_reconstruction_errors),
                     mean_absolute_difference=mean(first_order_ev_reconstruction_errors),
                     max_absolute_difference=max(first_order_ev_reconstruction_errors)),
                 wan_first_order_norm_reconstruction_validation_on_hunyuan=dict(
                     observations=len(reconstruct_errors),
                     mean_absolute_difference=mean(reconstruct_errors),
                     max_absolute_difference=max(reconstruct_errors)),
                 max_archived_horizon_bin_reproduction_difference=max(bin_deltas),
                 source_files=[dict(path=str(p.relative_to(ROOT)).replace("\\", "/"),
                                    sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in source_files])
    (OUT / "DATA_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k not in ("source_files", "donors", "anchors")}, indent=2))


if __name__ == "__main__":
    main()
