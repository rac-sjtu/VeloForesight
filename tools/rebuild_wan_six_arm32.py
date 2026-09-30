"""Rebuild the archived 32-occurrence Wan six-arm tables on CPU.

The frozen original summarizer runs only on copies in a new output directory.
It reads 32 prompt observers and six sets of 32 closed-loop metric rows.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path


def assert_close(left: object, right: object, context: str) -> None:
    if isinstance(left, (float, int)) and isinstance(right, (float, int)):
        if not math.isclose(float(left), float(right), rel_tol=0, abs_tol=1e-9):
            raise AssertionError(f"Mismatch: {context}")
    elif isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            raise AssertionError(f"Length mismatch: {context}")
        for i, (a, b) in enumerate(zip(left, right)):
            assert_close(a, b, f"{context}[{i}]")
    elif isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            raise AssertionError(f"Key mismatch: {context}")
        for key in left:
            assert_close(left[key], right[key], f"{context}.{key}")
    elif left != right:
        raise AssertionError(f"Mismatch: {context}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    source = root / "evidence" / "wan_six_arm32"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.mkdir(parents=True)
    for name in ("observer", "metrics"):
        shutil.copytree(source / name, out / name)
    shutil.copy2(source / "FROZEN_FORMULA_MANIFEST.json", out)
    (out / "receipts").mkdir()
    subprocess.run(
        [sys.executable, str(source / "summarize_tables_v2.py"), str(out)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    verified = []
    for name in (
        "TABLE3_METRICS.json",
        "APPENDIX_TABLE11_INTERVENTION_MATRIX.json",
        "APPENDIX_TABLE12_PAIRED_ENDPOINT_DIFFERENCES.json",
    ):
        expected = json.loads((source / name).read_text(encoding="utf-8"))
        actual = json.loads((out / name).read_text(encoding="utf-8"))
        assert_close(expected, actual, name)
        verified.append(name)
    receipt = {
        "status": "PASS",
        "source": "evidence/wan_six_arm32",
        "source_per_prompt_observers": 32,
        "source_metric_rows_per_arm": 32,
        "arms": ["raw", "uniform", "horizon", "order", "structured", "structured_state"],
        "bootstrap": "10000 paired occurrence resamples, NumPy default_rng seed 42",
        "validated_against_archived": verified,
        "metric_difference_direction": "arm minus structured_state",
    }
    (out / "REBUILD_VERIFICATION.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
