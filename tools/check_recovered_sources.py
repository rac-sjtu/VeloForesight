#!/usr/bin/env python3
"""CPU-only identity and schedule checks for the 27838 source recovery."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "method" / "frozen_video_20260902"
IMAGE = ROOT / "method" / "image_sprint_20260830"
EXPECTED = {
    "src/text_to_video_full946_indexed.py": "a9204acfc1d772c6f3e4ebdcbae32d8868ba7e882ada2df0d1c87d495087135e",
    "src/pipelines/wan_pipeline.py": "92b8e4521f5a71ca03b6c164c69681cfbbe61cc3b08265d964a768b84b27c075",
    "src/pipelines/wan_forward.py": "d66dd0c5f87dbac012493ffd368c4c81e9c0671cadb46ffa6240379f826e60da",
    "src/pipelines/hunyuan_pipeline.py": "669744d094487e9b3f1b102203f255242bcabe2be945b10ac2244ab3dd3c540c",
    "src/pipelines/hunyuan_forward.py": "acaf93b4a1af773a900c5c0a527120731865dfd79d1403705cb9aefd50ad68ea",
    "provenance/SPGS_SCHEDULES_PREQUALITY.json": "1c64ba5f1f28bf4bfc83132a4d0a8e449398911a17dfec0312eb5eca6c2efe93",
}


def literal_schedule(path: Path) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "SCHEDULES"
            for target in node.targets
        ):
            # Ignore the Full50 expression; the fixed 10/14 lists are literals.
            return {key.value: ast.literal_eval(value)
                    for key, value in zip(node.value.keys, node.value.values)
                    if isinstance(key, ast.Constant) and key.value in (10, 14)}
    raise AssertionError(f"No SCHEDULES assignment in {path}")


def main() -> None:
    for relative, expected in EXPECTED.items():
        path = VIDEO / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
    manifest = json.loads((VIDEO / "provenance" / "SPGS_SCHEDULES_PREQUALITY.json")
                          .read_text(encoding="utf-8"))
    wan = manifest["backbones"]["wan"]["schedules"]
    for nfe in (9, 13):
        schedule = wan[str(nfe)]["final_schedule"]
        assert len(schedule) == nfe and schedule == sorted(set(schedule))
        assert schedule == json.loads((ROOT / "profiles" / "wan2_1_14b.json")
                                      .read_text(encoding="utf-8"))["budgets"][str(nfe)]["exact_indices"]
    flux = literal_schedule(IMAGE / "flux" / "run_flux_controlled.py")
    sd35 = literal_schedule(IMAGE / "sd35" / "run_sd35_controlled.py")
    assert flux == sd35
    for filename in ("flux1_dev.json", "sd35_large.json"):
        profile = json.loads((ROOT / "profiles" / filename).read_text(encoding="utf-8"))
        for nfe, steps in flux.items():
            assert profile["budgets"][str(nfe)]["exact_indices"] == steps
    core_paths = [IMAGE / name / "image_ours_core_flux.py" for name in ("flux", "sd35")]
    assert core_paths[0].read_bytes() == core_paths[1].read_bytes()
    print("PASS: frozen video source hashes, Wan NFE9/13 schedules, and image sprint NFE10/14 anchors")
    print("Scope: source identity/configuration only; not final-paper pairing or GPU inference")


if __name__ == "__main__":
    main()
