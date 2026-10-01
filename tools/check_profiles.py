#!/usr/bin/env python3
"""Check archival profiles against candidate-paper and frozen image lists.

This is a structural, CPU-only check. It does not establish that the candidate
paper or development code is the submitted/production source.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "profiles"
PAPER = ROOT / "paper/candidate_current/paper/sections/appendix.tex"
IMAGE_FREEZE = ROOT / "baselines/image_drawbench200/FREEZE.json"
FILES = {
    "Wan": "wan2_1_14b.json",
    "Hunyuan": "hunyuanvideo.json",
    "FLUX": "flux1_dev.json",
    "SD35": "sd35_large.json",
}


def main() -> None:
    paper = PAPER.read_text(encoding="utf-8")
    freeze = json.loads(IMAGE_FREEZE.read_text(encoding="utf-8"))
    profiles = {
        name: json.loads((PROFILES / path).read_text(encoding="utf-8"))
        for name, path in FILES.items()
    }
    for name, profile in profiles.items():
        assert profile["scheduler_updates"] == 50
        assert "not verified" in profile["status"]
        for budget, data in profile["budgets"].items():
            anchors = data["exact_indices"]
            assert len(anchors) == int(budget) == data["logical_nfe"]
            assert anchors == sorted(set(anchors)) and anchors[0] == 0
            assert anchors[-1] < 50
            # Match a displayed candidate-paper list, not a recomputed formula.
            assert re.search(r"\[" + r"\s*,\s*".join(map(str, anchors)) + r"\]", paper)
        if name in {"FLUX", "SD35"}:
            frozen = freeze["backbones"][name]
            assert profile["checkpoint_revision"] == frozen["checkpoint_revision"]
            assert profile["seed_per_occurrence"] == 42
            assert frozen["seed_per_occurrence"] == [42] * 200
            assert len(freeze["prompts_in_original_order"]) == 200
            for budget, data in profile["budgets"].items():
                arm = next(
                    arm for arm in frozen["arms"]
                    if arm["method"] == "VDE-core + VF image anchors"
                    and arm["parameter"]["logical_nfe"] == int(budget)
                )
                assert data["exact_indices"] == arm["parameter"]["exact_anchors"]
    assert profiles["Wan"]["prediction_coordinate"] != profiles["Hunyuan"]["prediction_coordinate"]
    assert profiles["Wan"]["cfg_execution"] != profiles["Hunyuan"]["cfg_execution"]
    print("PASS: four paper-reported backbone profiles, eight unique anchor lists, frozen image manifest; production identity not verified")


if __name__ == "__main__":
    main()
