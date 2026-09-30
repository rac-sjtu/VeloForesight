"""Compare a local runtime candidate with frozen execution-source hashes.

The comparison is read-only and never promotes mismatched files as production code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


MARKER = "/runtime/wan_section8_exec/"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    identity = json.loads(
        (root / "evidence" / "figure3" / "source_archive" / "SOURCE_IDENTITY.wan.json")
        .read_text(encoding="utf-8")
    )
    rows = []
    for entry in identity["reused_frozen_source"]:
        remote = entry["path"]
        if MARKER not in remote:
            rows.append({"remote_path": remote, "status": "UNMAPPED"})
            continue
        relative = remote.split(MARKER, 1)[1]
        path = args.candidate_root / relative
        if not path.is_file():
            rows.append({"relative_path": relative, "status": "MISSING"})
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(
            {
                "relative_path": relative,
                "status": "MATCH" if actual == entry["sha256"] else "MISMATCH",
                "candidate_sha256": actual,
                "frozen_sha256": entry["sha256"],
            }
        )
    report = {
        "schema": "veloforesight.local-runtime-candidate-hash-audit.v1",
        "candidate_root": str(args.candidate_root),
        "frozen_identity": "evidence/figure3/source_archive/SOURCE_IDENTITY.wan.json",
        "production_source_verified": all(row["status"] == "MATCH" for row in rows),
        "summary": {
            status: sum(row["status"] == status for row in rows)
            for status in ("MATCH", "MISMATCH", "MISSING", "UNMAPPED")
        },
        "files": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
