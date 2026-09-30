"""Read-only audit of local manuscript candidates and the old source manifest.

The script intentionally makes no claim about which file was submitted.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    downloads = Path.home() / "Downloads"
    archive_root = Path(__file__).resolve().parents[1]
    source = archive_root / "paper" / "candidate_current"
    old_manifest = json.loads(
        (source / "SOURCE_PACKAGE_MANIFEST_REVISION5_4_1.json").read_text(
            encoding="utf-8"
        )
    )
    expected = {entry["path"]: entry for entry in old_manifest["files"]}
    zip_path = archive_root / "paper" / "candidate_source_package" / "source.zip"
    current_root = archive_root / "paper" / "candidate_current"

    def audit_tree(root: Path) -> dict:
        checked = []
        for relative, entry in expected.items():
            path = root / relative
            if not path.is_file():
                checked.append({"path": relative, "status": "MISSING"})
                continue
            data = path.read_bytes()
            checked.append(
                {
                    "path": relative,
                    "status": "MATCH"
                    if len(data) == entry["bytes"] and sha256(data) == entry["sha256"]
                    else "MISMATCH",
                    "bytes": len(data),
                    "sha256": sha256(data),
                }
            )
        return {"root": str(root), "files": checked}

    with ZipFile(zip_path) as archive:
        zip_names = set(archive.namelist())
        zip_checks = []
        for relative, entry in expected.items():
            if relative not in zip_names:
                zip_checks.append({"path": relative, "status": "MISSING"})
                continue
            data = archive.read(relative)
            zip_checks.append(
                {
                    "path": relative,
                    "status": "MATCH"
                    if len(data) == entry["bytes"] and sha256(data) == entry["sha256"]
                    else "MISMATCH",
                    "bytes": len(data),
                    "sha256": sha256(data),
                }
            )
        zip_audit = {
            "path": str(zip_path),
            "bytes": zip_path.stat().st_size,
            "sha256": sha256(zip_path.read_bytes()),
            "entries": zip_checks,
            "integrity": archive.testzip() is None,
        }

    pdfs = []
    for path in sorted(downloads.glob("VeloForesight_ICLR2027_Revision5_4_1_source*.pdf")):
        pdfs.append(
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256(path.read_bytes()),
            }
        )
    report = {
        "schema": "veloforesight.local-paper-candidate-audit.v1",
        "submission_identity": "UNVERIFIED",
        "old_manifest_status_is_not_submission_proof": True,
        "current_source": audit_tree(current_root),
        "source_zip": zip_audit,
        "local_pdf_candidates": pdfs,
    }
    target = archive_root / "provenance" / "PAPER_CANDIDATE_AUDIT.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = lambda checks: {
        status: sum(x["status"] == status for x in checks)
        for status in ("MATCH", "MISMATCH", "MISSING")
    }
    print("current", summary(report["current_source"]["files"]))
    print("zip", summary(report["source_zip"]["entries"]))
    print("pdf_candidates", len(pdfs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
