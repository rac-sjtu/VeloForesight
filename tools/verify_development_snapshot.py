#!/usr/bin/env python3
"""Verify copied candidate source hashes and syntax without importing GPU code."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "method" / "development_snapshot"
MANIFEST = SNAPSHOT / "SOURCE_SHA256.json"


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    actual = {
        p.relative_to(SNAPSHOT).as_posix()
        for p in SNAPSHOT.rglob("*")
        if p.is_file() and p.suffix in {".py", ".yaml"}
    }
    expected = set(manifest["files"])
    if actual != expected:
        raise ValueError(f"Snapshot file list differs: missing={expected-actual}, extra={actual-expected}")
    for name, record in manifest["files"].items():
        data = (SNAPSHOT / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != record["sha256"] or len(data) != record["bytes"]:
            raise ValueError(f"Hash/size mismatch: {name}")
        if name.endswith(".py"):
            compile(data, name, "exec")
    print(f"PASS: {len(expected)} candidate source files hash and syntax checked; production identity unverified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
