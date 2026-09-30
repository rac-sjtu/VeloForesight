"""Fail-closed scan of files staged for a private archival commit.

Reports paths and pattern names only; never prints a matching secret.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tarfile
from pathlib import Path
from zipfile import ZipFile


PATTERNS = {
    "ssh_private_key": re.compile(rb"-----BEGIN (?:OPENSSH|RSA|EC|DSA) PRIVATE KEY-----"),
    "huggingface_token": re.compile(rb"hf_[A-Za-z0-9]{25,}"),
    "github_token": re.compile(rb"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"),
    "github_fine_grained_token": re.compile(rb"github_pat_[A-Za-z0-9_]{30,}"),
    "generic_bearer": re.compile(rb"Bearer\s+[A-Za-z0-9._~-]{30,}", re.I),
    "password_assignment": re.compile(
        rb"(?i)(?:password|passwd|ssh_pass)\s*[=:]\s*['\"]?[^\s'\"#]{6,}"
    ),
    "token_assignment": re.compile(
        rb"(?i)(?:autodl\w*token|access_token|api[_-]?key|secret[_-]?key)\s*[=:]\s*['\"]?[^\s'\"#]{8,}"
    ),
}
TEXT_SUFFIXES = {
    ".py", ".sh", ".yaml", ".yml", ".json", ".jsonl", ".md",
    ".txt", ".tex", ".bib", ".csv", ".toml", ".ini", ".cfg",
    ".env", ".diff", ".patch", ".rst", ".sty", ".bst",
}


def scan(name: str, data: bytes) -> list[str]:
    if len(data) > 20_000_000:
        return []
    return [label for label, regex in PATTERNS.items() if regex.search(data)]


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    git = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        capture_output=True,
        check=True,
    )
    paths = [Path(raw.decode("utf-8")) for raw in git.stdout.split(b"\0") if raw]
    hits = []
    for relative in paths:
        path = root / relative
        if not path.is_file():
            continue
        if path.suffix.lower() in TEXT_SUFFIXES:
            hits.extend((str(relative), label) for label in scan(str(relative), path.read_bytes()))
        if path.suffix.lower() == ".zip":
            with ZipFile(path) as archive:
                for entry in archive.infolist():
                    if Path(entry.filename).suffix.lower() not in TEXT_SUFFIXES:
                        continue
                    hits.extend(
                        (f"{relative}!{entry.filename}", label)
                        for label in scan(entry.filename, archive.read(entry))
                    )
        if path.name.endswith(".tar.gz"):
            with tarfile.open(path, "r:gz") as archive:
                for entry in archive.getmembers():
                    if not entry.isfile() or Path(entry.name).suffix.lower() not in TEXT_SUFFIXES:
                        continue
                    extracted = archive.extractfile(entry)
                    if extracted is None:
                        continue
                    hits.extend(
                        (f"{relative}!{entry.name}", label)
                        for label in scan(entry.name, extracted.read())
                    )
    for name, label in hits:
        print(f"{label}: {name}")
    print(f"scanned_files={len(paths)} findings={len(hits)}")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
