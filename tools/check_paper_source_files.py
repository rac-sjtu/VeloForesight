"""Check local LaTeX candidate references without modifying or compiling it."""

from __future__ import annotations

import re
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "paper" / "candidate_current" / "paper"
    files = [root / "main.tex", *(root / "sections").glob("*.tex")]
    missing = []
    checked = 0
    for source in files:
        for line in source.read_text(encoding="utf-8").splitlines():
            if line.lstrip().startswith("%"):
                continue
            for kind, name in re.findall(r"\\(input|includegraphics|bibliography)(?:\[[^]]*\])?\{([^}]+)\}", line):
                if kind == "bibliography":
                    candidates = [root / (part + ".bib") for part in name.split(",")]
                elif kind == "includegraphics":
                    base = root / name
                    candidates = [base] if base.suffix else [base.with_suffix(ext) for ext in (".pdf", ".png", ".jpg")]
                else:
                    base = root / name
                    candidates = [base] if base.suffix else [base.with_suffix(".tex")]
                checked += 1
                if not any(path.is_file() for path in candidates):
                    missing.append((source.relative_to(root).as_posix(), kind, name))
    if missing:
        for source, kind, name in missing:
            print(f"MISSING {source} {kind} {name}")
        raise SystemExit(1)
    print(f"PASS sources={len(files)} references={checked}")


if __name__ == "__main__":
    main()
