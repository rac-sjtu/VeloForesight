# VeloForesight private reproduction archive

This repository is a private staging archive for the submitted VeloForesight study. It currently contains a **candidate** manuscript source/PDF and selected local evidence. The exact submitted PDF/source pairing and the original production code have not yet been confirmed; see [provenance/SUBMISSION_STATUS.md](provenance/SUBMISSION_STATUS.md). Nothing here changes the submitted paper or experiment outputs.

The intended immutable tag is `submission-v1`. It will be created only after the submitted PDF and its matching source are identified by the submission record. The intended `postsubmission/reproducibility` branch will start from that tag and hold documentation, command-line wrappers, environment files, and table-generation entry points. Until then, the staging branch is named `candidate/local-archive` and must not be cited as the submitted snapshot.

## What is available now

- `paper/candidate_current/` is a copy of the current local LaTeX tree, including `paper/sections`, `paper/generated`, figures, bibliography, and ICLR template files. It is not identified as the submitted revision.
- `paper/candidate_source_package/source.zip` is a separate local source-package candidate.
- `paper/candidate_latest_local.pdf` is a local PDF candidate, not a verified OpenReview submission.
- `evidence/` holds existing local Figure 3, Wan ablation, DrawBench200 baseline, and Wan protocol artifacts. Each source is described in [evidence/README.md](evidence/README.md).
- `baselines/image_drawbench200/` is the unchanged runner and frozen configuration retrieved from 24928 for the eight TaylorSeer/VDE adapted image baseline arms. Its [README](baselines/image_drawbench200/README.md) gives the exact offline path setup, dependency snapshot and a one-prompt inference command. It is not the primary VeloForesight image implementation.
- [provenance/RESULT_SOURCE_INDEX.md](provenance/RESULT_SOURCE_INDEX.md) maps the requested tables to available records and marks aggregate-only gaps.
- `tools/audit_local_candidates.py` checks the current source and ZIP against an older source-package manifest. Its mismatches are evidence of version drift, not a reason to alter the paper.
- `tools/scan_sensitive.py` checks Git-tracked/untracked candidates without printing matching credential text.

Run the two available CPU-only checks from the repository root:

```bash
python tools/audit_local_candidates.py
python tools/check_paper_source_files.py
python tools/scan_sensitive.py
python tools/archive_image_baseline_table.py --out tables/archived_image_baselines
python tools/rebuild_image_drawbench200.py --out tables/drawbench200_rebuilt
python tools/rebuild_wan_six_arm32.py --out tables/wan_six_arm32_rebuilt
```

The first image command exports the **already computed** eight-row DrawBench200 aggregate. The second checks the 1,600 original generation metadata files against the per-image fidelity/semantic records and rebuilds all eight means and matched first10×3 speedups on CPU. It does not rerun image scoring from pixels; those image files and weights remain on 24928.
The six-arm command separately reruns the frozen CPU summarizer on copies of 32 per-occurrence observers and six sets of paired metric rows, then checks its Table 3 and Appendix table JSON values against the archived files. It writes only to the new output directory.

The **primary VeloForesight** production entry points, exact per-backbone environment pins, and complete main-table per-sample inputs are still being traced against frozen source identities. **Do not use the local candidate pipeline files in the workspace as a substitute for the recorded production code:** several files have different SHA256 hashes. Primary inference and its final table commands will be documented here only after the matching source and input records are copied and validated.

An older development environment is recorded in [provenance/HISTORICAL_ENVIRONMENT.md](provenance/HISTORICAL_ENVIRONMENT.md), explicitly separate from final per-backbone environment pins. Upstream attribution and license handling are noted in [THIRD_PARTY.md](THIRD_PARTY.md).

Model checkpoints, evaluation weights, complete videos, conda environments, and caches are deliberately excluded from Git. The future runtime will require explicit local paths, `HF_HUB_OFFLINE=1`, and `TRANSFORMERS_OFFLINE=1`; no command will implicitly fetch weights.
