# VeloForesight private reproduction archive

This repository is a private staging archive for the submitted VeloForesight study. It currently contains a **candidate** manuscript source/PDF and selected local evidence. The exact submitted PDF/source pairing and the original production code have not yet been confirmed; see [provenance/SUBMISSION_STATUS.md](provenance/SUBMISSION_STATUS.md). Nothing here changes the submitted paper or experiment outputs.

The intended immutable tag is `submission-v1`. It will be created only after the submitted PDF and its matching source are identified by the submission record. The intended `postsubmission/reproducibility` branch will start from that tag and hold documentation, command-line wrappers, environment files, and table-generation entry points. Until then, the staging branch is named `candidate/local-archive` and must not be cited as the submitted snapshot.

## What is available now

- `paper/candidate_current/` is a copy of the current local LaTeX tree, including `paper/sections`, `paper/generated`, figures, bibliography, and ICLR template files. It is not identified as the submitted revision.
- `paper/candidate_source_package/source.zip` is a separate local source-package candidate.
- `paper/candidate_latest_local.pdf` is a local PDF candidate, not a verified OpenReview submission.
- `evidence/` holds existing local Figure 3, Wan ablation, DrawBench200 baseline, and Wan protocol artifacts. Each source is described in [evidence/README.md](evidence/README.md).
- [provenance/RESULT_SOURCE_INDEX.md](provenance/RESULT_SOURCE_INDEX.md) maps the requested tables to available records and marks aggregate-only gaps.
- `tools/audit_local_candidates.py` checks the current source and ZIP against an older source-package manifest. Its mismatches are evidence of version drift, not a reason to alter the paper.
- `tools/scan_sensitive.py` checks Git-tracked/untracked candidates without printing matching credential text.

Run the two available CPU-only checks from the repository root:

```bash
python tools/audit_local_candidates.py
python tools/check_paper_source_files.py
python tools/scan_sensitive.py
python tools/archive_image_baseline_table.py --out tables/archived_image_baselines
python tools/rebuild_wan_six_arm32.py --out tables/wan_six_arm32_rebuilt
```

The image-baseline command exports the **already computed** eight-row DrawBench200 aggregate to CSV and LaTeX; it does not recompute per-image metrics. Its receipt explicitly records this limit.
The six-arm command separately reruns the frozen CPU summarizer on copies of 32 per-occurrence observers and six sets of paired metric rows, then checks its Table 3 and Appendix table JSON values against the archived files. It writes only to the new output directory.

The original production entry points, exact environment pins, and full per-sample inputs are being traced against the frozen source identities. **Do not use the local candidate pipeline files in the workspace as a substitute for the recorded production code:** several files have different SHA256 hashes. Runnable inference and all final table commands will be documented here only after the matching source and input records are copied and validated.

Model checkpoints, evaluation weights, complete videos, conda environments, and caches are deliberately excluded from Git. The future runtime will require explicit local paths, `HF_HUB_OFFLINE=1`, and `TRANSFORMERS_OFFLINE=1`; no command will implicitly fetch weights.
