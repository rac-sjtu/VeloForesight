# VeloForesight private reproduction archive

This repository is a private post-submission reproduction archive for the VeloForesight study. It contains a **candidate** manuscript source/PDF, selected local evidence, a separately identified development source snapshot, and CPU-only verification tools. The exact submitted PDF/source pairing and the original production code have not yet been confirmed; see [provenance/SUBMISSION_STATUS.md](provenance/SUBMISSION_STATUS.md). Nothing here changes the submitted paper or experiment outputs.

`candidate/local-archive` is the unchanged local-archive candidate at `040cf94c0f81e253f3b867468843e28e639d8b1a`. This `postsubmission/reproducibility` branch starts from that candidate and adds documentation, source indexing, and verification. The immutable `submission-v1` tag will be created separately only after the actual submitted PDF and matching source are identified by a submission record. The candidate branch must not be cited as the submitted snapshot.

## What is available now

- `paper/candidate_current/` is a copy of the current local LaTeX tree, including `paper/sections`, `paper/generated`, figures, bibliography, and ICLR template files. It is not identified as the submitted revision.
- `paper/candidate_source_package/source.zip` is a separate local source-package candidate.
- `paper/candidate_latest_local.pdf` is a local PDF candidate, not a verified OpenReview submission.
- `evidence/` holds existing local Figure 3, Wan ablation, DrawBench200 baseline, and Wan protocol artifacts. Each source is described in [evidence/README.md](evidence/README.md).
- `baselines/image_drawbench200/` is the unchanged runner and frozen configuration retrieved from 24928 for the eight TaylorSeer/VDE adapted image baseline arms. Its [README](baselines/image_drawbench200/README.md) gives the exact offline path setup, dependency snapshot and a one-prompt inference command. It is not the primary VeloForesight image implementation.
- `method/development_snapshot/` holds an earlier 40-file development candidate.
- `method/frozen_video_20260902/` preserves the hash-pinned source and launcher of an **executed Wan SPGS NFE9/13 FULL946** run recovered from host 27838. `method/run_wan_spgs.py` is its one-prompt offline replay entry. Its original command uses a sampling-step coordinate, so its correspondence to the manuscript's normalized-coordinate main Wan rows remains unresolved.
- `method/image_sprint_20260830/` contains recovered executable VeloForesight FLUX and SD3.5 image core/runner candidates. Their final DrawBench200 output identity remains unverified.
- [Primary-method source reconciliation](provenance/PRIMARY_METHOD_SOURCE_STATUS.md) gives exact source locations, execution evidence, content differences, and remaining provenance gaps for all four backbones.
- `profiles/` gives distinct paper-reported Wan, Hunyuan, FLUX and SD3.5 configuration indices, with explicit provenance and uncertainty. It includes the actual displayed anchors, coordinate and curvature distinctions, CFG and physical-call accounting, and a shared scalar-parameter reference. These files are not executable replacements for the original runner configs.
- [provenance/RESULT_SOURCE_INDEX.md](provenance/RESULT_SOURCE_INDEX.md) maps the requested tables to available records and marks aggregate-only gaps.
- `tools/audit_local_candidates.py` checks the current source and ZIP against an older source-package manifest. Its mismatches are evidence of version drift, not a reason to alter the paper.
- `tools/scan_sensitive.py` checks Git-tracked/untracked candidates without printing matching credential text.

Run the two available CPU-only checks from the repository root:

```bash
python tools/audit_local_candidates.py
python tools/check_paper_source_files.py
python tools/scan_sensitive.py
python tools/check_profiles.py
python tools/verify_development_snapshot.py
python tools/check_recovered_sources.py
python tools/archive_image_baseline_table.py --out tables/archived_image_baselines
python tools/rebuild_image_drawbench200.py --out tables/drawbench200_rebuilt
python tools/rebuild_wan_six_arm32.py --out tables/wan_six_arm32_rebuilt
```

The first image command exports the **already computed** eight-row DrawBench200 aggregate. The second checks the 1,600 original generation metadata files against the per-image fidelity/semantic records and rebuilds all eight means and matched first10×3 speedups on CPU. It does not rerun image scoring from pixels; those image files and weights remain on 24928.
The six-arm command separately reruns the frozen CPU summarizer on copies of 32 per-occurrence observers and six sets of paired metric rows, then checks its Table 3 and Appendix table JSON values against the archived files. It writes only to the new output directory.

For a minimal **available adapted-baseline** image inference smoke, use the real entry point described in [the baseline README](baselines/image_drawbench200/README.md) after linking a compatible local checkpoint and reference. From that directory on an idle GPU:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
python image_generate.py --backbone FLUX --arm vde_nfe14 --identity
python image_generate.py --backbone FLUX --arm vde_nfe14 --start 0 --stop 1
```

The same runner accepts `SD35` and arms `taylor_n4`, `taylor_n6`, `vde_nfe10`, and `vde_nfe14`; these are **adapted baselines**, not VeloForesight primary runs.

For the recovered executed **Wan SPGS** arm, a CPU-only dry run verifies the pinned source and prints a one-prompt command without loading weights:

```bash
python method/run_wan_spgs.py --budget 13 --checkpoint /local/Wan2.1-14B \
  --prompts /local/full946_prompts.txt --output /local/new-smoke
```

After checking the source-to-paper coordinate discrepancy in [the provenance note](provenance/PRIMARY_METHOD_SOURCE_STATUS.md), `--gpu 0 --execute` performs one actual offline smoke on an idle GPU with a complete checkpoint and a new output path. The FLUX/SD3.5 original image-sprint commands and source status are in [the image source README](method/image_sprint_20260830/README.md).

For the archived **Wan/Hunyuan development candidate**, this offline wrapper checks a reported NFE9/13 anchor list and prints its one-prompt plan without loading a model:

```bash
python method/run_development_video.py --backbone wan --budget 9 --checkpoint /local/Wan2.1-14B --prompts /local/prompts.txt --output /local/new-smoke
python method/run_development_video.py --backbone hunyuan --budget 13 --checkpoint /local/HunyuanVideo --prompts /local/prompts.txt --output /local/new-smoke
```

Add `--gpu 0 --execute` only after verifying that GPU 0 is idle, the local checkpoint and prompt file exist, and the output location is new. This older wrapper runs the saved **development candidate**. The exact submitted-source mapping and final Hunyuan/image output bindings are still unresolved. The recovered image sprint has a VF binding, unlike the older development `text_to_image.py`; it is labeled a candidate until its final generation receipts are matched.

An older development environment is recorded in [provenance/HISTORICAL_ENVIRONMENT.md](provenance/HISTORICAL_ENVIRONMENT.md), explicitly separate from final per-backbone environment pins. [Environment status](environments/PRIMARY_RUNTIME_STATUS.md) explains which versions are observed and which remain unverified. The actual Linux image-baseline conda package export is [environments/velof_image_conda_24928.txt](environments/velof_image_conda_24928.txt); install it with `conda create --name velof-image --file environments/velof_image_conda_24928.txt`. It is not a verified environment for the four primary VeloForesight backbones. Upstream attribution and license handling are noted in [THIRD_PARTY.md](THIRD_PARTY.md).

Model checkpoints, evaluation weights, complete videos, conda environments, and caches are deliberately excluded from Git. The future runtime will require explicit local paths, `HF_HUB_OFFLINE=1`, and `TRANSFORMERS_OFFLINE=1`; no command will implicitly fetch weights.
