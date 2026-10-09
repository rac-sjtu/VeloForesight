# Primary-method source reconciliation (post-submission)

This is a content inspection of the material currently in this archive and the
local `../work` copies. It does not identify a submitted or FULL946 production
tree. A SHA256 mismatch cannot be classified against a frozen version when that
version's bytes are absent. The `submission-v1` tag remains separate.

## Wan2.1-14B

- **Available code:** `method/development_snapshot/src/pipelines/wan_pipeline.py`,
  `wan_forward.py`, `velocity_schedule.py`, and
  `src/text_to_video_full946_indexed.py`; their local origin is
  `../work/wan_simple_shrink_cap_nfe9/payload/exec`. The matching `src/utils`
  support files are included in the snapshot. This is a development candidate.
- **Known executed but different scope:**
  `evidence/wan_ablation/code/wan_ev_final_replay.py` ran a 32-occurrence
  same-state donor diagnostic and imports the external frozen tree
  `/root/autodl-tmp/HOLDLAST_WAN_20260920/code/holdlast_spectrum/src`.
  Its source hashes are in `evidence/wan_ablation/config/PREFLIGHT_RECEIPT.json`.
  The FULL946 NFE9/13 video manifests are indexed in
  `evidence/wan_main_protocol/`; they do not contain the pipeline source.
- **Configuration:** `profiles/wan2_1_14b.json` records the candidate-paper
  NFE9/13 anchors, normalized scheduler-noise coordinate and mean-interval
  curvature. The copied `configs/algo/velocity_sccv_sf_9f_late.yaml` instead
  selects an older *ten*-anchor schedule. That is a **parameter/schedule
  difference**, not a formatting change. The wrapper
  `method/run_development_video.py` overrides that list for a one-prompt
  candidate smoke; its final-production identity is unverified.
- **Content comparison:** the local
  `../work/wan_simple_shrink_cap_nfe9/frozen/exec/src/pipelines/wan_pipeline.py`
  differs from the copied payload file by an added `simple_cap` branch, its two
  arguments, and a trailing newline. This is an **algorithm branch addition**
  for a separately named ablation; the common branches are otherwise identical
  in that local pair. Neither local file has the old frozen diagnostic SHA256
  `0d0ec823...` in `SOURCE_IDENTITY.wan.json`. The bytes for that frozen file
  are not archived here, so its precise difference from this candidate is
  **not classifiable**. `wan_forward.py` and `velocity_schedule.py` *do* match
  that older diagnostic identity byte-for-byte; this does not establish the
  later main-run pipeline identity.
- **Environment:** `provenance/HISTORICAL_ENVIRONMENT.md` has an older version
  clue. An exact final Wan environment export is absent. The only complete
  conda export in this repo belongs to the later image baseline host.
- **Missing for production:** exact FULL946 `wan_pipeline.py`, its source
  manifest/launch receipt, matching NFE9/13 config and prompt/seed manifest,
  checkpoint mapping, and environment export.

## HunyuanVideo

- **Available code:** `method/development_snapshot/src/pipelines/
  hunyuan_pipeline.py`, `hunyuan_forward.py`, `velocity_schedule.py`, and the
  same video entry above; candidate model YAML is `configs/model/hunyuan.yaml`.
- **Configuration:** `profiles/hunyuanvideo.json` separately records the
  candidate-paper sampling-step coordinate, legacy latest-interval curvature,
  NFE9/13 anchors, 61 frames, and one guided feature-call branch. The copied
  algo YAML has the unrelated older ten-anchor schedule.
- **Content comparison:** both `hunyuan_pipeline.py` and
  `hunyuan_forward.py` disagree with the older diagnostic hashes in
  `SOURCE_IDENTITY.wan.json`. All available local copies of those two *current*
  files have the same bytes. An earlier local `hunyuan_pipeline.py` backup
  lacks 544 later lines, including an optional HY-RAVR route. This establishes
  **algorithm-scope drift among local revisions**, not the contents of the
  frozen diagnostic version: its bytes are absent, so the specific mismatch
  to that version is **not classifiable**. The matching
  `hunyuan_pipeline_taylor.py` is a TaylorSeer baseline, not the VF method.
- **Environment:** exact final Hunyuan package export is absent; the image
  baseline conda export must not be applied by default.
- **Missing for production:** exact FULL946 Hunyuan pipeline/forward source
  and launch receipt, NFE9/13 runtime configs, frozen prompt/seed records,
  checkpoint mapping, and environment export.

## FLUX.1-dev

- **Available code:** `method/development_snapshot/src/pipelines/flux_forward.py`
  and `src/text_to_image.py`, with `configs/model/flux.yaml`. The forward file
  matches the older frozen *diagnostic* hash in `SOURCE_IDENTITY.wan.json`.
- **Actual content:** `text_to_image.py` binds only `nocache` and `spectrum`;
  it rejects other method names and contains no VF velocity-skip setup. The
  matching hash therefore does **not** make it a primary VF image runner.
  `baselines/image_drawbench200/image_generate.py` is a later adapted
  TaylorSeer/VDE runner, not VF.
- **Configuration:** `profiles/flux1_dev.json` and
  `baselines/image_drawbench200/FREEZE.json` give the DrawBench200 prompts,
  seed and actual NFE10/14 anchor lists. The primary image predictor's exact
  coordinate/curvature implementation is not present. The executed baseline
  environment is `environments/velof_image_conda_24928.txt`, not a verified
  primary VF environment.
- **Missing for production:** the VF FLUX image runner/forward modifications,
  final launch/config receipt, and primary environment export. No primary VF
  inference command is asserted.

## SD3.5 Large

- **Available code:** `method/development_snapshot/src/pipelines/sd3_pipeline.py`,
  `sd3_forward.py`, `src/text_to_image.py`, and `configs/model/sd3-5.yaml`.
  The two pipeline files match the older frozen diagnostic hashes.
- **Actual content:** the image entry binds only `nocache` and `spectrum`, not
  VF; its SD3 pipeline/forward code in this snapshot is consequently a
  Spectrum-era candidate. The adapted TaylorSeer/VDE baseline runner is
  separate and cannot be promoted to the VF method.
- **Configuration:** `profiles/sd35_large.json` and the image `FREEZE.json`
  preserve actual DrawBench200 prompts, seed and NFE10/14 anchor lists;
  the primary VF predictor coordinate/curvature binding is unverified.
- **Missing for production:** the VF SD3.5 image runner/forward modifications,
  final launch/config receipt, and primary environment export. No primary VF
  inference command is asserted.

## Available one-prompt candidate commands

These commands inspect the saved video development implementation. They do not
regenerate a paper result. `--execute` requires an explicitly chosen idle GPU,
a complete local checkpoint, and a new/empty output directory. Without it the
entry only prints the plan and validates its anchor list on CPU.

```bash
python method/run_development_video.py --backbone wan --budget 9 \
  --checkpoint /local/Wan2.1-14B --prompts /local/prompts.txt \
  --output /local/new-smoke --gpu 0 --execute
python method/run_development_video.py --backbone hunyuan --budget 13 \
  --checkpoint /local/HunyuanVideo --prompts /local/prompts.txt \
  --output /local/new-smoke --gpu 0 --execute
```

The source and profile correspondence is still incomplete. In particular, a
successful candidate smoke would demonstrate this archived implementation's
ability to run, not prove that it produced the submitted tables.
