# Primary-method source reconciliation (post-submission)

This is a read-only recovery from host 27838 on 2026-10-09. It compares actual file contents and execution binding, not just modification times. `submission-v1` remains separate: no recovered tree has been proven identical to the submitted source package or every final main-table run.

## Wan2.1-14B

The host contains an executed Wan SPGS NFE9/13 FULL946 source tree at `/root/autodl-tmp/VeloForesight/final_unified_global_base_20260828/full946_exec/{src,configs}`. The original launcher `/root/autodl-tmp/spgs_nfe9_13_20260902/scripts/run_spgs_wan_full946.sh` pin-checks the actual driver, Wan pipeline/forward and schedule manifest, then invokes both FULL946 arms. Copies are in `method/frozen_video_20260902/`. `method/run_wan_spgs.py` is an offline one-prompt replay of that command; its default is a non-GPU dry run.

The recovered `wan_pipeline.py` differs from the earlier development candidate. The latter adds six controlled-ablation branches and a separate `simple_cap` branch to `_velocity_skip_predict_raw`. These are algorithm branches, not comment/path changes. The recovered `wan_forward.py`, indexed driver and nearly all other Python files match the development snapshot byte-for-byte. The candidate's `text_to_video_trace.py` also differs but is not the indexed FULL946 driver.

**Unresolved source-to-paper issue:** the executed SPGS launcher explicitly passes `++algo.velocity_skip_time_parameterization=step`; the candidate manuscript labels main Wan as normalized scheduler-noise progress. A later source check found that the archived indexed driver accepts this Hydra override but does **not** assign it to `pipeline.transformer`, so the launcher text alone does not establish the actual coordinate used by that run. The release driver on `release/method` explicitly wires the field and selects scheduler/sigma for Wan; this is a post-submission interface correction and not evidence of historical main-table identity. The recovered SPGS files must not be silently promoted to the paper's main Wan source. A receipt or original launch trace for the paper's main Wan NFE9/13 rows is still needed. The older diagnostic hash `0d0ec823...` is another distinct identity and is not resolved by this copy.

## HunyuanVideo

The recovered `hunyuan_pipeline.py` and `hunyuan_forward.py` match the existing `method/development_snapshot/` copies byte-for-byte. They also match hashes pinned in the recovered `run_spgs_stage16_generation.sh` and `run_spgs_stage56_generation.sh` launchers. This proves executed stage16/56 source identity. The older diagnostic identity in `SOURCE_IDENTITY.wan.json` still differs; its bytes are absent, so the specific difference cannot be classified.

No corresponding final Hunyuan NFE9/13 FULL946 launch/source receipt was located on 27838. Keep final-paper correspondence unverified. `method/run_development_video.py` remains a clearly labeled one-prompt candidate, not a claim about final Hunyuan results.

## FLUX.1-dev and SD3.5 Large

Host 27838 has actual VeloForesight image core/runner sources under `/root/autodl-tmp/VeloForesight_image/flux_sprint_20260830/flux_core_original/` and `.../sd35_sprint_20260830/scripts/`. Exact selected copies are in `method/image_sprint_20260830/{flux,sd35}/`. The two `image_ours_core_flux.py` files have identical bytes. Both controlled runners bind `UnifiedFluxCore` for `--mode ours`, reset it per prompt, use image NFE10/14 anchor lists, and require local offline checkpoints. This is substantively different from the old `src/text_to_image.py` candidate, which binds only `nocache` and `spectrum`; the difference is algorithm/interface code, not naming.

The FLUX sprint's `FLUX_ORIGINAL_CORE_INTERFACE_DIFF_AUDIT.json` on 27838 reported PASS for interface AST checks. The image directories did not contain final DrawBench200 generation receipts, so correspondence to every paper image row remains unverified. The archived runners have real CLI entry points and can use complete local checkpoints, but no GPU smoke was run here. See `method/image_sprint_20260830/README.md` for commands and the Spectrum source-path caveat.

## Environments and remaining evidence

The executed Wan launcher names `/root/miniconda3/envs/spectrum/bin/python`. On 27838 this environment currently reports Python 3.10.20, PyTorch 2.7.1+cu128, CUDA 12.8 userspace, Diffusers 0.34.0 and Transformers 4.51.1. This is a current observation, not an immutable historical `conda list --explicit` export. The image sprint environments and final paper source mappings need their own execution receipts/exports. No model weights or videos were copied into Git.

`tools/check_recovered_sources.py` checks key source hashes and schedules on CPU. It does not assert metric reproduction or pixel equivalence.
