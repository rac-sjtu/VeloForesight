# Validation of the method release

This page records **interface checks**, not a reproduction of full DrawBench200, FULL946, or official VBench benchmark scores. The source was checked out cleanly from the private `release/method` branch; local checkpoints and evaluation weights were supplied separately. No historical full-run result was changed.

## Environment and CPU checks

- Linux runtime: Python 3.10.20, PyTorch 2.7.1+cu128, Diffusers 0.34.0, Transformers 4.51.1; three RTX PRO 6000 Blackwell GPUs were available for the isolated checks.
- A separate clean Windows Python 3.12 environment installed the pinned userspace requirements with CPU PyTorch. `pip check`, the video Hydra CLI, four one-sample dry-run plans, `tools/check_method_release.py`, and `tools/check_profiles.py` passed.
- `tools/check_wan_release_coordinate.py` exercised the release predictor with a nonlinear sigma path. Its trend and mean-interval curvature matched the paper formulas and differed from a step-index counterexample. The actual local Wan UniPC flow scheduler supplied 50 nonuniform normalized sigma-progress coordinates; the GPU method log reported `scheduler coordinate=sigma`. This checks the release wiring, not the provenance of the historical Wan table.

## Offline one-sample generation

Each method run used the example fox prompt, seed 42, a complete local checkpoint, 50 scheduler updates, and a new output directory. The output image or video opened successfully; the saved execution trace matched the profile anchors.

- **FLUX.1-dev:** NFE14, 1024×1024, exact anchors `[0,1,2,3,4,6,8,11,15,20,25,31,38,46]`, 14 physical transformer calls, 36 forecast steps.
- **SD3.5 Large:** NFE10, 1024×1024, exact anchors `[0,1,2,3,4,6,11,19,30,44]`, 10 physical transformer calls, 40 forecast steps. Its exact configured checkpoint revision was freshly downloaded to a separate directory; all 30 files (27,628,311,343 bytes) matched the frozen content hashes before offline loading. This says nothing about historical DrawBench200 runtime-source identity.
- **HunyuanVideo:** NFE13, 61 frames at 960×544, exact anchors `[0,1,2,3,4,6,10,15,21,28,35,42,47]`, 13 guided feature calls.
- **Wan2.1-14B:** NFE9, 81 frames at 832×480, exact anchors `[0,1,2,3,4,7,15,27,42]`, nine conditional plus nine unconditional physical DiT forwards.

For each backbone, a separate Full50 video or image was generated with the same prompt, seed, checkpoint, scheduler, guidance, size, and frame protocol. The reference and method media were checked for valid decoding and paired by SHA256 before scoring.

## Evaluation entry checks

- Image PSNR, SSIM, LPIPS, ImageReward, and CLIP Score completed on one FLUX pair and one SD3.5 pair. The CLIP display rule was `100 × cosine`; `bert-base-uncased`, ImageReward, CLIP ViT-L/14, and LPIPS AlexNet were loaded locally.
- Video PSNR, SSIM, and LPIPS completed on one Wan pair and one Hunyuan pair, with required frame counts and dimensions checked.
- Each of the seven VBench Quality dimension entry points and the CPU aggregator completed for one Wan smoke video and one Hunyuan smoke video using a one-video full-info file. This verifies the interface and aggregation; it is **not** an official dataset-level VBench result.

The generated media, pair manifests, per-sample metrics, and receipts were packaged outside Git as `evidence-53177.tar.gz` (SHA256 `f04a5d057885f35e810207c20f02d5e8084d4063ed1fabce08e33a3f91ad43ce`) and copied off the test host. Checkpoint weights and full experiment videos are not in the repository. The release source is a post-submission interface; historical source correspondence remains tracked in [internal provenance records](../provenance/PRIMARY_METHOD_SOURCE_STATUS.md).
