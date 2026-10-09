# VeloForesight: method release candidate

This **private** `release/method` branch provides one-sample, offline VeloForesight inference entries for Wan2.1-14B, HunyuanVideo, FLUX.1-dev, and SD3.5 Large. The first runnable task is below; batch scoring and archived experiment material follow. These are post-submission interfaces assembled from recovered code. They have not been proven byte-identical to the source that generated every manuscript row. The unchanged candidate archive remains on `candidate/local-archive`; the separately verified `submission-v1` tag is pending.

## Generate one sample

Use Linux with a complete local Diffusers-format checkpoint and a verified idle CUDA GPU. `--checkpoint` must point to a directory containing `model_index.json`; no command fetches model weights. Set the actual path for one backbone, keep a new output directory for each run, and use the offline flags:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1
export WAN_CKPT=/local/checkpoints/Wan2.1-14B-Diffusers
export HY_CKPT=/local/checkpoints/HunyuanVideo-Diffusers
export FLUX_CKPT=/local/checkpoints/FLUX.1-dev
export SD35_CKPT=/local/checkpoints/SD3.5-Large

# Review the resolved plan on CPU first; omit --execute and --gpu.
python method/run_video.py --backbone wan --budget 9 --checkpoint "$WAN_CKPT" \
  --prompt-file examples/one_prompt.txt --seed 42 --output output/wan-nfe9

# Generate exactly one sample on a checked idle GPU 0.
python method/run_video.py --backbone wan --budget 9 --checkpoint "$WAN_CKPT" \
  --prompt-file examples/one_prompt.txt --seed 42 --output output/wan-nfe9 --gpu 0 --execute
```

Other backbone commands use the same local-path and output rules:

```bash
python method/run_video.py --backbone hunyuan --budget 13 --checkpoint "$HY_CKPT" \
  --prompt-file examples/one_prompt.txt --seed 42 --output output/hy-nfe13 --gpu 0 --execute
python method/run_image.py --backbone flux --budget 14 --checkpoint "$FLUX_CKPT" \
  --prompt "A small red fox standing in a sunlit forest clearing." --seed 42 \
  --output output/flux-nfe14 --gpu 0 --execute
python method/run_image.py --backbone sd35 --budget 10 --checkpoint "$SD35_CKPT" \
  --prompt "A small red fox standing in a sunlit forest clearing." --seed 42 \
  --output output/sd35-nfe10 --gpu 0 --execute
```

`--budget` also accepts video 9/13 or image 10/14. The image outputs are `image.png` and `stats.json`; video outputs contain one MP4 and its JSON receipt. Entries print their full resolved plan, including prompt, seed, anchors, scheduler, size, feedback parameters, and expected physical calls. They refuse missing checkpoints and nonempty output locations. They require **50 scheduler updates** even when fewer exact transformer refreshes are used. Loading happens once per invocation; scoring time is excluded from the recorded generation time. The image runner uses native Diffusers `prepare_latents` with a CPU-seeded generator. For a different prompt, edit a copy of `examples/one_prompt.txt` or use the image `--prompt` option.

## Configurations and implementation identity

The machine-readable settings are in `profiles/`. All four use SCCV trend/curvature prediction, residual calibration (gain 0.28, EMA retention 0.82, relative cap 0.018), StateCons (strength 0.35, cap 0.05), and CGA-B gain modulation (range 0.65–1.40, final relative cap 0.065). The image core keeps the recovered `FrozenCoreConfig` constants and does not import Spectrum, VDE, or TaylorSeer.

| Backbone | Sizes / guidance | NFE / zero-based exact anchors | Prediction coordinate / curvature | Exact-call accounting |
| --- | --- | --- | --- | --- |
| Wan2.1-14B | 832×480, 81 frames, 16 fps, CFG 5 | 9: `[0,1,2,3,4,7,15,27,42]`; 13: `[0,1,2,3,4,6,9,12,17,23,30,38,45]` | normalized scheduler-noise sigma; mean anchor interval | separate CFG branches: 18/26 physical DiT forwards |
| HunyuanVideo | 960×544, 61 frames, 24 fps, guidance 6 | 9: `[0,1,2,3,4,8,18,32,45]`; 13: `[0,1,2,3,4,6,10,15,21,28,35,42,47]` | sampling-step; legacy latest-anchor interval | one guided feature call per exact anchor: 9/13 |
| FLUX.1-dev | 1024×1024, guidance 3.5 | 10: `[0,1,2,3,4,6,11,19,30,44]`; 14: `[0,1,2,3,4,6,8,11,15,20,25,31,38,46]` | normalized scheduler sigma; mean anchor interval | native guidance embedding, 10/14 full transformer calls |
| SD3.5 Large | 1024×1024, CFG 7 | same image 10/14 lists above | normalized scheduler sigma; mean anchor interval | native pipeline CFG, 10/14 full transformer calls |

Wan uses a UniPC flow scheduler (50 updates); Hunyuan and both images use their local Diffusers flow scheduler (50 updates). Wan video runs in bf16 with fp32 VAE, Hunyuan bf16, FLUX bf16, and SD3.5 loads the fp16 checkpoint variant into bf16. All examples use seed 42; use the frozen per-occurrence seed manifest for a DrawBench200 run. Each sample resets predictor and feedback state. `method/runtime_video/` is a method-only copy of recovered adapters with dormant baseline branches, isolated from `baselines/`. The release driver now explicitly binds Wan's scheduler/sigma coordinate to its transformer and fails if the scheduler cannot supply sigma coordinates. The archived indexed driver did not bind that Hydra field, despite a `step` override in a saved launcher. Thus the release entry is a **post-submission interface correction**, not evidence of which coordinate produced the historical Wan main table. Hunyuan selects its saved legacy step predictor. See `provenance/PRIMARY_METHOD_SOURCE_STATUS.md` for unresolved identity questions.

## Environment

Use an isolated environment with a CUDA-matched PyTorch build. The recovered Wan environment was observed with Python 3.10.20, PyTorch 2.7.1+cu128, Diffusers 0.34.0, and Transformers 4.51.1. These observations do **not** validate all four runtime environments. Install a compatible PyTorch **before** the requirements below; otherwise pip may select a newer unverified version through `accelerate`. Check `torch.cuda.is_available()` on the intended generation GPU before running `--execute`. With a compatible PyTorch already installed:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pip install -r environments/method-minimal.txt
python -c "import torch, diffusers, transformers, hydra; print(torch.__version__, diffusers.__version__, transformers.__version__)"
python tools/check_method_release.py
python tools/check_wan_release_coordinate.py
```

Evaluation additionally needs locally installed OpenCV, scikit-image, LPIPS, ImageReward v1.0, OpenAI CLIP ViT-L/14, and for video the official VBench checkout and its cached weights. Their models must be supplied locally. No running experimental environment is modified by this repository.

## Evaluate saved outputs

For DrawBench200, retain the frozen prompt order and **per-occurrence** seeds in `baselines/image_drawbench200/FREEZE.json`. Keep Full50 and method outputs in separate numbered folders. The pair builder verifies every image hash and any nearby `stats.json`; it writes a new manifest:

```bash
python method/build_image_pairs.py --freeze baselines/image_drawbench200/FREEZE.json \
  --backbone FLUX --reference-template '/data/full50/{index:04d}/image.png' \
  --prediction-template '/data/velof/{index:04d}/image.png' \
  --out output/flux-pairs.json
python method/evaluate_image.py --pairs output/flux-pairs.json --expected-count 200 \
  --torch-cache /local/torch-cache --hf-cache /local/hf-cache \
  --imagereward-weights /local/ImageReward.pt \
  --imagereward-config /local/med_config.json --clip-weights /local/ViT-L-14.pt \
  --gpu 0 --out output/flux-image-metrics
```

The evaluator writes per-image PSNR, SSIM, LPIPS, ImageReward, and CLIP (`100×cosine`) plus equal-weight means. It does not generate images. The Hugging Face cache must already contain `bert-base-uncased`, which ImageReward loads internally; the evaluator sets `HF_HOME` to `--hf-cache` before importing it. A one-sample evaluation is possible with a one-record pair JSON and `--expected-count 1`. The archived adapted-baseline DrawBench200 table can be rebuilt without GPU or model files using `python tools/rebuild_image_drawbench200.py --out output/archived-image-table`; this rebuilds the **saved baseline** records and must not be described as newly scoring VeloForesight images.

For video fidelity, write a JSON list of records with `index`, `prompt`, `seed`, `reference_video`, `prediction_video`, `reference_sha256`, and `prediction_sha256`. Every reference must be the same-backbone, same-occurrence Full50 video. Then run:

```bash
python method/evaluate_video_fidelity.py --backbone wan --pairs /data/wan-pairs.json \
  --torch-cache /local/torch-cache --gpu 0 --out output/wan-fidelity
```

This checks file hashes, frame size and frame count, and writes per-video/mean PSNR, SSIM and LPIPS. The exact LPIPS AlexNet weight must already be under `/local/torch-cache/hub/checkpoints/`. Different backbones have distinct frame protocols. The archived Wan six-arm CPU table can be rebuilt with `python tools/rebuild_wan_six_arm32.py --out output/wan-ablation-table`.

The VBench entry accepts a frozen **official full-info JSON** whose rows map each occurrence to its dimension and existing video. Run each of the seven Quality dimensions on an idle GPU with a complete local VBench checkout/cache, then aggregate on CPU:

```bash
python method/evaluate_vbench.py score-dimension --info /data/full_info.json \
  --vbench-root /local/VBench --cache-root /local/vbench-cache \
  --dimension subject_consistency --gpu 0 --out output/vbench-quality
# Repeat score-dimension for background_consistency, temporal_flickering,
# motion_smoothness, dynamic_degree, aesthetic_quality, imaging_quality.
python method/evaluate_vbench.py aggregate --out output/vbench-quality
```

Each dimension checks the exact unique input/output video-path population and records source/model receipts. The CPU aggregator applies the saved official seven-dimension normalization and the 0.5 dynamic-degree weight. It refuses a missing dimension or mixed full-info hashes. `QUALITY_SUMMARY.json` is a percentage. Pairing manifests, generation receipts, and metric outputs must be kept with any reported result. No latency or speedup should be inferred from NFE alone; match generation-timing samples and a Full50 denominator before claiming speedup.

## Status and archive

On 2026-10-10, the remote `release/method` branch was cloned into a clean checkout and tested without reading files from the older checkout. An isolated Windows Python 3.12 environment installed PyTorch 2.7.1+cpu and the pinned userspace requirements; `pip check`, the underlying video Hydra CLI, four one-sample dry-run plans, `tools/check_method_release.py`, and `tools/check_profiles.py` passed. The CPU-only `tools/check_wan_release_coordinate.py` exercised the actual Wan scheduler-coordinate helper and predictor with a nonlinear sigma path: the output equaled the paper's trend and mean-interval curvature formula and differed from step-index prediction. It does **not** establish that the historical Wan table used this post-submission interface.

The clean release checkout was also staged on an authorized host with three idle RTX PRO 6000 Blackwell GPUs, using the existing Python 3.10.20 / PyTorch 2.7.1+cu128 / Diffusers 0.34.0 / Transformers 4.51.1 environment and explicit local checkpoints. With offline loading, one FLUX NFE14 image (1024×1024, 14 transformer calls), one SD3.5 NFE10 image (1024×1024, 10 transformer calls), one Hunyuan NFE13 video (61 frames at 960×544, 13 calls), and one Wan NFE9 video (81 frames at 832×480, nine conditional plus nine unconditional calls) were generated and opened. Their executed anchors matched their profiles. One same-prompt, same-seed Full50 reference per backbone was generated separately for this smoke; the one-pair image and video fidelity entry points passed. The image checks exercised PSNR, SSIM, LPIPS, ImageReward and CLIP; the two video checks exercised PSNR, SSIM and LPIPS. All seven VBench Quality dimension entry points and the CPU aggregator completed on a **single smoke video** for each video backbone using a one-video full-info file. These are interface checks, not DrawBench200 or official VBench benchmark results. Smoke outputs and metric receipts remain outside Git under `/root/autodl-tmp/VELO_RELEASE_SMOKE_20261010/` on that host; a small evidence tarball was also SHA256-copied to the task workspace outside Git.

Wan's release driver logged `scheduler coordinate=sigma` during GPU generation. Separately, `tools/check_wan_release_coordinate.py` compared the predictor against the paper's trend and mean-interval curvature calculation and a step-index counterexample; the actual local UniPC flow scheduler yielded 50 nonuniform normalized sigma-progress coordinates and the configured exact anchors. These tests validate the **post-submission release wiring**, not the historical Wan main-table source identity. For SD3.5, the historical source host was unavailable: the exact configured revision was freshly downloaded to a separate local directory and all 30 files (27,628,311,343 bytes) matched the frozen content hashes before the offline smoke. The SD3.5 method trace recorded anchors `[0,1,2,3,4,6,11,19,30,44]`, 10 physical transformer calls, and 40 skipped predictions; its one-pair Full50 image evaluator returned `PASS` for all five metrics. This verifies the release entry and evaluator on one example, not historical DrawBench200 source identity or its reported quality. The release branch does not create or certify `submission-v1`.

The existing private archive still contains `paper/`, `evidence/`, historical audit notes, development snapshots, and optional adapted baselines. They are retained for provenance, not required to import the main method entry. Check `THIRD_PARTY.md` before redistributing upstream adaptations. Model checkpoints, full videos, evaluation weights and environment folders remain outside Git.
