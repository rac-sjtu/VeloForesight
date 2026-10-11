# VeloForesight

**Structured Admission for Training-Free Flow Acceleration**

VeloForesight accelerates diffusion sampling by evaluating the denoiser at selected exact steps and forecasting its velocity at the remaining steps. A structured trend-and-curvature predictor uses exact-step history; bounded residual and state feedback control the forecast before the original sampler update. The method keeps a 50-step scheduler and requires no model training. This repository provides offline, single-sample inference entries for Wan2.1-14B, HunyuanVideo, FLUX.1-dev, and SD3.5 Large.

![VeloForesight method overview](docs/assets/method_overview.png)

## Installation

Use Linux, Python 3.10, a CUDA GPU, and a complete local Diffusers-format checkpoint for the model you want to run. The four single-sample entries were tested with PyTorch 2.7.1+cu128, Diffusers 0.34.0, and Transformers 4.51.1 on RTX PRO 6000 Blackwell GPUs. The command below installs the observed CUDA 12.8 PyTorch version; choose a [matching PyTorch wheel](https://pytorch.org/get-started/previous-versions/) for a different CUDA setup.

```bash
git clone --branch release/method https://github.com/rac-sjtu/VeloForesight.git
cd VeloForesight
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r environments/method-minimal.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Download the model checkpoints separately and set the paths below to **existing local directories containing `model_index.json`**. The inference entries require offline mode and will not fetch missing weights. Use a new output directory for every run.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1
export WAN_CKPT=/absolute/path/to/Wan2.1-14B-Diffusers
export HY_CKPT=/absolute/path/to/HunyuanVideo-Diffusers
export FLUX_CKPT=/absolute/path/to/FLUX.1-dev
export SD35_CKPT=/absolute/path/to/SD3.5-Large
```

Evaluation requires additional local metric packages, weights, and (for VBench) a local VBench checkout. The evaluation commands below name every required path. Single-sample generation and scoring were checked on all four backbones; see [validation details](docs/validation.md).

## Quick Start

After setting `FLUX_CKPT` above, generate one FLUX.1-dev image on an idle GPU 0:

```bash
python method/run_image.py --backbone flux --budget 14 --checkpoint "$FLUX_CKPT" \
  --prompt "A small red fox standing in a sunlit forest clearing." --seed 42 \
  --output output/flux-nfe14 --gpu 0 --execute
```

The result is `output/flux-nfe14/image.png` with an accompanying `stats.json` containing the executed anchors, physical transformer calls, and timing. Omit `--execute --gpu 0` to print and inspect the resolved plan without generating an image. One invocation generates one sample; it does not run DrawBench200.

## Supported Models

All commands use 50 scheduler updates. `--budget` sets the number of **logical exact steps**, not the number of scheduler updates. Exact zero-based anchors and physical-call accounting differ by backbone:

| Model | Sample settings | Budget → exact anchors | Prediction coordinate / curvature | Physical exact calls |
| --- | --- | --- | --- | --- |
| Wan2.1-14B | 832×480, 81 frames, 16 fps, CFG 5 | 9 → `[0,1,2,3,4,7,15,27,42]`<br>13 → `[0,1,2,3,4,6,9,12,17,23,30,38,45]` | **Normalized scheduler-noise progress**; mean exact-anchor interval | Separate CFG branches: 18 / 26 DiT forwards |
| HunyuanVideo | 960×544, 61 frames, 24 fps, guidance 6 | 9 → `[0,1,2,3,4,8,18,32,45]`<br>13 → `[0,1,2,3,4,6,10,15,21,28,35,42,47]` | Sampling-step; legacy latest-anchor interval | 9 / 13 guided feature calls |
| FLUX.1-dev | 1024×1024, guidance 3.5 | 10 → `[0,1,2,3,4,6,11,19,30,44]`<br>14 → `[0,1,2,3,4,6,8,11,15,20,25,31,38,46]` | Normalized scheduler sigma; mean exact-anchor interval | 10 / 14 transformer calls |
| SD3.5 Large | 1024×1024, CFG 7 | Same image 10 / 14 anchors as FLUX | Normalized scheduler sigma; mean exact-anchor interval | 10 / 14 transformer calls; CFG is batched by the pipeline |

The complete settings and feedback constants are in [`profiles/`](profiles/README.md). Wan uses a UniPC flow scheduler; Hunyuan and the image models use their local Diffusers flow schedulers. The release Wan entry actually binds the normalized sigma coordinate to prediction. See [implementation notes](docs/implementation_notes.md) for the distinction between this post-submission interface and historical source records.

With the checkpoint variables and offline flags set above, the other three sample commands are:

```bash
python method/run_video.py --backbone wan --budget 9 --checkpoint "$WAN_CKPT" \
  --prompt-file examples/one_prompt.txt --seed 42 \
  --output output/wan-nfe9 --gpu 0 --execute

python method/run_video.py --backbone hunyuan --budget 13 --checkpoint "$HY_CKPT" \
  --prompt-file examples/one_prompt.txt --seed 42 \
  --output output/hunyuan-nfe13 --gpu 0 --execute

python method/run_image.py --backbone sd35 --budget 10 --checkpoint "$SD35_CKPT" \
  --prompt "A small red fox standing in a sunlit forest clearing." --seed 42 \
  --output output/sd35-nfe10 --gpu 0 --execute
```

Video runs save one MP4 and a JSON generation receipt; image runs save `image.png` and `stats.json`. Each sample starts with fresh predictor and feedback state. The CLI prints the full resolved plan before execution and rejects a missing checkpoint or an existing output directory.

## Evaluation

Evaluation uses saved outputs and does not regenerate them. Full50 fidelity comparisons must pair the **same backbone, prompt, seed, and occurrence**. A single-sample test of the entries below passed, but it is not a full DrawBench200 or VBench benchmark reproduction.

### Full50 reference generation

Full50 runs the native pipeline for all 50 scheduler updates, without VeloForesight prediction or feedback. Use its output as the PSNR/SSIM/LPIPS paired reference and its **measured, matched** generation time as the speedup denominator. Generating a VeloForesight sample alone does not require Full50; reuse an existing reference when its backbone, checkpoint, prompt, seed, scheduler, guidance, dimensions, frames, and precision match. With the offline flags and checkpoint variables from Installation set, these commands create one reference each on an idle GPU 0:

```bash
python method/run_video.py --backbone wan --full50 --checkpoint "$WAN_CKPT" \
  --prompt-file examples/one_prompt.txt --seed 42 \
  --output output/wan-full50 --gpu 0 --execute

python method/run_video.py --backbone hunyuan --full50 --checkpoint "$HY_CKPT" \
  --prompt-file examples/one_prompt.txt --seed 42 \
  --output output/hunyuan-full50 --gpu 0 --execute

python method/run_image.py --backbone flux --full50 --checkpoint "$FLUX_CKPT" \
  --prompt "A small red fox standing in a sunlit forest clearing." --seed 42 \
  --output output/flux-full50 --gpu 0 --execute

python method/run_image.py --backbone sd35 --full50 --checkpoint "$SD35_CKPT" \
  --prompt "A small red fox standing in a sunlit forest clearing." --seed 42 \
  --output output/sd35-full50 --gpu 0 --execute
```

Use the **same prompt and seed** as the accelerated occurrence you intend to pair. Each command requires a new output directory and records GPU generation time plus observed scheduler-update and transformer-forward counts in its JSON receipt. Video outputs are `output/<model>-full50/full50_<model>_single/*.mp4` with adjacent JSON; image outputs are `output/<model>-full50/image.png` and `stats.json`. Wan Full50 verifies 50 updates and 100 physical DiT calls (two CFG branches); Hunyuan verifies 50 and 50. The image pipelines verify 50 updates and 50 transformer calls each. These Full50 entries have CPU plan and branch checks; their end-to-end GPU execution has not yet been verified. The earlier single-sample evaluation check below used saved references.

### DrawBench200 images and Full50 pairing

For a 200-image run, keep the prompt order and per-occurrence seeds from [`FREEZE.json`](baselines/image_drawbench200/FREEZE.json). Store Full50 and method images in separate folders named by zero-based index. The pair builder verifies hashes and generation receipts before scoring:

```bash
export FULL50_IMAGES=/absolute/path/to/flux-full50-images
export METHOD_IMAGES=/absolute/path/to/flux-method-images
python method/build_image_pairs.py --freeze baselines/image_drawbench200/FREEZE.json \
  --backbone FLUX --reference-template "$FULL50_IMAGES/{index:04d}/image.png" \
  --prediction-template "$METHOD_IMAGES/{index:04d}/image.png" \
  --out output/flux-pairs.json

export TORCH_CACHE=/absolute/path/to/torch-cache
export HF_CACHE=/absolute/path/to/hf-cache
export IMAGE_REWARD_DIR=/absolute/path/to/ImageReward-model
export CLIP_WEIGHTS=/absolute/path/to/ViT-L-14.pt
python method/evaluate_image.py --pairs output/flux-pairs.json --expected-count 200 \
  --torch-cache "$TORCH_CACHE" --hf-cache "$HF_CACHE" \
  --imagereward-weights "$IMAGE_REWARD_DIR/ImageReward.pt" \
  --imagereward-config "$IMAGE_REWARD_DIR/med_config.json" \
  --clip-weights "$CLIP_WEIGHTS" --gpu 0 --out output/flux-image-metrics
```

For SD3.5, pass `--backbone SD35` and its own Full50/method image folders. The evaluator writes per-image and mean PSNR, SSIM, LPIPS, ImageReward, and CLIP Score (`100 × cosine`). It needs local `scikit-image`, `lpips`, `ImageReward`, and OpenAI `clip` packages; `HF_CACHE` must contain `bert-base-uncased`, and `TORCH_CACHE/hub/checkpoints/` must contain the LPIPS AlexNet weight. Use `--expected-count 1` with a one-record pair JSON for an interface check.

### Video Full50 pairing and VBench

For Wan or Hunyuan fidelity, prepare a JSON list whose records contain `index`, `prompt`, `seed`, `reference_video`, `prediction_video`, `reference_sha256`, and `prediction_sha256`. The reference is that occurrence's Full50 video. Set `--backbone hunyuan` for Hunyuan:

```bash
python method/evaluate_video_fidelity.py --backbone wan \
  --pairs /absolute/path/to/wan-pairs.json --torch-cache "$TORCH_CACHE" \
  --gpu 0 --out output/wan-fidelity
```

The evaluator verifies hashes, frame count and size, then writes per-video and mean PSNR, SSIM, and LPIPS. It needs local OpenCV, scikit-image, LPIPS, and the AlexNet weight under `TORCH_CACHE/hub/checkpoints/`.

For VBench Quality, supply a frozen **official full-info JSON** mapping each occurrence to its video and dimensions, plus a local VBench checkout and cached evaluation models:

```bash
export VBENCH_ROOT=/absolute/path/to/VBench
export VBENCH_CACHE=/absolute/path/to/vbench-cache
export VBENCH_INFO=/absolute/path/to/full_info.json
for dim in subject_consistency background_consistency temporal_flickering \
  motion_smoothness dynamic_degree aesthetic_quality imaging_quality; do
  python method/evaluate_vbench.py score-dimension --info "$VBENCH_INFO" \
    --vbench-root "$VBENCH_ROOT" --cache-root "$VBENCH_CACHE" \
    --dimension "$dim" --gpu 0 --out output/vbench-quality
done
python method/evaluate_vbench.py aggregate --out output/vbench-quality
```

The aggregate requires all seven dimensions from the same full-info file and writes `QUALITY_SUMMARY.json` as a percentage. Keep the pair manifests and metric receipts with any reported results. Generation latency excludes scoring; compute speedup only against a measured, matched Full50 timing set. Optional adapted baselines and saved-result table rebuilders are documented [separately](docs/optional_baselines.md).

## Citation

If you use this code, please cite the manuscript *VeloForesight: Structured Admission for Training-Free Flow Acceleration*. A stable public BibTeX entry is not present in this repository yet.

## Acknowledgments and License

The implementation uses PyTorch and Diffusers; video evaluation uses VBench. See [third-party notices](THIRD_PARTY.md) for adapted code and model provenance. This private repository currently has **no project-wide redistribution license**; the third-party licenses in `licenses/` do not grant one for VeloForesight code.
