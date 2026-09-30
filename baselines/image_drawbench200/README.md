# DrawBench200 image baselines (original 24928 runner)

These Python files and `FREEZE.json` were copied without code changes from `/root/autodl-tmp/IMAGE_BASELINES_DRAWBENCH200` on host 24928. They generated the eight TaylorSeer/VDE adapted baseline arms, **not** the primary VeloForesight image arms. The frozen manifest and saved per-image receipts use the original 200 prompts in order, seed 42 per occurrence, 50 scheduler updates, 1024×1024 output and local FLUX.1-dev / SD3.5 Large checkpoints. The production image results remain on 24928. See `evidence/image_baselines/` and `tools/rebuild_image_drawbench200.py` for an offline, CPU-only table rebuild.

The runner resolves all paths relative to this directory. It never downloads a checkpoint: `MODELS/FLUX/model_index.json` or `MODELS/SD35/model_index.json` must exist locally. For a fresh Linux checkout with matching locally held checkpoints and Full50 reference shards, make **symlinks** (do not copy or replace the original assets):

```bash
cd baselines/image_drawbench200
mkdir -p MODELS PROVENANCE/FLUX_ORIGINAL/outputs/flux/full200_final PROVENANCE/SD35_37583/outputs/sd35/full200_distributed
ln -s /ABS/PATH/TO/FLUX_CHECKPOINT MODELS/FLUX
ln -s /ABS/PATH/TO/SD35_CHECKPOINT MODELS/SD35
ln -s /ABS/PATH/TO/FLUX_REFERENCE_NFE50_ROOT PROVENANCE/FLUX_ORIGINAL/outputs/flux/full200_final/reference_nfe50
# The SD3.5 runner expects each reference shard as reference_nfe50* below full200_distributed.
ln -s /ABS/PATH/TO/SD35_REFERENCE_SHARD PROVENANCE/SD35_37583/outputs/sd35/full200_distributed/reference_nfe50_part0
```

The FLUX reference root must contain `part*` subdirectories. If the SD3.5 reference has multiple shards, link each one under a distinct `reference_nfe50*` name. Check the frozen checkpoint revisions in `FREEZE.json` before running. `--identity` executes the cache-off comparison and creates its own gate; it must precede a formal run. For one fixed FLUX prompt on an idle GPU:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
python image_generate.py --backbone FLUX --arm vde_nfe14 --identity
python image_generate.py --backbone FLUX --arm vde_nfe14 --start 0 --stop 1
```

The other arms are `taylor_n4`, `taylor_n6`, `vde_nfe10`; substitute `SD35` for the other backbone. Each `stats.json` records actual refresh indices, full refreshes, physical transformer forwards, outer pipeline calls, scheduler updates, latent hash and generation-only CUDA event time. Existing valid outputs are reused, and a partial or conflicting output stops the runner. The preserved `image_supervisor.py` was the original three-GPU orchestration; do not start it merely to inspect this archive.

The local 24928 `spectrum` conda environment package export is `environments/velof_image_conda_24928.txt` (Linux x86_64, Python 3.10.20, PyTorch 2.7.1+cu128, Diffusers 0.34.0, Transformers 4.51.1). `conda create --name velof-image --file environments/velof_image_conda_24928.txt` is the closest recorded installation command, with the file path resolved from the repository root. The extra ImageReward source and CLIP/LPIPS weights were local evaluation dependencies on 24928; they are not included and the scoring scripts fail clearly if missing. `image_reward_parallel_download.py` is retained for source provenance only and is **not** part of the offline reproduction flow.
