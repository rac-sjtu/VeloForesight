# Historical environment clue, not final environment pin

A local August 2026 handoff records Python 3.10.20, PyTorch 2.7.1+cu128, CUDA 12.8 userspace, Diffusers 0.34.0, and Transformers 4.51.1. That is an older development record, not proof that the final September production runners for all four backbones used these exact versions. No install file is derived from it yet.

Host 24928's later `spectrum` environment was directly exported as `environments/velof_image_conda_24928.txt` (SHA256 `5e9f3751cf816022c83713eb2a2d90c8091780be4d8c6c76f2d323df0632d0d0`) for its DrawBench200 TaylorSeer/VDE adapted image baseline runs. It is a real image-baseline environment snapshot, not evidence for the separate primary VeloForesight Wan/Hunyuan/FLUX/SD3.5 runs. Those final environment files must be built from their own execution receipts or environment exports. Model loading and evaluation should use explicit local model/cache paths under `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
