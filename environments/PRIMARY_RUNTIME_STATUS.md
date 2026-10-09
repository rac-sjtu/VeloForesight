# Primary runtime environment status

No immutable final primary Wan, Hunyuan, FLUX, or SD3.5 environment export has
been matched to every corresponding generation receipt. The recovered Wan SPGS
FULL946 launcher explicitly used `/root/miniconda3/envs/spectrum/bin/python`
on host 27838. A 2026-10-09 read-only query of that path returned Python
3.10.20, PyTorch 2.7.1+cu128, CUDA userspace 12.8, Diffusers 0.34.0 and
Transformers 4.51.1. This is a current observation of the named environment,
not proof that every package had the same version at historical generation time.

An older development handoff reported the same major versions; see
`provenance/HISTORICAL_ENVIRONMENT.md`.

`velof_image_conda_24928.txt` is a real later environment export for adapted
TaylorSeer/VDE DrawBench200 baselines. It is not the VF FLUX/SD3.5 environment.
Do not install it to reproduce primary VF outputs without a matching execution
record. Every inference entry must use a supplied local checkpoint and offline
flags; package installation is separate from model loading.

The minimal missing material for each primary environment is a `conda list
--explicit` or package export, Python/PyTorch/CUDA/Diffusers/Transformers version
record, and the execution receipt tying it to the corresponding method source.
