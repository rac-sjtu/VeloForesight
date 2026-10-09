# Primary runtime environment status

No final primary Wan, Hunyuan, FLUX, or SD3.5 environment export has been matched
to the corresponding generation receipt. The archived video development
candidate and its wrapper therefore have no asserted reproducible package pin.

An older development handoff reported Python 3.10.20, PyTorch 2.7.1+cu128,
CUDA 12.8 userspace, Diffusers 0.34.0, and Transformers 4.51.1; see
`provenance/HISTORICAL_ENVIRONMENT.md`. These versions are clues for locating
the original environment, not a claim about final production execution.

`velof_image_conda_24928.txt` is a real later environment export for adapted
TaylorSeer/VDE DrawBench200 baselines. It is not the VF FLUX/SD3.5 environment.
Do not install it to reproduce primary VF outputs without a matching execution
record. Every inference entry must use a supplied local checkpoint and offline
flags; package installation is separate from model loading.

The minimal missing material for each primary environment is a `conda list
--explicit` or package export, Python/PyTorch/CUDA/Diffusers/Transformers version
record, and the execution receipt tying it to the corresponding method source.
