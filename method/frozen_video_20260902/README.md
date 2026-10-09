# Recovered video source from host 27838

This directory preserves the Python/YAML tree used by the **Wan SPGS NFE9/13
FULL946** launcher at `/root/autodl-tmp/spgs_nfe9_13_20260902/scripts/
run_spgs_wan_full946.sh` on host 27838. The launcher pins the driver, Wan
pipeline and forward SHA256 values and the frozen schedule manifest. Those four
hashes are checked by `tools/check_recovered_sources.py` and the one-prompt
entry `method/run_wan_spgs.py`. Original videos, weights and environments were
not copied to Git.

The launch command explicitly set `velocity_skip_time_parameterization=step`.
The candidate manuscript's main Wan description says normalized scheduler-noise
progress. The recovered SPGS run is therefore an **executed Wan variant**, but
is not yet proven to be the run behind the candidate main table. Do not cite it
as that main result until its output receipts and manuscript source mapping are
reconciled. The original shell script is retained byte-for-byte under
`provenance/` for this reason.

The same tree's Hunyuan pipeline/forward hashes are locked by the
`run_spgs_stage16_generation.sh` and `run_spgs_stage56_generation.sh`
launchers. Both files are byte-for-byte identical to the previously archived
development snapshot. This establishes Hunyuan stage16/56 source identity,
not the later final FULL946 source identity.

The tree also includes historical baseline adapters. Their presence here does
not make them part of the VeloForesight method. The one-prompt Wan wrapper
selects only the original `velocity_sccv_sf_9f_late` algorithm and the
SPGS NFE9/13 manifest. It defaults to a CPU-only dry run. To actually run the
smoke, use an idle CUDA GPU, a compatible offline Wan Diffusers checkpoint,
and a fresh output directory.

Observed on 27838 while recovering the source: Python 3.10.20, PyTorch
2.7.1+cu128, CUDA userspace 12.8, Diffusers 0.34.0, Transformers 4.51.1. This
is a current environment observation, not an immutable package export tied
to every historical output.
