# Validation status of the private staging archive

Passed on the local Windows checkout without a GPU:

- `python tools/audit_local_candidates.py`: reports the expected source-package mismatches; it does **not** certify a submission snapshot.
- `python tools/check_paper_source_files.py`: all candidate LaTeX inputs and referenced assets found.
- `python tools/rebuild_wan_six_arm32.py --out NEW_DIR`: all three frozen 32-occurrence table JSON results reproduced from paired rows and bootstrap protocol.
- `python tools/rebuild_image_drawbench200.py --out NEW_DIR`: eight arms × 200 unique prompt indices, frozen prompt/seed, actual refresh schedule, 50 updates, generation latency, saved fidelity/semantic image hashes, means, and matched first10 × three-round Full50 speedups all matched the archived aggregate.
- `python tools/scan_sensitive.py`: no detected passwords, API tokens or SSH private keys in tracked/untracked text or the included ZIP/tar archives.
- `python -m py_compile` on the archived image baseline runner and repository tools: syntax passed; this does not assert that GPU imports or full inference succeed.

Not run: any GPU inference or pixel-level metric recomputation. The local machine lacks the four production checkpoints and the exact primary VeloForesight runtime source. The image runner's `--help` and primary runtime imports require its recorded PyTorch/Diffusers environment and have not been claimed as tested locally. No `submission-v1` tag has been created because the actual submitted PDF/source pairing is still unverified.

These checks validate organization and source/data consistency only; they do not alter paper claims or experimental outputs.
