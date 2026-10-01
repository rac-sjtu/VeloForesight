# Post-submission organization validation (2026-10-01)

This validation checks archived files and CPU summarizers. It does not run
generation, GPU scoring, or a new experiment.

| Check | Result | Boundary |
| --- | --- | --- |
| `tools/scan_sensitive.py` | PASS, 589 tracked/untracked files and zero pattern hits before staged commits | Pattern scan is not a full manual security audit. |
| `tools/verify_development_snapshot.py` | PASS, 40 copied Python/YAML files hash and Python syntax checked | Byte-identical to the local development candidate; production identity is unverified. |
| `tools/check_profiles.py` | PASS, four backbone profiles and eight anchor lists match candidate appendix; image lists/revisions/seeds match frozen image-baseline manifest | Paper-reported profile check, not original runtime source validation. |
| `tools/rebuild_image_drawbench200.py` | PASS, eight adapted-baseline arms with 200 paired image records each, original output hashes and saved per-image scores checked | Saved scores were aggregated; image pixels were not scored again. |
| `tools/rebuild_wan_six_arm32.py` | PASS, 32 paired occurrences per arm and archived table JSON values reproduced | Separate NFE9 six-arm ablation; not the FULL946 main table. |

Rebuild outputs for this validation are in `tables/drawbench200_rebuilt_20261001/`
and `tables/wan_six_arm32_rebuilt_20261001/`. Original evidence remains in
`evidence/`. These outputs were written to new directories.

Not run: a primary VeloForesight inference smoke for any of the four backbones,
GPU metric evaluation, and primary FULL946 table regeneration. The exact
production runner/source identity, its per-backbone environment exports,
checkpoint path mappings, and complete main-table per-occurrence records are
not yet present in this checkout. Running the development snapshot would not
validate the paper's production implementation.
