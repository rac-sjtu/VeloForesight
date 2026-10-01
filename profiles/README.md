# Reproduction profiles and evidence level

Each JSON file is a backbone-specific, machine-readable index of settings
reported in the archived **candidate** paper. These profiles are for checking
budgets and locating missing runtime artifacts. They are **not** original
production configs and are not executable inference commands. Do not infer a
submitted-source identity from them. The DrawBench image anchor lists also
appear in `baselines/image_drawbench200/FREEZE.json`; the copied baseline runner
is adapted TaylorSeer/VDE code, not the primary VeloForesight implementation.

`shared_paper_parameters.json` transcribes the candidate appendix scalar
table. It is not an override of the original model code. The per-backbone
profiles retain separate coordinate, curvature, CFG, and forward-accounting
descriptions. Prompts, exact initial latent records, and the original
per-backbone environment exports must be obtained from their frozen runtime
bundles before a primary run can be reproduced.

Run `python tools/check_profiles.py` for a CPU-only consistency check against
the archived candidate appendix and the image baseline freeze.
