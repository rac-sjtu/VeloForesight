# Result source index (local staging)

This index records only files currently copied into this private staging repository. It does not assert correspondence with the actual submitted revision.

| Paper item | Local source | Regeneration status |
| --- | --- | --- |
| DrawBench200 TaylorSeer/VDE baseline rows | `evidence/image_baselines/SUMMARY.json`, `EVALUATION/`, `velof_image_stats_24928.tar.gz`, `runtime_receipts/`; exact 24928 runner under `baselines/image_drawbench200/` | **Rebuilt on CPU** from 1,600 original generation metadata files and all saved per-image fidelity/semantic CSVs. Generation and image hash identity, frozen prompts/seeds/refresh traces, eight 200-pair means and matched first10×3 speedups agree with the saved summary. Run `tools/rebuild_image_drawbench200.py`; output in `tables/drawbench200_rebuilt/`. Image pixels and model weights remain on 24928, so metric values were not recomputed from pixels. |
| DrawBench200 Spectrum rows | `evidence/image_baselines/spectrum/` | Four local aggregate rows archived; per-image source has not been copied or independently checked. |
| Video FULL946 main table | `paper/candidate_current/paper/generated/table_full946.tex`; Wan manifests in `evidence/wan_main_protocol/` | Candidate typeset table and two Wan manifests only. The final per-occurrence fidelity/Quality/timing receipts and Hunyuan manifests are not present locally. Do not claim a regenerated main table. |
| Wan six-arm NFE9 ablation | `evidence/wan_six_arm32/observer/`, `metrics/`, manifest, original summarizer, and archived tables | **Rebuilt on CPU** from 32 paired occurrence records per arm with seed-42, 10,000-draw paired bootstrap; the three JSON outputs matched the archive. See `tables/wan_six_arm32_rebuilt/REBUILD_VERIFICATION.json`. |
| Additional `Ev_final` diagnostic | `evidence/wan_ablation/` | Separate same-state 32-occurrence diagnostic. Its own table JSON says `paper_eligible: false`; do not merge with the closed-loop six-arm table. |
| Simple gain + cap comparison | Not identified in copied local evidence | Need its frozen per-sample records or a clearly labeled final aggregate. |
| Controlled predictor swap | Not identified in copied local evidence | Need frozen pairing and per-sample records or final aggregate. |
| Multi-seed robustness | `paper/candidate_current/paper/generated/table_multiseed.tex` | Typeset candidate table only. Need seed-level records/receipts and bootstrap protocol for regeneration. |

Existing Quality aggregates must be taken from each exact seven-dimension official run, not a different batch or a Total/Semantic field. Generation latency comes from per-output generation metadata and its experiment-specific timing subset; evaluation runtime is not a substitute. No absent result is filled from a different NFE, coordinate, donor, or diagnostic.

The four files in `profiles/` are searchable indices of the candidate paper's
settings, not output receipts or original production YAML. The local candidate
source under `method/development_snapshot/` is not matched to the FULL946
execution identity. `tools/check_profiles.py` and
`tools/verify_development_snapshot.py` check internal consistency only.
