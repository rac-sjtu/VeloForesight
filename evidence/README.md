# Evidence inventory

These are copied, unmodified local artifacts. Copies do not establish that an artifact was part of the final submission unless its identity is independently verified.

| Directory | Source | Scope |
| --- | --- | --- |
| `figure3/source_archive/` | Local `work/figure3_revision5_4_1/source_archive/` | Figure 3 diagnostic results, protocol, source hashes, and diagnostic runner code. Same-state diagnostic evidence; do not aggregate with closed-loop fidelity. |
| `wan_ablation/` | Local `work/wan_ablation_final_audit/supplement/` selected code, config, receipts, summary, audit | A six-arm Wan same-state `Ev_final` diagnostic with 32 occurrence receipts. Its `TABLE3_WITH_EV_FINAL.json` says `paper_eligible: false`; it is **not** the submitted closed-loop six-arm table and must not fill that table. |
| `wan_six_arm32/` | Local `work/wan_simple_shrink_cap_nfe9/frozen/` selected manifest, 32 observers, six 32-row metric files, source summarizer, output tables, and receipts | Frozen Wan normalized-sigma NFE9 six-arm table and paired 10,000-resample intervals. `tools/rebuild_wan_six_arm32.py` independently regenerates its three JSON tables into a new directory and compares them with the archived values. |
| `image_baselines/` | Local `drawbench200-results/` summary/table/script and `spectrum/` summary | Eight TaylorSeer/VDE DrawBench200 baseline aggregates, each reporting 200 valid pairs, plus four Spectrum image aggregate rows. The underlying 200 per-image records and production code are not present in this local copy, so these aggregates are archived, not independently recomputed. |
| `wan_main_protocol/` | Local `work/wan_main_quality_protocol_audit_20260924/source_27838_vf_nfe9_13/` | Wan VF FULL946 manifests for NFE9/NFE13. |
| `wan_full50/` | Local `work/wan_full50_quality_audit/source_27838/` | Full50 seven-dimension quality source manifest. |

Full video files, checkpoints, model caches, and unrelated experiments are not copied into Git. Do not substitute an existing aggregate for a per-sample recomputation when the per-sample records are absent.
