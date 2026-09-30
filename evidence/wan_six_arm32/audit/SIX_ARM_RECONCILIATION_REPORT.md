# Wan normalized-sigma six-arm reconciliation

## Scope and identity

- Backbone/checkpoint: local `Wan2.1-T2V-14B-Diffusers`, snapshot `38ec498cb3208fb688890f8cc7e94ede2cbd7f68`.
- Scheduler/coordinate: 50-step UniPC flow scheduler; normalized cumulative scheduler-sigma progress (`src/pipelines/velocity_schedule.py:build_scheduler_coordinates`).
- Exact anchors: `[0,1,2,3,4,7,15,27,42]`; logical NFE 9; requested physical CFG DiT calls 18.
- Prompt source: `HOLDLAST_WAN_20260920/manifests/HOLDLAST_WAN_32_MANIFEST.json`, first 32 global-index rows of the frozen Wan seed-42 VBench manifest; prompt-file SHA256 `c6f69aa456e51218e9ab73e2a9a7bfceb637d02e9f190fa8df89bb37263ad97b0`.
- Full50 pairing map: `HOLDLAST_WAN_20260920/evaluation32_v5/evaluation32_manifest.json`, SHA256 `93e830c47d8af50dbea45a5fd579252dee2173194cfd1da3cc18c63f7f4f72921`, read-only.
- Historical six-arm arm-definition manifest: absent. This is distinct from the prompt manifest, which is present. The regenerated experiment must not be represented as historic Table 3 evidence.

## Original run disposition

`vf_ablation_wan_normalized_sigma_nfe9_20260923_run1` is retained read-only and marked formula-inconsistent. The original launcher selected `linear` with curvature gain zero for Raw, Uniform, and Horizon; all arms inherited the generic proposal/residual controls; Horizon used external exponential VASHRINK. Ten complete Raw and ten complete Order videos were retained before a sample-boundary stop. They are not eligible for the requested six-arm comparison.

## Formula-to-implementation mapping, v2

| Arm | Frozen core formula before residual calibration | Code/function | Actual switch |
|---|---|---|---|
| Raw | `T + C` | `exec/src/pipelines/wan_pipeline.py:_velocity_skip_predict_raw` | `velocity_skip_ablation_arm=raw`; no forecast or curvature core cap |
| Uniform | `alpha_T * (T + C)` | same | `...=uniform`; `alpha_T=0.30`; no core cap |
| Horizon | `alpha_T/(1+tau/H_C) * (T+C)` | same | `...=horizon`; `H_C=12`, tau is `step-last_exact_anchor_step`; external VASHRINK disabled |
| Order | `alpha_T*T + alpha_C*C` | same | `...=order`; `alpha_T=0.30`, `alpha_C=0.35`; no core cap |
| Structured | sequential admitted trend plus curvature-only horizon attenuation and curvature cap against trend-updated velocity | same | `...=structured`; forecast cap `0.12`, curvature cap `0.012`; curvature reference is the trend-updated velocity |
| Structured + State | Structured core plus StateCons/CGA | same plus `_velo_sc_correct` | `...=structured_state`; only this arm exports `VELO_STATECONS_ENABLE=1` and `VELO_STATECONS_CGA_ENABLE=1` |

`T` is the first divided difference in scheduler coordinate; `C` is the irregular-grid mean-interval second divided difference. The shared coordinate builder is unchanged. The residual EMA is still applied after the core proposal by `_velocity_skip_predict`; its gain, beta, decay and residual cap are identical for every arm. `_reset_velocity_skip_runtime` is called once per prompt, and each arm runs in a separate process, so no arm can share residual state.

## Checks

- Unit arithmetic audit: Raw/Uniform/Horizon/Order max absolute error to their frozen formulas <= `8.89e-16` on a deterministic three-anchor tensor test.
- Structured and Structured+State core output each match the original main helper on identical input state with max absolute difference `0.0`.
- The prior run was stopped before later arms or observer/evaluation start; its files are preserved.
- The formula-v2 smoke uses full traces to record coordinates, T/C scales, tau, actual anchors, cap activation and StateCons/CGA flags.

## Observer receipt design

The same-state observer replays an isolated Full50 trajectory for the same prompt and seed. Its 41 non-anchor targets are shared across all six arm calculations. It operates on a separate pipeline, returns the original scheduler result unchanged, and records observer logical/physical forwards separately. It measures the pre-residual core proposal only: no residual EMA, latent, solver, predictor, StateCons or CGA state is written back. Closed-loop residual calibration remains branch-local in generated videos.

## Gate

Formula-v2 is `PENDING_SMOKE_VALIDATION`. It must have six valid videos, 81 frames at 832x480, sigma-coordinate receipts, `[0,1,2,3,4,7,15,27,42]`, and `9+9` CFG counters before the 32x6 formal launch.
