# Primary-method organization checks, 2026-10-09

All checks below were run from this repository on the local Windows host.
No model inference, scoring, generation, or result mutation was performed.

| Scope | Check | Result |
| --- | --- | --- |
| Four profiles | `tools/check_profiles.py` checks backbone separation, eight unique anchor lists, and the frozen image manifest | PASS |
| Video source archive | `tools/verify_development_snapshot.py` checks 40 file hashes and Python syntax | PASS; source remains a development candidate |
| Wan NFE9/NFE13 | `method/run_development_video.py` printed one-prompt plans with 9 and 13 exact indices from `profiles/wan2_1_14b.json` | PASS for plan/config only |
| Hunyuan NFE9/NFE13 | Same entry printed 9 and 13 exact indices from `profiles/hunyuanvideo.json` | PASS for plan/config only |
| Offline preflight | `--execute` with a nonexistent checkpoint returned an error before model loading | PASS |
| Child-process reporting | Wrapper requires exactly one matching MP4/JSON pair after the archived launcher exits | Static guard added; GPU path not exercised |
| Image code binding | Direct source inspection of `src/text_to_image.py` found only `nocache` and `spectrum` branches | No primary VF image entry available |
| Credentials | `tools/scan_sensitive.py` scanned 643 files and reported zero findings | PASS before committing |

The video candidate code was inspected for the coordinate dispatch: Wan defaults
to scheduler coordinates in `wan_pipeline.py`, whereas Hunyuan defaults to the
legacy sampling-step path in `hunyuan_pipeline.py`. This is a source-level check,
not a tensor-output equivalence test against frozen production code.
The candidate `text_to_video_full946_indexed.py` also explicitly resets
`velocity_skip_state` and its trace at the start of each prompt/repeat. These
checks do not establish that the frozen primary runner used the same code.

The local bundled Python has no `torch`, `diffusers`, `hydra`, or `omegaconf`;
it has no usable GPU or complete checkpoint. Therefore predictor/residual/state
feedback numerical equivalence and all four backbone GPU smokes are **not run**.
The existing historical formula audit receipts remain archived, but were not
reinterpreted as checks of this wrapper. Primary production equivalence cannot
be marked PASS until the actual generation source and its receipt are obtained.

## Addendum: 27838 recovery on the same date

- The executed Wan SPGS FULL946 launcher pins the indexed driver, Wan pipeline,
  Wan forward and schedule manifest. Their copied bytes passed
  `tools/check_recovered_sources.py`; the NFE9/13 anchor lists match the
  recovered manifest. `method/run_wan_spgs.py --budget {9,13}` generated
  valid one-prompt dry-run plans on CPU. No GPU generation was performed.
- The recovered Hunyuan stage16 and stage56 launchers pin the same Hunyuan
  pipeline/forward bytes as the existing development snapshot. This narrows
  source identity to those executed stages; it does not prove the final FULL946
  source pairing.
- The recovered FLUX and SD3.5 controlled runners both import their actual
  `UnifiedFluxCore` image code. Their CLI `--help` completed in the 27838
  `spectrum` environment without GPU work. Both image core files match
  byte-for-byte, and their NFE10/14 anchor lists passed the CPU validator.
  Final DrawBench200 receipt pairing and GPU output equivalence remain untested.
- All recovered Python files passed syntax compilation. The source/hash/anchor
  check also passed from a fresh local Git checkout; the sensitivity scan
  reported zero findings among 696 scanned files. Host 27838 reported no GPU
  devices, so no model smoke was possible there.
- The Wan SPGS launcher explicitly selects `step` coordinates, unlike the
  candidate manuscript's normalized-coordinate main Wan description. This is
  an unresolved source-to-result mapping, not a passing equivalence test.
