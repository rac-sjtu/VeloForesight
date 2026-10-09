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
