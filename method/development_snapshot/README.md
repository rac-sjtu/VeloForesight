# Local development source snapshot

The 40 Python and YAML files below `src/` and `configs/` are byte-for-byte
copies of the local workspace candidate
`work/wan_simple_shrink_cap_nfe9/payload/exec` at archival time. They are
provided to inspect the VeloForesight predictor and backbone interfaces, not
as a verified copy of the submitted or FULL946 production runner. The original
candidate remains untouched. `SOURCE_SHA256.json` identifies every copied file.

`provenance/LOCAL_RUNTIME_HASH_AUDIT.json` compares this candidate with one
older frozen diagnostic identity: 8 files match, 3 differ, 2 are absent, and
1 is outside the mapped tree. In particular, the copied YAML has an old NFE10
schedule and cannot be substituted for the main Wan NFE9/13 schedules. Some
entrypoints are diagnostic or use fallback bindings. Do not launch a primary
experiment from this snapshot or cite its outputs as the paper results.

The separate `profiles/` files record published schedules and per-backbone
settings with an explicit evidence level. They do not rewrite this snapshot.
The main missing artifact is the frozen production source bundle with its
original execution receipt and matching per-backbone environment exports.

`../run_development_video.py` is a one-prompt, offline wrapper for this exact
snapshot. Its default mode only validates the reported anchor list and prints
the candidate command. It does not establish equivalence to a production run.
The image entry `src/text_to_image.py` binds `nocache` and `spectrum` only; no
primary VF FLUX/SD3.5 entry is present in this snapshot.
