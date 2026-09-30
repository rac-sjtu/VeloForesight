# P0_CSVT_20260909 preregistered protocol

This isolated experiment evaluates Causal State--Velocity Transport without
editing the frozen VeloForesight, SCCV, StateCons, SPGS, Spectrum, Wan or
Hunyuan sources.  It is a same-state shadow study only unless every P0 gate
passes.  FULL946 is prohibited.

- Prompts: PAPER_TRACE16 occurrence IDs 0--7; seed 42.
- Native sampling: 50 steps; NFE 13; exact anchors
  `[0,1,2,3,4,6,8,11,15,20,26,33,41]`.
- Donors: Spectrum closed loop and VF closed loop.
- Unit: 37 skipped steps per prompt, 296 observations per backbone/donor.
- Bootstrap: prompt-level paired bootstrap, 10,000 replicates, seed 20260909.
- Raw proposal: unshrunk step-coordinate SCCV trend plus curvature
  (`FULL_QUADRATIC` in the previously validated unified sidecar).
- Main method: `CSVT_RAW_R4`, with K=4, FP64 Gram products/solve,
  `mu=1e-3*trace(G)/K`, and FP32 tensor combination.
- Fallback: raw proposal if fewer than two valid exact-anchor pairs, a
  non-finite matrix, or a failed solve.
- No new scalar shrink, norm cap, target use, shadow writeback, or DiT call.

The complete gate set and controls are those in the user-supplied
P0_CSVT_20260909 instruction.  Any failed core gate sets
`CSVT_P0_SUPPORTED=NO` and prevents the optional closed-loop stage.

