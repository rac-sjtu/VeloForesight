# Implementation notes

These entries are **post-submission runnable interfaces** assembled from recovered method code. They preserve the configured predictor, residual, state-feedback, gain, and cap behavior; they should not be described as byte-identical to every historical experiment source. The candidate archive and its original records remain on `candidate/local-archive`. Source-identity and submission-tag questions are kept in [internal provenance](../provenance/PRIMARY_METHOD_SOURCE_STATUS.md) and [submission status](../provenance/SUBMISSION_STATUS.md), rather than on the README homepage.

## Coordinate and model differences

- **Wan2.1-14B:** The release driver binds the scheduler's normalized sigma-progress coordinate to the transformer predictor, using mean exact-anchor interval for curvature. It fails if sigma coordinates are unavailable. An archived indexed driver did not bind that Hydra field, and a saved launcher had a `step` override. The release binding is a post-submission interface correction; it does not prove which coordinate produced the historical Wan main table. Wan calls conditional and unconditional CFG branches separately, so logical NFE9/13 corresponds to 18/26 physical DiT forwards.
- **HunyuanVideo:** The release profile selects sampling-step coordinates and the saved legacy latest-anchor curvature interval. One guided feature call is counted at each exact anchor. These choices are not replaced by Wan's coordinate rule.
- **FLUX.1-dev and SD3.5 Large:** The image profiles use normalized scheduler sigma and mean exact-anchor interval. FLUX uses its native guidance embedding; SD3.5 uses the pipeline's batched classifier-free guidance. The image runner resets predictor and feedback state for every sample.

All backbones retain 50 scheduler updates while using fewer exact model calls. The [profiles](../profiles/README.md) contain the current release schedules and feedback constants. [Validation](validation.md) records which runnable paths were exercised. A clean release smoke is evidence that this code runs as documented, not a certification of the submitted source or a full benchmark reproduction.
