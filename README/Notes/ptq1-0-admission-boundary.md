# PTQ1_0 admission must be a capability boundary, not a list of caller patches

## Summary

Recognizing a new GGUF tensor type makes every existing raw-tensor consumer an admission point. Adding `GgufType::Ptq1_0` is therefore a runtime-contract change, not a codec-only change. The M6 Phase 1 candidate was stopped because caller-by-caller guards left execution paths and attachment loaders reachable. The reusable lesson is to define the boundary once and make codecs opt into raw bytes explicitly.

This note records the unmerged candidate contract and the review traps. It is not a claim that this boundary has landed.

## Contract

- Runtime reads use a checked API such as `Gguf::tensor_bytes(name)`. For PTQ1_0 it returns a typed error unless a folded runtime is present and enabled for that tensor.
- Codec and sidecar construction use an explicit raw API such as `Gguf::tensor_bytes_raw(name)`. The name and call sites must make this an intentional format-layer choice, not a fallback.
- Metadata inspection (`info`, `probe`, header parsing) and explicit sidecar construction stay available. They must not become runtime admission by accident.
- Structural execution helpers also verify the actual sidecar entry against the caller's plan: canonical format, row count and row width must match before kernel selection. The public `kernels::matvec_f32` path was a counterexample: a Q4_0 plan with a PTQ1_0 same-name sidecar entry dispatched the Q4 decoder on ternary bytes.

The raw API check alone is insufficient. Direct file readers, attachment loaders and sidecar-backed kernels need explicit owner checks:

- Standalone PLE tables, MTP donors, DFlash/DSpark drafts and vision projectors must reject PTQ1_0 before sidecar construction, dequantization or allocation.
- MoE planning must reject PTQ1_0 at ingress before skipping any tensor, including untied token embeddings in `direct_gguf` layouts.
- Runtime bounds must not infer format from `canonical_id` alone.

## Sidecar integrity

A sidecar header that names PTQ1_0 and points at valid-looking code streams is not proof of valid codes. A one-byte mutation to a non-canonical code can pass bounds checks and normal freshness checks. `Sidecar::open`, `needs_rebuild` and `open_or_build` therefore need a decision on PTQ code/scale validation or a checksum-bearing format revision; a bounds-only reader will otherwise reuse a corrupt image.

The tradeoff is real: validating PTQ1_0 streams on first open costs one pass over the PTQ data. On this M6, a full 209,920,000-block canonical scan took about 2.35 s warm in the test but 53 s on a cold first run. A per-tensor or per-image digest would make the check cheap but is a format change.

The generic sidecar writer was already atomic in the tested base: same-directory unique temporary file, write/sync before one rename, no post-rename header rewrite. Do not "fix" it again. The test that matters is a full-length valid-header image with zeroed or partially written streams, and a monitor that tracks inode identity and cannot hang on failure.

## Fold-plan wire contract

`prism.hadamard.*` keys must be fail-closed on the wire:

- exact transform name, sign mode, block size, shape and sign-vector value/count checks;
- exact expected shapes for all 401 folded projections plus the inverse `token_embd.weight`, not merely an allowed input width and positive output width;
- strict boolean encoding for the fold keys only, so byte `0x02` cannot normalize to `true`; preserve legacy non-fold boolean behavior unless the file is intentionally migrated.

The exact-name/shape requirement matters: valid-looking GGUF counts and type IDs can still describe a projection with one output row missing, and an unvalidated plan can preserve the file while changing the model.

## Evidence

The exact pass-3 findings and bounded-repair request are preserved in [the M6 host-stop note](receipts/plan-003/trials/m6-2027-01-02/host-stop-blockers.md). Related M6 timing and pressure receipts are in [the independent trial directory](receipts/plan-003/trials/m6-2027-01-02/README.md).