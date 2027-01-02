# Plan 003 Phase 1 — pass-3 blockers and bounded repair request

**State:** managed phase execution ended without acceptance, commit, or checkbox changes on branch `perf/prism-bonsai-003-m6`. Artifacts preserved:

- `tmp/plan003-pass3-tracked.patch` — 3,769-line binary-capable git diff, SHA-256 `5a3e9bbefa6439fa41bf89cedecf5c2e9613323092f33d75c6854b57df1b3ba0`.
- `tmp/plan003-pass3-untracked.tar` — 9 new files (`crates/gguf/src/prism_fold.rs`, PTQ1_0 fixture, `tools/prism_reference/`), SHA-256 `ee970471cb921160a9ed96b4017dafb2a197d295c835c5d52be4ca5f9cbdc5f5`.
- `tmp/ptq-strike2-final.log` — host test log through row 7. Full pinned-checkpoint scan: 209,920,000 canonical PTQ1_0 blocks accepted.

The third Regular reviewer emitted the findings below, then terminated on a provider cyber-policy error before a final verdict. No fourth review or inline fix was started. The owner decision requested is a bounded repair/review cycle; the phase remains unaccepted and the host branch must not be consumed.

## Blockers

1. **CUDA NemoChonk TP allocates before refusal.** `crates/cuda/src/nemochonk_tp.rs:504-529` opens metadata and starts TP communication (device allocation in `tp.rs`) before the rank loader's guard at `crates/cuda/src/nemochonk_runner.rs:760`. A valid NemoChonk GGUF plus an extra unused type-143 tensor reaches allocation via the `perf_nemochonk` TP path. Guard the TP entry before communication/allocation.
2. **`perf_graph` builds DFlash base state before donor refusal.** `crates/cli/src/bin/perf_graph.rs:50-59` builds the base `.qsc`/graph before the donor guard at `:192`. Move donor/target `require_unfolded` to ingress.
3. **Hunyuan public GPU constructor admits a PTQ embedding.** `crates/model/src/hunyuan_gpu.rs:935-955,1485-1487` accepts an ordinary Hy-MT3 with standard `output.weight` but PTQ1_0 `token_embd.weight`, builds sidecar/allocates, and fails only at decode. Add whole-model admission at `HunyuanGpu::new` before sidecar/GPU work.
4. **F8 companion scale is not type-checked.** `crates/sidecar/src/write.rs:129` now reads arbitrary raw bytes for `<stem>.scale`; an F8 weight with a type-143 `[128]` scale can publish a zeroed conversion through both builders. Require the companion's tensor type to be F32 (or explicitly reject PTQ before reading bytes).
5. **Concurrent publication proof still misses inode replacement.** `crates/sidecar/tests/roundtrip.rs:40-46,389-392` watches only a `Result<()>` and reopens the output, so it can map the second inode and miss a same-byte post-rename rewrite. Track `(dev, ino)` and require the first observed inode to be complete; add a deterministic same-inode rewrite/premature-publication control.
6. **A stale/corrupt PTQ sidecar is not revalidated.** A valid `.qsc` whose PTQ1_0 code byte is changed to `0x01` passes bounds and `needs_rebuild`; CLI reuses it and `RowReader` decodes it. `Sidecar::open`、`needs_rebuild`/`open_or_build` need a PTQ1_0 canonical-code/scale check, with v2 MoE PTQ bundles rejected. Owner decision on cost: scan PTQ streams on first open (correct now; measured 209.92M-block scan ~2.35 s warm in the test, 53 s cold), or design a checksum/versioned header before enforcing this. No checksum exists today.
7. **Public `kernels::matvec_f32` bypasses the repaired plan/entry checks.** `crates/kernels/src/lib.rs:1142-1170` resolves the entry by name and uploads codes before pipeline selection. An ordinary Q4_0 `w:[32,1]` `Resident::plan` paired with a codec-built PTQ1_0 `w:[128,1]` sidecar runs the Q4 shader on ternary bytes. Route through the existing `runtime_plan_entry` helper, as already done for `Resident::upload` and `matvec_with_metal_tiles_opts`.

## Bounded repair cost

- One fresh implementation worker: centralize the remaining guards and add witnesses for items 1–7; no production Metal/folded graph or serving changes.
- One fresh reviewer with the pass-3 findings and repaired diff, plus normal host checks and the full-checkpoint scan. Replacement review is required because the pass-3 process failed.
- Item 6 is the only material design/latency tradeoff. Recommended safe choice: validate PTQ1_0 sidecar streams on first `Sidecar::open` and on `needs_rebuild`/`open_or_build`; reject v2 PTQ MoE bundles unconditionally. A checksum-indexed header is a separate format project and is not needed to close correctness if the scan is accepted. This adds a one-time validation pass to new PTQ sidecars only, leaving the 24 existing formats untouched.

Independent work continues outside the paused phase: M6 Q4 R1/R3 diagnostics at CAP=49152, isolated repeated-KV R=1/2/3/6 measurements, M6 transform/prefill replication and in-repo note/receipt preparation. See `tmp/p003-m6/` for raw results and logs.