Local measurements, decisions and debugging results. Use the [notes template](../Templates/Notes-template.md) and link to the relevant [benchmark](../../docs/BENCHMARKS.md).

**Syncing this fork's main with upstream.** The fork's main carries code upstream main does not have (the split-attention and NAX prefill work merged on the fork). When `git merge upstream/main` conflicts in `crates/model/src/gpu.rs`, `crates/model/src/gpu_prefill.rs` or `crates/model/src/qwen35_metal.rs`, resolve the conflicting hunks; never take upstream's whole file, which drops that code (done twice on 2026-01-01 and corrected in `631a22b3`). After every sync run `scripts/check_fork_main_code.sh`, which fails when one of those files has lost it, and `cargo check --locked --features metal -p model`.

- [Target models](target-models.md): owner focus list for local decision models first and local coding models second; support status and long-context priorities.
- [M2 Ultra long-context rows](m2-ultra-long-context-rows.md): Nemotron-3.5-Decision-8B to 65,790 tokens and Qwen4-35B-A3B to 75,434 on an M2 Ultra: latency, memory, answers.
- [M2 Ultra decode](m2-ultra-decode.md): the K-quant matvec is instruction-bound on the M2 Ultra (PR 443), stock 4B/9B rows, what did not help.
- [Prefix cache](prefix-cache.md): Metal bank eviction, CUDA request routing and misleading hit counts.
- [Verification harness](verification-harness.md): sandboxed delegates without Metal, NaN-blind comparators, calibrated reply-agreement bounds, GPU requirement flags.
- [Base Apple M1 inference limits](apple-m1-inference.md): measured decode floor, exact Whisper padding deletion, and encoder projection experiments.
- [Interactive latency](interactive-latency.md): idle first-request GPU wait, stage timing, image-prefix census and the M4 prefill-cut split.
- [Direct-cache tail](direct-cache-tail.md): grouped Qwen3.5 GQA prefill attention (staged vs direct) and short-extension results.
- [Decode roofline](decode-roofline.md): Apple Silicon per-token matvec, barrier-bubble and small-kernel shares; threadgroup geometry and footprint.
- [M4 Qwen4 adaptive width](m4-qwen4-adaptive-width.md): exact-width graphs and width-policy A/B results (negative on greedy parity).
- [Decision-model memory](decision-model-memory.md): SystemOne/Decision-8B footprint leads, `phys_footprint` vs wired/mmap accounting, and Qween/Chirpy prior art.
- [M6 Mini performance and footprint](m6-mini-performance-and-footprint.md): sidecar-backed embeddings, tokenizer compaction, file-first `.qsc`, and NAX GDN prefill.
- [M6 Mini physics scoreboard](m6-mini-physics-scoreboard.md): per-family decode, prefill and footprint rows against the hardware floor on the M6 Mini.
- [Hybrid inference guide](../Guides/inference/hybrid-inference-serving-guide.md): external evidence behind Plan 001, including failure modes and measurement boundaries.
- [Papers](../Papers/README.md): external evidence to compare with local measurements.
