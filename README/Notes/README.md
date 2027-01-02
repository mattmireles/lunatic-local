Local measurements, decisions and debugging results. Use the [notes template](../Templates/Notes-template.md) and link to the relevant [benchmark](../../docs/BENCHMARKS.md).

- [Target models](target-models.md): owner focus list for local decision models first and local coding models second; support status and long-context priorities.
- [Prefix cache](prefix-cache.md): Metal bank eviction, CUDA request routing and misleading hit counts.
- [Interactive latency](interactive-latency.md): idle first-request GPU wait, stage timing, image-prefix census and the M4 prefill-cut split.
- [Direct-cache tail](direct-cache-tail.md): grouped Qwen3.5 GQA prefill attention (staged vs direct) and short-extension results.
- [Decode roofline](decode-roofline.md): Apple Silicon per-token matvec, barrier-bubble and small-kernel shares; threadgroup geometry and footprint.
- [M4 Qwen4 adaptive width](m4-qwen4-adaptive-width.md): exact-width graphs and width-policy A/B results (negative on greedy parity).
- [Decision-model memory](decision-model-memory.md): SystemOne/Decision-8B footprint leads, `phys_footprint` vs wired/mmap accounting, and Qween/Chirpy prior art.
- [Hybrid inference guide](../Guides/inference/hybrid-inference-serving-guide.md): external evidence behind Plan 001, including failure modes and measurement boundaries.
- [Papers](../Papers/README.md): external evidence to compare with local measurements.
