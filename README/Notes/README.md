Local measurements, decisions and debugging results. Use the [notes template](../Templates/Notes-template.md) and link to the relevant [benchmark](../../docs/BENCHMARKS.md).

- [M4 Max decode and prefill](m4-max-decode.md): Q5_K fast matvec (PR 471), diagonal-tile prefill rescale (PR 464), staged decode attention (PR 462), wide-tile regression (PR 459), and Qwen4 M=1 profile.
- [M2 Ultra long-context rows](m2-ultra-long-context-rows.md): Nemotron-3.5-Decision-8B to 65,790 tokens and Qwen4-35B-A3B to 75,434 on an M2 Ultra: latency, memory, answers.
- [M2 Ultra decode](m2-ultra-decode.md): the K-quant matvec is instruction-bound on the M2 Ultra (PR 443), stock 4B/9B rows, what did not help.
- [Prefix cache](prefix-cache.md): Metal bank eviction, CUDA request routing and misleading hit counts.
- [Base Apple M1 inference limits](apple-m1-inference.md): measured decode floor, exact Whisper padding deletion, and encoder projection experiments.
- [Hybrid inference guide](../Guides/inference/hybrid-inference-serving-guide.md): external evidence behind Plan 001, including failure modes and measurement boundaries.
- [Papers](../Papers/README.md): external evidence to compare with local measurements.
