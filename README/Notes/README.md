Local measurements, decisions and debugging results. Use the [notes template](../Templates/Notes-template.md) and link to the relevant [benchmark](../../docs/BENCHMARKS.md).

- [Prefix cache](prefix-cache.md): Metal bank eviction, CUDA request routing and misleading hit counts.
- [Decode roofline](decode-roofline.md): where a Qwen3.5 decode token goes on Apple Silicon (matvecs, barrier bubbles, small kernels) and how to measure it per chip.
- [Decision-8B long context](decision-long-context.md): the decision model's attention kernel on the Neural Accelerators, its rate at 8K to 32K keys, and the paired decision times on the M5 Ultra.
- [M4 Qwen4 adaptive width](m4-qwen4-adaptive-width.md): measured on an M4 Max; exact 5- and 6-row verify graphs are 5 to 42 percent faster than the padded 8-row graph but change greedy output, so width changes are not promotable until the width-dependent arithmetic is found.
- [Hybrid inference guide](../Guides/inference/hybrid-inference-serving-guide.md): external evidence behind Plan 001, including failure modes and measurement boundaries.
- [Papers](../Papers/README.md): external evidence to compare with local measurements.
