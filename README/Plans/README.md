Implementation plans with acceptance criteria and verification steps. Use the [plan template](../Templates/Plans-template.md).

- [001 — Faster inference per prompt and per weight read](001-inference-throughput-and-latency-plan.md) starts with interactive latency, then covers schema drafting, direct-cache attention, hardware-specific kernels and adaptive speculation. The [paper index](../Papers/README.md) maps the original experiments A–F to the research.
- [003 — PrismML Ternary Bonsai 2.5 27B native Metal support (PTQ1_0)](003-prism-bonsai-25-metal-plan.md) adds a fail-closed PTQ1_0 codec and Hadamard-folded runtime to the Qwen35 Metal engine, keeping the 5.93 GB ternary footprint with parity, long-context, and performance gates.
