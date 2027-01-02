Implementation plans with acceptance criteria and verification steps. Use the [plan template](../Templates/Plans-template.md).

- [001 — Faster inference per prompt and per weight read](001-inference-throughput-and-latency-plan.md) starts with interactive latency, then covers schema drafting, direct-cache attention, hardware-specific kernels and adaptive speculation. The [paper index](../Papers/README.md) maps the original experiments A–F to the research.
- [002 — Verification pipeline and hardening](002-verification-pipeline-and-ergonomics-plan.md) closes comparator, GPU-skip, measurement-harness, GGUF parser, atomic snapshot publication, scheduler/SSE, and offline artifact/release packaging defects with zero new crates, traits, or CLI subcommands.
