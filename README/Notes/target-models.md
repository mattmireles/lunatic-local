# Target Models — Active

**Owner mandate (2027-01-01):** This is the dedicated list of models where optimization work focuses. On 2027-01-01 the owner named five local coding models and added three local decision models. Additions or removals require the owner; this list supersedes the older model lists in [decision-model-memory.md](decision-model-memory.md) and Plan 001.

**Priority order:** local decision models first, local coding models second; within both tiers prioritize long context (32K/64K/100K, up to each model's maximum) over short-context micro-optimizations. Any optimization task must name the target model(s) from this list; other models receive correctness/dependency fixes only unless the owner adds them.

## Local decision models

| Model | Role and shape | Lunatic support status | Current focus |
| --- | --- | --- | --- |
| **Nemotron 3.5 Decision** (`Nemotron-3.5-Decision-8B`) | 8B bidirectional decision encoder; `/v1/decisions` and `/v1/systemone`, `mistral3` engine, Q4_K_M/Q8_0 GGUF or HF import | ✅ Supported on Apple Metal, Linux Vulkan, and CUDA; catalog entry `nemotron-35-decision-8b` | Finish long-context latency/footprint work: 32K/64K/100K up to 131,072 tokens. PR #476 default NAX attention ≤32,768 tokens and state cache #466 are the current shipped levers; 64K cap gate, shared-layout ruling (opt-in), and M2 Ultra/M4 Max receipts remain open. |
| **GLiDE 27B** (`fastino/GLiDE-27B`) | Qwen3.8-27B-derived hybrid decision model (GDN linear attention + bidirectional full-attention layers), BF16 safetensors, 255-way decision readout, 40K-token default prompt limit, optional vision encoder; System One schema | ❌ Not yet supported: no loader, decision mask/readout path, or catalog entry in this repo | Target a plan/reuse audit against `pplx-decider-v4` (hybrid GDN + non-causal decision) and `qwen35`; long context 32K/40K, BF16 memory footprint, and exact decision/batch parity first. |
| **mammoth-1 27B** (`baselabs/mammoth-1`) | Qwen3.5-27B hybrid fine-tune with block-bidirectional full attention, BF16 safetensors, 16,384-token max, text + image inputs; System One schema and shared-prefix prefill | ❌ Not yet supported: no loader or decision engine path in this repo | Target a plan/reuse audit against the `mistral3` decision engine and `qwen35`; 8K/16K long-context decision latency and footprint, exact block-bidirectional mask parity first. |

## Local coding models

| Model | Engine / format support | Current focus and evidence |
| --- | --- | --- |
| **Qwen4-35B-A3B** | ✅ `qwen4exp`; GGUF on Metal/Vulkan/CUDA, NVFP4/FP8 HF directories CUDA-only; DFlash-2, mmap PLE, Metal concurrent slots | Primary local coding target. Continue long-context prefill/decode and memory work; merged examples: #439 import span, #444 mmap embeddings, #456 PLE cache, #469 exact-width verify; CUDA #474/#477 sampled coding gains. |
| **Qwen3.8-27B** | ✅ `qwen35` dense; GGUF on Metal/Vulkan/CUDA (incl. NVFP4/F8_E4M3), HF NVFP4 CUDA-only; DFlash-2/MTP, vision, concurrent slots | Optimize long-context prefill/decode and memory on Metal; shared Qwen35 engine changes also cover Qwen3.5/3.6/3.8 shapes where measured. |
| **Qwen 3.8 Flash Next** | ✅ Catalog `qwen38-flash-next`, arch `qwen4exp`; 512 experts/top-10/`n_ff=640` supported on Apple Metal and CUDA only (not AMD Vulkan); UD-IQ2_XS ~54.5 GiB minimum | Long-context memory-fit and Metal/CUDA performance work; record measured chip rows per quant. Do not treat it as runnable on 24–64 GiB Macs without a fit plan. |
| **PrismML Ternary Bonsai 2.5 27B** | ❌ Not yet supported; official `PTQ1_0` type-143 ternary g128 + Hadamard-folded Qwen3.8-27B; pinned file 5,993,834,848 bytes, SHA-256 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe` | Governed by [Plan 003](../Plans/003-prism-bonsai-25-metal-plan.md): text-first Metal PTQ1_0 codec/Hadamard runtime/native kernels; MTP, vision, decisions, multi-slot, snapshot, Q2_0/PQ2_0, and CUDA/Vulkan are explicitly out of that plan and refused. |
| **Inkling-2-Mini** | ✅ `inkling2_loop`; GGUF on Metal/Vulkan/CUDA, HF safetensors CUDA-only; vision, DSpark speculative decoding, CUDA TP | Target for long-context and decode/prefill measurement after higher-priority decision/coding work; existing engine/snapshot/DSpark paths are prior art, no dedicated optimization PR yet in this target cycle. |

## Focus rules

- Work on a target model must preserve exact precision, sampling, seed progression, isolation, cancellation, context limits, and refusal semantics. No requantization, approximate attention, relaxed acceptance gates, or dense weight conversions to claim support.
- Supported models in the tables are the only ones claimed as supported. GLiDE 27B, mammoth-1 27B, and Bonsai 2.5 27B are targets for support/enablement work, not runnable models yet; never infer support from their Qwen base architecture.
- Dependencies needed by a target (for example `qwen35` shared kernel fixes) are in scope. Optimizations for non-target models (PPLX Decider, Muse Glimmer, Dory2, Flint, Qwen3.5-4B, etc.) need an owner addition or a concrete dependency justification.
- Update this note when a target becomes supported, its support surface changes, or the owner adds/removes a model.

## References

- [Decision-model memory](decision-model-memory.md): Nemotron 3.5 Decision footprint/long-context leads and measurement rules.
- [Plan 003 — PrismML Ternary Bonsai 2.5 27B PTQ1_0 Metal support](../Plans/003-prism-bonsai-25-metal-plan.md): Bonsai enablement scope and gates. The [three-Mac measurements](bonsai-25-metal-benchmarks.md) compare Prism Bonsai to Lunatic Q4 and explain the pause.
- [Plan 001 — Faster inference per prompt and per weight read](../Plans/001-inference-throughput-and-latency-plan.md): long-context and hardware-measurement framework.
- [Qwen3.x catalog definitions](../../crates/cli/src/catalog.rs), [Qwen3.8-27B recipe](../../recipes/qwen35-27b/swift-1.5-27b-tp2-rtx3090.md), and [Qwen4-35B-A3B recipes](../../recipes/qwen4-35b-a3b/).
- Model cards: [Nemotron-3.5-Decision-8B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16), [GLiDE-27B](https://huggingface.co/fastino/GLiDE-27B), [mammoth-1](https://huggingface.co/baselabs/mammoth-1), [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF).
