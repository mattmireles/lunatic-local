# GGUFlash: An Inference Engine for Fast, Lossless Speculative Decoding of Quantized GGUF LLMs

> **Paper metadata**
>
> - **Authors:** Chi Liu, Xin Chen, Yuchuan Weng, Srinivasan Manoharan
> - **Published:** 2026-12-30
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.48743v1`
> - **Source URL:** https://arxiv.org/abs/2612.48743v1
> - **Edition:** arxiv:2612.48743v1
> - **Ingest source:** `README/Papers/pdfs/2026-liu-gguflash-inference-engine-fast-lossless-speculative.pdf`
> - **PDF SHA-256:** `4b51a0e037db01f22f898d16428361b0f56a98b537006ed96b02b3c1ea6260dd`
> - **HTML SHA-256:** `25286aad48c99f7955ee72ba4849bd9275e9243c088d37f3ad7485ebfa812082`
> - **Evidence Digest:** `354ecd2385ccf13df080240c29f41012b33b0e8a4b631219ad6bc13f296f625f`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Quantized GGUF checkpoints are widely used to deploy open-weight large language models (LLMs), yet single-stream autoregressive decoding remains memory-bandwidth-bound by per-token weight reads. Speculative decoding amortizes this cost across candidate blocks, but on modern hybrid architectures, parallel multi-row verification can alter floating-point reductions and corrupt in-place recurrent states upon draft rejection, silently changing outputs. To address this limitation, we present GGUFlash, an open-source CUDA inference engine for fast and strictly lossless speculative decoding on GGUF models. GGUFlash combines load-time INT8 tensor-core weight repacking with row-invariant reductions, position-keyed sampling, and tape-and-fold recurrent state rollback across dense, Gated DeltaNet hybrid, and Mixture-of-Experts (MoE) architectures. Evaluations on NVIDIA H100 show that GGUFlash outperforms plain `llama.cpp` by $2.96$–$6.21\times$, `llama.cpp` with native `DFlash(2)` by $1.29$–$1.88\times$, and `llama.cpp` long-prompt prefill by $2.0$–$3.8\times$ ($2.16$–$4.40\times$ over its own plain decoder), with $100\%$ token-identical outputs. GGUFlash is available on GitHub and PyPI.

## 1 Introduction

Quantized checkpoints in GGUF format are a standard way to run open-weight language models locally (Gerganov and contributors, 2023). Yet interactive tasks—code synthesis, multi-step reasoning, and reproducible benchmark sweeps—remain bound by memory bandwidth, as autoregressive decoding reads the full model for every token. Even on an NVIDIA H100 (3.35 TB/s peak bandwidth), reading a 16.6 GB 4-bit 27B checkpoint caps single-stream decoding below 200 tokens/s (`llama.cpp` reaches 86–88 tokens/s), and cross-request batching cannot cut single-request latency.

**(a) How the target checks a block of proposed tokens**

**GGUF Weights** Q4_K / Q5_K / Q6_K

**Load-Time Repack** Planar INT8 tiles + separate scales

**Block Verifier** $1{+}k$ rows share weight read; fixed-$K$ split; $(seed,pos)$ RNG

**Draft Source** Suffix lookup or `DFlash(2)` block

**gguflash** `run`: compare `serve`: stream

$k$ drafts

hidden taps

**(b) The target accepts two proposals and replaces the third**

**Committed**

$S_{t},\text{KV}_{<t}$

$x_{t}$

$\hat{x}_{t+1}$

$\hat{x}_{t+2}$

$\hat{x}_{t+3}$

Verify inputs (anchor + 3 drafts)

$\hat{x}_{t+1}$

$\hat{x}_{t+2}$

$y_{t+3}$

unused

Emit $\hat{x}_{t+1},\hat{x}_{t+2}$ + target $y_{t+3}$

**Record All Four Rows** Save temporary updates; leave $S_{t}$ unchanged

**Replay First Three Rows** Apply $(x_{t},\hat{x}_{t+1},\hat{x}_{t+2})$ to $S_{t}$; discard $\hat{x}_{t+3}$

**Next Cycle** State $S_{t+3}$ Anchor $y_{t+3}$

Figure 1: **(a)** The verifier shares weight reads across the last emitted token (the anchor) and $k$ proposals. **(b)** The upper row shows the inputs, the lower row the outputs. The verifier rejects $\hat{x}_{t+3}$ and emits $y_{t+3}$ instead. The replacement enters the saved state only when the model processes it as the next anchor.

Speculative decoding breaks this ceiling by verifying a block of candidate tokens in one pass over the target weights (Leviathan et al., 2023; Chen et al., 2023). Making block verification both fast and strictly lossless on modern GGUF models, however, faces two systems obstacles. First, varying the candidate row count on GPU tensor cores can alter floating-point reduction order or random-number consumption, flipping close token decisions and breaking reproducibility. Second, recent checkpoints pair attention with recurrent linear-attention layers such as Gated DeltaNet (Yang et al., 2025) and sparse mixture-of-experts (MoE) routing; unlike key–value caches that rewind a pointer on rejection, recurrent layers overwrite their state in place, letting rejected drafts corrupt later tokens.

To bridge this gap, we present GGUFlash, (Footnote 1: `https://github.com/chi2liu/gguflash`) an open-source inference engine for lossless speculative decoding on quantized GGUF models (Figure 1). At load time, GGUFlash repacks mixed GGUF quantizations into tensor-core layouts so that one weight read verifies an anchor token and $k$ proposals—from suffix lookup or `DFlash`/`DFlash 2` block drafters—inside captured execution graphs. Fixed-order reductions, deterministic expert grouping, and position-keyed sampling keep outputs invariant to block size, while a tape-and-fold mechanism adapted from Splash (Inco AI, 2026c) commits recurrent updates only for accepted tokens.

Distributed via `pip`, (Footnote 2: `https://pypi.org/project/gguflash/`) GGUFlash exposes a CLI runner (`gguflash run`) with built-in parity checks and an OpenAI-compatible server (`gguflash serve`) with prefix reuse and speculative lanes across dense, Gated DeltaNet hybrid, and MoE models. Across three Qwen models and three benchmarks on H100, GGUFlash decodes $2.96$–$6.21\times$ faster than plain `llama.cpp` and $1.29$–$1.88\times$ faster than `llama.cpp`+`DFlash(2)` ($2.16$–$4.40\times$ over its own plain decoder), prefills long prompts $2.0$–$3.8\times$ faster, and matches plain decoding token-for-token in all 5,400 greedy and stochastic runs on H100, A100, and RTX PRO 6000.

## 2 Related Work

| Capability        | `llama.cpp^a` | vLLM/SGL^b | Splash | GGUFlash |
| ----------------- | ------------- | ---------- | ------ | -------- |
| Accelerator       | CPU/GPU       | CUDA       | Metal  | CUDA     |
| Hybrid+MoE GGUF   | ✓             | –^b        | ✓      | ✓        |
| `DFlash(2)` draft | ✓             | –          | ✓      | ✓        |
| CLI parity check  | –             | –          | –      | ✓        |
| Speculative lanes | –             | –          | –      | ✓        |

Table 1: GGUF support in the builds we tested. A dash means the feature was unavailable in that build. ^a`llama.cpp` `f5100a8`. ^bvLLM 0.11.0 and SGLang 0.5.21.

##### GGUF runtimes and NLP system toolkits.

`llama.cpp` (Gerganov and contributors, 2023) already supports prompt lookup and native `DFlash(2)` speculation. Of our three GGUF checkpoints, the vLLM (Kwon et al., 2023) and SGLang builds we tested loaded only the dense 8B model (Table 1). Xinference (Lu et al., 2024) manages multiple serving backends, while ArcLight (Xu et al., 2026) reduces memory traffic on many-core CPUs. Our interface follows the example of PyMarian (Gowda et al., 2024) and Evalica (Ustalov, 2025) in exposing an optimized backend through a small set of commands. We include an output comparison in the timing command itself.

##### Speculative decoding and low-bit verification.

Drafts can come from auxiliary heads (Cai et al., 2024) or target features (Li et al., 2024), and verifiers can check entire token trees (Miao et al., 2024). We check a single sequence, using suffix lookup (Saxena, 2023) or the released `DFlash` (Chen et al., 2026; z-lab, 2025) and `DFlash 2` (Inco AI, 2026a; Inco AI, 2026b) drafters. Our closest predecessor, Splash (Inco AI, 2026c), combines GGUF, `DFlash 2` and recurrent rollback on Apple Metal. On tensor-core GPUs, sharing low-bit weights across rows (Frantar et al., 2025) raises a numerical problem: a row must give the same result alone and in a block.

## 3 System Architecture

As shown in Figure 1a, GGUFlash couples a C++/CUDA backend—comprising a load-time GGUF repacker, a graph-captured block verifier, a hybrid KV/recurrent state manager, and pluggable drafters—with Python CLI and HTTP frontends across the three model families in Table 2. With checkpoint, GPU, prefill path, KV precision, and seed fixed, GGUFlash guarantees _lossless_ decoding: every emitted token ID matches plain generation. Below we detail the anchor-delayed cycle (§3.1), row-invariant verification (§3.2), and recurrent rollback with position-keyed sampling (§3.3).

### 3.1 Speculative Cycle and Anchor-Delayed State

GGUFlash maintains a one-token lag between emitted output and committed model state: at the start of each cycle, the user has already received token $x_{t}$—the _anchor_—which the target model has not yet ingested. To propose $k$ continuations, the drafter first searches the context for a matching suffix (Saxena, 2023); on a miss, a neural block drafter (`DFlash`/`DFlash 2`) predicts $\hat{x}_{t+1:t+k}$ in one pass from tapped target hidden states. The target verifier then evaluates $(x_{t},\hat{x}_{t+1},\dots,\hat{x}_{t+k})$ together under a causal mask.

Figure 1b traces a partial match where the target agrees with $\hat{x}_{t+1}$ and $\hat{x}_{t+2}$ but rejects $\hat{x}_{t+3}$ in favor of $y_{t+3}$. The engine emits $\hat{x}_{t+1},\hat{x}_{t+2},y_{t+3}$, commits state across the three valid inputs $(x_{t},\hat{x}_{t+1},\hat{x}_{t+2})$, and promotes $y_{t+3}$ to the next anchor. In general, accepting a prefix of length $a\in[0,k]$ commits $a{+}1$ inputs and emits $a{+}1$ tokens, guaranteeing forward progress even when $a{=}0$.

### 3.2 Row-Invariant Tensor-Core Verification

A single GGUF file often mixes multiple block formats (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`). Rather than dequantizing per step, GGUFlash repacks weights once at load time into 16-byte lane-aligned tiles matching the INT8 tensor-core instruction (`mma.m16n8k32`), storing scales and minima in separate arrays while quantizing activations on the fly. Verifying 8 or 16 rows therefore reads each dense weight matrix once inside per-bucket execution graphs.

To prevent block size from perturbing rounding, dot products partition strictly along inner dimension $K$ and reduce across warps in fixed order, yielding bit-identical projections from 1 to 64 rows on 27B; Flash-Decoding attention likewise merges split-$K$ chunks in fixed serial order (Dao et al., 2022). For the 35B MoE model (one shared plus eight of 256 routed experts per token), the router breaks score ties by lower expert index, groups active rows by expert on device to coalesce weight reads, and accumulates expert outputs in fixed slot order.

| Model (Quant.)              | Arch.    | GGUF    | $k$ | VRAM (P/S)    |
| --------------------------- | -------- | ------- | --- | ------------- |
| `Qwen3-8B` (`Q4_K_M`)       | Dense    | 5.0 GB  | 15  | 6.3/8.3 GiB   |
| `Qwen3.8-27B` (`UD-Q4`)     | GDN Hyb. | 16.6 GB | 7   | 21.9/25.3 GiB |
| `Qwen3.6-35B-A3B` (`UD-Q4`) | GDN+MoE  | 22.1 GB | 7   | 22.0/22.8 GiB |

Table 2: Supported GGUF checkpoints (`UD-Q4` = `UD-Q4_K_M`), max draft block $k$, and peak H100 VRAM (plain/speculative) at 2,048 context including prefill buffers.

### 3.3 Tape-and-Fold Rollback and Sampling

When $\hat{x}_{t+3}$ is rejected in Figure 1b, attention layers simply rewind their valid KV length, whereas each Gated DeltaNet (GDN) head mutates a $128{\times}128$ recurrent state and short causal-convolution history in place. To avoid snapshotting full state matrices per candidate, verification leaves the committed state $S_{t}$ untouched and logs per-row convolution inputs and recurrent deltas to a scratch _tape_; once $a$ is known, a second kernel (`fold`) replays only the anchor and $a$ accepted rows into $S_{t+a+1}$.

On long prompts, compiler FMA contraction initially caused slight drift between verification and replay; enforcing explicit round-to-nearest intrinsics (`__fmaf_rn`, `__fmul_rn`) in both kernels eliminated this discrepancy. Finally, stochastic verification derives each random draw directly from `(seed, position)` rather than a stateful counter, so rejected proposals never shift downstream sampling draws.

## 4 System Usage and Demonstration

Released under the Apache-2.0 license for NLP researchers and local-LLM developers, GGUFlash ships prebuilt CUDA 12 and 13 binaries in a `pip` wheel for Linux x86-64 (`sm_80+` GPUs) with no local compilation. Running `gguflash check` verifies the GPU, driver, and cuBLAS environment; on first use, GGUFlash automatically resolves and caches the GGUF checkpoint and matching `DFlash(2)` draft from Hugging Face (or loads local files offline), starting at 8.3 GiB VRAM for `Qwen3-8B` at 2,048 context (Table 2; setup in Appendix A). An accompanying 99-second screencast demonstrates both live workflows below.

**gguflash run --- H100 (Qwen3.8-27B, temp=0.7, seed=5)** **Prompt:** _Write a concise Python function that merges two sorted lists. Code only, no comments or docstrings._ `def merge_sorted(a, b): i = j = 0; res = []; ...` **plain: 109.3 $\to$ spec: 325.8 tok/s (2.98$\times$, 3.94 tok/cyc) outputs identical (93 tokens): YES**   **Try the smaller 8B model locally:** `$ MODEL=unsloth/Qwen3-8B-GGUF:Q4_K_M $ gguflash run --model "$MODEL" --ctx 2048 -n 96 \ --prompt "..." $ gguflash serve --model "$MODEL" --ctx auto --lanes auto`

Figure 2: A sampled 27B run on H100 (top) and commands for the smaller 8B model (bottom). Appendix A gives the exact replay commands.

Figure 3: H100 decode throughput across both engines. Gray bars show `llama.cpp` plain and `llama.cpp`+`DFlash(2)`; colored bars show GGUFlash. Labels above the bars give the paired speedup within GGUFlash (**vs. Plain** in Table 3); the panels use different vertical scales.

##### Side-by-side CLI parity and profiling (`gguflash run`).

Given any prompt, a CPU-only `llama-server` sidecar applies the chat template once and passes identical input token IDs to the plain and speculative decoders back-to-back. As shown in Figure 2, the terminal reports decode throughput (`tok/s`), accepted block yield (`tok/cyc`), and an exact token-ID check (`outputs identical (93 tokens): YES`); on this sampled 27B run, emitting 3.94 tokens per cycle delivers a $2.98\times$ wall-clock speedup ($325.8$ vs. $109.3$ tokens/s) after draft and multi-row verification overhead. Any token mismatch triggers a nonzero exit code for automated CI regression testing. Varying `--seed` or switching from code synthesis to open-ended prose lets users directly inspect how output predictability governs acceptance yield while confirming parity at each seed.

##### OpenAI-compatible streaming and stateful serving (`gguflash serve`).

For application integration, `gguflash serve` exposes `/v1/chat/completions` and `/v1/completions` to standard OpenAI SDKs and chat UIs, supporting token streaming (333.1 vs. 334.3 tokens/s on 27B), `reasoning_content`, incremental `tool_calls`, multimodal `--mmproj` inputs on the hybrid models, and concurrent speculative `--lanes`. Across multi-turn sessions, the prefix cache snapshots both attention KV caches and GDN recurrent states: in a 5,538-token 35B-A3B follow-up turn, reusing 5,537 cached tokens cuts prefill from 510 to 4 ms with identical output.

|                   |           | `llama.cpp` (H100) |            | GGUFlash (H100) |               | Speculative speedup ratios |              |              |           |
| ----------------- | --------- | ------------------ | ---------- | --------------- | ------------- | -------------------------- | ------------ | ------------ | --------- |
| Model             | Dataset   | Plain              | +DFlash(2) | Plain           | Speculative   | vs. Plain                  | vs. ll.      | vs. ll.+DF   | Tok./cyc. |
| `Qwen3-8B`        | MT-Bench  | 238.0              | 429        | $343.1\pm 7.7$  | $805\pm 391$  | $2.36\times$               | $3.38\times$ | $1.88\times$ | 4.2       |
| (Dense, Q4_K_M)   | HumanEval | 238.5              | 802        | $337.2\pm 5.3$  | $1481\pm 276$ | $4.40\times$               | $6.21\times$ | $1.85\times$ | 7.8       |
|                   | GSM8K     | 239.4              | 640        | $342.1\pm 2.0$  | $977\pm 136$  | $2.86\times$               | $4.08\times$ | $1.53\times$ | 5.1       |
| `Qwen3.8-27B`     | MT-Bench  | 87.9               | 230        | $110.9\pm 0.5$  | $312\pm 82$   | $2.82\times$               | $3.56\times$ | $1.36\times$ | 3.7       |
| (GDN Hybrid)      | HumanEval | 87.8               | 250        | $110.4\pm 0.4$  | $349\pm 53$   | $3.17\times$               | $3.98\times$ | $1.40\times$ | 4.1       |
|                   | GSM8K     | 86.2               | 296        | $110.9\pm 0.2$  | $383\pm 65$   | $3.45\times$               | $4.44\times$ | $1.29\times$ | 4.5       |
| `Qwen3.6-35B-A3B` | MT-Bench  | 242.9              | 434        | $331.8\pm 1.5$  | $718\pm 171$  | $2.16\times$               | $2.96\times$ | $1.65\times$ | 4.6       |
| (GDN + MoE)       | HumanEval | 242.7              | 487        | $332.2\pm 1.4$  | $814\pm 102$  | $2.45\times$               | $3.36\times$ | $1.67\times$ | 5.3       |
|                   | GSM8K     | 242.4              | 506        | $331.2\pm 2.1$  | $869\pm 94$   | $2.62\times$               | $3.58\times$ | $1.72\times$ | 5.6       |

Table 3: H100 greedy decode throughput in tokens/s, excluding prefill. **vs. Plain** is the mean per-prompt speedup over GGUFlash plain decoding; **vs. ll.** and **vs. ll.+DF** divide GGUFlash mean speculative throughput by `llama.cpp` plain and `llama.cpp`+`DFlash(2)`. Each row covers 80 prompts: three runs per prompt for GGUFlash (mean $\pm$ SD) and plain `llama.cpp`, one for `llama.cpp` with a BF16 draft.

Figure 4: Per-prompt speedup tail distribution on H100. Each curve counts unique prompts (out of 80) whose mean paired speedup meets or exceeds the horizontal threshold; the dashed line marks $2\times$.

## 5 Experimental Evaluation

### 5.1 Experimental Setup

We benchmark GGUFlash against `llama.cpp` (`f5100a8`, `-fa on -ngl 99`) in plain and native `DFlash(2)` modes with identical drafts on an H100 80 GB GPU (CUDA 13.0). Across the models in Table 2, we run 80 prompts each from MT-Bench (Zheng et al., 2023), HumanEval (Chen et al., 2021), and GSM8K (Cobbe et al., 2021), applying the chat template once (thinking off on 8B, on for hybrids). At context 2,048, `gguflash --list` greedily generates 256 tokens, checks all 256 IDs, and times the 255 post-prefill tokens over three runs per prompt, reporting mean paired speedups and ratios over both `llama.cpp` baselines.

### 5.2 Decoding Throughput

GGUFlash leads `llama.cpp` in both modes across all nine cells (Figure 3, Table 3). Load-time INT8 repacking and graph capture make plain GGUFlash $1.26$–$1.44\times$ faster than plain `llama.cpp` ($1.05$–$1.32\times$ up to $B{=}16$; Table 12). With speculation, GGUFlash reaches $2.96$–$6.21\times$ plain `llama.cpp`—peaking at 1,481, 383, and 869 tokens/s on 8B, 27B, and 35B-A3B—and $1.29$–$1.88\times$ `llama.cpp`+`DFlash(2)` ($1.44$–$1.80\times$ on full-256-token non-EOS server runs; Appendix C), while adding $2.16$–$4.40\times$ over plain GGUFlash.

### 5.3 Exactness and Task Quality

All 5,040 greedy pairs (2,160 H100, 720 A100, 2,160 RTX PRO 6000) matched on $100\%$ of tokens. On H100 ($\text{temp.}{=}0.7$, $\text{top-}p{=}0.95$), 30 prompts per model across seeds $\{3,5,7,11\}$ yielded four distinct continuations per prompt while matching on all 256 IDs across all 360 pairs (Appendix C); explicit round-to-nearest replay (§3.3) likewise preserved parity on 30K-token 27B inputs. With thinking disabled (Table 4), both GGUFlash modes solve the exact same GSM8K and HumanEval counts, matching `llama.cpp`.

|                 |         |               | GGUFlash      |               |
| --------------- | ------- | ------------- | ------------- | ------------- |
| Benchmark ($N$) | Model   | `llama.cpp`   | Plain         | Spec.         |
| GSM8K (1,319)   | 8B      | 1,232 (93.4%) | 1,236 (93.7%) | 1,236 (93.7%) |
| GSM8K (400)     | 27B     | 358 (89.5%)   | 356 (89.0%)   | 356 (89.0%)   |
| GSM8K (400)     | 35B-A3B | 365 (91.2%)   | 371 (92.8%)   | 371 (92.8%)   |
| HumanEval (164) | 8B      | 139 (84.8%)   | 139 (84.8%)   | 139 (84.8%)   |
| HumanEval (164) | 27B     | 153 (93.3%)   | 152 (92.7%)   | 152 (92.7%)   |
| HumanEval (164) | 35B-A3B | 153 (93.3%)   | 152 (92.7%)   | 152 (92.7%)   |

Table 4: Problems solved with greedy decoding and thinking disabled. We allow 640 tokens on GSM8K and 768 on HumanEval (sandboxed `pass@1`).

Figure 5: H100 scaling: **(a)** multi-row verification time normalized to one row at context 2,048 (1-row times in legend); **(b)** prefill throughput on identical inputs (best of three runs; Table 11), with cross-engine speedups over `llama.cpp`.

## 6 Performance Analysis

### 6.1 Acceptance and Drafter Ablation

Speedup tracks output predictability: on 8B, each cycle emits $7.8$ tokens on `HumanEval` versus $4.2$ on `MT-Bench`, for paired mean speedups of $4.40\times$ ($[4.22,4.61]$) and $2.36\times$ ($[2.11,2.63]$). Because slower prompts dominate elapsed time, all 240 chat runs drop from $178.49$ to $91.45$ s—a $1.95\times$ total speedup (Table 7). At $2\times$ in Figure 4, 73/80 chat prompts qualify on 27B versus 42 on 8B and 44 on 35B-A3B, though 8B retains higher chat throughput ($805$ vs. $312$ tokens/s). On 20 `HumanEval` prompts (Table 10), suffix lookup lifts 8B from $325.5$ to $557.1$ tokens/s, neural `DFlash` reaches $1{,}301.5$, and both together reach $1{,}396.7$, with a similar margin on 27B.

### 6.2 Verification, Prefill, and Concurrency

Dense layers share weight tiles across candidate rows, so eight-row verification adds only $8.7\%$ latency over one row on 8B and $6.2\%$ on 27B (Figure 5a). In `Qwen3.6-35B-A3B`, each row routes to eight of 256 experts, widening HBM weight reads; device-side expert grouping cuts the eight-row pass from $5.9$ to $5.1$ ms ($+70.3\%$ over one row). Before decoding, Hopper `wgmma` projections and chunked WY GDN prefill run 1K–11K prompts at $2.0$–$3.8\times$ `llama.cpp`, hitting $26.2$K tokens/s on 35B-A3B at 2,699 tokens (Figure 5b; Table 11). Under concurrent 27B H100 load, multi-lane speculation beats plain batching at four streams ($459$–$557$ vs. $421$ tokens/s; plain batching leads `llama-batched-bench` by $1.17$–$1.32\times$, Table 12), while plain batching wins at six ($612$ vs. $476$–$596$) as target verification batches across lanes whereas drafting stays sequential.

### 6.3 Cross-GPU Portability

Tokens per cycle shift by at most ${\sim}0.1$ across GPUs, whereas throughput ratios reflect kernel tuning (Table 5; Appendix D): GGUFlash leads `llama.cpp`+`DFlash(2)` by $1.26$–$2.04\times$ on A100 (`sm_80`), and on untuned RTX PRO 6000 Blackwell (`sm_120`) retains $1.25$–$1.57\times$ on 8B and $1.33$–$1.34\times$ on 35B-A3B while matching on 27B ($1.00$–$1.07\times$; $2.8$–$3.5\times$ plain `llama.cpp`).

| GPU (Arch.)  | Ref. vs. `llama.cpp` | 8B                | 27B               | 35B-A3B           |
| ------------ | -------------------- | ----------------- | ----------------- | ----------------- |
| H100 80 GB   | Plain / ll. plain    | 1.41–1.44$\times$ | 1.26–1.29$\times$ | 1.37$\times$      |
| (`sm_90`)    | Spec./ll.+DF(2)      | 1.53–1.88$\times$ | 1.29–1.40$\times$ | 1.65–1.72$\times$ |
| A100 80 GB   | Plain / ll. plain    | 1.37–1.38$\times$ | 1.21–1.23$\times$ | 1.36–1.38$\times$ |
| (`sm_80`)    | Spec./ll.+DF(2)      | 1.63–2.04$\times$ | 1.26–1.34$\times$ | 1.81–1.86$\times$ |
| RTX PRO 6000 | Plain / ll. plain    | 1.10–1.11$\times$ | 1.03$\times$      | 1.02–1.03$\times$ |
| (`sm_120`)   | Spec./ll.+DF(2)      | 1.25–1.57$\times$ | 1.00–1.07$\times$ | 1.33–1.34$\times$ |

Table 5: Same-GPU throughput ratios of GGUFlash over `llama.cpp` across three tasks (plain and `DFlash(2)`).

## 7 Conclusion

We presented GGUFlash, an open-source inference engine for lossless block-speculative GGUF decoding without checkpoint conversion. Coupling architecture-aware quantized kernels with suffix and `DFlash` block drafting under deterministic verification accelerates both prefill and generation over `llama.cpp` across dense (`Qwen3-8B`), recurrent-hybrid (`Qwen3.8-27B`), and MoE (`Qwen3.6-35B-A3B`) models—up to $6.21\times$ over plain `llama.cpp` and $1.88\times$ over `llama.cpp`+`DFlash(2)` on H100 with exact parity across 5,400 greedy and sampled runs. Released under Apache-2.0 with prebuilt `pip` wheels, a parity-auditing CLI, and an OpenAI-compatible server, GGUFlash works out of the box; future work will batch drafting across concurrent lanes, add Blackwell (`sm_120`) schedules, and broaden model support.

## Limitations

GGUFlash currently targets single-GPU execution across three Qwen families (Table 2), requiring a compatible `DFlash` draft and extra VRAM for draft buffers and long-context KV caches; multi-GPU parallelism and non-Qwen backbones are not yet supported. Sequential neural drafting causes plain batching to overtake speculation above four concurrent 27B streams, and current kernels target Ampere/Hopper rather than Blackwell (`sm_120`). Decode speedups exclude model loading and network I/O, and sampling parity holds under fixed KV precision, prefill chunking, and GGUFlash’s 64-candidate top-$p$ prefilter.

## Ethics Statement

Lossless speculation preserves the target model’s output distribution, neither amplifying nor mitigating upstream biases or safety risks; users must follow each checkpoint’s license and usage terms, and all evaluated artifacts are public. By default, `gguflash serve` binds to `127.0.0.1` without authentication, retains prefix caches, fetches missing weights unless offline, and accepts image URLs; shared or network-exposed deployments require authentication, cache isolation, and URL filtering.

## References

- Cai et al. (2024) Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. 2024. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In _Proceedings of the 41st International Conference on Machine Learning_.
- Chen et al. (2023) Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating large language model decoding with speculative sampling. _arXiv preprint arXiv:2302.01318_.
- Chen et al. (2026) Jian Chen, Yesheng Liang, and Zhijian Liu. 2026. DFlash: Block diffusion for flash speculative decoding. _arXiv preprint arXiv:2602.06036_.
- Chen et al. (2021) Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, et al. 2021. Evaluating large language models trained on code. _arXiv preprint arXiv:2107.03374_.
- Cobbe et al. (2021) Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. 2021. Training verifiers to solve math word problems. _arXiv preprint arXiv:2110.14168_.
- Dao et al. (2022) Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. 2022. FlashAttention: Fast and memory-efficient exact attention with IO-awareness. In _Advances in Neural Information Processing Systems_.
- Frantar et al. (2025) Elias Frantar, Roberto L. Castro, Jiale Chen, Torsten Hoefler, and Dan Alistarh. 2025. MARLIN: Mixed-precision auto-regressive parallel inference on large language models. In _Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming_.
- Gerganov and contributors (2023) Georgi Gerganov and contributors. 2023. llama.cpp: LLM inference in C/C++. `https://github.com/ggml-org/llama.cpp`.
- Gowda et al. (2024) Thamme Gowda, Roman Grundkiewicz, Elijah Rippeth, Matt Post, and Marcin Junczys-Dowmunt. 2024. PyMarian: Fast neural machine translation and evaluation in Python. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing: System Demonstrations_, pages 328–335, Miami, Florida, USA. Association for Computational Linguistics.
- Inco AI (2026a) Inco AI. 2026a. DFlash 2: Keep drafting parallel. `https://inco.ai/blog/dflash2/`.
- Inco AI (2026b) Inco AI. 2026b. Qwen3.8-27B-DFlash2 and Qwen3.6-35B-A3B-DFlash2 (draft checkpoints). `https://huggingface.co/incoai`.
- Inco AI (2026c) Inco AI. 2026c. Splash: A local engine built around the model. `https://github.com/incoai/splash`.
- Kwon et al. (2023) Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles_.
- Leviathan et al. (2023) Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast inference from transformers via speculative decoding. In _Proceedings of the 40th International Conference on Machine Learning_.
- Li et al. (2024) Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024. EAGLE: Speculative sampling requires rethinking feature uncertainty. In _Proceedings of the 41st International Conference on Machine Learning_.
- Lu et al. (2024) Weizheng Lu, Lingfeng Xiong, Feng Zhang, Xuye Qin, and Yueguo Chen. 2024. Xinference: Making large model serving easy. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing: System Demonstrations_, pages 291–300, Miami, Florida, USA. Association for Computational Linguistics.
- Miao et al. (2024) Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, and Zhihao Jia. 2024. SpecInfer: Accelerating large language model serving with tree-based speculative inference and verification. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems_.
- Qwen Team (2025) Qwen Team. 2025. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_.
- Saxena (2023) Apoorv Saxena. 2023. Prompt lookup decoding. `https://github.com/apoorvumang/prompt-lookup-decoding`.
- Ustalov (2025) Dmitry Ustalov. 2025. Reliable, reproducible, and really fast leaderboards with Evalica. In _Proceedings of the 31st International Conference on Computational Linguistics: System Demonstrations_, pages 46–53, Abu Dhabi, UAE. Association for Computational Linguistics.
- Xu et al. (2026) Yuzhuang Xu, Xu Han, Yuxuan Li, and Wanxiang Che. 2026. ArcLight: A lightweight LLM inference architecture for many-core CPUs. In _Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 3: System Demonstrations)_, pages 178–186, San Diego, California, United States. Association for Computational Linguistics.
- Yang et al. (2025) Songlin Yang, Jan Kautz, and Ali Hatamizadeh. 2025. Gated delta networks: Improving Mamba2 with delta rule. In _International Conference on Learning Representations_.
- z-lab (2025) z-lab. 2025. Qwen3-8B-DFlash-b16 (draft checkpoint). `https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16`.
- Zheng et al. (2023) Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric Xing, Hao Zhang, Joseph E. Gonzalez, and Ion Stoica. 2023. Judging LLM-as-a-judge with MT-Bench and chatbot arena. In _Advances in Neural Information Processing Systems_.

## Appendix A Experimental Setup, Checkpoints, and Reproduction

### A.1 Environment and Usage Examples

GGUFlash targets Linux x86-64 (`manylinux_2_31`) with Python $\geq 3.9$ and an NVIDIA GPU of compute capability $8.0$ or higher. Each release wheel bundles both CUDA 12 (driver $\geq 525$) and CUDA 13 (driver $\geq 580$, with `gguflash[cu13]` supplying cuBLAS for native Blackwell execution). The first invocation caches the target GGUF and companion draft from Hugging Face; subsequent or air-gapped runs operate offline via `HF_HUB_OFFLINE=1` or local checkpoint paths. Interactive CLI calls handle tokenization automatically, whereas the benchmark harnesses in `dev/benchmarks/` pass pre-tokenized prompt lists directly to the native binary via `--list`.

```
pip install gguflash==0.1.1
gguflash check
MODEL=unsloth/Qwen3-8B-GGUF:Q4_K_M
gguflash run --ctx 2048 -n 96 --model "$MODEL" \
  --prompt "Explain why the sky is blue in \
two sentences."
gguflash serve --ctx 2048 --model "$MODEL"
```

Once `gguflash serve` is listening, standard OpenAI clients or `curl` can stream completions:

```
API=http://127.0.0.1:8000/v1
curl -N "$API/chat/completions" \
  -H ’Content-Type: application/json’ \
  -d ’{"model":"unsloth/Qwen3-8B-GGUF:Q4_K_M",
       "messages":[{"role":"user",
       "content":"Why is the sky blue?"}],
       "max_tokens":96,"stream":true}’
```

The command below reproduces the sampled 27B run shown in Figure 2. In the companion 8B greedy screen recording (4,096 context, 96-token budget), plain and speculative modes match across all 57 generated tokens while throughput rises from $353.4$ to $451.8$ tokens/s ($1.28\times$, $2.29$ tokens/cycle):

```
MODEL=unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M
PROMPT="Write a concise Python function that"
PROMPT="$PROMPT merges two sorted lists."
PROMPT="$PROMPT Code only, no comments or"
PROMPT="$PROMPT docstrings."
gguflash run --model "$MODEL" --ctx 4096 -n 256 \
  --temp 0.7 --top-p 0.95 --seed 5 \
  --prompt "$PROMPT"
```

### A.2 Pinned Checkpoints and Licenses

GGUFlash is released under the Apache-2.0 license. Our evaluation pins three Unsloth GGUF target snapshots—`Qwen3-8B` (`Q4_K_M`) (Qwen Team, 2025), `Qwen3.8-27B` (`UD-Q4_K_M`), and `Qwen3.6-35B-A3B` (`UD-Q4_K_M`)—paired with the `8B DFlash`, `27B DFlash 2`, and `35B-A3B DFlash 2` draft checkpoints (all Apache-2.0). Both recurrent-hybrid models are evaluated with the learned block-length selector disabled. Prompt-construction scripts and parity regression suites reside in `dev/benchmarks/` and `docs/validate.md` of the repository.

### A.3 Baseline Configuration for `llama.cpp`

We compile `llama.cpp` at commit `f5100a8` with CUDA enabled and convert each Hugging Face draft directory to BF16 GGUF via `convert_hf_to_gguf.py` (`--outtype bf16 --target-model-dir <TARGET_HF>`). Each configuration runs on a dedicated GPU via `llama-server`:

```
llama-server -m "$TARGET_GGUF" -md "$DRAFT_GGUF" \
  -ngl 99 -fa on --parallel 1 -c 4096 \
  --spec-type draft-dflash2 --spec-draft-n-max 7
```

For `Qwen3-8B`, we set `--spec-type draft-dflash` and `--spec-draft-n-max 15`; plain baselines omit `-md` and the `--spec-*` flags. Benchmark requests specify `n_predict=256`, `temperature=0`, `top_k=1`, and `cache_prompt=false`.

## Appendix B Per-Prompt Throughput Distribution

Table 6 reports per-prompt summary statistics on H100. Each prompt’s rate first averages three repeated runs; 95% confidence intervals use a 10,000-resample prompt-level bootstrap. Speedup denotes the paired plain-to-speculative throughput ratio within GGUFlash, and $\tau$ gives the min–max range of tokens emitted per verification cycle (including the guaranteed anchor token). Figure 4 plots, for each threshold $s$, the number of prompts out of 80 whose three-run speculative throughput sum divided by three-run plain throughput sum in `h100-gguflash-release-pairs.csv` is at least $s$ (e.g., 42 on `MT-Bench` and 80 each on `HumanEval` and `GSM8K` for 8B at $s{=}2$).

| Model   | Data      | plain | spec. mean [CI]   | spec. median | speedup mean [CI] | speedup median | $<$1.5$\times$ | $\tau$ range |
| ------- | --------- | ----- | ----------------- | ------------ | ----------------- | -------------- | -------------- | ------------ |
| 8B      | MT-Bench  | 343.1 | 805 [722, 893]    | 703          | 2.36 [2.11, 2.63] | 2.03           | 25/80          | 1.9–11.0     |
| 8B      | HumanEval | 337.2 | 1481 [1423, 1544] | 1442         | 4.40 [4.22, 4.61] | 4.26           | 0/80           | 5.0–13.2     |
| 8B      | GSM8K     | 342.1 | 977 [948, 1007]   | 971          | 2.86 [2.77, 2.94] | 2.83           | 0/80           | 3.5–8.1      |
| 27B     | MT-Bench  | 110.9 | 312 [295, 331]    | 290          | 2.82 [2.66, 2.99] | 2.61           | 0/80           | 2.3–6.4      |
| 27B     | HumanEval | 110.4 | 349 [338, 361]    | 346          | 3.17 [3.06, 3.28] | 3.13           | 0/80           | 3.0–5.8      |
| 27B     | GSM8K     | 110.9 | 383 [368, 397]    | 382          | 3.45 [3.32, 3.58] | 3.44           | 0/80           | 2.9–5.9      |
| 35B-A3B | MT-Bench  | 331.8 | 718 [681, 756]    | 694          | 2.16 [2.05, 2.27] | 2.09           | 4/80           | 2.9–6.9      |
| 35B-A3B | HumanEval | 332.2 | 814 [792, 837]    | 814          | 2.45 [2.38, 2.52] | 2.45           | 0/80           | 3.7–7.0      |
| 35B-A3B | GSM8K     | 331.2 | 869 [848, 890]    | 879          | 2.62 [2.56, 2.68] | 2.65           | 0/80           | 4.0–6.8      |

Table 6: H100 per-prompt decoding statistics (tokens/s), with 95% prompt-level bootstrap intervals in brackets.

## Appendix C Timing Sensitivity and Multi-Seed Parity Audit

### C.1 Workload Decode-Time Ratio and Early-Stop Sensitivity

Whereas Table 6 weights each prompt equally, dividing total plain decode time by total speculative decode time across all 240 generations (255 timed tokens each, excluding prefill) yields workload wall-clock speedups of $1.95$–$4.26\times$ (Table 7, _Time_). Across the 720 speculative `llama.cpp` server requests, 147 stopped before 256 tokens; Table 3 retains all 80 prompts per task (_All_), while the sensitivity column (_Subset_) restricts both engines to the $n$ prompt indices where `llama-server` emitted all 256 tokens. On this matched-length subset, GGUFlash sustains a $1.44$–$1.80\times$ lead across all nine cells ($1.63\times$ vs. $1.88\times$ on 8B chat; $1.44\times$ vs. $1.29\times$ on 27B math).

| Model   | Task      | Time | $n$ | All  | Subset |
| ------- | --------- | ---- | --- | ---- | ------ |
| 8B      | MT-Bench  | 1.95 | 49  | 1.88 | 1.63   |
|         | HumanEval | 4.26 | 55  | 1.85 | 1.80   |
|         | GSM8K     | 2.80 | 55  | 1.53 | 1.54   |
| 27B     | MT-Bench  | 2.65 | 60  | 1.36 | 1.46   |
|         | HumanEval | 3.10 | 64  | 1.40 | 1.46   |
|         | GSM8K     | 3.35 | 50  | 1.29 | 1.44   |
| 35B-A3B | MT-Bench  | 2.05 | 80  | 1.65 | 1.65   |
|         | HumanEval | 2.41 | 80  | 1.67 | 1.67   |
|         | GSM8K     | 2.59 | 80  | 1.72 | 1.72   |

Table 7: H100 timing audit. _Time_: total plain divided by total speculative decode time within GGUFlash. _All_ and _Subset_: mean speculative throughput ratio over `llama.cpp`+`DFlash(2)` on all 80 prompts and on the $n$ full-256-token server prompts.

### C.2 Multi-Seed Sampling Protocol and Offline Verification

For stochastic parity on H100 (`v0.1.1` CUDA 13 binary), we evaluate the first 10 prompts per task across all three models under nucleus sampling ($T{=}0.7$, $\text{top-}p{=}0.95$, 64-candidate prefilter) across four seeds ($\{3,5,7,11\}$, 360 pairs in total), verifying exact agreement across all 256 generated token IDs in every run. Running `python3 audit_h100.py` (alongside `seed_check.py` in `baseline-provenance/`) verifies all 2,160 greedy and 360 sampled H100 token sequences, checks their SHA-256 digests, and reproduces Tables 3 and 7 without a GPU.

## Appendix D Cross-GPU Detailed Benchmarks

Tables 8 and 9 report the full nine-cell throughput matrices on NVIDIA A100-80GB (`sm_80`, CUDA 12.4) and NVIDIA RTX PRO 6000 Blackwell (`sm_120`, CUDA 13.0) summarized in Table 5. Plain and speculative outputs match token for token across all 720 pairs on A100 and all 2,160 pairs on RTX PRO 6000.

| Model   | Data      | ll. plain | ll.+DFlash(2) | GGUFlash plain | GGUFlash spec. | plain/ll. | spec./ll.+DF | tok./cyc. |
| ------- | --------- | --------- | ------------- | -------------- | -------------- | --------- | ------------ | --------- |
| 8B      | MT-Bench  | 139.8     | 232.3         | 192.5          | 473.5          | 1.38      | 2.04         | 4.2       |
| 8B      | HumanEval | 139.9     | 439.0         | 191.3          | 872.4          | 1.37      | 1.99         | 7.8       |
| 8B      | GSM8K     | 139.4     | 353.2         | 192.3          | 577.1          | 1.38      | 1.63         | 5.1       |
| 27B     | MT-Bench  | 55.0      | 142.6         | 67.5           | 187.3          | 1.23      | 1.31         | 3.7       |
| 27B     | HumanEval | 55.3      | 154.2         | 67.1           | 205.9          | 1.21      | 1.34         | 4.1       |
| 27B     | GSM8K     | 55.6      | 180.9         | 67.5           | 227.4          | 1.21      | 1.26         | 4.5       |
| 35B-A3B | MT-Bench  | 151.7     | 247.7         | 207.2          | 448.4          | 1.37      | 1.81         | 4.6       |
| 35B-A3B | HumanEval | 152.2     | 281.0         | 206.7          | 513.8          | 1.36      | 1.83         | 5.3       |
| 35B-A3B | GSM8K     | 150.3     | 294.1         | 207.0          | 546.9          | 1.38      | 1.86         | 5.6       |

Table 8: Decoding throughput (tokens/s) on NVIDIA A100-80GB (`sm_80`, CUDA 12.4; 80 prompts per row, one run each on a dedicated GPU) against plain and native `DFlash(2)` `llama.cpp`. All 720 plain/speculative pairs match identically.

| Model   | Data      | ll. plain       | ll.+DFlash(2) | GGUFlash plain  | GGUFlash spec. | plain/ll. | spec./ll. | spec./ll.+DF | tok./cyc. |
| ------- | --------- | --------------- | ------------- | --------------- | -------------- | --------- | --------- | ------------ | --------- |
| 8B      | MT-Bench  | 229.0 $\pm$ 5.9 | 414.9         | 254.8 $\pm$ 2.0 | 652 $\pm$ 351  | 1.11      | 2.8       | 1.57         | 4.2       |
| 8B      | HumanEval | 229.8 $\pm$ 3.9 | 805.5         | 253.1 $\pm$ 1.7 | 1250 $\pm$ 259 | 1.10      | 5.4       | 1.55         | 7.8       |
| 8B      | GSM8K     | 230.2 $\pm$ 3.2 | 635.5         | 254.5 $\pm$ 0.9 | 794 $\pm$ 128  | 1.11      | 3.4       | 1.25         | 5.1       |
| 27B     | MT-Bench  | 77.6 $\pm$ 0.7  | 209.6         | 80.2 $\pm$ 0.1  | 220 $\pm$ 57   | 1.03      | 2.8       | 1.05         | 3.7       |
| 27B     | HumanEval | 77.7 $\pm$ 0.2  | 231.9         | 80.2 $\pm$ 0.0  | 249 $\pm$ 39   | 1.03      | 3.2       | 1.07         | 4.2       |
| 27B     | GSM8K     | 77.7 $\pm$ 0.1  | 273.3         | 80.2 $\pm$ 0.0  | 273 $\pm$ 45   | 1.03      | 3.5       | 1.00         | 4.6       |
| 35B-A3B | MT-Bench  | 263.4 $\pm$ 7.4 | 494.2         | 271.1 $\pm$ 2.6 | 655 $\pm$ 158  | 1.03      | 2.5       | 1.33         | 4.6       |
| 35B-A3B | HumanEval | 266.3 $\pm$ 2.9 | 563.2         | 272.5 $\pm$ 0.8 | 751 $\pm$ 95   | 1.02      | 2.8       | 1.33         | 5.2       |
| 35B-A3B | GSM8K     | 266.1 $\pm$ 2.9 | 596.2         | 272.4 $\pm$ 0.9 | 799 $\pm$ 94   | 1.02      | 3.0       | 1.34         | 5.6       |

Table 9: Decoding throughput (tokens/s) on NVIDIA RTX PRO 6000 Blackwell (`sm_120`, CUDA 13.0; 240 runs per row for plain/GGUFlash, 80 prompts $\times$ 1 run for `llama.cpp`+`DFlash(2)`). All 2,160 plain/speculative pairs match identically.

## Appendix E Ablation, Prefill, and Batched Decoding

Tables 10–12 provide the detailed H100 operating points analyzed in Section 6. Table 10 isolates suffix lookup, neural `DFlash(2)` drafting, and their cascade on the first 20 prompts of `MT-Bench` and `HumanEval`. Table 11 reports single-sequence input prefill throughput from 945 to 10,999 tokens; for prompts of at least 128 tokens, both modes execute chunked FP16/INT8 projections and a 64-row WY solver on GDN layers. Table 12 compares aggregate plain-batch decoding throughput ($B\in\{1,4,8,16\}$) against `llama-batched-bench`, preserving exact single-sequence parity under fixed KV layouts (contiguous FP16, 32-token `--kv-paged`, or INT8 `--kv q8`); concurrent speculative serving and vision inputs are enabled via `--lanes` and `--mmproj`.

| Model | Data      | plain | lookup | draft  | both   |
| ----- | --------- | ----- | ------ | ------ | ------ |
| 8B    | MT-Bench  | 330.6 | 395.1  | 507.5  | 519.5  |
| 8B    | HumanEval | 325.5 | 557.1  | 1301.5 | 1396.7 |
| 27B   | MT-Bench  | 110.8 | 117.5  | 273.2  | 276.6  |
| 27B   | HumanEval | 110.3 | 118.2  | 335.5  | 345.1  |

Table 10: Proposal-stage ablation on H100 (tokens/s; first 20 prompts, one run each): suffix lookup only, neural block draft only, and both combined.

|         |           | prompt tokens |       |       |        |
| ------- | --------- | ------------- | ----- | ----- | ------ |
| Model   | engine    | 945           | 2,699 | 5,999 | 10,999 |
| 8B      | GGUFlash  | 26.3          | 23.9  | 21.1  | 17.7   |
|         | llama.cpp | 9.9           | 9.9   | 9.6   | 9.0    |
| 27B     | GGUFlash  | 6.66          | 6.60  | 6.56  | 6.20   |
|         | llama.cpp | 2.04          | 2.46  | 2.65  | 2.68   |
| 35B-A3B | GGUFlash  | 18.2          | 26.2  | 25.9  | 25.5   |
|         | llama.cpp | 5.06          | 6.90  | 7.71  | 7.89   |

Table 11: H100 single-prompt prefill throughput (thousand input tokens/s, best of three runs on identical token sequences).

|     | 27B      |       | 35B-A3B  |       |           |
| --- | -------- | ----- | -------- | ----- | --------- |
| $B$ | GGUFlash | llama | GGUFlash | llama | Ratio     |
| 1   | 109.5    | 90.5  | 329      | 260   | 1.21/1.27 |
| 4   | 414.6    | 314   | 900      | 820   | 1.32/1.10 |
| 8   | 804      | 616   | 1319     | 1133  | 1.31/1.16 |
| 16  | 1097     | 936   | 1671     | 1594  | 1.17/1.05 |

Table 12: Aggregate plain-batch decoding throughput (tokens/s) on H100 versus `llama-batched-bench`; _Ratio_ reports GGUFlash/`llama.cpp` for 27B and 35B-A3B, respectively, with each sequence matching its single-stream output.
