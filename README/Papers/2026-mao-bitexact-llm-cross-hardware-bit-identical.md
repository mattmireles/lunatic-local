# BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts

> **Paper metadata**
>
> - **Authors:** Yu Mao
> - **Published:** 2026-12-08
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.14014v1`
> - **Source URL:** https://arxiv.org/abs/2612.14014v1
> - **Edition:** arxiv:2612.14014v1
> - **Ingest source:** `README/Papers/pdfs/2026-mao-bitexact-llm-cross-hardware-bit-identical.pdf`
> - **PDF SHA-256:** `7257e7562a3c79b958a4a219831d39b093ceb1ff504515052b7582c71341c50c`
> - **HTML SHA-256:** `9c70befa01d01115a3f2f503676a74242b040b9474e577745a7cc1995fd44fb4`
> - **Evidence Digest:** `c70cc199ba80d04dc2733194495a58b5a852dea854570618c6ea0f5d7b37e8dd`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Standard large language model (LLM) inference drifts when batch size, KV-cache layout, kernel selection, or GPU hardware changes because IEEE-754 floating-point addition is non-associative. Even batch-invariant floating-point kernels pin reduction schedules within a single GPU family and software stack rather than guaranteeing identical outputs across different GPUs and CPUs. We present **BitExact LLM**, an execution engine and verification framework that turns cross-hardware reproducibility into an explicit, auditable contract. BitExact decomposes unmodified BFloat16 (BF16) weights bit-for-bit into three signed 8-bit integer limbs plus a sparse residual, executes linear projections and transformer nonlinearities using overflow-checked fixed-point and integer arithmetic, and samples tokens with a deterministic integer Gumbel-max rule. Every generation emits a compact ($\sim$2.5–3.7 KB) float-free `bitexact.receipt.v1` attestation (with optional Ed25519 signature over an RFC 6962 SHA-256 Merkle root of per-token `int64` logit digests), paired with `bitexact.trace.v1` layer commitments ($O(\log L)$ interactive bisection bounds and $O(1)$ single-layer dispute replay when supplied a committed `int64` witness tensor) and an append-only SHA-256 hash-chained SQLite WORM ledger. Across seven unmodified public checkpoints (`Llama-3.2-1B`, `Llama-3.1-8B`, `Qwen2.5-1.5B/7B-Instruct`, and `Qwen3-1.7B/4B-Instruct-2507/8B`), BitExact reconstructs BF16 weights bit-for-bit, achieves 0-bit logit and token divergence across H100 Triton, H100 cuBLAS, and x86_64 CPU in single-pass prefill verification, and stays $137\times$ to $5{,}015\times$ closer in mean logit error to the FP32 reference than standard BF16 inference (100.0% top-1 agreement across all checked positions). We also report measured throughput trade-offs honestly, including standalone eager decode rates (2.57–7.14 tok/s on H100), historical vLLM plugin measurements, and formal arithmetic lower bounds explaining why exact 22-bit integer execution cannot reach batch-invariant BF16 parity via limb reduction alone.

## 1 Introduction

Pinning a random seed and setting sampling temperature to zero does not make LLM serving reproducible. Production serving engines dynamically batch requests, pad sequences, reuse paged KV-cache blocks, and dispatch different reduction kernels depending on batch size and hardware architecture [4, 2]. Because IEEE-754 floating-point addition is non-associative, changing the summation order introduces small numerical perturbations that amplify across transformer layers and eventually flip discrete token selections.

Recent batch-invariant floating-point implementations fix reduction schedules inside Triton kernels to eliminate batch-dependent drift on a single GPU architecture and compiler stack [2]. However, batch invariance on one GPU type does not establish agreement across different accelerators (such as H100, H800, and L20), between GPU and CPU verifiers, or between different linear-algebra backends (Triton versus cuBLAS). Meanwhile, downstream applications—including regulated compliance auditing, multi-vendor compute verification, reinforcement-learning rollout comparison, and neural lossless compression [7]—increasingly require an independent auditor to verify that a remote endpoint executed a declared model on an exact prompt without re-running expensive autoregressive decoding.

We build **BitExact LLM** to make cross-hardware bitwise reproducibility an inspectable system contract rather than a best-effort heuristic (Figure 1). BitExact separates three responsibilities:

1. 1.

**Bit-exact weight decomposition and integer arithmetic.** Unmodified BF16 linear weights are decomposed losslessly into integer limbs and sparse residuals, and all forward stages (RMSNorm [13], RoPE [10], attention, SwiGLU/SiLU [9], and sampling) follow deterministic integer rules whose intermediate bounds are explicitly specified and runtime-checked. 2. 2.

**Compact cryptographic execution receipts and dispute arbitration.** Inference emits a float-free `bitexact.receipt.v1` JSON receipt ($\sim$2.5–3.7 KB) combining optional Ed25519 signatures [3] with an RFC 6962 SHA-256 Merkle root [5] over per-token `int64` logit digests. Any auditor with the constants file can verify the full generation in a single teacher-forced prefill pass on another GPU or CPU, or adjudicate a disagreement via `bitexact.trace.v1` stage commitments ($O(\log L)$ interactive bisection depth, with $O(1)$ single-layer replay when given the committed `int64` input witness). 3. 3.

**Honest scope and arithmetic ceilings.** We separate verified current-`main` exact-mode BF16 results from our historical offline vLLM plugin paths (`int8` and pre-guard plugin `exact`), document unflagged bounds and guard revisions explicitly, and prove an Amdahl-style arithmetic ceiling under proportional GEMM scaling.

Figure 1: Overview of BitExact LLM. Deterministic inference emits a compact float-free receipt hashed into an RFC 6962 Merkle root with optional Ed25519 attestation and WORM logging, enabling single-pass cross-hardware verification across H100 Triton, H100 cuBLAS, and x86_64 CPU as well as per-layer dispute localization.

## 2 Exact Integer Execution Contract

### 2.1 Bit-Exact BF16 Weight Decomposition

Standard integer quantization discards low-order mantissa information. In BitExact `exact` mode, every BF16 weight row $w\in\text{bf16}^{K}$ is converted once offline into a Safetensors artifact (`bitexact.constants.v1`, zero pickle; legacy `.pt` pickle loading remains an opt-out fallback via `allow_legacy_pickle=False` for untrusted inputs) via:

$$
w_{k}=W_{k}\cdot 2^{g}+R_{k}\cdot 2^{g-d}, \tag{1}
$$

where $W_{k}\in\mathbb{Z}$ satisfies $|W_{k}|\leq L_{3}=8{,}355{,}711$ (three signed radix-256 digits $b_{k,0},b_{k,1}\in[-128,127]$ and $|b_{k,2}|\leq 127$), $g$ and $d$ are per-row integer exponents with $0\leq d\leq 30$, and $|R_{k}|<2^{30}$ captures rare outlier residuals exactly in `float64` rational arithmetic. Across all seven evaluated checkpoints (Section 4), BF16 weight reconstruction satisfies `all_same_bits=True` and `all_same_val=True`. The sole non-BF16 input table is the token embedding matrix, whose entries are rounded half-up to $2^{-24}$ (error at most $2^{-25}$). RoPE, $2^{-f}$, and $\ln$ lookup tables are generated once in `float64` and hashed inside `constants_sha256`, so cross-device identity depends on sharing a verified constants file rather than invoking platform transcendental math libraries at runtime.

### 2.2 Order-Independent Reductions Across Backends

Activations entering each linear layer are quantized per row with a power-of-two scale to integers $q\in\mathbb{Z}^{K}$ with $|q_{k}|\leq 2^{22}$ (three signed radix-256 limbs $a_{k,0},a_{k,1}\in[-128,127]$ and $|a_{k,2}|\leq 64$). Writing $q_{k}=\sum_{i=0}^{2}a_{k,i}256^{i}$ and $W_{k}=\sum_{j=0}^{2}b_{k,j}256^{j}$, the integer dot product is:

$$
T=\sum_{k=1}^{K}q_{k}W_{k}=\sum_{s=0}^{4}c_{s}2^{8s},\qquad c_{s}=\sum_{k=1}^{K}\sum_{i+j=s}a_{k,i}b_{k,j}. \tag{2}
$$

Because $|a_{k,2}|\leq 64$ and $|b_{k,2}|\leq 127$, the tightest grouped partial sum ($s=2$) satisfies $|c_{s}|\leq(128\cdot 127+128\cdot 128+64\cdot 128)K=40{,}832K$, fitting strictly inside signed `int32` for all $K\leq 52{,}593$ in the fused Triton kernel. In stacked-limb `torch._int_mm` and cuBLAS paths, each individual digit-pair GEMM $p_{i,j}=\sum_{k=1}^{K}a_{k,i}b_{k,j}$ satisfies $|p_{i,j}|\leq 16{,}384K$, fitting in signed `int32` up to $K\leq 131{,}071$ before $\sum_{i+j=s}p_{i,j}$ is accumulated in `int64`. On x86_64 and Apple Silicon CPUs, the engine accumulates one digit of $q$ against $W$ in IEEE-754 `float64`; because $128KL_{3}\leq 2^{53}$ holds for $K\leq 8.4\times 10^{6}$, every intermediate integer sum is exactly representable in `float64` regardless of BLAS summation order or FMA contraction.

Following the limb GEMM, the sparse residual contribution $B=\sum_{k}q_{k}R_{k}$ (sharing per-row exponent $2^{g-d}$) is combined with $T$ in two-word `int64` arithmetic and rounded once half-up to the stage fixed-point grid. Every transformer stage—embedding gather, `int64` RMSNorm [13] with exact integer square root and long division, per-row power-of-two quantization, RoPE [10], causal integer attention (masked keys zeroed prior to reduction, split keys combined with `int64` atomic maxima and additions), SwiGLU/SiLU [9] lookup/scaling, and residual addition—is _request-causal_: token $t$ of request $r$ depends only on positions $\leq t$ of request $r$ and the immutable constants.

### 2.3 Deterministic Sampling and Grammar Constraints

BitExact replaces floating-point sampling with integer `top_k`, integer `top_p` (rational threshold `top_p_num/top_p_den`), rational temperature $t_{n}/t_{d}$ (nearest rational with denominator $\leq 100$), and tie-free PCG64 [8] Gumbel-max [6] selection keyed by `(seed, token_index)`. For structured agent and tool-calling workloads, a zero-torch incremental constraint engine enforces top-level JSON object syntax, a non-backtracking root-property JSON Schema subset (full-document validation for range/required bounds), and OpenAI tool-call `{name, arguments}` envelopes—constraining `name` to declared functions and committing `constraint_sha256` inside the execution receipt while leaving per-tool `parameters` schemas to prompt instruction and post-validation.

## 3 Cryptographic Attestation, Ledger, and Bisection

### 3.1 Zero-Torch Receipt Checks (`bitexact.receipt.v1`)

To allow lightweight auditors and client backends to inspect and cryptographically check receipts without importing PyTorch or requiring GPU hardware, the top-level `bitexact` package avoids importing `torch` by default (while mathematical execution replay in `verify_receipt` imports `torch`). Each generation emits a canonical UTF-8 JSON receipt (sorted keys, compact separators, floating-point values strictly forbidden) containing:

- •

model and provenance identifiers (`model_id`, `arch`, `mode`, `weights_sha256`, `constants_sha256`, `constants_schema`);

- •

packed `uint32` prompt digest (`prompt_sha256`, supporting prompt redaction via `redact_prompt=True`), optional `constraint_sha256`, exact rational sampling parameters, generated token IDs, and an RFC 6962 [5] domain-separated SHA-256 Merkle root commitment over per-token `int64` logit row hashes (`logits_row_hashes` omitted by default);

- •

an optional Ed25519 signature [3] over the domain-separated payload `bitexact.receipt.v1\x00` plus canonical receipt bytes (enforced during verification when `require_signature=True` or `expected_pubkey_hex` is supplied; unsigned local receipts pass schema validation with `signature_verified=False`).

Zero-torch verification (`cryptography` only) validates receipt schema, Merkle root consistency, Ed25519 signatures, and ledger chains. Full execution verification replays all prompt and generated tokens in _one single teacher-forced prefill pass_ via `/v1/verify` or `bitexact verify`, returning `VERIFIED` or a typed failure verdict (`INVALID_SCHEMA`, `INVALID_SIGNATURE`, `PROMPT_MISSING`, `CONSTANTS_MISMATCH`, `LOGITS_MISMATCH`, `TOKEN_MISMATCH`, or `OVERFLOW_DETECTED`).

### 3.2 WORM Compliance Ledger and Layer Bisection

For regulated deployments, `bitexact serve --ledger` appends each receipt into a SQLite write-once-read-many (WORM) ledger chained by SHA-256 over canonical entry payloads (`prev_entry_hash` starting from $64$ zeros; `verify_chain` accepts `require_signatures=True` for signed-only chains), optionally linking multi-step agent turns via `session_id` and `parent_receipt_hash`, and exports standalone compliance bundles for regulatory profiles (`eu-ai-act-art12`, `sr-26-2`, `hipaa`, `general`). Because receipts store only the final output Merkle root, on a receipt disagreement prover and challenger generate per-stage `bitexact.trace.v1` `int64` residual state hashes across the $L+2$ stages; `bitexact bisect` performs a prefix check to pinpoint the earliest diverging stage (a causal binary-search protocol over hashes requires $\lceil\log_{2}(L+2)\rceil$ rounds). Given the committed `int64` witness tensor `x_in` at that stage boundary, `arbitrate_dispute` adjudicates fault via $O(1)$ single-layer replay against a minimal single-layer KV cache (falling back to full prefill reconstruction when `x_in` is omitted).

## 4 Experimental Evaluation

We distinguish two verified evidence sets in the repository: (1) current `main` multi-model cross-hardware verification across seven public BF16 checkpoints (`docs/MULTIMODEL_RESULTS.md`), and (2) historical H800, L20, Apple M4 Pro, and vLLM `int8` plugin measurements recorded prior to recent linear-epilogue guard additions (`docs/RESULTS.md`).

### 4.1 Seven-Model Cross-Hardware Verification and Fidelity

Table 1 summarizes end-to-end verification across seven unmodified Hugging Face checkpoints spanning Llama 3 [1], Qwen2.5 [12], and Qwen3 [11]. The producer runs on NVIDIA H100 80GB HBM3 with custom 3-limb split-K Triton kernels (`gemm="triton"`), issuing 2,486–3,675 B receipts under `temperature=0.7`, `top_k=40`, `top_p=0.9` (32 generated tokens on 1B–1.7B models yielding 3,666–3,675 B receipts vs. 16 tokens on 4B–8B models yielding 2,486–2,504 B receipts). Both cross-backend H100 cuBLAS (`torch._int_mm`, 3/3 prompts at 32–64 tokens) and cross-architecture x86_64 CPU (`cpu_lazy=True`, `float64` limb GEMM) verifiers return `VERIFIED` in a single prefill pass on every tested prompt, while tampering with either the signature or any generated token yields `INVALID_SIGNATURE` and `TOKEN_MISMATCH`.

Table 1: End-to-end cross-hardware verification across seven unmodified BF16 checkpoints (`exact` mode). Every run achieves bit-exact BF16 reconstruction (`all_same_bits=True`), 100% `VERIFIED` across both cross-backend H100 cuBLAS (3/3 prompts, 32–64 tok) and x86_64 CPU, and passes tamper checks.

| Model              | Arch    | Layers/$D$/$FF$ | H100 cuBLAS (ms) | x86 CPU (ms / tok) | Receipt | Chat+Verify^† |
| ------------------ | ------- | --------------- | ---------------- | ------------------ | ------- | ------------- |
| Llama-3.2-1B       | `llama` | 16/2048/8192    | 284.0–320.8      | 6,829 / 32         | 3,671 B | 173.2 ms      |
| Llama-3.1-8B       | `llama` | 32/4096/14336   | 374.5–566.5      | 24,934 / 16        | 2,486 B | 309.8 ms      |
| Qwen2.5-1.5B-Inst  | `qwen2` | 28/1536/8960    | 407.1–4,103.3^∗  | 6,844 / 32         | 3,675 B | 2,447.4 ms    |
| Qwen2.5-7B-Inst    | `qwen2` | 28/3584/18944   | 334.8–415.6      | 30,574 / 16        | 2,501 B | 276.2 ms      |
| Qwen3-1.7B         | `qwen3` | 28/2048/6144    | 474.5–529.8      | 7,690 / 32         | 3,666 B | 377.1 ms      |
| Qwen3-4B-Inst-2507 | `qwen3` | 36/2560/9728    | 501.7–644.3      | 17,708 / 16        | 2,504 B | 600.2 ms      |
| Qwen3-8B           | `qwen3` | 36/4096/12288   | 499.4–695.2      | 24,480 / 16        | 2,490 B | 412.3 ms      |

^∗Prompt 1 (64 tok) included one-time `torch._int_mm` shape autotuning (4,103.26 ms); Prompts 0 and 2 verified in 411.57 ms and 407.11 ms. ^†Combined `/v1/chat/completions` + `/v1/verify` HTTP check (`VERIFIED` across all 7 models).

Testing production checkpoints uncovered two architectural integer-headroom regimes handled without relaxing overflow checks: (i) `Qwen2.5` carries `k_proj.bias` magnitudes up to $414.0$ ($316.0$ in 1.5B, $414.0$ in 7B), handled via `int64` `bqkv` storage, `qk_shift=4` pre-RoPE right shifts, and KV fractional bit widths $(f_{k}=13,f_{v}=16)$; and (ii) `Qwen3` pairs per-head `k_norm.weight` up to $68.0$ (post-norm $k$ up to $347.9$, $v$ up to $206.2$) with MLP intermediate magnitudes $|z_{\text{gate}}|\approx 162,|z_{\text{up}}|\approx 200$, handled via $(f_{k}=12,f_{v}=13,\texttt{qk\_shift}=4,\texttt{silu\_shift}=4)$ while keeping `llama` $(f_{k}=17,f_{v}=19)$ unaltered.

Table 2 and Figure 2 compare output logits against an eager FP32 reference (TF32 disabled). Because BitExact preserves BF16 weights exactly and accumulates in integer arithmetic rather than BF16, its mean $|\Delta\text{logit}|$ deviation stays $137\times$ to $5{,}015\times$ smaller than native BF16 inference, achieving 100.0% top-1 agreement across every tested position (compared to 91.9%–100.0% for standard BF16; max $|\Delta\text{logit}|$ stays $74.6\times$ to $3{,}978\times$ smaller).

Figure 2: Numerical fidelity vs. FP32 and fixed-layout Amdahl ceiling. (a) Mean logit error ($n=36\text{--}53$ positions per model across 7 public BF16 checkpoints, TF32 off) alongside top-1 agreement rates. (b) Throughput ceiling ratio $\Theta(P)/\Theta_{\text{BI}}$ under Assumption M1 across H800 plugin `exact` benchmarks ($r_{0}=0.410$ on Llama-3.2-1B, $r_{0}=0.353$ on Llama-3.1-8B); shaded bands span prefill and decode GEMM fractions $f$, and the general fixed-layout counting bound ($P\geq 3$) blocks $1.0\times$ parity.

Table 2: Numerical fidelity against Hugging Face FP32 (`attn_implementation="eager"`, TF32 off). BitExact achieves 100.0% argmax agreement on all 7 checkpoints.

| Model              | Pos | BitExact vs. FP32    |                      |        | Standard BF16 vs. FP32 |                  |        |
| ------------------ | --- | -------------------- | -------------------- | ------ | ---------------------- | ---------------- | ------ |
|                    |     | Mean $\|\Delta\|$    | Max $\|\Delta\|$     | Top-1  | Mean $\|\Delta\|$      | Max $\|\Delta\|$ | Top-1  |
| Llama-3.2-1B       | 52  | $4.26\times 10^{-5}$ | $3.94\times 10^{-4}$ | 100.0% | $2.55\times 10^{-2}$   | 0.208            | 92.3%  |
| Llama-3.1-8B       | 36  | $3.70\times 10^{-5}$ | $4.26\times 10^{-4}$ | 100.0% | $2.06\times 10^{-2}$   | 0.260            | 100.0% |
| Qwen2.5-1.5B-Inst  | 53  | $7.70\times 10^{-5}$ | $3.77\times 10^{-3}$ | 100.0% | $2.13\times 10^{-1}$   | 3.897            | 96.2%  |
| Qwen2.5-7B-Inst    | 37  | $8.52\times 10^{-5}$ | $1.44\times 10^{-3}$ | 100.0% | $4.27\times 10^{-1}$   | 5.728            | 91.9%  |
| Qwen3-1.7B         | 53  | $3.07\times 10^{-4}$ | $3.26\times 10^{-3}$ | 100.0% | $6.30\times 10^{-2}$   | 3.028            | 96.2%  |
| Qwen3-4B-Inst-2507 | 37  | $2.70\times 10^{-4}$ | $4.07\times 10^{-3}$ | 100.0% | $4.31\times 10^{-2}$   | 0.763            | 100.0% |
| Qwen3-8B           | 37  | $3.52\times 10^{-4}$ | $9.67\times 10^{-3}$ | 100.0% | $4.82\times 10^{-2}$   | 0.721            | 100.0% |

### 4.2 Historical Multi-Device Checks, Throughput, and Arithmetic Ceiling

In historical pre-guard measurements on `Llama-3.2-1B` (3,696 generated positions across 16 samples at $T=0.7$) and `Llama-3.1-8B` (595 positions across 8 texts), BitExact `exact` mode recorded zero differing logit hashes and zero differing sampled tokens across H800 (Triton, cuBLAS, `torch.compile`, batch 1/8, incremental KV cache), H100 (Triton, `torch.compile`), NVIDIA L20 (`sm_89`, 512 and 595 positions; padded batch-4 untested), x86_64 Xeon 8457C CPU (full 3,696 on 1B; full 595 eager and 113 incremental KV-cache positions on 8B), and Apple M4 Pro CPU (constants built on x86, 512/198 incremental positions on 8B).

Standalone eager `bitexact serve` trades peak concurrency for zero-bit determinism, measuring 6.30–7.14 tok/s on `Llama-3.2-1B`, 3.46–4.06 tok/s on `Llama-3.1-8B`, 3.87–4.43 tok/s on `Qwen2.5-7B-Instruct`, and 2.57–2.85 tok/s on `Qwen3-8B` on H100. For high-throughput offline serving across `sm_90` GPUs (H100/H800), an optional vLLM 0.32.0 plugin (`bitexact.vllm_plugin`) historically ran two modes at batch 128 (128 prompt + 128 output tokens, $T=0$, warm prefix cache, pinned pre-guard evaluation commit `4d0b080`): a quantized `int8` path reaching 548 / 14,640 / 33,463 tok/s at batches 1 / 32 / 128 on H800 for `Llama-3.2-1B` (97% of batch-invariant vLLM at batch 128, with 0/576 and 0/48 mismatches across 14 chunked-prefill, prefix-cache, and preemption invariance runs), and a pre-guard plugin `exact` path reaching 14,183.2 tok/s (ratio $r_{0}=0.410$ vs. batch-invariant vLLM’s 34,560.1 tok/s) on 1B and 3,773.2 tok/s ($r_{0}=0.353$ vs. 10,677.4 tok/s) on 8B. By design, the offline plugin omits `top_k`/`top_p`/penalties, HTTP `vllm serve`, and receipt/ledger emission.

For `exact` mode, however, formal Amdahl analysis under Assumption M1 (GEMM plus epilogue scales as $P/9$ at fixed per-product kernel efficiency while non-GEMM time stays fixed) establishes a fundamental ceiling: with 22-bit activations ($a=3$ limbs) and 3-limb BF16 weights ($P=9$ `int8$\times$int8` products per element), GEMM stages consume $f\in[0.729,0.810]$ (1B) and $[0.813,0.835]$ (8B) of kernel time against historical plugin `exact` ratios $r_{0}=0.410$ (1B) and $0.353$ (8B) at batch 128. Reaching parity via limb reduction alone would require $P\leq P^{*}(f)=\frac{9(r_{0}-(1-f))}{f}\in[1.72,2.45]$ (1B) and $[1.85,2.03]$ (8B), whereas a counting bound (Lemma A13) proves $P\geq 3$ for any fixed data-independent per-element encoding $u_{i}(q_{k})v_{i}(W_{k})$ representing $|q|\leq 2^{22}$ with `int8` operands (excluding data-adaptive per-block limb selection).

## 5 Limitations and Scope

We highlight five explicit boundaries of our current guarantees:

- •

**Model shapes, GPU architectures, and storage footprint:** Exact mode currently verifies single-GPU 1B–8B Llama/Qwen2.5/Qwen3 checkpoints up to 4,096 positions (2,048 in standalone `int8`) on NVIDIA `sm_89`/`sm_90` GPUs and CPU; `sm_70` (V100, where Triton 3.0 fails TTGIR compilation), Apple MPS, multi-GPU tensor parallelism, and MoE/70B models are not supported. Constants require roughly 3 bytes per BF16 weight plus sparse residuals and lookup tables ($\sim$4.8 GB for 1B).

- •

**Checked vs. unchecked overflow bounds:** Runtime flags catch output overflows ($|y|<2^{62}$) and shift losses on `o_proj`, `down_proj`, and the LM head, while five bounds rely on validated model geometries rather than explicit runtime assertions: $K\leq 52{,}593$ per linear, sparse residual count ($r<2{,}048$), RMSNorm normalization scaling ($\gamma|x_{i}|/\mathrm{rms}<2^{23}$ and shift $p\leq 84$), `qkv_proj`/`gate_up_proj` epilogues, and rational temperature logit scaling ($|\text{logits}|<2^{63}/(2t_{d})$).

- •

**Default verification signature and constants policy:** Zero-torch checks and `verify_receipt` treat Ed25519 signatures and ledger signatures as opt-in unless `require_signature=True` or `expected_pubkey_hex` is passed, and legacy `.pt` pickle constants remain enabled unless `allow_legacy_pickle=False` is set; cross-device identity holds for a shared `constants_sha256`, while regenerating constants on untested hosts (e.g., ARM) requires digest verification.

- •

**Grammar constraints vs. parameter schemas:** `ToolCallConstraint` restricts JSON object structure and function names at decode time, but omits per-tool JSON Schema `parameters` from the token mask and `constraint_sha256`.

- •

**Throughput trade-off:** Standalone eager `bitexact serve` targets verifiable endpoints, compliance ledgers, and dispute arbitration rather than high-concurrency chat serving; the faster offline `vllm_plugin` omits `top_k`/`top_p` and cryptographic receipts.

## 6 Conclusion

BitExact LLM demonstrates that cross-hardware bitwise reproducibility in LLM inference can be enforced as a concrete engineering contract rather than an accidental property of a single GPU kernel. By combining lossless BF16 limb decomposition, order-free integer reductions, $\sim$2.5–3.7 KB RFC 6962 + optional Ed25519 receipts, single-pass prefill verification, and `bitexact.trace.v1` layer dispute arbitration, BitExact enables independent auditors to verify remote BF16 inference across heterogeneous accelerators and CPUs.

## References

[1] Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Amy Yang, Angela Fan, et al. The Llama 3 herd of models. _arXiv preprint arXiv:2407.21783_, 2024.
[2] Horace He and Thinking Machines Lab. Defeating nondeterminism in LLM inference. `https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/`, September 2025.
[3] Simon Josefsson and Ilari Liusvaara. Edwards-curve digital signature algorithm (EdDSA). RFC 8032, IETF, 2017.
[4] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)_, pages 611–626. ACM, 2023.
[5] Ben Laurie, Adam Langley, and Emilia Kasper. Certificate transparency. RFC 6962, IETF, 2013.
[6] Chris J. Maddison, Daniel Tarlow, and Tom Minka. A* sampling. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2014.
[7] Yu Mao, Yufei Cui, Tei-Wei Kuo, and Chun Jason Xue. TRACE: A fast transformer-based general-purpose lossless compressor. In _Proceedings of the ACM Web Conference 2022 (WWW)_, pages 1829–1838. ACM, 2022.
[8] Melissa E. O’Neill. PCG: A family of simple fast space-efficient statistically good algorithms for random number generation. Technical Report HMC-CS-2014-0905, Harvey Mudd College, 2014.
[9] Noam Shazeer. GLU variants improve transformer. _arXiv preprint arXiv:2002.05202_, 2020.
[10] Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. RoFormer: Enhanced transformer with rotary position embedding. _arXiv preprint arXiv:2104.09864_, 2021.
[11] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_, 2025.
[12] An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, et al. Qwen2.5 technical report. _arXiv preprint arXiv:2412.15115_, 2024.
[13] Biao Zhang and Rico Sennrich. Root mean square layer normalization. _arXiv preprint arXiv:1910.07467_, 2019.
