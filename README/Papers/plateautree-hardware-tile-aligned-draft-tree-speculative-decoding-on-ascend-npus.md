# PlateauTree: Hardware-Tile-Aligned Draft-Tree Speculative Decoding on Ascend NPUs

> **Paper metadata**
>
> - **Authors:** Ahmet Emin Yetkin, Huang Zijun, Li Jinxi
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-24
> - **Identifier:** arXiv:2612.40521v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.40521v1)
> - **Ingest source:** `README/Papers/pdfs/plateautree-hardware-tile-aligned-draft-tree-speculative-decoding-on-ascend-npus.pdf` ([PDF](https://arxiv.org/pdf/2612.40521))
> - **Source SHA-256:** `f7529f5b65626be9e79188f4abc2a65e548dd0fef1c6dc574b72afcdf9034e72`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — C · How does verification cost change with the row count and commit path?
- [Trees from Marginals: Autoregressive drafting with factorized priors](./trees-from-marginals-autoregressive-drafting-with-factorized-priors.md) — Separate candidate state from committed recurrent updates.
- [PALRAC: Parallel Linear Recurrence Accelerator for Tree-based Speculative Decoding](./palrac-parallel-linear-recurrence-accelerator-for-tree-based-speculative-decoding.md) — Separate candidate state from committed recurrent updates.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — cited in references (arXiv:2503.01840)
- **Papers:** [Cost-Aware Diffusion Draft Trees for Speculative Decoding](./cost-aware-diffusion-draft-trees-for-speculative-decoding.md) — cited in references (arXiv:2606.01813)
- **Papers:** [MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding](./magicdec-breaking-the-latency-throughput-tradeoff-for-long-context-generation.md) — cited in references (arXiv:2408.11049)
- **Papers:** [Correctness Forensics for Batch Speculative Decoding: Diagnosing the Ragged Tensor Problem](./correctness-forensics-for-batch-speculative-decoding-diagnosing-the-ragged-tensor.md) — cited in references (arXiv:2510.22876)
- **Papers:** [D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](./d-cut-adaptive-verification-depth-pruning-for-batched-speculative-decoding.md) — cited in references (arXiv:2607.14647)
- **Papers:** [FACT: Fixed-Budget Allocation and Cross-Step Training for Speculative Decoding](./2026-fares-fact-fixed-budget-allocation-cross-step.md) — cited in references (arXiv:2611.23463)
- **Papers:** [Tree Speculative Decoding with In-Call KV Repair on a Commercial Static-Graph NPU](./tree-speculative-decoding-with-in-call-kv-repair-on-a-commercial-static-graph-npu.md) — cited in references (arXiv:2611.35587)
- **Papers:** [EAGLE-Pangu: Accelerator-Safe Tree Speculative Decoding on Ascend NPUs](./2026-han-eagle-pangu-accelerator-safe-tree-speculative.md) — cited in references (arXiv:2603.08088)
- **Papers:** [Adapting Tree-Structured Speculative Decoding to DeepSeek-V4 for Efficient Inference](./adapting-tree-structured-speculative-decoding-to-deepseek-v4-for-efficient-inference.md) — cited in references (arXiv:2609.24698)
- **Papers:** [STree: Speculative Tree Decoding for Hybrid State-Space Models](./stree-speculative-tree-decoding-for-hybrid-state-space-models.md) — cited in references (arXiv:2505.14969)
- **Papers:** [TreeWY: Speculative Verification for Gated DeltaNet Hybrids](./treewy-speculative-verification-for-gated-deltanet-hybrids.md) — cited in references (arXiv:2608.20961)
- **Papers:** [SpecLA: Efficient Speculative Decoding for Linear-Attention Models](./specla-efficient-speculative-decoding-for-linear-attention-models.md) — cited in references (arXiv:2607.16673)
- **Papers:** [Twig: Parallel and Memory-Efficient Tree Speculative Decoding for Hybrid-Attention LLMs](./twig-parallel-and-memory-efficient-tree-speculative-decoding-for-hybrid-attention.md) — cited in references (arXiv:2608.01651)

---

# PlateauTree: Hardware-Tile-Aligned Draft-Tree Speculative Decoding on Ascend NPUs

**Ahmet Emin Yetkin**  
SADC Department, Huawei Turkiye R&D  
ahmet.emin.yetkin@huawei.com

**Huang Zijun**  
Ascend Compute Department, Huawei R&D

**Li Jinxi**  
Ascend Compute Department, Huawei R&D

December 25, 2026

## Abstract

Draft-tree speculative decoding boosts token acceptance over linear chains, yet rarely speeds up modern hybrid-attention LLMs running inside static accelerator graphs. Uniform tree expansion crosses matrix-multiply tile cliffs and triggers MoE expert fanout, branched verification conflicts with static paged-KV and recurrent-state updates, and naive tree-state snapshots consume tens of gigabytes of HBM.

We present **PlateauTree**, a training-free, lossless draft-tree runtime in `vllm-ascend` requiring zero vLLM scheduler changes. PlateauTree aligns tree budgets to calibrated hardware tile plateaus via confidence-gated Comb trees, eliminates rejected KV writes through read-only Split-KV `FAV3` attention and single-launch KV commit, verifies general ragged Gated DeltaNet (GDN) trees entirely inside on-chip Unified Buffer, fuses dynamic Markov tree construction into a single Triton kernel, and supports both zero-overhead greedy (*T* = 0) and lossless stochastic (*T* > 0) sampling.

Evaluated on Ascend 950DT across dense, MoE, and sliding-window hybrid VLMs, PlateauTree cuts GDN replay HBM by up to 63.8× vs. state snapshots and runs 1.16×–1.31× faster than concurrent RECOVERSSM-TREE. Built on top of strong linear speculative baselines, it delivers up to +15.7% end-to-end throughput across *c* = 1–16 on GDN-free Muse Glimmer 1.5 30B (+14.9% at *c* = 16) and up to +6.0% on 75%-GDN Qwen3.8-27B, while mapping the exact hardware ceilings and providing a zero-overhead `TREE_MODE=auto` gate outside the tree-win regime.

*Keywords:* Speculative Decoding · Draft Trees · Hybrid Attention · Gated DeltaNet · Ascend NPU · vLLM · Triton Kernels

## 1 Introduction

Speculative decoding [1, 2] speeds up LLM inference without changing the output distribution by verifying multiple draft tokens in one forward pass. Linear draft chains waste compute whenever an early token misses and discards the rest of the chain. Tree-based speculative decoding [3, 4, 5] recovers those misses by verifying branching continuations in parallel, raising accepted tokens per step (*τ*).

Extending linear chains to draft trees inside static-graph production serving is far harder than in eager prototypes: frozen accelerator graphs lock tensor shapes and forbid host synchronization, hybrid-attention architectures couple paged KV caches with recurrent states, and theoretical acceptance gains frequently invert once real serving constraints are enforced. Evaluating draft-tree speculation across dense GDN, fine-grained MoE, and sliding-window hybrid VLMs on Huawei Ascend NPUs exposes three compounded barriers:

1. **Hardware Tile Cliffs and MoE Expert Fanout.** Tiled Cube matrix-multiplies (`MatMulV3`) follow discrete *M*-tile plateaus separated by steep step cliffs. Expanding trees uniformly across batched requests crosses those cliffs and hurts throughput, while fine-grained MoE routing loads ∼2.3× more unique experts per layer and collapses the plateau even at *B* = 1.
2. **Multi-State Consistency in Static Graphs.** Hybrid models couple paged attention KV caches with recurrent GDN states, causal `conv1d` histories, and (on Qwen4) Layer-2 PLE states. Ascend fused paged attention rejects custom tree masks, writing rejected KV branches forces compaction, and per-node full-state GDN snapshots exhaust HBM at moderate batch sizes (up to 72 GB at *B* = 64).
3. **Graph-Safe Drafting.** Generating multi-level trees inside static graphs—whether from a frozen built-in 1-layer MTP head or a 1-pass parallel `DFlash2` head—requires zero-rewind KV handling and device-side tree selection with no host synchronization.

We build **PlateauTree**, a training-free, lossless draft-tree engine inside `vllm-ascend` (Model Runner V2) with **zero vLLM scheduler changes**, making three aligned contributions:

1. **Hardware–Architecture Boundary Characterization & Breakeven Model (Sections 2–3).** We characterize Ascend 950DT’s discrete Cube *M*-tile plateaus, unaligned tail-tile penalties, fine-grained MoE expert fanout, and the AIV FP32 GDN compute floor (including an AscendC MIX-core Tree-WY falsification), unifying them into a closed-form breakeven model paired with confidence-gated Comb-16 trees (`CONF_GATE=0.85`).
2. **Static-Graph Hybrid Tree Runtime & Kernels (Section 4).** We engineer read-only Split-KV `FAV3`/`FIA` attention (supporting global and *W* = 2048 SWA layers) with single-launch accepted-only KV commit, an on-chip 256 KB-UB `BV=128` general-tree GDN verifier (plus a `BV=64` 2-register comb fallback), single-`NPUGraph` multi-state commit, zero-rewind drafting (zero-sync Pass-0 MTP and a single-launch 16 µs fused Triton `DFlash2` builder), and two-path lossless *T* = 0/*T* > 0 tree sampling.
3. **Production `FULL_DECODE_ONLY` Wins & Safe Auto-Gating (Section 5).** Built on top of strong linear speculative baselines, PlateauTree delivers up to +15.7% E2E throughput across *c* = 1–16 (+14.9% at *c* = 16) on GDN-free **Muse Glimmer 1.5 30B** and up to +6.0% on 75%-GDN **Qwen3.8-27B**, backed by a soak-verified `TREE_MODE=auto` gate with zero fallback overhead.

## 2 Background and Related Work

### 2.1 Hybrid-Attention LLMs and Speculative Drafters

Modern long-context LLMs bound quadratic KV-cache growth by interleaving sub-quadratic local or recurrent layers with periodic global full-attention layers, often combined with sparse Mixture-of-Experts (MoE) feed-forward blocks. From a speculative-decoding systems standpoint, three architectural axes govern tree verification cost:

- **Recurrent linear-attention layers (e.g., Gated DeltaNet / SSMs [6]):** Each layer maintains a causal short-convolution history and an FP32 matrix state rather than a growing KV cache. Unlike stateless paged KV lookups, verifying a branched draft tree requires branching and rolling back this recurrent state without exploding HBM.
- **Fine-grained sparse MoE routing:** Expanding verified tokens per step reads identical dense weights up to a hardware tile boundary, whereas sparse top-*k* routing activates more unique experts per layer, inflating HBM weight traffic.
- **Local sliding-window (SWA) + global attention:** Replacing recurrent layers with bounded-window attention eliminates the recurrent-state bottleneck entirely, leaving only static-graph paged-KV windowing and tree masking.

These backbones pair with two main training-free or first-party drafter families: lightweight **built-in multi-token prediction (MTP)** heads (requiring zero extra weights and seeing target multimodal hidden states, but rolling out sequentially over a short horizon) and **1-pass parallel block drafters** (e.g., `DFlash2`, predicting a full block in one forward pass). In `vllm-ascend` Model Runner V2 (v0.34), speculative verification packs *B* concurrent requests into a single ragged TND (`[Total_tokens, Num_heads, Head_dim]`) batch of $M = \sum_{b=0}^{B-1} T_b$ tokens, where stock linear speculation sets $T_b = K + 1$. Concrete model configurations evaluated in this paper are detailed in Section 5.1 (Figure 5).

### 2.2 Why External Drafters and Quantization Alone Are Not Enough

Draft trees are an orthogonal lever because neither external drafters nor quantization solves linear-chain saturation. On multimodal VQA, external drafter quality varies sharply: a heavy 1.86B `DSpark` drafter regressed against Qwen3.8-27B’s built-in MTP head in our Ascend 950DT tests, whereas lightweight 1-pass `DFlash2` (`block_size=8`) beat MTP-5 by up to +21% at *c* = 1 before losing its edge at *c* = 8 and long contexts. Built-in MTP requires zero extra weights and sees full multimodal hidden states, yet still caps at depth 5. Quantization (FP8 or INT8) speeds up linear projections without raising *τ*, leaving branching as the only training-free way to lift accepted tokens per step across both drafter families.

### 2.3 Hardware Tile Plateaus vs. Matrix-Multiply Cliffs

**Definition (Hardware Tile Plateau).** For a fixed batch size *B* and precision, a **hardware tile plateau** is a calibrated token budget $M^*(B) \ge M_{\text{stock}}$ where dense matrix-multiply latency stays within ≤2% of stock linear verification before jumping sharply at the next cliff ($M^* + 1$). Two distinct Ascend `MatMulV3` effects shape this curve and explain why plateau edges (56, 108, 192) do not all fall on multiples of 16: (a) 16 × 16 **Cube tail-tile penalties**, where non-16-aligned small budgets such as *M* = 11, 12 run slower than *M* = 16 in live serving (Table 8); and (b) **CANN** `MatMulV3` **wave cliffs and template switches**, where latency jumps sharply at multi-core wave boundaries (*M* = 20, 60, 196) and can dip locally (e.g., −7.74 ms from *M* = 176 → 192) when CANN switches from split-*K* to multi-wave Cube tiling.

Uniform draft trees fail at medium and high concurrency because they blindly cross these wave cliffs. Figure 1 and Table 1 sweep Qwen3.8-27B’s 64-layer BF16 dense linear projections (`MatMulV3`) across *M* ∈ [4, 352] on Ascend 950DT (isolating linear projections before sequential GDN recurrence and MoE routing). Three distinct regimes emerge:

1. **Low concurrency (*B* = 1):** Expanding from *M* = 6 to *M* = 16 stays inside the first 16-row Cube tile (+2.0% MatMul cost), whereas intermediate *M* = 11, 12 incur tail-tile penalties and *M* = 20 crosses the first wave cliff.
2. **Medium concurrency (*B* = 8, 16):** Calibrated plateaus ($M^*$ = 56 and 108) cost ≤1.6% extra MatMul time right before sharp wave cliffs (*M* = 60), whereas naive Uniform-11 (*M* = 88, 176) crosses multiple cliffs and inflates linear-layer latency by +35.8% to +52.2%.
3. **High concurrency (*B* = 32):** Stock *M* = 192 sits inside the split-*K* → multi-wave dip immediately before a +20% cliff at *M* = 196. Adding even a few tokens hurts throughput, while Uniform-11 (*M* = 352) more than doubles MatMul latency (+117.4%).

Because both wave cliffs and template-switch dips shift with precision and NPU generation, PlateauTree calibrates $M^*(B)$ in ∼10 s per hardware profile.

Table 1: Measured 64-layer BF16 `MatMulV3` dense linear latency on Ascend 950DT (TP=1, Qwen3.8-27B; excluding sequential GDN and MoE routing). Pinning total verified tokens *M* to hardware tile plateaus yields near-zero or zero MatMul overhead, whereas uniform Tree-11 (11 tok/req, depth-0 branching) incurs +35.8% to +117.4% linear-layer slowdowns.

| Conc. *B* | Stock *M* | Stock (ms) | Plateau $M^*$ | Plateau (ms) | ∆MatMul | Uniform-11 *M* | Uniform Penalty |
|---|---|---|---|---|---|---|---|
| 1 | 6 | 14.65 | **16** | **14.94** | +0.29 ms (+2.0%) | 11 | +0.09 ms (+0.6%) |
| 8 | 48 | 16.09 | **56** | **16.35** | +0.26 ms (+1.6%) | 88 | +8.40 ms (+52.2%) |
| 16 | 96 | 24.55 | **108** | **24.53** | **−0.02 ms (FREE)** | 176 | +8.78 ms (+35.8%) |
| 32 | 192 | 25.58 | **192** | **25.58** | **0.00 ms (+0 tok)** | 352 | +30.03 ms (+117.4%) |

Figure 1: Measured 64-layer dense BF16 `MatMulV3` linear projection latency on Ascend 950DT (TP=1, Qwen3.8-27B) vs. total verified batch tokens *M* ∈ [4, 352] (excluding sequential GDN and MoE expert fanout). Shaded bands mark calibrated plateaus ($M^* \in \{16, 56, 108, 192\}$), callouts highlight wave cliffs (*M* = 20, 60, 196) and the *M* = 176 → 192 (−7.74 ms) CANN split-*K* → multi-wave template dip, and the inset zooms into *M* ∈ [4, 68] marking *M* = 11, 12 where live full-model serving incurs Cube tail-tile penalties vs. *M* = 16 (Table 8).

### 2.4 Related Work

**Tree-Based Speculative Decoding, Budgeting, and External Drafters.** SpecInfer [3] pioneered tree-structured parallel verification with custom tree attention masks. Medusa [7], Sequoia [4], OPT-Tree [8], and the EAGLE family [9, 5, 10] refined static and context-aware dynamic tree construction, primarily optimizing single-request (*B* = 1) latency with trained draft heads or separate draft LMs on NVIDIA GPUs. Recent external block-diffusion and semi-autoregressive tree drafters—including CaDDTree [11], TreeSpark [12], Multi-Future Drafting (MFD) [13], and Arbora [14]—improve *B* = 1 tree coherence (with MFD noting that independent-marginal product trees waste 27%–33% of nodes on invalid “chimeras”), while **DMTP** [15] pairs native MTP with an external DFlash block drafter on Qwen3.6/3.8 models. PlateauTree validates native MTP’s first-token strength yet requires zero external draft weights: its parent-conditioned 5-pass Comb-16 proposer avoids independent-marginal chimeras by construction using only the frozen built-in 1-layer MTP head.

At production concurrency (*B* ≥ 8), sequential draft rollouts and target compute saturation compress or invert tree gains. MagicDec [16], BatchSpec [17], D-cut [18], SMART [19], FACT [20], and SpecSearch [21] analyze ragged batching, fixed-budget allocation, or GPU marginal benefit–cost controllers (and LOON [22] exploits spare output-head rows for *B* = 1 looped LMs on mobile NPUs). PlateauTree complements these works by uncovering *discrete Cube M-tile step cliffs* on Ascend NPUs and designing a *zero-extra-token batch-global reallocation* algorithm (motivated by offline *c* = 32 trace analysis where total verified tokens cannot grow, while live `FULL_DECODE_ONLY` serving gates *B* > 16 off until AIC Cube GDN acceleration lands).

**Static-Graph NPUs and Hybrid SSM / Linear-Attention Models.** Deploying tree verification on static-graph NPUs and stateful hybrid models exposes distinct KV-cache and recurrent-state challenges. On commercial static-graph NPUs, **Woo & Kim** [23] (Rebellions ATOM+, *B* = 1, pure Transformer) handle fixed 32-row graphs via *in-call KV repair* that still writes rejected branches and re-scores out-of-order accepted KV inside the next call (consuming next-step query slots and incompatible with recurrent GDN states). On Huawei Ascend NPUs, **EAGLE-Pangu** [24] investigates accelerator-safe tree tensorization and branch/commit KV management for pure-attention models, while concurrent upstream **MegaTree** [25] targets DFlash2 tree speculation in `vllm-ascend` (initially using `FIA` + full-state GDN snapshots and recently adding general-tree RecoverSSM with HBM branch-point snapshots, while still migrating off `FIA` due to 32K KV-gather regressions). In contrast, PlateauTree already writes zero rejected KV via Split-KV `FAV3` (`graph_diff = 0.00000`, verified up to 45K), commits accepted tokens in one 0.032–0.056 ms launch, and scales across *B* = 1 . . . 32 inside `FULL_DECODE_ONLY`.

For hybrid recurrent/SSM models (e.g., Gated DeltaNet [6] and DeepSeek-V4 [26]), **STree** [27] introduced packed-tree SSM verification, RecoverSSM [28] eliminates per-position SSM snapshots for linear chains via checkpointing and request-indexed recovery records, and **LinearSpec** [29] trains a 4-layer linear drafter reading target GDN/KV memory in-place for long-context hybrid VLMs (linear chain only). Closest for GDN tree verification are **TreeWY** [30] (tree-structured WY triangular solve on GPUs), **SpecLA** [31] (SRAM-resident GDN tree verification with compact factor recovery), and **Twig** [32] (an HPCA 2027 SGLang kernel–runtime co-design on NVIDIA GPUs using factorized transient token states and smooth GPU batch budgeting). PlateauTree keeps full [128, 128] FP32 states resident on-chip in UB (`BV=128` general tree verifier, plus a `BV=64` 2-register comb fast path), eliminating HBM branch-point snapshot pools on Ascend NPUs.

**Why NVIDIA GPU Tree Solutions Do Not Port Directly to Ascend NPUs.** Three architectural differences prevent directly porting GPU tree stacks (e.g., FlashInfer/SGLang, TreeWY, Twig) to Ascend NPUs: (1) **Custom-mask paged attention in static graphs:** GPU serving stacks apply arbitrary tree bitmasks directly over paged KV inside CUDA Graphs, whereas Ascend fused paged attention rejects custom tree masks under `sparse_mode=0`—necessitating our Split-KV `FAV3`/`FIA` decomposition with deferred 1-launch KV commit. (2) **Unified Tensor Cores vs. split AIC Cube / AIV Vector:** GPU kernels such as TreeWY execute chunked WY updates on unified Tensor Cores with TF32/FP32 accumulation, whereas Ascend separates BF16/FP16 16 × 16 fractal Cube cores (`AIC`) from FP32 Vector cores (`AIV`) with explicit cross-core handoff—directly explaining the AIV FP32 recurrence floor (1.86–2.09 ms/48L) and the high small-chunk (*T* ≤ 16) sync and BF16-drift cost of a MIX Cube redesign. (3) **Discrete Cube M-tile cliffs:** Unlike smoother GPU batch-cost curves assumed by Twig, Ascend `MatMulV3` exhibits sharp step cliffs (e.g., *M* = 60, 196) and unaligned tail-tile penalties (*M* = 11, 12 slower than *M* = 16), requiring calibrated tile-aligned budgeting. Table 2 summarizes how PlateauTree differs across model type, drafter support, concurrency strategy, KV compaction, and scheduler integration.

Table 2: Architectural comparison between PlateauTree and closely related tree speculative decoding systems.

| System | Model Type | Drafter | High-Concurrency Strategy | Zero KV Comp. | Zero Sched. ∆ |
|---|---|---|---|---|---|
| Sequoia [4] | Transformer | External LM | Per-req DP (mainly *B* = 1) | No | No |
| EAGLE-2/3 [5, 10] | Transformer | Trained EAGLE | Compresses at *B* ≥ 16 | No | No |
| Woo & Kim [23] | Transformer (NPU) | External (DFlash) | *B* = 1 fixed 32-row graph | In-call re-score | No |
| EAGLE-Pangu [24] | Transformer (Ascend) | Trained EAGLE | Static tree tensorization | Branch/commit | No |
| MegaTree [25] | Hybrid GDN (Ascend) | DFlash2 | Static budget (*B* = 1) | FIA gather (migr. FAV3) | No |
| STree [27] / SpecLA [31] | Hybrid SSM / GDN | Agnostic | Packed-tree / compact GDN | N/A | N/A |
| LinearSpec [29] | Hybrid GDN VLM | Trained 4L linear | Linear chain (no tree) | N/A | No |
| TreeWY [30] | Hybrid GDN | Agnostic | Not addressed (GDN kernel) | N/A | N/A |
| Twig [32] | Hybrid Linear+Attn | External (SGLang) | GPU smooth batch budget | No | No |
| **PlateauTree (Ours)** | **Hybrid Dense, MoE & SWA/NoPE** | **Agnostic (MTP / DFlash2)** | **Discrete M-tile + Auto-Gate** | **Yes** | **Yes** |

## 3 Methodology: Comb Trees, Confidence Gating, and Breakeven Modeling

### 3.1 Multi-Level Comb Trees and Tile Alignment

Classic small-budget tree templates (e.g., `top2_then_chains` with 11 tokens) fork exclusively at depth 0 and run two parallel chains. Across 14,067 real Qwen3.8-27B multimodal decoding anchors (6,596 MMMU, 5,203 MathVista, 1,334 TextVQA, and 934 DocVQA anchors), however, the stock MTP head accepts the rank-1 token at depth 0 on ∼87% **of steps**; most rejections occur mid-chain at depths 1, 2, 3. Depth-0-only branching raises mean accepted tokens *τ* only modestly from 3.408 → 3.606 (+5.8%).

To capture mid-chain rejections inside the *M* = 16 Cube plateau ($T_{\max}$ = 16), we introduce the linear-size **Comb Tree** family Comb(*K*, [*b*₀, *b*₁, *b*₂, *b*₃]), pairing a depth-*K* rank-1 main spine with rank-2 side-branches of lengths *b*_d hung off spine depths *d* ∈ {0, 1, 2, 3} (Figure 2a). An exhaustive offline shape ablation over all 14,067 multimodal MTP-5 anchors shows that **Comb-16** `[3, 3, 2, 2]` (1 root + 5 spine + 10 side-branch nodes = 16 tokens) wins every benchmark in this MTP-5 (*K* = 5) anchor set, raising mean *τ* to 3.921 (**+15.1%**)—nearly 3× **the acceptance gain** of depth-0-only branching with zero runtime sorting for static MTP-5.

### 3.2 Confidence-Gated Depth Selection and Analytical Breakeven Model

Fixed shallow combs work well for depth-5 MTP, but for deeper 1-pass parallel drafters (`DFlash2`, `block_size=8` or 16), spending tokens on side-branches during ultra-high-confidence steps truncates trunk depth and lowers *τ* (Section 5.5). PlateauTree resolves this depth-vs.-breadth trade-off with **Confidence-Gated Dynamic Markov Selection** (Figure 2b). A compact 151-entry (< 40 KB) device lookup table stores 150 dynamic 3-branch Comb-16 shapes plus entry 150 for the full-depth linear chain. Whenever the drafter’s rank-1 confidence exceeds `CONF_GATE=0.85`, the step routes directly to entry 150 (preserving full depth *K* = 15 on easy math/code/long-context steps); otherwise, a single-launch 16 µs Triton kernel scores all 150 shapes against pairwise 16 × 16 Markov transition probabilities and selects the highest expected-*τ* topology.

Figure 2: **(a)** Multi-level Comb-16 `[3,3,2,2]` topology ($T_{\max}$ = 16) hanging rank-2 side-branches off depths 0–3, capturing ∼3× the *τ* gain of depth-0-only trees on the 14,067-anchor multimodal MTP-5 set. **(b)** Live Confidence-Gated Dynamic Markov Selection (`CONF_GATE=0.85` + 16 µs fused Triton LUT): high-confidence steps ($\max p_{\text{top1}} > 0.85$) select LUT entry 150 (full-depth linear chain, preventing depth truncation), while moderate-entropy steps scan 150 Comb-16 topologies using pairwise Markov scores.

**Unified Hardware Breakeven Law.** Whether a draft tree beats stock linear speculation in static `FULL_DECODE_ONLY` serving depends on one closed-form inequality comparing relative acceptance lift against relative per-step cost:

$$\frac{\tau_{\text{tree}}}{\tau_{\text{lin}}} > 1 + \frac{\Delta t_{\text{MatMul}}(M) + \Delta t_{\text{MoE}}(M) + \Delta t_{\text{GDN}}(B, T) + \Delta t_{\text{Attn+Host}}}{t^{\text{lin}}_{\text{step}}}. \qquad (1)$$

Equation (1) unifies all five empirical boundaries measured in Section 5 and governs our startup `TREE_MODE=auto` gate: (1) pinning *M* to a Cube plateau keeps $\Delta t_{\text{MatMul}}(M) \approx 0$; (2) fine-grained 256-expert MoE routing inflates $\Delta t_{\text{MoE}}(M)$ by +41.8% even at *B* = 1, violating Eq. (1); (3) sequential AIV FP32 recurrence makes $\Delta t_{\text{GDN}}(B, T)$ scale linearly with *B* (∼1.8 ms at *B* = 1 to 9.5 ms at *B* = 16), capping 75%-GDN models to *B* = 1 and shrinking FP8 headroom as $t^{\text{lin}}_{\text{step}}$ drops; (4) removing GDN layers on **Muse Glimmer 1.5 30B** collapses $\Delta t_{\text{GDN}} = 0$ so total step overhead drops to +0.65 ms (+2.3%), unlocking broad wins across *c* = 1, 2, 4 and *T* > 0; and (5) on small pure-attention models (Qwen3-8B), a short $t^{\text{lin}}_{\text{step}} = 8.76$ ms cannot amortize fixed $\Delta t_{\text{Attn+Host}}$.

### 3.3 Extension: High-Concurrency Zero-Extra-Token Reallocation

When future AIC Cube GDN acceleration or GDN-free serving removes the $\Delta t_{\text{GDN}}$ wall at high concurrency (*B* ≥ 16), total verified tokens *M* can no longer grow without crossing the *M* = 196 cliff. Under a fixed tile-aligned budget $\sum_{b=0}^{B-1} |S_b| \le M^*(B)$, the surrogate expected batch acceptance over prefix-closed node sets *S*_b is additive:

$$\hat{\mathbb{E}}\left[\sum_{b=0}^{B-1}\tau_b(S_b)\right] = B + \sum_{b=0}^{B-1}\sum_{u \in S_b \setminus \{\text{root}_b\}} \overbrace{\prod_{v \in \text{path}(u)} p_{\text{draft}}(v)}^{w(u)}. \qquad (2)$$

Because *w*(*v*) ≤ *w*(parent(*v*)), greedy best-first max-heap expansion (`plan_batch_trees`, Algorithm 1) is globally optimal for Eq. (2) in $O(M^* \log M^*)$ time and preserves prefix closure automatically. In offline zero-oracle trace simulation over the 14,067 multimodal anchors at *c* = 32 (*M* = 192, +0 extra tokens, 0.00 ms MatMul delta), trading low-probability tail slots (*w*(*u*) < 0.05) from stumbling requests to uncertain requests’ rank-2 branches (*w*(*u*) ≈ 0.19–0.42) branches 45% of requests (14.4/32) and yields +1.9%–+5.3% simulated throughput. In live `FULL_DECODE_ONLY` serving today, static graphs dispatch matched uniform buckets (*M* = 16, 32, 64 on Glimmer; *M* = 16 on Qwen3.8) and auto-gate *B* > 16 off on GDN models, scoping Algorithm 1 as a general batch-budgeting extension for high-concurrency non-GDN or Cube-accelerated GDN regimes.

**Algorithm 1** Batch-Global Tile-Aligned Comb Allocator (`plan_batch_trees`)

**Require:** Batch size *B*; candidate pools {$C_b$} with cumulative scores $w(u) = \prod_{v \in \text{path}(u)} p_{\text{draft}}(v)$; plateau budget $M^*(B)$; per-req limit $T_{\max} = 16$.  
**Ensure:** Ragged DFS trees $\{T_b\}_{b=0}^{B-1}$ and routing flags `is_branched[0 . . . B − 1]`.

1: `rem` ← $M^*(B) - B$; $H$ ← ∅  
2: **for** *b* = 0 . . . *B* − 1 **do**  
3: $S_b$ ← {root$_b$}; push ($w(u), b, u$) to $H$ for all children *u* of root$_b$  
4: **end for**  
5: **while** `rem` > 0 **and** $H \ne \emptyset$ **do**  
6: ($w^*, b, u$) ← POPMAX($H$); **if** $|S_b| \ge T_{\max}$ **then continue**  
7: $S_b$ ← $S_b \cup \{u\}$; `rem` ← `rem` − 1; push children of *u* into $H$ ▷ Prefix-closed  
8: **end while**  
9: **return** ({SERIALIZEDFS($S_b$)}, `is_branched`)

## 4 System Implementation

PlateauTree lives entirely inside `vllm-ascend` Model Runner V2 with **zero vLLM scheduler changes** and 0.0% **overhead when disabled or auto-gated off**. All verification, commit, and drafting kernels run in both eager mode and static `FULL_DECODE_ONLY` ACL graphs. Two static-graph specializations apply: plain-chain requests bypass Split-KV only in eager mode (inside captured graphs every request shares Split-KV `FAV3`), and *B* ∈ {8, 16} static graphs dispatch uniform 8- and 7-token trees per request rather than ragged Algorithm 1 shapes.

### 4.1 Canonical Ragged DFS Representation and Tensor Contracts

Every tree batch shares one compact device-side representation so downstream kernels stay independent of tree shape and drafter type. A batch of *B* requests with tree sizes $T_b \le T_{\max} = 16$ packs into $M = \sum_{b=0}^{B-1} T_b$ tokens in root-first DFS order using five static device tensors: `query_start_loc` [*B* + 1], `parent` [*M*], `anc` [*M*, *D*_max], `depth` [*M*], and `tree_mask_i8` [*M*, $T_{\max}$]. After verification, `greedy_accept_tree_device` writes `accepted_pos` [*B*, *D*_max] and `num_accepted` [*B*] on device with zero D2H syncs.

### 4.2 End-to-End Decode-Step Lifecycle (Zero Scheduler Changes)

One decode step executes across three static `NPUGraph` replays with no changes to vLLM’s async scheduler (Figure 3). First, `TreeVerifyRuntime` checks the startup `TREE_MODE=auto` gate, fills static device metadata, and dispatches a non-mutating ACL graph bucket (*M* ∈ {16, 64, 112, 192}, auto-gating *B* > 16 to stock *K* = 5). Next, Target Verify runs across GDN, attention (GQA, QSA, or SWA/NoPE), and optional PLE layers, followed by on-device acceptance, single-`NPUGraph` state commit, and zero-rewind drafting.

Deployed static buckets use *M* ∈ {64, 112} at *B* ∈ {8, 16} rather than the raw `MatMulV3` plateaus $M^* \in \{56, 108\}$ because static graphs require both uniform per-request tree sizes (8 and 7 tok/req) and *M* ≡ 0 (mod 16) Cube alignment. Crossing the *M* = 60 cliff at *M* = 64 accounts for part of the *c* = 8 gap in Table 7. Under continuous batching, intermediate batch sizes pad to the next captured bucket using `null_block_id = 0` sentinel guards so padded lanes never overwrite slot-0 GDN states or paged KV blocks.

**Why `FULL_DECODE_ONLY` Instead of `PIECEWISE` Graphs?** `PIECEWISE` capture breaks the graph around every custom attention or linear-attention op, leaving 64 eager launch boundaries per step on 75%-GDN Qwen3.8-27B. That baseline already runs ∼25% slower than `FULL_DECODE_ONLY` and amplifies extra tree-kernel launches (Table 3). PlateauTree therefore targets `FULL_DECODE_ONLY` and gates `TREE_MODE=auto` off in `PIECEWISE` mode for 75%-GDN models (while GDN-free Muse Glimmer still wins +15.4% in `PIECEWISE` via single-graph commit, Table 3).

Figure 3: PlateauTree end-to-end static-graph decode-step lifecycle inside `vllm-ascend` Model Runner V2 (two-swimlane timeline: zero-sync host dispatch above; three static `NPUGraph` replays below). Optional GDN verify/commit blocks execute on 75%-GDN models (**Qwen3.8-27B**) and are skipped automatically on GDN-free models (**Muse Glimmer 1.5 30B**), which route all 52 SWA/NoPE layers through Split-KV `FAV3` and single-launch KV commit.

### 4.3 Split-KV `FAV3` Tree Attention and 1-Launch KV Commit

Read-only Split-KV decomposition lets PlateauTree run arbitrary tree masks on top of stock paged attention without writing a single rejected KV entry (Figure 4, left). Because Ascend fused paged attention rejects custom tree masks under `sparse_mode=0`, we split attention for each tree token into two exact pieces: an unmasked prefix pass over the *already-committed* paged KV cache using `flash_attn_npu_3` (`FAV3`, `causal=False, return_softmax_lse=True`) with non-reallocating 4096-element `scheduler_metadata` buffers, and a single GQA-grouped Triton kernel (`fused_tree_attn_merge`) over the *T* ≤ 16 local draft K/V vectors. Both outputs combine via exact FP32 online softmax:

$$m = \max(\ell_p, \ell_t), \qquad o = \frac{e^{\ell_p - m} o_p + e^{\ell_t - m} o_t}{e^{\ell_p - m} + e^{\ell_t - m}}. \qquad (3)$$

After acceptance, `tree_commit_kv_cache` scatters only winning tokens across all attention layers in a single launch (Table 9), eliminating KV compaction entirely. For portability to Ascend 910-series cards, `TREE_USE_FAV3=0` swaps in `FIA` as a drop-in prefix backend feeding the same merge kernel.

Sliding-window hybrid models such as **Muse Glimmer 1.5 30B** (39× Local-2048 RoPE + 13× Global NoPE) fit this path with minimal changes. Local layers pass `window_size=(2047, -1)` to `FAV3` alongside a one-time multi-block eager warmup in `ensure_fav3_capture_bufs` so `NPUGraph` capture triggers zero stream syncs, while global NoPE layers pass (−1, −1). Because the target (32Q/2KV) and `DFlash2` drafter (32Q/8KV) differ in KV-head count, we disable `fuse_qknorm_rope`. Inside the local tree (*T* ≤ 16 ≪ 2048), `tree_mask_i8` is exact; for prefix lengths *P* > 2048, sharing the single prefix window [*P* − 2048, *P* − 1] across all *T* ≤ 16 queries enables unmodified static-graph `FAV3` at the cost of a bounded < 0.7% prefix-edge overlap (at most 15 boundary tokens out of 2048). Standalone measurement at *P* = 2560, *W* = 2048, *T* = 16 bounds attention-output error to $L_\infty = 4.97 \times 10^{-3}$ (mean 4.73 × 10⁻⁴); in live active-branching serving (`CONF_GATE=0.0`, 16 prompts at *P* ≈ 2,900, 8,192 generated tokens), both arms preserve 16/16 (100%) early- and recent-tag retrieval with 65.7% exact greedy prefix match across 512-token open-ended continuations (occasional near-tie flips from boundary overlap and BF16 non-associativity), while `CONF_GATE=0.85` stays bit-exact on high-confidence 3K retrieval (Section 5).

Figure 4: Hardware memory-hierarchy internals (HBM vs. on-chip SRAM/UB): **(a)** Split-KV `FAV3` (Global / SWA *W* = 2048) + `fused_tree_attn_merge` (0.104 ms/16L) with zero rejected KV writes and 1-launch KV commit; **(b)** On-chip 256 KB-UB GDN verification (`BV=128` general tree + `BV=64` 2-reg comb) achieving 28.5×–62.8× lower allocated (63.8× active) HBM vs. full snapshots.

### 4.4 On-Chip GDN Verification, Qwen4 Hooks, and Single-`NPUGraph` Commit

Keeping recurrent GDN states on-chip eliminates the multi-gigabyte snapshot pools that cause OOM at production batch sizes (Figure 4, right). In each GDN layer, `gdn_tree_conv1d` gathers causal taps along `anc[t]`, and `_gdn_tree_verify_kernel` (`BV=128`, 1 program per head) keeps both the full [128, 128] FP32 state (64 KB) and an on-chip rank-1 correction buffer `corr_buf` [$T_{\max}$ = 16, 128] (8 KB) resident inside Ascend 950DT’s 256 KB Unified Buffer. As the kernel traverses tokens in DFS order, consecutive nodes along the same branch (`parent == t - 1`) update `state` in place and cache $\mathbf{u}_t = (\mathbf{v}_t - (g_t S)\mathbf{k}_t)\beta_t$ into `corr_buf[t]`. On a branch switch (`parent != t - 1`), the kernel reloads only the single L2-hot root checkpoint $S_0$ and replays the short ancestor path $j \in \text{anc}[\text{parent}]$ (*d* ≤ 5) directly from on-chip `corr_buf[j]` ($S \leftarrow g_j S + \mathbf{u}_j \mathbf{k}_j^\top$), skipping all *v*/*q*/*β* loads and inner-product projections. This handles arbitrary ragged DFS trees with zero HBM branch-point snapshots, saturates the AIV FP32 compute floor (42.90 µs, 69.7% vector utilization), and stays within max |∆| ≤ 1.22 × 10⁻⁴ of full-snapshot replay (pure FP32 FMA reassociation). On tighter-UB tiles, `_gdn_comb_fast_kernel` (`BV=64`) provides a 2-register comb fallback holding spine and active branch states on-chip with zero reloads. Each token writes only a compact 257-float FP32 record ($\mathbf{u}_t$, $\mathbf{k}_t$, $g_t$) into sentinel-padded `replay_cache` [*B* + 1, *H*_V, $T_{\max}$, 257], cutting active replay memory by 63.8× (Table 4) independent of linear-layer quantization.

After sampling selects a winning path, `gdn_tree_commit` walks the accepted path backward from the leaf to reconstruct $S_{\text{final}} = (\prod_t g_t) S_0 + \sum_t (\prod_{s>t} g_s) \mathbf{u}_t \mathbf{k}_t^\top$ bit-exactly (max |∆| = 0.0) in a single multi-layer launch. Extending PlateauTree to **Qwen4-35B-A3B** adds only three isolated hooks: Split-KV `FAV3` on its 10 QSA layers, tree-ancestor 2/3-gram hashing (`ple_tree_ngram_ids`), and width-4 PLE short-conv verification and commit.

**Single-`NPUGraph` `commit_all` and Mixed-Step Safety.** Capturing all GDN conv/SSM commits (across arbitrary multi-KV-group partitions), attention KV scatters, and Qwen4 PLE commits into a single `NPUGraph` for *B* ∈ {1, 2, 4, 8, 16} cuts *B* = 1 commit latency by 4.5× (Table 9). A per-layer `_conv_compacted` flag tracks whether the prior step already compacted a request’s `conv1d` history; on mixed prefill+decode steps, passing `eff_n_acc=1` advances the sliding window by the root token without clobbering prefill state.

### 4.5 Two-Path Lossless Tree Sampling (*T* = 0 and *T* > 0) and Static-Graph Hazards

To support both zero-overhead greedy decoding and lossless stochastic sampling (*T* > 0, `top_p`, `top_k`, penalties) without draft-probability tables or residual softmax passes, `accept_tree_logits` inspects CPU-resident `sampling_states` (zero D2H sync): when all requests are greedy with no logit processing, it runs the zero-overhead `logits[:T].argmax(dim=-1)` fast path; otherwise it invokes `self.sampler.sample(...)` — backed by `vllm-ascend`’s Triton `categorical_sample` (Gumbel-max) keyed on logical tree positions `positions[logits_indices]`—and feeds the resulting exact draws directly into `greedy_accept_tree_device`. Because every visited node along an accepted root-to-leaf path has a strictly increasing logical position, draws across depths are independent and match the exact target joint distribution (verified to TV distance 0.0079 over 20,000 synthetic Comb-16 draws at *T* = 0.7, adding only +0.145 ms/step standalone at *V* = 202,048, *B* = 1, *M* = 16).

Running tree verification reliably inside `vllm-ascend` v0.34 also required solving five subtle runtime hazards: (1) multigroup GDN KV-cache partitioning across layers; (2) replacing 96 per-prefill D2H syncs in `clear_conv_compacted` with deduplicated zero-sync `index_fill_`; (3) lean *M* = 16 ACL-graph capture (`num_reqs=2` instead of 8); (4) nonreallocating `FAV3` metadata buffers; and (5) non-mutating `ModelAclGraphManager.dispatch()` to preserve vLLM’s async scheduler.

### 4.6 Zero-Rewind Drafting, Async Pass-0, and Launch Deduplication

Zero-rewind drafting prevents speculative tokens from ever polluting draft KV caches. For built-in 1-layer MTP, Pass 0 compacts only the *L* accepted tokens into MTP’s paged KV cache, and Passes 1–4 run Draft Split-KV `FAV3` over a ∼1 MB scratch buffer. To eliminate host-sync stalls between Commit and Draft, we capture a single right-aligned *N* = 6 zero-sync Pass-0 `NPUGraph` alongside pinned host-to-device metadata transfers, cutting per-step latency by −3.2 ms/step on Qwen3.8-27B BF16. For FP8 serving, full-trace profiling exposed 405 redundant per-layer launches/step in tree metadata checks; deduplicating them recovers the FP8 text win (Table 6). At *B* ∈ {8, 16}, variable-length Pass-0 scatter precedes static 4-pass `FAV3 NPUGraph`s.

**1-Pass Parallel Drafters (`TreeDFlash2Speculator`) & Fused Triton Tree Builder.** Because verification and commit are drafter-agnostic, PlateauTree integrates directly with 1-pass `DFlash2` drafters (`block_size=8` on Qwen3.8-27B and `block_size=16` on Muse Glimmer 1.5 30B). After zero-sync hidden-state compaction along `accepted_pos`, a 151-entry (< 40 KB) lookup table encodes 150 dynamic 3-branch Comb-16 topologies plus entry 150 for full-depth linear fallback. When confidence gating is active (`CONF_GATE=0.85`), high-confidence steps automatically stay linear to avoid depth truncation. Rather than launching ∼122 tiny PyTorch indexing, argmax, and copy ops per step, `_fused_dflash2_comb3_kernel` fuses Markov tree selection, confidence gating, and all 6 per-request runtime metadata table copies into a single `NPUGraph`-safe Triton kernel (`grid=(B,)`, writing request *b* at offset 16*b*)—cutting tree construction 11.9× from 190.2 → 16.0 µs/step with flat *O*(1) scaling across *B* ∈ {1..16} and 40/40 bit-exact parity on mixed linear+comb batches. Gating device-side topology reuse on an exact `req_ids` match in `prepare_comb_step` prevents stale-slot mismatches during batch transitions while unlocking zero-host-sync multi-request scaling up to *c* = 16.

## 5 Experimental Results

### 5.1 Experimental Setup and Evaluated Architectures

We evaluate PlateauTree in live `vllm serve` (`vllm-ascend` v0.34, `FULL_DECODE_ONLY` ACL Graph, TP=1, BF16 & FP8, greedy *T* = 0 and stochastic *T* = 0.6, profiling off) on **Ascend 950DT (96 GiB)**. To isolate the three architectural axes from Section 2, our testbed spans three concrete 3:1 interleaved hybrid models (Figure 5) plus boundary studies on **Qwen3.6-27B** and pure-attention **Qwen3-8B**:

- **Dense GDN Hybrid (`Qwen3.8-27B`):** 64 layers (16× [3 GDN → 1 Full-Attention]; GDN *H*_V = 48, *K* = *V* = 128 FP32, `conv1d` *W* = 4; Attn 24Q/4KV, *D* = 256) with built-in 1L MTP-5 (*K* = 5) or `DFlash2` (`block_size=8`).
- **Fine-Grained MoE Hybrid (`Qwen4-35B-A3B`):** 40 layers (10× [3 GDN → 1 QSA Full-Attention]) with 256-expert top-8 MoE (3B active), Layer-2 PLE, and built-in 1L QSA MTP-5.
- **Dense SWA/NoPE Hybrid (`Muse Glimmer 1.5 30B`):** 52 layers (13× [3 Local-2048 RoPE → 1 Global NoPE], 32Q/2KV, *D* = 128, 50L ViT, *zero GDN layers*) with a 5L `DFlash2` drafter (`block_size=16`, 32Q/8KV, *W* = 2048).

Table 3 summarizes the end-to-end production usability map across execution modes, models, and drafters.

Table 3: Master production usability matrix across execution modes, models, and drafters on Ascend 950DT (TP=1, profiling off).

| Execution Mode | Model / Drafter Regime | Measured E2E tok/s vs. Stock | Primary Bottleneck / Mechanism | `TREE_MODE=auto` |
|---|---|---|---|---|
| **Eager** (`–enforce-eager`) | Dense Qwen3.8-27B + MTP-5 (*c* = 1, VQA) | +5% to +8% win (*τ* + 15%) | Host dispatch amortizes tree kernels | Opt-in (`comb`) |
| **Eager** (`–enforce-eager`) | Muse Glimmer 1.5 30B + DFlash2-16 (*c* = 1, MT) | −42.0% (37.0 vs. 63.8, *τ* + 15.2%) | 52L uncaptured eager Split-KV + commit | `off` (0.0% OH) |
| `PIECEWISE` | Dense Qwen3.8-27B + MTP-5 (*c* = 1, MT/GSM) | −4.3% to −10.1% (*τ* + 15%–17%) | 64 eager splits + 48L GDN; −25% base | `off` (0.0% OH) |
| `PIECEWISE` | **Muse Glimmer 1.5 30B + DFlash2-16** (*c* = 1, MT) | +15.4% win (136.5 vs. 118.2, *τ* + 15.2%) | Zero GDN + single-graph commit (0.0 ms ∆/st) | `comb` |
| `FULL_DECODE_ONLY` | **Muse Glimmer 1.5 30B + DFlash2-16** (*c* = 1..16) | +6.1%–+14.9% (*T*=0); up to +15.7% (*T*=0.6) | Zero GDN + SWA Split-KV + 16 µs Triton (+0.65 ms/st) | `comb` |
| `FULL_DECODE_ONLY` | **Dense Qwen3.8-27B BF16 + MTP-5** (*c* = 1, async) | +4.1% to +6.0% win (*n* = 50/25; −5.1%–6.5% TPOT) | Zero-sync Pass-0 (−3.2 ms/st); +11.6%–15.6% *τ* | `comb` (*B* = 1) |
| `FULL_DECODE_ONLY` | Dense Qwen3.8-27B-**FP8** + MTP-5 (*c* = 1, post-dedup) | +2.6% text (−7.5% TPOT) / −0.75% MathVista | −405 launches/st; fixed FP32 GDN bounds FP8 gain | `off` (0.0% OH) |
| `FULL_DECODE_ONLY` | Dense Qwen3.8-27B + DFlash2-8 (*c* = 1, 1K–45K) | −1.9% to −9.4% (−13%–29% easy text) | AIV FP32 GDN + depth-7 cap (*τ* −18% to +28%) | `off` (0.0% OH) |
| `FULL_DECODE_ONLY` | Dense Qwen3.6-27B + DFlash v1 (*b* = 16, *c* = 1) | −3.4% to −3.5% (*τ* + 9.6%–10.0%) | 48L GDN floor + independent-marginal drafter | `off` (0.0% OH) |
| `FULL_DECODE_ONLY` | MoE Qwen4-35B-A3B + MTP-5 (*c* = 1, 8, 16) | −13.6% to −39.5% (*τ* + 10.6%–16.8%) | 2.3× expert fanout (+41.8% step time) | `off` (0.0% OH) |
| `FULL_DECODE_ONLY` | Pure-Attn Qwen3-8B + DFlash-b16 (*c* = 1, GPQA) | −14.2% (280.6 vs. 327.1, *τ* + 15.4%) | Small 8.76 ms step; +3.42 ms Split-KV+host | `off` (0.0% OH) |

Figure 5: Evaluated hybrid architectures in our controlled study: **(a)** dense Qwen3.8-27B (48 GDN + 16 Full-Attention + MTP-5 / DFlash2-8), **(b)** fine-grained MoE Qwen4-35B-A3B (30 GDN + 10 QSA + 256-expert MoE + PLE), and **(c)** dense GDN-free Muse Glimmer 1.5 30B (39 Local-2048 RoPE + 13 Global NoPE + 50L ViT + 5L DFlash2 `block_size=16`).

### 5.2 In-Graph Operator Breakdown and GDN Replay Scaling

PlateauTree keeps its entire 64-layer tree verification, commit, and drafting overhead tightly bounded inside static `NPUGraph`s (full operator breakdown in Appendix Table 9 and Figures 3, 6). Capturing all 64-layer state commits into one `NPUGraph` cuts commit latency by 4.5×, while eliminating 96 per-prefill D2H syncs removes the initial TTFT penalty.

On the 48-layer GDN microbenchmark (Table 4), our `BV=128` on-chip verifier eliminates the HBM wall that causes full-state snapshot replay to OOM at *B* ≥ 32. Storing 257 FP32 scalars per token instead of a full 128 × 128 matrix cuts active replay memory by 63.8×, while keeping states resident in on-chip UB outperforms concurrent RECOVERSSM-TREE [25] by 1.16×–1.31× with over 2× lower HBM at *B* = 8–32 (max |∆| ≤ 1.22 × 10⁻⁴).

Table 4: Standalone 48-layer in-graph (`NPUGraph`) GDN tree verification on Ascend 950DT (Qwen3.8-27B: *H*_K = 16, *H*_V = 48, *K* = *V* = 128, FP32 state, comb topology; `torch.npu.memory_allocated()`). Compares our `BV=128` on-chip verifier against FULL-SNAPSHOT and RECOVERSSM-TREE [25] (max |∆| ≤ 1.22 × 10⁻⁴).

| Batch / Shape | Snap. HBM | RECOVERSSM (Snap / Walk) | Ours (`BV=128`, Alloc / Act.) | Speedup vs. Rec. | HBM vs. Snap / Rec. |
|---|---|---|---|---|---|
| *B* = 1 (*M* = 16, *T* = 16) | 2.25 GB | 2.03 ms (0.059 GB) / 2.05 ms | 1.75 ms (0.079 / 0.035 GB) | 1.16× / 1.17× | 28.5× (63.8×) / 0.75× |
| *B* = 8 (*M* = 64, *T* = 8) | 9.00 GB | 6.85 ms (0.329 GB) / 5.99 ms | 5.42 ms (0.159 / 0.141 GB) | 1.26× / 1.10× | 56.7× (63.8×) / 2.07× |
| *B* = 16 (*M* = 112, *T* = 7) | 15.75 GB | 12.44 ms (0.622 GB) / 10.78 ms | 9.47 ms (0.263 / 0.247 GB) | 1.31× / 1.14× | 59.9× (63.8×) / 2.36× |
| *B* = 16 (*M* = 128, *T* = 8) | 18.00 GB | 13.65 ms (0.657 GB) / 11.89 ms | 10.69 ms (0.312 / 0.282 GB) | 1.28× / 1.11× | 57.7× (63.8×) / 2.11× |
| *B* = 32 (*M* = 256, *T* = 8) | 36.00 GB* | 27.99 ms (1.315 GB) / 25.07 ms | 21.40 ms (0.582 / 0.565 GB) | 1.31× / 1.17× | 61.8× (63.8×) / 2.26× |
| *B* = 64 (*M* = 512, *T* = 8) | 72.00 GB* | — | 41.80 ms (1.147 / 1.129 GB) | — | 62.8× (63.8×) / — |

*Full-state snapshot replay (36–72 GB) exceeds remaining HBM on a 96 GiB card once 54 GB BF16 weights are loaded. Active HBM reduction is 63.8× across all batch sizes.

### 5.3 Headline `FULL_DECODE_ONLY` Wins: Muse Glimmer 1.5 30B and Qwen3.8-27B

Removing the 48-layer GDN recurrence floor while pairing Split-KV `FAV3` with a matched `block_size=16` pairwise Markov drafter unlocks consistent `FULL_DECODE_ONLY` speedups across every tested workload, concurrency (*c* = 1–16), and sampling temperature (Table 5). Because stock `DFlash2 (b=16)` already verifies 16 tokens per request, Comb-16 adds *zero extra verified tokens* (0.00 ms MatMul overhead) at every concurrency; extending our 16 µs fused Triton builder to *B* ∈ {1..16} lifts greedy GSM8K throughput from +6.1% (*c* = 2) to +14.9% **at** *c* = 16 (1,306.6 vs. 1,137.2 tok/s). On multimodal MathVista, median per-request TPOT shifts less than aggregate E2E tok/s (+9.8%) because long high-acceptance responses dominate total generated tokens.

Under stochastic sampling (*T* = 0.6, `top_p=0.95`, Table 5), PlateauTree’s advantage widens further: stock linear acceptance drops as the target samples rank-2 tokens more frequently, and Comb-16’s rank-2 side-branches recover those misses directly—lifting MT-Bench throughput by +15.7% at *c* = 1 and GSM8K by +8.1% (*c* = 2), +11.4% (*c* = 4), +14.7% (*c* = 8), and +11.5% (*c* = 16) while preserving accuracy parity (31/32 on *c* = 8, 16; 100% on completed responses across *c* = 1, 2, 4, 16). Full profiler traces confirm 97.2% active NPU utilization (vs. 96.5% stock) and only +0.377 ms/step total 52-layer Split-KV plus 1-launch KV commit overhead.

Table 5: Headline live `FULL_DECODE_ONLY` head-to-head on **Muse Glimmer 1.5 30B + `DFlash2 (b=16)`** (TP=1, Ascend 950DT, BF16, profiling off, SWA *W* = 2048 active, *B* = 1..16 fused Triton builder, `CONF_GATE=0.85`). Three-run repeatability on MT-Bench (*n* = 20, *c* = 1, *T* = 0) confirms low static-graph variance: 136.4 ± 0.9 vs. 117.8 ± 1.6 tok/s (+15.8%, 0.68% RSD).† MathVista hit the 512-tok cap mid-CoT on both arms; token-for-token parity verified on raw outputs.‡ GSM8K (1024-tok cap) completed accuracy is 100% for both arms across *c* = 1, 2, 4, 16 (96.4% vs. 100% at *c* = 8, *T* = 0.6; overall 31/32 == 31/32); standard answer extraction also recovers final answers on most truncated traces (e.g., 6/7 and 5/7 at *c* = 1, *T* = 0.6), explaining why overall accuracy (39/40 = 0.975 and 38/40 = 0.950) exceeds the completed fraction.

| Workload (Sampling) | Conc / *n* | Stock tok/s | Comb-16 tok/s | E2E ∆ | TPOT p50 (Stock → Comb) | *τ* (Stock → Comb) | Acc (Stock / Comb) |
|---|---|---|---|---|---|---|---|
| MT-Bench (*T* = 0, 3-way) | *c* = 1 / 40 | 144.35 | 161.59 | +11.9% | 6.50 → 5.69 ms (−12.5%) | 4.069 → 4.657 (+14.5%) | — |
| MathVista (Vision ON, *T* = 0) | *c* = 1 / 20 | 175.11 | 192.27 | +9.8% | 4.93 → 4.89 ms (−0.8%) | 5.103 → 5.769 (+13.1%) | —† |
| GSM8K (*T* = 0, 512 tok) | *c* = 1 / 40 | 217.21 | 232.87 | +7.2% | 4.44 → 4.13 ms (−7.0%) | 6.251 → 6.798 (+8.8%) | 0.950 / 0.950 (38/40) |
| LongCtx 3K > *W*=2048 (*T* = 0) | *c* = 1 / 8 | 132.63 | 133.66 | +0.8% | 2.28 → 2.28 ms (0.0%) | 12.70 → 12.70 (0.0%) | 1.000 / 1.000 (8/8) |
| GSM8K (*T* = 0, 1024 tok) | *c* = 2 / 24 | 390.65 | 414.65 | +6.1% | 4.72 → 4.60 ms (−2.5%) | 5.935 → 6.421 (+8.2%) | 0.917 / 0.958 (100% compl.‡) |
| GSM8K (*T* = 0, 1024 tok) | *c* = 4 / 24 | 647.11 | 688.07 | +6.3% | 5.57 → 5.16 ms (−7.4%) | 5.840 → 6.363 (+9.0%) | 0.958 / 0.958 (100% compl.‡) |
| GSM8K (*T* = 0, 1024 tok) | *c* = 8 / 32 | 982.34 | 1096.90 | +11.7% | 6.85 → 6.37 ms (−7.0%) | 6.029 → 6.318 (+4.8%) | 0.969 / 0.969 (31/32) |
| GSM8K (*T* = 0, 1024 tok) | *c* = 16 / 32 | 1137.19 | 1306.60 | +14.9% | 10.81 → 10.04 ms (−7.1%) | 5.943 → 6.287 (+5.8%) | 0.938 / 0.969 (31/32) |
| MT-Bench (*T* = 0.6, *p* = 1.0) | *c* = 1 / 20 | 111.10 | 125.24 | +12.7% | 9.15 → 7.95 ms (−13.1%) | 3.165 → 3.624 (+14.5%) | — |
| MT-Bench (*T* = 0.6, *p* = 0.95) | *c* = 1 / 20 | 112.95 | 130.64 | +15.7% | 8.83 → 7.58 ms (−14.2%) | 3.241 → 3.793 (+17.0%) | — |
| GSM8K (*T* = 0.6, *p* = 0.95, 1024) | *c* = 1 / 40 | 191.86 | 205.31 | +7.0% | 4.92 → 4.69 ms (−4.7%) | 5.498 → 6.001 (+9.1%) | 0.975 / 0.950 (100% compl.‡) |
| GSM8K (*T* = 0.6, *p* = 0.95, 1024) | *c* = 2 / 24 | 340.11 | 367.61 | +8.1% | 5.47 → 5.02 ms (−8.2%) | 5.406 → 5.974 (+10.5%) | 0.958 / 0.958 (100% compl.‡) |
| GSM8K (*T* = 0.6, *p* = 0.95, 1024) | *c* = 4 / 24 | 553.33 | 616.39 | +11.4% | 6.40 → 6.03 ms (−5.8%) | 5.360 → 5.856 (+9.3%) | 0.958 / 0.917 (100% compl.‡) |
| GSM8K (*T* = 0.6, *p* = 0.95, 1024) | *c* = 8 / 32 | 858.62 | 985.00 | +14.7% | 7.94 → 7.17 ms (−9.7%) | 5.553 → 6.030 (+8.6%) | 0.969 / 0.969 (31/32) |
| GSM8K (*T* = 0.6, *p* = 0.95, 1024) | *c* = 16 / 32 | 1108.51 | 1236.10 | +11.5% | 11.90 → 11.14 ms (−6.4%) | 5.441 → 5.942 (+9.2%) | 0.969 / 0.969 (31/32) |

On 75%-GDN **Qwen3.8-27B + MTP-5** (*c* = 1), execution mode and host-sync elimination govern breakeven (Table 3, Figure 6). Inside `FULL_DECODE_ONLY`, single-`NPUGraph` commit and our right-aligned *N* = 6 zero-sync Pass-0 graph (−3.2 ms/step) turn pre-async breakeven into consistent +4.1%–+6.0% BF16 E2E wins across *n* = 50/25 benchmarks (Table 6), while deduplicating 405 redundant launches/step moves FP8 ahead of stock on text (+2.6%) and to breakeven on MathVista. Figure 6 contrasts this step-time waterfall against GDN-free Muse Glimmer to explain why removing the 48-layer GDN floor doubles the speedup.

Figure 6: **(a)** `Qwen3.8-27B BF16` (*c* = 1) `FULL_DECODE_ONLY` wall-clock step-time optimization waterfall from pre-async eager commit (37.7 ms) through single-`NPUGraph` commit (36.6 ms) and zero-sync Pass-0 (33.4 ms, +8.8% vs. 30.7 ms stock) to net +6.0% E2E gain (matching Eq. (1) and Figure 7(b)). **(b)** Per-step tree overhead breakdown contrasting 75%-GDN `Qwen3.8-27B` (+1.51 ms net 48L GDN, +2.70 ms/step total) vs. GDN-free `Muse Glimmer 1.5 30B` (0 ms GDN +0.377 ms 52L Split-KV +0.016 ms Triton builder = +0.65 ms/step total).

Table 6: Post-async (−3.2 ms/step) BF16 and post-dedup (−405 launches/step) FP8 live `FULL_DECODE_ONLY` wins on Qwen3.8-27B + MTP-5 (*c* = 1, Ascend 950DT, profiling off). Three-run repeatability on the tightest headline row (FP8 Text, *n* = 20) confirms 187.3 ± 0.2 (0.10% RSD) vs. 181.2 ± 1.6 tok/s (+3.4% mean, −7.8% TPOT).† Legacy 256-token CoT cap truncates multi-step MMMU answers; full 1024-token accuracy is shown in row 1.

| Precision | Benchmark (*n*) | Stock tok/s | Comb-16 tok/s | E2E ∆ | Decode TPOT ∆ | Acc (Stock / Comb) |
|---|---|---|---|---|---|---|
| BF16 | MMMU (`max_tok=1024`, *n* = 49) | 127.8 | 135.5 | +6.0% | −6.5% (+5 ms TTFT) | 0.429 / 0.408 |
| BF16 | MathVista `think=on` (*n* = 25) | 128.1 | 135.4 | +5.7% | −4.8% (6.92 vs. 7.27 ms) | 0.400 / 0.400 |
| BF16 | TextVQA (*n* = 49) | 91.7 | 96.9 | +5.7% | −7.3% (8.07 vs. 8.70 ms) | 0.776 / 0.776 |
| BF16 | MMMU `think=on` (*n* = 25) | 112.6 | 118.2 | +5.0% | −7.4% (8.07 vs. 8.71 ms) | 0.160 / 0.040† |
| BF16 | MMMU `think=off` (*n* = 50) | 110.9 | 116.1 | +4.7% | −8.2% (7.63 vs. 8.31 ms) | 0.100 / 0.080† |
| BF16 | MathVista `think=off` (*n* = 49) | 119.0 | 123.9 | +4.1% | −7.2% (7.05 vs. 7.60 ms) | 0.204 / 0.204 |
| BF16 | DocVQA (*n* = 50, 1.0 s TTFT) | 60.6 | 59.8 | −1.3% | −2.0% (7.51 vs. 7.67 ms) | 0.420 / 0.420 |
| FP8 (dedup) | Text (*n* = 20, *τ* : 3.70 → 4.29) | 182.4 | 187.2 | +2.6% | −7.5% (4.9 vs. 5.3 ms) | N/A (open-ended) |
| FP8 (dedup) | MathVista (*n* = 20, *τ* : 4.23 → 4.71) | 198.9 | 197.4 | −0.75% (tie) | +4.4% (4.7 vs. 4.5 ms) | 0.500 / 0.550 |

### 5.4 Multi-Concurrency Scaling and Fine-Grained MoE Collapse

Static *B* > 1 draft `NPUGraph`s and non-mutating bucket dispatch lift Qwen3.8-27B multi-concurrency throughput by up to +32.7% over our unoptimized tree baseline, yet stock *K* = 5 remains faster at *c* ≥ 8 (Table 7). Three mechanisms explain the remaining gap: sequential AIV FP32 GDN recurrence scales linearly with *B* (5.42–9.47 ms vs. ∼1.2–2.2 ms stock), the uniform *M* = 64 bucket at *c* = 8 crosses the *M* = 60 `MatMulV3` cliff, and narrow 7–8 token trees offer only modest *τ* lift on Qwen3.8-27B’s high baseline acceptance. Post-async BF16 and FP8 sweeps at *c* = 2–16 confirm this scaling, so `TREE_MODE=auto` restricts GDN hybrid trees to *B* = 1.

On fine-grained MoE **Qwen4-35B-A3B** (Table 7), Comb-16 preserves exact greedy parity and lifts *τ* across all concurrencies, yet collapses the dense plateau even at *c* = 1 (+41.8% step time vs. +12.4% on dense Qwen3.8-27B). Expanding *M* from 6 → 16 reads identical weights on a dense model, but routes to ∼2.3× more unique experts per layer on a 256-expert top-8 MoE. `TREE_MODE=auto` therefore gates fine-grained MoE off until very-long-context KV reads or expert-saturated batches dominate.

Table 7: Merged live `FULL_DECODE_ONLY` multi-concurrency MMMU sweep on dense Qwen3.8-27B vs. fine-grained MoE Qwen4-35B-A3B (Ascend 950DT, TP=1, `max_tokens=256` throughput slice). †Truncated 256-token raw accuracies match identically across arms (0.100 == 0.100 at *c* = 1; 0.062 == 0.062 at *c* = 8, 16).

| Model | Conc. | Stock *K* = 5 (*τ* / TPOT / tok/s) | PlateauTree (*τ* / TPOT / tok/s) | *τ* ∆ | tok/s ∆ | Token Parity |
|---|---|---|---|---|---|---|
| Qwen3.8-27B (Dense) | *c* = 1 | 3.99 / 7.4 ms / **124.3** | **4.60** / 7.5 ms / 121.5 | +15.3% | −2.3% | 100% exact† |
| Qwen3.8-27B (Dense) | *c* = 8 | 3.88 / 11.4 ms / **544.9** | **4.04** / 13.7 ms / 437.6 | +4.1% | −19.7% | 100% exact† |
| Qwen3.8-27B (Dense) | *c* = 16 | 3.94 / 12.8 ms / **797.4** | **3.98** / 16.0 ms / 689.4 | +1.0% | −13.5% | 100% exact† |
| Qwen3.8-27B (Dense) | *c* = 32 | — | 3.86 / 19.7 ms / 650.6 (auto-gated) | — | 32/32 ok | 32/32 ok |
| Qwen4-35B-A3B (MoE) | *c* = 1 | 2.70 / 6.3 ms / **126.8** | **3.01** / 8.0 ms / 106.6 | +11.5% | −15.9% | 100% exact† |
| Qwen4-35B-A3B (MoE) | *c* = 8 | 2.80 / 12.6 ms / **504.3** | 2.80 / 22.1 ms / 322.5 | +0.0% | −36.0% | 100% exact† |
| Qwen4-35B-A3B (MoE) | *c* = 16 | 2.71 / 13.5 ms / **727.7** | **2.77** / 23.2 ms / 440.5 | +2.2% | −39.5% | 100% exact† |

### 5.5 Parallel Drafters, Text-Only Depth Boundary, and Hardware Roofline

Decoupling verification from depth-5 MTP using `DFlash2` (`block_size=8`) lifts *τ* by up to +27.9% on multimodal reasoning, bringing Comb-16 within 1.9% of stock (full sweep in Appendix Table 10). Dynamic Markov anchor selection outperforms static comb shapes by +0.45–0.61 *τ* with zero extra draft passes, and a dedicated *c* = 4 MathVista ablation isolated the earlier *c* > 1 accuracy drop strictly to the batched device builder, confirming lossless *c* > 1 verification once scoped to *B* = 1.

Standard text-only benchmarks (*n* = 40, full breakdown in Appendix Table 11) expose an important **depth-vs.-breadth boundary**: on ultra-high-acceptance `thinking=off` math and code (*τ* > 6 out of 8), a fixed shallow Comb-16 truncates trunk depth below *K* = 7 and lowers *τ*, whereas moderate-entropy tasks restore double-digit *τ* gains—directly motivating confidence-gated depth selection (`CONF_GATE=0.85`). Meanwhile, Qwen4-35B-A3B reproduces the same −13.6% to −15.7% MoE expert-fanout delta across text and vision tasks.

Table 8 and Figure 7 consolidate six controlled hardware ablations explaining why 75%-GDN models hit a tight throughput ceiling. Standalone `msprof op` counters prove `_gdn_tree_verify_kernel` (`BV=128`) is AIV FP32 compute-bound (69.7% vector utilization, only 2.06% GM→UB bandwidth), outperforming `BV=64` (33.3% SFU overhead from 2D `tl.where`) and matching native AscendC AIV. A fused AscendC MIX-core (1 AIC : 2 AIV) Tree-WY prototype was faster standalone yet regressed live due to scalar-loop stalls and BF16 Cube state drift, confirming pure-Triton AIV FP32 is superior in production. Shrinking budgets to *M* = 11, 12 slows down step time due to unaligned Cube tail tiles, while long-context (15K–45K), `Qwen3.6 + DFlash v1`, and `Qwen3-8B` studies confirm the GDN recurrence and small-step ceilings. Under `TREE_MODE=auto`, gated-off regimes match stock bit-exactly with 0.0% overhead and zero errors across 66.6M combined soak tokens.

Table 8: Controlled hardware roofline, tile-alignment, boundary, and soak ablations on Ascend 950DT.

| Ablation / Diagnostic | Measured Result | Causal Takeaway |
|---|---|---|
| `msprof op`: `BV=128` vs. `BV=64` (*B* = 1, *T* = 16) | 42.90 µs (69.7% vec, 2.06% BW) vs. 60.71 µs (33.3% SFU) | AIV FP32 compute-bound; `BV=128` avoids SFU stall |
| Native AscendC AIV vs. Triton (`BV=128`, 48L) | 2.095/7.174/12.540 ms vs. 1.75/5.424/9.472 ms (*B* = 1, 8, 16) | Pure Triton matches/beats hand-tuned native AIV |
| AscendC MIX-core (1 AIC:2 AIV) Tree-WY | 1.619 ms standalone; live 122.5 vs. 138.6 tok/s (*τ*: 4.35 vs. 4.78) | 80%–85% scalar loops + BF16 state drift hurt live |
| Tile alignment (*M* = 11, 12 vs. *M* = 16) | 35.64/36.30 ms (122.3 tok/s) vs. 34.28 ms (130.9 tok/s) | Non-16-aligned budgets trigger Cube tail-tile penalties |
| Long-ctx diagnostic (15K–45K, *n* = 4/len) | *τ* + 17.7%–20.0%; 106.5 vs. 116.0 (15K), 83.7 vs. 89.8 (45K) | Constant +9.2–9.4 ms GDN overhead outstrips 16L KV |
| Qwen3.6-27B + DFlash v1 (*b* = 16, *c* = 1, *n* = 20) | 87.0 vs. 90.1 tok/s (−3.4%, *τ* + 10.0%); step OH +13.9 → +6.0 ms | Independent-marginal drafter hits 48L GDN floor |
| `TREE_MODE=auto` parity & soak stability | 144.8 vs. 144.2 (*c* = 1); 392.5 vs. 391.4 (*c* = 4); 66.6M tok, 0 err | 0.0% fallback OH; 0 MB post-warmup HBM drift |

Figure 7: **(a)** `msprof op` GDN kernel hardware utilization contrasting `BV=128` Triton (42.9 µs, 69.7% AIV vector util) vs. `BV=64` (60.7 µs, 33.3% SFU), native AscendC AIV, and MIX-core Tree-WY (80%–85% scalar stalls). **(b)** 2D Breakeven Phase Diagram (∆*t*_step% vs. ∆*τ*%, Eq. (1)): the *y* = *x* diagonal cleanly separates live Tree-Win regimes from the `TREE_MODE=auto` fallback zone, with a dashed transition showing how GDN-free `DFlash2-16` + `CONF_GATE=0.85` moves GSM8K into the Tree-Win zone.

### 5.6 Breakeven Synthesis vs. Concurrent Ascend Tree Systems

Cross-checking our measurements against concurrent `vllm-ascend` MegaTree [25] ablations on Qwen3.8-27B (*B* = 1, `FULL_DECODE_ONLY`) confirms a sharp ∼15% *τ* breakeven threshold on 75%-GDN models. At `budget = 16, spec_len = 7`, MegaTree regresses GSM8K TPOT by +3.7%–8.6%, matching our high-acceptance GSM8K trend in Table 11, and reaches −16% to −20% TPOT only with a depth-15 parallel drafter (while `budget = 64` regresses even at +70% *τ*, independently confirming our *M* = 16 plateau sweet spot). Their sparse MoE DSv4-Flash tree run likewise regressed TPOT by +15.5%, matching our Qwen4-35B-A3B expert-fanout drop in Table 7. Our Muse Glimmer 1.5 30B results (Table 5) confirm this breakeven law directly in live serving, while `TREE_MODE=auto` guarantees zero regression outside the tree-win regime.

## 6 Discussion, Limitations, and Conclusion

We presented **PlateauTree**, a training-free, hardware-tile-aligned draft-tree speculative decoding engine in `vllm-ascend` (Model Runner V2) requiring zero vLLM scheduler changes. Across three 3:1 hybrid architectures—dense GDN+Full (`Qwen3.8-27B`), fine-grained MoE GDN+QSA+PLE (`Qwen4-35B-A3B`), and dense sliding-window/NoPE (`Muse Glimmer 1.5 30B`)—PlateauTree establishes three durable contributions for Ascend NPU serving:

1. **Static-Graph Tree Infrastructure:** Read-only Split-KV `FAV3`/`FIA` attention (supporting both global and *W* = 2048 sliding-window layers), single-launch accepted-only paged KV commit, single-`NPUGraph` multi-state commit, zero-rewind MTP drafting, and a single-launch 16 µs fused Triton Markov tree builder (Table 9).
2. **On-Chip GDN Tree Verification:** Our `BV=128` RecoverSSM kernel cuts 48-layer replay HBM by up to 63.8× vs. state snapshots, outperforms concurrent RECOVERSSM-TREE by 1.16×–1.31× with over 2× lower HBM, and saturates the AIV FP32 vector floor (Table 4 and Table 8).
3. **Verified `FULL_DECODE_ONLY` Speedups (*T* = 0 & *T* > 0) & Safe Gating:** On GDN-free **Muse Glimmer 1.5 30B + `DFlash2 (b=16)`**, PlateauTree wins across every tested workload, concurrency (*c* = 1–16), and temperature—up to +15.7% E2E throughput at *c* = 1 and +14.9% at *c* = 16 (1,306.6 tok/s) with preserved accuracy parity (Table 5). On 75%-GDN **Qwen3.8-27B + MTP-5**, it delivers up to +6.0% BF16 gains (Table 6), while `TREE_MODE=auto` ensures zero fallback overhead elsewhere (Table 3).

**Limitations.** Four hardware boundaries bound where static-graph draft trees deliver net speedups today (Table 3, Table 8, and Figure 7). On 75%-GDN hybrid models, the AIV FP32 recurrence floor caps FP8 gains and prevents *c* ≥ 2 or short-horizon `DFlash2-8` speedups; in `PIECEWISE` mode, 64 eager splitting boundaries further inflate base latency and amplify tree overhead on 75%-GDN models (whereas GDN-free Muse Glimmer still wins +15.4% in `PIECEWISE`, Table 3). On fine-grained 256-expert MoEs, 2.3× expert fanout collapses the short-context plateau. On small pure-attention models (`Qwen3-8B`), short step times cannot amortize fixed Split-KV and host costs.

**Future Work.** Our next steps focus on two upstream directions: (1) integrating PlateauTree’s Split-KV `FAV3` (including *W* = 2048 sliding window), single-`NPUGraph` commit, fused Triton tree builder, two-path *T* = 0/*T* > 0 sampler, and `BV=128` GDN verifier with upstream `async_scheduling` and custom-mask `FAV3`; and (2) calibrating PlateauTree across Ascend 910-series cards via our drop-in `FIA` backend (`TREE_USE_FAV3=0`) and future FP8 Muse Glimmer checkpoints.

## References

- [1] Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In *Proceedings of the 40th International Conference on Machine Learning (ICML)*, 2023.
- [2] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling. *arXiv preprint arXiv:2302.01318*, 2023.
- [3] Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, et al. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*, 2024.
- [4] Zhuoming Chen, Avner May, Ruslan Svirschevski, Yuhsun Huang, Max Ryabinin, Zhihao Jia, and Beidi Chen. Sequoia: Scalable, robust, and hardware-aware speculative decoding. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.
- [5] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-2: Faster inference of language models with dynamic draft trees. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2024.
- [6] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated delta networks: Improving Mamba2 with delta rule. In *International Conference on Learning Representations (ICLR)*, 2025.
- [7] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In *Proceedings of the 41st International Conference on Machine Learning (ICML)*, 2024.
- [8] Jikai Wang, Yi Su, Juntao Li, Qingrong Xia, Zi Ye, Xinyu Duan, Zhefeng Wang, and Min Zhang. OPT-Tree: Speculative decoding with adaptive draft tree structure. *arXiv preprint arXiv:2406.17276*, 2024.
- [9] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE: Speculative sampling requires rethinking feature uncertainty. In *Proceedings of the 41st International Conference on Machine Learning (ICML)*, 2024.
- [10] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. *arXiv preprint arXiv:2503.01840*, 2025.
- [11] Shuai Zhang, Huachuan Qiu, Hongliang He, and Yong Dai. Cost-aware diffusion draft trees for speculative decoding. *arXiv preprint arXiv:2606.01813*, 2026.
- [12] Jihao Zhao, Qianyu Jiang, Shuaishuai Zu, Pengfei Li, Guanghuan Fang, Ben Feng, Biao Qin, Zhibin Wang, and Baochuan Yang. TreeSpark: Learning to draft the trees you verify for speculative decoding. *arXiv preprint arXiv:2610.20175*, 2026.
- [13] Haoyu Huang, Jialiang Kang, Linlin Yang, Xiao Yang, and Baochang Zhang. Multi-future drafting: Mixture block drafters for tree-verified speculative decoding. *arXiv preprint arXiv:2611.13017*, 2026.
- [14] Yongzhe Wang, Fengxiang Bie, Yiyang Guo, Ziyan Chen, Cheng Luo, Zunhai Su, Xiaoxia Wu, Tianyi Zhang, Shuaiwen Leon Song, and Zhongzhu Zhou. Arbora: Candidate-aware mixture of speculators for block diffusion drafters. *arXiv preprint arXiv:2611.38735*, 2026.
- [15] Yuhao Shen, Jianuo Huang, Yi Zhang, Yang Xu, Hao Yu, Xin Wang, Yucheng Li, Huiqiang Jiang, Xi Lin, Di Liu, Jun Zhang, Tianyu Liu, Bo Zheng, Dayiheng Liu, Jianwei Zhang, and Cong Wang. DMTP: A better first token for block drafting via MTP. *arXiv preprint arXiv:2611.37561*, 2026.
- [16] Ranajoy Sadhukhan, Jian Chen, Zhuoming Chen, Vashisth Tiwari, Ruihang Lai, Jinyuan Shi, Ian En-Hsu Yen, Avner May, Tianqi Chen, and Beidi Chen. Magicdec: Breaking the latency-throughput tradeoff for long context generation with speculative decoding. *arXiv preprint arXiv:2408.11049*, 2024.
- [17] Ranran Haoran Zhang, Soumik Dey, Ashirbad Mishra, Hansi Wu, Binbin Li, and Rui Zhang. Correctness forensics for batch speculative decoding: Diagnosing the ragged tensor problem. *arXiv preprint arXiv:2510.22876*, 2025. Originally circulated as *Batch Speculative Decoding Done Right*.
- [18] Tianyu Liu, Yuhao Shen, Rui Cen, Junhan Shi, Jiebin Zhang, Guangshuo Qin, Hong Liu, Song Liu, Guanghua Yu, and Jianchen Zhu. D-cut: Adaptive verification depth pruning for batched speculative decoding. *arXiv preprint arXiv:2607.14647*, 2026.
- [19] Lifu Wang and Pan Zhou. SMART: When is it actually worth expanding a speculative tree? *arXiv preprint arXiv:2604.09731*, 2026.
- [20] Hadi Fares, Mayssa Hajj Hassan, Ali Salman, and Ammar Mohanna. FACT: Fixed-budget allocation and cross-step training for speculative decoding. *arXiv preprint arXiv:2611.23463*, 2026.
- [21] Selin Yildirim, Ali Zeyrek, and Deming Chen. SpecSearch: Towards hardware-aware efficient speculative decoding. *arXiv preprint arXiv:2611.22296*, 2026.
- [22] Zhe Dong, Guanyu Cai, and Jiliang Wang. LOON: Efficient self-speculative decoding for looped language models on mobile NPUs. *arXiv preprint arXiv:2612.05572*, 2026.
- [23] Sungwon Woo and Seyeon Kim. Tree speculative decoding with in-call KV repair on a commercial static-graph NPU. *arXiv preprint arXiv:2611.35587*, 2026.
- [24] Chang Han, Yijie Hu, and Jingling Liu. EAGLE-Pangu: Accelerator-safe tree speculative decoding on Ascend NPUs. *arXiv preprint arXiv:2603.08088*, 2026.
- [25] vLLM-Ascend Contributors. Tree speculative decoding on vLLM-Ascend (MegaTree). GitHub RFC `vllm-project/vllm-ascend#18797` and PR `#23324`, 2026.
- [26] Changxu Liu and Zhaogeng Li. Adapting tree-structured speculative decoding to DeepSeek-V4 for efficient inference. *arXiv preprint arXiv:2609.24698*, 2026.
- [27] Yangchao Wu, Zongyue Qin, Alex Wong, and Stefano Soatto. STree: Speculative tree decoding for hybrid state-space models. *arXiv preprint arXiv:2505.14969*, 2025.
- [28] vLLM-Ascend Contributors. RecoverSSM state recovery for speculative decoding on Ascend. GitHub RFC `vllm-project/vllm-ascend#19733` and `vllm-project/vllm#63045`, 2026.
- [29] Haiyu Wang, Sai Qian Zhang, and Steven Li. LinearSpec: Drafting from the target’s memory for long-context speculative decoding in hybrid vision-language models. *arXiv preprint arXiv:2612.02985*, 2026.
- [30] Sneha Murthy Ghantasala. TreeWY: Speculative verification for gated deltanet hybrids. *arXiv preprint arXiv:2608.20961*, 2026.
- [31] Zhibin Wang, Xuying Han, Zhaohua Yang, Fuliang Liu, Xue Li, Rong Gu, Sheng Zhong, and Chen Tian. SpecLA: Efficient speculative decoding for linear-attention models. *arXiv preprint arXiv:2607.16673*, 2026.
- [32] Li Wang, Yi Su, Xiabao Wu, Chiran You, Yongchao Liu, Zhan Qiu, Juelu Zhang, Jiajun Zheng, Fangxin Liu, Jie Zhang, Chen Tian, and Chengying Huan. Twig: Parallel and memory-efficient tree speculative decoding for hybrid-attention LLMs. In *IEEE International Symposium on High-Performance Computer Architecture (HPCA)*, 2027. arXiv:2608.01651.

## A Extended Operator Breakdown and Boundary Sweeps

This appendix collects the per-operator in-graph latency breakdown (summarized visually in Figures 3 and 6) and the full secondary negative-result sweeps whose headline conclusions appear in Table 3 and Figure 7.

### A.1 In-Graph Operator Timings

Table 9: Measured in-graph Ascend 950DT operator timings (Qwen3.8-27B, TP=1, BF16, *B* = 1, *M* = 16; plus fused Triton tree builder on Muse Glimmer 1.5 30B).

| Component | Layers | In-Graph Latency | Key Property |
|---|---|---|---|
| `fused_tree_attn_merge` (Split-KV) | 16 | 0.104 ms | Zero rejected KV writes; `FAV3` prefix (0.719 ms / 52L Glimmer) |
| `gdn_tree_conv1d` (`BLOCK_D=512`) | 48 | 0.394 ms | Zero-sync `clear_conv_compacted` |
| `_gdn_tree_verify_kernel` (`BV=128`) | 48 | 1.75–1.86 ms | 0.079 vs. 2.25 GB alloc (28.5×; 63.8× active); matches AscendC AIV |
| `commit_all` (single `NPUGraph`) | 64 | 0.323 ms | 0.49 ms w/ glue; down from 1.46 ms eager (0.012 ms 52L KV commit) |
| All-5-pass *B* = 1 `NPUGraph` MTP drafter | 1 MTP | 6.56 ms | Down from 8.10 ms; 0 D2H syncs in-graph |
| `_fused_dflash2_comb3_kernel` (Triton) | Draft | 0.016 ms | Down from 0.190 ms (∼122 PyTorch ops); 11.9× faster, 40/40 exact |

### A.2 Short-Horizon Parallel Drafter Sweep (`Qwen3.8-27B + DFlash2 b=8`)

Table 10: Live `FULL_DECODE_ONLY` head-to-head on matched Qwen3.8-27B + DFlash2 (`block_size=8`, Ascend 950DT, TP=1, BF16, greedy *T* = 0).

| Benchmark | Method | *τ* (∆) | TPOT | tok/s | Acc | Notes |
|---|---|---|---|---|---|---|
| MathVista *c* = 1 (*n* = 14, 2048 tok) | Stock Linear DFlash2 (*M* = 8) | 4.01 | 6.20 ms | 140.6 | 0.714 | Native AscendC GDN |
| MathVista *c* = 1 (*n* = 14, 2048 tok) | PlateauTree Static Comb-16 (*M* = 16) | 4.68 (+16.7%) | 7.20 ms | 127.2 | 0.714 | Zero-sync in-graph |
| MathVista *c* = 1 (*n* = 14, 2048 tok) | **PlateauTree Dynamic Markov Comb-16** | 5.13 (+27.9%) | 6.80–6.90 ms | 134.8–137.9 | 0.714 | Within 1.9% of stock |
| GPQA Diamond *c* = 1 (*n* = 15, 2048 tok) | Stock Linear DFlash2 (*M* = 8) | 4.17 | 6.57 ms | 148.8 | — | Native AscendC GDN |
| GPQA Diamond *c* = 1 (*n* = 15, 2048 tok) | **PlateauTree Dynamic Markov Comb-16** | 5.16 (+23.7%) | 7.41 ms | 134.8 | — | +0.45 *τ* over static (4.71) |
| MathVista *c* = 4 (*n* = 18, 512 tok) | Stock Linear DFlash2 (*M* = 32) | 4.33 | 7.6 ms | 420.7 | 0.556 | Native AscendC GDN |
| MathVista *c* = 4 (*n* = 18, 512 tok) | PlateauTree Comb-16 (pre-fix dev. builder) | 5.10 (+17.8%) | 12.1 ms | 296.1 | 0.214 | Isolated to batched device builder |
| MathVista *c* = 4 (*n* = 31, 512 tok) | PlateauTree Comb-16 (**post-fix parity**) | 5.25 (+19.3%) | 11.8 ms | 289.4 | 0.258 | Parity restored (vs. 0.226 stock); see Table 5 for *B* = 1..16 fused fix |

### A.3 Text-Only Depth-vs.-Breadth Boundary Sweep

Table 11: Live `FULL_DECODE_ONLY` text-only head-to-head (*c* = 1, *n* = 40, `max_tokens=1024`, greedy *T* = 0; plus GSM8K `thinking=on` *n* = 20, 2048 tok) on dense Qwen3.8-27B and MoE Qwen4-35B-A3B. E2E deltas within ±1% are labeled as breakeven ties.

| Model / Drafter | Benchmark | Stock Linear (*τ* / TPOT / tok/s) | Comb-16 (*τ* / TPOT / tok/s) | *τ* ∆ | E2E tok/s ∆ |
|---|---|---|---|---|---|
| Qwen3.8-27B + MTP-5 | GSM8K (*n* = 40, `acc=97.5%`) | 4.959 / 6.00 ms / **160.9** | 5.340 / 6.66 ms / 144.9 | +7.7% | −10.0% |
| Qwen3.8-27B + MTP-5 | HumanEval (*n* = 40) | 5.466 / 5.27 ms / **164.0** | 5.694 / 6.14 ms / 141.3 | +4.2% | −13.8% |
| Qwen3.8-27B + MTP-5 | MT-Bench (*n* = 40) | 3.505 / 8.83 ms / 110.2 | **4.042** / **8.34 ms** / 110.7 | +15.3% | +0.5% (tie; −5.5% TPOT) |
| Qwen3.8-27B + MTP-5 | GSM8K `think` (*n* = 20, 2048) | 4.029 / 7.51 ms / 123.6 | **4.616** / 7.42 ms / 124.1 | +14.6% | +0.4% (tie) |
| Qwen3.8-27B + DFlash2-8 | GSM8K (*n* = 40, `acc=97.5%`) | **6.209** / **4.34 ms** / **211.3** | 5.692 / 6.16 ms / 155.6 | −8.3% | −26.4% |
| Qwen3.8-27B + DFlash2-8 | HumanEval (*n* = 40) | **7.105** / **3.68 ms** / **214.0** | 5.840 / 5.85 ms / 151.7 | −17.8% | −29.1% |
| Qwen3.8-27B + DFlash2-8 | MT-Bench (*n* = 40) | 3.866 / 7.05 ms / **133.1** | **4.330** / 7.95 ms / 115.5 | +12.0% | −13.2% |
| Qwen3.8-27B + DFlash2-8 | GSM8K `think` (*n* = 20, 2048) | 4.756 / 5.45 ms / **162.4** | **4.995** / 6.99 ms / 132.5 | +5.0% | −18.4% |
| Qwen4-35B-A3B + MTP-5 | GSM8K (*n* = 40, 39/40 vs. 40/40) | 3.057 / 5.64 ms / **155.0** | **3.473** / 6.83 ms / 131.4 | +13.6% | −15.3% |
| Qwen4-35B-A3B + MTP-5 | HumanEval (*n* = 40, 5,893 tok exact) | 3.363 / 5.13 ms / **146.6** | **3.721** / 6.44 ms / 123.6 | +10.6% | −15.7% |
| Qwen4-35B-A3B + MTP-5 | MT-Bench (*n* = 40) | 2.205 / 7.04 ms / **116.3** | **2.575** / 8.46 ms / 100.5 | +16.8% | −13.6% |
