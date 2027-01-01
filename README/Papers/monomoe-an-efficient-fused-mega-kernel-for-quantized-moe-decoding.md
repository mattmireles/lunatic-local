# MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding

> **Paper metadata**
>
> - **Authors:** Yu Gong, Kailash Budhathoki, Taeho Kim, Haipeng Li, Ashish Khetan
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-08-19
> - **Identifier:** arXiv:2609.04244v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2609.04244v1)
> - **Ingest source:** `README/Papers/pdfs/monomoe-an-efficient-fused-mega-kernel-for-quantized-moe-decoding.pdf` ([PDF](https://arxiv.org/pdf/2609.04244v1))
> - **Source SHA-256:** `f559108857e46b41f41cf2b0ab93df8e768492c824da57cacc0ae7d4464de621`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2609.04244v1) — panel captions for Figure 4; HTML SHA-256 `3f7ba6da83c8a7bbbe835e9d0b103ff49377ab7152483c03fdfaf16e2fb87e73`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — E · Which operations keep useful traffic below the streaming rate?
- [Extracting a Bit More from Microscaling Formats](./extracting-a-bit-more-from-microscaling-formats.md) — Distinguish a format change from a kernel or runtime change.
- **Papers:** [Speculative Decoding for Mixture-of-Experts Models: Expert Bytes, Kernel Bandwidth and the Best Draft Length](./speculative-decoding-for-mixture-of-experts-models-expert-bytes-kernel-bandwidth.md) — cites this paper (arXiv:2609.04244)

---

# MONOMOE: AN EFFICIENT FUSED MEGA-KERNEL FOR QUANTIZED MOE DECODING

**Yu Gong**<sup>1</sup> **Kailash Budhathoki**<sup>1</sup> **Taeho Kim**<sup>1</sup> **Haipeng Li**<sup>1</sup> **Ashish Khetan**<sup>1</sup>

<sup>1</sup>Amazon AGI, Santa Clara, USA. Correspondence to: Yu Gong <ygkyle@amazon.com>.

## ABSTRACT

Mixture-of-Experts (MoE) layers increase model capacity without proportionally increasing arithmetic, but their sparse expert computation is difficult to execute efficiently during autoregressive decode. Existing grouped and batched GEMMs are token-major: they construct expert-local token tiles and obtain parallelism from the token dimension. When few tokens reach each expert, this organization incurs tile padding and preprocessing, launches short-lived grids that underutilize memory bandwidth, and exposes quantization, activation, and reduction as separate stages. We present MonoMoE, a weight-major persistent megakernel for block-wise quantized MoE decode. MonoMoE places the complete decode-step token tile on the fine-grained tensor-core N dimension and partitions CTAs over expert-weight tiles, eliminating expert-local token materialization and reducing padded arithmetic. A persistent grid fuses routing, top-k selection, quantization, both expert projections, activation, and reduction in one launch; warp specialization and readiness flags overlap auxiliary work with the dominant expert-weight stream. MonoMoE is integrated with vLLM and supports multiple model shapes through generated kernel specializations and offline schedule tuning. On NVIDIA H200 GPUs, MonoMoE accelerates the complete routed-MoE operator by up to 1.54× over vLLM Triton Grouped GEMM, is 2.20–3.84× faster than FlashMoE-FP8 adaptation across various models and batch sizes, and reduces end-to-end time per output token by up to 18.7% across the evaluated FP8 models, while preserving task accuracy. The MonoMoE implementation and supporting artifacts are open source and available in the FlashInfer repository.

## 1 INTRODUCTION

Mixture-of-Experts (MoE) models scale capacity by replacing each dense feed-forward network (FFN) with a set of sparsely activated experts, only a few of which process each token (Shazeer et al., 2017; Lepikhin et al., 2021; Fedus et al., 2022; Du et al., 2022; Jiang et al., 2024). This design increases model quality and robustness without proportionally increasing per-token arithmetic. Sparse activation, however, does not make decode cheap: in our vLLM measurements (Kwon et al., 2023), routed MoE layers account for up to 40% of end-to-end decoding latency. Each decode step performs little computation per selected expert, yet must fetch the corresponding expert weights from HBM, making expert execution memory-bound despite its modest FLOP count. Quantized weights and activations reduce this traffic (Micikevicius et al., 2022; Xiao et al., 2023), but routing, activation quantization, and scale handling remain exposed on the critical path.

Current GPU MoE kernels commonly express expert computation as grouped or batched GEMM (He et al., 2021; Hwang et al., 2023; Rajbhandari et al., 2022; Gale et al., 2023). These implementations are fundamentally token-major: routed tokens form the GEMM M dimension, and work is partitioned into expert-local token and output tiles. This organization is effective for training, prefill, and large-batch serving, where each expert receives enough tokens to fill its tiles and expose sufficient parallelism. Decode presents the opposite regime. A small number of tokens is distributed across many experts, leaving token tiles largely empty and requiring the runtime to construct expert-local work lists for short, low-concurrency grids. Moreover, the MoE forward pass is divided into separate routing, quantization, gate/up projection, activation, down-projection, and reduction kernels. Each kernel boundary interrupts the expert-weight stream and exposes auxiliary work that could otherwise be overlapped with weight movement.

Kernel fusion reduces launch overhead but does not essentially address the limitations of token-major scheduling. FlashMoE (Aimuyo et al., 2025), for example, fuses dispatch, expert computation, and reduction into a single persistent kernel — but it still breaks activations into expert-local tiles and pulls its parallelism from the token dimension. When token counts are low, i.e., as during decoding, those tiles end up underfilled, and activations still have to be written out on the critical path. On top of that, FlashMoE’s fixed SM scheduling budget flat-out refuses to run certain wide-model or higher-token configurations. So while FlashMoE does a better job overlapping stages and hiding communication costs, it still inherits the same token-major scheduling assumptions that make decode efficiency hard in the first place.

Our profiling puts numbers to this inefficiency. For a single Qwen3.5-35B-A3B-FP8 layer at batch size one on an H200, vLLM spends 23.0 µs in the two expert GEMMs – yet these kernels sustain only 17–22% of peak DRAM bandwidth. Routing, quantization, activation, and reduction add a comparable amount of low-bandwidth work on the same critical path. Across decode token counts from one to eight, our entitlement analysis shows that closing kernel-boundary gaps and recovering memory throughput can cut inter-token latency by 32–36%. The expert-weight traffic itself is unavoidable — but repeatedly interrupting that traffic and serializing auxiliary work around it does not have to be.

We build MonoMoE guided by a different principle. MonoMoE is weight-major: it partitions expert weights into output-row stripes and places the complete decode-step token tile on the tensor core’s fine-grained N dimension. Parallelism now comes from the weight matrices rather than from expert-local token blocks, so the GPU has useful work even when an expert receives only one or two tokens. This mapping removes off-chip token sorting and activation dispatch, reduces padded tensor-core work, and keeps the original token tile and compact routing state on chip.

MonoMoE realizes this mapping as one persistent CUDA kernel. A fixed resident grid iterates across selected experts while fusing router-logit computation, top-k selection, activation quantization, gate/up projection, nonlinear activation, down projection and reduction. Static warp specialization keeps tensor-core math separate from asynchronous data movement, and fine-grained readiness flags connect producers to consumers without launch boundaries or grid-wide phase barriers. The net effect is that expert weights stay in flight while input preparation and epilogues run in the overlap windows this creates. From there, generated kernel specializations and offline tuning adapt the same dataflow to different model shapes, tensor-parallel degrees, and routing policies.

We integrate MonoMoE into vLLM (Kwon et al., 2023) and evaluate four block-wise FP8 MoE configurations on H200 GPUs. Over the same routed-MoE operator, MonoMoE is up to 1.54× faster than vLLM Triton Grouped GEMM. Compared with the FlashMoE-FP8 adaptation, it is 2.20–3.84× faster across various models and batch sizes. Unlike FlashMoE, MonoMoE executes every evaluated serving configuration without a fixed expert-plus-dispatch SM-capacity limit. In end-to-end serving, MonoMoE reduces mean time per output token by 9.9–18.7% on Qwen3.5-35B, 9.1–11.5% on Qwen3.5-122B, and 2.9–16.7% on GLM-5.2. DeepSeek-V3.1’s eight-way tensor-parallel path dilutes the local-kernel gain: TPOT ranges from a 1.2% regression to a 3.7% reduction, while aggregate output throughput improves by up to 31.8%. GSM8K and HumanEval scores remain within the reported uncertainty whenever MonoMoE’s mean is below the baseline.

In summary, we make three contributions:

- We characterize why token-major MoE execution is inefficient during low-token decode and quantify the latency available from removing kernel boundaries and recovering memory throughput.

- We introduce a weight-major MoE decomposition and a persistent kernel that fuses the complete quantized routed path while overlapping auxiliary work with expert-weight movement.

- We integrate generated shape specialization and offline schedule tuning into vLLM, and demonstrate kernel-level and end-to-end gains across multiple model shapes and tensor-parallel configurations without degrading task accuracy.

## 2 BOTTLENECK ANALYSIS & RELATED WORK

We begin with a conservative entitlement analysis that quantifies the optimization opportunity in MoE decode. The analysis estimates how much latency is recoverable from the multi-kernel baseline, distinguishes losses due to throughput gap from kernel boundary, and identifies the batch-size regime in which the opportunity is largest. We then trace this opportunity to the structural limitations of token-major execution. Together, these findings motivate the weight-major persistent design of MonoMoE in Section 3.

### 2.1 Entitlement: Quantifying the MonoMoe Kernel Opportunity

Under vLLM with torch.compile and CUDA graphs, a single MoE layer’s routed path executes as several independently launched kernels spanning input quantization, routing, expert projections, activation, and reduction. For this analysis, we define a monokernel as an idealized single persistent kernel that covers the same routed-MoE operator boundary and performs exactly the same computation as this baseline. It differs only how and when that work is scheduled on the GPU, not what is computed. We decompose the recoverable latency into two additive, non-overlapping terms:

$$E_{\text{total}} = E_{\text{boundary}} + E_{\text{throughput}}. \tag{1}$$

_Figure 1._ Kernel timeline for one MoE layer during decode at BS=1 (Qwen3.5-35B-A3B-FP8, H200, vLLM with Triton fused moe under torch.compile and CUDA graphs). The two weight-streaming GEMMs dominate wall-clock time yet sustain only 17–22% of peak DRAM bandwidth, while all auxiliary kernels operate below 1% and are fully hideable under a continuous weight stream. The shared-expert gate executes on a concurrent stream, entirely overlapped with the gate+up projection.

**E_boundary: inter-kernel idle time.** E_boundary is the measured GPU-idle time between consecutive kernel launches within each layer’s MoE block—time during which no SM executes useful work:

$$E_{\text{boundary}} = \sum_{l=1}^{L} \sum_{i \in \text{block}_l} \max\left(0, t^{(i+1)}_{\text{start}} - t^{(i)}_{\text{end}}\right), \tag{2}$$

where L is the number of decoder layers and block_l is the contiguous span of kernels launched in layer l’s MoE forward pass, identified via nsys profiling under CUDA-graph replay. Despite CUDA-graph capture eliminating host-side launch overhead, the GPU still observes measurable idle intervals at kernel boundaries: each kernel’s final warps must drain before the next kernel’s warps begin filling the SMs, creating brief periods of partial or zero SM occupancy that accumulate across the several launches per layer. Under CUDA graphs, these gaps are small relative to total kernel runtime. The dominant opportunity lies within the kernels themselves – the bulk of recoverable latency comes from bandwidth underutilization, which is captured by our second term.

**E_throughput: bandwidth recovery within kernels.** E_throughput is the latency recovered by raising sustained HBM bandwidth from the baseline’s achieved level to the monokernel’s steady-state rate. A persistent kernel that never tears down its memory pipeline sustains higher bandwidth than a sequence of short-lived launches, each of which independently pays startup and drain transients. Formally:

$$E_{\text{throughput}} = \max\left(0, T_{\text{baseline}} - T_{\text{mono}}\right), \tag{3}$$

where T_baseline is the sum of kernel-active durations within the MoE blocks (excluding inter-kernel gaps, which belong to E_boundary). T_mono is the monokernel’s estimated execution time. Because decode is memory-bound, the critical path is routing followed by weight streaming — remaining work (quantization, top-k selection, activation, and reduction) largely overlaps with weight loading:

$$T_{\text{mono}} = T_{\text{routing}} + \frac{W}{\mathrm{BW}_{\text{mono}}}, \tag{4}$$

where W is the total expert weight bytes streamed per decode step (determined by the number of unique experts among E experts activated across L layers):

$$W = L \times U(E, K, B) \times (H \times 2I + I \times H) \times b, \tag{5}$$

with U(E, K, B) = E × (1 − (1 − K/E)<sup>B</sup>) the expected number of unique experts activated per layer under uniform routing of B tokens (B is also the batch size during decode), K the top-K routing parameter, H the hidden dimension, I the per-expert intermediate size, and b = 1 byte (FP8). We estimate the monokernel’s sustained bandwidth during weight streaming conservatively:

$$\mathrm{BW}_{\text{mono}} = \min\left(\beta_{\text{target}} \times \mathrm{BW}_{\text{peak}},\ \mathrm{BW}_{\text{baseline}} \times \alpha_{\max}\right), \tag{6}$$

with β_target = 0.8 (the empirical ceiling for sustained streaming on Hopper, reflecting irreducible losses from DRAM refresh, controller overhead, and access-pattern inefficiencies), and α_max = 1.5 (a conservative cap on improvement over baseline through persistent residency and continuous pipelining). At low batch size, α_max binds because the baseline operates far below the hardware ceiling; at high batch size, β_target binds because the baseline already approaches saturation.

**Measured entitlement.** Table 1 reports the entitlement for Qwen3.5-35B-A3B-FP8 (256 experts, top-8) on a single H200 (4.8 TB/s peak HBM3e) at 1600 input and 600 output. At B=1–8, the monokernel can recover 32–36% of inter-token latency. At B=32 only 8% remains—the baseline GEMMs already sustain ∼67% of peak. These results identify **small-batch decode** as the regime with the greatest remaining optimization headroom and thus the primary target for improved kernel execution.

_Table 1._ Monokernel entitlement for Qwen3.5-35B-A3B-FP8 (E=256, top-k=8) on H200, serving with vLLM (1600 input, 600 output tokens). BW(%) is the achieved fraction of peak HBM bandwidth in the baseline fused moe triton kernel.

| BS | ITL (ms) | BW (%) | E<sub>bnd</sub> (ms) | E<sub>thr</sub> (ms) | %ITL |
|---|---|---|---|---|---|
| 1 | 4.32 | 20.0 | 0.24 | 1.14 | 31.9 |
| 4 | 5.07 | 46.1 | 0.39 | 1.41 | 35.5 |
| 8 | 6.45 | 62.8 | 0.20 | 1.90 | 32.7 |
| 16 | 8.55 | 60.1 | 0.34 | 1.10 | 16.8 |
| 32 | 10.85 | 66.9 | 0.26 | 0.62 | 8.0 |

Figure 1 decomposes one MoE layer execution at B=1. The two fused moe GEMMs (gate+up: 15.8 µs; down: 7.2 µs) sustain only ≤ 22% of peak DRAM bandwidth despite dominating layer time. The remaining ∼28 µs of auxiliary kernels consume near-zero bandwidth and are fully hideable under a continuous weight stream. The opportunity is twofold: inter-kernel gaps contribute E_boundary, while the low sustained bandwidth of the short-lived GEMMs contributes E_throughput.

### 2.2 Sources of the Deficit

The entitlement gap above originates from a common design choice in standard MoE kernels: they are token-major (He et al., 2021; Hwang et al., 2023; Gale et al., 2023). For each expert, routed tokens form the GEMM M dimension, which is partitioned into BLOCK M-row tiles; the output dimension is partitioned independently into BLOCK N-column tiles. Grouped GEMM flattens the expert-local M tiles into one work list, whereas batched (3D) GEMM retains an explicit expert dimension and masks each expert by its token count. Both designs derive a major source of parallelism from the token axis: with many tokens, they expose enough M tiles to occupy the GPU, and the flattened grouped schedule additionally smooths imbalance across experts. Decode provides the opposite regime, exposing three costs that this decomposition poorly amortizes.

#### 2.2.1 Token Preprocessing Overhead

Constructing a token-major GEMM requires converting the token – expert assignments into expert-local rows. If expert e receives B_e tokens, its scheduled row count is rounded to the M-tile granularity, giving

$$M_{\text{sched}} = \sum_{e \in \mathcal{A}} \left\lceil \frac{B_e}{\mathrm{BLOCK}_M} \right\rceil \times \mathrm{BLOCK}_M, \tag{7}$$

where A is the set of active experts. In decode, B_e is commonly much smaller than BLOCK M, so most scheduled row positions are padding. This padding is universal to the token-major decomposition, but its materialization depends on the implementation.

The routing distribution affects the two layouts differently. Let R = Bk denote the number of routed token – expert pairs for routing fanout k. For grouped GEMM, flattening mitigates load imbalance across CTAs, but padding is maximized when the pairs are dispersed across as many experts as possible. In the decode regime where R ≤ E, the worst case assigns one pair to each of R experts, yielding M_sched = R · BLOCK M and a useful-row fraction of only 1/BLOCK M. For example, B = 8, k = 8, and BLOCK M = 16 produce 64 useful rows among 1,024 scheduled rows, or 93.75% padding. Batched GEMM suffers the opposite extreme: if all tokens select the same k experts, then M_cap = B while only k of the E expert slices contain data. Its useful-row fraction is therefore k/E—3.125% for E = 256 and k = 8—even before any additional tile-alignment padding.

As illustrated in Figure 3, Grouped GEMM materializes sorted token ids and one expert id per M block. Padded entries are invalid indices, so the GEMM gathers valid rows directly from the original activation tensor and masks the unused lanes; it does not copy a dense padded activation matrix. DeepGEMM’s contiguous grouped path instead permutes the quantized token features into an expert-contiguous [M_sched, H] buffer and records the expert assignment through m_indices. Batched (3D) GEMM similarly dispatches real token features into an expert-major tensor [E, M_cap, H], where M_cap is the per-expert capacity, and masks rows beyond each expert’s token count. The latter two paths therefore incur a feature-sized HBM round trip, while the Triton path incurs a smaller metadata round trip and irregular activation gathers. All three expose token preprocessing before the expert-weight stream and waste tensor-core lanes on padded M rows.

#### 2.2.2 Low Effective Memory Throughput

Although decode is dominated by weight movement, token-major GEMMs do not sustain peak HBM bandwidth in this regime. For an expert projection with output width O, the number of output tiles is

$$T = \sum_{e \in \mathcal{A}} \left\lceil \frac{B_e}{\mathrm{BLOCK}_M} \right\rceil \times \left\lceil \frac{O}{\mathrm{BLOCK}_N} \right\rceil. \tag{8}$$

Each CTA computes one (M-tile, N-tile) output tile and streams the corresponding expert-weight panel. A flattened or persistent tile scheduler can balance these CTA tasks across SMs, but the token-major tiling fixes how many such tasks are available. When each active expert contributes only one mostly empty M tile, the grid is determined primarily by the number of active experts and output-column tiles. The grid size can be too small or too short-lived to sustain enough outstanding HBM requests. This effect appears as a discontinuous weight-load stream. The comes from the repeated startup, expert lookup or descriptor selection, and teardown around short tile sequences. The batched GEMM approach pipelines these loads with TMA, but a short schedule still provides little steady-state interval between pipeline fill and drain. The grouped GEMM exhibits the analogous behavior through its tiled global-memory load pipeline. As batch size grows, more experts become active or experts acquire additional M tiles, increasing both grid-level concurrency and the duration over which weight requests remain in flight. This explains the throughput trend in Figure 4.

Staging further degrades the memory throughput. Quantization, token routing, expert projections, SiLU activation, and reduction all fire as separate kernels, with each kernel’s output written back to off-chip memory before the next one can pick it up. On top of that, each stage incurs a launch and a new fill-and-drain transient as blocks are scheduled for new kernels, issue their first data loads, and build enough in-flight memory requests to approach steady state. Conventional execution therefore repeatedly stops and restarts expert-weight streaming rather than maintaining it across the MoE layer.

_Figure 2._ Token-major grouped GEMM carves work from padded token and output tiles, then executes the two expert projections as separate stages. MonoMoE instead places tokens on the MMA’s small axis, carves its persistent grid along expert-weight tiles, and keeps routing state on chip across the fused projections.

_Figure 3._ Token-major preprocessing for grouped and batched GEMMs. Metadata-based grouped GEMM pads expert-local token-index lists, whereas contiguous grouped and batched layouts materialize expert-ordered token features. In all cases, the expert-local token dimension is rounded to the GEMM M-tile granularity.

#### 2.2.3 Untapped Latency-Hiding Opportunity

The ideal lower bound for an MoE layer in the decode regime is the time to determine the selected experts and fetch their weights; the remaining work should be overlapped with that dominant stream whenever dependencies permit. Figure 1 illustrates the gap in the baseline: at B=1, the two expert GEMMs spend 23.0 µs streaming weights, while the default stream also exposes roughly 23 µs of low-bandwidth auxiliary work, including quantization, top-k selection, activation, and reduction. The 3.4 µs routing kernel contributes to the routing lower bound, and the shared-expert gate is already hidden on a concurrent stream. The remaining auxiliary kernels consume little DRAM bandwidth, so they represent scheduling slack rather than unavoidable weight traffic.

Grouped and batched formulations leave this overlap largely unused because of the sequential kernel execution. This serialization is especially costly for block-wise quantized models, where activation quantization is small relative to the GEMM but visible when placed on the critical path. A fused design should instead keep the expert-weight stream live while issuing routing, quantization, activation, and epilogue work asynchronously around it. The goal is not to reduce unavoidable weight traffic, but to make observed layer latency approach the weight-fetch lower bound.

_Figure 4._ Grouped-GEMM DRAM throughput is limited by insufficient grid-level concurrency and memory-pipeline fill/drain transients.

(a) Achieved DRAM throughput and launched CTA count for grouped GEMM as batch size increases.

(b) Measured up-projection bandwidth trace of BS=1 up-projection kernel in Figure 1, showing that a short grouped-GEMM kernel spends most of its lifetime in fill and drain phases.

### 2.3 Existing Works

Most prior MoE systems and kernels are designed primarily for training, prefill, or throughput-oriented serving at large effective batch sizes (He et al., 2021; Hwang et al., 2023; Rajbhandari et al., 2022; Gale et al., 2023). In these regimes, many routed tokens reach each expert, so token-major tiles are well populated and the costs of dispatch, padding, and kernel boundaries are amortized. Consequently, the latency-sensitive autoregressive decode regime, in which each expert receives only a few tokens, remains comparatively underexplored.

Kernel fusion and IO-aware operator design have emerged as broader directions for GPU inference (Dao et al., 2022). ThunderKittens (Spector et al., 2024) provides tile-level abstractions for constructing asynchronous, persistent GPU pipelines, while KOG’s MI300X inference engine (Kog Team, 2026) executes an LLM through a single long-lived kernel. SonicMoE (Guo et al., 2025) applies related techniques to grouped GEMM through TMA-based movement, IO–compute overlap, and tile-aware token rounding. These techniques reduce padding and improve utilization when experts receive sufficiently many tokens, but they do not resolve how sparse MoE work should be decomposed when only a few tokens reach each expert. SonicMoE retains token-major expert tiles and executes the forward projections and aggregation as separate stages; when per-expert token counts fall below a tile, padding, short-lived grids, and off-chip intermediates remain.

FlashMoE (Aimuyo et al., 2025) and DeepGEMM’s Mega MoE (DeepGEMM Contributors, 2026) extend this trend to distributed MoE by consolidating dispatch, expert computation, and combine into a persistent kernel and overlapping communication with tensor-core execution. Nevertheless, their storage and scheduling remain token-major. FlashMoE packetizes selected token activations into expert-local communication buffers, while Mega MoE packs dispatched activations into expert-contiguous, BLOCK M-aligned pools and schedules (m-block, n-block) tasks. This organization is effective when many routed tokens provide enough blocks to fill the machine and amortize dispatch; in low-token decode, it retains activation materialization and exposes underfilled token tiles. MonoMoE targets this complementary regime with a weight-major persistent kernel: it consumes the original token tile, performs top-k selection on chip, places the complete token dimension on the MMA’s small axis, and partitions work over expert-weight tiles.

## 3 MONOMOE DESIGN

MonoMoE is designed around three bottlenecks identified in Section 2: token-axis preprocessing, limited bandwidth utilization from short-lived GEMM grids, and unexplored overlap between auxiliary work and the expert-weight stream. Therefore, we propose a weight-major decomposition: tokens occupy the small axis of each tensor-core operation, while the persistent grid is partitioned over expert-weight tiles. Rather than optimizing the conventional stages independently, MonoMoE executes the routed MoE layer as a single persistent megakernel for top-k inference on modern tensor-core GPUs. The kernel is parameterized by the per-step token count B, number of experts E, routing fanout top-k, hidden dimension H, and the gate/up/down projection shapes.

As shown in Figure 2, the layer is implemented as one global kernel with four logical stages: top-k/quantize, up-projection, down-projection, and reduce. Dependencies between stages are communicated through readiness flags: a consumer proceeds once its required producer output is available, without a separate kernel launch or a grid-wide phase barrier. This fine-grained handoff keeps the persistent grid active and allows independent work to advance as soon as its inputs are ready. The rest of this section describes how the kernel organizes tokens, persistent execution, and asynchronous overlap.

### 3.1 Weight-Major, Padding-Free Token Handling

As quantified in Section 2.2.1, token-major kernels round each active expert’s token rows to the M-tile granularity, underutilizing tensor-core lanes and introducing padded arithmetic. Modern GPU architectures, including Hopper and Blackwell, provide fine-grained tensor-core N shapes in multiples of eight (NVIDIA Corporation, 2022; NVI, 2025). This asymmetry motivates MonoMoE’s weight-major decomposition.

Rather than partitioning the grid over expert-local token blocks and output-column blocks, MonoMoE partitions it over expert-weight tiles: each CTA owns a stripe of output rows, streams the corresponding weight panels, and applies them to the complete generation-step token tile. The token dimension is therefore an operand dimension within each CTA rather than a source of CTA-level work. As illustrated in Figure 2, this mapping exposes parallelism from the large weight matrix even when an expert has too few tokens to form multiple M tiles.

To reduce this underutilization, MonoMoE adopts SwapAB by placing tokens on the small-N side of the MMA. Let X_e of shape B_e × D denote the compact activations selected for expert e, and let X̃_e of shape B × D denote an expert-masked view of the original token tile. For expert weight W_e of shape D × O, the conventional and weight-major formulations are

$$\begin{aligned}
Y_e &= X_e W_e : (M, N, K)_{\text{std}} = (B_e, O, D),\\
\widetilde{Y}_e^\top &= W_e^\top \widetilde{X}_e^\top : (M, N, K)_{\text{SwapAB}} = (O, B, D),
\end{aligned} \tag{9}$$

where D is the reduction dimension and O is the expert output width. SwapAB exchanges the logical operand roles and produces a transposed output layout; it does not launch a transpose kernel or move an additional tensor through global memory. For FP8, Hopper WGMMA supports N = 8, ..., 256 in multiples of eight, and Blackwell’s UMMA/tcgen05 path provides analogous small-N shapes. MonoMoE selects the smallest supported N that covers the step’s token count.

The finer N granularity also reduces padded arithmetic. Let N_hw(B) be the selected hardware N shape and let A be the active experts. Ignoring constant factors, the scheduled work for a projection with reduction width D and output width O is

$$\begin{aligned}
C_{\text{token}} &\propto \sum_{e \in \mathcal{A}} \left\lceil \frac{B_e}{\mathrm{BLOCK}_M} \right\rceil \mathrm{BLOCK}_M D O,\\
C_{\text{weight}} &\propto |\mathcal{A}|\, N_{\text{hw}}(B)\, D O.
\end{aligned} \tag{10}$$

At the smallest supported shape, N_hw = 8. Relative to the token-major BLOCK M = 16 baseline analyzed in Section 2.2.1, this halves the scheduled token-side tensor-core work for an active expert. More generally, MonoMoE selects among wider N shapes according to the decode-step token count. The computation savings depend on the routing distribution and are greatest when the selected N shape is smaller than the aggregate token-major M-tile footprint.

_Figure 5._ MonoMoE persistent-grid mapping. The kernel launches one CTA per SM, so the grid contains N_SM CTAs on a GPU with N_SM streaming multiprocessors. Each CTA contains 12 warps: eight compute warps that issue tensor-core work and four prefetch warps that drive asynchronous data movement. With 32 threads per warp, each CTA has 384 threads.

_Figure 6._ Example MonoMoE persistent schedule with three experts and six CTAs. During the up-projection, CTAs form three two-CTA expert groups: CTAs in the same group stream the same expert’s weights while computing disjoint output stripes. The groups then advance through experts in round-robin order. The down-projection uses a different grouping, with three CTAs per active expert, but follows the same pattern of expert-local weight streaming and stripe-wise output partitioning.

Finally, the original input remains a dense B × H tile. Tokens are neither sorted by expert nor dispatched into a capacity-padded [E, M, H] tensor. Each resident CTA loads the input tile on chip and uses compact routing metadata to select the token lanes relevant to its current expert. Unused MMA lanes are masked logically rather than materialized as padded token indices or activation rows, and experts with no assigned tokens are skipped entirely. Thus, padding-free refers to routed activation storage: MonoMoE eliminates the off-chip permutation or dispatch round trip while also reducing, though not always eliminating, unused tensor-core lanes.

### 3.2 Persistent Single-Launch Execution

Section 2.2.2 shows that short grouped-GEMM grids repeatedly pay memory-pipeline fill and drain costs. MonoMoE changes the execution granularity: a fixed set of resident CTAs stays active for the full MoE layer, and each CTA streams work from multiple experts across both projections. This turns many short weight streams into a smaller number of long-lived streams, giving the memory system enough time and outstanding requests to approach steady state.

**Persistent residency.** MonoMoE launches at most one CTA per SM, as illustrated in Figure 5. The one-CTA residency is enforced by a launch bound of one block together with an opt-in dynamic shared-memory allocation. The host launcher caps the grid size by the SM count and verifies the realized occupancy at runtime. This residency guarantee is important for in-kernel synchronization. Every CTA is scheduled concurrently, so a consumer can safely wait on a readiness flag while its producer continues to run. The kernel remains a standard CUDA launch rather than a cooperative launch, so it can still be captured by CUDA Graphs.

**Persistent expert streaming.** MonoMoE groups CTAs only as an intra-kernel scheduling mechanism, not as a 3D-GEMM-style expert-major activation layout or a distributed expert-parallel partition. The CTAs in one group jointly cover the output range of one expert, then advance through the expert list with a fixed stride equal to the number of groups. A CTA therefore processes a sequence of experts over its lifetime, instead of retiring after one expert tile. MonoMoE chooses the CTA group size independently for the up and down projections, allowing each GEMM to use a partition suited to its output shape. Readiness flags connect these schedules: a down-projection group proceeds once its required up-projection data has been published, without requiring both projections to share the same CTA grouping. Within each projection, the same CTA owns the same output stripe for every expert it visits, so the scale layout, accumulator layout, and shared-memory tiling remain stable across the loop. Section 3.3 describes how prefetching carries the weight pipeline across expert boundaries, so the next expert begins with warm buffers rather than a cold memory pipeline.

**Readiness-based handoff.** Within the persistent launch, producer-consumer ordering is enforced through readiness flags rather than phase-wide barriers. A producer publishes a flag after completing the data required by the next stage, and a consumer waits only for the flag associated with its input. Independent expert groups can therefore progress at different rates instead of synchronizing at a common boundary. After the down-projection, partial sums are accumulated with atomicAdd into a single output buffer, and the corresponding readiness state determines when the final reduction can consume the completed output. This mechanism preserves data dependencies without introducing grid-wide synchronization.

**Shared-memory reuse.** Persistence is only practical if the live state of the fused layer fits within the per-SM shared-memory budget. MonoMoE uses a lifetime-aware shared-memory layout in which buffers with disjoint lifetimes alias the same storage. The routing-window input tile, the up-projection weight tile, and the down-projection weight tile share one region because their lifetimes do not overlap; similarly, epilogue scratch buffers are collapsed into a single reusable region. This reuse keeps the persistent footprint small enough to maintain one CTA per SM at the target tile sizes.

### 3.3 Latency Hiding via Asynchronous Overlap

Asynchronous overlap turns the latency-hiding opportunity of Section 2.2.3 into a concrete schedule. Figure 2 provides the dataflow-level view: instead of separating token preparation and the two expert projections into independently launched stages, MonoMoE executes them within one persistent kernel. Since decode latency is lower-bounded by routing and expert-weight fetch, MonoMoE places the remaining work underneath the weight stream whenever dependencies allow. Accordingly, the persistent schedule overlaps routing, input quantization, matmul epilogues, and activation quantization for the next projection with data movement whenever their dependencies permit. This schedule uses dynamic warp specialization, as illustrated in Figure 7. Each CTA contains fixed groups of eight calculation warps and four prefetch/epilogue warps, but their work changes across pipeline phases: the calculation warps switch from routing and top-k selection to tensor-core GEMMs, while the prefetch warps alternate among asynchronous data movement, scale loading, and deferred epilogues. Thread indices define the warp groups, while the pipeline state determines their current roles.

Figure 7 shows this division over two experts. Input movement first overlaps routing and top-k selection. During each projection, the prefetch warps issue TMA requests several iterations ahead while the calc warps consume the current weight tile. After expert 0 finishes its up-projection, its activation and requantization execute concurrently with expert 1’s up-projection; the down-projection uses the same handoff for partial accumulation. The narrow yellow markers denote the issue of an asynchronous transfer rather than its full duration: the transfer remains in flight across the following compute interval. This organization leaves only work without a successor, such as the final weighted reduction, exposed at pipeline drain.

**Overlapping input fetch with router-logits computation.** The first overlap window appears before expert weights are selected. Router-logit computation requires only the small router weights, while the full input tile is consumed later by the expert projections. MonoMoE therefore streams the input tile into shared memory asynchronously while the calc warps compute router logits. The input HBM read, which would otherwise be a serial prologue, is hidden behind routing and the tile is resident by the time quantization begins.

_Figure 7._ MonoMoE schedule with dynamic warp specialization for a CTA traversing two experts. Labels use zero-based expert and tile indices; for example, e0t0 denotes the first tile of expert 0. The four prefetch warps issue TMA transfers (narrow yellow markers) for future input, weight, and partial-output tiles while the eight calculation warps execute routing, top-k, and the current GEMM (blue). Activation and requantization after the up-projection, and partial accumulation after the down-projection, are deferred to the prefetch warps and overlapped with the next expert’s GEMM. Only the final weighted reduction remains in the pipeline drain.

**Overlapping metadata preparation with input quantization.** After routing, one warp constructs the compact routing metadata while the remaining warps quantize the resident input tile in a strided partition. The quantized activation tile is single-buffered over the full reduction dimension, so the up-projection consumes it directly without alternating between quantization and compute. Together with the previous overlap, input loading, routing, top-k selection, metadata construction, and input quantization are removed from the serial critical path: input loading hides behind routing, and metadata construction hides behind quantization.

**Overlapping weight fetch with compute.** Each projection uses a pipelined producer/consumer loop. Prefetch warps fetch future weight tiles while calc warps consume the current tile. MonoMoE uses multi-stage lookahead: buffers are armed several iterations before use, keeping multiple HBM transfers in flight and giving each transfer multiple compute windows in which to complete. This depth keeps the weight-load pipeline populated across iterations, producing a continuous weight stream and allowing the kernel to sustain higher DRAM bandwidth. It is especially important in the decode regime, where each tensor-core instruction consumes many more operand bytes than it produces output elements, making iteration time sensitive to transfer latency and L2 contention. The same lookahead extends across expert boundaries. During the final iterations of one expert, the prefetch warps load the first tiles of the next expert, so the next expert begins with warm buffers rather than a cold memory pipeline. The down-projection uses the same schedule, advancing weight and activation prefetches in lockstep.

**Overlapping epilogues with the next expert.** Once the prefetch warps issue TMA requests, the Tensor Memory Accelerator carries out the transfers asynchronously, leaving these warps idle until the next prefetch point. MonoMoE uses this available interval to execute fused per-expert epilogues, moving them off the calc-warp critical path. For the up-projection, the gate and up outputs, activation nonlinearity, output-scale reduction, and cast to the down-projection input are performed in registers and shared memory with a single global store, replacing the store/reload/requantize sequence of a staged implementation. MonoMoE executes this epilogue on the prefetch warps during the first iterations of the next expert’s reduction loop. This hides the nonlinearity, special-function operations, reduction, and store behind the next expert’s matmuls. A small routing-weight cache, populated at the barrier that publishes the matmul output, avoids a per-token scan that would otherwise compete with calc-warp shared-memory accesses. The down-projection follows the same pattern: accumulation into the output buffer is deferred to the prefetch warps during the next expert’s first iteration. Only the final expert in a block’s sequence, which has no successor to hide behind, runs its epilogue inline.

### 3.4 Generic Kernel Interface and Shape-Specific Tuning

MonoMoE separates algorithmic generality from hardware-aware specialization. All generated kernels implement the same conceptual operator interface:

$$\mathrm{MonoMoE}_{E,H,N,B_{\max},s}(X, R, W_{\text{gu}}, W_{\text{down}}, S; B, k, p)$$

where X is the input token tile, R denotes the routing inputs, W_gu and W_down are the expert weights, S contains their block scales, p is the routing policy, and s is the selected schedule. A common kernel template implements routing, activation quantization, both expert projections, nonlinear activation, and weighted reduction. The token count B, routing fanout k, and routing policy p remain runtime parameters, whereas the per-GPU model shape (E, H, N, B_max) and schedule s are specialized at compile time; N denotes the local intermediate width after tensor-parallel sharding. Static dimensions allow the compiler to determine WGMMA loop bounds, TMA descriptors and shared-memory layouts precisely. These specializations are generated from a declarative shape table rather than handwritten: supporting a compatible model requires only registering its per-GPU shape and regenerating the kernel instances and dispatch entries, without changing the underlying MoE algorithm.

For each shape, MonoMoE precompiles schedules parameterized by (GRID, G_up, K_up, G_down, K_down, D_up, D_down). Here, GRID is the number of persistent CTAs; G_up and G_down are the numbers of CTAs that jointly process one expert in the two projections; K_up and K_down are the corresponding reduction-tile widths; and D_up and D_down are the weight-prefetch depths. The up and down group sizes and prefetch depths are selected independently, while readiness flags connect the two projection schedules. A configuration enumerator retains only candidates satisfying tensor-core divisibility, CTA-group compatibility, grid-residency, and shared-memory-capacity constraints. The candidates are then tuned offline: configurations that fail numerical validation are rejected, and the remainder are ranked by CUDA-Graph latency over the target token-count range and representative routing distributions. Serving selects the fixed configuration associated with the model shape and GPU through a generated dispatch table.

## 4 EVALUATION

### 4.1 Experimental Setup

**Hardware and software.** We implement MonoMoE in CUDA and integrate it into vLLM (Kwon et al., 2023). We evaluate on NVIDIA H200 GPUs (NVIDIA Corporation, 2024), each with 132 SMs, 141 GB of HBM3e, and 4.8 TB/s peak memory bandwidth. All MoE weights and activations use E4M3 FP8. Weights use 128 × 128 block scales, while input activations are quantized inside MonoMoE at 128-element granularity. Both MonoMoE and the baseline execute under vLLM’s CUDA-Graph decode path.

**Models and workload.** Table 2 covers four model configurations and substantially different per-GPU projection shapes. Here, H is the hidden dimension and N is the local expert intermediate width after TP sharding. All models have 256 routed experts and select eight experts per token. Qwen uses softmax routing; DeepSeek-V3.1 (DeepSeek-AI, 2024) and GLM-5.2 use sigmoid routing with expert-selection bias and a routed scaling factor of 2.5. The Qwen experiments use one GPU, while DeepSeek-V3.1 and GLM-5.2 use eight-way tensor parallelism (TP).

**Baselines.** Our first baseline is vLLM’s production Triton grouped-GEMM implementation (Kwon et al., 2023), fused moe, which we refer to as vLLM Grouped GEMM. It includes top-k routing, token alignment, activation quantization, the two grouped GEMMs, SwiGLU, requantization, and final reduction. Thus, the comparison covers the same operator boundary as MonoMoE rather than only the two expert projections. For a fair comparison, we use vLLM’s shape-specific configurations tuned for optimal fused moe performance. Batched 3D GEMM is primarily optimized for long-sequence prefill, where many tokens are assigned to each expert and the cost of constructing a padded expert-major tensor can be amortized over large GEMMs. Therefore, we use grouped GEMM as the baseline for our decode-focused evaluation. This choice also reflects current production practice: serving systems such as vLLM use the grouped-GEMM path for low-token MoE decode.

We also evaluate FlashMoE-FP8, an FP8 adaptation of FlashMoE’s persistent, token-major MoE kernel (Aimuyo et al., 2025), using the same per-GPU model shapes and routing policies. To isolate its kernel runtime, we disable FlashMoE’s token-dispatch and combine components, add FP8 quantization, and retain its routing and expert-computation stages. The reported FlashMoE-FP8 numbers therefore characterize this retained kernel path rather than the complete distributed dispatch-to-combine pipeline.

**MonoMoE configurations.** For each model shape, Table 2 reports the fixed configuration selected by offline tuning over the seven schedule parameters defined in Section 3.4. Every CTA has 384 threads, with eight calculation warps and four prefetch/epilogue warps.

**Metrics and methodology.** For isolated-kernel experiments, we generate FP8 expert weights, BF16 inputs, and router logits for B ∈ {1, 2, 4, 8}. Latency is averaged over 200 CUDA-Graph replays after 20 warmup iterations. For end-to-end performance evaluation, we use vLLM’s built-in fixed-shape Sonnet text workload (Kwon et al., 2023): 50 prompts with 1,600 input tokens, 200 generated tokens, and a 200-token shared prefix. Prefix caching is disabled, chunked prefill is enabled, and request concurrency is swept over {1, 2, 4, 8} with a fixed seed. We report mean time per output token (TPOT), which averages post-first-token generation latency per request. For numerical validation, we compare the FP8 kernel output against an FP32 implementation of the same operator on the same randomly generated inputs. We also run end-to-end vLLM decoding on downstream tasks and compare task accuracy with the Triton baseline.

_Table 2._ Evaluated block-wise FP8 model configurations and default MonoMoE schedules. Dimensions are per GPU; N is the local intermediate width after TP sharding. G_up and G_down are CTAs per expert, while D_up and D_down are weight-prefetch depths. All models use E=256 experts and top-k=8, and all CTAs use 384 threads.

| Model | TP | H | N | Routing | GRID | G<sub>up</sub> | K<sub>up</sub> | G<sub>down</sub> | K<sub>down</sub> | D<sub>up</sub> | D<sub>down</sub> |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-35B-A3B | 1 | 2048 | 512 | softmax | 128 | 8 | 256 | 8 | 256 | 4 | 2 |
| Qwen3.5-122B-A10B | 1 | 3072 | 1024 | softmax | 128 | 8 | 256 | 8 | 128 | 2 | 2 |
| GLM-5.2 | 8 | 6144 | 256 | sigmoid + bias | 128 | 2 | 256 | 16 | 128 | 2 | 2 |
| DeepSeek-V3.1 | 8 | 7168 | 256 | sigmoid + bias | 128 | 2 | 256 | 28 | 128 | 2 | 2 |

### 4.2 Kernel-Level Performance

Figure 8 summarizes the isolated-kernel measurements and normalizes each model and token-count group to MonoMoE’s latency. MonoMoE, vLLM Grouped GEMM and FlashMoE-FP8 cover the same complete routed-MoE operator. Across B ∈ {1, 2, 4, 8}, MonoMoE achieves speedups over vLLM Grouped GEMM of 1.17–1.54× on Qwen3.5-35B, 1.02–1.20× on Qwen3.5-122B, 1.05–1.19× on GLM-5.2, and 1.03–1.30× on DeepSeek-V3.1, using the tuned configurations reported in Table 2. The advantage is largest at the most latency-sensitive token counts and narrows as additional tokens give the token-major baseline more GEMM tiles over which to amortize dispatch and pipeline transients. On the same normalized scale, FlashMoE-FP8 incurs 2.36–2.72× MonoMoE’s latency on Qwen3.5-35B, 2.20–2.76× on Qwen3.5-122B, 2.55–3.22× on GLM-5.2, and 2.58–3.84× on DeepSeek-V3.1. FlashMoE-FP8 is therefore slower than MonoMoE at every evaluated point, by 2.20–3.84× overall.

**Matrix-level numerical accuracy.** To evaluate matrix-level numerical accuracy, we draw FP32 activation and expert-weight matrices from both a standard Gaussian distribution and a heavy-tailed Student-t distribution with three degrees of freedom. Each matrix is normalized to the same root-mean-square magnitude before applying the production BF16 and block-wise FP8 conversions, and routing assignments are held fixed across implementations. For each model shape and B ∈ {1, 2, 4, 8}, we compare MonoMoE and vLLM Grouped GEMM against the same FP32 reference. Across all evaluated distributions, model shapes, and token counts, cosine similarity remains at least 0.998.

### 4.3 Kernel Performance Analysis

The weight-major MonoMoE kernel directly addresses the three bottlenecks identified in Section 2: token-major preprocessing, low effective memory throughput, and exposed auxiliary work. For Qwen3.5-35B-A3B-FP8 at B ∈ {1, 2, 4, 8}, eliminating token-major padding and preprocessing removes 5.467, 5.335, 5.446, and 5.663 µs, corresponding to 26.7%, 24.0%, 17.3%, and 13.2% of the respective kernel latencies of 20.44, 22.27, 31.53, and 43.01 µs. We compute operator-level effective memory throughput for the Triton grouped-GEMM baseline as the execution-time-weighted mean of the per-kernel DRAM throughput. Across the same token counts, MonoMoE increases effective throughput from 10.62%, 19.36%, 30.78%, and 45.07% of peak to 21.20%, 37.51%, 49.06%, and 57.99%, corresponding to improvements of 2.00×, 1.94×, 1.59×, and 1.29×. MonoMoE further overlaps routing, quantization, activation, requantization, and partial accumulation with the expert-weight stream, reducing the auxiliary work exposed on the critical path. Collectively, these effects explain the kernel-level speedups in Figure 8 and map directly to the entitlement decomposition in Equation 1: single-launch execution eliminates inter-kernel boundary gaps, while continuous weight streaming and auxiliary-work overlap recover the throughput component. The diminishing gains with increasing B are consistent with Table 1, which identifies the low-token regime as the biggest opportunity.

### 4.4 End-to-End Serving

Figure 9 reports paired runs from the same benchmark invocation. At B ∈ {1, 2, 4, 8}, MonoMoE reduces TPOT relative to vLLM Grouped GEMM by 18.7%, 13.0%, 12.3%, and 9.9% on Qwen3.5-35B. The corresponding reductions are 11.5%, 10.7%, 10.7%, and 9.1% on Qwen3.5-122B, and 16.7%, 12.3%, 9.9%, and 2.9% on GLM-5.2. The decline is most pronounced for GLM-5.2 because its TP=8 serving path includes communication and non-MoE work that the local kernel does not reduce. On DeepSeek-V3.1, MonoMoE records TPOTs of 8.98, 10.00, 10.96, and 13.90 ms, compared with 10.3, 10.9, 11.5, and 14.4 ms for Grouped GEMM. These correspond to TPOT reductions of 12.8%, 8.3%, 4.7%, and 3.5%. Thus, communication and non-MoE work in the eight-way TP serving path increasingly dilute the local-kernel gain as concurrency grows.

MonoMoE outperforms FlashMoE-FP8 at every supported end-to-end point. For this comparison, FlashMoE-FP8 adds FP8 quantization to the original FlashMoE implementation while retaining its complete dispatch, expert-computation, and combine path. MonoMoE reduces TPOT by 35.1%, 35.5%, 28.9%, and 21.8% on Qwen3.5-35B; by 31.4%, 32.2%, and 24.0% on Qwen3.5-122B at B ∈ {1, 2, 4}; and by 20.0% and 19.6% on DeepSeek-V3.1 at B ∈ {1, 2}. FlashMoE-FP8 reports cap for Qwen3.5-122B at B = 8 and DeepSeek-V3.1 at B ∈ {4, 8}. FlashMoE-FP8 cannot be integrated into vLLM’s GLM-5.2 serving path, so no end-to-end result is available for that model.

_Figure 8._ Normalized isolated routed-MoE latency under synthetic routing. Each model and token-count group is normalized to MonoMoE at 1.0, with bars ordered as MonoMoE, vLLM Grouped GEMM, and FlashMoE-FP8. Labels report relative latency. Lower is better.

The cap labels reflect FlashMoE’s scheduling capacity rather than an out-of-memory condition or a general restriction on model size. FlashMoE reserves one CTA for its on-device scheduler and estimates the processor CTAs required for expert computation and token dispatch from the per-rank token count B and the model and routing parameters (H, N, E, k). Initialization fails when the scheduler and processor CTAs together exceed H200’s 132-SM budget; increasing the number of local experts, tokens per rank, or hidden width can therefore trigger the limit. MonoMoE instead repartitions a fixed persistent grid over expert-weight tiles through generated shape-specific schedules, allowing it to execute every evaluated model shape and token count.

### 4.5 End-to-End Accuracy

We evaluate deterministic end-to-end generation on GSM8K (Cobbe et al., 2021), a grade-school mathematical-reasoning benchmark (5-shot, flexible-extract exact match), and HumanEval (Chen et al., 2021), a Python code-generation benchmark (0-shot, pass@1). Table 3 reports the mean score and binomial standard error. We define accuracy loss as the Grouped GEMM mean minus the MonoMoE mean. A value of zero means that the two backends achieve the same score, while a negative value means that MonoMoE scores higher. Across all models and both tasks, MonoMoE preserves the serving accuracy of Grouped GEMM: whenever MonoMoE’s mean score is lower, the difference is smaller than the combined standard error, while all remaining results indicate parity or favor MonoMoE. Thus, replacing the baseline MoE path with MonoMoE introduces no measurable accuracy degradation through the complete serving stack.

_Table 3._ End-to-end downstream-task accuracy at batch size one, reported as mean ± binomial standard error. Accuracy loss is the difference in means, Grouped GEMM minus MonoMoE, so lower is better.

| Model | Task | Grouped G. | MonoMoE | Loss |
|---|---|---|---|---|
| Qwen3.5-35B | GSM8K | .750±.012 | .790±.011 | −.040 |
| | HumanEval | .890±.024 | .870±.026 | +.020 |
| Qwen3.5-122B | GSM8K | .868±.009 | .866±.009 | +.002 |
| | HumanEval | .854±.028 | .854±.028 | .000 |
| GLM-5.2 | GSM8K | .952±.006 | .948±.006 | +.004 |
| | HumanEval | .677±.037 | .720±.035 | −.043 |
| DeepSeek-V3.1 | GSM8K | .953±.006 | .959±.005 | −.006 |
| | HumanEval | .732±.035 | .768±.033 | −.037 |

## 5 DISCUSSION

### 5.1 Target Operating Regime

MonoMoE targets memory-bound autoregressive decode with a small number of concurrently processed tokens per GPU, denoted by B; this token count is distinct from the accumulated context length of a request. Its strongest regime is B ≤ 8, where the complete token tile fits the smallest fine-grained tensor-core N shape, while token-major grouped GEMM commonly allocates an underfilled M tile for each active expert. The baseline consequently exposes little token-axis parallelism, short-lived grids, and poorly amortized preprocessing. MonoMoE instead derives CTA-level parallelism from expert-weight tiles and keeps those CTAs resident across experts and projections.

_Figure 9._ Mean TPOT on the Sonnet workload across decode token counts. For these end-to-end results, FlashMoE-FP8 adds FP8 quantization to the original FlashMoE implementation while retaining dispatch and combine. Results are available for both Qwen models and the supported DeepSeek-V3.1 points. cap marks configurations rejected at initialization because FlashMoE’s estimated expert-plus-dispatch processor count exceeds the fixed 132-SM budget on H200. MonoMoE executes all shown shapes with tuned configurations. FlashMoE-FP8 cannot be integrated into vLLM’s GLM-5.2 serving path, so the GLM-5.2 panel compares MonoMoE only with vLLM Grouped GEMM.

As B grows, additional routed tokens fill token-major M tiles and amortize token sorting, launch boundaries, and pipeline fill/drain costs. Accordingly, the isolated-kernel speedup across the four models decreases from 1.19–1.54× at B = 1 to 1.02–1.17× at B = 8 (Figure 8), while the end-to-end TPOT reduction decreases from 11.5–18.7% to 2.9–9.9% (Figure 9); communication and non-MoE work further dilute the TP=8 results. FlashMoE-FP8 remains slower at every isolated-kernel point. A longer decode context alone does not increase B, whereas prefill and chunked prefill process many sequence positions together and provide enough token-axis parallelism to amortize dispatch. MonoMoE therefore targets decode steps with B ≤ 8; for larger token sets, grouped or batched GEMM becomes increasingly appropriate.

### 5.2 Communication in the MonoMoE

MonoMoE fuses expert computation into one persistent launch, but a partitioned MoE layer still requires distributed communication: TP all-reduces the layer output, while EP dispatches tokens to expert owners and returns their results (Lepikhin et al., 2021; Rajbhandari et al., 2022; Aimuyo et al., 2025). Folding these collectives into the kernel does not improve single-node, small-batch decode because NVLink transfers the small messages in only a few microseconds, leaving cross-rank synchronization as the dominant exposed cost. A waiting persistent kernel also keeps one CTA resident on every SM, causing the grid to spin while communication traffic competes with the bandwidth-bound expert-weight stream. TP offers no useful overlap window because its all-reduce is terminal, and MonoMoE’s atomicAdd-based accumulation does not produce an output element until all contributing expert groups finish. Exposing partial results earlier would require per-group buffers, roughly doubling output traffic and adding a reduction pass, while the receive would still wait for the slowest rank. Separate TP collectives are therefore preferable in MonoMoE’s target regime; fusion becomes more attractive at higher TP degrees or during prefill, where larger transfers provide meaningful overlap opportunities.

For EP, we implemented fused dispatch and combine using symmetric peer memory: ranks stage tokens and partial outputs in peer-mapped buffers, and the kernel peer-reads remote activations during routing and sums the rows owned by each rank, replacing the corresponding all-gather and reduce-scatter operations. This implementation is correct but performs at parity because the short NVLink transfer leaves the intrinsic rank-to-rank wait unchanged, while the shared expert—the only independent computation—is already overlapped by the runtime. The tradeoff changes at larger batch sizes, higher EP degrees, or across scale-out interconnects, where larger payloads and longer expert GEMMs create a useful overlap window. In those regimes, a communication-overlapping megakernel could process early-arriving experts while later tokens remain in flight; for single-node, small-batch decode, separate communication and fused expert computation remain the better organization.

## REFERENCES

- Aimuyo, O. J., Oh, B., and Singh, R. Flashmoe: Fast distributed moe in a single kernel. *Advances in Neural Information Processing Systems*, 38:100676–100699, 2025.

- Chen, M., Tworek, J., Jun, H., et al. Evaluating large language models trained on code. *arXiv preprint arXiv:2107.03374*, 2021.

- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., and Schulman, J. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.

- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., and Ré, C. FlashAttention: Fast and memory-efficient exact attention with IO-awareness. In *Advances in Neural Information Processing Systems*, 2022.

- DeepGEMM Contributors. DeepGEMM Mega MoE: Fused and overlapped expert-parallel moe. GitHub pull request #304, 2026. URL https://github.com/deepseek-ai/DeepGEMM/pull/304.

- DeepSeek-AI. DeepSeek-V3 technical report. *arXiv preprint arXiv:2412.19437*, 2024.

- Du, N., Huang, Y., Dai, A. M., et al. GLaM: Efficient scaling of language models with mixture-of-experts. In *International Conference on Machine Learning*, 2022.

- Fedus, W., Zoph, B., and Shazeer, N. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. *Journal of Machine Learning Research*, 23(120):1–39, 2022.

- Gale, T., Narayanan, D., Young, C., and Zaharia, M. MegaBlocks: Efficient sparse training with mixture-of-experts. In *Proceedings of Machine Learning and Systems*, 2023.

- Guo, W., Mishra, M., Cheng, X., Stoica, I., and Dao, T. Sonicmoe: Accelerating moe with io and tile-aware optimizations. *arXiv preprint arXiv:2512.14080*, 2025.

- He, J., Qiu, J., Zeng, A., Yang, Z., Zhai, J., and Tang, J. FastMoE: A fast mixture-of-expert training system. *arXiv preprint arXiv:2103.13262*, 2021.

- Hwang, C., Cui, W., Xiong, Y., et al. Tutel: Adaptive mixture-of-experts at scale. In *Proceedings of Machine Learning and Systems*, 2023.

- Jiang, A. Q., Sablayrolles, A., Roux, A., et al. Mixtral of experts. *arXiv preprint arXiv:2401.04088*, 2024.

- Kog Team. Building a single-kernel, latency-optimized LLM inference engine on AMD MI300X GPUs. Kog Technical Blog, May 2026.

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with PagedAttention. In *ACM Symposium on Operating Systems Principles*, 2023.

- Lepikhin, D., Lee, H., Xu, Y., Chen, D., Firat, O., Huang, Y., Krikun, M., Shazeer, N., and Chen, Z. GShard: Scaling giant models with conditional computation and automatic sharding. *International Conference on Learning Representations*, 2021.

- Micikevicius, P., Stosic, D., Burgess, N., et al. FP8 formats for deep learning. *arXiv preprint arXiv:2209.05433*, 2022.

- NVIDIA Corporation. NVIDIA Hopper architecture in-depth. NVIDIA Technical Blog, 2022. URL https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/.

- NVIDIA Corporation. NVIDIA H200 Tensor Core GPU. Product Brief, 2024. URL https://www.nvidia.com/en-us/data-center/h200/.

- *Parallel Thread Execution ISA*. NVIDIA Corporation, 2025. URL https://docs.nvidia.com/cuda/parallel-thread-execution/.

- Rajbhandari, S., Li, C., Yao, Z., Zhang, M., Aminabadi, R. Y., Awan, A. A., Rasley, J., and He, Y. DeepSpeedMoE: Advancing mixture-of-experts inference and training to power next-generation AI scale. In *International Conference on Machine Learning*, 2022.

- Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., and Dean, J. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. In *International Conference on Learning Representations*, 2017.

- Spector, B. F., Arora, S., Singhal, A., Fu, D. Y., and Ré, C. Thunderkittens: Simple, fast, and adorable ai kernels. *arXiv preprint arXiv:2410.20399*, 2024.

- Xiao, G., Lin, J., Seznec, M., Wu, H., Demouth, J., and Han, S. SmoothQuant: Accurate and efficient post-training quantization for large language models. In *International Conference on Machine Learning*, 2023.
