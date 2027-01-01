# BiTonic: Unlocking NVFP4 KV Cache for Long-Context LLM Decoding on FP8 Tensor Cores

> **Paper metadata**
>
> - **Authors:** Liang Qiao, Yue Dai, Jiali Zeng, Sen Zhang, Yi Zhang, Jun Shi, Hong An, Fandong Meng
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-08
> - **Identifier:** arXiv:2612.13790v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.13790v1)
> - **Ingest source:** `README/Papers/pdfs/bitonic-unlocking-nvfp4-kv-cache-for-long-context-llm-decoding-on-fp8-tensor-cores.pdf` ([PDF](https://arxiv.org/pdf/2612.13790))
> - **Source SHA-256:** `822a6cb72dc3ffba8fdab352367270c3c9b0262110f462c8147eaa36cc9cb416`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — E · Which operations keep useful traffic below the streaming rate?
- [Dovetail: Enabling FP4 KV Cache for Efficient LLM Serving on FP8-Capable GPUs](./dovetail-enabling-fp4-kv-cache-for-efficient-llm-serving-on-fp8-capable-gpus.md) — Distinguish reduced KV traffic from the additional cost of reconstructing it.
- [Double KV Cache Optimization on Apple Silicon: Block-FP4, Radial Quantization, and Fused Metal Kernels](./double-kv-cache-optimization-on-apple-silicon-block-fp4-radial-quantization.md) — Distinguish reduced KV traffic from the additional cost of reconstructing it.
- **Papers:** [FOSCAR: Accelerating Decode Attention over 2- and 4-Bit KV Caches through Affine Folding](./foscar-accelerating-decode-attention-over-2-and-4-bit-kv-caches-through-affine.md) — cited in references (arXiv:2611.09722)

---

# BiTonic: Unlocking NVFP4 KV Cache for Long-Context LLM Decoding on FP8 Tensor Cores

Liang Qiao<sup>1</sup>, Yue Dai<sup>1</sup>, Jiali Zeng<sup>2</sup>, Sen Zhang<sup>1</sup>, Yi Zhang<sup>1</sup>, Jun Shi<sup>1</sup>, Hong An<sup>1</sup> and Fandong Meng<sup>2</sup>

<sup>1</sup>School of Computer Science and Technology, University of Science and Technology of China, Hefei, China

<sup>2</sup>Weixin AI, Tencent Inc, Beijing, China

**Abstract**—Low-bit Key-Value (KV) caches alleviate storage pressure in long-context LLM serving. NVFP4 pairs 4-bit payloads with hierarchical scales, but costly dequantization on Hopper can offset its bandwidth savings. We present BiTonic, an FP8 execution pipeline for efficient NVFP4 KV cache decoding on Hopper. It co-designs fixed-scale numerical preparation, online paged packing, and register-direct K reconstruction. Smoothing addresses reconstruction-range constraints, while layout-matched updates produce operands for cooperative DQ and attention computation without repacking existing cache entries. On NVIDIA H100 across 2K–128K contexts, BiTonic achieves geometric mean decoding speedups of 2.60×, 2.01×, 2.29×, and 2.54× over BF16, FP8, INT4, and NVFP4 KV baselines, respectively, while retaining average accuracy close to BF16 KV on the evaluated tasks. Integrated into vLLM, it delivers 1.83–2.07× peak end-to-end output-token throughput relative to BF16 KV.

**Index Terms**—LLM Decoding, NVFP4 KV-Cache, FP8 Tensor Core, Mixed-Precision Attention Decoding

## I. INTRODUCTION

Recent large language models (LLMs) support long-context inference, broadening their use in multi-document analysis, software engineering [1], and long-horizon reasoning with extended chains of thought [2], [3]. Yet the deployment of such long-context models is fundamentally bottlenecked by the key-value (KV) cache [4], which grows continuously due to the autoregressive nature of decoding, and limits both the attainable reasoning length and the serving concurrency.

Low-bit KV quantization relieves this pressure by reducing the KV cache footprint and data movement. Previous low-bit KV-cache systems adopted integer formats such as INT4 [5]–[8]. Recently, 4-bit microscaling formats such as MXFP4 [9] and NVFP4 [10] pair FP4 elements with fine-grained block scales. In particular, NVFP4 uses E2M1 payloads and group-16 E4M3 scales to preserve local value ranges more faithfully than INT4, as validated in LLMs [11]–[13]. NVFP4 is thus emerging as a practical FP4-era format for low-bit KV caches. Native NVFP4 support in Blackwell and Rubin GPUs [14], [15] further reinforces this trend.

Despite these memory savings, efficient low-bit KV decoding remains architecture-dependent. Existing efficient NVFP4 KV optimizations [12], [13] build on Blackwell GPUs, notably FP4 Tensor Cores. They therefore do not carry directly to the Hopper [16] GPUs, like H100, which remains a major production inference platform. Mixed-precision attention [6], [7] (KVxQy) draws inspiration from mixed-precision matrix multiplication [17], [18] (WxAy), combining low-bit KV storage with higher-precision queries (Q), attention probabilities (P), and computation.

However, we identify three performance bottlenecks in mixed-precision attention with NVFP4 KV cache on Hopper, as shown in Fig. 1. ❶ **Dequantization (DQ)-induced compute stalls.** Compared with CUDA Core-based QServe [5], Tensor Core-based attention [7], [19] substantially improves compute efficiency, but MMA consumers waiting for reconstructed KV operands suffer compute stalls. Without native FP4 cvt support on Hopper, NVFP4 requires more complex DQ than INT4: vLLM’s FlashInfer-FA2 backend [19], [20] incurs 2× the DQ overhead for NVFP4 KV versus INT4 KV. Hopper-oriented methods [7] build on FlashAttention-3 (FA3) [21], but the conventional attention pipeline limits efficiency in two further ways. ❷ **Pipeline stalls from operand writebacks.** In conventional FA3-style mixed-precision decoding, reconstructed K and V serve as operand B of warpgroup matrix multiply-accumulate (wgmma), which requires B in shared memory (SMEM) [22]. DQ produces these operands in registers, so they must be written back to SMEM before consumption. This dataflow adds operand movement between DQ and MMA, further aggravating compute stalls. ❸ **Wasted computation.** Mainstream LLMs use grouped-query attention (GQA). Their decoding workloads have few useful query rows relative to wgmma’s fixed M = 64 granularity. Query stacking in BitDecoding [7] only partially addresses this mismatch, leaving padded computation in matrix multiplication, softmax, and O rescaling. BiTonic couples column-based softmax with SimDQ to improve useful computation and operand readiness.

To address these limitations, this paper presents BiTonic, an FP8 execution pipeline for efficient NVFP4 KV cache decoding on Hopper. It co-designs fixed-scale numerical preparation, online paged packing, and register-direct K reconstruction. The key integration challenge is to satisfy reconstruction-range constraints while producing layout-compatible operands during incremental cache updates and assigning DQ work within the cooperative pipeline.

This paper makes the following contributions:

- We characterize three performance bottlenecks of mixed-precision attention with NVFP4 KV cache on Hopper: DQ-induced compute stalls, operand-writeback stalls, and wasted computation.
- We develop BiTonic, an NVFP4 KV-cache decoding pipeline for Hopper GPUs. It couples column-based softmax with SimDQ, integrating reconstruction into attention execution to improve efficiency while retaining compact KV storage.
- Experimental results on H100 show that BiTonic retains average accuracy close to BF16 KV on the evaluated tasks while achieving average decoding speedups of 2.60×, 2.01×, 2.29×, and 2.54× over BF16, FP8, INT4, and NVFP4 KV baselines, respectively, across 2K–128K contexts. Integrated into vLLM, BiTonic delivers 1.83–2.07× peak output-token throughput relative to BF16 KV.

Fig. 1. (a) Illustrative pipelines of Tensor Core-based mixed-precision attention [7], [19] on NVIDIA H100 with 4-bit KV cache. (b) Execution-time breakdown by component for GQA-4 with a 32K KV context, profiled using NVIDIA Nsight Compute.

## II. BACKGROUND AND MOTIVATION

### A. NVFP4 Format

The NVFP4 format [10] partitions a tensor into blocks of 16 E2M1 payloads, with an E4M3 scale per block and a tensor-level FP32 scale. E2M1 values belong to $\{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$. For KV tensors, we use D16 groups: 16 consecutive elements along a token’s head dimension $d$, without grouping across tokens. Payloads and block scales require 4 + 8/16 = 4.5 bits per value. Unlike the uniformly spaced INT4 grid, E2M1 provides denser levels near zero, while block scales adapt to local magnitude variation. Given a BF16 tensor $X$, let $x_b$ denote a block, $S_b$ its block scale, and $S_g$ the global scale. A conventional max-based choice is $S_g = \max_i |x_i|/(6 \cdot 448)$. For either choice, block quantization uses:

$$S_b = \left\lceil \frac{\max_i |x_{b,i}|}{6 S_g} \right\rfloor_{\mathrm{E4M3}}, \quad \hat{x}_{b,i} = \left\lceil \frac{x_{b,i}}{S_g S_b} \right\rfloor_{\mathrm{E2M1}}. \tag{1}$$

Here, $\lceil \cdot \rfloor_{\mathrm{E4M3/E2M1}}$ denotes FP8/FP4 rounding, respectively; 6 and 448 are the maximum finite E2M1 and E4M3 magnitudes. Zero blocks use zero payloads. During numerical reconstruction, each decoded E2M1 value is multiplied by its block scale and the global scale:

$$x'_{b,i} = S_g \cdot S_b \cdot \hat{x}_{b,i}, \quad 0 \le i < 16. \tag{2}$$

### B. Mixed-Precision Attention Decoding on Hopper

FlashDecoding [23] partitions the KV sequence among independent cooperative thread arrays (CTAs), each producing a partial output; a combine kernel merges them using softmax statistics, As shown in Fig. 2 with omitting combine.

Fig. 2. Hopper execution model for split-KV [23] mixed-precision decoding, omitting combine: ① TMA load; ② DQ and other CUDA-core operations; ③ STSM writeback; ④ Tensor Core MMA.

KVxQy denotes $x$-bit KV storage and $y$-bit query operands; KV4Q16 and KV4Q8 reconstruct FP16/BF16 and FP8 operands, respectively. In Fig. 2, each CTA follows four numbered stages: ① the Tensor Memory Accelerator (TMA) loads low-bit KV into SMEM; ② CUDA cores reconstruct KV into registers and perform other non-MMA operations; ③ register-to-SMEM stores (STSM) write back the reconstructed operands; and ④ Tensor Cores execute matrix multiply-accumulate (MMA) via wgmma for $QK^\top$ and $PV$. Warp specialization overlaps these stages [21]. Here, $B_Q$ and $B_{kv}$ denote query rows and KV tokens per tile, and $O_i$ is the partial output of split $i$.

### C. Limited Decoding Performance of NVFP4 KV-Cache Systems on Hopper

Many 4-bit KV systems [5], [7], [13] either require native NVFP4 support or underutilize GPUs. We examine the three performance bottlenecks: DQ-induced compute stalls, operand-writeback stalls, and wasted computation.

**Observation 1: DQ-induced stalls limit pipeline efficiency.** Tensor Core acceleration exposes DQ dependencies in FA2- and FA3-based pipelines [7], [19], [20], as illustrated in Fig. 1(a). Before MMA consumption, reconstructed KV values must follow warp- or warpgroup-level fragment layouts [22]. NVFP4 further increases this preparation cost: without native FP4 conversion, Hopper must reconstruct E2M1 payloads and apply both block and global scales in Eq. (2). Its DQ share reaches about 46% of execution time, exceeding INT4 and becoming a dominant bottleneck in Fig. 1(b).

**Observation 2: Operand writebacks introduce pipeline stalls.** Hopper-oriented methods [7], [21] use asynchronous wgmma instructions. In conventional decoding, $K^\top$ and $V$ occupy operand B in $QK^\top$ and $PV$, respectively. Both wgmma_SS and wgmma_RS require B in SMEM [22]; SS uses two SMEM operands, whereas RS uses register A and SMEM B. Thus, CUDA-core DQ results must pass through STSM before consumption, adding data movement and stalls.

**Observation 3: Query-to-tile mismatch wastes computation.** In the GQA-based decoding used by mainstream models, few query rows leave much of wgmma’s fixed $M = 64$ dimension unused; row-wise softmax and output rescaling inherit this waste. Query stacking [7] only partly alleviates the mismatch. BiTonic combines column-based softmax with SimDQ to address both computation waste and operand readiness. Integrating reconstruction into the attention pipeline improves execution efficiency alongside the IO savings of compact KV storage.

## III. BITONIC DESIGN

We first describe numerical preparation for NVFP4-to-FP8 SimDQ, then its integration with column-based softmax, online paged packing, and cooperative warpgroup execution.

### A. Simulated DQ for NVFP4 KV Caches

Direct NVFP4 reconstruction into BF16 or FP8 is costly on Hopper. TensorBridge [17] introduces floating-point multiplication approximation (FPMA) for static weights, with scale preprocessing and packing performed offline. KV caches require these preparation steps during online quantization and incremental packing. BiTonic introduces smoothing-aware simulated DQ (SimDQ), adapting FPMA to this dynamic setting. It retains NVFP4’s E2M1 payloads and D16 E4M3 scales numerically, but uses centered KV values, fixed global scales, prefolded scale codes, and a custom paged layout. Thus, its stored cache is an NVFP4-derived execution encoding, not a byte-compatible replacement for vLLM’s native NVFP4 cache.

**FPMA range constraints in dynamic KV generation.** Beyond outlier-induced rounding to zero in low-bit quantization [24], FPMA-based DQ can discard entire groups. Fixing $S_g$ avoids rescaling existing cache entries, but trades large-magnitude coverage against small-group preservation. We write $g' = 6S_g$ for the compensated global scale. FPMA combines an E4M3 scale code with an E2M1 magnitude code shifted left by two bits. The maximum E2M1 magnitude, 6, has code 7; shifting gives $7 \cdot 2^2 = 28 = \mathrm{0x1C}$. Subtracting this offset from the scale code before reconstruction (prefolding) maps the maximum payload back to that scale code and approximates $S_b \hat{x}/6$ for other payloads; $g'$ compensates for the factor six. This subtraction acts on integer encodings, not floating-point values. With E4M3’s exponent bias of 7, code 0x1C represents $(1 + 4/8)2^{3-7} = 0.09375$. Smaller scale codes cannot be safely prefolded, so the entire group is flushed to zero even if its FP4 payloads are nonzero.

For a D16 group with maximum absolute value $a_b$, $S_b = \lceil a_b/g' \rfloor_{\mathrm{E4M3}}$. Ignoring boundary rounding, safe reconstruction requires $0.09375g' \le a_b \le 448g'$. The upper bound is set by E4M3’s maximum finite value; the lower bound is imposed by prefolding, not by E4M3’s minimum positive value. The actual flushing test uses the rounded scale code. With $g' = 1$, group maxima above 448 saturate and those below approximately 0.09375 trigger flushing. With $g' = 1/8$, these limits become 56 and approximately 0.0117, respectively.

**Smoothing for online NVFP4 KV simulation.** To mitigate these range constraints, BiTonic applies per-channel smoothing to both K and V before D16 quantization. For each layer and KV head, we calibrate fixed $d$-dimensional channel-mean vectors $\mu_K$ and $\mu_V$ offline. Separately, the paged cache uses fixed scalar scales $g'_K$ and $g'_V$ for K and V, shared across tokens and KV heads; we write $g'$ when the distinction is unnecessary. These scales are set before inference, not recomputed from the growing cache. During inference, each new token is centered before quantization and caching: $K'_j = K_j - \mu_K$ and $V'_j = V_j - \mu_V$. These offsets remain unchanged across tokens and requests, avoiding online mean estimation or re-encoding of cached entries. Thus, smoothing acts per channel with a shared offset, while quantization groups remain along the head dimension. The K offset contributes the same $Q\mu_K^\top$ to every key score and cancels in softmax. For V, we restore the offset after final softmax normalization: $O = PV' + \mu_V$, since each row of normalized $P$ sums to one. These identities hold for any fixed offsets and preserve attention before quantization; the offsets need not equal the current sequence means. Removing shared offsets exposes residual differences and can reduce saturation under a small fixed global scale. Together with the lower group-flushing threshold, this centering mitigates the trade-off between large-magnitude coverage and small-group preservation, reducing information loss during online NVFP4 KV-cache generation and retaining residuals that FPMA can reconstruct for decoding.

### B. Column-Based Softmax with SimDQ

BiTonic integrates SimDQ into a column-based softmax pipeline: online packing supplies layout-matched KV data, and reconstruction directly feeds attention computation, as shown in Fig. 3.

**From SimDQ to column-based softmax.** SimDQ reconstructs K directly for $S^\top = KQ^\top$, mapping $B_{kv} = 64$ keys to wgmma’s fixed $M = 64$ and $B_Q$ query rows to $N$, a multiple of eight [22]. Figure 3 illustrates GQA-16: (a) only 16 of 64 query rows are useful; (b) $M = 64$ keys and $N = 16$ queries remove padding in this example. Column-based softmax then produces $P^\top$ for $O^\top = V^\top P^\top$ using warp shuffles and cross-warp SMEM reductions. To avoid another reduction for per-token quantization, we use $\hat{P}^\top = \mathrm{FP8E4M3}(448\tilde{P}^\top)$ for unnormalized $\tilde{P}^\top \in [0, 1]$. Threads convert locally and write $\hat{P}^\top$ to SMEM; the factor 448 is removed during output normalization. This connects reconstruction, softmax, and output computation within the pipeline.

Fig. 3. Illustrative Hopper tile mapping for GQA-16 ($B_Q = 16$, $B_{kv} = 64$): (a) conventional mapping [7], with 16 useful query rows out of 64; (b) transposed mapping, with keys on $M = 64$ and queries on $N = 16$. Smaller GQA ratios can retain padding; Fig. 4 shows the final cooperative schedule.

**Layout-matched packing for paged NVFP4 KV.** Efficient SimDQ requires the online writer and reconstruction kernel to agree on both scale encoding and instruction-defined data placement. We derive packed KV addresses from the consuming wgmma fragments so that reconstruction produces operands in the required layout. TensorBridge [17] performs scale preprocessing and thread-order packing once for static weights; KV values, local scales, and physical slots instead arrive incrementally. Our packing kernel generates the final paged representation during each cache update.

First, the kernel uses the engine’s slot mapping to locate the physical page and token row. It computes token-local D16 scales along the head dimension, quantizes the values, recodes zero/subnormal payloads, and prefolds scales for SimDQ under the range policy in Section III-A. It then writes K channel pairs into the register-A fragment order for $KQ^\top$ and V token pairs into the transposed output layout. V’s changed packing does not change its quantization groups: each token retains its own D16 scales. Since different tokens can share a V byte, masked updates preserve existing nibbles, with atomic updates when concurrent writes share a word.

Each 64-token page keeps payloads and prefolded scales together: for $d = 128$, each head uses 4096 payload bytes and 512 scale bytes per K or V packet. The decoder follows the block table and loads these packets directly through TMA. Matching writer and consumer layouts lets WG0 reconstruct K into register-A fragments, while WG1 reconstructs V for shared output computation (Section III-C). This connects online numerical preparation to the cooperative pipeline without gathering or repacking the existing cache.

**Register-direct K with shared V.** Conventional pipelines place K and V in operand B, which wgmma requires in SMEM [22], incurring $2dB_{kv}$ bytes of FP8 KV writeback per tile after DQ. Transposition lets locally reconstructed K feed operand A through wgmma_RS; subtile reconstruction can overlap asynchronous issue. Our final schedule retains one V writeback for shared output computation, as explained in Section III-C. Including one FP8 $P^\top$ writeback, the volume is $(d+N)B_{kv}$ bytes, where $N$ is the selected wgmma column width. For Qwen3-30B-A3B [25], $d = 128$ and $N = 8$ give 17/32 of the conventional KV writeback volume, a 46.9% reduction in these intermediate operand writebacks; this ratio excludes other SMEM reads and writes.

Fig. 4. Execution pipeline of BiTonic on Hopper, coordinating SimDQ and attention computation across two cooperating warpgroups.

### C. Warpgroup-Integrated SimDQ

Within a cooperative warpgroup schedule, BiTonic places SimDQ on the K and V operand paths to overlap reconstruction with attention computation across two warpgroups (Fig. 4).

**Overlapping K and V reconstruction.** WG0 reconstructs K directly into register-A fragments for $KQ^\top$, then performs column-based softmax and $P^\top$ quantization. WG1 concurrently reconstructs V through SimDQ and writes it to SMEM for output computation. This placement overlaps V preparation with WG0’s score computation, while keeping softmax reductions within WG0 to avoid cross-warpgroup exchanges.

**Shared output computation after SimDQ.** Once reconstructed $V^\top$ and quantized $P^\top$ are available in SMEM, both warpgroups consume them through wgmma_SS, splitting the output along head dimension $d$ into L and R halves. For $d = 128$, each warpgroup computes one 64-row tile, halving the per-thread output-accumulator footprint relative to keeping both tiles in WG0. The L update is

$$\overbrace{\Delta O_L^\top}^{(d/2)\times B_Q} = \overbrace{V_L^\top}^{(d/2)\times B_{kv}} \overbrace{P^\top}^{B_{kv}\times B_Q}. \tag{3}$$

The R update is analogous. Thus, the SimDQ placement supplies register-direct K and shared V without changing the cooperative framework’s output partition.

## IV. EXPERIMENTS

### A. Experimental Setup

BiTonic is implemented in CUDA and PTX. Experiments run on NVIDIA H100 PCIe GPUs with 80 GB memory. Unless otherwise noted, we use CUDA 12.9 and PyTorch 2.11. For serving, we integrate BiTonic into vLLM [4].

For kernel performance, we compare three KV-cache precision regimes: ❶ BF16: FlashAttention-3 (FA3) [21] and FlashInfer [19]; ❷ FP8: FA3, FlashInfer, and Triton; ❸ low-bit: BitDecoding [7] with INT4 KV, and vLLM’s NVFP4 KV through FlashInfer FA2 [20]. All methods may automatically select split-KV execution [23].

For end-to-end serving, we evaluate Qwen3 [25] (8B, 14B, and 30B-A3B) and Llama-3.1-8B in vLLM. Our primary baseline is FlashInfer FA2 with NVFP4 KV; FA3 with BF16/FP8 KV provides additional comparisons across cache precisions.

Fig. 5. Kernel speedup over FlashAttention-3 with BF16 KV cache across MHA and GQA configurations. Higher is better.

For accuracy, we evaluate Qwen3-8B and Qwen3-30B-A3B [25], together with Olmo-3.1-32B-Think [26], on six benchmarks: AIME24 and AIME25 [27], ZebraLogic [28], GPQA-Diamond [29], MMLU-Pro [30], and IFEval [31]. Baselines are vLLM with BF16, FP8, and NVFP4 KV [20], and BitDecoding [7] with INT4 KV. All models use max-model-len=40,960 tokens per request.

### B. Kernel Performance

We benchmark decoding-kernel performance with three $[H_q, H_{kv}, d]$ shapes, where $H_q$ and $H_{kv}$ are the query- and KV-head counts: multi-head attention (MHA) [32, 32, 128], GQA-4 [32, 8, 128], and GQA-2 [16, 8, 256]. We test batch sizes $B \in \{1, 8, 32\}$ and five KV lengths per shape: 2K, 4K, 8K, 16K, and 32K for MHA; 2K, 4K, 16K, 32K, and 128K for GQA, yielding 45 configurations. Timings sum GPU kernel durations for split-KV decoding and combine. Figure 5 compares BF16, FP8, INT4, and NVFP4 KV implementations, normalized to FA3 BF16.

BiTonic outperforms FA3 BF16 in all configurations by 1.46–4.03×, with a geometric mean speedup of 2.60×. Against FA3 FP8, BitDecoding INT4, and FlashInfer NVFP4 KV, the geometric mean speedups are 2.01×, 2.29×, and 2.54×, respectively, over supported configurations.

These gains combine NVFP4’s reduced KV traffic with more efficient attention execution. SimDQ lowers operand-preparation cost, register-direct K avoids intermediate writeback, and transposed computation with cooperative scheduling improves pipeline utilization, as supported by the component ablation in Section IV-E. Thus, speedups over the evaluated baselines reflect both IO savings and pipeline optimizations, rather than storage-bit ratios alone.

We separately measure the packing-kernel time for appending one BF16 K/V token to a 64-token page. Median device times are 2.02, 2.43, 5.00, and 1.79 µs for native BF16, FP8, NVFP4, and BiTonic, respectively. BiTonic includes scale prefolding and uses the single-token, unique-page update path.

Fig. 6. Output-token throughput in vLLM online serving. Each request uses 2048 input tokens and 6144 generated tokens. Qwen3-30B-A3B uses TP=2; each point is measured over five runs.

### C. Online LLM Serving Performance

We evaluate end-to-end output-token throughput in vLLM online serving, primarily to assess whether BiTonic enables more efficient NVFP4 KV decoding than FlashInfer FA2. BF16/FP8 KV baselines additionally assess the impact of cache footprint as concurrency increases. Each request uses 2048 input tokens and 6144 generated tokens. We sweep batch sizes $B \in \{1, 4, 16, 64, 256\}$ across the four serving models; Qwen3-30B-A3B uses TP=2; the others use TP=1. After one warmup, we measure five runs per point. Output-token throughput divides generated tokens by elapsed serving time, including prefill, online KV writes, decoding, and combine.

As shown in Fig. 6, BiTonic delivers 1.36–1.53× the throughput of FlashInfer FA2 with NVFP4 KV across the four models at $B = 256$. With both methods using NVFP4 KV storage, this comparison demonstrates the serving benefit of BiTonic’s more efficient decoding path, rather than a reduction in storage bit width.

The BF16/FP8 comparisons provide a complementary view of the effect of KV-cache footprint under increasing concurrency. Under the same KV-memory budget, NVFP4 provides 3.56× the token capacity of BF16, enabling higher concurrency at larger batches where BF16 KV can trigger request preemption. The curves are close at small batches and separate more clearly at $B = 64$ and $B = 256$, where compact KV storage helps ease memory-capacity and traffic pressure alongside the improved decoding pipeline. At $B = 256$, BiTonic achieves peak gains over BF16 KV of 1.97×, 1.83×, 1.88×, and 2.07× on Qwen3-8B, Qwen3-30B-A3B, Llama-3.1-8B, and Qwen3-14B, respectively, and 1.08–1.29× the throughput of FP8 KV.

TABLE I

GENERATIVE BENCHMARK ACCURACY COMPARISON ACROSS THREE LLMS WITH DIFFERENT KV-CACHE PRECISIONS.

| Model | Method | KV / Q | AIME24 | AIME25 | Zebra | GPQA | MMLU-P | IFEval |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | BF16 KV | 16 / 16 | 75.52 | 67.76 | 83.9 | 59.3 | 71.96 | 81.33 |
| Qwen3-8B | FP8 KV | 8 / 8 | 73.07 | 65.05 | 83.8 | 59.1 | 69.98 | 80.59 |
| Qwen3-8B | NVFP4 KV | 4 / 16 | 76.15 | 66.72 | 83.6 | 59.3 | 71.35 | 81.33 |
| Qwen3-8B | BD-INT4 | 4 / 16 | 75.94 | 66.31 | 83.5 | 58.9 | 71.23 | 80.96 |
| Qwen3-8B | BiTonic | 4 / 8 | 76.3 | 66.46 | 83.6 | 59.1 | 71.41 | 81.15 |
| Qwen3-30B-A3B | BF16 KV | 16 / 16 | 81.09 | 70.63 | 89.2 | 60.51 | 76.7 | 84.47 |
| Qwen3-30B-A3B | FP8 KV | 8 / 8 | 76.3 | 66.04 | 86.1 | 58.08 | 74.79 | 82.62 |
| Qwen3-30B-A3B | NVFP4 KV | 4 / 16 | 80.21 | 69.69 | 88.5 | 59.6 | 76.05 | 83.73 |
| Qwen3-30B-A3B | BD-INT4 | 4 / 16 | 80.05 | 69.32 | 87.9 | 59.09 | 75.52 | 82.81 |
| Qwen3-30B-A3B | BiTonic | 4 / 8 | 80.42 | 69.27 | 88.8 | 61.11 | 75.88 | 83.55 |
| Olmo3.1-32B-Thinking | BF16 KV | 16 / 16 | 79.69 | 77.97 | 80 | 55.56 | 74.11 | 90.76 |
| Olmo3.1-32B-Thinking | FP8 KV | 8 / 8 | 77.86 | 72.86 | 78.3 | 59.09 | 69.32 | 91.87 |
| Olmo3.1-32B-Thinking | NVFP4 KV | 4 / 16 | 79.17 | 76.77 | 80.1 | 58.99 | 73.81 | 90.57 |
| Olmo3.1-32B-Thinking | BiTonic | 4 / 8 | 79.38 | 76.22 | 80.4 | 58.59 | 73.74 | 90.94 |

*Note:* BitDecoding does not support SWA.

Fig. 7. Decoding latency on H100 with GQA-4, head dimension 128, and 32K KV context. BD (INT4 KV) and Trans. (BF16 KV) are references. Conv. NVFP4 (Exact) uses conventional decoding with exact DQ; Conv. SimDQ, Trans. SimDQ, and BiTonic (+Mixed Role) successively add SimDQ with FP8 execution, transposed computation, and mixed-role scheduling. Lower is better.

### D. Accuracy

As shown in Table I, BiTonic retains average accuracy close to BF16 KV over the six evaluated tasks. Averaged over the six tasks, it trails BF16 KV by 0.29 and 0.60 percentage points on Qwen3-8B and Qwen3-30B-A3B, respectively, and exceeds it on Olmo-3.1-32B-Think. It also surpasses FP8 KV in most cases. Across all three models, the six-task mean differs from NVFP4 KV by at most 0.21 percentage points.

### E. Ablation Study

We evaluate decoding on H100 with GQA [32, 8, 128], 32K KV context, and $B \in \{1, 32\}$, as illustrated in Fig. 7. Timings include decoding and combine.

**Component contributions.** At $B = 1$ and 32, respectively, adding SimDQ with FP8 execution to conventional NVFP4 decoding provides 1.52× and 1.48× speedups. The +Trans configuration uses transposed computation with one warpgroup handling scores, softmax, and output, while the other loads KV; it adds 1.42× and 1.69× speedups. The +Mixed-role configuration moves V SimDQ to the loading warpgroup and shares output accumulation, adding 1.24× and 1.26×. Together, these components accelerate conventional NVFP4 decoding by 2.69× and 3.14×.

**Comparison with Transposed Attention.** Compared with transposed attention using BF16 KV, Transposed+SimDQ achieves 1.28× and 2.53× speedups at $B = 1$ and 32, respectively. SimDQ with NVFP4 KV and FP8 execution thus further improves performance beyond transposition alone.

**Smoothing for SimDQ.** We evaluate Qwen3-8B on all 1,319 GSM8K test questions with greedy decoding, calibrating fixed channel means on 100 training examples. In this ablation, we set $g'_K = g'_V = g'$ across all layers and heads. Accuracy without/with smoothing is 0.08%/0.00% at $g' = 4$, 88.63%/89.23% at $g' = 1$, and 91.74%/93.03% at $g' = 1/16$; BF16 achieves 93.10%. For a layer-19 numerical diagnostic, we compare reconstructed FP8-Q/SimDQ-K softmax and actual decoding/combine outputs against FP32 attention from BF16 Q/K/V. At $g' = 1/16$, smoothing reduces mean softmax total variation from 0.1059 to 0.0720 and aggregate output relative L2 error from 0.2300 to 0.1591. Smoothing thus improves accuracy with a suitable scale.

## V. RELATED WORK

**a) KV-Cache Quantization Algorithms.** Low-bit KV-cache quantization reduces decoding memory requirements [5], [32]. SpinQuant [33] and RotateKV [34] suppress outliers through rotations, while TurboQuant [35] combines rotation with vector quantization.

**b) Low-Bit Attention Systems.** Recent systems [5], [6], [8], [36] optimize low-bit KV-cache decoding. On Hopper, BitDecoding [7] and FOSCAR [37] optimize the dequantization and execution paths for INT4 KV caches, using layout-aware reconstruction and affine folding, respectively. SageAttention3 [12] instead optimize attention using native FP4 Tensor Cores. In contrast, BiTonic targets NVFP4 KV decoding on GPUs without native FP4 support, integrating SimDQ into an FP8 attention pipeline rather than relying on INT4 reconstruction or native FP4 execution.

## VI. CONCLUSION

We presented BiTonic, an FP8 execution pipeline for dynamically generated NVFP4 KV caches on Hopper. It couples fixed-scale numerical preparation with online paged packing and register-direct K consumption, integrating DQ into the cooperative attention pipeline. On H100, BiTonic achieves geometric mean decoding speedups of 2.60×, 2.01×, 2.29×, and 2.54× over BF16, FP8, INT4, and NVFP4 KV baselines, respectively, while retaining average accuracy close to BF16 KV. Its vLLM integration delivers 1.83–2.07× peak end-to-end output-token throughput relative to BF16 KV. These results demonstrate the benefit of adapting numerical reconstruction and cache organization together for NVFP4 execution without native FP4 support.

## REFERENCES

- [1] C. E. Jimenez, J. Yang, A. Wettig, S. Yao, K. Pei, O. Press, and K. Narasimhan, “Swe-bench: Can language models resolve real-world github issues?” in *International Conference on Learning Representations*, vol. 2024, 2024, pp. 54 107–54 157.
- [2] C. Snell, J. Lee, K. Xu, and A. Kumar, “Scaling llm test-time compute optimally can be more effective than scaling model parameters,” *arXiv preprint arXiv:2408.03314*, 2024.
- [3] D. Guo, D. Yang, H. Zhang, J. Song, P. Wang, Q. Zhu, R. Xu, R. Zhang, S. Ma, X. Bi *et al.*, “Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning,” *arXiv preprint arXiv:2501.12948*, 2025.
- [4] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. Gonzalez, H. Zhang, and I. Stoica, “Efficient memory management for large language model serving with pagedattention,” in *Proceedings of the 29th symposium on operating systems principles*, 2023, pp. 611–626.
- [5] Y. Lin, H. Tang, S. Yang, Z. Zhang, G. Xiao, C. Gan, and S. Han, “Qserve: W4a8kv4 quantization and system co-design for efficient llm serving,” *Proceedings of Machine Learning and Systems*, vol. 7, 2025.
- [6] Y. Zhao, C.-Y. Lin, K. Zhu, Z. Ye, L. Chen, S. Zheng, L. Ceze, A. Krishnamurthy, T. Chen, and B. Kasikci, “Atom: Low-bit quantization for efficient and accurate llm serving,” *Proceedings of Machine Learning and Systems*, vol. 6, pp. 196–209, 2024.
- [7] D. Du, S. Cao, J. Cheng, L. Mai, T. Cao, and M. Yang, “Bitdecoding: Unlocking tensor cores for long-context llms with low-bit kv cache,” in *2026 IEEE International Symposium on High Performance Computer Architecture (HPCA)*, 2026, pp. 1–13.
- [8] H. Xia, J. Li, T.-c. Wu, J. Wang, J. Wang, C. Li, A. Singhal, A. D. Shah, A. Ariyak, D. Zhuang *et al.*, “Kitty: Accurate and efficient 2-bit kv cache quantization with dynamic channel-wise precision boost,” *Proceedings of Machine Learning and Systems*, vol. 8, pp. 511–525, 2026.
- [9] B. D. Rouhani, R. Zhao, A. More, M. Hall, A. Khodamoradi, S. Deng, D. Choudhary, M. Cornea, E. Dellinger, K. Denolf *et al.*, “Microscaling data formats for deep learning,” *arXiv preprint arXiv:2310.10537*, 2023.
- [10] NVIDIA, “Introducing NVFP4 for efficient and accurate low-precision inference,” https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/, Jun. 2025.
- [11] V. Egiazarian, R. Castro, D. Kuznedelev, A. Panferov, E. Kurtic, S. Pandit, A. Marques, M. Kurtz, S. Ashkboos, T. Hoefler *et al.*, “Bridging the gap between promise and performance for microscaling fp4 quantization,” in *International Conference on Learning Representations*, vol. 2026, 2026, pp. 113 529–113 563.
- [12] J. Zhang, H. Wang, P. Zhang, X. Xu, H. Huang, K. Jiang, J. Chen, J. Zhu *et al.*, “Sageattention3: Microscaling fp4 attention for inference and an exploration of 8-bit training,” *Advances in Neural Information Processing Systems*, vol. 38, pp. 53 901–53 931, 2026.
- [13] NVIDIA, “TensorRT-LLM,” https://github.com/NVIDIA/TensorRT-LLM, 2025.
- [14] NVIDIA, “Inside NVIDIA Blackwell Ultra: The chip powering the AI factory era,” https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/, 2025.
- [15] NVIDIA, “NVIDIA Vera Rubin platform,” https://www.nvidia.com/en-us/data-center/technologies/rubin/, 2026.
- [16] NVIDIA, “NVIDIA Hopper GPUs expand reach as demand for AI grows,” https://nvidianews.nvidia.com/news/nvidia-hopper-gpus-expand-reach-as-demand-for-ai-grows, Mar. 2023.
- [17] J. Zou, Y. Chen, R. Meng, R. Wu, and X. Chen, “Tensorbridge: Bridging microscaled fp4 weights to fp8 tensor cores for llm serving,” in *Proceedings of the 2026 USENIX Annual Technical Conference (USENIX ATC ’26)*, 2026.
- [18] E. Frantar, R. L. Castro, J. Chen, T. Hoefler, and D. Alistarh, “Marlin: Mixed-precision auto-regressive parallel inference on large language models,” in *Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming*, 2025, pp. 239–251.
- [19] Z. Ye, L. Chen, R. Lai, W. Lin, Y. Zhang, S. Wang, T. Chen, B. Kasikci, V. Grover, A. Krishnamurthy *et al.*, “Flashinfer: Efficient and customizable attention engine for llm inference serving,” *Proceedings of Machine Learning and Systems*, vol. 7, 2025.
- [20] vLLM Contributors, “[attention] allow an NVFP4 KV cache on SM90 with FA2 (#60620),” GitHub pull request #60620. https://github.com/vllm-project/vllm/pull/60620, 2026, accessed Nov. 2, 2026.
- [21] J. Shah, G. Bikshandi, Y. Zhang, V. Thakkar, P. Ramani, and T. Dao, “Flashattention-3: Fast and accurate attention with asynchrony and low-precision,” *Advances in Neural Information Processing Systems*, vol. 37, pp. 68 658–68 685, 2024.
- [22] NVIDIA, “Parallel thread execution ISA, version 9.0,” https://docs.nvidia.com/cuda/archive/13.0.1/parallel-thread-execution/index.html, sections 9.7.9.21 (cvt) and 9.7.15.5.2 (wgmma.mma async). Accessed: November 12, 2026.
- [23] T. Dao, D. Haziza, F. Massa, and G. Sizov, “Flash-Decoding for long-context inference,” PyTorch Blog. https://pytorch.org/blog/flash-decoding/, Oct. 2023, published October 13, 2023.
- [24] J. Zhang, H. Huang, P. Zhang, J. Wei, J. Zhu, and J. Chen, “SageAttention2: Efficient attention with thorough outlier smoothing and per-thread INT4 quantization,” in *International Conference on Machine Learning (ICML)*, 2025.
- [25] A. Yang, A. Li, B. Yang, B. Zhang, B. Hui, B. Zheng, B. Yu, C. Gao, C. Huang, C. Lv *et al.*, “Qwen3 technical report,” *arXiv preprint arXiv:2505.09388*, 2025.
- [26] A. Ettinger, A. Bertsch, B. Kuehl, D. Graham, D. Heineman, D. Groeneveld, F. Brahman, F. Timbers, H. Ivison, J. Morrison *et al.*, “Olmo 3,” *arXiv preprint arXiv:2512.13961*, 2025.
- [27] AIME, “AIME problems and solutions,” https://artofproblemsolving.com/wiki/index.php/AIME Problems and Solutions, 2025.
- [28] B. Y. Lin, R. Le Bras, K. Richardson, A. Sabharwal, R. Poovendran, P. Clark, and Y. Choi, “ZebraLogic: On the scaling limits of LLMs for logical reasoning,” *arXiv preprint arXiv:2502.01100*, 2025.
- [29] D. Rein, B. L. Hou, A. C. Stickland, J. Petty, R. Y. Pang, J. Dirani, J. Michael, and S. R. Bowman, “GPQA: A graduate-level google-proof Q&A benchmark,” *arXiv preprint arXiv:2311.12022*, 2023.
- [30] Y. Wang, X. Ma, G. Zhang, Y. Ni, A. Chandra, S. Guo, W. Ren, A. Arulraj, X. He, Z. Jiang, T. Li, M. Ku, K. Wang, A. Zhuang, R. Fan, X. Yue, and W. Chen, “MMLU-Pro: A more robust and challenging multi-task language understanding benchmark,” *arXiv preprint arXiv:2406.01574*, 2024.
- [31] J. Zhou, T. Lu, S. Mishra, S. Brahma, S. Basu, Y. Luan, D. Zhou, and L. Hou, “Instruction-following evaluation for large language models,” *arXiv preprint arXiv:2311.07911*, 2023.
- [32] C. Hooper, S. Kim, H. Mohammadzadeh, M. W. Mahoney, Y. S. Shao, K. Keutzer, and A. Gholami, “Kvquant: Towards 10 million context length llm inference with kv cache quantization,” *Advances in Neural Information Processing Systems*, vol. 37, pp. 1270–1303, 2024.
- [33] Z. Liu, C. Zhao, I. Fedorov, B. Soran, D. Choudhary, R. Krishnamoorthi, V. Chandra, Y. Tian, and T. Blankevoort, “SpinQuant: LLM quantization with learned rotations,” in *International Conference on Learning Representations*, 2025.
- [34] Z. Su, Z. Chen, W. Shen, H. Wei, L. Li, H. Yu, and K. Yuan, “Rotatekv: Accurate and robust 2-bit kv cache quantization for llms via outlier-aware adaptive rotations,” *arXiv preprint arXiv:2501.16383*, 2025.
- [35] A. Zandieh, M. Daliri, M. Hadian, and V. Mirrokni, “Turboquant: Online vector quantization with near-optimal distortion rate,” in *International Conference on Learning Representations*, vol. 2026, 2026, pp. 56 418–56 439.
- [36] J. Jia, J. Li, Z. Zhou, J. H. Heo, J. Wang, T. Dao, S. L. Song, B. Athiwaratkun, C. Xu, T. Zhang *et al.*, “Saw-int4: System-aware 4-bit kv-cache quantization for real-world llm serving,” *arXiv preprint arXiv:2604.19157*, 2026.
- [37] D. Zhuang, P. Ponnusamy, X. Wu, S. L. Song, and Z. Zhou, “FOSCAR: Accelerating decode attention over 2- and 4-bit KV caches through affine folding,” *arXiv preprint arXiv:2611.09722*, 2026.
