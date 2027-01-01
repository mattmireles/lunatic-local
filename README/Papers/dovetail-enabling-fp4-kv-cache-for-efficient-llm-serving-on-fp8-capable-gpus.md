# Dovetail: Enabling FP4 KV Cache for Efficient LLM Serving on FP8-Capable GPUs

> **Paper metadata**
>
> - **Authors:** Chengxi Liao, Yilin Liu, Ruijia Yang, Zeyi Wen
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-11-26
> - **Identifier:** arXiv:2612.04377v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.04377v1)
> - **Ingest source:** `README/Papers/pdfs/dovetail-enabling-fp4-kv-cache-for-efficient-llm-serving-on-fp8-capable-gpus.pdf` ([PDF](https://arxiv.org/pdf/2612.04377))
> - **Source SHA-256:** `3144c68a419aa196d0362187a910ad9e407a75f9ba84e3b61ba82222a2bad819`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — E · Which operations keep useful traffic below the streaming rate?
- [ScaleShift: Shifting Block Scales to Accelerate Decode Attention on NVFP4 KV Caches](./scaleshift-shifting-block-scales-to-accelerate-decode-attention-on-nvfp4-kv-caches.md) — Distinguish reduced KV traffic from the additional cost of reconstructing it.
- [BiTonic: Unlocking NVFP4 KV Cache for Long-Context LLM Decoding on FP8 Tensor Cores](./bitonic-unlocking-nvfp4-kv-cache-for-long-context-llm-decoding-on-fp8-tensor-cores.md) — Distinguish reduced KV traffic from the additional cost of reconstructing it.
- **Papers:** [SGLang: Efficient Execution of Structured Language Model Programs](./sglang-efficient-execution-of-structured-language-model-programs.md) — cited in references (DOI 10.52202/079017-2000)

---

# DOVETAIL: ENABLING FP4 KV CACHE FOR EFFICIENT LLM SERVING ON FP8-CAPABLE GPUS

Chengxi Liao<sup>* 1</sup> Yilin Liu<sup>* 1</sup> Ruijia Yang<sup>1</sup> Zeyi Wen<sup>† 1</sup>

{cliao118, yliu859, ryang379}@connect.hkust-gz.edu.cn, wenzeyi@hkust-gz.edu.cn

\*Equal contribution. †Corresponding author. 1The Hong Kong University of Science and Technology (Guangzhou).

Preprint.

## ABSTRACT

KV-cache quantization reduces the memory footprint of LLM serving, but four-bit compression alone does not guarantee faster execution, as dequantization overhead can offset the benefits of reduced memory traffic. We present Dovetail, a representation–kernel–runtime co-design that enables efficient FP8 attention with persistent FP4 KV storage. By combining accuracy-preserving Key transformations with hardware-aligned quantization and fused attention kernels, Dovetail bridges the gap between low-bit compression and efficient matrix execution. Its runtime supports decode and append attention over a unified compressed KV cache. On H100, Dovetail achieves peak decode-attention speedups of 1.69× over FlashAttention-3 with FP8 KV and 2.02× over the fastest prior 4-bit kernel. Across five models from 7B to 70B, serving concurrency and decode-step throughput reach up to 1.91× and 1.77× those of FP8 KV, respectively, while maintaining model quality competitive with BF16 KV.

## 1 INTRODUCTION

Long-context large language model (LLM) serving is increasingly limited by the key–value (KV) cache. Unlike model weights, the KV cache grows with sequence length and the number of concurrent requests. The cache therefore bounds how many requests fit on a GPU, and since every decode step reads it in full, it also sets attention’s memory traffic. Reducing KV precision eases both pressures.

Eight-bit KV is the current practical operating point: serving engines support FP8 KV caches (vLLM Contributors, 2026), and FlashAttention-3 runs attention on FP8 Tensor Cores (Shah et al., 2024). Four bits would halve the cache again, and FP8 matrix units are a natural place to compute on it, for two reasons. First, they keep the other attention operands precise: FP4 attention kernels quantize Queries and softmax probabilities to four bits along with the cache (Zhang et al., 2025b), whereas FP8 matrix units hold them at eight bits. Second, FP8 matrix units are available across widely deployed GPU generations, whereas FP4 matrix units exist only on the newest architectures (Zhang et al., 2025b; Du et al., 2026; Chakrabarti et al., 2026).

Existing four-bit KV kernels, however, do not turn the smaller cache into faster attention. They dequantize the packed codes into 16-bit operands, or into INT8 ones in TurboAttention, before matrix multiplication, unpacking, scaling, and converting every element, and this work offsets the reduced memory traffic (Lin et al., 2025; Du et al., 2026; Kang et al., 2025). With equal KV memory on H100, SAW-INT4, KIVI, and Kitty fit 3.6–5.9× larger batches than FlashAttention-3 with FP16 KV, yet reach only 0.29–1.07× its attention throughput, while FP8 KV reaches 1.91×.

Existing work has two further limitations. First, accuracy and execution pull in opposite directions. Layouts that preserve four-bit accuracy, such as per-channel Key scales (Liu et al., 2024), rotations (Ashkboos et al., 2024; Zandieh et al., 2026), and mixed precision (Liao & Wen, 2026), complicate the matrix multiplication with extra scales, transformations, or formats, whereas the simple block scale that low-precision matrix units can apply afterward is dominated by outlier Key channels and loses accuracy. Second, existing low-bit kernels target decode: cached-prefix append, which processes many new tokens against the stored history, is either unsupported or served by dequantizing that history to 16 bits (Liu et al., 2024; Xia et al., 2026; Du et al., 2026; Jia et al., 2026). Efficient four-bit serving thus needs a KV representation that FP8 Tensor Cores consume directly, that stays accurate under block scales, and that serves both decode and append from one persistent cache.

We present Dovetail, a representation–kernel–runtime codesign that enables efficient FP8 attention with persistent FP4 KV storage on FP8-capable GPUs. Its central insight is to *align the persistent KV representation with the low-precision matrix execution path*: KV is stored as FP4 codes that widen exactly into FP8 Tensor Core operands, and quantization scales are applied where the two matrix multiplications admit them, so attention never reconstructs high-precision KV tiles. This is a design rule rather than an H100-specific kernel: it needs only FP8 matrix units, and on Blackwell, whose Tensor Cores accept mixed FP4 and FP8 operands, the same FP4 pages can in principle be consumed without widening. Dovetail has three components:

- **FP4 storage, FP8 execution.** KV is stored as packed E2M1 codes that widen exactly into E4M3 operands; Key scales are applied to the scores after $QK^\top$, and Value scales are folded into the FP8 probabilities and the online-softmax state. Decode and append kernels thus run both products on FP8 Tensor Cores without dequantizing KV.

- **Execution-aligned quantization.** Fixed post-RoPE Key centering and reciprocal Query–Key channel scaling, calibrated offline to minimize attention-output error, recover four-bit Key accuracy while keeping the symmetric block format that the FP8 kernels consume.

- **Paged serving for decode and append.** Decode and append share one FP4 page layout. The runtime integrates it with vLLM’s block tables and scheduler and adds a cache-manager policy for retaining FP16 KV during chunked prefill and preemption replay.

We evaluate Dovetail on H100 GPUs with kernel microbenchmarks, end-to-end serving in vLLM, and quality benchmarks. Its decode kernel is 1.39–1.69× faster than FlashAttention-3 with FP8 KV and 1.15–2.02× faster than the fastest prior four-bit kernel at every evaluated setting. Across five models from 7B to 70B, it serves 1.64–1.91× the concurrent requests of FP8 KV and achieves 1.25–1.77× its decode-step throughput at each method’s memory-limited concurrency under the 16K-in/512-out workload. On Qwen3-8B and Qwen3-32B, its quality is competitive with BF16 KV across reasoning, coding, and long-context benchmarks.

## 2 BACKGROUND

### 2.1 KV-Cached Attention

For head dimension $D$, attention computes

$$
S = \frac{QK^\top}{\sqrt{D}}, \qquad P = \mathrm{softmax}(S), \qquad O = PV, \tag{1}
$$

where softmax applies a causal or padding mask.

During LLM inference, Keys and Values from previous tokens are stored in a KV cache and reused by later attention operations. In the *prefill* stage, the prompt is processed and its K/V states are inserted into the cache. During autoregressive *decode*, one new token is processed at each step and its K/V states are appended to the existing cache.

Serving systems may also process multiple new tokens against an already cached prefix, which we refer to as *cached-prefix append* (Zheng et al., 2024; Ye et al., 2025); we call the attention it performs *append attention*. Modern LLMs commonly use grouped-query attention (GQA), where multiple Query heads share one KV head.

### 2.2 Low-Bit Quantization

Quantization maps high-precision values to a finite set of low-precision representations. Given a codebook $C$, a scale $s$, and a zero-point $z$, quantization and reconstruction can be expressed as

$$
q = \mathrm{round}_C\left(\frac{x}{s} + z\right), \qquad \hat{x} = s(q - z), \tag{2}
$$

where $\mathrm{round}_C$ maps a value to its nearest representable codebook element. The codebook may consist of uniformly spaced integers or nonuniform floating-point values, such as E2M1 FP4. Symmetric quantization uses a zero-centered codebook with $z = 0$, whereas asymmetric integer quantization introduces a zero-point offset that requires additional correction during computation.

Quantization parameters may be shared per tensor, token, channel, or block. Finer granularity improves accuracy at the cost of more metadata and scale handling.

## 3 DESIGN CHALLENGES

Reducing KV storage to four bits is a co-design problem rather than a compression problem alone. The persistent representation must remain numerically suitable for attention, map efficiently to GPU matrix execution, and remain usable as KV state grows inside a serving runtime. These objectives are tightly coupled: additional numerical flexibility can complicate execution, while a highly regular representation can impose stronger quantization constraints.

### 3.1 From KV Compression to Kernel Efficiency

Reducing KV storage does not necessarily accelerate attention. A smaller cache reduces memory traffic and admits larger batches, but attention throughput also depends on how compressed values are consumed by Tensor Cores. Before cached K/V participates in $QK^\top$ or $PV$, the stored representation must be mapped into operands accepted by the matrix engine, which may involve bit unpacking, scale handling, numerical reconstruction, format conversion, and layout preparation. On modern GPUs, Tensor Cores provide high throughput for supported matrix operations, so this non-MMA preparation can occupy a significant share of attention execution and offset the savings in KV traffic (Lin et al., 2025; Du et al., 2026; Kang et al., 2025).

Figure 1 illustrates this gap under the same KV memory. FlashAttention-3 FP8 fits a 2.0× larger batch than FlashAttention-3 FP16 and reaches 1.91× its attention throughput. SAW-INT4 (Jia et al., 2026), KIVI (Liu et al., 2024), and Kitty (Xia et al., 2026) fit 3.6×, 5.3×, and 5.9× larger batches, yet reach only 1.07×, 0.29×, and 0.92× of FP16 throughput. Translating higher compression into higher throughput requires co-designing the compressed representation with the attention kernel.

**Figure 1.** Maximum batch and throughput at equal KV memory: Qwen3-8B decode on one H100, 16,896 tokens per request.

A central consideration in such co-design is where quantization scales sit relative to the MMA reduction dimension. KIVI, for example, quantizes Keys per channel and Values per token to preserve numerical fidelity. For $QK^\top$, the reduction runs over Key channels. As Figure 2 shows, channel-wise Key scales vary within each dot product and cannot be applied after the MMA; they must be incorporated into the operands or handled through scale-aware accumulation, and a zero point adds a correction term to every output. Only a symmetric scale shared across the reduction dimension of an MMA tile, as in FlashAttention-3 FP8, allows the quantized dot product to be rescaled after the MMA.

For $PV$, the reduction instead runs over cached tokens, so the favorable and unfavorable scale layouts reverse. Token-varying Value scales, as in KIVI, vary within each dot product and must be accounted for within the multiplication or accumulation; asymmetric zero points impose an analogous correction. Value scales shared across the reduced tokens of a tile permit post-MMA rescaling. The kernel-side challenge is therefore to align scale granularity and zero-point handling with both $QK^\top$ and $PV$, enabling low-precision MMA without costly high-precision KV reconstruction. These constraints, however, restrict quantization flexibility and raise the accuracy challenge below.

**Figure 2.** One QK MMA tile under four Key quantization layouts, reducing over channels. $K^q$ holds the low-bit Key codes, $s$ the scales and $z$ the zero points; $\Sigma Q$ is the row sum of $Q$.

### 3.2 Accuracy–Execution Tradeoff at Four Bits

At four bits, a symmetric scale shared across the reduction dimension is costly: the largest elements of a block set its scale and leave few representable values for the rest. Post-RoPE Keys expose this cost directly. The top panel of Figure 3 shows that their dynamic range varies widely across channels, consistent with prior observations (Liu et al., 2024; Lin et al., 2025): a few outlier channels, such as 48 and 112, reach about four times the magnitude of a typical channel. These channels are also offset rather than symmetric, with almost all of their values negative. Because a block scale is shared along the channel dimension, these outliers set it for every channel in the block. The bottom panel shows the cost. With one scale per channel over 64 tokens, every channel has a relative error near 11%. Under the shared block scale, only the outlier channels retain this accuracy; the error of the median channel rises to 34%, and the smallest channels lose almost all of their values. Across all 288 KV heads of Qwen3-8B, the median channel’s error under the shared scale is 30%.

**Figure 3.** Key range (top) and FP4 error (bottom) per channel under symmetric per-block and per-channel scales over 64 tokens. Qwen3-8B, layer 14, KV head 4.

The remedies that fit this distribution are the layouts that Section 3.1 rules out. Per-channel scales (Liu et al., 2024) would reach the 11% error but vary within each $QK^\top$ dot product, and zero points that absorb the offset of channels such as 48 and 112 add a correction term to every output (Figure 2). Other adaptations, such as rotations (Ashkboos et al., 2024) and channel-aware mixed precision (Liao & Wen, 2026), improve fidelity but add operand transformations or additional formats to attention execution. The resulting question is: *how can an execution-aligned FP4 block format preserve numerical fidelity without adding scale domains or zero-point corrections to the MMA reduction?*

### 3.3 Decode and Append in LLM Serving

In a serving engine, the KV cache is persistent state: entries are appended as requests progress, and the stored history is read again by every later attention call of the request (Kwon et al., 2023; Zheng et al., 2024). These reads take two forms. Autoregressive decode processes one new token per request. Cached-prefix append processes many new tokens of a request against its stored history (Zheng et al., 2024; Ye et al., 2025); it arises during chunked prefill, multi-turn continuation, or recomputation of a preempted request. A compressed history must therefore serve both.

The two forms stress different resources. Decode uses each cached token in only a few dot products, one per Query head of its GQA group, so it is memory bound and gains directly from a four-bit read. Append reuses each KV tile across many Query tokens; it is compute bound, so reading fewer bytes saves little and its speed is set by Tensor Core throughput. Existing low-bit KV kernels, however, target decode: they either support only single-token queries or handle append by dequantizing the history to FP16 (Liu et al., 2024; Xia et al., 2026; Du et al., 2026; Jia et al., 2026). The serving challenge is therefore to consume one persistent compressed history efficiently in both regimes: saving memory traffic in decode while sustaining Tensor Core throughput in append, without re-encoding or reconstructing the history.

## 4 DOVETAIL DESIGN

Dovetail is a representation–kernel–runtime co-design for FP8 attention over a persistent FP4 KV cache. Its central principle is to separate code widening from numerical scale restoration. Packed FP4 codes are widened exactly into FP8 matrix operands, and no scale is applied to individual KV elements before MMA. Instead, each scale is moved to where it is constant along the reduction or attached to an operand the kernel produces anyway: Query and Key scales multiply the scores after $QK^\top$, Value scales are folded into the probability operand of $PV$, and channel-wise Key factors are folded into the Query. Compressed KV is thus consumed by FP8 Tensor Cores without reconstructing high-precision KV tiles; Figure 4 traces this dataflow from the cache write to the attention output.

Section 4.1 describes the FP4 representation and the scale-folded attention kernels that address the execution challenge of Section 3.1. Section 4.2 recovers the accuracy lost to shared block scales (Section 3.2) through fixed Query–Key transformations that keep the same representation. Section 4.3 integrates the compressed history into paged serving, where one persistent cache serves both decode and append (Section 3.3).

### 4.1 FP8 Attention over an FP4 KV Cache

**Execution-aligned representation.** The cache write stores Keys and Values as packed E2M1 FP4 pages with one symmetric FP16 scale per block. A block spans 64 consecutive tokens of one KV head across all channels; it is one cache page, so its scale is fixed once the page is written and the history is never re-encoded. The block shape follows the reductions of attention: a Key scale is constant along the channel reduction of $QK^\top$, a Value scale along each block of the token reduction of $PV$, and symmetric scales add no zero-point terms to either product. At attention time, the kernel quantizes Queries per row to E4M3FN (Figure 4, step 1) and widens the FP4 pages into FP8 operands (step 2). Widening is exact, because E4M3FN represents all eight E2M1 magnitudes $\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$, and it applies no scale, so no scaled FP16 KV tile is materialized and both products run as FP8 MMA (steps 3 and 6). Widening is cheap integer work because codes pack along each product’s reduction dimension (Section 5.4).

**Scale folding.** Each scale is applied where it is constant along a reduction. Both scales of $QK^\top$ are, so they multiply the scores (step 4): with $b(j)$ the block of token $j$,

$$
\hat{S}_{ij} = \frac{s_i^Q\, s_{b(j)}^K}{\sqrt{D}}\langle Q_i^q, K_j^q\rangle, \tag{3}
$$

and the scale product joins the multiplier that online softmax already applies to the scores. Each block of a tile receives its own factor before the running maximum $m_i$ is taken. $PV$ instead reduces over tokens, and $s_b^V$ changes at every block boundary inside the reduction, so restoring it after the MMA would need one accumulator or one output rescaling per block. Dovetail instead folds it into the only $PV$ operand the kernel produces, the probabilities, as they are rounded to FP8 (step 5):

$$
P_{ij}^q = \mathrm{round}_8\left(c\,\frac{w_{ij}\, s_{b(j)}^V}{r}\right), \tag{4}
$$

where $w_{ij}$ is the unnormalized softmax weight relative to $m_i$, $c = 16$ is a fixed multiplier and $r$ is a reference Value scale. Carrying the ratio $s_b^V/r$ instead of $s_b^V$ keeps $P^q$ within the E4M3FN range. Each tile’s $PV$ MMA starts with a zeroed FP32 accumulator $A_{\text{tile}}$ (step 6). The kernel updates $r$ only when a block’s scale moves far from it. It rescales the running numerator $A$ when $r$ or $m_i$ changes, then adds $A_{\text{tile}}$ in FP32. The tile reset limits the effect of Tensor Core accumulation precision to one tile. Each block’s row sum is multiplied by $r/s_b^V$ before it enters the normalizer $\ell_i$. After the last tile, $rA/\ell_i$ gives the normalized history output $O_h$, and the kernel exports its LSE (step 7).

**Figure 4.** Dovetail from the cache write to the attention output. Steps are numbered in the order of the append kernel; the two shades mark blocks $b$ and $b+1$ of one tile.

**Tensor Core mapping.** FP8 WGMMA requires both shared-memory operands to be contiguous along the reduction and, unlike FP16, cannot transpose an operand on load. Each page is therefore laid out for its product, Keys with channels contiguous along token rows and Values with tokens contiguous along channel rows, and is widened directly into the operand that Figure 4 draws above each product, so no KV tile is transposed. Pages are also head-major: each (page, KV head) pair is one contiguous 4 KB block at head dimension 128, staged by one asynchronous copy, whereas the FP16 paged cache interleaves all KV heads within each token. Append places Query rows along WGMMA’s $M$ dimension, 64 per warpgroup; the warpgroups of a thread block share each widened KV tile, and $P^q$ passes from registers directly to the $PV$ MMA. Decode has too few Query rows to fill $M$, so it evaluates the transposed products $S^\top = KQ^\top$ and $O^\top = V^\top P^\top$, with the KV tile along $M$ and the GQA group, padded to 8, along $N$ (inset). Transposing a product swaps its operands but not its reduction dimension, so both mappings read the same pages. Both kernels load the next tile asynchronously while the current one computes. Append also widens it there, on a producer warpgroup, while decode widens each tile just before its MMAs; decode is memory-bound, so widening hides under the page stream. Both kernels split long histories across thread blocks whose partial outputs merge by LSE.

**Algorithm 1** Offline calibration of one KV head. **Require:** post-RoPE $Q, K, V$ of a calibration set

1. $\mu \leftarrow \mathrm{mean}(K)$, $K \leftarrow K - \mu$
2. $a \leftarrow \mathrm{P99}(|K|)$
3. $O \leftarrow \mathrm{Attn}(Q, K, V)$
4. **for** $\alpha \in \{0, 0.05, \ldots, 1\}$ **do**
5. $\quad \Lambda \leftarrow \mathrm{diag}(a^\alpha)$
6. $\quad \widehat{Q} \leftarrow Q_8(Q\Lambda)\Lambda^{-1}$, $\widehat{K} \leftarrow Q_4(K\Lambda^{-1})\Lambda$
7. $\quad E_\alpha \leftarrow \|\mathrm{Attn}(\widehat{Q}, \widehat{K}, V) - O\|/\|O\|$
8. **end for**
9. **return** $\mu$, $\lambda = a^{\alpha^*}$ with $\alpha^* = \arg\min_\alpha E_\alpha$

### 4.2 Accuracy-Preserving Quantization

The block scales of Section 4.1 are shared across channels, so at four bits the few outlier Key channels of Section 3.2 set the scale for every other channel and leave it few codes. Dovetail therefore smooths the Keys before quantization with two fixed per-channel transformations, calibrated offline per KV head by Algorithm 1 (Figure 4, offline box).

**Centering and reciprocal scaling.** We center the post-RoPE Keys by a channel mean $\mu$ and move a per-channel factor from the Keys to the Queries:

$$
Q' = Q\Lambda, \qquad K' = (K - \mathbf{1}\mu^\top)\Lambda^{-1}, \tag{5}
$$

with $\Lambda = \mathrm{diag}(\lambda)$ positive. As in SageAttention (Zhang et al., 2025c), centering shifts every logit of a Query row by the same constant, which softmax ignores, and the factors cancel in each dot product, so attention is unchanged before quantization. The Query absorbs $\Lambda$ cheaply: FP8 keeps nearly the same relative precision at any channel magnitude, whereas FP4 Keys share one scale per block. The factors are $\lambda = a^\alpha$, where $a$ is a per-channel range of the centered Keys and $\alpha \in [0, 1]$ trades error between channels: dividing channel $c$ by $\lambda_c$ shrinks its share of the block range but multiplies its rounding error by $\lambda_c$ once the Query undoes the factor, and every logit weights that error by the Query’s magnitude in channel $c$. The best $\alpha$ thus depends on the Queries and the softmax, so we select it by the attention-output error, following AWQ (Lin et al., 2024). QServe scales Keys with factors shared by each RoPE channel pair (Lin et al., 2025); ours are per channel. Keys are transformed once when their page is written, so the only runtime cost is scaling the Queries during their quantization (step 1).

**Figure 5.** Attention-output error and excess perplexity as each Key transformation is added (Qwen3-8B, WikiText-2); brackets give each step’s change.

**Output-based calibration.** Algorithm 1 runs offline per KV head on post-RoPE activations of a calibration set. It sets $\mu$ to the channel mean of the Keys and $a$ to the 99th-percentile magnitude of each centered channel, then picks $\alpha$ from a grid by the relative attention-output error. Each candidate quantizes Queries and Keys as the kernels do, $Q_8$ to FP8 per Query row and $Q_4$ to FP4 per 64-token Key block, while Values stay exact, so the error reflects only what $\lambda$ controls. Centering and calibrated scaling together cut the attention-output error from 0.206 to 0.152 and the excess perplexity from 0.102 to 0.034 (Figure 5).

### 4.3 Persistent Paged Serving

Dovetail runs as the attention backend of a paged serving engine (vLLM in our implementation) and reuses its block tables and scheduling (Kwon et al., 2023), with a separate cache manager for FP16 KV allocation and retention. On the compressed-history path, each request keeps its history as write-once FP4 pages plus FP16 KV for the attention sink and live tail (Figure 6). Two choices let these pages persist: Keys are stored in one static form, and decode and append read one layout.

**Figure 6.** KV of one request on the compressed-history path. Full FP16 tail pages are quantized to FP4; each fused kernel reads the FP4 pages with FP8 MMA and the FP16 tokens with FP16 MMA, then merges the two.

**Static Key form.** The FP4 Key cache stores Keys as $(K - \mathbf{1}\mu^\top)\Lambda^{-1}$ (Equation 5). Post-RoPE Keys are centered on entry, FP16 ones included, so both parts use the same score offset. Because $\mu$ and $\Lambda$ are fixed offline, a page’s codes and scales are final once written; a running mean of the growing sequence would drift and force written pages to be re-encoded. The page writer scales Keys by $\Lambda^{-1}$ and packs completed pages during prefill or before decode first reads them as FP4. The manager releases FP16 blocks as they leave the live window. By default, the first 64 tokens stay in FP16 as an attention sink (Xiao et al., 2024), so decode reads at most 128 FP16 tokens per layer, including the current token.

**One layout for decode and append.** Each page is laid out once for the FP8 products of Section 4.1; neither decode nor append converts, transposes or dequantizes the history. With $N$ cached tokens, the default boundary $h = 64\lfloor N/64\rfloor$ ends the last full page. Decode ($T = 1$ new token) and cached-prefix append ($T > 1$) each use a fused kernel: it reads the FP4 pages in $[64, h)$ with FP8 MMA, reads the sink $[0, \min(h, 64))$ and the tail $[h, N+T)$ with FP16 MMA, and merges the two partial outputs by their LSE (step 8). Append applies a causal mask and zeros padded Values before $PV$. The two parts partition $[0, N+T)$, and $h$ is fixed when the call starts, so a page completed by the call’s own tokens is read from FP16 this time. Decode gains from the four-bit read and append uses FP8 MMA over the same pages.

The first prefill chunk uses FP16 FlashAttention-3. Later chunks read either a retained FP16 prefix or FP4 history with the fused append kernel. Admission and FP16 retention use the full prefill length, including any generated tokens replayed after preemption.

## 5 EVALUATION

### 5.1 Settings

**Models.** Kernel measurements use the attention shape of Qwen3-8B (GQA). Serving experiments cover Llama-2-7B, Qwen3-8B, Qwen3-32B, Qwen3-30B-A3B (MoE) and Llama-3.3-70B with BF16 weights. Model quality is evaluated on Qwen3-8B and Qwen3-32B.

**Figure 7.** Kernel performance: context and batch scaling on the GQA-4 shape. Each sweep shows four of its eight measured settings; the text quotes all eight.

**Benchmarks.** Quality is measured with the Language Model Evaluation Harness (Gao et al., 2024) on GSM8K (Cobbe et al., 2021) (strict match), MATH-500 (Hendrycks et al., 2021; Lightman et al., 2024), MMLU-Pro (Wang et al., 2024) (5-shot chain of thought), GPQA Diamond (Rein et al., 2024) (avg@8), AIME 2025 (avg@16 over 30 problems, thinking enabled with a 24K-token generation budget) and HumanEval (Chen et al., 2021) (pass@1), and at long context on LongBench (Bai et al., 2024) (16 English subsets), RULER (Hsieh et al., 2024) (13 subsets at 32K) and WikiText-2 perplexity (Merity et al., 2017) over 4096-token windows. Sampled metrics use temperature 0.6.

**Baselines.** All experiments run on H100 80 GB GPUs. We implement our decode and append attention kernels in TileLang (Wang et al., 2025). End to end, Dovetail is an attention backend for vLLM and is compared with vLLM’s 16-bit and FP8 KV caches on its FlashAttention-3 backend, with the scheduler unchanged, and with SAW-INT4 (Jia et al., 2026) in its own SGLang implementation. The kernel comparison runs the same FlashAttention-3 kernels standalone, in FP16 and FP8, and adds three 4-bit KV kernels, BitDecoding (Du et al., 2026), SAW-INT4 and Kitty (Xia et al., 2026); BitDecoding and Kitty have no serving-engine integration, so they appear in kernel comparisons only. TurboQuant (Zandieh et al., 2026) is evaluated only for accuracy, as its vLLM kernels are not performance-optimized. These formats differ from ours, but all store at most about four bits per element, as ours does. The KV-split counts of FlashAttention-3 and SAW-INT4 are swept per setting and the fastest value reported, while ours come from closed-form rules without per-setting search; each kernel point is the median of three processes.

### 5.2 Kernel Performance

**Single-query decode.** Dovetail is the fastest of the six kernels at all 15 settings of the two sweeps (Figure 7, top). Its advantage over FP16 grows along both axes, from 1.89× at $L = 16K$, $B = 1$ to 2.93× at $L = 2048K$ and 3.10× at $B = 128$. Over FP8 the lead is a steadier 1.39–1.69×, since FP8 halves the same traffic that we quarter. In the context sweep, BitDecoding starts below FP16 and gains with length, narrowing our lead over it from 2.08× to 1.15× at $L = 2048K$. Across both sweeps, our lead over the fastest 4-bit baseline is 1.15–2.02×, using the faster baseline measurement where the sweeps overlap. SAW-INT4 stays within 0.91–1.13× of FP16, and Kitty never reaches it.

**Append attention.** With 1024 Query tokens per request the operation is compute bound (Figure 7, bottom), and a four-bit read saves less of the total time. Dovetail reaches 1.12–1.33× FP16 and 1.10–1.15× FP8 throughput over the 15 sweep settings. Of the 4-bit baselines only SAW-INT4 can append to a compressed history, and it first reconstructs the history into FP16 for FlashAttention-3: it reaches 0.91–1.00× FP16 and faults at the two largest settings. Dovetail appends directly from FP4 pages without a history-sized FP16 workspace (Section 5.3).

### 5.3 End-to-End Serving

**Setup.** Two workloads of the same length separate the effect of prefill: 16K-token prompts with 512 generated tokens at a fixed concurrency $B$, and the transpose, 512 in and 16K out. A request holds the same 16,896 tokens of KV either way. For each method, $B_{\max}$ is the highest measured concurrency at which both workloads reach $B$ running requests without preemption. The decode-step rate, $B$ over the median inter-token latency, excludes prefill and is primary, reflecting disaggregated decode performance; the end-to-end rate, output tokens over wall-clock time, includes it.

**Concurrency and decode throughput.** Measured $B_{\max}$ is 3.29–3.82× FP16 and 1.64–1.91× FP8 across the five models. At those operating points (Figure 8) the decode-step rate is 2.08–2.86× FP16 and 1.25–1.77× FP8 at 16K in and 512 out, and 2.37–2.78× and 1.49–1.67× at 512 in and 16K out. Dovetail is the fastest of the four caches on every model under both workloads. SAW-INT4 holds 3.30–3.57× FP16’s concurrency, 0.93–1.04× ours, and its decode kernel runs at about FP16’s speed (Section 5.2). Its decode-step rate reaches 1.07–1.99× FP16 and 0.66–1.21× FP8, and Dovetail leads it by 1.28–2.68×.

**Figure 8.** End-to-end serving: decode-step throughput at each method’s own memory-limited concurrency $B_{\max}$. Llama-2-7B is run at 16K, beyond its native context.

**End-to-end throughput.** At 16K in and 512 out, prefill accounts for much of the wall-clock time, and the end-to-end lead over FP8 is 1.06–1.40×. At 512 in and 16K out the decode-step and end-to-end rates agree within 5.3% across the vLLM configurations, and Dovetail leads end to end by 2.38–2.79× FP16 and 1.48–1.67× FP8; on Llama-3.3-70B the lead over FP8 grows from 1.07× to 1.56×.

**Latency–throughput tradeoff.** Figure 9a sweeps the concurrency on Qwen3-8B at 512 in and 16K out. At FP16’s measured ceiling of $B = 24$, Dovetail delivers 1.37× FP16’s and 1.17× FP8’s end-to-end throughput at a P99 TPOT of 12.8 ms against 17.6 and 15.0 ms. At each method’s own measured ceiling (24, 48 and 88) Dovetail reaches 2.64× FP16 and 1.53× FP8. SAW-INT4 tracks FP16 up to $B = 24$ and peaks at $B = 83$ with 0.84× FP8’s peak throughput, at a P99 TPOT of 42.5 ms against our 24.4 ms at $B = 88$.

**Under load.** Under Poisson arrivals (Figure 9b) Dovetail keeps at least 90% of requests within the SLO up to 1.25 requests per second, against 1.0 for FP8, 0.75 for SAW-INT4 and 0.5 for FP16. At each method’s first load below that target, median TTFT exceeds its limit for FP16 and FP8, and median TPOT does so for the 4-bit caches. A single 128K-token prompt prefilled in 8K-token chunks reaches its first token in 12.46 s, against 12.08 s for FP16 on the same GPU. Peak device memory is the same at 32K, 64K and 128K tokens.

**Figure 9.** Serving on Qwen3-8B. (a) Concurrency swept up to each method’s $B_{\max}$ at 512 in and 16K out. (b) Poisson arrivals at 8K in and 2K out, with an SLO of TTFT $\le$ 2 s and TPOT $\le$ 50 ms. (c) Decode kernels on one H100 by warp instructions per HBM byte; the roof is the issue rate over the HBM bandwidth.

### 5.4 Execution Analysis

**Setup.** Decode kernels are captured with Nsight Compute at three points of Section 5.2 ($B = 1$, $L = 128K$; $B = 32$ and 128, $L = 16K$) at the same split counts, summing all kernels of one call. The FP16, FP8 and Dovetail servers of Section 5.3 are traced with vLLM’s torch profiler over one 16K-token prefill and 100 decode steps of one wave of 16K-token requests at or just below each method’s serving ceiling. *Idle* is step wall time minus GPU-busy time.

**The instruction budget of a four-bit cache.** An H100 issues about 0.29 warp instructions in the time its HBM delivers one byte. A decode kernel that reads a four-bit cache therefore has about 4.7 thread instructions per KV element to stream at peak, against 9 for FP8 and 19 for FP16, and everything it does per element—widening, scaling, its share of the softmax, address arithmetic—must fit in that budget. Figure 9c places the FlashAttention-3, SAW-INT4 and Dovetail kernels against it. FlashAttention-3 issues 0.04 (FP16) and 0.12 (FP8) warp instructions per byte and streams at 73–96% of peak. Dovetail issues 0.24–0.25, half of it widening, and still streams at 71–77% for $B \ge 32$; at $B = 1$ it reaches 54%, with the merge of the split history taking 15% of the call. SAW-INT4, which dequantizes every element with an FP32 scale and zero point, issues 0.42–0.58, 1.4–2.0 times the budget, and streams at 23–39%. BitDecoding, the strongest 4-bit baseline of Section 5.2, is limited by register pressure instead: its main kernel holds 242 registers per thread, which caps it at two thread blocks and 11–12% of the warp slots per SM, too few warps to hide HBM latency, and it streams at 40–71% of peak. Because Dovetail’s widening applies no scale, and each scale is applied once per score or per probability rather than once per element (Section 4.1), the four-bit read fits the budget in a 64-register kernel with 35.4% achieved occupancy at $B = 32$.

**From decode to append.** Timed at $B = 8$, $L = 32K$ with more Query tokens per request, throughput relative to FP8 moves from 1.56× at decode to 1.10–1.13× once 64 or more Query rows share a KV head and the append kernel takes over. At 1024 Query tokens, code widening is 23.6% of its issued instructions in a kernel whose issue slots are 53.6% busy.

**In the serving step.** At the profiled batches (Figure 10), attention dominates the decode step and costs 0.80, 0.46 and 0.27 ms per request for FP16 at $B = 23$, FP8 at 47 and Dovetail at 88, and the whole step 1.07, 0.61 and 0.41 ms. The write-side page quantization adds 0.04 ms per request to the step and takes 5.2% of the GPU time window for a 16K prefill.

**Figure 10.** Per-request breakdown of a Qwen3-8B decode step at 16.4K context at or just below each method’s serving ceiling.

### 5.5 Model Quality

Table 1 reports quality on Qwen3-8B and Qwen3-32B. Within each model the rows share prompts and scoring rules; the FP8 row is FlashAttention-3’s full-FP8 path, which holds Q, K, V and the probabilities in E4M3. On GSM8K, MATH-500, GPQA Diamond and HumanEval it is within 2.2 points of BF16 KV at both scales, where FP8 KV is also within about 2.2. LongBench stays within 0.48 points and perplexity within 0.030 and 0.076. Among the three 4-bit caches on Qwen3-8B none is uniformly ahead: TurboQuant is 2.28 points below BF16 KV on GSM8K and 0.26 above it in perplexity, and SAW-INT4 is 3.05 points below on HumanEval, while the FP4 pages of Dovetail store 4.0 bits per element against TurboQuant’s 4.19.

**Table 1.** Model quality with BF16, FP8 and Dovetail’s FP4 KV cache, and on Qwen3-8B with the TurboQuant and SAW-INT4 4-bit caches (benchmarks in Section 5.1). All entries except perplexity are percentages, and higher is better. AIME25 is avg@16.

| Model | Method | GSM8K | MATH-500 | MMLU-Pro | GPQA | AIME25 | HumanEval | LongBench | RULER | Perplexity ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | BF16-KV | 87.57 | 80.80 | 61.93 | 56.57 | 61.67 | 83.54 | 36.33 | 89.62 | 9.002 |
| | FP8-KV | 87.11 | 82.20 | 61.97 | 54.67 | 59.58 | 84.76 | 36.00 | 89.55 | 9.000 |
| | TurboQuant | 85.29 | 79.80 | 61.34 | 56.44 | 60.21 | 85.37 | 35.80 | 88.79 | 9.258 |
| | SAW-INT4 | 86.73 | 79.80 | 60.41 | 55.62 | 61.88 | 80.49 | 35.40 | 88.82 | 9.033 |
| | Dovetail | 87.19 | 83.00 | 60.80 | 55.11 | 61.88 | 85.37 | 35.85 | 88.33 | 9.032 |
| Qwen3-32B | BF16-KV | 72.40 | 87.40 | 70.51 | 64.96 | 71.46 | 89.02 | 30.92 | 92.40 | 7.016 |
| | FP8-KV | 72.18 | 85.60 | 70.20 | 62.75 | 70.00 | 90.85 | 31.32 | 92.71 | 7.061 |
| | Dovetail | 72.40 | 86.40 | 70.00 | 63.70 | 68.75 | 90.24 | 31.07 | 91.25 | 7.093 |

On MMLU-Pro Dovetail is 1.13 and 0.52 points below BF16 KV, between TurboQuant’s 0.59 and SAW-INT4’s 1.52 on Qwen3-8B. On the RULER mean it is 1.29 and 1.15 points lower. Three subsets account for most of the gap on Qwen3-8B, and one accounts for about three quarters on Qwen3-32B.

On AIME25, Dovetail scores 61.88 on Qwen3-8B and 68.75 on Qwen3-32B, compared with 61.67 and 71.46 for BF16 KV.

## 6 RELATED WORK

**KV-cache quantization.** Prior work improves low-bit KV fidelity through per-channel Keys (KIVI, KVQuant) (Liu et al., 2024; Hooper et al., 2024), residual compensation (GEAR) (Kang et al., 2024), rotations and vector quantization (QuaRot, TurboQuant) (Ashkboos et al., 2024; Zandieh et al., 2026), and adaptive channel precision that mixes bit widths or formats in one cache (ChanMix, Kitty) (Liao & Wen, 2026; Xia et al., 2026), at the cost of heterogeneous scales and formats inside the attention kernel. Dovetail keeps uniform symmetric FP4 blocks and adapts smoothing and centering from weight and activation quantization (Xiao et al., 2023; Lin et al., 2024), QServe’s SmoothAttention and SageAttention’s Key centering (Lin et al., 2025; Zhang et al., 2025c): its fixed post-RoPE Key centering and reciprocal Query–Key scaling are calibrated against attention-output error without updating cached Keys.

**Low-bit attention and serving.** SageAttention (Zhang et al., 2025c;a;b) and ScaleSearch (Gupta et al., 2026) quantize 16-bit KV on the fly within each attention call, and FlashAttention-3 (Shah et al., 2024) computes on FP8 KV; none keeps a compressed cache. Kernels over a persistent 4-bit cache instead convert stored codes at every step: QServe computes on FP16 CUDA cores (Lin et al., 2025), BitDecoding reconstructs INT4 KV into FP16 operands for Hopper WGMMA (Du et al., 2026), TurboAttention reconstructs INT4/INT2 KV into INT8 operands (Kang et al., 2025), and vLLM’s implementation of TurboQuant (Zandieh et al., 2026) looks up every code on CUDA cores, rebuilds the history in FP16 for appends of more than 128 tokens, and keeps the first and last two layers in BF16. Dovetail widens E2M1 codes into E4M3 operands and folds the scales into score processing and accumulation, so no reconstruction precedes the MMA, and unlike designs that rely on the FP4 matrix support of Blackwell and CDNA4, including TensorRT-LLM’s NVFP4 KV cache (Zhang et al., 2025b; Du et al., 2026; Chakrabarti et al., 2026; NVIDIA, 2025), it needs only FP8 matrix units. Among serving engines, vLLM and SGLang (Kwon et al., 2023; Zheng et al., 2024) offer FP8 KV caches (vLLM Contributors, 2026); Kitty pages mixed-precision KV (Xia et al., 2026), and SAW-INT4 writes INT4 KV in SGLang but reconstructs it into a high-precision workspace for append (Jia et al., 2026). Dovetail consumes the FP4 history directly for both decode and cached-prefix append in a paged engine.

## 7 CONCLUSION

We presented Dovetail, a representation–kernel–runtime codesign that runs FP8 attention directly over a persistent FP4 KV cache. Its FP4 codes widen exactly into FP8 Tensor Core operands and its scales are applied where the two matrix products admit them, so attention never reconstructs high-precision KV tiles. Offline-calibrated Key centering and Query–Key scaling keep this block format accurate, and one paged cache serves both decode and append without scheduler changes. In the H100 decode sweeps, the kernel is up to 3.10× as fast as FP16 and 1.69× as fast as FP8 FlashAttention-3, and 1.15–2.02× as fast as the fastest prior four-bit kernel. In vLLM across five models, the FP4 cache serves 1.64–1.91× the concurrent requests of FP8 KV and achieves 1.25–1.77× its decode-step rate at each method’s memory-limited concurrency, with quality close to BF16 KV. Our H100/vLLM design needs only FP8 matrix units and page-granular scales, suggesting applicability to other paged engines and FP8-capable GPUs.

## REFERENCES

- Ashkboos, S., Mohtashami, A., Croci, M. L., Li, B., Cameron, P., Jaggi, M., Alistarh, D., Hoefler, T., and Hensman, J. QuaRot: Outlier-free 4-bit inference in rotated LLMs. In *Advances in Neural Information Processing Systems*, volume 37, 2024.

- Bai, Y., Lv, X., Zhang, J., Lyu, H., Tang, J., Huang, Z., Du, Z., Liu, X., Zeng, A., Hou, L., Dong, Y., Tang, J., and Li, J. LongBench: A bilingual, multitask benchmark for long context understanding. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics*, 2024.

- Chakrabarti, I., Limpus, D., Rana, A. G., Bao, B., Tiwari, S., Crepaldi, T., and Sirasao, A. UltraQuant: 4-bit KV caching for context-heavy agents. arXiv:2606.20474, 2026.

- Chen, M., Tworek, J., Jun, H., Yuan, Q., Pinto, H. P. d. O., Kaplan, J., Edwards, H., Burda, Y., Joseph, N., Brockman, G., Ray, A., Puri, R., Krueger, G., Petrov, M., Khlaaf, H., Sastry, G., Mishkin, P., Chan, B., Gray, S., Ryder, N., Pavlov, M., Power, A., Kaiser, L., Bavarian, M., Winter, C., Tillet, P., Such, F. P., Cummings, D., Plappert, M., Chantzis, F., Barnes, E., Herbert-Voss, A., Guss, W. H., Nichol, A., Paino, A., Tezak, N., Tang, J., Babuschkin, I., Balaji, S., Jain, S., Saunders, W., Hesse, C., Carr, A. N., Leike, J., Achiam, J., Misra, V., Morikawa, E., Radford, A., Knight, M., Brundage, M., Murati, M., Mayer, K., Welinder, P., McGrew, B., Amodei, D., McCandlish, S., Sutskever, I., and Zaremba, W. Evaluating large language models trained on code. arXiv:2107.03374, 2021.

- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., and Schulman, J. Training verifiers to solve math word problems. arXiv:2110.14168, 2021.

- Du, D., Cao, S., Cheng, J., Mai, L., Cao, T., and Yang, M. BitDecoding: Unlocking tensor cores for long-context LLMs with low-bit KV cache. In *IEEE International Symposium on High Performance Computer Architecture*, pp. 1–13, 2026. doi: 10.1109/HPCA68181.2026.11408481.

- Gao, L., Tow, J., Abbasi, B., Biderman, S., Black, S., DiPofi, A., Foster, C., Golding, L., Hsu, J., Le Noac’h, A., Li, H., McDonell, K., Muennighoff, N., Ociepa, C., Phang, J., Reynolds, L., Schoelkopf, H., Skowron, A., Sutawika, L., Tang, E., Thite, A., Wang, B., Wang, K., and Zou, A. The language model evaluation harness. Zenodo, 2024.

- Gupta, T., Prairie, H., Wu, X., Abhyankar, R., Wu, Q., Silveria, A., Ponnusamy, P., Wang, J., Athiwaratkun, B., Song, L., Dao, T., Fu, D. Y., and De Sa, C. Search your block floating point scales! In *Proceedings of Machine Learning and Systems*, volume 8, pp. 1383–1398, 2026.

- Hendrycks, D., Burns, C., Kadavath, S., Arora, A., Basart, S., Tang, E., Song, D., and Steinhardt, J. Measuring mathematical problem solving with the MATH dataset. In *Advances in Neural Information Processing Systems, Datasets and Benchmarks Track*, 2021.

- Hooper, C., Kim, S., Mohammadzadeh, H., Mahoney, M. W., Shao, Y. S., Keutzer, K., and Gholami, A. KVQuant: Towards 10 million context length LLM inference with KV cache quantization. In *Advances in Neural Information Processing Systems*, volume 37, 2024. doi: 10.52202/079017-0040.

- Hsieh, C.-P., Sun, S., Kriman, S., Acharya, S., Rekesh, D., Jia, F., Zhang, Y., and Ginsburg, B. RULER: What’s the real context size of your long-context language models? In *Conference on Language Modeling*, 2024.

- Jia, J., Li, J., Zhou, Z., Heo, J. H., Wang, J., Dao, T., Song, S. L., Athiwaratkun, B., Xu, C., Zhang, T., and Wu, X. SAW-INT4: System-aware 4-bit KV-cache quantization for real-world LLM serving. arXiv:2604.19157, 2026.

- Kang, H., Zhang, Q., Kundu, S., Jeong, G., Liu, Z., Krishna, T., and Zhao, T. GEAR: An efficient error reduction framework for KV cache compression in LLM inference. In *Proceedings of The 4th NeurIPS Efficient Natural Language and Speech Processing Workshop*, volume 262, pp. 305–321. PMLR, 2024.

- Kang, H., Bharadwaj, S., Hensman, J., Krishna, T., Rühle, V., and Rajmohan, S. TurboAttention: Efficient attention approximation for high throughputs LLMs. In *Proceedings of Machine Learning and Systems*, volume 7, 2025.

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with PagedAttention. In *Proceedings of the 29th Symposium on Operating Systems Principles*, pp. 611–626, 2023. doi: 10.1145/3600006.3613165.

- Liao, C. and Wen, Z. Channel-aware mixed-precision quantization for efficient long-context inference. In *International Conference on Learning Representations*, 2026.

- Lightman, H., Kosaraju, V., Burda, Y., Edwards, H., Baker, B., Lee, T., Leike, J., Schulman, J., Sutskever, I., and Cobbe, K. Let’s verify step by step. In *International Conference on Learning Representations*, 2024.

- Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., and Han, S. AWQ: Activation-aware weight quantization for on-device LLM compression and acceleration. In *Proceedings of Machine Learning and Systems*, volume 6, 2024.

- Lin, Y., Tang, H., Yang, S., Zhang, Z., Xiao, G., Gan, C., and Han, S. QServe: W4A8KV4 quantization and system co-design for efficient LLM serving. In *Proceedings of Machine Learning and Systems*, volume 7, 2025.

- Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., and Hu, X. KIVI: A tuning-free asymmetric 2bit quantization for KV cache. In *Proceedings of the 41st International Conference on Machine Learning*, volume 235, pp. 32332–32344. PMLR, 2024.

- Merity, S., Xiong, C., Bradbury, J., and Socher, R. Pointer sentinel mixture models. In *International Conference on Learning Representations*, 2017.

- NVIDIA. Optimizing inference for long context and large batch sizes with NVFP4 KV cache. NVIDIA Technical Blog, 2025. URL https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache. Accessed October 29, 2026.

- Rein, D., Hou, B. L., Stickland, A. C., Petty, J., Pang, R. Y., Dirani, J., Michael, J., and Bowman, S. R. GPQA: A graduate-level google-proof Q&A benchmark. In *Conference on Language Modeling*, 2024.

- Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., and Dao, T. FlashAttention-3: Fast and accurate attention with asynchrony and low-precision. In *Advances in Neural Information Processing Systems*, volume 37, 2024.

- vLLM Contributors. Quantized KV cache. vLLM documentation, 2026. URL https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/. Accessed September 21, 2026.

- Wang, L., Cheng, Y., Shi, Y., Tang, Z., Mo, Z., Xie, W., Ma, L., Xia, Y., Xue, J., Yang, F., and Yang, Z. TileLang: A composable tiled programming model for AI systems. *arXiv preprint arXiv:2504.17577*, 2025.

- Wang, Y., Ma, X., Zhang, G., Ni, Y., Chandra, A., Guo, S., Ren, W., Arulraj, A., He, X., Jiang, Z., Li, T., Ku, M., Wang, K., Zhuang, A., Fan, R., Yue, X., and Chen, W. MMLU-Pro: A more robust and challenging multitask language understanding benchmark. In *Advances in Neural Information Processing Systems, Datasets and Benchmarks Track*, 2024.

- Xia, H., Wu, X., Li, J., Wu, T.-c., Wang, J., Wang, J., Li, C., Singhal, A., Shah, A. D., Ariyak, A., Zhuang, D., Zhou, Z., Athiwaratkun, B., Zheng, Z., and Song, S. L. Kitty: Accurate and efficient 2-bit KV cache quantization with dynamic channel-wise precision boost. In *Proceedings of Machine Learning and Systems*, volume 8, pp. 511–525, 2026.

- Xiao, G., Lin, J., Seznec, M., Wu, H., Demouth, J., and Han, S. SmoothQuant: Accurate and efficient post-training quantization for large language models. In *Proceedings of the 40th International Conference on Machine Learning*, volume 202, pp. 38087–38099. PMLR, 2023.

- Xiao, G., Tian, Y., Chen, B., Han, S., and Lewis, M. Efficient streaming language models with attention sinks. In *International Conference on Learning Representations (ICLR)*, 2024.

- Ye, Z., Chen, L., Lai, R., Lin, W., Zhang, Y., Wang, S., Chen, T., Kasikci, B., Grover, V., Krishnamurthy, A., and Ceze, L. FlashInfer: Efficient and customizable attention engine for LLM inference serving. In *Proceedings of Machine Learning and Systems*, volume 7, 2025.

- Zandieh, A., Daliri, M., Hadian, M., and Mirrokni, V. TurboQuant: Online vector quantization with near-optimal distortion rate. In *International Conference on Learning Representations*, 2026.

- Zhang, J., Huang, H., Zhang, P., Wei, J., Zhu, J., and Chen, J. SageAttention2: Efficient attention with thorough outlier smoothing and per-thread INT4 quantization. In *Proceedings of the 42nd International Conference on Machine Learning*, volume 267, pp. 75097–75119. PMLR, 2025a.

- Zhang, J., Wei, J., Wang, H., Zhang, P., Xu, X., Huang, H., Jiang, K., Chen, J., and Zhu, J. SageAttention3: Microscaling FP4 attention for inference and an exploration of 8-bit training. In *Advances in Neural Information Processing Systems*, volume 38, pp. 53901–53931, 2025b.

- Zhang, J., Wei, J., Zhang, P., Zhu, J., and Chen, J. SageAttention: Accurate 8-bit attention for plug-and-play inference acceleration. In *International Conference on Learning Representations*, 2025c.

- Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., and Sheng, Y. SGLang: Efficient execution of structured language model programs. In *Advances in Neural Information Processing Systems*, volume 37, 2024. doi: 10.52202/079017-2000.
