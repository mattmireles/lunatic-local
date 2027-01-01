# Vec-LUT: Vector Table Lookup for Parallel Ultra-Low-Bit LLM Inference on Edge Devices

> **Paper metadata**
>
> - **Authors:** Xiangyu Li, Chengyu Yin, Weijun Wang, Jianyu Wei, Ting Cao, Yunxin Liu
> - **Venue/status:** Proceedings of the 24th Annual International Conference on Mobile Systems, Applications and Services
> - **Published:** 2026-06-20; arXiv 2025-12-06; revision 2026-04-14
> - **Identifier:** DOI 10.1145/3745756.3809200; arXiv:2512.06443v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2512.06443v2) · [Publication](https://doi.org/10.1145/3745756.3809200)
> - **Ingest source:** `README/Papers/pdfs/vec-lut-vector-table-lookup-for-parallel-ultra-low-bit-llm-inference-on-edge.pdf` ([PDF](https://arxiv.org/pdf/2512.06443v2))
> - **Source SHA-256:** `4a33df837b4e7a1403e844e24d4bb9192da755f86df807f965d83c0b4c60a2a4`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2512.06443v2) — panel captions for Figure 10; HTML SHA-256 `db7d2db5d350369430b795cee93d7c22ab379d07059f8831ea9e6eb7d441dd01`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — E · Which operations keep useful traffic below the streaming rate?
- [Atom: Low-bit Quantization for Efficient and Accurate LLM Serving](./atom-low-bit-quantization-for-efficient-and-accurate-llm-serving.md) — Distinguish a format change from a kernel or runtime change.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [LUT Tensor Core: A Software-Hardware Co-Design for LUT-Based Low-Bit LLM Inference](./lut-tensor-core-a-software-hardware-co-design-for-lut-based-low-bit-llm.md) — cited in references (DOI 10.1145/3695053.3731057)

---

# Vec-LUT: Vector Table Lookup for Parallel Ultra-Low-Bit LLM Inference on Edge Devices

Xiangyu Li∗
lixiangy22@mails.tsinghua.edu.cn
Institute for AI Industry Research
(AIR), Tsinghua University
Beijing, China

Chengyu Yin∗†
cipherxzc@outlook.com
Beijing Jiaotong University
Beijing, China

Weijun Wang
wangweijun@air.tsinghua.edu.cn
Institute for AI Industry Research
(AIR), Tsinghua University
Beijing, China

Jianyu Wei
noob@mail.ustc.edu.cn
University of Science and Technology
of China
Hefei, China

Ting Cao‡
tingcao@mail.tsinghua.edu.cn
Institute for AI Industry Research
(AIR), Tsinghua University
Beijing, China

Yunxin Liu
liuyunxin@air.tsinghua.edu.cn
Institute for AI Industry Research
(AIR), Tsinghua University
Beijing, China

## Abstract

Large language models (LLMs) are increasingly deployed on edge devices. To meet strict resource constraints, real-world deployment has pushed LLM quantization from 8-bit to 4-bit, 2-bit, and now 1.58-bit. Combined with lookup table (LUT)-based inference, CPUs run these ultra-low-bit LLMs even faster than NPUs, opening new opportunities for ubiquitous on-device intelligence.

However, this paper identifies that LUT-based inference underutilizes memory bandwidth during parallel inference, which is required for prefilling, test-time scaling, and other multi-token scenarios. The root cause is the scalar LUT paradigm, which performs repetitive and non-contiguous memory accesses for each token.

To solve the issue, we propose vector LUT, a new lookup paradigm that constructs a unified LUT across parallel tokens, and performs a single 1 → 𝑁 lookup per index. To realize it efficiently, we further introduce (1) Vector LUT-Centric Tensor Layout, and (2) Cache-Aware Streamed Lookup techniques. Evaluations on 5 edge devices across 3 LLMs show that Vec-LUT outperforms state-of-the-art baselines by up to 4.2×. Our implementation is integrated into llama.cpp. The code is available at https://github.com/OpenBitSys/vlut.cpp.

## CCS Concepts

• **Computing methodologies** → **Parallel algorithms**; • **Human-centered computing** → **Ubiquitous and mobile computing**.

## Keywords

Large Language Models, Low-Bit Quantization, General Matrix Multiplication

∗Equal contribution. Sorted by surname in alphabetical order.

†Work done during internship at AIR, Tsinghua University.

‡Corresponding author.

This work is licensed under a Creative Commons Attribution 4.0 International License. *MobiSys ’26, Cambridge, United Kingdom*

© 2026 Copyright held by the owner/author(s). ACM ISBN 979-8-4007-2027-7/2026/06 https://doi.org/10.1145/3745756.3809200

### ACM Reference Format:

Xiangyu Li, Chengyu Yin, Weijun Wang, Jianyu Wei, Ting Cao, and Yunxin Liu. 2026. Vec-LUT: Vector Table Lookup for Parallel Ultra-Low-Bit LLM Inference on Edge Devices. In *The 24th Annual International Conference on Mobile Systems, Applications and Services (MobiSys ’26), June 21–25, 2026, Cambridge, United Kingdom.* ACM, New York, NY, USA, 15 pages. https://doi.org/10.1145/3745756.3809200

## 1 Introduction

Large language models (LLMs) are increasingly deployed on edge devices, such as Apple Intelligence on iPhone and Mac [2], Google Gemma 3 on Android [18], and Microsoft Phi on Copilot PC [23, 30]. To fit the limited memory budgets of edge devices, quantization has become a de facto technique for on-device LLMs. Recent advances continuously push bit-width from 8-bit [10, 43] to 4-bit [15, 26], 2-bit [7, 12] and now 1.58-bit, represented by Microsoft’s ternary model and its successors [1, 14, 22, 28, 29, 31]. These low-bit models not only demonstrate superior bit-level accuracy scaling [17, 27], but also achieve linear speedup via *lookup table (LUT)-based* inference kernels, enabling CPUs (including Apple M2 and Raspberry Pi) to outperform NPUs [40, 41]. This overturns the need for costly AI accelerators and opens new opportunities for ubiquitous LLM deployment.

LUT-based inference [35, 41] was introduced to bridge the gap between low-bit models and hardware without native low-bit support [3, 20, 33, 36] (see Fig. 1(b), Fig. 2, and Fig. 3). The core idea is to partition the weight matrix into small groups, for which all possible bit patterns of a group can be enumerated. For each bit pattern, its dot product with the activation is precomputed and stored in a lookup table. This turns matrix multiplication into table lookup indexed by the corresponding bit patterns, followed by accumulation across groups. For example, a group of four elements in a ternary model (each weight element ranges {-1, 0, 1}) has 81 (3<sup>4</sup>) possible bit patterns (e.g., (1, -1, 0, 1) and (-1, 0, 1, 0)), resulting in 81 table entries.

Although LUT-based LLM inference achieves superior performance for single-token generation, we find that it behaves poorly under *parallel inference* (i.e., generating multiple tokens simultaneously), required in scenarios such as prefilling, serving, test-time scaling for decoding [6, 13], and speculative decoding [5, 24]. In these settings, the memory bandwidth remains highly underutilized, reaching only ≤ 40% of its capacity. This limitation directly harms edge applications that rely on efficient parallel inference, such as multi-app services [25, 38, 44], long-context processing agents [37, 42], and streaming video understanding [11].

By analyzing this behavior, we find that the inefficiency stems from the 1 → 1 *table lookup* paradigm, which we refer to as *scalar LUT* (see Fig. 1(b-1)). During parallel inference, each token’s activation precomputes its own tables. Hardware LUT instructions (e.g., the ARM TBL instruction) are then called to perform table lookup. An *𝑁*-token parallel inference requires loading *𝑁* tables and executing lookup for *𝑁* times. Since memory access of table lookup is inherently random, and the table size (e.g., hundreds of MiBs) far exceeds cache capacity, this repetitive non-contiguous memory access leads to severe memory-bandwidth underutilization and substantially increased latency.

To address this issue, we propose a novel *vector LUT paradigm that performs a single* 1 → *𝑁 lookup for each index, rather than performing* 1 → 1 *lookup for 𝑁 times*. Instead of constructing a separate table for each token, vector LUT precomputes a unified table, as shown in Fig. 1(b-2), where the results corresponding to the same index are stored contiguously across tokens. It eliminates reliance on hardware scalar LUT instructions, avoids non-contiguous memory access, and potentially improves memory bandwidth utilization.

While this idea is conceptually clean, realizing it effectively requires overcoming two technical challenges.

*(i) How to design tensor layouts for memory bandwidth efficiency.* Since vector LUT constructs a unified table across all tokens rather than separated ones for each token, all tensors involved in the computation, including weight, activation, and LUT, should be organized to match this paradigm for contiguous memory access. In scalar LUT, each token maintains its own table, leading to an activation and weight layout that is feature-first. The unified table used by vector LUT requires a token-first layout so that all tokens’ values for the same feature are stored contiguously. If tensors are misaligned with this requirement, non-contiguous memory accesses can degrade performance by up to 12× (see §5.5).

*(ii) How to design the LUT access to avoid cache thrashing.* As shown in Fig. 1, vector LUT stores the results for *𝑁* tokens in each row, which expands the LUT size by a factor of *𝑁*, making it infeasible to cache the entire LUT for fast lookup. For example, while typical L1 and L2/L3 caches for edge processors are only 10s of KiBs and 10s of MiBs, respectively [4, 19], a 2-bit vector LUT in INT16 can exceed 200 MiB (e.g., 285.5 MiB for a 4096 × 14436 × 512 GeMM from Llama3 8B). During lookup, the large LUT combined with the inherently random access pattern can lead to a poor cache hit rate and low inference throughput.

To address the challenges, we present Vec-LUT, an efficient mpGeMM kernel design (mixed-precision GeMM, e.g., W2A16 and W1.6A8), built upon the vector LUT paradigm for parallel inference. Technically, we propose: (i) *Vector LUT-Centric Tensor Layout*, which reorganizes weight, activation, and LUT tensors into a token-contiguous rather than feature-contiguous layout. The online reorganization is fused into LUT operation, with minimal overhead while compatible with existing inference frameworks. Since vector LUT eliminates the need for lookup instructions, we can pack weights as flexible decimal indices. (ii) *Cache-Aware Streamed Lookup*, which prevents cache thrashing by performing table lookup within cache-friendly tiles. This design streamlines the precompute-lookup process: instead of generating and storing the entire LUT beforehand, each tile is precomputed on-demand and then looked up entirely within cache.

We implement and integrate Vec-LUT into llama.cpp [16], with particular support for SOTA accuracy-bit-efficient ternary models. Our lossless weight packing can achieve b1.60<sup>1</sup> precision (I1) for ternary models, beyond b2.00 (I2), providing the most compact ternary packing to date. We conduct a comprehensive evaluation on 5 edge devices and 3 LLMs (BitNet [1], Llama 3 [31], and Falcon [14]). Compared to SOTA frameworks (T-MAC [41], bitnet.cpp [28], and llama.cpp [16]) requiring only CPUs, Vec-LUT achieves up to 4.2× (I1) and 2.6× (I2) speedup, saving energy by up to 2.1×. Moreover, Vec-LUT achieves a throughput of 273.5 tokens/s on an affordable CPU server ($0.50/h on AWS) under continuous batching workloads. Using only 2 CPU cores on Snapdragon 8 Elite, Vec-LUT even outperforms the NPU-based solution (llama.cpp’s Hexagon backend) by 1.1×, despite the device’s powerful NPU.

We summarize our main contributions as follows:

• We propose vector LUT, a new paradigm for LUT-based inference. It constructs a unified LUT across all parallel tokens and performs a single 1 → 𝑁 lookup per weight index.

• We present Vec-LUT, an efficient mpGeMM kernel built on the vector LUT paradigm, optimized with Vector LUT-Centric Tensor Layout and Cache-Aware Streamed Lookup.

• We implement Vec-LUT with llama.cpp integration, outperforming SOTA LUT baselines by up to 4.2×.

**Figure 1: Different mpGeMM paradigms for ternary LLM inference. Our vector LUT stores precomputed results from multiple tokens contiguously in the table, and performs efficient 1 → 𝑁 lookup, instead of 𝑁 × repetitive 1 → 1 lookup in existing scalar LUT. Fig. 3 and §2.1.3 further explain the mechanism of LUT.**

**Figure 2: How mpGeMM kernel optimization integrates into the high-level Transformer inference flow. In a quantized LLM, the linear operators, which dominate inference latency in many scenarios, perform mixed-precision multiplication between weights (e.g., ternary) and activations (e.g., INT8/FP16). Our method optimizes memory access within the mpGeMM kernel, thereby improving overall inference performance and efficiency.**

## 2 Background and Motivation

## 2.1 Parallel Inference and Ultra-Low-Bit LLMs

*2.1.1 Edge applications of parallel LLM inference.* *Parallel inference*, which processes multiple tokens in parallel, is one of the most critical workloads in today’s LLM-based applications. It is predominantly exercised in two scenarios: prefilling and parallel decoding. **(i) Prefilling** of LLMs ingests multiple tokens (e.g., in a user prompt) simultaneously as input. Its latency directly affects the responsiveness of edge applications with long context inputs, such as GUI agents [42] and AIoT agents [37]. **(ii) Parallel decoding** of LLMs generates multiple tokens simultaneously. Its performance not only determines the overall QoS in multi-app services [25, 38], but also influences the effective decoding latency in parallel test-time scaling [6, 13] and speculative decoding [5, 24]. Accelerating parallel inference on edge devices is therefore essential to meet the latency and throughput requirements of these applications, enabling the deployment of more capable models under resource constraints.

1The number indicates the BPW (bits per weight)

*2.1.2 Superiority of ternary LLMs in edge scenarios.* As the bitwidth of LLMs continues to shrink, ternary-valued models, where each weight takes value from {1,-1, 0}, emerge as a Pareto-optimal point in the accuracy-cost tradeoff. Their advantages manifest in two dimensions. **(i) Theoretical superiority.** Recent research demonstrates the superior *accuracy per joule* [17] and *accuracy per bit trade-offs* [27] of ternary quantization. For example, Microsoft’s BitNet 2B costs only 0.4 GB memory [28], but 4-bit models of similar accuracy require ≥ 1 GB. Also, TENET [17] and LUT Tensor Core [32] demonstrate the superior latency/energy efficiency of ternary LLMs with co-designed hardware. **(ii) Practical benefits.** Past deployments from Microsoft (e.g., BitNet.cpp and T-MAC) have demonstrated ternary models can run smoothly on diverse x86/ARM/iOS edge devices using CPUs alone, including mobile phones, desktops (Microsoft Surface Book, Apple M2) and even Raspberry Pi. The running speed can even surpass NPUs. For example, T-MAC reports that a 4-bit 7B model reaches 18.7 tokens/s on Snapdragon X Elite CPUs, whereas the NPU attains only 10.4 tokens/s [41]. This effectively removes the dependence on GPUs/NPUs for LLM inference and opens significant potential for deployment across edge and IoT devices.

*2.1.3 LUT-based Ultra-Low-Bit LLM inference.* LUT-based inference replaces runtime dequantization and multiplication with table lookup. As shown in Fig. 3, take a ternary model with weights partitioned in groups of 4 as an example, it enumerates all possible bit patterns of weight groups (i.e., w ∈ {−1, 0, 1}<sup>4</sup>), and then precomputes their dot products with the activation group v. The precomputed results are stored in the table T = {w × v | w ∈ {−1, 0, 1}<sup>4</sup>}, obtaining 3<sup>4</sup> = 81 table entries in total.

Then it traverses the actual weight matrix, and uses the weight groups as indices to directly look up the dot product o = w × v = T(*𝑖𝑑𝑥*(w)) without multiplication. LUT is suitable for low-bit, especially ternary models, for which the possible bit patterns in w are limited to enumerate (e.g., 3<sup>4</sup> = 81 for groups of 4). On top of this basic LUT design, our vector LUT paradigm constructs the table in the granularity of vectors, so each table entry stores precomputed results from multiple tokens contiguously.

**Figure 3: A minimal example of using LUT to calculate o = w × v with FP16 v and ternary w of size 4.**

**Figure 4: mpGeMM latency vs. BPW on an Intel PC. Vec-LUT utilizes fewer BPWs (i.e., ≤ 2) for lower latency, while MAD-based llama.cpp cannot achieve speedup with fewer BPWs.**

## 2.2 Limitations of Existing Approaches

We conduct in-depth profiling of both MAD-based (Multiply-Add) and scalar LUT-based mpGeMM kernels to diagnose their bottlenecks, and motivate our vector LUT design.

*2.2.1 Costly Dequantization in MAD-based mpGeMM.* Conventional MAD-based mpGeMM must dequantize low-bit weights to hardware-supported precisions and then multiply them with activations in aligned precisions (e.g., INT8/FP16). The dequantization and multiplication overheads counteract the benefit of low-bit quantization, and even increase the latency, as demonstrated in Fig. 4<sup>2</sup>. Among MAD-based mpGeMM kernels in llama.cpp, the higher-BPW 8-bit kernel (Q8_0, dequantization-free) delivers lower latency than the 4-bit kernel (Q4_0), and the 2-bit (TQ2_0) ternary packing outperforms the sub-2-bit (TQ1_0) one significantly. In contrast, our LUT-based approach directly leverages compactly packed weights for table lookup without dequantization or unpacking (more in §3.3), yielding remarkable acceleration at low BPWs.

*2.2.2 Repetitive Lookup in Scalar LUT.* Existing LUT-based kernels (e.g., T-MAC) can fully leverage the memory bandwidth for single-token generation. However, we observe a severe bandwidth underutilization (<40%) for parallel inference. We identify the reason is that existing LUT-based kernels adopt the scalar LUT paradigm (1 → 1 table lookup), which constructs an independent table for each token, and then calls hardware lookup instructions (e.g., SIMD TBL instruction on ARM CPU and PSHUF on x86 CPU) to look up the table.We find that this paradigm fundamentally cannot achieve efficient reuse of both tables and indices simultaneously.

During parallel inference with *𝑁* tokens, the kernel must construct *𝑁* tables, each randomly accessed O(*𝑀𝐾*) times. T-MAC reuses each table across all indices before loading the next, but incurs *𝑁* × repetitive table loading and lookup with non-contiguous memory access within tables. The alternative—reusing each index across tables—would cause non-contiguous memory access across tables or even frequent LUT swapping, with even higher overhead. Both reuse strategies in scalar LUT lead to severe memory-bandwidth underutilization and substantially increased latency. In some cases, scalar-LUT kernels even underperform MAD-based kernels (more in §5.2).

As shown in Table 1, even optimized with hardware instructions, “Lookup” (including weight loading and table lookup) still takes up nearly half of T-MAC’s single-thread mpGeMM latency. In contrast, Vec-LUT will reduce the lookup cost to below 1% (details in §5.4).

**Table 1: Time breakdown of T-MAC’s mpGeMM kernel. Measured on an Orange Pi 5 Plus with a single thread.**

| *𝑀*×*𝐾* | Precompute | **Lookup** | Accumulate | Scale |
|---|---|---|---|---|
| 320×3200 | 0.8% | **47.6%** | 25.0% | 26.6% |
| 128×8640 | 0.7% | **47.3%** | 25.5% | 26.4% |

2Q# in the figure denotes the quantization formats used in llama.cpp, where # indicates the bits per weight (BPW). TQ# refers to the corresponding ternary quantization formats in llama.cpp.

## 2.3 Insight and Opportunities

*2.3.1 Unified table shared by all tokens.* Based on the analysis in §2.2.2, we propose the vector LUT paradigm. Our key insight is that instead of constructing a separate table for each token, we build a unified table shared across all *𝑁* parallel tokens, **replacing** *𝑁* **independent** 1 → 1 **lookups with a single** 1 → *𝑁* **lookup**. This transformation eliminates repeated non-contiguous memory accesses, converts them into contiguous accesses for each weight index, and removes the dependency on hardware LUT instructions. Given the high proportion of “Lookup” cost in T-MAC (Table 1), vector LUT is expected to deliver up to 2× kernel-level speedup by effectively eliminating lookup overhead. Vec-LUT reduces lookup cost to below 1% in §5.4.

*2.3.2 Other opportunities by not relying on hardware lookup instructions.* Besides the key opportunity in §2.3.1, vector LUT brings two more potential gains by not relying on hardware lookup instructions. **(i) Accumulation reduction with larger indexing range.** To satisfy the bit-width requirements of SIMD hardware lookup instructions, existing kernels only allow a 2<sup>4</sup> indexing range with a 4-bit index. In contrast, vector LUT allows up to a 3<sup>5</sup> indexing range with an 8-bit index (details in Fig. 6). It reduces the required lookup and accumulation count by ∼ 2× (twice lookup and accumulation for 4-bit index compared to 8-bit index), providing up to 1.25× additional kernel speedup (see Table 1 accumulate cost). **(ii) Enhanced versatility and efficiency with flexible sub-2-bit packing.** To utilize SIMD acceleration, existing MAD-based kernels impose strict weight shape requirements (e.g., by multiples of 256 in llama.cpp’s TQ1_0 and TQ2_0 [9]), which significantly limits their generality. In contrast, vector LUT can pack weights of almost any shapes more compactly for memory saving, without compromising performance or accuracy.

## 3 Design

Based on the insight in §2.3, we propose the vector LUT paradigm for parallel ultra-low-bit LLM inference, and design the Vec-LUT mpGeMM kernel (§3.1 and §3.2).

To effectively support this paradigm, we also need to solve the challenges of (i) tensor layout design to align with the vector LUT paradigm, and (ii) the LUT access design to avoid cache thrashing. We propose two optimizations accordingly: (i) *Vector LUT-Centric Tensor Layout* that improves memory bandwidth utilization with a contiguous layout (details in §3.3, and (ii) *Cache-Aware Streamed Lookup* that enhances cache hit and register reuse with cache-aware tiling and streamed precomputing-lookup execution (details in §3.4).

## 3.1 System Overview

Figure 5 shows the overview of Vec-LUT’s mpGeMM kernel. It involves two stages: *offline weight transformation* and *runtime LUT computation*. **(i) At the offline stage**, Vec-LUT flexibly packs floating-point weights to low-bit integers, and then permutes them to a tile-contiguous layout. The transformed weights will be directly used as lookup indices at runtime. **(ii) At the runtime stage**, Vec-LUT transposes feature-contiguous activations (common in inference frameworks like llama.cpp) to token-contiguous, and then performs LUT precomputing and lookup in tiles. Specifically, the vector LUT contains precomputed results from the activation (introduced in §2.1.3), and each lookup index (transformed from weights) maps to a vector of precomputed results (i.e., 1 → *𝑁* lookup).

Our design includes the core algorithm (§3.2), layout optimizations (§3.3), and lookup scheme optimizations (§3.4). The offline stage mainly involves layout optimizations, including flexible sub-2-bit packing and tile-contiguous packed weight layout, which will be introduced in §3.3. The runtime stage combines layout and lookup scheme optimizations. Layout optimizations, including token-contiguous LUT layout and the corresponding activation and output transformation, will be introduced in §3.3. Lookup scheme optimizations, including locality-aware LUT tiling, streamed precomputing-lookup execution and INT16-INT32 hierarchical accumulation, will be introduced in §3.4.

**Figure 5: Overview of the Vec-LUT mpGeMM kernel.**

**Table 2: Notations for mpGeMM:** W × A = O**.**

| **Tensor** | **Description** | **Dimension** | **Description** |
|---|---|---|---|
| W ∈ R<sup>*𝑀*×*𝐾*</sup> | Weight | *𝑀* | Out. Feature |
| A ∈ R<sup>*𝐾*×*𝑁*</sup> | Activation | *𝐾* | In. Feature |
| O ∈ R<sup>*𝑀*×*𝑁*</sup> | Output | *𝑁* | Token Length |

## 3.2 Vector LUT Algorithm

The Vector LUT-based mpGeMM algorithm (described in Alg. 1) is the core of Vec-LUT. It includes two steps: *LUT precompute* and *Table lookup & Accumulate*. We’ll introduce the details below.

*LUT precompute* ingests the activation and builds the vector LUT. For an activation A, of shape *𝐾* × *𝑁*, Vec-LUT traverses the dimension *𝐾* of A in groups of *𝑔* (line 8), and precomputes a *subtable* of shape 3<sup>*𝑔*</sup> × *𝑁* for each group (line 9 to 18). This produces a unified table T containing *𝐾* / *𝑔* sub-tables. In T of shape *𝐾* / *𝑔* ×3<sup>*𝑔*</sup> × *𝑁*, T[*𝑘,𝑖,𝑛*] is calculated by:

$$T[k,i,n] = \sum_{i=1}^{3^g} \sum_{j=1}^{g} \mathrm{GetSign}(i,j)\,A[kg+j,n], \quad (1)$$

where, GetSign(*𝑖, 𝑗*) extracts the *𝑗*-th trit (i.e., ternary value, ranging {−1, 0, 1}) from an integer *𝑖*, which represents the operation (i.e., subtraction (sub), nop, or addition (add)) to the *𝑗*-th row in the *𝑘*-th group of activation A, to calculate the *𝑖*-th row of results in the *𝑘*-th sub-table of T. For example, when *𝑔* = 4, *𝑖* = 23 = 0 × 3<sup>3</sup> + 2 × 3<sup>2</sup> + 1 × 3 + 2 × 1 →(0, 2, 1, 2) →(−1, 1, 0, 1) →(sub, add, nop, add). Fig. 6 shows a complete view of mappings between indices and corresponding ternary weights, for both *𝑔* = 4 (2-bit packing) and *𝑔* = 5 (1.6-bit packing). As a result, each sub-table in T contains 3<sup>*𝑔*</sup> table entries of length *𝑁*, representing the 3<sup>*𝑔*</sup> possible combinations (with sub, nop, and add) of the *𝑔* rows in the *𝑘*-th group of activation A.

**Algorithm 1: Vec-LUT’s Core Algorithm**

```text
input : Activation A of shape K × N,
        Packed weights W of shape M × K/g
        where g is the group size of packed weights.
output: Result O of shape M × N
1  T ← Precompute(A, K, N);
2  for k ← 1 to K/g do
3      for m ← 1 to M do
4          idx ← W[m,k];
           // Shared index among N
5          for n ← 1 to N do
6              O[m,n] += T[k,idx,n];
               // Vector add
7  Function Precompute(A, K, N):
8      for k ← 1 to K/g do
           ;
           // Sub-tables
9          for i, j ← 1 to 3^g, g do
10             v ← GetSign(i, j);
               // Enumerated index
11             if v = 1 then
12                 for n ← 1 to N do
13                     T[k,i,n] += A[kg + j,n];
                       // Add
14             else if v = −1 then
15                 for n ← 1 to N do
16                     T[k,i,n] -= A[kg + j,n];
                       // Sub
17             else
18                 Continue;
                   // Nop
19     return LUT
20 Function GetSign(i, j):
21     trit ← ⌊i/3^(j−1)⌋ mod 3;
22     return trit − 1
       // j-th trit (in {−1, 0, 1}) of i
```

**Figure 6: Mappings among packed weights (bits and decimal), unpacked weights (ternary), and precomputed LUT rows. The LUT row index is equal to the decimal value of packed weights, avoiding extra conversion.**

After precomputing T, ***Table lookup & Accumulate*** traverses the transformed weights W in tiles, and uses each packed byte as an index for table lookup. Fig. 6 shows the mappings from indices to results (i.e., corresponding rows in the vector LUT). Continuing with the *𝑖* = 23 example, Vec-LUT looks up the table with index 23 and gets −A[0, :] + A[1, :] + A[3, :], which is the precomputed result for this specific weight pattern ({−1, 1, 0, 1}). The results are then accumulated to obtain the token-contiguous output O of shape *𝑀* × *𝑁*. Specifically, O[*𝑚,𝑛*] is calculated by:

$$O[m,n] = \sum_{k=1}^{K/g} T[k, W[m,k], n], \quad (2)$$

in which, each packed index (of uint8) in W ranges from 1 to 3<sup>*𝑔*</sup>, where *𝑔* ∈ {4, 5}<sup>3</sup>.

The core difference between vector LUT and existing scalar LUT is that Vec-LUT precomputes (line 4 to 6) and looks up (line 10 to 18) the LUT in the granularity of vectors, instead of single elements. This significantly reduces random non-contiguous memory access in scalar LUT, with the technical challenges solved by §3.3 and §3.4.

## 3.3 Vector LUT-Centric Tensor Layout

Vec-LUT adopts the *Vector LUT-Centric Tensor Layout* to keep memory access contiguous in vector LUT. It includes token-contiguous layout for activations, LUTs, and outputs, and tile-contiguous layout for weights. Besides, we propose flexible sub-2-bit packing for a compact weight layout without shape restriction and performance degradation.

*Token-contiguous LUT layout.* To improve the memory bandwidth utilization during lookup and accumulation, Vec-LUT layouts the LUT T of shape *𝐾* / *𝑔* × 3<sup>*𝑔*</sup> × *𝑁* in row-major, keeping the token dimension *𝑁* contiguous. This ensures contiguous memory access during vector addition in the inner loop (e.g., line 6 in Alg. 1), and leads to an up to 12× speedup, when applied with the weight layout below (more in §5.5). The activation A and accumulated output O also adopt this token-contiguous layout to keep aligned with the LUT.

*Tile-contiguous packed weight layout.* To further reduce the accumulation count and improve memory bandwidth utilization, Vec-LUT adopts the tile-contiguous packed weight layout. It packs the ternary weights into bytes (e.g., uint8) for direct LUT indexing (details in Fig. 6). This byte-wise packing bypasses the bit-width limitation in existing kernels, leading to a remarkable reduction of the accumulation count, as mentioned in §2.3. Then, each weight tile (details in §3.4) is flattened and contiguously stored in bytes to ensure tile-wise contiguous access. The tiles are then permuted by the input feature (*𝐾*) to keep aligned with the *𝐾* → *𝑀* loop order in Alg. 1.

*Flexible sub-2-bit weight packing.* Unlike existing kernels which have strict shape requirements (mentioned in §2.3.2), Vec-LUT adopts a flexible and lossless sub-2-bit packing method to further reduce the memory footprint without performance degradation. Fig. 6 shows Vec-LUT’s two basic packing methods, the 1.6-bit (*𝑔* = 5) and 2-bit (*𝑔* = 4) packing, which already have much looser shape requirements (i.e., *𝑔* | *𝐾*) compared to existing kernels (e.g., llama.cpp). Vec-LUT further combines these two packing methods by applying different packings for different groups of weights. This further expands the weight shape support to almost any *𝐾* values<sup>4</sup>, and always achieves a near-1.6-bit BPW for common weight shapes.

*Fused activation and output transformation.* In most inference frameworks (e.g., llama.cpp), the activations and outputs are in a feature-first layout, which is different from Vec-LUT’s token-first layout. Therefore, to integrate into these frameworks, Vec-LUT needs extra transposition and reverse-transposition for activations and outputs, respectively. To minimize the overhead of these extra operations, we fuse them into LUT precomputing and results accumulation, achieving significant end-to-end inference acceleration (up to 4.2× in prefilling and 3.2× in parallel decoding in §5.3).

3To be precise, the uint8 index range is [0, 3<sup>*𝑔*</sup>) (Dec. in Fig. 6).

4The condition is (4 *𝑎* + 5 *𝑏*) | *𝐾,𝑎,𝑏* ∈ Z*,𝑎𝑏 >* 0.

## 3.4 Cache-Aware Streamed Lookup

Vec-LUT adopts the *Cache-Aware Streamed Lookup* scheme to address the cache thrashing issue caused by large LUT storage. It includes locality-aware LUT tiling and the streamed precomputing-lookup execution that perform LUT-related operations in high-speed caches, and INT16-INT32 hierarchical accumulation that improves the accumulation throughput within limited cache bandwidth.

*Locality-aware LUT tiling.* To reduce the LUT memory footprint (hundreds of MiBs if not tiled) while reducing random access during lookup, Vec-LUT adopts a locality-aware tiling strategy. As shown in Fig. 7, it tiles the LUT by sub-tables (*𝐾* / *𝑔*) with a tile size of *𝐾𝑡𝑖𝑙𝑒* / *𝑔*, and by tokens (*𝑁*) with a tile size of *𝑁𝑡𝑖𝑙𝑒*. The 3<sup>*𝑔*</sup> rows of sub-tables are not tiled as they will be randomly accessed during table lookup. This reduces the LUT memory footprint by up to (*𝐾* / *𝐾𝑡𝑖𝑙𝑒*)(*𝑁* / *𝑁𝑡𝑖𝑙𝑒*)×, and the optimal tile size depends on hardware specifications (details in §4). In our implementation, it achieves KiB level LUT size per tile, which is sufficient to fit in typical L1 cache, achieving less than 10% cache-miss overhead in VTune [21] profiling.

**Figure 7: Tiled tensors in Vec-LUT. The LUT is tiled by subtables (*𝐾* / *𝑔*) and tokens (*𝑁*) for locality.**

*Streamed precomputing-lookup execution.* To reduce memory copy from main memory to cache, we take a further step to streamline LUT precomputing and lookup by tiles. Since each tile is sufficiently small to fit in high-speed cache, Vec-LUT can conduct all LUT-related memory access solely in cache. Compared to precomputing the entire table in the main memory (existing kernels’ practice), this streamed execution provides up to 3× inference speedup, combined with the tiling design above (evaluated in §5.5).

*INT16-INT32 hierarchical accumulation.* Besides the locality issues, another source of the memory pressure is the precision mismatch during accumulation. Following llama.cpp and the models’ official implementations on Huggingface, the activations are per-token symmetrically quantized to INT8 for input, with results accumulated in INT32 for output. This avoids overflow but reduces arithmetic throughput by 4× compared to INT8. To address this, we adopt a hierarchical accumulation design that uses INT16 to bridge INT8 and INT32: (i) LUT precomputing from INT8 (activations) to INT16 (LUT elements). (ii) Intra-block accumulation in INT16 (LUT elements and block-wise intermediates). It doesn’t involve clipping or scaling, and won’t cause overflow as long as the block size *𝐵* ≤ ⌊*𝑚𝑎𝑥*(INT16)/*𝑚𝑎𝑥*(INT8)×*𝑔*⌋. (iii) Inter-block accumulation from INT16 (intermediates) to INT32 (outputs). With sufficiently large *𝐵* (e.g., *𝐵* = 64 when *𝑔* = 4), this hierarchy significantly improves accumulation throughput, without introducing numerical error.

## 4 Implementation

We implement and integrate Vec-LUT into llama.cpp, the most popular open-source LLM inference framework on edge devices with SOTA performance. Vec-LUT supports two lossless packing methods: I1 (b1.60) and I2 (b2.00). We integrate them as two custom quantization types in llama.cpp and implement our optimizations within the mpGeMM kernel, without modifying the high-level inference flow. Due to the tensor layout mismatch, we implement the optional activation and output transformation steps, and fuse them with LUT precomputing and accumulation, as described in §3.3.

**Figure 8: Examples of topological precomputing to reduce redundant calculations by reusing intermediates. Dependencies of LUT entries:** 79 → 78*,* 79 → 80 → 0**.**

*Topological precomputing.* To further reduce the LUT precomputing cost, we adopt a topological precomputing method that minimizes the operations required. It’s based on the observation that there are many repetitive calculations when precomputing different entries in the LUT. Vec-LUT avoids them by reusing intermediates, as shown in Figure 8. Topological precomputing reduces the number of operations from 2 × 3<sup>*𝑔*−1</sup>*𝑔* (as in the vanilla Alg. 1) to 3<sup>*𝑔*</sup>, providing a (2*𝑔*/3)× precomputing speedup (e.g., by 3.3× when *𝑔* = 5).

*Tile size selection.* Vec-LUT determines all system parameters offline, including group size *𝑔*, accumulation block size *𝐵*, and tile sizes *𝑁𝑡𝑖𝑙𝑒* and *𝐾𝑡𝑖𝑙𝑒*. Specifically, Vec-LUT can directly calculate the optimal tile size *𝐾𝑡𝑖𝑙𝑒* and *𝑁𝑡𝑖𝑙𝑒* based on hardware specifications, ensuring its out-of-box efficiency without tuning.

*(i) Determine 𝑁𝑡𝑖𝑙𝑒 by SIMD width.* The gain of *𝑁* tiling comes from a reduced memory footprint while being able to utilize hardware parallelism (e.g., SIMD addition). Therefore, it is optimal to minimize *𝑁𝑡𝑖𝑙𝑒* while keeping it as multiples of the maximum SIMD width in INT16 (the accumulation precision). For example, ARM NEON (128-bit) [3] requires 8 | *𝑁𝑡𝑖𝑙𝑒*, and AVX2 (256-bit) [20] requires 16 | *𝑁𝑡𝑖𝑙𝑒*. In our evaluation, *𝑁𝑡𝑖𝑙𝑒* = 32 is empirically the most performant and universal configuration.

*(ii) Determine 𝐾𝑡𝑖𝑙𝑒 by L1 cache size.* The gain of *𝐾* tiling comes from reusing output registers when accumulating from different LUT channels (i.e., *𝐾* / *𝑔*) to the same output row (i.e., *𝑀*), while not exceeding L1 cache size. Therefore, it is optimal to maximize *𝐾𝑡𝑖𝑙𝑒* below the cache-decided threshold, i.e., 3<sup>*𝑔*</sup> *𝑁𝑡𝑖𝑙𝑒𝐾𝑡𝑖𝑙𝑒* / *𝑔 <* L1 for INT16 accumulation. We use *𝐾𝑡𝑖𝑙𝑒* = 2*𝑔* = 10 when *𝑔* = 5 and *𝐾𝑡𝑖𝑙𝑒* = 4*𝑔* = 16 when *𝑔* = 4 during evaluation on most devices, except the AWS Graviton 3 server that performs best with *𝐾𝑡𝑖𝑙𝑒* = *𝑔*.

## 5 Evaluation

We conduct a comprehensive evaluation across 3 real-world ternary LLMs and 5 devices, in both single and multi-thread. The key takeaways are as follows:

• Vec-LUT outperforms all baselines (both LUT-based and MAD-based) on tested devices, with 1.5–5.0×, 1.2–4.1×, and 1.4–3.0× average speedup in the mpGeMM benchmark, end-to-end prefilling, and parallel decoding, respectively.

• Vec-LUT’s I1 (b1.60), which is the most compact ternary packing to date, outperforms all sub-2-bit baselines by up to 4.7×, 4.2×, and 3.2×, in the mpGeMM benchmark, end-to-end prefilling, and parallel decoding, respectively.

• Vec-LUT can seamlessly support mixed prefilling and decoding workloads like in continuous batching, achieving a 273.5 tokens/s throughput (1.4× of llama.cpp) on an affordable CPU server ($0.50/h on AWS).

• Vec-LUT on CPU can match or surpass NPU inference performance, achieving 1.1× speedup over llama.cpp’s Hexagon backend using only 2 CPU cores on Snapdragon 8 Elite.

• Vec-LUT optimizes not just inference speed, but also energy efficiency, improving tokens/Joule by up to 2.1× and 1.8× over llama.cpp and T-MAC, respectively.

**Table 3: The support matrix of models, frameworks, and packings. llama.cpp falls back to 4-bit on HF BitNet 3B. LUT-based packings are underlined.**

| **Frameworks** | **Packing Methods** | **BPWs** | **HF BitNet 3B [1]** | **Llama3 8B [31]** | **Falcon3 1B [14]** |
|---|---|---|---|---|---|
| Ours | **I2** | 2.00 | ✓ | ✓ | ✓ |
| Ours | **I1** | 1.60 | ✓ | ✓ | ✓ |
| T-MAC | **INT_N** | 2.00 | ✓ | ✓ | × |
| bitnet.cpp | I2_S | 2.00 | × | ✓ | ✓ |
| bitnet.cpp | **TL2** | 1.67 | ✓ | ✓ | × |
| llama.cpp | TQ2_0 | 2.06 | Q4_0 | ✓ | ✓ |
| llama.cpp | TQ1_0 | 1.69 | Q4_0 | ✓ | ✓ |

## 5.1 Experimental Setup

*Devices.* We evaluate Vec-LUT on 5 edge devices, as listed in Table 4. We evaluate both single-thread and multi-thread inference, and only use performance cores since efficient cores would cause performance degradation for all frameworks in multi-thread inference.

*Baseline frameworks and packings.* We compare Vec-LUT with 3 baseline frameworks<sup>5</sup> and 5 packings as listed in Table 3. (i) llama.cpp [16] is the state-of-the-art MAD-based inference framework for ternary LLMs. It has two MAD-based packings: TQ1_0 (b1.69) and TQ2_0 (b2.06). (ii) T-MAC [41] is the state-of-the-art LUT-based mpGeMM kernel for ternary LLMs. It uses TVM [8] for kernel tuning, and is integrated with llama.cpp for end-to-end inference. It has one LUT-based packing: INT_N (b2.00). (iii) bitnet.cpp [40] is Microsoft’s official inference framework for ternary LLMs, built atop llama.cpp. Its LUT-based kernel is based on T-MAC. It has 3 packings supporting different devices and models: MAD-based I2_S (b2.00), and LUT-based TL1 (b2.00) and TL2 (b1.67). We fail to run bitnet.cpp (#8f75f99) on tested ARM devices, and only test it on x86 devices with supported packings.

5Unless otherwise noted, we use llama.cpp (#833e2b7), T-MAC (#8f29b96), and bitnet.cpp (#8f75f99) in our evaluation; llama.cpp (#5748be5), with Hexagon NPU support, is used specifically for a comparison with NPU (§5.7).

*Models and quantizations.* We use 3 real-world ternary LLMs to evaluate Vec-LUT. The models and packings that support them are listed in Table 3. We include both 2-bit and sub-2-bit packing for comparison as long as supported by models, frameworks, and devices. One exception is that llama.cpp falls back to Q4_0 (b4.50) quantization for HF BitNet 3B, as it only supports weight shapes divisible by 256. Although not our baseline for comparison due to the large gap in BPW (> 2×), we still show its evaluation results.

*Tasks and metrics.* The evaluation is focused on system performance, rather than model accuracy, since our method is lossless for ternary weights. The main evaluation includes a kernel benchmark and 3 end-to-end comparisons. In §5.2, we compare operator throughput (runs/s, higher is better) of the mpGeMM kernel. In §5.3, we compare token throughput (tokens/s, higher is better) on 3 real-world workloads, including prefilling (§5.3.1), parallel decoding (§5.3.2), and continuous batching (§5.3.2) that dynamically mixes prefilling and decoding. Additionally, we compare energy efficiency (tokens/Joule, higher is better) in §5.6.

## 5.2 mpGeMM Kernel Benchmark

We evaluate the mpGeMM kernel performance on different devices in different threads, using real-model GeMM shapes (results in Fig. 9). T-MAC is tuned for tested GeMM shapes. bitnet.cpp is excluded as it doesn’t provide a kernel-level benchmark tool, and is similar to T-MAC’s design.

*Comparison with MAD-based mpGeMM.* Both I1 and I2 packing of Vec-LUT outperform MAD-based llama.cpp in all test cases. When comparing in similar BPWs (i.e., I1 (b1.60) vs. TQ1_0 (b1.69) and I2 (b2.00) vs. TQ2_0 (b2.06)), Vec-LUT respectively achieve 3.4–4.7× and 1.7–2.9× speedup in single-thread mpGeMM, and 2.9–3.7× and 1.6–2.8× speedup in multi-thread mpGeMM, averaged among GeMM shapes. Notably, Vec-LUT’s I1 achieves comparable or slightly higher performance than I2, while llama.cpp’s TQ1_0 is significantly slower than TQ2_0, which demonstrates the bit-scaling efficiency of Vec-LUT.

*Comparison with scalar LUT-based mpGeMM.* Vec-LUT also outperforms scalar LUT-based T-MAC in all test cases. Specifically, Vec-LUT’s I2 (b2.00) achieves 1.8–3.2× and 1.5–1.9× average speedup over T-MAC’s INT_N (b2.00) in single-thread and multi-thread mpGeMM, respectively. In some cases (e.g., Intel PC and AMD laptop), T-MAC cannot outperform llama.cpp’s MAD-based TQ2_0, which proves the necessity of our vector LUT design for parallel inference.

*Speedup with different threads.* Although Vec-LUT outperforms baselines in different threads, the improvement in multi-thread is less significant than in single-thread. For example, the speedup of Vec-LUT’s I1 over llama.cpp’s TQ1_0 drops from 3.4–4.7× in single-thread to 2.9–3.7× in multi-thread. The main reason is that during LUT precomputing, different threads access the activation concurrently, and compete for the main memory bandwidth.

**Figure 9: mpGeMM kernel benchmark across devices and threads, using real-world LLMs’ GeMM shapes.**

## 5.3 End-to-End LLM Inference

We evaluate the end-to-end inference throughput on different devices, threads, and workloads (prefilling, parallel decoding, and continuous batching). We follow llama.cpp’s practice to quantize output and token embedding weights to Q6_K and Q4_K, respectively [9]. We denote llama.cpp’s TQ2_0 and TQ1_0 as Q4_0 explicitly when they fall back on unsupported GeMM shapes. bitnet.cpp is only evaluated on x86 devices since it fails to run on the tested ARM devices.

**Table 4: Specifications of tested devices. We only use performance cores for evaluation.**

| Device Name (Type) | Chip/Processor Name | ISA & SIMD | Tested Cores | L1D Cache per Core |
|---|---|---|---|---|
| Intel PC | Intel Core i7-13700k | x86 AVX2 (256-bit) | 4 | 48 KiB |
| Legion 5 Pro (Laptop) | AMD Ryzen 7 5800H | x86 AVX2 (256-bit) | 4 | 32 KiB |
| Orange Pi 5 Plus (SBC) | RK3588 (ARM Cortex-A76) | ARM NEON (128-bit) | 4 | 64 KiB |
| Xiaomi 15 (Smartphone) | QCOM Snapdragon 8 Elite | ARM NEON (128-bit) | 2 | 96 KiB |
| AWS Graviton 3 (Server) | ARM Neoverse-V1 | ARM SVE (256-bit) | 8 | 64 KiB |

*5.3.1 Prefilling.* The prefilling evaluation covers all devices, frameworks, and models, with different prompt lengths and thread configurations (results in Fig. 10).

*Comparison with MAD-based inference.* There are 3 MAD-based baselines: llama.cpp’s TQ1_0 (b1.69) and TQ2_0 (b2.06), and bitnet.cpp’s I2_S (2.00). Vec-LUT’s I2 (b2.00) outperforms them consistently on different devices, by 3.0–4.1×, 1.5–2.9×, and 1.6–2.3× in single-thread, and 2.7–3.5×, 1.2–2.6×, and 1.2–2.2× in multi-thread, averaged among different models and prompt lengths. For sub-2-bit packing specifically, Vec-LUT’s I1 (b1.60) outperforms llama.cpp’s TQ1_0 by 3.1–4.0× in single-thread and 2.5–3.0× in multi-thread. Despite the overall speedup (consistent with §5.2), llama.cpp’s Q4_0 on AWS Graviton 3 is an exception. The main reason is that llama.cpp’s 4-bit kernel is highly optimized on ARM devices with hardware intrinsics, outperforming both its 2-bit kernel and T-MAC. Considering the large gap in memory requirements (by > 2×), Vec-LUT is still preferable in memory-constrained scenarios.

*Comparison with scalar LUT-based inference.* There are 2 LUT-based baselines: T-MAC’s INT_N (b2.00) and bitnet.cpp’s TL2 (b1.67). Vec-LUT outperforms both of them, except HF BitNet 3B prefilling on the smartphone in single-thread. When comparing in similar BPWs (i.e., Vec-LUT’s I2 (b2.00) vs. T-MAC, and I1 (b1.67) vs. bitnet.cpp’s TL2), Vec-LUT respectively achieves 1.1–2.6× and 1.9–2.4× single-thread speedup, and 1.3–2.0× and 1.7–1.8× multi-thread speedup.

**Figure 10: End-to-end prefilling comparison across models, devices and threads. Sub-2-bit packings are hatched.**

(a) Single-thread prefilling

*5.3.2 Parallel Decoding and Continuous Batching.* The parallel decoding evaluation is conducted on the PC and server in multi-thread, to reflect real-world deployment configurations. We measure the decoding throughput with a fixed prompt length and token generation length (16), and varying batch sizes (results in Fig. 11). We also evaluate continuous batching, to demonstrate Vec-LUT’s capability to support more complex parallel workloads with mixed prefilling and decoding.

*Parallel decoding.* Vec-LUT achieves similar speedup in parallel decoding as in prefilling, with up to 2.1×, 2.1×, and 3.0× improvements over T-MAC, bitnet.cpp, and llama.cpp, respectively. Despite the overall improvements, we notice 2 exceptions. (i) llama.cpp’s Q4_0 still outperforms Vec-LUT for HF BitNet 3B on AWS Graviton 3, due to the same reason explained in §5.3.1. (ii) bitnet.cpp’s MAD-based I2_S (b2.00) slightly outperforms Vec-LUT on Intel PC and AMD laptop with Falcon 1B. The main reason is that Falcon 1B has much smaller *𝑀* in its GeMM shapes (e.g., 2048 − 6144 in Falcon 1B vs. 4096 − 14436 in Llama3 8B), which limits the benefit from table lookup, for both vector and scalar LUT. In practice, the switching point can be determined by profiling. Besides, the concurrent memory access, as discussed in §5.2, also makes Vec-LUT’s multi-thread acceleration less significant.

*Continuous Batching.* We conduct an end-to-end serving test with continuous batching to showcase Vec-LUT’s capability to support complex parallel workloads with mixed prefilling and decoding in dynamic batches. On an 8-core AWS Graviton 3 server that costs only $0.50/h, Vec-LUT’s I2 can serve Falcon 1B for a 273.5 tokens/s average throughput over 32 parallel requests, including 152.6 tokens/s prefilling and 120.9 tokens/s decoding, outperforming llama.cpp’s TQ2_0 by 1.4×. This also demonstrates the viability of deploying ternary LLMs on affordable CPU servers, making advanced language models more accessible without requiring specialized hardware or expensive computational resources.

## 5.4 Breakdown Analysis

Table 5 shows the end-to-end prefilling latency breakdown of Vec-LUT. Non-mpGeMM operators (e.g., floating-point GeMM in Attention) take up 32% of the total latency, results accumulation (essentially vector addition) takes up 65% of the total latency, and precomputing and lookup consume little execution time. Notably, comparing to T-MAC (results in Table 1), the ratio of lookup cost drops from 47% to below 1%, and the ratio of accumulation increases from 25% to 64%. This validates our vector LUT paradigm that turns random and non-contiguous table lookup into contiguous vector addition, and could inspire future works on vector LUT-centric accelerator design.

**Table 5: Vec-LUT’s latency breakdown in HF BitNet 3B prefilling. Measured with VTune [21].**

| Total | Precomp. (%) | Accum. (%) | **Lookup (%)** | Others (%) |
|---|---|---|---|---|
| 15.05s | 1.85 | 65.24 | **0.59** | 32.32 |

**Table 6: Energy efficiency (tokens/Joule) on AMD Ryzen 7 5800H with Llama3 8B (prefilling 256 tokens): Vec-LUT (I2) vs. llama.cpp (TQ2_0) and T-MAC (INT_N).**

| **#Threads** | **llama.cpp** | **T-MAC** | **Vec-LUT** |
|---|---|---|---|
| 1 | 0.80 | 1.13 | **1.70** |
| 4 | 1.32 | 1.40 | **2.54** |

**Figure 11: Multi-thread parallel decoding comparison across models and devices. Sub-2-bit packings hatched.**

**Figure 12: Prefilling throughput of HF BitNet 3B on Intel PC, with Vec-LUT’s techniques applied step by step. Accum: hierarchical accumulation; Stream: streamed lookup; Topo: topological precomputing.**

**Figure 13: Prefilling throughput of HF BitNet 3B on Intel PC, with different prompt lengths. As the prompt length increases, Vec-LUT’s throughput improves, but T-MAC’s throughput remains nearly constant.**

**Table 7: Throughput (tokens/s) on Snapdragon 8 Elite with Llama3 8B (prefilling 32/128 tokens): Vec-LUT (I2, CPU) vs. llama.cpp’s Hexagon backend (Q4_0, NPU).**

| **#Tokens** | **llama.cpp (NPU)** | **Vec-LUT (single-thread)** | **Vec-LUT (dual-thread)** |
|---|---|---|---|
| 32 | 26.79 | 19.38 | **30.11** |
| 128 | 24.89 | 18.46 | **26.05** |

## 5.5 Ablation Study

*Different techniques.* Fig. 12 isolates the benefits of all main techniques of Vec-LUT, including vector LUT-centric tensor layout, hierarchical accumulation, streamed precomputing-lookup, topological precomputing, and locality-aware tiling. Specifically, the layout optimizations provide the initial 10.6–11.9× speedup, and the streamed LUT optimizations provide another 4.1–9.0× speedup.

*Different input lengths and tile sizes.* Fig. 13 shows Vec-LUT’s performance under different input lengths and *𝑁*-tiling sizes. Unlike T-MAC’s constant throughput despite increased parallel tokens, Vec-LUT’s throughput increases linearly with the prompt length, surpassing T-MAC at *𝑁* = 8 (*𝑁𝑡𝑖𝑙𝑒* = 32),and reaches its peak when the prompt length equals *𝑁*-tiling size. Also, the tile size of 32 outperforms 64, consistent with the analysis in §4.

## 5.6 Energy Efficiency

Table 6 compares the energy efficiency of Vec-LUT and baselines in both single-thread and multi-thread prefilling. Vec-LUT improves tokens/Joule by 1.9–2.1× over llama.cpp and by 1.5–1.8× over T-MAC, demonstrating substantial energy savings. These improvements stem from (i) LUT-based mpGeMM that eliminates costly dequantization and multiplication (vs. MAD-based llama.cpp), (ii) an efficient memory access pattern that reduces DRAM energy cost (vs. scalar LUT-based T-MAC), and (iii) higher throughput that amortizes fixed power overhead across more tokens per second.

## 5.7 Comparison with NPU

Table 7 compares the throughput of Vec-LUT (I2, CPU) with llama.cpp’s Hexagon backend (Q4_0, NPU) on Snapdragon 8 Elite<sup>6</sup>. With a single CPU core, Vec-LUT achieves 72%–74% of the NPU throughput; with two CPU cores, it reaches 1.05–1.12×, despite Snapdragon 8 Elite having a powerful NPU. By leveraging efficient LUT memory access, Vec-LUT enables CPU-based inference to match or surpass NPU-based inference on the same device, providing deployment flexibility without requiring NPU support.

6The Hexagon backend of llama.cpp (#833e2b7) doesn’t support fewer bits than 4.

## 6 Discussion

## 6.1 Different Hardware Platforms

Following existing LUT-based works [40, 41], we demonstrate Vec-LUT’s effectiveness on the ubiquitous and LUT-friendly CPU. It is particularly important for edge and IoT devices. Specifically, CPU has a good support for table lookup and vector addition (Vec-LUT’s main operations). Other hardware (e.g., GPU and NPU), although becoming prevalent on new-generation devices, are multiplication-centric, and don’t suit ultra-low-bit inference. Besides, it is often impractical to use them (e.g., GPU might be reserved for rendering only), or difficult to program them (e.g., the NPU ecosystem is quite closed and tends to support fixed quantization formats). Moreover, we hope Vec-LUT will inspire future research on vector LUT-centric hardware.

## 6.2 Different Bits of Quantization

Current Vec-LUT implementation particularly targets the Pareto-optimal ternary LLMs. The idea of vector LUT could be extended to different bits (e.g., 1, 2, 3, 4-bit) by adapting the weight packing and indexing methods (e.g., in Fig. 6). Besides, Vec-LUT’s design is orthogonal to T-MAC’s bit decomposition technique, which decomposes n-bit weights to n of 1-bit weights for unified handling of different quantization bits. The main trade-off is that higher bits will increase the LUT size and lookup complexity.

## 6.3 Combination with Existing Methods

Vec-LUT is primarily optimized for tasks with long inputs and short outputs (e.g., summarization) or parallel generation. For more diverse workloads, Vec-LUT can be combined with scalar LUT-based methods, switching between them based on the input token length to achieve end-to-end speedup (trade-off shown in Fig. 13). For example, when processing a single user request, it is optimal to use Vec-LUT during prefilling (parallel), and switch to scalar LUT-based kernels during decoding (usually not parallel), to minimize the end-to-end inference latency. Switching between vector and scalar LUT requires weight re-layout due to their different tiling strategies, incurring extra latency if converted at runtime or extra memory if pre-converted.

## 7 Related Works

## 7.1 Ultra-Low-Bit LLM Quantization

Large language models (LLMs) have demonstrated remarkable capabilities but require substantial resources for deployment. To mitigate this, low-bit quantization has emerged as a crucial technique to reduce model size while maintaining model accuracy. For example, LLM.int8() [10] and SmoothQuant [43] adopt 8-bit quantization for both weights and activations to save memory and computation. GPTQ [15] and AWQ [26] further compress the LLM weights to 4 and 3-bit with comparable accuracy to floating point baselines, while keeping activations at FP16 due to random outliers. Besides the post-training quantization (PTQ) methods above, quantization-aware training (QAT) methods (e.g., BitDistiller [12], EfficientQAT [7], and ParetoQ [27]) further push the bit width boundary to 2-bit and below. Moreover, Microsoft trains the native ternary (1.58-bit) LLM BitNet from scratch [28, 29, 39], which is followed by the community with many emerging ternary LLMs [1, 14, 22, 31]. However, the mixed-precision challenge of low-bit, especially ternary LLMs, remains unsolved and significantly hinders their practical deployment on current hardware.

## 7.2 LUT-based mpGeMM Optimization

To efficiently support low-bit LLM inference without native hardware support of mpGeMM, LUT-based methods are proposed in replacement of conventional MAD-based methods (more in §2.2). For example, LUT-GEMM [35] first proposes LUT-based mpGeMM for low-bit LLMs on GPU. T-MAC [41] utilizes the table lookup instructions on CPU to accelerate LUT-based mpGeMM, and even outperforms GPU/NPU-based solutions in single-batch decoding. bitnet.cpp [40], Microsoft’s official inference framework for ternary LLMs, extends T-MAC’s LUT-based kernel design with ternary-specific optimizations and achieves a remarkable inference speed on CPU. Architectural works (e.g., LUT Tensor Core [32], TENET [17], and T-SAR [34]) further accelerate LUT-based mpGeMM by co-designing the LUT algorithm and hardware architecture, demonstrating the superior efficiency of LUT-based solutions. However, all of the existing methods adopt the scalar LUT paradigm, which is inefficient for parallel inference, as discussed in §2.2.2.

## 8 Conclusion

We present Vec-LUT, a LUT-based mpGeMM kernel for parallel inference of ultra-low-bit LLMs on edge devices. Through the novel vector LUT paradigm that performs 1 → *𝑁* lookup, instead of 1 → 1 lookup in existing scalar LUT-based kernels, Vec-LUT avoids repetitive table loading and lookup, and accelerates mpGeMM via fully utilizing the memory bandwidth. On the ubiquitous CPU backend with llama.cpp integration, Vec-LUT’s I1 (b1.60) and I2 (b2.00) achieve up to 4.2× and 2.6× prefilling speedup respectively, compared to baselines of similar BPWs. Moreover, Vec-LUT’s I1 is the most compact and versatile ternary packing for now.

## Acknowledgments

This work is supported by NSFC (No.62402280), CPSF (No.2024M761683), Tsinghua University (AIR)-AsiaInfo Technologies (China), Inc. Joint Research Center for 6G Network and Intelligent Computing, and Xiongan AI Institute.

## References

- [1] 1bitLLM. 2024. bitnet_b1_58-3B. https://huggingface.co/1bitLLM/bitnet_b1_58-3B. Reproduction of BitNet b1.58 paper, trained on RedPajama dataset for 100B tokens.

- [2] Apple Inc. 2025. Apple Intelligence gets even more powerful with new capabilities across Apple devices. https://www.apple.com/newsroom/2025/06/apple-intelligence-gets-even-more-powerful-with-new-capabilities-across-apple-devices/. Press Release.

- [3] Arm Limited. 2025. Neon – Improve the Multimedia User Experience. Arm Technology Website. https://www.arm.com/technologies/neon Accessed May 8, 2025.

- [4] Arm Limited. 2025. *Neoverse V1: A Revolution in High Performance Computing*. Arm Limited. https://www.arm.com/products/silicon-ip-cpu/neoverse/neoverse-v1

- [5] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating Large Language Model Decoding with Speculative Sampling. *arXiv preprint arXiv:2302.01318* (2023).

- [6] Mouxiang Chen, Binyuan Hui, Zeyu Cui, Jiaxi Yang, Dayiheng Liu, Jianling Sun, Junyang Lin, and Zhongxin Liu. 2025. Parallel Scaling Law for Language Models. In *Advances in Neural Information Processing Systems*, Vol. 38.

- [7] Mengzhao Chen, Wenqi Shao, Peng Xu, Jiahao Wang, Peng Gao, Kaipeng Zhang, and Ping Luo. 2025. EfficientQAT: Efficient Quantization-Aware Training for Large Language Models. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 10081–10100.

- [8] Tianqi Chen, Thierry Moreau, Ziheng Jiang, Lianmin Zheng, Eddie Yan, Haichen Shen, Meghan Cowan, Leyuan Wang, Yuwei Hu, Luis Ceze, et al. 2018. TVM: An Automated End-to-End Optimizing Compiler for Deep Learning. In *13th USENIX Symposium on Operating Systems Design and Implementation (OSDI 18)*. 578–594.

- [9] compilade. 2024. ggml-quants: ternary packing for TriLMs and BitNet b1.58. GitHub Pull Request #8151. https://github.com/ggml-org/llama.cpp/pull/8151

- [10] Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. 2022. LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. *Advances in neural information processing systems* 35 (2022), 30318–30332.

- [11] Xin Ding, Hao Wu, Yifan Yang, Shiqi Jiang, Qianxi Zhang, Donglin Bai, Zhibo Chen, and Ting Cao. 2025. StreamMind: Unlocking Full Frame Rate Streaming Video Dialogue through Event-Gated Cognition. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*. 13448–13459.

- [12] Dayou Du, Yijia Zhang, Shijie Cao, Jiaqi Guo, Ting Cao, Xiaowen Chu, and Ningyi Xu. 2024. BitDistiller: Unleashing the Potential of Sub-4-Bit LLMs via Self-Distillation. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 102–116.

- [13] Ryan Ehrlich, Bradley Brown, Jordan Juravsky, Ronald Clark, Christopher Ré, and Azalia Mirhoseini. 2025. CodeMonkeys: Scaling Test-Time Compute for Software Engineering. *arXiv preprint arXiv:2501.14723* (2025).

- [14] Falcon-LLM Team. 2024. The Falcon 3 Family of Open Models. https://huggingface.co/blog/falcon3.

- [15] Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. 2023. GPTQ: Accurate Post-training Quantization for Generative Pretrained Transformers. In *International Conference on Learning Representations*.

- [16] ggml-org. 2025. *llama.cpp: LLM inference in C/C++*. https://github.com/ggml-org/llama.cpp

- [17] Zhirui Huang, Rui Ma, Shijie Cao, Ran Shu, Ian Wang, Ting Cao, Chixiao Chen, and Yongqiang Xiong. 2025. Tenet: An Efficient Sparsity-Aware LUT-Centric Architecture for Ternary LLM Inference on Edge. *arXiv preprint arXiv:2509.13765* (2025).

- [18] Marissa Ikonomidis, T.J. Alumbaugh, Mark Sherwood, and Cormac Brick. 2025. Gemma 3 on mobile and web with Google AI Edge. Google Developers Blog. https://developers.googleblog.com/en/gemma-3-on-mobile-and-web-with-google-ai-edge/ Accessed December 5, 2025.

- [19] Intel Corporation. 2022. *Intel*<sup>*®*</sup> *Core*<sup>*™*</sup> *i7-13700K Processor*. Intel Corporation. https://www.intel.com/content/www/us/en/products/sku/230500/intel-core-i713700k-processor-30m-cache-up-to-5-40-ghz/specifications.html

- [20] Intel Corporation. 2022. *Intrinsics for Intel*<sup>*®*</sup> *Advanced Vector Extensions 2 (Intel*<sup>*®*</sup> *AVX2)*. Intel Corporation. https://www.intel.com/content/www/us/en/docs/cpp-compiler/developer-guide-reference/2021-8/intrinsics-for-avx2.html Intel<sup>®</sup> C++ Compiler Classic Developer Guide and Reference, Version 2021.10. Accessed May 8, 2025.

- [21] Intel Corporation. 2025. Fix Performance Bottlenecks with Intel<sup>®</sup> VTune<sup>™</sup> Profiler. Intel Developer Website. https://www.intel.com/content/www/us/en/developer/tools/oneapi/vtune-profiler.html Accessed May 8, 2025.

- [22] Ayush Kaushal, Tejas Vaidhya, Arnab Mondal, Tejas Pandey, Aaryan Bhagat, and Irina Rish. 2025. Surprising Effectiveness of Pretraining Ternary Language Model at Scale. In *International Conference on Learning Representations*. 40478–40525.

- [23] kinfey. 2024. Getting Started - Generative AI with Phi-3-mini: Running Phi-3-mini in Intel AI PC. Microsoft Developer Community Blog, Microsoft Tech Community. https://techcommunity.microsoft.com/blog/azuredevcommunityblog/getting-started---generative-ai-with-phi-3-mini-running-phi-3-mini-in-intel-ai-p/4147246 Updated May 22, 2024, Version 4.0. Accessed December 5, 2025.

- [24] Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast Inference from Transformers via Speculative Decoding. In *International Conference on Machine Learning*, Vol. 202. PMLR, 19274–19286.

- [25] Borui Li, Yitao Wang, Haoran Ma, Ligeng Chen, Jun Xiao, and Shuai Wang. 2025. MobiLoRA: Accelerating LoRA-Based LLM Inference on Mobile Devices via Context-Aware KV Cache Optimization. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 23400–23410.

- [26] Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. 2024. AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration. In *Proceedings of Machine Learning and Systems*, Vol. 6. 87–100.

- [27] Zechun Liu, Changsheng Zhao, Hanxian Huang, Sijia Chen, Jing Zhang, Jiawei Zhao, Scott Roy, Lisa Jin, Yunyang Xiong, Yangyang Shi, et al. 2025. ParetoQ: Improving Scaling Laws in Extremely Low-Bit LLM Quantization. *arXiv preprint arXiv:2502.02631* (2025).

- [28] Shuming Ma, Hongyu Wang, Shaohan Huang, Xingxing Zhang, Ying Hu, Ting Song, Yan Xia, and Furu Wei. 2025. BitNet b1.58 2B4T Technical Report. *arXiv preprint arXiv:2504.12285* (2025).

- [29] Shuming Ma, Hongyu Wang, Lingxiao Ma, Lei Wang, Wenhui Wang, Shaohan Huang, Lifeng Dong, Ruiping Wang, Jilong Xue, and Furu Wei. 2024. The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits. *arXiv preprint arXiv:2402.17764* (2024).

- [30] Yusuf Mehdi. 2024. Introducing Copilot+ PCs. The Official Microsoft Blog. https://blogs.microsoft.com/blog/2024/05/20/introducing-copilot-pcs/ Accessed May 8, 2025.

- [31] Mohamed Mekkouri, Marc Sun, Leandro von Werra, Pedro Cuenca, Omar Sanseviero, and Thomas Wolf. 2024. Fine-tuning LLMs to 1.58bit: Extreme Quantization Made Easy. https://huggingface.co/blog/1_58_llm_extreme_quantization.

- [32] Zhiwen Mo, Lei Wang, Jianyu Wei, Zhichen Zeng, Shijie Cao, Lingxiao Ma, Naifeng Jing, Ting Cao, Jilong Xue, Fan Yang, et al. 2025. LUT Tensor Core: A Software-Hardware Co-Design for LUT-Based Low-Bit LLM Inference. In *Proceedings of the 52nd Annual International Symposium on Computer Architecture*. doi:10.1145/3695053.3731057

- [33] NVIDIA Corporation. 2020. *NVIDIA A100 Tensor Core GPU Architecture*. Technical Report. NVIDIA Corporation. https://images.nvidia.cn/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf Accessed May 8, 2025.

- [34] Hyunwoo Oh, KyungIn Nam, Rajat Bhattacharjya, Hanning Chen, Tamoghno Das, Sanggeon Yun, Suyeon Jang, Andrew Ding, Nikil Dutt, and Mohsen Imani. 2025. T-SAR: A Full-Stack Co-design for CPU-Only Ternary LLM Inference via In-Place SIMD ALU Reorganization. *arXiv preprint arXiv:2511.13676* (2025).

- [35] Gunho Park, Baeseong Park, Minsub Kim, Sungjae Lee, Jeonghoon Kim, Beomseok Kwon, Se Jung Kwon, Byeongwook Kim, Youngjoo Lee, and Dongsoo Lee. 2024. LUT-GEMM: Quantized Matrix Multiplication based on LUTs for Efficient Inference in Large-Scale Generative Language Models. In *International Conference on Learning Representations*.

- [36] Qualcomm Technologies, Inc. 2024. *Unlocking on-device generative AI with an NPU and heterogeneous computing*. Technical Report. Qualcomm Technologies, Inc. https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Unlocking-on-device-generative-AI-with-an-NPU-and-heterogeneous-computing.pdf Accessed May 8, 2025.

- [37] Leming Shen, Qiang Yang, Yuanqing Zheng, and Mo Li. 2025. AutoIOT: LLM-Driven Automated Natural Language Programming for AIoT Applications. In *Proceedings of the 31st Annual International Conference on Mobile Computing and Networking*. 468–482.

- [38] Zheyu Shen, Yexiao He, Ziyao Wang, Yuning Zhang, Guoheng Sun, Wanghao Ye, and Ang Li. 2025. EdgeLoRA: An Efficient Multi-Tenant LLM Serving System on Edge Devices. In *Proceedings of the 23rd Annual International Conference on Mobile Systems, Applications and Services*. 138–153.

- [39] Hongyu Wang, Shuming Ma, Li Dong, Shaohan Huang, Huaijie Wang, Lingxiao Ma, Fan Yang, Ruiping Wang, Yi Wu, and Furu Wei. 2023. BitNet: Scaling 1-bit Transformers for Large Language Models. *arXiv preprint arXiv:2310.11453* (2023).

- [40] Jinheng Wang, Hansong Zhou, Ting Song, Shijie Cao, Yan Xia, Ting Cao, Jianyu Wei, Shuming Ma, Hongyu Wang, and Furu Wei. 2025. Bitnet.cpp: Efficient Edge Inference for Ternary LLMs. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 9305–9322. doi:10.18653/v1/2025.acl-long.457

- [41] Jianyu Wei, Shijie Cao, Ting Cao, Lingxiao Ma, Lei Wang, Yanyong Zhang, and Mao Yang. 2025. T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge. In *Proceedings of the Twentieth European Conference on Computer Systems*. doi:10.1145/3689031.3696099

- [42] Hao Wen, Yuanchun Li, Guohong Liu, Shanhui Zhao, Tao Yu, Toby Jia-Jun Li, Shiqi Jiang, Yunhao Liu, Yaqin Zhang, and Yunxin Liu. 2024. AutoDroid: LLM-Powered Task Automation in Android. In *Proceedings of the 30th Annual International Conference on Mobile Computing and Networking*. 543–557.

- [43] Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, and Song Han. 2023. Smoothquant: Accurate and efficient post-training quantization for large language models. In *International Conference on Machine Learning*. PMLR, 38087–38099.

- [44] Jinliang Yuan, Chen Yang, Dongqi Cai, Shihe Wang, Xin Yuan, Zeling Zhang, Xiang Li, Dingge Zhang, Hanzi Mei, Xianqing Jia, et al. 2024. Mobile foundation model as firmware. In *Proceedings of the 30th Annual International Conference on Mobile Computing and Networking*. 279–295.

## A Artifact Appendix

## A.1 Abstract

The source code for this work is vlut.cpp, available at https://github.com/OpenBitSys/vlut.cpp. Pre-converted GGUF models are hosted on HuggingFace at https://huggingface.co/collections/XXXXyu/vlutcpp. Detailed evaluation instructions (Evaluation.md) and all scripts are in the evaluation/ directory of the repository.

The instructions below focus on a minimal reproduction of vlut.cpp on a single device with one pre-converted model (< 1 hour). Extending to other models and devices is straightforward (same scripts, different MODEL_DIR and DEVICE_NAME). A full comparison against all baselines requires additional setup described in Evaluation.md (> 1 day per device).

## A.2 Artifact check-list (meta-information)

• **Algorithm:** vector LUT-based mpGeMM

• **Compilation:** CMake ≥3.14, C++17 (GCC ≥9 / Clang ≥10)

• **Model:** pre-converted GGUF models, available at https://huggingface.co/collections/XXXXyu/vlutcpp

• **Run-time environment:** Ubuntu 20.04+ / WSL2 / Android

• **Hardware:** x86_64 AVX2 or ARMv8 NEON/SVE CPU; ≥4 GB RAM (inference only) or ≥24 GB RAM (manual model conversion)

• **Execution:** exclusive access to performance cores

• **Metrics:** kernel throughput (runs/s), token throughput (tokens/s)

• **Output:** CSV summaries, PDF figures via Python plotting

• **Experiments:** GeMM benchmark, end-to-end prefilling, end-to-end batched decoding

• **How much disk space required (approximately)?:** ≥16 GB for vlut.cpp models; ≥64 GB for full comparison with baselines

• **How much time is needed to prepare workflow (approximately)?:** ∼30 min (build + model download)

• **How much time is needed to complete experiments (approximately)?:** < 1 hour for minimal reproduction; > 1 day per device for full comparison

• **Publicly available?:** Yes

• **Code licenses (if publicly available)?:** MIT

## A.3 Description

*A.3.1 How to access.*

• Source code: https://github.com/OpenBitSys/vlut.cpp

• Pre-converted models: https://huggingface.co/collections/XXXXyu/vlutcpp

*A.3.2 Hardware dependencies.*

• Minimum: x86_64 CPU with AVX2, or ARMv8 CPU with NEON/SVE, ≥4 GB RAM

• Paper devices: Intel Core i7-13700K (PC), AMD Ryzen 7 5800H (laptop), RK3588/Cortex-A76 (Orange Pi 5 Plus SBC), Snapdragon 8 Elite (Xiaomi 15), ARM Neoverse-V1 (AWS Graviton 3)

*A.3.3 Software dependencies.*

• OS: Linux (Ubuntu 20.04+), Android (Termux), or WSL2

• Build: CMake ≥3.14, C++17 (GCC ≥9 or Clang ≥10)

• Python ≥3.10 with huggingface_hub, pandas, matplotlib

*A.3.4 Models.* Pre-converted GGUF models for vlut.cpp are hosted at https://huggingface.co/collections/XXXXyu/vlutcpp:

• HF BitNet 3B: XXXXyu/bitnet_b1_58-3B-vlut-gguf

• Llama3 8B: XXXXyu/Llama3-8B-1.58-100B-tokens-vlut-gguf

• Falcon3 1B: XXXXyu/Falcon3-1B-Instruct-1.58bit-vlut-gguf

• For manual model conversion or baseline evaluation, use the original HuggingFace weights (see Evaluation.md).

## A.4 Installation

*A.4.1 Build from source.* Clone the repository and build with CMake:

```text
git clone https://github.com/OpenBitSys/vlut.cpp.git
cd vlut.cpp
cmake -B build
cmake --build build --config Release -j4
```

Optional CMake flags: -DVLUT_SVE=ON for ARM SVE (e.g., AWS Graviton 3); -DTABLE_ENTRY_SIZE=<N> to change the *𝑁*-tile size (default: 32).

*A.4.2 Set up Python and download models.* Install Python dependencies and download pre-converted GGUF models. Store each model in a directory named after the model’s short name:

```text
pip install huggingface_hub pandas matplotlib
# download pre-converted models (example: Llama3 8B)
hf download XXXXyu/Llama3-8B-1.58-100B-tokens-vlut-gguf \
ggml-model-I1_V_2.gguf ggml-model-I2_V_4.gguf \
--local-dir ~/models/Llama3-8B-1.58-100B-tokens
```

Repeat for other models, replacing the repository ID and --local-dir accordingly.

## A.5 Experiment Workflow

*A.5.1 Quick functional check.* Verify the build by running a single batched-decoding pass:

```text
./build/bin/llama-batched \
-m ~/models/Llama3-8B-1.58-100B-tokens/ggml-model-I1_V_2.gguf \
-p "I believe" -np 32 -n 16 -t 4 -ngl 0 \
--temp 0.5 --repeat-penalty 1.5
```

The model should load without errors and print generated text from 32 parallel sequences.

*A.5.2 Minimal reproduction (one device, one model).* Set environment variables and run the three benchmarks:

```text
export DEVICE_NAME=mydevice
export MODEL_DIR=~/models/Llama3-8B-1.58-100B-tokens
# 1. GeMM kernel benchmark (single- and multi-threaded)
./evaluation/scripts/bench-gemm.sh "$DEVICE_NAME" 1 256
./evaluation/scripts/bench-gemm.sh "$DEVICE_NAME" 4 256
# 2. End-to-end prefilling
DEVICE_NAME="$DEVICE_NAME" MODEL_DIR="$MODEL_DIR" \
./evaluation/scripts/bench-e2e-prefill.sh
# 3. End-to-end batched decoding
DEVICE_NAME="$DEVICE_NAME" MODEL_DIR="$MODEL_DIR" \
./evaluation/scripts/bench-e2e-batch.sh
```

Raw results (CSV/log) are written to directories under evaluation/, named results_gemm_${DEVICE_NAME}, results_e2e_prefill_${DEVICE_NAME}, and results_e2e_batch_${DEVICE_NAME}. The scripts benchmark all vlut.cpp quantization variants found in MODEL_DIR and skip missing baselines with warnings.

*A.5.3 Other models and devices.* To evaluate additional models, change MODEL_DIR and re-run Steps 2–3 (the GeMM benchmark uses built-in shapes and only needs to run once per device). To evaluate additional devices, run on different hardware with a new DEVICE_NAME (results saved with different folder names).

*A.5.4 Full paper comparison.* The same scripts automatically benchmark baselines (llama.cpp, T-MAC, bitnet.cpp) when their repositories and model files are present. Place all repositories as siblings in the same workspace and prepare baseline model files as described in Evaluation.md. Note that T-MAC and bitnet.cpp may require re-compilation per model or quantization variant.

## A.6 Evaluation and Expected Results

Generate figures and summary reports from raw results. Each plotting script accepts --single-thread, --multi-thread, or --both (default):

```text
python evaluation/scripts/plot/plot_gemm_combined.py
python evaluation/scripts/plot/plot_e2e_prefill_combined.py
python evaluation/scripts/plot/plot_e2e_batch_combined.py
```

Output PDF figures are saved to evaluation/figures/ and CSV reports to evaluation/reports_*/. The device identifier mydevice is recognized by the plotting scripts as a built-in dummy identifier. The paper’s canonical identifiers are: pc_intel, laptop_amd, orangepi, smartphone, aws_arm.

Absolute throughput varies by hardware, but relative speedup trends should match the paper: vlut.cpp generally outperforms baselines in GeMM throughput, prefilling speed, and parallel decoding throughput; the I1 quantization remains competitive while using fewer bits. On AWS Graviton 3, llama.cpp’s Q4_0 for HF BitNet 3B can be relatively strong due to ARM-specific 4-bit kernel optimizations. Without baselines, CSV speedup reports will be incomplete—verify raw results and figures instead.

## A.7 Experiment Customization

*A.7.1 Build-time options.* vlut.cpp exposes two CMake flags that affect performance:

• -DTABLE_ENTRY_SIZE=<N>: *𝑁*-tile size (default: 32). Larger values (e.g., 64) may improve throughput on some CPUs.

• -DVLUT_SVE=ON: enable ARM SVE intrinsics (e.g., AWS Graviton 3).

*A.7.2 Quantization types.* Five Vec-LUT packings are available (I1_V, I1_V_2, I2_V, I2_V_4, I2_V_8), controlling the *𝐾*-tiling and packed weight layout. All five are provided as pre-converted models on HuggingFace. The examples above use I1_V_2 and I2_V_4, which are performant on most devices. To convert models with a specific packing manually, see Evaluation.md.

*A.7.3 Benchmark script arguments.* The GeMM script takes positional arguments: bench-gemm.sh <device> <threads> <seq_len> [entry_size]. The end-to-end scripts accept environment variables to override defaults:

• Prefilling (bench-e2e-prefill.sh): PROMPT_LENGTH (default 128,256,512), THREAD_COUNT (default 1,4), REPEAT_COUNT (default 3).

• Batched decoding (bench-e2e-batch.sh): PARALLEL_SEQS (default 64,128,256), THREAD_COUNT (default 4), PREFILL_LEN (default 16), TOKEN_GEN_LENS (default 16).

*A.7.4 Automated configuration search.* search-config.sh sweeps over *𝑁*-tile sizes (16, 32, 64) and thread counts (1, 4, 8) to find the best configuration for a given device. Results are written to evaluation/results_search/.

*A.7.5 Other models.* Beyond the three models evaluated in the paper, vlut.cpp also supports more ternary models. Convert and evaluate them following the instructions in Evaluation.md.

## A.8 Notes

• Set the CPU governor to performance mode and minimize background processes for stable results.

• On heterogeneous CPUs (e.g., ARM big.LITTLE), use --cpu-mask and --cpu-strict to pin inference to performance cores.

• The end-to-end scripts delete target result directories before writing; back up results if needed.

• If you encounter an awk error in bench-gemm.sh, replace test-to-csv.sh with test-to-csv-backup.sh in the script.
