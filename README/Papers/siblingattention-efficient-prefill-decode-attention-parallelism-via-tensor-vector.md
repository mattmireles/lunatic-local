# SiblingAttention: Efficient Prefill-Decode Attention Parallelism via Tensor-Vector Specialization

> **Paper metadata**
>
> - **Authors:** Jianxing Xu, Yuanbo Wen, Yihan Wang, Jun Bi, Jianuo Xin, Xiyue Yu, Zidong Du, Qi Guo
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-03
> - **Identifier:** arXiv:2612.05716v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.05716v1)
> - **Ingest source:** `README/Papers/pdfs/siblingattention-efficient-prefill-decode-attention-parallelism-via-tensor-vector-specialization.pdf` ([PDF](https://arxiv.org/pdf/2612.05716v1))
> - **Source SHA-256:** `927d7102318775741aa4947b1f09fe41605e71d826b96ad9add29ca85f0106bb`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — B · What can concurrent requests share without delaying active streams?
- [Nexus:Proactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving](./nexus-proactive-intra-gpu-disaggregation-of-prefill-and-decode-in-llm-serving.md) — Measure contention between prompt ingestion and generation.
- **Papers:** [SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills](./sarathi-efficient-llm-inference-by-piggybacking-decodes-with-chunked-prefills.md) — cited in references (arXiv:2308.16369)
- **Papers:** [DeepSpeed-FastGen: High-throughput Text Generation for LLMs via MII and DeepSpeed-Inference](./deepspeed-fastgen-high-throughput-text-generation-for-llms-via-mii-and-deepspeed.md) — cited in references (arXiv:2401.08671)
- **Papers:** [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](./splitwise-efficient-generative-llm-inference-using-phase-splitting.md) — cited in references (arXiv:2024.00019)

---

# SiblingAttention: Efficient Prefill-Decode Attention Parallelism via Tensor-Vector Specialization

Jianxing Xu<sup>1,2,∗</sup> Yuanbo Wen<sup>2,3,†</sup> Yihan Wang<sup>2,3</sup> Jun Bi<sup>2</sup> Jianuo Xin<sup>2,3</sup> Xiyue Yu<sup>1,2</sup> Zidong Du<sup>2,3</sup> Qi Guo<sup>2,3,†</sup>

1University of Science and Technology of China

2State Key Lab of Processors, Institute of Computing Technology, Chinese Academy of Sciences

3University of Chinese Academy of Sciences

## Abstract

The growing demand for large language models (LLMs) has intensified the need for high-throughput, multi-request inference. To improve GPU utilization, modern LLM serving systems leverage hybrid batching and chunked prefill techniques to process prefill and decode requests together. While such batching naturally enables joint processing of prefill and decode tokens in the model’s token-wise layers, attention requires dedicated techniques to exploit prefill-decode parallelism. Recent work, POD-Attention, enables concurrent prefill-decode attention execution within the same GPU streaming multiprocessor (SM). However, this concurrency fails to translate into effective parallelism. The primary bottleneck lies in the contention between prefill and decode attention for the tensor units (Tensor Cores), causing serialization while leaving substantial computational capacity in the vector units (CUDA Cores) underutilized.

In this paper, we propose SiblingAttention, an attention kernel that enables effective intra-SM prefill-decode parallelism via tensor-vector specialization. SiblingAttention specializes warpgroups within each persistent CTA to execute either prefill or decode attention, mapping their major computations to the tensor and vector units, respectively, thus mitigating compute unit contention. Building on this, we introduce on-chip storage optimizations that reduce the memory footprints of individual warpgroups and asymmetrically allocate the register and shared memory resources, ensuring prefill-decode attention co-residency under hardware constraints. Furthermore, we develop adaptive work-tile scheduling that allows prefill warpgroups to switch roles and atomically acquire remaining decode work tiles, alleviating workload imbalance under decode-heavy scenarios. Evaluations on Hopper GPUs show that SiblingAttention achieves up to 2.07× mean speedup in prefill-decode attention over POD-Attention across diverse hybrid batch configurations, with near-optimal parallelism efficiency. When integrated into vLLM, SiblingAttention further improves end-to-end serving throughput by up to 15.4% and reduces P95 TTFT by up to 27.7% over POD-Attention.

> ∗Jianxing Xu contributed as a Ph.D. student at the University of Science and Technology of China and was also with the State Key Lab of Processors, Institute of Computing Technology, Chinese Academy of Sciences.

> †Corresponding authors (wenyuanbo@ict.ac.cn, guoqi@ict.ac.cn)

## 1 Introduction

Efficient large language model (LLM) serving requires high-throughput processing of many concurrent requests, each consisting of a compute-intensive prefill phase and a memory-intensive decode phase [24, 41]. To exploit the complementary nature of the two phases, modern LLM serving systems [1, 12, 14] leverage hybrid batching and chunked prefill techniques [2, 38] to process prefill and decode requests together within the same inference iteration. For token-wise layers (e.g., linear projections and normalization), tokens from different requests can be concatenated and processed jointly through batched kernels [38].

Attention, however, must preserve the sequence boundaries of individual requests [38], preventing the prefill and decode tokens from being processed as a single undifferentiated sequence. Consequently, hybrid batching alone does not directly enable efficient joint prefill-decode attention execution. Moreover, existing attention kernels are typically optimized separately for prefill and decode [6, 8, 28, 29, 36], causing the two computations to execute sequentially even within a hybrid batch. Recent work, POD-Attention [13], addresses this limitation through CTA specialization and SM-aware scheduling, enabling concurrent prefill-decode attention execution within the same GPU SM. However, we observe that this concurrency fails to translate into effective parallelism, due to contention between prefill and decode attention for the tensor units (Tensor Cores). This contention arises because POD-Attention maps the GEMMs of both phases to the tensor units, serializing them while leaving the vector units (CUDA Cores) underutilized.

A tensor-vector specialized scheme presents a promising solution to this problem: prefill attention exposes abundant arithmetic intensity and can benefit from tensor-unit acceleration, whereas decode attention operates on short query sequences and can be efficiently mapped to vector units. This allows effective parallel execution of the two attention phases with minimal tensor unit contention, exploiting their complementary hardware resource demands.

However, achieving such prefill-decode attention parallelism poses several challenges. Compute-wise, prefill and decode attention each require a distinct compute mapping that maximizes their independent execution efficiency, while their shared use of vector units for softmax requires additional coordination. Storage-wise, the asymmetric on-chip storage demands of the two phases require careful management of the limited register and shared-memory resources to ensure their intra-SM co-residency. Scheduling-wise, imbalanced prefill-decode workloads can leave resources idle when one phase completes earlier than the other, necessitating adaptive workload redistribution.

In this paper, we present SiblingAttention, an attention kernel that enables effective intra-SM prefill-decode parallelism via tensor-vector specialization. Within each persistent CTA, SiblingAttention assigns dedicated warpgroups to execute prefill and decode attention through specialized tensor-vector compute mapping, while employing the decode softmax yielding technique to reduce vector unit interference. We further introduce on-chip storage optimizations that combine memory footprint reduction with asymmetric resource allocation to accommodate the distinct requirements of the two phases. Moreover, we develop adaptive work-tile scheduling that allows prefill warpgroups to dynamically switch roles and participate in the remaining decode computation, mitigating workload imbalance and improving resource utilization. Evaluations on Hopper GPUs show that SiblingAttention achieves up to 2.07× mean speedup in prefill-decode attention over POD-Attention across diverse hybrid batch configurations. End-to-end evaluation results also demonstrate that SiblingAttention improves end-to-end LLM serving throughput by up to 15.4% and reduces P95 TTFT by up to 27.7% over POD-Attention. The main contributions are summarized as follows:

- **Specialized tensor-vector compute mapping.** We propose a tensor-vector specialized execution scheme with the decode softmax yielding technique, eliminating tensor unit contention while reducing vector unit interference to enable effective intra-SM parallelism.
- **Asymmetric on-chip storage optimization.** We develop memory footprint reduction and asymmetric resource allocation techniques that enable efficient prefill-decode co-residency under limited SM storage resources.
- **Adaptive work-tile scheduling.** We design an atomic-based scheduling mechanism with dynamic warpgroup role switching to alleviate workload imbalance and improve resource utilization under decode-heavy scenarios.
- **Extensive evaluation.** We implement SiblingAttention for NVIDIA Hopper GPUs and evaluate it against existing serial and parallel baselines in both kernel-level and end-to-end experiments across diverse configurations.

## 2 Background and Motivation

### 2.1 Hybrid Batching and Chunked Prefill Inference

Hybrid batching combines prefill and decode requests in the same iteration, while chunked prefill splits long prefill requests into chunks to limit interference with ongoing decodes [12, 38]. A typical hybrid batch contains one $C$-token prefill chunk and multiple decode requests, each contributing one query token [1]. While token-wise operations process these tokens jointly, attention must preserve each request’s sequence boundaries and causal dependencies [31]. Moreover, as most attention kernels are optimized separately for the two phases, serving systems typically execute prefill and decode attention sequentially within a hybrid batch [13].

**Figure 1.** Parallel speedups of POD-Attention on H20 with one $C = 1024$ prefill chunk with varying context length and decode batch size. A speedup of 1× indicates serial execution.

Following the methodology of POD-Attention [13], we profile hybrid batch inference in vLLM [14] on an NVIDIA H20 GPU using the Llama-3-8B model [16]. We set the prefill chunk size to $C = 1024$ and combine one prefill chunk with 64 decode requests, measuring the execution time breakdown of the iteration processing the last prefill chunk under different context lengths. At a context length of 16K, prefill and decode attention together account for 47% of the iteration time. This observation identifies attention as a key optimization target in long-context hybrid batch inference.

### 2.2 POD-Attention’s Concurrency–Parallelism Gap

POD-Attention facilitates concurrent prefill-decode attention execution by horizontally stitching existing kernels for the two phases. It specializes CTAs for prefill and decode and uses SM-aware CTA scheduling to co-locate them on the same SM, allowing prefill and decode attention to execute concurrently without mixing their independent attention sequences. However, we observe that this concurrency does not translate into effective parallelism, due to compute unit contention and inefficient on-chip storage allocation, which we analyze below.

**_Limited parallelism._** We first quantify how much of POD-Attention’s concurrency translates into actual parallelism on the H20 GPU. Following the attention settings of Llama-3-8B and GPT-OSS-20B [23], we use the FP16-FP32 precision<sup>1</sup>, use a single prefill chunk of $C = 1024$ tokens, and vary the decode batch size and context length. For each hybrid batch configuration, we measure the joint execution time $t_{\mathrm{pd}}$ of POD-Attention, along with the execution times $t_{\mathrm{p}}$ and $t_{\mathrm{d}}$ when running only the prefill or decode path, respectively. We define the prefill-decode parallel speedup as

$$S_{\mathrm{pd}} = \frac{t_{\mathrm{p}} + t_{\mathrm{d}}}{t_{\mathrm{pd}}}. \qquad (1)$$

> 1FP16 Q/K/V inputs and outputs with FP32 accumulation.

**Figure 2.** Tensor unit utilization and effective attention throughput of POD-Attention on H20 with Llama-3-8B attention settings, measured separately for prefill and decode.

Here, $S_{\mathrm{pd}} = 1$ corresponds to serial execution, and $S_{\mathrm{pd}}$ approaches 2 under perfect overlap of balanced phases. However, as shown in Fig. 1, the geometric-mean $S_{\mathrm{pd}}$ of POD-Attention is only 1.09× across the evaluated configurations; 70% of them achieve less than 1.1×, and some even fall below 1×, i.e., slower than serial execution. These results suggest that this concurrency yields only near-serial performance.

**_Contention for tensor units._** One key factor limiting POD-Attention’s effectiveness is the compute mapping of the two phases: both prefill and decode attention execute the $QK^{\top}$ and $PV$ GEMMs on the tensor units. To characterize their compute demands, we profile each phase separately under the Llama-3-8B attention settings, with a single $C = 1024$ prefill chunk and a decode batch size of 64, while varying the context length. As shown in Fig. 2, when run in isolation, prefill and decode reach tensor unit utilization of 81.3% and 68.8%, respectively. As their combined demand far exceeds the tensor unit capacity, the two phases inevitably contend for the tensor units when co-located on the same SM, serializing their execution. Moreover, the high tensor unit utilization of decode does not translate into useful computation: decode achieves at most 13.9 effective TFLOPS, compared with up to 70.9 effective TFLOPS for prefill. The short decode query sequence cannot provide enough rows to fill the tensor unit matrix operand, wasting much of the tensor execution capacity that could otherwise serve prefill. This motivates SiblingAttention to map decode attention to the vector units instead, reserving tensor units for prefill.

**_Redundant on-chip storage allocation._** Prefill and decode attention have asymmetric register and shared memory demands. In POD-Attention, CTA specialization occurs within a single kernel: the shared memory size per CTA is fixed at kernel launch, and the static register allocation per thread must accommodate the more demanding prefill path. Consequently, all CTAs receive the same on-chip storage allocation regardless of their roles. As shown in Table 1 for the Llama-3-8B attention settings, where each CTA consists of 128 threads (i.e., one warpgroup), decode CTAs are thus allocated more shared memory and registers than their demands. With this redundancy, an SM’s on-chip storage accommodates only one prefill CTA and one decode CTA, limiting residency and resource utilization of the SM.

**Table 1.** Per-CTA on-chip storage demand and allocation of POD-Attention on H20. This allocation admits only one prefill and one decode CTA per SM.

| CTA role | Shared memory (KiB) Demand | Shared memory (KiB) Alloc. | Registers Demand | Registers Alloc. |
|---|---|---|---|---|
| Prefill | 96 | 96 | ∼248 | 256 |
| Decode | 65 | 96 | ∼160 | 256 |

In summary, POD-Attention’s CTA-specialized method achieves intra-SM concurrency but remains constrained by tensor unit contention and symmetric storage allocation. They motivate SiblingAttention to shift prefill-decode specialization from CTAs to warpgroups within a persistent CTA on each SM. This finer-grained execution paradigm lays the foundation for specialized tensor-vector compute mapping and asymmetric on-chip storage allocation, enabling effective intra-SM prefill-decode attention parallelism.

## 3 Overview of SiblingAttention

SiblingAttention is a novel persistent attention kernel that achieves prefill-decode attention parallelism within each GPU SM via tensor-vector specialization. SiblingAttention’s central design choice is to shift prefill-decode specialization from CTAs to warpgroups. As illustrated in Fig. 3(a), POD-Attention specializes separate prefill and decode CTAs and co-locates them on an SM through SM-aware CTA scheduling. By contrast, as shown in Fig. 3(b), SiblingAttention employs one persistent CTA per SM [11], consolidating on-chip resource management across its warpgroups. Each warpgroup, paired with a TMA warp that stages its input tiles through shared memory [4], independently processes prefill or decode attention work tiles in parallel.

**Figure 3.** Comparison of prefill-decode attention execution paradigms. (a) POD-Attention specializes separate CTAs and co-locates them on an SM. (b) SiblingAttention specializes warpgroups within one persistent CTA per SM, enabling complementary compute mapping and asymmetric on-chip storage allocation.

This warpgroup-specialized paradigm enables three complementary techniques. First, prefill warpgroups execute GEMMs on the tensor units, whereas decode warpgroups execute entirely on the vector units, thereby eliminating tensor unit contention. Second, the persistent CTA manages the SM’s on-chip storage as a common pool, allowing asymmetric allocation of the shared memory and registers to prefill and decode warpgroups. Third, warpgroup roles need not remain fixed throughout the kernel: a prefill warpgroup that exhausts its prefill work can switch to the decode role<sup>2</sup> and atomically claim the remaining decode work tiles. The following sections describe the compute, storage, and scheduling techniques built on this paradigm.

> 2In SiblingAttention, prefill attention requires more shared memory and registers than decode, so a prefill warpgroup can switch to decode using its existing allocation. The reverse switch may incur significant overhead.

## 4 Tensor-Vector Compute Mapping

SiblingAttention maps prefill attention GEMMs to the tensor units and the entire decode attention computation to the vector units, thereby eliminating the tensor unit contention between prefill and decode observed in POD-Attention. In addition, SiblingAttention employs decode softmax yielding to mitigate vector unit interference between prefill softmax and decode attention.

### 4.1 Phase-Specialized Compute Mapping

**_Prefill on tensor units._** On Hopper GPUs, SiblingAttention’s prefill attention computation builds on the design of FlashAttention-3 [29]. Concretely, a prefill warpgroup processes an attention row block using a query ($Q$) tile while iterating over the corresponding key ($K$) and value ($V$) tiles. The $QK^{\top}$ and $PV$ GEMMs are mapped to Hopper WGMMA instructions [18, 22], exploiting the large query dimension and high arithmetic intensity of the prefill phase. The intervening online softmax operations, including row-wise reductions, exponentiation, and output rescaling, are performed on the vector units. When multiple prefill warpgroups are active, they process different $Q$ tiles while sharing the same $K$ and $V$ tiles staged by a designated TMA warp, reducing redundant memory transfers.

**_Decode on vector units._** Unlike prefill, decode attention typically involves only one query token per request, making tensor unit GEMMs inefficient due to the padding required by their matrix tile shapes. SiblingAttention therefore executes decode attention entirely on the vector units using a warp-parallel mapping. Each decode warpgroup distributes $K$ and $V$ positions across its warps, while the lanes within each warp cooperatively compute $QK^{\top}$ dot products along the head dimension using vector multiply-accumulate instructions (e.g., HFMA2) and cross-lane reductions. The resulting scores are processed by online softmax and used to accumulate weighted $V$ vectors, with cross-warp partial results combined through shared memory when necessary. This mapping avoids padded tensor-unit computation and leaves the tensor units available for prefill GEMMs.

**Figure 4.** Comparison of prefill-decode attention timelines. (a) Decode softmax runs first, leaving the tensor units idle while prefill waits. (b) Decode yields to prefill softmax, allowing the prefill $PV$ GEMM to start earlier and overlap with the resumed decode softmax.

### 4.2 Decode Softmax Yielding

Despite eliminating tensor unit contention, the two phases may still interfere on the vector units, as prefill attention performs softmax in parallel with decode attention. In prefill, softmax lies on the dependency path between the $QK^{\top}$ and $PV$ GEMMs. Interference from concurrent decode computation can therefore delay prefill softmax and postpone the subsequent $PV$ GEMM. Such delays are particularly costly, as they can leave the high-throughput tensor units underutilized and reduce opportunities to overlap prefill’s $PV$ GEMM with decode’s vector computation.

To mitigate this interference, SiblingAttention introduces the decode softmax yielding technique, a lightweight coordination mechanism that prioritizes prefill softmax execution. Specifically, prefill warpgroups indicate their ongoing softmax execution through lightweight shared memory flags. Before entering its own softmax stage, a decode warpgroup opportunistically checks whether prefill softmax is active. If prefill softmax is active, the decode warpgroup temporarily yields using the nanosleep instruction [22]. This mechanism incurs only ordinary shared memory writes on the prefill path and conditional flag checks at decode softmax boundaries, minimizing coordination overhead. As illustrated in Fig. 4, by allowing prefill softmax to progress with less interference, decode softmax yielding enables prefill attention to advance sooner to its subsequent $PV$ GEMM, which can then execute concurrently with the resumed vector computation of decode attention.

## 5 Asymmetric Storage Optimization

To facilitate effective prefill-decode attention parallelism, multiple prefill and decode warpgroups must co-reside on the same SM within a single persistent CTA. However, their combined register and shared memory requirements can exceed the SM’s on-chip storage capacity, and the two phases exhibit substantially different resource demands. To address these challenges, SiblingAttention combines footprint reduction with asymmetric resource allocation to enable co-residency and accommodate more warpgroups.

**Figure 5.** Comparison of the two schedules for the same work tiles from a hybrid batch in a 3-warpgroup (WG) CTA. (a) With static warpgroup roles, WG2 drains all decode tiles alone. (b) WG0 and WG1 atomically claim unassigned decode tiles after completing prefill tiles, shortening the decode tail.

### 5.1 On-Chip Storage Footprint Reduction

**_Reduced-precision accumulators._** The prefill attention score $S$ and output $O$ tiles are among the largest consumers of registers. Instead of retaining GEMM accumulators in FP32 as in FlashAttention-3 [29], SiblingAttention uses FP16 accumulation for the prefill attention GEMMs, storing the results in packed 16-bit representations. This nearly halves the registers required for the $S$ and $O$ tiles, leaving more capacity for co-resident warpgroups. To preserve numerical stability, key softmax operations including exponentiation and row-sum reduction are performed in FP32. We quantify the resulting numerical accuracy tradeoff in Section 8.

**_Shared memory reuse between $Q$ and $V$._** To reduce the shared memory footprint for increased warpgroup residency, SiblingAttention transfers the loaded query tile from shared memory ($s_Q$) into registers ($r_Q$) before the main attention loop, using $r_Q$ as the register-sourced operand of subsequent WGMMA operations. Since $s_Q$ is no longer needed afterward, its shared memory region can be reused for $s_V$, reducing the combined storage requirement from approximately size($s_Q$) + size($s_V$) to max(size($s_Q$), size($s_V$)). The reduced-precision accumulator technique introduced above further offsets the additional register demand of $r_Q$.

### 5.2 Asymmetric Resource Allocation

**_Pooled shared memory allocation._** In SiblingAttention, a persistent CTA manages a single shared memory allocation, and further partitions its regions among warpgroups at kernel initialization time. Unlike POD-Attention, where separate prefill and decode CTAs are subject to uniform per-CTA shared memory allocation, SiblingAttention allows the two phases to reserve different amounts of shared memory according to their respective demands. This CTA-wide pooling reduces redundant storage allocation and accommodates the asymmetric shared memory demands of prefill and decode attention.

**_Dynamic register redistribution._** While shared memory pooling enables flexible allocation across warpgroups, register capacity must also be carefully distributed to accommodate their distinct computational requirements. Hopper GPUs support warpgroup-level register redistribution through setmaxnreg instructions [22]. By leveraging this mechanism, SiblingAttention releases registers from TMA warps and redistributes the available capacity among computing warpgroups according to their roles. Together with shared memory pooling, this asymmetric allocation allows more prefill and decode warpgroups to co-reside within the SM’s on-chip storage limits.

## 6 Adaptive Work-Tile Scheduling

In multi-request LLM serving, each request undergoes one prefill phase but may undergo many decode iterations [26, 32]. Consequently, a hybrid batch can contain a small number of prefill requests alongside many ongoing decode requests [13, 42]. With static warpgroup role assignment, this workload imbalance can cause prefill warpgroups to finish their assigned tiles earlier, leaving them idle while decode warpgroups continue draining the remaining decode tiles. This decode tail prolongs the overall kernel execution time and causes hardware resource underutilization.

Since decode attention is typically memory bound [28], increasing the number of concurrently processed decode tiles can expose more memory-level parallelism and improve bandwidth utilization during the tail. To exploit this opportunity, SiblingAttention introduces adaptive work-tile scheduling that combines atomic work-tile acquisition with dynamic warpgroup role switching. This method allows prefill warpgroups to switch to the decode role upon exhausting their assigned prefill tiles and participate in the remaining decode computation, thereby increasing decode concurrency and shortening the overall kernel execution time.

### 6.1 Atomic Work-Tile Acquisition

To support dynamic warpgroup role switching, SiblingAttention first enables atomic acquisition of decode tiles. Concretely, SiblingAttention divides decode attention into independent work tiles and maintains an atomic counter in the GPU global memory to track the next unclaimed tile. Whenever a warpgroup enters the decode scheduling loop, it atomically fetches and increments the counter to acquire a unique tile index and processes the corresponding tile. This tile-granular scheduling mechanism allows newly converted decode warpgroups to acquire outstanding work without requiring explicit global redistribution of the tiles.

### 6.2 Dynamic Warpgroup Role Switching

When a prefill warpgroup exhausts its assigned prefill tiles, SiblingAttention allows it to switch to the decode role instead of remaining idle. The converted warpgroup adopts the vector-only decode compute mapping, and its associated TMA warp begins staging decode inputs. It then enters the same atomic work-tile acquisition loop as the original decode warpgroups, allowing additional decode tiles to be processed concurrently. Since this role switching only occurs at tile boundaries, it does not interrupt ongoing tile computation or require additional CTA launches.

Figure 5 illustrates adaptive scheduling under a decode-heavy workload. Under static role assignment, prefill warpgroups remain idle after completing their work while the original decode warpgroups continue processing the decode tail. With the proposed scheduling mechanism, the prefill warpgroups instead join the decode execution and acquire additional decode tiles, shortening the decode tail draining time and the overall kernel time.

## 7 Evaluation Methodology

### 7.1 Implementation and Evaluation Platforms

We implement SiblingAttention in approximately 19,000 lines of Python using NVIDIA CuTe DSL [19]. Rather than developing a monolithic attention kernel, we first develop independently executable warpgroup-level device functions for prefill and decode attention, each incorporating its specialized compute mapping. We then compose them into a persistent CTA with parallel coordination, asymmetric on-chip storage allocation, and adaptive work-tile scheduling to form the complete SiblingAttention kernel. To evaluate the practical benefits of SiblingAttention in LLM serving, we further integrate it into vLLM V1 [14] as an attention backend for hybrid batch attention computation.

We evaluate SiblingAttention on two NVIDIA Hopper GPUs: (1) H20 96GB SXM5 [20], and (2) H100 80GB PCIe. Despite sharing the same SM90 architecture, these GPUs exhibit substantially different compute and memory bandwidth characteristics. Specifically, the H20 has approximately twice the memory bandwidth of the H100 PCIe (4.0 vs. 2.0 TB/s), but its tensor compute throughput is significantly lower [15, 18]. Given its higher memory bandwidth and widespread use in LLM inference serving [33], we select the H20 GPU as our primary evaluation platform.

**Table 2.** Attention settings of the models used in evaluation. The GQA ratio is the number of query heads per KV head [3].

| Model | Head dim. | Q heads | KV heads | GQA ratio |
|---|---|---|---|---|
| Llama-3-8B [16] | 128 | 32 | 8 | 4 |
| GPT-OSS-20B [23] | 64 | 64 | 8 | 8 |
| Llama-2-7B [30] | 128 | 32 | 32 | 1 |
| Qwen3-1.7B [27] | 128 | 16 | 8 | 2 |

### 7.2 Evaluation Design

To comprehensively evaluate the performance and numerical accuracy of SiblingAttention, we conduct six evaluations in two categories.

**Performance.** We first evaluate the hybrid batch attention performance of SiblingAttention against existing serial and parallel attention methods. We use FP16 inputs under the attention settings of Llama-3-8B and GPT-OSS-20B, summarized in Table 2. Each hybrid batch configuration consists of one prefill chunk of $C$ tokens, $N$ decode requests, and a shared context length $L$. We fix $C = 1024$ and use two experimental settings: (1) varying $L$ with $N = 64$, and (2) varying $N$ with $L = 16384$. We measure the hybrid batch causal attention execution latency on both GPUs to assess the performance improvements over existing methods.

We then evaluate the prefill-decode parallel speedup and efficiency of SiblingAttention against POD-Attention on H20. Using the same two model attention settings, we fix $N = 64$ and vary the context length. The parallel speedup follows Eq. (1), and the parallel efficiency is defined as:

$$\mathrm{Efficiency}_{\mathrm{pd}} = \frac{\max(t_{\mathrm{p}}, t_{\mathrm{d}})}{t_{\mathrm{pd}}}, \qquad (2)$$

where $t_{\mathrm{pd}}$ denotes the hybrid batch attention execution time, while $t_{\mathrm{p}}$ and $t_{\mathrm{d}}$ are measured by executing the corresponding prefill and decode components independently within each implementation. These metrics quantify the benefits of concurrent execution and its effectiveness relative to the longer standalone attention phase.

We further evaluate the utilization of tensor and vector units and the effective arithmetic throughput of SiblingAttention against POD-Attention on the H20 GPU. We measure the compute unit utilization using NVIDIA Nsight Compute [21] and calculate the effective arithmetic throughput of each phase as the ratio of its useful arithmetic operations to the joint attention execution time. These metrics allow us to assess how effectively SiblingAttention exploits complementary tensor and vector computing resources while mitigating compute unit contention.

We also conduct an ablation study to quantify the contributions of the proposed coordination and scheduling techniques. To examine their effectiveness under decode-heavy workloads, we fix $C = 128$ and $N = 128$ while varying $L$ from 1K to 16K on H20 under the same two model attention settings. We consider three incremental variants: (1) TV, the basic tensor-vector parallel implementation with static warpgroup roles; (2) TV+Yield, which additionally enables decode softmax yielding; and (3) TV+Yield+Sched, which further enables adaptive work-tile scheduling and represents the complete SiblingAttention implementation. All variants employ the same phase-specialized compute mapping and storage optimizations, allowing us to assess the incremental performance contributions of the two techniques.

Finally, we evaluate the end-to-end serving performance of SiblingAttention in vLLM V1 on a single H20 GPU using the Llama-3-8B and GPT-OSS-20B models. We set the per-iteration token budget to 1024 and use a KV cache page size of 64 tokens. We consider two representative workloads: the arXiv Summarization trace from the vAttention repository [25] that is also used in POD-Attention’s evaluation [13], and the Tool and Agent trace released by Mooncake [26], both replayed at 1× speed. To isolate the performance contribution of hybrid batch attention, we use FlashAttention-3 for prefill-only and decode-only batches, and vary the attention backend for hybrid batches among SiblingAttention and the baselines. We measure the output token throughput (tokens/s, TPS), P95 time to first token (TTFT), and P95 time per output token (TPOT).

**Numerical Accuracy.** We evaluate the numerical accuracy of SiblingAttention under the four model attention settings summarized in Table 2, covering different head dimensions and GQA ratios. Using the H20 GPU, we fix one prefill chunk of $C = 1024$ tokens and $N = 64$ decode requests while varying the context length. We generate random FP16 inputs $Q$, $K$, and $V$ by independently sampling from the distribution $\mathrm{N}(0, 1) + \mathrm{N}(0, 100) \cdot \mathrm{Bernoulli}(10^{-3})$, which incorporates occasional large outliers to approximate real LLM activations [9, 29]. We use FlashAttention-3 as the reference implementation and measure the root-mean-square error (RMSE) of the resulting attention outputs separately for prefill and decode, assessing the numerical impact of the reduced-precision accumulation technique.

### 7.3 Comparison Baselines

We compare SiblingAttention against three representative attention implementations, consisting of two serial baselines and one parallel baseline. Specifically, the baselines include: (1) **FlashAttention-3:** A highly optimized fused attention implementation for Hopper GPUs [29], representing a general-purpose serial baseline; (2) **FlashInfer:** A high-performance attention kernel library designed for LLM inference serving [36], providing separately optimized prefill and decode attention kernels; (3) **POD-Attention:** A state-of-the-art parallel attention kernel that enables concurrent prefill and decode attention execution through CTA specialization and SM-aware scheduling [13]. We use the POD-Attention implementation in FlashInfer for our evaluation.

## 8 Experimental Results

### 8.1 Hybrid Batch Attention Latency

Results in Fig. 6 show that SiblingAttention outperforms the existing serial and parallel attention methods in nearly all tested hybrid batch configurations. Across different combinations of GPUs, model attention settings, and experimental settings, SiblingAttention achieves geometric mean speedups ranging from 1.18× to 3.03× over FlashAttention-3, and from 1.39× to 2.28× over FlashInfer. Compared to POD-Attention, SiblingAttention achieves geometric mean speedups of 1.82–2.07× on H20 and 1.04–1.38× on H100, demonstrating its effectiveness in accelerating prefill-decode attention beyond existing parallel methods.

We make the following observations: (1) **Context length**. With fixed prefill chunk and decode batch sizes, the computational workload and memory traffic of both attention phases scale approximately linearly with context length. Thus, the speedups of SiblingAttention remain relatively stable across context lengths. (2) **Decode batch size and GPU**. As the decode batch size increases, hybrid batch attention becomes increasingly memory intensive. On the H20 GPU with abundant memory bandwidth, SiblingAttention maintains nearly constant execution latency across a wide range of decode batch sizes, demonstrating its ability to accommodate increasing decode workloads through effective prefill-decode parallelism. On the H100, however, the lower memory bandwidth increasingly limits this parallelism as the decode workload grows, leading to increased execution latency and diminishing speedups. (3) **Model attention settings**. As shown in Table 2, the attention settings of Llama-3-8B exhibit a smaller GQA ratio and a larger head dimension than those of GPT-OSS-20B, resulting in a more memory-intensive attention workload. Consequently, particularly on the more bandwidth-constrained H100 GPU, SiblingAttention achieves more pronounced speedups under the attention settings of GPT-OSS-20B.

**Figure 6.** Hybrid batch attention execution latency of SiblingAttention and the baselines on the H20 and H100 GPUs across model attention settings and hybrid batch configurations. Lower is better.

### 8.2 Prefill-Decode Parallel Speedup and Efficiency

Results in Fig. 7 demonstrate that SiblingAttention consistently achieves substantially higher parallel speedups than POD-Attention across all tested hybrid batch configurations. Under the attention settings of Llama-3-8B and GPT-OSS-20B, SiblingAttention achieves geometric mean parallel speedups of 1.69× and 1.49×, respectively, compared with 1.11× and 1.09× for POD-Attention. Furthermore, as shown in Fig. 8, SiblingAttention achieves mean parallel efficiencies of 95.3% and 96.3%, respectively, compared with 78.9% and 85.6% for POD-Attention. These results show that SiblingAttention achieves effective intra-SM prefill-decode attention parallelism, approaching ideal overlap in contrast to the near-serial execution of POD-Attention.

It’s worth noting that according to Eq. (1), the theoretical parallel speedup of 2× is attainable through perfect overlap only when the two phases have equal standalone execution times. With imbalanced phase execution times, even perfect overlap yields a lower parallel speedup. Parallel efficiency therefore provides a complementary metric for assessing how effectively each method exploits the available parallelism. For example, under the attention settings of GPT-OSS-20B at a 16K context length, the standalone execution times imply a maximum parallel speedup of 1.45×, while SiblingAttention achieves 1.44× with 99.5% parallel efficiency. This indicates that SiblingAttention captures nearly all the available prefill-decode overlap despite the imbalanced standalone execution times of the two phases.

**Figure 7.** Prefill-decode parallel speedup of SiblingAttention and POD-Attention on H20. The y-axis starts at the serial baseline of 1×.

**Figure 8.** Prefill-decode parallel efficiency of SiblingAttention and POD-Attention on H20. At 100%, joint execution takes as long as the slower standalone phase.

### 8.3 Compute Unit Utilization and Throughput

Results in Fig. 9 show that across the tested hybrid batch configurations, SiblingAttention achieves up to 97.7% tensor unit utilization and 44.6% vector unit utilization, compared with 89.6% and 8.4% for POD-Attention, respectively.

**Figure 9.** Compute unit utilization and effective attention throughput of SiblingAttention and POD-Attention on H20 across model attention settings and context lengths.

By maintaining high tensor unit utilization while substantially improving vector unit utilization, SiblingAttention achieves peak effective prefill and decode attention throughputs of 131.3 and 11.1 TFLOPS, respectively, compared with 67.2 and 5.6 TFLOPS for POD-Attention.

These results reveal the key source of SiblingAttention’s performance advantage. In POD-Attention, both attention phases compete for the tensor units while leaving the vector units underutilized. Moreover, the short decode query dimension leads to inefficient tensor computation despite relatively high tensor unit utilization. In contrast, SiblingAttention eliminates inter-phase tensor unit contention and enables effective utilization of both types of compute units through tensor-vector specialization. This specialized compute mapping improves the effective arithmetic throughput of both phases, translating intra-SM concurrency into effective prefill-decode attention parallelism.

### 8.4 Ablation Study

Results in Fig. 10 show that the complete SiblingAttention implementation outperforms TV across all hybrid batch configurations, achieving geometric performance gains of 5.9% and 7.6% under the attention settings of Llama-3-8B and GPT-OSS-20B, respectively.

We make the following observations: (1) **Decode softmax yielding**. TV+Yield achieves modest geometric mean performance gains of 1.5% and 2.8% over TV under the two model attention settings, respectively. The limited benefits are consistent with the relatively small prefill workload in these configurations. A supplementary experiment with a heavier prefill workload shows that, under the attention settings of Llama-3-8B with $C = 1024$, $N = 8$, and $L = 16384$, decode softmax yielding improves throughput by 7.7% and raises tensor unit activity from 20.5% to 22.0% of sustained peak, demonstrating its effectiveness in mitigating interference with the prefill attention computation. (2) **Adaptive work-tile scheduling**. TV+Yield+Sched consistently outperforms TV+Yield in the tested configurations, with additional geometric mean performance gains of 4.3% and 4.7%, respectively. Under the tested decode-heavy workloads, adaptive scheduling increases decode concurrency after prefill work is exhausted, improving memory bandwidth utilization and shortening the decode tail. At a 2K context length, fixed-layout profiling shows that adaptive scheduling increases DRAM throughput from 86.3% to 90.8% and from 66.8% to 72.7% of sustained peak under the two model attention settings, respectively, underscoring the effectiveness of the proposed adaptive scheduling mechanism.

**Figure 10.** Performance ablation of the proposed decode softmax yielding (TV+Yield) and adaptive work-tile scheduling (TV+Yield+Sched) techniques on H20 across model attention settings and context lengths. Speedups and percentage performance gains are relative to the TV baseline.

### 8.5 End-to-End LLM Serving Performance

Results in Table 3 show that SiblingAttention consistently achieves the highest output token throughput and lowest P95 serving latency across all four model-trace combinations. Compared to POD-Attention, SiblingAttention improves output token throughput by 7.2–15.4%, with a geometric mean improvement of 10.9%, while reducing P95 TTFT by 13.1–27.7% and P95 TPOT by 6.8–12.8%. SiblingAttention also outperforms both serial baselines, achieving geometric mean throughput improvements of 3.7% over FlashAttention-3 and 3.2% over FlashInfer, with consistently lower P95 TTFT and TPOT.

**Table 3.** End-to-end serving performance comparison

| Hybrid batch attention backend | TPS ↑ (tok/s) | Change | P95 TTFT ↓ (s) | Change | P95 TPOT ↓ (ms) | Change |
|---|---|---|---|---|---|---|
| **Llama-3-8B** / arXiv Summarization | | | | | | |
| FlashAttention-3 | 170.85 | 0.0% | 33.12 | 0.0% | 59.25 | 0.0% |
| FlashInfer | 173.72 | +1.7% | 31.32 | −5.4% | 56.86 | −4.0% |
| POD-Attention | 163.09 | −4.5% | 39.25 | +18.5% | 62.12 | +4.8% |
| SiblingAttention | **179.46** | **+5.0%** | **28.86** | **−12.9%** | **54.68** | **−7.7%** |
| **Llama-3-8B** / Mooncake Tool and Agent | | | | | | |
| FlashAttention-3 | 147.17 | 0.0% | 52.92 | 0.0% | 131.77 | 0.0% |
| FlashInfer | 150.64 | +2.4% | 51.42 | −2.8% | 118.87 | −9.8% |
| POD-Attention | 134.80 | −8.4% | 59.10 | +11.7% | 133.21 | +1.1% |
| SiblingAttention | **155.52** | **+5.7%** | **49.23** | **−7.0%** | **116.10** | **−11.9%** |
| **GPT-OSS-20B** / arXiv Summarization | | | | | | |
| FlashAttention-3 | 265.89 | 0.0% | 11.09 | 0.0% | 36.59 | 0.0% |
| FlashInfer | 261.75 | −1.6% | 11.20 | +1.0% | 36.48 | −0.3% |
| POD-Attention | 251.99 | −5.2% | 13.97 | +26.0% | 38.61 | +5.5% |
| SiblingAttention | **270.01** | **+1.5%** | **10.10** | **−9.0%** | **35.57** | **−2.8%** |
| **GPT-OSS-20B** / Mooncake Tool and Agent | | | | | | |
| FlashAttention-3 | 238.41 | 0.0% | 31.33 | 0.0% | 78.56 | 0.0% |
| FlashInfer | 237.14 | −0.5% | 31.44 | +0.4% | 76.92 | −2.1% |
| POD-Attention | 220.29 | −7.6% | 34.78 | +11.0% | 80.12 | +2.0% |
| SiblingAttention | **244.93** | **+2.7%** | **30.23** | **−3.5%** | **74.69** | **−4.9%** |

The end-to-end performance gains are smaller than the kernel-level gains, as SiblingAttention accelerates only hybrid batch attention, leaving other model computations and attention in non-hybrid batches unchanged. Notably, the improvements in P95 TTFT are more pronounced than those in TPS, as faster hybrid batch execution accelerates prefill processing and can further alleviate request queuing delays under heavy serving workloads. These results demonstrate that the effective prefill-decode attention parallelism achieved by SiblingAttention translates into practical serving performance improvements, simultaneously enhancing throughput and reducing service latency.

### 8.6 Numerical Accuracy

Results in Fig. 11 show that under all four model attention settings, the RMSE of both prefill and decode attention exhibits a gradual increase with context length, reflecting the accumulation of rounding errors in reduced-precision arithmetic as more KV tiles are processed. Nevertheless, all RMSE values remain on the order of $10^{-4}$ across the tested context lengths from 1K to 16K, with a maximum of $9.18 \times 10^{-4}$. These deviations are of the same order of magnitude as the numerical errors reported for existing FP16 attention implementations in FlashAttention-3 [29] under the same input distribution, though the reference implementations differ.

**Figure 11.** Prefill and decode output RMSE for SiblingAttention relative to FlashAttention-3 on H20 across model attention settings and context lengths.

The reduced-precision accumulation technique is crucial for reducing SiblingAttention’s register footprint and improving warpgroup residency under the limited register capacity of Hopper SMs. On newer architectures such as Blackwell, tensor memory (TMEM) allows prefill attention GEMM accumulators to reside outside the register file [39], potentially alleviating register pressure and making FP32 accumulation feasible without compromising warpgroup residency. We leave the exploration of this opportunity to future work.

## 9 Related Work

**_Prefill and decode scheduling._** Orca introduces iteration-level scheduling and selective batching [38], while Sarathi-Serve splits prefills into chunks that can be batched with ongoing decodes [1]. Splitwise and DistServe instead place the two phases on separate devices to manage their resources independently [24, 41]. NanoFlow overlaps operators from different nano-batches on the same GPU [42]. DuetServe dynamically partitions SMs within a GPU to isolate prefill and decode [10], while ConfluxServe uses separate SM partitions to overlap attention paths with different degrees of sequence parallelism [5]. Unlike these serving-level approaches, SiblingAttention targets intra-SM attention execution within a hybrid batch.

**_Attention kernels._** FlashAttention reduces off-chip memory traffic through tiling [7], and FlashAttention-2 improves GPU utilization by repartitioning work across thread blocks and warps [6]. Flash-Decoding and LeanAttention split the KV sequence to expose more parallelism during decode [8, 28]. FlashInfer adapts its compute mapping to the query tile size, using vector units for single-row query tiles and tensor units for larger ones [36]. It also supports FP16 accumulation for $QK^{\top}$ to improve GEMM throughput on certain GPUs [17, 37], whereas SiblingAttention employs FP16 GEMM accumulation to reduce register pressure and enable prefill-decode co-residency. POD-Attention co-locates specialized prefill and decode CTAs on the same SM, but both phases still use the tensor units for their GEMMs [13]. In contrast, SiblingAttention specializes warpgroups within a persistent CTA and executes decode attention on vector units, avoiding tensor unit contention.

**_GPU tensor-vector parallelism._** ISPA manages on-chip resources to co-locate kernels that use different compute units [40], while RT-GNN assigns sparse graph tiles to tensor or vector units based on tile sparsity [35]. Within an attention computation, FlashAttention-3 overlaps GEMMs with softmax [29], and FlashAttention-T distributes online softmax across tensor and vector units [34]. In contrast, SiblingAttention exploits tensor-vector parallelism across independent prefill and decode requests.

## 10 Conclusion and Future Work

This paper presents SiblingAttention, an attention kernel that enables intra-SM prefill-decode parallelism for hybrid batches. By specializing warpgroups within each persistent CTA, SiblingAttention maps prefill GEMMs to tensor units and decode attention to vector units, avoiding inter-phase tensor unit contention. Decode softmax yielding further reduces vector unit interference, while asymmetric on-chip storage optimizations enable prefill-decode co-residency and adaptive work-tile scheduling mitigates workload imbalance. Experimental results on Hopper GPUs show that SiblingAttention achieves up to 2.07× mean speedup in prefill-decode attention, and further improves end-to-end serving throughput by up to 15.4% and reduces P95 TTFT by up to 27.7% over POD-Attention.

Future work could explore alternative compute mappings of attention operations to further reduce vector unit contention. During parallel prefill-decode attention execution, offloading selected prefill softmax operations to tensor units as explored in FlashAttention-T [34], or conditionally skipping output rescaling as in FlashAttention-4 [39], may reduce prefill’s demand for vector units. During the decode tail, adaptive work-tile scheduling allows prefill warpgroups to process remaining decode tiles, but the computation still runs entirely on vector units. Exploiting otherwise idle tensor units for selected decode operations may further improve prefill-decode parallelism efficiency.

## References

- [1] Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, and Ramachandran Ramjee. 2024. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)_. USENIX Association, Berkeley, CA, USA, 117–134.
- [2] Amey Agrawal, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, and Ramachandran Ramjee. 2023. SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills. _CoRR_ abs/2308.16369 (2023). arXiv:2308.16369 doi:10.48550/arXiv.2308.16369
- [3] Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebron, and Sumit Sanghai. 2023. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. In _Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing_. Association for Computational Linguistics, Singapore, 4895–4901. doi:10.18653/v1/2023.emnlp-main.298
- [4] Michael Bauer, Henry Cook, and Brucek Khailany. 2011. CudaDMA: Optimizing GPU Memory Bandwidth via Warp Specialization. In _Proceedings of 2011 International Conference for High Performance Computing, Networking, Storage and Analysis_. Association for Computing Machinery, New York, NY, USA, Article 12, 11 pages. doi:10.1145/2063384.2063400
- [5] Wenhao Chen and Hong Zhang. 2026. ConfluxServe: Reconciling Resource Utilization and Parallelism Efficiency across Prefill and Decode in LLM Serving. _CoRR_ abs/2610.37810 (2026). arXiv:2610.37810 doi:10.48550/arXiv.2610.37810
- [6] Tri Dao. 2024. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. In _International Conference on Learning Representations_.
- [7] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. In _Advances in Neural Information Processing Systems_, Vol. 35. Curran Associates, Inc., Red Hook, NY, USA, 16344–16359. doi:10.52202/068431-1189
- [8] Tri Dao, Daniel Haziza, Francisco Massa, and Grigory Sizov. 2023. Flash-Decoding for Long-Context Inference. PyTorch Blog. https://pytorch.org/blog/flash-decoding/
- [9] Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. 2022. LLM.int8(): 8-Bit Matrix Multiplication for Transformers at Scale. In _Advances in Neural Information Processing Systems_, Vol. 35. Curran Associates, Inc., Red Hook, NY, USA, 30318–30332. doi:10.52202/068431-2198
- [10] Lei Gao, Chaoyi Jiang, Hossein Entezari Zarch, Daniel Wong, Mark D. Hill, and Murali Annavaram. 2026. DuetServe: Harmonizing Prefill and Decode for LLM Serving via Adaptive GPU Multiplexing. In _Proceedings of the 43rd International Conference on Machine Learning (Proceedings of Machine Learning Research, Vol. 306)_. PMLR, 33270–33284. https://proceedings.mlr.press/v306/gao26m.html
- [11] Kshitij Gupta, Jeff A. Stuart, and John D. Owens. 2012. A Study of Persistent Threads Style GPU Programming for GPGPU Workloads. In _2012 Innovative Parallel Computing (InPar)_. IEEE, 1–14. doi:10.1109/InPar.2012.6339596
- [12] Connor Holmes, Masahiro Tanaka, Michael Wyatt, Ammar Ahmad Awan, Jeff Rasley, Samyam Rajbhandari, Reza Yazdani Aminabadi, Heyang Qin, Arash Bakhtiari, Lev Kurilenko, and Yuxiong He. 2024. DeepSpeed-FastGen: High-throughput Text Generation for LLMs via MII and DeepSpeed-Inference. _CoRR_ abs/2401.08671 (2024). arXiv:2401.08671 doi:10.48550/arXiv.2401.08671
- [13] Aditya K. Kamath, Ramya Prabhu, Jayashree Mohan, Simon Peter, Ramachandran Ramjee, and Ashish Panwar. 2025. POD-Attention: Unlocking Full Prefill-Decode Overlap for Faster LLM Inference. In _Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2_ (Rotterdam, Netherlands) _(ASPLOS ’25)_. Association for Computing Machinery, New York, NY, USA, 897–912. doi:10.1145/3676641.3715996
- [14] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient Memory Management for Large Language Model Serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles_ (Koblenz, Germany) _(SOSP ’23)_. Association for Computing Machinery, New York, NY, USA, 611–626. doi:10.1145/3600006.3613165
- [15] Suyi Li, Lingyun Yang, Haoxuan Yu, Sheng Yao, Tianyuan Wu, Xiaoxiao Jiang, Hanfeng Lu, Kangjin Wang, Chenhao Wang, Shenglin Xu, Lun Wang, Qingyang Duan, Shenghao Liang, Xiu Lin, Meng Zhang, Wenchao Wu, Yinghao Yu, Guodong Yang, Liping Zhang, and Wei Wang. 2026. Heterogeneity at Hyperscale: Characterization and Scheduling of Large Production AI Clusters at Alibaba (Operational Systems). In _20th USENIX Symposium on Operating Systems Design and Implementation (OSDI 26)_. USENIX Association, Seattle, WA, 2187–2203. https://www.usenix.org/conference/osdi26/presentation/li-suyi
- [16] AI @ Meta Llama Team. 2024. The Llama 3 Herd of Models. _CoRR_ abs/2407.21783 (2024). arXiv:2407.21783 doi:10.48550/arXiv.2407.21783
- [17] NVIDIA. 2023. NVIDIA Ada GPU Architecture. White paper, version 2.02. https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf
- [18] NVIDIA. 2023. NVIDIA H100 Tensor Core GPU Architecture. White paper, version 1.04. https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c
- [19] NVIDIA. 2026. CuTe DSL. NVIDIA CUTLASS documentation, version 4.3.5. https://docs.nvidia.com/cutlass/4.3.5/media/docs/pythonDSL/cute_dsl.html
- [20] NVIDIA. 2026. Hopper H20 vGPU Types. NVIDIA AI Enterprise documentation, release 9. https://docs.nvidia.com/ai-enterprise/release-9/latest/infra-software/vgpu/reference/hopper-h20.html
- [21] NVIDIA. 2026. Nsight Compute Profiling Guide. NVIDIA Nsight Compute documentation, version 2025.4.1. https://docs.nvidia.com/nsight-compute/2025.4/ProfilingGuide/index.html
- [22] NVIDIA. 2026. Parallel Thread Execution ISA. CUDA Toolkit documentation, PTX ISA version 9.2. https://docs.nvidia.com/cuda/archive/13.2.2/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions
- [23] OpenAI. 2025. GPT-OSS-120B and GPT-OSS-20B Model Card. _CoRR_ abs/2508.10925 (2025). arXiv:2508.10925 doi:10.48550/arXiv.2508.10925
- [24] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini. 2024. Splitwise: Efficient Generative LLM Inference Using Phase Splitting. In _2024 ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA)_. IEEE, 118–132. doi:10.1109/ISCA59077.2024.00019
- [25] Ramya Prabhu, Ajay Nayak, Jayashree Mohan, Ramachandran Ramjee, and Ashish Panwar. 2025. vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention. In _Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1 (ASPLOS ’25)_. Association for Computing Machinery, 1133–1150. doi:10.1145/3669940.3707256
- [26] Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, and Xinran Xu. 2025. Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot. In _23rd USENIX Conference on File and Storage Technologies (FAST 25)_. USENIX Association, Santa Clara, CA, USA, 155–170. https://www.usenix.org/conference/fast25/presentation/qin
- [27] Qwen Team. 2025. Qwen3 Technical Report. _CoRR_ abs/2505.09388 (2025). arXiv:2505.09388 doi:10.48550/arXiv.2505.09388
- [28] Rya Sanovar, Srikant Bharadwaj, Renée St. Amant, Victor Rühle, and Saravan Rajmohan. 2025. LeanAttention: Hardware-Aware Scalable Attention Mechanism for the Decode-Phase of Transformers. In _Proceedings of Machine Learning and Systems_, Vol. 7. MLSys.
- [29] Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao. 2024. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision. In _Advances in Neural Information Processing Systems_, Vol. 37. Curran Associates, Inc., Red Hook, NY, USA, 68658–68685. doi:10.52202/079017-2193
- [30] Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, Dan Bikel, Lukas Blecher, Cristian Canton-Ferrer, Moya Chen, Guillem Cucurull, David Esiobu, Jude Fernandes, Jeremy Fu, Wenyin Fu, Brian Fuller, Cynthia Gao, Vedanuj Goswami, Naman Goyal, Anthony Hartshorn, Saghar Hosseini, Rui Hou, Hakan Inan, Marcin Kardas, Viktor Kerkez, Madian Khabsa, Isabel Kloumann, Artem Korenev, Punit Singh Koura, Marie-Anne Lachaux, Thibaut Lavril, Jenya Lee, Diana Liskovich, Yinghai Lu, Yuning Mao, Xavier Martinet, Todor Mihaylov, Pushkar Mishra, Igor Molybog, Yixin Nie, Andrew Poulton, Jeremy Reizenstein, Rashi Rungta, Kalyan Saladi, Alan Schelten, Ruan Silva, Eric Michael Smith, Ranjan Subramanian, Xiaoqing Ellen Tan, Binh Tang, Ross Taylor, Adina Williams, Jian Xiang Kuan, Puxin Xu, Zheng Yan, Iliyan Zarov, Yuchen Zhang, Angela Fan, Melanie Kambadur, Sharan Narang, Aurélien Rodriguez, Robert Stojnic, Sergey Edunov, and Thomas Scialom. 2023. Llama 2: Open Foundation and Fine-Tuned Chat Models. _CoRR_ abs/2307.09288 (2023). arXiv:2307.09288 doi:10.48550/arXiv.2307.09288
- [31] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention Is All You Need. In _Advances in Neural Information Processing Systems_, Vol. 30. Curran Associates, Inc., Red Hook, NY, USA, 5998–6008. https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html
- [32] Yuxin Wang, Yuhan Chen, Zeyu Li, Xueze Kang, Yuchu Fang, Yeju Zhou, Yang Zheng, Zhenheng Tang, Xin He, Rui Guo, Xin Wang, Qiang Wang, Amelie Chi Zhou, and Xiaowen Chu. 2025. BurstGPT: A Real-World Workload Dataset to Optimize LLM Serving Systems. In _Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2_. Association for Computing Machinery, New York, NY, USA, 5831–5841. doi:10.1145/3711896.3737413
- [33] Yuxing Xiang, Xue Li, Kun Qian, Yufan Yang, Diwen Zhu, Wenyuan Yu, Ennan Zhai, Xuanzhe Liu, Xin Jin, and Jingren Zhou. 2025. Aegaeon: Effective GPU Pooling for Concurrent LLM Serving on the Market. In _Proceedings of the ACM SIGOPS 31st Symposium on Operating Systems Principles_. ACM, 1030–1045. doi:10.1145/3731569.3764815
- [34] Jianxing Xu, Yuanbo Wen, Jun Bi, Ruibai Xu, Guanglin Xu, Rui Zhang, Wei Li, Ling Li, Tianshi Chen, Qi Guo, and Yunji Chen. 2026. FlashAttention-T: Towards Fully Tensorized Attention by Exploiting Tensor-Vector Parallelism. In _Proceedings of the 31st ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming_ (Sydney, NSW, Australia) _(PPoPP ’26)_. Association for Computing Machinery, New York, NY, USA, 605–619. doi:10.1145/3774934.3786425
- [35] Jianrong Yan, Wenbin Jiang, Dongao He, Suyang Wen, Yang Li, Hai Jin, and Zhiyuan Shao. 2025. RT-GNN: Accelerating Sparse Graph Neural Networks by Tensor-CUDA Kernel Fusion. _ACM Transactions on Architecture and Code Optimization_ 22, 1, Article 32 (2025), 27 pages. doi:10.1145/3702001
- [36] Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, and Luis Ceze. 2025. FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving. In _Proceedings of Machine Learning and Systems_, Vol. 7. MLSys.
- [37] Zihao Ye, Lequn Chen, Ruihang Lai, Yilong Zhao, Size Zheng, Junru Shao, Bohan Hou, Hongyi Jin, Yifei Zuo, Liangsheng Yin, Tianqi Chen, and Luis Ceze. 2024. Accelerating Self-Attentions for LLM Serving with FlashInfer. FlashInfer Blog. https://flashinfer.ai/2024/02/02/introduce-flashinfer.html
- [38] Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. 2022. Orca: A Distributed Serving System for Transformer-Based Generative Models. In _16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22)_. USENIX Association, Berkeley, CA, USA, 521–538.
- [39] Ted Zadouri, Markus Hoehnerbach, Jay Shah, Vijay Thakkar, and Tri Dao. 2026. FlashAttention-4: Algorithm and Kernel Pipelining Codesign for Asymmetric Hardware Scaling. In _Proceedings of Machine Learning and Systems_, Vol. 8. MLSys, 912–926.
- [40] Han Zhao, Weihao Cui, Quan Chen, and Minyi Guo. 2023. ISPA: Exploiting Intra-SM Parallelism in GPUs via Fine-Grained Resource Management. _IEEE Trans. Comput._ 72, 5 (2023), 1473–1487. doi:10.1109/TC.2022.3214088
- [41] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. 2024. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)_. USENIX Association, Santa Clara, CA, 193–210.
- [42] Kan Zhu, Yufei Gao, Yilong Zhao, Liangyu Zhao, Gefei Zuo, Yile Gu, Dedong Xie, Zihao Ye, Keisuke Kamahori, Chien-Yu Lin, Ziren Wang, Stephanie Wang, Arvind Krishnamurthy, and Baris Kasikci. 2025. NanoFlow: Towards Optimal Large Language Model Serving Throughput. In _19th USENIX Symposium on Operating Systems Design and Implementation (OSDI 25)_. USENIX Association, Boston, MA, 749–765. https://www.usenix.org/conference/osdi25/presentation/zhukan
