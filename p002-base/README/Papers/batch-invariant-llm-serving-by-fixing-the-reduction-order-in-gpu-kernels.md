# Batch-Invariant LLM Serving by Fixing the Reduction Order in GPU Kernels

> **Paper metadata**
>
> - **Authors:** Seongyeon Park, Sebastian Burckhardt, Tyler Sorensen, Jinho Lee, Abhinav Jangda
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-25
> - **Identifier:** arXiv:2612.41668v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.41668v1)
> - **Ingest source:** `README/Papers/pdfs/batch-invariant-llm-serving-by-fixing-the-reduction-order-in-gpu-kernels.pdf` ([PDF](https://arxiv.org/pdf/2612.41668))
> - **Source SHA-256:** `0722881bfdad73ad6ba8d523d9f15e18dd5e0bdd7f17c01ff9c338648b749de8`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2612.41668v1) — panel captions for Figures 1, 7, 10, 12; HTML SHA-256 `b65cdcd3343e9ff6af59adc3be340779a014e299825986f0aee68f85fe380b07`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [LLM-42: Enabling Determinism in LLM Inference with Verified Speculation](./llm-42-enabling-determinism-in-llm-inference-with-verified-speculation.md) — Identify reductions that change when a batch or parallel layout changes.
- [CoRun: Padding is Simple and Efficient for Deterministic LLM Inference](./corun-padding-is-simple-and-efficient-for-deterministic-llm-inference.md) — Identify reductions that change when a batch or parallel layout changes.

---

# Batch-Invariant LLM Serving by Fixing the Reduction Order in GPU Kernels

Seongyeon Park<sup>∗</sup>, Sebastian Burckhardt, Tyler Sorensen, Jinho Lee, Abhinav Jangda

_Seoul National University, Microsoft Research, Microsoft Research, Seoul National University, Microsoft Research_

_∗_ Work done during an internship at Microsoft Research.

## Abstract

Large language model (LLM) inference serving systems adapt GPU kernels to batch size for performance. These choices can change floating-point reduction orders, causing identical prompts to produce different outputs across batch sizes and positions. This batch variance undermines reproducibility and stability during both inference and training. In this paper, we present GOYO, a system that ensures _batch invariance_ when serving an LLM, i.e., the same outputs for the same input prompts irrespective of the batch size. While existing systems achieve batch invariance by sacrificing performance, GOYO ensures batch invariance with only small overheads over batch-variant state-of-the-art serving systems.

GOYO achieves batch invariance by fixing numerical reduction orders while retaining fast GPU kernel execution. It has an offline phase that selects the maximum number of reduction splits from small batch sizes and runtime kernels that use this maximum split count for higher batch sizes, thus ensuring the same reduction order for all batch sizes. It provides efficient batch-invariant kernels for three important operations: Generalized Matrix Multiplication, Attention, and AllReduce, which collectively account for most of the end-to-end execution time. In our evaluation on NVIDIA H200 GPUs and Qwen3 models, GOYO produced bitwise-identical token outputs across all evaluated batch sizes while retaining at least 89% of vLLM’s inference throughput. In an fp8 reinforcement-learning post-training scenario, GOYO ensures that there are no mismatches between training and rollout inference, achieving quality comparable to bf16 with 3% faster training.

## 1 Introduction

Advances in the capabilities of large language models (LLMs) have led to significant progress in several fields of science and technology. It has long been recognized that LLMs can generate different outputs for the same input prompt, but addressing this issue efficiently remains challenging [11, 12, 34]. Apart from inference, this inconsistency has been shown to be a problem for training scenarios [32]. Thus, an LLM engine that provides consistent outputs can improve both the user experience and LLM training. A major source of this inconsistency is the non-associativity of floating-point additions within an LLM layer, where a small error in each layer can be amplified, resulting in a different output token. Moreover, the lower precision of quantized floating-point formats, like fp8 and fp4, increases the error due to non-associativity compared with higher-precision floating-point formats. For example, each LLM layer multiplies the input matrix by its weights and executing it with different parallel algorithms can generate different results.

A Generalized Matrix Multiplication (GeMM) operation takes an input _X_ of shape [ _M, K_ ] and a weight matrix _W_ of shape [ _K, N_ ], with scalars α and β, to produce an output _Y_ of shape [ _M, N_ ], such that _Y_ = α _XW_ + β _Y_ . These GeMM operations are typically run on massively parallel processors, such as Graphics Processing Units (GPUs) that contain hundreds of Streaming Multiprocessors (SMs). Optimized GPU-based GeMM libraries [19, 20, 31] execute the _schoolbook algorithm_ that computes _M × N_ elements of _Y_ , where each _Y_ element is a serial summation over the _K_ -dimension. However, sometimes the parallelism provided by the outer _M_ and _N_ dimensions is not enough to fully utilize all SMs of the GPU. Thus, existing GPU libraries increase the parallelism by splitting the serial reduction over the _K_ -dimension. This scenario is prevalent during LLM serving, where the _M_ dimension refers to the batch size of requests being processed by the LLM. Hence, when the batch size is large, the GPU kernels perform serial reduction, but when the batch size is small, the reduction is split to improve parallelism. However, the outputs of serial and split reductions are different because floating-point additions are not associative, i.e., for three floating-point numbers _a_ , _b_ , and _c_ : _a_ + ( _b_ + _c_ ) ≠ ( _a_ + _b_ ) + _c_ . Therefore, the output for a prompt can change with the number of prompts it is batched with in an LLM inference engine. Hence, this problem, which we call _batch variance_ , is introduced by these parallel reduction optimizations.

Figure 1: Overview of batch variance and GOYO on Qwen3-32B (bf16, TP4 on NVIDIA H200 GPUs). (a) Replicating the same prompt across batch sizes (1 vs. 64) changes vLLM’s GeMM reduction order and alters the generated answer, whereas GOYO emulates the small-batch split reduction to produce identical outputs. (b) Unlike existing batch-invariant systems (LLM-42 and vLLM-BI), GOYO achieves batch invariance with negligible throughput overhead over vLLM.

(a) Outputs for the same prompt replicated in batches of size 1 or 64 for vLLM and Goyo.

(b) Normalized end-to-end throughput.

Figure 1a shows an example of batch variance in vLLM [17], which is a widely used open-source LLM inference serving system. Since a large batch size provides high parallelism, a no-split, i.e., serial, reduction GeMM kernel is run on all SMs. In contrast, the split reduction GeMM kernel, used for small batch sizes, divides the reduction across both SMs and then invokes another reduction kernel to combine these results. Therefore, the large- and small-batch scenarios produce different results. This inconsistency is not limited to GeMM but is also prevalent in Attention libraries [27], which split the reduction across SMs, and AllReduce libraries [14], which split the reduction across GPUs.

We use _batch invariance_ to refer to the property of an LLM serving engine that returns bitwise-identical floating-point outputs irrespective of the batch size for fixed LLM settings, like temperature and the distribution strategy across GPUs. State-of-the-art batch-invariant engines, such as vLLM’s batch-invariant mode (vLLM-BI [34]) and LLM-42 [11], ensure this batch invariance but at the cost of significant performance loss. Figure 1b shows that vLLM-BI and LLM-42 reduce throughput relative to the default batch-variant vLLM by up to 6×. This overhead relative to vLLM arises because (a) vLLM-BI fixes a single kernel for all cases, for example, a non-split reduction kernel for all batch sizes, thus giving subpar performance at small batch sizes, and (b) LLM-42 relies on system-level verification or correction for every generated token.

In this paper, we present GOYO<sup>1</sup>, Our key insight is that the reduction order of a smaller batch with a higher split count can be efficiently emulated by a kernel for a larger batch with a lower split count. For example, Figure 1a shows that GOYO’s large-batch non-split kernel emulates a split count of 2 to get the same result as the small-batch kernel with a split count of 2 while also utilizing the high parallelism. Similarly, for Attention and AllReduce, the higher reduction-split value of smaller batch sizes can be efficiently used by kernels for larger batch sizes. However, it is challenging to achieve this efficiency because (i) the split value varies widely across batch sizes, and (ii) using a split reduction for large batch sizes incurs significant overhead because it requires a separate reduction kernel to reduce the partial outputs. Therefore, GOYO runs in two phases: an offline reduction-split value profiling phase that finds the maximum reduction-split value and an online inference phase that runs efficient kernels using this maximum reduction-split value. Our GeMM and Attention kernels emulate the maximum reduction-split value by effectively using the GPU’s memory hierarchy, where reduced tiles can be distributed across global memory and fast memory, like shared memory and registers. Moreover, we describe a new AllReduce algorithm that performs reduction over columns of a 2-D input matrix instead of flattening the array, as flattening leads to different outputs within a batch.

1GOYO, written as in Korean, means calm and quiet. This is a reference to “calming” the small bitwise mismatches that can lead to large mismatches in the end.

GOYO extends vLLM [17] with batch-invariant kernels built atop CUTLASS [31], DeepGEMM [46], FlashAttention-3 [27], and MSCCL++ [14]. We evaluate GOYO on dense Qwen3-32B and MoE Qwen3-30B-A3B [39] in bf16 and fp8 on NVIDIA H200 GPUs. The maximum overhead of GOYO’s batch-invariant GeMM kernel is 1.12×, that of its Attention kernel is 1.26×, and that of its AllReduce kernel is 1.05×. Additionally, GOYO produces identical token sequences across batch sizes and positions while retaining at least 94% of vLLM’s prefill throughput and 89% of its decode throughput, substantially outperforming existing batch-invariant baselines and closely tracking vLLM’s online serving SLO attainment. Finally, GOYO benefits fp8 RL post-training by eliminating numerical mismatches between rollout and training, maintaining post-training quality similar to that of bf16 while training 3% faster.

## 2 Background

### 2.1 Large Language Models

A large language model (LLM) is made of many blocks [33], where each block is made of several linear layers, non-linear activations, attention, and normalization. The LLM defines a hidden dimension, which is the size of the token vector processed by the LLM. Each linear layer is a GeMM operation that multiplies the _input activation_ (X) by its _weights_ (W) to give the _output activation_ (Y). A _multi-layer perceptron_ (MLP) block contains two linear layers and a non-linearity between them. A _mixture-of-experts_ (MoE) block contains several smaller MLP experts that each process only some of the tokens and a linear-layer token router that distributes tokens to experts. The attention block has three layers: (i) a linear layer to project input activations to Queries (Q), Keys (K), and Values (V), (ii) the core self-attention mechanism, and (iii) a linear layer to project the output of self-attention to the output activation. The _self-attention_ mechanism computes softmax( _QK_<sup>_⊤_</sup> _/√d_ ) _V_ . Additionally, within a block, there is an RMSNorm [43] operation that normalizes activations along their hidden dimension. These operations are highly parallel and thus well suited to efficient execution on Graphics Processing Units (GPUs).

An LLM inference call processes _B × S_ tokens, where _B_ is the number of requests per batch and _S_ is the number of tokens per request. During inference, the _prefill_ phase processes all inputs, i.e., _S ≥_ 1, and the _decode_ phase generates tokens serially, i.e., _S_ = 1. Thus, for each layer, _X_ and _Y_ have _B × S_ rows, one per token. An LLM contains a KV cache per layer that stores keys and values for all previously processed and generated tokens. To fit model weights and KV caches in memory and reduce latency, LLMs can be divided across multiple GPUs using distribution strategies that invoke collective communication across GPUs. We focus on two strategies: _tensor parallelism_ (TP), which divides weights across GPUs and aggregates partial outputs by AllReduce, and _expert parallelism_ (EP), which distributes experts across GPUs and communicates tokens or partial expert outputs via AllToAll or AllReduce.

### 2.2 NVIDIA GPU Architecture

A CUDA kernel is a function executed by many threads under the Single Instruction Multiple Threads (SIMT) paradigm. These threads run on Streaming Multiprocessors (SMs) of an NVIDIA GPU and access high-bandwidth global memory. Threads are organized as a 3-dimensional grid of equal-sized thread-blocks, each assigned to an SM. An SM provides thread-blocks with CUDA cores, private low-latency shared memory, registers, and tensor cores for fp64, bf16, fp8, and other datatypes. Operations in an LLM are parallelized by dividing the computation into tiles, which are fixed-size blocks of data, and assigning one or more thread-blocks to compute each tile across SMs.

## 3 Sources of Batch Variance in LLMs

State-of-the-art GPU libraries provide multiple kernel implementations for the same operation and select among them dynamically based on the input problem size, which depends on the request batch size. Because these kernels parallelize reductions differently, they can follow different floating-point summation orders and produce different outputs due to the non-associativity of floating-point addition. This numerical discrepancy arises in standard serving formats such as bf16 and becomes even more pronounced in lower-precision quantized formats such as fp8 compared with fp32. Below, we examine the LLM operations whose outputs vary with batch size or a token’s position within a batch.

**Generalized Matrix Multiplication** A GeMM operation takes two input matrices _X_ of shape [ _B × S, K_ ] and _W_ of shape [ _K, N_ ], with scalars α and β, and produces an output _Y_ of shape [ _B × S, N_ ] such that _Y_ = α _XW_ + β _Y_ . Thus, the number of rows, i.e., _M_ , of _X_ and _Y_ is _B × S_ . Existing GeMM kernels [19, 31] partition the computation into tiles of fixed size _TM × TN_ and assign a thread-block to compute each tile. Thus, the outermost loops over the _M_ and _N_ dimensions are run in parallel, and there are $\frac{M}{T_M} \times \frac{N}{T_N}$ thread-blocks. A tile is computed by summing the products of X’s sub-matrix of size _TM × K_ and W’s sub-matrix of size _K × TN_ . Thus, the summation of products should be done serially over the _K_ -dimension.

Since the number of rows, i.e., _M_ = _B × S_ , varies during inference, the amount of parallelism depends on the batch size. Large batch sizes have enough parallelism to use all SMs of a GPU. Thus, GeMM kernels perform a serial reduction over the _K_ -dimension. But for smaller batch sizes, there is not enough parallelism. Thus, GeMM kernels split the reduction over _K_ across two or more thread-blocks. This approach is commonly known as _Split-K_ . We refer to the number of splits as the _reduction-split_ value, which varies during runtime, as shown in Table 1. Thus, setting a reduction-split changes the reduction order from serial to a tree order. Figure 1a shows the difference in reduction order for batch sizes of 1 and 64 for a GeMM. Moreover, Figure 1a shows that setting a reduction-split requires a separate reduction kernel that can have significant overhead for large batch sizes. Thus, the first reason for batch variance is the use of different reduction-splits for GeMM.

**Attention** An attention operation computes softmax( _QK_<sup>_⊤_</sup> _/√d_ ) _V_ , where _Q_ has shape [ _B × S, d_ ], _K_ and _V_ have shape [ _Lkv, d_ ] per request, _d_ is the head dimension, _S_ is the number of query tokens, and _Lkv_ is the number of KV tokens. Similar to GeMM kernels, efficient Attention kernels [27] also apply 2-D tiling over the batch and query length. Since the online-softmax [25] algorithm requires calculating the maximum of each row of _QK_<sup>_⊤_</sup> , attention kernels maintain the running maximum value and normalization factor for tiled computations. Computing _QK_<sup>_⊤_</sup> involves reducing over _d_ , and multiplying with _V_ involves reducing over the KV length. Since the KV length is greater than _d_ , the reduction-split is applied over the KV length to increase parallelism for small batch sizes. Thus, the reduction orders for small and large batch sizes are different. Figure 2 shows an example of different reduction outputs due to reduction-splits. Table 1 shows different reduction-splits for several KV cache lengths. Moreover, similar to GeMM, setting a reduction-split for a large batch size would lead to significant overhead because of the separate reduction kernel. Thus, the second reason for batch variance is the use of reduction splits in Attention kernels.

Table 1: Split value ranges for GeMM and Attention kernels for bf16 Qwen3-32B with TP4 on NVIDIA H200 GPUs.

| Kernel | Shape | Split Range |
| --- | --- | --- |
| **GeMM** | QKV-Proj.: _N_ = 2560, _K_ = 5120 | 1–3 |
| **Attention** (#(Q/KV Heads)=16/2, _d_ = 128) | KV Length 1024 | 1–7 |
| | KV Length 2048 | 1–14 |
| | KV Length 4096 | 1–28 |
| | KV Length 8192 | 1–32 |

Figure 2: Attention kernels apply reduction-splits for a small batch size (1) and no split for a large batch size (64), leading to different outputs _O_ 0 for the same inputs.

**AllReduce** In a distributed multi-GPU system, an AllReduce operation computes the element-wise reduction (e.g., sum) of input arrays across all GPUs so that every GPU receives the final reduced result. In tensor parallelism, the input is the activation _X_ of shape [ _B × S, H_ ]. State-of-the-art GPU communication libraries [14, 21] flatten the 2-D array of tokens into a 1-D array and perform element-wise summation. Unlike GeMM and Attention, efficient AllReduce libraries use 2-Phase AllReduce for large batch sizes, which splits the reduction across all GPUs, and 1-Phase AllReduce for small batch sizes, which does not split the reduction. Furthermore, the 2-Phase AllReduce algorithm divides the flattened array into equally sized chunks on all GPUs, such that each GPU handles the reduction of its chunk of the array. Thus, a token can have different reduction orders based on its position in the flattened array. Figure 3 shows the difference in reduction between the two algorithms and the different reduction orders for parts of a flattened array. Thus, the third reason for batch variance is the use of reduction-splits and different reduction orders within a batch in AllReduce.

Figure 3: AllReduce uses a 1-Phase algorithm with no reduction-split for small batch sizes and a 2-Phase algorithm that splits the reduction across GPUs for large batch sizes.

**Other Sources** There are other sources of batch variance: (i) normalization kernels like RMSNorm [43] that normalize each token of input _X_ of shape [ _B × S, H_ ] by summing all elements of a token vector, (ii) top-k/top-p kernels using different tie-breaking methods based on batch sizes, and (iii) shared random number streams across batched requests during sampling. Since these operations account for only a small fraction of end-to-end inference time compared to GeMM, Attention, and AllReduce, we focus our optimizations on computation and communication kernels while enforcing fixed, batch-independent configurations for these remaining operations (Section 4.4).

## 4 GOYO and its Kernels

We now define the batch invariance property and present GOYO with its efficient batch-invariant kernels.

We define _batch invariance_ as a property of an operation such that all kernels for this operation, irrespective of the batch dimension, always produce bitwise-identical outputs for the same inputs. Consequently, we can also define _batch invariance_ as a property of an LLM inference system where, for a given LLM and deployment configuration (e.g., GPU hardware, numerical precision, and distribution), the same input prompt always produces bitwise-identical outputs regardless of this input’s batch size. Moreover, we define _batch-invariant_ kernels as kernels that implement the same operation and return bitwise-identical outputs for the same inputs irrespective of the batch dimension. In this paper, we present GOYO, an LLM inference system that ensures batch invariance. Since LLM inference is a sequence of operations, GOYO ensures batch invariance by using its batch-invariant kernels that follow the same reduction-split for all batch sizes.

Since batch sizes can vary significantly during inference, kernels for an operation are invoked with various reduction-split values. Thus, ensuring low-overhead batch invariance requires choosing a reduction-split that provides minimum overhead across all kernels. GOYO’s key insight is that a kernel with a lower reduction-split value can efficiently emulate a higher reduction-split value. For example, the QKV GeMM in Qwen3-32B can have reduction-split values ranging from 1 for large batch sizes to 3 for small batch sizes. Since a small-batch kernel does not have high parallelism, it needs a split value of 3 to obtain maximum performance. Fortunately, since the large-batch kernel runs with no split, its large _K_ -summation dimension allows our kernels to emulate a split value of 3 by overlapping the summation of partially reduced tiles with the computation of the next partially reduced tile. Therefore, GOYO has an offline phase that finds the maximum reduction-split from small batch sizes that can arise during inference, which depends on the sizes of workload requests but is never less than 1. Then, GOYO’s kernels efficiently emulate this reduction-split for all batch sizes. However, designing kernels to efficiently emulate a reduction-split is challenging for three reasons. First, the number of thread-blocks for parallel reduction varies with batch size. Thus, an incompatibility arises when the maximum reduction-split has to be emulated on fewer thread-blocks. Second, existing libraries like cuBLASLt [19] allow a reduction-split value to be specified for large batch sizes, but they incur high overhead due to the separate reduction kernel. Third, the 2-Phase AllReduce algorithm for large batch sizes does not ensure the same reduction order for all tokens in a batch.

The following sections describe our batch-invariant GeMM, Attention, AllReduce, and other reduction kernels that solve these challenges. We use the following notation in the rest of the paper:

- _K_ represents the reduction dimension for all operations.
- _SK_ is the maximum number of reduction-splits used by small batch sizes. In other words, this is the maximum split-K value for all batch sizes.
- _TK_ is the number of parallel thread-blocks or GPUs used to parallelize the reduction. In other words, this is the split-K value for the current batch size. Thus, _TK ≤ SK_ .

### 4.1 Batch-Invariant GeMM

Existing libraries [20, 31] store each of the partially reduced tiles in global memory and then have a separate reduction kernel to do the final reduction across partial tiles. Our GeMM kernels follow the same methodology but also apply several optimizations to reduce the overhead of global memory accesses. While _SK_ is the maximum reduction-split value and is fixed across all kernels, _TK_ depends on the batch size and can range from 1 to _SK_ . Therefore, the GeMM kernel needs to distribute the split reductions across all _TK_ thread-blocks and also reduce the global memory accesses for the separate reduction kernel. The GeMM kernel reduces the number of these global memory reads and writes from _SK_ per tile to _TK_ per tile by assigning the first thread-block to reduce _SK − TK_ + 1 splits while the other thread-blocks write _TK −_ 1 partially reduced tiles.

**Algorithm 1** Emulate _SK_ splits on _TK_ thread-blocks in GeMM

_P_ : _TK_ global-memory tile buffers for each _t_ .

| Line | Statement |
| --- | --- |
| 1 | **for par** _b_ = 0, ..., _TK_ − 1 **do** ▷ GeMM Kernel for tile |
| 2 | _S_ 0 ← _SK_ − _TK_ + 1 |
| 3 | ( _ℓ, u_ ) ← ( _S_ 0 + _b_ − 1, _S_ 0 + _b_ ) |
| 4 | **if** _b_ = 0 **then** _ℓ_ ← 0 |
| 5 | **for split** _s_ = _ℓ_ , ..., _u_ − 1 **do** |
| 6 | _acc_ ← 0 ▷ Reset accumulator for partial tile |
| 7 | **for** _k_ = _s_ $\frac{K}{S_K}$ , ..., ( _s_ + 1) $\frac{K}{S_K}$ − 1 **do** |
| 8 | _acc_ ← _acc_ + TENSORCORE-MMA( _Xt,k, Wk,t_ ) |
| 9 | **if** _s_ = 0 **or** _b >_ 0 **then** |
| 10 | _Pb_ ← _acc_ |
| 11 | **else if** _b_ = 0 **then** |
| 12 | _P_ 0 ← _P_ 0 + _acc_ |
| 13 | **if** _TK_ = 1 **then** |
| 14 | _Yt_ ← _P_ 0 |
| 15 | **if** _TK >_ 1 **then** ▷ Subsequent reduction kernel |
| 16 | _sum_ ← _P_ 0 |
| 17 | **for** _b_ = 1, ..., _TK_ − 1 **do** |
| 18 | _sum_ ← _sum_ + _Pb_ |
| 19 | _Yt_ ← _sum_ |

**_SK_ and _TK_ Selection** Our GeMM kernels select _SK_ for each GeMM operation in an offline phase using NVIDIA cuBLAS [19], which automatically selects a split count for a given GeMM shape. This phase calls cuBLAS kernels across row counts _M_ in increments of 1 until its selected split count reaches 1 (at most _M_ = 2048 in our experience), and sets _SK_ to the maximum split count observed. For each _M_ , we set _TK_ to 1 when cuBLAS does not use splits. For row counts where cuBLAS selects splits ( _>_ 1), we profile candidate 1 _< TK ≤ SK_ values on our GeMM kernel and record the fastest _TK_ for each row count to use during inference. Since _SK ≤_ 5 across our evaluated models, the candidate search space and offline profiling overhead remain small. Note that this small _SK_ bound also keeps load imbalance between the first thread-block ( _SK − TK_ + 1 splits) and the remaining thread-blocks (one split each) minimal when _TK >_ 1.

**Reduction-Split Emulation Algorithm** Algorithm 1 is the GeMM kernel that emulates the maximum reduction split _SK_ on _TK_ thread-blocks for a GeMM tile. The algorithm contains two phases: first, it computes partially reduced tiles for _TK_ thread-blocks, and then it reduces these _TK_ partial tiles in a separate kernel. The first phase works as follows and uses an intermediate tile buffer in global memory to store _TK_ partially reduced tiles. This buffer is allocated once by the CPU and is then reused across different GeMM invocations. First, line 1 launches all _TK_ parallel thread-blocks, assigning _SK − TK_ + 1 splits to the first thread-block and determining the range of splits for each thread-block. For each thread-block, lines 5–12 compute partially reduced tiles and reduce all partial tiles of the first thread-block. To compute a partial tile, lines 6–8 initialize the accumulator to zero, loop over the _K_ -dimension, multiply the input matrix tiles, and add the products to the accumulator. When the accumulator, i.e., the partial tile, is computed, lines 9–12 either store it in the tile buffer or reduce it with the first thread-block’s partial tile. If there is only one thread-block, then the first thread-block has computed the full tile and line 14 writes this tile to the output. Otherwise, line 15 invokes the subsequent reduction kernel that reduces all partial tiles to compute the final tile.

**Optimized Emulation** Our batch-invariant GeMM kernels based on NVIDIA CUTLASS [31] and DeepGEMM [46] implement this algorithm efficiently by optimizing the reductions of the first thread-block. The key idea of this optimization is that a partially reduced tile can be distributed across shared memory, registers, and global memory, and the reduction of a tile in global memory can be accelerated using the in-memory addition support of NVIDIA’s Hopper and later GPU architectures. Figure 4 shows the workflow of our kernels. As in existing GeMM kernels, steps _⃝_ 1 – _⃝_ 3 load tiles of inputs _X_ and _W_ into shared memory asynchronously, perform matrix multiply-accumulate operations using Tensor Cores, and accumulate the output tile in registers. A partially reduced tile can be stored in registers and shared memory, or also spilled to global memory as highlighted with blue boxes and arrows. Step _⃝_ 4 directly reduces the register-resident portion of the partial tile. For the portion spilled to global memory, we use Tensor Memory Accelerator (TMA) instructions to perform in-memory additions, thereby avoiding the pipeline of global memory loads, adds, and stores. Since TMA instructions need a shared-memory staging buffer, we reuse the shared-memory partial tile buffer for staging rather than disturbing the asynchronous input tile loads for the next split ( _⃝_ 1 ). Specifically, we reduce the shared-memory partial tile with its corresponding accumulator registers and swap it into those accumulators ( 5 _⃝_ ), freeing the shared-memory buffer to stage the global-spilled accumulator values for the TMA operation ( 6 _⃝_ – 7 _⃝_ ). Finally, step _⃝_ 8 restores the shared-memory partial tile from the accumulators before zeroing out the accumulator registers to resume MMA execution for the next reduction split. Hence, GOYO’s GeMM kernel enables low-overhead batch invariance.

Figure 4: Batch-invariant GeMM pipeline for each tile.

### 4.2 Batch-Invariant Attention

Attention is more complex than GeMM because of the softmax of _QK_<sup>_⊤_</sup> and its multiplication with _V_ . For each query’s score row _x_ of length _Lkv_ in _QK_<sup>_⊤_</sup> _/√d_ , softmax computes:

$$\mathrm{softmax}(x)_j = \frac{e^{x_j - m}}{\sum_{k=1}^{L_{kv}} e^{x_k - m}}, \quad m = \max_{1 \le k \le L_{kv}} x_k.$$

Current attention libraries, like FlashAttention [27], fuse the whole computation and use an online-softmax [10, 25] algorithm that requires tracking the maximum and the normalization denominator. As in GeMM, when _TK >_ 1, FlashAttention kernels write all partial results to global memory, and a separate reduction kernel reduces these partial results to give the final output. A partial tile includes partial output tile of _V_ ( _U_ ), row maximum ( _m_ ), and normalization factor ( _ℓ_ ). Moreover, during inference, FlashAttention selects various values of _TK_ to provide high parallelism while reducing the cost of the separate reduction kernel. However, Table 1 shows that, unlike in GeMM, _SK_ can be very high, leading to a short length for each KV reduction split. Thus, our Attention kernel assigns _SK_ smaller reductions equally across all _TK_ thread-blocks and optimizes reductions of the first thread-block. We now present our reduction-split emulation algorithm that emulates _SK_ splits over _TK_ parallel Attention thread-blocks.

**_SK_ and _TK_ Selection** During the offline phase, _SK_ is determined for various KV lengths (1 to 16384 in multiples of 8) and batch sizes in increments of 1. This phase uses FlashAttention to select _TK_ for each KV length and all batch sizes, until _TK_ reaches 1. Thus, _SK_ is the maximum value of _TK_ for a KV length. For unseen KV lengths, we use FlashAttention’s _TK_ selector function to set _SK_ to the maximum _TK_ (i.e., at batch size 1). Then, we use the same selector to obtain _TK_ for the current batch size.

**Reduction-Split Emulation Algorithm** Algorithm 2 emulates _SK_ splits on _TK_ thread-blocks for each query head’s multiplication with keys and values. The algorithm needs a global memory buffer that stores the partial tiles for _SK − ⌈SK/TK⌉_ + 1 splits. This buffer is allocated once and reused across all batch sizes. The algorithm also defines two helper functions for merging two partial tiles and normalizing a tile. Line 11 starts the emulation kernel for multiplication of _Q_ , _K_ , and _V_ across all _TK_ thread-blocks. Lines 12–13 assign split ranges to all thread-blocks. Each block in lines 14–23 goes through all its splits and computes its partial tiles. For each split, lines 15–17 initialize the partial tile accumulator to zero, the maximum to negative infinity, and the normalization factor to zero, then update these accumulators for all _KV_ -blocks in that split range. After computing a partial tile, lines 18–23 either store this partial tile or merge it with an existing partial tile for the first thread-block. Finally, either the final tile is written to memory at line 25 if _TK_ = 1, or a subsequent reduction kernel reduces all computed tiles at line 26.

**Algorithm 2** Emulate _SK_ splits on _TK_ thread-blocks in Attention

_P_ : _SK − ⌈SK/TK⌉_ + 1 partial-tile states ( _m, ℓ, U_ )
_Li_ : number of KV-blocks for _Qi_ .

| Line | Statement |
| --- | --- |
| 1 | **function** NORMALIZE( _P_ ) ▷ Normalize a partial tile |
| 2 | ( _m, ℓ, U_ ) ← _P_ |
| 3 | **return** _U/ℓ_ |
| 4 | **function** MERGE( _A, B_ ) ▷ Merge two partial tiles |
| 5 | ( _ma, ℓa, Ua_ ) ← _A_ ; ( _mb, ℓb, Ub_ ) ← _B_ |
| 6 | _m_ ← max( _ma, mb_ ) |
| 7 | ( _α, β_ ) ← ( _e_ <sup>_ma−m_</sup> , _e_ <sup>_mb−m_</sup> ) |
| 8 | _ℓ_ ← _αℓa_ + _βℓb_ |
| 9 | _U_ ← _αUa_ + _βUb_ |
| 10 | **return** ( _m, ℓ, U_ ) |
| 11 | **for par** _b_ = 0, ..., _TK_ − 1 **do** ▷ Attention kernel for _Qi_ |
| 12 | _S_ 0 ← ⌈ _SK/TK_ ⌉ |
| 13 | ( _sℓ, su_ ) ← ( ⌈ _bSK/TK_ ⌉ , ⌈ ( _b_ + 1) _SK/TK_ ⌉ ) |
| 14 | **for split** _s_ = _sℓ_ , ..., _su_ − 1 **do** |
| 15 | _acc_ ← ( −∞, 0, **0** ) ▷ Maximum, normalizer, partial tile |
| 16 | **for** _k_ = ⌊ _s_ $\frac{L_i}{S_K}$ ⌋ , ..., ⌊ ( _s_ + 1) $\frac{L_i}{S_K}$ ⌋ − 1 **do** |
| 17 | _acc_ ← FLASHATTENTION( _acc, Qi, Kk, Vk_ ) |
| 18 | **if** _s_ = 0 **then** |
| 19 | _P_ 0 ← _acc_ |
| 20 | **else if** _b_ = 0 **then** |
| 21 | _P_ 0 ← MERGE( _P_ 0 , _acc_ ) |
| 22 | **else** |
| 23 | _Ps−S_ 0 +1 ← _acc_ |
| 24 | **if** _TK_ = 1 **then** |
| 25 | _Oi_ ← NORMALIZE( _P_ 0 ) |
| 26 | **if** _TK >_ 1 **then** ▷ Subsequent reduction kernel |
| 27 | _P_ ← _P_ 0 |
| 28 | **for** _s_ = 1, ..., _SK − S_ 0 **do** |
| 29 | _P_ ← MERGE( _P, Ps_ ) |
| 30 | _Oi_ ← NORMALIZE( _P_ ) |

**Optimized Emulation** Our batch-invariant Attention kernels are based on FlashAttention-3 [27] and implement this algorithm efficiently by optimizing reductions on the first thread-block. We found that FlashAttention-3 kernels have a 128×128 tile size with fp32 accumulators in our setup (Section 6.1), which requires 64KB per tile. As these kernels have extra shared memory to fit the full partial tile, our kernels store it entirely in shared memory. However, we store the maximum and normalization in thread-local registers because each thread holds fragments of two rows, so storing these values needs only two registers per thread. Thus, our kernels avoid global memory access for the first thread-block’s reduction by updating the partial tile in shared memory and registers. Furthermore, for small decode batches where even assigning one thread-block per split ( _TK_ = _SK_ ) leaves SMs underutilized, we use the on-chip distributed shared memory (DSM) [6] feature of modern NVIDIA GPUs to parallelize the reduction of partial tiles. Our kernels group multiple thread-blocks into a cluster to compute attention scores and local statistics across the reduction dimension in parallel. These thread-blocks then pass the running online-softmax state sequentially through DSM, preserving the exact intra-split reduction order without extra global-memory traffic.

### 4.3 Batch-Invariant Communication

GOYO provides efficient batch-invariant AllReduce kernels for two widely used algorithms in vLLM [17]: 2-Phase AllReduce for larger batch sizes and 1-Phase AllReduce for smaller batch sizes. While 2-Phase AllReduce sets _SK_ to the number of GPUs, 1-Phase AllReduce uses _SK_ = 1. Moreover, as Figure 3 shows, the reduction order differs across tokens in a batch. Therefore, our AllReduce kernels fix the reduction split and the reduction order across all algorithms. Below, we describe the batch-invariant AllReduce algorithms and efficient kernels.

**_SK_ and _TK_ Selection** We always set both _SK_ and _TK_ to the number of GPUs used for tensor parallelism.

**Reduction-Split Emulation Algorithms** The batch-variant 2-Phase algorithm flattens a 2-D input into a 1-D array and splits the reduction among all _G_ GPUs by dividing the 1-D array into _G_ equally sized chunks, each with a different reduction order. Figure 5 shows that our batch-invariant 2-Phase algorithm takes the 2-D input and splits the reduction among GPUs along the column dimension so that the same column split has the same reduction order across all tokens. Therefore, with our batch-invariant 2-Phase algorithm, a token will always have the same reduction order irrespective of its position in the batch.

Figure 5: Batch-Variant vs. Batch-Invariant 2-Phase AllReduce on 4 GPUs. Data with the same color is reduced on the same GPU. While the former divides the 1-D flattened input, the latter divides the 2-D input across columns to ensure the same reduction order for each token.

In the 1-Phase algorithm, all GPUs send their inputs to each other and then reduce them individually. Thus, in this algorithm, the reduction is not split. We extend the workflow of 2-Phase AllReduce to 1-Phase AllReduce, i.e., 1-Phase AllReduce also divides each 2-D input into _G_ equally sized chunks across the column dimension and follows the same reduction-split of _G_ as 2-Phase AllReduce.

**Efficient Execution** State-of-the-art AllReduce kernels [14, 21] flatten a 2-D input array into a 1-D array to ensure coalesced memory accesses across threads. However, we found that the hidden dimension ( _H_ ) for LLMs is large enough during inference that even after splitting it across _G_ GPUs, kernels should be able to ensure coalesced memory accesses. Therefore, our 2-Phase and 1-Phase kernels based on MSCCL++ [14] divide a 2-D input array into 2-D chunks of shape $\left[\frac{T_M}{H \div G}, \frac{H}{G}\right]$ , where _TM_ is the chunk size, and communicate these chunks across GPUs. Moreover, our 1-Phase kernels emulate the reduction split _G_ by reordering the registers to follow the column-wise reduction order before performing the accumulation. Thus, GOYO’s AllReduce kernels ensure batch invariance efficiently.

### 4.4 Other Batch-Invariant Kernels

**Normalization** Normalization operations like RMSNorm [43], BatchNorm [15], and LayerNorm [3] normalize a 2-D input by summing up all values across a dimension and then dividing each element by this sum along the other dimensions. Similar to other operations, an efficient normalization kernel changes the reduction order based on the batch size. Fortunately, these normalization operations account for a very small portion of the overall runtime. Thus, we fix the thread-block and reduction split configuration of normalization kernels across batch sizes.

**Top-K/Top-P Filtering and Sampling** For non-greedy decoding, token sampling can introduce two sources of batch variance even when input logits are bitwise identical. First, vLLM dispatches different top-k/top-p sampler kernels for small and large batches, and these kernels differ in their top-k tie-breaking and top-p cutoff calculation. Second, batched sampling can draw random numbers from a shared stream, coupling outputs to batch position and co-scheduled requests. GOYO eliminates both issues by using the large-batch sampler kernel across all batch sizes and using a stateless batched RNG keyed solely on each request’s seed and token position.

**Mixture-of-Experts (MoE)** On each GPU, GOYO uses a separate reduction kernel that sums a token’s local expert outputs in top-k order, avoiding unordered atomic additions in vLLM. Moreover, cross-GPU expert reductions use our batch-invariant AllReduce kernels (Section 4.3), preserving bitwise-identical MoE outputs under a fixed expert placement.

## 5 Implementation

We implement GOYO in Python, C++, and CUDA on vLLM v0.24 [17] (PyTorch 2.11, CUDA 13.0), selectively replacing operations with batch-variant operations while leaving batch-invariant operations unchanged. For bf16 GeMM, we profile cuBLAS kernel selections via Nsight Systems and extend CUTLASS v4.5.2 [31] with matching tile and pipeline configurations. For block-scaled fp8 GeMM, since DeepGEMM v2.8.2 [46] lacks reduction split support by default, we add multi-block Split-K execution and apply our Split-K emulation to layers where small-batch splitting improves latency. We extend FlashAttention-3 v3.0.1 [27] while supporting attention runtime configurations such as prefill, decode, and mixed batches. Additionally, we implement our column-split collectives based on MSCCL++ v0.10 [14]. We used AI coding agents to assist with C++/PyTorch operator bindings, vLLM integration, and benchmarking scripts, with all kernel implementations and results verified by the authors.

## 6 Evaluation

### 6.1 Experimental Setup

We run all our experiments on NVIDIA DGX with 8 NVIDIA H200 GPUs connected through NVSwitch, using vLLM v0.24, PyTorch 2.11 with CUDA 13.0 on Ubuntu 24.04. Since a GPU can throttle to a lower frequency, for kernel evaluation, we fix GPUs to a steady-state frequency of 1605 MHz and report mean of 1000 runs after 100 warmups. For end-to-end runs, we reset the frequency to default. We evaluate bf16/fp8 Qwen3-32B (dense) with TP4 and a Qwen3-30B-A3B (MoE) with TP4/EP4 [39]. We use greedy decoding, i.e., temperature set to zero, for all experiments other than in Section 6.5.

**Baselines** We compare GOYO against batch-variant _vLLM_ [17] and vLLM with FlashInfer ( _vLLM+FI_ ), and batch-invariant _vLLM-BI_ [34] and _LLM-42_ [11]. vLLM-BI is vLLM’s built-in batch-invariant mode, which enforces fixed reductions by restricting dynamic kernel configurations. LLM-42 adds batch invariance to SGLang [48] via a decode–verify–rollback protocol. We set LLM-42 to guarantee all input prompts are batch-invariant.

**Workloads and Metrics** We measure per-GPU prefill and decode throughput on fixed batches of 8 or 64 prompts with 1K or 8K inputs (1 output token for prefill; 64 or 128 for decode, respectively). We also evaluate end-to-end serving performance on the ShareGPT [29] (mean 220 input and 204 output tokens) and arXiv [8] (mean 8,405 input and 206 output tokens) datasets. For different request rates, we perform a single 90 s replay of Poisson arrivals with trace-specified output lengths. We set service-level objectives (SLOs) on time to first token (TTFT _≤_ 1 s) and per-request mean time between tokens (TBT _≤_ 50 ms). We report SLO attainment across request rates and scaled SLO thresholds under light (lowest tested rate) and heavy load (the lowest tested rate at or above half of vLLM’s goodput, the maximum rate meeting both SLOs for 90% of requests, or half of the highest tested rate where vLLM meets both SLOs at every tested rate) [49].

### 6.2 Kernel Performance

**GeMM** Figure 6 evaluates GOYO’s GeMM performance over CUTLASS for bf16 and DeepGEMM for fp8 on GeMM sizes in Qwen3-32B TP4 that have _SK >_ 1. GOYO’s GeMM normalized time over baselines ranges from 0.93–1.12× for bf16 and 0.94–1.07× for fp8 and tends to increase with batch size. To show the effectiveness of our kernels, we have two more configurations: _No Split-K_ where all kernels have _TK_ = _SK_ = 1 and _Split-K=SK_ where all kernels split the reduction on _SK_ thread-blocks. Both configurations have significantly higher normalized runtime of up to 1.70× for bf16 and 2.88× for fp8 over baselines. This is because GOYO retains the best _TK_ for a batch size and efficiently emulates _SK_ on these _TK_ thread-blocks, thereby avoiding the partial tile storage and a separate reduction kernel when _TK_ = 1. Moreover, GOYO outperforms CUTLASS by up to 7% on the QKV projection for _M ≤_ 16 because the default heuristic selects _TK_ = 2 for _M ≤_ 16 and _TK_ = 3 for _M_ = 32–64 but GOYO’s offline tuning found that _TK_ = _SK_ = 3 performs best for _M ≤_ 16.

Figure 6: GeMM kernel time normalized to the baseline CUTLASS (bf16) and DeepGEMM (fp8) kernels for operations in Qwen3-32B TP4.

**Attention** Figure 7 shows results for evaluating GOYO’s Attention kernels against the default FlashAttention-3 for both prefill and decode. We also compare against two configurations of FlashAttention-3: _No Split-KV_ , i.e., _SK_ = 1, where no reduction is split, and _Split-KV=SK_ where kernels split the reduction on _SK_ thread-blocks. Figure 7a shows prefill results where we vary either a single prompt’s length or hold total tokens at 8192 while varying the batch size. GOYO’s Attention kernel has normalized runtime of up to 1.26× over FlashAttention-3 while the Split-KV version has overhead of up to 4.61×. Thus, GOYO’s reduction using shared memory and registers provides significant improvement. However, since prefill cases provide enough parallelism, the No Split-KV version matches the baseline with no overhead.

Figure 7: Runtime of Attention kernels normalized to FlashAttention-3 for prefill and decode with several batch sizes and KV lengths. _K_ denotes product with 1024.

(a) Prefill

(b) Decode

Figure 7b shows decode results for different batch sizes and KV lengths. GOYO’s Attention kernel has 0.70–1.22× normalized time on both LLMs. For batches up to four, GOYO is up to 30% faster by using distributed shared memory to allow multiple thread-blocks to compute a single split. However, No Split-KV leaves GPU resources underutilized, increasing latency by up to 7.96×, while Split-KV = _SK_ is up to 1.61× slower than the baseline due to unnecessary splitting.

**AllReduce** Figure 8 shows results for evaluation of AllReduce for hidden sizes of Qwen3-30B-A3B and Qwen3-32B. We compare against batch-variant vLLM and MSCCL++, both of which implement 1-Phase and 2-Phase AllReduce for different batch sizes. We also include _vLLM-BI-multi_ , which uses NVIDIA NCCL’s [21] batch-invariant protocols to fix tree-reduction order. GOYO’s AllReduce closely matches MSCCL++ on various batch sizes within 5.5% overhead and is faster than vLLM on most of the measured input sizes, while vLLM-BI-multi has an overhead of 1.77–11.7× over MSCCL++. Thus, GOYO’s AllReduce achieves batch invariance with minimal slowdown through both its columnwise-split for 2-Phase algorithm and reduction-split emulation in 1-Phase algorithm.

Figure 8: AllReduce kernel time normalized to MSCCL++ for Qwen3-30B-A3B and -32B’s hidden sizes ( _H_ ).

### 6.3 End-to-End Performance

**Fixed-Size Throughput** Figure 9 shows end-to-end throughput for both prefill and decode across fixed-shape batches on random token prompts. GOYO retains 94–100% of vLLM’s prefill throughput and 89–98% of vLLM’s decode throughput. Even relative to _vLLM+FI_ , which achieves 0.98–1.14× vLLM’s throughput, GOYO retains 83–98% throughput. However, both current batch-invariant systems are significantly slower than vLLM. _vLLM-BI_ reaches only 23–50% of vLLM in prefill and decode due to restricted kernel and collective configurations. _LLM-42_ achieves 80–101% on 8K prefills but drops to 17–62% on 1K prefills and 12–42% in decode, due to its unbatched prefill execution and periodic grouped-verification passes across all requests [11].

Figure 9: Per-GPU prefill and decode throughput for batch sizes (8,64) and input lengths (1K,8K), normalized to vLLM.

**Online Serving** Figure 10a shows TTFT and TBT SLO attainment across various request rates. Up to the 90% SLO threshold, GOYO closely tracks vLLM across most configurations: across the tested rates, it sustains 90% TBT attainment over 95–100% of vLLM’s passing range on ShareGPT, and stays within 3% of vLLM across all arXiv TBT configurations and Qwen3-30B-A3B arXiv TTFT. Gaps appear mainly on Qwen3-32B with arXiv, where TTFT trails vLLM by up to 2.2 percentage points before vLLM drops below 90%, and TBT falls faster past saturation (e.g., 55% vs. 73% at 3.0 req/s in fp8). However, both batch-invariant baselines degrade sharply even at low load. On ShareGPT, vLLM-BI sustains up to 44% of vLLM’s 90%-attainment TBT rate, while LLM-42 meets the TBT SLO for up to 11% of requests.

Figure 10b evaluates latency sensitivity by scaling both TTFT and TBT thresholds by a common factor ( _SLO scale_ ). To reach 90% joint attainment, GOYO requires SLO scales of only 1.02–1.13× (bf16) and 1.04–1.39× (fp8) those of vLLM across all panels, remaining close to vLLM even under substantially tighter latency budgets. In contrast, existing batch-invariant baselines mostly require much looser thresholds. For example, at 5 req/s on ShareGPT, vLLM-BI requires 2.5–6.1× and LLM-42 requires 16–35× vLLM’s 90%-attainment scale. Additionally, at 40 req/s on ShareGPT, LLM-42 never reaches 90% attainment even at 10× the unscaled SLOs, nor does vLLM-BI on Qwen3-32B.

Figure 10: Online serving SLO attainment on ShareGPT and arXiv in bf16 and fp8: (a) across request rates for TTFT ( _≤_ 1 s) and TBT ( _≤_ 50 ms), and (b) joint attainment under scaled SLO thresholds.

(a) TTFT and TBT SLO attainment across request rates

(b) Joint SLO attainment under scaled SLO thresholds

### 6.4 Batch Invariance Case Study

We evaluate how batch variance affects greedy decoding on MATH-500 ( _MATH_ ) [13, 18], MMLU-Pro ( _MMLU_ ) [35] (512 sampled questions), and GPQA-Diamond ( _GPQA_ ) [26], where each prompt generates intermediate reasoning tokens before a concrete final answer. We run two experiments for each prompt: (i) replicate the prompt into a batch size of {1, 4, 16, 64} and check if all runs produce the same final answer across batch sizes, and (ii) replicate the prompt in a batch size of 64 and check if all prompts within the batch produce the same final answer. We report the percentage of prompts producing different final answers in Figure 11.

GOYO produces identical token sequences, and thus 0% final-answer disagreement, for all prompts across all batch sizes and batch positions. In contrast, across batch sizes (Figure 11a), vLLM produces different final answers for 14–53% of prompts (14–24% on MATH and MMLU, and 48–53% on GPQA). Even within a single batch of 64 identical prompts (Figure 11b), position-dependent reductions of 2-Phase AllReduce cause 10–73% of prompts to yield different final answers across batch positions, reaching 65–73% on GPQA.

Figure 11: Percentage of prompts producing different final answers (a) across batch sizes and (b) across positions within a batch of 64 (0% indicates consistent final answers).

### 6.5 Reinforcement Learning Case Study

RL post-training refines a pretrained LLM using task rewards by alternating between trajectory generation ( _rollouts_ ) in an inference engine and weight updates in a trainer. Because the two engines batch tokens differently, batch-variant kernels introduce log-probability mismatches between rollout and training forwards that can destabilize on-policy updates.

To evaluate this effect, we post-train Qwen3-Coder-30B-A3B-Instruct [39] with TP4 and EP4 for 100 GRPO [28] steps on SWE-smith [40], using a multi-turn coding agent by sampling 16 rollouts for each of 16 tasks per training step at temperature 1.0. We verify with SWE-bench Verified [7] tasks every 10 steps. Using Verl [30] as the base, all configurations train bf16 parameters with a bf16 backward pass. BV fp8 and BV bf16 use vLLM fp8/bf16 rollouts and Transformer Engine [22] fp8/bf16 trainer forwards. GOYO (fp8) uses GOYO’s batch-invariant fp8 kernels in both, with sequence parallelism disabled to match vLLM’s TP layout.

Figure 12 shows that GOYO fp8 eliminates the measured train-inference mismatch and maintains training quality comparable to BV bf16 with minimal overhead, whereas BV fp8 degrades late in training. GOYO fp8 maintains zero Kullback–Leibler (KL) divergence [16] between the rollout and trainer policies, with bitwise-identical token log-probabilities across all 100 steps (Figure 12a). In contrast, BV fp8’s mismatch KL increases to $28.4 \times 10^{-3}$ in the last 10 steps, while BV bf16’s stays consistent. This increasing mismatch is followed by a decline in the verification accuracy. On SWE-bench Verified, GOYO fp8 improves from 34.3% to 38.7%, approaching BV bf16’s final 39.5% (Figure 12b), while BV fp8 falls from 34.3% to 8.9% pass@1. The training reward (Figure 12c) also follows a similar trend. Moreover, GOYO fp8 runs 100 steps 4.1% longer than BV fp8 and 3.1% faster than BV bf16. These single-run results suggest that batch-invariant execution can help maintain post-training quality by eliminating numerical mismatch between rollout and training with modest training time overhead.

Figure 12: RL post-training results from one run per configuration. _BV_ refers to batch-variant post-training. (a) rollout-training mismatch KL, shown as 10-step trailing means, (b) SWE-bench Verified pass@1, evaluated every 10 steps, and (c) training reward.

(a) Mismatch KL

## 7 Related Work

**Kernel-Level Numerical Consistency** Prior work achieves numerical reproducibility by controlling floating-point computations within individual operators. He et al. [12] design batch-invariant kernels, including GeMM that avoids Split-K. DeepSeek-V4 [38] similarly avoids Split-K/-KV in general, introducing additional optimizations to recover performance. Bai and Shen [5] develop an agent-guided workflow for modifying high-performance inference kernels, but partially fix batch-dependent kernel selections to ensure consistency. Google’s Zero-TIM [44] uses fixed-order reductions on TPUs, while RepDL [36] implements fully connected and convolution operators with fixed summation orders without targeting low-precision and Split-K optimizations. In contrast, GOYO preserves workload-adaptive GPU kernel configurations, including Split-K/-KV parallelism and communication algorithms, while reproducing the target reduction order.

**System-Level Batch Invariance** System-level approaches enforce reproducibility by controlling request execution or verifying generated outputs. vLLM [17] and SGLang [48] provide batch-invariant execution modes that restrict certain workload-dependent kernel configurations. CoRun [47] isolates prefill requests and pads decode batches to a fixed shape, while BlockLock [23] preserves batched prefill but fixes the execution geometry of protected requests. Vosti [24] formally verifies deterministic LLM serving while constraining kernel configurations to remain independent of runtime batch state. Detent [37] analyzes kernel-selection logic to identify the minimum set of batch-dependent values to fix, then tunes these values for a target workload before deployment. LLM-42 [11] instead verifies fast-path decoding through grouped fixed-shape verification, rolling back and recomputing mismatched tokens. GOYO’s kernel-level approach avoids fixed request geometry and separate verification passes while allowing workload-dependent execution configurations.

**Numerical Reproducibility and Verification** Another line of work addresses reproducibility for verifying computations and ensuring consistency across execution environments. Yang et al. [41] reconstruct closed-source GPU arithmetic, enforce reduction orders through compiler transformations, and check bitwise equivalence during autotuning. Hawkeye [4] reproduces Tensor Core arithmetic on CPUs, while Verde [2] develops reproducible operators to verify ML computations delegated to untrusted providers. Other work achieves order-independent floating-point summation using specialized accumulators [1], or targets bitwise consistency across tensor-parallel configurations [45] and GPU architectures [9]. Studies of numerical nondeterminism in LLM inference [42] further characterize its impact on evaluation and mitigate numerical variation through higher-precision computation.

## 8 Conclusion and Future Work

We presented GOYO, a batch-invariant LLM serving system that fixes floating-point reduction orders while preserving workload-adaptive GPU execution by emulating small-batch reduction-split counts within large-batch kernels. Evaluated on dense and MoE models in bf16 and fp8, GOYO produces identical token sequences across batch sizes and positions while retaining at least 89% of vLLM’s inference throughput, closely tracking online serving SLOs and eliminating rollout-trainer numerical mismatch in RL post-training. Future work includes extending batch-invariant reduction orders across varying tensor- and expert-parallelism degrees, as well as co-designing reduction orders with native kernel pipelines to further reduce intermediate buffering overhead.

## References

- [1] Willow Ahrens, James Demmel, and Hong Diep Nguyen. Algorithms for efficient reproducible floating point summation. _TOMS ’20_ , 46(3):1–49, 2020.

- [2] Arasu Arun, Adam St Arnaud, Alexey Titov, Brian Wilcox, Viktor Kolobaric, Marc Brinkmann, Oguzhan Ersoy, Ben Fielding, and Joseph Bonneau. Verde: Verification via refereed delegation for machine learning programs. _arXiv preprint arXiv:2502.19405_ , 2025.

- [3] Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E Hinton. Layer normalization. _arXiv preprint arXiv:1607.06450_ , 2016.

- [4] Erez Badash, Dan Boneh, Ilan Komargodski, and Megha Srivastava. Hawkeye: Reproducing GPU-level nondeterminism. _MLSys ’26_ , 8:1830–1842, 2026.

- [5] Yan Bai and Ao Shen. Finish RL training faster: Bitwise-consistent, high-performance, agent-driven. https://vllm-project.github.io/2026/10/14/train-inference-consistency.html, 2026.

- [6] Jack Choquette. NVIDIA Hopper H100 GPU: Scaling performance. _IEEE Micro_ , 43(3):9–17, 2023.

- [7] Neil Chowdhury, James Aung, Chan Jun Shern, Oliver Jaffe, Dane Sherburn, Giulio Starace, Evan Mays, Rachel Dias, Marwan Aljubeh, Mia Glaese, Carlos E. Jimenez, John Yang, Leyton Ho, Tejal Patwardhan, Kevin Liu, and Aleksander Madry. Introducing SWE-bench verified. https://openai.com/index/introducing-swe-bench-verified/, 2024.

- [8] Arman Cohan, Franck Dernoncourt, Doo Soon Kim, Trung Bui, Seokhwan Kim, Walter Chang, and Nazli Goharian. A discourse-aware attention model for abstractive summarization of long documents. In _NAACL ’18_ , pages 615–621, 2018.

- [9] Liam Cooper, Shinnung Jeong, Hyeran Jeon, Jeffrey Young, and Hyesoon Kim. Accelerating the mitigation of llm inference nondeterminism across gpu architectures. _arXiv preprint arXiv:2609.25624_ , 2026.

- [10] Tri Dao, Dan Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. Flashattention: Fast and memory-efficient exact attention with IO-awareness. _Advances in neural information processing systems_ , 35:16344–16359, 2022.

- [11] Raja Gond, Aditya K Kamath, Ramachandran Ramjee, and Ashish Panwar. LLM-42: Enabling determinism in LLM inference with verified speculation. In _OSDI ’26_ , pages 916–931, 2026.

- [12] Horace He and Thinking Machines Lab. Defeating nondeterminism in LLM inference. https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/, 2025.

- [13] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the math dataset. _NeurIPS ’21_ , 2021.

- [14] Changho Hwang, Peng Cheng, Roshan Dathathri, Abhinav Jangda, Saeed Maleki, Madan Musuvathi, Olli Saarikivi, Aashaka Shah, Ziyue Yang, Binyang Li, et al. MSCCL++: Rethinking GPU communication abstractions for AI inference. In _ASPLOS ’26_ , pages 1201–1215, 2026.

- [15] Sergey Ioffe and Christian Szegedy. Batch normalization: Accelerating deep network training by reducing internal covariate shift. _ICML ’15_ , pages 448–456, 2015.

- [16] Solomon Kullback and Richard A Leibler. On information and sufficiency. _The annals of mathematical statistics_ , 22(1):79–86, 1951.

- [17] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention. In _OSDI ’23_ , pages 611–626, 2023.

- [18] Hunter Lightman, Vineet Kosaraju, Yuri Burda, Harrison Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. Let’s verify step by step. In _ICLR ’24_ , pages 39578–39601, 2024.

- [19] NVIDIA Corporation. cuBLAS. https://docs.nvidia.com/cuda/cublas/, 2026.

- [20] NVIDIA Corporation. cuBLASLt. https://docs.nvidia.com/cuda/cublas/index.html#using-the-cublaslt-api, 2026.

- [21] NVIDIA Corporation. NCCL. https://developer.nvidia.com/nccl, 2026.

- [22] NVIDIA Corporation. Transformer Engine. https://docs.nvidia.com/deeplearning/transformer-engine/index.html, 2026.

- [23] Xiuyuan Qi, Pedro Reviriego, Javier Conde, and Shanshan Liu. Blocklock: Reproducible llm inference with fixed batch geometry. _arXiv preprint arXiv:2611.06977_ , 2026.

- [24] Jianxing Qin, Alexander Du, Danfeng Zhang, Matthew Lentz, and Danyang Zhuo. Vosti: Specifying, implementing, and verifying deterministic llm inference. _arXiv preprint arXiv:2609.38981_ , 2026.

- [25] Markus N Rabe and Charles Staats. Self-attention does not need $o(n^2)$ memory. _arXiv preprint arXiv:2112.05682_ , 2021.

- [26] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. GPQA: A graduate-level google-proof q&a benchmark. _COLM ’24_ , 2024.

- [27] Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao. Flashattention-3: Fast and accurate attention with asynchrony and low-precision. _NeurIPS ’24_ , 37:68658–68685, 2024.

- [28] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Yang Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. _arXiv preprint arXiv:2402.03300_ , 2024.

- [29] ShareGPT Team. ShareGPT_Vicuna_unfiltered dataset. https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered, 2023.

- [30] Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, and Chuan Wu. Hybridflow: A flexible and efficient rlhf framework. _arXiv preprint arXiv:2409.19256_ , 2024.

- [31] Vijay Thakkar, Pradeep Ramani, Cris Cecka, Aniket Shivam, Honghao Lu, Ethan Yan, Jack Kosaian, Mark Hoemmen, Haicheng Wu, Andrew Kerr, Matt Nicely, Duane Merrill, Dustyn Blasig, Aditya Atluri, Fengqi Qiao, Piotr Majcher, Paul Springer, Markus Hohnerbach, Jin Wang, and Manish Gupta. CUTLASS, 2023.

- [32] The Microsoft AI Team. RL infrastructure at Microsoft AI. https://microsoft.ai/news/rl-infrastructure-at-microsoft-ai/, November 2026.

- [33] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Ł ukasz Kaiser, and Illia Polosukhin. Attention is all you need. _NeurIPS ’17_ , pages 6000–6010, 2017.

- [34] vLLM. vLLM: Batch invariance. https://docs.vllm.ai/en/latest/features/batch_invariance/, 2026.

- [35] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, et al. MMLU-PRO: A more robust and challenging multi-task language understanding benchmark. _NeurIPS ’24_ , 37:95266–95290, 2024.

- [36] Peichen Xie, Xian Zhang, and Shuo Chen. Repdl: Bit-level reproducible deep learning training and inference. _arXiv preprint arXiv:2510.09180_ , 2025.

- [37] Peixu Xin, Runchuan Feng, Jiazhen Guo, Kan Wu, and Ming Yin. Detent: Batch-invariant llm serving and rl rollouts at near-stock speed. _arXiv preprint arXiv:2611.10611_ , 2026.

- [38] Anyi Xu, Bangcai Lin, Bing Xue, Bingxuan Wang, Bingzheng Xu, Bochao Wu, Bowei Zhang, Chaofan Lin, Chen Dong, Chenchen Ling, et al. Deepseek-v4: Towards highly efficient million-token context intelligence. _arXiv preprint arXiv:2606.19348_ , 2026.

- [39] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_ , 2025.

- [40] John Yang, Kilian Lieret, Carlos Jimenez, Alexander Wettig, Kabir Khandpur, Yanzhe Zhang, Binyuan Hui, Ofir Press, Ludwig Schmidt, and Diyi Yang. SWE-smith: Scaling data for software engineering agents. _NeurIPS ’25_ , 38:107402–107452, 2025.

- [41] Ziteng Yang, Nicholas J Riasanovsky, Warren Deng, and Vivek Sarkar. Taming bitwise behavior in GPU kernels with Tensor Core: Black-box reconstruction, compiler enforcement, and static verification. _arXiv preprint arXiv:2609.11356_ , 2026.

- [42] Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. Understanding and mitigating numerical sources of nondeterminism in LLM inference. _NeurIPS ’26_ , 38:169819–169851, 2026.

- [43] Biao Zhang and Rico Sennrich. Root mean square layer normalization. _NeurIPS ’19_ , 32:12381–12392, 2019.

- [44] Yuxuan Zhang, Lin Chai, Lance Wang, Tianshu Bao, and Weiren Yu. Unlocking stable on-policy RL on TPU with bitwise-zero train–inference mismatch. https://developers.googleblog.com/unlocking-stable-on-policy-rl-on-tpu-with-bitwise-zero-traininference-mismatch/, 2026.

- [45] Ziyang Zhang, Xinheng Ding, Jiayi Yuan, Rixin Liu, Huizi Mao, Jiarong Xing, and Zirui Liu. Deterministic inference across tensor parallel sizes that eliminates training-inference mismatch. _arXiv preprint arXiv:2511.17826_ , 2025.

- [46] Chenggang Zhao, Zhean Xu, Liang Zhao, Jiashi Li, Chenhao Xu, Anyi Xu, Shengyu Liu, Kexing Zhou, and Kuai Yu. DeepGEMM: clean and efficient BLAS kernel library on GPU. https://github.com/deepseek-ai/DeepGEMM, 2025.

- [47] Shiju Zhao, Jiacheng Yang, Qihang Chen, Junhao Hu, Jiaqi Zheng, Guihai Chen, and Xusheng Chen. Corun: Padding is simple and efficient for deterministic LLM inference. _arXiv preprint arXiv:2608.14376_ , 2026.

- [48] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody H Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E Gonzalez, et al. SGLang: Efficient execution of structured language model programs. _NeurIPS ’24_ , 37:62557–62583, 2024.

- [49] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving. In _OSDI ’24_ , pages 193–210, 2024.
