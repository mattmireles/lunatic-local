# MemServe: Flexible Mem Pool for Building Disaggregated LLM Serving with Caching

> **Paper metadata**
>
> - **Authors:** Cunchen Hu, Heyang Huang, Junhao Hu, Jiang Xu, Xusheng Chen, Tao Xie, Chenxi Wang, Sa Wang, Yungang Bao, Ninghui Sun, Yizhou Shan
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2024-06-25; revision 2024-12-21
> - **Identifier:** arXiv:2406.17565v3
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2406.17565v3)
> - **Ingest source:** `README/Papers/pdfs/memserve-flexible-mem-pool-for-building-disaggregated-llm-serving-with-caching.pdf` ([PDF](https://arxiv.org/pdf/2406.17565v3))
> - **Source SHA-256:** `a3023cef82e7ba13bdf389a9c8c25a74cfb8c985f35a22321821f9f64a1d8cc3`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

The arXiv record says “MemServe: Context Caching for Disaggregated LLM Serving with Elastic Memory Pool.” The manuscript title above follows the v3 title page, not the v1 PDF offered in discovery. Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — B · What can concurrent requests share without delaying active streams?
- [PackInfer: Compute- and I/O-Efficient Attention for Batched LLM Inference](./packinfer-compute-and-i-o-efficient-attention-for-batched-llm-inference.md) — Compare prefix locality with readiness, load balance and latency constraints.
- [BatchLLM: Optimizing Large Batched LLM Inference with Global Prefix Sharing and Throughput-oriented Token Batching](./batchllm-optimizing-large-batched-llm-inference-with-global-prefix-sharing.md) — Compare prefix locality with readiness, load balance and latency constraints.
- **Papers:** [Rethinking AI Cloud Infrastructure for Agentic Serving Systems with the Aries Experimentation Framework](./2026-park-rethinking-ai-cloud-infrastructure-agentic-serving.md) — cites this paper (arXiv:2406.17565)
- **Papers:** [Preserving Provenance in Shared KV Caches for LLM Serving](./2026-song-preserving-provenance-shared-kv-caches-llm.md) — cites this paper (arXiv:2406.17565)
- **Papers:** [CoDec: Prefix-Shared Decoding Kernel for LLMs](./codec-prefix-shared-decoding-kernel-for-llms.md) — cites this paper (arXiv:2406.17565)
- **Papers:** [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](./taming-throughput-latency-tradeoff-in-llm-inference-with-sarathi-serve.md) — cited in references (arXiv:2403.02310)
- **Papers:** [SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills](./sarathi-efficient-llm-inference-by-piggybacking-decodes-with-chunked-prefills.md) — cited in references (arXiv:2308.16369)
- **Papers:** [Inference without Interference: Disaggregate LLM Inference for Mixed Downstream Workloads](./inference-without-interference-disaggregate-llm-inference-for-mixed-downstream.md) — cited in references (arXiv:2401.11181)
- **Papers:** [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](./splitwise-efficient-generative-llm-inference-using-phase-splitting.md) — cited in references (arXiv:2311.18677)
- **Papers:** [SGLang: Efficient Execution of Structured Language Model Programs](./sglang-efficient-execution-of-structured-language-model-programs.md) — cited in references (arXiv:2312.07104)
- **Papers:** [Preble: Efficient Distributed Prompt Scheduling for LLM Serving](./preble-efficient-distributed-prompt-scheduling-for-llm-serving.md) — cites this paper (arXiv:2406.17565)

---

# MemServe: Flexible Mem Pool for Building Disaggregated LLM Serving with Caching

Cunchen Hu<sup>2,3</sup>, Heyang Huang<sup>2,3</sup>, Junhao Hu<sup>4</sup>, Jiang Xu<sup>1</sup>, Xusheng Chen<sup>1</sup>, Tao Xie<sup>4</sup>, Chenxi Wang<sup>2,3</sup>, Sa Wang<sup>2,3</sup>, Yungang Bao<sup>2,3</sup>, Ninghui Sun<sup>2,3</sup>, Yizhou Shan<sup>1</sup>

1 *Huawei Cloud*, 2 *UCAS*, 3 *ICT, CAS*, 4 *Peking University*

## Abstract

Large language model (LLM) serving has transformed from stateless to stateful systems, utilizing techniques like context caching and disaggregated inference. These optimizations extend the lifespan and domain of the KV cache, necessitating a new architectural approach. We present MemServe, a unified system that integrates both inter-request and intra-request optimizations. MemServe introduces MemPool, an elastic memory pool managing distributed memory and KV caches across serving instances. Using MemPool APIs, MemServe combines context caching with disaggregated inference for the first time, supported by a global scheduler that enhances cache reuse through a global prompt tree-based locality-aware policy. Tests show that MemServe significantly improves job completion time and time-to-first-token.

## 1 Introduction

Large language models (LLMs) and their underlying transformer architecture have revolutionized AI, becoming foundational to many emerging applications and a crucial workload in data centers. While high-quality models are essential, it is equally important to serve these models on a massive scale at a reasonably low cost. As a result, numerous approaches have been proposed to enhance the cost-efficiency of LLM serving, such as context caching [37, 40], disaggregated inference [23, 41], and sequence parallelism [17].

As a result, LLM serving has evolved from a stateless to a stateful system, leveraging dependencies inherent in inference requests. These dependency-exploiting techniques can be classified into two types: inter-request and intra-request. Inter-request techniques exploit dependencies across requests. The notable one is context caching [40], which reuses the KV cache for requests that share the same prompt prefix, thereby speeding up the prefill phase. Intra-request techniques, on the other hand, exploit dependencies within a single request. Two prominent examples are disaggregated inference, which splits a request into two sub-requests for better scheduling [23], and sequence parallelism, which divides a request into multiple sub-requests to distribute load [17].

A common theme in these dependency-exploiting techniques is that they require novel logic to manage and transfer the KV cache, which is the intermediate data produced during LLM inference. Inter-request methods preserve the KV cache across requests, extending its lifetime from a single request to potentially infinite. Intra-request methods transfer the KV cache across multiple inference instances, extending its domain from a single instance to distributed instances. However, deploying a stateful LLM serving system with these optimizations is challenging due to conflicting or missing mechanisms for managing the LLM’s intermediate KV cache data. We have identified two key problems.

The first problem is that LLM serving systems cannot simultaneously apply any existing inter-request and intra-request dependency-exploiting optimizations. Current context caching (inter-request) methods are designed without considering intra-request scenarios. As a result, disaggregated inference (intra-request) cannot benefit from context caching because it lacks the mechanisms to utilize the KV cache from decode back to prefill instances for future reuse. Similarly, sequence parallelism distributes the KV cache across multiple instances and lacks the mechanisms and algorithms needed to preserve and reuse it. This issue arises because intra-request techniques break a tightly coupled request into multiple loosely coupled sub-requests, complicating KV cache management in a distributed setting.

The second problem is that LLM serving systems lack a holistic, top-down design to effectively utilize existing inter-request techniques. Context caching benefits from reusing historical KV cache by running requests that share a common prefix in the same serving instance. However, current LLM serving systems schedule requests across multiple serving instances based on load or session IDs, which fails to maximize KV cache reuse across sessions.

These issues arise because existing LLM serving systems are built on the assumption that the KV cache is merely intermediate data scoped to a single request on a single instance. With emerging dependency-exploiting techniques, the lifespan of the KV cache has been extended, and its management has expanded to a distributed setup. This paradigm shift calls for a fundamental rethinking of LLM serving architectures.

In this work, we propose Memory-enhanced model Serving, or MemServe, to handle inter-request and intra-request optimizations within a unified system. To tackle the challenges of managing the KV cache across distributed instances, MemServe introduces an elastic memory pool, or MemPool, which is a substrate for managing all cluster memory, including CPU DRAM and GPU HBM. MemPool offers a rich set of APIs for managing distributed memory and KV cache. Utilizing these APIs, MemServe implements context caching over standard prefill-decode-colocated (PD-colocated) instances [40] and disaggregated inference [12, 41]. Moreover, MemServe enhances disaggregated inference with context caching, reaping both benefits. Finally, to maximize KV cache reuse, MemServe employs a global scheduler that incorporates a locality-aware policy using novel global prompt trees for best-effort routing.

The MemPool is a core component of MemServe, providing three types of APIs: memory, indexing, and distributed data transfer. It runs within each inference instance, managing all local memory with a fixed-size memory allocator. The indexing APIs are crucial for building context caching. MemPool uses an internal index to map prompt tokens to the KV cache, managing both the active KV cache for ongoing requests and the historical KV cache retained after requests are completed. The MemPool offers a simple data transfer API that abstracts three heterogeneities: parallelism, network, and memory medium. As a unified platform, MemPool supports all known inter-request and intra-request optimizations as well as any combinations (see Figure 3).

MemServe bridges the gap between context caching (inter-request) and disaggregated inference (intra-request) in four steps using MemPool APIs: (a) we first use a distributed API to reproduce disaggregated inference, (b) we then add caching to prefill-only instances using index APIs, (c) we apply the same caching to decode-only instances, (d) finally we enable decode-to-prefill data transfer, as illustrated in Figure 4. However, it is challenging to hit two birds with one stone. We observed increasing overheads due to naive discrete memory layouts and point-to-point network primitives from existing AI network stacks. To address this, MemServe proposes co-optimizing memory layout and network transfer using huge pages.

We implement MemPool and global scheduler from scratch, 5.6K SLOC in Python and 1.6K SLOC in C++ We modify vLLM [14] to build context caching with disaggregated inference, 200 SLOC in Python and 400 SLOC in CUDA C++ We use NCCL send and recv pairs for data transmission between GPUs and socket if any side is DRAM.

We run all tests atop a single server with eight H800-80G GPUs. We evaluate MemServe across four settings: (1) PD-colocated, (2) PD-colocated with caching, (3) PD-disaggregated, and (4) PD-disaggregated with caching. The first setting runs a vanilla vLLM. The last three settings are MemServe running adapted vLLM using MemPool APIs. While running ShareGPT workload [25], the PD-disaggregated with caching setting outperforms others. Specifically, MemPool-based disaggregated inference improves JCT by up to 42% compared to PD-colocated. Enhancing disaggregated inference with context caching can further improve JCT by 29%! When executing the LooGLE dataset, which features extended prompts and relatively short generation lengths, disaggregated inference boosts JCT by up to 10.8% compared to PD-colocated setups. Additionally, context caching offers further enhancements, potentially improving JCT by 26.9%.

In summary, we make the following contributions:

- We propose MemPool, a memory pool designed for LLM serving with a rich set of APIs.
- We build the first disaggregated inference with context caching in MemServe based on MemPool APIs.
- We propose a novel prompt trees-based locality-aware policy for scheduling LLM requests.

## 2 Background

**Generative LLM Inference** LLM inference involves generating a sequence of output tokens in response to an input prompt. This process consists of two distinct phases: prefill and decode. During the prefill phase, the model processes the prompt to generate the key-value (KV) cache. The KV cache comprises key-value pairs generated in the self-attention mechanism. In the decode phase, the model uses the KV cache to generate tokens iteratively. The size of the KV cache grows linearly with increasing number of generated tokens.

**Inter-Request Optimization** This type of optimization exploits dependencies among requests for better performance. Context caching is the only known technique in this category. To build context caching, the model stores and reuses the KV cache from the self-attention mechanism to avoid redundant computations across similar or repeated requests. This is useful in scenarios where multiple requests share common prefixes or contexts. Two mechanisms are essential. First, an index is required to find dependencies among requests and consequently find the preserved KV cache (see Table 2). Second, a modified inference engine and attention kernel to reuse the historical KV cache (see SGLang [40]).

**Intra-Request Optimization** This type of optimization exploits dependencies within a request to enhance performance. Two notable examples are disaggregated inference [12, 23, 27, 41] and sequence parallelism [17]. Generally, disaggregating prefill from decode reduces interference between these two stages and allows each to scale independently with heterogeneous hardware. However, this breaks a single request into two sub-requests and requires rigorous KV cache transmission from prefill to decode. The same goes for sequence parallelism, in which distributed instances need to exchange the outputs of self-attention in a rigorous manner. Overall, intra-request optimization demands efficient mechanisms for transferring the KV cache among instances.

## 3 MemServe Overview

MemServe is designed as a large-scale LLM serving system that efficiently handles inter-request and intra-request optimizations. It comprises three main components: a global scheduler, multiple types of inference instances, and an elastic memory pool (MemPool), as shown in Figure 1. The MemPool offers a set of APIs for memory allocation, index management, and distributed transfer (§4). MemServe builds context caching atop both regular and disaggregated inference architectures using MemPool APIs (§5). The global scheduler forwards inference requests from users to the right inference instance. It uses locality-aware policies based on novel distributed prompt trees, maximizing KV cache reuse (§6).

**Figure 1.** MemServe Architecture. It supports three types of inference instances: prefill-only, decode-only, and PD-colocated. Each inference engine runs over one or multiple AI servers, depending on the parallelism configuration.

## 4 Elastic Memory Pool

The MemPool manages all memory in the inference cluster, including CPU DRAM and GPU HBM. MemPool runs within each inference instance, collectively offering a set of distributed memory pool APIs (§4.1). It manages both the active KV cache used by ongoing requests and the historical KV cache retained after requests are completed. An indexing layer maps prompt tokens to the historical KV cache (§4.2), ensuring efficient retrieval of cached data. The MemPool has efficient mechanisms for exchanging data between instances, alleviating inference engines from dealing with heterogeneous hardware (§4.3). Overall, this design makes MemPool a versatile and generic platform capable of supporting both intra-request and inter-request optimizations within a unified system (§4.5).

### 4.1 API

We show MemPool APIs in Table 1, broadly divided into three categories: memory block, index, and distributed transfer. The inference engine can use memory block APIs to allocate fixed-size memory blocks for storing KV cache or other data.

**Table 1.** Elastic Memory Pool APIs. Type can be HBM-only, DRAM-only, or mixed. Each address encodes instance ID. Transfer flags can control on-demand allocation.

| **API** | **Parameters** | **Description** |
|---|---|---|
| alloc_mem | size, type, id | alloc a certain type of memory on a given instance (@id), return addrList |
| free_mem | addrList | free memory |
| insert | tokenList, addrList, flags | insert prompt token and KV cache address mapping into local index |
| match | tokenList | find prompt’s cached data if any, return addrList |
| delete | tokenList | delete prompt’s cached data if any |
| swap_out | num_blocks | swap a given number of blocks from HBM to DRAM |
| swap_in | addrList | swap blocks with given address from DRAM to HBM |
| transfer | id, srcAddrList, dstAddrList, flags, private | transfer data to the specified instance (@id), dstAddrList is optional, flags control behaviors at the destination, and private carries user data |
| transfer_with_insert | id, tokenList, srcAddrList, dstAddrList, flags, private | transfer tokenList and its cached data to the specified instance. The receiver will call an extra insert. |

The engine can also call the index APIs for context caching solutions. For example, once requests are finished, the engine can call insert to transition the active KV cache into the historical KV cache and create a mapping from prompt tokens to the KV cache. The engine can invoke distributed APIs, such as transfer, to exchange the KV cache across instances when building inter-request optimizations. Overall, the MemPool provides a rich framework for managing distributed memory and implementing efficient context caching and data exchange mechanisms.

### 4.2 Indexing

The MemPool has an index layer to map prompt tokens to the historical KV cache. MemPool traverses the index whenever engines call insert, match, delete, etc. The LLM serving world has three indexing methods: token, session, and document IDs (see Table 2). Token-based indexing is known for its generality, as it works for any shared prompt-prefix cases [40]. The session and document ID indexing are simpler but can only reuse shared prompts within a chat session or across sessions using the same document [10, 29]. We adopt the token-based indexing method for broad applicability. To implement this index, MemPool utilizes the radix tree proposed by SGLang [40], with two key extensions. First, because MemPool manages both GPU HBM and CPU DRAM, we enable the radix tree to reference data located anywhere in the system. Second, since we also use the radix tree to build the global prompt tree in the global scheduler (§6), we add a field to indicate which inference instance holds the data. Note that while mixed indexing methods are possible, we will explore this in future work.

**Table 2.** Compare Indexing Methods. MemServe’s MemPool uses prompt tokens for its generality.

| Indexing | Description |
|---|---|
| Token ID | Use prompt tokens. Universally applicable. |
| Session ID | Use client-server session ID. Limited scope. |
| Document ID | Use document file ID. Limited scope. |

To minimize data reshaping overhead, we maintain the original memory layout when transitioning the active KV cache to the historical KV cache before inserting it into MemPool. Consequently, MemPool’s indexing granularity aligns with the inference engines’ configuration. For example, in our tests with vLLM, which uses a block size of 16 tokens, our radix tree nodes point to KV cache blocks of 16 tokens.

### 4.3 Distributed Transfer

The MemPool exposes distributed APIs for exchanging data among inference instances. They serve as the building blocks for intra-request or inter-request dependency-exploiting techniques. Our design rationale is to expose simple APIs that mask the underlying heterogeneity from inference engines.

Figure 2 shows the transfer workflow and our approach to handling heterogeneity. We break down the workflow into three steps: allocation, transmission, and insertion. When the sender inference instance initiates a transfer, it sends a request to the receiver inference instance. Upon receiving this request, the receiver invokes alloc_mem locally to allocate HBM or DRAM based on the type specified by the sender. The receiver then returns the allocated address list and its parallelism configuration to the sender, completing the allocation step. Then, the sender transmits the KV cache to the receiver using the fastest available path. Once all data is received, the receiver notifies the sender, completing the transmission step. Next, The receiver checks whether this is a transfer_with_insert call. If so, it invokes the insert function locally to insert the newly transmitted prompt tokens and historical KV cache into its local index, completing the insertion step. Finally, the sender completes the transfer API call once the receiver returns ok.

**Figure 2.** MemPool Transfer API. The left shows the workflow of transfer and transfer_with_insert. The right shows asymmetric parallelism and memory medium.

We propose the transfer_with_insert as it can avoid an extra network round-trip for establishing mapping, which is particularly useful for transferring historical KV cache from a decode-only instance to a prefill-only instance.

Additionally, users can call the transfer API with a specific destination address list, allowing them to skip the initial allocation step. This feature is particularly useful for constructing layer-by-layer transmissions in disaggregated inference (see Figure 5).

The transmit step is the most challenging as it must deal with three types of heterogeneities between the sender and the receiver: parallelism, memory, and network. To manage asymmetric parallelism, the sender first checks how the KV cache is partitioned along tensor-parallel or pipeline-parallel dimensions. Once determined, the sender partitions its local cache and invokes the appropriate network primitives (top-right in Figure 2). Memory asymmetry can occur if the historical KV cache has been swapped out to DRAM (bottom-right in Figure 2). MemPool always tries to transmit data using the fastest link with the least data copies. But this is highly hardware-dependent. If MemPool uses the latest hardware, such as NVIDIA SuperPOD, where all HBM and DRAM are connected by high-speed NVLINK, handling memory asymmetry is as simple as performing a memory copy. However, on regular GPU servers, additional memory copies in the data path are inevitable. While implementing MemPool distributed APIs, we find existing network primitives ill-fit for handling emerging LLM inference workloads. We will discuss this in §7.

**Figure 3.** Use Cases Enabled By MemPool. Circle 1 is context caching. Circle 2 is disaggregated inference. Circle 3 is sequence parallelism. Solid gray lines mean MemPool index API calls. Solid red lines mean MemPool distributed APIs. MemPool enables all use cases in one platform.

**Table 3.** Atomic Serving Scenarios Supported by MemPool. As a unified platform, MemPool supports any combo of inter-request or intra-request optimizations in one system.

| **Scenario** | **Type** | **APIs Used** |
|---|---|---|
| Context Caching | inter | index (insert,match,delete,evict,etc) |
| Disagg. Inference | intra | dist (transfer,transfer_with_insert) |
| Sequence Parallel | intra | dist (transfer) |
| Request Migration | N/A | dist (transfer) |

### 4.4 Failure Handling and Scaling

We discuss how MemPool handles failures and dynamic scaling during runtime. As Figure 1 shows, MemPool is deployed as part of an inference instance. Hence, the failure and scaling granularity is a single instance, which can be one or multiple AI servers, depending on the parallelism configuration.

MemServe has a cluster management (CM) module as shown in Figure 1, which is a centralized service for maintaining cluster configuration. The CM is responsible for adding or removing instances and monitoring cluster health. In our current design, memory block and distributed transfer APIs can modify the states of remote instances. When an instance fails, any in-flight requests from other instances will time out. The CM detects such failures through regular heartbeats and broadcasts updated cluster information to all running instances. Upon receiving this notification, each instance releases any memory blocks allocated by the failed instance to prevent memory leaks.

**Figure 4.** Enhancing Disaggregated Inference with Context Caching using MemPool APIs. The engine box means an adapted inference engine such as vLLM. Circled numbers mean steps taken to build the solution. A-KV is active KV cache. H-KV is historical KV cache.

**Table 4.** Towards Full-Fledged Context Caching in Disaggregated Inference. Refer to Figure 4 for step numbers.

| **Design** | **Steps** | **Description** |
|---|---|---|
| PD-Basic | 1 | Basic PD, no caching |
| PD-Caching-1 | 1+2 | Caching at P |
| PD-Caching-2 | 1+2+3+4 | Caching at D |
| PD-Caching-3 | 1+2+3+4+5 | Full-fledged caching |

### 4.5 Use Cases

MemPool is a versatile and generic platform designed to support both inter-request and intra-request dependency-exploiting techniques. Figure 3 illustrates how various existing inter-request and intra-request optimizations can be integrated into a unified system using MemPool APIs. Table 3 lists the advanced APIs employed in these optimizations. To build context caching atop regular PD-colocated inference instances, one can use index APIs such as insert and match. To build disaggregated inference, one can call transfer API to send active KV cache from a prefill-only to a decode-only instance. To build sequence-parallel (SP) inference, one can use the transfer API to exchange attention outputs among instances, akin to InfiniteLLM [17].

What sets MemPool apart is its ability to seamlessly enable these optimizations within a single system using a common set of APIs. Next, we will showcase how to enhance disaggregated inference with context caching. We leave other combinations for future work.

## 5 Caching for Disaggregated Inference

Context caching exploits dependency across requests, while disaggregated inference exploits dependency within a request. However, they fail to coexist due to missing mechanisms around KV cache management. We enhance disaggregated inference with context caching using MemPool APIs. To the best of our knowledge, this is the work introducing caching to disaggregated inference.

### 5.1 Design

We show how to gradually build towards a full-fledged design in four design milestones in Table 4, utilizing five key MemPool APIs as highlighted in Figure 4.

**(a) PD-Basic.** This is the basic disaggregated inference architecture proposed by DistServe [41] and Spliwise [23]. To realize this design, we make minor changes to an existing inference engine (e.g., vLLM [14]). As a result, the prefill instance will call MemPool’s transfer API to transfer the active KV cache produced after the prefill phase to the decode instance. We carry essential metadata the decode instance requires in transfer’s private field, such as request ID, sampling parameters, prompt tokens, etc.

**(b) PD-Caching-1.** This is the first caching-enhanced disaggregated inference design. We enable caching at the prefill-only instance by calling insert to retire the active KV cache as the historical KV cache such that future inferences can utilize the saved data to reduce recomputation (step 2 in Figure 4). This caching design only preserves historical KV cache produced by the prefill phase but none from the decode phase, so it works well for workloads that share long common prefix prompts, e.g., system prefix [40]. The major drawback of this design is that in a multi-turn chat scenario (e.g., document QA [15]), the prefill-only instance needs to repeatedly forward the same set of active KV cache to the decode-only instance, wasting bandwidth and affecting the time-to-second-token. We therefore propose the next design milestone to address this issue.

**(c) PD-Caching-2.** This design enables caching at the decode-only instance to reduce repeated data movement. We make two key changes atop PD-Caching-1. First, the prefill-only instance now calls transfer_with_insert instead of transfer such that the decode-only instance will insert the transmitted KV cache produced by the prefill phase into its local index (§4.3). Second, after a request finishes, the decode-only instance calls insert to preserve the KV cache produced by the decode phase into its local index. With the help of locality-aware scheduling (§6), the prefill-only instance now only needs to transfer new KV cache data incrementally. Though this design reduces data movement from prefill-only to decode-only instances, it does not improve context caching at the prefill-only instance since it lacks the historical KV cache from the decode phase. As a result, the benefit of context caching stays flat with increasing prompt in a multi-turn chat scenario. We therefore propose the next design milestone to address this issue.

**(d) PD-Caching-3.** This design enables full-fledged context caching for disaggregated inference architecture. We make one change atop PD-Caching-2: after a request finishes, the decode-only instance calls transfer_with_insert to transmit the KV cache produced by the decode phase to the prefill-only instance (step 5 in Figure 4). As a result, the prefill-only instance’s preserved historical KV cache grows, and the benefit of context caching increases linearly with the number of turns.

**Figure 5.** Optimize Network&Memory for Disagg. Inference.

In all, we illustrate how MemPool’s simple APIs can be used to build a range of advanced solutions, from basic disaggregated inference to full-fledged context caching. Nevertheless, MemPool only provides primitves for transferring data among inferences and managing local data. It is up to the users (e.g., inference engines) to decide the memory layout and the number of API calls. Next, we will discuss design challenges around memory and network.

### 5.2 Memory and Network Optimization

We discuss how memory and network play a key role in building context caching with disaggregated inference. As Splitwise [23] points out, there are two ways to transfer active KV cache from prefill to decode instance: by-layer or by-request. The by-layer approach transfers the KV cache once a layer has finished computation. The by-request approach transfers the KV cache once the prefill phase is completed. Splitwise found that by-layer outperforms by-request because it overlaps computation and communication, hence speeding up time-to-second token (or TTST). We make the same observation when the load is low. However, both incur non-trivial overhead with increasing load due to excessive network transfers. We find the root causes are (1) discrete memory layout and (2) inadequate network primitives.

Paging-based dynamic memory management introduced by PagedAttention [14] is now the de facto standard in LLM serving systems, e.g., in vLLM [14], TensorRT-LLM [22]. Regardless of where the paging mechanism is implemented (engine [14] or driver [24]), the KV cache is partitioned and stored in fixed-sized memory blocks. The block size is configurable, usually in the number of tokens, e.g., 8 tokens worth of KV cache per block. Existing engines manage the KV cache in a fine-grained manner. For example, vLLM allocates two blocks per LLM layer. Given an LLM model with $L$ layers and 8 tokens per block, the engine needs $2 * L$ blocks to store the KV cache of 8 tokens. Although paging improves utilization [14], the discrete memory layout presents huge challenges when implementing disaggregated inference using existing AI network stacks.

**Table 5.** Context Caching Cost Model Factors.

| **Factor** | **Description** |
|---|---|
| Prompt-Length | The length of the current prompt. |
| Cached-Ratio | The ratio of cached tokens |
| Cached-Locations | Historical KV cache locations. |
| Batch-Size | The running batch size. |
| Block-Size | Size of paging blocks. |

The de facto network stack in AI is collective libraries such as NCCL [20]. These libraries work best for typical AI workloads using tensor or pipeline parallelism, but they fall short in supporting LLM serving’s intra-request optimizations such as disaggregated inference [12] or sequence parallel [17]. These new patterns require efficient point-to-point, gather, and scatter primitives between HBM or DRAM, similar to RDMA verbs [21]. As discussed in §7, we implement transfer using NCCL send and recv APIs, and each call only transmits a single block. Since the KV cache is discrete, the number of network API calls equals the number of discrete memory blocks, regardless of whether the by-layer or by-request approach is used. This is the root cause of why both incur overhead with increasing load.

To address challenges caused by paging and poor network primitives, we propose to reduce fragmentation by aggregating smaller KV blocks into large ones, akin to using huge pages. Specifically, instead of having two blocks per layer, we aggregate them into one block; the new block size equals $2 * L$ smaller blocks. This effectively reduces the number of network API calls by $2 * L$ times. This optimization works only for the by-request approach, as the by-layer approach inevitably needs to call the network APIs at least $L$ times. Our test shows this technique improves network performance alone by a large margin, as shown in Figure 11.

We compare by-layer, by-request, and by-request-agg (proposed optimization) in Figure 5 across memory layout and transmission timeline. Our test shows that under low load, by-layer achieves the lowest JCT, but under high load, by-layer-agg outperforms by-layer thanks to reduced network calls, as shown in Figure 12.

### 5.3 Cost Model for Context Caching

In this section, we illustrate the usage and design of a cost model.

#### 5.3.1 Usage of the cost model

We propose a cost model $exec(x, y)$ that predicts the execution time for prefilling a prompt of length $x$ with a cached ratio $y$ (the percentage of the prompt being cached). This model serves two primary purposes: 1) enabling locality-aware and load-balanced global scheduling, and 2) deciding on whether to transfer KV cache or recompute them.

First, the global scheduler (GS) utilizes the cost model for locality-aware and load-balanced scheduling. Upon receiving a request, the GS matches the prompt against local prompt trees across all prefill-related instances (whether prefill-only or PD-colocated) in parallel, retrieving the corresponding cached ratios $y_p$ on each instance $p$ for this request. The cost model is then applied to predict the execution time for this request on each instance and to determine the optimal routing to instance $p$ using the following formula:

$$\arg\min_p \sum_{\text{current } x' \text{ on } p} exec(x', y'_p) + exec(x, y_p) \qquad (1)$$

In this equation, the first term represents the queuing delay required to process all unfinished requests on instance $p$. Second, we use the cost model to determine whether to transfer additional cached KV cache from other instances or to proceed with computation. The GS sends the request to the chosen instance $p$ with cached ratio $y_p$. If another instance $p'$ has a larger cached ratio $y'_p \ge y_p$, we decide whether to transfer the additional KV cache (with a ratio difference $y'_p - y_p$) from $p'$ or to directly compute the prefill stage based on the following condition:

$$transfer(y_p, y'_p) \le exec(x, y_p) - exec(x, y'_p) \qquad (2)$$

If the condition is true, we proceed with the transfer; otherwise, we opt for recomputation. The transfer function calculates the time required by dividing the amount of transferred data by the maximum bandwidth. In practice, we apply the cost model once for a batch of requests, summing their prompt lengths and cached ratios.

#### 5.3.2 Design of the cost model

The cost model $exec(x, y)$ is closely related to the transformer architecture, besides the prompt length $x$ and the cached ratio $y$. We have two approaches to estimate $exec(x, y)$. First, we collect $(x, y)$ and time-to-first-token (TTFT) pairs to develop an arch-level cost model by fitting these data pairs. Second, we collect data at the operator level, fitting functions $op(x, y)$ for various operators, with $exec(x, y)$ representing the sum of all $op(x, y)$ within the architecture.

We choose the operator-level cost model for two main reasons. First, it offers greater scalability when faced with model parallelism. Although the accuracy of predicting communication time is the same for both operator-level and architecture-level. The architecture-level cost model requires recalibration with any changes in configuration parameters, such as tensor parallelism (TP) or pipeline parallelism (PP), while the operator-level model can be readily adjusted by multiplying constants associated with PP or TP. For instance, when $TP = 2$, arch-level $exec(x, y)$ is not necessarily halved due to Amdahl’s law, as the prefill stage includes both parallel and serial components. Directly halving the arch-level $exec(x, y)$, in this case, leads to a 20% accuracy drop compared to the operator-level cost model (Figure 14). Second, the operator-level model is more interpretable and easier to fit. For example, operators with a complexity of $O(x^2)$ can be directly modeled using a corresponding $x^2$ polynomial function. In contrast, the arch-level cost model often requires complex machine-learning techniques for effective fitting.

We collect profiling data and fit three types of operators: compute-bound, memory-bound, and constant operators.

**(a) Compute-bound operators**: we define $op(x, y) = (\eta - 1) \cdot T_{fullwave} + T_{lastwave}$, where $\eta = \lceil B_{total} / SM_{snum} \rceil$ and $T_{fullwave} = M / N$. The $B_{total}$ represents the number of launched thread blocks and $SM_{snum}$ equals to the number of SMs in the GPU. For $T_{fullwave}$, the $M$ denotes the number of FLOP instructions in a $fullwave$ while $N$ is the maximum throughput of FLOP instruction. In practice, we can roughly define $T_{fullwave} = T_{lastwave}$ because each thread block performs the same amount of FLOP instructions and being executed in parallel. We can easily get $B_{total}$ and $M$ from the source algorithm, while only profiling one compute-bound operator to identify $N$. For instance, in the Attention-Output operator, we perform a matmul as $[l, h] \times [h, h]$, where $l$ is the prompt length and $h$ means the hidden size of the model. If we apply tile optimization with a tile size of $t$, the number of launched thread blocks can be calculated as $b = \lceil l / t \rceil \cdot \lceil h / t \rceil$. To find the optimal $N$, we can repeatedly profile cases where $b \ge SM_{snum}$ and extend its value to other compute-bound operators.

**(b) Memory-bound operators**: Initially, we propose a formula analogous to that used for compute-bound operators, where $M$ represents memory read or write transactions and $N$ denotes the maximum throughput of read or write transactions in HBM, to calculate execution time. However, this approach is insufficient due to the multi-level cache architecture within the GPU, which complicates the accurate determination of $N$’s limits. Consequently, we instead fit the cost of memory-bound operators directly by examining the relationship between latency and the number of read and write operations. Specifically, we define $op_{attention}(x, y)$ as $a x^2 y + b x^2 + c x + d$ if we implement Prefix Attention using algorithm from FlashAttention-2 [3] and obtain the values of $a, b, c, d$ through profiling.

**(c) Constant operators**: We note that these operators (normalization, activation) display a consistent execution time, which remains a fixed proportion of the total prefill time. This characteristic allows us to model their cost using a straightforward linear relationship.

## 6 Locality-Aware Global Scheduling

In this section, we describe MemServe’s global scheduler (GS). The GS routes requests from external services to underlying inference instances and returns generated responses in a streaming fashion. To improve context caching at a large scale, we propose global prompt trees and a locality-aware scheduling policy. Figure 6 shows GS’s architecture.

**Figure 6.** Global Scheduler Architecture. We highlight the global prompt trees-based locality-aware scheduling, it consists of a lookup path (left) and an update path (right).

**Global Prompt Trees.** Since MemServe runs three types of inferences, the GS employs three types of prompt trees, for prefill-only, decode-only, and PD-colocated instances. Each tree type has a set of radix trees, the same as the ones used by MemPool with one extra field per tree node pointing to the instance storing the KV cache. The global prompt trees support regular insert and match APIs as listed in Table 1. For now, both GS’s global prompt tree and each inference’s local prompt tree share the same indexing granularity.

**Scheduling.** When a request arrives at the GS, it goes through the following steps. First, the GS runs a tokenizer to turn prompt strings into token IDs. Second, the GS queries the global prompt tree by concurrently calling match against all types of trees. Third, the GS sends query results along with current load info to a policy module. The policy module chooses an instance with the longest common prefix (i.e., the largest preserved historical KV cache). Once the instance is chosen, the GS checks whether there exist instances storing extra historical KV cache that is not present in the chosen instance. If so, the policy engine also outputs a list of such instances and the corresponding token IDs. Finally, the GS sends the request and metadata to the chosen instance. We update the global prompt trees when instances return responses back to callers.

**Discussion.** (1) Our proposed prompt-tree-based policy is a *best-effort* scheduling policy. It tries to maximize context caching reusing opportunities. Since the GS only updates its prompt tree when responses pass through it, the GS is unaware of local eviction events in underly instances. Therefore, the GS’s local prompt tree can be outdated. We address this issue by configuring the global prompt trees with a time-to-live (TTL), commonly in minutes. (2) We compare three global request scheduling policies in Table 6 across two dimensions. The least-load policy means selecting the instance with the least load, unaware of any locality. The session-ID-based policy routes requests based on a connection ID (e.g., HTTP session). This policy enables context caching within a session. Our prompt-tree-based policy can exploit caching opportunities across sessions, reusing most context caching.

**Table 6.** Global Request Scheduling Policies. We compare whether they improve inter-session or intra-session context caching. A session can be an HTTP session.

| **Name** | **Intra-Session** | **Inter-Session** |
|---|---|---|
| Least Load | N | N |
| Session-ID-Based | Y | N |
| Prompt-Tree-Based | Y | Y |

## 7 MemServe Implementation

MemServe has three key parts: MemPool, context caching with disaggregated inference, and global scheduler. We implement MemPool from scratch, 5K SLOC in Python and 1.6K SLOC in C++. We modify vLLM [14] to build context caching with disaggregated inference, 200 SLOC in Python and 400 SLOC in CUDA C++. The global scheduler and the cluster management have 600 SLOC in Python.

**MemPool.** It has two parts: a Python-based library that exposes API to the inference engine and a C++ core part that executes data transmission. Currently, MemPool uses NCCL’s send and recv point-to-point APIs to transmit data between HBM and uses socket API if any side contains DRAM. We have not implemented RDMA-based transmission because we only have a single AI machine. As we’ve mentioned earlier, NCCL is a collective library designed for typical tensor and pipeline parallel AI workloads but not ideal for point-to-point communication. Specifically, its send and recv APIs only specify source addresses but no destination addresses. Hence, ensuring ordering between a sender and a receiver is challenging, especially if we aim to achieve high parallelism using multiple threads. As a result, we end up using a single thread per NCCL communicator to ensure ordering. Additionally, as NCCL has no gather or scatter APIs, we call the send-recv API pair multiple times to transmit data across heterogeneous parallelism instances (Figure 2).

**Context Caching with Disaggregated Inference.** We adapt vLLM [14] to using MemPool APIs. Specifically, we replace its original cache engine and hash-based prefix caching with MemPool. To realize block aggregation, we modify several CUDA kernels such as the paged_attention, swap_blocks, reshape_and_cache.

## 8 Evaluation

### 8.1 Setup

We describe the physical server, baseline systems, and LLM model used in our evaluation.

**Table 7.** Workloads Used in Our Work.

| Type | Workload | Description |
|---|---|---|
| Chat | ShareGPT | Chat history with ChatGPT |
| QA | LooGLE | Long document QA |
| Agent | ReAct | Agent with acting & reasoning |

**Figure 7.** Workload Statistics. (a) Prompt length. (b) generation length. (c) The ratio of prompt-len over generated-len. (d) The percentage of the shared prefix in each workload.

**Server.** We run all tests on a single NVIDIA DGX H800 server. It has 8 H800-80GB GPUs interconnected by NVLink (400GB/s bandwidth). It has 192-core Intel Xeon Platinum CPUs @2.4 GHz and 2 TB DRAM. We use Ubuntu 20.04 with Linux kernel 5.16.7 and CUDA 12.2.

**Baseline.** We use vLLM-0.4.0 as our baseline for running PD-colocated instances. MemServe uses the version for building context caching enhanced disaggregated inference.

**Model.** We use Llama2-13B with tensor parallel (TP) configured as 2 for all our tests. We use this model size mainly because it allows us to create four inference instances within a single server; a larger model would lead to fewer instances.

**Metrics.** For end-to-end benchmarking, we report the following metrics: time-to-first-token (TTFT), job completion time (JCT), and time-per-output-token (TPOT).

### 8.2 Workloads

We describe workloads used for our end-to-end tests. We use three representative workloads as listed in Table 7. (1) ShareGPT [25] is a real-world dataset containing user-shared ChatGPT conversations. Requests from the same conversation form a session and share causal dependencies: clients send a request to the system only after they receive the response to the conversation’s previous request. We will replace the given response with the LLM-generated content. (2) LooGLE [15] is an evaluation benchmark for LLM long context understanding, containing long documents with QAs. Similar to ShareGPT, requests constructed from the same document form a session and share causal dependencies. (3) ReAct [33] is an agent acting and reasoning framework. We use traces generated from running the ReAct agent with HotpotQA [32] dataset.

**Workload Statistics.** We study the above workloads in Figure 7. We show the distribution of prompt and generated token length, their ratio, and the percentage of shared prefixes representing potential context caching benefits. Generally, ShareGPT exhibits uniform distribution across all four dimensions. LooGLE has long prompts, short generation lengths, and a large percentage of shared prefixes because each request has a long document in its prompt. Since the document exceeds our model’s context window, we only take the first 1k tokens of the document and keep the first five associated questions. ReAct also has long prompts and a large percentage of shared prefixes because each request has a long two-shot example in its prompt. Unlike LooGLE, requests from ReAct have relatively long generation lengths because of the long and thorough reasoning and actions generated from LLMs.

**Arrival Pattern.** None of the above workloads has arrival patterns. We simulate a request’s arrival time by sampling it from a Poisson distribution under different request rates. We maintain the causal dependency for requests belonging to the same session: a request is only sent to the system after receiving the response to the session’s previous request.

### 8.3 End-to-End Applications

We study the benefits of context caching, disaggregated inference, and when both are combined. We create four different settings: (1) PD denotes PD-colocated. (2) PD-CC denotes PD-colocated with context caching. (3) 1P1D denotes disaggregated inference with a single prefill-only and a single decode-only instance. The numbers can vary. (4) 1P1D-CC denotes 1P1D with context caching (PC-caching-3). Note that PD-colocated runs vanilla vLLM. The other three settings are run with MemServe. The request rate is calculated per instance. Assume a 5 req/s rate, then a 1P1D setup will take 10 req/s. We ensure an equal number of instances in all tests. Also, we use prompt-tree-based scheduling and memory aggregation (by-req-agg). All results are in Figure 8.

**ShareGPT.** Compared to PD-colocated, disaggregated inference (1P2D over PD) improves average and P99 JCT by 30% and 42%, respectively. Enhancing disaggregated inference (e.g., 1P2D) with context caching (e.g., 1P2D-CC) further improves average and P99 JCT by 17% and 29%, respectively. It also improves average and P99 TTFT by 58% and 45%, respectively. Since ShareGPT has the longest generation length of all three workloads, compared to 2P1D, 1P2D improves JCT because it improves TPOT but at the cost of heavily loaded prefill instances, hurting TTFT.

**LooGLE and ReAct.** Both have long prompts and relatively short generation lengths. For LooGLE, disaggregated inference improves average and P99 JCT by 10.3% and 10.8%, respectively. Context caching further improves average and P99 JCT by 26.9% and 22.5%, average and P99 TTFT by 56.2% and 45.2%. For ReAct, disaggregation increases average and P99 JCT by 40.8% and 53.1%. Caching further enhances these metrics by 26.7% and 21.4%, and average and P99 TTFT by 78.5% and 84.9%.

**Figure 8.** End-to-End Evalution. The x-axis is the request rate per inference instance, 1P1D counts as two instances.

### 8.4 Microbenchmarks

**MemPool API Study.** We first study the main MemPool APIs in Figure 9. Without loss of generality, we show a few key APIs. Memory APIs’ latency increases linearly with the number of blocks, taking roughly 800 ns per block. For index APIs, we mainly run insert and match. We vary the number of blocks. A 256 block equals 4K tokens. The latency mostly stays flat with an increasing cached ratio. It takes at most 0.7 ms to insert a 4K prompt. In all, MemPool APIs are lightweight and fast.

**Figure 9.** MemPool API Study. (a) The latency of Memory APIs with varied numbers of blocks. (a) The latency of key Index APIs with varied cache ratio and number of blocks.

**MemPool Caching Study.** We compare vanilla vLLM’s hash-based index with MemPool’s radix-based index. We run both on a PD-colocated instance with no cached data. We record the prefill time, which consists of two parts: check index and model forward. Figure 10 shows that vanilla vLLM’s hash-based prefix mechanism incurs a huge overhead as the prompt length increases. In all, using MemPool for basic context caching incurs minimal overhead.

**Figure 10.** Caching Study. PD-Colocated. Hash is vanilla vLLM. Radix is an adapted vLLM with MemPool.

**Block Aggregation Study.** We study how the proposed memory aggregation helps. We compare two settings: (1) original discrete memory layout (Original) and (2) proposed aggregated memory layout (Agg_Block). The test transmits the KV cache generated from a 2048-token prompt. We tune several key NCCL parameters: communicator, stream, buffer size, and threads. Figure 11 presents the results. First, the aggregation method outperforms the vanilla memory layer by a large margin. Second, a single communicator is enough when the memory block is large. When the memory block is smaller, multiple communicators are required for better performance, but as the right figure shows, increasing the number of communicators consumes extra HBM.

**Figure 11.** Network and Memory Layout Optimization Study. T is short for threads. C is short for NCCL communicators. The right figure compares the performance and HBM usage with varied NCCL buffer sizes. The default is 4 MB.

**By-Req-Agg Study.** We run a 1024-prompt-32-decode workload to understand these mechanisms. We vary the request rate and show results in Figure 12. The proposed by-req-agg outperforms both by-layer and by-req.

**Figure 12.** Compare By-Layer, By-Req, and By-Req-Agg.

**Context Caching Study.** Figure 13 presents the result with several key takeaways. (1) The benefit of caching improves with a larger cached-ratio. (2) For the same cached-ratio, longer prompts have higher improvement. (3) Batch size effectively translates to prompt length. Hence, we need to consider batch size along with cached-ratio. (4) When the historical KV cache data is located in DRAM, we must swap it into HBM before using it during prefill. Yet, the benefit of reducing computation largely offsets the cost of data movement. Regardless of where data is located, TTFT improves once the cached-ratio exceeds a certain threshold.

**Figure 13.** Context Caching Cost Model. All figures have cached-ratio has the x-axis. Each line represents a different prompt length. All y-axis represent the TTFT improvement over the no-caching case. (a) studies the prompt-len factor. (b) studies the batch-size factor. (c) studies the block-size factor. (d) studies the cached-location factor.

**Cost Model Study.** We compare the operator-level and arch-level cost models from two aspects: precision and scalability. We model in both cached and uncached cases, recording the prefill times in different Tensor Parallism. Figure 14 shows that compared with the arch-level cost model, the operator-level not only has a better prediction error but also shows better performance in scalability.

**Figure 14.** Cost Model Accuracy. (a) Operator-Level Model Accuracy. (b) Compare Operator-Level and Arch-Level.

**Global Scheduler Study.** We compare policies as listed in Table 6. We selected 80 sessions from LooGLE, roughly 250 requests. We propose a share ratio. A share ratio of 2 means duplicating this set of sessions. While running a 3P1D setup, Figure 15 shows that compared to intra-session scheduling, prompt-tree-based scheduling improves P99 TTFT by 59% since it maximizes KV cache reuse.

**Figure 15.** Global Scheduler Policy. Share Ratio represents the ratio of the number of identical requests.

## 9 Related Work

Our work is unique in proposing a standalone MemPool module and developing a holistic serving system MemServe using MemPool APIs.

**Disaggregated Inference.** Four papers propose the disaggregated inference idea concurrently within a short 3-month span: Splitwise [23], TetriServe [12], DistServe [41], and Dejavu [27]. Generally, disaggregating prefill from decode reduces interference between these two stages and allows each to scale independently with heterogeneous hardware. More recently, LoongServe [29] takes a step further by enabling dynamic scaling. All prior work builds disaggregated inference by modifying the inference engine in an ad-hoc manner. Our work takes a different approach by first abstracting out the MemPool component and then building disaggregated inference as a use case of MemPool.

**Context Caching.** Caching reduces recomputation, hence reducing TTFT and improving throughput. The benefits of context caching are well-studied in Pensieve [37], Cache Gen [18], SGLang [40], and Prompt Cache [9]. More recently, Google started a commercial offering of context caching for their Gemini models [10]. All prior work builds context caching in a PD-colocated setup. Using MemPool APIs, we take a step-by-step approach to building the first-ever context caching solution atop disaggregated inference.

**Scheduling.** Scheduling plays a key role in improving serving efficiency. At the local layer: Orca [36] proposes iterative-level scheduling to reduce bubbles. Sarathi [1, 2] proposes chunked-prefill to overcome suboptimal prefill processing. FastServe[30] utilizes a multi-level priority feedback queue to minimize JCT. At the global layer: MuxServe [7] formulates a multiplexing problem and proposes a novel placement algorithm and adaptive batch scheduling strategy to identify optimal colocations in LLM serving.

**Generic Memory Optimization.** Many works try to optimize memory usage. For example, using quantization[5, 6, 8, 13, 16, 26, 31, 34] to compress the model weights into lower precision, using paging to reduce fragmentation [14], and low-level algorithm and kernel optimizations [3, 4, 11, 19, 28, 35, 39]. We refer readers to [38, 42] for more details.

## 10 Conclusion

In this paper, we presented MemServe, a novel system designed to enhance the efficiency of LLM serving by unifying inter-request and intra-request optimizations. The core of MemServe is a distributed MemPool that manages KV caches across distributed instances. MemServe builds context caching, disaggregated inference, and their combo using MemPool APIs. End-to-end results show MemServe can improve JCT, TTFT, TPOT by a large margin.

## References

- [1] Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S Gulavani, Alexey Tumanov, and Ramachandran Ramjee. Taming throughput-latency tradeoff in llm inference with sarathi-serve. *arXiv preprint arXiv:2403.02310*, 2024.
- [2] Amey Agrawal, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S Gulavani, and Ramachandran Ramjee. Sarathi: Efficient llm inference by piggybacking decodes with chunked prefills. *arXiv preprint arXiv:2308.16369*, 2023.
- [3] Tri Dao. Flashattention-2: Faster attention with better parallelism and work partitioning. *arXiv preprint arXiv:2307.08691*, 2023.
- [4] Tri Dao, Dan Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. Flashattention: Fast and memory-efficient exact attention with io-awareness. *Advances in Neural Information Processing Systems*, 2022.
- [5] Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. Llm. int8 (): 8-bit matrix multiplication for transformers at scale. *arXiv preprint arXiv:2208.07339*, 2022.
- [6] Tim Dettmers, Ruslan Svirschevski, Vage Egiazarian, Denis Kuznedelev, Elias Frantar, Saleh Ashkboos, Alexander Borzunov, Torsten Hoefler, and Dan Alistarh. Spqr: A sparse-quantized representation for near-lossless llm weight compression. *arXiv preprint arXiv:2306.03078*, 2023.
- [7] Jiangfei Duan, Runyu Lu, Haojie Duanmu, Xiuhong Li, Xingcheng Zhang, Dahua Lin, Ion Stoica, and Hao Zhang. Muxserve: Flexible multiplexing for efficient multiple llm serving. *arXiv preprint arXiv:2404.02015*, 2024.
- [8] Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. Optq: Accurate quantization for generative pre-trained transformers. In *The Eleventh International Conference on Learning Representations*, 2022.
- [9] In Gim, Guojun Chen, Seung-seob Lee, Nikhil Sarda, Anurag Khandelwal, and Lin Zhong. Prompt cache: Modular attention reuse for low-latency inference. *Proceedings of Machine Learning and Systems*, 6:325–338, 2024.
- [10] Google. Context Caching. https://ai.google.dev/gemini-api/docs/caching?lang=python.
- [11] Ke Hong, Guohao Dai, Jiaming Xu, Qiuli Mao, Xiuhong Li, Jun Liu, Kangdi Chen, Hanyu Dong, and Yu Wang. Flashdecoding++: Faster large language model inference on gpus. *arXiv preprint arXiv:2311.01282*, 2023.
- [12] Cunchen Hu, Heyang Huang, Liangliang Xu, Xusheng Chen, Jiang Xu, Shuang Chen, Hao Feng, Chenxi Wang, Sa Wang, Yungang Bao, et al. Inference without interference: Disaggregate llm inference for mixed downstream workloads. *arXiv preprint arXiv:2401.11181*, 2024.
- [13] Berivan Isik, Hermann Kumbong, Wanyi Ning, Xiaozhe Yao, Sanmi Koyejo, and Ce Zhang. Gpt-zip: Deep compression of finetuned large language models. In *Workshop on Efficient Systems for Foundation Models@ ICML2023*, 2023.
- [14] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention. In *Proceedings of the 29th Symposium on Operating Systems Principles*, 2023.
- [15] Jiaqi Li, Mengmeng Wang, Zilong Zheng, and Muhan Zhang. Loogle: Can long-context language models understand long contexts? *arXiv preprint arXiv:2311.04939*, 2023.
- [16] Zhuohan Li, Eric Wallace, Sheng Shen, Kevin Lin, Kurt Keutzer, Dan Klein, and Joey Gonzalez. Train big, then compress: Rethinking model size for efficient training and inference of transformers. In *International Conference on machine learning*, 2020.
- [17] Bin Lin, Tao Peng, Chen Zhang, Minmin Sun, Lanbo Li, Hanyu Zhao, Wencong Xiao, Qi Xu, Xiafei Qiu, Shen Li, et al. Infinite-llm: Efficient llm service for long context with distattention and distributed kvcache. *arXiv preprint arXiv:2401.02669*, 2024.
- [18] Yuhan Liu, Hanchen Li, Kuntai Du, Jiayi Yao, Yihua Cheng, Yuyang Huang, Shan Lu, Michael Maire, Henry Hoffmann, Ari Holtzman, et al. Cachegen: Fast context loading for language model applications. *arXiv preprint arXiv:2310.07240*, 2023.
- [19] Lingxiao Ma, Zhiqiang Xie, Zhi Yang, Jilong Xue, Youshan Miao, Wei Cui, Wenxiang Hu, Fan Yang, Lintao Zhang, and Lidong Zhou. Rammer: Enabling holistic deep learning compiler optimizations with {rTasks}. In *14th USENIX Symposium on Operating Systems Design and Implementation (OSDI 20)*, 2020.
- [20] NVIDIA. NCCL. https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html.
- [21] NVIDIA. RDMA Verbs. https://docs.nvidia.com/networking/display/rdmaawareprogrammingv17/rdma+verbs+api.
- [22] NVIDIA. TensorRT-LLM. https://github.com/NVIDIA/TensorRT-LLM.
- [23] Pratyush Patel, Esha Choukse, Chaojie Zhang, Íñigo Goiri, Aashaka Shah, Saeed Maleki, and Ricardo Bianchini. Splitwise: Efficient generative llm inference using phase splitting. *arXiv preprint arXiv:2311.18677*, 2023.
- [24] Ramya Prabhu, Ajay Nayak, Jayashree Mohan, Ramachandran Ramjee, and Ashish Panwar. vattention: Dynamic memory management for serving llms without pagedattention. *arXiv preprint arXiv:2405.04437*, 2024.
- [25] Sharegpt teams. https://sharegpt.com/.
- [26] Ying Sheng, Lianmin Zheng, Binhang Yuan, Zhuohan Li, Max Ryabinin, Beidi Chen, Percy Liang, Christopher Ré, Ion Stoica, and Ce Zhang. Flexgen: High-throughput generative inference of large language models with a single gpu. In *International Conference on Machine Learning*, 2023.
- [27] Foteini Strati, Sara Mcallister, Amar Phanishayee, Jakub Tarnawski, and Ana Klimovic. Déjàvu: Kv-cache streaming for fast, fault-tolerant generative llm serving, 2024.
- [28] Xiaohui Wang, Ying Xiong, Yang Wei, Mingxuan Wang, and Lei Li. Lightseq: A high performance inference library for transformers. *arXiv preprint arXiv:2010.13887*, 2020.
- [29] Bingyang Wu, Shengyu Liu, Yinmin Zhong, Peng Sun, Xuanzhe Liu, and Xin Jin. Loongserve: Efficiently serving long-context large language models with elastic sequence parallelism. *arXiv preprint arXiv:2404.09526*, 2024.
- [30] Bingyang Wu, Yinmin Zhong, Zili Zhang, Gang Huang, Xuanzhe Liu, and Xin Jin. Fast distributed inference serving for large language models. *arXiv preprint arXiv:2305.05920*, 2023.
- [31] Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, and Song Han. Smoothquant: Accurate and efficient post-training quantization for large language models. In *International Conference on Machine Learning*, 2023.
- [32] Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William W Cohen, Ruslan Salakhutdinov, and Christopher D Manning. Hotpotqa: A dataset for diverse, explainable multi-hop question answering. *arXiv preprint arXiv:1809.09600*, 2018.
- [33] Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. React: Synergizing reasoning and acting in language models. *arXiv preprint arXiv:2210.03629*, 2022.
- [34] Zhewei Yao, Cheng Li, Xiaoxia Wu, Stephen Youn, and Yuxiong He. A comprehensive study on post-training quantization for large language models. *arXiv preprint arXiv:2303.08302*, 2023.
- [35] Zhewei Yao, Reza Yazdani Aminabadi, Minjia Zhang, Xiaoxia Wu, Conglong Li, and Yuxiong He. Zeroquant: Efficient and affordable post-training quantization for large-scale transformers. *Advances in Neural Information Processing Systems*, 2022.
- [36] Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. Orca: A distributed serving system for {Transformer-Based} generative models. In *16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22)*, 2022.
- [37] Lingfan Yu and Jinyang Li. Stateful large language model serving with pensieve. *arXiv preprint arXiv:2312.05516*, 2023.
- [38] Pai Zeng, Zhenyu Ning, Jieru Zhao, Weihao Cui, Mengwei Xu, Liwei Guo, Xusheng Chen, and Yizhou Shan. The cap principle for llm serving. *arXiv preprint arXiv:2405.11299*, 2024.
- [39] Yujia Zhai, Chengquan Jiang, Leyuan Wang, Xiaoying Jia, Shang Zhang, Zizhong Chen, Xin Liu, and Yibo Zhu. Bytetransformer: A high-performance transformer boosted for variable-length inputs. In *2023 IEEE International Parallel and Distributed Processing Symposium (IPDPS)*, 2023.
- [40] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Jeff Huang, Chuyue Sun, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E Gonzalez, et al. Efficiently programming large language models using sglang. *arXiv preprint arXiv:2312.07104*, 2023.
- [41] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. Distserve: Disaggregating prefill and decoding for goodput-optimized large language model serving, 2024.
- [42] Zixuan Zhou, Xuefei Ning, Ke Hong, Tianyu Fu, Jiaming Xu, Shiyao Li, Yuming Lou, Luning Wang, Zhihang Yuan, Xiuhong Li, et al. A survey on efficient inference for large language models. *arXiv preprint arXiv:2404.14294*, 2024.
