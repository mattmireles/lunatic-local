# Shared Context, Separate Engines: Stateful Streaming Inference for Multimodal LLMs on Edge SoCs

> **Paper metadata**
>
> - **Authors:** Yilong Li, Chengpo Yan, Yijing Zeng, Hanlei Wu, Mingjun Song, Suman Banerjee
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-10-26; revision 2026-11-18
> - **Identifier:** arXiv:2610.35309v5
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2610.35309v5)
> - **Ingest source:** `README/Papers/pdfs/shared-context-separate-engines-stateful-streaming-inference-for-multimodal-llms-on-edge-socs.pdf` ([PDF](https://arxiv.org/pdf/2610.35309v5))
> - **Source SHA-256:** `de848190ea02d092fab7c5b2588f9c9f766797cc733aecd6402d7d9d4e33ff14`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2610.35309v5) — panel captions for Figures 2, 7, 8, 9, 13, 18; HTML SHA-256 `892f8daac3dbefa371ffe14c2cc89f8ecbde5601dcd533e5e481cf9c2ab1664d`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — B · What can concurrent requests share without delaying active streams?
- [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md) — Measure interference when ingestion and generation share a device but not recurrent state.
- [Search brief](../Guides/.briefs/hybrid-inference-serving-find-papers-brief.md) — What can concurrent requests share without delaying active streams?
- [SiliconBench: Speed, Memory, and Fidelity for LLM Serving on Unified-Memory Desktops](./siliconbench-speed-memory-and-fidelity-for-llm-serving-on-unified-memory-desktops.md) — Check interference and retained state in unified-memory workloads.
- [Hibana: Fast Agentic Inference on Unified-Memory Devices](./hibana-fast-agentic-inference-on-unified-memory-devices.md) — Check interference and retained state in unified-memory workloads.
- **Papers:** [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](./splitwise-efficient-generative-llm-inference-using-phase-splitting.md) — cited in references (arXiv:2024.00019)
- **Papers:** [SGLang: Efficient Execution of Structured Language Model Programs](./sglang-efficient-execution-of-structured-language-model-programs.md) — cited in references (DOI 10.52202/079017-2000)

---

# Shared Context, Separate Engines: Stateful Streaming Inference for Multimodal LLMs on Edge SoCs

Yilong Li<sup>1</sup> Chengpo Yan<sup>1</sup> Yijing Zeng<sup>2</sup> Hanlei Wu<sup>3</sup> Mingjun Song<sup>1</sup> Suman Banerjee<sup>1</sup>

Code: https://github.com/jimmy-yilong-li/CrossInfer 

## Abstract

Streaming multimodal large language models (MLLMs) must take in new video frames while answering questions about what they have already seen. On an edge SoC, if one engine does both, ingestion and answering compete for its time while the other engines sit idle. To take over a query, another engine must first import or rebuild the accumulated history, because each runtime keeps it as KV state in its own format. CrossInfer lets one engine answer from history that another engine built. Each query reads the history as it stood when the query was asked, so one engine can keep ingesting while another answers. The CPU and GPU can also decode answers to different queries simultaneously. Phase-level state continuation lets an engine prefill a query, pass its KV state to another engine for decoding, and return to ingestion. State-Driven Execution Planning (SDEP) chooses where each query is prefilled and decoded, based on the state each engine holds and the work queued on it. Across M4 Max, RK3588, and QCS6490, CrossInfer outperforms running on a single engine, as llama.cpp and MLX do. On a live M4 Max stream, SDEP cuts p95 time to first token by 76%, and every query receives its first token within one second. Under backlog, it raises request throughput by up to 35%. For two concurrent video streams on RK3588, SDEP delivers 19.6% higher request throughput than a single engine and 27.2% more than running both engines in parallel without shared state. CrossInfer delivers up to 2.48× the throughput of the same engines run sequentially. Every answer matches sequential execution token for token. 

## 1 Introduction

Multimodal large language models (MLLMs) integrate images, audio, and text, allowing edge devices to answer questions about a video as it unfolds (Liu et al., 2023; 2024b; Li et al., 2025; Marafioti et al., 2025; Wang et al., 2024; Bai et al., 2025b;a; Qwen Team, 2026a). Streaming asks the device to do two things at once: add each new frame to the model’s history, and answer each query from that history without delay. An edge SoC has a CPU, a GPU, and an NPU for this work, yet when one of them does both, each task stalls the other while the rest of the chip sits idle. Another engine cannot simply step in, because the history lives as KV state inside the runtime of the engine that built it. 

Recent systems improve multimodal inference through heterogeneous execution and context reuse. NanoMind (Li et al., 2026) dynamically places model modules across processors and exchanges visual tokens between them. TriInfer (Dong et al., 2026) separates encoding, prefill, and decoding and reallocates resources across these stages. For streaming inputs, ReKV (Di et al., 2025) reuses video KV caches to separate video analysis from question answering, 

1University of Wisconsin–Madison. 2Meta. 3Carnegie Mellon University. 

while Stream2LLM (Bachkaniwala et al., 2026) overlaps context retrieval with prefill and adapts scheduling to arriving context. These systems leave open how to continue a stream’s language state across heterogeneous engines on one SoC while preserving each query’s history and sustaining ingestion. 

Running the CPU and GPU together can improve throughput, but contention for shared memory bandwidth can also make inference slower. Batch-one decoding is fastest on the M4 Max GPU but on the RK3588 CPU (Figure 3). On M4 Max, adding a second language engine raises throughput by up to 29% or reduces it by 45%, depending on the workload. Longer prefill reduces the gain there but increases it on RK3588 (Figure 8). Context reuse (Gim et al., 2024; Zheng et al., 2024) avoids recomputing history but retains it as backend-specific KV state and positional metadata. Importing or reconstructing this state on an idle engine can cost more than waiting for a busy engine that already holds it. Assigning an entire query to one engine also requires it to perform query prefill, even if its strength is decoding. 

We present CrossInfer, a system for stateful MLLM inference across edge accelerators (Figure 1). It separates logical history from engine-specific KV state so queries can change engines while keeping their histories fixed. _Stateful Streaming Generation_ retains and reuses video context across queries. The CPU and GPU share the work: one processes new video frames while the other generates answers from the accumulated history. _Concurrent Sequence Generation_ also lets the two engines answer different queries simultaneously, within or across video streams. They can divide the work within a query as well. Through phase-level state continuation, the GPU prefills the query and passes its KV state to the CPU for decoding, then resumes ingestion. Meanwhile, the NPU encodes incoming frames for the next context update. State-Driven Execution Planning (SDEP) selects the engines for ingestion, query prefill, and decoding, and determines how many queries each engine handles. 





_Figure 1._ Overview of CrossInfer. (a) **Stateful Streaming Generation:** One engine ingests new observations while another generates responses from published context, using state handoff. (b) **Concurrent Sequence Generation:** CPU and GPU execute ready requests in parallel, with SDEP selecting their execution paths. 




_Figure 2._ (a) On a live M4 Max stream, CrossInfer cuts p95 time to first token by 76% relative to GPU-only execution as in llama.cpp (Gerganov, 2023) and MLX (Hannun et al., 2023). Every first token arrives within one second. (b) Stateful Streaming Generation reaches up to 2.48× the throughput of the same engines run sequentially.

(a) M4 Max: p95 TTFT

(b) Throughput Speedup (x1)


We implement CrossInfer on M4 Max, RK3588, and QCS6490 (Section 4). On a live M4 Max stream, SDEP cuts p95 time to first token (TTFT) by 76% relative to GPU-only execution, and every first token arrives within one second. Under backlog, throughput exceeds the same baseline by up 

to 35% (Section 5.2). For the 27B Qwen3.6 and Qwen3.8 models (Qwen Team, 2026b;c), SDEP raises throughput by up to 17.5% over GPU-only execution. Cross-engine state sharing adds gains beyond context reuse. On two RK3588 streams, SDEP delivers 19.6% higher request throughput and 34.9% lower mean TTFT than a single engine, and 27.2% higher throughput than two engines without shared state. Importing KV on RK3588 reduces first-token latency by a factor of 4.6 compared with recomputing the prefix. Across nine RK3588 history/backlog settings, SDEP selects the faster engine each time (Figure 10). 

Stateful Streaming Generation yields 2.48× the throughput of the same engines run sequentially on M4 Max and 56.7% more on RK3588 (Figure 2). Concurrent Sequence Generation improves throughput over GPU-only on RK3588 by up to 52.0% in a concurrency sweep (Section 5.4). Both modes beat the best single engine by up to 37.2% for OneVision and FastVLM (Li et al., 2025; Vasu et al., 2025) on RK3588 and on QCS6490, which also encodes every frame on its NPU. Vision–language overlap adds up to 72.4% throughput across four Qwen3.5 models from 0.8B to 9B, relative to the same pipeline with overlap disabled. On M4 Max, CrossInfer delivers 29.6% higher throughput than GPUonly MLX (Hannun et al., 2023) on a 64-frame video (Table 5) and uses 23.6% less energy than llama.cpp (Gerganov, 2023) for a single Qwen2.5-VL-3B request. 

This paper makes three contributions: 

- **Cross-accelerator execution of stateful MLLM inference.** We unify stage overlap and request concurrency so engines can update a stream’s history while answering queries and serve ready requests in parallel within or across streams. 

- **Versioned state continuation.** Versioned context and explicit token and state interfaces let any language engine continue a stream’s history. Context handoff and phase-level state continuation preserve each query’s history binding and the computation completed before handoff. 



- **State-Driven Execution Planning.** SDEP chooses the ingestion engine using state location and execution costs, and selects query paths by predicted completion time. It adjusts how many queries each engine answers according to arrival rates and the time that handoff frees for ingestion. We show how stage costs and co-running interference, which differ across SoCs, determine which engines to combine. 

## 2 Background and Motivation

### 2.1 MLLM Inference on the Edge

Edge MLLMs often run on a single accelerator although modern SoCs offer several. GPU-only MLX, for example, keeps the M4 Max GPU 85–99% busy while the Apple Neural Engine (ANE) (Apple, 2022) sits idle (Table 5). Yet MLLM stages favor different engines: the fastest decode engine differs by SoC (Figure 3), and on RK3588 generating 32 tokens takes 568–903 ms across engines against 70 ms for CLIP (Radford et al., 2021) ViT-B/32 encoding on the NPU. Prior work separates LLM prefill and decoding (Patel et al., 2024; Zhong et al., 2024) or exploits heterogeneous processors (Xu et al., 2025; Xue et al., 2024; Chen et al., 2025), and NanoMind (Li et al., 2026) pairs a custom board with a commodity SoC for cross-accelerator MLLM inference. Shared memory (Apple, 2020) does not make one engine’s state usable by another: each runtime keeps its own buffers and KV-cache layout. 

Engines also interfere when they run together: co-running slows RK3588 CPU and Mali GPU (Arm, 2026d) decoding by 26% and 11% (Figure 8(c)). On QCS6490, co-running engines share about 16 GB/s of read bandwidth unevenly: with CPU and GPU active, the GPU keeps 13.3 GB/s while the CPU falls from 15.5 to 2.4 GB/s (Figure 3(c)). On Snapdragon 8 Gen 3 (Qualcomm Technologies, Inc., 2026e), HeteroInfer (Chen et al., 2025) reports that running the GPU and NPU together raises aggregate decoding bandwidth from 40–45 to about 60 GB/s, so bandwidth sharing is itself platform-specific. 

### 2.2 Streaming Applications

Streaming MLLMs expose parallelism that single-engine execution leaves unused. In online video understanding (Niu et al., 2025), new frames continuously extend the video context while queries refer to the history accumulated so far. On one engine, ingestion and generation compete for the same execution capacity, so each delays the other. Yet later frames could be encoded and ingested while an earlier query is answered. Ready queries can also run concurrently, whether they share a visual history or belong to separate streams. Exploiting this parallelism requires managing context that evolves throughout the session. Each answer must read a consistent version of the history, even as new frames arrive, while concurrent answers maintain independent generation state. Pausing ingestion sacrifices overlap, whereas copying the full history for each answer wastes memory. Execution on another engine requires importing compatible KV state or reconstructing it through prefill, so placement depends on context availability as well as engine load (Srivatsa et al., 2025). Requiring an engine to prefill its own queries delays decoding when another engine could prepare the same state faster. 




_Figure 3._ Stage latency for one image (ViT (Dosovitskiy et al., 2021)) and 32-token prefill and decode (log scale). (a) RK3588: CLIP ViT-B/32 and Qwen2.5-0.5B-Instruct (Yang et al., 2024b). (b) M4 Max: Qwen2.5-VL-3B (Q4_K_M), with Core ML (Apple Inc., 2026) vision on the ANE. (c) QCS6490 effective read throughput for 256 MiB inputs; the dashed line marks CPU-only throughput (Appendix F). 


## 3 Design

The engines of an edge SoC can cooperate on MLLM inference at three levels: assigning stages to suitable engines, running engines concurrently, and coordinating a stream’s state across engines. CrossInfer lets a query keep its bound history while its execution moves across engines. Versions and private answer branches separate stream updates from answering. State handoff preserves completed computation when another engine takes over after context ingestion or query prefill. SDEP uses engine costs and state availability to choose where each phase runs and distribute arriving queries among lanes. 



### 3.1 Execution Model

A stream supplies observations in temporal order, each an image or a group of video frames. Visual encoding produces embeddings for each observation. Context ingestion adds them to the stream history, query prefill processes a question on a private answer branch, and decoding extends that branch with answer tokens. Each completed history is published as a context version: we write _ft_ for the _t_ -th observation, _Ct_ for the version that ends with it, and _Qt_ for a query bound to _Ct_ . A _language lane_ is a runtime worker assigned to one engine. It keeps its own KV state and executes the prefill and decoding work assigned to it. A lane stays on one engine, but a query can continue on another lane at a supported handoff boundary. CrossInfer supports two modes (Figure 4). 

**Stateful Streaming Generation.** One lane ingests new observations and publishes each context version while another lane answers from a published version. In Figure 4(a), the GPU prefills _Qt_ on a private branch of _Ct_ and hands the branch to the CPU, which decodes while the GPU builds _Ct_ +1. 

**Concurrent Sequence Generation.** CPU and GPU lanes execute ready requests concurrently. Requests bound to the same published context reuse its history while maintaining private answer branches. In Figure 4(b), the CPU reuses _Ct_ locally while the GPU imports it, and each answers its own query. Requests within a stream may bind different versions, while separate streams maintain independent histories. Each lane can batch requests, while CrossInfer chooses the engines and state location for each request. Both modes can operate in one serving session, and phase-level state continuation can split a query’s prefill and decoding across lanes in either mode (Section 3.3). 

**Inter-stage overlap.** NPU visual encoding overlaps language execution in both modes. Once a visual payload is published, the NPU encodes later observations while the language lanes consume completed inputs. Steady-state throughput follows the slower of the visual and language paths when they co-run. Offloading vision frees the GPU for language execution. Successive single-image requests can also be pipelined across language lanes: one prefills the next request while another decodes the current one. 

### 3.2 Versioned Context and Answer Branches

A context version identifies the history available to a query. Publishing _Ct_ marks that history as complete and makes it available to queries bound to that version. By default, a query binds to the context version for the most recent observation that arrived before the query. If that observation, _ft_ , is still being ingested, the query waits for _Ct_ to be published. 


Before query prefill, CrossInfer creates a private answer branch rooted at _Ct_ . Query prefill and decoding extend this branch, while new observations extend the ingestion root to _Ct_ +1. Publishing a newer version makes it available to later queries without changing an active answer’s bound prefix or token positions. CrossInfer retains state while an answer or handoff still uses it. Versioning lets ingestion proceed without locking the shared history for the duration of an answer or copying it in full for each response. When an application feeds an answer back as input, CrossInfer adds it to a later context version before running queries that depend on that answer. Each answer matches a sequential execution that ingests its bound history in order and decodes the query on the same engines with the same model and decoding settings. Section 5 uses this execution as the sequential reference. 

### 3.3 Cross-Engine State Continuation

**Continuation boundaries.** A context handoff transfers the KV state and positions of a published history, leaving the receiver to prefill and answer the query on a private branch. _Phase-level state continuation_ transfers that branch after query prefill, so the receiver proceeds directly to generation. On M4 Max, Metal (Apple, 2026b) sends the branch’s KV state, positions, and final prefill logits to the CPU, which samples the first answer token and continues decoding without repeating prefill. Metal can then resume ingestion while the CPU finishes the answer. 

Keeping query prefill on the faster source lets a receiver with slow prefill spend its time decoding. A handoff after query prefill moves less work off the source than a context handoff, but lets the receiver finish answers sooner and accept more queries. SDEP considers both effects when choosing a path. 

**State interface.** To obtain the history needed for query prefill, a lane uses the state interface for reuse, import, or reconstruction. Reuse forks state the lane already holds, sharing computed history while each answer advances its own suffix. Reuse requires a matching prefix, token positions, model configuration, and representation. Import transfers compatible KV state and positional metadata from another backend, as in Figure 4(b), at a cost that grows with the history. When compatible state is unavailable, reconstruction prefills retained visual embeddings and text without rerunning vision, so every language engine can continue the stream. SDEP compares the preparation paths available for the same bound history. 

For hybrid models such as Qwen3.5 (Qwen Team, 2026a), a response forks from its bound context version, sharing its attention KV prefix but keeping its own recurrent state, which cannot be cut back to a shorter prefix (Pan et al., 2025). Each response holds its bound prefix until completion and owns its generated suffix. 





_Figure 4._ Execution modes in CrossInfer. (a) After GPU query prefill, the CPU decodes _Qt_ while the GPU builds _Ct_ +1. (b) Two lanes answer different queries over _Ct_ : the CPU reuses it in place and the GPU imports it. 


**Token interface.** Visual tokens cross runtimes at the projector or merger output, together with model-specific metadata (Liu et al., 2024a; Li et al., 2025; Wang et al., 2024; Bai et al., 2025b). CrossInfer uses the Token-Aware Buffer Manager (TABM) (Li et al., 2026) to hand these tokens to multiple language consumers through shared descriptors. Each consumer binds the payload in place or copies it into storage its runtime accepts. The retained visual payload also supplies the inputs for context reconstruction. A TABM slot is shared by its consumers and is released after all of them and any dependent reconstruction finish. Admission bounds requests in flight, outstanding context updates per stream, and retained state per lane, and a full token buffer pauses visual production. Appendix E describes failure handling. 

### 3.4 State-Driven Execution Planning

SDEP compares predicted completion times to choose where each query phase runs. It also sets how many queries each lane answers. Where ingestion runs determines where the next context version can be reused, while the query’s path determines the answering work left on the ingestion lane. SDEP places ingestion on the engine with the lower projected load from preparing the next version and serving the observed query workload. SDEP makes these decisions at backend submission and completion boundaries. 

For a query _r_ whose bound context has been published, SDEP estimates its completion time on a single lane _ℓ_ as 

$$T(\ell, r) = W_\ell + P_\ell(r) + S_\ell(r),$$

where _Wℓ_ is the remaining time of running and queued work, _Pℓ_ ( _r_ ) is the time to prepare the bound context on _ℓ_ through the cheapest available path (zero if it is already retained), and _Sℓ_ ( _r_ ) is the time to prefill the query and generate the answer. Completion-time dispatch selects the path predicted to finish first. A busy lane wins when its reuse or service-time advantage outweighs the queueing delay. SDEP uses moving averages of co-running service times to account for interference, including that from NPU vision. For a split path, query prefill precedes state transfer, and decoding starts when both the imported branch and the destination lane are ready. Both queues and the transfer time enter the estimate through these dependencies, along with each phase’s service cost. 


For live streams, SDEP also adjusts how much answering work stays on the ingestion lane. When its predicted ingestion and answering time exceeds the budget between query arrivals, SDEP shifts eligible queries to an idle secondary lane. This _rate-aware capacity_ adjustment counts the time saved on the ingestion lane after subtracting the export cost. In Figure 4(a), query prefill stays on the GPU while decoding moves to the CPU (Appendix I). Section 5.6 evaluates these choices, and Appendix G.4 describes execution with retained context replicas. 

### 3.5 Backend Realization

Backend support determines which continuation paths SDEP can use and how much state preparation they require. On M4 Max, the ANE or GPU encodes vision. The CPU and Metal backends of ggml support state continuation in both directions. CPU-to-GPU handoff uses faster Metal decoding when CPU ingestion keeps pace with incoming observations. In the other direction, Metal can hand the CPU a built context or a prefilled answer branch, combining fast GPU prefill with additional CPU decoding capacity. The two language backends share a KV representation, so state transfer requires no layout conversion. Synchronization and compatible buffer bindings make the transferred state available to the receiver. For context reuse, the CPU forks a branch at the bound version’s exact prefix length. 


Metal keeps a separate ingestion root and prefills queries on private answer branches. 

On RK3588 and QCS6490, the NPU encodes vision and the CPU and GPU form the two language lanes. GPU-to-CPU state continuation lets the GPU extend a stream’s history while the CPU answers from its bound version. Ready queries can also execute concurrently on both lanes. MNN exports the GPU state and imports it into the CPU lane. Subsequent GPU updates leave the receiver’s bound prefix unchanged. On RK3588, SDEP also selects the ingestion engine at runtime, allowing either lane to build the context for subsequent queries. Appendix B gives the backend details. 

## 4 Implementation and Experimental Setup

**Backend integration.** We implement CrossInfer on Apple M4 Max (Apple, 2024), Rockchip RK3588 (Rockchip Electronics Co., Ltd., 2025), and Qualcomm QCS6490 (Qualcomm Technologies, Inc., 2025). NPU inference uses Core ML or our compiled ANE backend (Appendix A) on M4 Max, RKNN/RKNPU2 (Rockchip, 2026) on RK3588, and QNN (Qualcomm Technologies, Inc., 2026a) on QCS6490. On M4 Max, ggml (ggml-org, 2026) runs language inference on the CPU and, through Metal, on the GPU, and MLX (Hannun et al., 2023) encodes vision on the GPU. MNN (Jiang et al., 2020) runs CPU and OpenCL (The Khronos Group, 2026) GPU inference on RK3588 and QCS6490. 

**Multimodal LLMs.** Our primary model is _Qwen2.5-VL-3B-Instruct_ (Bai et al., 2025b). We also evaluate _LLaVA-OneVision_ (OneVision) (Li et al., 2025), _FastVLM_ (Vasu et al., 2025), _Qwen3.5_ (Qwen Team, 2026a), and two 27B models, _Qwen3.6_ and _Qwen3.8_ (Qwen Team, 2026b;c). Appendix B gives hardware specifications, model sizes, and the models used on each platform. 

## 5 Evaluation

We evaluate whether CrossInfer outperforms the strongest single-engine baselines, how state sharing contributes to these gains, and why SDEP must account for differences across architectures and workloads. 

### 5.1 Methodology

**Baselines and metrics.** On M4 Max, the external GPU baselines are MLX (Hannun et al., 2023) and llama.cpp (Gerganov, 2023). Single-lane runs of CrossInfer on the same backends measure the benefit of a second engine; ablations isolate context reuse, overlap, state continuation, and SDEP. Video-MME (Fu et al., 2025) provides multi-frame video inputs, and we replay the timestamped online-video queries of OVO-Bench (Niu et al., 2025) as live streams. _Time to first token_ (TTFT) measures the time from request arrival to the first emitted token, including queueing and all processing. We measure throughput from the first arrival to the last completion. End-to-end (E2E) throughput counts generated tokens per second across all lanes. Request and frame throughput count completed requests and processed frames per second, respectively. Measurements start after model loading, compilation, and backend initialization, and each stage is timed until its output is ready. Appendix B gives run counts, generation caps, and statistics. 

### 5.2 End-to-End Performance

**State-Driven Execution Planning.** For a 32-frame, 1-fps Qwen2.5-VL-3B stream with 128-token answers on M4 Max, SDEP cuts p95 TTFT by 76%, from 3.56 to 0.86 s, relative to GPU-only execution with context reuse. Mean TTFT falls by 67%, from 1.61 to 0.53 s, and every query receives its first token within one second. The p95 full-answer latency falls by 20.0%, and request throughput rises by 9.3%. Under backlog, SDEP raises request throughput by up to 35% over GPU-only (Figure 9; Appendix I). For the 27B hybrid Qwen3.6 and Qwen3.8 models (Qwen Team, 2026b;c) on an eight-frame, eight-query backlog, SDEP raises request throughput by up to 17.5% over GPU-only execution with context reuse. Mean TTFT falls by up to 22.8%. On two concurrent eight-frame RK3588 streams with NPU visual encoding, SDEP coordinates both execution modes to outperform the best single lane with context reuse by 19.6% in request throughput. Mean and p95 TTFT fall by 34.9% and 36.4%, respectively (Figure 10(c,d)). Against Naive Parallelism, which runs both lanes without shared state, the throughput gain reaches 27.2% (Appendix G.10). 

**Single requests.** For a single Qwen2.5-VL-3B request on M4 Max, CrossInfer uses 23.6% less CPU, GPU, and ANE energy than llama.cpp (Appendix B). It reaches the first token in 227 ms, versus 244 ms for MLX and 255 ms for llama.cpp, and delivers up to 14.9% higher E2E throughput (Figure 5). Combining text and visual prefill into one pass cuts prefill latency by up to 28.5% and TTFT by up to 14.2% over three separate prefills, as in llama.cpp (Appendix B). 

**Multi-frame inputs.** CrossInfer pipelines ANE visual encoding with GPU language execution, reaching 29.6% higher throughput than GPU-only MLX on 64-frame VideoMME inputs (Appendix C, Table 5). 

**Inter-stage overlap.** For FastVLM-1.5B, CrossInfer delivers up to 23% higher request throughput and 22% lower mean TTFT than GPU-only MLX. Overlap alone adds 32.0% throughput over the same path run sequentially. At both answer lengths, CrossInfer also outperforms GPU-only ggml with 10% less peak resident memory (Table 1(a)). On a 64-frame stream at 1 fps, CrossInfer lowers mean TTFT to 245 ms, 11.7% below GPU-only ggml and 19.1% below GPU-only MLX (Table 1(b)). 





_Figure 5._ Single-request performance of FP16 Qwen2.5-VL-3B on M4 Max. 

_Table 1._ FastVLM-1.5B on Apple M4 Max with context reuse. Sequential is CrossInfer’s path without overlap. In (b), all four configurations serve 0.126 req/s. Bold marks better latency and throughput. 

**(a) FastVLM-1.5B stream**

| Configuration | req/s (SD) ↑ | TTFT (ms) ↓ | RSS (GiB) |
|---|---|---|---|
| *32 tokens per answer* | | | |
| GPU-only ggml | 3.2780 (0.0149) | 1294 | 2.039 |
| GPU-only MLX | 3.3322 (0.0123) | 1273 | 1.289 |
| Sequential | 3.1044 (0.0269) | 1305 | 1.780 |
| CrossInfer | **4.0976** (0.0365) | **994** | 1.826 |
| *128 tokens per answer* | | | |
| GPU-only ggml | 1.3821 (0.0069) | 2757 | 2.052 |
| GPU-only MLX | 1.4347 (0.0058) | 2647 | 1.285 |
| Sequential | 1.3394 (0.0057) | 2787 | 1.842 |
| CrossInfer | **1.5059** (0.0065) | **2458** | 1.841 |

**(b) FastVLM-1.5B, 64 frames at 1 fps**

| Configuration | GPU ggml | GPU MLX | Sequential | CrossInfer |
|---|---|---|---|---|
| TTFT (ms) ↓ | 277 | 302 | 300 | **245** |




For short answers, visual processing takes a larger share of request time, so overlap yields larger gains. Across four Qwen3.5 models from 0.8B to 9B, throughput gains from overlap reach 72.4% for 32-token answers and 23.9% for 128-token answers over the same pipeline with overlap disabled. Session times predicted before the 64-token runs, by interpolating phase costs and replaying pipeline dependencies, were all within 1.3% of measurement (Appendix C). Encoding later requests on the ANE while Metal generates raises two-stream throughput by 25.7%, or 29.1% with more streams, and lowers median TTFT from 1.75 to 1.45 s (Figure 7(a,b)). On a 16-frame Qwen2.5-VL-3B stream, descriptor handoff with overlap delivers 1.83× the frame throughput of sequential split execution with byte transfer (Appendix C). 




_Figure 6._ Stateful Streaming Generation on RK3588. A–D: neither reuse nor overlap, overlap only, reuse only, and both (CrossInfer). Error bars show SD; triangles mark context readiness. 


### 5.3 Stateful Streaming Generation

Context reuse avoids rebuilding history, while ingestion overlap lets the next context update proceed during an answer. We isolate these effects with fixed roles: the CPU ingests frames and the GPU answers on M4 Max, with the roles reversed on RK3588 (Figure 6(b)). CrossInfer delivers 2.48× the request throughput and 70.8% lower mean TTFT on M4 Max than the same engines run sequentially without context reuse (Appendix G.1). Against the same baseline on an eight-frame, four-query RK3588 stream, throughput rises by 56.7% and mean TTFT falls by 47.7% (Figure 6(a)). Against single-engine execution with context reuse, CrossInfer also raises request throughput by 7.9% over GPU-only on M4 Max, and by 11.6% and 37.2% over CPU-only and GPU-only on RK3588. 

With context reuse in both runs, ingestion overlap adds 12.2% throughput on M4 Max and 15.6% on RK3588. Reusing the visual embeddings and shared prefix across four queries delivers 2.34× the throughput of recomputing the prefix on M4 Max and 2.79× on RK3588 (Appendix G). For larger MLLMs on the RK3588 CPU, the gains reach 2.89× for Qwen2.5-VL-3B and 1.90× for OneVision-7B, whose later queries start answering in about 1 s. 

With GPU ingestion and CPU answering, this mode outperforms the best single lane for every model on RK3588 and QCS6490, by up to 22.4% (Figure 8(d)). The gain over GPU-only execution with context reuse reaches 59.4% on QCS6490. For OneVision-7B, ingestion overlap cuts the second query’s TTFT by 11.0 s versus CPU-only execution. On QCS6490, ingestion overlap adds 20.8–24.3% throughput over the same engines run sequentially with context reuse (Appendices G.7 and G.8). 



### 5.4 Concurrent Sequence Generation

On RK3588, the CPU and GPU lanes deliver 36.3% higher request throughput than GPU-only at eight concurrent streams and cut p95 latency by 27.8% (Figure 7(c,d); Appendix G.5). In a concurrency sweep from two to sixteen streams, the throughput gain reaches 52.0%. With four simultaneous requests, throughput exceeds the best single lane by 27.4% for OneVision-7B and 37.2% for FastVLM-0.5B on RK3588, and by 14.4–17.2% for all three models on QCS6490 with on-device vision (Figure 8(d)). 




_Figure 7._ (a,b) M4 Max overlaps ANE vision with one Metal language lane; dashed lines mark the same path serving one request at a time. (c,d) Concurrent Sequence Generation on RK3588 versus GPU-only at eight streams; error bars show SD.

(a) M4 Max: throughput

(b) M4 Max: median TTFT

(c) RK3588: throughput

(d) RK3588: p95 latency

### 5.5 When Two Language Lanes Improve Throughput

Whether a second language lane improves throughput depends on the relative cost of prefill and decoding. M4 Max and RK3588 show opposite trends. On M4 Max, adding the CPU lane improves throughput in six of nine configurations, by up to 29.3% with short prefill and moderate generation, but reduces it by 44.8% at 1024 prefill tokens and eight output tokens (Figure 8). For Qwen2.5-VL-3B, Metal prefills 8.0× faster than the CPU but decodes only 1.7× faster. With the 1024-token history already retained, the CPU’s decoding contribution offsets Metal’s co-running slowdown, raising aggregate throughput by 33.9% over Metal alone. This rate is within 2.3% of the pre-run prediction (Figure 8(c); Appendix H). On RK3588, where the lanes run at closer rates, gains grow with prefill length and shrink as longer generation increases shared-memory contention through repeated weight reads. With 256 generated tokens, adding the GPU lane raises decode throughput to 73.3 tok/s, 30% above the faster CPU lane’s 56.4 tok/s (Figure 11(a)). Which lane is faster also depends on the model (Appendix G.7). 




_Figure 8._ (a,b,d) Gains over the best single lane. (c) Slowdowns and the M4 Max prediction. (d) RK3588 uses precomputed visual embeddings; QCS6490 includes on-device vision.

(a) M4 Max: CPU + Metal GPU

(b) RK3588: CPU + Mali GPU

(d) Two modes across models


### 5.6 State-Driven Execution Planning

On the live M4 Max stream, dispatch by predicted completion time sends queries to the CPU using Metal-built context, lowering p95 TTFT from 3.56 to 2.34 s. Rate-aware capacity then adjusts the CPU’s share of queries, reducing p95 TTFT to 1.21 s. Phase-level state continuation lets Metal prefill queries assigned to the CPU, freeing the CPU to spend its answering time decoding. This reduces p95 TTFT by a further 28.9%, to 0.86 s, and mean TTFT by 10.6% (Figure 9(a)). Under backlog, SDEP uses context handoff to let the CPU answer from its bound version while ingestion advances, reaching 2.078 req/s versus 1.534 req/s with GPU-only execution (Figure 9(b)). 





_Figure 9._ SDEP mechanisms added cumulatively on M4 Max, with context reuse. Whiskers show SD.

(a) Live-stream latency


On RK3588, SDEP selects the faster lane in all nine history/backlog settings (Figure 10(a,b)). Longer histories increase the value of reuse, but a longer queue can make the idle GPU faster. At eight frames, waiting for CPU reuse cuts query completion time by 72.7% over using the idle GPU under a short backlog. Under a long backlog, the choice reverses: using the GPU cuts completion time by 31.6% over waiting for the CPU. On two QCS6490 streams, SDEP raises request throughput by 43.7% over prioritizing context reuse and 7.3% over prioritizing idle lanes (Appendix G.6). It reduces mean TTFT by 9.0% relative to CPU-only with context reuse, or by 17.9% under sparse arrivals. 

### 5.7 Mechanism Analysis

On RK3588, importing GPU context instead of recomputing the prefix cuts first-token latency for CPU answers by a factor of 4.6, from 1482 to 319 ms, and serves three queries 2.90× faster (Figure 11(c); Appendix G.9). Reconstructing upcoming contexts on the GPU while the CPU answers cuts a later query’s time to first token by 41.0% relative to CPU-only execution (Appendix G.4). On M4 Max, descriptor handoff of visual tokens avoids serialization and copying, cutting the transport round trip by a factor of 12.1 and delivering 3.3× the frame throughput under backlog (Appendix D), while on RK3588, mapping buffers instead of copying them cuts the round trip by 30% (Figure 11(b)). 







_Figure 10._ SDEP on RK3588. (a) Colors mark the faster fixed policy; circles mark SDEP choices. (b) S/M/L denote short/medium/long backlogs. (c,d) Two concurrent streams; error bars show SD. 




_Figure 11._ RK3588 mechanisms. (a) CPU/GPU decoding of Qwen2.5-0.5B (Yang et al., 2024b). (b) Buffer mapping versus copying. (c) OneVision-0.5B preparation and query time with GPU KV import versus CPU replay. 

### 5.8 Output Equivalence and Accuracy

Across all three platforms, concurrent and overlapped runs match their sequential references in output tokens and first-step logits for every answer, including all 96 M4 Max answers using phase-level state continuation (Appendix I). Sequential and overlapped runs of OneVision-7B and FastVLM-0.5B also produce bit-identical per-layer K/V tensors (Appendix G). CPU-to-Metal handoff matches CPU-local accuracy at 75.0% on M4 Max, while GPU-to-CPU handoff achieves comparable accuracy for all three models on QCS6490 (Table 2). 


_Table 2._ Task accuracy (%) after state handoff on 200 single-frame OVO queries per model, with 4-bit language weights. (a) Qwen2.5-VL-3B on M4 Max. (b) QCS6490.

**(a) M4 Max: CPU-to-Metal handoff**

| | CPU local | Metal local | CPU→Metal |
|---|---|---|---|
| Accuracy (%) | 75.0 | 74.5 | **75.0** |

**(b) QCS6490: GPU-to-CPU handoff**

| Model | CPU local | GPU→CPU |
|---|---|---|
| OneVision-0.5B | 47.0 | 50.5 |
| FastVLM-0.5B | 69.5 | 70.5 |
| FastVLM-1.5B | 74.0 | 72.5 |




## 6 Related Work

### 6.1 Heterogeneous On-Device Inference

NanoMind (Li et al., 2026) decomposes multimodal inference into modules placed across processors and connects them through TABM, and Phase Matters (Murthy et al., 2026) characterizes heterogeneous MLLM pipeline configurations on a mobile SoC. llm.npu (Xu et al., 2025), PowerInfer-2 (Xue et al., 2024), HeteroInfer (Chen et al., 2025), HeteroMosaic (Jun et al., 2026), and pipelined sharding (Ukarande et al., 2026) split LLM and MLLM inference across CPUs, GPUs, and NPUs, while Agent.xpu (Wei et al., 2025) schedules concurrent agentic workloads and CORE (Zhang et al., 2026c) coordinates CPU, GPU, and memory frequencies. Core ML (Apple Inc., 2026) and ExecuTorch (Nachin et al., 2026) map one model’s operations onto several backends within one framework. CrossInfer coordinates context updates and query branches throughout a serving session, carrying visual tokens and language state between engines and continuing queries across prefill and decoding. 

### 6.2 Prefill–Decode Scheduling and Disaggregation

Orca (Yu et al., 2022) introduces iteration-level request scheduling, while vLLM (Kwon et al., 2023) uses PagedAttention for memory-efficient request batching. DistServe (Zhong et al., 2024) and Splitwise (Patel et al., 2024) separate prefill and decoding across GPUs or machines in serving clusters; Encode–Prefill–Decode (EPD) (Singh et al., 2025) and TriInfer (Dong et al., 2026) also disaggregate multimodal encoding. Sarathi-Serve (Agrawal et al., 2024) and NanoFlow (Zhu et al., 2025) chunk or overlap work within and across stages, and Stream2LLM (Bachkaniwala et al., 2026) overlaps prefill with streaming context 

retrieval. Preble (Srivatsa et al., 2025) balances KV reuse and load in distributed serving, and performance models choose CPU–GPU policies per phase (Na et al., 2025) or predict co-running slowdowns on edge devices (Huang et al., 2025). Within one SoC, SDEP decides per query whether to split prefill and decoding, transferring the answer branch through unified memory while preserving its bound context version. 

### 6.3 Context Reuse and State Transfer

Prompt Cache (Gim et al., 2024) and SGLang (Zheng et al., 2024) reuse attention states and KV prefixes across requests, while LMCache (Cheng et al., 2025) and SuperInfer (Yu et al., 2026b) move KV between engines or between GPU and CPU memory. On devices, SparKV (Liu et al., 2026) overlaps cloud-to-device KV loading with local recomputation. Dynamic Flow, Static Graph (Huang et al., 2026) maps prefix and non-prefix reuse onto statically compiled mobile NPU graphs. mzCache (Yu et al., 2026a) restores evicted weights and KV through shared CPU–GPU buffers while GPU inference proceeds. CrossInfer reuses context across backends with different KV representations, importing compatible state or reconstructing the context from retained visual embeddings and text. Each answer branch retains its bound history while ingestion advances the stream. 

### 6.4 Streaming Video Understanding

VLMCache (Zhang et al., 2026b) reuses visual computation across frames to reduce on-device prefill cost, and ReKV (Di et al., 2025) decouples video processing from question answering through video KV caches. InfiniPot-V (Kim et al., 2025), StreamingVLM (Xu et al., 2026), and V-Rex (Kim et al., 2026) keep the growing video KV cache within budget by compression, by retaining attention sinks and recent tokens, or by dynamic retrieval on a dedicated accelerator. Speak While Watching (Lin et al., 2026), Think While Watching (Wang et al., 2026), and Think-as-You-See (Zhang et al., 2026a) support concurrent visual ingestion and generation through changes to positional encoding, attention, and state management. CrossInfer runs ingestion and generation on separate engines with the model unchanged, binding each response to a published version. 

## 7 Conclusion

CrossInfer makes engine roles a runtime choice for stateful MLLM inference. Versioned state continuation lets engines take over after context ingestion or query prefill. For the same workload, a second language engine can raise throughput on one SoC and lower it on another. Its benefit depends on the work it takes over, the state it needs, and the interference it introduces. SDEP uses these costs and arrival rates to decide where each query phase runs and how many queries each engine answers, coordinating ongoing ingestion and answering. 



## References

- Agrawal, A., Kedia, N., Panwar, A., Mohan, J., Kwatra, N., Gulavani, B., Tumanov, A., and Ramjee, R. Taming throughput-latency tradeoff in LLM inference with Sarathi-Serve. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , pp. 117– 134, Santa Clara, CA, 2024. USENIX Association. URL https://www.usenix.org/conference/osdi24/presentation/agrawal. 

- Alayrac, J.-B., Donahue, J., Luc, P., Miech, A., Barr, I., Hasson, Y., Lenc, K., Mensch, A., Millican, K., Reynolds, M., Ring, R., Rutherford, E., Cabi, S., Han, T., Gong, Z., Samangooei, S., Monteiro, M., Menick, J. L., Borgeaud, S., Brock, A., Nematzadeh, A., Sharifzadeh, S., Binkowski,´ M., Barreira, R., Vinyals, O., Zisserman, A., and Simonyan, K. Flamingo: a visual language model for few-shot learning. In _Advances in Neural Information Processing Systems_ , volume 35, 2022. URL https://papers.nips.cc/paper_files/paper/2022/hash/960a172bc7fbf0177ccccbb411a7d800-Abstract-Conference.html. 

- Apple. Apple unleashes M1, November 2020. URL https://www.apple.com/newsroom/2020/11/apple-unleashes-m1/. Apple Newsroom, accessed October 10, 2026. 

- Apple. Deploying transformers on the Apple Neural Engine, 2022. URL https://machinelearning.apple.com/research/neural-engine-transformers. Apple Machine Learning Research. Accessed: 2026-04-02. 

- Apple. Apple introduces M4 Pro and M4 Max, October 2024. URL https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/. Apple Newsroom, accessed April 1, 2026. 

- Apple. Mac Studio (2025) – Tech Specs, 2025. URL https://support.apple.com/en-us/122211. Apple Support, accessed October 11, 2026. 

- Apple. IOSurface, 2026a. URL https://developer.apple.com/documentation/iosurface. Apple Developer Documentation, accessed October 10, 2026. 

- Apple. Metal overview, 2026b. URL https://developer.apple.com/metal/. Apple Developer Documentation, accessed October 10, 2026. 

- Apple. Model Intermediate Language, 2026c. URL https://apple.github.io/coremltools/docs-guides/source/model-intermediate-language.html. Core ML Tools documentation, accessed October 10, 2026. 

- Apple. powermetrics(1), 2026d. macOS 26.2 manual page, accessed October 26, 2026. 

- Apple Inc. Core ML. https://developer.apple.com/documentation/coreml, 2026. Apple Developer Documentation, accessed March 28, 2026. 

- Arm. Cortex-A55, 2026a. URL https://www.arm.com/products/silicon-ip-cpu/cortex-a/cortex-a55. Official product page, accessed October 11, 2026. 

- Arm. Cortex-A76, 2026b. URL https://www.arm.com/products/silicon-ip-cpu/cortex-a/cortex-a76. Official product page, accessed October 11, 2026. 

- Arm. Cortex-A78, 2026c. URL https://www.arm.com/products/silicon-ip-cpu/cortex-a/cortex-a78. Official product page, accessed October 11, 2026. 

- Arm. Mali-G610, 2026d. URL https://www.arm.com/products/silicon-ip-multimedia/gpu/mali-g610. Official product page, accessed October 11, 2026. 

- Bachkaniwala, R., Luo, C., So, R., Mahajan, D., and Rong, K. Stream2LLM: Overlap context streaming and prefill for reduced time-to-first-token. In _Proceedings of Machine Learning and Systems_ , volume 8, pp. 2201–2217. MLSys, 2026. URL https://proceedings.mlsys.org/paper_files/paper/2026/hash/3b3889d313ba9476c12c2d77ea66b24f-Abstract-Conference.html. 

- Bai, S., Cai, Y., Chen, R., Chen, K., Chen, X., Cheng, Z., Deng, L., Ding, W., Gao, C., Ge, C., Ge, W., Guo, Z., Huang, Q., Huang, J., Huang, F., Hui, B., Jiang, S., Li, Z., Li, M., Li, M., Li, K., Lin, Z., Lin, J., Liu, X., Liu, J., Liu, C., Liu, Y., Liu, D., Liu, S., Lu, D., Luo, R., Lv, C., Men, R., Meng, L., Ren, X., Ren, X., Song, S., Sun, Y., Tang, J., Tu, J., Wan, J., Wang, P., Wang, P., Wang, Q., Wang, Y., Xie, T., Xu, Y., Xu, H., Xu, J., Yang, Z., Yang, M., Yang, J., Yang, A., Yu, B., Zhang, F., Zhang, H., Zhang, X., Zheng, B., Zhong, H., Zhou, J., Zhou, F., Zhou, J., Zhu, Y., and Zhu, K. Qwen3-VL technical report, 2025a. URL https://arxiv.org/abs/2511.21631v2. 

- Bai, S., Chen, K., Liu, X., Wang, J., Ge, W., Song, S., Dang, K., Wang, P., Wang, S., Tang, J., Zhong, H., Zhu, Y., Yang, M., Li, Z., Wan, J., Wang, P., Ding, W., Fu, Z., Xu, Y., Ye, J., Zhang, X., Xie, T., Cheng, Z., Zhang, H., Yang, Z., Xu, H., and Lin, J. Qwen2.5-VL technical report, 2025b. URL https://arxiv.org/abs/2502.13923v1. 



- Chen, L., Feng, D., Feng, E., Wang, Y., Zhao, R., Xia, Y., Xu, P., and Chen, H. Characterizing mobile SoC for accelerating heterogeneous LLM inference. In _Proceedings of the ACM SIGOPS 31st Symposium on Operating Systems Principles_ , pp. 359–374, New York, NY, USA, 2025. Association for Computing Machinery. doi: 10.1145/3731569.3764808. 

- Cheng, Y., Liu, Y., Yao, J., An, Y., Chen, X., Feng, S., Huang, Y., Shen, S., Du, K., and Jiang, J. LMCache: An efficient KV cache layer for enterprise-scale LLM inference, 2025. URL https://arxiv.org/abs/2510.09665. 

- Di, S., Yu, Z., Zhang, G., Li, H., Zhong, T., Cheng, H., Li, B., He, W., Shu, F., and Jiang, H. Streaming video question-answering with in-context video KV-cache retrieval. In _The Thirteenth International Conference on Learning Representations_ , pp. 42115–42127, 2025. URL https://proceedings.iclr.cc/paper_files/paper/2025/hash/67a9b444cbcd647572c88194619f72d5-Abstract-Conference.html. 

- Dong, X., Liu, T., Zeng, Y., Huang, W., Zhao, X., Wu, S., Liu, L., Liu, Y., Wu, Y., Yang, H., Zhang, K., and Li, J. TriInfer: Hybrid EPD disaggregation for efficient multimodal large language model inference. In _Proceedings of Machine Learning and Systems_ , volume 8, pp. 1670– 1684. MLSys, 2026. URL https://proceedings.mlsys.org/paper_files/paper/2026/hash/f068c65585985c25c17f221390774ec7-Abstract-Conference.html. 

- Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., and Houlsby, N. An image is worth 16x16 words: Transformers for image recognition at scale. In _International Conference on Learning Representations_ , 2021. URL https://arxiv.org/abs/2010.11929. 

- Fu, C., Dai, Y., Luo, Y., Li, L., Ren, S., Zhang, R., Wang, Z., Zhou, C., Shen, Y., Zhang, M., Chen, P., Li, Y., Lin, S., Zhao, S., Li, K., Xu, T., Zheng, X., Chen, E., Shan, C., He, R., and Sun, X. Video-MME: The first-ever comprehensive evaluation benchmark of multi-modal LLMs in video analysis. In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_ , pp. 24108–24118, 2025. URL https://openaccess.thecvf.com/content/CVPR2025/html/Fu_Video-MME_The_First-Ever_Comprehensive_Evaluation_Benchmark_of_Multi-modal_LLMs_in_CVPR_2025_paper.html. 


- Gerganov, G. llama.cpp, 2023. URL https://github.com/ggml-org/llama.cpp. 

- ggml-org. ggml: Tensor library for machine learning, 2026. URL https://github.com/ggml-org/ggml. Official project repository, accessed October 10, 2026. 

- Gim, I., Chen, G., Lee, S.-s., Sarda, N., Khandelwal, A., and Zhong, L. Prompt Cache: Modular attention reuse for low-latency inference. In _Proceedings of Machine Learning and Systems_ , volume 6, 2024. URL https://proceedings.mlsys.org/paper_files/paper/2024/hash/a66caa1703fe34705a4368c3014c1966-Abstract-Conference.html. 

- Hannun, A., Digani, J., Katharopoulos, A., and Collobert, R. MLX: Efficient and flexible machine learning on Apple Silicon, 2023. URL https://github.com/ml-explore/mlx. 

- Huang, T., Ramesh, A., Ruppel, E., Pereira, N., Rowe, A., and Joe-Wong, C. Interference-aware edge runtime prediction with conformal matrix completion. In _Proceedings of Machine Learning and Systems_ , volume 7. MLSys, 2025. URL https://proceedings.mlsys.org/paper_files/paper/2025/hash/40b8fb4f90004405e14b1ede6ab42373-Abstract-Conference.html. 

- Huang, Z., Chen, S., Niu, C., Sun, Y., Wang, Z., Zhao, Z., Lv, C., Wu, F., and Chen, G. Dynamic Flow, Static Graph: KV cache reuse for efficient LLM serving on mobile NPUs, 2026. URL https://arxiv.org/abs/2609.34727. 

- Jiang, X., Wang, H., Chen, Y., Wu, Z., Wang, L., Zou, B., Yang, Y., Cui, Z., Cai, Y., Yu, T., Lyu, C., and Wu, Z. MNN: A universal and efficient inference engine. In _Proceedings of Machine Learning and Systems_ , volume 2, 2020. URL https://proceedings.mlsys.org/paper_files/paper/2020/hash/bc19061f88f16e9ed4a18f0bbd47048a-Abstract.html. 

- Jun, G. H., Pang, W., Richter, E., Saeedi, M., Amarnath, A., Ferrao, P., and Chen, D. HeteroMosaic: Exposing and exploiting heterogeneous execution opportunities for energy-efficient edge LLM inference. In _59th IEEE/ACM International Symposium on Microarchitecture (MICRO)_ , 2026. URL https://arxiv.org/abs/2607.12839v4. To appear. 


- Kim, D., Yang, S., Shin, W., and Kim, J.-Y. V-Rex: Realtime streaming video LLM acceleration via dynamic KV cache retrieval. In _2026 IEEE International Symposium on High Performance Computer Architecture (HPCA)_ , 2026. doi: 10.1109/HPCA68181.2026.11408603. URL https://doi.org/10.1109/HPCA68181.2026.11408603. 

- Kim, M., Shim, K., Choi, J., and Chang, S. InfiniPot-V: Memory-constrained KV cache compression for streaming video understanding. In _Advances in Neural Information Processing Systems_ , volume 38, 2025. doi: 10.52202/085713-4639. URL https://proceedings.neurips.cc/paper_files/paper/2025/hash/caef5f5e658aa1f7565f063a2cd99726-Abstract-Conference.html. 

- Kumaresan, R. Orion: Characterizing and programming Apple’s Neural Engine for LLM training and inference, 2026. URL https://arxiv.org/abs/2603.06728v1. 

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with PagedAttention. In _29th ACM Symposium on Operating Systems Principles (SOSP)_ , pp. 611–626, New York, NY, USA, 2023. Association for Computing Machinery. doi: 10.1145/3600006.3613165. 

- Li, B., Zhang, Y., Guo, D., Zhang, R., Li, F., Zhang, H., Zhang, K., Zhang, P., Li, Y., Liu, Z., and Li, C. LLaVA-OneVision: Easy Visual Task Transfer. _Transactions on Machine Learning Research_ , 2025. URL https://openreview.net/forum?id=zKv8qULV6n. 

- Li, Y., Zeng, Y., Zhang, S., Zhang, H., Xiong, X., Liu, J., Hu, P., and Banerjee, S. Tiny but mighty: A software-hardware co-design approach for efficient multimodal inference on battery-powered small devices. In _The Fourteenth International Conference on Learning Representations_ , pp. 109458–109473, 2026. URL https://proceedings.iclr.cc/paper_files/paper/2026/hash/b20260e3e1bd7ea108831925d65ce0a6-Abstract-Conference.html. 

- Lin, J., Tong, J., Wu, H., Zhang, J., Liu, J., Jin, X., and Shen, X. Speak While Watching: Unleashing TRUE realtime video understanding capability of multimodal large language models, 2026. URL https://arxiv.org/abs/2601.06843v1. 

- Liu, H., Li, C., Wu, Q., and Lee, Y. J. Visual Instruction Tuning. In _Advances in Neural Information Processing Systems_ , volume 36, pp. 34892–34916. Curran Associates, Inc., 2023. URL https://proceedings.neurips.cc/paper_files/paper/2023/hash/6dcf277ea32ce3288914faf369fe6de0-Abstract-Conference.html. 


- Liu, H., Li, C., Li, Y., and Lee, Y. J. Improved Baselines with Visual Instruction Tuning. In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_ , pp. 26296–26306, 2024a. URL https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Improved_Baselines_with_Visual_Instruction_Tuning_CVPR_2024_paper.html. 

- Liu, H., Li, C., Li, Y., Li, B., Zhang, Y., Shen, S., and Lee, Y. J. LLaVA-NeXT: Improved reasoning, OCR, and world knowledge, January 2024b. URL https://llava-vl.github.io/blog/2024-01-30-llava-next/. 

- Liu, H., Zhai, L., Wang, J., Fang, Z., Chen, J., and Huang, J. SparKV: Overhead-aware KV cache loading for efficient on-device LLM inference, 2026. URL https://arxiv.org/abs/2604.21231v3. 

- maderix. ANE training: Backpropagation on Apple Neural Engine. https://github.com/maderix/ANE, 2026. Online; accessed 2026-03-27. 

- Marafioti, A., Zohar, O., Farre, M., Noyan, M., Bakouch,´ E., Cuenca, P., Zakka, C., Allal, L. B., Lozhkov, A., Tazi, N., Srivastav, V., Lochner, J., Larcher, H., Morlon, M., Tunstall, L., von Werra, L., and Wolf, T. SmolVLM: Redefining small and efficient multimodal models, 2025. URL https://arxiv.org/abs/2504.05299v1. 

- Murthy, A. V., Kotre, Y. N., Sharma, P., Mishra, P., Ganapathi, S., and Shukla, P. Phase Matters: Characterizing heterogeneous vision-language inference on a mobile SoC. In _Proceedings of the 24th Annual International Conference on Mobile Systems, Applications and Services Workshops_ , pp. 322–327, New York, NY, USA, 2026. Association for Computing Machinery. doi: 10.1145/3812836.3814781. 9th International Workshop on Edge Systems, Analytics and Networking (EdgeSys 2026). 

- Na, S., Jeong, G., Ahn, B. H., Jezghani, A., Young, J., Hughes, C. J., Krishna, T., and Kim, H. FlexInfer: Flexible LLM inference with CPU computations. In _Proceedings of Machine Learning and Systems_ , volume 7. MLSys, 2025. URL https://proceedings.mlsys.org/paper_files/paper/2025/hash/698cfaf72a208aef2e78bcac55b74328-Abstract-Conference.html. 

- Nachin, M., Desai, D., Jia, S., Lai, C., Liu, M., Szwejbka, J., Alvarez, R., Ascani, R., Bort, D., Candales, M., Caples, A., Cao, Y., Chen, Z., Chintala, S., Comer, G., Islam, T., Jia, S., Karuturi, T., Khuu, J., Kukkadapu, A., Manlaibaatar, T., Or, A., Patel, K., Pothapragada, S., Qiu, L., Rao, S., Reblitz-Richardson, O., Ren, M., Roy, S., Shoumikhin, A., Wolchok, S., Yang, G., Yi, A., Yuan, M., Zhang, H., Zhang, J., Zhang, J., Zhang, S., and Bilgin, C. ExecuTorch – a unified PyTorch solution to run ML models on-device. In _Proceedings of Machine Learning and Systems_ , volume 8, pp. 569–609. MLSys, 2026. URL https://proceedings.mlsys.org/paper_files/paper/2026/hash/236f915dd02af4f11927f67330b21d4b-Abstract-Conference.html. 



- Niu, J., Li, Y., Miao, Z., Ge, C., Zhou, Y., He, Q., Dong, X., Duan, H., Ding, S., Qian, R., Zhang, P., Zang, Y., Cao, Y., He, C., and Wang, J. OVO-Bench: How far is your Video-LLMs from real-world online video understanding? In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_ , pp. 18902–18913, June 2025. URL https://openaccess.thecvf.com/content/CVPR2025/html/Niu_OVO-Bench_How_Far_is_Your_Video-LLMs_from_Real-World_Online_Video_CVPR_2025_paper.html. 

- Orange Pi. Orange Pi 5 Ultra. http://www.orangepi.org/html/hardWare/computerAndMicrocontrollers/details/Orange-Pi-5-Ultra.html, 2026. Official product page, accessed October 19, 2026. 

- Pan, R., Wang, Z., Jia, Z., Karakus, C., Zancato, L., Dao, T., Wang, Y., and Netravali, R. Marconi: Prefix caching for the era of hybrid LLMs. In _Proceedings of Machine Learning and Systems_ , volume 7. MLSys, 2025. URL https://proceedings.mlsys.org/paper_files/paper/2025/hash/7c180af017258d239bac6248d1eb26ac-Abstract-Conference.html. 

- Patel, P., Choukse, E., Zhang, C., Shah, A., Goiri,<sup>´</sup> I., Maleki, S., and Bianchini, R. Splitwise: Efficient generative LLM inference using phase splitting. In _2024 ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA)_ , pp. 118–132. IEEE, 2024. doi: 10.1109/ISCA59077.2024.00019. 

- Qualcomm Technologies, Inc. Qualcomm Dragonwing QCS6490/QCM6490 Processors. https://docs.qualcomm.com/doc/87-28733-1/87-28733-1_REV_F_QUALCOMM_QCS6490_QCM6490_Processors_Product_Brief.pdf, 2025. Product brief, document 87-28733-1 Rev. F, accessed April 15, 2026. 


- Qualcomm Technologies, Inc. Qualcomm AI Engine Direct SDK, 2026a. URL https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk. Official SDK page, accessed October 11, 2026. 

- Qualcomm Technologies, Inc. Qualcomm Adreno GPU, 2026b. URL https://www.qualcomm.com/products/technology/processors/adreno. Official product page, accessed October 11, 2026. 

- Qualcomm Technologies, Inc. Qualcomm Hexagon NPU, 2026c. URL https://www.qualcomm.com/products/technology/processors/hexagon. Official product page, accessed October 11, 2026. 

- Qualcomm Technologies, Inc. Introduction to RUBIK Pi 3, 2026d. URL https://academy.qualcomm.com/course-catalog/Rubik-Pi-3-introduction-and-unboxing. Qualcomm Academy course, accessed October 11, 2026. 

- Qualcomm Technologies, Inc. Snapdragon 8 Gen 3 mobile platform, 2026e. URL https://www.qualcomm.com/products/mobile/snapdragon/smartphones/snapdragon-8-series-mobile-platforms/snapdragon-8-gen-3-mobile-platform. Product page, accessed October 21, 2026. 

- Qwen Team. Qwen3.5: Towards native multimodal agents, 2026a. URL https://qwen.ai/blog?id=qwen3.5. Blog post, February 2026. 

- Qwen Team. Qwen3.6-27B: Flagship-level coding in a 27B dense model, 2026b. URL https://qwen.ai/blog?id=qwen3.6-27b. Blog post, April 2026. 

- Qwen Team. Qwen3.8-Max: A new bar for coding and cowork, 2026c. URL https://qwen.ai/blog?id=qwen3.8. Blog post, August 2026. 

- Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., and Sutskever, I. Learning Transferable Visual Models From Natural Language Supervision. In _Proceedings of the 38th International Conference on Machine Learning_ , volume 139 of _Proceedings of Machine Learning Research_ , pp. 8748–8763. PMLR, 2021. URL https://proceedings.mlr.press/v139/radford21a.html. 

- Rockchip. RKNN-Toolkit2, 2026. URL https://github.com/airockchip/rknn-toolkit2. Official SDK repository, accessed September 10, 2026. 

- Rockchip Electronics Co., Ltd. RK3588 brief datasheet, 2025. URL https://www.rock-chips.com/uploads/pdf/2022.8.26/192/RK3588%20Brief%20Datasheet.pdf. Official datasheet, accessed September 10, 2026. 



- Singh, A., Natarajan, V., Shah, M., Jiang, Y., Chen, X., Batra, D., Parikh, D., and Rohrbach, M. Towards VQA models that can read. In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition_ , pp. 8317–8326, 2019. 

- Singh, G., Wang, X., Hu, Y., Yu, T. T. L., Xing, L., Jiang, W., Wang, Z., Bai, X., Li, Y., Xiong, Y., Zhang, Y., and Fan, Z. Efficiently serving large multimodal models using EPD disaggregation. In _Proceedings of the 42nd International Conference on Machine Learning_ , volume 267 of _Proceedings of Machine Learning Research_ , pp. 55740– 55756. PMLR, 2025. URL https://proceedings.mlr.press/v267/singh25d.html. 

- Srivatsa, V., He, Z., Abhyankar, R., Li, D., and Zhang, Y. Preble: Efficient distributed prompt scheduling for LLM serving. In _The Thirteenth International Conference on Learning Representations_ , pp. 37057–37082, 2025. URL https://proceedings.iclr.cc/paper_files/paper/2025/hash/5bc342f48de8264779952fac378f96dc-Abstract-Conference.html. 

- The Khronos Group. OpenCL: The open standard for parallel programming of heterogeneous systems, 2026. URL https://www.khronos.org/opencl/. Official project documentation, accessed October 10, 2026. 

- Thundercomm America Corporation. About RUBIK Pi 3. https://www.thundercomm.com/rubik-pi-3/en/docs/about-rubikpi/, 2026. Official documentation page, accessed April 16, 2026. 

- Ukarande, A., Shekhar, D., Blackstein, M., and Rangan, R. Efficient, VRAM-constrained xLM inference on clients. In _Proceedings of Machine Learning and Systems_ , volume 8, pp. 1884–1900. MLSys, 2026. URL https://proceedings.mlsys.org/paper_files/paper/2026/hash/7cd265ae802235b8d5778a4a96ff22dd-Abstract-Conference.html. 

- Vasu, P. K. A., Faghri, F., Li, C.-L., Koc, C., True, N., Antony, A., Santhanam, G., Gabriel, J., Grasch, P., Tuzel, O., and Pouransari, H. FastVLM: Efficient vision encoding for vision language models. In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition_ , pp. 19769–19780, 2025. URL https://openaccess.thecvf.com/content/CVPR2025/html/Vasu_FastVLM_Efficient_Vision_Encoding_for_Vision_Language_Models_CVPR_2025_paper.html. 

- Wang, L., Jin, Z., Hao, Y., Chen, Y., Liu, K., Ao, Y., and Zhao, J. Think While Watching: Online streaming segment-level memory for multi-turn video reasoning in multimodal large language models, 2026. URL https://arxiv.org/abs/2603.11896v1. 

- Wang, P., Bai, S., Tan, S., Wang, S., Fan, Z., Bai, J., Chen, K., Liu, X., Wang, J., Ge, W., Fan, Y., Dang, K., Du, M., Ren, X., Men, R., Liu, D., Zhou, C., Zhou, J., and Lin, J. Qwen2-VL: Enhancing vision-language model’s perception of the world at any resolution, 2024. URL https://arxiv.org/abs/2409.12191v2. 

- Wei, X., Zhang, J., Li, H., Chen, J., Guan, H., Qu, R., Li, M., Chen, X., and Luo, G. Agent.xpu: Efficient scheduling of agentic LLM workloads on heterogeneous SoC, 2025. URL https://arxiv.org/abs/2506.24045v2. Revised January 6, 2026. 

- Xu, D., Zhang, H., Yang, L., Liu, R., Huang, G., Xu, M., and Liu, X. Fast on-device LLM inference with NPUs. In _Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1_ , pp. 445–462, New York, NY, USA, 2025. Association for Computing Machinery. doi: 10.1145/3669940.3707239. 

- Xu, R., Xiao, G., Chen, Y., He, L., Peng, K., Lu, Y., and Han, S. StreamingVLM: Real-time understanding for infinite video streams. In _International Conference on Learning Representations (ICLR)_ , pp. 61463–61475, 2026. URL https://proceedings.iclr.cc/paper_files/paper/2026/hash/6445dd88ebb9a6a3afa0b126ad87fe41-Abstract-Conference.html. 

- Xue, Z., Song, Y., Mi, Z., Zheng, X., Xia, Y., and Chen, H. PowerInfer-2: Fast large language model inference on a smartphone, 2024. URL https://arxiv.org/abs/2406.06282v3. 

- Yang, A., Yang, B., Hui, B., Zheng, B., Yu, B., Zhou, C., Li, C., Li, C., Liu, D., Huang, F., Dong, G., Wei, H., Lin, H., Tang, J., Wang, J., Yang, J., Tu, J., Zhang, J., Ma, J., Yang, J., Xu, J., Zhou, J., Bai, J., He, J., Lin, J., Dang, K., Lu, K., Chen, K., Yang, K., Li, M., Xue, M., Ni, N., Zhang, P., Wang, P., Peng, R., Men, R., Gao, R., Lin, R., Wang, S., Bai, S., Tan, S., Zhu, T., Li, T., Liu, T., Ge, W., Deng, X., Zhou, X., Ren, X., Zhang, X., Wei, X., Ren, X., Liu, X., Fan, Y., Yao, Y., Zhang, Y., Wan, Y., Chu, Y., Liu, Y., Cui, Z., Zhang, Z., Guo, Z., and Fan, Z. Qwen2 technical report, 2024a. URL https://arxiv.org/abs/2407.10671. 

- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., Lu, K., Bao, K., Yang, K., Yu, L., Li, M., Xue, M., Zhang, P., Zhu, Q., Men, R., Lin, R., Li, T., Tang, T., Xia, T., Ren, X., Ren, X., Fan, Y., Su, Y., Zhang, Y., Wan, Y., Liu, Y., Cui, Z., Zhang, Z., and Qiu, Z. Qwen2.5 technical report, 2024b. URL https://arxiv.org/abs/2412.15115. 



- Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., and Chun, B.-G. Orca: A distributed serving system for Transformer-Based generative models. In _16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22)_ , pp. 521–538, Carlsbad, CA, 2022. USENIX Association. URL https://www.usenix.org/conference/osdi22/presentation/yu. 

- Yu, H., Kim, M., Park, J., and Lee, K. mzCache: On-device LLM memory management under multitasking. In _Proceedings of the Annual International Conference on Mobile Computing and Networking_ , 2026a. doi: 10.1145/3795866.3844495. URL https://doi.org/10.1145/3795866.3844495. 

- Yu, J., Hu, M., Lin, Z., and Zhang, M. SuperInfer: SLO-aware rotary scheduling and memory management for LLM inference on superchips. In _Proceedings of Machine Learning and Systems_ , volume 8, pp. 75–93. MLSys, 2026b. URL https://proceedings.mlsys.org/paper_files/paper/2026/hash/07fd64f9316f40193c6a4d87d8afa011-Abstract-Conference.html. 

- Zhai, X., Mustafa, B., Kolesnikov, A., and Beyer, L. Sigmoid Loss for Language Image Pre-Training. In _Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)_ , pp. 11975–11986, 2023. URL https://openaccess.thecvf.com/content/ICCV2023/html/Zhai_Sigmoid_Loss_for_Language_Image_Pre-Training_ICCV_2023_paper.html. 

- Zhang, J., Tong, J., Lin, J., Wu, H., Sun, Y., Ma, Y., and Shen, X. Think-as-You-See: Streaming chain-of-thought reasoning for large vision-language models. In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_ , pp. 11998–12008, June 2026a. URL https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_Think-as-You-See_Streaming_Chain-of-Thought_Reasoning_for_Large_Vision-Language_Models_CVPR_2026_paper.html. 

- Zhang, Y., Xu, D., Chen, Z., Wang, C., Zhang, Y., Xu, M., and Huang, G. VLMCache: Efficient on-device vision-language model inference. In _Proceedings of the 24th Annual International Conference on Mobile Systems, Applications and Services_ , MobiSys ’26, pp. 854–867, New York, NY, USA, 2026b. Association for Computing Machinery. doi: 10.1145/3745756.3809243. URL https://doi.org/10.1145/3745756.3809243. 

- Zhang, Z., Dash, P., Xu, Q., Hu, Y. C., Li, J., and Guan, H. Rethinking DVFS for mobile LLMs: Unified energy-aware scheduling with CORE. In _Proceedings of Machine Learning and Systems_ , volume 8, pp. 186–198. MLSys, 2026c. URL https://proceedings.mlsys.org/paper_files/paper/2026/hash/136b9a13861308c8948cd308ccd02658-Abstract-Conference.html. 

- Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., and Sheng, Y. SGLang: Efficient execution of structured language model programs. In _Advances in Neural Information Processing Systems_ , volume 37, 2024. doi: 10.52202/079017-2000. URL https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html. 

- Zhong, Y., Liu, S., Chen, J., Hu, J., Zhu, Y., Liu, X., Jin, X., and Zhang, H. DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , pp. 193–210, Santa Clara, CA, 2024. USENIX Association. URL https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin. 

- Zhu, K., Gao, Y., Zhao, Y., Zhao, L., Zuo, G., Gu, Y., Xie, D., Tang, T., Xu, Q., Ye, Z., Kamahori, K., Lin, C.-Y., Wang, Z., Wang, S., Krishnamurthy, A., and Kasikci, B. NanoFlow: Towards optimal large language model serving throughput. In _19th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , pp. 749–765, Boston, MA, 2025. USENIX Association. URL https://www.usenix.org/conference/osdi25/presentation/zhu-kan. 

## AI Usage Disclosure

OpenAI Codex and Anthropic Claude Code were used iteratively to generate and revise runtime code, experimental scripts. They also supported testing, evaluation, and result analysis. The authors directed these iterations. 



## A Additional ANE Backend and CRANE Compilation

Alongside the Core ML (Apple Inc., 2026) visual path, our custom backend invokes Apple’s private ANE (Apple, 2022) interfaces. Our CRANE pipeline specializes visual graphs for static compilation. 

### A.1 Runtime and Static Graph Compilation

Open-source ANE work (maderix, 2026) exposes private compilation and execution interfaces, including fused computation and shared IOSurface buffers (Apple, 2026a). Orion (Kumaresan, 2026) adds program caching, graph compilation, and inference support. Our custom visual backend uses these private interfaces to submit Model Intermediate Language (MIL) programs (Apple, 2026c) to Apple’s compiler and execute the resulting programs on the ANE. 

Compiling a visual encoder for an NPU requires supported operators and tensor shapes, tiling, and positional schedules compatible with the backend’s compiler. CRANE separates host-side schedule construction from static device computation. For a fixed image geometry, the host determines the patch grid, window indices, and positional metadata before compilation. Specializing these values produces a static compute graph while retaining the model’s attention and positional semantics. Different image geometries require corresponding specializations. The same separation also makes fixed-schedule visual computation suitable for Core ML export. 

### A.2 Fused Execution and Buffer Chaining

The fixed-resolution ANE backend compiles each vision transformer block into one MIL program. Each program fuses normalization, projections, attention, the feed-forward network, and residual updates. This reduces host work between operators. Model weights and fixed rotary-position tensors are embedded as compile-time constants, and compiled programs are reused across requests with the same input geometry. 

Blocks pass intermediate activations through IOSurface-backed buffers. A cached execution plan reuses these buffers and avoids repeated host packing between blocks. Chaining keeps intermediate activations within the visual encoder. The evaluated ane fused path returns the final output to the host; the language backend then copies it into its input tensor. Descriptor handoff and payload copying remain separate operations. 

### A.3 Compilation Granularity and Numerical Checks

On the fixed 384×384 Qwen2.5-VL-3B (Bai et al., 2025b) configuration, the fused and chained visual path of the compiled backend reaches a warm visual-encoding latency of 245 ms across 32 transformer blocks. A single block with approximately 39 MB of embedded weights and constants compiles into one MIL program. RKNN’s whole-encoder submission (Rockchip, 2026) and this backend’s block-level submission are different ways of realizing the visual stage. 


For the evaluated pooler outputs, fused versus unfused ANE execution has a maximum absolute difference of 0.079 and a mean of 0.003. Comparing fused ANE with the bfloat16 MLX (Hannun et al., 2023) path gives a maximum difference of 0.066 and a mean of 0.003. Results labeled ane fused use this custom backend. 

## B Experimental Setup Details

**Hardware platforms.** The Mac Studio (Apple, 2025) uses an Apple M4 Max SoC (Apple, 2024) with a 16-core Apple Neural Engine (Apple, 2022), a 40-core GPU, and 64 GB of unified memory. The Orange Pi 5 Ultra (Orange Pi, 2026) uses a Rockchip RK3588 SoC (Rockchip Electronics Co., Ltd., 2025) with four Cortex-A76 (Arm, 2026b) and four Cortex-A55 (Arm, 2026a) CPU cores, a Mali-G610 GPU (Arm, 2026d), and a 6 TOPS NPU. The Rubik Pi 3 (Thundercomm America Corporation, 2026; Qualcomm Technologies, Inc., 2026d) uses a Qualcomm QCS6490 SoC (Qualcomm Technologies, Inc., 2025) with four Cortex-A78 (Arm, 2026c) and four Cortex-A55 CPU cores, an Adreno 643 GPU (Qualcomm Technologies, Inc., 2026b), and a 12 TOPS Hexagon NPU (Qualcomm Technologies, Inc., 2026c). 

**Models and platform coverage.** Qwen2.5-VL-3B-Instruct (Bai et al., 2025b) is the primary model. The additional models are LLaVA-OneVision (OneVision) (Li et al., 2025), built on Qwen2 (Yang et al., 2024a), at 0.5B and 7B; FastVLM (Vasu et al., 2025) at 0.5B and 1.5B; and Qwen3.5 (Qwen Team, 2026a) at 0.8B, 2B, 4B, and 9B. OneVision-0.5B is used for the main RK3588 streaming, context-reuse, and State-Driven Execution Planning experiments. OneVision-7B and FastVLM-0.5B run both execution modes on RK3588; OneVision-0.5B and both FastVLM models run them on QCS6490. We use Qwen3.5 to evaluate inter-stage overlap across model sizes on M4 Max. 

**Engine backends.** On RK3588, RKNN-Toolkit2 (Rockchip, 2026) compiles the visual encoder and projector into a fixed-shape .rknn graph, which RKNPU2 submits as one execution unit. In Concurrent Sequence Generation, the OpenCL (The Khronos Group, 2026) worker prepares context for each request it serves. On Apple M4 Max, when ingestion and generation share a ggml (ggml-org, 2026) KV representation, continuation needs synchronization and compatible buffer bindings rather than layout conversion. On every platform, image preprocessing and model-specific input preparation stay on the host, compilation and reusable-buffer setup happen outside the per-request path, and each backend reports completion before TABM (Li et al., 2026) publishes its output. 


_Table 3._ Per-request energy and mean power on M4 Max for Qwen2.5-VL-3B in FP16 with 32 output tokens.

|System|GPU (J)|CPU+GPU+ANE (J)|Power (W)|
|---|---|---|---|
|CrossInfer|18.57|**20.74**|**29.49**|
|llama.cpp|25.80|27.13|38.94|
|MLX|18.50|21.52|30.34|




On M4 Max, the streaming comparison reports the mean of five runs per configuration, with up to 32 generated tokens per request and 16 frames per run. On RK3588, the concurrency sweep runs a 16-request stream per configuration on the CPU and OpenCL lanes with an eight-token generation cap and reports aggregate request throughput and p50/p95 end-to-end latency. Figure 5 uses Qwen2.5-VL-3B in FP16, with Core ML visual encoding on the ANE and ggml (ggml-org, 2026) language inference on Metal (Apple, 2026b) with combined prefill. All three systems answer the same image and prompt. We report the mean of five measured runs. TTFT runs from the image request to the first token; for CrossInfer it comprises 4.5 ms of preprocessing, 121.3 ms of visual encoding, 100.5 ms of language prefill, and 1.0 ms of other first-token work. GPU use is the mean device-level sample over the request. For 32 output tokens, E2E throughput is 32 _/_ (TTFT+31 _/r_ ), where TTFT is in seconds and _r_ is the decode rate in tok/s. Each request starts from fresh KV state with prefix reuse disabled. Table 3 gives per-request energy for CrossInfer, llama.cpp (Gerganov, 2023), and MLX over five 32-token requests each, with CPU, GPU, and ANE power from powermetrics (Apple, 2026d). Figure 12 compares separate and combined prefill on the same path in F16 and Q4_K_M. Each configuration runs five warm requests that generate one token, and TTFT runs from the image request to the first token. Separate prefill processes the prompt prefix, the visual rows, and the prompt suffix in three passes; combined prefill processes them in one pass over the same handoff buffer. Over two questions with up to 32 generated tokens, combined prefill matches separate prefill token for token in Q4_K_M; in F16, one answer diverges at token 12, where the two leading candidates differ by 0.0003 in logit. 

In the five-run matched eight-stream OVO (Niu et al., 2025) comparison in Section 5.4, each request carries roughly 730 visual tokens and generates at most eight tokens. Requests are dispatched to idle language lanes using observed service times. Shared-prefix reuse and eight-frame stateful execution also use five complete runs per configuration. Error bars and ± values denote sample standard deviations across runs; percentage-gain deviations are in percentage points. Gains are calculated within each paired run and then averaged. At eight concurrent streams, p95 is measured from batch release to request completion. 




_Figure 12._ Single-request TTFT for Qwen2.5-VL-3B on M4 Max with separate and combined prefill (CrossInfer). Vision runs through Core ML on the ANE, language through ggml on Metal. 

_Table 4._ OneVision-0.5B language-weight precision on RK3588 OpenCL, using the same 200 single-frame OVO queries.

| Weights | Correct / 200 | Accuracy (%) |
|---|---|---|
| FP16 | 117 | 58.5 |
| INT8 | **123** | **61.5** |
| INT4 | 106 | 53.0 |




**Visual inputs.** The RK3588 streaming and placement experiments with OneVision (Li et al., 2025) pool the projected spatial grid from 27×27 to 14×14, retaining one newline row for 197 visual rows per frame. The eight-stream OVO replay uses the original roughly 730-row image representation. For OneVision-0.5B, reducing the grid cuts median OpenCL prefill time by 54.0% and raises request throughput by 56.1%. This comparison varies the visual input; execution-mode comparisons keep it fixed. FastVLM-0.5B (Vasu et al., 2025) uses its own 256-row representation (Appendix G.7). 

Visual features enter the language model according to its architecture: cross-attention models (Alayrac et al., 2022) connect them to attention layers, and Qwen3-VL’s DeepStack (Bai et al., 2025a) additionally injects them into intermediate language layers. 

**Language precision.** INT8 gives the highest accuracy in the 200-query OneVision-0.5B OpenCL evaluation (Table 4). Each query uses one OVO frame and one generated choice token, with the same visual inputs across weight precisions. In a separate CPU context-reuse comparison, INT4 gives the highest request throughput at 1.044 req/s. That comparison uses four distinct questions, 32-token caps, and a shared 197-row visual prefix. 


_Table 5._ Video-MME on M4 Max with 150 generated tokens per run. Input is frames @ fps; bold marks better time and throughput.

| Input | MLX Time↓ (s) | MLX E2E↑ (tok/s) | MLX GPU (%) | CrossInfer Time↓ (s) | CrossInfer E2E↑ (tok/s) | CrossInfer GPU (%) | CrossInfer ANE (%) |
|---|---|---|---|---|---|---|---|
| 2 @ 0.5 | **2.21** | **67.87** | 85 | 2.34 | 64.10 | 80 | 27 |
| 4 @ 1 | **2.85** | **52.63** | 89 | 3.23 | 46.44 | 70 | 43 |
| 8 @ 2 | **3.86** | **38.86** | 93 | 4.19 | 35.80 | 55 | 56 |
| 16 @ 4 | 6.33 | 23.70 | 93 | **6.10** | **24.59** | 37 | 76 |
| 32 @ 4 | 10.96 | 13.69 | 98 | **9.94** | **15.09** | 23 | 85 |
| 64 @ 8 | 21.51 | 6.97 | 99 | **16.60** | **9.04** | 13 | 91 |



## C Fixed-Resolution Streaming Configuration

**Video-MME inputs.** Table 5 compares six Video-MME (Fu et al., 2025) input sizes on M4 Max. CrossInfer completes inputs faster than MLX from 16 frames onward, reaching 29.6% higher throughput at 64 frames (16.60 versus 21.51 s). Across input sizes, ANE utilization rises from 27% to 91% and GPU utilization falls from 80% to 13%, while MLX keeps the GPU saturated. 

The 16-frame comparison in Section 5.2 uses the compiled ANE visual backend (Appendix A) and an FP16 Qwen2.5-VL-3B language model through the native ggml bridge on Metal. Both modes use these backends. Sequential split execution transfers visual tensors as bytes and finishes language generation before encoding the next frame. Overlapped execution uses TABM descriptors and encodes subsequent frames while the language worker generates answers. Frame throughput includes token handoff and completed generation, with up to 32 output tokens per request. Overlap raises frame throughput from 1.57 to 2.89 fps, 1.83× sequential split execution, at an unchanged decode rate. 

The FastVLM-1.5B comparison in Table 1(a) streams eight OVO (Niu et al., 2025) frames with eight questions and generates 32 or 128 tokens per answer. The GPU-only configurations run MLX vision, encoding the next frame ahead, with 4-bit ggml or MLX language models; CrossInfer and Sequential run Core ML vision whose output the ggml language model reads in place, and only CrossInfer overlaps it with generation. Every configuration retains the video KV state and runs five times. In Table 1(b), each query generates 32 tokens, and each configuration runs three times. 

The Qwen3.5 (Qwen Team, 2026a) scale comparison in Section 5.2 runs the same pipeline at 0.8B, 2B, 4B, and 9B: Core ML vision, Metal language execution with Q4_K_M weights and retained context, and 32-, 64-, or 128-token answers, sequentially or with inter-stage overlap, three runs per configuration. Table 6 gives the request throughput of sequential and overlapped execution and the gain from overlap at 32 and 128 tokens. At 64 tokens, overlap raises request throughput by 36.9%, 41.7%, 22.1%, and 17.5% for the 0.8B, 2B, 4B, and 9B models. Calibrated phase-cost interpolation with dependency-aware pipeline replay, frozen before these runs, predicts all eight session times, four models in both modes, within 1.3%. It calibrates each stage’s cost from the 32- and 128-token runs, interpolates decoding time linearly in answer length, and replays the visual–language dependencies of sequential and overlapped execution. Gains are largest for short answers, where visual processing takes the largest share of each request. All 288 pairs of sequential and overlapped answers are identical across the 576 requests. Peak process RSS is sampled during overlapped execution in the 32- and 128-token runs. 



_Table 6._ Inter-stage overlap across Qwen3.5 model sizes on Apple M4 Max: request throughput (req/s, three runs per configuration) of the same retained-context pipeline run sequentially and with overlap, the gain from overlap, and peak process RSS during overlapped execution.

| Model | 32-token Sequential | 32-token Overlap | 32-token Gain | 128-token Sequential | 128-token Overlap | 128-token Gain | Peak RSS (GiB) |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 3.618 | 6.009 | 66.1% | 1.614 | 1.906 | 18.1% | 1.261 |
| Qwen3.5-2B | 2.278 | 3.927 | 72.4% | 1.069 | 1.324 | 23.9% | 1.917 |
| Qwen3.5-4B | 1.434 | 1.963 | 36.9% | 0.603 | 0.682 | 13.1% | 3.394 |
| Qwen3.5-9B | 1.010 | 1.304 | 29.1% | 0.417 | 0.486 | 16.6% | 6.094 |

## D Second-Lane Throughput and Buffer Handoff

We run 16 ordered TextVQA (Singh et al., 2019) requests using OneVision-0.5B (Li et al., 2025) with a Qwen2 (Yang et al., 2024a) language backbone, NPU vision, and at most eight generated tokens per request. Running both language lanes alongside the NPU raises request throughput by 14.3% over the best single lane, from 0.2774 to 0.3172 req/s. 

Adding the CPU lane reduces the 16-request stream’s makespan from 57.7 to 50.4 s, a 12.5% reduction (Figure 13). 

The RK3588 co-running decode measurement in Figure 8(c) uses 32 prefill tokens and 128 generated tokens. Co-running slows CPU decoding by 26% and Mali GPU (Arm, 2026d) decoding by 11%, while aggregate throughput exceeds the Mali GPU single-lane baseline by 55%. Figure 11(a) uses 64 prefill tokens and 256 generated tokens, with CPU-only as the baseline. 

Buffer handoff adds much less time than language execution in this workload. Importing a buffer takes about 1.2 µs across the measured sizes, using allocation mapping rather than a payload copy. A round trip for a 768 KB KV-sized block takes 75.9 µs, compared with 109.0 µs for explicit copying. At the 2.5 MiB payload used per request, the speedup reaches 2.7×. 

At the visual–language boundary, descriptor handoff for a 1.91 MB visual-token batch takes 0.50 µs; serializing the payload takes 142× as long. 

Figure 14(a) measures the complete transport round trip for an 800 KB visual payload. The Python byte path converts and serializes the tensor, publishes and consumes the queue entry, and reconstructs the tensor. Descriptor handoff passes the retained tensor’s reference and metadata. In panel (b), average frame throughput is input frames divided by total run time; output throughput between the first and last completed answers is 0.987 and 0.983 fps, respectively. 






## E Runtime Failure Handling

An illegal slot transition in TABM, such as a second publication or a release without a hold, fails the handoff instead of exposing stale data. Lane faults are distinguished from request failures: a faulty lane is removed from dispatch, whereas a failed request is retired without affecting the lane that served it. 

## F QCS6490 Effective Read Bandwidth

Figure 3(c) reports the 256 MiB rates; Table 7 gives both input sizes, with each engine reading complete 64 or 256 MiB inputs alone or alongside the others, as means and standard deviations over five runs. 

_Table 7._ Effective read throughput on QCS6490 (Qualcomm Technologies, Inc., 2025) (GB/s, mean ± SD over five repeats) for engines reading alone and together.

| Configuration | 64 MiB CPU | 64 MiB GPU | 64 MiB NPU | 64 MiB Sum | 256 MiB CPU | 256 MiB GPU | 256 MiB NPU | 256 MiB Sum |
|---|---|---|---|---|---|---|---|---|
| CPU | 15.20±0.06 | – | – | 15.20 | 15.52±0.04 | – | – | 15.52 |
| GPU | – | 12.20±0.10 | – | 12.20 | – | 13.93±0.11 | – | 13.93 |
| NPU | – | – | 10.61±0.10 | 10.61 | – | – | 11.68±0.06 | 11.68 |
| CPU+GPU | 4.63±0.09 | 11.07±0.09 | – | 15.71 | 2.44±0.11 | 13.28±0.11 | – | 15.72 |
| CPU+NPU | 8.63±0.10 | – | 6.91±0.08 | 15.53 | 8.10±0.10 | – | 7.81±0.09 | 15.90 |
| GPU+NPU | – | 6.00±0.13 | 8.92±0.12 | 14.91 | – | 5.91±0.04 | 9.73±0.02 | 15.63 |
| CPU+GPU+NPU | 5.92±0.10 | 4.89±0.06 | 4.83±0.04 | 15.65 | 5.17±0.02 | 5.32±0.00 | 5.32±0.00 | 15.80 |

## G Additional Context-Reuse and Streaming Results

### G.1 Eight-Frame Stateful Execution

The RK3588 panels in Figure 6 use eight distinct frames from one OVO video, arriving two seconds apart. Four different queries arrive at 2.001, 6.001, 10.001, and 14.001 s and bind _C_ 2, _C_ 4, _C_ 6, and _C_ 8. All six configurations execute fresh RKNN SigLIP (Zhai et al., 2023) visual encoding and the trained projector once per frame; each produces 197 visual rows. The OneVision-0.5B W8 language model uses greedy decoding to generate exactly 128 tokens per query, or 512 per session, in all six configurations. Each configuration runs five times. 

Configurations A–D fix OpenCL context preparation and CPU answer generation. Without reuse, each query rebuilds its 2/4/6/8-frame history; with reuse, only new frames are appended. Both begin preparing frames as they arrive. Disabling ingestion during generation delays subsequent language preparation until the preceding answer finishes. 

Figure 15 shows how query waiting changes as history grows. Mean TTFT falls from 15.20 to 7.94 s with both mechanisms. After reuse, ingestion during generation adds 15.6% throughput. With both mechanisms, CrossInfer exceeds the reuse-enabled CPU-only and GPU-only baselines by 11.6% and 37.2% in req/s, with mean TTFT lower by 15.1% and 34.6%, respectively. Ingestion and answering overlap for 7.01 ± 0.14 s. All sixty paired comparisons preserve token IDs and first-step logits as ingestion advances through the bound versions. 


**M4 Max.** Figure 16 uses the same eight frames and query arrivals, with fresh MLX visual encoding and Qwen2.5-VL-3B Q4_K_M language execution. CPU ingests the frames; Metal (Apple, 2026b) imports each bound context and generates the answer. Each frame supplies 196 visual rows, and every configuration generates four 128-token answers. The session time includes visual encoding, context construction, state handoff, and generation. 

Reuse reduces frame prefills from twenty to eight. Ingestion during generation adds 12.2% throughput after reuse; together the two mechanisms reduce mean TTFT by 70.8% (Table 8). GPU-only execution with context reuse completes the same session in 26.2 s, so D delivers 7.9% more request throughput. All twelve paired comparisons with the same path’s sequential execution match token sequences and complete first-continuation logit vectors. 

_Table 8._ M4 Max CPU-to-Metal execution on the eight-frame stream. A–D use the same mechanism settings as Figure 16.

| Configuration | Completion (s) | Mean TTFT (s) |
|---|---|---|
| A | 60.219 | 21.345 |
| B | 57.259 | 19.837 |
| C | 27.265 | 7.760 |
| D (CrossInfer) | **24.293** | **6.234** |

### G.2 Cross-Query Multimodal Context Reuse

Four requests share one image and alternate two questions, generating eight tokens each. The first request builds the context; the remaining three reuse it. Both platforms keep models resident, and the measured window includes the first cache miss, image processing, visual execution, language state preparation or import, and generation. RK3588 uses five four-request runs per configuration. 

On RK3588, RKNN SigLIP and the trained projector feed an OpenCL OneVision-0.5B W8 context builder; CPU answers import its cached 24-layer KV state without replaying the language prefix. M4 Max uses MLX Qwen2.5-VL vision and native Qwen2.5-VL-3B Q4_K_M Metal execution (Gerganov, 2023; Apple, 2026b), retaining the root and forking a private suffix for each answer. Visual encoding and common-prefix construction each fall from four executions to one. All twenty RK3588 and four M4 Max cached answers match their rebuild counterparts; RK3588’s first-token logits also match exactly. 











Figure 17 separates the initial miss from subsequent reuse. RK3588’s mean TTFT falls from 3465 to 1089 ms, and session time from 14.820 to 5.316 s. On M4 Max, mean TTFT falls from 293 to 97 ms and session time from 1.372 to 0.587 s. 

_Figure 17._ Cross-query context reuse, including the initial cache miss. Four requests share a visual prefix and generate eight tokens each. Mean TTFT falls by 68.6% on RK3588 and 67.0% on M4 Max; reuse delivers 2.79× and 2.34× the end-to-end request throughput of rebuilding context, respectively. Subsequent requests avoid visual encoding and common-prefix construction. RK3588 bars show five-run means with sample-SD error bars. 

**Larger models.** Qwen2.5-VL-3B and OneVision-7B use INT4 language weights on the RK3588 CPU. Each answers four distinct questions sharing one image, generating 32 tokens per question. 

Reusing context raises Qwen2.5-VL-3B’s request rate from 0.0350 to 0.1011 req/s and reduces mean first-token time from 25.29 to 6.74 s. Subsequent queries return their first token in 0.52–0.58 s. For OneVision-7B, request rate rises from 0.0479 to 0.0908 req/s and mean TTFT falls from 13.73 to 4.20 s; subsequent queries reach the first token in 0.90–1.07 s. All four Qwen2.5-VL-3B output sequences and all four OneVision-7B first-step logit vectors match their rebuild counterparts. 

### G.3 Incremental Context Extension

In three-query incremental sequences, context reuse reduces completion time by factors of 1.6–2.4 across the two platforms. On M4 Max, TTFT for a query after the fourth frame falls from 403.5 to 162.2 ms. On OpenCL, all three answers from the retained-context sequence match those from rebuilt context.

Native Metal context reuse also accelerates a three-frame, three-query sequence by 1.62–1.63× relative to rebuilding history for each question. This Qwen2.5-VL-3B Q4_K_M measurement uses prepared MLX visual embeddings and eight generated tokens per answer. All three reused-context answers match rebuilding. 

### G.4 Replay-Based Context Preparation

A separate three-frame RK3588 experiment prepares lane-local context through replay and retained replicas, rather than state import. With eager replicas and state-aware routing, the first two queries run on CPU and the third on OpenCL. Relative to CPU-only execution, Q3’s arrival-to-first-token time falls from 7.447 to 4.397 s (41.0%), and the third frame’s arrival-to-publication delay falls from 7.269 to 4.101 s. Request throughput rises by 4.67%, from 0.220 to 0.230 req/s. OpenCL prepares _C_ 2 and _C_ 3 while CPU answers from _C_ 1 and _C_ 2, with 1.165 and 0.539 s of native prefill/decoding concurrency. 

Each query binds its required version, including when that version is requested after later ingestion. All sixteen same-backend sequential-reference comparisons match every token ID and first-step logit: four configurations, each with three timed answers and one historical-version answer. 

### G.5 Concurrent Sequence Generation

The RK3588 sweep in Figure 18 varies concurrency from two to sixteen streams, reaching 52.0% higher request throughput than GPU-only execution. In the matched two-stream comparison, each lane serves eight requests. The five-run eight-stream comparison appears in Figure 7, and CrossInfer improves both throughput and p95 latency in every run. 

_Figure 18._ RK3588 concurrent-stream sweep. Dashed lines mark the GPU-only baseline shared by all four concurrency settings.

(a) Speedup over GPU-only

(b) Median TTFT

On M4 Max, the OVO replay in Figure 7(a,b) runs Qwen2.5-VL-3B with Q4_K_M language weights. Answers are capped at 32 tokens, and each configuration generates 297 tokens in total. With identical weights, precision, inputs, context, and decoding settings, all 16 M4 Max OVO outputs match their sequential counterparts in every configuration. All 80 RK3588 eight-stream comparisons match the same lane running alone. 





_Figure 13._ Second-lane throughput and buffer handoff on RK3588. (a) Makespan and p50/p95 response latency over a 16-request stream. (b) Buffer handoff latency versus transfer size, medians of 50 iterations. The vertical line marks the 2.5 MiB that CrossInfer moves per request.

(a) Makespan and response latency

_Figure 14._ Visual-token transport on M4 Max: descriptor handoff versus Python tensor serialization and reconstruction. (b) Frame throughput under backlog. 





_Figure 15._ Per-query TTFT for the four matched configurations in Figure 6. A: neither mechanism; B: ingestion during generation; C: context reuse; D: both (CrossInfer). Each query uses the same bound version in all four configurations. Points and error bars show five-run means and sample standard deviations. 




_Figure 16._ CPU-to-Metal execution on M4 Max: 2.48× request throughput with context reuse and ingestion during generation (D vs. A), and 12.2% additional throughput after reuse (D vs. C). Qwen2.5-VL-3B with 4-bit language weights processes eight frames and four queries, generating 128 tokens per query. A–D use the mechanism settings in Figure 6. 

### G.6 SDEP Query Placement on RK3588 and QCS6490

Figure 10(a,b) evaluates OneVision-0.5B W8 on RK3588. RKNN SigLIP and the trained projector prepare 197 visual rows per frame before the query-placement window. The CPU retains the requested context, and the GPU starts with a warm model and reconstructs the query’s context from retained embeddings. 

Histories contain one, four, or eight frames. For each history, short and medium backlogs use one background query _R_ 1, with _R_ 2 arriving after 70% or 30% of its calibrated solo duration. The long backlog queues three _R_ 1 jobs and releases _R_ 2 after 10% of the first job’s solo duration. The corresponding _R_ 1 budgets are 50, 78, and 128 tokens for the three history lengths; every _R_ 2 generates 32 tokens. 













Solo and co-running calibration supplies SDEP’s preparation and service estimates. The nine choices compare the two fixed policies with SDEP. All 27 executions match their own backend’s sequential reference tokens and full first-step logits. 

**Online dispatch on QCS6490.** On QCS6490, two streams each contain eight frames and four queries, with 128 output tokens per query. OneVision-0.5B uses INT4 language weights; fresh visual encoding runs through QNN (Qualcomm Technologies, Inc., 2026a) on the Hexagon NPU (Qualcomm Technologies, Inc., 2026c) with 8-bit weights and 16-bit activations, followed by the trained CPU projector. All dispatch policies use the same arrival trace, engine allocation, and initial cost estimates. Idle-first selects an idle lane; reuse-first favors the lane holding the context; SDEP selects the lane with the lowest _W_ + _P_ + _S_ . 

The dense trace releases frames at one-second intervals, offsets the two streams by 50 ms, and issues queries just after frames 2, 4, 6, and 8. Table 9 reports means over five runs. Request throughput includes visual processing, context preparation, state handoff, and generation; TTFT runs from query arrival to the first token. CrossInfer reduces mean TTFT by 8.98% relative to CPU-only with retained context. On sparse and burst traces, the reductions are 17.91% and 14.49%, respectively. 

_Table 9._ Online dispatch on QCS6490: request throughput and mean TTFT over five runs of the dense two-stream trace. Both single-lane baselines retain context.

| Configuration | Throughput (req/s) | Mean TTFT (s) |
|---|---|---|
| CPU-only | 0.15811 | 23.877 |
| GPU-only | 0.11250 | 31.741 |
| Idle-first | 0.14699 | 22.985 |
| Reuse-first | 0.10976 | 32.738 |
| CrossInfer | 0.15773 | **21.732** |


### G.7 Execution Modes with OneVision-7B and FastVLM-0.5B

Figure 8(d) uses INT4 language weights with block size 64 and greedy generation on RK3588. Model-specific visual embeddings are prepared before timing: OneVision-7B uses its trained SigLIP/projector to produce 197 rows of 3584 values per frame, and FastVLM-0.5B (Vasu et al., 2025) uses its FastViTHD/projector to produce 256 rows of 896 values. Table 10 gives the absolute request rates and mean TTFT. The CPU and GPU lanes run at similar rates with OneVision-7B, whereas FastVLM-0.5B runs faster on the CPU. 

For Concurrent Sequence Generation, four independent visual requests arrive together, each building its own context. The combined configuration assigns two requests to each lane. Throughput uses the shared batch wall clock, and TTFT starts at batch release, including queueing. For Stateful Streaming Generation, two distinct frames arrive at 0 and 2 s, with a query 1 ms after each frame, bound to _C_ 1 and _C_ 2 respectively. Single-lane configurations retain the history. In the combined configuration, OpenCL ingests each frame and exports its context for CPU import and generation. TTFT starts at each query’s scheduled arrival. 


_Table 10._ RK3588 execution modes with OneVision-7B and FastVLM-0.5B, using precomputed visual embeddings. Each concurrent request generates 32 tokens; each stateful query generates 64. CPU+GPU sequential uses the same ingestion, state-transfer, and answer paths as CrossInfer, but waits for the previous answer before ingesting the next frame. 

| Configuration | OneVision-7B Req/s | OneVision-7B Mean TTFT (s) | FastVLM-0.5B Req/s | FastVLM-0.5B Mean TTFT (s) |
|---|---|---|---|---|
| *Concurrent Sequence Generation* | | | | |
| CPU-only | 0.04664 | 46.592 | 0.53015 | 4.074 |
| GPU-only | 0.04727 | 44.653 | 0.32787 | 6.565 |
| CrossInfer | **0.06021** | **33.267** | **0.72757** | **3.073** |
| *Stateful Streaming Generation* | | | | |
| CPU-only | 0.03517 | 27.622 | 0.39184 | 1.535 |
| GPU-only | 0.03337 | 27.254 | 0.28519 | 2.079 |
| CPU+GPU sequential | 0.03427 | 26.930 | 0.38469 | 1.709 |
| CrossInfer | **0.04304** | **21.471** | **0.43790** | **1.385** |




For OneVision-7B, the next frame’s prefill overlaps the CPU’s answer to the previous query, and the second query’s TTFT falls by 11.0 s, from 40.83 s with CPU-only to 29.84 s. All eight concurrent outputs match their own-lane references, and all four stateful outputs match the sequential execution of the same GPU-to-CPU path, including every first-step logit. Corresponding _C_ 1 and _C_ 2 prefixes have bit-identical per-layer K/V tensors under sequential and overlapped execution: all 28 layers for OneVision-7B and all 24 for FastVLM-0.5B. 

### G.8 Execution Modes on QCS6490

On Qualcomm QCS6490 (Qualcomm Technologies, Inc., 2025), we evaluate OneVision-0.5B, FastVLM-0.5B, and FastVLM-1.5B end to end, encoding every frame on the device (Figure 8(d)). The Qualcomm AI Engine Direct SDK (QNN) (Qualcomm Technologies, Inc., 2026a) runs the visual encoders on the Hexagon NPU (Qualcomm Technologies, Inc., 2026c) with 8-bit weights and 16-bit activations, and the CPU runs the trained projectors. OneVision-0.5B’s SigLIP encoder executes as seven NPU partitions, and pooling yields 197 rows per frame. FastVLM’s full visual encoder runs on the NPU, producing 256 rows per frame. Language execution uses MNN (Jiang et al., 2020) with INT4 weights on the CPU and, through OpenCL, on the Adreno GPU (Qualcomm Technologies, Inc., 2026b), with greedy generation. Every configuration generates 128 tokens per query, with EOS termination disabled. 

_Table 11._ QCS6490 request throughput (req/s) with on-device visual processing and 128 output tokens per query. CPU+GPU sequential is defined as in Table 10. 

| Configuration | OneVision-0.5B | FastVLM-0.5B | FastVLM-1.5B |
|---|---|---|
| *Concurrent Sequence Generation* | | | |
| CPU-only | 0.2145 | 0.2143 | 0.0765 |
| GPU-only | 0.1690 | 0.1622 | 0.0744 |
| CrossInfer | **0.2453** | **0.2491** | **0.0897** |
| *Stateful Streaming Generation* | | | |
| CPU-only | 0.1545 | 0.1488 | 0.0572 |
| GPU-only | 0.1112 | 0.0974 | 0.0522 |
| CPU+GPU sequential | 0.1418 | 0.1251 | 0.0540 |
| CrossInfer | **0.1713** | **0.1553** | **0.0671** |



_Table 12._ QCS6490 accuracy (%) on 200 single-frame OVO questions per model. CPU columns vary language-weight precision with the same visual frontend. The last column uses INT4 language weights and GPU-built context imported for CPU generation. 

| Model | CPU INT4 | CPU INT8 | CPU FP16 | GPU→CPU INT4 |
|---|---|---|---|---|
| OneVision-0.5B | 47.0 | 59.0 | 58.0 | 50.5 |
| FastVLM-0.5B | 69.5 | 75.5 | 74.0 | 70.5 |
| FastVLM-1.5B | 74.0 | 72.0 | 73.0 | 72.5 |




Concurrent Sequence Generation serves four requests with distinct frames and questions. Stateful Streaming Generation ingests eight frames arriving one second apart and answers four queries bound to _C_ 2, _C_ 4, _C_ 6, and _C_ 8. As on RK3588, OpenCL ingests each frame and exports its context, and the CPU imports it to answer. Table 11 gives the absolute request rates. The CPU is the faster single lane for all three models. Ingestion during generation raises request throughput by 20.8–24.3% over CPU+GPU sequential. Ingestion overlaps decoding for 10.55, 13.82, and 26.51 s with OneVision-0.5B, FastVLM-0.5B, and FastVLM-1.5B, respectively. 

In all 24 comparisons, eight per model, outputs match token IDs and complete first-step logits: each concurrent request matches its own lane’s reference, and each streaming answer matches sequential execution on the same GPU-to-CPU path. 

GPU-to-CPU generation achieves task accuracy comparable to CPU-local INT4 (Table 12), with KV imported for all 600 task queries. 


### G.9 State Handoff

**RK3588.** Figure 11(c) compares CPU incremental replay with import of ready OpenCL contexts for three OneVision-0.5B W8 queries. Each frame has 197 prepared visual rows; each answer generates eight tokens. Mean time to the first token falls from 1482 to 319 ms. Repeated queries of each imported version match every token and first-step logit in all three comparisons. 

**M4 Max.** Table 2(a) uses Qwen2.5-VL-3B Q4_K_M and 200 single-frame OVO queries with fixed 384×384 images. MLX prepares 196 visual tokens per image. CPU-local, Metal-local and CPU-to-Metal paths receive the same visual embeddings, questions, and option order. The CPU root is exported before the question; Metal imports it, prefills the question, and emits one greedy choice token. 








### G.10 Integrated Multi-Stream Execution

The two-stream evaluation uses OneVision-0.5B with INT8 language weights and FP16 SigLIP vision on RK3588. Two OVO video clips supply eight frames each, and each query binds the context version covering the frames that arrived before it. Generation is greedy. Each frame passes through the NPU visual encoder and trained projector, then pooling produces 197 visual rows. 

_Table 13._ Two-stream RK3588 request throughput (req/s) and mean TTFT (s). Parentheses give throughput SD over three runs for the fixed-112-token setting.

| Configuration | 112 tokens req/s | 112 tokens TTFT | EOS, 128-token cap req/s | EOS, 128-token cap TTFT |
|---|---|---|---|---|
| Naive Parallelism | 0.1261 (0.0016) | 17.01 | 0.118 | 16.96 |
| CPU, reuse | 0.1341 (0.0004) | 17.27 | 0.134 | 15.11 |
| GPU, reuse | 0.1191 (0.0007) | 19.37 | 0.119 | 18.30 |
| CrossInfer | **0.1604** (0.0013) | **11.25** | **0.147** | **12.14** |

All four configurations use the same arrival trace, and the timed window includes visual encoding, projection, initial context preparation, state handoff, queueing, and generation. CrossInfer retains separate histories for the two streams and uses SDEP to schedule context ingestion and query execution, with one shared queue per engine. Published query-visible contexts remain fixed as ingestion advances. 

In the run of Figure 10(c,d), every answer generates 112 tokens and each configuration runs three times. Each stream releases its eight frames at four-second intervals, with the second stream starting 50 ms after the first. Four queries per stream arrive 1 ms after frames 2, 4, 6, and 8 and bind _C_ 2, _C_ 4, _C_ 6, and _C_ 8. Arrivals follow this schedule independently of answer completion. Table 13 gives request throughput and mean TTFT. Against CPU reuse, CrossInfer lowers p95 TTFT from 27.64 to 17.59 s, p95 query completion from 31.62 to 21.94 s, and session time from 59.67 to 49.89 s. Ingestion of new context overlaps decoding from earlier versions for 5.80 s on average. Across the integrated runs, all 168 answers reproduce the token IDs and complete first-step logits of sequential execution along the same backend path. 

The EOS-terminated configuration in Figure 19 uses the same arrival schedule and a 128-token cap. CrossInfer raises request throughput by 9.3% and cuts mean TTFT by 19.6% relative to CPU reuse, and gains 24.8% over Naive Parallelism. Seven answers import the GPU’s KV state and run on CPU; one runs on OpenCL. CPU and GPU decode different streams concurrently for 7.66 s, and within a stream, new-frame ingestion also overlaps an earlier answer. The longest TTFT falls from 26.89 s with CPU reuse to 22.06 s. All eight answers in each configuration reproduce the token IDs and complete first-step logits of sequential execution along the same backend path. 

_Figure 19._ Both execution modes in the EOS-terminated two-stream RK3588 configuration. Colors identify the streams. Solid language intervals ingest frames; hatched intervals process queries, including query prefill and generation. Query labels identify the bound context version. Vision and projection process all sixteen arriving frames. 


## H Stage Costs and Second-Lane Decoding on M4 Max

These measurements run the Qwen2.5-VL-3B language model with Q4_K_M weights on Apple M4 Max. Metal leads the CPU at every stage, by 7.99× in 1024-token prefill but only 1.69× in decoding, close to its 1.62× lead in sequential reads (Table 14). 

_Table 14._ CPU and Metal on Apple M4 Max for the Qwen2.5-VL-3B language model.

| Measurement | CPU | Metal | Metal/CPU |
|---|---|---|---|
| Sequential read, 1 GiB (GB/s) | 286.82 | 463.77 | 1.62× |
| Prefill, 1024 tokens (tok/s) | 270.91 | 2163.41 | 7.99× |
| Decode, 32-token prefix (tok/s) | 90.51 | 152.51 | 1.69× |

Each lane decodes a separate sequence from a retained prefix, alone and co-running, with three runs per configuration (Table 15). At a 1024-token prefix, co-running lowers Metal from 149.09 to 140.53 tok/s while the CPU contributes 59.11 tok/s, so the two lanes deliver 199.64 tok/s, 33.9% more than Metal alone. A stage-cost model calibrated before this operating point was measured predicts 204.28 tok/s, 2.32% above the measured rate, and chooses co-running. Figure 8(c) marks the prediction. In the prefill and generation sweep of Figure 8(a), the CPU lane serves 0.125 req/s against 1.768 req/s on Metal at 1024 prefill tokens and eight output tokens. 

## I State-Driven Execution Planning

The M4 Max live stream uses Qwen2.5-VL-3B with Q4_K_M language weights, 32 frames arriving at 1 fps, and 128 generated tokens per query. One query arrives 1 ms after each frame and binds the context version ending at that frame, giving 32 queries per run. Frames and queries arrive on this schedule independently of answer completion. Core ML visual encoding passes embeddings through IOSurface and TABM into the language session. Metal retains the stream context and prefills questions; phase-level state continuation lets the CPU import an answer branch after query prefill and decode it. 






_Table 15._ Decode throughput (tok/s) on Apple M4 Max with each lane decoding from a retained prefix, alone and co-running. The gain is over Metal alone. 

|Prefix|CPU|Metal|CPU+Metal|Gain|
|---|---|---|---|---|
|32 tokens|90.51|152.51|208.16|36.5%|
|1024 tokens|82.89|149.09|199.64|33.9%|



_Table 16._ Live-stream TTFT on M4 Max with context reuse.

|Configuration|Mean (s)↓|p95 (s)↓|
|---|---|---|
|GPU-only|1.607|3.56|
|SDEP without phase-level continuation|0.591|1.21|
|CrossInfer|**0.528**|**0.86**|






_Figure 20._ M4 Max query TTFT and SDEP paths across three runs. Metal _→_ CPU uses Metal prefill and CPU decoding. 


The implementation updates the service deficit at each query arrival, subtracting 90% of the observed inter-query interval from predicted ingestion and answer work. Offload credit counts source work avoided minus export cost. 


Against GPU-only execution with context reuse, CrossInfer lowers mean TTFT by 67%, from 1.607 to 0.528 s, raises answer rate by 9.3%, and reduces p95 full-answer latency by 20.0%. All 96 queries receive their first token within one second. Table 16 reports mean and p95 TTFT. The CrossInfer results average three runs. Adding phase-level state continuation to SDEP reduces mean TTFT from 591 to 528 ms and p95 full-answer latency from 3.882 to 3.643 s, while answer rate rises from 0.944 to 0.978 req/s. 

The backlog experiments use the same model, precision, and visual pipeline, with all 32 frames and their queries available at time zero. The three workloads use one query per frame with 64-token answers, one query per four frames with 32-token answers, and one query per frame with 128-token answers: 32, 8, and 32 queries, respectively. Each query binds the history ending at its designated frame, and each workload runs three times. 

At the 64-token point, context handoff at the current version raises throughput from 1.534 to 1.92 req/s. Letting answers read their bound versions while ingestion advances increases it to 2.03 req/s, and completion-time dispatch reaches 2.078 req/s. Across the three backlog loads, throughput gains reach 35%. The live-stream mechanism sequence reduces p95 TTFT from 3.56 to 2.34 s with completion-time dispatch, to 1.21 s with rate-aware capacity, and to 0.86 s with phase-level state continuation. 

All 96 answers match their own sequential path in output tokens, root positions, and first-continuation logits. All 96 visual-token handoffs retain zero-copy execution through IOSurface and TABM.
