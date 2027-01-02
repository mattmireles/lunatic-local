# Dispatch Overhead, Not Kernel Quality: The Performance Bottleneck in Single-Stream WebGPU LLM Inference

> **Paper metadata**
>
> - **Authors:** Jędrzej Maczan
> - **Venue/status:** Accepted at the MOSS and Efficient Reasoning workshops, COLM 2026
> - **Published:** arXiv 2026-08-09; revision 2026-10-26
> - **Identifier:** arXiv:2608.08730v3
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2608.08730v3)
> - **Ingest source:** `README/Papers/pdfs/dispatch-overhead-not-kernel-quality-the-performance-bottleneck-in-single-stream-webgpu-llm-inferenc.pdf` ([PDF](https://arxiv.org/pdf/2608.08730))
> - **Source SHA-256:** `8f42ebc0e2c317fab6fa6cc64779d2bf75226b5aaf8076d0987545b8e3b28371`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — E · Which operations keep useful traffic below the streaming rate?
- [GPU-Resident Speculative Decoding for In-Browser LLM Inference with WebGPU](./gpu-resident-speculative-decoding-for-in-browser-llm-inference-with-webgpu.md) — Separate browser dispatch overhead from device computation.

---

# Dispatch Overhead, Not Kernel Quality: The Performance Bottleneck in Single-Stream WebGPU LLM Inference

Jędrzej Maczan  
Independent Researcher  
Poland  
jedrzej@maczan.pl

## Abstract

Large Language Models are increasingly deployed in resource-constrained, single-stream settings, from internet browsers to edge devices, where requests arrive one at a time at batch size 1 rather than in large batches. In this regime, where WebGPU serves as a modern cross-platform standard, per-operation dispatch overhead, rather than kernel compute, can dominate inference cost, yet it remains poorly characterized.

In this work, we introduce a sequential-dispatch measurement method and show that naive single-operation measurements overestimate per-dispatch cost by conflating dispatch with synchronization. Using our method, we measure the per-dispatch cost and show that it is independent of data type used. Through a controlled fusion experiment, we show that the dispatch overhead, not kernel quality, is the bottleneck at batch size 1, and isolate the dispatch count as the cause.

We conclude that at batch size 1, the effective approach to LLM inference optimization in WebGPU is reducing dispatch count. Our findings point to dispatch amortization, in the inference engines and in the WebGPU specification, as a path to practical browser-based inference.

## 1 Introduction

Large Language Models (LLMs) are increasingly deployed outside the datacenters, like in web browsers (MLC-AI, 2024) and on the edge (Cai et al., 2026; Kodavanti et al., 2026). WebGPU has emerged as the cross-platform standard enabling this, exposing a common interface across diverse hardware. Performance engineering for these systems has followed familiar paths: quantization (Frantar et al., 2023; Lin et al., 2024; Dettmers et al., 2022), kernel optimization (Dao et al., 2022; Hidaka, 2024; Nuss, 2024), and memory efficiency (Kwon et al., 2023). To our knowledge, however, no study characterizes the cost of WebGPU _operation dispatch_ in the context of machine learning inference.

WebGPU-based inference is hard in ways native execution is not. WebGPU code, like any code running in a browser, must meet high security standards that clash with the need for raw performance: every operation is validated before execution (W3C GPU for the Web Working Group, 2024a). The execution environment is sandboxed and cannot be controlled by the inference engine, because it inherits whatever limits the browser imposes. And because the engine cannot reason about the target hardware, kernel (WGSL shader (W3C GPU for the Web Working Group, 2024b)) hyperparameters must be chosen from a “safe” set of general heuristics rather than tuned per device, as in LlamaWeb (Levine et al., 2026). Factors like these give rise to performance challenges distinct from native inference, and require new ways of measuring performance.

We find that the wall-clock measurements of operation performance overestimate per-dispatch cost by ∼20x, by conflating dispatch with synchronization. Each operation, when measured in isolation, carries a significant GPU-CPU synchronization cost that real autoregressive decoding incurs only once per token, not once per operation. Concretely, we introduce a **sequential-dispatch measurement method**: $N$ operations are dispatched together and synchronized only once at the end, which isolates the true cost of a single dispatch. On Dawn (Google, 2024), the 497 µs single-operation measurement is dominated by synchronization (450 µs), with 24–36 µs dispatch cost on Vulkan and 32–71 µs on Metal. These times are identical for float32 and float16.

Figure 1: Naive single-operation measurement overestimates per-dispatch cost by conflating dispatch with synchronization. The figure compares the single-operation measurement with our sequential measurement, which amortizes that one-time synchronization away.

Knowing how to measure dispatch cost, we ask how much does dispatch actually affect performance? We test this in the area of kernel fusion, which Levine et al. (2026) explicitly left for the future work. We find that fused kernels, using the _same_ WGSL shaders and saving a negligible amount of memory traffic, improve throughput by 53% while cutting dispatches from 876 to 564. That fusion improves throughput is well known (Snider & Liang, 2023; Shi et al., 2023). Our contribution is the _controlled isolation_ of dispatch count as the cause, and ruling out the kernels (shaders) quality and memory-bandwidth explanations that fusion is usually credited with. At batch size 1, the effective approach to LLM inference optimization in WebGPU is to reduce dispatch count, not to optimize kernels (Cheng et al., 2025; Dong et al., 2026).

## 2 Related Work

**Browser-based LLM inference.** The adoption of WebGPU and the rise of LLMs has produced several inference engines targeting browsers, including WebLLM (MLC-AI, 2024), Transformers.js (Hugging Face, 2024), and most recently LlamaWeb. The engines focus on quantization, kernels and their tradeoff between performance and portability, and memory efficiency. Levine et al. (2026) reports state-of-the-art decode throughput and provides an extensive study on multiple kinds of hardware. They explicitly leave kernel fusion to reduce dispatch overhead as future work, which is the gap we address in our experiment. WeInfer (Chen et al., 2025) targets the synchronization stage by postponing GPU-CPU read across tokens, while our work characterizes and reduces the dispatch overhead within each forward pass. The synchronization WeInfer optimizes is the one our sequential method amortizes. Thus, it makes our two studies complementary. Unlike WeInfer, which reports the aggregated speedups, we isolate dispatch count as the bottleneck through a controlled experiment.

**Dispatch and launch overhead.** On native APIs, kernel launch overhead is well studied: for example a latency of CUDA kernels launch is a few microseconds and can be amortized further with CUDA Graphs (NVIDIA, 2024). Vulkan’s design (Khronos Group, 2024) tries to reduce the CPU overhead relative to OpenGL. A recent work quantifies its impact on LLM inference (Maczan, 2026). Vellaisamy et al. (2025) characterize kernel launch overhead on GPU-CPU line and find that systems remain CPU-bound at low batch sizes. Dong et al. (2026) reports that launch overhead alone can account for 14.6% of end-to-end decode latency in production serving. We provide the analogous characterization for WebGPU. For the reference, in Figure 2 we present WebGPU dispatch model overview.

Figure 2: The WebGPU dispatch model and the two measurement methods. In WebGPU, each operation is encoded, has its resources bound, and is submitted to the queue, after which the GPU executes and a GPU-CPU synchronization returns the results. Naive single-operation timing spans one encode-through-synchronize round trip and folds the one-time synchronization into the per-dispatch measurement, overestimating the results by up to ∼20×. Our sequential method issues $N$ dispatches and synchronizes only once at the end, isolating the true marginal cost of a single dispatch.

**Kernel fusion and megakernels.** In deep learning compilers and inference engines, operation/kernel fusion is a standard technique for reducing memory traffic and launch overhead (Dao et al., 2022; Chen et al., 2018; Snider & Liang, 2023; Shi et al., 2023). Pushed to its limit, the megakernels line of work (Jin et al., 2026) fuses the entire into a single kernel to eliminate launch overhead (Cheng et al., 2025; Spector et al., 2025; Dong et al., 2026). Vellaisamy et al. (2025) shows the potential of this method to mitigate the bottleneck in LLM inference specifically. In our study, we use fusion as an instrument in isolating dispatch count as the cause of the observed throughput gains.

## 3 Background

WebGPU is the modern cross-platform successor to graphics standards like OpenGL and WebGL, providing a common interface to the major native APIs (Vulkan, Metal, Direct3D) across all major browsers and as standalone native implementations - Dawn (Google, 2024) and wgpu (gfx-rs Community, 2024). Unlike the graph-submission model of WebNN (W3C Web Machine Learning Working Group, 2026), which amortizes per-operation dispatch by lowering a whole network graph to an OS-level runtime, the WebGPU API does not. WebGPU follows a deferred command-buffer model. Operations are encoded into command buffers, connected using bind groups, submitted to a queue, and synchronized with explicit waits or buffer mappings. Each dispatch adds an overhead from encoder creation, bind group setup, and queue submission. Autoregressive LLM decoding at batch size 1 is built from hundreds of such small dispatches per token, with a required GPU-CPU synchronization for token selection. In such setup, per-dispatch overhead is a significant factor of LLM inference performance.

## 4 Method

We make all the measurements using _torch-webgpu_ (Maczan, 2025), an open-source out-of-tree PrivateUse1-based (PyTorch Contributors, 2023) PyTorch (Ansel et al., 2024) backend and compiler for WebGPU. It compiles models to WGSL shaders and executes them with Dawn. Its simplicity makes per-dispatch measurements and fusion experiments straightforward and reproducible by the research community.

Figure 3: Our controlled fusion experiment isolates dispatch count and identifies it as the performance lever.

### 4.1 Sequential-dispatch measurement

The naive way to measure dispatch cost is to time a single operation end to end, from encode, through resources binding, submit, actual computation to a synchronization. This measurement conflates two distinct costs of the dispatch itself and a full GPU-CPU synchronization, and attributes both to the dispatch. In real decoding, however, synchronization happens only once per token. Our sequential-dispatch method mirrors this behavior. We submit $N$ identical dispatches with a single synchronization at the end and then divide the total time by $N$. The one-time synchronization is amortized and leaves the true marginal cost of one dispatch. We apply this across four GPU vendors (NVIDIA, AMD, Apple, Intel) and multiple WebGPU implementations (Dawn, wgpu-native), on Vulkan and Metal backends.

### 4.2 Measuring the performance impact of dispatch

To test whether dispatch overhead, not kernel quality, limits throughput at batch size 1, we run a controlled kernel fusion experiment. We fuse groups of operations so the dispatch count per forward pass drops from 876 to 564, while keeping the underlying computation unchanged. Because the WGSL shaders are essentially unchanged, any throughput difference cannot be attributed to improved kernel quality. Similarly, fusion eliminates only a small amount of intermediate memory traffic (about 1.8 MB, under 1 µs), so the difference cannot be attributed to reduced memory traffic. The only variable that changes meaningfully is the number of dispatches. We report this experiment on our reference setup (NVIDIA RTX 5090 32 GB, Dawn, Vulkan, float32).

### 4.3 Characteristics of WebGPU dispatch

To understand the characteristics of dispatch itself, we measured different steps of WGSL shaders dispatch. In figure 4 we present the breakdown of averaged measurements of operations specific to WebGPU during dispatch. We find it informative in context of future decisions regarding WebGPU API design and its implementations.

## 5 Results

### 5.1 True per-dispatch cost is far below naive estimates

Figure 1 compares single-operation and sequential measurements. Single-operation measurements overestimate per-dispatch cost by roughly 20x on native Dawn and more on Chrome and Safari, since it folds in a 450 µs synchronization cost that decoding pays only once per token. The sequentially measured cost is 24–36 µs on Vulkan and 32–71 µs on Metal, and is consistent across four GPU vendors on the same backend. Because a dispatch cost reflects command encoding and submission rather than the arithmetic the kernel performs, it is independent of data type (identical for float32 and float16), and we attribute it to the WebGPU API.

Figure 4: Per-dispatch overhead breakdown. Command buffer submission (Submit) is the dominant source of overhead - taking about 40% of total CPU time - 12.9 µs per dispatch. Encoder creation and completion contribute an additional 12.5 µs combined, while pipeline setup, bind-group binding, and dispatch invocation are a comparatively small costs (<1.5 µs each). We identify command buffer submission as the primary bottleneck. This result supports our claim that reducing dispatch count is more impactful than further optimizing pipeline or binding operations.

### 5.2 Dispatch count, not kernel quality, is the bottleneck

Figure 3 shows the controlled fusion experiment results. Reducing dispatches from 876 to 564, with the same WGSL shaders and negligible memory savings, improves throughput by 53% (Time to First Token (TTFT) drops from 71.4 ms to 41.6 ms). Since kernel quality and memory traffic are held constant by construction, we attribute the improvement to the 312 fewer dispatches. This isolates per-operation dispatch overhead, not kernel quality, as the bottleneck at batch size 1. This result is consistent with the broader observation that highly optimized individual kernels do not proportionally improve end-to-end throughput at batch size 1 - when per-operation overhead dominates, kernel speed is not the binding constraint.

## 6 Discussion

The conventional performance optimization levers, such as writing better kernels, quantization, improving the memory layout, are not sufficient in case of inference using WebGPU. The binding constraint is the number of dispatches and the per-operation overhead added by each of them. The practical implication is that fusion, which reduces dispatch count, even if without any other additional computation improvements, is among the high value WebGPU-specific optimizations available. With this finding, we fill the missing kernel fusion research impact for WebGPU, left for the future work by Levine et al. (2026). Because per-dispatch cost is a property of the WebGPU API rather than of any particular model or shader, the deeper improvements might require changes in WebGPU specification itself. Dispatch amortization, mechanisms analogous to command-graph capture and replay (as in CUDA Graphs), would help avoid re-validating and re-submitting every operation. We recognize that such changes are non-trivial and have to be weighed against the browser security model, that motivates per-operation validation in the first place.

**Scope.** The causal fusion experiment, on a single reference platform (RTX 5090, Dawn, Vulkan) at batch size 1 with float32, should be read as evidence on this platform and regime rather than a universal claim. Batch sizes greater than one, where kernel compute begins to dominate, are left for future work.

## References

- Jason Ansel, Edward Yang, Horace He, Natalia Gimelshein, Animesh Jain, Michael Voznesensky, Bin Bao, Peter Bell, David Berard, Evgeni Burovski, et al. PyTorch 2: Faster machine learning through dynamic python bytecode transformation and graph compilation. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)_, 2024. doi: 10.1145/3620665.3640366.

- Guanyu Cai, Ruiming Tian, Lang Yang, Yunzhe Jia, Lingkun Li, and Jiliang Wang. Efficient inference for edge large language models: A survey. _Tsinghua Science and Technology_, 31(3): 1365–1380, 2026. doi: 10.26599/TST.2025.9010166.

- Tianqi Chen, Thierry Moreau, Ziheng Jiang, Lianmin Zheng, Eddie Yan, Haichen Shen, Meghan Cowan, Leyuan Wang, Yuwei Hu, Luis Ceze, Carlos Guestrin, and Arvind Krishnamurthy. TVM: An automated end-to-end optimizing compiler for deep learning. In _Proceedings of the 13th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_, 2018.

- Zhiyang Chen, Yun Ma, Haiyang Shen, and Mugeng Liu. WeInfer: Unleashing the power of WebGPU on LLM inference in web browsers. In _Proceedings of the ACM Web Conference (WWW)_, 2025. doi: 10.1145/3696410.3714553.

- Xinhao Cheng, Zhihao Zhang, Yu Zhou, Jianan Ji, Jinchen Jiang, Zepeng Zhao, Ziruo Xiao, Zihao Ye, Yingyi Huang, Ruihang Lai, Hongyi Jin, Bohan Hou, Mengdi Wu, Yixin Dong, Anthony Yip, Songting Wang, Wenqin Yang, Xupeng Miao, Tianqi Chen, and Zhihao Jia. Mpk: A compiler and runtime for mega-kernelizing tensor programs, 2025. URL https://arxiv.org/abs/2512.22219.

- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. FlashAttention: Fast and memory-efficient exact attention with IO-awareness. In _Advances in Neural Information Processing Systems (NeurIPS)_, volume 35, 2022.

- Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. LLM.int8(): 8-bit matrix multiplication for transformers at scale. In _Advances in Neural Information Processing Systems (NeurIPS)_, volume 35, 2022.

- Wenxin Dong, Mingqing Hu, Guanghui Yu, Qiang Fu, Peng Xu, Hui Xu, Yue Xing, Xuewu Jiao, Shuanglong Li, and Lin Liu. Ada-MK: Adaptive megakernel optimization via automated DAG-based search for LLM inference, 2026. URL https://arxiv.org/abs/2605.11581.

- Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. GPTQ: Accurate post-training quantization for generative pre-trained transformers. In _International Conference on Learning Representations (ICLR)_, 2023.

- gfx-rs Community. wgpu: Safe and portable GPU abstraction in Rust. https://wgpu.rs/, 2024.

- Google. Dawn: WebGPU implementation for Chromium. https://dawn.googlesource.com/dawn, 2024.

- Masatoshi Hidaka. webgpu-blas: WebGPU-accelerated BLAS operations. https://github.com/milhidaka/webgpu-blas, 2024.

- Hugging Face. Transformers.js: State-of-the-art machine learning for the web. https://huggingface.co/docs/transformers.js, 2024.

- Hongyi Jin, Bohan Hou, Guanjie Wang, Ruihang Lai, Jinqi Chen, Zihao Ye, Yaxing Cai, Yixin Dong, Xinhao Cheng, Zhihao Zhang, Yilong Zhao, Yingyi Huang, Lijie Yang, Jinchen Jiang, Gabriele Oliaro, Jianan Ji, Xupeng Miao, Vinod Grover, Todd C. Mowry, Jia Zhihao, and Tianqi Chen. Event tensor: A unified abstraction for compiling dynamic megakernel, 2026. URL https://arxiv.org/abs/2604.13327.

- Khronos Group. Vulkan 1.3 specification. https://registry.khronos.org/vulkan/specs/1.3/html/, 2024.

- Sravanth Kodavanti, Sowmya Vajrala, Srinivas Miriyala, Utsav Tiwari, Uttam Kumar, Utkarsh Mahawar Kumar, Achal Pratap Singh, Arya D, Narendra Mutyala, Vikram Nelvoy Rajendiran, Sharan Kumar Allur, Euntaik Lee, Dohyoung Kim, HyeonSu Lee, Gyusung Cho, and JungBae Kim. Unlocking the edge deployment and on-device acceleration of multi-lora enabled one-for-all foundational llm, 2026. URL https://arxiv.org/abs/2604.18655.

- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP)_, 2023. doi: 10.1145/3600006.3613165.

- Reese Levine, Rithik Sharma, Nikhil Jain, Abhijit Ramesh, Zheyuan Chen, Neha Abbas, James Contini, and Tyler Sorensen. Llamas on the web: Memory-efficient, performance-portable, and multi-precision llm inference with webgpu, 2026. URL https://arxiv.org/abs/2605.20706.

- Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. AWQ: Activation-aware weight quantization for on-device LLM compression and acceleration. In _Proceedings of Machine Learning and Systems (MLSys)_, 2024.

- Jędrzej Maczan. torch-webgpu - PyTorch compiler and WebGPU runtime. https://github.com/jmaczan/torch-webgpu, October 2025. Version 1.0.0.

- Jędrzej Maczan. Characterizing webgpu dispatch overhead for llm inference across four gpu vendors, three backends, and three browsers, 2026. URL https://arxiv.org/abs/2604.02344.

- MLC-AI. WebLLM: High-performance in-browser LLM inference engine. https://github.com/mlc-ai/web-llm, 2024.

- Zach Nuss. Optimizing a WebGPU matmul kernel for 1TFLOP+ performance. https://www.nuss-and-bolts.com/p/optimizing-a-webgpu-matmul-kernel, 2024.

- NVIDIA. CUDA graphs. https://developer.nvidia.com/blog/cuda-graphs/, 2024.

- PyTorch Contributors. Facilitating new backend integration by PrivateUse1. PyTorch Tutorials, 2023. URL https://docs.pytorch.org/tutorials/advanced/privateuseone.html. Created Oct 3, 2023; last updated May 14, 2026; accessed June 11, 2026.

- Yining Shi, Zhi Yang, Jilong Xue, Lingxiao Ma, Yuqing Xia, Ziming Miao, Yuxiao Guo, Fan Yang, and Lidong Zhou. Welder: Scheduling deep learning memory access via tile-graph. In _17th USENIX Symposium on Operating Systems Design and Implementation (OSDI 23)_, pp. 701–718, Boston, MA, 2023. USENIX Association. ISBN 978-1-939133-34-2. URL https://www.usenix.org/conference/osdi23/presentation/shi.

- Daniel Snider and Ruofan Liang. Operator fusion in XLA: Analysis and evaluation, 2023. URL https://arxiv.org/abs/2301.13062.

- Benjamin Spector, Jordan Juravsky, Stuart Sul, Owen Dugan, Dylan Lim, Dan Fu, Simran Arora, and Chris Ré. Look Ma, no bubbles! Designing a low-latency megakernel for Llama-1B. https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles, May 2025. Hazy Research blog, Stanford University.

- Prabhu Vellaisamy, Thomas Labonte, Sourav Chakraborty, Matt Turner, Samantika Sury, and John Paul Shen. Characterizing and optimizing LLM inference workloads on CPU-GPU coupled architectures, 2025. URL https://arxiv.org/abs/2504.11750.

- W3C GPU for the Web Working Group. WebGPU specification. W3C Working Draft, World Wide Web Consortium. https://www.w3.org/TR/webgpu/, 2024a.

- W3C GPU for the Web Working Group. WebGPU shading language (WGSL) specification. W3C Working Draft, World Wide Web Consortium. https://www.w3.org/TR/WGSL/, 2024b.

- W3C Web Machine Learning Working Group. Web neural network API. W3c candidate recommendation draft, World Wide Web Consortium (W3C), January 2026. URL https://www.w3.org/TR/webnn/.
