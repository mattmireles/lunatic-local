# M2K: Making the Model-Kernel Interface Explicit for Reliable CUDA Kernel Verification

> **Paper metadata**
>
> - **Authors:** Mengting He, Shihao Xia, Haomin Jia, Wenfei Wu, Linhai Song
> - **Published:** 2026-09-28; first posted to arXiv 2026-03-06
> - **Venue:** Proceedings of the ACM SIGOPS 32nd Symposium on Operating Systems Principles
> - **Identifier:** `DOI 10.1145/3830418.3843908; arXiv:2603.24595v2`
> - **Source URL:** https://doi.org/10.1145/3830418.3843908
> - **Edition:** doi:10.1145/3830418.3843908+arxiv:2603.24595v2
> - **Ingest source:** `README/Papers/pdfs/2026-he-m2k-making-model-kernel-interface-explicit.pdf`
> - **PDF SHA-256:** `661ed8abca4b158ca22192455ec94f420042d07aca1aad6c51a8774cd5e05281`
> - **HTML SHA-256:** `15c7490eb2eca0abab48ed2d68de5277426835fe469db6f0ff0e7b258d189a3e`
> - **Evidence Digest:** `173dda707cf3526eb445172b02cae9f9c5d6443d93118924d272539c1efcdb9b`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

Conference: ACM SIGOPS 32nd Symposium on Operating Systems Principles; September 29-October 02, 2026; Prague, Czech RepublicACM SIGOPS 32nd Symposium on Operating Systems Principles (SOSP ’26), September 29-October 02, 2026, Prague, Czech RepublicDOI: 10.1145/3830418.3843908ISBN: 979-8-4007-2585-2/2026/09CCS: Software and its engineering Empirical software validationCCS: Software and its engineering Software infrastructure

## Abstract.

Large language model (LLM) inference systems rely on CUDA kernels for core GPU computations, yet the interface between models and kernels is implicit and poorly specified. Models and kernels evolve independently and often make incompatible assumptions about tensor shapes and input sizes, leading to subtle memory bugs in CUDA kernels. These bugs can crash inference services, corrupt model weights, or be exploited by remote adversaries. Existing techniques either incur prohibitive runtime overhead, require specialized hardware, or fail to handle dynamic tensor shapes and variable kernel launch configurations, leaving the CUDA memory bugs largely unaddressed.

This paper presents M2K, a fully automated framework that makes the model-kernel interface explicit and leverages it to detect memory bugs in CUDA kernels used in LLM inference systems. M2K consists of two components. HFProbe traces model execution without GPU hardware, classifies kernel arguments into model-fixed and user-variable, and emits symbolic constraints that capture the interface. cuKLEE then performs symbolic execution on CUDA kernels to pinpoint memory bugs under the interface constraints, modeling tensors as disjoint memory regions and treating thread identifiers symbolically to scale to thousands of threads. In the evaluation, M2K discovers 181 previously unknown bugs in real LLM inference systems, while producing only nine false positives, demonstrating its effectiveness.

(Footnote †: cc-license: by)

## 1. Introduction

The rapid adoption of large language models (LLMs) has driven an explosion of inference workloads across chatbots (Adamopoulou and Moussiades, 2020b; Adamopoulou and Moussiades, 2020a; Dam et al., 2024), search (Lewis et al., 2020; Zhu et al., 2025), recommendation (Wu et al., 2024; Zhao et al., 2024b; Bao et al., 2023), copilots (Chen, 2021; Zheng et al., 2023; Jiang et al., 2024), scientific computing (Wang et al., 2023; Lewkowycz et al., 2022; Boiko et al., 2023), and countless other areas (Zhao et al., 2023; Bommasani, 2021; Bubeck et al., 2023). These services now operate at scale and serve real users, making LLM inference systems a critical part of modern computing infrastructure.

LLM inference systems rely on a layered software architecture. Model developers publish Python model files and weights (via Hugging Face (Face, 2026a)), which inference frameworks (_e.g._, vLLM (Kwon et al., 2023), SGLang (Zheng et al., 2024), Transformers (Face, 2026b)) load and execute. These frameworks manage inference requests and map high-level tensor operations in Python model code to host-side wrapper code. The wrapper code prepares CUDA kernel inputs and configures kernel launches. At the lowest layer, CUDA kernels perform the core linear algebra computation on the GPU. This separation enables independent development at each layer and accelerates system evolution.

However, the layered architecture introduces a fragile, implicit interface between models and CUDA kernels. The correctness of the system depends on assumptions made independently by the two sides, yet these assumptions are neither explicitly specified nor consistently enforced. The mismatch manifests in two ways. First, kernels may contain outright implementation errors in the intricate performance optimizations (_e.g._, vectorization, tiling), causing them to produce correct results only for specific tensor shapes, while silently performing out-of-bounds accesses for others. Second, kernels may impose implicit limits on input sizes (_e.g._, due to integer types used for index arithmetic or fixed-size internal buffers) that were safe when the kernel was written but are increasingly violated as models grow larger (Zhao et al., 2023) and inference sequences become longer (Team et al., 2024; Dao et al., 2022). Both classes of mismatch lead to kernel memory bugs (_e.g._, buffer overflows, integer overflows) that are difficult to catch, because they surface only under specific combinations of model architecture, runtime input, and kernel implementation.

These kernel memory bugs carry severe consequences. Out-of-bounds accesses and data races trigger “illegal memory access” errors on the GPU, potentially crashing the entire inference service (Park et al., 2021). More critically, recent work has shown that memory bugs on GPUs can be exploited to modify arbitrary GPU memory or achieve arbitrary code execution (Guo et al., 2024; Di et al., 2016; Miele, 2016). Since inference systems are exposed to the Internet and process user-controlled prompts, attackers can choose sequence length and influence server-side batching. As a result, exploitable memory bugs in CUDA kernels form a real attack surface that may allow attackers to compromise the host system or affect other service users, as demonstrated by our PoC exploits (He and Song, 2026b; He and Song, 2026a).

Existing techniques for detecting memory bugs in CUDA kernels fall short in this setting. Dynamic methods track metadata for GPU memory buffers and validate pointer dereferences at runtime (Tarek Ibn Ziad et al., 2023; NVIDIA, 2022; NVIDIA, 2025; Lee et al., 2022; Ziad et al., 2025; Zhang and Hou, 2022; Sullivan et al., 2023; Eizenberg et al., 2017; Zheng et al., 2011; Zheng et al., 2014; Li et al., 2014b; Di et al., 2018; Di et al., 2020). However, they either incur high overhead or require hardware extensions not yet widely available. More fundamentally, they analyze kernels in isolation from the models that invoke them, leading to both false positives and false negatives. Static tools (Betts et al., 2012; Li et al., 2010; Li et al., 2014a; Li et al., 2013a; Li et al., 2012; Pereira et al., 2016; Li et al., 2019; Mai et al., 2023; Chatterjee et al., 2025; Tong et al., 2024) cannot handle runtime-determined buffer sizes or the variability of kernel launch configurations, both of which are common in inference systems. Techniques for testing machine learning frameworks (Liu et al., 2023; Ou et al., 2025) mainly target the framework layer and cannot pinpoint CUDA kernel bugs. In short, no existing technique bridges the gap between model-level usage and kernel-level implementation to provide comprehensive memory-bug detection for CUDA kernels.

We make a key observation: the implicit, unspecified interface between models and CUDA kernels is not merely a source of kernel memory bugs—it is an _architectural weakness_ of current LLM inference stacks. Models and kernels evolve on independent release cycles, maintained by different teams with different assumptions, yet no contract governs what one side may assume about the other. Effectively detecting memory-safety bugs in CUDA kernels therefore requires making this interface explicit: we must understand how each model invokes its kernels and use that information to systematically verify two properties—whether model usage respects kernel limitations, and whether kernel implementations are safe under all inputs the model can produce.

Realizing this idea raises two key challenges. First, _how to automatically extract representative kernel usage patterns from a model._ Kernel arguments are jointly determined by model architecture, runtime configuration, and user-controlled inputs (_e.g._, sequence length, batch size). A practical solution must effectively characterize this combinatorial space of possible invocations to provide actionable guidance for CUDA kernel analysis. Second, _how to accurately and scalably verify CUDA kernels under the resulting usage conditions._ Kernels operate on tensors whose shapes are determined at runtime, a setting that existing static analyses handle poorly. Moreover, kernels execute across thousands of parallel threads, and naïvely enumerating those threads causes state explosion, making exhaustive verification infeasible.

Figure 1. An overview of M2K.

To address these challenges, we design M2K, a fully automated analysis framework that detects memory-safety issues in CUDA kernels as they are used by a given LLM model. M2K targets four types of bugs in CUDA kernels: buffer overflows, integer overflows, data races, and null-pointer dereferences, and supports the standard Hugging Face model format, covering the vast majority of publicly available LLMs. As shown in Figure 1, M2K consists of two major components: HFProbe and cuKLEE.

HFProbe “executes” each model without requiring GPU hardware. It profiles kernel invocations by simulating execution without running the kernels, thereby achieving high efficiency. It classifies kernel arguments into those fixed by the model architecture (_e.g._, hidden dimension) and those varying with user input (_e.g._, sequence length, batch size). HFProbe translates this classification into symbolic constraints that make the model-kernel interface explicit and passes them to cuKLEE for bug detection. In addition, HFProbe statically identifies all CUDA kernels reachable from a given model and automatically mutates the model’s configurations to trigger more kernels, ensuring comprehensive analysis.

cuKLEE performs symbolic execution on CUDA kernels with the interface constraints from HFProbe. To handle input tensors whose memory layouts are determined at runtime, cuKLEE models each tensor as a distinct, widely separated memory region. This abstraction simplifies pointer–tensor association and makes bounds checking more tractable. cuKLEE introduces symbolic variables to represent each tensor’s base address, element count, dimensions, and other properties. With these variables, M2K can handle more than 100 tensor API methods by adding the appropriate constraints to its execution states. It also models CUDA thread identifiers symbolically, allowing a single pass to capture both shared and thread-specific computations across thousands of threads. Finally, cuKLEE includes a memory usage model that accounts for the input token count, model size, and available GPU memory. It uses the model to determine whether a detected memory bug can actually occur on a target GPU, ensuring that reported bugs are actionable in practice.

⬇ 1 **class**`Qwen2ForCausalLM``(``nn``.``Module``):` 2 **def**`__init__``(`**self**`,``config``):` 3 `decoder_layer_type``=``Qwen2DecoderLayer` 4 **self**`.``layers``=``...` 5 **def**`forward``(`**self**`,``input``_ids``,``positions``):` 6 `hidden_states``,``residual``=``...` 7 **for**`layer`**in\****self**`.``layers``:` 8 `hidden_states``,``residual``=``layer``(``positions``,``hidden_states``,``residual``)` 9 **return**`hidden_states` 10 **class**`Qwen2DecoderLayer``(``nn``.``Module``):` 11 **def**`__init__``(`**self**`,``config``):` 12 **self**`.``fp8_linear``=``Fp8LinearOp``()` 13 **def**`forward``(`**self**`,``positions``,``x``,``residual``):` 14 `out_dtype``=``torch``.``get_default_dtype``()` 15 `hidden_states``=`**self**`.``fp8_linear``.``apply``(``x``,``out_dtype``)` 16 `...` 17 **return**`hidden_states``,``residual` 18 **class**`Fp8LinearOp``:` 19 **def**`apply``(`**self**`,``input``,``out_dtype``):` 20 `in_2d``=``input``.``view``(-1,``input``.``shape``[-1])` 21 `qinput``=``torch``.``empty``(``in_2d``.``shape``,``dtype``=``out_dtype``)` 22 `scale``=``torch``.``zeros``(1,``dtype``=``torch``.``float32``)` 23 `torch``.``ops``.``_C``.``dynamic_scaled_fp8_quant``(``qinput``,``in_2d``,``scale``)` 24 **return**`w8a8_scaled_mm_func``(...)`

(a) The simplified Python model code of Qwen2ForCausalLM.

(b) The registration of a CUDA kernel in Python.

⬇

1 `TORCH_LIBRARY_EXPAND``(``TORCH_EXTENSION_NAME``,``ops``)``{`

2 `ops``.``def``(``"dynamic_scaled_fp8_quant(Tensor! result, Tensor input, Tensor! scale) -> ()"``);`

3 `ops``.``impl``(``"dynamic_scaled_fp8_quant"``,``torch``::``kCUDA``,``&``dynamic_scaled_fp8_quant``);`

4 `}`

⬇

1 **void**`dynamic_scaled_fp8_quant``(``torch``::``Tensor``&``out``,``torch``::``Tensor`**const**`&``input``,``torch``::``Tensor``&``scale``)``{`

2 `int64_t``num_tokens``=``input``.``numel``()``/``input``.``size``(-1);`

3 `int64_t``num_elems``=``input``.``numel``();`

4 `dim3``grid``(``num_tokens``);`

5 `dim3``block``(1024);`

6 `using``bf16``=``at``::``BFloat16``;``using``fp8``=``at``::``Float8_e4m3fn``;`

7 `vllm``::``scaled_fp8_quant_kernel``<``bf16``,``fp8``>`

8 `<<<``grid``,``block``,``0>>>(``out``.``data_ptr``<``fp8``>(),``input``.``data_ptr``<``bf16``>(),``scale``.``data_ptr``<`**float**`>(),``num_elems``);`

9 `}`

(c) Wrapper function.

⬇

1 `template``<``typename`**scalar_t**`,``typename``fp8_type``>`

2 ****global******void**`scaled_fp8_quant_kernel``(``fp8_type``*``__restrict__``out``,`**const\****scalar_t**`*``__restrict__``input``,`**const\****float**`*``__restrict__``scale``,``int64_t``num_elems``)``{`

3 **int**`tid``=`**blockDim**`.``x``*`**blockIdx**`.``x``+`**threadIdx**`.``x``;``// overflow`

4 **const\****float**`inverted_scale``=``1.0``f``/``(*``scale``);`

5 **int**`step``=`**blockDim**`.``x``*`**gridDim**`.``x``;``// overflow`

6

7 `using``float8x4_t``=``q8x4_t``<``fp8_type``>;`

8 **auto**`*``v_in``=``reinterpret_cast``<``vec4_t``<`**scalar_t**`>`**const**`*>(``input``);`

9 **auto**`*``v_out``=``reinterpret_cast``<``float8x4_t``*>(``out``);`

10 `int64_t`**const**`num_vec_elems``=``num_elems``>>``2;`

11

12 **for**`(``int64_t``i``=``tid``;``i``<``num_vec_elems``;``i``+=``step``)``{`

13 `vec4_t``<`**scalar_t**`>``in_vec``=``v_in``[``i``];``// OOB`

14 `v_out``[``i``]``=``scaled_fp8_conversion``<``fp8_type``>``// OOB`

15 `(``in_vec``,``inverted_scale``);`

16 `}`

17 `...`

18 `}`

(d) CUDA kernel. _(Thread-dependent computations are in yellow.)_

Figure 2. A CUDA kernel example, its wrapper function, its registration to vLLM, and a Hugging Face model using the kernel.

We evaluate M2K on CUDA kernels and models from three sources: all text-generation models in vLLM (Kwon et al., 2023) and the related kernels, all Hugging Face models with custom kernels, and models and kernels from four recent research publications (You et al., 2024; Malinovskii et al., 2024; Park et al., 2024; Huang et al., 2025). In total, M2K identifies 181 memory bugs, including 162 integer overflows (Footnote 1: We suspect that integer overflows are prevalent in our detection results because they are more likely to cause silent data corruption than crashes.) and 19 out-of-bounds accesses, with only nine false positives, demonstrating its effectiveness in detecting memory safety issues for CUDA kernels. We have reported all 26 bugs detected in vLLM. So far, eight bugs have been fixed in subsequent releases and additional four bugs have been confirmed by the programmers, underscoring M2K’s practicality. We further compare M2K with Honeycomb (Mai et al., 2023), GKLEE (Li et al., 2012), and ESBMC-GPU (Pereira et al., 2016) on 20 known vLLM CUDA kernel bugs. M2K successfully detects 15 of these bugs, far more than the baseline techniques, highlighting its superior bug coverage and clear improvement over existing techniques. An ablation study shows that both HFProbe and cuKLEE are critical for M2K’s effectiveness. In sum, we make the following contributions:

- •

We identify the implicit model-kernel interface as one source of memory bugs in CUDA kernels used in LLM inference systems and argue that making this interface explicit is the key to effective bug detection.

- •

We develop HFProbe, a dynamic model profiler that traces how models invoke CUDA kernels and infers model-kernel interfaces, without GPU hardware.

- •

We design cuKLEE, a symbolic execution engine specialized for CUDA kernels that supports tensors with dynamic shapes and scales to thousands of threads.

- •

By integrating HFProbe and cuKLEE, we build M2K, a fully automated framework for detecting CUDA memory bugs in LLM inference systems and demonstrate its effectiveness via thorough experiments.

M2K is publicly available at https://github.com/system-pclub/M2K.

## 2. Background

This section provides background for the project, including Hugging Face models, the CUDA programming language, and CUDA kernel memory bugs in LLM inference systems.

### 2.1. Hugging Face Models

Hugging Face is the largest platform for sharing pre-trained models (Face, 2026a), offering both a model marketplace and libraries that facilitate model integration into LLM inference frameworks (_e.g._, vLLM (Kwon et al., 2023), SGLang (Zheng et al., 2024), Transformers (Face, 2026b)). Today, it hosts millions of models, including major open-source foundation models (_e.g._, Qwen, LLaMA) and their variants, making it a central hub for the AI community.

A model released on Hugging Face typically contains four types of files. The _config.json_ file defines the model’s architecture, including layer number, hidden size, activation functions, and other structural parameters. The model-weight files store the trained parameters. The Python code files define classes that extend `nn.Module` and implement the model architecture. One top-level class assembles all model components, with its `forward()` method as the entry of the model’s whole forward pass. For example, Figure 2 shows simplified model code for Qwen2ForCausalLM, and `forward()` on line 5 begins the model’s inference process. Finally, documentation files (_e.g._, README.md) provide instructions, usage examples, and licensing information.

### 2.2. The CUDA Programming Language

CUDA is the dominant programming platform for exploiting GPU computational power (Corporation, 2025), and most GPU kernels in inference systems are written in CUDA C++.

CUDA source files typically contain two types of code: host wrapper functions and GPU kernel functions. Host wrappers run on the CPU and are exposed to Python code in inference systems via registration or binding macros (Holtz and de Kok, 2025; pybind11, 2025) (_e.g._, Figure 2). They process input tensors from Python code into kernel arguments, configure launch parameters (_e.g._, number of thread blocks, threads per block, shared-memory size), and call the kernels. CUDA kernels run on the GPU. They define the computation performed by each parallel thread. Under CUDA’s execution model, a kernel runs across many threads organized into blocks and grids. Each thread uses built-in identifiers (_e.g._, `blockIdx.x`, `threadIdx.x`) to determine its location in this hierarchy and the portion of input data it processes.

Function `dynamic_scaled_fp8_quant()` in Figure 2 is a wrapper function. It first computes the token count and feature-element count in tensor `input` on lines 2–3. It then sets the number of blocks to the token count on line 4 and the number of threads per block to 1024 on line 5. Finally, it launches kernel function `scaled_fp8_quant_kernel()` with pointers to the underlying memory of the three input tensors and the feature-element count on lines 7–8.

Figure 2 shows the CUDA kernel, which converts high-precision element values in `input` into FP8 using the scaling factor `scale`. To improve efficiency, the kernel applies vectorization. On lines 8–9, the pointers `input` and `out` are cast to vectorized types so each access processes four elements. Line 10 computes the number of such accesses by dividing the element count by four. The loop on lines 12–16 distributes work across threads using a grid-stride pattern. Each thread starts from its global index (`blockDim.x` * `blockIdx.x` + `threadIdx.x`, line 3) and moves with a stride equal to the total number of threads (`blockDim.x` * `gridDim.x`, line 5). In each loop iteration, a thread loads four input elements on line 13, converts them to FP8 using the reciprocal of `scale`, and writes the results back to the output buffer on line 14.

### 2.3. Kernel Memory Bugs in Inference Systems

CUDA kernels in LLM inference systems are prone to memory bugs. Kernels perform index arithmetic over large multidimensional tensors across thousands of threads; even small indexing mistakes can cause out-of-bounds accesses or data races. Performance optimizations (_e.g._, vectorization, tiling) further complicate this arithmetic. Moreover, because models and kernels are developed independently with no formal interface contract, a kernel that is correct for one model may silently produce memory errors for another.

Table 1. Summary of 20 kernel memory bugs in vLLM.

| **Dimension**       | **Breakdown**                                  | **Count** |
| ------------------- | ---------------------------------------------- | --------- |
| **How discovered**  | User-reported (production failure)             | 13        |
| **How discovered**  | Unit test                                      | 6         |
| **How discovered**  | Code review                                    | 1         |
| **Memory location** | GPU global memory (tensors)                    | 17        |
| **Memory location** | GPU shared memory                              | 3         |
| **Bug type**        | Integer overflow $\rightarrow$ buffer overflow | 10        |
| **Bug type**        | Buffer overflow (other causes)                 | 8         |
| **Bug type**        | Null-pointer dereference                       | 2         |
| **Patch location**  | Kernel code                                    | 18        |
| **Patch location**  | Framework code                                 | 2         |

Figure 2 illustrates a representative bug rooted in the mismatch between model assumptions and kernel interface constraints. The kernel uses signed 32-bit integers for `tid` on line 3 and `step` on line 5. Both are computed as the product of the token count (`blockIdx.x` or `gridDim.x`) and 1024 (`blockDim.x`), implicitly capping the safe token count at $2^{21}-1$. Neither the model nor the inference framework enforces this bound, as the kernel, model, and framework are developed independently with no formal interface constraints on valid input ranges. A combination of batch size $BS$ and sequence length $SL$ satisfying $BS\times SL>2^{21}$ (_e.g._, $BS=116$, $SL=18{,}079$) thus silently triggers overflow, making `tid` and `step` negative. The corrupted `tid` is then used as an index to read and write the input/output buffers, turning a silent arithmetic error into out-of-bounds memory accesses. We reproduced this bug under vLLM on an NVIDIA B300 GPU: the overflowed read on line 13 lands on an unmapped virtual address, raising an “illegal memory access” fault and crashing the inference service.

To quantify the problem, we examine vLLM’s change logs and identify 20 fixed memory bugs in CUDA kernels (Table 1). Four findings stand out. First, memory bugs in CUDA kernels are common and costly. Of the 20 bugs, 13 were reported by users after causing failures in production; only six were caught by unit tests and one by code review. Second, nearly all bugs involve tensors. 17 bugs occur on input tensors in GPU global memory and three in GPU shared memory, confirming that tensor shape and layout mismatches are the dominant root cause. Third, integer overflow is the leading bug pattern. Ten of the 20 bugs are integer overflows in index computations that subsequently trigger buffer overflows, reflecting the growing risk as models and input sequences scale up. Fourth, fixing these bugs is not always limited to changing the kernel code. Two bugs were fixed by modifying the framework’s kernel invocation instead. This shows that diagnosing and fixing kernel memory bugs requires reasoning across the entire software stack, rather than analyzing the CUDA kernel alone. These findings motivate M2K’s design: HFProbe makes tensor-level interface constraints explicit, and cuKLEE uses symbolic execution to check index arithmetic and buffer bounds that existing testing misses.

## 3. Overview of M2K

M2K detects memory bugs in CUDA kernels used by LLM inference systems. As shown in Figure 1, it consists of two components: HFProbe, which constructs constraints that capture the model-kernel interface, and cuKLEE, which performs symbolic execution on CUDA kernels under these constraints to identify memory bugs.

HFProbe supports two inference backends, vLLM (Kwon et al., 2023) and Transformers (Face, 2026b), covering most Hugging Face (Face, 2026a) models. Given a model, HFProbe traces its execution without launching GPU kernels, and infers whether each kernel argument is model-fixed or user-controlled and possible relationships among the arguments. Then, it synthesizes interface constraints to encode the inference results. For example, when analyzing the model in Figure 2 with the CUDA kernel in Figure 2, HFProbe infers that tensors `out` and `input` in Figure 2 share the same shape, with their last dimensions fixed at 896 (the model’s hidden size) and their first dimensions equal to the number of user-input tokens.

cuKLEE takes the interface constraints as input and checks for out-of-bounds accesses, integer overflows, data races, and null-pointer dereferences, reporting each bug’s line number along with a triggering input. For example, for the CUDA kernel in Figure 2 and its wrapper in Figure 2, cuKLEE reports that batch size 116 and sequence length 18,079 (whose product is the number of input tokens and equals the first dimension of `input` and `out` in Figure 2) trigger integer overflows on lines 3 and 5 of Figure 2 and out-of-bounds accesses on lines 13 and 14.

M2K serves two complementary usage scenarios. Model developers can run it to verify existing kernels correctly support a new model architecture and expected token counts, while kernel developers can confirm that an optimized or rewritten kernel remains safe across all deployed models.

## 4. HFProbe: Dynamic Model Profiling

As illustrated in Figure 1, HFProbe operates in four stages. It first performs static analysis to identify all CUDA kernels an input model may call. It then executes the model using mocked CUDA kernels with a real model configuration, recording how the kernels are actually invoked. Next, it mutates the model configuration to exercise additional kernels identified statically but not triggered dynamically. Finally, it aggregates the collected information in a post-mortem analysis to derive constraints that summarize the interface between the model and each kernel it uses.

### 4.1. Static Call Graph Computation

Given a model’s Python implementation (_e.g._, Figure 2), we build a static call graph rooted at the model’s `forward()` method. The analysis is path- and field-sensitive and leverages common coding patterns of Hugging Face models (_e.g._, assuming a model object has no aliases within its own implementation). The analysis over-approximates the results and includes all kernels that may be invoked. These kernels guide the subsequent model configuration mutation. During dynamic profiling, HFProbe ignores any kernels that are not actually executed. Existing Python call-graph tools cannot correctly analyze Hugging Face models (Horner et al., 2020; Zhang and Wuxia, 2019; Salis et al., 2021). For example, PyCG does not handle `__call__`, preventing it from resolving calls to an `nn.Module` object—the standard way to invoke a layer’s `forward()` method (_e.g._, line 8 in Figure 2).

Our analysis operates on the Abstract Syntax Tree (AST) of the input Python program. It maintains an execution context where each program object is represented as an instance, created when its class constructor is analyzed. Each instance stores its fields and their values in a dictionary. The analysis processes each instruction with respect to this context and also updates it based on the instruction’s semantics.

Our analysis initializes the context from the model’s `__init__()` method. It then analyzes the model’s `forward()` method to construct the call graph. For each field assignment (_e.g._, line 4 in Figure 2), the analysis updates the left-hand instance’s dictionary with either the concrete value or the right-hand-side instance. For each function call, it performs interprocedural analysis by mapping the actual-argument instances to formal parameters. If the receiver’s type is known only at the base class level, all possible subclasses’ methods are treated as potential callees. At each branch, the analysis inspects the context to decide feasible paths. If both paths may occur, it clones the context and analyzes each path independently. When encountering Python bindings to CUDA kernels (_e.g._, line 23 in Figure 2), it records that the model calls the corresponding CUDA kernels. All Python bindings and their links to CUDA kernels (_e.g._, Figure 2) are identified separately using regular expressions.

Figure 3. A tracing stub example.

⬇

1 **class**`Fp8LinearOp``:`

2 **def**`apply``(`**self**`,``input``,``out_dtype``):`

3 `in_2d``=``input``.``view``(-1,``input``.``shape``[-1])`

4 `qinput``=``torch``.``empty``(``in_2d``.``shape``,``dtype``=``out_dtype``)`

5 `scale``=``torch``.``zeros``(1,``dtype``=``torch``.``float32``)`

6 `-``torch``.``ops``.``_C``.``dynamic_scaled_fp8_quant``(``qinput``,``in_2d``,``scale``)`

7 `+``stub_dynamic_scaled_fp8_quant``(``qinput``,``in_2d``,``scale``)`

8 **return**`w8a8_scaled_mm_func``(...)`

9

10 `+`**def**`stub_dynamic_scaled_fp8_quant``(``output``,``input``,``scale``):`

11 `+``LOG``(``’dynamic_scaled_fp8_quant’``)`

12 `+``LOG``(``retrieve_stack_info``())`

13 `+``LOG``(``’output’``,`**type**`(``output``),``output``.``shape``,``output``.``dtype``)`

14 `+``LOG``(``’input’``,`**type**`(``input``),``input``.``shape``,``input``.``dtype``)`

15 `+``LOG``(``’scale’``,`**type**`(``scale``),``scale``.``shape``,``scale``.``dtype``)`

16 `+`**return\****None**

### 4.2. Profiling Backends

We modify the vLLM and Transformers inference frameworks to serve as HFProbe backends and record runtime information during inference. To speed up profiling, we disable all GPU computations, allowing models to run without GPU hardware. Overall, we make four types of changes.

First, for every registered CUDA kernel, we replace its Python binding with a tracing stub. As shown in Figure 3, the stub function records the call stack and parameter types. For tensor inputs (_e.g._, `input`), it further records their shapes and data types. For integer-valued tensors, it also records the minimum and maximum values in the tensors to capture possible index ranges. For primitive-type parameters, the stub records their concrete values. If the original binding returns a tensor, the stub returns a zero-filled tensor with the same shape and data type.

Second, model-loading functions are modified to create tensors with correct shapes without loading actual weights.

Third, although no GPU computations are executed, we ensure the frameworks follow the same control flow as with real GPUs. This involves replacing `vllm._C` with a fake module, since it cannot be imported without a real GPU, and adjusting tensors’ internal properties so the frameworks treat their data as GPU-resident.

Fourth, we optimize vLLM’s KV-cache management to initialize tensors with minimal memory and expand them to the required shapes without more memory allocation. Extra memory is allocated only when a tensor receives writes beyond its initial space. This lazy allocation strategy eliminates pre-allocated memory and reduces memory pressure.

### 4.3. Model Configuration Mutation

For each input model, we mutate two types of execution configuration parameters to trigger CUDA kernels identified statically but not exercised during earlier profiling.

First, several parameters in the model’s _config.json_ govern which CUDA kernels are invoked during the forward pass. For example, changing parameter `quantization_config` selects a different quantization kernel, while reducing `n_routed_experts` from 256 to 128 alters the padding kernel used for token routing from `sgl_moe_align_block_size()` to `moe_align_block_size()`. Because parameter names and semantics vary across models, we use an LLM in agent mode to generate modified config.json files: given the model’s Hugging Face repository URL and the name of a target kernel, the LLM inspects the model code, references the example config.json, and produces a new config.json file. Not all generated config.json files are valid. For example, the model in Figure 2 requires the activation function `silu`, and changing the `hidden_act` field in config.json will cause an assertion error at runtime. We simply discard any modified config.json that results in a runtime failure.

Second, framework environment variables and startup parameters also affect which kernels are used. We maintain a one-time, framework-specific mapping from each CUDA kernel to its required framework configuration. To trigger a kernel, we retrieve and apply its configuration from this mapping. If a kernel requires coordinated changes to both framework settings and config.json, we apply the framework settings first, then ask the LLM to modify config.json.

### 4.4. Interface Constraint Generation

Given a configuration, HFProbe executes the model with multiple combinations of batch size and sequence length, whose product equals the number of input tokens. These two parameters are varied because they are controlled by users. HFProbe then uses the recorded dynamic information to construct the implicit interface between the model and each called CUDA kernel as the conjunction of a set of symbolic constraints. Because the same kernel may be invoked under different call contexts within a single forward pass, HFProbe uses call-stack information to group invocations and infers constraints independently for each group.

For each kernel, HFProbe builds interface constraints over its wrapper function’s arguments, including tensor dimensions, tensor value ranges, and primitive parameters. These constraints fall into four categories.

_Model-fixed constants._ Some arguments are determined by the model architecture (_e.g._, hidden dimension). HFProbe identifies them by checking whether a value is invariant across all runs and constrains it to the observed constant.

_User-controlled linear arguments._ Among the arguments that change across runs, HFProbe isolates those that scale linearly with batch size, sequence length, or token count by verifying that the ratio to the corresponding value is constant across runs. These arguments are directly controllable by end users, and cuKLEE treats them as the primary source of attacker-controlled inputs during verification.

_Inter-argument equalities._ Kernel semantics impose dependencies among arguments. For example, a matrix multiplication requires the inner dimensions of its operands to match. HFProbe detects arguments that always share the same value and links them with equality constraints.

_Residual upper bounds._ Remaining arguments may still depend on the model architecture indirectly. HFProbe bounds them using the maximum value observed across all runs.

For example, after profiling the model in Figure 2 with a configuration from (Face, 2025), HFProbe generates constraints stating that `out` and `input` in Figure 2 share the same shape, that their second dimensions are model-fixed at 896 (the hidden size), that their first dimensions are linear in the token count, and that `scale` contains exactly one element.

## 5. cuKLEE: Symbolic Execution on CUDA

As shown in Figure 1, cuKLEE begins its analysis of a CUDA kernel (_e.g._, Figure 2) from the kernel’s wrapper function (_e.g._, Figure 2), collecting information about how the kernel is invoked. It then performs symbolic execution on the kernel to detect potential memory bugs. cuKLEE allows users to specify constraints on the wrapper’s inputs, so that the interface constraints generated by HFProbe can be incorporated, improving both accuracy and efficiency of the symbolic execution. Furthermore, cuKLEE performs additional validation of detected bugs to ensure they can be triggered under the target inference framework and GPU environment. Overall, cuKLEE addresses three key challenges.

Table 2. Constraint variables defined for tensor `t`.

| **Tensor Fields**            | **Description** | **Variables**                             |
| ---------------------------- | --------------- | ----------------------------------------- |
| `t.storage_.data_ptr_`       | base address    | $B_{t}$                                   |
| `t.numel_`                   | # of elements   | $N_{t}$                                   |
| `t.sizes_and_strides_.size_` | # of dimensions | $D_{t}$                                   |
| `t.sizes_and_strides_`       | dimensions      | $d_{t}^{0}$, $d_{t}^{1}$, … $d_{t}^{D-1}$ |
| `t.data_type_.itemsize_`     | element size    | $S_{t}$                                   |

First, prior symbolic execution techniques (_e.g._, KLEE (Cadar et al., 2008)) struggle to handle buffers whose sizes are determined at runtime. In contrast, most CUDA kernels in LLM inference systems operate on the raw memory of tensor objects (_e.g._, `out` and `input` on line 2 of Figure 2), whose shapes vary depending on model architectures or user-provided tokens. How can cuKLEE analyze tensors with dynamic shapes and memory operations on the tensors?

Second, wrapper functions often call tensor methods to set up parameters (_e.g._, `input.size(-1)` on line 2 of Figure 2) for kernel launches. These methods often involve complex memory management, and analyzing them in full would significantly increase execution time and reduce precision. How can we summarize these tensor methods to make cuKLEE both efficient and accurate?

Third, CUDA kernels run across many threads, and analyzing each thread separately would result in redundant work. How can we share symbolic execution results across threads to avoid unnecessary computations?

### 5.1. Memory Model of cuKLEE

cuKLEE treats tensor memory separately from other memory regions.

**Tensor Memory.** All input tensors are stored in GPU global memory and allocated by the inference systems independently of the kernels. Therefore, kernel programmers cannot assume any specific memory layout among tensors. In practice, they never use a pointer to an element of one tensor to refer to an element of another tensor after arithmetic computations. We leverage this property by modeling tensors’ underlying memory regions as discrete and far away from each other.

This design contrasts with KLEE’s memory model, which treats the entire heap as a single continuous memory space. In KLEE, if a buffer has a symbolic size, the base addresses of all subsequent buffers become symbolic as well, making memory-access reasoning intractable. This is the fundamental reason why KLEE cannot handle buffers whose sizes are determined at runtime.

cuKLEE’s modeling strategy greatly simplifies the detection of out-of-bounds accesses on tensor memory. Because each tensor occupies a distinct memory region, every pointer derived from a tensor carries constraints that relate it to that tensor’s base address. When a pointer is dereferenced, cuKLEE uses these constraints to identify the source tensor and check the access against its bounds directly, without scanning all allocated memory objects—as a conventional symbolic execution engine (_e.g._, KLEE) must do to determine which object a pointer may reference. For example, when analyzing line 14 in Figure 2, cuKLEE immediately determines that the memory write must be checked against the bounds of `out`. This follows the constraint established on line 9, which binds `v_out` to the base address of `out`.

Table 3. Tensor-method handling examples. _(’-’: ignored.)_

| **Category** | **Tensor Methods**                | **Constraints**                                                                                                       |
| ------------ | --------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| I            | `t.numel()`                       | $N_{t}$                                                                                                               |
| I            | `t.data_ptr()`                    | $B_{t}$                                                                                                               |
| II           | `t2=t1.sum(0)`                    | $N_{t2}=N_{t1}/d^{0}_{t1}$, $D_{t2}=D_{t1}-1$, $S_{t2}=S_{t1}$, $d^{0}_{t2}=d^{1}_{t1}$, …, $d^{D-1}_{t2}=d^{D}_{t1}$ |
| III          | `check_dim_size` `(t, n, i, exp)` | $D_{t}=n$, $d^{i}_{t}=exp$                                                                                            |
| IV           | `t.toString()`                    | -                                                                                                                     |

**Other Memory.** For global and local memory allocated inside wrapper and kernel functions, we use the contiguous memory model adopted by KLEE. CUDA shared memory supports both dynamic allocation at kernel launch sites and static allocation inside kernels, and cuKLEE handles these two cases separately. For dynamically allocated shared memory, cuKLEE infers a concrete or symbolic size from the kernel launch parameters. For statically allocated shared memory, cuKLEE obtains the fixed size directly from the kernel declaration. cuKLEE models global, shared, and local memory as separate regions and resolves pointer targets only within the region to which they belong.

### 5.2. Handling Tensor Methods

To handle tensor methods, cuKLEE associates each tensor with a set of symbolic constraint variables, representing its base address, element count, dimensions, and other properties in Table 2. Since the number of dimensions may remain unknown throughout the analysis, cuKLEE maintains a map to record all known dimensions, where the keys are dimension indices and the values are the corresponding symbolic variables (_e.g._, $d_{1}$, $d_{2}$). For example, `input.size(-1)` on line 2 of Figure 2 accesses the last dimension of tensor `input`. cuKLEE processes this method by adding an entry to the map with key $-1$ and value $d^{D-1}_{input}$.

With the constraint variables, cuKLEE supports 140 `Tensor` and `TensorIterator` methods, grouped into four categories. Table 3 shows examples. ① _Property queries_ (36 methods) return tensor metadata such as element count or shape. cuKLEE models their return values using the symbolic variables in Table 2. For example, `input.numel()` on line 3 of Figure 2 returns $N_{input}$. ② _Tensor-producing methods_ (70 methods) create a new tensor or a sub-tensor. cuKLEE introduces a set of fresh symbolic variables for the result and adds constraints relating it to the original. For example, `t2 = t1.sum(0)` reduces `t1` along its first dimension, so `t2` has one fewer dimension and its $i$-th dimension equals the $(i{+}1)$-th dimension of `t1` (Table 3, Row 3). ③ _Property checks_ (4 methods) inspect tensor properties (_e.g._, contiguity); cuKLEE encodes the success condition as a constraint. ④ _Analysis-irrelevant methods_ (30 methods) do not affect bug detection and are skipped.

Table 4. Constraint variables defined for CUDA threads.

| **Variables**     | **Description**   | **Type** |
| ----------------- | ----------------- | -------- |
| $blockIdx.x/y/z$  | block identifier  | ID       |
| $threadIdx.x/y/z$ | thread identifier | ID       |
| $gridDim.x/y/z$   | grid size         | launch   |
| $blockDim.x/y/z$  | block size        | launch   |

### 5.3. Handling CUDA Threads

CUDA kernels execute across thousands of threads organized into blocks and grids. All threads run the same code but diverge based on their thread and block identifiers, which programmers also use to partition work over input data.

Rather than enumerating threads, cuKLEE models thread and block identifiers as symbolic variables, so that a single symbolic execution pass captures the behavior of all threads. As shown in Table 4, cuKLEE introduces six ID variables (_e.g._, `threadIdx.x`, `blockIdx.y`) and six launch variables (_e.g._, `blockDim.x`, `gridDim.y`). ID variables are bounded by launch variables following CUDA semantics (_e.g._, $blockIdx\allowbreak.x<gridDim.x$), and launch variables are concretized or constrained when cuKLEE analyzes kernel launch sites (_e.g._, $gridDim\allowbreak.x=num\_tokens$ in Figure 2). With this approach, thread-independent bugs are detected as in sequential programs; thread-dependent bugs (_e.g._, line 13 in Figure 2) are captured through constraints over the ID variables.

For loops that distribute work across threads (_e.g._, the highlighted loop in Figure 2), cuKLEE analyzes their loop bodies once and then adds the loops’ exit conditions to its execution states (_e.g._, $i\geq num\_vec\_elems$) for the remaining execution. This suffices because such loops follow a simple strided pattern: each thread starts at an offset given by its global thread index and advances by the thread count. A single symbolic analysis of the loop body can capture every loop index a thread may process, while the exit condition characterizes the post-loop state.

To detect data races, cuKLEE introduces a second set of six ID variables representing a distinct thread. It asserts that the two threads differ by negating the conjunction of pairwise equality over their ID variables. For each global-memory access, cuKLEE checks whether the second thread may perform a conflicting write to the same address. cuKLEE performs a similar check for shared memory but additionally constrains the two threads’ block ID variables to be equal, since shared memory is private to each block.

### 5.4. Synthesizing Input and Buggy Constraints

**Input Constraints.** Before analyzing each wrapper function, cuKLEE introduces three symbolic variables: $BS$ (batch size), $SL$ (sequence length), and $TC$ (token count), related by $TC=BS\times SL$. In addition to the interface constraints from HFProbe, cuKLEE bounds these variables using two extra sources: ① _Model-defined limits._ Many models specify a maximum sequence length through fields such as “`max_position_embeddings`”, “`n_positions`”, or “`max_seq_len`” in their config.json files. HFProbe extracts these values from each input model’s config.json and cuKLEE uses them to upper-bound $SL$. ② _Practical input limits._ Even when a model does not specify a maximum, the sequence length is bounded in practice. Current production models (_e.g._, GPT-5.4 (OpenAI, 2026b), Claude Opus 4.6 (Claude, 2026), Gemini 3.1 (Google, 2026)) support up to roughly one million tokens. We therefore impose default bounds of $BS\leq 1{,}000$ and $SL\leq 1{,}000{,}000$, which can be adjusted for specific deployment scenarios.

**Buggy Constraints.** cuKLEE checks four types of memory bugs (data-race detection is described in Section 5.3). For _out-of-bounds accesses_, cuKLEE adds a constraint at each memory access via a pointer asserting that the pointer falls outside the valid range of the accessed buffer. For _integer overflows_, cuKLEE adds a constraint at each 32-bit addition or multiplication asserting that the result exceeds the type’s maximum value. For _null-pointer dereferences_, cuKLEE adds constraints for each pointer dereference indicating the pointer may have been computed from an unknown base pointer. All input tensors are assumed to be valid with base addresses properly initialized by the inference frameworks.

### 5.5. Bug Detection and Validation

cuKLEE begins symbolic execution from each wrapper function under the input and interface constraints, processing tensor methods (Section 5.2) and, upon each kernel launch, introducing thread ID variables and launch variables constrained by CUDA semantics (Section 5.3). cuKLEE then executes the kernel body instruction by instruction. At each potentially buggy instruction, it synthesizes buggy constraints (Section 5.4), conjoins them with existing constraints, and invokes a solver. A satisfiable result yields concrete values for all symbolic variables, including batch size $BS$ and sequence length $SL$.

However, not every satisfiable assignment is triggerable in practice. $BS$ and $SL$ are end-user inputs to the inference framework, but the framework may reject certain values, or the resulting memory footprint may exceed GPU capacity. cuKLEE checks both conditions to confirm a bug.

We replay the $(BS,SL)$ pair via HFProbe’s profiling backend. If the kernel is still invoked and its arguments match the interface constraints, the bug is confirmed to be reachable through the framework.

Table 5. Benchmark information and detection results. _( IO: integer overflow, OOB: out-of-bounds, DR: data race, and NULL: null-pointer dereference. $x\_{y}$: x true positives, y false positives. ’-’ indicates zero true and false positives.)_

|            | **Models** | **Kernels** | **IO**    | **OOB**  | **DR**  | **NULL** | **Total** |
| ---------- | ---------- | ----------- | --------- | -------- | ------- | -------- | --------- |
| **vLLM**   | $62$       | $50$        | $7_{2}$   | $19_{5}$ | $0_{2}$ | -        | $26_{9}$  |
| **HF**     | $54$       | $117$       | $131_{0}$ | -        | -       | -        | $131_{0}$ |
| **Papers** | $4$        | $6$         | $24_{0}$  | -        | -       | -        | $24_{0}$  |
| **Total**  | $120$      | $173$       | $162_{2}$ | $19_{5}$ | $0_{2}$ | -        | $181_{9}$ |

We estimate GPU memory consumption as model-weight storage plus KV-cache size, scaled by a $1.25\times$ fragmentation factor for the vLLM backend and $1.45\times$ for Transformers. Model-weight size is obtained directly from the weight files. KV-cache size is $2\times L\times TC\times H\times\mathit{sizeof}(\mathit{dtype})$, where $L$ is the number of layers, $TC$ is the token count, $H$ is the hidden dimension, and $\mathit{dtype}$ is the cache data type. Intermediate tensors and temporary buffers are negligible relative to weights and KV-cache and are omitted. If the estimated total exceeds the target GPU’s memory capacity, the bug is marked as untriggerable. For the bug in Figure 2, the solver reports $BS{=}116$ and $SL{=}18{,}079$; the estimated memory usage is 211.2GB, well within a B300 GPU’s 288GB memory capacity. We confirm the bug is triggerable on this hardware.

## 6. Evaluation

**Implementation.** HFProbe is implemented in Python. It performs call-graph analysis using the built-in AST module (Python, 2026), provides two profiling backends (vLLM-0.9.0 (Kwon et al., 2023) and Transformers v4.52.1 (Face, 2026b)), and employs ChatGPT agent (OpenAI, 2026a) to mutate config.json files. The agent has web search capability to retrieve relevant code. In total, HFProbe comprises 18,453 lines of code, including both standalone modules and framework modifications. cuKLEE is built on KLEE v3.1 and operates on LLVM IR generated from CUDA source code. We implement 19,572 lines of C++ to support tensor abstractions and enable symbolic execution on CUDA threads and GPU instructions. cuKLEE uses Z3 (De Moura and Bjørner, 2008) as its constraint solver.

**Research Questions.** Our experiments aim to evaluate M2K’s effectiveness in detecting memory bugs in CUDA kernels used by real-world inference systems (Section 6.1), its coverage of CUDA memory bugs (Section 6.2), its advantages over existing techniques (Section 6.2), and the rationale behind combining dynamic model profiling with CUDA-specific symbolic execution (Section 6.3).

**Experimental Settings.** Most experiments run on a server with an Intel Xeon Silver 4110 CPU, 256GB RAM, and Red Hat Enterprise Linux 9. We compile CUDA code for CUDA 12.1 using clang++ 13.0.0 with “`-emit-llvm`” to generate LLVM IR for cuKLEE. Unless stated otherwise, we target an NVIDIA B300 GPU with 288GB memory for bug validation.

### 6.1. Bug Detection in the Wild

#### 6.1.1. Methodology

As shown in Table 5, we evaluate M2K on models and kernels from three real-world sources. First, we extract all text-generation models and their associated kernels from vLLM-0.9.0, the latest release at the start of this project, yielding 62 models and 50 kernels, with substantial kernel reuse across models. Because vLLM omits _config.json_ files, we retrieve them from Hugging Face by querying model IDs specified in vLLM’s tests, and selecting the config.json from the top-ranked repository for each model. Second, we gather all Hugging Face models that contain custom CUDA kernels, resulting in 54 models and 117 unique kernels. Third, we survey top-tier AI conference papers from the past two years and identify four (You et al., 2024; Malinovskii et al., 2024; Park et al., 2024; Huang et al., 2025) whose artifacts provide both Hugging Face models and custom kernels, contributing four models and six kernels. In total, our evaluation includes 120 models and 173 kernels, comprising 170,875 lines of Python model code and 139,951 lines of CUDA code.

We evaluate benchmarks from the first source using the vLLM backend and the remaining benchmarks using the Transformers backend. For each model, we attempt configuration mutation only once for any CUDA kernel that is statically reachable but not triggered by the collected config.json. For every configuration (both original and mutated), we test nine combinations of batch sizes $\{1,3,5\}$ and sequence lengths $\{1,7,17\}$, chosen to keep profiling short while remaining realistic and uncommon. Each CUDA kernel is analyzed by cuKLEE for up to one hour, following common practice in prior symbolic-execution work (Cadar et al., 2008; Kim et al., 2012; Li et al., 2013b).

For each bug reported by cuKLEE, we examine the corresponding CUDA code to verify that the reported tensor shapes and input values indeed trigger the issue and are semantically valid. To ensure objectivity, each bug is independently reviewed by at least two authors. Because vLLM kernels are shared across models, we count unique bugs by kernel line number, even if they are triggered by different models. For out-of-bounds accesses resulting from a preceding integer overflow, we count only the integer overflow.

#### 6.1.2. Experimental Results

As shown in Table 5, M2K detects 181 memory bugs in CUDA kernels, including 162 integer overflows and 19 out-of-bounds accesses. It also identifies one benign race in vLLM, which we conservatively classify as a false positive. M2K does not report any null-pointer dereferences. The large number of bugs demonstrates _M2K’s effectiveness in detecting memory bugs in CUDA kernels._

In addition, M2K detects bugs across benchmarks from all three sources, underscoring _its ability to analyze diverse models and kernels_.

We have reported all 26 bugs detected from vLLM, which has an actively maintained GitHub repository. Of them, eight have been fixed in the most recent version, and four extra bugs have been confirmed by the developers. Among the 18 unresolved bugs, the buggy code has been refactored for 13, while the other five are still in the codebase. We do not report bugs in Hugging Face models or research papers when the corresponding GitHub repository is unavailable, has been inactive for more than a year, or no contact email is found. For the 36 remaining cases, we have contacted the authors by email but haven’t received any response.

Figure 4. A detected integer overflow bug.

⬇

1 `// Qwen-1_8B-Chat: heads=16, height=128, hidden_size=heads*height`

2 `// batch: batch_size, width: seq_len`

3 ****global******void**`VecQuant8BatchMatMulKernel_faster_old``(`**const**`half``*``vec``,`**const**`uint8_t``*``mat``,``half``*``mul``,`**int**`batch``,`**int**`width``,`**int**`heads``,`**int**`height``)``{`

4 **int**`weight_total``=``batch``*``width``*``heads``*``height``;``// overflow`

5 **int**`h``=``128``*`**blockIdx**`.``x``;`

6 **int**`w``=``128``*`**blockIdx**`.``y``+`**threadIdx**`.``x``;`

7 **int**`i``=``width``*``h``+``w``;`

8 `half2``weight``[64];`

9 **for**`(`**int**`b``=``0;``b``<``batch``;``++``b``)``{`

10 **for**`(`**int**`head``=``0;``head``<``heads``;``++``head``)``{`

11 **int**`shift``=``b``*``heads``+``head``;`

12 **for**`(`**int**`k``=``0;``k``<``64;``++``k``)``{`

13 **int**`index1``=``shift``*``height``*``width``+``i``+``(2``*``k``*``width``);`

14 **if**`(``index1``>=``weight_total``||``w``>=``width``||``...)`

15 `weight``[``k``]``=``__float2half2_rn``(0);`

16 **else**

17 `weight``[``k``]``=``compute_weight``(``mat``,``...);`

18 `}}}`

19 `compute_mul``(``mul``,``vec``,``weight``,...);`

20 `}`

_Integer Overflows._ Three detected integer overflows occur on unsigned 32-bit integers, and the rest occur on signed `int32` values. In 15 cases, the overflowed value is later used as an index, triggering subsequent out-of-bounds accesses. Figure 2 shows one such example.

In terms of what is being computed, 36 of the overflows come from multiplying the token count by the hidden size. For example, the kernel `VecQuant8BatchMatMulKernel_faster_old()` in Figure 4 multiplies input matrices `vec` and `mat`, and stores the result in `mul`. Since `mat` is quantized, the kernel dequantizes it on lines 9–18 before multiplying on line 19. During dequantization, `weight_total` is used on line 14 to determine whether a value should be zeroed. However, the computation of `weight_total` can overflow. Specifically, `batch * width` equals the token count, and `heads * height` equals the hidden size. While the hidden size is fixed at $16*128$, overflow can occur when the batch size is 128 and the sequence length is 8,192. When this happens, `weight_total` becomes negative, zeroing all dequantized values on line 15 and corrupting the subsequent computation. Another 98 integer overflows occur when computing the element count in $QK^{\top}$, whose size is $\texttt{batch\_size}\times\texttt{num\_heads}\times\texttt{seq\_len}^{2}$ and can exceed the `int32` limit. Four additional overflows arise when multiplying the token count by 1,024 (thread count), as shown in Figure 2. The remaining 24 overflows come from a single code fragment that appears 24 times at different stages of a long computation. In each fragment, a 32-bit integer is shifted left by 10 bits and then cast to a 16-bit integer. When the original value exceeds 31, an overflow occurs during the cast. Neither the model code nor the CUDA kernel imposes any constraint to prevent this value from exceeding that limit. We count these bugs as separate bugs, according to the methodology described in Section 6.1.1.

The proportion of integer overflows among the detected bugs is markedly higher than in the bugs collected from vLLM’s change log in Section 2.3. We hypothesize that integer overflows are often under-reported because overflowed values are typically used in computations rather than as indices, causing silent result corruption instead of crashes.

Figure 5. How the number of bugs changes with GPU memory. _(The vertical line represents NVIDIA B300.)_

_Buffer Overflows._ Eight buffer overflows occur when data is partitioned into blocks, but the final block is only partially filled, yet kernels access it as if fully populated. The remaining 11 arise when input tensor values are used to compute indices into another tensor without adequate bounds checking. For them, we further confirm that the framework code permits the buggy tensor content to pass into the kernel.

_Data Races._ M2K detects a data race, where an array is used to count tokens assigned to each expert, with one array element per expert. The array elements are partitioned among warps. During initialization, all 32 threads in a warp write zero to all the elements in the warp’s partition, creating a race. We consider the race benign and classify it as a false positive, as all conflicting threads write the same value to the same location. Nevertheless, this case demonstrates M2K’s capability to detect data races in CUDA kernels.

_Security Impacts._ As an initial exploration, we reproduce a subset of the detected bugs and examine their potential security impacts. A systematic study is left for future work. Most reproduced integer overflows corrupt computation results and may affect downstream tasks. Most reproduced out-of-bounds accesses (_e.g._, Figure 2) trigger crashes because they access unmapped memory. We also find one case in which a signed-index overflow is used in a memory write, modifying a neighboring tensor and corrupting the inference results of other users in the same batch. We record a video demonstrating this effect (He and Song, 2026b). In a newer version of vLLM, we find a similar bug in which an overflowed unsigned index is used for a memory read, exposing another user’s inference output. This bug was introduced after vLLM-0.9.0 and is therefore not included in Table 5. Our finding leads to a published security advisory (vLLM, 2026), and we also record a demonstration video (He and Song, 2026a). Finally, we find it difficult to exploit the detected out-of-bounds accesses for arbitrary code execution, since return addresses are typically stored in registers during CUDA function calls and are not easily overwritten unless register spilling occurs.

_False Positives._ M2K reports nine false positives (false discovery rate of 4.74%), arising from three sources. First, six stem from HFProbe’s inability to track tensor values across kernels: it returns zero-value tensors for kernel binding functions, so subsequent kernel bindings cannot track valid value ranges for those tensors, causing two integer-overflows, three out-of-bounds, and one data-race false positives. Second, two involve kernels that index tensors using values loaded from model weights. As HFProbe does not load the actual weights, it cannot accurately capture the indices; manual inspection confirms that the true weight values cannot trigger errors. Third, M2K identifies one benign race, as discussed earlier.

_Memory Bugs vs. GPU Memory._ Figure 5 shows how detected bugs vary with GPU memory size, which cuKLEE uses to decide whether a bug can be triggered. Out-of-bounds bugs plateau beyond 80GB, whereas integer overflows grow with larger memory. On the NVIDIA H100 (80GB), M2K finds 68 integer overflows and 19 out-of-bounds bugs; on the H200 (141GB), integer overflows rise to 119 while out-of-bounds bugs remain unchanged; on the B300 (288GB), integer overflows further increase to 162. This trend suggests that future GPUs with larger memory will expose more integer overflow bugs.

_Time and Monetary Cost._ M2K takes 1,073.62 total hours to complete its analysis: 1,032.99 for vLLM, 28.18 for Hugging Face, and 12.45 for research papers. Experiments run with multiple parallel processes, and the reported time reflects their aggregate. Using GPT costs $442.16. Considering that both the Python and CUDA codebases exceed 100,000 lines, M2K incurs moderate time and monetary costs.

More specifically, cuKLEE consumes 979.86 hours, substantially more than HFProbe (93.76 hours). HFProbe generates 1,274 distinct model configurations. Because many vLLM kernels are shared across models, we merge identical analysis contexts, yielding 8,562 unique contexts for cuKLEE. Kernel analysis completes within one hour for 7,784 cases and reaches the limit for 778 cases. All kernels exceeding the one-hour limit contain 600+ lines of CUDA code.

**Answer to effectiveness:** _M2K can accurately detect integer overflows and buffer overflows in CUDA kernels used within LLM inference systems._

### 6.2. Coverage and Advancement

Table 6. Comparison with baseline techniques. _(20 bugs are for each row. ‘/’: not applicable.)_

|                | **Honeycomb** | **GKLEE** | **ESBMC-GPU** | **cuKLEE** |
| -------------- | ------------- | --------- | ------------- | ---------- |
| **vLLM**       | /             | /         | /             | 15         |
| **Simplified** | 0             | 5         | 3             | 19         |

#### 6.2.1. Methodology

We evaluate coverage using the 20 known vLLM bugs from Section 2.3. Since most of the bugs were reported by users without model information, we evaluate only cuKLEE. We retain inputs required by the model architecture, if any, and treat the rest as symbolic when running cuKLEE.

We compare cuKLEE with three static CUDA analysis tools: Honeycomb’s validator (Mai et al., 2023), GKLEE (Li et al., 2012), and ESBMC-GPU (Pereira et al., 2016). These tools cannot run directly on vLLM kernels due to incompatibilities with modern C++, CUDA, and PyTorch/vLLM libraries. Moreover, GKLEE and ESBMC-GPU require a `main()` function as their entry point, which vLLM kernels lack. To enable comparison, we simplify the vLLM kernels by rewriting modern CUDA and C++ features with legacy constructs, removing PyTorch and vLLM dependencies, and adding a `main()` function for each kernel that replaces the original wrapper and allocates GPU memory for tensors. The simplified kernels preserve the root causes of the bugs. Because Honeycomb targets HIP kernels (Advanced Micro Devices, Inc., 2025b), we additionally translate CUDA APIs to HIP equivalents using hipify-perl (Advanced Micro Devices, Inc., 2025a). We do not compare with other related tools because they are not free (Company, 2025; Parasoft, 2025) or their code is not available (Chatterjee et al., 2025; Li et al., 2010; Li et al., 2014a; Li et al., 2013a).

#### 6.2.2. Experimental Results

As shown in Table 6, cuKLEE identifies 15 of the 20 known bugs, demonstrating _strong coverage of real memory errors in CUDA kernels_. Specifically, the detected bugs comprise nine integer overflows, five out-of-bounds accesses, and one null-pointer dereference, underscoring _cuKLEE’s ability to detect the three bug classes_.

Figure 6 shows an out-of-bounds error. The wrapper function (omitted for brevity) allocates shared memory to record how threads assign tokens to experts. As shown on line 2, the first `num_experts + 1` entries store the total token count and the per-expert counts. The remaining entries form a 2D array storing per-thread, per-expert token routing plus one slot per expert for the expert’s total. Line 5 attempts to skip this first region so that lines 7–9 operate on the second, but incorrectly uses the thread count (`blockDim.x`), instead of expert count, to compute the offset. As marked on line 1, when the expert count is below 32, the thread count exceeds it, leading to a buffer overflow on line 8. cuKLEE correctly reports this, with `threadIdx.x=31` and `num_experts=8`.

Figure 6. An out-of-bounds bug from vLLM.

⬇

1 `// num_thread = std::max(num_experts, 32)`

2 `// share_mem size: num_experts+1+(num_thread+1)*num_experts`

3 ****global******void**`moe_align_block_size_kernel``(``int32_t``num_experts``){`

4 **extern******shared****`int32_t``shared_mem``[];`

5 `-``int32_t``*``tokens_cnts``=``shared_mem``+`**blockDim**`.``x``+``1;`

6 `+``int32_t``*``tokens_cnts``=``shared_mem``+``num_experts``+``1;`

7 **for**`(`**int**`i``=``0;``i``<``num_experts``;``++``i``)``{`

8 `tokens_cnts``[``num_experts``*``(`**threadIdx**`.``x``+``1)``+``i``]``=``0;``// OOB`

9 `}}`

The missed bugs arise for four reasons. First, one null-pointer dereference occurs because the kernel accesses data on a different GPU, undetectable via static analysis. Second, one out-of-bounds is caused by a mismatch between a tensor’s declared shape and the underlying memory layout; cuKLEE assumes consistency between them and thus misses the issue. Third, two bugs exceed the one-hour analysis limit and remain undetected. Fourth, cuKLEE lacks support for C++ `std::map`, causing it to miss one bug that depends on this construct. For the simplified kernels, cuKLEE still misses the first bug but successfully identifies the other four.

_Honeycomb_ detects no bugs because it only checks whether memory accesses stay within one of four coarse memory regions (protected, read-only, read-write, and private). All tested out-of-bounds accesses fall inside the read-write region, so Honeycomb cannot catch them.

_GKLEE_ detects four out-of-bounds accesses and one integer overflow, but misses the rest for three reasons. First, seven bugs require `threadIdx.x` or `blockIdx.x` to exceed 30, but GKLEE assumes small constant values for both. Second, GKLEE fully unrolls loops, causing the analysis of seven bugs to hit the one-hour timeout. Third, GKLEE cannot detect the bug due to the kernel and its data on different GPUs.

_ESBMC-GPU_ identifies two out-of-bounds accesses and one integer overflow. It misses nine, seven, and one bugs respectively for the same reasons as GKLEE.

**Answer to coverage and advancement:** _cuKLEE detects most of the tested known bugs, substantially more than the baselines, demonstrating its strong coverage of real CUDA memory bugs and its advantages over existing techniques._

### 6.3. Rationality of Components

#### 6.3.1. Methodology

We conduct an ablation study by disabling individual components of M2K and comparing each variant against the full system. We use the same vLLM models, kernels, and experimental setup as in Section 6.1, making the results directly comparable to those reported there. The variants are: ① _Without HFProbe._ We run cuKLEE directly on kernel wrapper functions without guidance from HFProbe. ② _Without cuKLEE._ We execute each model on real GPUs using both original and mutated configurations, and record runtime errors (_e.g._, “illegal memory access”). Experiments are parallelized across four RTX 5090s and four H100s; since only error occurrence is checked, hardware differences do not affect results. ③ _Without configuration mutation._ We run M2K on the collected config.json files and frameworks’ default configurations, without any mutations. ④ _Without validation._ All bugs reported by symbolic execution are treated as final outputs without validation.

Figure 7. Contributions of M2K’s components. _(26 bugs detected in vLLM. W.O.: without, C: cuKLEE, H: HFProbe, M: configuration mutation, and V: Validation.)_

#### 6.3.2. Experimental Results

The full-featured version of M2K detects the most bugs in Figure 7, demonstrating _the value of each component_.

Removing HFProbe causes cuKLEE to report 2,349 false positives for two reasons. First, cuKLEE may infer tensor shapes that are theoretically possible but never occur in reality, leading to incorrect out-of-bounds reports. For example, in Figure 2, cuKLEE incorrectly assigns tensor `scale` a zero size to trigger out-of-bounds access on line 4 of Figure 2. However, this tensor always has one element in reality, making such a case infeasible. Second, cuKLEE may treat tensor shape values or other parameters as having extremely large, unrealistic values (_e.g._, a hidden size of 2,147,483,640). Moreover, without model-architecture information, all tensor shapes become symbolic, forcing cuKLEE to explore far more possibilities. As a result, it fails to complete the analysis of 25 kernels within one hour, 18 more than when architecture information is available, and increases the average analysis time per kernel by $2.1\times$. The six missed bugs are due to this reason.

With cuKLEE disabled, no runtime errors are detected, so this variant reports nothing. Our experiments use a maximum batch size of 5 and a sequence length of 17 (only 85 tokens in total), far too few to expose hidden bugs. This shows that M2K uncovers issues that would otherwise appear only at large production scales.

Without configuration mutation, only 21 of the 50 CUDA kernels are exercised, leading M2K to miss 19 bugs.

Disabling validation causes M2K to report 15 more false positives. Five are cases where the token count is too large, causing memory usage to exceed the B300’s memory size. The remaining ten cases should be filtered out by rerunning the profiling backend with the batch size and sequence length reported by the solver.

**Answer to rationality:** _Each component of M2K plays a distinct and essential role in its overall effectiveness._

## 7. Limitations and Discussion

M2K currently targets Hugging Face models and CUDA kernels with tensor inputs, which together cover a large share of real-world usage. It profiles kernel usage without executing kernels on any specific GPU, making its effectiveness independent of any GPU hardware. M2K also supports GPU-dependent conditional compilation through cross-compilation and can handle fused kernels when the fused source code is available. At present, M2K does not support Triton kernels, NPU kernels, or TensorFlow models. However, applying its core idea of an explicit model-kernel interface to these settings is promising for uncovering potential issues.

M2K mutates execution configurations to trigger additional CUDA kernels. It does not aim to cover all possible models, nor is this necessary. In practice, users care about the specific model they deploy, rather than whether a kernel behaves correctly under every possible model. M2K therefore focuses on the kernel shapes exercised by a given model. Although our results show that the mutation is effective, it is far from a systematic inspection. Developing a more comprehensive inspection method remains future work.

In our experiments, cuKLEE analyzes each kernel for up to one hour. For certain kernels (_e.g._, `gptq_marlin_gemm()`), not all paths are explored, potentially missing memory bugs. Since cuKLEE inherits KLEE’s path exploration strategies designed for C/C++, optimizing them for CUDA code patterns is key to improving effectiveness.

Most bugs detected by M2K are integer overflows. Although such bugs look simple, we are not aware of a simpler way to resolve them. First, a static technique must track the numerical relations among variables, the path constraints under which these relations hold, and the constraints imposed by the model and the framework; without this information, it inevitably reports many false positives. Second, a dynamic technique must synthesize kernel inputs satisfying the model’s constraints and run them on real GPU hardware, both of which are hard to automate. Moreover, as our experiments show, most overflows silently corrupt computation results, making them difficult to detect dynamically. Third, simply using 64-bit integers everywhere is not an ideal solution because it increases both runtime and memory overhead. M2K overcomes these difficulties by combining dynamic profiling with static symbolic execution, enabling it to detect integer overflows both effectively and precisely.

## 8. Related Work

**Exploiting CUDA Memory Bugs.** Prior work shows that CUDA memory bugs are highly exploitable (Guo et al., 2024; Roels et al., 2025). They can enable control-flow hijacking (Di et al., 2016; Miele, 2016), mind-control attacks (Park et al., 2021), and side-channel attacks (Pietro et al., 2016; Naghibijouybari et al., 2018; Zhao et al., 2024a), leading to severe inference degradation or arbitrary code execution. These findings motivate our systematic analysis of CUDA kernels to detect memory bugs in them.

**Static techniques** have been developed to analyze CUDA kernels. ProofWright (Chatterjee et al., 2025) verifies kernels against specifications generated by LLMs. COVT (Li et al., 2019) translates CUDA into C/C++ and then detects integer and buffer overflows. Honeycomb’s validator (Mai et al., 2023) ensures memory accesses remain within predefined coarse-grained regions. Tong _et al._ extend Dartagnan with GPU consistency models (Tong et al., 2024). Methods based on symbolic execution have also been proposed (Betts et al., 2012; Li et al., 2010; Li et al., 2014a; Li et al., 2013a; Li et al., 2012; Pereira et al., 2016). Overall, these static techniques struggle with dynamically sized memory buffers, do not support the widely used `Tensor` library, and cannot handle varied kernel launch configurations. We evaluate three of them (Mai et al., 2023; Li et al., 2012; Pereira et al., 2016) in Section 6.2 and find they are limited in usability and less effective than cuKLEE. Commercial static tools also exist (Company, 2025; Parasoft, 2025), but their technical details are unavailable for analysis.

**Dynamic Techniques.** NVIDIA provides several mechanisms to enforce GPU memory safety. The GPU MMU reports “illegal memory access” errors when unmapped virtual addresses are accessed (Microsoft, 2025). CUDA-MEMCHECK (NVIDIA, 2022) and its successor Compute Sanitizer (NVIDIA, 2025) record metadata for GPU buffers, enabling detection of a broader range of memory errors at the cost of increased runtime overhead.

Researchers have also devoted efforts along this direction. GPUShield (Lee et al., 2022), GPUArmor (Ziad et al., 2025), cuCatch (Tarek Ibn Ziad et al., 2023), and LAK (Zhang and Hou, 2022) build on principles similar to Compute Sanitizer, with the first three emphasizing lower runtime overhead and the latter using lock-key metadata to provide stronger memory safety. GMOD (Di et al., 2018; Di et al., 2020) pads memory buffers and detects overflows by monitoring changes to the padding. IMT (Sullivan et al., 2023) and LMI (Lee et al., 2025) ensure GPU memory safety with ECC and unused upper bits of pointers, respectively. Race detection tools, including BARRACUDA (Eizenberg et al., 2017), GRace (Zheng et al., 2011), GMRace (Zheng et al., 2014), and LDetector (Li et al., 2014b), track the last-accessing thread for each memory location and identify unsynchronized concurrent accesses. Despite these advances, these techniques rely on specific inputs to trigger bugs, require instrumentation or hardware support, and many incur large runtime overhead.

Fuzzing techniques have also been proposed for CUDA kernels and machine learning libraries (Singh et al., 2026; Li et al., 2026; Liu et al., 2023; Ou et al., 2025). However, they overlook kernel usage context within LLM inference systems or target inference frameworks rather than CUDA kernels. They are ineffective in detecting memory bugs in CUDA kernels used in LLM inference systems.

## 9. Conclusion

This paper presents M2K, an automated tool combining dynamic model profiling with CUDA-specialized symbolic execution to detect CUDA memory bugs in LLM inference systems. M2K identifies 181 CUDA memory bugs in popular LLM inference systems when they perform inference with real models, demonstrating its practical effectiveness. Future work can improve the efficiency of symbolic execution for CUDA kernels and extend M2K to support NPU kernels.

## Acknowledgments

We thank the anonymous reviewers and shepherd for their insightful feedback and valuable suggestions, and Yotta Labs for providing the compute resources. This work was supported in part by the U.S. National Science Foundation (NSF) under awards CNS-1955965 and CCF-2145394, and by the National Natural Science Foundation of China under grant 92582108. Linhai Song is the corresponding author.

## References

- Adamopoulou and Moussiades (2020a) E. Adamopoulou and L. Moussiades An overview of chatbot technology. In Proceedings of the 16th IFIP International Conference on Artificial Intelligence Applications and Innovations (AIAI ’20), Neos Marmaras, Greece.
- Adamopoulou and Moussiades (2020b) E. Adamopoulou and L. Moussiades Chatbots: history, technology, and applications. Machine Learning with Applications 2, pp. 100006.
- Advanced Micro Devices, Inc. (2025a) Advanced Micro Devices, Inc. Hipify-perl. Note: https://rocm.docs.amd.com/projects/HIPIFY/en/latest/hipify-perl.html
- Advanced Micro Devices, Inc. (2025b) Advanced Micro Devices, Inc. What is HIP?. Note: https://rocm.docs.amd.com/projects/HIP/en/latest/index.html
- Bao et al. (2023) K. Bao, J. Zhang, Y. Zhang, W. Wang, F. Feng, and X. He Large language models for recommendation: progresses and future directions. In Proceedings of the 1st International ACM SIGIR Conference on Research and Development in Information Retrieval in the Asia Pacific Region (SIGIR-AP ’23), Beijing, China.
- Betts et al. (2012) A. Betts, N. Chong, A. Donaldson, S. Qadeer, and P. Thomson GPUVerify: a verifier for GPU kernels. In Proceedings of the 27th ACM SIGPLAN Conference on Object-Oriented Programming, Systems, Languages, and Applications (OOPSLA ’12), Tucson, AZ, USA.
- Boiko et al. (2023) D. A. Boiko, R. MacKnight, and G. Gomes Emergent autonomous scientific research capabilities of large language models. arXiv preprint arXiv:2304.05332.
- Bommasani (2021) R. Bommasani On the opportunities and risks of foundation models. arXiv preprint arXiv:2108.07258.
- Bubeck et al. (2023) S. Bubeck, V. Chandrasekaran, R. Eldan, J. Gehrke, E. Horvitz, E. Kamar, P. Lee, Y. T. Lee, Y. Li, S. Lundberg, et al. Sparks of artificial general intelligence: early experiments with GPT-4. arXiv preprint arXiv:2303.12712.
- Cadar et al. (2008) C. Cadar, D. Dunbar, and D. Engler KLEE: unassisted and automatic generation of high-coverage tests for complex systems programs. In Proceedings of the 8th USENIX Conference on Operating Systems Design and Implementation (OSDI ’08), San Diego, CA, USA.
- Chatterjee et al. (2025) B. Chatterjee, D. Zagieboylo, S. Damani, S. Hari, and C. Kozyrakis ProofWright: towards agentic formal verification of CUDA. arXiv preprint arXiv:2511.12294.
- Chen (2021) M. Chen Evaluating large language models trained on code. arXiv preprint arXiv:2107.03374.
- Claude (2026) Claude Models overview. Note: https://platform.claude.com/docs/en/about-claude/models/overview
- Company (2025) T. Q. Company CUDA code verification for safety-critical systems. Note: https://www.qt.io/quality-assurance/axivion-for-cuda
- Corporation (2025) N. Corporation CUDA C++ programming guide. Note: https://docs.nvidia.com/cuda/pdf/CUDA_C_Programming_Guide.pdf
- Dam et al. (2024) S. K. Dam, C. S. Hong, Y. Qiao, and C. Zhang A complete survey on LLM-based AI chatbots. arXiv preprint arXiv:2406.16937.
- Dao et al. (2022) T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Ré FlashAttention: fast and memory-efficient exact attention with IO-awareness. In Advances in Neural Information Processing Systems 35 (NeurIPS ’22), New Orleans, LA, USA.
- De Moura and Bjørner (2008) L. De Moura and N. Bjørner Z3: an efficient SMT solver. In Proceedings of the 14th International Conference on Tools and Algorithms for the Construction and Analysis of Systems (ETAPS ’08), Budapest, Hungary.
- Di et al. (2020) B. Di, J. Sun, H. Chen, and D. Li Efficient buffer overflow detection on GPU. IEEE Transactions on Parallel and Distributed Systems 32 (5), pp. 1161–1177.
- Di et al. (2016) B. Di, J. Sun, and H. Chen A study of overflow vulnerabilities on GPUs. In Proceedings of the 13th IFIP WG 10.3 International Conference on Network and Parallel Computing (NPC ’16), Xi’an, China.
- Di et al. (2018) B. Di, J. Sun, D. Li, H. Chen, and Z. Quan GMOD: a dynamic GPU memory overflow detector. In Proceedings of the 27th International Conference on Parallel Architectures and Compilation Techniques (PACT ’18), Limassol, Cyprus.
- Eizenberg et al. (2017) A. Eizenberg, Y. Peng, T. Pigli, W. Mansky, and J. Devietti BARRACUDA: binary-level analysis of runtime RAces in CUDA programs. In Proceedings of the 38th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI ’17), Barcelona, Spain.
- Face (2025) H. Face Qwen2-0.5B-Instruct/config.json. Note: https://huggingface.co/Qwen/Qwen2-0.5B-Instruct/blob/main/config.json
- Face (2026a) H. Face The AI community building the future. Note: https://huggingface.co/
- Face (2026b) H. Face Transformers. Note: https://huggingface.co/docs/transformers/en/index
- Google (2026) Google Gemini 3.1 Pro Preview. Note: https://ai.google.dev/gemini-api/docs/models/gemini-3.1-pro-preview
- Guo et al. (2024) Y. Guo, Z. Zhang, and J. Yang GPU memory exploitation for fun and profit. In Proceedings of the 33rd USENIX Security Symposium (USENIX Security ’24), Philadelphia, PA, USA.
- He and Song (2026a) M. He and L. Song TokenBleed: cross-user token leakage via integer overflow in CUDA kernels. Note: https://youtu.be/F-SQ7ii7ob4
- He and Song (2026b) M. He and L. Song TokenSmash: exploiting CUDA kernel buffer overflows to manipulate LLM inference. Note: https://www.youtube.com/watch?v=ZhKBPK7BeZ0
- Holtz and de Kok (2025) D. Holtz and D. de Kok From zero to GPU: a guide to building and scaling production-ready CUDA kernels. Note: https://huggingface.co/blog/kernel-builder
- Horner et al. (2020) E. Horner, D. Fraser, J. Jeronen, and P. Massot Pyan: static call-dependency graph generator for Python. Note: https://github.com/davidfraser/pyan
- Huang et al. (2025) W. Huang, Y. Liao, J. Liu, R. He, H. Tan, S. Zhang, H. Li, S. Liu, and X. Qi Mixture compressor for mixture-of-experts LLMs gains more. In Proceedings of the 13th International Conference on Learning Representations (ICLR ’25), Singapore.
- Jiang et al. (2024) J. Jiang, F. Wang, J. Shen, S. Kim, and S. Kim A survey on large language models for code generation. arXiv preprint arXiv:2406.00515.
- Kim et al. (2012) Y. Kim, M. Kim, Y. J. Kim, and Y. Jang Industrial application of concolic testing approach: a case study on libexif by using CREST-BV and KLEE. In Proceedings of the 34th International Conference on Software Engineering (ICSE ’12), Zurich, Switzerland.
- Kwon et al. (2023) W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica Efficient memory management for large language model serving with PagedAttention. In Proceedings of the 29th ACM SIGOPS Symposium on Operating Systems Principles (SOSP ’23), Koblenz, Germany.
- Lee et al. (2025) J. Lee, E. Chung, S. Singh, S. Na, Y. Kim, J. Lee, and H. Kim Let-Me-In: (still) employing in-pointer bounds metadata for fine-grained GPU memory safety. In 2025 IEEE International Symposium on High Performance Computer Architecture (HPCA), pp. 1648–1661.
- Lee et al. (2022) J. Lee, Y. Kim, J. Cao, E. Kim, J. Lee, and H. Kim Securing GPU via region-based bounds checking. In Proceedings of the 49th Annual International Symposium on Computer Architecture (ISCA ’22), New York, NY, USA.
- Lewis et al. (2020) P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis, W. Yih, T. Rocktäschel, S. Riedel, and D. Kiela Retrieval-augmented generation for knowledge-intensive NLP tasks. In Advances in Neural Information Processing Systems 33 (NeurIPS ’20), Vancouver, BC, Canada.
- Lewkowycz et al. (2022) A. Lewkowycz, A. Andreassen, D. Dohan, E. Dyer, H. Michalewski, V. Ramasesh, A. Slone, C. Anil, I. Schlag, T. Gutman-Solo, et al. Solving quantitative reasoning problems with language models. In Advances in Neural Information Processing Systems 35 (NeurIPS ’22), New Orleans, LA, USA.
- Li et al. (2010) G. Li, G. Gopalakrishnan, R. M. Kirby, and D. Quinlan A symbolic verifier for CUDA programs. In Proceedings of the 15th ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming (PPoPP ’10), Bangalore, India.
- Li et al. (2012) G. Li, P. Li, G. Sawaya, G. Gopalakrishnan, I. Ghosh, and S. P. Rajan GKLEE: concolic verification and test generation for GPUs. In Proceedings of the 17th ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming (PPoPP ’12), New Orleans, LA, USA.
- Li et al. (2013a) G. Li, S. P. Rajan, and I. Ghosh Symbolic execution and test generation for GPU programs. Note: U.S. Patent US8595701B2https://patents.google.com/patent/US8595701B2/en
- Li et al. (2026) M. Li, J. Devietti, S. Jana, and T. A. Khan Challenges and design considerations for finding CUDA bugs through GPU-native fuzzing. In Proceedings of the 2nd Workshop on Ethical Systems and Architecture Design (HotEthics ’26), Pittsburgh, PA, USA.
- Li et al. (2014a) P. Li, G. Li, and G. Gopalakrishnan Practical symbolic race checking of GPU programs. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC ’14), New Orleans, LA, USA.
- Li et al. (2014b) P. Li, C. Ding, X. Hu, and T. Soyata LDetector: a low overhead race detector for GPU programs. In Proceedings of the 5th Workshop on Determinism and Correctness in Parallel Programming (WoDet ’14), Salt Lake City, UT, USA.
- Li et al. (2019) W. Li, J. Sun, and H. Chen Detecting undefined behaviors in CUDA C. IEEE Access 7, pp. 182559–182572.
- Li et al. (2013b) Y. Li, Z. Su, L. Wang, and X. Li Steering symbolic execution to less traveled paths. ACM SIGPLAN Notices 48 (10), pp. 19–32.
- Liu et al. (2023) J. Liu, J. Lin, F. Ruffy, C. Tan, J. Li, A. Panda, and L. Zhang Nnsmith: generating diverse and valid test cases for deep learning compilers. In Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS ’23), Vancouver, Canada.
- Mai et al. (2023) H. Mai, J. Zhao, H. Zheng, Y. Zhao, Z. Liu, M. Gao, C. Wang, H. Cui, X. Feng, and C. Kozyrakis Honeycomb: secure and efficient GPU executions via static validation. In Proceedings of the 17th USENIX Symposium on Operating Systems Design and Implementation (OSDI ’23), Boston, MA, USA.
- Malinovskii et al. (2024) V. Malinovskii, D. Mazur, I. Ilin, D. Kuznedelev, K. Burlachenko, K. Yi, D. Alistarh, and P. Richtárik PV-Tuning: beyond straight-through estimation for extreme LLM compression. In Advances in Neural Information Processing Systems 37 (NeurIPS ’24), Vancouver, Canada.
- Microsoft (2025) Microsoft GpuMmu model. Note: https://learn.microsoft.com/en-us/windows-hardware/drivers/display/gpummu-model
- Miele (2016) A. Miele Buffer overflow vulnerabilities in CUDA: a preliminary analysis. Journal of Computer Virology and Hacking Techniques 12 (2), pp. 113–120.
- Naghibijouybari et al. (2018) H. Naghibijouybari, A. Neupane, Z. Qian, and N. Abu-Ghazaleh Rendered insecure: GPU side channel attacks are practical. In Proceedings of the 2018 ACM SIGSAC Conference on Computer and Communications Security (CCS ’18),
- NVIDIA (2022) NVIDIA CUDA-MEMCHECK. Note: https://docs.nvidia.com/cuda/archive/11.4.4/cuda-memcheck/index.html
- NVIDIA (2025) NVIDIA NVIDIA Compute Sanitizer. Note: https://developer.nvidia.com/compute-sanitizer
- OpenAI (2026a) OpenAI ChatGPT agent. Note: https://chatgpt.com/features/agent/
- OpenAI (2026b) OpenAI GPT-5.4. Note: https://developers.openai.com/api/docs/models/gpt-5.4
- Ou et al. (2025) S. Ou, Y. Li, L. Yu, C. Wei, T. Wen, Q. Chen, Y. Chen, H. Tang, and Z. Pan MirrorFuzz: leveraging LLM and shared bugs for deep learning framework APIs fuzzing. IEEE Transactions on Software Engineering 52 (1), pp. 360–375.
- Parasoft (2025) Parasoft NVIDIA CUDA and Parasoft. Note: https://www.parasoft.com/integrations/nvidia-cuda/
- Park et al. (2021) S. Park, O. Kwon, Y. Kim, S. K. Cha, and H. Yoon Mind control attack: undermining deep learning with GPU memory exploitation. Computers & Security 102, pp. 102115.
- Park et al. (2024) Y. Park, J. Hyun, S. Cho, B. Sim, and J. W. Lee Any-Precision LLM: low-cost deployment of multiple, different-sized LLMs. In Proceedings of the 41st International Conference on Machine Learning (ICML ’24), Vienna, Austria.
- Pereira et al. (2016) P. Pereira, H. Albuquerque, H. Marques, I. Silva, C. Carvalho, L. Cordeiro, V. Santos, and R. Ferreira Verifying CUDA programs using SMT-based context-bounded model checking. In Proceedings of the 31st ACM Symposium on Applied Computing (SAC ’16), Pisa, Italy.
- Pietro et al. (2016) R. D. Pietro, F. Lombardi, and A. Villani CUDA leaks: a detailed hack for CUDA and a (partial) fix. ACM Transactions on Embedded Computing Systems 15 (1), pp. 1–25.
- pybind11 (2025) pybind11 Pybind11 (v3) — seamless interoperability between C++ and Python. Note: https://pybind11.readthedocs.io/en/stable/
- Python (2026) Python Ast — abstract syntax trees. Note: https://docs.python.org/3/library/ast.html
- Roels et al. (2025) J. Roels, A. Jacobs, and S. Volckaert CUDA, woulda, shoulda: returning exploits in a SASS-y world. In Proceedings of the 18th European Workshop on Systems Security (EuroSec ’25), Rotterdam, Netherlands.
- Salis et al. (2021) V. Salis, T. Sotiropoulos, P. Louridas, D. Spinellis, and D. Mitropoulos PyCG: practical call graph generation in Python. In Proceedings of the 43rd International Conference on Software Engineering (ICSE ’21), Madrid, Spain.
- Singh et al. (2026) S. Singh, R. Han, J. Lee, S. Na, Y. Kim, T. Kim, and H. Kim CuFuzz: hardening CUDA programs through transformation and fuzzing. arXiv preprint arXiv:2601.01048.
- Sullivan et al. (2023) M. B. Sullivan, M. T. I. Ziad, A. Jaleel, and S. W. Keckler Implicit memory tagging: no-overhead memory safety using alias-free tagged ECC. In Proceedings of the 50th Annual International Symposium on Computer Architecture (ISCA ’23), Orlando, FL, USA.
- Tarek Ibn Ziad et al. (2023) M. Tarek Ibn Ziad, S. Damani, A. Jaleel, S. W. Keckler, and M. Stephenson cuCatch: a debugging tool for efficiently catching memory safety violations in CUDA applications. In Proceedings of the 44th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI ’23), Orlando, Florida, USA.
- Team et al. (2024) G. Team, P. Georgiev, V. I. Lei, R. Burnell, L. Bai, A. Gulati, G. Tanzer, D. Vincent, Z. Pan, S. Wang, et al. Gemini 1.5: unlocking multimodal understanding across millions of tokens of context. arXiv preprint arXiv:2403.05530.
- Tong et al. (2024) H. Tong, N. Gavrilenko, H. Ponce de Leon, and K. Heljanko Towards unified analysis of GPU consistency. In Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS ’24), San Diego, CA, USA.
- vLLM (2026) vLLM Cross-user data leak vulnerability. Note: https://github.com/vllm-project/vllm/security/advisories/GHSA-7m6h-x95x-82q5
- Wang et al. (2023) H. Wang, T. Fu, Y. Du, W. Gao, K. Huang, Z. Liu, P. Chandak, S. Liu, P. Van Katwyk, A. Deac, et al. Scientific discovery in the age of artificial intelligence. Nature 620 (7972), pp. 47–60.
- Wu et al. (2024) L. Wu, Z. Zheng, Z. Qiu, H. Wang, H. Gu, T. Shen, C. Qin, C. Zhu, H. Zhu, Q. Liu, H. Xiong, and E. Chen A survey on large language models for recommendation. World Wide Web 27 (5).
- You et al. (2024) H. You, Y. Guo, Y. Fu, W. Zhou, H. Shi, X. Zhang, S. Kundu, A. Yazdanbakhsh, and Y. C. Lin ShiftAddLLM: accelerating pretrained LLMs via post-training multiplication-less reparameterization. In Advances in Neural Information Processing Systems 37 (NeurIPS ’24), Vancouver, Canada.
- Zhang and Hou (2022) C. Zhang and R. Hou LAK: a low-overhead lock-and-key based schema for GPU memory safety. In Proceedings of the 2022 IEEE 40th International Conference on Computer Design (ICCD ’22), Lake Tahoe, NV, USA.
- Zhang and Wuxia (2019) G. Zhang and J. Wuxia Depends is a fast, comprehensive code dependency analysis tool. Note: https://github.com/multilang-depends/depends
- Zhao et al. (2023) W. X. Zhao, K. Zhou, J. Li, T. Tang, X. Wang, Y. Hou, Y. Min, B. Zhang, J. Zhang, Z. Dong, Y. Du, C. Yang, Y. Chen, Z. Chen, J. Jiang, R. Ren, Y. Li, X. Tang, Z. Liu, P. Liu, J. Nie, and J. Wen A survey of large language models. arXiv preprint arXiv:2303.18223.
- Zhao et al. (2024a) Y. Zhao, W. Xue, W. Chen, W. Qiang, D. Zou, and H. Jin Owl: differential-based side-channel leakage detection for CUDA applications. In Proceedings of the 54th Annual IEEE/IFIP International Conference on Dependable Systems and Networks (DSN ’24), Brisbane, Queensland, Australia.
- Zhao et al. (2024b) Z. Zhao, W. Fan, J. Li, Y. Liu, X. Mei, Y. Wang, Z. Wen, F. Wang, X. Zhao, J. Tang, et al. Recommender systems in the era of large language models (LLMs). IEEE Transactions on Knowledge and Data Engineering 36 (11), pp. 6889–6907.
- Zheng et al. (2024) L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng SGLang: efficient execution of structured language model programs. In Advances in Neural Information Processing Systems 37 (NeurIPS ’24), Vancouver, BC, Canada.
- Zheng et al. (2011) M. Zheng, V. T. Ravi, F. Qin, and G. Agrawal GRace: a low-overhead mechanism for detecting data races in GPU programs. In Proceedings of the 16th ACM Symposium on Principles and Practice of Parallel Programming (PPoPP ’11), San Antonio, TX, USA.
- Zheng et al. (2014) M. Zheng, V. T. Ravi, F. Qin, and G. Agrawal GMRace: detecting data races in GPU programs via a low-overhead scheme. IEEE Transactions on Parallel and Distributed Systems 25 (1), pp. 104–115.
- Zheng et al. (2023) Z. Zheng, K. Ning, Y. Wang, J. Zhang, D. Zheng, M. Ye, and J. Chen A survey of large language models for code: evolution, benchmarking, and future trends. arXiv preprint arXiv:2311.10372.
- Zhu et al. (2025) Y. Zhu, H. Yuan, S. Wang, J. Liu, W. Liu, C. Deng, H. Chen, Z. Liu, Z. Dou, and J. Wen Large language models for information retrieval: a survey. ACM Transactions on Information Systems 44 (1), pp. 1–54.
- Ziad et al. (2025) M. T. I. Ziad, S. Damani, M. Stephenson, S. W. Keckler, and A. Jaleel GPUArmor: a hardware-software co-design for efficient and scalable memory safety on GPUs. arXiv preprint arXiv:2502.17780.
