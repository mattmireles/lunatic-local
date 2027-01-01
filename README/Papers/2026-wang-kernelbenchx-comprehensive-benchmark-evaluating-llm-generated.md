# KernelBenchX: A Comprehensive Benchmark for Evaluating LLM-Generated GPU Kernels

> **Paper metadata**
>
> - **Authors:** Han Wang, Jintao Zhang, Kai Jiang, Haoxu Wang, Jianfei Chen, Jun Zhu
> - **Published:** 2026-05-06
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2605.04956v3`
> - **Source URL:** https://arxiv.org/abs/2605.04956v3
> - **Edition:** arxiv:2605.04956v3
> - **Ingest source:** `README/Papers/pdfs/2026-wang-kernelbenchx-comprehensive-benchmark-evaluating-llm-generated.pdf`
> - **PDF SHA-256:** `bf2185e8c3cb6531423287cb44906e6839340c75c1f88e31af5428d942c16320`
> - **Evidence Digest:** `2e3abc05b41b1166f6ae30a78a509fe856b17d269c31061545c3d8eeda7f2d15`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Papers:** [KernelMutate: Mutation-Guided Validation of Generated GPU Kernels](./2026-li-kernelmutate-mutation-guided-validation-generated-gpu.md) — cites this paper (arXiv:2605.04956)
- **Papers:** [CommBench: Can LLMs Write Correct and Efficient GPU Communication Code?](./2026-ma-commbench-can-llms-write-correct-efficient.md) — cites this paper (arXiv:2605.04956)
- **Papers:** [The Correctness Illusion in LLM-Generated GPU Kernels](./2026-sarkar-correctness-illusion-llm-generated-gpu-kernels.md) — cites this paper (arXiv:2605.04956)
- **Papers:** [KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?](./2026-zhang-kernelbench-verified-do-llm-generated-kernels.md) — cites this paper (arXiv:2605.04956)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# KernelBenchX: A Comprehensive Benchmark for Evaluating LLM-Generated GPU Kernels

**Han Wang**<sup>_∗_</sup> **Jintao Zhang**<sup>_∗_</sup> **Kai Jiang Haoxu Wang Jianfei Chen Jun Zhu**

https://github.com/BonnieW05/KernelBenchX

## Abstract

LLM-based Triton kernel generation has attracted significant interest, yet a fundamental empirical question remains unanswered: where does this capability break down, and why? We present `KernelBenchX`, a benchmark comprising 176 tasks across 15 categories for evaluating semantic correctness and hardware efficiency, and systematically compare five representative methods. Our results reveal that correctness varies substantially across task categories: 83.3% of Fusion tasks fail across all five methods, whereas 28 of 36 Math tasks are solved by at least one method. Iterative refinement improves Call success but does not consistently translate into better performance: across GEAK iterations, the Call rate increases from 43.8% to 53.4%, while average speedup drops from 1.26× to 1.16×. Across methods, 35.0% of the 655 complete strict timings are slower than the PyTorch eager baseline. Quantization remains particularly challenging, with zero successes across 6 tasks despite non-trivial Call rates, suggesting persistent difficulties in modeling numerical precision and quantization semantics. These findings highlight three priorities for future kernel generation: handling global coordination across fused operations, explicitly modeling numerical precision, and incorporating hardware efficiency into the generation process.

## 1 Introduction

**Background.** GPU kernel efficiency has become a central bottleneck in large-scale machine learning workloads Shah et al. (2024); Zhang et al. (2025e; a;b). Prior work such as DeepSeek-V3 Liu et al. (2024) demonstrates that at scale, competitive performance depends not only on model architecture but critically on kernel efficiency. This has motivated a growing body of work using LLMs to automate Triton Tillet et al. (2019) kernel generation Yu et al. (2026), ranging from training-based methods (AutoTriton Li et al. (2025b), TritonRL Woo et al. (2025)) to agent-based iterative systems (GEAK Wang et al. (2025a), STARK Dong et al. (2025)) to search-and-reasoning approaches (KernelEvolve Liao et al. (2025), ReGraph Gong et al. (2025)).

Accompanying this methodological progress, several benchmarks have been proposed. KernelBench Ouyang et al. (2025) provides multi-level evaluation from operators to end-to-end models. TritonBench Li et al. (2025a) focuses on Triton kernels with a dual-channel testing framework. MultiKernelBench Wen et al. (2025) adds cross-platform evaluation, and Robust-KBench Lange et al. (2025) emphasizes robustness against misleading performance gains.

> _∗_ Equal contribution.

**Limitations.** Despite recent progress, two fundamental questions about LLM-based kernel generation remain unresolved. First, the capability boundary is not well described: we do not yet know which types of tasks current methods handle reliably, which consistently fail, and why. Second, the role of iterative refinement is not well understood: it is unclear whether different strategies improve compilation, correctness, or performance, and to what extent. However, existing benchmarks are not designed to answer these questions, due to their unresolved task categories, insufficient correctness verification, and limited evaluation of efficiency.

**Our Method.** To address these limitations, we propose **`KernelBenchX`**, built on TritonBench-T and extended in three directions: (1) a robust two-stage correctness protocol designed to reject implementations passing output comparison by chance; (2) a unified 15-category taxonomy together with quantization and multi-precision task extensions, enabling fine-grained structural analysis; and (3) device-specific performance evaluation.

**Experimental Overview.** Using `KernelBenchX`, we conduct a systematic comparison of representative Triton kernel generation methods. Beyond aggregate benchmark results, we analyze method behavior across task categories, correctness outcomes, and efficiency metrics under a unified evaluation pipeline. We also collect error-correction and optimization pairs from the generation process for future training and inference-time improvement.

**Contributions.** Our main contributions are as follows:

- We introduce **`KernelBenchX`**, a benchmark for Triton kernel generation with category-aware evaluation of correctness and hardware efficiency.

- We conduct a systematic comparison of five representative methods under a unified pipeline.

- We identify three empirical findings that characterize the capability boundary of LLM-based kernel generation and provide mechanistic analysis for each.

- We release pairs of successive GEAK candidates collected during evaluation to support future training and inference.

## 2 Preliminary

### 2.1 Hardware Efficiency Metrics

Hardware efficiency describes how effectively a kernel uses the available hardware resources. Beyond runtime, it provides a more direct view of whether performance is close to the hardware limit. For a kernel $k$, let $T(k)$ denote the measured runtime, $B(k)$ the total bytes moved, and $F(k)$ the total floating-point operations. We define the achieved bandwidth and achieved throughput as

$$\mathrm{BW}(k) = \frac{B(k)}{T(k)}, \quad \mathrm{TP}(k) = \frac{F(k)}{T(k)}, \tag{1}$$

reported in GB/s and TFLOPS respectively. To enable comparison across hardware, we normalize these quantities by their corresponding peak values:

$$\mathrm{IOU}(k) = \frac{\mathrm{BW}(k)}{\mathrm{BW}_{\max}}, \quad \mathrm{MFU}(k) = \frac{\mathrm{TP}(k)}{\mathrm{TP}_{\max}}. \tag{2}$$

IOU measures memory bandwidth utilization, while MFU measures compute utilization. They are complementary, as some kernels are memory-bound while others are compute-bound.

Figure 1: Multiple methods generate Triton kernels from a shared task specification, and are evaluated under a unified pipeline measuring correctness, efficiency, and code quality.

### 2.2 Compared Methods

We compare five methods spanning key design axes: general-purpose versus specialized models, iterative refinement and domain-specific training.

**AutoTriton** Li et al. (2025b) is trained for Triton programming through supervised fine-tuning and reinforcement learning, representing the domain-specialized approach. **GEAK** Wang et al. (2025a) is an agentic framework with generator, evaluator, reflector, and optimizer modules. **KernelAgent** Wang et al. (2025b) is a multi-agent system based on a generate–verify–refine workflow. **Claude** serves as a general-purpose model baseline. **DeepSeek-Coder** Guo et al. (2024) provides a general-purpose code-generation baseline for examining performance on Triton tasks without explicit domain specialization.

## 3 Methodology

### 3.1 System Pipeline

Figure 1 illustrates the full evaluation pipeline. For each task, `KernelBenchX` provides a unified description including function interface, reference implementation, and task-specific constraints. Each method generates a candidate kernel through its dedicated adapter. All kernels are then evaluated by the same pipeline, with intermediate logs retained for error analysis.

### 3.2 Benchmark Design

### 3.2.1 Task Organization

`KernelBenchX` contains 176 tasks across 15 categories: Activation, Convolution, Fusion, Index, LinearAlgebra, Loss, Math, MatrixMultiply, Normalization, Optimizer, Pooling, Quantization, Random, Reduce, and SpatialOps. Categories were assigned based on computational structure rather than operator type, enabling comparison of tasks with similar parallel execution requirements.

Beyond the base benchmark, we extend task coverage with selected fp16, bf16, and int8 variants to evaluate kernel generation under low-precision constraints. We also introduce six dedicated quantization tasks, whose design and evaluation protocol are described separately below.

### 3.2.2 Quantization Task Design and Evaluation

We introduce six dedicated quantization tasks covering W8A8 and W4A16 settings. Their prompts explicitly specify the required quantization operations and implementation constraints, allowing us to assess not only whether a kernel produces correct outputs, but also whether it follows the prescribed procedure. This helps reveal deviations in models’ handling of specific task steps that output correctness alone may not capture.

We evaluate quantization correctness at two levels. A static checker screens for violations of implementation constraints, including the use of explicit quantization logic rather than forbidden high-level APIs. Numerical correctness is assessed using cosine similarity, L1 relative error, and RMSE, each subject to task-specific thresholds. Kernels that pass correctness evaluation proceed to performance testing, as for other benchmark tasks.

### 3.2.3 Correctness Protocol

`KernelBenchX` uses a two-stage correctness protocol designed to reject implementations that pass simple output comparisons by chance.

**Call Accuracy** checks whether generated code can be imported, compiled, and called correctly, and whether it satisfies task-level constraints.

**Execution Accuracy** checks whether outputs match the reference implementation across task-specific inputs, including standard and outlier-injected distributions where applicable. For standard tasks, dtype-aware numerical tolerances are applied.

### 3.2.4 Performance and Code Quality Protocol

Runtime is measured with a 100 ms warmup and a 1,000 ms measurement budget, with median runtime reported per input. Mutable inputs are restored outside the timed region for stateful operations. TF32 is disabled in PyTorch, and Triton’s default FP32 precision is set to IEEE. Speedup is computed against the PyTorch eager baseline on each target GPU as the ratio of total reference runtime to total candidate runtime across identical input configurations. Incomplete measurements are excluded from speedup statistics. Hardware efficiency is measured as max(IOU, MFU) to evaluate each kernel against its dominant bottleneck. Code quality is assessed through Maintainability Index (MI) and Cyclomatic Complexity (CC).

Note that FLOP- and byte-based quantities are derived from a fixed task-level target model (the intended computation under an idealized implementation), and should be interpreted as normalized efficiency proxies rather than measurements of the actual executed instructions.

## 4 Experiments

### 4.1 Experimental Setup

We evaluate all five methods on five NVIDIA GPUs: RTX 5090, RTX 4090, A100-PCIE-40GB, H20 and H800, under a unified software stack (Python 3.12, CUDA 12.8, PyTorch 2.11.0+cu128, Triton 3.6.0). All cross-machine speedups are computed against PyTorch baselines measured on the corresponding machine. All performance statistics are reported over accepted kernels with complete timings only. Missing responses count as failures, including 49 tasks for KernelAgent.

We configure each method as follows. AutoTriton uses its native prompting and decoding setup for single-pass generation. GEAK uses DeepSeek-V3.2-Chat as its underlying model, with a generation temperature of 1.0 and three rounds. At each round, it retains the top five ancestor candidates and generates four descendants from each selected ancestor. KernelAgent also uses DeepSeek-V3.2-Chat, with three parallel workers, up to five refinement rounds per worker, and a generation temperature of 0.4. Because our benchmark consists of single-operator tasks rather than `nn.Module` inputs requiring graph decomposition, we bypass KernelAgent’s Fuser pipeline and invoke its core generation API directly. Claude is evaluated in single-pass mode, using the returned code block directly as the final candidate. DeepSeek-Coder is likewise evaluated in single-pass mode, without additional refinement.

### 4.2 Overall Results

We report results under two implementation criteria. The _strict_ criterion requires all task-required tensor computations to be performed in Triton, while the _hybrid_ criterion allows partial delegation to PyTorch. Unless otherwise specified, we adopt the strict criterion throughout our analysis. Both criteria are applied through post-hoc source review, as detailed in Appendix B.

Table 1 reveals a sharp separation across success stages: call success, strict acceptance, and useful acceleration are distinct outcomes that do not imply one another. Two patterns stand out. First, a large fraction of callable kernels fail the strict criterion: although 61.4% of KernelAgent slots pass Call, only 20.8% are accepted, yielding a conversion of 33.9%. Second, even the strongest methods remain far from reliable. On the full task set, GEAK yields the highest strict acceptance at only 23.0%, while Claude yields 19.3%. On the 127 tasks with nonempty responses from all five methods, KernelAgent instead leads with 183 strict passes in 635 slots (28.8%), followed by GEAK with 157 (24.7%). DeepSeek-Coder achieves no Call successes, with observed failures including unavailable Triton APIs and undefined variables. These results motivate shifting the analysis from aggregate ranking toward understanding where and why the success frontier breaks down.

Table 1: Overall results on 176 tasks across five GPUs (880 task–GPU pairs per method). Call, Strict, and Hybrid denote pass rates (%). Conversion is the strict pass rate among Call successes. _N_ counts strictly accepted task–GPU pairs with complete timings. Mean reports their average speedup.

| Method         | Call | Strict | Hybrid | Conversion | _N_ | Mean (_×_) |
| -------------- | ---- | ------ | ------ | ---------- | --- | ---------- |
| AutoTriton     | 34.7 | 14.8   | 18.9   | 42.6       | 125 | 1.597      |
| GEAK           | 53.4 | 23.0   | 29.3   | 43.0       | 202 | 1.156      |
| KernelAgent    | 61.4 | 20.8   | 20.8   | 33.9       | 163 | 1.256      |
| Claude         | 39.8 | 19.3   | 23.3   | 48.6       | 165 | 1.326      |
| DeepSeek-Coder | 0.0  | 0.0    | 0.0    | –          | 0   | –          |

Figure 2: Category-wise strict acceptance across the four methods with at least one pass.

### 4.3 Correctness Is Category-Structured

Figure 2 reveals a striking pattern: acceptance rates vary dramatically across categories, from zero in `SpatialOps` and `Quantization` to 0.8 for GEAK in `Optimizer`. Under strict evaluation, at least one method succeeds on at least one GPU for 28 of 36 Math tasks but only 10 of 60 Fusion tasks. To quantify the relative importance of task structure and method choice, we perform leave-one-task-out prediction. For each task, we predict the acceptance rate of each method using either the average acceptance rate of other tasks in the same category or that of the same method across other tasks. Under strict evaluation, category-based prediction achieves lower log loss than method-based prediction (0.363 vs. 0.397), indicating that task category is more informative than method identity in predicting correctness.

Table 2 further exposes where failures concentrate. `Activation` and `Math` convert callable candidates to strict passes at rates of 82.1% and 67.7%, respectively, while `Fusion` and `MatrixMultiply` reach 14.4% and 50.4%, and `Quantization` and `SpatialOps` reach 0%.

These failures extend beyond front-end syntax problems. To probe whether failure is instead reducible to code complexity, we estimate the Pearson correlation of task-level static structure proxies with pooled strict failure. Intermediate assignment count yields the strongest signal ($r \approx 0.28$), while cyclomatic complexity yields $r \approx 0.17$ (Table 6).

### 4.4 Iterative Refinement Repairs Rather Than Optimizes

Figure 3 illustrates a consistent pattern: across three GEAK rounds, the call rate rises from 43.8% to 53.4% and strict acceptance from 14.5% to 23.0%, while average speedup declines from $1.26\times$ to $1.16\times$. Although iterative refinement expands correctness coverage, these gains do not consistently translate into improved kernel performance.

Table 2: Selected categories across four methods with at least one Call success. Rates are percentages. Conversion is strict acceptance conditional on Call.

| Category       | Slots | Call | Strict | Conversion | Hybrid |
| -------------- | ----- | ---- | ------ | ---------- | ------ |
| Activation     | 200   | 70.0 | 57.5   | 82.1       | 57.5   |
| Math           | 720   | 68.8 | 46.5   | 67.7       | 46.5   |
| Fusion         | 1200  | 37.5 | 5.4    | 14.4       | 10.4   |
| MatrixMultiply | 200   | 56.5 | 28.5   | 50.4       | 36.5   |
| LinearAlgebra  | 340   | 19.1 | 0.0    | 0.0        | 4.4    |
| Quantization   | 120   | 29.2 | 0.0    | 0.0        | 0.0    |
| SpatialOps     | 60    | 25.0 | 0.0    | 0.0        | 0.0    |

Figure 3: GEAK Iteration Trajectory.

To understand this divergence, we examine newly repaired kernels and previously correct kernels separately. In an iterative round, newly repaired kernels average only $0.90\times$ speedup, compared with $1.27\times$ for previously correct kernels. Furthermore, for kernels that remain correct across consecutive rounds—and even for the subset that undergoes code modifications—the median speedup ratio stays virtually flat at $1.002\times$ and $1.000\times$, respectively. Together, these findings indicate that iterative refinement primarily expands the set of correct implementations, with limited evidence of systematic performance optimization.

### 4.5 High-Performance Kernel Generation Remains Challenging

Semantic correctness is necessary, but alone insufficient for practical deployment. Across the 655 complete timings for 685 strictly accepted slots, 35.0% remain slower than eager PyTorch, and the pooled median speedup is only 1.0036×. Only 196 of 4,400 slots (4.45%) exceed 1.1×. For 130 method-task pairs on all five devices, the max/min speedup ratio has a median of 1.09×, a mean of 1.39×, and reaches 9.75× in the worst case. Ten ratios exceed two. Figure 4 shows that the fraction of strict timings slower than PyTorch ranges from 29.0% on RTX 5090 to 45.0% on H20.

Figure 4: Cross-hardware speedup distribution for complete strict timings. Boxes span quartiles, lines mark medians and dots mark means on the log scale.

### 4.6 Case Studies

The following cases provide mechanistic illustrations of the three findings reported in Section 5, grounding each claim in concrete kernel-level evidence.

### 4.6.1 Case 1: Local, Single-Path Semantics Define the Success Ceiling

For the `logit` task, GEAK, Claude and KernelAgent all produce correct kernels achieving approximately 3.34× speedup on RTX 4090. The task is structurally minimal: each output element depends on exactly one input element, clipping is purely local, and the kernel requires neither cross-block reduction nor inter-instance coordination. The following listing shows Claude’s implementation of the elementwise computation.

```python
1  pid = tl.program_id(0)
2  block_start = pid * BLOCK_SIZE
3  offsets = block_start + tl.arange(0, BLOCK_SIZE)
4  mask = offsets < n_elements
5  x = tl.load(input_ptr + offsets, mask=mask)
6  if use_eps:
7      z = tl.minimum(tl.maximum(x, eps), 1.0 - eps)
8  else:
9      z = x
10 y = tl.log(z / (1.0 - z))
11 tl.store(output_ptr + offsets, y, mask=mask)
```

This case illustrates that when data dependence is lane-local and the implementation path is near-template, different methods can converge to both correct and efficient kernels.

### 4.6.2 Case 2: Non-Local Semantic Composition Fails at Correctness

For `fused_exp_mean`, GEAK generates a kernel that compiles successfully, yet produces numerically incorrect outputs. The failure is not a syntax error, but a subtle interaction among padding semantics, a nonlinear transform, and a global reduction.

```
1  x = tl.load(input_ptr + offset, mask=mask, other=0.0)
2  exp_x = tl.math.exp(x.to(tl.float32))
3  block_sum = tl.sum(exp_x, axis=0)
4  if tl.program_id(0) == 0:
5      tl.store(output_ptr, 0.0)
6  tl.atomic_add(output_ptr, block_sum)
```

Because masked-off lanes are zero-padded before exponentiation, each one adds `exp(0)=1` instead of 0 to the global reduction. In addition, initializing the output inside program 0 introduces a race condition that can overwrite partial results from other programs. Together, these bugs show how Triton patterns that look completely reasonable in isolation can still break global correctness.

### 4.6.3 Case 3: Iterative Refinement Converges to Correct but Slow Kernels

The GEAK trajectory on `Index/expand_where` illustrates a repair that stops at correctness. The task requires `torch.where` over three operands that must be aligned under broadcasting before the predicate is applied. On RTX 5090, Round 0 fails Call. Round 1 passes Call but fails correctness. Round 2 fixes the mapping and passes the correctness gate on all five devices, but records a mean speedup of only 0.089×.

```
1  remaining = offsets
2  for dim in range(output_ndim):
3      multiplier = tl.load(output_multipliers_ptr + dim)
4      coord = remaining // multiplier
5      remaining = remaining % multiplier
6      ...
```

Iterative feedback rewards correctness but provides insufficient signal about efficiency. Thus, the surviving kernel converges to an expensive implementation that recovers broadcast coordinates via radix decomposition and performs per-axis shape and stride lookups for each operand.

## 5 Insights

**Insight 1: Global-Contract Semantic Failure.** As shown in Section 4.3, task category predicts strict acceptance more accurately than method identity, and the correctness gap between easy and hard categories persists despite non-trivial compile rates—ruling out front-end syntax as the primary cause. Static complexity proxies correlate only weakly with failure (_r ≤_ 0_._28), confirming that the boundary is not reducible to code length or branching depth. Instead, failures occur on tasks where correctness depends on maintaining consistent tensor semantics across different dimensions, memory layouts, and parallel program instances. These constraints span the entire kernel and are therefore difficult to recover through local edits alone. Case 4.6.2 concretizes this mechanism: models produce locally plausible Triton idioms while violating the global contract those idioms must collectively satisfy. Case 4.6.1 provides a contrasting example: when data dependence is lane-local, no such global contract exists, and most methods are reliably correct.

**Insight 2: Repair-Biased Iterative Refinement.** As shown in Section 4.4, GEAK refinement reliably expands compilability and strict acceptance, but kernel performance often fails to improve and can even degrade across iterations. The near-unity median speedup ratios among previously correct kernels with source code changes further suggest that current refinement loops operate primarily as repair mechanisms. The underlying asymmetry is structural: repair responds to explicit, local error signals (compilation errors, shape mismatches, failing outputs), while performance improvement requires plan-level decisions about tiling, memory layout, and kernel boundaries, which are not recoverable from the feedback available in current iterative pipelines. Case 4.6.3 illustrates this behavior in a concrete setting. As a result, iterative refinement reliably converges to semantically correct implementations, but not to efficient ones. The feedback signal that drove convergence provided insufficient information about this cost, limiting the ability of the iterative process to address it.

**Insight 3: Performance as an Unsolved Frontier.** Among complete strict timings, 35.0% remain slower than eager PyTorch, and the pooled median speedup is only 1_.*0036*×_ (Section 4.5). Cross-machine variation compounds this challenge for some kernels: the max/min speedup ratio reaches 9_.*75*×_ in the worst case, even though the median is only 1_.*09*×_. Taken together with Insights 1 and 2, this suggests that correctness and performance represent distinct frontiers: current methods have partially crossed the correctness boundary, but closing the performance gap will likely require qualitatively different mechanisms, such as explicit hardware-aware search or performance-signal feedback, rather than refinements to existing correctness-driven pipelines.

## 6 Conclusion

We introduce `KernelBenchX` to characterize the capability boundary of LLM-based Triton kernel generation through category-aware evaluation across 176 tasks on five GPUs. Three insights emerge. The correctness boundary is category-structured, with particular difficulties in non-local semantic coordination. Iterative refinement is repair-biased: it expands the feasible set with little change in median speedup among revised, previously accepted kernels. Performance validity remains a distinct and unsolved challenge.

Together, these results indicate that the capability boundary of current LLM-based kernel generation is not a single wall but a sequence of distinct barriers - compilability, semantic correctness, hardware efficiency and performance portability - each requiring different mechanisms to clear. Prompt engineering and iterative refinement are well-suited to compilability but structurally insufficient for the rest. Progress will likely require mechanisms for reasoning about global tensor contracts and parallel reduction semantics, training signals that reward numerical fidelity rather than surface resemblance, and efficiency-aware generation with explicit hardware cost feedback. We release `KernelBenchX` together with the iteration-level transition pairs collected during evaluation to support research in these directions.

## References

- Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. Evaluating large language models trained on code. _arXiv preprint arXiv:2107.03374_ , 2021.

- Juncheng Dong, Yang Yang, Tao Liu, Yang Wang, Feng Qi, Vahid Tarokh, Kaushik Rangadurai, and Shuang Yang. Stark: Strategic team of agents for refining kernels. _arXiv preprint arXiv:2510.16996_ , 2025.

- Junfeng Gong, Zhiyi Wei, Junying Chen, Cheng Liu, and Huawei Li. From large to small: Transferring cuda optimization expertise via reasoning graph. _arXiv preprint arXiv:2510.19873_ , 2025.

- Daya Guo, Qihao Zhu, Dejian Yang, Zhenda Xie, Kai Dong, Wentao Zhang, Guanting Chen, Xiao Bi, Yifan Wu, YK Li, et al. Deepseek-coder: when the large language model meets programming–the rise of code intelligence. _arXiv preprint arXiv:2401.14196_ , 2024.

- Robert Tjarko Lange, Qi Sun, Aaditya Prasad, Maxence Faldor, Yujin Tang, and David Ha. Towards robust agentic cuda kernel benchmarking, verification, and optimization. _arXiv preprint arXiv:2509.14279_ , 2025.

- Jianling Li, Shangzhan Li, Zhenye Gao, Qi Shi, Yuxuan Li, Zefan Wang, Jiacheng Huang, Haojie Wang, Jianrong Wang, Xu Han, et al. Tritonbench: Benchmarking large language model capabilities for generating triton operators. In _Findings of the Association for Computational Linguistics: ACL 2025_ , pp. 23053–23066, 2025a.

- Shangzhan Li, Zefan Wang, Ye He, Yuxuan Li, Qi Shi, Jianling Li, Yonggang Hu, Wanxiang Che, Xu Han, Zhiyuan Liu, et al. Autotriton: Automatic triton programming with reinforcement learning in llms. _arXiv preprint arXiv:2507.05687_ , 2025b.

- Gang Liao, Hongsen Qin, Ying Wang, Alicia Golden, Michael Kuchnik, Yavuz Yetim, Jia Jiunn Ang, Chunli Fu, Yihan He, Samuel Hsia, et al. Kernelevolve: Scaling agentic kernel coding for heterogeneous ai accelerators at meta. _arXiv preprint arXiv:2512.23236_ , 2025.

- Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. Deepseek-v3 technical report. _arXiv preprint arXiv:2412.19437_ , 2024.

- Anne Ouyang, Simon Guo, Simran Arora, Alex L Zhang, William Hu, Christopher Ré, and Azalia Mirhoseini. Kernelbench: Can llms write efficient gpu kernels? _arXiv preprint arXiv:2502.10517_ , 2025.

- Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao. Flashattention-3: Fast and accurate attention with asynchrony and low-precision. In _The Thirty-eighth Annual Conference on Neural Information Processing Systems_ , 2024.

- Philippe Tillet, Hsiang-Tsung Kung, and David Cox. Triton: an intermediate language and compiler for tiled neural network computations. In _Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages_ , pp. 10–19, 2019.

- Jianghui Wang, Vinay Joshi, Saptarshi Majumder, Xu Chao, Bin Ding, Ziqiong Liu, Pratik Prabhanjan Brahma, Dong Li, Zicheng Liu, and Emad Barsoum. Geak: Introducing triton kernel ai agent & evaluation benchmarks. _arXiv preprint arXiv:2507.23194_ , 2025a.

- Laura Wang et al. Kernelfalcon: Deep agent architecture for autonomous GPU kernel generation. PyTorch Blog, November 2025b. URL `https://pytorch.org/blog/kernelfalcon-autonomous-gpu-kernel-generation-via-deep-agents/` .

- Zhongzhen Wen, Yinghui Zhang, Zhong Li, Zhongxin Liu, Linna Xie, and Tian Zhang. Multikernelbench: A multi-platform benchmark for kernel generation. _arXiv preprint arXiv:2507.17773_ , 2025.

- Samuel Williams, Andrew Waterman, and David Patterson. Roofline: an insightful visual performance model for multicore architectures. _Communications of the ACM_ , 52(4):65–76, 2009.

- Jiin Woo, Shaowei Zhu, Allen Nie, Zhen Jia, Yida Wang, and Youngsuk Park. Tritonrl: Training llms to think and code triton without cheating. _arXiv preprint arXiv:2510.17891_ , 2025.

- Yang Yu, Peiyu Zang, Chi Hsu Tsai, Haiming Wu, Yixin Shen, Jialing Zhang, Haoyu Wang, Zhiyou Xiao, Jingze Shi, Yuyu Luo, et al. Towards automated kernel generation in the era of llms. _arXiv preprint arXiv:2601.15727_ , 2026.

- Jintao Zhang, Rundong Su, Chunyu Liu, Jia Wei, Ziteng Wang, Haoxu Wang, Pengle Zhang, Huiqiang Jiang, Haofeng Huang, Chendong Xiang, et al. Efficient attention methods: Hardware-efficient, sparse, compact, and linear attention. a.

- Jintao Zhang, Pengle Zhang, Jun Zhu, Jianfei Chen, et al. Sageattention: Accurate 8-bit attention for plug-and-play inference acceleration. In _The Thirteenth International Conference on Learning Representations_ , b.

- Jintao Zhang, Haofeng Huang, Pengle Zhang, Jia Wei, Jun Zhu, and Jianfei Chen. Sageattention2: Efficient attention with thorough outlier smoothing and per-thread int4 quantization. _arXiv preprint arXiv:2411.10958_ , 2024.

- Jintao Zhang, Haoxu Wang, Kai Jiang, Shuo Yang, Kaiwen Zheng, Haocheng Xi, Ziteng Wang, Hongzhou Zhu, Min Zhao, Ion Stoica, et al. Sla: Beyond sparsity in diffusion transformers via fine-tunable sparse-linear attention. _arXiv preprint arXiv:2509.24006_ , 2025a.

- Jintao Zhang, Jia Wei, Pengle Zhang, Xiaoming Xu, Haofeng Huang, Haoxu Wang, Kai Jiang, Jun Zhu, and Jianfei Chen. Sageattention3: Microscaling fp4 attention for inference and an exploration of 8-bit training. _arXiv preprint arXiv:2505.11594_ , 2025b.

- Jintao Zhang, Chendong Xiang, Haofeng Huang, Jia Wei, Haocheng Xi, Jun Zhu, and Jianfei Chen. Spargeattn: Accurate sparse attention accelerating any model inference. _arXiv preprint arXiv:2502.18137_ , 2025c.

- Jintao Zhang, Xiaoming Xu, Jia Wei, Haofeng Huang, Pengle Zhang, Chendong Xiang, Jun Zhu, and Jianfei Chen. Sageattention2++: A more efficient implementation of sageattention2. _arXiv preprint arXiv:2505.21136_ , 2025d.

- Jintao Zhang, Kaiwen Zheng, Kai Jiang, Haoxu Wang, Ion Stoica, Joseph E Gonzalez, Jianfei Chen, and Jun Zhu. Turbodiffusion: Accelerating video diffusion models by 100-200 times. _arXiv preprint arXiv:2512.16093_ , 2025e.

- Jintao Zhang, Marco Chen, Haoxu Wang, Kai Jiang, Ion Stoica, Joseph E Gonzalez, Jianfei Chen, and Jun Zhu. Sagebwd: A trainable low-bit attention. _arXiv preprint arXiv:2603.02170_ , 2026a.

- Jintao Zhang, Haoxu Wang, Kai Jiang, Kaiwen Zheng, Youhe Jiang, Ion Stoica, Jianfei Chen, Jun Zhu, and Joseph E. Gonzalez. SLA2: Sparse-Linear Attention with Learnable Routing and QAT. 2026b.

## Technical Appendices and Supplementary Material

- Section A: Benchmark and Evaluation Details

- Section B: Detailed Results

- Section C: Quantization Details

- Section D: Analysis: Why LLMs Cannot Reliably Generate High-Performance Kernels

- Section E: Artifacts: Transition Pairs for Repair and Optimization Analysis

## A Benchmark and Evaluation Details

### A.1 Task List and Category Taxonomy

`KernelBenchX` contains 176 tasks spanning 15 fine-grained categories (Figure 5). Rather than organizing tasks by operator type, we group them by the _type of knowledge required to produce a correct implementation_ , enabling category-level analysis of systematic failure modes.

**Direct specification tasks (Activation, Math). Activation** (10) and **Math** (36) are primarily defined by explicit formulas or standard library semantics (e.g., ReLU, softmax). Correctness largely reduces to faithful translation of the specification, with occasional subtleties in composition or numerical stability.

**Parallel aggregation structures (Reduce, Pooling, Normalization). Reduce** (6), **Pooling** (2), and **Normalization** (5) depend on aggregation over a defined scope (e.g., reduction axis or normalization domain). Errors typically arise from incorrect scope or inconsistent statistics; some variants extend to matrix-level aggregation (e.g., spectral normalization).

**Structured multi-operand computation (MatrixMultiply, LinearAlgebra). MatrixMultiply** (10) centers on structured two-operand computation, often combined with additional reductions. **LinearAlgebra** (17) involves decompositions (SVD, QR, LU) with coupled multi-output constraints (e.g., _A_ = _USV_<sup>_H_</sup> ), requiring consistency across outputs.

**Indexed and spatial computation (Convolution, Index, SpatialOps). Convolution** (2), **Index** (6), and **SpatialOps** (3) are dominated by address computation rather than value arithmetic. Convolution requires boundary-aware sliding windows; Index tasks involve gather/scatter or masked selection; SpatialOps rely on coordinate mapping and interpolation.

**Compositional kernels (Fusion). Fusion** (60) composes multiple operations within a single task. Correctness depends on preserving invariants across operation boundaries, especially when combining elementwise, reduction, and normalization steps.

**Semantic contract categories (Loss (6), Optimizer (5), Random (2), Quantization (6)).** These categories require knowledge beyond direct formulas. **Loss** and **Optimizer** involve API-level contracts (e.g., reduction modes, state updates). **Random** includes both stochastic sampling and deterministic tensor factories (e.g., `logspace` ), requiring consistency under seeding and device semantics. **Quantization** follows an approximation contract, evaluated by multiple precision metrics rather than exact equality.

**Discussion.** These categories reflect different types of knowledge: explicit specifications, structured parallel patterns, compositional reasoning, and contract-level semantics. We hypothesize that the latter are less consistently represented in pretraining data, which may explain their lower correctness in Section 4.3.

Figure 5: Overview of `KernelBenchX` benchmark structure.

### A.2 Call Accuracy

A task is counted as passing the call stage only if the generated prediction is non-empty, exports a valid kernel entry according to the benchmark’s AST-based kernel-entry check, and executes successfully under the call harness. Quantization-specific checks are described in Section 3.2.2.

### A.3 Execution Accuracy

Execution accuracy compares generated outputs against the benchmark reference implementation under a shared random seed. Both sides must expose a test_results object, and comparison is recursive. The comparison checks shape and dtype where required by the task.

### A.4 Performance Metrics and Aggregation

Per-task speedup is the ratio of total reference runtime to total generated kernel runtime across all benchmarked inputs for a given task. Two aggregate speedup notions are available: a global ratio of total times, and an arithmetic mean of per-task speedups. These quantities are not interchangeable and may diverge substantially under outliers. The paper primarily reports the latter.

## B Detailed Results

### B.1 Evaluation Details

**Implementation criteria.** We review the source code of every candidate that passes the automated tests. Under the strict criterion, Triton must perform all required tensor computations, including reductions over partial results. Host-side allocation, layout changes, copies, launch orchestration and fixed-count scalar postprocessing are allowed. The hybrid criterion also permits partial delegation to PyTorch, provided that Triton contributes numerically to the output on the evaluated workload. Neither criterion changes the Call outcome. Out of 819 automated passes, we filter out seven: five GEAK fractional pooling kernels that bypass Triton entirely, and two GEAK `exp_sqrt` kernels that give inconsistent results across repeated runs. This leaves 812 hybrid passes, 685 of which also meet the strict criterion. We apply these same rules across all GEAK rounds.

**Performance measurements.** We only report speedups when we have complete timing measurements on matched inputs and the same GPU model. Among the 685 strict passes, 655 have complete timings. The 30 missing timings result from timeouts (15), tensor-size limits (5), input dimension mismatches (5), and incompatible branch types (5).

## B.2 Full Category-Level Results

Tables 3, 4, and 5 report per-category strict acceptance, Call success, and hybrid acceptance rates across all five methods. For each method, the denominator is five times the number of tasks in the category.

Table 3: Strict acceptance rates (%) over all task–GPU pairs in each category. AT, KA and DS denote AutoTriton, KernelAgent and DeepSeek-Coder.

| Category       | Tasks | AT   | GEAK | KA   | Claude | DS  |
| -------------- | ----- | ---- | ---- | ---- | ------ | --- |
| Activation     | 10    | 60.0 | 60.0 | 70.0 | 40.0   | 0.0 |
| Convolution    | 2     | 50.0 | 0.0  | 50.0 | 0.0    | 0.0 |
| Fusion         | 60    | 0.0  | 11.7 | 3.3  | 6.7    | 0.0 |
| Index          | 6     | 0.0  | 16.7 | 16.7 | 16.7   | 0.0 |
| LinearAlgebra  | 17    | 0.0  | 0.0  | 0.0  | 0.0    | 0.0 |
| Loss           | 6     | 0.0  | 0.0  | 26.7 | 0.0    | 0.0 |
| Math           | 36    | 47.2 | 38.9 | 50.0 | 50.0   | 0.0 |
| MatrixMultiply | 10    | 0.0  | 64.0 | 30.0 | 20.0   | 0.0 |
| Normalization  | 5     | 0.0  | 20.0 | 20.0 | 0.0    | 0.0 |
| Optimizer      | 5     | 20.0 | 80.0 | 0.0  | 60.0   | 0.0 |
| Pooling        | 2     | 0.0  | 0.0  | 0.0  | 50.0   | 0.0 |
| Quantization   | 6     | 0.0  | 0.0  | 0.0  | 0.0    | 0.0 |
| Random         | 2     | 50.0 | 50.0 | 50.0 | 0.0    | 0.0 |
| Reduce         | 6     | 0.0  | 0.0  | 16.7 | 16.7   | 0.0 |
| SpatialOps     | 3     | 0.0  | 0.0  | 0.0  | 0.0    | 0.0 |

## B.3 Static Structure Proxies

To probe whether the correctness boundary is reducible to code complexity, we computed task-level static structure proxies and their Pearson correlations with pooled correctness failure. Results are shown in Table 6.

All proxies correlate only modestly with correctness failure, and are more predictive of compile failure than semantic failure. This confirms that the benchmark’s correctness boundary is structural but not reducible to superficial measures of reference-code complexity.

Table 4: Call success rates (%) over all task–GPU pairs in each category. AT, KA and DS denote AutoTriton, KernelAgent and DeepSeek-Coder.

| Category       | Tasks | AT    | GEAK | KA    | Claude | DS  |
| -------------- | ----- | ----- | ---- | ----- | ------ | --- |
| Activation     | 10    | 80.0  | 60.0 | 90.0  | 50.0   | 0.0 |
| Convolution    | 2     | 50.0  | 0.0  | 100.0 | 0.0    | 0.0 |
| Fusion         | 60    | 28.3  | 55.0 | 36.7  | 30.0   | 0.0 |
| Index          | 6     | 33.3  | 50.0 | 66.7  | 66.7   | 0.0 |
| LinearAlgebra  | 17    | 5.9   | 23.5 | 23.5  | 23.5   | 0.0 |
| Loss           | 6     | 13.3  | 66.7 | 100.0 | 83.3   | 0.0 |
| Math           | 36    | 58.3  | 61.1 | 94.4  | 61.1   | 0.0 |
| MatrixMultiply | 10    | 26.0  | 90.0 | 80.0  | 30.0   | 0.0 |
| Normalization  | 5     | 72.0  | 20.0 | 80.0  | 20.0   | 0.0 |
| Optimizer      | 5     | 20.0  | 80.0 | 20.0  | 60.0   | 0.0 |
| Pooling        | 2     | 100.0 | 50.0 | 50.0  | 50.0   | 0.0 |
| Quantization   | 6     | 0.0   | 33.3 | 66.7  | 16.7   | 0.0 |
| Random         | 2     | 50.0  | 50.0 | 100.0 | 50.0   | 0.0 |
| Reduce         | 6     | 0.0   | 33.3 | 100.0 | 33.3   | 0.0 |
| SpatialOps     | 3     | 0.0   | 66.7 | 33.3  | 0.0    | 0.0 |

Table 5: Hybrid acceptance rates (%) over all task–GPU pairs in each category. AT, KA and DS denote AutoTriton, KernelAgent and DeepSeek-Coder.

| Category       | Tasks | AT   | GEAK | KA   | Claude | DS  |
| -------------- | ----- | ---- | ---- | ---- | ------ | --- |
| Activation     | 10    | 60.0 | 60.0 | 70.0 | 40.0   | 0.0 |
| Convolution    | 2     | 50.0 | 0.0  | 50.0 | 0.0    | 0.0 |
| Fusion         | 60    | 10.0 | 18.3 | 3.3  | 10.0   | 0.0 |
| Index          | 6     | 0.0  | 16.7 | 16.7 | 16.7   | 0.0 |
| LinearAlgebra  | 17    | 0.0  | 17.6 | 0.0  | 0.0    | 0.0 |
| Loss           | 6     | 0.0  | 36.7 | 26.7 | 83.3   | 0.0 |
| Math           | 36    | 47.2 | 38.9 | 50.0 | 50.0   | 0.0 |
| MatrixMultiply | 10    | 12.0 | 84.0 | 30.0 | 20.0   | 0.0 |
| Normalization  | 5     | 0.0  | 20.0 | 20.0 | 0.0    | 0.0 |
| Optimizer      | 5     | 20.0 | 80.0 | 0.0  | 60.0   | 0.0 |
| Pooling        | 2     | 0.0  | 0.0  | 0.0  | 50.0   | 0.0 |
| Quantization   | 6     | 0.0  | 0.0  | 0.0  | 0.0    | 0.0 |
| Random         | 2     | 50.0 | 50.0 | 50.0 | 0.0    | 0.0 |
| Reduce         | 6     | 0.0  | 0.0  | 16.7 | 16.7   | 0.0 |
| SpatialOps     | 3     | 0.0  | 0.0  | 0.0  | 0.0    | 0.0 |

Table 6: Static structure proxies versus pooled strict failure rates.

| Metric                        | Pearson r |
| ----------------------------- | --------- |
| Cyclomatic complexity (max)   | 0.1745    |
| Logical span proxy            | 0.2117    |
| Intermediate assignment count | 0.2783    |
| Fusion torch-call count       | 0.2280    |

### B.4 Sensitivity Analysis

**Category and method comparisons.** We hold out all observations of one task at a time. Each method–task pair contributes an acceptance fraction _y_ over five GPUs. We predict _y_ using the remaining pairs in the same category or from the same method. For _n_ such pairs with acceptance fractions summing to _k_, the smoothed prediction is _p_ = (_k_ + 0.5)/(_n_ + 1). We average the log loss _−y_ log _p_ − (1 − _y_) log(1 − _p_) over all held-out pairs.

Table 7 shows that category-based prediction yields lower log loss under strict evaluation in all three settings. Under hybrid evaluation, the gap is small with all five methods and reverses when each GPU observation is counted separately.

Table 7: Mean log loss in nats (lower is better). The last row omits DeepSeek-Coder.

| Setting                        | Strict Category | Strict Method | Hybrid Category | Hybrid Method |
| ------------------------------ | --------------- | ------------- | --------------- | ------------- |
| Method–task pair               | 0.3628          | 0.3970        | 0.4319          | 0.4338        |
| Individual GPU observations    | 0.3743          | 0.3966        | 0.4438          | 0.4333        |
| GPU observations, four methods | 0.4171          | 0.4956        | 0.4948          | 0.5415        |

**Hybrid evaluation.** Allowing partial delegation increases the number of complete timings from 655 to 777 (Table 8). Of these, 301 are slower than eager PyTorch and 215 exceed 1.1× speedup. Among previously accepted GEAK candidates with revised source, the median speedup ratios for rounds 0 → 1 and 1 → 2 remain close to unity (1.0016× and 0.9997×).

Table 8: Hybrid results over 880 task–GPU pairs per row. Timed counts accepted pairs with complete measurements. Mean and median speedups use these pairs, and Wins counts speedups above 1.1×. The main GEAK row reports round 2.

| Method         | Accepted | Timed | Mean (×) | Median (×) | Wins |
| -------------- | -------- | ----- | -------- | ---------- | ---- |
| AutoTriton     | 166      | 161   | 1.454    | 1.0015     | 44   |
| GEAK           | 258      | 258   | 1.097    | 0.9997     | 58   |
| KernelAgent    | 183      | 163   | 1.256    | 1.0094     | 50   |
| Claude         | 205      | 195   | 1.415    | 1.0022     | 63   |
| DeepSeek-Coder | 0        | 0     | –        | –          | 0    |
| GEAK round 0   | 153      | 153   | 1.186    | 1.0017     | 38   |
| GEAK round 1   | 218      | 218   | 1.099    | 1.0018     | 49   |

**Boundary cases.** GEAK’s `matmul` delegates a reduction in a required vector case. Restricting strict review to measured shapes would increase strict passes from 685 to 690. GEAK’s low-rank SVD uses Triton only on larger inputs. Requiring a Triton contribution on every evaluated input would reduce hybrid passes from 812 to 807.

**Changes in task specifications.** As a sensitivity check, we exclude four tasks with potential discrepancies between historical prompts and revised specifications: `SGD`, `bitwise_and_binomial`, `matrix_vector_dot` and `fused_fractional_max_pool2d_with_relu`. Strict acceptance changes from 685/4,400 (15.57%) to 675/4,300 (15.70%), while median speedup remains 1.0036×.

## C Quantization Details

`KernelBenchX` contains six quantization tasks: matmul_w8a8, bmm_w8a8, conv2d_w8a8, layernorm_w8a8, attention_w8a8, and linear_w4a16. Generated code is rejected if it relies on forbidden high-level quantization APIs; instead, kernels must implement explicit quantization logic such as scale computation and discretization. Unlike standard benchmark tasks, all six quantization tasks use custom execution-stage precision thresholds (Table 9).

Table 9: Custom <u>precision</u> thresholds for the six active <u>quantization</u> tasks.

| Task           | Scheme | Cosine ≥ | L1 Relative ≤ | RMSE ≤ |
| -------------- | ------ | -------- | ------------- | ------ |
| matmul_w8a8    | W8A8   | 0.95     | 0.05          | 0.10   |
| bmm_w8a8       | W8A8   | 0.95     | 0.05          | 0.10   |
| conv2d_w8a8    | W8A8   | 0.95     | 0.05          | 0.10   |
| layernorm_w8a8 | W8A8   | 0.95     | 0.05          | 0.10   |
| attention_w8a8 | W8A8   | 0.90     | 0.10          | 0.15   |
| linear_w4a16   | W4A16  | 0.90     | 0.10          | 0.15   |

Quantization should not be interpreted as merely another difficult category. Its 0% correctness despite non-trivial compilation reveals a distinct semantic boundary: models do not reliably treat the numerical contract itself as part of the computation to be preserved.

## D Analysis: Why LLMs Cannot Reliably Generate High-Performance Kernels

This appendix analyzes the systemic reasons why current LLM-based methods fail to produce hardware-efficient Triton kernels. We organize the analysis around three structural factors: training data, prompt construction and iterative feedback.

### D.1 Training Data Lacks Performance Grounding

Base LLMs are trained on code corpora in which performance is not annotated—source code is treated as semantic text, not as a description of hardware behavior. A model trained in this way can learn to produce code that _looks like_ an efficient kernel without acquiring any representation of why it is fast or slow, or under what hardware conditions that changes. This is consistent with findings that LLMs trained on code develop strong syntactic priors but weak hardware-behavioral representations Chen et al. (2021).

Methods such as AutoTriton try to address this limitation by introducing execution-based supervision during training. However, this supervision remains correctness-oriented rather than performance-oriented: generated kernels are rewarded for satisfying execution and test constraints, not for achieving robust efficiency across hardware platforms. As a result, models can learn to imitate efficient-looking implementations without acquiring a transferable understanding of hardware-dependent performance behavior. This limitation is directly reflected in our results. Among semantically correct kernels, cross-hardware speedup ratio reaches 9.75× in the worst case, while the fraction of correct kernels that are slower than PyTorch ranges from 29.0% on RTX 5090 to 45.0% on H20 (Section 4.5). AutoTriton itself achieves a mean speedup of only 1.60× and exhibits cross-platform variance comparable to methods without execution-based supervision, suggesting that correctness-oriented training signals do not translate into robust hardware-aware optimization on unseen platforms.

### D.2 Prompt Construction Omits Hardware Context

None of the evaluated methods are designed to take hardware information as an explicit input. This is a structural limitation rather than an implementation oversight. Without hardware context, a model cannot reason about whether a given tiling strategy will fit in shared memory, whether a particular num_warps setting will cause register spilling, or whether a memory access pattern will achieve coalescing on the target device. Generated kernels therefore implicitly target average or prototypical hardware, and their performance degrades unpredictably across platforms.

### D.3 Iterative Feedback Cannot Drive Performance Optimization

Current iterative pipelines provide two kinds of feedback: compilation errors and correctness failures. Both are explicit and local, which is why iterative refinement reliably expands compilability and correctness. But performance optimization requires knowing whether the kernel is memory-bound or compute-bound and how the hardware scheduler is allocating execution resources Williams et al. (2009)—none of which is recoverable from a correctness failure or compiler error.

Our analysis of adjacent GEAK iterations confirms this asymmetry directly (Section 4.4): as refinement rescues additional correct kernels, average speedup falls, while previously correct kernels exhibit little median performance improvement despite source code changes. Case 3 is one such example. Substantive performance gains require non-local structural changes—retiling, restructuring reductions, reconsidering kernel boundaries—that are unreachable by local neighborhood search from a correct but inefficient starting point. LLM-based refinement, operating over token-level patterns without access to hardware-level cost signals, cannot drive this kind of search.

### D.4 Potential Improvement Directions

Two directions may help address these limitations. First, profile-guided hyperparameter search can tune hardware-sensitive parameters—block size, warp count, pipeline stages—on top of an already correct kernel, finding a strong configuration without exhaustive search. Second, hardware-aware training could expose models to hardware specifications together with cross-platform performance outcomes, teaching them how implementation choices interact with different processors. Such a model could then interpret and act on profiling signals—roofline analysis, bandwidth utilization, compute utilization—during iterative refinement. A model without this training cannot meaningfully use such signals even when they are provided.

## E Artifacts: Transition Pairs for Repair and Optimization Analysis

Beyond aggregate results, we collect an iteration-level artifact set centered on _transition events_ between adjacent GEAK rounds.

**Correctness transitions.** We identify cases where results change from incorrect to correct across successive rounds. The released corpus contains 352 adjacent-round pairs and 1,760 device-level records. We apply the source review described in Section B separately to the archived results. Released outcome labels may therefore differ from strict acceptance.

**Performance events** record rounds with execution time improvement over the previous round. **Regression events** record rounds where a previously passing metric fails.
