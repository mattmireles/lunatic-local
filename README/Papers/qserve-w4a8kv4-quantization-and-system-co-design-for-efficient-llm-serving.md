# QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving

> **Paper metadata**
>
> - **Authors:** Yujun Lin, Haotian Tang, Shang Yang, Zhekai Zhang, Guangxuan Xiao, Chuang Gan, Song Han
> - **Venue/status:** MLSys 2025
> - **Published:** arXiv 2024-05-07; revision 2025-05-01
> - **Identifier:** arXiv:2405.04532v3
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2405.04532v3)
> - **Ingest source:** `README/Papers/pdfs/qserve-w4a8kv4-quantization-and-system-co-design-for-efficient-llm-serving.pdf` ([PDF](https://arxiv.org/pdf/2405.04532))
> - **Source SHA-256:** `2e8ff61b02bd6a0f0a4a55f94b1c77095905bfb53b77d3a324df43d789a7286d`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — E · Which operations keep useful traffic below the streaming rate?
- [LiquidGEMM: Hardware-Efficient W4A8 GEMM Kernel for High-Performance LLM Serving](./liquidgemm-hardware-efficient-w4a8-gemm-kernel-for-high-performance-llm-serving.md) — Compare load costs with unpack, scale and occupancy limits.
- [APEX4: Efficient Pure W4A4 LLM Inference via Intra-SM Compute Rebalancing](./apex4-efficient-pure-w4a4-llm-inference-via-intra-sm-compute-rebalancing.md) — Compare load costs with unpack, scale and occupancy limits.
- **Papers:** [Runtime-Certified Bounded-Error Quantized Attention](./2026-calver-runtime-certified-bounded-error-quantized-attention.md) — cites this paper (arXiv:2405.04532)
- **Papers:** [EVA: Accelerating LLM Decoding via an Efficient Vector Quantization Architecture](./eva-accelerating-llm-decoding-via-an-efficient-vector-quantization-architecture.md) — cites this paper (arXiv:2405.04532)
- **Papers:** [Extracting a Bit More from Microscaling Formats](./extracting-a-bit-more-from-microscaling-formats.md) — cites this paper (arXiv:2405.04532)
- **Papers:** [Fast Matrix Multiplications for Lookup Table-Quantized LLMs](./fast-matrix-multiplications-for-lookup-table-quantized-llms.md) — cites this paper (arXiv:2405.04532)
- **Papers:** [Faster than FP8 Without FP4 Hardware: 4-bit KV-Cache Decoding on Hopper GPUs](./faster-than-fp8-without-fp4-hardware-4-bit-kv-cache-decoding-on-hopper-gpus.md) — cites this paper (arXiv:2405.04532)
- **Papers:** [MixPE: Quantization and Hardware Co-design for Efficient LLM Inference](./mixpe-quantization-and-hardware-co-design-for-efficient-llm-inference.md) — cites this paper (arXiv:2405.04532)
- **Papers:** [Speculative Decoding Meets Quantization: Compatibility Evaluation and Hierarchical Framework Design](./speculative-decoding-meets-quantization-compatibility-evaluation-and-hierarchical.md) — cites this paper (arXiv:2405.04532)
- **Papers:** [VQ-LLM: High-performance Code Generation for Vector Quantization Augmented LLM Inference](./vq-llm-high-performance-code-generation-for-vector-quantization-augmented-llm.md) — cites this paper (arXiv:2405.04532)

---

# QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving

**Yujun Lin**<sup>* 1</sup> **Haotian Tang**<sup>* 1</sup> **Shang Yang**<sup>* 1</sup> **Zhekai Zhang**<sup>1</sup> **Guangxuan Xiao**<sup>1</sup> **Chuang Gan**<sup>2 3</sup> **Song Han**<sup>1 4</sup>

https://hanlab.mit.edu/projects/qserve

\* The first three authors contribute equally to this project and are listed in the alphabetical order. Yujun Lin leads the quantization algorithm, Haotian Tang and Shang Yang lead the GPU kernels and the serving system. <sup>1</sup>MIT <sup>2</sup>UMass Amherst <sup>3</sup>MIT-IBM Watson AI Lab <sup>4</sup>NVIDIA. Correspondence to: Yujun Lin <yujunlin@mit.edu>, Haotian Tang <kentang@mit.edu>, Shang Yang <shangy@mit.edu>, Song Han <songhan@mit.edu>.

## ABSTRACT

Quantization can accelerate large language model (LLM) inference. Going beyond INT8 quantization, the research community is actively exploring even lower precision, such as INT4. Nonetheless, state-of-the-art INT4 quantization techniques only accelerate low-batch, edge LLM inference, failing to deliver performance gains in large-batch, cloud-based LLM serving. We uncover a critical issue: existing INT4 quantization methods suffer from significant runtime overhead (20-90%) when dequantizing either weights or partial sums on GPUs. To address this challenge, we introduce QoQ, a W4A8KV4 quantization algorithm with 4-bit weight, 8-bit activation, and 4-bit KV cache. QoQ stands for _quattuor-octo-quattuor_, which represents 4-8-4 in Latin. QoQ is implemented by the QServe inference library that achieves measured speedup. The key insight driving QServe is that the efficiency of LLM serving on GPUs is critically influenced by operations on low-throughput CUDA cores. Building upon this insight, in QoQ algorithm, we introduce progressive quantization that can allow low dequantization overhead in W4A8 GEMM. Additionally, we develop SmoothAttention to effectively mitigate the accuracy degradation incurred by 4-bit KV quantization. In the QServe system, we perform compute-aware weight reordering and take advantage of register-level parallelism to reduce dequantization latency. We also transfer theoretical memory saving brought by KV4 attention into measured speedup using QServe. As a result, QServe improves the maximum achievable serving throughput of Llama-3-8B by 1.2× on A100, 1.4× on L40S; and Qwen1.5-72B by 2.4× on A100, 3.5× on L40S, compared to TensorRT-LLM. Remarkably, QServe on L40S GPU can achieve even higher throughput than TensorRT-LLM on A100. Code is released at https://github.com/mit-han-lab/omniserve.

## 1 INTRODUCTION

Large language models (LLMs) have demonstrated remarkable capability across a broad spectrum of tasks, exerting a profound influence on our daily lives. However, the colossal size of LLMs makes their deployment extremely challenging, necessitating the adoption of quantization techniques for efficient inference. State-of-the-art integer quantization algorithms can be divided into three categories: 8-bit weight and 8-bit activation (**W8A8**), 4-bit weight and 16-bit activation (**W4A16**), 4-bit weight 4-bit activation (**W4A4**) quantization. The former two methods are considered nearly lossless in terms of accuracy. In contrast, **W4A4** quantization introduces a notable accuracy degradation, although it is anticipated to offer superior throughput in return by mapping its computations onto high-throughput 4-bit tensor cores. Unfortunately, this anticipated performance boost has not been consistently observed across current GPU platforms. For instance, the state-of-the-art **W4A4** serving system, Atom (Zhao et al., 2023), exhibits 20-25% lower performance than its **W4A16** and **W8A8** counterpart in TensorRT-LLM when running the Llama-2-7B (Touvron et al., 2023b) model on A100 GPUs. That said, the research community has yet to find a precision combination superior to **W4A16** and **W8A8** for efficient cloud LLM serving.

_Figure 1._ QServe achieves higher throughput when running Llama models on L40S compared with TensorRT-LLM on A100, effectively saves the dollar cost for LLM serving by **3** _×_ through system-algorithm codesign. See Table 4 for absolute throughput numbers and precision choices in TensorRT-LLM.

In this paper, we reveal a critical observation: current 4-bit integer quantization methods experience significant overhead, ranging from 20% to 90%, during the dequantization of weights or partial sums on current-generation GPUs. For example, **W4A16** quantization performs computation on FP16 tensor cores while the weights are in INT4, so weight dequantization is required in the GEMM kernel. On the other hand, for **W4A4** quantization, to achieve reasonable accuracy, **W4A4** methods must apply **per-group** quantization to both weights and activation, sharing FP16 scaling factors on a sub-channel basis. For example, the state-of-the-art **W4A4** quantization method, QuaRot (Ashkboos et al., 2024), reports a significant 0.2 perplexity degradation after switching from per-group quantization to per-channel quantization. This per-group quantization design requires an integer to floating-point dequantization for partial sums (since INT4 tensor cores produce INT32 partial sums), which operates on the slower CUDA cores within the sequential main loop of **W4A4** GEMM. On data center GPUs like A100, a CUDA core operation is as expensive as 50 INT4 tensor core operations. Therefore, reducing bit precision not necessarily speeds up LLM inference.

To achieve optimal LLM serving throughput, We introduce QoQ (Quattuor-Octo-Quattuor, or 4-8-4 in Latin) algorithm which quantizes LLMs to **W4A8KV4** precision: 4-bit weights, 8-bit activations and 4-bit KV caches. Additionally, we present QServe, which provides efficient system support for **W4A8KV4** quantization.

In the QoQ algorithm, we introduce _progressive group quantization_. This method first quantizes weights to 8 bits using per-channel FP16 scales with a _protective range_ of [ _−_ 119 _,_ 119], then quantizes these 8-bit intermediates to 4 bits. This approach ensures that all GEMMs are performed on INT8 tensor cores. Additionally, we mitigate accuracy loss from KV4 quantization through _SmoothAttention_, which shifts the challenge of activation quantization from keys to queries, the latter of which are not quantized.

In the QServe system, the _protective range_ in progressive group quantization enables full _register-level parallelism_ during INT4 to INT8 dequantization, using a _subtraction after multiplication_ computation order. Furthermore, we propose _compute-aware weight reordering_ to minimize pointer arithmetic overhead on CUDA cores during W4A8 GEMM operations. Additionally, we delay the turning point of the CUDA core roofline and decrease the computational intensity of KV4 attention at the same time. This ensures that the attention operator remains within the memory-bound region, where low-bit quantization can effectively enhance throughput.

We evaluate seven widely-used LLMs using QServe on A100 and L40S GPUs, and compare their maximum achievable throughput against state-of-the-art systems, including TensorRT-LLM (in FP16, **W8A8** , and **W4A16** configurations), Atom (Zhao et al., 2023) (in **W4A4** ), and QuaRot (Ashkboos et al., 2024) (in **W4A4** ). On A100 GPUs, QServe achieves **1.2-2.4** _×_ higher throughput over the best-performing configuration of TensorRT-LLM, and **2.5-2.9** _×_ higher throughput compared to Atom and QuaRot. On L40S GPUs, QServe records an even more significant **1.5-3.5** _×_ throughput improvement over TensorRT-LLM. Notably, we manage to accommodate the same batch size on the L40S while consistently achieving higher serving throughput than TensorRT-LLM on A100 which is 3 _×_ more expensive for six of the eight models tested.

## 2 BACKGROUND

### 2.1 Large Language Models

Large Language Models (LLMs) are a family of causal transformer models with multiple identically-structured layers. Each layer combines an attention block, a feed-forward network (FFN) and normalization layers. The input of each layer, **x** , is an _N × HD_ tensor, where _N_ is the number of input tokens, _H_ represents the number of attention heads, and _D_ is the hidden dimension for each head. Serving LLMs involves two stages: the prefilling stage, where all prompt tokens are presented simultaneously ( _N >_ 1 for each request), and the decoding stage, where the model only processes one token at a time for each prompt ( _N_ = 1 for each request).

In attention blocks, **x** first undergoes linear projection to obtain **q** _∈_ R<sup>_N×HD_</sup> _,_ **k** _,_ **v** _∈_ R<sup>_N×HKV D_</sup> , where _HKV_ is the number of key/value heads. We have _H_ = _HKV_ in the standard multi-head attention (MHA), while recent methods (Jiang et al., 2023; 2024; Touvron et al., 2023b) also employ grouped-query attention (GQA) (Ainslie et al., 2023) with _H_ = _rHKV_ ( _r ∈_ Z). We concatenate **k** _,_ **v** with precomputed _KV cache_ features of _S_ previous tokens to obtain **K** _,_ **V** _∈_ R<sup>(</sup><sup>_S_+</sup><sup>_N_)</sup><sup>_×HKV D_</sup> and compute attention using:

$$ \mathbf{o}_h = \mathrm{softmax}\left(\frac{\mathbf{q}_h \mathbf{K}_{h_{KV}}^T}{\sqrt{D}}\right)\mathbf{V}_{h_{KV}}, \quad h_{KV} = \frac{h}{r} \tag{1} $$

The result **o** is multiplied with an output projection matrix **W** _O ∈_ R<sup>_HD×HD_</sup> , and the product is added to **x** as the input of FFN. The FFN is composed of linear projection and activation layers and it does not mix features between tokens.

### 2.2 Integer Quantization

Integer quantization maps high-precision numbers to discrete levels. The process can be formulated as:

$$ Q_X = \left\lfloor \frac{X}{s} + z \right\rceil, \quad s = \frac{X_{\max} - X_{\min}}{q_{\max} - q_{\min}}, \quad z = \left\lfloor q_{\min} - \frac{X_{\min}}{s} \right\rceil \tag{2} $$

where **X** is the floating point tensor, **QX** is its _n_ -bit quantized counterpart, _s_ is the scaling factor and _z_ is the zero point. Thus, the dequantized tensor can be represented as,

$$ \hat{X} = Q(X) = (Q_X - z) \cdot s \tag{3} $$

This is known as _asymmetric_ quantization, where **X** max = max ( **X** ) _,_ **X** min = min ( **X** ), and _q_ max _− q_ min = 2<sup>_n_</sup> _−_ 1 for integer quantization. Equation 2 can be further simplied to _symmetric_ quantization, where _z_ = **0** , **X** max = _−_ **X** min = max _|_ **X** _|_ , and _q_ max _− q_ min = 2<sup>_n_</sup> _−_ 2 .

In this paper, we denote _x_ -bit weight, _y_ -bit activation and _z_ -bit KV cache quantization in LLMs as **WxAyKVz** , and use the abbreviated notation **WxAy** if y=z. Apart from bit precision, quantization can also be applied at various granularities. _Per-tensor_ quantization shares _s_ and _z_ across the entire tensor. _Per-channel_ quantization for weights or _per-token_ quantization for activations means that _s_ and _z_ are shared within each _row_ of tensor. _Per-group_ quantization further reduces the degree of parameter sharing by using different _s_ and _z_ for every _g_ columns within each row, where _g_ is the group size.

## 3 MOTIVATION

In this paper, we denote _x_ -bit weight, _y_ -bit activation and _z_ -bit KV cache quantization in LLMs as **WxAyKVz** , and use the abbreviated notation **WxAy** if y=z. Apart from bit precision, quantization can also be applied at various granularities. _Per-tensor_ quantization shares _s_ and _z_ across the entire tensor. _Per-channel_ quantization for weights or _per-token_ quantization for activations means that _s_ and _z_ are shared within each _row_ of tensor. _Per-group_ quantization further reduces the degree of parameter sharing by using different _s_ and _z_ for every _g_ columns within each row, where _g_ is the group size.

Weight and KV cache quantization ( _e.g._ **W4** , **KV4** ) can reduce the memory footprint in LLM serving. Quantizing both weight and activation ( _e.g._ **W8A8** ) can also improve the peak computation throughput. Choosing the right precision for LLM deployment is a difficult task. Existing solutions can be divided into three categories: **W4A16** (per-group), **W8A8** (per-channel weight + per-token activation), **W4A4** (per-group). We will demonstrate in this section why **W4A8KV4** is a superior choice.

### 3.1 W4A8KV4 Has Superior Roofline Over W8A8, W4A16

We begin our exploration through roofline analysis. As in Figure 2a, when considering real-world conversations with 1024 input tokens and 512 output tokens, attention and GEMM account for most of the runtime when deploying LLMs. Furthermore, the runtime of the decoding stage is approximately 6 _×_ that of the prefilling stage. Therefore, we focus our analysis on the attention and GEMM within the decoding stage.

_Figure 2._ **Left** : Both attention and GEMM are crucial for end-to-end LLM latency. **Right** : Despite 2 _×_ higher theoretical peak performance, **W4A4** systems significantly lag behind TRT-LLM- **W8A8** in efficiency.

For an _m×n×k_ GEMM problem, the computation intensity (defined as MACs/element) is approximately _m_ when _n, k_ are much larger than _m_ . This situation applies to LLM decoding stage, since _m_ is number of sequences and _n, k_ are channel sizes. According to the A100 roofline<sup>1</sup> in Figure 3, **W4A16** has a higher theoretical throughput when _m <_ 78, while **W8A8** performs better when _m >_ 78. When the input batch size is small, GEMMs in LLMs are memory bound, and the memory bandwidth is dominated by weight traffic. Therefore, the smaller memory footprint of **W4A16** leads to better performance. However, when _m_ is large, the problem is compute bound. Thus, **W8A8** has faster speed thanks to the higher throughput from INT8 tensor cores. Intuitively, one can expect **W4A8** to combine the best of both worlds across all batch sizes. This is clearly demonstrated in Figure 3, as long as we can perform all computation on INT8 tensor cores.

_Figure 3._ **A100 roofline for LLM serving** : for GEMM layers, the **W4A8** roofline dominates both **W4A16** and **W8A8** across different batch sizes; for attention layers, 4-bit quantization improves theoretical peak performance.

<sup>1</sup>A100 has a peak FP16/INT8/INT4 tensor core performance of 312/624/1248 TOPS and a DRAM bandwidth of 2 TB/s.

Why **KV4** : attention workloads in LLM decoding can be formulated as a sequence of batched GEMV operations, with a computation intensity of 1 MAC / element regardless of input batch sizes. As in Equation 1, the memory traffic is dominated by KV cache access, since _S ≫ N_ = 1 for each sequence. Quantizing the KV cache can be viewed as effectively increasing the memory bandwidth. Therefore, **KV4** offers 2 _×_ peak performance for attention over **KV8** . This improvement offers decent end-to-end speedup opportunities, since attention accounts for more than 50% of total runtime at batch=64 in Figure 2a.

### 3.2 Why Not W4A4KV4: Main Loop Overhead in GEMM

A natural follow-up question would be: “Why do we not choose the even more aggressive **W4A4** ?” **W4A4** starts to achieve better theoretical GEMM performance when _m_ , the number of input sequences, exceeds 78, as 4-bit tensor cores are twice as performant compared to their 8-bit counterparts. However, apart from the significant accuracy degradation, which will be discussed in Section 6, we demonstrate that such theoretical performance gains cannot be realized on existing GPU architectures (Ampere and Hopper). As in Figure 2b, existing **W4A4** serving systems Atom (Zhao et al., 2023) and QuaRot (Ashkboos et al., 2024) are even significantly slower than the **W16A16** solution from TensorRT-LLM.

_Figure 4._ **Illustration of** _m × n × k_ **GPU GEMM** : _m, n_ are parallel dimensions and the reduction dimension _k_ has a sequential main loop. In LLM serving, _m_ is small and _n, k_ are large. Thus, the main loop is long.

While this performance gap can be partially explained by the inefficient runtime in these two systems, the inherent difficulty in mapping _per-group quantized_ **_W4A4_** _GEMM_ on GPUs has been overlooked in previous literature. State-of-the-art systems implement tensor core GEMM with an output stationary dataflow shown in Figure 4. For an _m × n × k_ problem, each thread block computes a _tm × tn_ output tile by iterating sequentially through the reduction dimension _k_ . This sequential loop is referred to as the main loop. The main loop comprises more than 100 iterations and dominates the runtime of the GEMM kernel. In both **FP16** and **W8A8** GEMM (Figure 5a), the main loop is executed entirely on tensor cores. TensorRT-LLM- **W4A16** (Figure 5b) and Atom- **W4A4** (Figure 5c) both require dequantization operations in the main loop, which is running on the CUDA cores. **W4A16** requires INT4 to FP16 weight conversion, while Atom- **W4A4** requires INT32 to FP32 partial sum conversion and accumulation.

The dequantization process in Atom’s main loop leads to two substantial efficiency bottlenecks. Firstly, on modern data center GPUs like the A100 and H100, the peak performance of FP32 CUDA cores is merely **2%** of their INT4 tensor core counterparts. That said, de-quantizing one single partial sum in Atom is equivalent to **50** tensor core MACs. Therefore, the main loop is dominated by slow CUDA core operations rather than fast tensor core operations. Secondly, Atom creates two sets of registers (one for FP32 and one for INT32) to hold partial sums. Larger GEMM problems (e.g., prefilling stage) are typically register-bound on GPUs due to the nature of the output stationary dataflow, which results in high register consumption for storing _partial sums_ . Consuming a large number of registers within each warp limits the number of warps that can be executed simultaneously on the streaming multiprocessor. It is important to note that GPUs rely on low-cost context switching between a large number of in-flight warps to hide latency. Consequently, a smaller number of concurrently executed warps limits the opportunity for latency hiding, further exacerbating the main loop overhead.

We preview our QServe’s **W4A8** per-group quantized GEMM kernel design in Figure 5d. We employ a two-level _progressive group quantization_ approach to ensure that all computations are performed on INT8 tensor cores. We opt for weight dequantization over partial sum dequantization due to its lower register pressure. Furthermore, we apply 4-way _register-level parallelism_ to decode four INT4 weights simultaneously, further reducing the main loop overhead.

_Figure 5._ **Quantized GEMM on GPUs: W8A8** is fast because its main loop only contains _tensor core_ operations and all dequantization operations are present in the epilogue. Atom- **W4A4** and TensorRT-LLM- **W4A16** suffer from significant partial sum or weight dequantization overhead in the main loop. Thanks to the two-level progressive quantiation algorithm, QServe- **W4A8** reduces main loop dequantization overhead by introducing register-level parallelism.

## 4 QOQ QUANTIZATION

To this end, we have discussed why W4A8KV4 is a superior quantization precision choice. Yet, preserving model accuracy with such low-bit quantization remains a significant challenge. To unleash the full potential of W4A8KV4 without compromising the efficacy of large language models, we propose QoQ algorithm featuring _progressive group quantization_ , _SmoothAttention_ , and various general quantization optimizations.

### 4.1 Progressive Group Quantization

To enhance the accuracy of low-bit quantization, _group quantization_ is commonly utilized (Frantar et al., 2022; Lin et al., 2024; Zhao et al., 2023). However, as outlined in Section 3.2, the dequantization overhead in the system implementation can negate these accuracy improvements. To tackle this issue, we introduce progressive group quantization, as depicted in Figure 6.

_Figure 6._ **Progressive Group Quantization** first employs per-channel INT8 quantization with protective range [-119, 119], followed by per-group INT4 quantization, so that the dequantized intermediate values remain within the INT8 range for computation.

Given the weight tensor **W** _∈_ R<sup>_k×n_</sup> , we first apply _per-channel symmetric_ INT8 quantization:

$$ \hat{\mathbf{W}} = Q_{\mathbf{W}s8}^{(0)} \cdot \mathbf{s}_{\mathrm{fp16}}^{(0)} \tag{4} $$

where **QW** s8<sup>_∈_N</sup><sup>_n×k_</sup> is the intermediate 8-bit quantized weight tensor, and **s**<sup>(0)</sup> fp16<sup>_∈_R</sup><sup>_n×_1</sup> is the channel-wise quantization scales. We then further employ _per-group asymmetric_ INT4 quantization on the intermediate weight tensor:

$$ Q_{\mathbf{W}s8}^{(0)} = (Q_{\mathbf{W}u4} - \mathbf{z}_{u4}) \cdot \mathbf{s}_{u8}^{(1)} \tag{5} $$

where **QW** u4 _∈_ N<sup>_n×k_</sup> is the unsigned 4-bit quantized weight tensor, **z** u4 _∈_ N<sup>_n×k/g_</sup> is the unsigned 4-bit group-wise quantization zero points, and **s**<sup>(1)</sup> u8<sup>_∈_N</sup><sup>_n×k/g_</sup> is the unsigned 8-bit group-wise quantization scales.

For **W4A8** GEMM computation, the 4-bit quantized weight tensor **QW** u4 will be first dequantized into intermediate 8-bit quantized weight tensor **QW** s8<sup>(0)</sup> following Equation 5, and then perform INT8 matrix multiplication as if it was **W8A8** per-channel quantization.

**Protective Quantization Range.** Naively applying Equation 4 and 5 does not guarantee that the intermediate dequantized weights perfectly lie in the 8-bit integer representation range ( _i.e_ ., [ _−_ 128 _,_ 127]). For example, after INT8 quantization, a group of 8-bit weights lie in [ _−_ 113 _,_ 120]. 4-bit asymmetric quantization will yield a scale factor of _⌈_ (120 _− −_ 113) _/_ (15 _−_ 0) _⌋_ = 16 and a zero point of _⌈_ 0 _− −_ 113 _/_ 16 _⌋_ = 7. Thus value 120 is quantized into _⌈_ 120 _/_ 16 + 7 _⌋_ = 15. It will be dequantized into (15 _−_ 7) _∗_ 16 = 128 which is beyond the max 8-bit integer 127. One straightforward solution is to turn on the saturation option in the arithmetic instructions during dequantization. However, simply applying saturation will severely damage the computation throughput, reducing speed by as much as 67%.

We reconsider the dequantization process. Take Equation 2 into Equation 5, we have,

$$ \hat{q}_{s8} = \left\lfloor \frac{q_{s8}}{s_{u8}} \right\rceil \cdot s_{u8} \le q_{s8} + \frac{1}{2}s_{u8} $$

Since $s_{u8} = \frac{q_{s8\max}-q_{s8\min}}{q_{u4\max}-q_{u4\min}} \le \frac{127-(-128)}{15-0} = 17$, we have,

$$ \hat{q}_{s8} \le 127 \rightarrow q_{s8} \le 127 - \frac{1}{2}s_{u8} \rightarrow q_{s8} \le 119.5 $$

Therefore, we shrink the INT8 symmetric quantization range from [-127, 127] to a _protective range_ [-119, 119] in order to avoid the dequantization overflow, as shown in the top of Figure 6.

**Compared to previous two-level quantization.** Progressive group quantization introduces two levels of scales **s**<sup>(0)</sup> fp16 and **s**<sup>(1)</sup> u8<sup>.</sup> Prior studies such as VSQuant and DoubleQuant in QLoRA (Dettmers et al., 2023a) also introduce two levels of scales to reduce the memory footprint of group-wise scaling factors. In contrast to our quantization flow, previous approaches directly apply group quantization with the target precision and then perform per-channel quantization on the group-wise floating-point scaling factors, as shown in the bottom of Figure 6:

$$ \hat{\mathbf{W}} = Q_{\mathbf{W}s4} \cdot \mathbf{s}_{\mathrm{fp16}}, \quad \hat{\mathbf{s}}_{\mathrm{fp16}} = \mathbf{s}_{u8}^{(1)} \cdot \mathbf{s}_{\mathrm{fp16}}^{(0)} \tag{6} $$

Therefore, using the group-wise scaling factors **s**<sup>(1)</sup> u8 to dequantize **QW** s4 cannot yield the 8-bit weight tensor. During the computation on GPUs, these approaches usually first dequantize the scales and, subsequently, the weights into floating-point values, which ultimately limits the peak throughput.

DGQ (Zhang et al., 2023) also follows the quantization scheme of VSQuant and DoubleQuant, but enforces restrictions on scaling factors to make sure that all computation can be mapped onto INT8 tensor cores. However, the DGQ serving system separates dequantization kernel with the GEMM kernel. Consequently, the end-to-end latency of W4A8 GEMM in DGQ is even slower than the W8A8 GEMM in cuBLAS, failing to demonstrate the memory bandwidth advantage of 4-bit weight quantization. In contrast, our QoQ introduces a protective range, allowing us to fuse dequantization operations into the W4A8 GEMM kernel with full register-level parallelism, minimizing CUDA core overhead. Thus, our QServe’s W4A8 per-group GEMM achieves 1.5 _×_ speedup over the W8A8 cuBLAS GEMM.

### 4.2 SmoothAttention

As illustrated in Figure 16, directly reducing the KV cache to 4 bits significantly degrades the LLM accuracy. We visualize the magnitude distributions of the sampled Key and Value cache activations in Figure 7. We observe that: **the Value matrices show no significant outlier pattern, whereas Key matrices tend to have fixed outlier channels in each head** . These outliers are _∼_ 10 _×_ larger than most of activation values. Though they can be easily handled **KV8** quantization in prior works (Xiao et al., 2023), it places challenging obstacle to **KV4** quantization due to less quantization levels.

_Figure 7._ **SmoothAttention effectively smooths the outliers in Keys. Values doesn’t suffer from outliers.**

Inspired by SmoothQuant (Xiao et al., 2023), we propose SmoothAttention to scale down the outlier channels in Key cache by a per-channel factor _λ_ :

$$ Z = (Q\Lambda) \cdot \left(K\Lambda^{-1}\right)^T, \quad \Lambda = \mathrm{diag}(\lambda) \tag{7} $$

SmoothQuant migrates the quantization difficulty from activations to weights, and thus requires a dedicate balance between activation and weight quantization by searching the migration strength. In contrast, since we do not quantize Queries, we only need to concentrate on the Keys and simply choose the SmoothAttention scale factor as,

$$ \lambda_i = \max(|K_i|)^\alpha. \tag{8} $$

In practice, _α_ = 0.5 is good enough. As shown in Figure 7, after SmoothAttention, the outliers in Key cache have been greatly smoothed.

In order to eliminate the extra kernel call overhead for SmoothAttention scaling, fusing the scale into preceding linear layer’s weights is preferred. However, modern LLMs employ the rotary positional embedding (RoPE) to both Keys and Queries, which needs extra handling. In practice, rotary positional embedding pairs channel _i_ with channel _i_ + _D_/2 within each head. Consequently, to make SmoothAttention scaling commutative in terms of RoPE, we add a hard constraint that _λi_ = _λi_ + _D_/2, and accordingly,

$$ \lambda_i = \lambda_{i+\frac{D}{2}} = \max\left(\max(|K_i|), \max\left|K_{i+\frac{D}{2}}\right|\right)^\alpha \tag{9} $$

Afterwards, we can easily fuse the SmoothAttention scale **Λ** into previous layers’ weights following **W** _Q_ = **ΛW** _Q_ and **W** _K_ = **Λ**<sup>_−_1</sup> **W** _K_ .

### 4.3 General LLM Quantization Optimizations

One of the key challenges of low-bit LLM quantization is the activation outliers for every linear layers. We apply different optimizations for different types of linear layers as discussed below.

#### 4.3.1 Block Input Module Rotation

In transformer blocks, we define the components that take in the block inputs as input modules, such as the QKV Projection Layer and the FFN 1st Layer. As shown in Figure 8, inspired by (Ashkboos et al., 2024; Chee et al., 2024), we rotate the block input activations by multiplying the rotation matrix. To keep mathematical equivalence of linear layers, we rotate the corresponding weights accordingly in the reversed direction. After rotation, each channel’s activations are linear combinations of all other channels, and thus outlier channels are effectively suppressed. Furthermore, since rotation is a unitary transformation, we can fuse the rotation matrix with the previous linear layers’ weights. We simply choose the scaled Hadamard matrix as the rotation matrix.

_Figure 8._ **Rotate the block input activations to suppress the outliers** : since rotation is a unitary transformation, the rotation matrix **Q** can be absorbed by the weights of the output module in the previous block.

#### 4.3.2 Block Output Module Smoothing

Output modules refer to those layers that generate block outputs, such as the Output Projection Layer and FFN 2nd Layer. As shown in Figure 9, inspired by (Xiao et al., 2023), we smooth the block intermediate activations through dividing them by a per-channel smoothing factor. Original SmoothQuant does not smooth the block intermediate activations; moreover, if we directly smooth these modules with the same migration strength as input modules ( _e.g_ ., q proj, up proj), the evaluated Wikitext-2 perplexity of the Llama-2-7B model will drop by as much as 0.05. In practice, we find that the migration strength _α_ should be near 0. That is, the smoothing factor _λ_ is mostly determined by weights instead of activations, which is very different from the observations in SmoothQuant.

_Figure 9._ **Smooth the block intermediate activations, migrating the quantization difficulty to weights** : since smoothing is channel-independent, the smooth matrix **Λ** is diagonal and can be absorbed by the weights of the previous modules.

#### 4.3.3 Activation-Aware Channel Reordering

Both AWQ (Lin et al., 2024) and Atom (Zhao et al., 2023) have observed that maintaining the salient weights in FP16 can significantly improve model accuracy. These salient weights can be identified by the activation distribution. Instead of introducing mixed-precision quantization used by Atom, we propose activation-aware channel reordering as shown in Figure 10. We use max ( _|_ **X** _|_ ) to determine the channel salience, and then reorder channels so that channels with similar salience are in the same quantization group.

_Figure 10._ Reorder weight input channels based on their salience in group quantization. Channel salience can be determined by the magnitude of input activations.

#### 4.3.4 Weight Clipping

Weight clipping is another popular quantization optimization technique. It applies a clip ratio _α_ to the dynamic range in Equation 2 by letting **W** max = _α_ max ( **W** ) and **W** min = _α_ min ( **W** ). Previous approaches (Ashkboos et al., 2024; Frantar et al., 2022; Lin et al., 2024; Zhao et al., 2023) grid search the clip ratio _α_ to minimize either quantization error of tensor itself ( _i.e_ ., _∥_ **W** _− Q_ ( **W** ; _α_ ) _∥_ ) or output mean square error ( _i.e_ ., $\|\mathbf{X}\mathbf{W}^T - \mathbf{X}Q(\mathbf{W}^T; \alpha)\|$). In QoQ, we minimize the layer output error for all linear layers, expect for q proj and k proj, for which we optimize block output mean square error:

$$ \arg\min_\alpha \|\mathrm{Block}(X; W) - \mathrm{Block}(X; Q(W; \alpha))\|. \tag{10} $$

## 5 QSERVE SERVING SYSTEM

To this end, we have presented the QoQ quantization algorithm, which aims to minimize accuracy loss incurred by **W4A8KV4** quantization. However, realizing the theoretical throughput benefits in Figure 3 remains challenging. Thus, in this section, we will delve into the QServe system design, which follows two important directions: **I.** Reducing main loop overhead in GEMM kernels; **II.** Accerating KV4 attention.

### 5.1 QServe System Runtime

We start by introducing the QServe runtime in Figure 11. All GEMM layers in QServe operate on **W4A8** inputs, perform computation on INT8 tensor cores, and generate FP16 outputs. All attention layers perform computation in FP16 on CUDA cores. Consequently, each LLM block in QServe has FP16 inputs and FP16 outputs.

_Figure 11._ **QServe’s precision mapping** for an FP16 in, FP16 out LLM block. All GEMM operators take in **W4A8** inputs and produce FP16 outputs. Activation quantization happens in normalization and activation layers.

**Activation Quantization.** To ensure that each GEMM takes in INT8 activation, we fuse activation quantization into the preceding layernorm for the QKV projection and the first FFN layer, or into the preceding activation kernel for the second FFN layer. Furthermore, a separate quantization node is inserted before output projection in the attention block.

**KV Cache Management.** To avoid memory fragmentation, we follow vLLM (Kwon et al., 2023a) and TensorRT-LLM (NVIDIA, 2023) to adopt paged KV caches. In contrast to these two frameworks, which perform _per-tensor_ , _static_ quantization ( _i.e_ ., scaling factors computed offline) on KV caches, QServe requires _per-head_ , _dynamic_ KV quantization to maintain competitive accuracy due to the lower bit precision (4 _vs_ . 8). We therefore store FP16 scaling factors and zero points for each head immediately following the quantized KV features in each KV cache page, allowing these values to be updated on-the-fly. QServe also supports in-flight batching, similar to vLLM and TensorRT-LLM.

### 5.2 W4A8 GEMM in QServe

As discussed in Section 3, the main loop overhead poses a significant obstacle in allowing quantized GEMMs to attain the theoretical performance gains projected by the roofline model (Figure 3). Therefore, the focus of QServe **W4A8** GEMM is to **reduce main loop overhead** . Specifically, we address the costs of pointer arithmetic operations through **compute-aware weight reorder** , and reduce dequantization overhead through a **subtraction after multiplication** computation order and **register-level parallelism** .

#### 5.2.1 Compute-Aware Weight Reorder

Prior to dequantization and tensor core computation, the operands must be loaded from global memory into the L1 shared memory during each main loop iteration. This loading process is non-trivial since the tensor core GEMM intrisics require a strided layout for each thread in computation, as demonstrated in Figure 12a. For instance, instead of loading consecutive eight INT8 weights, thread 0 first loads input channels 0-3, then skips ahead to input channels 16-19. That said, a naive weight loading implementation would require one address calculation per four channels, leading to two efficiency issues. First, pointer arithmetic operations are performed on CUDA cores, which have **32** _×_ lower throughput than the INT8 tensor core on the A100. Consequently, the address calculation overhead becomes non-negligible. Second, strided memory access prevents achieving the highest HBM bandwidth through packed 128-bit loading, further slowing down the memory pipeline. This issue is addressed by the ldmatrix instruction when the storage and compute data types are **the same** . As illustrated in Figure 12a, thread _i_ loads a consecutive 128 bits in output channel _i_ %8, and the ldmatrix instruction automatically distributes the data in a strided manner, ensuring that each thread eventually obtains the required data for INT8 tensor core computation.

_Figure 12._ QServe applies **compute-aware weight reoder** to minimize the pointer arithmetics in **W4A8** GEMM main loop.

Unfortunately, the ldmatrix instruction will **not** work when the data types used for storage and computation differ (like in **W4A8** ). Specifically, in Figure 12b, ldmatrix ensures that each thread obtains the same number of **bytes** , not the same number of **elements** , after data permutation in the register file. Consequently, thread 0 obtains the tiles needed by both itself and thread 1, while thread 1 obtains the tiles needed by thread 2 and thread 3 in the subsequent INT8 tensor core computation. This creates a mismatch between the data obtained by each thread and used in computation. That said, ldmatrix cannot be used for **W4A8** GEMM and the aforementioned pointer arithmetic overhead persists. Worse still, memory bandwidth utilization deteriorates further as we consecutively load only 16 bits for 4-bit weights.

We address this challenge through **compute-aware weight reordering** (Figure 12c). The key insight is to store the weights in the order they are used during computation. We divide the entire GEMM problem into multiple 32 _×_ 32 tiles. Within each tile, thread 0 utilizes input channels 0-3 and 16-19 for output channels 0, 8, 16, and 24 (output channels 16-31 are omitted in Figure 12c). Consequently, we concatenate these 32 channels into a single 128-bit word. The 32 channels used by thread 1 are stored immediately following thread 0’s 32 channels. Since weights are static, such reordering does not introduce any runtime overhead. Additionally, it not only reduces the pointer arithmetic overhead to the same level as ldmatrix but also guarantees high-bandwidth 128-bit/thread memory transactions. We apply this reordering to zero points and scales as well to mitigate dequantization overhead.

#### 5.2.2 Fast Dequantization in Per-Channel W4A8 GEMM

As illustrated in Figure 5d, dequantizing weights within the main loop becomes necessary when the bit precisions for weights and activations differ. In the case of per-channel **W4A8** quantization, second-level scaling factors are omitted, and first-level FP16 scaling is efficiently fused into the GEMM epilogue. We therefore focus our discussion on the efficient conversion from ZINT4 (i.e., unsigned 4-bit integers with zero points) to SINT8 within the main loop. We further decompose this conversion into two steps: UINT4 to UINT8 (weight unpacking) and UINT8 to SINT8 (zero point subtraction). As depicted in Figure 13, we reorder every 32 UINT4 weights _w_ 0 _, w_ 1 _, ..., w_ 31 into _w_ 0 _, w_ 16 _, w_ 1 _, w_ 17 _, ..._ This allows us to exploit **register-level parallelism** and efficiently unpack them into UINT8 numbers with only three logical operations.

_Figure 13._ QServe exploits **register-level parallelism** to significantly reduce the number of required logical operations in UINT4 to UINT8 weight unpacking.

For the conversion from UINT8 to SINT8, the most intuitive approach is to introduce integer subtraction instructions within the main loop, which we refer to as subtraction before multiplication. Although straightforward, this approach inevitably introduces additional cost to the main loop, which is undesirable. Instead, we adopt a **subtraction after multiplication** approach to minimize the main loop overhead.

Specifically, a GEMM layer with per-channel quantized operands can be expressed as:

$$ O = \hat{X}\hat{W} = (Q_X \odot S_X)((Q_W - Z_W) \odot S_W), \tag{11} $$

where **QW** ( **QX** ) is the quantized weight (activation), **ZW** expands the zero point vector **zW** of size _n_ (output channels) to _k × n_ ( _k_ is input channels) and **SW** , **SX** are similarly obtained from scaling vectors **sW** _,_ **sX** . We denote **ZW** _⊙_ **SW** as **ZSW** , then we rewrite Equation 11 as:

$$ O = (Q_X \odot S_X)(Q_W \odot S_W - Z_{SW}) = (Q_X Q_W) \odot (s_W \times s_X) - (Q_X \odot S_X)Z_{SW}. \tag{12} $$

_Figure 14._ Our progressive quantization algorithm ensures that all intermediate results in the **subtraction after multiplication** computation order will not overflow, thereby enabling **register-level parallelism** and reducing main loop overhead.

The first term, ( **QXQW** ) _⊙_ ( **sW** _×_ **sX** ), is analogous to the **W8A8** GEMM in TensorRT-LLM, where the **sW** _×_ **sX** outer product scaling is performed in the epilogue. For the second term, we first replace **QXSX** ( **X**<sup>ˆ</sup> ) with the unquantized **X** . We then notice that:

$$ X(Z_{SW}) = t_X \times (z_W \odot s_W), \tag{13} $$

where **tX** = **X1** _k_ , i.e., summing all input channels for each token. We observe that Equation 13 has a form similar to the outer product of scaling factors. Therefore, it can also be fused into the epilogue of the **W4A8** GEMM, analogous to the first term in Equation 12. To this end, we move the zero-point subtraction from the main loop to the epilogue, thereby largely eliminating its overhead in the GEMM kernel. This formulation of **subtraction after multiplication** necessitates precomputing **tX** . Fortunately, each **W4A8** kernel is always preceded by a memory-bound kernel, allowing us to fuse the precomputation kernel into it with negligible latency overhead.

#### 5.2.3 Fast Dequantization in Per-Group W4A8 GEMM

The primary distinction between the per-group **W4A8** GEMM and its per-channel counterpart lies in the second-level dequantization process in Figure 5d. Firstly, since zero points are now defined on a per-group basis, it is no longer possible to merge zero point subtraction into the epilogue, as was done in the previous section. Secondly, due to the presence of level 2 scales, an additional INT8 multiplication is required for each weight. Akin to the previous section, we must determine whether to apply multiplication (scales) or subtraction (zeros) first during level 2 dequantization.

In this context, we contend that performing **subtraction after multiplication** remains the advantageous approach because it enables **register-level parallelism** (RLP). As shown in Figure 14, NVIDIA GPUs provide the vadd4 instruction that performs four INT8 additions with a single INT32 ALU operation. However, there is no instruction that realizes similar effect for 4-way INT8 multiplication.

Consequently, in order to achieve RLP, one has to simulate this by padding 24 zeros to the most significant bits (MSBs) of the 8-bit scaling factor. However, this simulation is valid only when the result of each INT8 multiplication remains within the INT8 range. This condition is not met for the subtraction-before-multiplication computation order. As illustrated in Figure 14a, the result of the scale multiplication overflows, leading to an incorrect output. In the subtraction-before-multiplication approach, we can only perform multiplication one by one, which is extremely inefficient. On the other hand, with the subtraction-after-multiplication computation order, our progressive group quantization algorithm ensures that the result of the initial multiplication step never exceeds the INT8 range. This allows for fully leveraging the performance benefits of RLP in both multiplication and subtraction.

#### 5.2.4 General Optimizations

In our **W4A8** kernel, we also employ general techniques for GEMM optimization. On the memory side, we apply multi-stage software pipelining and asynchronous memory copy to better overlap memory access with computation. Additionally, we swizzle the layout of the L1 shared memory to eliminate bank conflicts. To improve L2 cache utilization, we permute the computation partition across different thread blocks, allowing adjacent blocks to reuse the same weight. On the compute side, when the number of input tokens ( _m_ ) is small, we found it beneficial to partition the reduction dimension _k_ into multiple slices and reduce the partial sums across different warps in the L1 shared memory.

### 5.3 KV4 Attention in QServe

Attention accounts for 30-50% of the total LLM runtime, as depicted in Figure 2a. Although the roofline model in Figure 5 suggests that quantizing the KV cache to INT4 should automatically yield a 2 _×_ speedup over the 8-bit KV baseline, this is not the case in real-world implementation.

_Table 1._ A naive KV4 attention implementation is 1.7 _×_ faster on L40S than TRT-LLM-KV8, but is 1.1-1.2 _×_ slower on A100 due to earlier CUDA core roofline turning _point._

| Seq len | 8-bit KV | 4-bit KV (Naive) | 4-bit KV (Ours) |
|---|---|---|---|
| 128 | 0.09 ms | 0.10 ms (0.87 _×_ ) | 0.07 ms (1.29 _×_ ) |
| 256 | 0.14 ms | 0.16 ms (0.86 _×_ ) | 0.11 ms (1.32 _×_ ) |
| 512 | 0.23 ms | 0.27 ms (0.87 _×_ ) | 0.16 ms (1.44 _×_ ) |
| 1024 | 0.42 ms | 0.48 ms (0.88 _×_ ) | 0.28 ms (1.49 _×_ ) |
| 1536 | 0.62 ms | 0.69 ms (0.90 _×_ ) | 0.41 ms (1.51 _×_ ) |

We start with the **KV8** -attention decoding stage kernel from TensorRT-LLM as our baseline and replace all static, per-tensor quantized 8-bit KV cache accesses and conversions with their dynamic, per-head quantized 4-bit counterparts. This direct replacement immediately leads to 1.7 _×_ speedup on L40S, but results in **1.2** _×_ **slowdown** on A100 (Table 1), compared to the **KV8** baseline.

Once again, our analysis reveals that the devil is in the slow CUDA cores, which are responsible for executing the attention kernels during the decoding stage. While each individual batched GEMV has a computation intensity of 1 MAC / element, the computation intensity escalates significantly for a fused attention kernel that combines all the arithmetics and KV cache updates. As an illustration, naively dequantizing a single INT4 number from the KV cache necessitates 5 ALU Ops. This includes mask and shift operations to isolate the operand, type conversion from integer to floating-point representation, and floating point mul and sub to obtain the final results. It is crucial to note that the roofline turning point for A100 FP32 CUDA cores is merely **9.8 Ops/Byte** . That said, the dequantization of KV operands alone already saturates this bound, leading to the surprising observation that the fused KV4 attention kernel can become compute-bound on datacenter GPUs like A100. In fact, similar observations hold in other systems like QuaRot (Ashkboos et al., 2024) and Atom (Zhao et al., 2023). Specifically, QuaRot introduces compute-intensive Hadamard transformation (Chee et al., 2024) in the attention operator, making it hard to achieve real speedup over TRT-LLM-KV8 with 4-bit quantized KV caches.

To mitigate the compute-bound bottleneck, it is important to shift the decoding stage **KV4** attention kernels away from the compute-bound region. We accomplish this objective through a bidirectional approach: Firstly, delaying the onset of the roofline turning point, and secondly, concurrently reducing the computation intensity within the fused kernel. For the first part, we replace all FP32 operations in the original TensorRT-LLM kernel with their FP16 counterpart, effectively doubling the computation roof. For the second part, we observe that the arithmetic intensity of dequantization can be significantly reduced to 2 operations per element by applying bit tricks proposed in (Kim et al., 2022). Furthermore, we note that simplifying the control logic and prefetching the scaling factors and zero values, thereby simplifying address calculations, contribute to performance improvements. After incorporating these enhancements, we observe a 1.5 _×_ speedup over TensorRT-LLM’s KV8 kernel on A100.

## 6 EVALUATION

### 6.1 Evaluation Setup

**Algorithm.** The QoQ quantization algorithm is implemented using HuggingFace (Wolf et al., 2020) on top of PyTorch (Paszke et al., 2019). We use per-token symmetric INT8 quantization on activations, and per-head asymmetric INT4 quantization on KV cache. “ **W4A8KV4** g128” refers to the case where QServe used progressive group quantization on weights: per-channel symmetric INT8 quantization followed by asymmetric INT4 quantization with a group size of 128, while “ **W4A8KV4** ” is the per-channel counterpart for weight quantization.

**System.** QServe serving system is implemented using CUDA and PTX assembly for high-performance GPU kernels. We also provide a purely PyTorch-based front-end framework for better flexibility. For the throughput benchmarking, we perform all experiments under PyTorch 2.2.0 with CUDA 12.2, unless otherwise specified. The throughput numbers reported are real measurements on NVIDIA GPUs. For baseline systems, we use TensorRT-LLM v0.9.0 and latest main branches from QuaRot and Atom as of April 18<sup>th</sup> , 2024. Paged attention is enabled for all systems except QuaRot, which does not offer corresponding support.

### 6.2 Accuracy Evaluation

**Benchmarks.** We evaluated QoQ on the Llama-1 (Touvron et al., 2023a), Llama-2 (Touvron et al., 2023b), Llama-3 families, Mistral-7B (Jiang et al., 2023), Mixtral-8x7B (Jiang et al., 2024) and Yi-34B (Young et al., 2024) models. Following previous literature (Ashkboos et al., 2024; Dettmers et al., 2022; Frantar et al., 2022; Lin et al., 2024; Xiao et al., 2023; Zhao et al., 2023), we evaluated QoQ-quantized models on language modeling and zero-shot tasks. Specifically, we evaluated on WikiText2 (Merity et al., 2016) for perplexity, and evaluated on PIQA (Bisk et al., 2020) (PQ), ARC (Clark et al., 2018), HellaSwag (Zellers et al., 2019) (HS) and WinoGrande (Sakaguchi et al., 2019) (WG) with lm eval (Gao et al., 2023).

_Table 2._ WikiText2 perplexity with 2048 sequence length. The lower is the better.

| WikiText2 Perplexity ↓ | Llama-3 8B | Llama-2 7B | Llama-2 13B | Llama-2 70B | Llama 7B | Llama 13B | Llama 30B | Mistral 7B | Mixtral 8x7B | Yi 34B |
|---|---|---|---|---|---|---|---|---|---|---|
| FP16 | 6.14 | 5.47 | 4.88 | 3.32 | 5.68 | 5.09 | 4.10 | 5.25 | 3.84 | 4.60 |
| W8A8 SmoothQuant | 6.28 | 5.54 | 4.95 | 3.36 | 5.73 | 5.13 | 4.23 | 5.29 | 3.89 | 4.69 |
| W4A16 g128 GPTQ-R | 6.56 | 5.63 | 4.99 | 3.43 | 5.83 | 5.20 | 4.22 | 5.39 | 4.08 | 4.68 |
| W4A16 g128 AWQ | 6.54 | 5.60 | 4.97 | 3.41 | 5.78 | 5.19 | 4.21 | 5.37 | 4.02 | 4.67 |
| W4A4 QuaRot | 8.20 | 6.10 | 5.40 | 3.79 | 6.26 | 5.55 | 4.60 | 5.71 | NaN | NaN |
| W4A4 QuaRot | 8.33 | 6.19 | 5.45 | 3.83 | 6.34 | 5.58 | 4.64 | 5.77 | NaN | NaN |
| W4A4 g128 QuaRot<sup>†</sup> | 7.32 | 5.93 | 5.26 | 3.61 | 6.06 | 5.40 | 4.44 | 5.54 | NaN | NaN |
| W4A4 g128 QuaRot<sup>†</sup> | 7.51 | 6.00 | 5.31 | 3.64 | 6.13 | 5.43 | 4.48 | 5.58 | NaN | NaN |
| W4A4 g128 Atom<sup>†</sup> | 7.57 | 6.03 | 5.27 | 3.69 | 6.16 | 5.46 | 4.55 | 5.66 | 4.42 | 4.92 |
| W4A4 g128 Atom<sup>†</sup> | 7.76 | 6.12 | 5.31 | 3.73 | 6.25 | 5.52 | 4.61 | 5.76 | 4.48 | 4.97 |
| W4A8KV4 RTN | 9.50 | 6.51 | 5.40 | 3.90 | 6.51 | 5.71 | 4.91 | 6.18 | 5.02 | 6.52 |
| W4A8KV4 AWQ | 7.90 | 6.28 | 5.25 | 3.68 | 6.33 | 5.59 | 4.61 | 5.92 | 4.58 | 5.26 |
| W4A8KV4 QoQ | **6.81** | **5.75** | **5.11** | **3.50** | **5.92** | **5.27** | **4.31** | **5.44** | **4.17** | **4.73** |
| W4A8KV4 g128 RTN | 7.25 | 5.99 | 5.19 | 3.70 | 6.23 | 5.46 | 4.56 | 5.59 | 4.39 | 5.49 |
| W4A8KV4 g128 AWQ | 6.94 | 5.83 | 5.12 | 3.51 | 5.93 | 5.36 | 4.39 | 5.50 | 4.23 | 4.78 |
| W4A8KV4 g128 QoQ | **6.70** | **5.67** | **5.06** | **3.46** | **5.88** | **5.23** | **4.27** | **5.41** | **4.13** | **4.73** |

\* Grayed results use Wikitext2 as calibaration dataset. _†_ QuaRot and Atom apply group quantization to activations as well.

_Table 3._ Zero-shot accuracy on five common sense tasks with 2048 sequence length.

| Llama-2 | Precision | Method | PQ | ARC-e | ARC-c | HS | WG | Avg. |
|---|---|---|---|---|---|---|---|---|
| | FP16 | - | 79.05 | 74.58 | 46.25 | 76.05 | 68.98 | 68.98 |
| | W4A4 | Quarot | 76.77 | 69.87 | 40.87 | 72.16 | 63.77 | 64.69 |
| 7B | W4A4 g128 | Atom | 75.14 | 52.99 | 38.40 | 69.37 | 62.75 | 59.73 |
| | W4A8KV4 | QoQ | 78.07 | 73.11 | 45.05 | 74.12 | 67.48 | 67.57 |
| | W4A8KV4 g128 | QoQ | **78.07** | **73.32** | **44.80** | **74.98** | **68.59** | **67.95** |
| | FP16 | - | 80.52 | 77.44 | 49.06 | 79.38 | 72.22 | 71.72 |
| | W4A4 | Quarot | 78.89 | 72.98 | 46.59 | 76.37 | 70.24 | 69.01 |
| 13B | W4A4 g128 | Atom | 76.50 | 57.49 | 42.32 | 73.84 | 67.40 | 63.51 |
| | W4A8KV4 | QoQ | **79.71** | 75.97 | 48.38 | 77.80 | **70.96** | 70.56 |
| | W4A8KV4 g128 | QoQ | 79.43 | **77.06** | **48.81** | **78.35** | 70.48 | **70.83** |
| | FP16 | - | 82.70 | 81.02 | 57.34 | 83.82 | 77.98 | 76.57 |
| | W4A4 | Quarot | 82.43 | 80.43 | 56.23 | 81.82 | 76.24 | 75.43 |
| 70B | W4A4 g128 | Atom | 79.92 | 58.25 | 46.08 | 79.06 | 74.27 | 67.52 |
| | W4A8KV4 | QoQ | 82.64 | 79.80 | **56.83** | 82.78 | 77.51 | 75.91 |
| | W4A8KV4 g128 | QoQ | **82.92** | **80.93** | 56.40 | **83.28** | **78.45** | **76.40** |

\* For reference, using MX-FP4 for W4A4 quantizing Llama-7B model will decrease the accuracy from 72.9 to 63.7 on ARC easy and from 44.7 to 35.5 on ARC challenge task. (Rouhani et al., 2023)

**Baselines.** We compared QoQ to widely used post-training LLM quantization techiniques, SmoothQuant (Xiao et al., 2023), GPTQ (Frantar et al., 2022), AWQ (Lin et al., 2024), and recently released state-of-the-art 4-bit weight-activation quantization frameworks, Atom (Zhao et al., 2023) and QuaRot (Ashkboos et al., 2024). For SmoothQuant, we uses static per-tensor symmetric 8-bit quantization for KV cache following the settings in the TensorRT-LLM (NVIDIA, 2023). For GPTQ, we use their latest version with “reorder” trick, denoted as “GPTQ-R”. For QuaRot and Atom, we mainly evaluated using Pile validation dataset as calibration dataset. We also report their results with WikiText2 as calibration dataset in gray color. For “ **W4A8KV4** g128” setting, both QuaRot and Atom does not support progressive group quantization, and thus we evaluated them using ordinary group weight quantization (i.e., each group has one FP16 scale factor). Unsupported models and quantization settings will be reported as NaN.

**WikiText2 perplexity.** Table 2 compares the Wikitext2 perplexity results between QoQ and other baselines. For Llama-2-7B, compared to **W8A8** SmoothQuant and **W4A16** AWQ, QoQ only increased perplexity by up to 0.16 QoQ consistently outperformed Atom with either **W4A4** or **W4A8KV4** quantization precision. QoQ also showed up to 0.49 perplexity improvement compared to **W4A4** Quarot.

**Zero-shot Accuracy and Long-Context Accuracy.** We report the zero-shot accuracy of five common sense tasks in Table 3. QoQ significantly outperformed other 4-bit quantization methods. Especially on the Winogrande task, compared to Quarot, QoQ accuracy is 4.82% higher. Compared to FP16, QoQ only introduced 1.03%, 0.89% and 0.40% accuracy loss for Llama-2 at 7B, 13B and 70B size. Furthermore, our results in Table 5 demonstrate that QoQ can maintain minimal degradation on the long-context performance relative to the BF16 baseline.

### 6.3 Efficiency Evaluation

We assessed the efficiency of QServe on A100-80G-SXM4 and L40S-48G GPUs by comparing it against TensorRT-LLM (using FP16, **W8A8** , and **W4A16** precisions), Atom ( **W4A4** ), and QuaRot ( **W4A4** ). The primary metric for system evaluation is the maximum achievable throughput within the same memory constraints, where we use an input sequence length of 1024 and output sequence length of 512. We notice that Atom only supports Llama-2-7B, and QuaRot does not support GQA. Therefore, we skip these unsupported models when measuring the performance of baseline systems.

We present relative performance comparisons in Figure 15 and absolute throughput values in Table 4. We use per-channel quantization for A100 and per-group quantization for L40S. This is because L40S has stronger CUDA cores for dequantization. Relative to the best-performing configuration of TensorRT-LLM, QServe demonstrates significant improvements on A100: it achieves **2** _×_ higher throughput for Llama-1-30B, **1.2-1.4** _×_ higher throughput for Llama-2 models, **1.2** _×_ higher throughput for Mistral and Yi, and **2.4** _×_ higher throughput for Qwen-1.5. The performance improvements are particularly notable on the L40S GPUs, where we observed a throughput improvement ranging from **1.47** _×_ to **3.47** _×_ across all seven models evaluated. Remarkably, despite the L40S’s significantly smaller memory capacity compared to the A100, QServe effectively maintains the same batch size as TensorRT-LLM on the A100. This achievement is attributed to our aggressive 4-bit quantization applied to both weights and the KV cache. By examining Table 4, we clearly observe that serving five of seven models under 34B on L40S with QServe achieves even higher throughput than serving them on A100 using TensorRT-LLM. Our performance gain over Atom and QuaRot on A100 is even more prominent since these systems did not outperform TensorRT-LLM. On L40S, QServe still achieves 10% higher throughput than Atom when running Llama-2-7B, the only model supported by their system despite the fact that we use higher quantization precision. Besides, the accuracy achieved by QServe is much better than Atom, as indicated in Table 3.

_Figure 15._ QServe significantly outperforms existing large language model (LLM) serving frameworks in batched generation tasks across different LLMs, ranging from 7B to 72B models. It achieves an average speedup of 2.36 _×_ over the state-of-the-art LLM serving system, TensorRT-LLM v0.9.0, on the L40S GPU, and it is also 1.68 _×_ faster on the A100 GPU. All experiments were conducted under the same device memory budget ( _i.e_ . 80GB on A100 and 48GB on L40S). We omit the geometric mean speedup of Atom since it only supports Llama2-7B. For absolute values, see Table 4.

_Table 4._ The absolute token generation throughput of QServe and TensorRT-LLM in Fig. 15.<sup>*</sup> : we calculate the speedup over highest achieveable throughput from TensorRT-LLM across all three precision configurations. Our QServe system achieves competitive throughput on L40S GPU compared to TensorRT-LLM on A100, effectively reducing the dollar cost of LLM serving by 3 _×_ . Unit: tokens/second.

| Device | System | Llama-3 8B | Llama-2 7B | Mistral 7B | LLama-2 13B | LLaMA 30B | Yi 34B | Llama-2 70B | Qwen1.5 72B |
|---|---|---|---|---|---|---|---|---|---|
| | TRT-LLM-FP16 | 1326 | 444 | 1566 | 92 | OOM | OOM | OOM | OOM |
| | TRT-LLM-W4A16 | 1431 | 681 | 1457 | 368 | 148 | 313 | 119 | 17 |
| L40S | TRT-LLM-W8A8 | 2634 | 1271 | 2569 | 440 | 123 | 364 | OOM | OOM |
| | QServe (Ours) | **3656** | **2394** | **3774** | **1327** | **504** | **869** | **286** | **59** |
| | Speedup<sup>*</sup> | **1.39** _×_ | **1.88** _×_ | **1.47** _×_ | **3.02** _×_ | **3.41** _×_ | **2.39** _×_ | **2.40** _×_ | **3.47** _×_ |
| | TRT-LLM-FP16 | 2503 | 1549 | 2371 | 488 | 80 | 145 | OOM | OOM |
| | TRT-LLM-W4A16 | 2370 | 1549 | 2403 | 871 | 352 | 569 | 358 | 143 |
| A100 | TRT-LLM-W8A8 | 2396 | 2334 | 2427 | 1277 | 361 | 649 | 234 | 53 |
| | QServe (Ours) | **3005** | **2908** | **2970** | **1741** | **749** | **797** | **419** | **340** |
| | Speedup<sup>*</sup> | **1.20** _×_ | **1.25** _×_ | **1.22** _×_ | **1.36** _×_ | **2.07** _×_ | **1.23** _×_ | **1.17** _×_ | **2.38** _×_ |

_Table 5._ LongBench evaluation for Llama-3.1-8b-Instruct using <u>QoQ W4A8KV4 g128.</u>

| | DuReader | GovReport | HotpotQA | MultiNews | Musique | QMSum | SamSum | TriviaQA | TREC | MultiFieldQA-E | Average |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 35.07 | 34.54 | 16.68 | 26.84 | 11.68 | 23.48 | 43.50 | 91.65 | 72.50 | 29.22 | 38.52 |
| QoQ | 35.45 | 34.09 | 17.46 | 26.73 | 12.05 | 23.45 | 44.42 | 91.45 | 71.00 | 27.65 | 38.38 |

### 6.4 Analysis and Discussion.

**Ablation study on quantization techniques.** We examine the impact on accuracy of various quantization techniques implemented in QoQ. Our analysis begins with round-to-nearest (RTN) **W8A8** quantization on Llama-2-7B (per-channel + per-token). We then lower the quantization precision and apply different techniques step-by-step. For each step, we evaluated the WikiText2 perplexity and end-to-end inference performance on L40S with 64 requests of 1024 input tokens and 512 output tokens. The results are detailed in Figure 16. We see that reducing the weight precision to 4 bits significantly impaired the model performance, though it increased end-to-end processing speed by 1.12 _×_ and saved 3.5GB GPU memory. Rotating the block input modules helped suppress the activation outliers, resulting in 0.18 perplexity improvement. In addition, minimizing the block output MSE through weight clipping further decreased the perplexity by 0.16. Consequently, our W4A8 configuration has achieved a perplexity comparable to that of W4A16. However, quantizing KV cache to 4 bits again deteriorated model performance by 0.14, although it substantially enhanced the end-to-end inference throughput by 1.47 _×_ and halved GPU memory usage. SmoothAttention reduced perplexity by 0.05, without adding system overhead. Progressive group quantization further improved perplexity by an additional 0.04, with only a negligible increase in dequantization overhead. Lastly, activation-aware channel reordering enhanced perplexity by 0.03.

_Figure 16._ Ablation study on quantization techniques used in QoQ and the impact of serving throughput, GPU memory consumption in QServe. The model used here is Llama-2-7B.

**Ablation study on QServe system: Dequantization overhead.** We measure the dequantization overhead of per-group QServe- **W4A8** GEMM and other baselines in Figure 18. Our dequantization overhead is comparable with TRT-LLM- **W4A16** , but since we perform computation on INT8 tensor cores, we enjoy 2 _×_ higher throughput.

_Figure 17._ Same-batch throughput comparison between QServe and baseline systems on L40S. We use an input sequence length of 1024 and output sequence length of 512.

_Figure 18._ The dequantization overhead in QServe is much smaller than that in Atom- **W4A4** (up to 90%).

**Comparisons under the same batches.** We demonstrate speedup results under the same batch sizes in Figure 17. For Llama-2-7B, we show that the 1.88 _×_ speedup over TRT-LLM can be broken down to two parts: 1.45 _×_ from same batch speedup and 1.3 _×_ from the enlarged batch size. For larger models like Llama-2-13B, scaling up the batch size and single batch speedup are equally important (1.7 _×_ improvement).

**Improvement breakdown for KV4 attention.** We detail the enhancements from attention optimizations in Section Section 5.3. Starting with the basic KV4 implementation, which exhibits an A100 latency of 0.48ms for a 64 _×_ 1024 input, the application of bit tricks from (Kim et al., 2022) reduces the kernel latency to 0.44ms. Further improvements are achieved by simplifying the control flow, which reduces latency by an additional 0.05ms. Subsequently, converting the QK and SV products to FP16 each contributes a 0.03ms latency reduction. Asynchronous prefetching of dequantization parameters at the start of the attention kernel further enhances performance, ultimately reducing the latency to 0.28ms and achieving an end-to-end improvement of 1.7 _×_ .

## 7 RELATED WORK

**Quantization of LLMs.** Quantization reduces the size of LLMs and speedup inference. There are two primary quantization strategies: (1) **Weight-only quantization** (Dettmers et al., 2023b; Frantar et al., 2022; Kim et al., 2024; Lin et al., 2024) benefits edge devices where the workload is memory-bound, improving weight-loading speed. However, for cloud services with high user traffic and required batch processing, this method falls short as it does not accelerate computation in compute-bound scenarios. (2) **Weight-activation quantization** accelerates computation in batch processing by quantizing both weights and activations (Dettmers et al., 2022; Wei et al., 2022; Xiao et al., 2023). OmniQuant (Shao et al., 2023) and Atom (Zhao et al., 2023) exploring more aggressive quantizations (W4A4, W4A8) and mixed precision to enhance model quality and efficiency, though these can impact model accuracy and reduce serving throughput. QuaRot (Ashkboos et al., 2024) further refines W4A4 by rotating weights and activations at the cost of increased computational overhead due to additional transformations required during inference.

**LLM serving systems.** Numerous systems have been proposed for efficient LLM deployment. Orca (Yu et al., 2022) employs iteration-level scheduling and selective batching in distributed systems. vLLM (Kwon et al., 2023b) features virtual memory-inspired PagedAttention, optimizing KV cache management. SGLang (Zheng et al., 2023) enhances LLM programming with advanced primitives and RadixAttention. LMDeploy (Contributors, 2023b) offers persistent batching and blocked KV cache features to improve deployment efficiency. LightLLM (Contributors, 2023a) manages GPU memory with token-wise KV cache control via Token Attention, increasing throughput. MLC-LLM (team, 2023) utilizes compiler acceleration for versatile LLM deployment across edge devices. TensorRT-LLM (NVIDIA, 2023) is the leading industry solution and the most important baseline in this paper.

**LLM Accelerators.** Transformers and LLMs have also generated considerable research interest in domain-specific accelerator design. Several works, such as _A_<sup>3</sup> (Ham et al., 2020), ELSA (Ham et al., 2021), and SpAtten (Wang et al., 2021), have applied pruning techniques to the attention module, while GOBO (Zadeh et al., 2020) and EdgeBERT (Tambe et al., 2021) have investigated quantization approaches. Additionally, DOTA (Qu et al., 2022) introduces a lightweight, runtime detector for omitting weak attention connections, coupled with specialized accelerators for transformer inference. Apart from attention optimizations, STA (Fang et al., 2022) leverages _N_ : _M_ sparsity and specialized softmax module to reduce off-chip communication. Moreover, DFX (Hong et al., 2022) exploits model parallelism and optimized dataflow for low-latency generation. However, these accelerators have yet to be scaled up to recent LLMs with billions of parameters.

## 8 CONCLUSION

We introduce QServe, an algorithm and system co-design framework tailored to quantize large language models (LLMs) to **W4A8KV4** precision, facilitating their efficient deployment on GPUs. On the algorithmic front, we design the QoQ quantization method that features progressive quantization, enabling **W4A8** GEMM operations to be executed on INT8 tensor cores, and SmoothAttention, which significantly reduces accuracy loss resulting from **KV4** quantization. Correspondingly, in the QServe system, we leverage the protective range established in the first level of progressive quantization to enable INT4 to INT8 dequantization. This process utilizes full register-level parallelism and employs a subtraction-after-multiplication computation sequence. Additionally, we implement compute-aware weight reordering to minimize the overhead associated with pointer arithmetic. As a result, when serving seven representative LLMs on A100 and L40S GPUs, QServe achieves up to 2.4-3.5 _×_ higher throughput over the industrial standard for LLM serving, TensorRT-LLM.

## ACKNOWLEDGEMENTS

We thank MIT-IBM Watson AI Lab, MIT AI Hardware Program, MIT Amazon Science Hub, and NSF for supporting this research. We also thank Julien Demouth, June Yang, and Dongxu Yang from NVIDIA for their helpful discussions.

## REFERENCES

- Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebron, F., and Sanghai, S.´ Gqa: Training generalized multi-query transformer models from multi-head checkpoints. _arXiv preprint arXiv:2305.13245_ , 2023.

- Ashkboos, S., Mohtashami, A., Croci, M. L., Li, B., Jaggi, M., Alistarh, D., Hoefler, T., and Hensman, J. Quarot: Outlier-free 4-bit inference in rotated llms. _arXiv preprint arXiv:2404.00456_ , 2024.

- Bisk, Y., Zellers, R., Bras, R. L., Gao, J., and Choi, Y. Piqa: Reasoning about physical commonsense in natural language. In _Thirty-Fourth AAAI Conference on Artificial Intelligence_ , 2020.

- Chee, J., Cai, Y., Kuleshov, V., and Sa, C. D. Quip: 2-bit quantization of large language models with guarantees, 2024.

- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., and Tafjord, O. Think you have solved question answering? try arc, the ai2 reasoning challenge, 2018.

- Contributors, L. Lightllm: A light and fast inference service for llm. https://github.com/ModelTC/lightllm, 2023a.

- Contributors, L. Lmdeploy: A toolkit for compressing, deploying, and serving llm. https://github.com/InternLM/lmdeploy, 2023b.

- Dettmers, T., Lewis, M., Belkada, Y., and Zettlemoyer, L. GPT3.int8(): 8-bit matrix multiplication for transformers at scale. In Oh, A. H., Agarwal, A., Belgrave, D., and Cho, K. (eds.), _Advances in Neural Information Processing Systems_ , 2022.

- Dettmers, T., Pagnoni, A., Holtzman, A., and Zettlemoyer, L. Qlora: Efficient finetuning of quantized llms. _arXiv preprint arXiv:2305.14314_ , 2023a.

- Dettmers, T., Svirschevski, R., Egiazarian, V., Kuznedelev, D., Frantar, E., Ashkboos, S., Borzunov, A., Hoefler, T., and Alistarh, D. Spqr: A sparse-quantized representation for near-lossless llm weight compression, 2023b.

- Fang, C., Zhou, A., and Wang, Z. An algorithm–hardware co-optimized framework for accelerating n: M sparse transformers. _IEEE Transactions on Very Large Scale Integration (VLSI) Systems_ , 30(11):1573–1586, 2022.

- Frantar, E., Ashkboos, S., Hoefler, T., and Alistarh, D. GPTQ: Accurate post-training compression for generative pretrained transformers. _arXiv preprint arXiv:2210.17323_ , 2022.

- Gao, L., Tow, J., Abbasi, B., Biderman, S., Black, S., DiPofi, A., Foster, C., Golding, L., Hsu, J., Le Noac’h, A., Li, H., McDonell, K., Muennighoff, N., Ociepa, C., Phang, J., Reynolds, L., Schoelkopf, H., Skowron, A., Sutawika, L., Tang, E., Thite, A., Wang, B., Wang, K., and Zou, A. A framework for few-shot language model evaluation, 12 2023. URL https://zenodo.org/records/10256836.

- Ham, T. J., Jung, S. J., Kim, S., Oh, Y. H., Park, Y., Song, Y., Park, J.-H., Lee, S., Park, K., Lee, J. W., et al. Aˆ 3: Accelerating attention mechanisms in neural networks with approximation. In _2020 IEEE International Symposium on High Performance Computer Architecture (HPCA)_ , pp. 328–341. IEEE, 2020.

- Ham, T. J., Lee, Y., Seo, S. H., Kim, S., Choi, H., Jung, S. J., and Lee, J. W. Elsa: Hardware-software co-design for efficient, lightweight self-attention mechanism in neural networks. In _2021 ACM/IEEE 48th Annual International Symposium on Computer Architecture (ISCA)_ , pp. 692–705. IEEE, 2021.

- Hong, S., Moon, S., Kim, J., Lee, S., Kim, M., Lee, D., and Kim, J.-Y. Dfx: A low-latency multi-fpga appliance for accelerating transformer-based text generation. In _2022 55th IEEE/ACM International Symposium on Microarchitecture (MICRO)_ , pp. 616–630. IEEE, 2022.

- Jiang, A. Q., Sablayrolles, A., Mensch, A., Bamford, C., Chaplot, D. S., Casas, D. d. l., Bressand, F., Lengyel, G., Lample, G., Saulnier, L., et al. Mistral 7b. _arXiv preprint arXiv:2310.06825_ , 2023.

- Jiang, A. Q., Sablayrolles, A., Roux, A., Mensch, A., Savary, B., Bamford, C., Chaplot, D. S., Casas, D. d. l., Hanna, E. B., Bressand, F., et al. Mixtral of experts. _arXiv preprint arXiv:2401.04088_ , 2024.

- Kim, S., Hooper, C., Gholami, A., Dong, Z., Li, X., Shen, S., Mahoney, M. W., and Keutzer, K. Squeezellm: Dense-and-sparse quantization, 2024.

- Kim, Y. J., Henry, R., Fahim, R., and Awadalla, H. H. Who says elephants can’t run: Bringing large scale moe models into cloud scale production. _arXiv preprint arXiv:2211.10017_ , 2022.

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with pagedattention. In _Proceedings of the 29th Symposium on Operating Systems Principles_ , pp. 611–626, 2023a.

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with pagedattention. In _Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles_ , 2023b.

- Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., and Han, S. Awq: Activation-aware weight quantization for llm compression and acceleration. In _MLSys_ , 2024.

- Merity, S., Xiong, C., Bradbury, J., and Socher, R. Pointer sentinel mixture models, 2016.

- NVIDIA. TensorRT-LLM: A TensorRT Toolbox for Optimized Large Language Model Inference, 2023. URL https://github.com/NVIDIA/TensorRT-LLM.

- Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Kopf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J., and Chintala, S. Pytorch: An imperative style, high-performance deep learning library, 2019.

- Qu, Z., Liu, L., Tu, F., Chen, Z., Ding, Y., and Xie, Y. Dota: detect and omit weak attentions for scalable transformer acceleration. In _Proceedings of the 27th ACM International Conference on Architectural Support for Programming Languages and Operating Systems_ , pp. 14–26, 2022.

- Rouhani, B. D., Zhao, R., More, A., Hall, M., Khodamoradi, A., Deng, S., Choudhary, D., Cornea, M., Dellinger, E., Denolf, K., et al. Microscaling data formats for deep learning. _arXiv preprint arXiv:2310.10537_ , 2023.

- Sakaguchi, K., Bras, R. L., Bhagavatula, C., and Choi, Y. Winogrande: An adversarial winograd schema challenge at scale. _arXiv preprint arXiv:1907.10641_ , 2019.

- Shao, W., Chen, M., Zhang, Z., Xu, P., Zhao, L., Li, Z., Zhang, K. Z., Gao, P., Qiao, Y., and Luo, P. Omniquant: Omnidirectionally calibrated quantization for large language models. _arXiv preprint arXiv:2308.13137_ , 2023.

- Tambe, T., Hooper, C., Pentecost, L., Jia, T., Yang, E.Y., Donato, M., Sanh, V., Whatmough, P., Rush, A. M., Brooks, D., et al. Edgebert: Sentence-level energy optimizations for latency-aware multi-task nlp inference. In _MICRO-54: 54th Annual IEEE/ACM International Symposium on Microarchitecture_ , pp. 830–844, 2021.

- team, M. MLC-LLM, 2023. URL https://github.com/mlc-ai/mlc-llm.

- Touvron, H., Lavril, T., Izacard, G., Martinet, X., Lachaux, M.-A., Lacroix, T., Roziere, B., Goyal, N., Hambro, E., Azhar, F., Rodriguez, A., Joulin, A., Grave, E., and Lample, G. Llama: Open and efficient foundation language models, 2023a.

- Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., Bashlykov, N., Batra, S., Bhargava, P., Bhosale, S., et al. Llama 2: Open foundation and finetuned chat models. _arXiv preprint arXiv:2307.09288_ , 2023b.

- Wang, H., Zhang, Z., and Han, S. Spatten: Efficient sparse attention architecture with cascade token and head pruning. In _2021 IEEE International Symposium on High Performance Computer Architecture (HPCA)_ , pp. 97–110. IEEE, 2021.

- Wei, X., Zhang, Y., Zhang, X., Gong, R., Zhang, S., Zhang, Q., Yu, F., and Liu, X. Outlier suppression: Pushing the limit of low-bit transformer language models. _arXiv preprint arXiv:2209.13325_ , 2022.

- Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T., Louf, R., Funtowicz, M., Davison, J., Shleifer, S., von Platen, P., Ma, C., Jernite, Y., Plu, J., Xu, C., Scao, T. L., Gugger, S., Drame, M., Lhoest, Q., and Rush, A. M. Huggingface’s transformers: State-of-the-art natural language processing, 2020.

- Xiao, G., Lin, J., Seznec, M., Wu, H., Demouth, J., and Han, S. SmoothQuant: Accurate and efficient post-training quantization for large language models. In _Proceedings of the 40th International Conference on Machine Learning_ , 2023.

- Young, A., Chen, B., Li, C., Huang, C., Zhang, G., Zhang, G., Li, H., Zhu, J., Chen, J., Chang, J., Yu, K., Liu, P., Liu, Q., Yue, S., Yang, S., Yang, S., Yu, T., Xie, W., Huang, W., Hu, X., Ren, X., Niu, X., Nie, P., Xu, Y., Liu, Y., Wang, Y., Cai, Y., Gu, Z., Liu, Z., and Dai, Z. Yi: Open foundation models by 01.ai, 2024.

- Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., and Chun, B.G. Orca: A distributed serving system for Transformer-Based generative models. In _16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22)_ , pp. 521–538, Carlsbad, CA, July 2022. USENIX Association. ISBN 978-1-939133-28-1. URL https://www.usenix.org/conference/osdi22/presentation/yu.

- Zadeh, A. H., Edo, I., Awad, O. M., and Moshovos, A. Gobo: Quantizing attention-based nlp models for low latency and energy efficient inference. In _2020 53rd Annual IEEE/ACM International Symposium on Microarchitecture (MICRO)_ , pp. 811–824. IEEE, 2020.

- Zellers, R., Holtzman, A., Bisk, Y., Farhadi, A., and Choi, Y. Hellaswag: Can a machine really finish your sentence? _CoRR_ , abs/1905.07830, 2019. URL http://arxiv.org/abs/1905.07830.

- Zhang, L., Fei, W., Wu, W., He, Y., Lou, Z., and Zhou, H. Dual grained quantization: Efficient fine-grained quantization for llm. _arXiv preprint arXiv:2310.04836_ , 2023.

- Zhao, Y., Lin, C.-Y., Zhu, K., Ye, Z., Chen, L., Zheng, S., Ceze, L., Krishnamurthy, A., Chen, T., and Kasikci, B. Atom: Low-bit quantization for efficient and accurate llm serving. In _MLSys_ , 2023.

- Zheng, L., Yin, L., Xie, Z., Huang, J., Sun, C., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., and Sheng, Y. Efficiently programming large language models using sglang, 2023.

## A ARTIFACT APPENDIX

### A.1 Abstract

This artifact contains necessary scripts and dependencies to faithfully reproduce the crucial experiments presented in the paper. To successfully run the experiments, a host system with x86 64 CPUs is required, along with at least one A100 or L40S NVIDIA GPU. We also provide a pre-built docker image to simplify the environment setup process.

### A.2 Artifact check-list (meta-information)

- **Program:** Efficiency benchmarking code for QServe; efficiency benchmarking code for baseline systems such as TensorRT-LLM.

- **Compilation:** Completed in the docker.

- **Transformations:** N/A.

- **Binary:** N/A.

- **Model:** Llama-3-8B, Llama-2-7B, Mistral-7B, Llama-2-13B.

- **Data set:** None.

- **Run-time environment:** NVIDIA Container Toolkit (nvidiadocker).

- **Hardware:** A host with x86 64 CPUs and at least one NVIDIA A100 GPU (recommended) or L40S GPU.

- **Run-time state:** N/A.

- **Execution:** All benchmarks are executed on NVIDIA GPUs, while some data pre-processing code is executed on the host CPU.

- **Metrics:** LLM generation throughput.

- **Output:** Generation throughput (tokens/second).

- **Experiments:** Inference speed measurement for QServe and baseline systems such as TensorRT-LLM.

- **How much disk space required (approximately)?:** 512G.

- **How much time is needed to prepare workflow (approximately)?:** Around 1 hour to pull docker images depending on the Internet connection and CPU performance.

- **How much time is needed to complete experiments (approximately)?:** Around 1 hour to finish the efficiency benchmarks of QServe; and 2-4 GPU hours to finish the TensorRT-LLM benchmarks depending on the GPU performance and number of tasks to evaluate.

- **Publicly available?:** Yes.

- **Code licenses (if publicly available)?:** Apache License 2.0.

- **Data licenses (if publicly available)?:** MIT.

- **Workflow framework used?:** Docker.

- **Archived (provide DOI)?:** https://doi.org/10.5281/zenodo.14991385

### A.3 Description

#### A.3.1 How delivered

We will provide AE reviewers with a pre-built docker image containing QServe, TensorRT-LLM and all necessary dependencies.

#### A.3.2 Hardware dependencies

A host machine with x86 64 CPUs and at least one NVIDIA A100 GPU (recommended) or L40S GPU.

#### A.3.3 Software dependencies

A GPU-compatible Docker runtime environment is required.

### A.4 Installation

We recommend that users utilize our pre-built Docker images to set up the environment and run all experiments within the GPU-supported Docker container.

```
1 docker run --gpus all -it --workdir /root shang12138/qserve-mlsys25-ae
```

### A.5 Experiment workflow

The generation throughputs of QServe and baseline system (i.e., TensorRT-LLM) can be measured with the following commands.

```
1 # QServe benchmark
2 cd /root/QServe
3 bash scripts/benchmark/benchmark_a100.sh
4 # Run this command if you run on A100 GPU
5 # Results in ./parsed_results.csv
6 
7 # TensorRT-LLM benchmark
8 cd /root/TensorRT-LLM
9 bash launch-all.sh
10 # Launch TensorRT-LLM evaluation
11 # Results in ./results.csv
```

### A.6 Evaluation and expected result

_Table 6._ Generation throughput of QServe and baseline (TensorRT-LLM). Unit: tokens/second.

| Model | TensorRT-LLM (W8A8KV8) | QServe |
|---|---|---|
| Llama-3-8B | 2387.55 | 2980.69 |
| Llama-2-7B | 2339.97 | 2860.01 |
| Mistral-7B | 2427.64 | 3031.93 |

Table 6 provides reference numbers for QServe benchmarks. Please note that absolute throughput measurements may vary slightly, even on identical GPU platforms, due to differences in machine conditions. However, the relative acceleration ratios should remain consistent.

### A.7 Experiment customization

The users are encouraged to carry out experiments with different models and batch sizes by modifying the benchmarking scripts. Accuracy evaluation is omitted to simplify the environment setup. The accuracy results can be reproduced with open-source library deepcompressor.

### A.8 Methodology

Submission, reviewing and badging methodology:

- http://cTuning.org/ae/submission-20190109.html

- http://cTuning.org/ae/reviewing-20190109.html

- https://www.acm.org/publications/policies/artifact-review-badging
