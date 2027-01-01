# Bifurcated Attention: Accelerating Massively Parallel Decoding with Shared Prefixes in LLMs

> **Paper metadata**
>
> - **Authors:** Ben Athiwaratkun, Sujan Kumar Gonugondla, Sanjay Krishna Gouda, Haifeng Qian, Hantian Ding, Qing Sun, Jun Wang, Jiacheng Guo, Liangfu Chen, Parminder Bhatia, Ramesh Nallapati, Sudipta Sengupta, Bing Xiang
> - **Venue/status:** ICML 2024, PMLR 235
> - **Published:** arXiv 2024-03-13; revision 2024-07-11
> - **Identifier:** arXiv:2403.08845v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2403.08845v2)
> - **Ingest source:** `README/Papers/pdfs/bifurcated-attention-accelerating-massively-parallel-decoding-with-shared-prefixes-in-llms.pdf` ([PDF](https://arxiv.org/pdf/2403.08845))
> - **Source SHA-256:** `bdb89855390e7c387289ac2543e3d968c3ea547c5d02552a5521d07c54e7eef1`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2403.08845v2) — panel captions for Figure 10; HTML SHA-256 `8bf1b841428bf3ec0bd8e652604a3360118af8694516fd34f0e84d4fb0119dcb`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — B · What can concurrent requests share without delaying active streams?
- [CoDec: Prefix-Shared Decoding Kernel for LLMs](./codec-prefix-shared-decoding-kernel-for-llms.md) — Compare reuse inside shared-prefix attention, distinct from prompt reuse.
- [PAT: Accelerating LLM Decoding via Prefix-Aware Attention with Resource Efficient Multi-Tile Kernel](./pat-accelerating-llm-decoding-via-prefix-aware-attention-with-resource-efficient.md) — Compare reuse inside shared-prefix attention, distinct from prompt reuse.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Fast Inference from Transformers via Speculative Decoding](./fast-inference-from-transformers-via-speculative-decoding.md) — cited in references (arXiv:2211.17192)
- **Papers:** [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](./specinfer-accelerating-large-language-model-serving-with-tree-based-speculative.md) — cited in references (arXiv:2305.09781)
- **Papers:** [The N-Grammys: Accelerating Autoregressive Inference with Learning-Free Batched Speculation](./the-n-grammys-accelerating-autoregressive-inference-with-learning-free-batched.md) — cites this paper (arXiv:2403.08845)

---

# Bifurcated Attention: Accelerating Massively Parallel Decoding with Shared Prefixes in LLMs

**Ben Athiwaratkun**<sup>* 1</sup> **Sujan Kumar Gonugondla**<sup>* 2</sup> **Sanjay Krishna Gouda**<sup>2</sup> **Haifeng Qian**<sup>2</sup> **Hantian Ding**<sup>2</sup> **Qing Sun**<sup>2</sup> **Jun Wang**<sup>2</sup> **Jiacheng Guo**<sup>2</sup> **Liangfu Chen**<sup>2</sup> **Parminder Bhatia**<sup>3</sup> **Ramesh Nallapati**<sup>4</sup> **Sudipta Sengupta**<sup>2</sup> **Bing Xiang**<sup>5</sup>

## Abstract

This study introduces bifurcated attention, a method designed to enhance language model inference in shared-context batch decoding scenarios. Our approach addresses the challenge of redundant memory IO costs, a critical factor contributing to latency in high batch sizes and extended context lengths. Bifurcated attention achieves this by strategically dividing the attention mechanism during incremental decoding into two separate GEMM operations: one focusing on the KV cache from prefill, and another on the decoding process itself. While maintaining the computational load (FLOPs) of standard attention mechanisms, bifurcated attention ensures precise computation with significantly reduced memory IO. Our empirical results show over 2.1× speedup when sampling 16 output sequences and more than 6.2× speedup when sampling 32 sequences at context lengths exceeding 8k tokens on a 7B model that uses multi-head attention. The efficiency gains from bifurcated attention translate into lower latency, making it particularly suitable for real-time applications. For instance, it enables massively parallel answer generation without substantially increasing latency, thus enhancing performance when integrated with post-processing techniques such as re-ranking.

> *Equal contribution 1Together.ai (work conducted at AWS) 2AWS NGDE Science 3GE HealthCare (work conducted at AWS) 4Amazon AGI (work conducted at AWS) 5Goldman Sachs (work conducted at AWS). Correspondence to: Ben Athiwaratkun <ben.athiwaratkun@gmail.com>, Sujan Kumar Gonugondla <gsujan@amazon.com>.
>
> *Proceedings of the 41*<sup>*st*</sup> *International Conference on Machine Learning*, Vienna, Austria. PMLR 235, 2024. Copyright 2024 by the author(s).

## 1. Introduction

The advent of large language models (LLMs) has ushered in a new era of machine learning, exhibiting remarkable performance on a wide array of tasks (Brown et al., 2020; OpenAI, 2023; Chowdhery et al., 2022; Touvron et al., 2023; Chen et al., 2021; Hoffmann et al., 2022; Li et al., 2022; Microsoft; Amazon; Nijkamp et al., 2023). Despite their impressive capabilities, the deployment of these large-scale models in practical applications poses significant challenges, particularly in terms of inference latency and efficiency. Enhancing these aspects is critical, as they directly influence the computational resources required to generate predictions and enable the practical implementation of these advanced models across various industries.

A particularly demanding inference scenario is single-context batch sampling, where the goal is to generate multiple completions from a single context. This task is commonly encountered in numerous applications such as code-editing IDE tools that provide multiple recommendations, or in cases where ranking among many generations is needed for optimal performance (via ranking metrics like mean log probability, majority voting, etc). The incremental decoding of such sampling scenario is memory IO intensive, which becomes a latency bottleneck for high batches and context lengths.

In this study, we investigate two compatible strategies to address the memory IO challenges in tranformers inference: (1) an investigation of multi-query and its trade-offs, and (2) a novel technique called context-aware bifurcated attention.

Our investigation begins with an analysis of the generalized multi-query attention (Ainslie et al., 2023), which includes multi-query (Shazeer, 2019), as well as the established multi-head attention mechanism (Vaswani et al., 2017) for performance and latency trade-off. Our findings show smooth performance scaling with increasing model size for a fixed value of the number of groups _g_ for generalized multi-query<sup>1</sup>. Lowering _g_ results in an upward shift of the validation loss vs model size scaling curves. The consistent relationship between the cache compression, model size and validation loss allows us to trade-off inference efficiency with model size, i.e., enables us to select higher compression for use cases requiring high efficiency, while still matching the performance of multi-head attention by compensating with a larger model size.

> <sup>1</sup>Lower values of attention groups _g_ lead to higher compression of the key-value tensors, as in the multi-query case where _g_ = 1, hence improving inference efficiency and latency due to reduced KV cache compared to the multi-head case where _g_ = _h_, the number of query attention heads.

Secondly, we introduce context-aware bifurcated attention, a technique that bifurcates any attention in the generalized multi-query family into context and decoding components during incremental decoding. Such bifurcation involves the same number of FLOPs and yields identical results compared to the original attention, but can significantly reduces memory IO cost and thus latency in high batch and context length scenarios. This approach allows the generation of multiple real-time completions without incurring much additional latency costs, or enables much higher batch sizes leading to improved ranking performance. For instance, for CodeGen 16B multi-head model (Nijkamp et al., 2022) with 2k context length, we are able to increase the batch size to 128 with bifurcated attention, compared to batch size of only 5 without, resulting in the pass@k (Chen et al., 2021) increasing from 59.0% to 84.6%, or pass@top3 via mean log-p increasing from 55.2% to 58.1%.

## 2. Related Work

In the literature, there are multiple avenues to improve inference latency and/or latency. Quantization reduces memory usage by using low-bitwidth representations such as int8, int4, and fp8 (Wei et al., 2023; Yao et al., 2022; Dettmers et al., 2022; Frantar et al., 2022; Kuzmin et al., 2022; Xiao et al., 2022). Quantization when applied only to model parameters offer diminishing results as with longer sequence lengths and large batch sizes where memory access and compute associated with dot-product attention dominates the overall inference latency.

Sparse attention (Beltagy et al., 2020; Child et al., 2019; Zaheer et al., 2020) has been extensively studied as a way to reduce the complexity of attention for longer contexts and faster inference. Pope et al. (2022) investigates generative inference efficiency of large language models by using multi-dimensional partitioning techniques optimized for TPUs (collective einsum) to achieve a Pareto frontier on latency and model FLOPs utilization. The paper also shows that multi-query attention allows scaling up to 32x larger context length with an emphasis on the efficiency under high batch size. Paged attention (Kwon et al., 2023) enhances memory management of the KV cache by dividing it into blocks and employing a block table for mapping purposes.

This approach effectively accommodates dynamic workload shifts and reduces memory storage requirements through the sharing of the prompt’s KV cache across multiple output sequences. However, this does not reduce the memory reads of KV cache.

Speculative decoding, and its variants uses a smaller draft model to propose multiple sequential tokens, which are processed in parallel by the main model to accept or reject such tokens (Chen et al., 2023; Leviathan et al., 2022; Li et al., 2024; Cai et al., 2024; Fu et al., 2023). The key idea is to enable decoding of multiple tokens at every step, thereby amortizing the memory IO usages of the main model. However, the latency of decoding will be still dominated by KV cache I/O bandwidth at large context sizes, where bifurcated attention can enhance the decoding speed further. In short, incremental decoding focuses on lowering the amortized memory IO of model loading while multi-query and bifurcated attention lowers the memory IO of KV cache.

Additionally, we acknowledge concurrent work by Juravsky et al. (2024) which presents methods to improve inference efficiency with shared-prefixes, that coincides with bifurcated attention.

## 3. Background

### 3.1. Notation

We use the following notation throughout the paper.

- _K_: key tensor, _V_: value tensor, _q_: query tensor, _Px_: projection tensor associated with key, value or query tensor.

- We denote _⟨A, B⟩_ as a tensor operation between _A_ and _B_. The actual operation can be specified in Einstein sum notation. We use _⊕_ to denote concatenation.

- _N_ the number of model parameters, _d_: hidden dimension, _h_: number of attention heads, _k_: _d_/_h_, or head dimension, _ℓ_: number of layers, _m_: context length (or key/value tensor length), _n_: query tensor length where _n_ = _m_ during context encoding and _n_ = 1 for incremental decoding, _g_: number of attention groups (to be explained). We also use _v_ to represent the head dimension for the value tensor where practically _k_ = _v_.

### 3.2. Language Model Inference

There are many inference scenarios for language model, including batch inference and single-context batch sampling (Figure 1). Batch inference refers to the case where we process multiple inputs together in a batch, and generate subsequent tokens for each batch index independently. In the case where the batch size is 1, this reduces to the single-context inference. Another scenario is the single-context batch sampling where we generates multiple sequences based on a single context, where difference between the batch inference case is that the prefill only needs to be done for a single context to obtain the KV cache, then broadcasted to other batch indices.

Figure 1 also illustrates the two phases of language model inference: (a) the context encoding or prefilling and (b) the incremental decoding. The context encoding refers to a single forward pass that computes the key and value tensors for all token positions in the context. Once the key and value tensors are computed, we cache these key and value tensors to be used for the attention mechanism during the incremental decoding phase, which sequentially generates one token at a time<sup>2</sup>.

> <sup>2</sup>Or _k_ tokens at a time, in case of speculative decoding (Chen et al., 2023; Leviathan et al., 2022)

During the context encoding phase, the number of floating point operations relative to the memory input/output (IO) operations is high, corresponding to the compute-bound regime where the latency is influenced by the FLOPs. However, during incremental decoding where we perform attention on a single query token, this falls into a memory-bound regime where the number of computation per memory access is roughly 1-to-1 (see Appendix D.1 for details). The memory IO refers to the read and write operations from the high bandwidth memory (HBM) (Jia et al., 2018) to the fast on-chip SRAM where the actual computation happens. The memory IO of the incremental decoding itself consists of two components: (1) the model parameter loading and (2) KV cache loading. Component (1) is constant regardless of the context length _m_ or batch size _b_ where component (2) depends on both _m_ and _b_ and dominate the overall memory IO if _m_ or _b_ are high, which can become a significant bottleneck for inference. Our work primarily focuses on reducing component (2).

### 3.3. Multi-Query, Multi-Head and the Generalized Multi-Query Attention

Multi-query attention, proposed by Shazeer (2019), is an attention mechanism for transformers models that uses a single head for the key and value tensors, compared to _h_ heads in the traditional multi-head attention (Vaswani et al., 2017). This technique effectively reduces the KV memory IO by _h_ times, which leads to higher inference efficiency during incremental decoding. In effect, the single-head key or value tensor is shared and used to attend to all the multi-head query, hence the name multi-query. This corresponds to a compression in representation power of the key and value tensor, which we will see in the scaling laws study (Section 5.1) that it results in a reduced expressiveness in terms of model parameter efficiency. Such reduced expressiveness can be compensated by scaling the model bigger than the multi-head counterpart to match the representation power.

We can also extrapolate these insights to a generalized multi-query attention mechanism (Ainslie et al., 2023), which provides a framework to understand both multi-query and multi-head attention, and everything in between. Here, the degree of KV compression is dictated by the number of attention groups _g_, where we alternatively refer to the generalized multi-query as multi-group. Each attention group can be interpreted as the broadcasted attention between a single head of key or value tensor, and multiple heads of query.

In this paradigm, multi-query attention is a special case where the number of groups _g_ = 1; that is, there is exactly one such group. Conversely, multi-head attention is another special case where the number of attention groups matches the number of heads (_g_ = _h_), in which case each head in the key or value tensor attends to one head in the query. More generally, the number of groups _g_ can lie anywhere between 1 and _h_, indicating various degrees of compression. For practical purposes, it is most convenient when _g_ divides _h_. The attention mechanism in this setting can be expressed in terms of Einstein summation as:

$$
\text{logits} = \langle q, K\rangle:\ \text{einsum}(bgpnk, bgmk) \rightarrow bgpnm \tag{1}
$$

$$
o = \langle w, V\rangle:\ \text{einsum}(bgpmn, bgmv) \rightarrow bgpnv \tag{2}
$$

where _p_ = _h_/_g_ represents the attention group size. Other operations in the attention mechanism are analogous, as detailed in Appendix D.1. The memory IO complexity for the multi-query attention becomes _bgmk_ compared to _bhmk_ in the multi-head setting, a reduction by a factor of _h_/_g_ times. The FLOPs, however, are _bgpnmk_ = _bdnm_, independent of the compression _g_, implying that in the compute-bound scenario of context encoding, the latency would be quite similar among multi-group models of different _g_’s, including between _g_ = 1 and _g_ = _h_.

This generalized multi-group attention mechanism thus provides a unified perspective on the design space of attention architectures. By adjusting the number of attention groups _g_, one can flexibly tune these trade-offs, potentially yielding new regimes of performance for transformer models. In Section 5.1, we will look into such capability vs latency trade-off.

## 4. Context-Aware Bifurcated Attention

In this section, we present a novel _context-aware bifurcated attention_ method that aims to reduce the memory IO cost during incremental decoding by efficiently handling the computation of attention for shared context across samples, as shown in Figure 2.

Figure 1: Illustration of the two phases of language model inference: context encoding and incremental decoding, as well as different inference scenarios. In batch inference scenario, we process multiple inputs at once and perform incremental decoding steps. In batch inference, we group multiple inputs in batch to perform both context encoding and the subsequent incremental decoding. In the single-context batch sampling scenario, we perform context encoding on a single input to obtain the context KV cache, then perform incremental decoding (with temperature sampling) to obtain potentially different generations.

### 4.1. Motivation

We observe that the memory IO during the incremental decoding phase can be significantly improved due to the fact that the KV corresponding to the context are shared and can be loaded only once. During incremental decoding, the accumulated key tensor (_K_) for a multi-head model is of size _bhmk_ = _bh_(_mc_ + _md_)_k_. The two parts of _K_ correspond to _Kc_ of size _bhmck_ and _Kd_ of size _bhmdk_ where _mc_ is length of the original input and _md_ is the length due to previous incremental decoding steps. Since tensor _Kc_ is the same across all indices in the _b_ axis, we can also represent _Kc_ with a more compact shape 1_hmck_ or simply _hmck_. The query-key attention (Equation 1) is typically performed by accessing different batch indices of _K_ = _Kc_ ⊕ _Kd_ separately, even though all batch indices in _Kc_ correspond to the same attention values. That is, if we “naively” pass the entire tensor to the GEMM/BLAS operators, the incurred memory I/O cost = _bhmk_, meaning that _Kc_ tensor is loaded _b_ times (Figure 2). Since memory loading of _KV_ is the bottleneck for incremental decoding, reducing such IO can bring significant reductions in latency saving.

### 4.2. Formulation

Below outlines the proposed context-aware bifurcated attention for single-context batch sampling. This operation splits any attention in the multi-group family during incremental decoding into two parts: (1) attention associated with KV cache from the single context _⟨q, Kc⟩_ and (2) attention associated with KV cache from prior incremental decoding steps _⟨q, Kd⟩_. That is,

$$
\langle q, K\rangle = \langle q, K_c\rangle \oplus \langle q, K_d\rangle \tag{3}
$$

$$
\langle q, K_c\rangle: \text{einsum}(bgpnk, gmck) \rightarrow bgpnm_c
$$

$$
\langle q, K_d\rangle: \text{einsum}(bgpnk, bgmdk) \rightarrow bgpnm_d
$$

The context part computes attention with _Kc_ that corresponds to any batch index, since they are all identical. Hence, the axis _b_ does not appears in the einsum for _⟨q, Kc⟩_. The result _⟨q, Kc⟩_ and _⟨q, Kd⟩_ are then joined together via concatenation. The weight-value attention _⟨w, V⟩_ is bifurcated similarly, where the weight and value tensors are split along length _m_, and the results are joined back via summation (Eq. 4). We also demonstrate the code for bifurcated attention in Appendix E.3.

$$
\langle w, V\rangle = \langle w_c, V_c\rangle + \langle w_d, V_d\rangle \tag{4}
$$

$$
\langle w_c, V_c\rangle: \text{einsum}(bgpnm_c, gmck) \rightarrow bgpnk = bnd
$$

$$
\langle w_d, V_d\rangle: \text{einsum}(bgpnm_d, bgmdk) \rightarrow bgpnk = bnd
$$

The proposed operations yield the exact same results _⟨w, V⟩_ as the original attention in Equation 1 and 2, but can significantly reduce memory I/O during incremental decoding (proof in Appendix E.1).

### 4.3. Memory IO Complexity

The memory IO complexity corresponding to loading KV changes from

Figure 2: Context-aware bifurcated attention for single-context batch sampling. The figure depicts the incremental decoding step where the batched query _q_ attends with the cached key tensor _K_ where different colors in the _q_ tensor correspond to different batch indices. The key tensor consists of two parts: key cache corresponding to the single context _Kc_ (which was computed during context encoding, as in Figure 1), and the key cache corresponding to previous incremental decoding steps _Kd_. The query-key attention is bifurcated into two parts, _⟨q, Kc⟩_ and _⟨q, Kd⟩_, and joined back via concatenation, resulting in an **identical** results using the **same FLOPs** but with **lower memory IO** (Eq. 3). The weight-value attention is bifurcated similarly, as outlined in Eq. 4.

$$
\text{memory IO w/o bifurcated attention} = gk \cdot bm \tag{5}
$$

$$
= gk \cdot b(m_c + m_d)
$$

$$
\text{memory IO w. bifurcated attention} = gk \cdot (m_c + bm_d) \tag{6}
$$

The new memory IO is more efficient since _mc_ + _bmd_ < _b_(_mc_ + _md_) = _bm_. This resulting efficiency gain is applicable for all values of _g_ and can be as high as _b_-fold in the case where _mc_ >> _md_ (high context length compared to the number of generated tokens). The absolute efficiency gain, however, is more substantially for high _g_ such as in the multi-head attention case with _g_ = _h_. For multi-query (_g_ = 1), the gain can be substantial as well in the case of high _mc_ or _b_.

## 5. Experiments

We first conduct experiments to see how capabilities scale with respect to model size for each attention type in Section 5.1. We find that attention types with higher compression (lower number of attention groups _g_) require model size compensation, _≈_10% for multi-query (_g_ = 1). We use such findings to compare the latency between the multi-head and the larger multi-query models of equal capabilities in Section 5.2. In Section 5.2.2, we focus on the single-context batch sampling scenario where we demonstrate the significant latency reduction of bifurcated attention and revisit the comparison between multi-head and multi-query in light of bifurcated attention. We outline inference details in Appendix C.5.

### 5.1. Comparing Capabilities of Multi-Head, Multi-Query, and Multi-Group Attention

For a given model configuration, a multi-group model with _g_ < _h_ has fewer parameters in comparison to its multi-head counterpart. This reduction is a result of the decreased size of the key and value projection matrices _PK_ and _PV_. Specifically, each tensor in this case has a size of _PK_: _d_ × _gk_, where _k_ is the head dimension. For instance, a 13B multi-head model will correspond to a 11B multi-query model, with all other model configurations fixed (see Appendix D.1 for more details).

To compare the capabilities of different attention mechanisms, one can either scale other model configurations such as the number of layers _ℓ_, the number of heads _h_ in order to make match the total model sizes between different attentions. However, it is often difficult to match the number of parameters exactly. In this work, we compare different attention mechanisms via the loss-vs-size scaling laws. For the setup, we use the model hyperparameters similar to that of GPT-3, where the size ranges from 125M to 13B, with hyperparameters such as _ℓ, h, k_ increasing in tandem. Then, we consider three cases where _g_ = 1 (multi-query), _g_ = _h_ (multi-head) and 1 < _g_ < _h_ (multi-group) where Appendix C.1 and C.2 shows the training and model configuration details. We train all three attention models of each size and plot the validation loss versus model size, shown in Figure 3. Our findings are summarized below.

**Higher number of attention groups _g_ leads to higher expressiveness** The results in Figure 3 shows the validation loss versus model size (log scale). The results indicate that, for the same model size (vertical slice across the plot), multi-head attention _g_ = _h_ achieves the lowest validation loss compared to 1 < _g_ < _h_ (multi-group) and _g_ = 1 (multi-query). This trend holds consistently over three orders of magnitude of model sizes, where the curves corresponding to multi-head, multi-group and multi-query do not cross, implying that the rank of model expressiveness, or relative capabilities per number of parameters, is quite stable. An intuitive explanation is that the lower _g_ corresponds to a lower rank representation of the key and value tensors, which encodes lower representation power of the past context and therefore yields lower capabilities than higher _g_, given the same model size.

**Scaling laws via downstream performance** We use the average scores from two code generation benchmarks, multilingual HumanEval and MBXP (Athiwaratkun et al., 2022), as a proxy for model capabilities in addition to the validation loss. This approach is similar to that of the GPT-4 technical report (OpenAI, 2023) where HumanEval (Python) (Chen et al., 2021) is used to track the performance across multiple magnitudes of compute. In our case, we average across all 13 evaluation languages and two benchmarks to obtain a more stable proxy for capabilities. The result in Figure 3 demonstrates similar trend compared to the validation loss where the pass rate curves indicate the same relative expressiveness for multi-head, multi-group and multi-query attention.

**Matching capabilities by model size compensation** Given the same capabilities (horizontal slice of the plot in Figure 3), the distance between two curves indicates the model size difference that the lower-rank attention needs to compensate in order to match the multi-head model performance. Empirically, we average the distance along the interpolated lines (log scale) and find this to correspond to 1.104 times; that is, a multi-query model can have the same capabilities as the multi-head model if the size is increased by _≈_10% of the multi-head model size. Similarly, the gap is < 10% for multi-group attention. Alternatively, one can argue that a multi-query model of the same size could match a multi-head if the multi-query model is given more compute. However, in the regime where we train language models until or close to convergence and the performance saturates with respect to compute, the difference in capabilities will likely remain. Therefore, the size compensation is likely the most fair approach for comparison.

Figure 3: (Left) The plots of validation loss versus model size demonstrate that the scaling laws curves of different attention mechanisms have different expressiveness or performance efficiency. That is, the capabilities given the same model size depends on _g_ where higher _g_ yields the best capabilities. (Right) We demonstrate a similar trend where we use code generation abilities as a proxy for general capabilities. Here, we average the execution pass rates evaluated on Multi-lingual HumanEval and MBXP benchmarks under 13 programming languages.

### 5.2. Latencies of Capabilities-Equivalent Models

As detailed in Section 5.1, we’ve observed that an increase in the multi-query model’s size is required for it to match the performance of a multi-head model. In this section, we focus on examining the latency trade-offs across diverse scenarios with both multi-query and multi-head models of similar performance capabilities. For these latency experiments, we utilize two models, each with an approximate size of 1 billion: a multi-head model and a multi-query model (detailed information can be found in C.3). The multi-query model chosen for these studies is larger by a multiplicative factor _F_, where _F_ = 1.1.

Figure 4: High-level latency comparison between an MH model and a larger MQ model with comparable capabilities. Overall, there’s an overhead cost for the initial context encoding latency due the additional compute with the larger MQ model size. For low context and batch size, the per step latency of MQ is also slightly higher to start due to the memory IO required for larger model size, but does not change much as context length _m_ or batch size _b_ grow, as supposed to the multi-head case where the per step latency can grow more rapidly with respect to _m_ and _b_.

Overall, there is some overhead cost of using multi-query attention due to the larger size (see Figure 4 and Appendix D.3.1 and D.3.2 for analysis). That is, context encoding latency of the multi-query model will be slightly larger, as well as the low-context and low-batch incremental decoding scenario. However, multi-query can have significantly lower latency compared to multi-head in the scenario with high number of decoding steps which makes the incremental decoding phase being latency-dominating, and high context or batch size which heavily impacts the memory IO of incremental decoding. We outline three different inference scenarios below.

### 5.2.1. SINGLE CONTEXT SCENARIO

In the single batch inference scenario, the multi-query/group attention can achieve lower latency when the context length and the number of generated tokens are high, as demonstrated in Figure 5. Different implementations that are more efficient in loading KV cache (such as lower-level kernel that can avoid duplicated IO) can cause the overall curves of MH to be flatter. However, the overall trend still remains where given sufficiently high context _m_, MQ will begin to be faster than MH.

Figure 5: Incremental decoding (per step) latency and the context encoding latency, as a function of input context length. In this plot, we compare an multi-head model and an multi-query model of comparable capabilities, whose size is slightly larger. **(Leftmost: Per-step incremental decoding latency)** For low context length such as _m <_ 2500, due to the larger size of the MQ model, the inference latency is higher. However, the growth with respect to context length of the MQ model is much lower (almost flat), resulting in lower per step latency when the context length is high. **(Second: Context encoding latency)** The context encoding latency depends on the FLOPs where the MH and MQ are quite similar. Note that the MQ model is slightly larger, and therefore corresponds to a steeper curve. **(Third, Fourth): Total latency for 15 or 256 generated steps** The two plots illustrates the total latency, which is the sum of context encoding and the the number of steps times incremental decoding latency. The benefits of MQ model becomes clear in the case of high decoding steps (256) whereas in the case of 15 generated tokens, the total latency of MQ can still be slightly higher than MH.

### 5.2.2. SINGLE-CONTEXT BATCH SAMPLING

In this scenario, we are given a single context and generates multiple completions based on temperature sampling. In this case, the context encoding is independent of the batch size _b_ since it is performed on the single context and broadcasted for other batch indices (Figure 1). In contrast to the batch inference scenario, this is a more practical online inference scenario since we are not bottlenecked by the context encoding step. Our proposed context-aware bifurcated attention is exactly applicable for such scenario where in this section we demonstrate the results in conjunction with both multi-head and multi-query.

**Multi-head benefits significantly from bifurcated attention** Figure 6a demonstrates the per step latency results for a multi-head model. For instance, with batch size 8, the per step latency without bifurcated attention grows rapidly with context length, from _≈_10 ms to _≈_100 ms at context length 10000. However, with bifurcated attention, the latency remains relatively flat with respect to context length. In practice, bifurcated attention also reduces memory consumption at high batch size and context lengths without encountering out-of-memory error as early as without bifurcated attention.

Figure 6: Context-aware bifurcated attention with multi-head attention (a) and multi-query attention (b). The bifurcated attention loads the KV cache in a context-aware manner, resulting in significantly lower latency for sampling under high batch sizes. For instance, in the case of multi-head attention with batch size 128 and context length 10,000, bifurcated attention results in _≈_4× lower the incremental decoding latency. Additionally, growth with respect to context length is relatively flat with bifurcated attention. With multi-query attention, bifurcated attention permits us to use batch sizes as high as 256 or 512 with lower latency than in the multi-head scenario.

**Bifurcated attention + multi-head rivals multi-query** Figure 7 shows the comparison between MH and MQ with and without bifurcated attention. Without bifurcated attention, MQ is clearly much more inference efficient. However, with bifurcated attention, MQ and MH under moderate batch size scenarios (up to 64) seems comparable, where multi-head is even has lower latency. The results indicate that, given an existing MH model, we can support batch sampling scenarios using bifurcated attention without the need of a multi-query model (which requires training a new model, or at least continuous training) (Ainslie et al., 2023). With a more inference-intensive scenarios, including batch inference scenario where the bifurcated attention is not applicable, switching to multi-query can be worth the effort.

**Bifurcated attention with multi-query enables more extreme batch size and context lengths** Multi-query has overall _h_ times lower memory IO and can already reduce latency for some inference scenarios. With bifurcated attention, the supported context lengths and batch sizes can become much more extreme, as demonstrated in Figure 6b.

Figure 7: Latency comparison between multi-head and a larger multi-query model of equal capabilities. Without bifurcated attention, MQ is clearly much more inference efficient. However, with bifurcated attention, MH can have better latency than MQ in moderate scenario (up to batch size 64 in this case) where MQ can handle more extreme scenarios better than MH.

### 5.3. Compatibility with Torch-Compile

Bifurcated attention can be implemented with 4 einsum calls in native PyTorch, making it compatible with Torch-Compile. With Torch Compile, we can take advantage of kernel-fusion and concurrency to improve the latency of the model. To demonstrate this, we implement bifurcated attention on top of GPTFast (PyTorch, 2023)<sup>3</sup>.

> <sup>3</sup>Link to our code: https://github.com/bifurcated-attn-icml2024/gpt-fast-parallel-sampling

We experiment on a 7B parameter model, with a hidden dimension of 4096 that is 32 layers deep and has 32 heads, as shown in Table 1. We observe that the overall latency imporvements fwith large-batch sampling with respect to standard SDPA attention remains consistent even when we compile the model.

Table 1: Per-token latency (ms) of a 7B multi-head model on GPT-Fast with and without Torch Compilation compared to a model using Torch’s standard SDPA kernel.

| Context | BS | SDPA (without Compile) | Bifurcated (without Compile) | SDPA (Compiled) | Bifurcated (Compiled) |
|---|---|---|---|---|---|
| 8k | 1 | 26.40 | 30.39 | 8.78 | 8.64 |
| 8k | 2 | 28.71 | 31.37 | 10.51 | 11.77 |
| 8k | 4 | 43.36 | 31.44 | 13.23 | 12.03 |
| 8k | 8 | 72.71 | 33.72 | 17.33 | 12.36 |
| 8k | 16 | 132.89 | 31.71 | 26.19 | 12.60 |
| 16k | 1 | 30.13 | 30.66 | 13.06 | 12.16 |
| 16k | 2 | 44.74 | 32.62 | 15.35 | 17.17 |
| 16k | 4 | 73.62 | 33.44 | 20.65 | 17.33 |
| 16k | 8 | 132.29 | 34.67 | 32.06 | 18.07 |
| 16k | 16 | 251.47 | 36.78 | OOM | 18.46 |
| 32k | 1 | 44.94 | 39.97 | 19.80 | 20.90 |
| 32k | 2 | 69.22 | 48.61 | OOM | 29.34 |
| 32k | 4 | OOM | 49.77 | - | 29.73 |
| 32k | 8 | - | 51.31 | - | 30.30 |
| 32k | 16 | - | 54.92 | - | 30.66 |

### 5.4. Applications

Efficient large-scale sampling is particularly useful for downstream applications that require multiple generations but has latency constraints, e.g., AI code assistants. In this case, bifurcated attention enables generating more candidates by using larger batch size without incurring much additional latency. To verify our point, we empirically evaluate CodeGen-16B-mono (Nijkamp et al., 2022) and StarCoder (15.5B) (Li et al., 2023) on MBPP dataset (Austin et al., 2021), and plot pass rates with respect to latency in Figure 8, where we also indicate the batch size _n_. We consider two accuracy measurements: (1) _pass@n_ corresponds to the oracle scenario, where we evaluate all the generated samples and check if any of them is correct; (2) _pass@top3_, where we are only allowed to evaluate three examples no matter how many we generate. In the top-3 case, we deduplicate the _n_ samples, and rank by their mean log probability scores (Chen et al., 2021) to determine three candidates. All experiments use nucleus sampling with _p_ = 0.95 (Holtzman et al., 2020) and temperature 0.8. The results show much sharper improvement in either metrics relative to additional latency. This approach opens up avenues for performance improvement given a fixed budget of latency.

Figure 8: Bifurcated attention improves accuracy by enabling more generated samples over a fixed latency budget, applicable for both multi-head attention (CodeGen) and multi-query attention (StarCoder). Given the _n_ samples, pass@n reflects the execution pass rate of the best sample among _n_, shown in (a) and (c). Filtering _n_ samples with mean log probability ranking yields a subset of best three samples, reflected by pass@top3 in (b) and (d). The increased number of samples within the same latency budget results in increased performance via either pass@n or pass@top-k.

Many reasoning algorithms such as self-consistency Chain-of-thought (SC-COT) (Wang et al., 2023) and Tree-of-thought (ToT) (Yao et al., 2023) depend on sampling multiple outputs with shared prefix, where bifurcated attention will enable higher accuracy under same costs.

## 6. Conclusion

Bifurcated attention provides a complementary approach to the existing inference acceleration methods, with a particular focus on minimizing the memory IO of the incremental decoding, thereby enhancing inference efficiency. Our work helps support demanding inference scenarios due to larger context during incremental decoding, which are emerging from, e.g., more complex applications that requires long context such as complex reasoning, planning, or retrieval augmented generations.

## Impact Statement

Bifurcated attention is an approach that can significantly reduce the latency and associated costs involved in deploying large language models (LLMs). A key advantage of this technique is its potential to lower the carbon emissions associated with LLM inference. While reducing deployment costs could potentially lead to broader adoption of LLMs, the societal impact of such increased usage remains difficult to predict with certainty. Nonetheless, bifurcated attention presents an opportunity to make LLM deployment more efficient and environmentally friendly, although the broader implications warrant careful consideration.

## References

- W. U. Ahmad, S. Chakraborty, B. Ray, and K.-W. Chang. Unified pre-training for program understanding and generation. _arXiv preprint arXiv:2103.06333_, 2021.

- J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebrón, and S. Sanghai. GQA: training generalized multi-query transformer models from multi-head checkpoints. _CoRR_, abs/2305.13245, 2023. doi: 10.48550/arXiv.2305.13245. URL https://doi.org/10.48550/arXiv.2305.13245.

- L. B. Allal, R. Li, D. Kocetkov, C. Mou, C. Akiki, C. M. Ferrandis, N. Muennighoff, M. Mishra, A. Gu, M. Dey, et al. Santacoder: don’t reach for the stars! _arXiv preprint arXiv:2301.03988_, 2023.

- Amazon. Amazon code whisperer. https://aws.amazon.com/codewhisperer/.

- B. Athiwaratkun, S. K. Gouda, Z. Wang, X. Li, Y. Tian, M. Tan, W. U. Ahmad, S. Wang, Q. Sun, M. Shang, S. K. Gonugondla, H. Ding, V. Kumar, N. Fulton, A. Farahani, S. Jain, R. Giaquinto, H. Qian, M. K. Ramanathan, R. Nallapati, B. Ray, P. Bhatia, S. Sengupta, D. Roth, and B. Xiang. Multi-lingual evaluation of code generation models. _CoRR_, abs/2210.14868, 2022. doi: 10.48550/arXiv.2210.14868. URL https://doi.org/10.48550/arXiv.2210.14868.

- J. Austin, A. Odena, M. I. Nye, M. Bosma, H. Michalewski, D. Dohan, E. Jiang, C. J. Cai, M. Terry, Q. V. Le, and C. Sutton. Program synthesis with large language models. _CoRR_, abs/2108.07732, 2021. URL https://arxiv.org/abs/2108.07732.

- I. Beltagy, M. E. Peters, and A. Cohan. Longformer: The long-document transformer. _arXiv preprint arXiv:2004.05150_, 2020.

- T. B. Brown, B. Mann, N. Ryder, M. Subbiah, J. Kaplan, P. Dhariwal, A. Neelakantan, P. Shyam, G. Sastry, A. Askell, S. Agarwal, A. Herbert-Voss, G. Krueger, T. Henighan, R. Child, A. Ramesh, D. M. Ziegler, J. Wu, C. Winter, C. Hesse, M. Chen, E. Sigler, M. Litwin, S. Gray, B. Chess, J. Clark, C. Berner, S. McCandlish, A. Radford, I. Sutskever, and D. Amodei. Language models are few-shot learners. _CoRR_, abs/2005.14165, 2020. URL https://arxiv.org/abs/2005.14165.

- A. Bulatov, Y. Kuratov, and M. S. Burtsev. Scaling transformer to 1m tokens and beyond with rmt. _arXiv preprint arXiv:2304.11062_, 2023.

- T. Cai, Y. Li, Z. Geng, H. Peng, J. D. Lee, D. Chen, and T. Dao. Medusa: Simple llm inference acceleration framework with multiple decoding heads, 2024.

- C. Chen, S. Borgeaud, G. Irving, J. Lespiau, L. Sifre, and J. Jumper. Accelerating large language model decoding with speculative sampling. _CoRR_, abs/2302.01318, 2023. doi: 10.48550/arXiv.2302.01318. URL https://doi.org/10.48550/arXiv.2302.01318.

- M. Chen, J. Tworek, H. Jun, Q. Yuan, H. P. de Oliveira Pinto, J. Kaplan, H. Edwards, Y. Burda, N. Joseph, G. Brockman, A. Ray, R. Puri, G. Krueger, M. Petrov, H. Khlaaf, G. Sastry, P. Mishkin, B. Chan, S. Gray, N. Ryder, M. Pavlov, A. Power, L. Kaiser, M. Bavarian, C. Winter, P. Tillet, F. P. Such, D. Cummings, M. Plappert, F. Chantzis, E. Barnes, A. Herbert-Voss, W. H. Guss, A. Nichol, A. Paino, N. Tezak, J. Tang, I. Babuschkin, S. Balaji, S. Jain, W. Saunders, C. Hesse, A. N. Carr, J. Leike, J. Achiam, V. Misra, E. Morikawa, A. Radford, M. Knight, M. Brundage, M. Murati, K. Mayer, P. Welinder, B. McGrew, D. Amodei, S. McCandlish, I. Sutskever, and W. Zaremba. Evaluating large language models trained on code. _CoRR_, abs/2107.03374, 2021. URL https://arxiv.org/abs/2107.03374.

- R. Child, S. Gray, A. Radford, and I. Sutskever. Generating long sequences with sparse transformers. _URL https://openai.com/blog/sparse-transformers_, 2019.

- J. Choquette, W. Gandhi, O. Giroux, N. Stam, and R. Krashinsky. Nvidia a100 tensor core gpu: Performance and innovation. _IEEE Micro_, 41(2):29–35, 2021.

- A. Chowdhery, S. Narang, J. Devlin, M. Bosma, G. Mishra, A. Roberts, P. Barham, H. W. Chung, C. Sutton, S. Gehrmann, P. Schuh, K. Shi, S. Tsvyashchenko, J. Maynez, A. Rao, P. Barnes, Y. Tay, N. Shazeer, V. Prabhakaran, E. Reif, N. Du, B. Hutchinson, R. Pope, J. Bradbury, J. Austin, M. Isard, G. Gur-Ari, P. Yin, T. Duke, A. Levskaya, S. Ghemawat, S. Dev, H. Michalewski, X. Garcia, V. Misra, K. Robinson, L. Fedus, D. Zhou, D. Ippolito, D. Luan, H. Lim, B. Zoph, A. Spiridonov, R. Sepassi, D. Dohan, S. Agrawal, M. Omernick, A. M. Dai, T. S. Pillai, M. Pellat, A. Lewkowycz, E. Moreira, R. Child, O. Polozov, K. Lee, Z. Zhou, X. Wang, B. Saeta, M. Diaz, O. Firat, M. Catasta, J. Wei, K. Meier-Hellstern, D. Eck, J. Dean, S. Petrov, and N. Fiedel. Palm: Scaling language modeling with pathways. _CoRR_, abs/2204.02311, 2022. doi: 10.48550/arXiv.2204.02311. URL https://doi.org/10.48550/arXiv.2204.02311.

- M. R. Costa-jussà, J. Cross, O. Çelebi, M. Elbayad, K. Heafield, K. Heffernan, E. Kalbassi, J. Lam, D. Licht, J. Maillard, et al. No language left behind: Scaling human-centered machine translation. _arXiv preprint arXiv:2207.04672_, 2022.

- T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Ré. Flashattention: Fast and memory-efficient exact attention with io-awareness. In _NeurIPS_, 2022.

- S. Dathathri, A. Madotto, J. Lan, J. Hung, E. Frank, P. Molino, J. Yosinski, and R. Liu. Plug and play language models: A simple approach to controlled text generation. _arXiv preprint arXiv:1912.02164_, 2019.

- T. Dettmers, M. Lewis, Y. Belkada, and L. Zettlemoyer. Llm.int8(): 8-bit matrix multiplication for transformers at scale. _CoRR_, abs/2208.07339, 2022. doi: 10.48550/arXiv.2208.07339. URL https://doi.org/10.48550/arXiv.2208.07339.

- A. Farhad, A. Arkady, B. Magdalena, B. Ondˇrej, C. Rajen, C. Vishrav, M. R. Costa-jussa, E.-B. Cristina, F. Angela, F. Christian, et al. Findings of the 2021 conference on machine translation (wmt21). In _Proceedings of the Sixth Conference on Machine Translation_, pages 1–88. Association for Computational Linguistics, 2021.

- E. Frantar, S. Ashkboos, T. Hoefler, and D. Alistarh. Gptq: Accurate post-training quantization for generative pre-trained transformers. _arXiv preprint arXiv:2210.17323_, 2022.

- D. Fried, A. Aghajanyan, J. Lin, S. Wang, E. Wallace, F. Shi, R. Zhong, W.-t. Yih, L. Zettlemoyer, and M. Lewis. Incoder: A generative model for code infilling and synthesis. _arXiv preprint arXiv:2204.05999_, 2022.

- Y. Fu, P. Bailis, I. Stoica, and H. Zhang. Breaking the sequential dependency of llm inference using lookahead decoding, November 2023. URL https://lmsys.org/blog/2023-11-21-lookahead-decoding/.

- S. Gehman, S. Gururangan, M. Sap, Y. Choi, and N. A. Smith. Realtoxicityprompts: Evaluating neural toxic degeneration in language models. _arXiv preprint arXiv:2009.11462_, 2020.

- Google. Bard. https://blog.google/technology/ai/try-bard/.

- K. Guu, K. Lee, Z. Tung, P. Pasupat, and M. Chang. Retrieval augmented language model pre-training. In _International conference on machine learning_, pages 3929–3938. PMLR, 2020.

- J. Hoffmann, S. Borgeaud, A. Mensch, E. Buchatskaya, T. Cai, E. Rutherford, D. d. L. Casas, L. A. Hendricks, J. Welbl, A. Clark, et al. Training compute-optimal large language models. _arXiv preprint arXiv:2203.15556_, 2022.

- A. Holtzman, J. Buys, L. Du, M. Forbes, and Y. Choi. The curious case of neural text degeneration. In _8th International Conference on Learning Representations, ICLR 2020, Addis Ababa, Ethiopia, April 26-30, 2020_. OpenReview.net, 2020. URL https://openreview.net/forum?id=rygGQyrFvH.

- G. Izacard, P. Lewis, M. Lomeli, L. Hosseini, F. Petroni, T. Schick, J. Dwivedi-Yu, A. Joulin, S. Riedel, and E. Grave. Atlas: Few-shot learning with retrieval augmented language models. _arXiv preprint arXiv_, 2208, 2022.

- Z. Jia, M. Maggioni, B. Staiger, and D. P. Scarpazza. Dissecting the NVIDIA volta GPU architecture via microbenchmarking. _CoRR_, abs/1804.06826, 2018. URL http://arxiv.org/abs/1804.06826.

- J. Juravsky, B. Brown, R. Ehrlich, D. Y. Fu, C. Ré, and A. Mirhoseini. Hydragen: High-throughput llm inference with shared prefixes, 2024.

- D. Kalamkar, D. Mudigere, N. Mellempudi, D. Das, K. Banerjee, S. Avancha, D. T. Vooturi, N. Jammalamadaka, J. Huang, H. Yuen, et al. A study of bfloat16 for deep learning training. _arXiv preprint arXiv:1905.12322_, 2019.

- J. Kaplan, S. McCandlish, T. Henighan, T. B. Brown, B. Chess, R. Child, S. Gray, A. Radford, J. Wu, and D. Amodei. Scaling laws for neural language models. _CoRR_, abs/2001.08361, 2020. URL https://arxiv.org/abs/2001.08361.

- D. P. Kingma and J. Ba. Adam: A method for stochastic optimization. _arXiv preprint arXiv:1412.6980_, 2014.

- A. Kuzmin, M. Van Baalen, Y. Ren, M. Nagel, J. Peters, and T. Blankevoort. Fp8 quantization: The power of the exponent. _arXiv preprint arXiv:2208.09225_, 2022.

- W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica. Efficient memory management for large language model serving with pagedattention, 2023.

- H. Le, Y. Wang, A. D. Gotmare, S. Savarese, and S. C. H. Hoi. Coderl: Mastering code generation through pretrained models and deep reinforcement learning. _Advances in Neural Information Processing Systems_, 35:21314–21328, 2022.

- Y. Leviathan, M. Kalman, and Y. Matias. Fast inference from transformers via speculative decoding. _CoRR_, abs/2211.17192, 2022. doi: 10.48550/arXiv.2211.17192. URL https://doi.org/10.48550/arXiv.2211.17192.

- R. Li, L. B. Allal, Y. Zi, N. Muennighoff, D. Kocetkov, C. Mou, M. Marone, C. Akiki, J. Li, J. Chim, et al. Starcoder: may the source be with you! _arXiv preprint arXiv:2305.06161_, 2023.

- Y. Li, D. Choi, J. Chung, N. Kushman, J. Schrittwieser, R. Leblond, T. Eccles, J. Keeling, F. Gimeno, A. Dal Lago, et al. Competition-level code generation with alphacode. _Science_, 378(6624):1092–1097, 2022.

- Y. Li, F. Wei, C. Zhang, and H. Zhang. Eagle: Speculative sampling requires rethinking feature uncertainty, 2024.

- Z. Lin and M. Riedl. Plug-and-blend: A framework for controllable story generation with blended control codes. _arXiv preprint arXiv:2104.04039_, 2021.

- I. Loshchilov and F. Hutter. Decoupled weight decay regularization. _arXiv preprint arXiv:1711.05101_, 2017.

- A. Madaan, A. Shypula, U. Alon, M. Hashemi, P. Ranganathan, Y. Yang, G. Neubig, and A. Yazdanbakhsh. Learning performance-improving code edits. _arXiv preprint arXiv:2302.07867_, 2023.

- J. Menick, M. Trebacz, V. Mikulik, J. Aslanides, F. Song, M. Chadwick, M. Glaese, S. Young, L. Campbell-Gillingham, G. Irving, et al. Teaching language models to support answers with verified quotes. _arXiv preprint arXiv:2203.11147_, 2022.

- X. Miao, G. Oliaro, Z. Zhang, X. Cheng, Z. Wang, R. Y. Y. Wong, Z. Chen, D. Arfeen, R. Abhyankar, and Z. Jia. Specinfer: Accelerating generative LLM serving with speculative inference and token tree verification. _CoRR_, abs/2305.09781, 2023. doi: 10.48550/ARXIV.2305.09781. URL https://doi.org/10.48550/arXiv.2305.09781.

- Microsoft. Github copilot. https://github.com/features/copilot.

- P. Mirowski, K. W. Mathewson, J. Pittman, and R. Evans. Co-writing screenplays and theatre scripts with language models: Evaluation by industry professionals. In _Proceedings of the 2023 CHI Conference on Human Factors in Computing Systems_, pages 1–34, 2023.

- M. Nadeem, A. Bethke, and S. Reddy. Stereoset: Measuring stereotypical bias in pretrained language models. _arXiv preprint arXiv:2004.09456_, 2020.

- R. Nakano, J. Hilton, S. Balaji, J. Wu, L. Ouyang, C. Kim, C. Hesse, S. Jain, V. Kosaraju, W. Saunders, et al. Webgpt: Browser-assisted question-answering with human feedback. _arXiv preprint arXiv:2112.09332_, 2021.

- E. Nijkamp, B. Pang, H. Hayashi, L. Tu, H. Wang, Y. Zhou, S. Savarese, and C. Xiong. Codegen: An open large language model for code with multi-turn program synthesis. _arXiv preprint arXiv:2203.13474_, 2022.

- E. Nijkamp, H. Hayashi, C. Xiong, S. Savarese, and Y. Zhou. Codegen2: Lessons for training llms on programming and natural languages. _arXiv preprint arXiv:2305.02309_, 2023.

- NVIDIA. Fastertransformer. https://github.com/NVIDIA/FasterTransformer.

- OpenAI. GPT-4 technical report. _CoRR_, abs/2303.08774, 2023. doi: 10.48550/arXiv.2303.08774. URL https://doi.org/10.48550/arXiv.2303.08774.

- A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga, A. Desmaison, A. Köpf, E. Z. Yang, Z. DeVito, M. Raison, A. Tejani, S. Chilamkurthy, B. Steiner, L. Fang, J. Bai, and S. Chintala. Pytorch: An imperative style, high-performance deep learning library. In H. M. Wallach, H. Larochelle, A. Beygelzimer, F. d’Alché-Buc, E. B. Fox, and R. Garnett, editors, _Advances in Neural Information Processing Systems 32: Annual Conference on Neural Information Processing Systems 2019, NeurIPS 2019, December 8-14, 2019, Vancouver, BC, Canada_, pages 8024–8035, 2019. URL https://proceedings.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html.

- H. Pearce, B. Ahmad, B. Tan, B. Dolan-Gavitt, and R. Karri. Asleep at the keyboard? assessing the security of github copilot’s code contributions. In _2022 IEEE Symposium on Security and Privacy (SP)_, pages 754–768. IEEE, 2022.

- R. Pope, S. Douglas, A. Chowdhery, J. Devlin, J. Bradbury, A. Levskaya, J. Heek, K. Xiao, S. Agrawal, and J. Dean. Efficiently scaling transformer inference. _CoRR_, abs/2211.05102, 2022. doi: 10.48550/arXiv.2211.05102. URL https://doi.org/10.48550/arXiv.2211.05102.

- T. PyTorch. Accelerating generative AI with PyTorch II: GPT, Fast, 2023. URL https://pytorch.org/blog/accelerating-generative-ai-2/.

- J. Rasley, S. Rajbhandari, O. Ruwase, and Y. He. Deepspeed: System optimizations enable training deep learning models with over 100 billion parameters. In _Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining_, pages 3505–3506, 2020.

- B. Roziere, M.-A. Lachaux, L. Chanussot, and G. Lample. Unsupervised translation of programming languages. _Advances in Neural Information Processing Systems_, 33:20601–20611, 2020.

- T. Schick, J. Dwivedi-Yu, R. Dessì, R. Raileanu, M. Lomeli, L. Zettlemoyer, N. Cancedda, and T. Scialom. Toolformer: Language models can teach themselves to use tools. _arXiv preprint arXiv:2302.04761_, 2023.

- N. Shazeer. Fast transformer decoding: One write-head is all you need. _CoRR_, abs/1911.02150, 2019. URL http://arxiv.org/abs/1911.02150.

- M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper, and B. Catanzaro. Megatron-lm: Training multi-billion parameter language models using model parallelism. _arXiv preprint arXiv:1909.08053_, 2019.

- M. N. Team. Introducing mpt-7b: A new standard for open-source, commercially usable llms, 2023. URL www.mosaicml.com/blog/mpt-7b.

- H. Touvron, T. Lavril, G. Izacard, X. Martinet, M. Lachaux, T. Lacroix, B. Rozière, N. Goyal, E. Hambro, F. Azhar, A. Rodriguez, A. Joulin, E. Grave, and G. Lample. Llama: Open and efficient foundation language models. _CoRR_, abs/2302.13971, 2023. doi: 10.48550/arXiv.2302.13971. URL https://doi.org/10.48550/arXiv.2302.13971.

- C. Tran, S. Bhosale, J. Cross, P. Koehn, S. Edunov, and A. Fan. Facebook ai wmt21 news translation task submission. _arXiv preprint arXiv:2108.03265_, 2021.

- A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin. Attention is all you need. In I. Guyon, U. von Luxburg, S. Bengio, H. M. Wallach, R. Fergus, S. V. N. Vishwanathan, and R. Garnett, editors, _Advances in Neural Information Processing Systems 30: Annual Conference on Neural Information Processing Systems 2017, December 4-9, 2017, Long Beach, CA, USA_, pages 5998–6008, 2017. URL https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html.

- S. Wang, B. Z. Li, M. Khabsa, H. Fang, and H. Ma. Linformer: Self-attention with linear complexity. _arXiv preprint arXiv:2006.04768_, 2020.

- X. Wang, J. Wei, D. Schuurmans, Q. Le, E. Chi, S. Narang, A. Chowdhery, and D. Zhou. Self-consistency improves chain of thought reasoning in language models, 2023.

- X. Wei, S. K. Gonugondla, W. U. Ahmad, S. Wang, B. Ray, H. Qian, X. Li, V. Kumar, Z. Wang, Y. Tian, Q. Sun, B. Athiwaratkun, M. Shang, M. K. Ramanathan, P. Bhatia, and B. Xiang. Greener yet powerful: Taming large code generation models with quantization. _CoRR_, abs/2303.05378, 2023. doi: 10.48550/arXiv.2303.05378. URL https://doi.org/10.48550/arXiv.2303.05378.

- T. Wolf, L. Debut, V. Sanh, J. Chaumond, C. Delangue, A. Moi, P. Cistac, T. Rault, R. Louf, M. Funtowicz, et al. Huggingface’s transformers: State-of-the-art natural language processing. _arXiv preprint arXiv:1910.03771_, 2019.

- G. Xiao, J. Lin, M. Seznec, J. Demouth, and S. Han. Smoothquant: Accurate and efficient post-training quantization for large language models. _arXiv preprint arXiv:2211.10438_, 2022.

- S. Yao, D. Yu, J. Zhao, I. Shafran, T. L. Griffiths, Y. Cao, and K. Narasimhan. Tree of thoughts: Deliberate problem solving with large language models, 2023.

- Z. Yao, R. Y. Aminabadi, M. Zhang, X. Wu, C. Li, and Y. He. Zeroquant: Efficient and affordable post-training quantization for large-scale transformers. In _NeurIPS_, 2022.

- K. Yee, N. Ng, Y. N. Dauphin, and M. Auli. Simple and effective noisy channel modeling for neural machine translation. _arXiv preprint arXiv:1908.05731_, 2019.

- A. Yuan, A. Coenen, E. Reif, and D. Ippolito. Wordcraft: story writing with large language models. In _27th International Conference on Intelligent User Interfaces_, pages 841–852, 2022.

- M. Zaheer, G. Guruganesh, K. A. Dubey, J. Ainslie, C. Alberti, S. Ontañón, P. Pham, A. Ravula, Q. Wang, L. Yang, and A. Ahmed. Big bird: Transformers for longer sequences. In H. Larochelle, M. Ranzato, R. Hadsell, M. Balcan, and H. Lin, editors, _Advances in Neural Information Processing Systems 33: Annual Conference on Neural Information Processing Systems 2020, NeurIPS 2020, December 6-12, 2020, virtual_, 2020. URL https://proceedings.neurips.cc/paper/2020/hash/c8512d142a2d849725f31a9a7a361ab9-Abstract.html.

- C. Zhen, Y. Shang, X. Liu, Y. Li, Y. Chen, and D. Zhang. A survey on knowledge-enhanced pre-trained language models. _arXiv preprint arXiv:2212.13428_, 2022.

## A. FAQs

1. **Q**: If we already have an MQ model that seems to be quite efficient at large batch sampling, is bifurcated attention necessary?

   **A**: The proposed context-aware bifurcated attention is an exact computation that provides a different way to perform attention, so one can use it "for free" without a performance tradeoff. Due to the reduced memory I/O, it enables more extreme cases of batch sampling, such as a larger batch, even for long contexts.

2. **Q**: How applicable is multi-query for single-batch inference without high batch sampling?

   **A**: If the context is long and the number of generated tokens is high, then the benefits of multi-query are clear. Please see Section 5.2.1.

3. **Q**: Is bifurcated attention applicable for the case where we process different inputs in a batch?

   **A**: No. In that case, if we need a solution to reduce memory I/O during incremental decoding, then multi-query attention can be appealing, especially in scenarios with a high number of generated tokens where the incremental decoding phase dominates the overall latency. This is because there is an overhead to multi-query due to the context encoding phase, as outlined in the main paper.

4. **Q**: Any caveats to using bifurcated attention?

   **A**: For small workloads (low context length and batch size), due to the fact that we split the attention into two parts, there can be less parallelization of the GEMM kernels, which could lead to higher latency, especially for MQ models. However, one can get the best of both worlds given any model by triggering bifurcated attention under high workload scenarios and using normal attention otherwise. With such a workload-based switch, bifurcated attention is guaranteed to provide better latency and efficiency.

5. **Q**: How does model quantization (or lower precision arithmetic) affect the findings?

   **A**: There are two regimes for quantization: model weight quantization and attention quantization. To date, most quantization only focuses on the weight since the attention computation is precision-sensitive and quantization has not proved to be viable.

   Model quantization can make incremental decoding faster due to lower memory I/O of the model itself, since the effective model size in memory is smaller. This shifts the latency curve downward for all context lengths or batch sizes. The overall conclusion for the bifurcated and multi-query attention remains the same, however, since the improvement proposed in the paper is on the attention component, which is orthogonal to the model weight.

   If attention quantization is viable in the future, the lower memory on the attention tensor will effectively reduce the memory I/O for KV cache by a factor of 2 in the case of int8 quantization (compared to fp16 or bf16) or a factor of 4 in the case of int4. Overall, this will flatten the latency growth with respect to batch size or context length. The overall comparative complexity (a) with or without bifurcated attention or (b) multi-head vs. multi-query remains the same.

6. **Q**: Does the conclusion depend on the inference implementation or different hardware?

   **A**: Different inference platforms, such as FasterTransformers (GPUs) or PaLM inference (TPUs), can yield different latency numbers. However, the relative I/O complexity among different attention mechanisms does not change, resulting in similar relative trends among different attention mechanisms. That being said, it is possible that more efficient implementations or more performant chip/system configurations, including different tensor parallelism degrees, can result in different slopes for the latency growth with respect to context length and batch size. In that case, the trade-off points in terms of context length or batch size can be different. The comparative complexity remains the same based on the analysis.

7. **Q**: How does bifurcated attention differ from using attention mask for sampling as in done in SpecInfer (Miao et al., 2023)?

   **A**: The attention mask approach can have a different FLOP usage compared to the original attention. We can consider a scenario where the attention mask corresponds to sampling with batch _b_ and incremental decoding length _ℓ_, with the original context of length _m_. The attention FLOPs are _O_(_mbℓ_ + _b_<sup>2</sup>_ℓ_<sup>2</sup>). In contrast, the original FLOPs is _O_(_mbℓ_). If _bℓ_ is sufficiently large, then the FLOPs via attention mask can be much higher. However, for the purpose of speculative decoding where the number of draft tokens is small, this additional FLOPs can be negligible.

## B. Related Work

### B.1. Applications of Single-Context Batch Sampling

The observed latency reduction we achieve can have a profound impact on many applications. Some of these applications include:

- Code Generation: In software development, AI-assisted code generation can benefit greatly from reduced latency, especially when generating multiple code snippets or suggestions for a given context. This can lead to a more responsive and efficient user experience for developers using AI-powered Integrated Development Environments (IDEs) or code completion tools (Nijkamp et al., 2023; 2022; Chen et al., 2021; Le et al., 2022; Fried et al., 2022; Li et al., 2022; Allal et al., 2023; Li et al., 2023; Ahmad et al., 2021).

- Machine Translation: In situations where multiple translations are needed for a single input, such as generating translations with varying degrees of formality or generating translations for different dialects, the context-aware bifurcated attention can provide more efficient computation, resulting in faster and more scalable machine translation services (Costa-jussà et al., 2022; Farhad et al., 2021; Tran et al., 2021; Yee et al., 2019).

- Chatbots and Conversational AI: Conversational agents often need to generate multiple responses to handle different interpretations of a user’s input or to provide multiple suggestions. The reduced latency offered by the proposed method can significantly improve the responsiveness of chatbots, leading to a more natural and fluid conversation with users (Google).

- Creative Content Generation: In applications like poetry, story, or advertisement generation, the ability to generate multiple variations for a given prompt is crucial. The proposed method enables more efficient generation of diverse content, making it more feasible for real-time or large-scale applications (Lin and Riedl, 2021; Mirowski et al., 2023; Team, 2023; Yuan et al., 2022).

- Reasoning: using Self-consistency Chain-of-Thought (CoT-SC) (Wang et al., 2023) and Tree-of-Thought (ToT) (Yao et al., 2023) requires the model to sample multiple outputs with a shared prefix. Bifurcated attention will enable larger number of reasoning paths in SC-COT and larger trees in ToT at the same cost of inference.

- Data Augmentation: In the context of data augmentation for machine learning, generating multiple alternative examples for a given input can help improve model robustness and generalization. With the reduced latency provided by context-aware bifurcated attention, the process of generating augmented data can be made faster, enabling more efficient use of computational resources during training.

- General Large Scale Evaluation: In addition to the aforementioned use-cases there are many niche use-cases where LLM and other open-ended generation models are explored for toxicity (Dathathri et al., 2019; Gehman et al., 2020; Nadeem et al., 2020), detection of vulnerable code in generations (Pearce et al., 2022), performance improving code edit generation (Madaan et al., 2023), programming language translations (Roziere et al., 2020) and many others. In all of these scenarios many generations per each prompt are gathered for a deeper understanding of the models, bifurcated attention can drastically speed up the generation process in such cases.

In conclusion, the proposed context-aware bifurcated attention method can significantly reduce memory I/O cost and improve latency in various applications, leading to increased efficiency and scalability. This method has the potential to enable new use cases and enhance the user experience in numerous AI-powered systems, making them more practical for real-world deployment.

### B.2. Supporting Long Context Requires IO-Efficient Attention

As language models are becoming general purpose and highly capable, the demand for language models to handle longer context sequences has grown significantly. Recently, there is an ongoing focus on models that can handle even longer context sequences (Bulatov et al., 2023; OpenAI, 2023; Team, 2023;?). As of today, GPT-4 (OpenAI, 2023) supports context length of 32k tokens, and MPT-7B (Team, 2023) extends it to 64k while Anthropic’s Claude 4 supports as long as 100k input length<sup>4</sup>. Most recently, Bulatov et al proposed 1M token input context length for transformers. These models push the boundaries of context understanding and generation capabilities, enabling more comprehensive discourse understanding and contextually informed responses.

> <sup>4</sup>https://www.anthropic.com/index/100k-context-windows

This trend is driven by the need for comprehensive discourse understanding in applications like Retrieval-Augmented Generation (RAG), as well as many complex prompting methods. Applications such as RAG (Guu et al., 2020; Izacard et al., 2022; Menick et al., 2022; Zhen et al., 2022) retrieve extensive passages or documents from external corpora, providing rich and grounded context for generating responses. Additionally, models like Toolformer (Schick et al., 2023) and WebGPT (Nakano et al., 2021) leverage external tools, such as APIs and search engines, to expand the context and enhance generation.

Long context is disproportionately expensive for transformer family models because for vanilla self-attention both memory and time complexity are quadratic to the sequence length. To effectively handle longer context sequences, optimizing memory I/O and reducing computational overhead are critical. Currently, the dominant approaches to addressing this challenge have been to make the attention computation less expensive. Beltagy et al. (2020) proposed to sparsify self-attention using various attention patterns. Wang et al. (2020) explores low-rank approximation of self-attention. In addition to the compute bound improvements, advancements in memory-efficient attention mechanisms and techniques for reducing memory I/O will continue to propel the field forward, facilitating the handling of longer context sequences in language models. FlashAttention (Dao et al., 2022) is proposed to speed up self-attention and reduce the memory footprint without any approximation. It leverages fused kernel for matrix multiplication and softmax operation which greatly reduces memory IO during training.

## C. Setup

### C.1. Model Training Details

We trained multiple models with varying sizes, ranging from 125 million parameters to 13 billion parameters, using code data with a context size of 2048 and adjusting the per-GPU batch size and total number of steps according to the model size. For model training we used multiple p4 instances each equipped with 8 40GB Nvidia A100 GPUs per instance.

For our largest model family, the 13 billion parameter model, we used a global batch size of 1024, which approximately translates to 2 million tokens per batch. The settings for each model within each model-size family were kept consistent. The remaining training hyperparameters are summarized in the following table 2.

Table 2: Training Hyperparameters

| Model Size | Total Training Steps | Batch Size | Compute Nodes | Max Learning Rate |
|---|---|---|---|---|
| 125M | 400k | 256 | 8 | 2.5 × 10<sup>−4</sup> |
| 672M | 200k | 256 | 8 | 2.5 × 10<sup>−4</sup> |
| 2.8B | 200k | 512 | 16 | 1.6 × 10<sup>−4</sup> |
| 13B | 100k | 1024 | 32 | 1.0 × 10<sup>−4</sup> |

We use AdamW optimizer ((Kingma and Ba, 2014)) with _β_1 = 0.9, _β_2 = 0.95, and _ϵ_ = 10<sup>−8</sup>. The warm-up steps were set to 2000, and a cosine annealing learning rate schedule was employed after reaching the peak learning rate. The minimum learning rate was set to 10% of the corresponding peak learning rate. A weight decay ((Loshchilov and Hutter, 2017)) of 0.01 and gradient clipping of 1.0 were applied to enhance training stability. Following the approach in ((Shoeybi et al., 2019)), the standard deviation for random weight initialization was rescaled for larger models. Our training pipeline is based on PyTorch Lightning and we use bfloat16 ((Kalamkar et al., 2019)) and DeepSpeed ((Rasley et al., 2020)) for training optimization. Finally, a random split of 0.1% of the data was reserved as a validation set.

### C.2. Model Configurations

For each model size we train three models with attention variations; multi head where _g_ = _h_, multi group where 1 < _g_ < _h_ and multi query where _g_ = 1. Additionally, for 672m and 2.8b models we train a multi group model variant where the fanout in feed forward layer is decreased from 4×_d_ to 2×_d_. Each model variant yields different number of total parameters therefore we group these models into family of model sizes. The detailed architectural choices for each of the model family is found in the table 3.

Table 3: Model Specifications table presenting architecture details for the three variants: multi head (MH), multi query (MQ), and multi group (MG) including parameter count, number of attention groups, head dimensions, and number of layers. The additional fanout-based MG variant is described here as MG + 2 × _d_

| Model Family | Attention Type | _groups_ | _dhead_ | _nlayer_ | _Nparams_ (billions) |
|---|---|---|---|---|---|
| 125M | MH | 12 | 64 | 12 | 0.125 |
| | MG | 4 | 64 | 12 | 0.115 |
| | MQ | 1 | 64 | 12 | 0.112 |
| 672M | MH | 20 | 72 | 24 | 0.672 |
| | MG | 4 | 72 | 24 | 0.592 |
| | MG + 2 × _d_ | 4 | 72 | 24 | 0.393 |
| | MQ | 1 | 72 | 24 | 0.578 |
| 2.8B | MH | 24 | 128 | 24 | 2.878 |
| | MG | 4 | 128 | 24 | 2.501 |
| | MG + 2 × _d_ | 4 | 128 | 24 | 1.595 |
| | MQ | 1 | 128 | 24 | 2.444 |
| 13B | MH | 40 | 128 | 40 | 12.852 |
| | MG | 8 | 128 | 40 | 11.174 |
| | MQ | 1 | 128 | 40 | 10.807 |

### C.3. Model Details of 1B Latency Experiment

In Section 5.2.2, we use candidate models of sizes roughly 1B to study the effect of bifurcated attention. We outline the hyperparameters of such models below.

Table 4: Model Specifications for Latency Experiment in Section 5.2.2.

| Model Family | Attention Type | _groups_ | _dhead_ | _nlayer_ | _Nparams_ (billions) |
|---|---|---|---|---|---|
| 1B | MH | 20 | 128 | 12 | 1.077 |
| | MG | 4 | 128 | 15 | 1.156 |
| | MQ | 1 | 128 | 16 | 1.193 |

### C.4. Ablation Studies: 2_d_ Intermediate Feature Dimension

One can also argue that different _g_ results in different balance of the number of parameters in the feedforward versus the attention components. We performed an ablation study where we reduce the typical intermediate feature size of 4_d_ to 2_d_ and train models for three model sizes (which we will refer to as the 2_d_ experiment). The ablation study reveals that the scaling laws curves for the 2_d_ experiment crosses the usual 4_d_ curves, which implies that the reduced size of the attention component alone compared to feedforward does not provide a consistent explanation of model capabilities. This can be seen from Figure 9.

Figure 9: Capabilities versus size plots including the 2_d_-intermediate-size feedforward model. The plot shows that the balance between the number of feedforward parameters and the attention parameters alone does not explain the relative expressiveness of multi-head, multi-group, and multi-query attentions. Rather, we argue that what explains relative expressiveness is the representation power associated with the key and value tensors (Section 5.1).

### C.5. Inference Setup

We use Nvidia A100 GPUs for inference hardware (Choquette et al., 2021). We perform latency studies using Deepspeed inference (Rasley et al., 2020) on top of Huggingface transformers (Wolf et al., 2019), where we wrote custom code to handle the generalize multi-group attention as well as bifurcated attention. Future work includes extending the implementation to FasterTransformer (NVIDIA).

## D. Multi-Group Attention Family

### D.1. Detailed Analysis on Memory Access

We show in Table 5 that the memory IO cost for _⟨q, K⟩_ is dominated by the loading of _K_ which costs _bmhk_ in the case of multi-head where _g_ = _h_. This cost is particularly high due to the coupling of batch size _b_, context length _m_, and the entire hidden dimension _d_. Compared to the number of computations, which has complexity _bmd_, this attention module requires one memory IO per one tensor operation (memory-io bound). In contrast, other operations such as feedforward has much lower ratio of memory IO per compute (compute bound). These attention computation can be the main bottleneck for incremental decoding and our paper aims to tackle such problems.

Concretely, we can see that the context encoding in single-batch scenario in Appendix 5.2.1 is 400 ms for context length 10000, implying that the amortized latency per token during this phase is 0.04 ms per token. However, the per token latency during incremental decoding is in the order of _≈_10 ms per token, which is $\frac{10}{0.04} = 250$ times slower. This number clearly demonstrates that compute is not a dominating factor, but the memory IO required to load both model and KV cache.

Table 5: Comparison of memory access and computation between Multi Head, Multi Query, and Multi Group attention mechanisms. The memory access is for incremental decoding with the query length _n_ = 1.

| Operation | Einsum | Memory Access | Computation |
|---|---|---|---|
| Input (_x_): _bd_ | | | |
| _q_ = _⟨x, Pq⟩_ | _bd, hdk_ → _bhk_ | _bd_ + _hdk_ = _bd_ + _d_<sup>2</sup> | _bdhk_ = _bd_<sup>2</sup> |
| _K_ = _⟨x, Pk⟩_(+_Kprev_) | [MH] _bd, hdk_ → _bhk_ (+_bmhk_) | _bd_ + _d_<sup>2</sup> | _bdhk_ = _bd_<sup>2</sup> |
| | [MQ] _bd, dk_ → _bk_ (+_bmk_) | _bd_ + _dk_ | |
| | [MG] _bd, gdk_ → _bgk_ (+_bgmk_) | _bd_ + _gdk_ | |
| _V_ = _⟨x, Pv⟩_(+_Vprev_) | [MH] _bd, hdv_ → _bhv_ (+_bmhv_) | _bd_ + _d_<sup>2</sup> | _bdhv_ = _bd_<sup>2</sup> |
| | [MQ] _bd, dv_ → _bv_ (+_bmv_) | _bd_ + _dv_ | |
| | [MG] _bd, gdv_ → _bgv_ (+_bgmv_) | _bd_ + _gdv_ | |
| logits = _⟨q, K⟩_ | [MH] _bhk, bhmk_ → _bhm_ | _bhk_ + _bhmk_ = _bd_ + _bmd_ | _bhmk_ = _bmd_ |
| | [MQ] _bhk, bmk_ → _bhm_ | _bd_ + _bmk_ + _bhm_ | _bhm_ |
| | [MG] _bhk, bgmk_ → _bhm_ | _bhk_ + _bgmk_ + _bhm_ | |
| weights: softmax | | _bhm_ | _bhm_ |
| out(_O_) = _⟨weights, V⟩_ | [MH] _bhm, bhmv_ → _bhv_ | _bhm_ + _bhmv_ = _bhm_ + _bmd_ | _bhmv_ = _d_ |
| | [MQ] _bhm, bmv_ → _bhv_ | _bhm_ + _bmv_ + _bhv_ | |
| | [MG] _bhm, bgmv_ → _bhv_ | _bhm_ + _bgmv_ + _bhv_ | |
| _y_ = _⟨O, PO⟩_ | _bhv, hdv_ → _bd_ | _bd_ + _d_<sup>2</sup> | _bdhv_ = _bd_<sup>2</sup> |
| Total: Multi Head | | _bd_ + _bmd_ + _d_<sup>2</sup> | _bhm_ + _bmd_ + _bd_<sup>2</sup> _≈_ _bd_<sup>2</sup> |
| Total: Multi Query | | _bd_ + _bmk_ + _d_<sup>2</sup> | |
| Total: Multi Group | | _bd_ + _bgmk_ + _d_<sup>2</sup> | |
| _r_: Multi Head | | 1/_d_ + _m_/_d_ + 1/_b_ | |
| _r_: Multi Query | | 1/_d_ + _m_/(_dh_) + 1/_b_ | |
| _r_: Multi Group | | 1/_d_ + _g_/(_dh_) + 1/_b_ | |

### D.2. Model FLOPs

The scaling laws by Kaplan et al. (2020) shows that the model-related FLOPs during the forward pass is 2_N_ where _N_ is the number of parameters (without the embeddings). We show that it holds for a general multi-group model as well. The only difference between the multi-group and the multi-head case is the projection _PK_ and _PV_ where they are of size _dgk_ instead of _dhk_. Since this is a linear layer, the forward pass FLOPs for any input is still proportional such projection size. Therefore, it follows that for any multi-group attention, including multi-head, the forward FLOPs is 2_N_ where _N_ is the respective number of parameters.

### D.3. Comparing Capabilities-Equivalent Models

This section outlines the analysis of latency change when we switch from an MH model to an MG model with _F_ times the size.

### D.3.1. CONTEXT ENCODING

The dominating factor for latency in context encoding is the compute rather than the memory IO. The compute can be broken down into two parts (a) tensor projections related to model parameters and (b) KV attention involving no model parameters. For both parts, the large multi-group model will involve higher latency proportional to the size factor _F_. The context encoding time is _∝ N × bm_ where _N_ is the model size except embeddings for (a) since the FLOPs per token is 2_N_ (Kaplan et al., 2020), which holds for all multi-group attention (Appendix D.2). For (b), the encoding time is _∝ ℓ · bhm_<sup>2</sup> _∝ Nbm_<sup>2</sup> for (b). Overall, the multi-group model with similar capabilities as the multi-head model will incur slightly higher context encoding time due to the larger size since _N_ to increase to _FN_.

### D.3.2. INCREMENTAL DECODING

The incremental decoding component can dominate the overall inference latency compared to the context encoding, especially in the scenario where we decode in many steps. Incremental decoding is memory bound, meaning that the latency of this step is limited by memory I/O throughput. We can divide the memory I/O usage into two parts: reading (a) model parameters and (b) cached key-value pairs. With multi-group, we expect the model parameters to increase by a factor of _F_(_g_), leading to an increase in I/O usage in (a) by the same factor. The memory IO in (b) changes by a factor of _g_/_h_ when moving from multi-head with KV cache size 2_bhmk_ to multi-group with cache size 2_bgmk_ (more precisely _g_/_h_ · _F_(_g_) but _g_/_h_ is a dominating term since _F_(_g_) is close to 1).

## E. Context-Aware Bifurcated Attention

### E.1. Proof

Here, we outline the proof that the proposed bifurcated attention in Equation 3 and 4 recovers the same attention as the operations in 1 and 2 for the case of single-context batch sampling. We use the fact that the KV part corresponding to context length, all the batch indices correspond to the tensors.

$$
\langle q, K\rangle: \text{einsum}(bgpnk, bgmk) \rightarrow bgpnm
$$

$$
= \text{einsum}(bgpnk, bg(m_c + m_d)k) \rightarrow bgpnm
$$

$$
= \text{einsum}(bgpnk, bgmck) \rightarrow bgpnm \oplus \text{einsum}(bgpnk, bgmdk) \rightarrow bgpnm
$$

$$
= \text{einsum}(bgpnk, bgmck) \rightarrow bgpnm \oplus \text{einsum}(bgpnk, gmdk) \rightarrow bgpnm
$$

$$
= \langle q, K_c\rangle \oplus \langle q, K_d\rangle
$$

$$
\langle w, V\rangle: \text{einsum}(bgpnm, bgmk) \rightarrow bgpnk = bnd
$$

$$
= \text{einsum}(bgpnm_c, bgmck) \rightarrow bgpnk + \text{einsum}(bgpnm_d, bgmdk) \rightarrow bgpnk
$$

$$
= \text{einsum}(bgpnm_c, gmck) \rightarrow bgpnk + \text{einsum}(bgpnm_d, bgmdk) \rightarrow bgpnk
$$

$$
= \langle w_c, V_c\rangle + \langle w_d, V_d\rangle
$$

### E.2. Detailed Memory I/O Analysis

Overall, the memory I/O complexity changes from

- Original memory I/O cost: _bhnk_ + _bgmk_ + _bhnm_ (for _⟨q, K⟩_) + _bhnm_ + _bgmk_ + _bnd_ (for _⟨w, V⟩_)

- Bifurcated attention memory I/O cost: _bhnk_ + _gmck_ + _bgmdk_ + _bhnm_ (for _⟨q, K⟩_) + _bhnm_ + _gmck_ + _bgmdk_ + _bnd_ (for _⟨w, V⟩_)

There is an associated memory IO to write the _⟨w, Vc⟩_ and _⟨w, Vd⟩_ output twice. However, it is typically very small (_bnd_) compared to the IO of KV cache component _bgmk_ since _m_ >> _n_ = 1.

### E.3. Implementation of Bifurcated Attention

Despite the dramatic gain in inference efficiency of the bifurcated attention, we demonstrate the simplicity of our implementation involving 20 lines of code using Pytorch (Paszke et al., 2019).

```python
def attn(query, key, value,
         bifurcated_attention):
    # <q,K>
    if bifurcated_attention and type(key)
            == dict:
        # g = number of groups
        # h = gp where p = num heads per group
        # n = 1 for incremental decoding
        attn_weights_context = torch.einsum(
            "bgpnk,gmk->bgpnm", query, key[
                "context_past_key"][0]
        )
        attn_weights_incremental = torch.einsum(
            "bgpnk,bgmk->bgpnm", query,
            key["incremental_past_key"]
        )
        attn_weights = torch.cat(
            [attn_weights_context,
             attn_weights_incremental], dim=-1
        )
    else:
        attn_weights = torch.einsum(
            "bgpnk,bgmk->bgpnm", query, key
        )
    # softmax and causal mask (omitted)
    # <w,V>
    if bifurcated_attention and type(value) == dict:
        # n = 1 for incremental decoding
        context_past_value_length = value[
            "context_past_value"].size(-2)
        attn_output_context = torch.einsum(
            "bgpnm,gmv->bgpnv",
            attn_weights[:, :, :, :, :
                         context_past_value_length],
            value["context_past_value"][0],
        )
        attn_output_incremental = torch.einsum(
            "bgpnm,bgmv->bgpnv",
            attn_weights[:, :, :, :,
                         context_past_value_length:],
            value["incremental_past_value"],
        )
        attn_output = attn_output_context
        + attn_output_incremental
    else:
        attn_output = torch.einsum(
            "bgpnm,bgmv->bgpnv", attn_weights, value
        )
    return attn_output
```

## F. Applications: Additional Results

We demonstrate additional results to the evaluation in Section 5.4 on MBXP-Java and MBXP-Javascript, in addition to the Python results. We replace CodeGen-16B-mono with CodeGen-16B-multi for the evaluation on Java and JavaScript and use the same StarCoder model. From Figure 10, we observe similar trends as in Python (Figure 8), which furthers demonstrates the wide applicability of of bifurcated attention in improving accuracy under latency-constrained scenarios.

Figure 10: Bifurcated attention enables high batch sampling with minimal increase in latency with respect to batch size, resulting in more diverse and improved quality samples as indicated by pass@n and pass@top3 on MBXP-Java (Figure 10a). This trend extends to other evaluation such as JavaScript (Figure 10b) and Python (Figure 8).

(a) MBXP Java

## G. Compatibility with Speculative Decoding and Fast Decoding techniques

Unlike standard auto-regressive decoding, fast decoding techniques such as Speculative decoding(Chen et al., 2023; Leviathan et al., 2022), Medusa (Cai et al., 2024), Lookahead (Fu et al., 2023), and Eagle (Li et al., 2024) attempt to decode multiple tokens at each step. This reduces I/O bandwidth requirements because model parameters and KV cache are fetched only once per step and can be amortized across all generated tokens.

The fundamental principle behind these techniques is to first draft (or guess) a set of tokens (denoted as _ng_) and then validate their accuracy by parallelly decoding with the model. After each step, up to a tokens (where _a_ ≤ _ng_) may be accepted as valid, allowing for memory usage amortization across these accepted tokens. This approach is successful because decoding is primarily constrained by memory I/O.

The benefits of bifurcated attention are orthogonal to those of speculative sampling, leading to further memory I/O improvements. This can be observed by extrapolating per-step memory I/O costs from Section E.2 with _ng_ raplacing _n_. Since _m_ >> _ng_ continues to hold, the advantages of bifurcated attention persist even when combined with speculative decoding.

## H. Experiments with GPTFast

The implementation of context-aware bifurcated attention in native PyTorch demonstrates significant reductions in parallel sampling latency for both multi-headed attention (MHA) and grouped query attention (GQA) architectures. Bifurcated attention, being context-aware and implemented natively in PyTorch, can directly benefit from PyTorch’s compilation capabilities.

We observe Bifurcated attention outperforming FlashAttention2, especially for larger context lengths and higher degrees of tensor parallelism. Since Bifurcated attention is primarily targeting decode phase during inference, leveraging the efficiency of FlashAttention2 for the prefill (context encoding) step.

### H.1. In Comparison with FlashAttention

FlashAttention is a highly efficient general-purpose fused attention kernel that is particularly effective during context encoding, as it avoids materializing the expensive-to-read-and-write _n_ × _n_ attention matrix in GPU memory.

However, during incremental decoding with single-context batch sampling, native FlashAttention kernels are not as efficient because they are not designed to be context-aware. Specifically, if there are _B_ batch indices of _K,V_ cache that are duplicate in values due to the shared prefix, FlashAttention-2 (FA2) can use paged KV-Cache to refer and point them to the same KV-pairs for the prefix across a batch. Nevertheless, this does not prevent the FlashAttention kernel from performing multiple reads of the KV-pairs from the shared prefix.

Table 6 shows that a context-aware approach such as bifurcated attention outperforms FlashAttention in parallel sampling scenarios, especially with an increasing number of parallel samples. Notably, the bifurcated attention kernel is utilized solely during the decode step, allowing the efficient FlashAttention2 kernel to be employed during the prefill step for context lengths up to 8192. Furthermore, while non-contiguous memory avoids out-of-memory issues during parallel sampling for non-context-aware kernels, bifurcated attention’s memory setup, which maintains only one copy of the context and expands by reference across batch indices, achieves substantially lower latencies. However, the native FlashAttention2 implementation is not yet compatible with PyTorch’s compilation capabilities.

In the future, it may be possible to combine bifurcated attention with FlashAttention to optimize the latency further.

Table 6: Per-token generation latency (ms) with bifurcated attention compared to native Flash attention 2 kernel and Torch’s SDPA attention kernel implementations, with and without using the torch compile option. Measurements are taken using a 7B parameter model (32 layers, 32 heads, hidden dimension = 4096) with multi-head attention. SDPA Math represents the default attention operations by Torch, while SDPA Flash utilizes Flash attention under the hood. "NC" refers to the use of non-contiguous memory allocation for the cache, allowing reuse of the cache from the prompt. Note that Flash attention kernels are currently not compatible with torch-compile. The experiment results below utilize an Nvidia H100 GPU.

| BS | Bifurcated | Flash2 | SDPA Math | SDPA Flash | Flash2 (NC) | SDPA Flash (NC) | SDPA Math (NC) | Bifurcated | SDPA Math |
|---|---|---|---|---|---|---|---|---|---|
| **Context Length : 8k** | | | | | | | | | |
| 1 | 30.38 | 24.06 | 26.39 | 22.00 | 24.54 | 23.43 | 10.66 | 8.63 | 8.77 |
| 2 | 31.37 | 24.49 | 28.70 | 24.77 | 31.53 | 31.66 | 14.45 | 11.74 | 10.50 |
| 4 | 31.44 | 39.66 | 43.36 | 38.86 | 50.54 | 51.06 | 23.20 | 12.03 | 13.22 |
| 8 | 33.72 | 60.92 | 72.70 | 61.22 | 84.52 | 84.99 | 35.42 | 12.36 | 17.33 |
| 16 | 31.70 | 109.64 | 132.89 | 109.45 | 155.85 | 159.82 | 63.68 | 12.59 | 26.19 |
| 32 | 31.78 | 205.57 | 251.02 | 205.92 | 305.39 | 306.60 | 120.39 | 13.47 | - |
| 64 | 35.26 | OOM | OOM | - | 599.08 | 601.48 | 238.19 | 15.35 | - |
| 128 | 48.69 | - | - | - | 1183.46 | OOM | OOM | 19.56 | - |
| 256 | 75.21 | - | - | - | 1842.98 | - | - | 27.15 | - |
| 512 | 130.58 | - | - | - | - | - | - | 44.33 | - |
| 1024 | 242.73 | - | - | - | - | - | - | 81.14 | - |
| 2048 | 473.74 | - | - | - | - | - | - | OOM | - |
| **Context Length : 16k** | | | | | | | | | |
| 1 | 30.66 | 26.28 | 30.13 | 26.22 | 30.49 | 30.20 | 15.53 | 12.16 | 13.06 |
| 2 | 32.62 | 37.72 | 44.74 | 38.25 | 51.30 | 51.24 | 22.46 | 17.17 | 15.35 |
| 4 | 33.44 | 65.98 | 73.62 | 65.83 | 91.25 | 90.76 | 39.51 | 17.33 | 20.65 |
| 8 | 34.67 | 110.31 | 132.29 | 110.55 | 159.96 | 160.39 | 64.22 | 18.07 | 32.06 |
| 16 | 36.78 | 206.93 | 251.47 | 206.52 | 306.75 | 307.31 | 119.87 | 18.46 | OOM |
| 32 | 41.93 | OOM | OOM | OOM | 601.10 | 603.61 | 237.89 | 19.92 | - |
| 64 | 50.53 | - | - | - | 1195.35 | OOM | OOM | 22.96 | - |
| 128 | 68.31 | - | - | - | 1908.23 | - | - | 28.98 | - |
| 256 | 106.10 | - | - | - | OOM | - | - | 40.07 | - |
| 512 | 183.14 | - | - | - | - | - | - | 65.02 | - |
| 1024 | 339.74 | - | - | - | - | - | - | 117.75 | - |
| 2048 | 660.20 | - | - | - | - | - | - | OOM | - |
| **Context Length : 32k** | | | | | | | | | |
| 1 | 39.97 | 37.67 | 44.94 | 37.46 | 67.44 | 67.30 | 30.39 | 20.90 | 19.80 |
| 2 | 48.61 | 55.94 | 69.22 | 55.86 | 156.61 | 156.35 | 47.63 | 29.34 | OOM |
| 4 | 49.77 | OOM | OOM | OOM | 300.47 | 300.97 | 90.19 | 29.73 | - |
| 8 | 51.31 | - | - | - | 567.93 | 568.81 | 152.19 | 30.30 | - |
| 16 | 54.92 | - | - | - | 670.21 | 672.42 | 290.59 | 30.66 | - |
| 32 | 62.28 | - | - | - | 1318.05 | 1323.25 | 569.74 | 32.15 | - |
| 64 | 75.22 | - | - | - | OOM | OOM | OOM | 35.25 | - |
| 128 | 101.18 | - | - | - | - | - | - | 41.44 | - |
| 256 | 159.09 | - | - | - | - | - | - | OOM | - |
| 512 | 277.05 | - | - | - | - | - | - | - | - |
| 1024 | OOM | - | - | - | - | - | - | - | - |

### H.2. Trends with Grouped Querry Attention (GQA)

For GQA architectures, bifurcated attention is able to help scale to very large inference workloads. Using PyTorch’s compilation mode, the inference with bifurcated attention is much faster compared to FlashAttention2. Table 7 presents the results for context lengths of 8K, 16K, and 32K tokens. Note that PyTorch’s SDPA is not directly supported for GQA and thus not included in the comparison.

Table 7: Per-token generation latency (ms) with bifurcated attention compared to the native Flash attention kernel. Measurements are taken with a 7B parameter model (32 layers, 32 heads, hidden dimension = 4096, 8 kv heads) using grouped query attention. Note that Flash attention kernels are currently not compatible with torch-compile. In this table, "NC" refers to the use of non-contiguous memory allocation for the cache, allowing reuse of the cache from the prompt. The experiment results below utilize an Nvidia H100 GPU.

| BS | Bifurcated + Compile 8k | Bifurcated + Compile 16k | Bifurcated + Compile 32k | Bifurcated 8k | Bifurcated 16k | Bifurcated 32k | Flash2 8k | Flash2 16k | Flash2 32k | Flash 2 (NC) 8k | Flash 2 (NC) 16k | Flash 2 (NC) 32k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10.56 | 15.16 | 22.79 | 28.37 | 30.97 | 37.20 | 21.76 | 23.59 | 26.64 | 23.48 | 25.23 | 28.20 |
| 2 | 11.35 | 15.99 | 23.72 | 29.53 | 32.16 | 37.47 | 22.46 | 23.78 | 26.82 | 39.93 | 28.53 | 45.70 |
| 4 | 11.52 | 16.20 | 23.98 | 29.58 | 32.19 | 37.48 | 22.57 | 24.22 | 27.30 | 71.57 | 42.47 | 72.94 |
| 8 | 11.79 | 16.61 | 24.59 | 29.58 | 32.41 | 38.12 | 22.65 | 24.03 | 28.36 | 126.35 | 70.01 | 127.96 |
| 16 | 11.72 | 16.68 | 24.87 | 30.27 | 32.85 | 37.29 | 22.31 | 30.19 | OOM | 240.96 | 130.77 | 245.81 |
| 32 | 12.50 | 17.77 | 27.01 | 29.76 | 32.75 | 37.84 | 26.06 | OOM | | 468.93 | 244.54 | 467.61 |
| 64 | 13.87 | 19.90 | 30.31 | 29.52 | 32.07 | 45.73 | OOM | | | 403.08 | 482.71 | 463.55 |
| 128 | 17.03 | 24.90 | 37.60 | 29.55 | 40.26 | 63.06 | | | | 788.66 | 465.70 | 909.02 |
| 256 | 24.38 | 33.76 | 52.06 | 40.07 | 59.42 | 96.28 | | | | | 915.89 | 1805.60 |
| 512 | 39.08 | OOM | OOM | 65.74 | OOM | OOM | | | | | OOM | OOM |
| 1024 | 72.24 | | | 118.57 | | | | | | | | |
| 2048 | OOM | | | 230.88 | | | | | | | | |

### H.3. Compatibility with Tensor Parallel (TP)

Higher tensor parallelism is often required to handle higher inference workloads, as seen in Table 8. The proposed context-aware bifurcated attention method works out-of-the-box without additional modifications for tensor parallelism. With TP we get to work with much larger context lengths.

Table 8: Per-token generation latency (ms) Mistral 7B at different context lengths with TP=2 experimented on Nvidia’s H100 GPU.

| Context | BS | SDPA | Bifurcated | Flash2 |
|---|---|---|---|---|
| 16384 | 16 | 131.46 | 55.51 | 92.11 |
| 32640 | 8 | 133.85 | 58.56 | 92.35 |
| 32640 | 16 | 246.53 | 58.00 | 162.02 |
| 32640 | 32 | OOM | 57.86 | OOM |
| 32640 | 64 | | 60.33 | |
| 32640 | 128 | | 67.82 | |
