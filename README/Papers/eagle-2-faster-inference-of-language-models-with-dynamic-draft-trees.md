# EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees

> **Paper metadata**
>
> - **Authors:** Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang
> - **Venue/status:** Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing
> - **Published:** 2024; arXiv 2024-06-24; revision 2024-06-30
> - **Identifier:** DOI 10.18653/v1/2024.emnlp-main.422; arXiv:2406.16858v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2406.16858v2) · [Publication](https://doi.org/10.18653/v1/2024.emnlp-main.422)
> - **Ingest source:** `README/Papers/pdfs/eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.pdf` ([PDF](https://arxiv.org/pdf/2406.16858))
> - **Source SHA-256:** `712a5af2ca1936d60eaa22cbebaaed36029777661dd61b2fab56de06eb931f6b`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2406.16858v2) — panel captions for Figures 3, 5; HTML SHA-256 `4bd84f1fdc65db245a37f9e891d551247d5453a38c75c9a1c5cc786236e0a3d3`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](./eagle-speculative-sampling-requires-rethinking-feature-uncertainty.md) — Compare learned drafters at a fixed target verification budget.
- [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — Compare learned drafters at a fixed target verification budget.
- **Papers:** [Accepted Prefixes Are Not All You Need: A Negative Result on PEFT-Based Block-Diffusion Drafting](./accepted-prefixes-are-not-all-you-need-a-negative-result-on-peft-based-block.md) — cites this paper (arXiv:2406.16858)
- **Papers:** [An Empirical Study of Speculative Decoding on Software Engineering Tasks](./an-empirical-study-of-speculative-decoding-on-software-engineering-tasks.md) — cites this paper (arXiv:2406.16858)
- **Papers:** [D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](./d-cut-adaptive-verification-depth-pruning-for-batched-speculative-decoding.md) — cites this paper (DOI 10.18653/v1/2024.emnlp-main.422)
- **Papers:** [DASH: Drafting from Activations and State of Hybrids](./dash-drafting-from-activations-and-state-of-hybrids.md) — cites this paper (arXiv:2406.16858)
- **Papers:** [DSpine2: Scaling Speculative Decoding with Hybrid Linear-Sparse Context and Layer-Wise Propagation](./dspine2-scaling-speculative-decoding-with-hybrid-linear-sparse-context-and-layer.md) — cites this paper (DOI 10.18653/v1/2024.emnlp-main.422)
- **Papers:** [Dynamic Delayed Tree Expansion For Improved Multi-Path Speculative Decoding](./dynamic-delayed-tree-expansion-for-improved-multi-path-speculative-decoding.md) — cites this paper (arXiv:2406.16858)
- **Papers:** [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](./medusa-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads.md) — cited in references (arXiv:2401.10774)
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Sequoia: Scalable and Robust Speculative Decoding](./sequoia-scalable-and-robust-speculative-decoding.md) — cited in references (arXiv:2402.12374)
- **Papers:** [Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](./break-the-sequential-dependency-of-llm-inference-using-lookahead-decoding.md) — cited in references (arXiv:2402.02057)
- **Papers:** [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](./specinfer-accelerating-large-language-model-serving-with-tree-based-speculative.md) — cited in references (arXiv:2305.09781)
- **Papers:** [Block Verification Accelerates Speculative Decoding](./block-verification-accelerates-speculative-decoding.md) — cited in references (arXiv:2403.10444)
- **Papers:** [SpecExec: Massively Parallel Speculative Decoding for Interactive LLM Inference on Consumer Devices](./specexec-massively-parallel-speculative-decoding-for-interactive-llm-inference.md) — cited in references (arXiv:2406.02532)
- **Papers:** [Inference with Reference: Lossless Acceleration of Large Language Models](./inference-with-reference-lossless-acceleration-of-large-language-models.md) — cited in references (arXiv:2304.04487)
- **Papers:** [Recurrent Drafter for Fast Speculative Decoding in Large Language Models](./recurrent-drafter-for-fast-speculative-decoding-in-large-language-models.md) — cited in references (arXiv:2403.09919)
- **Papers:** [Gumbo: Gumbel Optimized High-Temperature Speculative Sampling](./gumbo-gumbel-optimized-high-temperature-speculative-sampling.md) — cites this paper (DOI 10.18653/v1/2024.emnlp-main.422)
- **Papers:** [H-Spec: Parallel Speculative Decoding Without a Drafter-Side KV Cache](./h-spec-parallel-speculative-decoding-without-a-drafter-side-kv-cache.md) — cites this paper (DOI 10.18653/v1/2024.emnlp-main.422)
- **Papers:** [Hibana: Fast Agentic Inference on Unified-Memory Devices](./hibana-fast-agentic-inference-on-unified-memory-devices.md) — cites this paper (arXiv:2406.16858)
- **Papers:** [HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models](./hybridspec-throughput-aware-speculative-decoding-for-hybrid-gdn-moe-models.md) — cites this paper (DOI 10.18653/v1/2024.emnlp-main.422)
- **Papers:** [Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving](./nightjar-dynamic-adaptive-speculative-decoding-for-large-language-models-serving.md) — cites this paper (arXiv:2406.16858)
- **Papers:** [Nucleus Speculative Decoding: Plausibility-Aware Verification Beyond Exact Distribution](./nucleus-speculative-decoding-plausibility-aware-verification-beyond-exact.md) — cites this paper (arXiv:2406.16858)
- **Papers:** [Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving](./padding-aware-adaptive-speculative-decoding-for-efficient-deterministic-llm-serving.md) — cites this paper (DOI 10.18653/v1/2024.emnlp-main.422)
- **Papers:** [ResiSpec: Enhancing Multi-Candidate Speculative Sampling via Residual Distribution Shaping](./resispec-enhancing-multi-candidate-speculative-sampling-via-residual-distribution.md) — cites this paper (arXiv:2406.16858)
- **Papers:** [SpecLA: Efficient Speculative Decoding for Linear-Attention Models](./specla-efficient-speculative-decoding-for-linear-attention-models.md) — cites this paper (arXiv:2406.16858)
- **Papers:** [Speculative Decoding: Performance or Illusion?](./speculative-decoding-performance-or-illusion.md) — cites this paper (arXiv:2406.16858)
- **Papers:** [SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications](./suffixdecoding-extreme-speculative-decoding-for-emerging-ai-applications.md) — cites this paper (arXiv:2406.16858)
- **Papers:** [Trees from Marginals: Autoregressive drafting with factorized priors](./trees-from-marginals-autoregressive-drafting-with-factorized-priors.md) — cites this paper (arXiv:2406.16858)
- **Papers:** [TreeSpark: Calibrated, Load-Adaptive Draft Trees for Semi-Autoregressive Speculative Decoding](./treespark-calibrated-load-adaptive-draft-trees-for-semi-autoregressive-speculative.md) — cites this paper (DOI 10.18653/v1/2024.emnlp-main.422)
- **Papers:** [Utility-Driven Speculative Decoding for Mixture-of-Experts](./utility-driven-speculative-decoding-for-mixture-of-experts.md) — cites this paper (arXiv:2406.16858)
- **Papers:** [When Is a Draft Accepted? A Theory of Acceptance in Speculative Decoding](./when-is-a-draft-accepted-a-theory-of-acceptance-in-speculative-decoding.md) — cites this paper (DOI 10.18653/v1/2024.emnlp-main.422)
- **Papers:** [Where Draft Trees Lose Target Mass: Exit-Guided Speculative Decoding](./where-draft-trees-lose-target-mass-exit-guided-speculative-decoding.md) — cites this paper (DOI 10.18653/v1/2024.emnlp-main.422)
- **Papers:** [Zero Entropy Speculative Decoding](./zero-entropy-speculative-decoding.md) — cites this paper (arXiv:2406.16858)

---

# EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees

Yuhui Li♠ Fangyun Wei‡ Chao Zhang♠ Hongyang Zhang♣†

♠Peking University ‡Microsoft Research ♣University of Waterloo †Vector Institute

hongyang.zhang@uwaterloo.ca

https://github.com/SafeAILab/EAGLE

## Abstract

Inference with modern Large Language Models (LLMs) is expensive and time-consuming, and speculative sampling has proven to be an effective solution. Most speculative sampling methods such as EAGLE use a static draft tree, implicitly assuming that the acceptance rate of draft tokens depends only on their position. Interestingly, we found that the acceptance rate of draft tokens is also context-dependent. In this paper, building upon EAGLE, we propose EAGLE-2, which introduces a new technique of context-aware dynamic draft tree into drafting modeling. This improvement leverages the fact that the draft model of EAGLE is well-calibrated: the confidence scores from the draft model approximate acceptance rates with small errors. We conducted extensive evaluations on three series of LLMs and six tasks, with EAGLE-2 achieving speedup ratios 3.05x-4.26x, which is 20%-40% faster than EAGLE-1. EAGLE-2 also ensures that the distribution of the generated text remains unchanged, making it a lossless acceleration algorithm.

## 1. Introduction

Modern Large Language Models (LLMs) (OpenAI, 2023; Touvron et al., 2023) exhibit impressive capabilities and are widely applied across various domains. However, their parameter sizes have grown substantially, even exceeding hundreds of billions. During autoregressive generation, each token generation requires accessing all model parameters. In a single dialogue, hundreds to thousands of tokens might be generated, making LLM inference slow and expensive. Speculative sampling (Leviathan et al., 2023; Chen et al., 2023a) methods aim to address this issue by rapidly generating draft tokens and then verifying them in *parallel*. These methods generate multiple tokens in a single forward pass, significantly reducing inference latency.

Figure 1: Speedup ratios of different methods at temperature=1. For speculative sampling, the Vicuna series uses Vicuna-68M as the draft model. LLaMA2-Chat lacks a suitable draft model, and is marked as N/A. Methods like Medusa relax acceptance conditions under non-greedy settings, which do not guarantee lossless acceleration. *In this paper, we only compare with speculative sampling based methods ensuring the output text distribution remains constant.* In Table 1, we present comparisons with additional methods, but this figure only showcases a subset, including the fastest among these methods, EAGLE.

Standard speculative sampling (Leviathan et al., 2023; Chen et al., 2023a) uses a chain-structured draft. To improve acceptance length, recent work in speculative sampling has employed tree-structured drafts. Sequoia (Chen et al., 2024) explicitly assumes that the acceptance rate of a draft token depends only on its position in the tree. EAGLE (Li et al., 2024b) and Medusa (Cai et al., 2024) use the same static draft tree structure in all contexts: at the *i*-th step of the draft phase, *k* candidates are added, with *k* being fixed. This implicitly assumes the aforementioned hypothesis. However, this assumption appears to contradict the insight of speculative sampling that *some tokens are simpler and can be predicted by smaller models.* Our experiments (see Section 3.1) reveal that the acceptance rate of draft tokens is not only position-dependent but also highly context-dependent. Therefore, the static structure of draft trees has inherent limitations. Dynamically adjusting the draft tree structure based on the acceptance rates of draft tokens in different contexts can yield better results.

However, obtaining the acceptance rate of draft tokens requires the forward results from the original LLM, which conflicts with the goal of speculative sampling to reduce the number of forwards for the original LLM. Fortunately, we find that EAGLE is well-calibrated: the confidence score (probability) of the draft model is a good approximation of the acceptance rate of draft tokens (see Section 3.2). This makes it feasible to use a context-dependent dynamic draft tree structure.

We propose EAGLE-2, which leverages the confidence scores from the draft model to approximate acceptance rates. Based on this, it dynamically adjusts the draft tree structure, increasing the number of accepted tokens. We conducted comprehensive and extensive tests on six tasks: multi-turn conversation, code generation, mathematical reasoning, instruction following, summarization, and question answering. The datasets used were MT-bench (Zheng et al., 2023), HumanEval (Chen et al., 2021), GSM8K (Cobbe et al., 2021), Alpaca (Taori et al., 2023), CNN/Daily Mail (Nallapati et al., 2016), and Natural Questions (Kwiatkowski et al., 2019). Our comparisons included six advanced speculative sampling methods: standard speculative sampling (Leviathan et al., 2023; Chen et al., 2023a; Joao Gante, 2023), PLD (Saxena, 2023), Medusa (Cai et al., 2024), Lookahead (Fu et al., 2023), Hydra (Ankner et al., 2024), and EAGLE (Li et al., 2024b). We conducted experiments on three series of LLMs: Vicuna, LLaMA2-Chat, and LLaMA3-Instruct. In all experiments, EAGLE-2 demonstrated the best performance, achieving a speedup of 2.5x-5x. Figures 1 and 2 show the speedup ratios of EAGLE-2 and other speculative sampling methods on MT-bench. MT-bench is a multi-turn conversation dataset that closely resembles real-world scenarios for models like ChatGPT and is frequently used to evaluate state-of-the-art open-source and closed-source models. On the MT-bench dataset, EAGLE-2 is approximately **2x** faster than Medusa and about **2.3x** faster than Lookahead, while ensuring the output distribution remains unchanged.

Besides performance, EAGLE-2 offers the following advantages:

- **Out-of-the-box usability.** Comparing to EAGLE, EAGLE-2 does not require training any extra models. It does not train a separate model to predict the draft tree structure. Instead, it adjusts the draft tree structure based on the confidence scores from the draft model, which is essential for speculative sampling. Therefore, EAGLE-2 requires no additional training.

- **Reliability.** EAGLE-2 does not fine-tune or update the parameters of the original LLM, nor does it relax acceptance conditions. This ensures that the distribution of the generated text remains **exactly the same** with that of the original LLM, provably.

## 2. Preliminaries

### 2.1. Speculative Sampling

The core idea of speculative sampling (Leviathan et al., 2023; Chen et al., 2023a; Sun et al., 2024c;b) is to first draft and then verify: quickly generate a potentially correct draft and then check which tokens in the draft can be accepted. We use *t*<sub>*i*</sub> to denote the *i*-th token and *T*<sub>*a*:*b*</sub> to represent the token sequence *t*<sub>*a*</sub>, *t*<sub>*a*+1</sub>, · · · , *t*<sub>*b*</sub>. Speculative sampling alternates between drafting and verification stages.

Consider a prefix *T*<sub>1:*j*</sub>, in the drafting stage, speculative sampling invokes a draft model (a smaller LLM than original LLM) to autoregressively generate a draft *T̂*<sub>*j*+1:*j*+*k*</sub> with *T*<sub>1:*j*</sub> as the prefix, while also recording the probability *p̂* for each token. In the verification stage, speculative sampling calls the original LLM to check the draft *T̂*<sub>*j*+1:*j*+*k*</sub> and record its probability *p*. Then, speculative sampling determines the acceptance of draft tokens sequentially from front to back. For token *t̂*<sub>*j*+*i*</sub>, the probability of it being accepted is min(1, *p*<sub>*j*+*i*</sub>(*t̂*<sub>*j*+*i*</sub>)/*p̂*<sub>*j*+*i*</sub>(*t̂*<sub>*j*+*i*</sub>)). If the token is accepted, it proceeds to check the next one. Otherwise, it samples a token from the distribution norm(max(0, *p*<sub>*j*+*i*</sub> − *p̂*<sub>*j*+*i*</sub>)) to replace *t̂*<sub>*j*+*i*</sub> and discards the remaining tokens in the draft. Appendix A.1 of (Leviathan et al., 2023) proves that speculative sampling is consistent with the distribution of vanilla autoregressive decoding. Both EAGLE and EAGLE-2 apply this framework.

Figure 3: Comparison of standard speculative sampling and EAGLE. For simplicity, EAGLE’s tree-structured draft is shown only in the verification stage, while the illustration of the drafting stage uses a chain-structured draft. Here, *t*<sub>*i*</sub> denotes the *i*-th token embedding, and *f*<sub>*i*</sub> denotes the *i*-th feature vector in the second-to-top-layer of LLM before LM head.

(a) Drafting stage.

### 2.2. EAGLE

EAGLE (Li et al., 2024b) is an improvement over speculative sampling. At the submission of this work, EAGLE ranks first in the Spec-Bench (Xia et al., 2024), a comprehensive benchmark designed for assessing speculative decoding methods across diverse scenarios.

**Drafting Stage.** Unlike standard speculative sampling, which autoregressively predicts token sequences, EAGLE performs autoregression at the more structured feature (before LM head) level and then uses the LM Head of original LLM to obtain the draft tokens. The sampling process introduces uncertainty in the feature sequence. To address this, EAGLE also inputs a token sequence advanced by one time step into the draft model, as shown in Figure 3a.

**Verification Stage.** In standard speculative sampling, the draft is chain-structured, requiring the discarding of all subsequent tokens if a draft token is rejected. EAGLE uses a tree-structured draft, allowing alternative branches to be attempted if a draft token is rejected. Figure 3b illustrates the differences between the two.

Figure 4: Differences between EAGLE and EAGLE-2. EAGLE always uses a fixed draft shape. When the query is “10+2=”, the next token is very likely to be correctly predicted as “1”. However, with a static draft tree, EAGLE would still add two candidates, even though the probability of the other candidate “3” being correct is very low. EAGLE-2, on the other hand, adjusts the shape of draft tree based on the context. When the query is “10+2”, the next token is difficult to predict, so EAGLE-2 adds two candidates. For the simpler query “10+2=”, EAGLE-2 adds only one candidate “1”.

**Differences between EAGLE and EAGLE-2.** The shape of EAGLE’s draft tree is fixed, with the drafting phase filling in the corresponding positions. EAGLE-2 aims to improve this by introducing a dynamically adjustable draft tree. Figure 4 illustrates the difference between EAGLE and EAGLE-2 with a simple example.

## 3. Observations

### 3.1. Context-Dependent Acceptance Rates

First, we evaluate the necessity of using a dynamic draft tree. This depends on whether the acceptance rates of draft tokens are solely related to their positions. We tested the acceptance rates of tokens at different positions in the draft tree on the Alpaca dataset and Vicuna 7B. The results are shown in Figure 5. Overall, the acceptance rate of draft tokens is position-dependent, with the highest acceptance rate at position P1 and the lowest at position P6. Draft tokens in the upper left side of the draft tree (such as position P1) have higher acceptance rates, while those in the lower right side (such as position P6) have lower acceptance rates. This supports the rationale for having more nodes in the upper left and fewer in the lower right in static draft trees used by methods like EAGLE and Medusa. However, we also observed significant variance in acceptance rates at the same position, indicating that the probability of a draft token being accepted depends not only on its position but also on the context. This suggests that a context-aware dynamic draft tree has greater potential than a static draft tree.

Figure 5: Acceptance rates of draft tokens at different positions. In the left figure, P1-P6 indicate positions in the token tree, corresponding to positions 1-6 on the horizontal axis in the right figure. The right figure shows the acceptance rates of draft tokens at positions P1-P6.

(b) Acceptance rates of tokens at different positions, with each point representing a query.

### 3.2. Well-Calibrated Draft Model

To apply a dynamic draft tree, we need a low-cost method to estimate the acceptance rates of draft tokens without invoking the original LLM. We conducted experiments on the Alpaca dataset to explore the relationship between the draft model’s confidence score (the output probability of LLM w.r.t. each token) and the acceptance rate. As shown in Figure 6, there is a strong positive correlation between the draft model’s confidence score and the acceptance rate of the token. Draft tokens with confidence score below 0.05 have an acceptance rate of approximately 0.04, while those with confidence score above 0.95 have an acceptance rate of about 0.98. Therefore, we can use the draft model’s confidence score to estimate acceptance rates without additional overhead, enabling dynamic adjustments to the draft tree. Similar phenomena are observed with draft models in other methods, such as GLIDE and CAPE (Du et al., 2024).

Figure 6: Average acceptance rates for different confidence score intervals of the draft model. The red dashed line connects (0,0) and (1,1) to aid in visual assessment. The original LLM is Vicuna 7B.

## 4. Context-Aware Dynamic Draft Tree

Building on the aforementioned observations, we introduce EAGLE-2, an acceleration algorithm for LLM inference that dynamically adjusts the draft tree. EAGLE-2 does not alter the training and inference of the draft model, nor does it affect the verification stage. Its improvements focus on two aspects: how to expand the draft tree (Section 4.1) and how to rerank draft tokens (Section 4.2). During the expansion phase, we input the most promising nodes from the latest layer of the draft tree into the draft model to form the next layer. During the reranking phase, we select the tokens with higher acceptance probabilities to form the input for the original LLM during the verification phase.

In the draft tree, a node represents a token. In the following text, we use “node” and “token” interchangeably.

### 4.1. Expansion Phase

Thanks to tree attention, the draft model can simultaneously input all tokens from the current layer and compute the probabilities for the next tokens in a single forward pass, thereby expanding all tokens in the current layer. However, inputting too many tokens at once can slow down the draft model’s forward pass, and the number of tokens in each layer of the draft tree grows exponentially. Therefore, we need to selectively expand the draft tree.

We choose the top-*k* tokens with the highest global acceptance probabilities from the current layer for expansion. In speculative sampling, rejecting a draft token leads to discarding all subsequent tokens; a token is ultimately accepted only if all its prefixes are accepted. The global acceptance rate of a token *t*<sub>*i*</sub> is the product of the acceptance rates of all tokens on the path from the root node to *t*<sub>*i*</sub>. We define it as the value *V*<sub>*i*</sub>:

$$
V_i = \prod_{t_j \in \mathrm{Path}(\mathrm{root}, t_i)} p_j \approx \prod_{t_j \in \mathrm{Path}(\mathrm{root}, t_i)} c_j,
$$

where Path (root, *t*<sub>*i*</sub>) represents the path from the root node to the node *t*<sub>*i*</sub> in the draft tree, *p*<sub>*j*</sub> represents the acceptance rate of the node *t*<sub>*j*</sub>, and *c*<sub>*j*</sub> represents the confidence score of *t*<sub>*j*</sub> from the draft model. Experiments in Section 3.2 show that confidence score is strongly positively correlated with acceptance rate. We leverage this relationship to approximate the value.

Branches starting from tokens with higher values are more likely to be accepted. Therefore, we select the top-*k* nodes with the highest values in the last layer as the input to the draft model and expand the draft tree based on the output. The top of Figure 7 illustrates the expansion phase.

### 4.2. Reranking Phase

The purpose of the expansion phase is to deepen the draft tree. Since acceptance rates range between 0 and 1, the value of a deeper token is lower. Some shallow nodes that were not expanded may have higher values than the deeper expanded nodes. Therefore, we do not use the tokens selected during the expansion phase as the draft directly. Instead, we rerank all draft tokens and select the top *m* tokens with the highest values. The value of a node is always less than or equal to that of its parent node. For nodes with the same value, we prioritize selecting shallower nodes. This ensures that the top *m* tokens selected after reranking still form a connected tree.

Afterwards, we flatten the selected tokens into a one-dimensional sequence to serve as the input for the verification phase. To ensure consistency with vanilla autoregressive decoding, we also need to adjust the attention mask. In vanilla autoregressive decoding, each token can see all preceding tokens, resulting in a lower triangular attention matrix. When using a draft tree, tokens from different branches should not be visible to each other. Therefore, the attention mask must be adjusted according to the tree structure to ensure that each token can only see its ancestor nodes. The bottom of Figure 7 illustrates the reranking Phase.

## 5. Experiments

**Models.** We conduct experiments on Vicuna 7B, 13B (Chiang et al., 2023), LLaMA2-Chat 7B, 13B, 70B (Touvron et al., 2023), and LLaMA3-Instruct 8B, 70B models (Meta, 2024).

**Tasks.** We conduct comprehensive evaluations on six generation tasks. For multi-turn conversation, code generation, mathematical reasoning, instruction following, summarization, and question answering tasks, we chose the MT-bench (Zheng et al., 2023), HumanEval (Chen et al., 2021), GSM8K (Cobbe et al., 2021), Alpaca (Taori et al., 2023), CNN/Daily Mail (Nallapati et al., 2016), and Natural Questions (Kwiatkowski et al., 2019) datasets, respectively. We followed the commonly used zero-shot/few-shot settings in the LLMs community, meaning that the same draft model weights were used for the original LLM across all tasks.

Figure 7: Illustration of EAGLE-2. The numbers beside the edges represent the confidence scores of the draft model, and the numbers in brackets within the blocks represent the value of the nodes. During the expansion phase, we select the top 2 nodes with the highest value from the current layer (orange blocks) as inputs to the draft model and connect the generated tokens (green blocks) to the draft tree. In the rerank phase, we select the top 8 nodes with the highest value from all nodes (blue blocks), flatten them into a 1-dimensional sequence to form the final draft. We then construct the attention mask according to the tree structure, ensuring each token can only see its ancestor nodes.

**Metrics.** EAGLE-2 neither fine-tunes the original LLM nor relaxes acceptance conditions, making it a **lossless** acceleration method. Therefore, we do not evaluate the generation quality and instead use the following metrics to assess acceleration performance:

- **Speedup Ratio:** The actual test speedup ratio relative to vanilla autoregressive decoding.

- **Average Acceptance Length** *τ* **:** The average number of tokens generated per drafting-verification cycle, which corresponds to the number of tokens accepted from the draft. The advantage of average acceptance length is that it is independent of hardware and runtime environment, while its disadvantage is that it does not reflect the overhead of the draft model.

**Why is acceptance rate not included?** The acceptance rate only reflects the performance of the draft model. Since EAGLE-2 does not modify the structure of the draft model, the acceptance rate remains the same as that of EAGLE.

**Comparison.** We use vanilla autoregressive decoding as the baseline, which serves as the benchmark for speedup ratios (1.00x). We compare EAGLE-2 with recent lossless speculative sampling methods, including standard speculative sampling (Leviathan et al., 2023; Chen et al., 2023a; Joao Gante, 2023), PLD (Saxena, 2023), Medusa (Cai et al., 2024), Lookahead (Fu et al., 2023), Hydra (Ankner et al., 2024), and EAGLE (Li et al., 2024b). The speedup ratio is hardware-dependent, so we tested different methods on the same devices to ensure fairness. Our comparative experiments utilized Spec-Bench (Xia et al., 2024). The implementation details of these methods and EAGLE can be found in Appendix A.

### 5.1. Effectiveness

Figures 1 and 2, along with Tables 1 and 2, present the speedup ratios of different methods. Across all datasets and LLMs we tested, EAGLE-2 achieved the highest speedup ratios. Most speculative sampling methods exhibit the highest speedup on the code generation task (HumanEval), benefiting from the extensive use of fixed templates in code. EAGLE achieved a speedup of up to 5x on code generation tasks. PLD achieved the highest speedup ratio on summarization tasks (CNN/DM) when using Vicuna as the original LLM, due to PLD’s retrieval-based draft generation and the high overlap in context when Vicuna performs summarization. Standard speculative sampling, using Vicuna-68M as the draft model, also achieved significant speedups but had much higher training overhead compared to other methods. PLD and Lookahead do not require training, while Medusa, Hydra, EAGLE, and EAGLE-2 use SFT datasets for training their draft models. Vicuna-68M used both pre-training and SFT datasets, with the pre-training dataset being much larger than the SFT dataset.

Tables 1 and 2 show the average acceptance lengths for different methods, which is a hardware-independent metric. Across all datasets and LLMs we tested, EAGLE-2 achieved the longest average acceptance length. Each drafting-verification cycle of EAGLE-2 generates approximately 4-5.5 tokens, significantly higher than other methods, roughly twice that of standard speculative sampling and Medusa. PLD and Lookahead have shorter average acceptance lengths, but since they either lack a draft model or their draft model is not a neural network, the overhead during the drafting phase is very low, resulting in a speedup ratio very close to their average acceptance length.

Medusa, Hydra, EAGLE, and EAGLE-2 have lower average acceptance lengths on QA (Natural Questions) and summarization (CNN/DM) tasks compared to other tasks, whereas standard speculative sampling does not show this reduction. The same pattern is observed for the speedup ratios. This discrepancy may be attributed to differences in the training data for the draft models. The draft model for standard speculative sampling uses both pretraining and SFT datasets, while Medusa, Hydra, EAGLE, and EAGLE-2 only use the SFT dataset. Natural Questions involves questions about world knowledge, such as “Where was the 2015 rugby union world cup held?”, and world knowledge is primarily acquired through pretraining rather than SFT. Summarization tasks are also less represented in the SFT dataset. This suggests the potential benefits of expanding the draft model’s training data. Despite this, EAGLE-2 still outperforms standard speculative sampling on these two datasets.

### 5.2. Ablation Study

In this section, we conduct the ablation study.

### 5.2.1. VALUE AND CONFIDENCE SCORE

EAGLE’s draft model provides a good approximation of acceptance rates, but it is local and cannot reflect the actual probability of a draft token being accepted. Therefore, when selecting nodes for expansion, we use the value, which is the product of a draft token’s confidence score and its ancestor nodes’ confidence scores, as the basis for ranking. In this section, we compare the performance impact of expanding based on value versus confidence score. The experimental results in Table 3 show that the speedup ratio and average acceptance length are both higher when expanding based on value, demonstrating the rationale behind the EAGLE-2 approach.

Table 1: Speedup ratios and average acceptance lengths *τ* of different methods. V represents Vicuna, L2 represents LLaMA2-Chat. SpS denotes standard speculative sampling, with its draft model being Vicuna-68M. Methods like Medusa relax acceptance conditions under non-greedy settings, which do not guarantee lossless acceleration. Therefore, we do not compare EAGLE-2 with these methods.

| Model | Method | MT-bench Speedup | MT-bench *τ* | HumanEval Speedup | HumanEval *τ* | GSM8K Speedup | GSM8K *τ* | Alpaca Speedup | Alpaca *τ* | CNN/DM Speedup | CNN/DM *τ* | Natural Ques. Speedup | Natural Ques. *τ* | Mean Speedup | Mean *τ* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | | **Temperature=0** | | | | | | | | | | | | | |
| V 13B | SpS | 1.93x | 2.27 | 2.23x | 2.57 | 1.77x | 2.01 | 1.76x | 2.03 | 1.93x | 2.33 | 1.66x | 1.88 | 1.88x | 2.18 |
| V 13B | PLD | 1.58x | 1.63 | 1.85x | 1.93 | 1.68x | 1.73 | 1.16x | 1.19 | 2.42x | 2.50 | 1.14x | 1.17 | 1.64x | 1.69 |
| V 13B | Medusa | 2.07x | 2.59 | 2.50x | 2.78 | 2.23x | 2.64 | 2.08x | 2.45 | 1.71x | 2.09 | 1.81x | 2.10 | 2.07x | 2.44 |
| V 13B | Lookahead | 1.65x | 1.69 | 1.71x | 1.75 | 1.81x | 1.90 | 1.46x | 1.51 | 1.46x | 1.50 | 1.36x | 1.39 | 1.58x | 1.62 |
| V 13B | Hydra | 2.88x | 3.65 | 3.28x | 3.87 | 2.93x | 3.66 | 2.86x | 3.53 | 2.05x | 2.81 | 2.11x | 2.88 | 2.69x | 3.40 |
| V 13B | EAGLE | 3.07x | 3.98 | 3.58x | 4.39 | 3.08x | 3.97 | 3.03x | 3.95 | 2.49x | 3.52 | 2.42x | 3.11 | 2.95x | 3.82 |
| V 13B | EAGLE-2 | **4.26x** | **4.83** | **4.96x** | **5.41** | **4.22x** | **4.79** | **4.25x** | **4.89** | **3.40x** | **4.21** | **3.13x** | **3.74** | **4.04x** | **4.65** |
| L2 13B | PLD | 1.42x | 1.46 | 1.63x | 1.70 | 1.41x | 1.44 | 1.16x | 1.20 | 1.42x | 1.45 | 1.12x | 1.15 | 1.36x | 1.40 |
| L2 13B | Lookahead | 1.58x | 1.64 | 1.80x | 1.85 | 1.65x | 1.69 | 1.47x | 1.50 | 1.46x | 1.53 | 1.42x | 1.45 | 1.56x | 1.61 |
| L2 13B | EAGLE | 3.03x | 3.90 | 3.76x | 4.52 | 3.20x | 4.03 | 3.01x | 3.83 | 2.70x | 3.59 | 2.83x | 3.47 | 3.09x | 3.89 |
| L2 13B | EAGLE-2 | **4.21x** | **4.75** | **5.00x** | **5.52** | **4.31x** | **4.90** | **4.13x** | **4.61** | **3.45x** | **4.24** | **3.51x** | **4.04** | **4.10x** | **4.68** |
| V 7B | SpS | 1.82x | 2.36 | 1.99x | 2.61 | 1.71x | 2.26 | 1.65x | 2.21 | 1.81x | 2.44 | 1.60x | 2.16 | 1.76x | 2.34 |
| V 7B | PLD | 1.61x | 1.68 | 1.82x | 1.87 | 1.82x | 1.99 | 1.21x | 1.31 | 2.53x | 2.72 | 1.23x | 1.44 | 1.70x | 1.84 |
| V 7B | Medusa | 1.91x | 2.52 | 2.02x | 2.67 | 1.89x | 2.59 | 1.79x | 2.48 | 1.42x | 2.02 | 1.51x | 2.09 | 1.76x | 2.40 |
| V 7B | Lookahead | 1.63x | 1.69 | 1.72x | 1.77 | 1.84x | 1.99 | 1.38x | 1.57 | 1.44x | 1.53 | 1.45x | 1.60 | 1.58x | 1.69 |
| V 7B | Hydra | 2.69x | 3.60 | 2.98x | 3.79 | 2.73x | 3.66 | 2.66x | 3.58 | 2.01x | 2.70 | 2.25x | 2.86 | 2.55x | 3.37 |
| V 7B | EAGLE | 2.90x | 3.94 | 3.33x | 4.29 | 3.01x | 4.00 | 2.79x | 3.89 | 2.33x | 3.42 | 2.31x | 3.21 | 2.78x | 3.79 |
| V 7B | EAGLE-2 | **3.62x** | **4.98** | **3.95x** | **5.33** | **3.63x** | **4.97** | **3.46x** | **4.86** | **2.94x** | **4.12** | **2.76x** | **3.82** | **3.39x** | **4.68** |
| L2 7B | PLD | 1.38x | 1.43 | 1.52x | 1.59 | 1.32x | 1.37 | 1.15x | 1.19 | 1.48x | 1.52 | 1.15x | 1.20 | 1.33x | 1.38 |
| L2 7B | Lookahead | 1.61x | 1.66 | 1.72x | 1.77 | 1.58x | 1.65 | 1.49x | 1.52 | 1.49x | 1.54 | 1.48x | 1.53 | 1.56x | 1.61 |
| L2 7B | EAGLE | 2.78x | 3.62 | 3.17x | 4.24 | 2.91x | 3.82 | 2.78x | 3.71 | 2.43x | 3.41 | 2.61x | 3.44 | 2.78x | 3.71 |
| L2 7B | EAGLE-2 | **3.43x** | **4.70** | **4.03x** | **5.39** | **3.52x** | **4.77** | **3.45x** | **4.66** | **3.01x** | **4.12** | **3.15x** | **4.19** | **3.43x** | **4.64** |
| | | **Temperature=1** | | | | | | | | | | | | | |
| V 13B | SpS | 1.62x | 1.84 | 1.72x | 1.97 | 1.46x | 1.73 | 1.52x | 1.78 | 1.66x | 1.89 | 1.43x | 1.70 | 1.55x | 1.82 |
| V 13B | EAGLE | 2.32x | 3.20 | 2.65x | 3.63 | 2.57x | 3.60 | 2.45x | 3.57 | 2.23x | 3.26 | 2.14x | 3.06 | 2.39x | 3.39 |
| V 13B | EAGLE-2 | **3.80x** | **4.40** | **4.22x** | **4.89** | **3.77x** | **4.41** | **3.78x** | **4.37** | **3.25x** | **3.97** | **3.07x** | **3.54** | **3.65x** | **4.26** |
| L2 13B | EAGLE | 2.68x | 3.45 | 2.89x | 3.78 | 2.82x | 3.67 | 2.66x | 3.55 | 2.41x | 3.39 | 2.37x | 3.31 | 2.64x | 3.53 |
| L2 13B | EAGLE-2 | **3.92x** | **4.51** | **4.58x** | **5.29** | **4.21x** | **4.80** | **3.85x** | **4.48** | **3.31x** | **4.08** | **3.43x** | **3.89** | **3.88x** | **4.51** |
| V 7B | SpS | 1.50x | 1.87 | 1.55x | 1.95 | 1.53x | 1.82 | 1.56x | 1.85 | 1.63x | 1.91 | 1.33x | 1.72 | 1.52x | 1.85 |
| V 7B | EAGLE | 2.13x | 3.17 | 2.39x | 3.43 | 2.34x | 3.29 | 2.21x | 3.30 | 2.08x | 3.12 | 1.95x | 2.86 | 2.18x | 3.20 |
| V 7B | EAGLE-2 | **3.05x** | **4.28** | **3.33x** | **4.65** | **3.07x** | **4.49** | **3.08x** | **4.43** | **2.63x** | **3.76** | **2.48x** | **3.56** | **2.94x** | **4.20** |
| L2 7B | EAGLE | 2.22x | 3.30 | 2.61x | 3.79 | 2.40x | 3.52 | 2.29x | 3.33 | 2.19x | 3.15 | 2.22x | 3.12 | 2.32x | 3.37 |
| L2 7B | EAGLE-2 | **3.19x** | **4.41** | **3.67x** | **5.06** | **3.35x** | **4.62** | **3.20x** | **4.48** | **2.73x** | **3.85** | **2.81x** | **4.01** | **3.15x** | **4.41** |

### 5.2.2. RERANKING

The purpose of EAGLE-2’s expansion phase is to deepen the draft tree, but the tokens selected may be globally less optimal than shallow nodes that were not selected. Therefore, during the reranking phase, we rerank all the draft tokens. We conducted an ablation study on this operation using the MT-bench and GSM8K dataset. As shown in Table 3, reranking improved both the average acceptance length and the speedup ratio.

Table 2: Speedup ratios and average acceptance lengths *τ* with LLaMA2-Chat 70B, LLaMA3-Instruct 70B, and LLaMA3-Instruct 8B as the original LLMs, with the temperature set to 0, on the MT-bench dataset.

| Model | Method | Speedup | *τ* |
|---|---|---|---|
| LLaMA2-Chat 70B | PLD | 1.31x | 1.39 |
| LLaMA2-Chat 70B | Lookahead | 1.52x | 1.64 |
| LLaMA2-Chat 70B | EAGLE | 3.01x | 3.81 |
| LLaMA2-Chat 70B | EAGLE-2 | **3.51x** | **4.48** |
| LLaMA3-Instruct 70B | EAGLE | 2.83x | 3.62 |
| LLaMA3-Instruct 70B | EAGLE-2 | **3.29x** | **4.16** |
| LLaMA3-Instruct 8B | EAGLE | 2.72x | 3.65 |
| LLaMA3-Instruct 8B | EAGLE-2 | **3.46x** | **4.53** |

Table 3: Ablation experiment results with temperature set to 0 on Vicuna 7B. “w/o value” indicates not using value and directly using confidence, “w/o reranking” indicates not performing reranking, and “w/o both” indicates neither value nor reranking is used.

| Method | MT-bench Speedup | MT-bench *τ* | GSM8K Speedup | GSM8K *τ* |
|---|---|---|---|---|
| w/o both | 2.81x | 3.92 | 2.85x | 3.93 |
| w/o value | 3.21x | 4.39 | 2.93x | 3.96 |
| w/o reranking | 3.48x | 4.86 | 3.50x | 4.85 |
| EAGLE-2 | **3.62x** | **4.98** | **3.63x** | **4.97** |

## 6. Related Work

With widespread applications of LLMs, there has been significant work (Liu et al., 2023b) focused on accelerating LLM inference, such as low-bit quantization (Hubara et al., 2018; Shen et al., 2020; Kim et al., 2021; Zadeh et al., 2020; Zafrir et al., 2019), pruning (Gale et al., 2019; Sanh et al., 2020), and knowledge distillation (Hinton et al., 2015). These methods reduce generation latency by decreasing the computational cost of each forward pass of the LLM. However, these approaches often degrade LLM performance to some extent, resulting in a trade-off between generation quality and computational overhead.

Speculative sampling methods achieve lossless acceleration by using the original LLM for verification. Early speculative decoding methods (Stern et al., 2018; Sun et al., 2021) accelerated generation in greedy settings, while Leviathan et al. (2023); Chen et al. (2023a) proposed speculative sampling to extend the draft-verification framework to non-greedy generation. Subsequent work has largely focused on reducing draft overhead and enhancing consistency between the draft and the original LLM. SpecInfer (Miao et al., 2023) integrates multiple small models as the draft model, aggregating their drafts into a tree and using tree attention for parallel verification. Medusa (Cai et al., 2024) trains a set of MLPs to parallelly predict multiple tokens using the original LLM’s features, significantly reducing the latency during the drafting phase. EAGLE (Li et al., 2024b) autoregressively predicts feature sequences instead of token sequences and inputs the sampling results into the draft model to address uncertainty at the feature level, substantially improving the draft model’s accuracy. This principle of eliminating uncertainty is also used in Hydra (Ankner et al., 2024) and Recurrent Drafter (Zhang et al., 2024). Parallel Decoding (Santilli et al., 2023), Lookahead (Fu et al., 2023), Ouroboros (Zhao et al., 2024), and CLLMs (Kou et al., 2024) generate drafts using Jacobi iterations. Methods (Hooper et al., 2023; Yang et al., 2023b; Monea et al., 2023; Li et al., 2024a; Yi et al., 2024; Liu et al., 2024; Sun et al., 2024a; Elhoushi et al., 2024; Svirschevski et al., 2024) like Draft & Verify (Zhang et al., 2023) utilize techniques such as layer skipping or early exit, using parts of the original LLM’s parameters as the draft model. REST (Fu et al., 2024) and LLMA (Yang et al., 2023a) generate drafts through retrieval. Online Speculative Decoding (Liu et al., 2023a) and DistillSpec (Zhou et al., 2024) further align the draft model with the original LLM through additional training. Cascade Speculative Drafting (Chen et al., 2023b) and Staged Speculative Decoding (Spector & Re, 2023) cascade draft models of different sizes.

Speculative sampling methods can achieve lossless acceleration, but they can also trade off quality for higher speedup ratios. For example, BiLD (Kim et al., 2024) relaxes the acceptance conditions, while Medusa-2 (Cai et al., 2024), CLLMs (Kou et al., 2024), and SPACE (Yi et al., 2024) fine-tune the original LLMs.

Some works have already employed partially dynamic draft trees. BiLD (Kim et al., 2024) and Kangaroo (Liu et al., 2024) use early stopping based on the draft model’s confidence to control the tree’s depth. GLIDE and CAPE (Du et al., 2024) adds additional candidates when the top-1 token confidence is low, controlling the tree’s depth, but the additional candidates are not further expanded, resulting in a structurally limited tree. In contrast, EAGLE-2 has no such limitations and can dynamically adjust the draft tree structure flexibly, leading to better performance.

## 7. Conclusion

In this paper, we introduce EAGLE-2, an efficient and **lossless** speculative sampling method. We found that EAGLE’s draft model confidence is a good approximation of the acceptance rate for draft tokens. Based on this, EAGLE-2 employs a context-dependent draft tree structure, significantly increasing the number of accepted draft tokens and resulting in better speedup ratios. EAGLE-2 ensures that the generated results are consistent with the original LLMs and does not require additional training. We conducted extensive evaluations using various LLMs across multiple datasets and compared EAGLE-2 with several state-of-the-art speculative sampling methods. In all our experiments, EAGLE-2 achieved the highest speedup ratios.

## References

- Ankner, Z., Parthasarathy, R., Nrusimha, A., Rinard, C., Ragan-Kelley, J., and Brandon, W. Hydra: Sequentially-dependent draft heads for medusa decoding. *arXiv preprint arXiv:2402.05109*, 2024.

- Cai, T., Li, Y., Geng, Z., Peng, H., Lee, J. D., Chen, D., and Dao, T. Medusa: Simple llm inference acceleration framework with multiple decoding heads. *arXiv preprint arXiv: 2401.10774*, 2024.

- Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., and Jumper, J. Accelerating large language model decoding with speculative sampling. *arXiv preprint arXiv:2302.01318*, 2023a.

- Chen, M., Tworek, J., Jun, H., Yuan, Q., Pinto, H. P. d. O., Kaplan, J., Edwards, H., Burda, Y., Joseph, N., Brockman, G., et al. Evaluating large language models trained on code. *arXiv preprint arXiv:2107.03374*, 2021.

- Chen, Z., Yang, X., Lin, J., Sun, C., Huang, J., and Chang, K. C.-C. Cascade speculative drafting for even faster llm inference. *arXiv preprint arXiv:2312.11462*, 2023b.

- Chen, Z., May, A., Svirschevski, R., Huang, Y., Ryabinin, M., Jia, Z., and Chen, B. Sequoia: Scalable, robust, and hardware-aware speculative decoding. *arXiv preprint arXiv:2402.12374*, 2024.

- Chiang, W.-L., Li, Z., Lin, Z., Sheng, Y., Wu, Z., Zhang, H., Zheng, L., Zhuang, S., Zhuang, Y., Gonzalez, J. E., Stoica, I., and Xing, E. P. Vicuna: An open-source chatbot impressing gpt-4 with 90%* chatgpt quality, March 2023. URL https://lmsys.org/blog/2023-03-30-vicuna/.

- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., et al. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.

- Du, C., Jiang, J., Yuanchen, X., Wu, J., Yu, S., Li, Y., Li, S., Xu, K., Nie, L., Tu, Z., et al. Glide with a cape: A low-hassle method to accelerate speculative decoding. *arXiv preprint arXiv:2402.02082*, 2024.

- Elhoushi, M., Shrivastava, A., Liskovich, D., Hosmer, B., Wasti, B., Lai, L., Mahmoud, A., Acun, B., Agarwal, S., Roman, A., et al. Layer skip: Enabling early exit inference and self-speculative decoding. *arXiv preprint arXiv:2404.16710*, 2024.

- Fu, Y., Bailis, P., Stoica, I., and Zhang, H. Breaking the sequential dependency of llm inference using lookahead decoding, November 2023. URL https://lmsys.org/blog/2023-11-21-lookahead-decoding/.

- Fu, Y., Bailis, P., Stoica, I., and Zhang, H. Break the sequential dependency of llm inference using lookahead decoding. *arXiv preprint arXiv:2402.02057*, 2024.

- Gale, T., Elsen, E., and Hooker, S. The state of sparsity in deep neural networks.(2019). *arXiv preprint cs.LG/1902.09574*, 2019.

- Hinton, G., Vinyals, O., and Dean, J. Distilling the knowledge in a neural network. *arXiv preprint arXiv:1503.02531*, 2015.

- Hooper, C., Kim, S., Mohammadzadeh, H., Genc, H., Keutzer, K., Gholami, A., and Shao, S. Speed: Speculative pipelined execution for efficient decoding. *arXiv preprint arXiv:2310.12072*, 2023.

- Hubara, I., Courbariaux, M., Soudry, D., El-Yaniv, R., and Bengio, Y. Quantized neural networks: Training neural networks with low precision weights and activations. *journal of machine learning research*, 18(187):1–30, 2018.

- Joao Gante. Assisted generation: a new direction toward low-latency text generation, 2023. URL https://huggingface.co/blog/assisted-generation.

- Kim, S., Gholami, A., Yao, Z., Mahoney, M. W., and Keutzer, K. I-bert: Integer-only bert quantization. In *International conference on machine learning*, pp. 5506–5518. PMLR, 2021.

- Kim, S., Mangalam, K., Moon, S., Malik, J., Mahoney, M. W., Gholami, A., and Keutzer, K. Speculative decoding with big little decoder. *Advances in Neural Information Processing Systems*, 36, 2024.

- Kou, S., Hu, L., He, Z., Deng, Z., and Zhang, H. Cllms: Consistency large language models. *arXiv preprint arXiv:2403.00835*, 2024.

- Kwiatkowski, T., Palomaki, J., Redfield, O., Collins, M., Parikh, A., Alberti, C., Epstein, D., Polosukhin, I., Devlin, J., Lee, K., et al. Natural questions: a benchmark for question answering research. *Transactions of the Association for Computational Linguistics*, 7:453–466, 2019.

- Leviathan, Y., Kalman, M., and Matias, Y. Fast inference from transformers via speculative decoding. In *International Conference on Machine Learning*, pp. 19274–19286. PMLR, 2023.

- Li, M., Chen, X., Holtzman, A., Chen, B., Lin, J., Yih, W.-t., and Lin, X. V. Nearest neighbor speculative decoding for llm generation and attribution. *arXiv preprint arXiv:2405.19325*, 2024a.

- Li, Y., Wei, F., Zhang, C., and Zhang, H. Eagle: Speculative sampling requires rethinking feature uncertainty. In *International Conference on Machine Learning*, 2024b.

- Liu, F., Tang, Y., Liu, Z., Ni, Y., Han, K., and Wang, Y. Kangaroo: Lossless self-speculative decoding via double early exiting. *arXiv preprint arXiv:2404.18911*, 2024.

- Liu, X., Hu, L., Bailis, P., Stoica, I., Deng, Z., Cheung, A., and Zhang, H. Online speculative decoding. *arXiv preprint arXiv:2310.07177*, 2023a.

- Liu, Z., Wang, J., Dao, T., Zhou, T., Yuan, B., Song, Z., Shrivastava, A., Zhang, C., Tian, Y., Re, C., et al. Deja vu: Contextual sparsity for efficient llms at inference time. In *International Conference on Machine Learning*, pp. 22137–22176. PMLR, 2023b.

- Meta. LLaMA3. https://github.com/pytorch-labs/gpt-fast/, 2024.

- Miao, X., Oliaro, G., Zhang, Z., Cheng, X., Wang, Z., Wong, R. Y. Y., Chen, Z., Arfeen, D., Abhyankar, R., and Jia, Z. SpecInfer: Accelerating generative LLM serving with speculative inference and token tree verification. *arXiv preprint arXiv:2305.09781*, 2023.

- Monea, G., Joulin, A., and Grave, E. Pass: Parallel speculative sampling. *arXiv preprint arXiv:2311.13581*, 2023.

- Nallapati, R., Zhou, B., Gulcehre, C., Xiang, B., et al. Abstractive text summarization using sequence-to-sequence rnns and beyond. *arXiv preprint arXiv:1602.06023*, 2016.

- OpenAI, R. Gpt-4 technical report. arxiv 2303.08774. *View in Article*, 2(5), 2023.

- Sanh, V., Wolf, T., and Rush, A. Movement pruning: Adaptive sparsity by fine-tuning. *Advances in Neural Information Processing Systems*, 33:20378–20389, 2020.

- Santilli, A., Severino, S., Postolache, E., Maiorca, V., Mancusi, M., Marin, R., and Rodolà, E. Accelerating transformer inference for translation via parallel decoding. *arXiv preprint arXiv:2305.10427*, 2023.

- Saxena, A. Prompt lookup decoding, November 2023. URL https://github.com/apoorvumang/prompt-lookup-decoding/.

- Shen, S., Dong, Z., Ye, J., Ma, L., Yao, Z., Gholami, A., Mahoney, M. W., and Keutzer, K. Q-bert: Hessian based ultra low precision quantization of bert. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 34, pp. 8815–8821, 2020.

- Spector, B. and Re, C. Accelerating llm inference with staged speculative decoding. *arXiv preprint arXiv:2308.04623*, 2023.

- Stern, M., Shazeer, N., and Uszkoreit, J. Blockwise parallel decoding for deep autoregressive models. *Advances in Neural Information Processing Systems*, 31, 2018.

- Sun, H., Chen, Z., Yang, X., Tian, Y., and Chen, B. Triforce: Lossless acceleration of long sequence generation with hierarchical speculative decoding. *arXiv preprint arXiv:2404.11912*, 2024a.

- Sun, X., Ge, T., Wei, F., and Wang, H. Instantaneous grammatical error correction with shallow aggressive decoding. *arXiv preprint arXiv:2106.04970*, 2021.

- Sun, Z., Ro, J. H., Beirami, A., and Suresh, A. T. Optimal block-level draft verification for accelerating speculative decoding. *arXiv preprint arXiv:2403.10444*, 2024b.

- Sun, Z., Suresh, A. T., Ro, J. H., Beirami, A., Jain, H., and Yu, F. Spectr: Fast speculative decoding via optimal transport. *Advances in Neural Information Processing Systems*, 36, 2024c.

- Svirschevski, R., May, A., Chen, Z., Chen, B., Jia, Z., and Ryabinin, M. Specexec: Massively parallel speculative decoding for interactive llm inference on consumer devices. *arXiv preprint arXiv:2406.02532*, 2024.

- Taori, R., Gulrajani, I., Zhang, T., Dubois, Y., Li, X., Guestrin, C., Liang, P., and Hashimoto, T. B. Stanford alpaca: An instruction-following llama model. https://github.com/tatsu-lab/stanford_alpaca, 2023.

- Touvron, H., Lavril, T., Izacard, G., Martinet, X., Lachaux, M.-A., Lacroix, T., Rozière, B., Goyal, N., Hambro, E., Azhar, F., et al. Llama: Open and efficient foundation language models (2023). *arXiv preprint arXiv:2302.13971*, 2023.

- Xia, H., Yang, Z., Dong, Q., Wang, P., Li, Y., Ge, T., Liu, T., Li, W., and Sui, Z. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding, 2024.

- Yang, N., Ge, T., Wang, L., Jiao, B., Jiang, D., Yang, L., Majumder, R., and Wei, F. Inference with reference: Lossless acceleration of large language models. *arXiv preprint arXiv:2304.04487*, 2023a.

- Yang, S., Lee, G., Cho, J., Papailiopoulos, D., and Lee, K. Predictive pipelined decoding: A compute-latency trade-off for exact llm decoding. *arXiv preprint arXiv:2307.05908*, 2023b.

- Yi, H., Lin, F., Li, H., Ning, P., Yu, X., and Xiao, R. Generation meets verification: Accelerating large language model inference with smart parallel auto-correct decoding. *arXiv preprint arXiv:2402.11809*, 2024.

- Zadeh, A. H., Edo, I., Awad, O. M., and Moshovos, A. Gobo: Quantizing attention-based nlp models for low latency and energy efficient inference. In *2020 53rd Annual IEEE/ACM International Symposium on Microarchitecture (MICRO)*, pp. 811–824. IEEE, 2020.

- Zafrir, O., Boudoukh, G., Izsak, P., and Wasserblat, M. Q8bert: Quantized 8bit bert. In *2019 Fifth Workshop on Energy Efficient Machine Learning and Cognitive Computing-NeurIPS Edition (EMC2-NIPS)*, pp. 36–39. IEEE, 2019.

- Zhang, A., Wang, C., Wang, Y., Zhang, X., and Cheng, Y. Recurrent drafter for fast speculative decoding in large language models. *arXiv preprint arXiv:2403.09919*, 2024.

- Zhang, J., Wang, J., Li, H., Shou, L., Chen, K., Chen, G., and Mehrotra, S. Draft & verify: Lossless large language model acceleration via self-speculative decoding. *arXiv preprint arXiv:2309.08168*, 2023.

- Zhao, W., Huang, Y., Han, X., Xiao, C., Liu, Z., and Sun, M. Ouroboros: Speculative decoding with large model enhanced drafting. *arXiv preprint arXiv:2402.13720*, 2024.

- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E., et al. Judging llm-as-a-judge with mt-bench and chatbot arena. *arXiv preprint arXiv:2306.05685*, 2023.

- Zhou, Y., Lyu, K., Rawat, A. S., Menon, A. K., Rostamizadeh, A., Kumar, S., Kagy, J.-F., and Agarwal, R. Distillspec: Improving speculative decoding via knowledge distillation. In *The Twelfth International Conference on Learning Representations*, 2024. URL https://openreview.net/forum?id=rsY6J3ZaTF.

## A. Implementation Details

**Vanilla:** We use models from the Huggingface.transformers library with the PyTorch backend and pre-allocated KV cache. Other methods also use these models as their base.

**(Standard) Speculative Sampling:** We use the assisted generation feature from the HuggingFace Transformers library.

**PLD, Lookahead, Medusa, and Hydra:** We use the default settings and the officially released weights.

**EAGLE:** Vicuna and LLaMA2-Chat draft models use the officially released weights, while LLaMA3-Instruct is trained using the ShareGPT dataset (consistent with Medusa and Hydra).

**EAGLE-2:** For the 7B (8B), 13B, and 70B original LLMs, we set the total number of draft tokens to 60, 50, and 48, respectively, with a draft tree depth of 6, and select 10 nodes during the expansion phase.
