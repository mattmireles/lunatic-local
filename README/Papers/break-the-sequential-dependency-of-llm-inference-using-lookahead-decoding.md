# Break the Sequential Dependency of LLM Inference Using Lookahead Decoding

> **Paper metadata**
>
> - **Authors:** Yichao Fu, Peter Bailis, Ion Stoica, Hao Zhang
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2024-02-03
> - **Identifier:** arXiv:2402.02057v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2402.02057v1)
> - **Ingest source:** `README/Papers/pdfs/break-the-sequential-dependency-of-llm-inference-using-lookahead-decoding.pdf` ([PDF](https://arxiv.org/pdf/2402.02057))
> - **Source SHA-256:** `f448d302916d213547abc262397c004b093f3d493ee0a5a365791d64b0cf8218`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [Speculative Speculative Decoding](./speculative-speculative-decoding.md) — Identify the execution slack being spent on additional candidate tokens.
- [Scaling LLM Speculative Decoding: Non-Autoregressive Forecasting in Large-Batch Scenarios](./scaling-llm-speculative-decoding-non-autoregressive-forecasting-in-large-batch.md) — Identify the execution slack being spent on additional candidate tokens.
- **Papers:** [Scaling Up, Speeding Up: A Benchmark of Speculative Decoding for Efficient LLM Test-Time Scaling](./2025-sun-scaling-up-speeding-up-benchmark-speculative.md) — cites this paper (arXiv:2402.02057)
- **Papers:** [Speculative Decoding at Temperature Zero: A Scoped Safety-Invariance Screen with a 48,072-Sample Expansion](./2026-kadadekar-speculative-decoding-temperature-zero-scoped-safety.md) — cites this paper (arXiv:2402.02057)
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [REST: Retrieval-Based Speculative Decoding](./rest-retrieval-based-speculative-decoding.md) — cited in references (arXiv:2311.08252)
- **Papers:** [CATS: Cascaded Adaptive Tree Speculation for Memory-Limited LLM Inference Acceleration](./cats-cascaded-adaptive-tree-speculation-for-memory-limited-llm-inference.md) — cites this paper (arXiv:2402.02057)
- **Papers:** [CoDec: Prefix-Shared Decoding Kernel for LLMs](./codec-prefix-shared-decoding-kernel-for-llms.md) — cites this paper (arXiv:2402.02057)
- **Papers:** [Correctness Forensics for Batch Speculative Decoding: Diagnosing the Ragged Tensor Problem](./correctness-forensics-for-batch-speculative-decoding-diagnosing-the-ragged-tensor.md) — cites this paper (arXiv:2402.02057)
- **Papers:** [Dynamic Delayed Tree Expansion For Improved Multi-Path Speculative Decoding](./dynamic-delayed-tree-expansion-for-improved-multi-path-speculative-decoding.md) — cites this paper (arXiv:2402.02057)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cites this paper (arXiv:2402.02057)
- **Papers:** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — cites this paper (arXiv:2402.02057)
- **Papers:** [Grammar-as-a-Drafter: More Tokens per Speculative Decoding Step on Grammar-Constrained Structured Outputs](./grammar-as-a-drafter-more-tokens-per-speculative-decoding-step-on-grammar.md) — cites this paper (arXiv:2402.02057)
- **Papers:** [Greedy Multi-Path Block Verification for Faster Decoding in Speculative Sampling](./greedy-multi-path-block-verification-for-faster-decoding-in-speculative-sampling.md) — cites this paper (arXiv:2402.02057)
- **Papers:** [PLD+: Accelerating LLM inference by leveraging Language Model Artifacts](./pld-accelerating-llm-inference-by-leveraging-language-model-artifacts.md) — cites this paper (arXiv:2402.02057)
- **Papers:** [ResiSpec: Enhancing Multi-Candidate Speculative Sampling via Residual Distribution Shaping](./resispec-enhancing-multi-candidate-speculative-sampling-via-residual-distribution.md) — cites this paper (arXiv:2402.02057)
- **Papers:** [SpecHub: Provable Acceleration to Multi-Draft Speculative Decoding](./spechub-provable-acceleration-to-multi-draft-speculative-decoding.md) — cites this paper (arXiv:2402.02057)
- **Papers:** [SpecTr-GBV: Multi-Draft Block Verification Accelerating Speculative Decoding](./spectr-gbv-multi-draft-block-verification-accelerating-speculative-decoding.md) — cites this paper (arXiv:2402.02057)
- **Papers:** [The N-Grammys: Accelerating Autoregressive Inference with Learning-Free Batched Speculation](./the-n-grammys-accelerating-autoregressive-inference-with-learning-free-batched.md) — cites this paper (arXiv:2402.02057)

---

# Break the Sequential Dependency of LLM Inference Using LOOKAHEAD DECODING

Yichao Fu<sup>1</sup> Peter Bailis<sup>2</sup> Ion Stoica<sup>3</sup> Hao Zhang<sup>1</sup>

<sup>1</sup>UCSD <sup>2</sup>Google <sup>3</sup>UC Berkeley. Correspondence to: Hao Zhang <haozhang@ucsd.edu>.

## Abstract

Autoregressive decoding of large language models (LLMs) is memory bandwidth bounded, resulting in high latency and significant wastes of the parallel processing power of modern accelerators. Existing methods for accelerating LLM decoding often require a draft model (e.g., speculative decoding), which is nontrivial to obtain and unable to generalize. In this paper, we introduce LOOKAHEAD DECODING, an exact, parallel decoding algorithm that accelerates LLM decoding without needing auxiliary models or data stores. It allows trading per-step log(FLOPs) to reduce the number of total decoding steps, is more parallelizable on single or multiple modern accelerators, and is compatible with concurrent memory-efficient attention (e.g., FlashAttention). Our implementation of LOOKAHEAD DECODING can speed up autoregressive decoding by up to 1.8x on MT-bench and 4x with strong scaling on multiple GPUs in code completion tasks. Our code is avialable at https://github.com/hao-ai-lab/LookaheadDecoding

## 1. Introduction

Large language models (LLMs) are transforming the AI industry. As they are increasingly integrated into diverse applications such as search (Team et al., 2023) and chatbots (Ouyang et al., 2022), generating long sequences at low-latency using LLMs is becoming one significant requirement. However, current LLMs generate text based on (Touvron et al., 2023a;b; Jiang et al., 2023; OpenAI, 2023) autoregressive decoding, which falls short in efficiency, primarily for two reasons. First, autoregressive decoding generates only one token at a time. Hence, the overall generation time is proportional to the number of decoding steps. Second, each decoding step largely underutilizes the parallel processing capabilities of modern accelerators (e.g., GPUs). Given the pressing need for low latency in various applications, improving autoregressive decoding remains a central challenge.

Several approaches have been proposed – one such approach is speculative decoding (Chen et al., 2023; Leviathan et al., 2023) and its variants (He et al., 2023; Stern et al., 2018; Cai et al., 2024; Li et al., 2023; Liu et al., 2023; Miao et al., 2023). These methods all follow a guess-and-verify approach: they use a draft model to speculate several subsequent tokens and then use the original (base) LLM to verify these tokens in parallel. Since the draft model requires much fewer resources and the cost of verifying multiple tokens in parallel is similar to the cost of generating a single token, these methods can achieve considerable speedups. However, their speedups are bounded by the token acceptance rate (§4.1), i.e., the fraction of tokens generated by the draft model that passes the verification test of the base model. This is because every token that fails verification needs to be regenerated by the base model. In the worst case, if most proposed tokens fail verification, these methods may slow down the decoding process. Therefore, achieving a high acceptance rate is essential for these methods. Unfortunately, training a draft model to achieve a high acceptance rate is non-trivial, and the trained draft model does not generalize across base models and datasets.

To address these problems, this paper develops LOOKAHEAD DECODING. We build upon a key observation: autoregressive decoding can be equivalently formulated as solving a non-linear system via the fixed point Jacobi iteration method (§2), which we term as Jacobi decoding (Santilli et al., 2023). Each Jacobi decoding step can generate multiple tokens in parallel at different positions. Although these tokens may appear at incorrect positions, we can leverage this parallel generation approach to have the LLM generate several disjoint n-grams in parallel in a single step. These n-grams could potentially be integrated into future parts of the generated sequence, pending verification by the base model to maintain the output distribution.

LOOKAHEAD DECODING takes advantage of the particular characteristics of autoregressive decoding, which is bounded by the memory bandwidth–as each generated token depends on all tokens before it–rather than compute, by using the available cycles to generate and verify n-grams (subsequent tokens) at virtually no additional cost. In a nutshell, LOOKAHEAD DECODING consists of a lookahead branch that generates n-grams and a verification branch that verifies n-grams, both executing in a single step. To improve efficiency, we use an n-gram pool to cache the historical n-grams generated so far. This way, LOOKAHEAD DECODING can significantly reduce the latency of LLM inference just by exploiting the compute resources that autoregressive decoding would leave unused. More importantly, LOOKAHEAD DECODING scales with the compute – we show that it can linearly reduce the number of decoding steps relative to the log(FLOPs) allocated per step.

We have implemented the algorithm in both Python and CUDA, compatible with memory-efficient attention algorithms (e.g., FlashAttention (Dao, 2023)), and supports various sampling methods without changing the output distribution. We also scale it to multiple GPUs, resulting in Lookahead Parallelism. We evaluate LOOKAHEAD DECODING on the popular LLaMA-2 (Touvron et al., 2023b) models. It achieves 1.8x speedup on the challenging multi-turn chat dataset MT-Bench (Zheng et al., 2023) and up to 4x speedup in code completion tasks with Lookahead Parallelism on 8 GPUs. LOOKAHEAD DECODING showed significant potential in lowering the latency for latency-sensitive tasks. Our contributions are summarized as follows.

- We design LOOKAHEAD DECODING, a new lossless, parallel decoding algorithm to accelerate LLM inference without needing any auxiliary component.
- We reveal LOOKAHEAD DECODING’s scaling behavior: it linearly reduces the number of decoding steps according to per-step log(FLOPs). This enables tradeoffs between the number of decoding steps and per-step FLOPs, making it future-proof.
- We show it benefits from the latest memory-efficient attentions and is easily parallelizable by developing its distributed CUDA implementations.
- We evaluated LOOKAHEAD DECODING and demonstrate its effectiveness under different settings.

## 2. Background

In this section, we formulate both autoregressive and Jacobi decoding from the lens of solving nonlinear systems.

**Causal Attention in Decoder Models.** Most contemporary LLMs are composed of two core components: token-wise modules (including MLP and normalization (Ba et al., 2016; Zhang & Sennrich, 2019)) and attention (Vaswani et al., 2023) modules. Tokens interact with each other in the attention modules, while in other token-wise modules, they are processed without exchanging information with each other.

The attention layer encompasses three input elements: query **Q**, key **K**, and value **V**, with the *i*-th token in each denoted as **Q**<sub>*i*</sub>, **K**<sub>*i*</sub>, and **V**<sub>*i*</sub>, respectively. The attention layer executes the following operation: **O** = softmax(**QK**<sup>*T*</sup>)**V**. A lower triangular mask applied to **QK**<sup>*T*</sup> in causal attentions (specific to decoder models) ensures that **O**<sub>*i*</sub> is calculated only from **Q**<sub>*i*</sub> and **K**<sub>*j*</sub>, **V**<sub>*j*</sub> where *j* ≤ *i*. Because all other layers in the LLM perform token-wise operations, for any given model input **x** and output **o**, **o**<sub>*i*</sub> (*i*-th token in **o**) is exclusively influenced by **x**<sub>*j*</sub> (*j*-th token in **x**) where *j* ≤ *i*.

**Autoregressive Decoding in LLMs.** LLMs take discrete integer sequences as inputs, where each integer represents a token. We notate **x** = (*x*<sub>1</sub>, *x*<sub>2</sub>, ..., *x*<sub>*s*</sub>) ∈ ℕ<sup>*s*</sup> of length *s* as the input of the model, and **x**<sup>*t*</sup><sub>1:*m*</sub> = (*x*<sub>1</sub>, *x*<sub>2</sub>, ..., *x*<sub>*m*</sub>) to denote a slice of **x** of length *m* at step *t*. LLMs’ output characterizes the probability distribution of the next token. The probability for the *s*-th token (i.e., the output of the *s* − 1-th token) is decided by all previous input tokens, represented as *P*<sub>*M*</sub>(*x*<sub>*s*</sub>|**x**<sub>1:*s*−1</sub>). Then, the next token input *x*<sub>*s*</sub> is obtained by sampling from *P*<sub>*M*</sub>(*x*<sub>*s*</sub>|**x**<sub>1:*s*−1</sub>) using different methods (e.g., greedy, top-K, and top-P (Kool et al., 2020; Holtzman et al., 2020)). When using greedy sampling, the next token is selected by applying an argmax function on *P*<sub>*M*</sub>.

We define **x**<sup>0</sup> as the prompt tokens given by the user. The LLM needs to generate an output sequence (of length *m*) from **x**<sup>0</sup>. Denote *y*<sub>*i*</sub> as the token generated at step *i*. The autoregressive decoding process of *m* tokens can be seen as solving the following *m* problems one by one (assume greedy sampling):

$$
\begin{cases}
y_1 = \arg\max P_M(y_1 \mid x^0) \\
y_2 = \arg\max P_M(y_2 \mid y_1, x^0) \\
\cdots \\
y_m = \arg\max P_M(y_m \mid y_{1:m-1}, x^0)
\end{cases}
\tag{1}
$$

**Guess-And-Verify Paradigm.** The *Guess-And-Verify* decoding paradigm speculates multiple potential future tokens and subsequently confirms the correctness of these speculations within a single decoding step. Take speculative decoding with greedy sampling as an example: at step *t*, with the prompt **x**<sup>0</sup> and tokens **y**<sub>1:*t*−1</sub> generated so far, we can use a draft model to autoregressively generate a draft sequence **y**<sub>*t*:*t*+*n*−1</sub> of length *n*. Because **y**<sub>*t*:*t*+*n*−1</sub> is known a priori, we then use the LLM to solve Eqs 2 *in parallel*, obtaining **y**′<sub>*t*:*t*+*n*</sub>. Then, we verify if *y*<sub>*t*+*i*</sub> is equal to *y*′<sub>*t*+*i*</sub> for each *i* from *i* = 0 to *i* = *n* − 1. If there is a match, we accept this token and proceed; otherwise, we stop checking and drop subsequent tokens. Finally, we update **y** with all accepted tokens.

$$
\begin{cases}
y'_t = \arg\max P_M(y_t \mid y_{1:t-1}, x^0) \\
y'_{t+1} = \arg\max P_M(y_{t+1} \mid y_{1:t}, x^0) \\
\cdots \\
y'_{t+n} = \arg\max P_M(y_{t+n} \mid y_{1:t+n-1}, x^0)
\end{cases}
\tag{2}
$$

As stated in §1, these approaches depend on a good draft model, which is hard to obtain and cannot generalize.

**Jacobi Decoding.** By notating *f*(*y*<sub>*i*</sub>, **y**<sub>1:*i*−1</sub>, **x**<sup>0</sup>) = *y*<sub>*i*</sub> − argmax *P*<sub>*M*</sub>(*y*<sub>*i*</sub>|**y**<sub>1:*i*−1</sub>, **x**<sup>0</sup>), we can transform Eqs 1 into the following non-linear system of equations (Song et al., 2021; Santilli et al., 2023):

$$
\begin{cases}
f(y_1, x^0) = 0 \\
f(y_2, y_1, x^0) = 0 \\
\cdots \\
f(y_m, y_{1:m-1}, x^0) = 0
\end{cases}
\tag{3}
$$

We can solve this non-linear system using Jacobi iteration by iteratively updating all *y*<sub>*i*</sub> from a random initial guess **y**<sup>0</sup>, along the *trajectory* **y**<sup>1</sup>, ..., **y**<sup>*t*</sup>, ..., until converging to the fixed point solution **y**<sup>*m*</sup>. We detail this algorithm, termed as *Jacobi decoding*, in Appendix Algorithm 1. This process guarantees to return the solution of all *m* variables *y*<sub>*i*</sub> in *at most m* iterations, as the very first token of each Jacobi update matches autoregressive decoding. Sometimes, more than one token might be correctly generated in a single iteration, potentially reducing the number of decoding steps. It is worth noting that, as **y**<sup>*t*</sup> is generated based on the past value **y**<sup>*t*−1</sup> on the trajectory, any two adjacent tokens from **y**<sup>*t*−1</sup> and **y**<sup>*t*</sup> can form a meaningful 2-gram.

**Limitations of Jacobi Decoding.** Empirically, we observe Jacobi decoding can hardly reduce decoding steps, even if it can generate multiple tokens per step. This is because the generated tokens are often put in the wrong positions of the sequence, and correctly placed tokens are frequently replaced by subsequent Jacobi iterations. These prevent it from achieving wall-clock speedup.

Figure 1: Workflow of LOOKAHEAD DECODING with *W* = 5, *N* = 3, and *G* = 2. For each decoding step, we do the following. (1) Generate one token at each position in the lookahead branch; (2) Verify and accept 3-grams (searched from the 3-gram pool) with the verification branch; (3) Collect and cache newly generated 3-grams in the pool from lookahead branch trajectories. (4) Update the lookahead branch to maintain a fixed window size.

## 3. LOOKAHEAD DECODING

LOOKAHEAD DECODING leverages Jacobi decoding’s ability to generate many tokens in one step but addresses its limitation. Fig. 1 illustrates its workflow. The key design in LOOKAHEAD DECODING is to keep track of the trajectory of Jacobi decoding and generate *n*-gram from this trajectory. This is achieved by maintaining a fixed-sized 2D window, with the two dimensions corresponding to the sequence and the time axis, respectively, to generate multiple disjoint *n*-grams from the Jacobi iteration trajectory in parallel. We call this process the *lookahead branch*. In addition, LOOKAHEAD DECODING introduces an *n*-gram pool to cache these *n*-grams generated along the trajectory. Promising *n*-gram candidates are verified later by a designed *verification branch* to preserve the LLM’s output distribution; if passing verification, those disjoint n-grams are integrated into the sequence. The detailed algorithm is shown in Algorithm 2 in Appendix.

### 3.1. Lookahead Branch

LOOKAHEAD DECODING uses a fixed-sized 2D window for efficient *n*-gram generation. In contrast to the original Jacobi decoding, which only uses the history tokens from the last step (or equivalently, it generates 2-grams), LOOKAHEAD DECODING generates many *n*-grams, with *n* ≥ 2, in parallel by using the *n* − 1 past steps’ history tokens, effectively leveraging more information from the trajectory. The fixed-sized 2D window in the lookahead branch is characterized by two parameters: (1) *W* defines the *lookahead* size into future token positions to conduct parallel decoding; (2) *N* defines the *lookback* steps into the past Jacobi trajectory to retrieve *n*-grams. See Algorithm 2 for a detailed process.

An example of the lookahead branch with *W* = 5 and *N* = 4 is in Fig. 2 (b), in which we look back *N* − 1 = 3 steps and look ahead 5 tokens for each step. The blue token with the digit 0 is the current step’s (*t*) input, and the orange, green, and red tokens were generated in previous lookahead branches at steps *t* − 3, *t* − 2, and *t* − 1, respectively. The digit on each token shows its relative position to the current input (i.e., the blue one labeled as 0). In the present stage, we perform a modified Jacobi iteration to generate new tokens for all 5 positions, following the trajectory formed by the preceding 3 steps. Once generated, we collect and cache them in the *n*-gram pool (*n* = 4) – for instance, a 4-gram consists of the orange token at position 1, the green token at position 2, the red token at position 3, and a newly generated token.

The most outdated tokens in both dimensions (time and sequence) will be removed, and newly generated tokens will be appended to the lookahead branch to maintain a fixed window size for each step. For example, we will remove all orange and green tokens with position 1 in Fig. 2. We then form a new lookahead branch with green tokens with indices 2, 3, 4, 5, all red tokens, and all newly generated tokens for the next step.

### 3.2. Verification Branch

LOOKAHEAD DECODING preserves the output distribution via its verification branch. We first discuss how to verify in greedy sampling. Recall in speculative decoding: the verification is performed by sending the draft tokens to the LLM to get an output for each draft token, then progressively checking if the last token’s corresponding output, generated by the target LLM, exactly matches the draft token itself (§2). The verification branch in LOOKAHEAD DECODING resembles this process, despite verifying many draft *n-gram* candidates in parallel. In particular, We first look up from the *n*-gram pool for “promising” *n*-grams – by checking if a *n*-gram starts with a token that exactly matches the last token of the current ongoing sequence. We then use the LLM to verify all these n-grams in parallel, following a similar fashion as in speculative decoding. See Algorithm 3 in the Appendix for the detailed procedures.

We next discuss how to support more advanced sampling. Previous research (Miao et al., 2023) has developed efficient tree-based verification for speculative decoding with sampling support, where multiple draft sequences derived from a token tree can be verified in parallel. However, it does not apply to LOOKAHEAD DECODING as our verification works on disjoint *n*-grams instead of trees. We improve it by progressively verifying along the *n*-gram length and removing *n*-grams with mismatched prefixes. Besides, speculative decoding style verification requires the probability distribution where the *draft token* is sampled to update the probability distribution when the draft token is rejected. Because we store all *n*-grams in a pool instead of discarding them each step, we would need huge memory to store the probability distributions (each of vocabulary size) for the entire n-gram pool. The key to overcome this is to leverage the mechanism that the verification is indifferent to how draft tokens were sampled – different sampling methods (e.g., greedy sampling) only influence the acceptance rate but keep the output distribution. We can force greedy sampling at the n-gram generation (lookahead branch), in which the probability distribution degenerates into a one-hot vector. Hence we only need to store which token is selected. We elaborate the approach in Algorithm 4, prove its correctness in Appendix B, and verify its quality and speedups in §5.3.

It is expected to have an increasingly large *n*-gram cache hence a growing verification branch as decoding progresses. We set a cap of *G* to limit the maximum number of promising candidates run in parallel in the verification branch to manage the verification cost. Empirically we suggest to set *G* proportional to *W* to balance generation and verification. In practice, we simply set *G* = *W*.

Figure 2: (a) Causal mask for decoder models. (b) Attention mask for LOOKAHEAD DECODING with *W* = 5, *N* = 4, and *G* = 2. Digits on tokens indicate relative positions.

### 3.3. Decode, Predict, and Verify in The Same Step

At execution, the lookahead and verification branches can be integrated into one decoding step to leverage parallel processing. This requires a designated attention mask, as shown in Fig. 2 (b). This attention mask is straightforwardly derived following the principle that each token is only visible to the tokens with a larger position index than itself (§2). For example, only the green token at position 5 and all orange tokens are visible to the red token 6. The tokens in the lookahead branch are not visible to the tokens in the verification branch, and vice versa.

**Integration with FlashAttention.** FlashAttention (Dao et al., 2022; Dao, 2023) can vastly accelerate the training and inference of LLMs by saving memory I/O on the slow memory hierarchy. It forces a causal mask (e.g., Fig. 2 (a)) to avoid all token interactions outside a lower triangular scope, which is not suitable for LOOKAHEAD DECODING as we take a more subtle attention mask (e.g., Fig. 2 (b)) for different *W*, *N*, and *G*. To solve this, we hardcode LOOKAHEAD DECODING’s attention pattern with adjustable *W*, *N*, and *G* in FlashAttention. Applying FlashAttention to LOOKAHEAD DECODING brings about 20% end-to-end speedup compared to a straightforward implementation on top of native PyTorch in our experiments (§5.2).

### 3.4. Lookahead Parallelism

LOOKAHEAD DECODING is easy to parallelize on multiple GPUs for both lookahead and verification branches. Parallelizing the lookahead branch is achieved by noting that the lookahead computation is composed of several disjoint branches. For example, the branch with green 1 and red 2 tokens does not have interaction with the branch with the tokens green 3 and red 4 in Fig. 2 (b). We can put these disjoint branches onto different GPUs without introducing communication during the inference computation. Parallelizing the verification branch is done by assigning multiple *n*-gram candidates to different devices. Because the verification of each candidate, by design, is independent of others, this will not cause communication.

Fig. 3 shows an example of parallelizing the lookahead branch and verification branch in Fig. 2 (b) to four GPUs. This workload allocation will have the orange token 0,1,2,3 and the input token 0 be redundantly placed and computed. However, it can essentially save communication volume during the whole forward pass. We only need to synchronize the generated tokens on each device after the forward pass. We can further scale the *W*, *N*, and *G* with multiple GPUs’ increased FLOPs to obtain a lower latency according to LOOKAHEAD DECODING’s scalability (§4).

Figure 3: Distribute the workload of the lookahead branch and verification branch in Fig 2 (b) to 4 GPUs with lookahead parallelism, which can avoid communication during the forward pass.

We name this new parallelism as *lookahead parallelism* (LP). Unlike previous parallelism methods (including pipeline and tensor parallelisms) that shard the model parameters or states across different GPUs, LP maintains an entire copy of the model for each GPU (thus needing more memory) and allows distributing tokens to different GPUs. Hence, LP is advantageous in inference as it introduces near-zero communication per step while existing model parallelism methods (Narayanan et al., 2021; Shoeybi et al., 2019) involve a large communication overhead on the critical path of each decoding step.

## 4. Scaling Law of LOOKAHEAD DECODING

Since LOOKAHEAD DECODING introduces flexible parameters *W* and *N* associated with the cost of each parallel decoding step. This section investigates the scaling law between compute FLOPs and the theoretical speedup, and compares it to speculative decoding.

### 4.1. Estimating Speedup for Speculative Decoding

Speculative decoding uses the draft model to speculate one token sequence at each step. We represent the probability of each token in the sequence passing the verification of the LLM by *β* (acceptance rate) and notate its expectation *E*(*β*) = *α*. If we use the draft model to guess *γ* tokens per step, the expectation of the number of accepted tokens is denoted as (Leviathan et al., 2023):

$$
E(\#\text{tokens}) = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}.
\tag{4}
$$

Instead of speculating one sequence every time, we would speculate *b* sequences. We assume that *b* sequences, each of *γ* tokens, are sampled as each token will have the same acceptance rate of *β*. Under this setting, the expectation of the number of accepted tokens is denoted as follows:

$$
E(\#\text{tokens}) = (\gamma + 1) - \sum_{i=1}^{\gamma} (1 - \alpha^i)^b.
\tag{5}
$$

See derivations in Appendix C for Eq. 4 and Eq. 5. Note that when *b* = 1, Eq. 5 falls back to Eq. 4.

### 4.2. Estimating Speedup for LOOKAHEAD DECODING

We define the *S* = *step compression ratio* as the number of autoregressive steps divided by the number of LOOKAHEAD DECODING steps to generate the same length of the sequence. As the number of generated tokens equals the autoregressive steps, it can be denoted as:

$$
S = \frac{\#\text{generated tokens}}{\#\text{LOOKAHEAD DECODING steps}}
\tag{6}
$$

LOOKAHEAD DECODING speculates *b* sequences every time as in Eq. 5. In each step, we will search *n*-grams in the pool starting with the current input token and have at most *G* speculations of length *N* − 1. As we set *G* = *W* (§3.2), we have *G* = *W* = *b* and *N* − 1 = *γ* using the notations in Eq. 5. In practice, we cannot expect each step to have equally good speculations (i.e., acceptance rate with *E*(*β*) = *α*). We assume that, on average, for every *f* step, we have one good speculation with *E*(#*tokens*) tokens accepted, and for the other *f* − 1 steps, we fall back to autoregressive decoding due to bad speculations. We use this *f* to bridge *S* and *E*(#*tokens*) per step as follows:

$$
S = (f - 1 + E(\#\text{tokens}))/f.
\tag{7}
$$

We can plot the curve indicated by our formulation with one specific setting as in Fig. 4 (b). We find that the trend of our empirical experiments (LLaMA-2-Chat-7B on MT-Bench with *G* = *W* as in Fig. 4 (a)) align well with the formulation to some extent. From this formulation, we conclude that we can linearly reduce the number of decoding steps according to per-step log(*b*) given a large enough *γ*. In contrast to speculative decoding, LOOKAHEAD DECODING will not meet an upper bound indicated in Eq. 4 by simultaneously increasing *γ* and *b*. This reveals the *scaling law* of LOOKAHEAD DECODING to linearly reduce decoding steps according to per-step log(FLOPs) given a large enough *N*, since per-step FLOPs is roughly proportional to the number of input tokens (i.e., (*W* + *G*) ∗ (*N* − 1)). The scaling law also suggests LOOKAHEAD DECODING’s strong scaling to multiple GPUs, in which we can obtain an even greater per-token latency reduction by using more FLOPs, which is advantageous for latency-sensitive tasks.

Figure 4: (a) Relation of *W, N, G* and *S* for LLaMA-2-Chat-7B on MT-Bench. (b) When we assume a setting with *α* = 0.425 and *f* = 3.106, the trend of our formulation.

## 5. Evaluation Results

**Model and testbed.** We used various versions of the LLaMA-2 (Touvron et al., 2023b) and CodeLlama (Roziere et al., 2023) models, including the 7B, 13B, 34B, and 70B sizes, on two GPU setups *S1* and *S2*. *S1* is equipped with NVIDIA A100 GPUs with 80GB of memory. On *S1*, the 7B, 13B, and 34B models are deployed on a single A100, while the 70B model utilizes 2 A100s with pipeline parallelism supported by Accelerate (Gugger et al., 2022). *S2* is a DGX machine with 8 NVIDIA A100 GPUs with 40GB memory and NVLink. All models serve with FP16 precision and batch of 1 if not specified (Cai et al., 2024; He et al., 2023).

**Datasets.** We benchmarked LOOKAHEAD DECODING’s performance across a broad spectrum of datasets and tasks. MT-Bench (Zheng et al., 2023) is a diverse set of multi-turn questions with many *unique tokens*. GSM8K (Cobbe et al., 2021) contains a set of math questions, in which we use the first 1k questions. HumanEval (Chen et al., 2021) covers both code completion and infilling tasks. We also test on MBPP (Austin et al., 2021) dataset for instruction-based code generation, and on ClassEval (Du et al., 2023) for class-level code completion. To control generation length in code generation tasks, we set the maximum sequence length to 512 and 2,048 on HumanEval and ClassEval, respectively, aligned with prior setups (Ben Allal et al., 2022; Du et al., 2023). Tab. 1 lists detailed settings. In addition, we validate the effectiveness of sampling (§3.2) on XSum (Narayan et al., 2018) and CNN/Daily Mail (See et al., 2017) datasets.

Table 1: Experimental settings for §5.1 and §5.2.

| SERVER | PARALLEL. | MODEL | MODEL SIZE | DATASET |
|---|---|---|---|---|
| *S1* | W/O LP | LLAMA-2-CHAT | 7B, 13B, 70B | MT-BENCH |
| | | CODELLAMA | 7B, 13B, 34B | HUMANEVAL |
| | | CODELLAMA-INST | 7B, 13B, 34B | MBPP, GSM8K |
| *S2* | W/ LP | LLAMA-2-CHAT | 7B, 13B | MT-BENCH |
| | | CODELLAMA | 7B, 13B | HUMANEVAL |
| | | CODELLAMA-PYTHON | 7B, 13B | CLASSEVAL |

**Baseline Settings.** Our primary baseline is HuggingFace’s implementation of greedy search (Wolf et al., 2020). Additionally, we employ FlashAttention (Dao et al., 2022; Dao, 2023) as a stronger baseline to assess the performance of FlashAttention empowered LOOKAHEAD DECODING. In distributed settings, we evaluate LP against TP (supported by deepspeed (Aminabadi et al., 2022)) and PP (supported by accelerate (Gugger et al., 2022)). We measure the throughput of single batch inference against these baseline settings (Cai et al., 2024; He et al., 2023).

### 5.1. End-to-end Performance

Fig. 5 shows the end-to-end performance of LOOKAHEAD DECODING when compared with HuggingFace’s implementation of greedy search on *S1*. The used tasks and models are shown in Tab. 1. Across various datasets, LOOKAHEAD DECODING demonstrates a 1.5x-2.3x speedup. Generally, our method exhibits better performance in code completion tasks (e.g., 2.3x), given the higher occurrence of repetitive tokens during code completions, making predictions easier. Besides, smaller models also exhibit a higher speedup when compared to larger models. This is because LOOKAHEAD DECODING trades per-step FLOPs with a step compression ratio (§4). A larger model requires more FLOPs and quickly hits the GPU FLOPs cap compared to a smaller model. So, it shows a lower ability to compress decoding steps given the same GPU setting.

Figure 5: Throughput of LOOKAHEAD DECODING on various dataset without FlashAttention and distributed serving

### 5.2. Performance with LP and FlashAttention

We evaluated the performance of LOOKAHEAD DECODING with LP and FlashAttention augmentation on *S2* with greedy search. The used tasks and models are shown in Tab. 1. The results for the 7B and 13B models are in Fig. 6 and Fig. 7, respectively. FlashAttention speeds up the PyTorch implementation of LOOKAHEAD DECODING by 20%. Notably, FlashAttention-integrated LOOKAHEAD DECODING shows 1.8x speedups for the 7B model on MT-Bench compared with autoregressive decoding with FlashAttention (i.e., 1.9x vs 1.07x in Fig. 6). We did a strong scaling of the workloads to multiple GPUs for distributed settings (i.e., increasing GPUs but not increasing workloads). The multiple GPU settings of both TP (w/ DeepSpeed) and PP (w/ Accelerate) bring slowdowns (i.e., 0.75x-0.82x). The results echos DeepSpeed’s documentation (dee, 2023). However, with LOOKAHEAD DECODING, we can further utilize the FLOPs of multiple GPUs to reduce the inference latency (e.g., 4x on ClassEval).

Figure 6: Throughput of LOOKAHEAD DECODING with multiple GPUs and FlashAttention for 7B models

Figure 7: Throughput of LOOKAHEAD DECODING with multiple GPUs and FlashAttention for 13B models

Table 2: Sampling with LOOKAHEAD DECODING on CNN/Daily Mail and XSum. A temperature (Temp.) of 0.0 equals greedy search. “AR.” is autoregressive and “LA.” is LOOKAHEAD DECODING. Rouge scores, speedups against autoregressive, and compression ratio (*S*) are reported.

| DATASET | TEMP. | METHOD | ROUGE-1 | ROUGE-2 | ROUGE-L | SPEEDUPS | *S* |
|---|---|---|---|---|---|---|---|
| CNN. | 1.0 | AR. | 36.55 | 13.20 | 22.68 | 1.00X | 1.00X |
| | | LA. | 36.53 | 13.27 | 22.71 | 1.46X | 1.64X |
| | 0.0 | AR. | 37.79 | 14.59 | 23.96 | 1.00X | 1.00X |
| | | LA. | 37.79 | 14.59 | 23.96 | 1.57X | 1.72X |
| XSUM | 1.0 | AR. | 19.15 | 4.53 | 12.84 | 1.00X | 1.00X |
| | | LA. | 19.20 | 4.53 | 12.87 | 1.50X | 1.67X |
| | 0.0 | AR. | 19.38 | 4.78 | 13.05 | 1.00X | 1.00X |
| | | LA. | 19.39 | 4.79 | 13.06 | 1.60X | 1.77X |

Table 3: Compare the effectiveness of both lookahead and verification branch on MT-Bench on A100. FlashAttention is activated. We show the speedups against autoregressive decoding and the compression ratio (*S*).

| TAG | SETTING (N, W, G) | *Prompt as Ref.* | SPEEDUPS | *S* |
|---|---|---|---|---|
| ① | AUTOREGRESSIVE | ✗ | 1.00X | 1.00 |
| ② | PROMPT LOOKUP | ✓ | 1.44X | 1.55 |
| ③ | (10, 1, 3) | ✓ | 1.36X | 1.45 |
| ④ | (5, 1, 10) | ✓ | 1.36X | 1.51 |
| ⑤ | (5, 1, 30) | ✗ | 1.04X | 1.12 |
| ⑥ | (5, 1, 30) | ✓ | 1.46X | 1.59 |
| ⑦ | (5, 30, 1) | ✗ | 1.61X | 1.79 |
| ⑧ | (5, 15, 15) | ✗ | 1.78X | 1.96 |
| ⑨ | (5, 15, 15) | ✓ | **1.88X** | **2.05** |

### 5.3. Generation Quality of LOOKAHEAD DECODING

We assess the generation quality of LOOKAHEAD DECODING on LLaMA-2-7B-Chat model with the prompts in Appendix D on summarization datasets (Chen et al., 2023; Leviathan et al., 2023) in Tab. 2. Whether the sampling is activated, LOOKAHEAD DECODING can reserve the output distribution quality, which is evaluated in rouge-1, rouge-2, and rouge-L (Lin, 2004), while achieving 1.46x-1.60x speedups compared with autoregressive decoding. Using sampling gives smaller speedups as the acceptance ratio is lower according to the sampling verification algorithm 4, which aligns with the results in the previous research (Chen et al., 2023; Leviathan et al., 2023). We further verify that using greedy sampling and advanced integrations will not change the generation quality in Appendix E.

### 5.4. Ablation Study

In this section, we study the importance of the lookahead and verification branch in achieving a high speedup. We experiment on LLaMA-2-7B-Chat and MT-Bench on *S1* with various settings. The results are shown in Tab. 3.

We ablate the *importance of lookahead branch* by comparing the performance of using a lookahead branch to the recent methods of using *prompts as reference* (Yang et al., 2023; Saxena, 2023). This comparison assumes that LOOKAHEAD DECODING does not use the prompt to build the n-gram pool. We use the implementation in transformers v4.37 of prompt lookup as a baseline (②, with prompt lookup num tokens=10). We also use prompt to build n-gram pool to augment LOOKAHEAD DECODING (③④⑥⑨). The results show that although using a minimal lookahead branch (*W* = 1) with various *N, G* settings (③④⑤⑥) can obtain a decent speedup on MT-Bench, it is still not as good as using balanced branches (⑧). We can find that prompt lookup can surpass *prompt as reference* implementation in LOOKAHEAD DECODING. This is because our method checks if n-gram starts with one token that exactly matches the last generated token while prompt lookup in transformers v4.37 checks several starting tokens for a better speculation.

We ablate the *importance of verification branch* by reporting the speedup of using a tiny verification branch and a large lookahead branch (⑦, *G* = 1) . It shows lower performance due to lower potential in accepting speculations compared with a balanced branches (⑧).

Besides, our evaluation shows that using *prompt as reference* can further boost LOOKAHEAD DECODING (⑧ and ⑨). We have integrated them in our implementation.

### 5.5. Discussion and Limitation

Table 4: Good Config. of LOOKAHEAD DECODING on A100 GPUs with *G* = *W*.

| MODEL | WINDOW SIZE (*W*) | N-GRAM SIZE (*N*) |
|---|---|---|
| 7B | 15 | 5 |
| 13B | 10 | 5 |
| 34B | 7 | 5 |

The main limitation of LOOKAHEAD DECODING is that it requires extra computations. Our experimental results show that on A100, the configuration in Tab. 4 works near optimally in most cases for single batch serving. Because the per-step FLOPs are roughly proportional to the number of per-step input tokens, which is (*W* + *G*) ∗ (*N* − 1). If we ignore the attention cost’s increase with sequence length, the 7B, 13B, and 34B models require 120x, 80x, and 56x extra FLOPs per step, respectively. Since the LLM decoding is memory bandwidth-bound rather than compute-bound, these extra FLOPs only turn into a limited wall-clock slowdown for each step.

Given this, LOOKAHEAD DECODING needs large surplus FLOPs to obtain high speedups. Running in compute-bound environments (e.g., serving with a large batch size) may cause slowdowns. Another example is shown in Fig. 8, where lower speedup is observed when the GPU’s cap FLOPs is smaller (e.g., on RTX 3090 GPUs).

Figure 8: Compression ratio(*S*) and speedups of LOOKAHEAD DECODING on RTX 3090 and A100 with *N* = 5, all with FlashAttention. The blue and orange curves of *S* overlap as the device does not affect the ratio.

Based on §4, we need to exponentially increase the per-step FLOPs to obtain a linear reduction in decoding steps. Hence, the setting in Tab. 4 faces a diminishing return. However, when FLOPs are not rich, we see that a gentle speedup (e.g., 30% on RTX 3090 and > 50% on A100) on MT-Bench easily achievable, as in Fig. 8, which is a free lunch that requires no extra model, training, or changing the output distribution.

## 6. Related Work

Speculative decoding (Chen et al., 2023; Leviathan et al., 2023) pioneer in speedup autoregressive decoding with a draft model. Different methods for obtaining speculations are researched. Specinfer (Miao et al., 2023) uses many draft models obtained from distillation, quantization, and pruning to conduct speculations together. Medusa (Cai et al., 2024), OSD (Liu et al., 2023), and EAGLE (Li et al., 2023) use training to obtain a draft model. REST (He et al., 2023) uses the finetuning dataset itself as a datastore to lookup speculations, while other works (Yang et al., 2023; Saxena, 2023) uses prompt as a reference for speculations. Different from these methods, LOOKAHEAD DECODING uses LLM’s parallel generation ability for speculations. Sampling methods are also researched. Specinfer maintains output distribution by a tree-based sampling algorithm. Medusa uses a typical acceptance scheme to accelerate when the temperature is large but does not persist on an exact output distribution. LOOKAHEAD DECODING follows Specinfer to maintain output distribution but with multiple disjoint n-grams.

## 7. Conclusion

In this paper, we present LOOKAHEAD DECODING to parallelize the autoregressive decoding of LLMs without changing the output distribution. It shows notable speedup without a draft model and can linearly decrease the decoding steps with exponential investment in per-step FLOPs.

## References

- Automatic tensor parallelism for huggingface models, 2023. URL https://www.deepspeed.ai/tutorials/automatic-tensor-parallelism.
- Aminabadi, R. Y., Rajbhandari, S., Awan, A. A., Li, C., Li, D., Zheng, E., Ruwase, O., Smith, S., Zhang, M., Rasley, J., et al. Deepspeed-inference: enabling efficient inference of transformer models at unprecedented scale. In *SC22: International Conference for High Performance Computing, Networking, Storage and Analysis*, pp. 1–15. IEEE, 2022.
- Austin, J., Odena, A., Nye, M., Bosma, M., Michalewski, H., Dohan, D., Jiang, E., Cai, C., Terry, M., Le, Q., and Sutton, C. Program synthesis with large language models, 2021.
- Ba, J. L., Kiros, J. R., and Hinton, G. E. Layer normalization. *arXiv preprint arXiv:1607.06450*, 2016.
- Ben Allal, L., Muennighoff, N., Kumar Umapathi, L., Lipkin, B., and von Werra, L. A framework for the evaluation of code generation models. https://github.com/bigcode-project/bigcode-evaluation-harness, 2022.
- Cai, T., Li, Y., Geng, Z., Peng, H., Lee, J. D., Chen, D., and Dao, T. Medusa: Simple llm inference acceleration framework with multiple decoding heads, 2024.
- Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., and Jumper, J. Accelerating large language model decoding with speculative sampling. *arXiv preprint arXiv:2302.01318*, 2023.
- Chen, M., Tworek, J., Jun, H., Yuan, Q., de Oliveira Pinto, H. P., Kaplan, J., Edwards, H., Burda, Y., Joseph, N., Brockman, G., Ray, A., Puri, R., Krueger, G., Petrov, M., Khlaaf, H., Sastry, G., Mishkin, P., Chan, B., Gray, S., Ryder, N., Pavlov, M., Power, A., Kaiser, L., Bavarian, M., Winter, C., Tillet, P., Such, F. P., Cummings, D., Plappert, M., Chantzis, F., Barnes, E., Herbert-Voss, A., Guss, W. H., Nichol, A., Paino, A., Tezak, N., Tang, J., Babuschkin, I., Balaji, S., Jain, S., Saunders, W., Hesse, C., Carr, A. N., Leike, J., Achiam, J., Misra, V., Morikawa, E., Radford, A., Knight, M., Brundage, M., Murati, M., Mayer, K., Welinder, P., McGrew, B., Amodei, D., McCandlish, S., Sutskever, I., and Zaremba, W. Evaluating large language models trained on code, 2021.
- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., and Schulman, J. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.
- Dao, T. FlashAttention-2: Faster attention with better parallelism and work partitioning. 2023.
- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., and Re, C. FlashAt-´ tention: Fast and memory-efficient exact attention with IO-awareness. In *Advances in Neural Information Processing Systems*, 2022.
- Du, X., Liu, M., Wang, K., Wang, H., Liu, J., Chen, Y., Feng, J., Sha, C., Peng, X., and Lou, Y. Classeval: A manuallycrafted benchmark for evaluating llms on class-level code generation, 2023.
- Gugger, S., Debut, L., Wolf, T., Schmid, P., Mueller, Z., Mangrulkar, S., Sun, M., and Bossan, B. Accelerate: Training and inference at scale made simple, efficient and adaptable. https://github.com/huggingface/accelerate, 2022.
- He, Z., Zhong, Z., Cai, T., Lee, J. D., and He, D. Rest: Retrieval-based speculative decoding. *arXiv preprint arXiv:2311.08252*, 2023.
- Holtzman, A., Buys, J., Du, L., Forbes, M., and Choi, Y. The curious case of neural text degeneration, 2020.
- Jiang, A. Q., Sablayrolles, A., Mensch, A., Bamford, C., Chaplot, D. S., Casas, D. d. l., Bressand, F., Lengyel, G., Lample, G., Saulnier, L., et al. Mistral 7b. *arXiv preprint arXiv:2310.06825*, 2023.
- Kool, W., van Hoof, H., and Welling, M. Ancestral gumbeltop-k sampling for sampling without replacement. *Journal of Machine Learning Research*, 21(47):1–36, 2020. URL http://jmlr.org/papers/v21/19-985.html.
- Leviathan, Y., Kalman, M., and Matias, Y. Fast inference from transformers via speculative decoding. In *International Conference on Machine Learning*, pp. 19274–19286. PMLR, 2023.
- Li, Y., Zhang, C., and Zhang, H. Eagle: Lossless acceleration of llm decoding by feature extrapolation, December 2023. URL https://sites.google.com/view/eagle-llm.
- Lin, C.-Y. ROUGE: A package for automatic evaluation of summaries. In *Text Summarization Branches Out*, pp. 74–81, Barcelona, Spain, July 2004. Association for Computational Linguistics. URL https://www.aclweb.org/anthology/W04-1013.
- Liu, X., Hu, L., Bailis, P., Stoica, I., Deng, Z., Cheung, A., and Zhang, H. Online speculative decoding, 2023.
- Miao, X., Oliaro, G., Zhang, Z., Cheng, X., Wang, Z., Wong, R. Y. Y., Zhu, A., Yang, L., Shi, X., Shi, C., Chen, Z., Arfeen, D., Abhyankar, R., and Jia, Z. Specinfer: Accelerating generative large language model serving with speculative inference and token tree verification, 2023.
- Narayan, S., Cohen, S. B., and Lapata, M. Don’t give me the details, just the summary! Topic-aware convolutional neural networks for extreme summarization. In *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing*, Brussels, Belgium, 2018.
- Narayanan, D., Shoeybi, M., Casper, J., LeGresley, P., Patwary, M., Korthikanti, V. A., Vainbrand, D., Kashinkunti, P., Bernauer, J., Catanzaro, B., Phanishayee, A., and Zaharia, M. Efficient large-scale language model training on gpu clusters using megatron-lm, 2021.
- OpenAI. Gpt-4 technical report, 2023.
- Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., Zhang, C., Agarwal, S., Slama, K., Ray, A., et al. Training language models to follow instructions with human feedback. *Advances in Neural Information Processing Systems*, 35:27730–27744, 2022.
- Roziere, B., Gehring, J., Gloeckle, F., Sootla, S., Gat, I., Tan, X. E., Adi, Y., Liu, J., Remez, T., Rapin, J., et al. Code llama: Open foundation models for code. *arXiv preprint arXiv:2308.12950*, 2023.
- Ruan, J. T., Sabir, F., and Chopra, P. Best prompting practices for using the llama 2 chat llm through amazon sagemaker jumpstart, November 2023. URL https://aws.amazon.com/cn/blogs/machine-learning/best-prompting-practices-for-using-the-llama-2-chat-llm-through-amazon-sagemaker-jumpstart/.
- Santilli, A., Severino, S., Postolache, E., Maiorca, V., Mancusi, M., Marin, R., and Rodola, E. Accelerating transformer inference for translation via parallel decoding. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 12336–12355, Toronto, Canada, July 2023. Association for Computational Linguistics. URL https://aclanthology.org/2023.acl-long.689.
- Saxena, A. Prompt lookup decoding, November 2023. URL https://github.com/apoorvumang/prompt-lookup-decoding/.
- See, A., Liu, P. J., and Manning, C. D. Get to the point: Summarization with pointer-generator networks. In *Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 1073–1083, 2017.
- Shoeybi, M., Patwary, M., Puri, R., LeGresley, P., Casper, J., and Catanzaro, B. Megatron-lm: Training multibillion parameter language models using model parallelism. *arXiv preprint arXiv:1909.08053*, 2019.
- Song, Y., Meng, C., Liao, R., and Ermon, S. Accelerating feedforward computation via parallel nonlinear equation solving, 2021.
- Stern, M., Shazeer, N., and Uszkoreit, J. Blockwise parallel decoding for deep autoregressive models, 2018.
- Team, G., Anil, R., Borgeaud, S., Wu, Y., Alayrac, J.-B., Yu, J., Soricut, R., Schalkwyk, J., Dai, A. M., Hauth, A., et al. Gemini: a family of highly capable multimodal models. *arXiv preprint arXiv:2312.11805*, 2023.
- Touvron, H., Lavril, T., Izacard, G., Martinet, X., Lachaux, M.-A., Lacroix, T., Roziere, B., Goyal, N., Hambro, E., Azhar, F., et al. Llama: Open and efficient foundation language models. *arXiv preprint arXiv:2302.13971*, 2023a.
- Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., Bashlykov, N., Batra, S., Bhargava, P., Bhosale, S., et al. Llama 2: Open foundation and finetuned chat models. *arXiv preprint arXiv:2307.09288*, 2023b.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., and Polosukhin, I. Attention is all you need, 2023.
- Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T., Louf, R., Funtowicz, M., Davison, J., Shleifer, S., von Platen, P., Ma, C., Jernite, Y., Plu, J., Xu, C., Scao, T. L., Gugger, S., Drame, M., Lhoest, Q., and Rush, A. M. Transformers: State-of-the-art natural language processing. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, pp. 38–45, Online, October 2020. Association for Computational Linguistics. URL https://www.aclweb.org/anthology/2020.emnlp-demos.6.
- Yang, N., Ge, T., Wang, L., Jiao, B., Jiang, D., Yang, L., Majumder, R., and Wei, F. Inference with reference: Lossless acceleration of large language models, 2023.
- Zhang, B. and Sennrich, R. Root mean square layer normalization, 2019.
- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., and Stoica, I. Judging llm-as-a-judge with mt-bench and chatbot arena, 2023.

## A. Algorithms

### Algorithm 1 Jacobi decoding

```text
1: Input: prompt x0, model pM, generation length m
2: Initialize y0 = (y0_1, y0_2, ..., y0_m)
3: Initialize youtput ← ()
4: for i = 1 to m do
5:   y^i_{1:m} ← argmax(P_M(y^i_{1:m} | y^{i-1}_{1:m}, x0))
6:   o ← y^i
7:   stop ← STOPCONDITION(y^i, y^{i-1})
8:   if stop then
9:     break
10:  end if
11: end for
12: Output: o = (y1, y2, ..., ym)
```

### Algorithm 2 Lookahead decoding

```text
1: Input: prompt x0 = (x1, x2, ...xn), model PM, n-gram size N, window size W, max #speculations G, max steps m.
2: Initialize n-gram pool C ← ∅
3: Initialize o ← ∅
4: Randomly initialize 2D window w^{2−N:0}_{1:W}
5: Set o0 ← xn
6: for i = 1 to m do
7:   if size(o) >= i then
8:     Randomly set w^i_{1:W}
9:     continue
10:  end if
11:  {Lookahead Branch}
12:  for j = 1 to W do
13:    if j = 1 then
14:      w^i_j ← argmax PM(w^i_j | w^{i+2−N:i−1}_j, o_{1:i}, x0)
15:    else
16:      w^i_j ← argmax PM(w^i_j | w^{i+2−N:i−1}_j, w^{i+1−N}_{2:j}, o_{1:i}, x0)
17:    end if
18:  end for
19:  w^i_{1:W} = (w^i_1, w^i_2, ..., w^i_W)
20:  {Verification Branch}
21:  g ← ∅
22:  for j = 1 to G do
23:    g_i ← n-gram from C starting with o^{i−1}
24:  end for
25:  {Verification Algorithm in Algo. 3 and Algo. 4.}
26:  o.append(VERIFICATION((x0, o_{1:i}), PM, g))
27:  {Update n-gram pool}
28:  for j = 1 to W do
29:    add n-gram w^{i−N+1:i}_j to C
30:  end for
31: end for
32: Output: o_{1:m} = (y1, y2, ..., ym)
```

### Algorithm 3 Greedy Verification with LOOKAHEAD DECODING

```text
1: input prefill x0, model PM, n-grams gi with i ∈ [1, G]
2: output o {accepted tokens of length 1 to N}
3: function GreedyVerification(x0, PM, g)
4:   V, D, o ← ∅, ∅, ∅
5:   for i = 1 to G do
6:     V.append(g^i_{2:}) {each is a n-1 gram}
7:     D.append(PM(g'^i_{2:}, xnext | g^i_{2:}, x0))
8:     {obtain last token of x0 and all g^i_{2:}'s outputs – totally N probability distributions}
9:   end for
10:  for i = 1 to N − 1 do
11:    j ← 1
12:    is accept ← 0
13:    P ← D[j]_i {D[j] is a series of N probability distributions; all D[j]_i should be the same as different distributions are removed; size(D) > 0 is guaranteed}
14:    while j ≤ size(V) do
15:      s_j ← V[j]_i
16:      if s_j = argmax P then
17:        {accepted, update all potential speculations and probabilities}
18:        o.append(s_j)
19:        is accept ← 1
20:        Vnew, Dnew ← ∅, ∅
21:        for k = j to size(V) do
22:          if s_j = V[k]_i then
23:            Vnew.append(V[k])
24:            Dnew.append(D[k])
25:          end if
26:        end for
27:        V, D ← Vnew, Dnew
28:        break
29:      else
30:        {rejected, go to next speculation}
31:        j ← j + 1
32:      end if
33:    end while
34:    if is accept then
35:      continue
36:    else
37:      {guarantee one step movement}
38:      o.append(argmax P)
39:      break
40:    end if
41:  end for
42:  if is accept then
43:    o.append(argmax D[1]_N)
44:  end if
45:  return o
46: end function
```

### Algorithm 4 Sample Verification with LOOKAHEAD DECODING

```text
1: input prefill x0, model PM, n-grams gi with i ∈ [1, G]
2: output o {accepted tokens of length 1 to N}
3: function SampleVerification(x0, PM, g)
4:   V, D, o ← ∅, ∅, ∅
5:   for i = 1 to G do
6:     V.append(g^i_{2:}) {each is a n-1 gram}
7:     D.append(PM(g'^i_{2:}, xnext | g^i_{2:}, x0))
8:     {obtain last token of x0 and all g^i_{2:}'s outputs – totally N probability distributions}
9:   end for
10:  for i = 1 to N − 1 do
11:    j ← 1
12:    is accept ← 0
13:    P_j ← D[j]_i {D[j] is a series of N probability distributions; all D[j]_i should be the same; size(D) > 0 is guaranteed}
14:    while j ≤ size(V) do
15:      s_j ← V[j]_i
16:      sample r ∼ U(0, 1)
17:      if r ≤ P_j(s_j) then
18:        {accepted, update all potential speculations and probabilities}
19:        o.append(s_j)
20:        is accept ← 1
21:        Vnew, Dnew ← ∅, ∅
22:        for k = j to size(V) do
23:          if s_j = V[k]_i then
24:            Vnew.append(V[k])
25:            Dnew.append(D[k])
26:          end if
27:        end for
28:        V, D ← Vnew, Dnew
29:        break
30:      else
31:        {rejected, go to next speculation}
32:        P_j(s_j) = 0
33:        P_{j+1} = norm(P_j)
34:        j ← j + 1
35:      end if
36:    end while
37:    if is accept then
38:      continue
39:    else
40:      {guarantee one step movement}
41:      sample xnext ∼ P_j
42:      o.append(xnext)
43:      break
44:    end if
45:  end for
46:  if is accept then
47:    o.append(sample xnext ∼ D[1]_N)
48:  end if
49:  return o
50: end function
```

## B. Proof: Output distribution preserved disjoint n-gram verification

The sampling verification in LOOKAHEAD DECODING is adapted from the algorithm in Specinfer but with all speculations generated by the greedy sample. It does not change the output distribution from a fundamental point that how the draft model generates speculations is unimportant.

**Theorem A** For a given LLM, prompt and previously generated tokens **x** = (*x*<sub>1</sub>, *x*<sub>2</sub>, ..., *x*<sub>*i*</sub>), and *G* speculations **s** = (*s*<sub>1</sub>, *s*<sub>2</sub>, ..., *s*<sub>*G*</sub>) of next token *x*<sub>*i*+1</sub>. Each speculation token is sampled by a greedy sample (i.e., probability of 1). We use *P*(*v*|**x**) to represent the probability of *x*<sub>*i*+1</sub> = *v* sampled by the LLM and use *Q*(*v*|**x**) to represent the probability of *x*<sub>*i*+1</sub> = *v* sampled by our proposed algorithm 4. We use *P*(*v*) and *Q*(*v*) for short. We need to prove *P*(*v*) = *Q*(*v*) for any *G*, and any *v* and *s*<sub>*j*</sub> from the full vocabulary *V*.

*Proof.* The proof of this part corresponds to line 14 to line 44 in algorithm 4. Given speculations **s**, we use *a*<sub>*j*</sub>(*v*) to represent the probability that the token *v* is accepted by the *j*-th speculation (line 18-line 30), and *r*<sub>*j*</sub>(*s*<sub>*j*</sub>) is the probability that the token *s*<sub>*j*</sub> is rejected by the *j*-th speculation (line 30-line 35), where *s*<sub>*j*</sub> is the *j*-th speculation’s token. Moreover, *a*′<sub>*G*+1</sub>(*v*) is the probability of being accepted by the sampling at line 41. For simplicity, we use *a*<sub>*j*</sub> to represent *a*<sub>*j*</sub>(*v*), *a*′<sub>*j*</sub> to represent *a*′<sub>*j*</sub>(*v*), and use *r*<sub>*j*</sub> to represent *r*<sub>*j*</sub>(*s*<sub>*j*</sub>). We use *P*<sub>1</sub> to represent the probability distribution obtained in line 13 and *P*<sub>*j*</sub> to present the updated probability before the *j*-th speculation. We have *P*<sub>1</sub>(*v*) = *P*(*v*) as *P*<sub>1</sub>(*v*) is never updated. We define *Q*<sub>*G*</sub>(*v*) is the probability of *x*<sub>*i*+1</sub> = *v* sampled by algorithm 4 when we have *G* speculations. Then we should have:

$$
Q_G(v) = a_1 + r_1 a_2 + r_1 r_2 a_3 + \cdots + a_G \prod_{k=1}^{G-1} r_k + a'_{G+1} \prod_{k=1}^{G} r_k
$$

We use induction to prove *Q*<sub>*G*</sub>(*v*) = *P*(*v*) for any *G* ≥ 1, any *v* ∈ *V*, and any *s*<sub>*j*</sub> ∈ *V* with 1 ≤ *j* ≤ *G*:

1) When *G* = 1, we have *Q*<sub>*G*</sub>(*v*) = *a*<sub>1</sub> + *r*<sub>1</sub>*a*′<sub>2</sub>. The initial guess *s*<sub>1</sub> can be either the same at *v* or be different from *v*.

   (1) When *s*<sub>1</sub> = *v*, *a*<sub>1</sub> equals *P*<sub>1</sub>(*v*) at line 17, which is the same as *P*(*v*) as it is never updated. Upon this, we have *r*<sub>1</sub> = 1 − *a*<sub>1</sub> = 1 − *P*<sub>1</sub>(*v*) = 1 − *P*(*v*). And, *a*′<sub>2</sub> is the updated probability *P*<sub>2</sub>(*v*) at line 42. Since *P*<sub>2</sub>(*v*) is set to zero once rejected at line 32, *a*′<sub>2</sub> = 0. In this case, *Q*<sub>*G*</sub>(*v*) = *P*(*v*) + (1 − *P*(*v*)) ∗ 0 = *P*(*v*).

   (2) When *s*<sub>1</sub> ≠ *v*, *a*<sub>1</sub> should be 0 even if *s*<sub>*i*</sub> is accepted. Moreover, we have *r*<sub>1</sub> = 1 − *P*<sub>1</sub>(*s*<sub>1</sub>). Then *P*<sub>2</sub>(*v*) is updated to $\frac{P_1(v)}{1-P_1(s_1)}$ at lines 32 and 33. Then *a*′<sub>2</sub> = *P*<sub>2</sub>(*v*). In this case, *Q*<sub>*G*</sub>(*v*) = 0 + *r*<sub>1</sub> ∗ $\frac{P(v)}{r_1}$ = *P*(*v*).

2) When *G* = *g* holds, which means *Q*<sub>*g*</sub>(*v*) = *a*<sub>1</sub> + *r*<sub>1</sub>*a*<sub>2</sub> + ... + *a*<sub>*g*</sub> $\prod_{k=1}^{g-1}$ *r*<sub>*k*</sub> + *a*′<sub>*g*+1</sub> $\prod_{k=1}^{g}$ *r*<sub>*k*</sub> = *P*(*v*) for any *s*<sub>*j*</sub>, *v* ∈ *V*, 1 ≤ *j* ≤ *g*.

   We prove *Q*<sub>*g*+1</sub>(*v*) = *Q*<sub>*g*</sub>(*v*) − *a*′<sub>*g*+1</sub> $\prod_{k=1}^{g}$ *r*<sub>*k*</sub> + *a*<sub>*g*+1</sub> $\prod_{k=1}^{g}$ *r*<sub>*k*</sub> + *a*′<sub>*g*+2</sub> $\prod_{k=1}^{g+1}$ *r*<sub>*k*</sub> = *P*(*v*) for the same *s*<sub>*j*</sub>, *v* ∈ *V*, 1 ≤ *j* ≤ *g*, and any *s*<sub>*g*+1</sub> ∈ *V*.

   (1) When *s*<sub>*g*</sub> ≠ *v*, we have *a*<sub>*g*</sub> = 0. If *P*<sub>*g*</sub>(*v*) = 0, we have all *a*′<sub>*g*+1</sub> = 0, *a*<sub>*g*+1</sub> = 0 and *a*′<sub>*g*+2</sub> = 0. It ensures that *Q*<sub>*g*+1</sub>(*v*) = *Q*<sub>*g*</sub>(*v*) − 0 + 0 + 0 = *Q*<sub>*g*</sub>(*v*) = *P*(*v*). If *P*<sub>*g*</sub>(*v*) ≠ 0, *P*<sub>*g*+1</sub>(*v*) = $\frac{P_g(v)}{r_g}$ = $\frac{P_1(v)}{\prod_{k=1}^{g} r_k}$ since *s*<sub>*g*</sub> ≠ *v* by observation. Then we have *Q*<sub>*g*+1</sub>(*v*) = *Q*<sub>*g*</sub>(*v*) − *P*<sub>*g*+1</sub>(*v*) $\prod_{k=1}^{g}$ *r*<sub>*k*</sub> + *a*<sub>*g*+1</sub>(*v*) $\prod_{k=1}^{g}$ *r*<sub>*k*</sub> + *a*′<sub>*g*+2</sub> $\prod_{k=1}^{g+1}$ *r*<sub>*k*</sub> = *Q*<sub>*g*</sub>(*v*) − $\frac{P_1(v)}{\prod_{k=1}^{g} r_k} \prod_{k=1}^{g} r_k$ + *a*<sub>*g*+1</sub> $\prod_{k=1}^{g}$ *r*<sub>*k*</sub> + *a*′<sub>*g*+2</sub> $\prod_{k=1}^{g+1}$ *r*<sub>*k*</sub> = *Q*<sub>*g*</sub>(*v*) − *P*(*v*) + *a*<sub>*g*+1</sub>(*v*) $\prod_{k=1}^{g}$ *r*<sub>*k*</sub> + *a*′<sub>*g*+2</sub> $\prod_{k=1}^{g+1}$ *r*<sub>*k*</sub>. Here we have another two cases:

      ➀ If *s*<sub>*g*+1</sub> = *v*, *a*<sub>*g*+1</sub> $\prod_{k=1}^{g}$ *r*<sub>*k*</sub> = $\frac{P_1(v_i = v)}{\prod_{k=1}^{g} r_k} \prod_{k=1}^{g} r_k$ = *P*(*v*) and *a*′<sub>*g*+2</sub> = *P*<sub>*g*+2</sub>(*v*) = 0. We have *Q*<sub>*g*+1</sub>(*v*) = *Q*<sub>*g*</sub>(*v*) − *P*(*v*) + *P*(*v*) + 0 = *Q*<sub>*g*</sub>(*v*) = *P*(*v*).

      ➁ If *s*<sub>*g*+1</sub> ≠ *v*, *a*<sub>*g*+1</sub> = 0. *a*′<sub>*g*+2</sub> $\prod_{k=1}^{g+1}$ *r*<sub>*k*</sub> = *P*<sub>*g*+2</sub>(*v*) $\prod_{k=1}^{g+1}$ *r*<sub>*k*</sub> = $\frac{P_1(v)}{\prod_{k=1}^{g+1} r_k} \prod_{k=1}^{g+1} r_k$ = *P*(*v*). So *Q*<sub>*g*+1</sub>(*v*) = *Q*<sub>*g*</sub>(*v*) − *P*(*v*) + 0 + *P*(*v*) = *Q*<sub>*g*</sub>(*v*) = *P*(*v*).

   (2) When *s*<sub>*g*</sub> = *v*, *P*<sub>*g*+1</sub>(*v*) is set to zero at line 32 after this step. In this case, we have *a*′<sub>*g*+1</sub> = *P*<sub>*g*+1</sub>(*v*) = 0, *a*<sub>*g*+1</sub> = *P*<sub>*g*+1</sub>(*v*) = 0 and *a*′<sub>*g*+2</sub> = 0. It makes that *Q*<sub>*g*+1</sub>(*v*) = *Q*<sub>*g*</sub>(*v*) − 0 + 0 + 0 = *Q*<sub>*g*</sub>(*v*) = *P*(*v*).

This part of the proof guarantees that from line 14 to line 44 in Algorithm 4, any new token appended to **o** can follow the original distribution of the LLM. Line 21 to line 28 guarantees that sequences in **V** share the same prefix of length *i* − 1 in every iteration. This further guarantees that *P* from **D**[*j*]<sub>*i*</sub> is the same for all *j*, follows the wanted distribution. Thus, the correctness of the whole sampling algorithm is proved.

## C. Derivation of Expectation of The Number of Accepted Tokens

We first start with single-candidate speculation. We need to obtain the probability of accepting *i* tokens as *P*(#*accepted tokens* = *i*) for all possible *i*. Since the speculation’s length is *γ*, the probability of accepting *i* tokens with *i* ≥ *γ* + 2 is 0. *P*(#*accepted tokens* = 1) is the probability of the first token being rejected, which is 1 − *α*. The probability *P*(#*accepted tokens* = *i*) = *P*(#*accepted tokens* = *i* − 1) ∗ *α*, for all *i* ≤ *γ*. The probability *P*(#*accepted tokens* = *γ* + 1) is accepting all tokens, which is *α*<sup>*γ*</sup>. Thus we have the following, which is Eq. 4:

$$
\begin{aligned}
E(\#\text{tokens}) &= \sum_{i=1}^{\gamma+1} i * P(\#\text{accepted tokens} = i) \\
&= 1 * (1 - \alpha) + 2 * (1 - \alpha) * \alpha + \cdots + (\gamma + 1) * \alpha^\gamma \\
&= (1 - \alpha) + (2\alpha - 2\alpha^2) + (3\alpha^2 - 3\alpha^3) + \cdots + (\gamma + 1)\alpha^\gamma \\
&= 1 + (-\alpha + 2\alpha) + (-2\alpha^2 + 3\alpha^2) + (-3\alpha^3 + 4\alpha^3) + \cdots + (\gamma + 1)\alpha^\gamma \\
&= 1 + \alpha + \alpha^2 + \alpha^3 + \cdots + \alpha^\gamma \\
&= \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}
\end{aligned}
\tag{8}
$$

We then investigate the case of speculations with a batch size of *b*. We need to obtain the probability of accepting *i* tokens as *P*(#*accepted tokens* = *i*). Since all speculations’ length is *γ*, the probability of accepting *a* tokens with *a* ≥ *γ* + 2 is 0. We use *p*<sub>*i*</sub> to denote (1 − *α*<sup>*i*</sup>)<sup>*b*</sup>, which is the probability that at most *i* tokens are accepted in all *b* speculations. For all *i* ≤ *γ*, we should have *P*(#*accepted tokens* = *i*) = *p*<sub>*i*</sub> − *p*<sub>*i*−1</sub>. And, the probability *P*(#*accepted tokens* = *γ* + 1) should be (1 − *p*<sub>*γ*</sub>). Thus we have the following, which is Eq. 5:

$$
\begin{aligned}
E(\#\text{tokens}) &= \sum_{i=1}^{\gamma+1} i * P(\#\text{accepted tokens} = i) \\
&= \sum_{i=1}^{\gamma} i(p_i - p_{i-1}) + (\gamma + 1) * (1 - p_\gamma) \\
&= (p_1 - p_0) + (2p_2 - 2p_1) + (3p_3 - 3p_2) + \cdots + (\gamma + 1)(1 - p_\gamma) \\
&= -p_0 + (p_1 - 2p_1) + (2p_2 - 3p_2) + (3p_3 - 4p_3)\ldots + (\gamma + 1) \\
&= -p_0 - p_1 - p_2 - \ldots - p_\gamma + (\gamma + 1) \\
&= (\gamma + 1) - \sum_{i=1}^{\gamma} (1 - \alpha^i)^b
\end{aligned}
\tag{9}
$$

## D. Prompt for LLaMA-2-Chat on Summarization Tasks

We use the following as the prompt for summarization task, modified from (Ruan et al., 2023).

> Prompt:
>
> [INST] <<SYS>>
> You are an intelligent chatbot. Answer the questions only using the following context:
> {Original Text}
> Here are some rules you always follow:
> - Generate human readable output, avoid creating output with gibberish text.
> - Generate only the requested output, don’t include any other language before or after the requested output.
> - Never say thank you, that you are happy to help, that you are an AI agent, etc. Just answer directly.
> - Generate professional language typically used in business documents in North America.
> - Never generate offensive or foul language.
> << /SYS>>
> Briefly summarize the given context. [/INST]
> Summary:

## E. Verification of Generation Quality for Greedy Sampling and Advanced Supports

**Generation Quality with Greedy Search is not changed.** Theoretically, LOOKAHEAD DECODING does not change the output generation of greedy search due to the verification mechanism. However, LOOKAHEAD DECODING’s output does not perfectly align with the huggingface’s implementation of greedy search in practice. We attribute this discrepancy to numerical accuracy issues. To substantiate this claim, we compared the output results as follows. We use the LLaMA-2-7b-Chat model’s single precision (FP32) inference with huggingface’s greedy search on 160 turns on the MT-Bench dataset as a baseline. With single precision inference, the outputs of LOOKAHEAD DECODING (on 1GPU, 4GPUs, and 8GPUs) are the same as the output of the baseline. With half-precision (FP16) inference, huggingface’s greedy search has 35 out of 160 (w/o FlashAttention) and 42 out of 160 (w/ FlashAttention) answers not perfectly aligned with the baseline output. In contrast, LOOKAHEAD DECODING and its integration with FlashAttention and multi-GPU inference has 35-44 results different from the baseline output under different settings. We claim this result can show that LOOKAHEAD DECODING can retain the output distribution using a greedy search within the numerical error range (not worse than huggingface’s half-precision inference). Besides, Tab. 2 also strengthens the statements for greedy search.

**Generation Quality with LP and FlashAttention Augmentation is not changed.** We verify that FlashAttention and LP Support will not change the compression ratio (*S*) of vanilla LOOKAHEAD DECODING. We compared each 18 generations of LOOKAHEAD DECODING w/ FlashAttention and w/o FlashAttention (7B and 13B model on MT-Bench, HumanEval, and ClassEval); the average *S* w/ FlashAttention is 3.267 while w/o FlashAttention is 3.259, with less than 0.3% differences. We also compared 6 generations of LOOKAHEAD DECODING on a single GPU and 12 generations with LP (7B model on MT-Bench, HumanEval, and ClassEval, both with *N* = 5, *W* = 15, and *G* = 15). The average *S* on a single GPU is 2.558, while on multiple GPUs, it is 2.557, with less than 0.1% differences. We claim that our advanced support does not change *S*.
