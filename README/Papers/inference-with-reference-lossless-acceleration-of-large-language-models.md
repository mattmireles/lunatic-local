# Inference with Reference: Lossless Acceleration of Large Language Models

> **Paper metadata**
>
> - **Authors:** Nan Yang, Tao Ge, Liang Wang, Binxing Jiao, Daxin Jiang, Linjun Yang, Rangan Majumder, Furu Wei
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2023-04-10
> - **Identifier:** arXiv:2304.04487v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2304.04487v1)
> - **Ingest source:** `README/Papers/pdfs/inference-with-reference-lossless-acceleration-of-large-language-models.pdf` ([PDF](https://arxiv.org/pdf/2304.04487v1))
> - **Source SHA-256:** `43c0fe20d68345cf72cffb7d1fab8d0a3b4b0259a31bf157040fa43bb2014892`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2304.04487v1) — panel captions for Figures 1, 3; HTML SHA-256 `9e0a45cec6e4879fbe8222e51c532c2854608c3575165c38f16317f5b9572455`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md) — Verify copied reference spans instead of decoding them serially.
- [SSSD: Simply-Scalable Speculative Decoding](./sssd-simply-scalable-speculative-decoding.md) — Compare supplied text and retrieval as sources of draft spans.
- [SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications](./suffixdecoding-extreme-speculative-decoding-for-emerging-ai-applications.md) — Compare supplied text and retrieval as sources of draft spans.
- **Papers:** [Implementation of language models within an infrastructure designed for Natural Language Processing](./2024-walkowiak-implementation-language-models-within-infrastructure-desi.md) — cites this paper (arXiv:2304.04487)
- **Papers:** [BALI—A Benchmark for Accelerated Language Model Inference](./2025-jurkschat-bali-benchmark-accelerated-language-model-inference.md) — cites this paper (arXiv:2304.04487)
- **Papers:** [Text Speeding Itself Up: Recency and Restraint in Session-Local Drafting](./2026-bosch-text-speeding-itself-up-recency-restraint.md) — cites this paper (arXiv:2304.04487)
- **Papers:** [Block Verification Accelerates Speculative Decoding](./block-verification-accelerates-speculative-decoding.md) — cites this paper (arXiv:2304.04487)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cites this paper (arXiv:2304.04487)
- **Papers:** [GPU-Resident Speculative Decoding for In-Browser LLM Inference with WebGPU](./gpu-resident-speculative-decoding-for-in-browser-llm-inference-with-webgpu.md) — cites this paper (arXiv:2304.04487)
- **Papers:** [REST: Retrieval-Based Speculative Decoding](./rest-retrieval-based-speculative-decoding.md) — cites this paper (arXiv:2304.04487)
- **Papers:** [SpecTr: Fast Speculative Decoding via Optimal Transport](./spectr-fast-speculative-decoding-via-optimal-transport.md) — cites this paper (arXiv:2304.04487)
- **Papers:** [Testing Processor Contracts in Speculative Decoding Engines](./testing-processor-contracts-in-speculative-decoding-engines.md) — cites this paper (arXiv:2304.04487)
- **Papers:** [Towards Green Text Generation: Memory-Based Speculative Decoding](./towards-green-text-generation-memory-based-speculative-decoding.md) — cites this paper (arXiv:2304.04487)
- **Papers:** [Towards Optimal Multi-draft Speculative Decoding](./towards-optimal-multi-draft-speculative-decoding.md) — cites this paper (arXiv:2304.04487)

---

# Inference with Reference: Lossless Acceleration of Large Language Models

Nan Yang, Tao Ge, Liang Wang, Binxing Jiao  
Daxin Jiang, Linjun Yang, Rangan Majumder, Furu Wei  
Microsoft  
{nanya, tage, wangliang, binxjia, djiang, linjya, ranganm, fuwei}@microsoft.com  
https://github.com/microsoft/unilm

## Abstract

We propose **LLMA**, an LLM accelerator to losslessly speed up Large Language Model (LLM) inference with references. LLMA is motivated by the observation that there are abundant identical text spans between the decoding result by an LLM and the reference that is available in many real world scenarios (e.g., retrieved documents). LLMA first selects a text span from the reference and copies its tokens to the decoder and then efficiently checks the tokens’ appropriateness as the decoding result in parallel within one decoding step. The improved computational parallelism allows LLMA to achieve over 2× speed-up for LLMs with identical generation results as greedy decoding in many practical generation scenarios where significant overlap between in-context reference and outputs exists (e.g., search engines and multi-turn conversations).

Figure 1: Significant overlaps between inputs and references exist in many LLM applications such as retrieval-augmented generation, cache-assisted generation and multi-turn conversations. By exploiting such overlaps, our **LLMA** method can accelerate the inference of LLMs up-to 2∼3 times without additional models.

(b) Cache-assisted.

## 1 Introduction

With large foundation models (e.g., GPT-3.5/GPT-4) (OpenAI, 2023) becoming widely used for various real-world applications, the concern of high deployment cost has been increasingly raised. While there are general methodologies that help reduce the serving cost of LLMs such as quantization (Dettmers & Zettlemoyer, 2023), pruning (Frantar & Alistarh, 2023), compression (Xu et al., 2020) and distillation (Wang et al., 2020), the inference efficiency bottleneck of these transformer-based generative models (e.g., GPT) is mainly associated with autoregressive decoding: at test time, output tokens must be decoded (sequentially) one by one, which poses significant challenges for the LLMs to be deployed at scale.

In this work, we study accelerating LLM’s inference by improving the efficiency of autoregressive decoding. In many real world applications, we observe that an LLM’s output tokens often come from its context. For example, in a typical retrieval-augmented generation scenario for a search engine, an LLM’s context usually includes relevant documents that are retrieved from an external corpus as reference according to a query, and its output usually contains many text spans found in the reference (i.e., retrieved documents), as shown in Figure 1.

Motivated by the above observation, we propose **LLMA**, an inference-with-reference decoding mechanism to accelerate LLM inference by exploiting the overlap between an LLM’s output and reference that is available for many practical scenarios. LLMA first selects a text span from the reference and copies its tokens to the LLM decoder and then checks if they are acceptable based on the output token probabilities, which can be conducted efficiently in parallel. In this way, we can accelerate decoding by enabling better parallelism on vector accelerators such as GPUs while ensuring the generation results are identical to the vanilla greedy decoding method.

Compared to previous efficient decoding algorithms such as Speculative Decoding<sup>1</sup> (Xia et al., 2022a) and Speculative Sampling (Chen et al., 2023) that need to introduce an additional efficient drafter model to generate a draft for checking, LLMA does not require an additional model and is easy to implement and deploy, which is an extension of our previous work – (Input-guided) Aggressive Decoding (Sun et al., 2021; Ge et al., 2022) that demonstrates a success in the rewriting tasks (e.g., Grammatical Error Correction) where inputs and outputs are similar.

Experiments show that our LLMA method can generate identical results as greedy decoding but achieve over 2× speed-up across different model sizes in practical application scenarios like retrieval-augmented and cache-assisted generation.

Figure 2: Illustration of **LLMA** decoding algorithm. At step 3, copy mechanism is triggered as “ _from the_ ” is matched against some reference document (see Figure 1a for details). The text span “ _pancreases cows or pigs . Pork_ ” is copied from the reference document into the input of the LM decoder. The copied tokens are then efficiently checked by running the LM to compute their output tokens in one decoding step. “ _pancreases cows or pigs ._ ” are identical to their previous decoding output tokens and accepted as valid inputs, while the last input token “ _Pork_ ” does not match the previous output token “ _Until_ ” and is thus invalid and discarded. Overall, at step 3, **LLMA** generates six new output tokens “ _pancreases cows or pigs . Until_ ” compared to one output token per step for the baseline decoding algorithm.

> 1 It was named Generalized Aggressive Decoding in the early version of the manuscript (Xia et al., 2022b).

## 2 Method

### 2.1 Background: Stepwise Decoding in Autoregresive Language Models

Autoregressive language models typically follow a step-by-step decoding algorithm. Let **x** be the user given prompt sequence, **y** be the LM output sequence. At each decoding step *i*, the model takes the concatenation of **x** and previous generated tokens $y_{<i}$ as input and computes the probability of the next token over the LM vocabulary $V$:

$$y_i \sim P(y \mid x, y_{<i}) \tag{1}$$

For greedy-decoding, we always select the token with the highest probability as the output:

$$y_i = \arg\max_{y \in V} P(y \mid x, y_{<i}) \tag{2}$$

$y_i$ is then appended to $y_{<i}$ and the process is repeated until the full sequence is generated. Each decoding step depends on the results of previous steps and the dependency slows down the decoding process as it hampers the full utilization of parallel computing on vector accelerators such as GPUs.

### 2.2 LLMA: Inference with Reference

Let $x$ be the input prompt, $y$ be the generation output and $D$ be a list of reference documents. We assume the generation result $y$ and the reference documents $D$ have many identical text spans. We exploit this redundancy to accelerate the decoding of language models by copying texts from $D$ into the input of LM decoder. Similar to the idea of suffix matching in our previous work (Sun et al., 2021), we check if the previously generated $n$ tokens $y_{i-n:i}$ match some text spans in $D$ at each decoding step $i$. If no match is found, we fall back to stepwise decoding described in Equation 2. If multiple matching spans are found, we select the span with the longest matching prefixes with $y_{<i}$. We randomly break the tie if multiple spans exist with the longest matching prefixes. If span $(pos - n, pos)$ in reference document $d$ is matched, we assume the model output is likely to follow $d$. Thus we preemptively copy $k$ subsequent tokens $d_{pos:pos+k}$ from $d$ to the language model input. Given $y_{<i}$ and $d_{pos:pos+k}$, the model can produce $k + 1$ output tokens in a single decoding step:

$$y_{i+j} = \arg\max_{y \in V} P(y \mid x, y_{<i}, d_{pos:pos+j}), \quad j = 0, .., k \tag{3}$$

For $y_{i+j}$ to be valid output, we must ensure all tokens in its input are valid, which means copied tokens $\{d_{pos}, \ldots d_{pos+j-1}\}$ are identical to previous model output $\{y_i, \ldots, y_{i+j-1}\}$. The invalid output tokens are discarded and the valid output tokens are appended to the output sequence $y$. The verification guarantees our decoding algorithm produces identical generation output as the stepwise decoding method for greedy decoding. Furthermore, LLMA can generate between 1 and $k + 1$ output tokens per decoding step, compared to only one token per step for the stepwise decoding method. See Algorithm 1 for the pseudo code and Figure 2 for the illustration of our method.

Overall, our decoding algorithm has two hyper-parameters: the match length *n* and the copy length *k*, which control how aggressively we trigger and apply the copy mechanism.

### 2.3 Application Scenarios

Our decoding algorithm can be beneficially applied to any scenarios where the generation outputs have significant overlaps with reference documents. In this work, we discuss three important practical scenarios that LLMA can benefit:

**Retrieval-Augmented Generation.** We let $q$ be the user given query tokens. In retrieval-augmented generation, a list of reference documents $D$ are retrieved from an external corpus based on their relevance to the query $q$. The documents $D$ and the user query $q$ are then inserted into some pre-defined template to create the final input $x$ for the language model:

$$x = \mathrm{Template}(q, D) \tag{4}$$

From $x$, the language model generates output sequence $y$, which usually contains significant overlaps with the reference documents $D$. See Figure 1a for an example.

**LLM Generation with Cached Sessions.** When serving LLMs, previously generated sessions can be stored in a cache to speed up future generations. The cache is a collection of past query-output pairs $(q, d)$. Given a new query $q$, similar queries can be retrieved from the cache and their corresponding outputs can be used as references $D$ in our LLMA method to accelerate decoding. Figure 1b gives an example of cached-assisted generation.

**Algorithm 1** LLMA Decoding.

**Input:** $x$, $D = (d_1, \ldots, d_n)$, $n$, $k$, $N$; **Output:** $y$;  
1: $y \leftarrow []$  
2: **while** LEN($y$) < $N$ **do**  
3:   matched, $d$, pos $\leftarrow$ MATCH_NGRAMS($y$, $D$, $n$)  
4:   **if** $\neg$matched **then**  
5:    $o$ = LLM($x$, $y$)  
6:    APPEND($y$, $o$)  
7:    **continue**  
8:   **end if**  
9:   $(o_0, o_1, \ldots, o_k) \leftarrow$ LLM($x$, $y$, $d_{pos}$, ..., $d_{pos+k-1}$)  
10:   APPEND($y$, $o_0$)  
11:   **for** $i$ **in** 0, ..., $k - 1$ **do**  
12:    **if** $o_i$ **neq** $d_{pos+i}$ **then**  
13:     **break**  
14:    **end if**  
15:    APPEND($y$, $o_{i+1}$)  
16:   **end for**  
17: **end while**

**Multi-turn Conversation with LLMs.** New interaction patterns with LLMs emerge with the powerful LLMs such as GPT-4. One important pattern is that LLMs are repeatedly asked to refine their own outputs either by the users or the LLM themselves (Gao et al., 2022). Under such scenarios, the generation outputs between different turns often have significant overlaps, which can be exploited by treating previous turns as reference documents. See Figure 1c for an example.

## 3 Experiment

### 3.1 Dataset

Our dataset consists of triples of input prompt **x**, target generation result **y** and reference documents **D**. Obtaining realistic generation outputs is crucial for meaningful evaluation of our method as the efficiency of our method depends on the overlaps between reference documents and the generation output. Weak LLMs tend to produce either short, irrelevant output with little overlaps with references or repeat the reference documents with no modification, either underestimating or overestimating the efficiency of the proposed method. While any strong LLMs would suffice, in this work, we opt to use the davinci-003 variant of GPT-3.5 model through OpenAI APIs<sup>2</sup> to produce high-quality generation results.

**Retrieval-Augmented Generation (RAG).** We start by sampling queries from the MS-MARCO passage retrieval dataset (Bajaj et al., 2018). For each query $q$, we use a dual-encoder retrieval model E5 (Wang et al., 2022) to retrieve a list of 10 passages $\{d_i\}_{i=1}^{10}$ from the MS-MARCO corpus. Davinci-003 is prompted to generate a response $y$ for the query according to the retrieved 10 passages. We then combine $q$ and $\{d_i\}_{i=1}^{10}$ to get the prompt $x$ for our retrieval-augmented generation. See Appendix A for the detailed prompt templates.

**Cache-Assisted Generation (CAG).** We reuse queries from MS-MARCO passage retrieval dataset. For each query $q$, we use davinci-003 to generate 4 similar queries to simulate the cached queries. For both the original and the similar queries, davinci-003 is prompted to respond without reference to the retrieved documents. We treat the original query $q$ as the input prompt $x$, the response to the original queries as generation result $y$, and the responses to the similar queries as the reference documents $D$.

> 2 https://platform.openai.com/docs/models/gpt-3-5

**Algorithm 2** Infer decoding sequence from target sequence and reference documents.

**Input:** $y$, $D = (d_1, \ldots, d_n)$, $n$, $k$; **Output:** $s = (i_1, o_1), \ldots, (i_m, o_m)$;  
1: step $\leftarrow$ 0  
2: $s \leftarrow []$  
3: **while** step < LEN($y$) **do**  
4:   matched, $d$, pos $\leftarrow$ MATCH_NGRAMS($y$, step, $D$, $n$)  
5:   **if** $\neg$matched **then**  
6:    step $\leftarrow$ step + 1  
7:    APPEND($s$, (1, 1))  
8:    **continue**  
9:   **end if**  
10:   num_valid $\leftarrow$ GET_MATCHED_TOKENS($d$, pos, $y$, step)  
11:   num_valid $\leftarrow$ MIN($k$, num_valid)  
12:   num_output_tokens $\leftarrow$ num_valid + 1  
13:   step $\leftarrow$ step + num_output_tokens  
14:   APPEND($s$, (1 + $k$, num_output_tokens))  
15: **end while**

For both scenarios, we produce 200 triples of (**x**, **y**, **D**). 100 triples are used as dev set for tuning hyper-parameters (match length *n* and copy length *k*) and conducting ablation studies, and the other 100 triples are used for the final test evaluation. Table 1 shows the input and output lengths for samples in all datasets. The input prompts are significant longer in the RAG settings because the retrieved documents are inserted into the prompts for RAG while the cached sessions are not in the inputs for cached-assisted generation.

| #tokens | Retrieval dev | Retrieval test | Cache dev | Cache test |
|---|---|---|---|---|
| Input | 903.6 | 898.8 | 15.6 | 17.1 |
| Output | 111.2 | 122.0 | 162.5 | 177.3 |

Table 1: Numbers of input and output tokens per sample.

### 3.2 Target Guided Simulation

We test the proposed method using open sourced LLaMA (Touvron et al., 2023) language models. Unfortunately, the outputs of LLaMA do not follow the generation results from davinci-003 model. Fortunately, for greedy-decoding, the decoding process of our method can be fully inferred from the davinci-003 output **y** and the reference documents **D**. Given match length *n* and copy length *k*, for every decoding step, we can determine the numbers of input and output tokens using Algorithm 2. We can force LLaMA model to follow the exact decoding steps regardless of its own output, which is sufficient for measuring the execution time of our method.

### 3.3 Implementation Details

We use the Huggingface Transformers library (Wolf et al., 2020) to implement the inference for both the autoregressive decoding baseline and our LLMA decoding method. We use the *accelerate* library (Gugger et al., 2022) to implement larger models sharded to multiple GPUs. We perform tests on LLaMA model of 7B, 13B and 30B parameters. All the inferences are done in half floating numbers. For the 7B and 13B models, the inferences are done in one NVidia 32G V100 GPU, and for the 30B model, the inference is performed on four NVidia 32G V100 GPUs on a single machine. All inferences are done with greedy-decoding, with batch size 1.

### 3.4 Main Results

We determine the match length *n* and copy length *k* by running grid search on the dev set. Table 2 shows the optimal *n* and *k* values for different scenarios and different model sizes. We then run our experiments on the test set for three rounds and the averaged results are shown in Table 3 and Table 4. Our LLMA method achieves 2 to 3 times speed-up over baseline across different model sizes and scenarios.

| Model | Retrieval n | Retrieval k | Cache n | Cache k |
|---|---|---|---|---|
| 7B | 1 | 18 | 1 | 15 |
| 13B | 1 | 14 | 1 | 15 |
| 30B | 1 | 18 | 1 | 18 |

Table 2: Match length *n* and copy length *k* determined by grid search on dev set.

| Model | Tokens/sec ↑ baseline | Tokens/sec ↑ LLMA | Time (sec) ↓ baseline | Time (sec) ↓ LLMA | Speed-up ↑ |
|---|---|---|---|---|---|
| 7B | 23.9 | 59.2 | 511.2 | 206.0 | 2.48x |
| 13B | 18.5 | 41.1 | 658.4 | 296.8 | 2.22x |
| 30B | 4.9 | 12.1 | 2503.2 | 1005.8 | 2.49x |

Table 3: Time comparison for retrieval-augmented generation. The times are the total execution times in seconds of decoding 100 samples. All numbers are averaged over 3 runs.

| Model | Tokens/sec ↑ baseline | Tokens/sec ↑ LLMA | Time (sec) ↓ baseline | Time (sec) ↓ LLMA | Speed-up ↑ |
|---|---|---|---|---|---|
| 7B | 24.3 | 53.8 | 730.8 | 329.8 | 2.22x |
| 13B | 19.3 | 42.3 | 918.4 | 419.3 | 2.19x |
| 30B | 5.1 | 15.6 | 3467.7 | 1133.0 | 3.06x |

Table 4: Time comparison for generation with cached sessions. The times are the total execution times in seconds of decoding 100 samples. All numbers are averaged over 3 runs.

### 3.5 Effect of Match and Copy Length

We study the effect of match and copy lengths *n* and *k* using the dev set. As can be seen in Figure 3, aggressive triggering (*n* = 1) and longer copy length gives larger speed-up across different settings, with the gains plateaued when copy length *k* grows past 15.

To further understand LLMA decoding behaviour, we collect the following decoding statistics on the dev set: (1) the number of triggering for the copy mechanism per sample; (2) the number of copied tokens accepted by the verification per sample; (3) the decoding steps required per sample. As can be seen in Figure 4, smaller match length *n* allows more triggering of copying, which leads to more accepted tokens and less decoding steps. Larger copying length *k* decreases the number of triggering because consecutive small copying steps for small *k* might be merged in one large copying step for large *k*. Larger *k* also leads to more accepted tokens and less decoding steps. As noted in Figure 3, fewer decoding steps by larger *k* give larger speed-up until *k* reaches 15 despite larger *k* wastes more computations when the copied tokens are not accepted. The advantages of fewer decoding steps are 1) better utilization of parallel computing of GPUs and 2) for larger models, fewer data transfers and synchronizations between GPUs.

Figure 3: Effect of match length (*n*) and copy length (*k*) on the dev set.

(a) 7B RAG

(b) 13B RAG

(c) 7B CAG

(d) 13B CAG

Figure 4: Decoding statistics with varying match length *n* and copy length *k* on the dev set. All statistics are shown on a per sample basis. The first row shows retrieval-augmented scenario and the second row shows cache-assisted scenario. The first column shows the triggering number of copy mechanism; the second column shows the number of copied tokens accepted after verification; the third column shows the decoding steps performed during LLMA decoding.

## 4 Conclusion

In this work, we propose LLMA, a new inference-with-reference decoding method to accelerate LLM generations. LLMA exploits the overlaps between generation contexts and outputs which naturally occur in several important LLM deployment scenarios such as retrieval-augmented generation, cache-assist generation and multi-turn conversations. LLMA is easy to deploy and requires no additional models. Experiments demonstrate the effectiveness of our method, achieving 2× speed-up across different model sizes and application scenarios.

## References

- Payal Bajaj, Daniel Campos, Nick Craswell, Li Deng, Jianfeng Gao, Xiaodong Liu, Rangan Majumder, Andrew McNamara, Bhaskar Mitra, Tri Nguyen, Mir Rosenberg, Xia Song, Alina Stoica, Saurabh Tiwary, and Tong Wang. Ms marco: A human generated machine reading comprehension dataset, 2018.

- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling, 2023.

- Tim Dettmers and Luke Zettlemoyer. The case for 4-bit precision: k-bit inference scaling laws, 2023.

- Elias Frantar and Dan Alistarh. Sparsegpt: Massive language models can be accurately pruned in one-shot, 2023.

- Luyu Gao, Zhuyun Dai, Panupong Pasupat, Anthony Chen, Arun Tejasvi Chaganty, Yicheng Fan, Vincent Y. Zhao, Ni Lao, Hongrae Lee, Da-Cheng Juan, and Kelvin Guu. Rarr: Researching and revising what language models say, using language models, 2022.

- Tao Ge, Heming Xia, Xin Sun, Si-Qing Chen, and Furu Wei. Lossless acceleration for seq2seq generation with aggressive decoding. *arXiv preprint arXiv:2205.10350*, 2022.

- Sylvain Gugger, Lysandre Debut, Thomas Wolf, Philipp Schmid, Zachary Mueller, and Sourab Mangrulkar. Accelerate: Training and inference at scale made simple, efficient and adaptable. https://github.com/huggingface/accelerate, 2022.

- OpenAI. Gpt-4 technical report, 2023.

- Xin Sun, Tao Ge, Furu Wei, and Houfeng Wang. Instantaneous grammatical error correction with shallow aggressive decoding. In *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)*, pp. 5937–5947, 2021.

- Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, Aurelien Rodriguez, Armand Joulin, Edouard Grave, and Guillaume Lample. Llama: Open and efficient foundation language models, 2023.

- Liang Wang, Nan Yang, Xiaolong Huang, Binxing Jiao, Linjun Yang, Daxin Jiang, Rangan Majumder, and Furu Wei. Text embeddings by weakly-supervised contrastive pre-training, 2022.

- Wenhui Wang, Furu Wei, Li Dong, Hangbo Bao, Nan Yang, and Ming Zhou. Minilm: Deep self-attention distillation for task-agnostic compression of pre-trained transformers, 2020.

- Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, Pierric Cistac, Tim Rault, Rémi Louf, Morgan Funtowicz, Joe Davison, Sam Shleifer, Patrick von Platen, Clara Ma, Yacine Jernite, Julien Plu, Canwen Xu, Teven Le Scao, Sylvain Gugger, Mariama Drame, Quentin Lhoest, and Alexander M. Rush. Transformers: State-of-the-art natural language processing. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, pp. 38–45, Online, October 2020. Association for Computational Linguistics. URL https://www.aclweb.org/anthology/2020.emnlp-demos.6.

- Heming Xia, Tao Ge, Si-Qing Chen, Furu Wei, and Zhifang Sui. Speculative decoding: Lossless speedup of autoregressive translation. *Openreview*, 2022a. URL https://openreview.net/forum?id=H-VlwsYvVi.

- Heming Xia, Tao Ge, Furu Wei, and Zhifang Sui. Lossless speedup of autoregressive translation with generalized aggressive decoding, 2022b.

- Canwen Xu, Wangchunshu Zhou, Tao Ge, Furu Wei, and Ming Zhou. Bert-of-theseus: Compressing bert by progressive module replacing. *arXiv preprint arXiv:2002.02925*, 2020.

## A Prompt Templates

The prompt template to get retrieval-augmented generation results from davinci-003 model is in Figure 5.

```text
Respond to the queries according to the presented documents. The query and
documents are given in a json string. Here are some guidelines for your response:
1. The response should be informative, visual , logical and actionable.
2. The response should be positive, interesting, entertaining and engaging.
3. The response should avoid being vague, controversial or off-topic.
4. The logics and reasoning in the response should be rigorous, intelligent and
defensible.
5. The response can provide additional relevant details to respond thoroughly and
comprehensively to cover multiple aspects in depth.
6. The presented documents may be incomplete or irrelevant to the query. The
response shouldn’t make assumptions on presented documents beyond what’s
presented.
7. If the presented documents do not contain sufficient information to answer the
query completely, the response should use only facts in the presented documents
and should not add any information by itself.
docs: [
{doc 1}
...
{doc n}]
query: {query}
response:
```

Figure 5: Prompt template to get generate retrieval-augmented generation from davinci-003.

A simplified prompt template used in our decoding experiments for our models is in Figure 6.

```text
docs:
{doc 1}
...
{doc n}
query: {query}
answer:
```

Figure 6: Prompt template used in decoding experiments for our models.
