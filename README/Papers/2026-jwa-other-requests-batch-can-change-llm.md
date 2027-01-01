# Other Requests in the Batch Can Change an LLM's Answer: Shared Early Stopping in KV Cache Quantization

> **Paper metadata**
>
> - **Authors:** Seunghui Jwa, Minsu Oh, Chanjun Park, Yeo-Chan Yoon
> - **Published:** first posted to arXiv 2026-10-05
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `DOI 10.1145/3862322.3877504; arXiv:2610.06251v2`
> - **Source URL:** https://doi.org/10.1145/3862322.3877504
> - **Edition:** doi:10.1145/3862322.3877504+arxiv:2610.06251v2
> - **Ingest source:** `README/Papers/pdfs/2026-jwa-other-requests-batch-can-change-llm.pdf`
> - **PDF SHA-256:** `cbe225adf3a74962cceb59a2f5776f2799268299fb76ab54daace90ea594ea9a`
> - **HTML SHA-256:** `19332499bbdc59729e7c15540920a8d350688b20faa429d36eaf653c1111ec7d`
> - **Evidence Digest:** `fce105a6e860bbc3b6f1f4711d35bfc7ab624fe683a592811318250df4929b39`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

Conference: Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining; February 15–19, 2027; Hong Kong, ChinaProceedings of the Twentieth ACM International Conference on Web Search and Data Mining (WSDM ’27), February 15–19, 2027, Hong Kong, ChinaDOI: 10.1145/3862322.3877504ISBN: 979-8-4007-3117-4/2027/02CCS: Computing methodologies Natural language processingCCS: Information systems Question answering

## Abstract.

LLM serving systems batch requests and often quantize the KV cache to save memory; a request’s output should not depend on the other requests in its batch. This is usually assumed to hold when each request has its own quantization parameters. We show that this assumption can fail. Half-Quadratic Quantization (HQQ), a KV cache quantizer in Hugging Face Transformers, fits each request’s parameters with a few iterative updates. However, it uses one early-stopping rule for the whole batch: all requests stop when the batch-average error stops decreasing. The other requests therefore influence how many updates each request receives. In one case, Llama-3.1-8B-Instruct answers the same GSM8K question correctly (17) in a batch with one unrelated question and incorrectly (7) with another. On GSM8K and HotpotQA with Llama-3.1-8B-Instruct and Qwen3-8B, we run each question twice, each time batched with a different unrelated question (runs A and B). Their outputs differ in 170 of 384 cases, but the correctness of the final answer changes in only 8 of 374 cases, none on HotpotQA. In every changed case, giving A the update counts recorded in B reproduces B’s output, and vice versa. Using a fixed number of updates, or stopping each request on its own error, removes all of them. Checking that parameters are not shared is therefore not enough; the stopping rule must be checked as well. These results hold for this HQQ backend with fixed input and computation.

###### Keywords:

LLM serving, KV cache quantization, reproducibility

(Footnote †: cc-license: by)

## 1. Introduction

LLM serving systems process many requests in one batch to use GPUs efficiently. The requests in a batch are usually unrelated, such as questions from different users. A basic expectation is that a request’s output depends only on its own input: if the same question is processed again with the same model and computation, it should receive the same answer, regardless of which other requests share its batch. We call this property _request independence_. Without it, an answer can change with unrelated traffic, which makes answers hard to reproduce. Prior work traces output variation to numerical execution, such as kernel choice or reduction order (Pham et al., 2020; Zhuang et al., 2022; Yuan et al., 2025; He and Thinking Machines Lab, 2025). We identify a different kind of cause: a decision shared by the batch, here when to stop, that sets how much computation each request receives, although no value crosses between requests.

To save memory, serving systems often quantize the KV cache, which stores the attention keys and values of previous tokens and grows with the context length. A quantizer splits the cache values into small groups and stores each group as low-bit integers with its own scale and zero point for reconstruction. Half-Quadratic Quantization (HQQ) (Badri and Shaji, 2023), available as a KV cache backend in Hugging Face Transformers (Wolf et al., 2020; Hugging Face, 2026), refines the zero points with a short iterative optimization. In the configuration we study, every group lies within a single request, and each update uses only that request’s values. HQQ therefore appears to preserve request independence.

This conclusion overlooks how the optimization stops. Each time HQQ quantizes the keys or values of one layer, it processes the whole batch in one call. The inspected implementation (HQQ Contributors, 2026) applies a single early-stopping rule to that call: all requests stop updating as soon as the reconstruction error averaged over the batch stops decreasing. The other requests therefore influence how many updates a given request receives, and a different number of updates can give that request a different quantized cache (Figure 1). Because generation reads this cache at every later step, a small difference in the cache can change the generated tokens.

_same question, two batches $\rightarrow$ two different answers_

Q: $4{\times}4{+}1{=}\,?$

other: $2{+}3{=}\,?$

**batch 1**

Q: $4{\times}4{+}1{=}\,?$

other: $7{\times}6{=}\,?$

**batch 2**

**same LLM**

HQQ

KV cache

stopping rule

$f($batch$)$

A: 17

(correct)

A: 16

(wrong)

3 updates

5 updates

Figure 1. Schematic with illustrative values, not the measured example in the text. The same question is batched with two unrelated questions. All requests stop updating when the batch-average error stops decreasing, so the question’s KV cache can be quantized with a different number of updates in each batch and the answer can change.The question "4 x 4 + 1 = ?" is placed in two batches, one with "2 + 3 = ?" and one with "7 x 6 = ?". Each batch enters a small stopping-rule module whose number of updates is a function of the batch; the first batch gets 3 updates and the second 5. Both the batch and the update count go into the same LLM with an HQQ KV cache, which answers 17 (correct) for the first batch and 16 (wrong) for the second.

This dependence appears in real outputs. We call the request whose output we examine the _target_ and the other request in its batch the _companion_. For one GSM8K arithmetic question (Cobbe et al., 2021), Llama-3.1-8B-Instruct (Grattafiori et al., 2024) answers 17, the correct answer, with one companion and 7 with another. The target’s tokens, positions, attention mask, padded batch shape, and cache values before quantization are identical, and attention never crosses requests.

We therefore ask whether fitting quantization parameters per request suffices for request independence. Our contributions are:

- •

**Dependence through shared stopping** (Section 3): per-request quantization updates do not make a request’s output independent of the batch, because one stopping decision for the whole batch lets another request change its update count. A toy example shows that this happens even in exact arithmetic.

- •

**Causal evidence** on complete outputs (Sections 4 and 5): with two models and two datasets, we run each target with two different companions (runs A and B). Their outputs differ in 170 of 384 cases; in all of them, giving A the update counts recorded in B reproduces B’s output, and vice versa.

- •

**Remedies and limits** (Sections 5 and 6): a fixed number of updates or stopping each request on its own error removes these changes with similar accuracy, whereas computing the shared error in higher precision does not.

## 2. Related Work

##### Numerical nondeterminism.

In deep-learning training, parallel execution and floating-point arithmetic in libraries such as TensorFlow and cuDNN make identical runs differ (Pham et al., 2020), and enforcing deterministic execution on GPUs can add large overhead (Zhuang et al., 2022). Studies of nondeterminism in LLM inference show that batch size, kernel choice, and floating-point precision change the order or precision of arithmetic and thereby change outputs (Yuan et al., 2025), and batch-invariant kernels make each request’s arithmetic independent of the batch (He and Thinking Machines Lab, 2025). These studies locate the cause in arithmetic, so they do not address dependence arising from the algorithm itself. Our runs differ even with identical arithmetic, so batch-invariant arithmetic alone would not remove this dependence.

##### Dependence through shared state.

Other work shows that requests can affect each other through state that the batch shares. Quantamination (Foerster et al., 2026) shows that dynamic quantization with statistics computed over the whole batch lets one request’s values change another request’s quantization parameters, which can leak data across the batch. In mixture-of-experts models, requests share limited expert capacity, so one request can change how another is routed (Hayes et al., 2024). Our finding belongs to this family, but the shared state is different. In those cases, the shared quantity enters each request’s computation directly, and the natural remedy is to compute it per request. In HQQ, each request already has its own scale and zero point, computed only from its own cache values; the only thing the batch shares is a single decision about when to stop. Per-request parameters are therefore not enough here, and an audit of request independence should cover control flow, such as when an iteration stops, and not only the values that each request computes with.

##### KV cache quantization.

KIVI (Liu et al., 2024) and KVQuant (Hooper et al., 2024) reduce KV cache memory with low-bit quantization and are evaluated by accuracy and memory use aggregated over benchmarks. HQQ (Badri and Shaji, 2023) was originally proposed for quantizing model weights. Weights are quantized once, before any request arrives, so a shared stopping decision cannot make one request depend on another. For the KV cache, however, a single call quantizes the caches of all requests in the batch, and the shared stopping decision now links them. Benchmark-average accuracy does not reveal this link, because answers change in both directions and the total stays almost the same. For a single question, however, the change matters: whether it is answered correctly can depend on an unrelated request (Section 5).

## 3. Why Separate Fitting Is Not Enough

Quantizing a request’s cache means choosing parameters, such as zero points, so that the reconstructed cache is close to the original values. Iterative quantizers such as HQQ make this choice by repeating an update. Each update can use only the request’s own values, yet a stopping rule sets the number of updates. If that rule looks at other requests, the number of updates, and therefore the final parameters, can depend on them.

##### Condition for independence.

Let $X_{r}$ be request $r$’s cache values in one quantization call, including padding, and $z_{r}$ its quantization parameters. The _update count_ is the number of updates before stopping. With fixed arithmetic, the parameters after $j$ updates are

$$
z_{r}(0)=I_{r}(X_{r}),\qquad z_{r}(j+1)=F_{r,j}(X_{r},z_{r}(j)), \tag{1}
$$

where $I_{r}$ computes the initial parameters and $F_{r,j}$ computes the next parameters from the current ones. Both use only the request’s own values $X_{r}$. $F_{r,j}$ may change with $j$ because HQQ increases a penalty weight on a fixed schedule. Let $R_{r}$ reconstruct the cache from the parameters. If a companion $c$ affects the target only through the update count $J(X_{r},X_{c})$, the target’s reconstruction is

$$
\widehat{X}_{r}(X_{c})=R_{r}\!\left(X_{r},z_{r}\!\left(J(X_{r},X_{c})\right)\right). \tag{2}
$$

Hence, if $J(X_{r},X_{c})$ has the same value for every companion $c$, so does the reconstruction $\widehat{X}_{r}$. If the update count varies with $c$, the reconstruction can also vary, as in the example below. Checking that each update uses only the request’s own values is therefore not enough: the update count must also be checked.

##### How HQQ stops.

The legacy HQQ optimizer used here runs at most 20 iterations. Each iteration reconstructs the cache from the current parameters, updates each group’s zero point locally, and computes the mean absolute reconstruction error over the batch; it stops, keeping the last update, once this error no longer decreases.

##### A toy example.

Suppose the target’s cache holds a single value, 0. Each update moves the target’s reconstruction one step closer to it, from 3 to 2, 1, and 0, so its error also falls from 3 to 2, 1, and 0. If the same batch also contains a companion, the stopping rule averages the two errors. If companion $a$ has errors 1, 2, 3, the averages are 2 and 2 at the first two checks. Because the average does not decrease at the second, HQQ stops the target with reconstruction 1. With companion $b$, whose errors are 3, 2, 1, 0, the averages are 3, 2, 1, 0 and keep decreasing, so the target is updated until its reconstruction reaches 0. Only the companion differs between the two runs.

##### Removing the dependence.

Two changes make the update count independent of the companion. Fixing the count makes it the same for every companion. Stopping each request on its own error, not on the batch average, makes the count depend only on the target’s values. Both change only the stopping, not the update in Equation 1.

## 4. Testing the Explanation

We test three predictions that follow from Section 3. We run each target $q$ twice: in run A it is batched with companion $a$, and in run B with companion $b$. Everything else about the target is identical in the two runs, including its token IDs, positions, attention mask, padded batch shape, and arithmetic; we call such runs _matched_. **P1**: changing the companion can alter the target’s update counts, its quantized cache, and therefore its output. **P2**: if the update counts carry the companion’s effect, rerunning A with B’s update counts should reproduce B’s output, and vice versa. **P3**: if the update count is companion-independent, the target’s output should not change.

##### Matched runs (P1).

To ensure that only the companion differs, both batches are left-padded to the length of the longest of $q$, $a$, and $b$. We verify that the target’s first next-token scores and its cache values before the first quantization are identical in A and B, so any later difference must arise during quantization. A companion that finishes early stays in the batch as padding, so the batch shape stays fixed while the target generates.

##### Data, models, and configuration.

We use 128 GSM8K test questions and 64 HotpotQA validation questions with distractor documents (Yang et al., 2018). Llama-3.1-8B-Instruct and Qwen3-8B (Yang et al., 2025), with thinking disabled, each answer all 192 target questions, giving 384 comparisons. Targets and two companions per target, drawn from the same dataset, are fixed before generation by a seeded hash, and no pair is excluded after observing outputs. GSM8K prompts request a final number after `####`, and HotpotQA prompts request a short answer. Output limits are 512 and 64 tokens. Runs use RTX A6000 GPUs, BF16 weights, greedy decoding, Hugging Face Transformers 5.17.0 (Wolf et al., 2020), and HQQ 0.2.8.post1 (HQQ Contributors, 2026) at revision `d88a488ec8aa`. The cache uses 4-bit HQQ, and each quantization group, the set of values that share one scale and zero point, holds 64 values from one token of one request, so every group’s parameters come from one request. Following Transformers’ quantized cache, new tokens stay unquantized until 128 accumulate and are then quantized with the existing cache. HQQ’s legacy optimizer runs in FP16 with at most 20 updates. This is one configuration, not all HQQ settings. (Footnote 1: Prompts, model revisions, and scripts: `https://github.com/ycyoon/LEAST-LM-release`)

##### Swapping update counts (P2).

Generating one answer involves many quantization calls: one for the keys and one for the values of each layer, repeated whenever newly generated tokens are quantized. For every pair whose output changes, we record the update count of each call in run A and in run B. We then rerun setting A with every call forced to use the count recorded in B, and setting B with the counts recorded in A, changing nothing else. We say the output transfers if the rerun produces exactly the other run’s output tokens and, at every quantization call, the same cache values before and after quantization, compared by hashes. To check that forcing counts does not itself alter the computation, we also rerun each run with its own counts, which should reproduce its output.

##### Stopping alternatives (P3).

We compare unmodified HQQ with four companion-independent alternatives: fixed 4 or 20 updates, no updates (initial parameters only), and per-request stopping, which applies HQQ’s test to each request’s own error and stops updating only that request. Two references complete the set: an unquantized BF16 cache checks that the matched runs themselves create no difference, and Optimum Quanto (Hugging Face, 2025), a quantizer without HQQ’s stopping rule, checks that quantization alone does not.

##### Outcomes.

We report separately whether the cache, the output text, and the correctness of the final answer change. To judge correctness on GSM8K, a simple rule-based program extracts the final number stated in each output, such as the number after `####`, as the model’s answer. It was fixed before the experiments and does not see the reference answer. Answers with no number or conflicting numbers are marked unresolved, not wrong.

## 5. Results

##### P1: Separate parameters do not ensure the same answer.

Table 1 shows that changing only the companion changes the target’s output in 170 of 384 comparisons. Outputs change in 169 of 256 GSM8K comparisons but in only 1 of 128 HotpotQA comparisons. In all 128 HotpotQA comparisons, the quantized cache differs between runs A and B, yet the answer is the same in 127 of them. HotpotQA answers are short (median 5 tokens, versus 202 and 266.5 for GSM8K), leaving few generation steps where a cache difference can change a token. In addition, the 64-token HotpotQA limit is below the 128-token quantization interval, so no quantization call follows the prompt during a HotpotQA answer, whereas a GSM8K answer can trigger several (see also Section 6). The tasks also differ in prompt and answer format, so our data do not separate these factors. On GSM8K, the final number can be extracted from both outputs in 246 comparisons; the other 10 have at least one unresolved answer and are excluded, and some may be lost answers. In 8 of the 246, the answer switches between correct and wrong: 5 become wrong and 3 become correct. Because the assignment of companions to runs A and B is arbitrary, this shows dependence, not lower accuracy.

Table 1. Unmodified 4-bit HQQ: comparisons whose output or correctness changes when only the companion changes. Correctness is the extracted final number for GSM8K (both extractable; 10 comparisons with an unresolved answer are excluded) and exact match for HotpotQA.

| Model | Dataset  | Output changes | Correctness changes |
| ----- | -------- | -------------- | ------------------- |
| Llama | GSM8K    | 80/128         | 6/122               |
| Qwen  | GSM8K    | 89/128         | 2/124               |
| Llama | HotpotQA | 0/64           | 0/64                |
| Qwen  | HotpotQA | 1/64           | 0/64                |
| Both  | GSM8K    | 169/256        | 8/246               |
| Both  | All      | 170/384        | 8/374               |

##### Other models, datasets, and bit widths.

We ran the same matched comparison, without count swapping, on a separate set: our two models plus Mistral-7B-Instruct-v0.3 (Mistral AI, 2024), Phi-4 (Abdin et al., 2024), and OLMo-2-1B-Instruct (Allen Institute for AI, 2025), each answering 32 questions from four further datasets, IFEval (Zhou et al., 2023), MuSiQue (Trivedi et al., 2022), SQuAD (Rajpurkar et al., 2016), and TriviaQA (Joshi et al., 2017), with 4-bit and 2-bit HQQ (Table 2). IFEval, an instruction-following task with free-form responses, changes most; the three short-answer QA datasets rarely change at 4 bits.

Table 2. Further datasets, five models pooled (160 comparisons each): changes in output and in task success.

|          | 4-bit  |      | 2-bit  |      |
| -------- | ------ | ---- | ------ | ---- |
| Dataset  | Output | Pass | Output | Pass |
| IFEval   | 121    | 4    | 146    | 22   |
| MuSiQue  | 7      | 0    | 44     | 0    |
| SQuAD    | 2      | 0    | 20     | 2    |
| TriviaQA | 3      | 0    | 20     | 2    |

##### P2: Update counts alone reproduce the outputs.

In all 170 comparisons whose output changes, swapping the update counts while leaving each companion in place reproduces the other run’s complete output and the same cache values at each quantization call of the target, in both directions (Table 3). The opening example also transferred on a different GPU and PyTorch version, although both outputs reached the 512-token limit instead of ending in 17 and 7.

Table 3. Tests on the update count (matched runs).

| Test                                                         | Result     |
| ------------------------------------------------------------ | ---------- |
| _P2: reruns of the 170 comparisons whose output changes_     |            |
| With the other run’s counts $\rightarrow$ other run’s output | 170/170    |
| With its own counts $\rightarrow$ its own output             | 170/170    |
| _P3: comparisons with a changed output_                      |            |
| Unmodified HQQ                                               | 170/384    |
| Fixed 4 / fixed 20 / no updates / per-request                | 0/384 each |
| BF16 / Quanto                                                | 0/384 each |

##### P3: A companion-independent update count removes the changes.

The four companion-independent alternatives give the same output for every target in both runs (Table 3), as Section 3 predicts. The two references, BF16 and Quanto, also never change, so neither the matched runs nor quantization alone creates a difference.

##### Side effects of removing the shared stop.

In 59 of 96 KV tensors from the test runs, unmodified HQQ stops before its 20-update limit (median 18 updates), so the shared stop is active in practice. Relative to unmodified HQQ, GSM8K final-number accuracy changes by $-0.4$ to $+0.4$ points with fixed 4 updates, $+0.4$ to $+1.2$ with fixed 20, $-3.5$ to $-0.4$ with no updates, and $-2.7$ to $-0.4$ with per-request stopping, counting unresolved answers as wrong or correct; HotpotQA F1 changes by 0 to $+2.9$, 0, 0 to $+2.3$, and $-0.02$ to 0 points, respectively. These differences are descriptive and do not establish that the methods are equally accurate. All quantized methods store the same 28% of the original tensor size. We timed five HQQ variants on the same 240 synthetic KV tensors (4 batch sizes, 5 lengths, 2 data types, 2 value distributions, 3 seeds) on an RTX A6000. On average, unmodified HQQ takes 23.2 ms, fixed 20 updates 22.0 ms (slower only for lengths of 2,048 or more), fixed 4 updates 9.8 ms, and no updates 4.1 ms. Per-request stopping takes 31.6 ms because our implementation still runs all 20 iterations. These times measure compression alone, not request latency or throughput during generation. For this implementation and the measured workloads, a small fixed number of updates is therefore a promising replacement for the shared stop: it removes the dependence with similar accuracy and lower compression time.

## 6. Boundaries and Limitations

##### Higher precision does not remove the dependence.

Across the 384 comparisons, the prompt is first quantized in 26,112 calls. With the FP16 average of unmodified HQQ, 10,543 of these calls give different results in runs A and B; computing the average in FP32, with the updates still in FP16, reduces this to 614. Yet the output still changes in 129 of 256 GSM8K comparisons (169 with FP16). In 23 of these 129, the caches after the prompt are identical, and the outputs diverge only after a later quantization call. FP32 makes the average more accurate, but it is still computed over the whole batch, so the companion can still change the update count.

##### Matched runs are not ordinary batching.

We change only the companion, whereas in ordinary serving a new batch also changes padding and arithmetic, which can change outputs by itself (Yuan et al., 2025). Fixing the update count removes only the dependence we study.

##### Limitations.

Our causal evidence covers one HQQ optimizer version and configuration, batches of two requests, two models, two datasets, fixed companion pairs, and greedy decoding. We do not estimate how often this occurs in deployed services or whether it leaks information.

##### Conclusion.

Fitting each request’s quantization parameters separately does not make its output independent of the batch when a shared stopping rule decides the number of updates. In our matched runs, this rule accounts for the observed output changes, although few affect answer correctness. Independence checks for iterative quantizers should therefore also cover the stopping rule.

###### Acknowledgements.

This work was supported by the Institute of Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT) (IITP-2026-RS-2026-25615817, AI Star Fellowship Support Program).

## Ethical Considerations

We use public benchmarks and model checkpoints under their original terms. We collected no private prompts or production traffic and obtained no new human annotations. Dependence on other requests in the batch can undermine the reproducibility of an answering service, but our experiments do not establish information disclosure or an attack on a deployed system. A fixed number of updates or per-request stopping removes the dependence shown here only under the stated conditions; presenting it as a general safety guarantee would be misleading. Generative AI assisted code implementation, experiment execution, aggregation of recorded results, and manuscript editing, including grammar checking. The authors retain responsibility for the claims, evidence, and submission declarations.

## References

- Abdin et al. (2024) Marah Abdin, Jyoti Aneja, Harkirat Behl, et al. 2024. Phi-4 Technical Report. _arXiv preprint arXiv:2412.08905_ (2024). `https://arxiv.org/abs/2412.08905`
- Allen Institute for AI (2025) Allen Institute for AI. 2025. OLMo-2-0425-1B-Instruct: Model Card. `https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct`
- Badri and Shaji (2023) Hicham Badri and Appu Shaji. 2023. Half-Quadratic Quantization of Large Machine Learning Models. HQQ project technical report. `https://dropbox.github.io/hqq_blog/`
- Cobbe et al. (2021) Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. 2021. Training Verifiers to Solve Math Word Problems. _arXiv preprint arXiv:2110.14168_ (2021). `https://arxiv.org/abs/2110.14168`
- Foerster et al. (2026) Hanna Foerster, Ilia Shumailov, Cheng Zhang, Yiren Zhao, Jamie Hayes, and Robert Mullins. 2026. Quantamination: Dynamic Quantization Leaks Your Data Across the Batch. arXiv preprint arXiv:2604.26505. arXiv:2604.26505 `https://arxiv.org/abs/2604.26505`
- Grattafiori et al. (2024) Aaron Grattafiori et al. 2024. The Llama 3 Herd of Models. _arXiv preprint arXiv:2407.21783_ (2024). `https://arxiv.org/abs/2407.21783`
- Hayes et al. (2024) Jamie Hayes, Ilia Shumailov, and Itay Yona. 2024. Buffer Overflow in Mixture of Experts. NeurIPS Workshop on Safe Generative AI. `https://openreview.net/pdf?id=SKWidEjUgU`
- He and Thinking Machines Lab (2025) Horace He and Thinking Machines Lab. 2025. Defeating Nondeterminism in LLM Inference. Thinking Machines Lab technical report. `https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/`
- Hooper et al. (2024) Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer, and Amir Gholami. 2024. KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization. In _Advances in Neural Information Processing Systems_, Vol. 37. `https://proceedings.neurips.cc/paper_files/paper/2024/hash/028fcbcf85435d39a40c4d61b42c99a4-Abstract-Conference.html`
- HQQ Contributors (2026) HQQ Contributors. 2026. HQQ Legacy Proximal Optimizer: Pinned Implementation. `https://github.com/dropbox/hqq/blob/d88a488ec8aa2d58362ef2038a52bca862db2e74/hqq/core/optimize.py` Version 0.2.8.post1, commit d88a488ec8aa2d58362ef2038a52bca862db2e74; inspected September 12.
- Hugging Face (2025) Hugging Face. 2025. Optimum Quanto, version 0.2.7. `https://github.com/huggingface/optimum-quanto/tree/v0.2.7`. Public quantization implementation, version 0.2.7.
- Hugging Face (2026) Hugging Face. 2026. Cache Strategies: Transformers 5.17.0 Documentation. `https://huggingface.co/docs/transformers/v5.17.0/en/kv_cache` Accessed 12 September 2026.
- Joshi et al. (2017) Mandar Joshi, Eunsol Choi, Daniel S. Weld, and Luke Zettlemoyer. 2017. TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension. In _Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_. 1601–1611. doi:10.18653/v1/P17-1147
- Liu et al. (2024) Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, and Xia Hu. 2024. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. In _Proceedings of the 41st International Conference on Machine Learning_ _(Proceedings of Machine Learning Research, Vol. 235)_. 32332–32344. `https://proceedings.mlr.press/v235/liu24bz.html`
- Mistral AI (2024) Mistral AI. 2024. Mistral-7B-Instruct-v0.3: Model Card. `https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3` Evaluated revision c170c708c41dac9275d15a8fff4eca08d52bab71.
- Pham et al. (2020) Hung Viet Pham, Shangshu Qian, Jiannan Wang, Thibaud Lutellier, Jonathan Rosenthal, Lin Tan, Yaoliang Yu, and Nachiappan Nagappan. 2020. Problems and Opportunities in Training Deep Learning Software Systems: An Analysis of Variance. In _Proceedings of the 35th IEEE/ACM International Conference on Automated Software Engineering (ASE)_. 771–783. doi:10.1145/3324884.3416545
- Rajpurkar et al. (2016) Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, and Percy Liang. 2016. SQuAD: 100,000+ Questions for Machine Comprehension of Text. In _Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing_. 2383–2392. doi:10.18653/v1/D16-1264
- Trivedi et al. (2022) Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal. 2022. MuSiQue: Multihop Questions via Single-hop Question Composition. _Transactions of the Association for Computational Linguistics_ 10 (2022), 539–554. doi:10.1162/tacl_a_00475
- Wolf et al. (2020) Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, Pierric Cistac, Tim Rault, Remi Louf, Morgan Funtowicz, Joe Davison, Sam Shleifer, Patrick von Platen, Clara Ma, Yacine Jernite, Julien Plu, Canwen Xu, Teven Le Scao, Sylvain Gugger, Mariama Drame, Quentin Lhoest, and Alexander Rush. 2020. Transformers: State-of-the-Art Natural Language Processing. In _Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations_. 38–45. doi:10.18653/v1/2020.emnlp-demos.6
- Yang et al. (2025) An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, et al. 2025. Qwen3 Technical Report. _arXiv preprint arXiv:2505.09388_ (2025). `https://arxiv.org/abs/2505.09388`
- Yang et al. (2018) Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William Cohen, Ruslan Salakhutdinov, and Christopher D. Manning. 2018. HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering. In _Proceedings of EMNLP_. 2369–2380. doi:10.18653/v1/D18-1259
- Yuan et al. (2025) Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. 2025. Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference. In _Advances in Neural Information Processing Systems_, Vol. 38. `https://proceedings.neurips.cc/paper_files/paper/2025/hash/f80094a824ba5912d4a2de169c404a40-Abstract-Conference.html`
- Zhou et al. (2023) Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. 2023. Instruction-Following Evaluation for Large Language Models. _arXiv preprint arXiv:2311.07911_ (2023). `https://arxiv.org/abs/2311.07911`
- Zhuang et al. (2022) Donglin Zhuang, Xingyao Zhang, Shuaiwen Song, and Sara Hooker. 2022. Randomness in Neural Network Training: Characterizing the Impact of Tooling. In _Proceedings of Machine Learning and Systems_, Vol. 4. 316–336.
