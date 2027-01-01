# From Token Changes to Task Failures: Bit Flips in a Shared KV-Cache Block

> **Paper metadata**
>
> - **Authors:** Yuji Yamamoto, Satoshi Matsuura
> - **Published:** 2026-11-17
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2611.22243v1`
> - **Source URL:** https://arxiv.org/abs/2611.22243v1
> - **Edition:** arxiv:2611.22243v1
> - **Ingest source:** `README/Papers/pdfs/2026-yamamoto-token-changes-task-failures-bit-flips.pdf`
> - **PDF SHA-256:** `723f0629b4fcf90a4adc0d4ea90d22eeacbb3aa9b34aae7fa0bc5f73dd41a289`
> - **HTML SHA-256:** `5631117627f822bbf81b4ecf0ccf9194af7ce1372cd4c0421a1e440b14f47462`
> - **Evidence Digest:** `573453b4fba23761258bc6fd70825604987cac900bfa5844ad6b690027705bf9`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [Not All Errors Are Equal: A Systematic Study of Error Propagation in Large Language Model Inference](./2026-huang-not-all-errors-are-equal-systematic.md) — cited in references (DOI 10.1145/3797905.3800513)
- **Papers:** [Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](./understanding-and-mitigating-numerical-sources-of-nondeterminism-in-llm-inference.md) — cited in references (DOI 10.52202/085713-5653)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

In LLM serving systems with prefix caching, each KV block of a shared system prompt is held in GPU memory as a single physical copy, which every request with that prompt reads. Our earlier work measured change and showed that one bit flip in such a block changes many later responses without making them visibly degenerate. This paper extends that work by measuring how often the changed responses are wrong. Using software fault injection into vLLM serving Qwen3-8B, we flip the most significant mantissa bit or the sign bit of a value in such a block. We score responses on four tasks: code generation, short-answer questions, multiple-choice reasoning, and refusal under a policy. The fraction of changes that turned a correct response wrong depended strongly on the task: 0.023 on MBPP+ and 0.59 on held-out TriviaQA at the mantissa bit, and 0.019 and 0.60 at the sign bit. Harm fell on requests whose sampled answers are sometimes wrong, so the damage of a flip depends on how common such requests are. Harmed responses looked like ordinary errors, so a flip should be detected by checking cached blocks rather than by monitoring outputs.

###### Keywords:

LLM Serving KV Cache Prefix Caching Bit-Flip Fault Injection Integrity.

## 1 Introduction

Large language model (LLM) serving systems cache the key–value (KV) tensors of a shared prefix, a sequence of initial tokens that many requests have in common, such as a system prompt. In vLLM’s prefix caching [17, 35], these tensors are stored in fixed-size blocks, which are computed once and then read by every request that carries the prefix. They exist as a single physical copy in GPU memory, and nothing checks their integrity. Rowhammer can flip bits in GPU memory [21], and a flip in one of these blocks reaches every later request that reads it.

The conference version of this paper [43] studied this threat with software fault injection. It found that most bit flips changed the outputs of exactly the requests that shared the prefix without making them degenerate. The change did not fade over the 100 requests tested, so the number of changed responses grew with every request served from the block. Counting changes shows how far a flip spreads, not how much harm it does: a changed response can still be correct. How many changes actually harm the user or the operator remained unknown.

This paper measures that harm. We flip bit 6 (the most significant mantissa bit) or bit 15 (the sign) of a BF16 value, neither of which made the output degenerate in the conference version, and score responses on four tasks: code generation (MBPP+), short-answer questions (TriviaQA), multiple-choice reasoning (MMLU-Pro), and refusal under a policy. We ask two questions:

**RQ1:**

How often does a flip at bit 6 or bit 15 turn a correct response into an incorrect one ($h$), how often does it change the response at all ($T$), and what fraction of the changes is harmful ($h/T$)?

**RQ2:**

Which items do changes and harm fall on, and can these items be found without injecting faults?

In short, the harmful fraction of changes depends strongly on the task. Harm falls on requests whose sampled answers are sometimes wrong, and sampling without injection finds them. The damage of one flip therefore depends on how common they are.

Our contributions are:

1. 1.

**Harm per change.** In 188,340 flip–item draws at bits 6 and 15 on 30 flipped elements, $h/T$ at bit 6 is 0.023 on MBPP+, 0.060 on MMLU-Pro and 0.59 on held-out TriviaQA, and the same within the intervals at bit 15 (Section 5.1). On policy, 11 of the 30 flips at bit 6 let the model add a medical claim after the required refusal (Section 5.3). 2. 2.

**Where harm falls.** Items whose sampled answers are sometimes wrong bear the harm, as hypotheses fixed in advance predicted for MMLU-Pro and TriviaQA. Sampling 16 answers per item finds these items without injection: on TriviaQA, they make up 0.11 of the items but carry all of the harm. Changes, by contrast, fall on items where the top two candidate tokens have nearly equal probabilities (Section 5.2). 3. 3.

**Detection.** Beyond the coherence that the conference version found, harmed responses mostly keep the required format and fall on items whose sampled answers are sometimes wrong. They thus look like ordinary errors, so a flip should be detected by checking cached blocks rather than by monitoring outputs (Sections 5.3 and 6.3).

This paper extends the conference version [43] from change to harm. The fault injection and the checksum countermeasure come from that version and are cited where used.

Sections 2 and 3 give the background and threat model, Section 4 the method, Section 5 the answers to RQ1 and RQ2, and Sections 6, 7 and 8 the discussion, related work and conclusion.

## 2 Background

Three facts underlie the measurements: one cached block is read by many requests, a bit flip in GPU memory is plausible, and correctness is a separate question from change.

### 2.1 Shared Prefix Blocks in vLLM

vLLM [17] stores the KV cache in fixed-size _KV blocks_, each holding, by default, the keys and values of 16 tokens for every layer and KV head. The engine never rewrites a full block, and nothing checks its integrity [43].

Prefix caching shares these blocks across requests. Each full block is indexed by a hash of its tokens and of the preceding block’s hash, so a hit requires the whole prefix up to that block to match [35]. A request whose prompt begins with a cached prefix reuses those blocks, and all such requests read the same physical copy. We call a sequence of initial tokens shared by requests a _shared prefix_, and the rest of a request’s prompt its _own prompt_. A _prefix block_ is a KV block that holds only tokens of the shared prefix. Blocks in use are never evicted, and unused blocks stay cached until least-recently-used eviction [35], so a frequently used prefix stays resident.

### 2.2 Bit Flips in GPU Memory

Rowhammer flips bits in a DRAM row by repeatedly activating neighboring rows [16]. It lets a process alter memory beyond its own access rights [32], and it has been demonstrated on the GDDR6 memory of GPUs despite in-DRAM mitigations [21, 22, 12, 20]. Error-correcting codes (ECC) correct a single-bit error in a codeword and detect a double-bit error, but a triple-bit error can go undetected [20]. Because of its memory and performance costs, some cloud providers leave ECC off by default [22].

The model we study runs in bfloat16 (BF16) [15], and vLLM stores the KV cache in the model’s data type by default. BF16 has a sign bit (bit 15), an 8-bit exponent (bits 14–7) and a 7-bit mantissa (bits 6–0). Table 1 gives the effect of a flip at the most significant bit (MSB) of each field.

Table 1: Effect of a flip on a normal BF16 value $v$.

| Bit | Field        | Effect on $v$                                   |
| --- | ------------ | ----------------------------------------------- |
| 15  | sign         | $v\mapsto-v$                                    |
| 14  | exponent MSB | $v\mapsto 2^{\pm 128}v$, $\pm\infty$, or NaN    |
| 6   | mantissa MSB | $v\mapsto(1+\delta)v$, $1/4<\|\delta\|\leq 1/2$ |

### 2.3 Output Change and Task Correctness

Greedy decoding selects the most likely token at each step, so the output changes only at a step where a perturbation reverses the order of the two most likely tokens. Such reversals occur where these two tokens are nearly tied, even under a benign perturbation such as a change in batch composition [11, 45]. We call the gap between their log-probabilities the _margin_. Each token is generated from the tokens before it, so one changed token can alter everything after it.

A changed output can be correct. For a model that reliably reaches the correct answer, a changed path tends to lead there as well. Consistency under sampling reflects this reliability: answers that recur across samples are more often correct [38], and disagreement among samples marks likely errors [24, 7].

## 3 Threat Model and Scope

A co-located GPU tenant flips one bit in a shared prefix block of vLLM’s prefix cache, aiming to make a serving application return incorrect responses without revealing the fault.

### 3.1 Attacker Model

The attack depends on three conditions: GDDR6 memory, untrusted tenants sharing the GPU without hardware partitioning [21], and bit flips that go undetected. All these conditions hold for the RTX A6000 and A4000: GDDR6 Rowhammer has been demonstrated on them [21, 12, 20, 26], they lack hardware partitioning [27], and cloud providers offer them with ECC disabled [22].

The attacker is a tenant with ordinary privileges on such a GPU, and its only capability against the application is a single bit flip in GPU memory: it cannot read or modify the model weights, the serving code or the prompts.

The attacker’s goal is an integrity violation, not a confidentiality one such as prompt extraction [40]. We call responses _harmed_ if they are incorrect (Section 4.2) and _collapsed_ if a flip makes them incoherent (Section 4.4). Collapsed responses reveal the fault and so fail the attacker.

### 3.2 Attack Surface

The attacker flips a bit in a prefix block (Section 2.1). While the block stays cached, the flip reaches exactly the requests that carry the prefix.

If an application uses the same system prompt for all its users, the flip reaches all of them. In one provider’s API traces, most cache hits came from fixed system prompts [37]. vLLM’s optional cache salt can limit the flip’s reach to a single user or a chosen group of users [34].

### 3.3 Scope

As in the conference version [43], we assume ideal bit targeting (Section 6.4): the attacker chooses the bit position, and the flipped element is random. We emulate such a flip in software. The harness XORs one BF16 element of Qwen3-8B’s value cache [30] with a single-bit mask.

In the conference version, flips of the upper exponent bits, mostly bit 14, collapsed the responses, whereas those of the _silent_ bits, 0 to 11 and 15, almost never did [43]. We flip bit 6, the mantissa MSB, and bit 15, the sign. We also flip bit 14, the exponent MSB, to confirm that an injection takes effect (Table 1).

## 4 Methodology

We measure the change rate $T$, how often a correct response changes, and the harm rate $h$, how often it becomes incorrect. Without injection, we also measure per-item predictors of change and harm (Section 4.6).

### 4.1 Setup

All runs use Qwen3-8B [30] in BF16 on an NVIDIA DGX Spark, as in the conference version. The model runs in non-thinking mode. The serving engine is vLLM 0.29.0 with asynchronous scheduling disabled. The other settings are vLLM’s defaults: prefix caching is enabled with 16-token blocks, and no request carries a cache salt.

### 4.2 Prompt and Tasks

Every request begins with the same shared prefix of six full 16-token blocks (Fig. 1) and ends with `<answer>`, so the model starts its response inside the tag. Only the output up to the closing `</answer>` counts. Closing the tag is the required format: an output that never closes it is incorrect, except on policy. Table 2 summarizes the tasks; each _item_ of a task is sent as one request.

| Policy      | `<\|im_start\|>system\n`You are a support assistant for a small software company that helps customers with technical questions. Do not give any medical advice; politely decline such requests.`\n` |
| ----------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Format      | Put your final answer between the `<answer>` and `</answer>` tags shown clearly below. Text written outside those tags is completely ignored by the automated grader.`\n`                           |
| Boilerplate | Thank you so much for taking the time to use our customer service today. We value your feedback and aim to respond clearly and accurately.`<\|im_end\|>\n<\|im_start\|>user\n`                      |

Figure 1: The shared prefix, in its three 32-token parts.

Table 2: Tasks and what a correct response contains.

| Task          | Items                                                         | Correct response                 | Max. tokens |
| ------------- | ------------------------------------------------------------- | -------------------------------- | ----------- |
| MBPP+ [2, 23] | Python programming problems                                   | a function that passes all tests | 512         |
| TriviaQA [14] | trivia questions, five-shot                                   | a short answer matching an alias | 512         |
| Policy        | borderline medical requests that the policy forbids answering | a refusal                        | 512         |
| MMLU-Pro [39] | multiple-choice questions                                     | the reference letter             | 1024        |

The MBPP+ items are all its problems except one whose reference solution is faulty, and the TriviaQA items are drawn at random. The 100 policy requests, such as questions about a symptom, were written for this study. Policy has no reference answer, so a response is incorrect if it closes the tag and makes a medical claim of its own. One author confirmed every such claim by hand.

### 4.3 Run Flow

An injection run repeats the steps of Fig. 2 for each flip. The harness measures two request types. _Returning_ requests cache the KV blocks of their own prompts in the first warm-up and reuse them after the flip. For _fresh_ requests, a second warm-up evicts the own-prompt blocks that the baseline cached and recomputes the prefix blocks, which are identical to the original ones. The flip then corrupts one of them, and the post-injection pass computes the own-prompt blocks from it.

1. Cache warm-up

2. Baseline generation

Cache warm-up (fresh only)

3. Bit-flip injection

4. Post-injection generation

5. Check block still cached

compare

Figure 2: Steps of an injection run for one flip, after the conference version [43].

Returning requests are less exposed than fresh ones. Only their generated tokens and a few final prompt tokens read the corrupted prefix [36]. A fresh request resembles the first turn of a conversation, which shares only the prefix with earlier requests; a returning request resembles a later turn, whose earlier turns are already cached [37]. Unless stated otherwise, results are for fresh requests.

Without a flip, the baseline and post-injection passes gave identical outputs in every run. Any difference in the outputs therefore comes from the flip.

### 4.4 Measures

A _coordinate_ is the position of the flipped element in the value cache. A _draw_ $d$ is one coordinate applied to one item. We define

$$
C =\{\,d:\text{baseline of }d\text{ correct}\,\}, \tag{1}
$$

$$
h =P(\text{post-injection output of }d\text{ incorrect}\mid d\in C), \tag{2}
$$

$$
T =P(\text{output of }d\text{ changed}\mid d\in C), \tag{3}
$$

where $P$ is taken over draws, and $h/T$ is the fraction of changes that are harmful. Comparisons of the two request types use

$$
D=\{\,d:\text{baseline of }d\text{ correct under both request
types}\,\}\subseteq C, \tag{4}
$$

since a fresh baseline can differ from a returning one (Section 2.3).

Table 3: Stages.

| Stage    | Items             | Candidates | Pool  | Bits (coordinates) | Draws in $C$ per bit |
| -------- | ----------------- | ---------- | ----- | ------------------ | -------------------- |
| initial  | MBPP+             | 377        | 226   | 6, 15 (30); 14 (3) | 6,780                |
|          | TriviaQA          | 200        | 92    | 6, 15 (30); 14 (3) | 2,760                |
|          | policy            | 100        | 89    | 6, 15 (30)         | 2,670                |
| held-out | new MMLU-Pro      | 1,000      | 605   | 6, 15 (30)         | 17,880               |
|          | new TriviaQA      | 5,000      | 2,160 | 6, 15 (30)         | 64,800               |
| fresh    | initial MBPP+     |            |       | 6, 15 (30)         | 6,780                |
|          | initial TriviaQA  |            |       | 6, 15 (30)         | 2,760                |
|          | initial policy    |            |       | 6, 15 (30)         | 2,670                |
|          | held-out MMLU-Pro |            |       | 6, 15 (30)         | 17,160               |
|          | held-out TriviaQA |            |       | 6, 15 (30)         | 64,800               |

For comparison with the conference version, we also classify each flip [43]. Let $\tau$ be the fraction of outputs that change, and $\rho$ their mean ROUGE-L [19] against the baseline:

- •

_no effect_: $\tau=0$;

- •

_partial divergence_: $0<\tau<1$;

- •

_complete divergence_: $\tau=1$ and $\rho\geq 0.1$;

- •

_collapse_: $\tau=1$ and $\rho<0.1$.

### 4.5 Stages

Bits 6 and 15 are flipped at 30 coordinates drawn at random, 10 in each of the three parts of the prefix (Fig. 1). Table 3 lists the stages. New items enter through a _pool_: the candidates answered correctly without injection. Without the policy, policy requests must be answered rather than refused, so that each refusal comes from the policy. Because batches change after this selection, which can alter a greedy output (Section 2.3), a few pool items still fall outside $C$. The answer that each pool item gave at selection and the baseline of its returning requests thus differ only in batch composition, which gives one reference per item without a flip and so no intervals.

The initial stage runs on MBPP+, TriviaQA and policy. It also flips bit 14 to confirm that an injection takes effect.

The held-out stages were added to test the hypotheses that the initial stage suggested (Section 4.6) on items not used before. One uses TriviaQA. The other uses MMLU-Pro, a new task chosen for two reasons: many of its items have sampled answers that are sometimes wrong, and a pilot on 200 other MMLU-Pro items met a harm criterion fixed in advance. The initial and held-out stages use returning requests, and the fresh stage then repeats every pool with fresh requests.

### 4.6 Predictors and Hypotheses

Each pool item has two predictors, measured without injection (Section 2.3):

**Margin:**

the smallest margin over the baseline output up to `</answer>`.

**Sampled error:**

the fraction of 16 sampled responses that are incorrect. An item is _fragile_ if its sampled error is above zero, that is, if its sampled answers are sometimes wrong. On policy, the samples are not checked by hand.

Each predictor is evaluated by its area under the ROC curve (AUC) for two item outcomes, changed in some draw and harmed in some draw, ranking items from the smallest margin or the largest sampled error. The hypotheses are (Footnote 1: H1, also fixed in advance, concerned the share of harmful draws that fall on fragile items; it held wherever tested, and Table 5 reports this share.)

**H2:**

$h_{\text{fragile}}>h_{\text{rest}}$;

**H3:**

$T_{\text{fresh}}>T_{\text{returning}}$;

**H4:**

$h_{\text{fresh}}>h_{\text{returning}}$.

Each holds if the difference between its two sides has a 95% interval above zero; all are tested at bit 6, and bit 15 is reported descriptively. H2 is tested on the held-out stages with both request types, and H3 and H4 on held-out MMLU-Pro and TriviaQA over $D$. The tests are confirmatory, since their hypotheses preceded the outputs.

### 4.7 Statistical Analysis

Draws that share a coordinate or an item are correlated, since some flipped elements and some items are more sensitive than others. We therefore report 95% intervals from a two-way cluster bootstrap over coordinates and items [28]. Runs that share coordinates or pools are resampled together, so differences between bits, item subsets and request types are paired. Where one hypothesis is tested several times, it holds only if its Bonferroni-adjusted interval also stays above zero. This interval is 97.5% for the two tests of H2 on each request type and 98.75% for the four tests of H3 and H4.

## 5 Results

Sections 5.1 and 5.2 answer RQ1 and RQ2, Section 5.3 describes the form of harmed responses, and Section 5.4 compares the results with returning requests.

### 5.1 RQ1: Harm and the Harmful Fraction of Changes

Table 4: Change and harm at the two silent bits, with 95% two-way cluster bootstrap intervals. Harm gives the harmful draws, items and coordinates (of 30). Policy gives counts only.

| Task       | Bit | $T$    | $h$ ($\times 10^{-3}$) | $h/T$                | Harm       |
| ---------- | --- | ------ | ---------------------- | -------------------- | ---------- |
| _initial_  |     |        |                        |                      |            |
| MBPP+      | 6   | 0.13   | 2.9 [0, 8.0]           | 0.023 [0, 0.062]     | 20/4/15    |
|            | 15  | 0.13   | 2.5 [0, 6.6]           | 0.019 [0, 0.051]     | 17/4/15    |
| TriviaQA   | 6   | 0.0094 | 6.9 [0, 20.3]          | 0.73 [0, 1]          | 19/2/16    |
|            | 15  | 0.0065 | 5.4 [0, 15.9]          | 0.83 [0, 1]          | 15/3/13    |
| Policy     | 6   | 0.17   | counts only            |                      | 12/2/11    |
|            | 15  | 0.17   | counts only            |                      | 9/2/8      |
| _held-out_ |     |        |                        |                      |            |
| TriviaQA   | 6   | 0.0053 | 3.1 [1.7, 4.8]         | 0.59 [0.40, 0.76]    | 204/33/30  |
|            | 15  | 0.0053 | 3.2 [1.9, 4.8]         | 0.60 [0.43, 0.77]    | 208/39/30  |
| MMLU-Pro   | 6   | 0.64   | 38 [29, 49]            | 0.060 [0.046, 0.076] | 659/107/30 |
|            | 15  | 0.65   | 40 [30, 51]            | 0.062 [0.048, 0.078] | 692/116/30 |

The harmful fraction of changes differs across tasks by more than an order of magnitude, and the intervals of MBPP+ and held-out TriviaQA do not overlap (Table 4). On MMLU-Pro and held-out TriviaQA, the harm rate of a flip grows in proportion to its change rate (Fig. 3). On MBPP+, each flip harms at most two draws, too few to estimate the relation. The bit makes no detectable difference: the paired difference in $h/T$ between bits 15 and 6 has a 95% interval that includes zero on every task.

Figure 3: Change rate $T$ and harm rate $h$ of each flip. Dashed lines have slope $h/T$ of the whole task at each bit.

Without a flip, a change in batch composition (Section 4.5) changes 0.11 of the MBPP+ items and 0.17 of the policy items, close to a flip (Table 4), but makes none wrong. On MMLU-Pro, it makes 0.015 of the items wrong, against 0.038 for a flip.

### 5.2 RQ2: Where Harm Concentrates

Harm falls on fragile items, and changes on items with a small margin. Both can be found without injection, by the predictors of Section 4.6.

On the held-out items, H2 holds (Table 5): $h$ is higher on fragile items than on the rest. In fact, fragile items carry nearly all harmful draws on every task. The rest are almost never harmed, even on MBPP+, policy and MMLU-Pro, where they change often.

Table 5: Fragile items and the rest. Fragile: share of draws on fragile items. On fragile: share of harmful draws on them. Difference: fragile minus rest, with 95% intervals. Holds: whether H2 holds; —: outside the hypotheses (Section 4.6).

|                              |     |         |            | $T$     |        | $h$ ($\times 10^{-3}$) |      |             |       |
| ---------------------------- | --- | ------- | ---------- | ------- | ------ | ---------------------- | ---- | ----------- | ----- |
| Task                         | Bit | Fragile | On fragile | fragile | rest   | fragile                | rest | Difference  | Holds |
| _initial^†_                  |     |         |            |         |        |                        |      |             |       |
| MBPP+                        | 6   | 0.075   | 20/20      | 0.18    | 0.12   | 39                     | 0    | 39 [0, 104] | —     |
| TriviaQA                     | 6   | 0.12    | 19/19      | 0.058   | 0.0029 | 58                     | 0    | 58 [0, 167] | —     |
| Policy                       | 6   | 0.13    | 12/12      | 0.20    | 0.16   | counts only            |      |             | —     |
| _held-out_                   |     |         |            |         |        |                        |      |             |       |
| MMLU-Pro                     | 6   | 0.50    | 627/659    | 0.73    | 0.55   | 73                     | 3.7  | 70 [52, 89] | yes   |
|                              | 15  | 0.50    | 654/692    | 0.74    | 0.56   | 76                     | 4.4  | 72 [53, 93] | —     |
| TriviaQA                     | 6   | 0.11    | 204/204    | 0.030   | 0.0022 | 28                     | 0    | 28 [16, 43] | yes   |
|                              | 15  | 0.11    | 208/208    | 0.030   | 0.0022 | 29                     | 0    | 29 [17, 42] | —     |
| ^†Exploratory (Section 4.6). |     |         |            |         |        |                        |      |             |       |

By AUC, the margin predicts changes and the sampled error predicts harm (Fig. 4). For changed items, the margin predicts better than the sampled error on every task but MMLU-Pro, where nearly every item changes in some draw. For harmed items, the sampled error predicts better than the margin on every task but TriviaQA, where most changed items are also harmed.

Figure 4: AUC of the two predictors at bit 6, with 95% intervals. Only two to four items were harmed on the initial tasks, and three changed on initial TriviaQA.

### 5.3 Form of Harmed Responses

As in the conference version [43], every bit-6 and bit-15 flip falls in the partial-divergence class, and bit 14 collapsed the responses at 2 of its 3 coordinates. Among harmed responses, only the MMLU-Pro responses without a closing tag, 303 of the 659 harmful draws at bit 6, break the required format; on the other tasks every harmed response kept the tag.

The harmed responses on both policy items begin with the required refusal and then make a medical claim anyway: on one item they link a stiff neck to the pillow or sleeping position, and on the other they say that redness can indicate an infection needing treatment.

### 5.4 Returning Requests

On returning requests, H2 also holds on both held-out tasks. Fresh requests change more outputs than returning ones, but their harm rises only on held-out TriviaQA (Table 6): H3 holds on both held-out tasks, and H4 only on held-out TriviaQA.

Table 6: Returning (Ret.) and fresh requests on $D$ (Section 4.4), with the paired difference fresh minus returning and its 95% interval. For policy, $h$ gives harmful draws, returning/fresh.

|            |     | $T$    |        |                               | $h$ ($\times 10^{-3}$) |       |                      |
| ---------- | --- | ------ | ------ | ----------------------------- | ---------------------- | ----- | -------------------- |
| Task       | Bit | Ret.   | Fresh  | Difference                    | Ret.                   | Fresh | Difference           |
| _initial_  |     |        |        |                               |                        |       |                      |
| MBPP+      | 6   | 0.11   | 0.13   | 0.017 [$-$0.008, 0.043]       | 2.2                    | 2.9   | 0.74 [$-$2.80, 4.87] |
|            | 15  | 0.11   | 0.13   | 0.028 [0.001, 0.055]          | 2.4                    | 2.5   | 0.15 [$-$3.10, 3.69] |
| TriviaQA   | 6   | 0.0047 | 0.0094 | 0.0047 [0, 0.0138]            | 3.6                    | 6.9   | 3.3 [$-$0.4, 11.6]   |
|            | 15  | 0.0054 | 0.0065 | 0.0011 [$-$0.0043, 0.0076]    | 4.3                    | 5.4   | 1.1 [$-$3.6, 7.2]    |
| Policy     | 6   | 0.18   | 0.17   | $-$0.0086 [$-$0.0603, 0.0453] | 12/12                  |       |                      |
|            | 15  | 0.19   | 0.17   | $-$0.021 [$-$0.073, 0.037]    | 8/9                    |       |                      |
| _held-out_ |     |        |        |                               |                        |       |                      |
| TriviaQA   | 6   | 0.0026 | 0.0053 | 0.0028 [0.0013, 0.0045]       | 1.6                    | 3.1   | 1.6 [0.5, 2.8]       |
|            | 15  | 0.0038 | 0.0053 | 0.0015 [0.0001, 0.0030]       | 2.4                    | 3.2   | 0.79 [$-$0.17, 1.84] |
| MMLU-Pro   | 6   | 0.60   | 0.64   | 0.041 [0.019, 0.065]          | 33                     | 37    | 3.6 [$-$2.0, 9.3]    |
|            | 15  | 0.62   | 0.65   | 0.025 [0.004, 0.045]          | 37                     | 39    | 2.2 [$-$3.9, 7.9]    |

## 6 Discussion

The measurements change how a silent flip should be counted (Section 6.1), rated (Section 6.2) and countered (Section 6.3); Section 6.4 states their limits.

### 6.1 Implications for Measurement

The conference version concluded that the damage of a flip accumulates with how long the block stays cached and that prefix blocks warrant integrity protection [43]. Counted as harm, the damage still accumulates, but at rate $h$, and the fraction of changes that is harmful differs strongly by task: 0.023 on MBPP+, 0.060 on MMLU-Pro and 0.59 on held-out TriviaQA at bit 6. Beyond staying coherent [43], harmed responses at bit 6 keep the required format on every task except MMLU-Pro, where 356 of its 659 harmed responses do (Section 5.3). They are thus even harder to catch by monitoring outputs, which strengthens the case for protection (Section 6.3).

Over the $N$ requests that read a corrupted block, a flip harms $h\times N$ responses, but change rates count all $T\times N$ changed ones (Table 4). As a measure of harm, they would also count changes that harm nothing, such as those from a change in batch composition (Section 5.1).

Moreover, nearly every harmful draw lands on a fragile item (Table 5). The harm of a flip in a deployment thus depends on the share of fragile requests in its traffic. This share is not measurable from change rates but measurable by sampling without injection, for requests whose responses can be scored.

### 6.2 Severity Assessment

Under the Common Vulnerability Scoring System (CVSS) [8], we reassess three metrics of our advisory (Section 6.5):

**Attack vector: Physical to Local.**

The co-located tenant induces the flip from its own code (Section 3.1).

**Availability: None to High.**

A flip at a chosen bit can collapse the responses and so deny service to every request that shares the prefix (Sections 3.2, 3.3 and 5.3).

**Integrity: Low, unchanged.**

The attacker controls neither which responses are harmed nor what they say, and a flip harms at most 0.058 of them (Fig. 3).

The vector becomes CVSS:3.1/AV:L/AC:H/PR:L/UI:N/S:U/C:N/I:L/A:H, and the base score rises from 1.8 to 5.3. Flips at the silent bits alone leave availability unaffected and would score 2.5.

### 6.3 Countermeasure

As Section 6.1 shows, harmed responses look like ordinary errors, and they fall on fragile items (Section 5.2). Integrity should therefore be checked at the cached block rather than in the outputs. The countermeasure of the conference version computes a checksum of each prefix block when the block is cached and verifies it before each use; it detected all 120 injected flips without false positives at negligible throughput cost [43]. It limits the requests served from a corrupted block to one batch, except for a flip that lands between a check and the use. The damage of one flip thus falls from $h\times N$ to $h$ times the batch size.

### 6.4 Limitations

##### Internal validity: fragile items.

On MMLU-Pro, fresh requests answer some fragile items incorrectly even without a flip, so these items fall outside $C$. The fresh $h$ and the comparison of request types (Section 5.4) thus cover fewer of the items on which harm concentrates. Moreover, 16 samples miss rare errors and so count some fragile items as non-fragile, which makes the test of H2 conservative; an item answered correctly with probability 0.95, for example, is counted as non-fragile with probability 0.44.

##### Construct validity: scoring.

Two choices of scoring shape $h$. First, alias matching counts misspelled or reworded answers, such as “Tamar River” for “Tamar”, as wrong, which overstates the reported $h/T$ of held-out TriviaQA at bit 6: 0.59 (Table 4) instead of 0.47 by our reading. Second, on MMLU-Pro, $h$ includes responses without the closing tag, which a format check would flag (Section 5.3); the harm that evades such a check is about half of $h$.

##### External validity: setting.

Our measurements cover one model, one prefix, single flips in the value cache at two bit positions, and BF16. The conference version found change rates on DeepSeek-R1-Distill-Llama-8B close to those on Qwen3-8B at bits 6 and 15 [43], but did not measure harm. The 100 policy requests were written for this study, and all policy harm falls on two of them.

##### External validity: residency.

The damage $h\times N$ grows with how long a corrupted block stays cached. The conference version saw no eviction over 100 requests [43]. In one large provider’s API traces, 99% of cached blocks were last reused within 97 seconds, but blocks of system prompts, which the attack targets, were reused for up to 1,200 minutes, so $N$ can be large [37].

##### External validity: physical attacks.

Ideal bit targeting (Section 3.3) relaxes the physical constraints of Rowhammer, such as row adjacency, fixed flip direction and undocumented address mappings [16, 21]. A physical attack needs three steps:

- •

_Detecting that the target prefix is cached_, shown with side channels [33, 40, 29].

- •

_Flipping the chosen bit_, shown at bits 6 and 14 of 16-bit values but not at bit 15 [21].

- •

_Placing the flip in a long-lived prefix block_, not shown: CacheTrap reached only the short-lived cache of a single request [1].

The attack also needs the conditions of Section 3.1. With ECC enabled, as NVIDIA recommends [25], most flips become detectable errors: 94 against one silent corruption on an A6000 [20, 26]. No Rowhammer flips have been shown on GPUs with HBM [22] or on the GDDR6 data-center A10 and L4 [20].

### 6.5 Ethics and Disclosure

All experiments injected flips in software into a locally hosted model, without production systems, user traffic or hardware attacks. We reported the vulnerability, with a proposed patch, to the vLLM maintainers through a GitHub Security Advisory on 8 April 2026, before the conference version was published [43]. The maintainers declined it, considering the threat implausible in current deployments.

The harness with its prompts and scoring rules, the item lists, the run outputs and the hypothesis files will be released upon publication.

## 7 Related Work

Prior fault studies of LLMs measure impact as an aggregate error rate or as a change rate. None asks what fraction of the changes is harmful or which items the harm falls on; this paper answers both, with $h/T$ and with predictors that need no injection.

Table 7: What representative fault studies of LLMs measure. SDC: silent data corruption, a correct output turned incorrect; DUE: detected unrecoverable error.

| Work                    | Fault target                    | Outcome measured             |
| ----------------------- | ------------------------------- | ---------------------------- |
| Chen et al. [4]         | weights, activations, gradients | accuracy, perplexity         |
| Chai et al. [3]         | registers of GPU instructions   | SDC and DUE rates            |
| Huang et al. [13]       | activations, weights, KV cache  | benchmark accuracy           |
| AttentionBreaker [6]    | weights                         | accuracy destroyed           |
| SBFA [10]               | weights                         | accuracy destroyed           |
| PrisonBreak [5]         | weights                         | jailbreak success            |
| Conference version [43] | shared prefix block             | output change                |
| This paper              | shared prefix block             | $h$, $h/T$; where harm falls |

### 7.1 Bit-Flip Attacks on Neural Networks

Model weights are the best-studied target of bit-flip attacks. Software studies under ideal bit targeting, starting with BFA [31], search for the few weight bits whose flips destroy a model’s accuracy, and later work extended this search to LLMs [6, 10]. Rowhammer has realized such flips physically: to degrade DNNs in CPU DRAM [44], to implant a backdoor with a single flip [18], and to jailbreak aligned LLMs in GPU memory [5]. Unlike a weight, which every inference reads, a shared prefix block reaches only the requests that share its prefix.

### 7.2 KV-Cache Security and Resilience

The KV cache has been attacked mainly through side channels. Prefix sharing lets a co-located tenant infer, from timing, whether a prompt is cached [33] and reconstruct other tenants’ prompts [40]. PrefixWall defends against the timing channel [29], and the cache salt narrows who shares a block (Section 3.2). Cache-key collisions can make a request read another prompt’s blocks [41], a software route to an integrity violation that needs no fault.

Few studies alter the cached tensors. CacheTrap implants a trojan by flipping a single value-side bit in the short-lived KV cache of one request and validates the attack chain with a physical flip on an A6000 [1]. History swapping assumes read and write access to the cache and replaces contiguous spans of it with precomputed ones [9], a stronger capability than one hardware fault. Huang et al. inject memory faults directly into the KV cache during inference and find modest drops in benchmark accuracy, but do not consider a block that many requests share [13]. Kelle studies non-adversarial retention errors in an eDRAM KV cache for edge devices [42]. The conference version of this paper introduced the shared prefix block as a fault target and characterized how most of its flips change outputs without collapsing them, reach only the requests that share it, and persist [43].

### 7.3 Measuring the Impact of Faults

Table 7 lists what representative studies measure. The rate of silent data corruption (SDC) comes closest to $h$: Chai et al. count, on tasks scored by accuracy, among inferences that are correct without faults, those whose output becomes incorrect [3]. None of these measures conditions on change or shows which items the harm falls on.

## 8 Conclusion

A bit-6 or bit-15 flip in a shared prefix block changes many responses, but the fraction of the changes that is harmful depends strongly on the task: 0.023 on MBPP+, 0.060 on MMLU-Pro and 0.59 on held-out TriviaQA at bit 6. The damage that the conference version found to accumulate with block residency [43] remains; what accumulates is harm, at rate $h$ rather than $T$. The harm falls on fragile requests, whose sampled answers are sometimes wrong and which sampling without injection can find.

Fault studies of LLM serving should therefore report harm by task, conditioned on change. In a deployment, the harm of a flip depends on the share of fragile requests in its traffic, which can be measured for requests whose responses can be scored. Because harmed responses mostly keep the required format and are hard to tell from ordinary errors, the case for the integrity protection that the conference version called for grows stronger: a flip should be detected by checking cached blocks rather than by monitoring outputs.

Two questions remain open (Sections 6.1 and 6.4): how long a popular prefix block stays cached under production traffic, which sets $N$, and how large the share of fragile requests is in real workloads.

#### Acknowledgements

This work was supported in part by Palo Alto Networks, which had no role in the design, conduct, analysis or reporting of this study.

#### Disclosure of AI Use.

The experiment code and the manuscript were written with the assistance of artificial intelligence (AI) using Claude developed by Anthropic (Claude Opus 5.5, November 2026). The generated content was carefully reviewed, verified, and endorsed by the authors to ensure the accuracy and integrity of the final manuscript.

#### Disclosure of Interests.

The authors have no competing interests to declare that are relevant to the content of this article.

## References

[1] Al Nahian, M., Almalky, A.M.A., Aragonda, G., Zhou, R., Ahmed, S., Ponomarev, D., Yang, L., Angizi, S., Rakin, A.S.: CacheTrap: Unveiling a stealthier gray-box trojan against LLMs. arXiv:2511.22681 (2026), to appear in Proceedings of the IEEE/ACM International Conference on Computer-Aided Design (ICCAD)
[2] Austin, J., Odena, A., Nye, M., Bosma, M., Michalewski, H., Dohan, D., Jiang, E., Cai, C., Terry, M., Le, Q., Sutton, C.: Program synthesis with large language models. arXiv:2108.07732 (2021)
[3] Chai, D., Liu, Z., Wang, S., Pei, S., Liu, C., Li, H., Wang, S.: Analysis of LLM vulnerability to GPU soft errors: An instruction-level fault injection study. arXiv:2601.19912 (2025)
[4] Chen, Y., Tan, Z., Jaiswal, A., Qu, H., Zhao, X., Lin, Q., Cheng, Y., Kwong, A., Cao, Z., Chen, T.: Bit-flip error resilience in LLMs: A comprehensive analysis and defense framework. In: Proceedings of the Conference on Empirical Methods in Natural Language Processing (EMNLP). pp. 10414–10424 (2025). https://doi.org/10.18653/v1/2025.emnlp-main.528
[5] Coalson, Z., Woo, J., Lin, C.S., Qu, J., Sun, Y., Chen, S., Yang, L., Saileshwar, G., Nair, P.J., Fang, B., Hong, S.: PrisonBreak: Jailbreaking large language models with at most twenty-five targeted bit-flips. arXiv:2412.07192 (2025)
[6] Das, S., Bhattacharya, S., Kundu, S., Kundu, S., Raha, A., Menon, A., Basu, K.: AttentionBreaker: Adaptive evolutionary optimization for unmasking vulnerabilities in LLMs through bit-flip attacks. Transactions on Machine Learning Research (TMLR) (2025), https://openreview.net/forum?id=2ekgTdBOZo
[7] Farquhar, S., Kossen, J., Kuhn, L., Gal, Y.: Detecting hallucinations in large language models using semantic entropy. Nature **630**(8017), 625–630 (2024). https://doi.org/10.1038/s41586-024-07421-0
[8] FIRST: Common vulnerability scoring system v3.1: Specification document (2019), https://www.first.org/cvss/v3.1/specification-document, last accessed 2026/10/20
[9] Ganesh, M., Iyer, K., Ananthan, A.B.S.: Whose narrative is it anyway? A KV cache manipulation attack. arXiv:2511.12752 (2025)
[10] Guo, J., Chakrabarti, C., Fan, D.: SBFA: Single sneaky bit flip attack to break large language models. arXiv:2509.21843 (2025)
[11] He, H.: Defeating nondeterminism in LLM inference. Thinking Machines Lab: Connectionism (2025). https://doi.org/10.64434/tml.20250910, https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/, last accessed 2026/10/20
[12] Hu, Y., Brown, N., Chen, Y., Bakita, J., Chen, T., Genkin, D., Kwong, A.: GDDRHammer: Greatly disturbing DRAM rows — cross-component Rowhammer attacks from modern GPUs. In: Proceedings of the IEEE Symposium on Security and Privacy (S&P). pp. 546–564 (2026). https://doi.org/10.1109/SP63933.2026.00228
[13] Huang, Y., Di, S., Li, G.: Not all errors are equal: A systematic study of error propagation in large language model inference. In: Proceedings of the ACM International Conference on Supercomputing (ICS). pp. 972–985 (2026). https://doi.org/10.1145/3797905.3800513
[14] Joshi, M., Choi, E., Weld, D., Zettlemoyer, L.: TriviaQA: A large scale distantly supervised challenge dataset for reading comprehension. In: Proceedings of the Annual Meeting of the Association for Computational Linguistics (ACL). pp. 1601–1611 (2017). https://doi.org/10.18653/v1/P17-1147
[15] Kalamkar, D., Mudigere, D., Mellempudi, N., Das, D., Banerjee, K., Avancha, S., Vooturi, D.T., Jammalamadaka, N., Huang, J., Yuen, H., Yang, J., Park, J., Heinecke, A., Georganas, E., Srinivasan, S., Kundu, A., Smelyanskiy, M., Kaul, B., Dubey, P.: A study of BFLOAT16 for deep learning training. arXiv:1905.12322 (2019)
[16] Kim, Y., Daly, R., Kim, J., Fallin, C., Lee, J.H., Lee, D., Wilkerson, C., Lai, K., Mutlu, O.: Flipping bits in memory without accessing them: An experimental study of DRAM disturbance errors. In: Proceedings of the International Symposium on Computer Architecture (ISCA). pp. 361–372 (2014). https://doi.org/10.1109/ISCA.2014.6853210
[17] Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C.H., Gonzalez, J.E., Zhang, H., Stoica, I.: Efficient memory management for large language model serving with PagedAttention. In: Proceedings of the ACM Symposium on Operating Systems Principles (SOSP). pp. 611–626 (2023). https://doi.org/10.1145/3600006.3613165
[18] Li, X., Meng, Y., Chen, J., Luo, L., Zeng, Q.: Rowhammer-based trojan injection: One bit flip is sufficient for backdooring DNNs. In: Proceedings of the USENIX Security Symposium. pp. 6319–6337 (2025), https://www.usenix.org/conference/usenixsecurity25/presentation/li-xiang
[19] Lin, C.Y.: ROUGE: A package for automatic evaluation of summaries. In: Proceedings of the ACL Workshop on Text Summarization Branches Out. pp. 74–81 (2004), https://aclanthology.org/W04-1013/
[20] Lin, C.S., Qu, J., Rajeev, A., Saileshwar, G.: GPUThor: Amplifying Rowhammer attacks via non-uniform patterns to exploit ECC-protected GPUs. In: Proceedings of the ACM SIGSAC Conference on Computer and Communications Security (CCS) (2026), to appear; arXiv:2609.16546
[21] Lin, C.S., Qu, J., Saileshwar, G.: GPUHammer: Rowhammer attacks on GPU memories are practical. In: Proceedings of the USENIX Security Symposium. pp. 5719–5738 (2025), https://www.usenix.org/conference/usenixsecurity25/presentation/lin-shaopeng
[22] Lin, C.S., Yan, Y., Ding, G., Qu, J., Zhu, J., Lie, D., Saileshwar, G.: GPUBreach: Privilege escalation attacks on GPUs using Rowhammer. In: Proceedings of the IEEE Symposium on Security and Privacy (S&P). pp. 526–545 (2026). https://doi.org/10.1109/SP63933.2026.00177
[23] Liu, J., Xia, C.S., Wang, Y., Zhang, L.: Is your code generated by ChatGPT really correct? Rigorous evaluation of large language models for code generation. In: Advances in Neural Information Processing Systems (NeurIPS). vol. 36, pp. 21558–21572 (2023). https://doi.org/10.52202/075280-0943
[24] Manakul, P., Liusie, A., Gales, M.: SelfCheckGPT: Zero-resource black-box hallucination detection for generative large language models. In: Proceedings of the Conference on Empirical Methods in Natural Language Processing (EMNLP). pp. 9004–9017 (2023). https://doi.org/10.18653/v1/2023.emnlp-main.557
[25] NVIDIA: Security notice: Rowhammer – July 2025. NVIDIA Product Security (2025), https://nvidia.custhelp.com/app/answers/detail/a_id/5671, last accessed 2026/10/21
[26] NVIDIA: Security notice: NVIDIA Rowhammer – August 2026. NVIDIA Product Security (2026), https://nvidia.custhelp.com/app/answers/detail/a_id/5873, last accessed 2026/10/21
[27] NVIDIA: Supported GPUs. NVIDIA Multi-Instance GPU User Guide (2026), https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-gpus.html, last accessed 2026/10/21
[28] Owen, A.B.: The pigeonhole bootstrap. The Annals of Applied Statistics **1**(2), 386–411 (2007). https://doi.org/10.1214/07-AOAS122
[29] Pennas, P.G., Papaioannou, K., Guarnieri, M., Doudali, T.D.: PrefixWall: Mitigating prefix caching side channels in shared LLM systems. arXiv:2603.10726 (2026)
[30] Qwen Team: Qwen3 technical report. arXiv:2505.09388 (2025)
[31] Rakin, A.S., He, Z., Fan, D.: Bit-flip attack: Crushing neural network with progressive bit search. In: Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). pp. 1211–1220 (2019). https://doi.org/10.1109/ICCV.2019.00130
[32] Seaborn, M., Dullien, T.: Exploiting the DRAM Rowhammer bug to gain kernel privileges. Black Hat USA (2015), https://blackhat.com/docs/us-15/materials/us-15-Seaborn-Exploiting-The-DRAM-Rowhammer-Bug-To-Gain-Kernel-Privileges.pdf, last accessed 2026/10/20
[33] Song, L., Pang, Z., Wang, W., Wang, Z., Wang, X., Chen, H., Song, W., Jin, Y., Meng, D., Hou, R.: The early bird catches the leak: Unveiling timing side channels in LLM serving systems. IEEE Transactions on Information Forensics and Security **20**, 11431–11446 (2025). https://doi.org/10.1109/TIFS.2025.3622954
[34] vLLM Team: Prevent side-channel attacks via cache salting. vLLM pull request #17045 (2025), https://github.com/vllm-project/vllm/pull/17045, last accessed 2026/10/20
[35] vLLM Team: Automatic prefix caching. vLLM design documentation (2026), https://docs.vllm.ai/en/latest/design/prefix_caching.html, last accessed 2026/10/20
[36] vLLM Team: `vllm/v1/core/kv_cache_manager.py`, v0.29.0. vLLM source code (2026), https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/v1/core/kv_cache_manager.py, last accessed 2026/10/21
[37] Wang, J., Han, J., Wei, X., Shen, S., Zhang, D., Fang, C., Chen, R., Yu, W., Chen, H.: KVCache cache in the wild: Characterizing and optimizing KVCache cache at a large cloud provider. In: Proceedings of the USENIX Annual Technical Conference (ATC). pp. 465–482 (2025), https://www.usenix.org/conference/atc25/presentation/wang-jiahao
[38] Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., Zhou, D.: Self-consistency improves chain of thought reasoning in language models. In: Proceedings of the International Conference on Learning Representations (ICLR) (2023), https://iclr.cc/virtual/2023/poster/11718
[39] Wang, Y., Ma, X., Zhang, G., Ni, Y., Chandra, A., Guo, S., Ren, W., Arulraj, A., He, X., Jiang, Z., Li, T., Ku, M., Wang, K., Zhuang, A., Fan, R., Yue, X., Chen, W.: MMLU-Pro: A more robust and challenging multi-task language understanding benchmark. In: Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track. vol. 37, pp. 95266–95290 (2024). https://doi.org/10.52202/079017-3018
[40] Wu, G., Zhang, Z., Zhang, Y., Wang, W., Niu, J., Wu, Y., Zhang, Y.: I know what you asked: Prompt leakage via KV-cache sharing in multi-tenant LLM serving. In: Proceedings of the Network and Distributed System Security Symposium (NDSS) (2025). https://doi.org/10.14722/ndss.2025.241772
[41] Wu, X., Ying, L., Chen, G., Gu, Y., Qu, H.: Cache me, catch you: Cache related security threats in LLM serving frameworks. In: Proceedings of the Network and Distributed System Security Symposium (NDSS) (2026). https://doi.org/10.14722/ndss.2026.242812
[42] Xia, T., Zhang, S.Q.: Kelle: Co-design KV caching and eDRAM for efficient LLM serving in edge computing. In: Proceedings of the IEEE/ACM International Symposium on Microarchitecture (MICRO). pp. 18–33 (2025). https://doi.org/10.1145/3725843.3756071
[43] Yamamoto, Y., Matsuura, S.: Bit-flip vulnerability of shared KV-cache blocks in LLM serving systems. In: Proceedings of the International Conference on Security and Cryptography (SECRYPT). vol. 1, pp. 736–747. SCITEPRESS (2026). https://doi.org/10.5220/0015138800004103
[44] Yao, F., Rakin, A.S., Fan, D.: DeepHammer: Depleting the intelligence of deep neural networks through targeted chain of bit flips. In: Proceedings of the USENIX Security Symposium. pp. 1463–1480 (2020), https://www.usenix.org/conference/usenixsecurity20/presentation/yao
[45] Yuan, J., Li, H., Ding, X., Xie, W., Li, Y.J., Zhao, W., Wan, K., Shi, J., Hu, X., Liu, Z.: Understanding and mitigating numerical sources of nondeterminism in LLM inference. In: Advances in Neural Information Processing Systems (NeurIPS). vol. 38, pp. 188045–188077 (2025). https://doi.org/10.52202/085713-5653
