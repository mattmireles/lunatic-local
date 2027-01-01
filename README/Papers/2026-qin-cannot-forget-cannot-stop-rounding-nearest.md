# Cannot Forget, Cannot Stop: Rounding to Nearest Stalls the Recurrent State of Hybrid Reasoning Models

> **Paper metadata**
>
> - **Authors:** Yingzhe Qin, Ming Shao
> - **Published:** 2026-12-17
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.29580v1`
> - **Source URL:** https://arxiv.org/abs/2612.29580v1
> - **Edition:** arxiv:2612.29580v1
> - **Ingest source:** `README/Papers/pdfs/2026-qin-cannot-forget-cannot-stop-rounding-nearest.pdf`
> - **PDF SHA-256:** `bd27d7a0ca399b99ac3a5449c76fcda2bfd48088cd46754598564884f4c17a2a`
> - **HTML SHA-256:** `7368179cf1e179f9f609577f23cfc39097c7872069f2f072dc74c78830ba0d51`
> - **Evidence Digest:** `68766097da95a991d690cb77e5ddcd62333a61956b78a20389571564cbfe1b77`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [ReplaySSM: Cache SSM Inputs, Not State](./replayssm-cache-ssm-inputs-not-state.md) — cited in references (arXiv:2610.13778)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Serving engines such as vLLM often store the recurrent state of hybrid language models in bf16 to save memory. On problems from recent math competitions, all ten reasoning models we test hit the token limit more often with bf16 than with fp32. At budgets up to 32K tokens, accuracy drops by up to 9.2 points where vLLM defaults to bf16 and 20 points when bf16 is chosen manually or via deployment recipes. The cause is rounding to nearest, which stalls updates smaller than half a unit in the last place (0.5 ULP). The Gated DeltaNet models we study lose state decay in their slowest heads, while Nemotron’s Mamba-2 models lose small writes. We reproduce the failure in fp32 by skipping only the stalled updates and reverse it in bf16 by rounding only those updates stochastically. In our main experiments, bf16 with stochastic rounding matches fp32, as does our deterministic fp32-scale format on Gated DeltaNet. In practice, heavy load can mask the failure because vLLM rebuilds the state from tokens after preemption.

###### Keywords:

hybrid language models, recurrent state, floating point, rounding

## 1 Introduction

Hybrid language models replace most attention layers with recurrent layers whose state size remains constant regardless of context length (Lieber et al., 2024; NVIDIA, 2025). This design suits reasoning models, which often generate tens of thousands of thinking tokens before answering. Because every decode step reads and writes this state, engines typically store it in 16 bits, and vLLM defaults to bf16 for several models (Kwon et al., 2023).

Figure 1: Reasoning length and accuracy of Qwen3.5 9B under four recurrent state stores without preemption. Rounding to nearest stalls a bf16 state’s decay in the slowest heads, pushing generation into the token budget. An unrounded fp32 state that skips only the updates bf16 would leave unchanged reproduces this failure. Stochastic rounding eliminates it. The strips sketch what a slow head still holds of each past token, and the percentages on the right are measured.

State precision can determine whether a model stops reasoning in time to answer (Figure 1). On competition math problems, switching from fp32 to bf16 raises the _budget-hit rate_ (the share of responses that exhaust the token budget) on all ten models we test. Nine of them lose accuracy, by up to 20 points, and the degradation worsens with reasoning length. Among the four models for which vLLM defaults to bf16, three lose 2.0 to 9.2 points and the fourth shows no significant change (Figure 2). For the other six, including the Qwen models with the largest losses, vLLM and SGLang default to fp32, whereas bf16 is enabled via deployment recipes (SGLang Team, 2026; AMD, 2026). The failure is easy to overlook because affected responses rarely fall into repetition. Instead, they continue reasoning fluently, sometimes long after reaching the correct answer (Table 9). Heavy load can also hide the effect. When vLLM resumes a preempted request, it rebuilds the state from tokens, erasing most accumulated rounding error.

A slow head forgets a little at each step by multiplying its state by a factor just below one. Rounding to nearest can erase this decay when the change falls below half a unit in the last place (0.5 ULP), affecting bf16 heads that remember more than roughly $2^{9}$ tokens. Incoming writes nudge entries across rounding boundaries and carry part of the decay through, so the loss concentrates in entries a head no longer rewrites. We isolate these lost updates by skipping them in fp32 and restoring them in bf16 (Section 4.3).

Prior work by NVIDIA observed longer outputs under fp16 states in Mamba-2 hybrids, attributed the increase to round-to-nearest bias, and adopted stochastic rounding in serving (NVIDIA, 2026a; NVIDIA, 2026b). Concurrent studies likewise measure the cost of bf16 and integer states in hybrid models and mitigate it by rounding less frequently or without bias (Pan et al., 2026; Weng et al., 2026; Nazari et al., 2026).

**Contributions.** **(1)** We trace the failure to updates stalled by rounding to nearest, namely slow-head decay on Gated DeltaNet and small writes on Nemotron Mamba-2. Skipping only these updates in fp32 reproduces the loss on four models, and stochastically rounding just those updates repairs bf16 on one model from each family. **(2)** We measure this degradation across ten models from five developers and isolate the effect of state rebuilds at fixed load. **(3)** We show that bf16 stochastic rounding matches fp32 on all seven models we test in the main setting. Our deterministic fp32-scale format suffices on Gated DeltaNet, whereas both Nemotron models still need stochastic writes.

## 2 Background

Recurrent layers in current hybrid models come mainly from two families: Gated DeltaNet (Yang et al., 2025) and Mamba-2 (Dao & Gu, 2024). Gated DeltaNet updates each head’s state using a scalar gate $\alpha_{t}$ and the delta rule, whereas Mamba-2 decays its state by $\exp(\Delta_{t}A)$ with one negative scalar $A$ per head:

$$
S_{t} =\alpha_{t}S_{t-1}\bigl(I-\beta_{t}k_{t}k_{t}^{\top}\bigr)+\beta_{t}v_{t}k_{t}^{\top},
$$

$$
S_{t} =\exp(\Delta_{t}A)\,S_{t-1}+\Delta_{t}x_{t}B_{t}^{\top},
$$

where $k_{t}$, $v_{t}$, and $\beta_{t}$ denote the token’s key, value, and write strength, and $x_{t}$, $B_{t}$, and $\Delta_{t}$ denote its input, input projection, and step size. Both updates share the form

$$
S_{t}=a_{t}S_{t-1}+W_{t},\qquad 0<a_{t}<1, \tag{1}
$$

with one scalar decay per head and step: $a_{t}=\alpha_{t}$ for Gated DeltaNet and $a_{t}=\exp(\Delta_{t}A)$ for Mamba-2. The write term is $W_{t}=\beta_{t}(v_{t}-\alpha_{t}S_{t-1}k_{t})k_{t}^{\top}$ in Gated DeltaNet and $W_{t}=\Delta_{t}x_{t}B_{t}^{\top}$ in Mamba-2. Jamba builds on the earlier Mamba architecture (Gu & Dao, 2023), where decay varies across channels within a head.

Between decode steps, serving engines hold each request’s state in a cache, computing every update in fp32 and rounding the result back to the cache format (Kwon et al., 2023). We refer to this format together with its rounding rule as the _store_ of the state. A binary floating-point format pairs an exponent with a $p$-bit significand, where $p=24$ in fp32, $11$ in fp16, and $8$ in bf16 (Kalamkar et al., 2019). While bf16 preserves the exponent range of fp32, fp16 trades range for precision and represents values up to 65,504.

Rounding to nearest, the default in hardware and serving engines, maps a value $x$ to its closest representable neighbor. Stochastic rounding instead picks either adjacent neighbor with probability proportional to the other neighbor’s distance from $x$, giving $\mathbb{E}[\mathrm{SR}(x)]=x$ (Gupta et al., 2015; Croci et al., 2022).

## 3 Rounding to Nearest Stalls Slow Decay

We trace the decay $a_{t}$ through the engine’s store, from a single rounded step to a head’s effective memory, and examine two bf16-sized stores that preserve it.

### 3.1 Rounding to nearest discards slow decay

A single decay step shifts a stored value $x$ by $(1-a)x$, which is small in a slow-forgetting head. Rounding to nearest preserves this shift only if it reaches 0.5 ULP of $x$, a relative threshold fixed by $p$.

###### Proposition 3.1 .

_Let $x$ be a normal number in a binary floating-point format with $p$ significand bits, and let $0<a<1$ with $ax$ in the normal range. Rounding $ax$ to nearest returns $x$ whenever $1-a<2^{-(p+1)}$, and returns a distinct value whenever $1-a\geq 2^{-p}$._

The two bounds differ because the representable spacing below $x$ halves when $x$ is a power of two (proved in Appendix D). Between them, the outcome depends on the significand $m$ of $x$. For $m>1$, rounding returns $x$ whenever $(1-a)m<2^{-p}$, so decay steps in this band survive only partially.

These bounds are most intuitive in units of memory. Because a decay $a$ weights a token $k$ steps back by $a^{k}$, its contribution falls to $1/e$ after roughly $1/(1-a)$ steps. We define a head’s memory in bits over $T$ decode steps as

$$
L=\frac{1}{T}\sum_{t=1}^{T}-\log_{2}(1-a_{t}). \tag{2}
$$

A head with constant decay remembers roughly $2^{L}$ tokens, whereas one with varying decay remembers fewer. When each decay step is measured as $-\log_{2}(1-a_{t})$ bits, Proposition 3.1 implies that rounding to nearest retains every step up to $p$ bits and discards every step exceeding $p+1$ bits. Consequently, bf16 discards decay beyond 8–9 bits (heads remembering more than $\approx 2^{9}$ tokens). Switching to fp16 shifts this band only to 11–12 bits, whereas fp32 preserves decay up to 24 bits ($\approx 2^{24}$ tokens). Rounding once every $W$ steps accumulates a change roughly $W$ times larger between roundings, shifting the stall band up by $\log_{2}W$ bits.

### 3.2 Writes let part of the decay through

Serving engines round the decay and write of each step jointly, storing the value nearest to $ax+w$. The decay alters the stored value only when it pushes $x+w$ across a midpoint between two adjacent representable values, shifting the entry by 1 ULP. When the write and decay are both well below 0.5 ULP, the update stalls, as in Proposition 3.1. If $x+w$ is uniform modulo 1 ULP, decay crosses a midpoint with probability proportional to its size and is realized in full on average. Writes near 0.5 ULP place $x+w$ so close to a midpoint that even a small decay can cross it, shifting the stored value by more than the true decay. Writes thus dither the rounding of decay, as in dithered quantization (Schuchman, 1964; Gray & Stockham, 1993), and round-to-nearest decay loss concentrates in entries that writes rarely reach—those holding content a head no longer rewrites.

A head that loses a fraction $l$ of its decay steps decays by roughly $a^{(1-l)n}$ over $n$ steps rather than $a^{n}$, effectively scaling its log decay by $1-l$. Because $1-a^{1-l}\approx(1-l)(1-a)$ for $a$ near 1, its effective memory expands to roughly $L-\log_{2}(1-l)$ bits. We approximate $l$ for each head as the fraction of updates left unchanged by bf16. Because heads beyond the stall band are the slowest ones, with memory spanning thousands of tokens, bf16 degradation should intensify with reasoning length and originate primarily from a few heads.

### 3.3 Two stores keep the decay

We test two ways to preserve slow decay at the size of a bf16 state. Under stochastic rounding, decay steps below 0.5 ULP survive with probability proportional to their size, matching exact decay in expectation. This removes round-to-nearest bias at either 16-bit width at the cost of zero-mean noise below 1 ULP per step.

**Algorithm 1** One decode step of a head with decay stored in an fp32 scale, our deterministic store.

0:  scale $c\in[\tfrac{1}{2},1)$ in fp32, remainder $U$ in fp16, decay $a$, write $W$

1: $S\leftarrow c\,U$ load in fp32

2: $S^{\prime}\leftarrow a\,S+W$ the engine’s fp32 update

3: $c^{\prime}\leftarrow c\,a\,2^{k}$ with $k$ such that $c^{\prime}\in[\tfrac{1}{2},1)$ in fp32

4: $U^{\prime}\leftarrow\mathrm{RN}_{\mathrm{fp16}}(S^{\prime}/c^{\prime})$ only the write is rounded

5:  store $c^{\prime}$ and $U^{\prime}$

Our deterministic store avoids rounding decay altogether by factorizing each head’s state as $S=cU$, pairing an fp32 scale $c\in[\frac{1}{2},1)$ with an fp16 remainder $U$ (Algorithm 1). Each step absorbs the decay into $c$ and renormalizes $c$ by a power of two, an exact operation whenever the rescaled $U$ is representable in fp16. Rounding therefore affects only writes, on an fp16 grid eight times finer than bf16, while the scale tracks every decay step in fp32. Storing one fp32 scalar per head adds negligible memory over bf16. Using a bf16 remainder keeps decay exact while rounding writes on bf16’s grid, separating decay and write errors. This factorization thereby tests whether a model’s failure depends on decay or on writes.

## 4 Experiments

Figure 2: Budget-hit rate and accuracy of a bf16 state relative to the mean of two fp32 runs on 153 competition problems in the main setting and, for seven models, in preemption-free reruns. Bars break down bf16’s excess budget hits by fp32 response length, and hollow bars mark bins with fewer than ten problems. The final column gives bf16’s mean length relative to fp32, and tags mark the models that vLLM serves in bf16 by default.

### 4.1 Experimental setup

All runs use vLLM (Kwon et al., 2023) with fixed weights, prompts, and seeds, varying only the recurrent state store. Appendix A gives the full setup and model checkpoints, and Appendices B–G report the numerical tables behind all main-text figures.

##### Models and tasks.

We evaluate ten hybrid reasoning models from five developers, grouped by recurrent family in Figure 2. Five Qwen models ranging from 4B to 80B parameters serve as our core models for main comparisons. Our primary benchmark comprises 153 problems from four 2025 competitions on MathArena (Balunović et al., 2025), held out from study design. Each model generates eight responses per problem with thinking enabled and up to 32K new tokens. We extend our evaluation with two additional benchmarks: LiveCodeBench (Jain et al., 2025) to test generalization to code, and MATH-500 (Hendrycks et al., 2021; Lightman et al., 2024), where toggling thinking mode directly controls reasoning length.

##### Stores.

The engine computes every state update in fp32, so stores differ only in how they round the result upon write-back. We compare fp32 against our store and against bf16 and fp16 under both rounding to nearest and stochastic rounding.

##### Measures and statistics.

We evaluate each store on three metrics: budget-hit rate (the share of responses reaching the token limit while still generating), final-answer accuracy under symbolic verification, and mean response length relative to fp32. For each comparison, we average responses per problem, pair problems across stores, and report differences from the mean of two fp32 runs with 95% bootstrap intervals over problems. We use two fp32 runs as the reference because batching introduces up to 2.2 points of accuracy variation between identical runs. We say a store _matches fp32_ when the 90% intervals for budget-hit rate and accuracy exclude degradations larger than 3 points, a margin covering the inter-run fp32 gap observed on a development task.

### 4.2 A bf16 state keeps reasoning from ending

We first compare a bf16 state against the fp32 reference on the competition problems (Figure 2). Every model exhibits a higher budget-hit rate under bf16, and nine of the ten lose accuracy. Where accuracy drops most, the loss nearly equals the rise in budget-hit rate.

Figure 3: Head memory, realized decay under bf16, and accumulated rounding error. Panel a gives the memory of every head in bits on seven models, and shaded bands mark where bf16 and fp16 discard decay steps. Panel b plots realized decay as a fraction of exact decay against write size for the slowest 10% of heads under joint bf16 rounding. Background bars show Qwen3.5 9B’s slow-head decay share in each bin, and top sketches mark in red where decay pushes $x+w$ across a midpoint. Panel c gives the per-position KL divergence from fp32 over 16 teacher-forced responses of Qwen3.5 9B.

The additional responses that hit the budget continue reasoning until cutoff rather than falling into repetition. On models with explicit end-of-thinking markers, the fraction reaching that marker drops alongside the rise in budget-hit rate. Appendix C compares one such response with its same-seed fp32 counterpart. Only Jamba Reasoning 3B, the smallest model, departs from this pattern, producing responses more than twice as long that occasionally loop.

Degradation scales directly with reasoning length. Splitting excess budget hits by fp32 response length (Figure 2, bars) shows that the longest problems account for most of the increase. On MATH-500, where toggling thinking directly controls length, bf16 raises the budget-hit rate of both core models tested when thinking is on but leaves it unchanged when thinking is off. Beyond math, bf16 lowers LiveCodeBench pass rates on four of five core models and cuts Nemotron 3.5 Lightning’s pass rate by 12.6 points (Appendix H).

Figure 4: Generation survival and budget-accuracy curves for Qwen3.5 9B without preemption. Panel a plots the share of responses still generating at each token count, where the unrounded fp32 state skips only updates left unchanged by bf16. Panel b plots mean accuracy at each token budget with 95% bootstrap bands.

### 4.3 Stalled updates reproduce the damage

##### Decay predicts which heads lose updates.

A head census logs each head’s decay at every decode step under fp32 and computes its memory in bits. Across models, roughly a third of heads exceed bf16’s stall band, and the slowest 10%, whose memory spans thousands of tokens, exceed fp16’s band as well (Figure 3a). Using decay alone, Proposition 3.1 predicts each head’s measured update loss with a rank correlation of at least 0.96 across core models.

##### Writes let most decay through.

A second census rounds each entry jointly with its write, as the serving engine does, and measures realized decay as the net state change minus the write. Its ratio to exact decay tracks write magnitude as predicted (Figure 3b). Pooled across the slowest heads, most decay passes through (more on Mamba-2 than on Gated DeltaNet). Where writes barely perturb an entry, however, only one-fifth to one-half of the decay survives, so those entries retain content two to five times longer than in fp32.

##### Decay accounts for most of the error.

Using teacher forcing, we replay long fp32 responses under each store and measure per-position KL divergence from fp32 (Figure 3c). Under bf16, divergence grows steadily along the response as state error accumulates, whereas it remains flat under both stochastic rounding and our store. Rounding only writes while keeping decay exact yields roughly one-tenth of bf16’s divergence. Conversely, an unrounded state that skips every decay step bf16 would discard in isolation yields 1.4 to 1.5 times bf16’s full divergence, since writes carry part of that decay through (Appendix D).

##### Skipping stalled updates reproduces the damage.

Rounding to nearest has two effects: it discards updates below 0.5 ULP and introduces rounding error into updates that survive. To isolate the first effect, we evaluate an unrounded fp32 state that skips only the updates bf16 would leave unchanged (_stalled updates_). On Qwen3.5 9B, it skips nearly the same entries that stall under native bf16 (Appendix E). Without preemption, this state prolongs reasoning as much as bf16 (Figure 4a). On two models from each family, it raises the budget-hit rate by roughly 2 to 3 percentage points over bf16 while keeping repetition rare (Figure 5, Appendix E). Conversely, on Qwen3.5 9B and Nemotron 3.5 Lightning, stochastically rounding only the stalled updates in bf16 (16% and 28% of entries per step) matches fp32, whereas a control that rounds other entries instead (0.66$\times$ and 0.37$\times$ as many) retains all of bf16’s excess budget hits (Figure 5, Appendix E).

##### On Gated DeltaNet, lost decay drives the damage.

Each stalled update combines a decay and a write, so we next skip each component separately on Qwen3.5 9B (Figure 5, middle rows) and Qwen3.6 35B-A3B (Appendix E). Skipping only decay matches skipping the entire update on both models, whereas skipping only writes leaves Qwen3.5 9B at fp32 performance and accounts for a seventh of the effect on 35B. Rounding writes to bf16 with exact decay likewise adds almost no excess budget hits. The damage also concentrates in entries that writes barely reach. On 9B, skipping stalled updates only where writes fall below 1/8 ULP produces four-fifths of the full skip’s excess budget hits, although these entries hold just 20% of slow-head decay. A coarser rule that skips every decay step bf16 would discard in isolation reproduces the failure on Qwen3.8 27B as well (Appendix E).

Figure 5: Excess budget hits of each intervention as a fraction of bf16’s excess without preemption, shown with 95% intervals. The arrow marks a garbled run beyond the scale, and Appendix E adds a second model of each family.

Table 1: Reduction in bf16 degradation when a subset of Qwen3.5 9B’s heads is kept in fp32 while the rest use bf16. Differences from fp32 are in percentage points. _Removed_ is the percentage of bf16’s excess budget hits that the subset eliminates, shown with a 95% interval. Bold marks the best subset.

| fp32 in        | Heads | Budget hits $\downarrow$ | Accuracy $\uparrow$ | Removed $\uparrow$ |           |
| -------------- | ----- | ------------------------ | ------------------- | ------------------ | --------- |
| No head (bf16) | 0     | +21.4                    | −19.8               | 0                  |           |
| Random 10%     | 77    | +21.7                    | −20.1               | −2                 | [−16, 12] |
| Weng et al.    | 174   | +17.5                    | −15.7               | 18                 | [5, 30]   |
| Slowest 10%    | 77    | **+2.6**                 | **−3.0**            | **88**             | [77, 99]  |

##### The slowest heads account for most of the effect.

Confined to the slowest 10% of heads, the coarser skip rule still produces nearly as many excess budget hits as bf16, compared with under half when applied to the remaining 90% (Figure 5). Directly altering these heads’ memory without rounding shifts termination in the same direction. Stretching their memory to mimic bf16 adds several times more budget hits than stretching a random 10%, whereas shortening it raises accuracy while using fewer tokens (Appendix E). Preserving precision in these heads likewise repairs a bf16 state (Table 1). Keeping the slowest 10% in fp32 removes most of the degradation, whereas keeping a random 10% in fp32 removes none, and protecting the larger weight-selected subset of Weng et al. (2026) removes under a fifth.

##### On Nemotron’s Mamba-2 models, lost writes drive the damage.

Skipping stalled updates also reproduces bf16’s degradation on both Nemotron models, but here lost writes drive the effect (Figure 5, Appendix E). Skipping only the writes of stalled updates accounts for most or all of bf16’s excess budget hits, even exceeding the full skip on Nemotron 3 Nano 30B. Rounding writes to bf16 under exact decay likewise accounts for most of the excess on Nemotron 3.5 Lightning, although it has almost no effect on Gated DeltaNet. Conversely, skipping only decay destabilizes Lightning because writes accumulate without offsetting decay, producing garbled text that bf16 never generates. On these models, degradation thus stems from small writes lost alongside decay, whereas Falcon-H1R 7B, whose slowest heads write less than they decay, does not follow this write-driven split (Appendix E).

##### The effect is a shift in reasoning length.

Under bf16, problems that fp32 answers within 8K tokens see few or no added budget hits (Figure 2), and doubling the budget to 64K without preemption recovers roughly half the accuracy loss on both tested models, though 18.7 points remain on Qwen3.5 9B (Figure 4b, Appendix G). Because fixed-budget accuracy rewards shorter reasoning (shortening the slowest heads’ memory raises Qwen3.5 9B’s accuracy by 7.5 points, Appendix E), we treat budget-hit rate as our primary behavioral measure.

### 4.4 When 16-bit stores match fp32

Figure 6: Accuracy of each store relative to fp32 on the competition problems. Each cell gives a store’s accuracy minus the mean of two fp32 runs with its 95% bootstrap interval. Gray bands mark the 3-point margin, and pink shading marks losses whose interval lies below zero. Dotted cells were not run. Stochastic rounding stays within the margin at both widths, and so does our store on Gated DeltaNet. Rounding to nearest loses accuracy on the models most sensitive to bf16.

To separate rounding bias from bit-width, we evaluate bf16 and fp16 under both rounding to nearest and stochastic rounding (Figure 6, left). Under rounding to nearest, both formats lose accuracy on models sensitive to bf16 because fp16’s finer grid still discards most decay steps in the slowest heads. Under stochastic rounding, both preserve these steps in expectation and match fp32 on every model tested. Degradation therefore arises from round-to-nearest bias, which a wider format only mitigates. Rounding less frequently likewise only reduces the loss, since a bf16 state rounded once every 16 steps loses roughly as much accuracy as fp16 rounded at every step (Appendix E).

To localize rounding bias within the state, we compare three stores that preserve slow-head decay while rounding the rest on different grids (Figure 6, right). A bf16 remainder and selective fp32 (keeping the slowest 10% of heads in fp32) recover most of bf16’s loss but still trail fp32 by several points on the most affected models. With writes on an fp16 grid, our store matches fp32 on every Gated DeltaNet model. On LiveCodeBench, our store and stochastic rounding at both widths meet the margin when pooled over the five Qwen models (Appendix H).

On the two Nemotron Mamba-2 models, our store still trails fp32 by a few points while full-state stochastic rounding matches fp32. There the fp16 remainder still discards most writes in the slowest heads, and rounding those writes stochastically brings both models within the margin. With an fp16 remainder, exact decay thus suffices on Gated DeltaNet and falls short on both Nemotron models, as the split in Section 4.3 predicts. Implementation details also matter for fp16 stochastic rounding: unlike our subnormal-preserving kernel, NVIDIA’s FlashInfer recipe flushes subnormals in the release pinned by vLLM 0.30 and matches fp32 only in release 0.7.4, which keeps them (Appendix I).

Table 2: Decode throughput relative to bf16 across four core models, or two for bf16 SR, and GPU seconds per correct response for Qwen3.6 35B-A3B in the main setting and at 24 sequences with a 64K budget. SR denotes stochastic rounding.

|         | Decode throughput $\uparrow$ |               |               | GPU s per correct $\downarrow$ |               |
| ------- | ---------------------------- | ------------- | ------------- | ------------------------------ | ------------- |
| Store   | 32$\times$2K                 | 128$\times$8K | 512$\times$1K | 512$\times$32K                 | 24$\times$64K |
| bf16    | 1.00                         | 1.00          | 1.00          | 35.2                           | 54.9          |
| fp32    | 0.90–0.94                    | 0.82–0.86     | 0.67–0.78     | 23.2                           | 34.3          |
| bf16 SR | 0.99                         | 0.99–1.00     | –             | 21.1                           | –             |
| fp16 SR | 0.99–1.00                    | 0.99–1.00     | 0.98–1.00     | 21.0                           | 33.6          |
| Ours    | 0.99–1.00                    | 0.99–1.01     | 1.00          | 20.3                           | 34.4          |

Like stochastic rounding, our store matches bf16’s memory footprint and keeps nearly all of its decode throughput (Table 2), whereas fp32 doubles state memory traffic per decode step and falls further behind as batch concurrency increases. In the cache-saturated main setting, our store and stochastic rounding answer 7% to 17% more problems correctly per GPU hour than fp32 on seven of the eight models evaluated with them, whereas at 24 sequences and a 64K budget they cost the same (Appendix J). Despite its low per-token cost, bf16 is the most expensive per correct response because its lengthened outputs terminate less often.

### 4.5 The serving engine hides part of the damage

Table 3: Reduction in bf16 degradation when the state is rebuilt from tokens on one model of each family at a preemption-free load. Each response’s state is rebuilt after the specified token interval. Differences are in points from fp32 without rebuilds, and _Removed_ is defined as in Table 1.

| State                    | Rebuilt every | Budget hits $\downarrow$ | Accuracy $\uparrow$ | Removed $\uparrow$ |           |
| ------------------------ | ------------- | ------------------------ | ------------------- | ------------------ | --------- |
| _Qwen3.5 9B_             |               |                          |                     |                    |           |
| bf16                     | never         | +37.9                    | −36.0               | 0                  |           |
| bf16                     | 16K           | +8.5                     | −7.9                | 78                 | [71, 85]  |
|                          | 4K            | +1.9                     | −1.7                | 95                 | [89, 101] |
| fp32                     | 4K            | +0.7                     | −1.1                | –                  |           |
| _Nemotron 3.5 Lightning_ |               |                          |                     |                    |           |
| bf16                     | never         | +21.1                    | −19.6               | 0                  |           |
| bf16                     | 4K            | +3.9                     | −3.0                | 81                 | [72, 90]  |
| fp32                     | 4K            | −0.3                     | +0.9                | –                  |           |

When cache capacity cannot hold every active request at full length, vLLM preempts selected requests and rebuilds their states from tokens upon resumption. Because prefill rounds the state far less often than autoregressive decoding, each rebuild erases most accumulated rounding error. Forcing periodic rebuilds under a preemption-free load demonstrates this directly (Table 3). Rebuilding every 16K tokens on Qwen3.5 9B eliminates roughly three-quarters of bf16’s excess budget hits, and rebuilding every 4K tokens eliminates nearly all, while fp32 remains unaffected. Rebuilds remove most of the degradation on Mamba-2 as well, so on both families the failure accumulates over thousands of steps.

To test the effect of load, we rerun seven models at low enough concurrency to prevent preemption (Figure 2, “not preempted” columns). Excess budget hits grow by 40% to 80% on the three models whose caches were most oversubscribed in the main setting and by a quarter on Nemotron 3 Nano 30B, while the change on the other three stays within noise. Lightly loaded deployments can therefore lose more to bf16 than cache-saturated evaluations suggest. Without preemption, the remedies of Section 4.4 still meet our 3-point margin with one narrow miss of half an accuracy point (Appendix E). On a newer release (vLLM 0.34.0), the engine still defaults to a bf16 state for Qwen3-Next 80B-A3B, Falcon-H1R 7B, and Jamba Reasoning 3B, and rerunning Jamba and Falcon-H1R confirms that the degradation under default settings persists (Appendix F).

## 5 Related Work

##### Recurrent states in low precision.

Beyond NVIDIA’s stochastic rounding for Mamba-2 states (NVIDIA, 2026a; NVIDIA, 2026b), several recent studies quantify the cost of bf16 and integer states in hybrid models (Zhang et al., 2026; Pan et al., 2026; Yao et al., 2026; Liou et al., 2026). Examining the underlying mechanism on small Mamba models, Khilar (2026) shows that rounding to nearest erases updates below half a quantization step. Proposed remedies fall into three categories: allocating more bits to persistent entries (Zhang et al., 2026; Yao et al., 2026; Haller et al., 2026), rounding less frequently (Pan et al., 2026; NVIDIA, 2026b; Liou et al., 2026), or rounding without bias (Khilar, 2026; Nazari et al., 2026). Concurrently, Weng et al. (2026) show that stochastic rounding in bf16 repairs four of five hybrid models whose reasoning is lengthened by a bf16 state. Closest to our store, Li et al. (2026) accumulate per-head decay in an fp32 scalar between merges of a 4-bit state. Appendix K compares these works with ours across each link of the causal chain.

##### Stagnation and long reasoning.

Losing increments below 0.5 ULP is classic numerical stagnation, which stochastic rounding resolves in expectation (Croci et al., 2022). In a closely related analysis, Topollai & Choromanska (2026) derive the stalling of an exponential moving average and its resulting memory extension. Weight quantization also lengthens reasoning (Lian et al., 2026) through increased hesitation with little change in termination probability (Lotfi et al., 2026), whereas a bf16 state lowers termination probability while rarely inducing loops (Xu et al., 2022; Pipis et al., 2026).

## 6 Discussion

Recurrent layers give inference a numerical problem that low-precision training has long faced. A sequence of small updates can change a quantity substantially even when each update is too small to survive rounding on its own. In this respect, we find it more useful to think of a recurrent state as an optimizer state than as the attention cache it replaces. An attention layer can read the same key many times without ever writing it back. Like an optimizer, a recurrent head starts each update from the last rounded value.

This helps explain why the rounding rule can matter more than the number of bits. We can make each rounding error as small as possible and still get the trajectory wrong. For a slowly decaying value, rounding to nearest means making the same small error over and over. Stochastic rounding lets the value fade at the right rate on average precisely because it sometimes takes a step that is too large. The format tells us which values a state can take. The rounding rule decides whether it moves at all.

The direction of the failure surprised us. We tend to picture low precision as noise that blurs a memory. In the Gated DeltaNet models we studied, rounding to nearest can freeze the very parts of the state that should change most slowly. The responses stay fluent. Some reach the correct answer and keep checking it, which can pass for diligence. When we let the slowest heads forget faster, the models stopped sooner. Could these heads be keeping an earlier doubt alive long after the model has resolved it? A model may need to remember why it ruled out an alternative. It may be just as important to forget how plausible that alternative once seemed.

An evaluation of a hybrid model measures the engine that serves it as well as its weights. In our experiments with vLLM, a busy server gave the model an unexpected advantage. Rebuilding the state after an interruption undoes much of the accumulated error without changing a word of what the model has written. The same problems may therefore prove harder when evaluated one at a time. Even when the error persists, the test itself can hide the damage. In a long conversation, a model might recall an earlier instruction perfectly well and still have trouble setting it aside when the user changes their mind. A test of recall alone could give such a model full credit.

Remembering and forgetting ask different things of a number. Once a value is stored, keeping it unchanged takes no further precision. Yet the more slowly we want it to fade, the finer the changes we must be able to make. The heads that remember longest are therefore the ones whose forgetting is hardest to get right. A model meant to think for a long time must be able to forget, and for now that ability rests on how the last bit of its state is rounded.

## Impact Statement

This work examines how recurrent state representation affects the accuracy and compute efficiency of hybrid reasoning models without introducing new capabilities. Its primary practical implication concerns deployments that store states in bf16, which can lose accuracy silently while consuming more compute per correct answer than fp32. Stochastic rounding can restore accuracy at the same memory cost, allowing existing hardware to deliver more correct answers per unit of compute.

## References

- AMD (2026) AMD. Store the Gated DeltaNet temporal state in the checkpoint’s dtype. ROCm/ATOM pull request 2403, 2026.
- Balunović et al. (2025) Balunović, M., Dekoninck, J., Petrov, I., Jovanović, N., and Vechev, M. MathArena: Evaluating LLMs on uncontaminated math competitions. _arXiv preprint arXiv:2505.23281_, 2025.
- Croci et al. (2022) Croci, M., Fasi, M., Higham, N. J., Mary, T., and Mikaitis, M. Stochastic rounding: Implementation, error analysis and applications. _Royal Society Open Science_, 9(3):211631, 2022. doi: 10.1098/rsos.211631.
- Dao & Gu (2024) Dao, T. and Gu, A. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In _International Conference on Machine Learning_, pp. 10041–10071, 2024.
- Gray & Stockham (1993) Gray, R. M. and Stockham, T. G. Dithered quantizers. _IEEE Transactions on Information Theory_, 39(3):805–812, 1993. doi: 10.1109/18.256489.
- Gu & Dao (2023) Gu, A. and Dao, T. Mamba: Linear-time sequence modeling with selective state spaces. _arXiv preprint arXiv:2312.00752_, 2023.
- Gupta et al. (2015) Gupta, S., Agrawal, A., Gopalakrishnan, K., and Narayanan, P. Deep learning with limited numerical precision. In _International Conference on Machine Learning_, pp. 1737–1746, 2015.
- Haller et al. (2026) Haller, P., Laitenberger, F., and Akbik, A. PACE: Periodic and channel-aligned encoding of four-bit recurrent states. _arXiv preprint arXiv:2610.29545_, 2026.
- Hendrycks et al. (2021) Hendrycks, D., Burns, C., Kadavath, S., Arora, A., Basart, S., Tang, E., Song, D., and Steinhardt, J. Measuring mathematical problem solving with the MATH dataset. In _Advances in Neural Information Processing Systems, Datasets and Benchmarks Track_, 2021.
- Jain et al. (2025) Jain, N., Han, K., Gu, A., Li, W.-D., Yan, F., Zhang, T., Wang, S., Solar-Lezama, A., Sen, K., and Stoica, I. LiveCodeBench: Holistic and contamination free evaluation of large language models for code. In _International Conference on Learning Representations_, 2025.
- Kalamkar et al. (2019) Kalamkar, D., Mudigere, D., Mellempudi, N., Das, D., Banerjee, K., Avancha, S., Vooturi, D. T., Jammalamadaka, N., Huang, J., Yuen, H., Yang, J., Park, J., Heinecke, A., Georganas, E., Srinivasan, S., Kundu, A., Smelyanskiy, M., Kaul, B., and Dubey, P. A study of BFLOAT16 for deep learning training. _arXiv preprint arXiv:1905.12322_, 2019.
- Khilar (2026) Khilar, S. C. Low-discrepancy dither for quantized recurrent state caches. _arXiv preprint arXiv:2609.39185_, 2026.
- Kwon et al. (2023) Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with PagedAttention. In _Symposium on Operating Systems Principles_, pp. 611–626, 2023. doi: 10.1145/3600006.3613165.
- Li et al. (2026) Li, H., Dong, L., Xiao, K., and Xing, G. Preserving updates in low-bit recurrent state quantization. _arXiv preprint arXiv:2610.15709_, 2026.
- Lian et al. (2026) Lian, X., Krichene, W., Huang, B., Tanaka, M., Ruwase, O., Zhang, L., and Zhang, M. Quantization inflates reasoning: Token inflation as a hidden cost of low-bit reasoning models. _arXiv preprint arXiv:2606.25519_, 2026.
- Lieber et al. (2024) Lieber, O., Lenz, B., Bata, H., Cohen, G., Osin, J., Dalmedigos, I., Safahi, E., Meirom, S., Belinkov, Y., Shalev-Shwartz, S., Abend, O., Alon, R., Asida, T., Bergman, A., Glozman, R., Gokhman, M., Manevich, A., Ratner, N., Rozen, N., Shwartz, E., Zusman, M., and Shoham, Y. Jamba: A hybrid Transformer-Mamba language model. _arXiv preprint arXiv:2403.19887_, 2024.
- Lightman et al. (2024) Lightman, H., Kosaraju, V., Burda, Y., Edwards, H., Baker, B., Lee, T., Leike, J., Schulman, J., Sutskever, I., and Cobbe, K. Let’s verify step by step. In _International Conference on Learning Representations_, 2024.
- Liou et al. (2026) Liou, Z.-W., Nover, H., Naik, A., Skliar, A., Shovkun, I., Shahaf, I., and Dao, T. ReplaySSM: Cache SSM inputs, not state. _arXiv preprint arXiv:2610.13778_, 2026.
- Lotfi et al. (2026) Lotfi, S., Kirichenko, P., Li, S., and Liu, Z. Quantized reasoning models think they need to think longer, but they do not. _arXiv preprint arXiv:2606.00206_, 2026.
- Nazari et al. (2026) Nazari, P., Tumma, N., Rus, D., and Rusch, T. K. Quantizing recurrent language models is easier than you think. _arXiv preprint arXiv:2611.01864_, 2026.
- NVIDIA (2025) NVIDIA. Nemotron-H: A family of accurate and efficient hybrid Mamba-Transformer models. _arXiv preprint arXiv:2504.03624_, 2025.
- NVIDIA (2026a) NVIDIA. Nemotron 3 Super: Open, efficient mixture-of-experts hybrid Mamba-Transformer model for agentic reasoning. _arXiv preprint arXiv:2604.12374_, 2026a.
- NVIDIA (2026b) NVIDIA. Nemotron 3 Ultra: Open, efficient mixture-of-experts hybrid Mamba-Transformer model for agentic reasoning. _arXiv preprint arXiv:2606.15007_, 2026b.
- Pan et al. (2026) Pan, Y., Xi, H., Zhu, K., Li, X., Wu, Y., Mishra, M., Zhang, H., Zheng, W. X., Kasikci, B., Han, S., Keutzer, K., Iyer, R., and Stoica, I. LeapQuant: Efficient linear attention with accurate recurrent state quantization. _arXiv preprint arXiv:2609.38166_, 2026.
- Pipis et al. (2026) Pipis, C., Garg, S., Kontonis, V., Shrivastava, V., Krishnamurthy, A., and Papailiopoulos, D. Wait, wait, wait… why do reasoning models loop? In _International Conference on Machine Learning_, 2026.
- Schuchman (1964) Schuchman, L. Dither signals and their effect on quantization noise. _IEEE Transactions on Communication Technology_, 12(4):162–165, 1964. doi: 10.1109/TCOM.1964.1088973.
- SGLang Team (2026) SGLang Team. Qwen3.5 cookbook. SGLang documentation, 2026.
- Topollai & Choromanska (2026) Topollai, K. and Choromanska, A. Understanding quantization of optimizer states in LLM pre-training: Dynamics of state staleness and effectiveness of state resets. _arXiv preprint arXiv:2603.16731_, 2026.
- Weng et al. (2026) Weng, Y., Chen, X., and Liu, C. Lost in rounding: bf16 recurrent state makes hybrid reasoning models think longer. _arXiv preprint arXiv:2611.12127_, 2026.
- Wolf et al. (2020) Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T., Louf, R., Funtowicz, M., Davison, J., Shleifer, S., von Platen, P., Ma, C., Jernite, Y., Plu, J., Xu, C., Le Scao, T., Gugger, S., Drame, M., Lhoest, Q., and Rush, A. M. Transformers: State-of-the-art natural language processing. In _Conference on Empirical Methods in Natural Language Processing: System Demonstrations_, pp. 38–45, 2020.
- Xu et al. (2022) Xu, J., Liu, X., Yan, J., Cai, D., Li, H., and Li, J. Learning to break the loop: Analyzing and mitigating repetitions for neural text generation. In _Advances in Neural Information Processing Systems_, 2022.
- Yang et al. (2025) Yang, S., Kautz, J., and Hatamizadeh, A. Gated delta networks: Improving Mamba2 with delta rule. In _International Conference on Learning Representations_, 2025.
- Yao et al. (2026) Yao, B., Xu, H., Lin, H., Wu, Y., Guo, Z., Zhang, R., Lu, Z., Sun, Z., and Wei, Y. STEPQuant: When and where errors matter in delta-rule recurrent state quantization. _arXiv preprint arXiv:2609.38169_, 2026.
- Zhang et al. (2026) Zhang, T., Tan, J., Sun, P., Yu, Y., Su, Z., Jiang, Z., Xie, Y., Cai, X., and Zeng, Z. DAMP: Decay-aware mixed-precision recurrent-state quantization. _arXiv preprint arXiv:2608.27513_, 2026.
- Zhang et al. (2025) Zhang, Y., Lin, Z., Yao, X., Hu, J., Meng, F., Liu, C., Men, X., Yang, S., Li, Z., Li, W., et al. Kimi Linear: An expressive, efficient attention architecture. _arXiv preprint arXiv:2510.26692_, 2025.

## Appendix A Experimental details

##### Models and sampling.

Table 4 lists all ten models alongside their Hugging Face checkpoints and sampling settings. The Qwen models sample at temperature 0.6, top-$p$ 0.95, and top-$k$ 20 without penalties, matching the Qwen3-Next model card’s thinking setting and the Qwen3.5/Qwen3.6 cards’ precise-coding setting. Appendix H repeats the competition benchmark under the cards’ general-task settings, while all non-Qwen models follow their model cards throughout. Although the model cards of OLMo Hybrid Think 7B and Jamba Reasoning 3B recommend an fp32 state, vLLM 0.30 serves both in bf16 by default, as it does for Qwen3-Next 80B-A3B and Falcon-H1R 7B. Two models omit our fp16-based store: Falcon-H1R 7B states reach $3\times 10^{5}$, exceeding fp16’s maximum representable value of 65,504 (ruling out all fp16 stores), while Jamba Reasoning 3B applies per-channel decay within each head, which our per-head scale does not cover. Stochastic rounding in bf16, which preserves fp32’s dynamic range and acts element-wise, runs on both models (Appendix F).

Table 4: Models with their checkpoints on Hugging Face and their settings. _Sampling_ gives the temperature followed by top-$p$ and top-$k$, and _Sequences_ gives the number of requests in flight.

| Model                  | Checkpoint                                          | Sampling      | Sequences |
| ---------------------- | --------------------------------------------------- | ------------- | --------- |
| _Gated DeltaNet_       |                                                     |               |           |
| Qwen3.5 4B             | `Qwen/Qwen3.5-4B`                                   | 0.6, 0.95, 20 | 512       |
| Qwen3.5 9B             | `Qwen/Qwen3.5-9B`                                   | 0.6, 0.95, 20 | 512       |
| Qwen3.8 27B            | `Qwen/Qwen3.8-27B-FP8`                              | 0.6, 0.95, 20 | 512       |
| Qwen3.6 35B-A3B        | `Qwen/Qwen3.6-35B-A3B-FP8`                          | 0.6, 0.95, 20 | 512       |
| Qwen3-Next 80B-A3B     | `Qwen/Qwen3-Next-80B-A3B-Thinking-FP8`              | 0.6, 0.95, 20 | 64        |
| OLMo Hybrid Think 7B   | `allenai/Olmo-Hybrid-Think-SFT-7B`                  | 0.6, 0.95     | 512       |
| _Mamba_                |                                                     |               |           |
| Nemotron 3 Nano 30B    | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`        | 1.0, 0.95     | 256       |
| Nemotron 3.5 Lightning | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | 1.0, 0.95     | 256       |
| Falcon-H1R 7B          | `tiiuae/Falcon-H1R-7B`                              | 0.6, 0.95     | 256       |
| Jamba Reasoning 3B     | `ai21labs/AI21-Jamba-Reasoning-3B`                  | 0.6           | 256       |

##### Engine.

Every generation run except our vLLM 0.34.0 checks uses vLLM 0.30 with CUDA graphs on a single NVIDIA RTX PRO 6000 Blackwell Workstation Edition GPU. The engine allocates up to 85% of GPU memory (95% for Qwen3-Next 80B-A3B), with context length sized to hold the token budget plus the longest prompt (rounded up to a multiple of 1,024 tokens, at least 2,048). On the competition problems, the budget is 32,768 new tokens, reduced to 30,720 for OLMo Hybrid Think 7B due to its 32,768-token context limit. Response $i$ in every run uses seed $1000+i$ so that all stores sample from identical seeds. To eliminate preemption, several experimental blocks cap concurrency so that every request fits in cache at full length: 24 sequences for the 64K-budget runs (Qwen3.6 35B-A3B and Qwen3.5 9B), and preemption-free competition reruns at 48 sequences (Qwen3.5 9B and Qwen3.6 35B-A3B), 20 (Qwen3.8 27B), 13 (Qwen3-Next 80B-A3B), 64 (Nemotron 3 Nano 30B and Nemotron 3.5 Lightning), 32 (Falcon-H1R 7B), and 256 (Jamba Reasoning 3B, whose cache already accommodates all requests). In these reruns, in both 64K blocks, and on LiveCodeBench for Qwen3.5 4B, Qwen3.5 9B, and Qwen3.6 35B-A3B, the second fp32 reference run uses seeds $2000+i$, since identical seeds can produce token-identical trajectories. All runs decode one token per step, rounding the state at every token. Engines that verify multiple drafted tokens at once round once per verification step, a regime outside our measurements. Teacher forcing uses Hugging Face Transformers (Wolf et al., 2020) on the same GPU, while the head census runs vLLM in eager mode with an fp32 cache. To check whether the default bf16 degradation persists across releases, we repeat the Jamba Reasoning 3B and Falcon-H1R 7B comparisons on vLLM 0.34.0 with the same seeds and hardware, and check the default state dtype resolved by vLLM 0.34.0 for the other two default-bf16 models.

##### Stores.

The baseline stores (fp32, bf16, and fp16 rounded to nearest) run on vLLM’s native kernels. For stochastic rounding, we patch the state write-back in vLLM’s decode kernels to round each fp32 update stochastically to bf16 or fp16, using the five Philox rounds of NVIDIA’s recipe and FlashInfer’s software algorithm for GPUs without hardware stochastic rounding. Unlike vLLM’s pinned FlashInfer release, our kernels preserve fp16 subnormals rather than flushing them to zero. Across all stores, prefill rounds its final state to nearest, matching vLLM. Our store (Algorithm 1) keeps one fp32 scale per slot and head in a side buffer (4 bytes alongside the 32 KB bf16 state of a Gated DeltaNet head, with a second copy held in our prototype). Its fp16 remainder discards writes only below 0.5 ULP (roughly $2^{-12}$ to $2^{-11}$ of $S$), but like any fp16 store it requires $|S|$ to stay below half of fp16’s maximum value because $|U|\in[|S|,2|S|]$. Prefill initializes each slot at $c=1$ and scales any carried initial state by $c$. The bf16-remainder variant executes the exact same arithmetic in bf16. Selective fp32 retains 10% of heads in fp32, chosen by the share of fp32 decode updates bf16 would discard on AIME 2024 and 2025 (one response per problem, 16K tokens). It holds an fp32 cache and rounds the other 90% of heads to bf16 at each store, emulating a mixed layout at $1.1\times$ bf16 memory. Before evaluation, every custom kernel was verified on GPU against vLLM’s arithmetic (matching within 1-ULP flips on fewer than 0.1% of entries), stochastic rounding was verified unbiased across 64 draws, and call-count assertions ensured no silent fallback to native kernels.

##### Interventions without rounding.

The Section 4.3 interventions maintain an unrounded fp32 state. To skip decay steps discarded by a $p$-bit format, the decode kernel reads the significand $m\in[1,2)$ of each stored entry (setting $m=2$ at powers of two) and leaves the entry undecayed whenever $(1-a_{t})m<2^{-p}$, with $p=8$ for bf16 and $p=11$ for fp16. All writes remain exact and prefill is unchanged. To alter the memory of a target head subset, we scale its log decay directly in the model parameters so that native kernels apply the modified decay throughout prefill and decode.

##### Tasks and scoring.

The competition benchmark comprises 30 problems from HMMT February 2025, 30 from BRUMO 2025, 40 from CMIMC 2025, and 53 from SMT 2025 (all via MathArena), while AIME 2024/2025 and additional competition sets served for development. We extract the final `\boxed{}` expression from each response and grade it against the reference using Math-Verify 0.9.0 (removing thin spaces, splitting `\pm` expressions into branches, comparing floats to 12 decimal places, and comparing lists as sets). Across 13,296 development responses, this verifier matches exact string comparison on every AIME answer and never rejects an answer accepted by exact string match. LiveCodeBench evaluates each generated program with its official `codegen_metrics` (6 seconds per test) in an isolated, read-only, network-free sandbox with a throwaway working directory. Appendix H gives full details for LiveCodeBench and MATH-500. A response is flagged as looping if any 40-token window repeats three times within its final 400 tokens. An alternative arbitrary-period detector, requiring an exact tail repetition of at least two periods spanning at least 192 tokens, shifts the measured change in looping under bf16 at 32K by at most 0.5 points.

##### Statistics.

We report 95% percentile intervals from 10,000 bootstrap draws over problems (1,000 for Figure 4b, seed 0) unless specified. Pooled comparisons resample problems within each model while weighting models equally. Non-inferiority requires the 90% interval for budget-hit rate and accuracy to stay within 3 points of zero on the degradation side (a one-sided test at the 5% level). We chose this margin to cover the inter-run fp32 gap observed on a development task (1.6 accuracy points on Qwen3.6 35B-A3B AIME), with headroom for interval width. On the competition problems, we count 22 comparisons of stochastic rounding against fp32, including one on Kimi, and nine of our store against fp32 on Gated DeltaNet. Of these 31 comparisons, 30 meet this 3-point margin, 19 meet a 2-point margin, and 5 meet a 1-point margin. Unless noted otherwise, table differences are taken against the mean of two fp32 runs, with intervals shown in gray brackets. Outside blocks whose second run uses distinct seeds, both fp32 runs share seeds. In the main setting, the two fp32 runs of OLMo Hybrid, Falcon-H1R, and Jamba Reasoning are token-identical, making their reference effectively a single run. Calibration checks splitting each arm’s eight responses into two halves of four across 200 random splits per arm produce 95% intervals excluding zero in 5.1% of splits, matching the nominal level. Bold marks degradation whose interval excludes zero (an accuracy drop or a budget-hit increase).

##### Compute.

All experiments ran on the same single GPU. Generation required 1,197 GPU hours, producing 6.5 billion tokens across 319,704 responses: 378 hours for the main setting, 520 hours for preemption-free runs, 202 hours combined for other tasks, 64K budgets, and card-sampling reruns, 54 hours for development and screening, and 41 hours for the census. Teacher forcing and throughput benchmarks added 31 hours (1,228 GPU hours total), excluding roughly 14 hours of engine initialization and 10 to 30 hours of failed or repeated runs.

## Appendix B Results on the competition problems

Tables 5 through 8 report the full numerical results underlying Figures 2 and 6. To construct the length bins in Figure 2 (Table 8) without selection bias, we bin each problem by the mean length of its first four fp32 responses and compute comparisons solely on the remaining four.

Table 5: Numbers behind Figure 2 for a bf16 state against fp32 on the competition problems. Gray brackets give 95% intervals. Bold marks damage whose interval excludes zero.

|                        | Budget-hit rate (%) |      |            |              | Accuracy (%) |      |            |                | Tokens |              |
| ---------------------- | ------------------- | ---- | ---------- | ------------ | ------------ | ---- | ---------- | -------------- | ------ | ------------ |
| Model                  | fp32                | bf16 | Difference |              | fp32         | bf16 | Difference |                | Ratio  |              |
| _Gated DeltaNet_       |                     |      |            |              |              |      |            |                |        |              |
| Qwen3.5 4B             | 52.4                | 70.9 | **+18.5**  | [14.7, 22.3] | 47.2         | 29.9 | **−17.3**  | [−21.1, −13.6] | 1.07   | [1.06, 1.09] |
| Qwen3.5 9B             | 41.0                | 62.3 | **+21.4**  | [17.1, 25.7] | 58.3         | 38.5 | **−19.8**  | [−24.1, −15.6] | 1.10   | [1.08, 1.12] |
| Qwen3.8 27B            | 25.0                | 29.2 | **+4.2**   | [2.6, 6.0]   | 81.1         | 78.5 | **−2.6**   | [−4.6, −0.8]   | 1.04   | [1.03, 1.06] |
| Qwen3.6 35B-A3B        | 45.4                | 65.0 | **+19.6**  | [15.6, 23.5] | 54.3         | 34.8 | **−19.5**  | [−23.4, −15.5] | 1.06   | [1.05, 1.08] |
| Qwen3-Next 80B-A3B     | 18.8                | 24.3 | **+5.5**   | [3.5, 7.6]   | 73.2         | 71.2 | **−2.0**   | [−3.6, −0.3]   | 1.07   | [1.05, 1.09] |
| OLMo Hybrid Think 7B   | 11.8                | 22.5 | **+10.7**  | [7.8, 13.8]  | 45.6         | 46.7 | +1.1       | [−1.4, 3.7]    | 1.08   | [1.05, 1.10] |
| _Mamba_                |                     |      |            |              |              |      |            |                |        |              |
| Nemotron 3 Nano 30B    | 33.0                | 47.7 | **+14.7**  | [10.9, 18.7] | 69.8         | 58.7 | **−11.2**  | [−15.0, −7.7]  | 1.12   | [1.10, 1.15] |
| Nemotron 3.5 Lightning | 31.9                | 51.1 | **+19.2**  | [15.0, 23.6] | 65.8         | 47.9 | **−17.9**  | [−22.2, −13.8] | 1.14   | [1.11, 1.17] |
| Falcon-H1R 7B          | 22.3                | 26.2 | **+3.9**   | [1.9, 6.1]   | 77.6         | 72.3 | **−5.3**   | [−7.8, −3.0]   | 1.03   | [1.00, 1.05] |
| Jamba Reasoning 3B     | 0.1                 | 3.0  | **+2.9**   | [1.8, 4.2]   | 17.1         | 7.8  | **−9.2**   | [−13.1, −5.6]  | 2.40   | [2.29, 2.50] |

Table 6: Every store on the competition problems for the Gated DeltaNet models.

|                                          | Accuracy (%) |            |                | Budget-hit rate (%) |            |              | Tokens |
| ---------------------------------------- | ------------ | ---------- | -------------- | ------------------- | ---------- | ------------ | ------ |
| Store                                    | Value        | Difference |                | Value               | Difference |              | Ratio  |
| _Qwen3.5 4B_                             |              |            |                |                     |            |              |        |
| fp32, mean of two runs                   | 47.2         |            |                | 52.4                |            |              |        |
| bf16                                     | 29.9         | **−17.3**  | [−21.1, −13.6] | 70.9                | **+18.5**  | [14.7, 22.3] | 1.07   |
| fp16                                     | 42.6         | **−4.7**   | [−6.9, −2.5]   | 57.9                | **+5.6**   | [3.4, 7.8]   | 1.02   |
| bf16 with stochastic rounding            | 47.4         | +0.2       | [−2.2, 2.5]    | 52.3                | −0.1       | [−2.5, 2.4]  | 1.00   |
| fp16 with stochastic rounding            | 46.9         | −0.3       | [−2.5, 1.7]    | 52.3                | −0.1       | [−2.0, 2.0]  | 1.00   |
| bf16 remainder with the decay in a scale | 43.6         | **−3.6**   | [−5.7, −1.6]   | 56.2                | **+3.8**   | [1.8, 5.9]   | 1.01   |
| Ours                                     | 47.1         | −0.1       | [−2.5, 2.3]    | 52.9                | +0.5       | [−1.9, 2.9]  | 1.00   |
| Selective fp32 (slowest 10% of heads)    | 43.5         | **−3.7**   | [−6.0, −1.3]   | 56.4                | **+4.0**   | [1.6, 6.4]   | 1.02   |
| _Qwen3.5 9B_                             |              |            |                |                     |            |              |        |
| fp32, mean of two runs                   | 58.3         |            |                | 41.0                |            |              |        |
| bf16                                     | 38.5         | **−19.8**  | [−24.1, −15.6] | 62.3                | **+21.4**  | [17.1, 25.7] | 1.10   |
| fp16                                     | 53.3         | **−5.0**   | [−7.5, −2.5]   | 45.8                | **+4.9**   | [2.3, 7.4]   | 1.03   |
| bf16 with stochastic rounding            | 59.1         | +0.8       | [−1.5, 3.1]    | 40.4                | −0.5       | [−2.9, 1.8]  | 1.00   |
| fp16 with stochastic rounding            | 58.7         | +0.4       | [−1.4, 2.3]    | 40.8                | −0.2       | [−2.1, 1.7]  | 0.99   |
| bf16 remainder with the decay in a scale | 55.4         | **−2.9**   | [−4.9, −1.0]   | 43.7                | **+2.7**   | [0.7, 4.9]   | 1.01   |
| Ours                                     | 58.3         | +0.0       | [−2.0, 2.1]    | 40.6                | −0.4       | [−2.5, 1.7]  | 1.00   |
| Selective fp32 (slowest 10% of heads)    | 55.3         | **−3.0**   | [−5.3, −0.7]   | 43.5                | **+2.6**   | [0.1, 5.0]   | 1.02   |
| _Qwen3.8 27B_                            |              |            |                |                     |            |              |        |
| fp32, mean of two runs                   | 81.1         |            |                | 25.0                |            |              |        |
| bf16                                     | 78.5         | **−2.6**   | [−4.6, −0.8]   | 29.2                | **+4.2**   | [2.6, 6.0]   | 1.04   |
| fp16                                     | 81.7         | +0.6       | [−1.2, 2.4]    | 25.8                | +0.8       | [−0.7, 2.2]  | 1.01   |
| bf16 with stochastic rounding            | 82.2         | +1.1       | [−0.7, 2.8]    | 24.3                | −0.8       | [−2.7, 1.1]  | 0.99   |
| fp16 with stochastic rounding            | 81.8         | +0.7       | [−1.1, 2.5]    | 25.0                | −0.0       | [−1.6, 1.5]  | 0.99   |
| bf16 remainder with the decay in a scale | 80.1         | −1.1       | [−2.7, 0.6]    | 26.6                | +1.6       | [−0.2, 3.5]  | 1.02   |
| Ours                                     | 82.1         | +1.0       | [−0.7, 2.8]    | 25.2                | +0.1       | [−1.0, 1.2]  | 1.01   |
| Selective fp32 (slowest 10% of heads)    | 82.4         | +1.3       | [−0.4, 3.0]    | 25.6                | +0.5       | [−0.8, 2.0]  | 1.00   |
| _Qwen3.6 35B-A3B_                        |              |            |                |                     |            |              |        |
| fp32, mean of two runs                   | 54.3         |            |                | 45.4                |            |              |        |
| bf16                                     | 34.8         | **−19.5**  | [−23.4, −15.5] | 65.0                | **+19.6**  | [15.6, 23.5] | 1.06   |
| fp16                                     | 49.8         | **−4.5**   | [−6.7, −2.4]   | 49.8                | **+4.3**   | [2.1, 6.6]   | 1.01   |
| bf16 with stochastic rounding            | 53.3         | −0.9       | [−3.1, 1.3]    | 46.5                | +1.1       | [−1.1, 3.2]  | 1.00   |
| fp16 with stochastic rounding            | 53.5         | −0.8       | [−2.7, 1.1]    | 46.2                | +0.7       | [−1.1, 2.6]  | 1.00   |
| bf16 remainder with the decay in a scale | 49.8         | **−4.5**   | [−6.8, −2.1]   | 49.8                | **+4.3**   | [2.0, 6.7]   | 1.02   |
| Ours                                     | 55.4         | +1.1       | [−0.8, 3.1]    | 44.2                | −1.2       | [−3.3, 0.8]  | 1.00   |
| Selective fp32 (slowest 10% of heads)    | 51.6         | **−2.7**   | [−4.6, −1.0]   | 48.3                | **+2.9**   | [1.1, 4.7]   | 1.01   |
| _Qwen3-Next 80B-A3B_                     |              |            |                |                     |            |              |        |
| fp32, mean of two runs                   | 73.2         |            |                | 18.8                |            |              |        |
| bf16                                     | 71.2         | **−2.0**   | [−3.6, −0.3]   | 24.3                | **+5.5**   | [3.5, 7.6]   | 1.07   |
| fp16                                     | 73.4         | +0.2       | [−1.3, 1.6]    | 19.9                | +1.1       | [−0.3, 2.6]  | 1.02   |
| bf16 with stochastic rounding            | 74.7         | +1.5       | [−0.3, 3.5]    | 17.7                | −1.1       | [−2.8, 0.5]  | 1.00   |
| fp16 with stochastic rounding            | 74.1         | +0.9       | [−0.6, 2.5]    | 18.5                | −0.4       | [−1.9, 1.1]  | 1.00   |
| bf16 remainder with the decay in a scale | 74.0         | +0.8       | [−0.6, 2.2]    | 18.9                | +0.0       | [−1.5, 1.6]  | 1.00   |
| Ours                                     | 74.1         | +0.9       | [−0.8, 2.6]    | 18.4                | −0.4       | [−2.0, 1.1]  | 1.00   |
| Selective fp32 (slowest 10% of heads)    | 74.2         | +1.0       | [−0.4, 2.4]    | 19.0                | +0.1       | [−1.4, 1.6]  | 1.00   |
| _OLMo Hybrid Think 7B_                   |              |            |                |                     |            |              |        |
| fp32, mean of two runs                   | 45.6         |            |                | 11.8                |            |              |        |
| bf16                                     | 46.7         | +1.1       | [−1.4, 3.7]    | 22.5                | **+10.7**  | [7.8, 13.8]  | 1.08   |
| Ours                                     | 45.4         | −0.2       | [−2.4, 2.2]    | 12.0                | +0.2       | [−2.0, 2.4]  | 1.00   |

Table 7: Every store on the competition problems for the Mamba-2 models.

|                               | Accuracy (%) |            |                | Budget-hit rate (%) |            |              | Tokens |
| ----------------------------- | ------------ | ---------- | -------------- | ------------------- | ---------- | ------------ | ------ |
| Store                         | Value        | Difference |                | Value               | Difference |              | Ratio  |
| _Nemotron 3 Nano 30B_         |              |            |                |                     |            |              |        |
| fp32, mean of two runs        | 69.8         |            |                | 33.0                |            |              |        |
| bf16                          | 58.7         | **−11.2**  | [−15.0, −7.7]  | 47.7                | **+14.7**  | [10.9, 18.7] | 1.12   |
| bf16 with stochastic rounding | 68.8         | −1.0       | [−3.3, 1.3]    | 34.2                | +1.1       | [−0.9, 3.1]  | 1.00   |
| fp16 with stochastic rounding | 69.4         | −0.4       | [−2.2, 1.3]    | 32.6                | −0.4       | [−2.4, 1.5]  | 1.00   |
| Ours                          | 66.0         | **−3.8**   | [−5.9, −1.8]   | 37.7                | **+4.6**   | [2.4, 7.0]   | 1.04   |
| Ours with stochastic writes   | 70.0         | +0.2       | [−1.7, 2.1]    | 31.4                | −1.7       | [−3.4, 0.0]  | 0.99   |
| _Nemotron 3.5 Lightning_      |              |            |                |                     |            |              |        |
| fp32, mean of two runs        | 65.8         |            |                | 31.9                |            |              |        |
| bf16                          | 47.9         | **−17.9**  | [−22.2, −13.8] | 51.1                | **+19.2**  | [15.0, 23.6] | 1.14   |
| fp16                          | 58.9         | **−6.9**   | [−9.4, −4.5]   | 39.8                | **+7.9**   | [5.5, 10.4]  | 1.06   |
| bf16 with stochastic rounding | 65.2         | −0.6       | [−2.8, 1.8]    | 32.7                | +0.8       | [−1.5, 3.0]  | 1.02   |
| fp16 with stochastic rounding | 66.3         | +0.6       | [−1.3, 2.4]    | 31.8                | −0.1       | [−1.9, 1.7]  | 1.02   |
| Ours                          | 61.7         | **−4.1**   | [−6.2, −2.0]   | 36.2                | **+4.3**   | [2.5, 6.4]   | 0.99   |
| Ours with stochastic writes   | 64.9         | −0.9       | [−2.5, 0.7]    | 33.4                | +1.6       | [−0.0, 3.2]  | 1.01   |

Table 8: Excess budget hits added by bf16, binned by fp32 response length as drawn in the bars of Figure 2. Each bin gives its number of problems and the difference in points.

|                        | Below 8K |            | 8K to 16K |            | 16K to 24K |            | Above 24K |            |
| ---------------------- | -------- | ---------- | --------- | ---------- | ---------- | ---------- | --------- | ---------- |
| Model                  | Problems | Difference | Problems  | Difference | Problems   | Difference | Problems  | Difference |
| _Gated DeltaNet_       |          |            |           |            |            |            |           |            |
| Qwen3.5 4B             | 2        | 0.0        | 19        | +7.2       | 22         | +11.9      | 110       | +20.6      |
| Qwen3.5 9B             | 3        | 0.0        | 18        | +3.5       | 31         | +18.1      | 101       | +26.1      |
| Qwen3.8 27B            | 45       | −0.6       | 28        | 0.0        | 28         | +8.0       | 52        | +6.0       |
| Qwen3.6 35B-A3B        | 1        | 0.0        | 9         | 0.0        | 27         | +7.9       | 116       | +24.0      |
| Qwen3-Next 80B-A3B     | 20       | 0.0        | 52        | +0.2       | 33         | +4.2       | 48        | +14.1      |
| OLMo Hybrid Think 7B   | 24       | +1.0       | 44        | +5.7       | 41         | +13.4      | 44        | +26.1      |
| _Mamba_                |          |            |           |            |            |            |           |            |
| Nemotron 3 Nano 30B    | 26       | 0.0        | 32        | +3.1       | 30         | +28.8      | 65        | +16.3      |
| Nemotron 3.5 Lightning | 33       | +0.8       | 31        | +9.7       | 18         | +24.3      | 71        | +29.6      |
| Falcon-H1R 7B          | 40       | 0.0        | 34        | +5.1       | 31         | +10.5      | 48        | +6.3       |
| Jamba Reasoning 3B     | 151      | +3.1       | 2         | 0.0        | –          | –          | –         | –          |

## Appendix C How the thinking ends

Table 9: Ends of two responses of Qwen3.5 9B to one competition problem under the same seed. The response on the left has an fp32 state, and the one on the right has a bf16 state. Each line follows its count of preceding tokens with leading indentation removed, and […] marks lines left out.

| Tokens | fp32 state                                                          |
| ------ | ------------------------------------------------------------------- |
|        | `[...]`                                                             |
| 25,373 | `* $11/3 > 1$.`                                                     |
| 25,386 | `* Final Answer seems to be $11/3$.`                                |
| 25,401 | `</think>`                                                          |
| 25,403 | `The problem asks for the smallest ratio of axes (major axis [...]` |
|        | `[...]`                                                             |
| 26,466 | `\boxed{11/3}<\|im_end\|>`                                          |

| Tokens | bf16 state                                                       |
| ------ | ---------------------------------------------------------------- |
|        | `[...]`                                                          |
| 24,899 | `* So the answer seems to be $11/3$.`                            |
| 24,915 | `* Let's double check the arithmetic one more time.`             |
|        | `[...]`                                                          |
| 26,022 | `* Let's check if $k_{opt}$ leads to a rational ratio.`          |
| 26,041 | `* $r = 11/3$.`                                                  |
|        | `[...]`                                                          |
| 28,164 | `* Does the result depend on the position of $B$?`               |
|        | `[...]`                                                          |
| 30,083 | `* This suggests the ratio is minimized when the conic is [...]` |
|        | `[...]`                                                          |
| 32,742 | `* Dot product 0. So $\angle DAB = 90`ˆ`\circ$.`                 |
| 32,763 | `* So it`                                                        |
| 32,768 | _The budget ends the response._                                  |

Table 9 compares a bf16 response that reaches the correct answer yet fails to stop against its same-seed fp32 counterpart. We select this example via a fixed rule. Among the 731 bf16 responses of Qwen3.5 9B that hit the budget with thinking still open, 163 already contain the correct answer. Excluding 22 looping responses leaves 70 cases where both fp32 reference runs close their thinking and answer correctly. Table 9 displays the case with the median token count after its first correct answer.

The problem asks for the minimum axis ratio of an ellipse passing through the four vertices of a right trapezoid (answer: $11/3$). The fp32 run concludes that the final answer seems to be $11/3$, closes its thinking on the next line at token 25,402, and writes out the solution. The bf16 run reaches nearly the same statement about 500 tokens earlier, then re-checks its arithmetic, confirms the ratio a second time, and turns to an alternative vertex placement that it is still analyzing when the budget cuts it off roughly 7,900 tokens later. Because its thinking never closes and yields no boxed answer, the response is graded incorrect despite deriving the right value.

The excluded looping responses fail in a different way. For instance, one boxes the correct answer of 7 at token 21,297 and then alternates between _“The solution is 7.”_ and _“I’ll write it.”_ from token 21,752 until cutoff. Such loops are rare among bf16’s excess budget hits, which predominantly keep re-checking as in Table 9. Non-looping responses account for 20.9 of the 21.4 excess budget-hit points on Qwen3.5 9B. Across the nine models with end-of-thinking markers, looping changes by less than 1 point under bf16, whereas Jamba Reasoning 3B, whose responses more than double in length, gains 3 points of loops.

Because a loop detector can miss slower repetition, we also score the last 2,000 tokens of every truncated response by its fraction of distinct 4-grams. We flag a response as repetitive when this fraction falls below the first percentile of correct, finished fp32 responses in the same block. Without preemption, bf16’s excess budget hits are rarely repetitive: 2.7 of 37.9 points on Qwen3.5 9B, 3.0 of 28.0 on Qwen3.6 35B-A3B, 0.5 of 21.1 on Nemotron 3.5 Lightning, and $-0.9$ of 18.2 on Nemotron 3 Nano 30B. By contrast, this metric reliably flags degenerate arms, such as decay-only skipping on Nemotron 3.5 Lightning (53.4 of 55.1 excess budget-hit points) and on Falcon-H1R 7B (11.4 of 14.7). Among eight randomly sampled truncated bf16 responses (four each from Qwen3.5 9B and Nemotron 3.5 Lightning), seven are still re-verifying or trying new approaches at cutoff, while the eighth (which the measure flags) is performing a structured enumeration.

To measure how often bf16’s excess budget hits already contain the correct answer (as in Table 9), we scan each thinking trace for the first statement of the correct answer. This detector recovers the answer in 76% to 99.8% of correct, finished fp32 responses. Without preemption, truncated responses that already state the correct answer account for 14.9 [10.7, 19.0] of bf16’s 37.9 excess budget-hit points on Qwen3.5 9B, 6.6 of 28.0 on Qwen3.6 35B-A3B, 4.2 of 18.2 on Nemotron 3 Nano 30B, and 2.1 of 21.1 on Nemotron 3.5 Lightning. Among finished responses (paired over problems), bf16 also continues longer than fp32 after first stating the correct answer: by 3,210 tokens [1,949, 4,564] on Qwen3.5 9B, 2,360 on Qwen3.6 35B-A3B, 2,315 on Nemotron 3 Nano 30B, and 680 on Nemotron 3.5 Lightning.

Table 10 decomposes each model’s main-setting responses into wrong finished answers, responses truncated while thinking, and responses truncated after closing thinking. Across nine of the ten models, bf16’s excess budget hits occur while still thinking, and accuracy among finished responses drops by at most 2.1 points (and often rises). The accuracy loss on these models therefore stems from answers that never finish. On OLMo Hybrid Think 7B, bf16 shifts wrong finished answers into cutoffs, leaving overall accuracy unchanged. Jamba Reasoning 3B is the sole exception: wrong finished answers account for two-thirds of its 9.2-point drop, and its accuracy among finished responses halves from 17.1% to 8.1%. On this earlier Mamba model, a bf16 state degrades completed answers as well.

Table 10: Outcomes of responses under bf16 in the main setting relative to the mean of two fp32 runs. Differences are in percentage points of all responses with 95% intervals. The final two columns give accuracy among finished responses under fp32 and bf16. Responses truncated after closing thinking change by less than 1 point on every model.

|                        | Finished wrong |               | Cut while thinking |              | Accuracy among finished (%) |       |
| ---------------------- | -------------- | ------------- | ------------------ | ------------ | --------------------------- | ----- |
| Model                  | Difference     |               | Difference         |              | fp32                        | bf16  |
| Qwen3.5 4B             | −0.8           | [−1.4, −0.3]  | **+19.2**          | [15.4, 23.1] | 98.3                        | 100.0 |
| Qwen3.5 9B             | −1.1           | [−2.1, −0.3]  | **+20.8**          | [16.8, 25.0] | 97.8                        | 99.3  |
| Qwen3.8 27B            | −0.3           | [−0.9, 0.2]   | **+4.4**           | [2.9, 6.1]   | 98.7                        | 99.1  |
| Qwen3.6 35B-A3B        | −0.0           | [−0.5, 0.4]   | **+19.6**          | [15.7, 23.4] | 99.5                        | 99.3  |
| Qwen3-Next 80B-A3B     | −3.6           | [−5.2, −2.0]  | **+5.1**           | [3.1, 7.3]   | 90.0                        | 94.0  |
| OLMo Hybrid Think 7B   | −11.2          | [−14.7, −7.8] | **+11.0**          | [8.1, 14.1]  | 51.5                        | 59.3  |
| Nemotron 3 Nano 30B    | −0.8           | [−1.5, −0.2]  | **+15.2**          | [11.5, 19.2] | 96.8                        | 97.5  |
| Nemotron 3.5 Lightning | −1.1           | [−1.9, −0.4]  | **+19.4**          | [15.2, 23.9] | 95.8                        | 96.5  |
| Falcon-H1R 7B          | **+1.4**       | [0.3, 2.5]    | **+4.2**           | [2.1, 6.5]   | 97.0                        | 94.9  |
| Jamba Reasoning 3B     | **+6.3**       | [2.8, 10.0]   | **+2.9**           | [1.8, 4.2]   | 17.1                        | 8.1   |

## Appendix D The mechanism

##### Proof of Proposition 3.1.

Let $x>0$ (the case $x<0$ is symmetric) and write $x=m\,2^{e}$ with $1\leq m<2$. The next representable value below $x$ lies $2^{e-p+1}$ away when $m>1$ and $2^{e-p}$ away when $m=1$, because floating-point spacing halves below powers of two. The decayed product $ax$ lies $\delta=(1-a)m\,2^{e}$ below $x$, so rounding to nearest returns $x$ when $\delta$ is strictly less than half this gap and returns a distinct number when $\delta$ exceeds it. For $m>1$ the stall condition reads $(1-a)m<2^{-p}$, and for $m=1$ it reads $1-a<2^{-(p+1)}$. Whenever $1-a<2^{-(p+1)}$, both inequalities hold (since $m<2$), guaranteeing that $ax$ rounds to $x$. Conversely, whenever $1-a\geq 2^{-p}$, we have $\delta\geq m\,2^{e-p}$, which exceeds half the gap for both $m>1$ and $m=1$, so $ax$ always rounds to another value. Exhaustive checks over every normal significand in bf16 and fp16 confirm both bounds. $\square$

##### Writes and the rounding of decay.

Let $x>0$ lie on a grid of spacing $q$, and define the normalized decay $\delta=(1-a)x/q$ and normalized write $r=|w|/q$ in ULP units. Rounding to nearest stores $x+q\,\mathrm{round}(\pm r-\delta)$ with decay versus $x+q\,\mathrm{round}(\pm r)$ without decay. Across an opposite-sign pair of writes, decay shifts the stored value by $-qD$ where $D=\mathrm{round}(r+\delta)-\mathrm{round}(r-\delta)$ (compared with the exact $-2q\delta$), so $D$ counts the midpoints $k+\frac{1}{2}$ lying within $\delta$ of $r$. With no write, $D=0$ whenever $\delta<\frac{1}{2}$ (recovering Proposition 3.1 away from powers of two), and the same stall holds for $r<\frac{1}{2}-\delta$. A write distributed uniformly over 1 ULP gives $\mathbb{E}[D]=2\delta$ (full decay on average), whereas $r$ within $\delta$ of $\frac{1}{2}$ yields $D=1$, or $1/(2\delta)$ times the exact decay. A Monte Carlo simulation of exact rounding across each cell of the census joint histogram, assuming a log-uniform significand and writes independent of decay, reproduces these three regimes and the peak position in Figure 3b. Empirical curves sit above this simulation for writes between $1/32$ and $1/4$ ULP, especially on Mamba-2, where the step size scales decay and writes jointly.

##### The census with writes.

A second census reruns the first on Qwen3.5 9B, Qwen3.6 35B-A3B, Nemotron 3.5 Lightning, and Nemotron 3 Nano 30B, and extends it to Falcon-H1R 7B. It rounds each entry both as the engine does (to the representable value nearest $ax+w$, with $x$ stored in that format) and without writes. For each head, we sum realized decay (the net state change minus the write) relative to exact decay $(1-a)|x|$. Table 13 pools realized decay rates across the slowest 10% of heads. Writes restore 74% to 80% of bf16’s band loss on Gated DeltaNet and 92% to 95% on the two Nemotron models (more than predicted under independence of decay, writes, and significands), while across all heads both formats realize over 99.8% of exact decay. Falcon-H1R 7B, a third Mamba-2 model, departs from the others because its slowest heads write less per step than they decay. Half of their decay occurs in entries whose writes stay below $1/128$ ULP (versus 3% to 6% on the other four models), so writes restore only 52% of the band loss and leave these heads 36% short of their exact decay rate.

##### Measurements.

Teacher forcing replays 16 fp32 responses per model, selected from correct trajectories that close thinking between 16,000 and 32,000 tokens, and logs per-position KL divergence from fp32. Under bf16, divergence grows roughly 37-fold along Qwen3.5 9B responses (Figure 3c). _Late KL_ averages divergence over the second half of each response. We decompose bf16’s late KL into write and decay components (Table 11). The write component is the late KL of our fp32-scaled bf16-remainder store, and subtracting it from bf16’s total late KL isolates the decay component. Reversing the ablation order, the late KL of an unrounded fp32 state that skips bf16-discarded decay steps measures the decay component directly. Drawing the 16 responses of Qwen3.5 9B without requiring a correct answer gives bf16 a late KL of $7.4\times 10^{-3}$ nats and a change in $\log p(\texttt{</think>})$ at the fp32 stop of $-1.46$ nats [$-2.27$, $-0.80$], against $7.6\times 10^{-3}$ and $-1.87$ for the correct responses of Table 11. Throughout, the slowest 10% refers to the tenth of heads losing the largest fraction of updates to bf16 on AIME 2024 and 2025.

##### Head census and Mamba-2 residual.

The head census logs per-head, per-step decay on AIME 2024 and 2025 (one response per problem, 16K tokens). Because the geometric mean of $1-a$ never exceeds its arithmetic mean, $2^{L}$ upper-bounds the memory implied by a head’s mean decay rate. Across the slowest 10% of heads, this mean-rate memory has a median of 11.9 to 13.8 bits across the seven models, 1.6 to 2.8 bits below $L$. In Table 12, $\rho$ denotes Spearman’s rank correlation between the decay-only predicted ranking and the measured bf16 update loss, and _Top 10%_ reports the overlap between predicted and measured slowest tenths. The remaining columns describe the slowest 10%, where our fp16 remainder loses 2.5 times as many of their writes on Mamba-2 as on the core models, in line with our store’s residual loss there. Stochastically rounding remainder writes raises our store’s accuracy by 4.0 points on Nemotron 3 Nano [1.7, 6.4] and 3.2 points on Nemotron 3.5 Lightning [1.2, 5.1], bringing both within fp32’s margin (Figure 6).

Table 11: Replay of 16 long responses per model. Its blocks give each store’s late KL to fp32, the share of bf16’s late KL that decay accounts for in either order of ablation, and the change in $\log p(\texttt{</think>})$ at the fp32 stop, each with 95% intervals over responses.

|                                                                 | Qwen3.5 4B |                | Qwen3.5 9B |                |
| --------------------------------------------------------------- | ---------- | -------------- | ---------- | -------------- |
| _Late KL to fp32 ($10^{-3}$ nats)_                              |            |                |            |                |
| bf16                                                            | 6.59       | [5.80, 7.31]   | 7.56       | [6.20, 9.04]   |
| fp16                                                            | 1.11       | [0.98, 1.24]   | 0.87       | [0.73, 1.02]   |
| bf16 remainder with the decay in a scale                        | 0.88       | [0.79, 0.96]   | 0.78       | [0.66, 0.90]   |
| Ours                                                            | 0.25       | [0.23, 0.28]   | 0.23       | [0.20, 0.27]   |
| bf16 with stochastic rounding                                   | 0.36       | [0.33, 0.40]   | 0.36       | [0.31, 0.41]   |
| fp16 with stochastic rounding                                   | 0.21       | [0.19, 0.24]   | 0.21       | [0.18, 0.24]   |
| fp32 skipping the decay that bf16 discards                      | 10.11      | [8.94, 11.24]  | 10.77      | [9.08, 12.59]  |
| fp32 skipping the decay that fp16 discards                      | 2.31       | [2.04, 2.55]   | 2.53       | [2.09, 3.01]   |
| fp32, slowest 10% stretched                                     | 2.40       | [2.18, 2.59]   | 2.14       | [1.87, 2.43]   |
| fp32, slowest 10% shortened                                     | 3.30       | [2.88, 3.75]   | 2.95       | [2.57, 3.39]   |
| fp32, next 10% stretched                                        | –          |                | 0.95       | [0.83, 1.07]   |
| fp32, random 10% stretched                                      | –          |                | 2.52       | [2.14, 2.91]   |
| _Share of bf16’s late KL in the decay_                          |            |                |            |                |
| bf16 minus the bf16 remainder                                   | 0.87       | [0.86, 0.87]   | 0.90       | [0.89, 0.90]   |
| fp32 skipping the decay that bf16 discards                      | 1.54       | [1.44, 1.63]   | 1.42       | [1.34, 1.53]   |
| _Change in $\log p(\texttt{</think>})$ at the fp32 stop (nats)_ |            |                |            |                |
| bf16                                                            | −1.59      | [−2.49, −0.84] | −1.87      | [−2.73, −1.12] |
| fp16                                                            | −0.34      | [−0.56, −0.17] | −0.21      | [−0.36, −0.10] |
| fp32 skipping the decay that bf16 discards                      | −1.98      | [−3.12, −1.05] | −2.53      | [−3.55, −1.59] |
| Ours                                                            | +0.01      | [−0.01, 0.02]  | +0.01      | [−0.01, 0.03]  |
| bf16 with stochastic rounding                                   | −0.03      | [−0.07, 0.01]  | +0.01      | [−0.01, 0.03]  |
| fp32, slowest 10% stretched                                     | −0.61      | [−1.02, −0.29] | −0.60      | [−0.95, −0.31] |
| fp32, slowest 10% shortened                                     | +0.07      | [0.00, 0.18]   | +0.16      | [0.07, 0.28]   |
| fp32, next 10% stretched                                        | –          |                | −0.13      | [−0.27, −0.05] |
| fp32, random 10% stretched                                      | –          |                | −0.04      | [−0.07, −0.01] |

Table 12: Head census across seven models, reporting decay-only prediction accuracy and slow-head update and write losses.

|                        |       | Prediction |         | Decay steps lost (%) |      | Our remainder (%) |           |
| ---------------------- | ----- | ---------- | ------- | -------------------- | ---- | ----------------- | --------- |
| Model                  | Heads | $\rho$     | Top 10% | bf16                 | fp16 | Writes lost       | Subnormal |
| _Gated DeltaNet_       |       |            |         |                      |      |                   |           |
| Qwen3.5 4B             | 768   | 0.962      | 74      | 99.6                 | 95.1 | 27.9              | 3.6       |
| Qwen3.5 9B             | 768   | 0.962      | 74      | 99.6                 | 95.0 | 23.6              | 3.0       |
| Qwen3.8 27B            | 2,304 | 0.962      | 71      | 99.5                 | 92.9 | 22.0              | 2.7       |
| Qwen3.6 35B-A3B        | 960   | 0.977      | 67      | 99.3                 | 93.5 | 28.7              | 6.3       |
| Qwen3-Next 80B-A3B     | 1,152 | 0.976      | 60      | 99.3                 | 91.5 | 24.3              | 2.2       |
| _Mamba-2_              |       |            |         |                      |      |                   |           |
| Nemotron 3.5 Lightning | 1,472 | –          | –       | 99.0                 | 91.6 | 73.7              | 22.9      |
| Nemotron 3 Nano 30B    | 1,472 | –          | –       | 99.1                 | 92.3 | 70.8              | 24.8      |

Table 13: Realized decay of the slowest 10% of heads as a percentage of exact decay, comparing entries rounded jointly with writes against decay rounded alone. _Restored_ is the share of the band’s loss restored by writes, and _Predicted_ is the share predicted under independence for bf16 with writes. The states of Falcon-H1R 7B exceed the range of fp16.

|                        | bf16        |         |          | fp16        |         |          |           |
| ---------------------- | ----------- | ------- | -------- | ----------- | ------- | -------- | --------- |
| Model                  | With writes | Without | Restored | With writes | Without | Restored | Predicted |
| _Gated DeltaNet_       |             |         |          |             |         |          |           |
| Qwen3.5 9B             | 88.9        | 43.4    | 80       | 97.1        | 69.4    | 90       | 85        |
| Qwen3.6 35B-A3B        | 84.7        | 40.8    | 74       | 96.8        | 73.9    | 88       | 83        |
| _Mamba-2_              |             |         |          |             |         |          |           |
| Nemotron 3.5 Lightning | 96.6        | 55.8    | 92       | 99.2        | 83.0    | 95       | 78        |
| Nemotron 3 Nano 30B    | 97.9        | 56.3    | 95       | 99.5        | 82.2    | 97       | 68        |
| Falcon-H1R 7B          | 64.2        | 25.3    | 52       | –           | –       | –        | 37        |

## Appendix E Interventions without rounding

Tables 14 and 17 report the numbers underlying Figure 5, normalizing each intervention’s excess budget hits by bf16’s in the same block (with 95% paired bootstrap intervals over problems). Table 16 reports the memory-scaling arms in the main setting, where each model runs memory stretching and its inverse alongside the other stores.

##### Skipping stalled updates.

This intervention maintains an unrounded fp32 state. For any nonzero entry $x=m\,2^{e}$ ($1\leq m<2$), it skips the entire update whenever the change is smaller than $2^{e-p}$ (half the spacing of a $p$-bit significand at $x$, halved again when stepping toward zero from a power of two) and applies every other update exactly (never skipping entries at zero). It thus isolates round-to-nearest stalling without introducing rounding error on applied updates. Disabling the skip matches vLLM bit for bit. On identical prefixes, this rule and native bf16 stall nearly the same entries. When we replay the 16 long responses from Appendix D on Qwen3.5 9B, the rule covers 97.3% of native bf16 stalls in the slowest 10% of heads, and 96.5% of the entries it skips there are native stalls (93.0% and 92.2% across all heads). This agreement shifts by only about one point along the response, from 97.4% and 97.3% in the first 1,024 tokens to 97.1% and 96.1% beyond 16K tokens. In the same replay, the skipped-update state yields a late KL of $9.1\times 10^{-3}$ nats and a $\log p(\texttt{</think>})$ shift of $-2.42$ at the fp32 stop, comparable to bf16’s $7.5\times 10^{-3}$ and $-1.86$ in the same replay (consistent with $7.6\times 10^{-3}$ and $-1.87$ in the earlier replay of Table 11). Compared with actual rounding, skipping stalled updates adds 2 to 3 more budget-hit points on all four models tested: 2.3 [0.7, 3.9] on Qwen3.5 9B ($p=8$), 2.9 [1.0, 4.9] on Qwen3.6 35B-A3B, 2.1 [0.4, 3.9] on Nemotron 3.5 Lightning, and 3.1 [1.1, 5.2] on Nemotron 3 Nano 30B, alongside 3.4 [0.9, 6.1] on Qwen3.5 9B at $p=11$, consistent with updates near 0.5 ULP that rounding overshoots to a full ULP (Figure 3b). The coarser rule that skips band decay steps as if no writes were present exceeds skipped updates by 2.4 points [0.2, 4.7] ($p=8$) and 10.3 [7.7, 13.0] ($p=11$) on Qwen3.5 9B, and by 16.3 [9.5, 23.2] on Lightning, where it also induces looping in 18.6% of responses.

Two additional unrounded arms split each stalled update into its components. Within stalled entries, one skips only decay (retaining the write) while the other skips only the write (retaining decay). Decay-only skipping gives 0.99 of the full skip on both Qwen3.5 9B [0.94, 1.03] and Qwen3.6 35B-A3B [0.93, 1.06], whereas write-only skipping leaves Qwen3.5 9B at fp32 and gives 0.14 [0.08, 0.21] of the full skip on 35B. On 9B the two arms sum to the full skip within 0.7 points [$-1.8$, 3.2]. The decay skipped by the decay-only arm exceeds the net decay lost under bf16. A census summing exact decay over stalled entries finds 37% of slow-head decay in those entries on Qwen3.5 9B, whereas bf16 loses 11% net once writes are included because rounding overshoots entries near 0.5 ULP. Two further arms on Qwen3.5 9B partition the stalled updates by write magnitude. Skipping them only where the write falls below 1/8 ULP gives 0.80 [0.75, 0.85] of the full skip, although these entries hold only 20% of slow-head decay, while skipping the other stalled updates gives 0.14. Together, the two parts sum to the full skip within 2.2 points [$-1.3$, 5.8].

##### Rounding only the stalled updates.

Two arms on a bf16 state test native bf16 stalls directly without preemption. The first rounds every entry to nearest except stalled entries (nonzero updates that would round back to the stored value), which it rounds stochastically. Its control retains all stalls and instead stochastically rounds entries moved by rounding to nearest, selecting each such entry in a kernel tile with probability equal to the tile’s ratio of stalled to moved entries, capped at one. Wherever a tile holds no more stalled than moved entries, both arms apply stochastic rounding (shifting entries by at most 1 ULP) to the same expected number of entries, differing only in which entries they modify. On Qwen3.5 9B at 48 sequences, the stalls-only arm shifts budget-hit rate by $-2.4$ points [$-4.4$, $-0.4$] and accuracy by $+2.4$ [0.6, 4.4] (a relative share of $-0.06$ [$-0.12$, $-0.01$] of bf16’s excess), whereas the control retains 1.05 [1.00, 1.10] ($+39.7$ budget-hit points and $-37.6$ accuracy). On Nemotron 3.5 Lightning at 64 sequences, the stalls-only arm retains 0.01 [$-0.07$, 0.09] ($+0.2$ budget-hit points and $-0.7$ accuracy), whereas the control retains 1.09 [1.01, 1.19] ($+23.0$ and $-21.9$). The control exceeds the stalls-only arm by 42.1 budget-hit points [36.4, 47.7] on Qwen3.5 9B and 22.9 [18.2, 27.8] on Lightning, while the stalls-only arm itself matches fp32 on both models.

Table 15 reports per-step state statistics for both arms, collected via kernel counters over the first 128 responses of each block. Under the stalls-only arm, stalled entries make up 15.5% of the state per decode step on Qwen3.5 9B and 28.2% on Lightning, so the arm still rounds most of the state to nearest. Stalls concentrate in the slowest heads: the slowest 10% hold 39.9% of all stalls on 9B and 32.0% on Lightning, with 61.8% and 90.5% of their entries stalling. Because the probability cap binds there, the control stochastically rounds 0.66 entries per stalled entry on 9B and 0.37 on Lightning. A stochastically rounded entry shifts away from its nearest value with probability equal to its ULP distance from that value, averaging 0.17 (9B) and 0.12 (Lightning) for stalled updates versus 0.26 for moved entries. The two arms are therefore closer in the share of entries stored off nearest: 2.69% per step under the stalls-only arm versus 2.88% under the control on 9B, and 3.29% versus 2.57% on Lightning. Within the slowest 10% of heads, the control shifts 0.88 times as many entries off nearest on 9B and 0.51 times as many on Lightning, where it already rounds 86% of moved entries. The control therefore changes about half as many entries in Lightning’s slowest heads, leaving an equal rate of change within those heads untested. Among entries stored off nearest, 53.9% (9B) and 58.1% (Lightning) move nearer to zero under the stalls-only arm, consistent with the inward direction of decay, compared with a nearly symmetric 49.6% and 47.8% under the control.

##### Rounding once per window.

These arms hold an fp32 cache and round stored entries to nearest bf16 every $W$-th decode step per layer and after prefill, matching a store that folds each $W$-step window in fp32. On Qwen3.5 9B, $W=4$ adds 21.7 budget-hit points [17.6, 25.8] and $W=16$ adds 5.6 [3.2, 8.0], which is 16.0 points fewer [12.9, 19.4] and differs from fp16’s 7.2 by $-1.6$ [$-3.8$, 0.7]. Ordered by effective stall-band bits—8 (per-step bf16), 10 ($W=4$), 11 (fp16), and 12 ($W=16$)—the four stores add 37.9, 21.7, 7.2, and 5.6 points, respectively. Neither window meets the accuracy margin. Although Pan et al. (2026) report no AIME loss for bf16 rounded every 16 tokens on the same model (mean of three seeds), their 81,920-token output limit gives delayed responses room to finish.

##### Which heads.

Head masks confine bf16’s skipped decay steps either to the slowest 10% of heads (77 heads) or to the remaining 691 heads on Qwen3.5 9B. These two subsets give 0.80 and 0.41 of the all-head skip, and their sum exceeds it by 9.0 points [4.2, 13.7], as expected near saturation. Among the subsets kept in fp32 in Table 1, the random 10% of heads includes 10 of the 77 slowest, and the weight-only decay band protected by Weng et al. (2026) ($0.57u$ to $4.1u$, with $u=2^{-9}$) covers 174 heads on this model but only 22 of the 77 slowest. Memory-stretching arms scale the log decay of the slowest 10% by $1-l$, where $l$ is each head’s bf16 update-loss share. Controls apply identical factors per layer either to random other heads (averaging two draws in Figure 5 for Qwen3.5 9B) or to heads ranked 10%–20% by $l$. Two additional rows scale the slowest heads by their band-retained decay share weighted by step size, stretching a few heads up to tenfold. Using bf16’s retained-decay factors, this adds 32.8 points on Qwen3.5 9B, accounting for most of bf16’s effect.

##### Stochastic rounding in bf16 without preemption.

On Qwen3.5 9B at 48 sequences, bf16 stochastic rounding changes the budget-hit rate by $-0.8$ points [$-3.1$, 1.4] and accuracy by $+0.4$ [$-1.8$, 2.7], meeting both 3-point and 2-point margins. On Qwen3.8 27B at 20 sequences, bf16 stochastic rounding loses 2.0 accuracy points (its 90% bound misses the 3-point margin by 0.55 points), while its budget-hit rate stays within the margin. Notably, this block’s fp32 reference sits 2.0 points above the main setting’s, where the same store differed from fp32 by $+1.1$ points. Across other models, fp32 references shift by $-1.6$ to $+2.1$ points between loads with no consistent sign. Our store meets both 3-point and 2-point margins in this block.

##### Mamba.

Table 17 reports the corresponding interventions on the two Nemotron models. Skipping only the writes of stalled updates gives 0.80 [0.69, 0.92] of the full skip on Nemotron 3.5 Lightning and 1.22 [1.10, 1.37] on Nemotron 3 Nano 30B, without loops on either. Skipping only decay on Lightning instead drives looping to 27.1%. Of its 1,062 truncated responses, 493 had already closed their thinking (versus 2 of bf16’s 645), degenerating into punctuation runs, repeated single words, and mixed scripts. The interaction (the full effect minus the sum of the separate effects) is $-50.4$ points [$-57.0$, $-43.8$] on Lightning versus $+0.7$ on Qwen3.5 9B, reflecting entries where small writes and decay offset each other. Stalled entries hold 51% of slow-head decay on this model, whereas bf16 loses only 3% net once writes are included. This write-driven effect agrees with Weng et al. (2026), where stochastic rounding confined to the slowest eighth of a Mamba-2 model’s heads removes none of its excess length. Memory-scaling arms on Lightning scale the decay parameter of the slowest 10% by bf16’s band retention (or its inverse), paired with a random-head control. Because lengthening memory with unchanged writes inflates fast-head state norms, a second pair applies the same factors through the step size $\Delta_{t}$, scaling decay and writes jointly. This stabilizes random-head states, dropping the control effect from 34.6 to 2.4 points, and halves slow-head state norms, dropping the slow-head effect from 10.7 to 2.0 points, showing that state magnitude also governs memory-scaling effects on Mamba-2. Falcon-H1R 7B, whose slowest heads write less per step than they decay (Appendix D), splits differently. Against two fp32 runs without preemption, the full skip adds 7.2 budget-hit points [4.9, 9.7] versus 5.5 [3.3, 7.8] for the engine’s default bf16 state, skipping only writes adds 1.7 [$-0.2$, 3.6] (0.23 [$-0.03$, 0.50] of the full skip), and skipping only decay again destabilizes the model, raising looping by 7.0 points. On this model, lost writes account for little of the degradation, and the destabilized decay arm leaves open whether decay accounts for the rest.

Table 14: Interventions without rounding on the Gated DeltaNet models in the blocks without preemption.

|                                                    | Budget-hit rate (%) |            |              | Accuracy (%) |            |                | Tokens | Looping |
| -------------------------------------------------- | ------------------- | ---------- | ------------ | ------------ | ---------- | -------------- | ------ | ------- |
| Store                                              | Value               | Difference |              | Value        | Difference |                | Ratio  | (%)     |
| _Qwen3.5 9B at 48 sequences_                       |                     |            |              |              |            |                |        |         |
| fp32, mean of two runs                             | 40.9                |            |              | 58.1         |            |                |        | 3.5     |
| bf16                                               | 78.8                | **+37.9**  | [32.3, 43.4] | 22.1         | **−36.0**  | [−41.5, −30.4] | 1.16   | 4.2     |
| fp16                                               | 48.1                | **+7.2**   | [4.9, 9.5]   | 51.6         | **−6.5**   | [−8.8, −4.2]   | 1.04   | 4.2     |
| bf16 rounded once per 4 steps                      | 62.6                | **+21.7**  | [17.6, 25.8] | 37.7         | **−20.4**  | [−24.4, −16.5] | 1.10   | 3.1     |
| bf16 rounded once per 16 steps                     | 46.6                | **+5.6**   | [3.2, 8.0]   | 53.3         | **−4.9**   | [−7.2, −2.6]   | 1.03   | 3.6     |
| fp32 skipping updates bf16 leaves unchanged        | 81.1                | **+40.2**  | [34.4, 46.0] | 19.8         | **−38.4**  | [−44.1, −32.6] | 1.17   | 4.1     |
| fp32 skipping only the decay of these updates      | 80.6                | **+39.7**  | [34.1, 45.2] | 20.3         | **−37.9**  | [−43.4, −32.3] | 1.17   | 5.7     |
| fp32 skipping only the writes of these updates     | 40.7                | −0.2       | [−2.2, 1.6]  | 58.6         | +0.4       | [−1.5, 2.5]    | 1.00   | 3.5     |
| fp32 skipping those with writes below 1/8 ULP      | 73.1                | **+32.2**  | [27.1, 37.3] | 28.4         | **−29.7**  | [−34.8, −24.7] | 1.14   | 4.4     |
| fp32 skipping the other stalled updates            | 46.7                | **+5.8**   | [3.3, 8.3]   | 53.1         | **−5.0**   | [−7.4, −2.7]   | 1.03   | 3.6     |
| fp32 skipping updates fp16 leaves unchanged        | 51.6                | **+10.6**  | [7.7, 13.6]  | 47.3         | **−10.8**  | [−13.7, −8.0]  | 1.05   | 3.7     |
| fp32 skipping the decay that bf16 discards         | 83.5                | **+42.6**  | [36.7, 48.4] | 17.4         | **−40.7**  | [−46.6, −34.8] | 1.19   | 8.9     |
| fp32 skipping bf16’s decay, slowest 10% only       | 75.1                | **+34.2**  | [28.9, 39.4] | 26.4         | **−31.7**  | [−36.9, −26.6] | 1.15   | 4.6     |
| fp32 skipping bf16’s decay, other 90% only         | 58.3                | **+17.4**  | [13.8, 21.0] | 41.7         | **−16.4**  | [−19.9, −12.9] | 1.10   | 7.6     |
| fp32 skipping the decay that fp16 discards         | 61.8                | **+20.9**  | [17.2, 24.7] | 38.2         | **−19.9**  | [−23.6, −16.2] | 1.10   | 4.0     |
| Decay exact with writes rounded to bf16            | 43.1                | **+2.1**   | [0.2, 4.1]   | 56.3         | −1.8       | [−3.8, 0.1]    | 1.02   | 6.0     |
| Ours                                               | 40.5                | −0.4       | [−2.7, 1.7]  | 58.7         | +0.6       | [−1.6, 3.0]    | 1.00   | 3.5     |
| bf16 with stochastic rounding                      | 40.1                | −0.8       | [−3.1, 1.4]  | 58.6         | +0.4       | [−1.8, 2.7]    | 1.00   | 4.2     |
| fp16 with stochastic rounding                      | 40.6                | −0.3       | [−2.5, 1.8]  | 58.6         | +0.4       | [−1.7, 2.6]    | 1.00   | 3.3     |
| bf16, only stalled entries rounded stochastically  | 38.6                | −2.4       | [−4.4, −0.4] | 60.5         | +2.4       | [0.6, 4.4]     | 0.98   | 2.9     |
| bf16, other entries rounded stochastically instead | 80.6                | **+39.7**  | [34.0, 45.4] | 20.5         | **−37.6**  | [−43.3, −31.9] | 1.17   | 4.9     |
| fp32, slowest 10% stretched                        | 57.4                | **+16.4**  | [12.7, 20.2] | 43.0         | **−15.2**  | [−18.8, −11.6] | 1.10   | 5.2     |
| fp32, next 10% stretched                           | 48.0                | **+7.1**   | [4.8, 9.6]   | 51.5         | **−6.7**   | [−9.0, −4.5]   | 1.04   | 4.7     |
| fp32, random 10% stretched, first draw             | 44.9                | **+3.9**   | [1.6, 6.3]   | 55.0         | **−3.1**   | [−5.5, −0.9]   | 1.02   | 4.5     |
| fp32, random 10% stretched, second draw            | 45.7                | **+4.7**   | [2.3, 7.3]   | 54.0         | **−4.1**   | [−6.6, −1.7]   | 1.02   | 3.8     |
| fp32, slowest 10% stretched by decay lost to bf16  | 73.7                | **+32.8**  | [27.9, 37.6] | 28.2         | **−29.9**  | [−34.8, −25.1] | 1.15   | 6.0     |
| fp32, slowest 10% stretched by decay lost to fp16  | 55.9                | **+15.0**  | [11.6, 18.4] | 44.7         | **−13.4**  | [−16.7, −10.2] | 1.09   | 4.2     |
| _Qwen3.8 27B at 20 sequences_                      |                     |            |              |              |            |                |        |         |
| fp32, mean of two runs                             | 23.9                |            |              | 83.1         |            |                |        | 1.1     |
| bf16                                               | 31.3                | **+7.4**   | [5.2, 10.0]  | 77.6         | **−5.5**   | [−7.8, −3.3]   | 1.06   | 1.1     |
| fp32 skipping the decay that bf16 discards         | 32.4                | **+8.6**   | [6.0, 11.4]  | 77.7         | **−5.4**   | [−7.5, −3.3]   | 1.08   | 1.8     |
| Ours                                               | 23.8                | −0.1       | [−1.6, 1.4]  | 82.4         | −0.7       | [−2.2, 0.9]    | 1.00   | 1.5     |
| bf16 with stochastic rounding                      | 25.2                | +1.4       | [−0.2, 3.1]  | 81.1         | **−2.0**   | [−3.9, −0.1]   | 1.02   | 1.3     |
| _Qwen3.6 35B-A3B at 48 sequences_                  |                     |            |              |              |            |                |        |         |
| fp32, mean of two runs                             | 45.7                |            |              | 53.8         |            |                |        | 0.8     |
| bf16                                               | 73.7                | **+28.0**  | [23.2, 32.8] | 26.2         | **−27.6**  | [−32.5, −22.8] | 1.10   | 0.8     |
| fp32 skipping updates bf16 leaves unchanged        | 76.6                | **+30.8**  | [25.6, 36.1] | 23.4         | **−30.5**  | [−35.9, −25.2] | 1.11   | 0.6     |
| fp32 skipping only the decay of these updates      | 76.4                | **+30.7**  | [25.4, 36.0] | 23.4         | **−30.4**  | [−35.7, −25.1] | 1.11   | 1.2     |
| fp32 skipping only the writes of these updates     | 50.1                | **+4.4**   | [2.4, 6.4]   | 49.3         | **−4.6**   | [−6.7, −2.5]   | 1.01   | 1.1     |

Table 15: Per-step state statistics for the stalls-only arm and its control over the first 128 responses of each preemption-free block. _Stalled_ and _Off nearest_ are percentages of the state entries in all heads or in the slowest 10%. _Of all stalls_ is the share of total stalls held by the slowest 10%. _Rounded_ counts stochastically rounded entries per stalled entry. _Nearer zero_ is the percentage of off-nearest entries moving toward zero.

|                        |             | All heads |             |             |             | Slowest 10% of heads |               |             |             |
| ---------------------- | ----------- | --------- | ----------- | ----------- | ----------- | -------------------- | ------------- | ----------- | ----------- |
| Model                  | Arm         | Stalled   | Rounded     | Off nearest | Nearer zero | Stalled              | Of all stalls | Rounded     | Off nearest |
|                        |             | (%)       | (per stall) | (%)         | (%)         | (%)                  | (%)           | (per stall) | (%)         |
| Qwen3.5 9B             | Stalls only | 15.5      | 1.00        | 2.69        | 53.9        | 61.8                 | 39.9          | 1.00        | 8.44        |
|                        | Control     | 17.0      | 0.66        | 2.88        | 49.6        | 65.0                 | 38.3          | 0.44        | 7.46        |
| Nemotron 3.5 Lightning | Stalls only | 28.2      | 1.00        | 3.29        | 58.1        | 90.5                 | 32.0          | 1.00        | 4.67        |
|                        | Control     | 26.9      | 0.37        | 2.57        | 47.8        | 88.7                 | 32.9          | 0.10        | 2.40        |

Table 16: Memory changed without rounding in the main setting.

|                                    | Budget-hit rate (%) |            |               | Accuracy (%) |            |                | Tokens |
| ---------------------------------- | ------------------- | ---------- | ------------- | ------------ | ---------- | -------------- | ------ |
| Store                              | Value               | Difference |               | Value        | Difference |                | Ratio  |
| _Qwen3.5 9B, the positive control_ |                     |            |               |              |            |                |        |
| fp32, mean of two runs             | 41.0                |            |               | 58.3         |            |                |        |
| bf16                               | 62.3                | **+21.4**  | [17.1, 25.7]  | 38.5         | **−19.8**  | [−24.1, −15.6] | 1.10   |
| fp32, slowest 10% stretched        | 60.0                | **+19.1**  | [15.5, 22.7]  | 40.8         | **−17.4**  | [−21.0, −14.1] | 1.10   |
| fp32, slowest 10% shortened        | 30.2                | −10.7      | [−13.3, −8.2] | 65.8         | +7.5       | [5.1, 9.8]     | 0.87   |
| _Qwen3.8 27B_                      |                     |            |               |              |            |                |        |
| fp32, mean of two runs             | 25.0                |            |               | 81.1         |            |                |        |
| bf16                               | 29.2                | **+4.2**   | [2.6, 6.0]    | 78.5         | **−2.6**   | [−4.6, −0.8]   | 1.04   |
| fp32, slowest 10% stretched        | 31.1                | **+6.1**   | [4.0, 8.3]    | 79.8         | −1.3       | [−3.1, 0.5]    | 1.07   |
| fp32, random 10% stretched         | 24.7                | −0.4       | [−2.3, 1.4]   | 81.5         | +0.4       | [−1.6, 2.5]    | 0.98   |
| fp32, slowest 10% shortened        | 18.1                | −6.9       | [−9.5, −4.5]  | 84.2         | +3.0       | [1.0, 5.2]     | 0.90   |

Table 17: Interventions without rounding on the Mamba-2 models.

|                                                         | Budget-hit rate (%) |            |              | Accuracy (%) |            |                | Tokens | Looping |
| ------------------------------------------------------- | ------------------- | ---------- | ------------ | ------------ | ---------- | -------------- | ------ | ------- |
| Store                                                   | Value               | Difference |              | Value        | Difference |                | Ratio  | (%)     |
| _Nemotron 3.5 Lightning at 64 sequences_                |                     |            |              |              |            |                |        |         |
| fp32, mean of two runs                                  | 31.6                |            |              | 66.3         |            |                |        | 0.1     |
| bf16                                                    | 52.7                | **+21.1**  | [16.8, 25.5] | 46.7         | **−19.6**  | [−23.9, −15.4] | 1.15   | 0.0     |
| fp32 skipping updates bf16 leaves unchanged             | 54.8                | **+23.2**  | [18.6, 27.9] | 44.7         | **−21.7**  | [−26.3, −17.2] | 1.17   | 0.0     |
| fp32 skipping only the decay of these updates           | 86.8                | **+55.1**  | [48.7, 61.4] | 9.2          | **−57.2**  | [−63.3, −50.9] | 1.53   | 27.1    |
| fp32 skipping only the writes of these updates          | 50.1                | **+18.5**  | [14.7, 22.4] | 47.4         | **−19.0**  | [−23.0, −15.1] | 1.08   | 0.1     |
| fp32 skipping the decay that bf16 discards              | 71.2                | **+39.5**  | [32.8, 46.1] | 14.3         | **−52.0**  | [−58.1, −45.8] | 1.44   | 18.6    |
| Decay exact with writes rounded to bf16                 | 45.5                | **+13.9**  | [10.6, 17.4] | 53.3         | **−13.1**  | [−16.6, −9.7]  | 1.04   | 0.3     |
| bf16 with stochastic rounding                           | 32.8                | +1.1       | [−0.6, 3.0]  | 66.0         | −0.3       | [−2.0, 1.3]    | 1.01   | 0.1     |
| bf16, only stalled entries rounded stochastically       | 31.8                | +0.2       | [−1.5, 1.9]  | 65.6         | −0.7       | [−2.4, 0.9]    | 1.01   | 0.1     |
| bf16, other entries rounded stochastically instead      | 54.7                | **+23.0**  | [18.6, 27.8] | 44.4         | **−21.9**  | [−26.6, −17.5] | 1.16   | 0.0     |
| fp32, slowest 10% with a longer memory                  | 42.3                | **+10.7**  | [8.0, 13.6]  | 56.9         | **−9.5**   | [−12.2, −6.9]  | 1.10   | 0.2     |
| fp32, slowest 10% with a shorter memory                 | 31.9                | +0.2       | [−1.5, 2.0]  | 65.9         | −0.4       | [−2.1, 1.3]    | 0.96   | 0.0     |
| fp32, slowest 10% with a longer memory, smaller states  | 33.6                | **+2.0**   | [0.3, 3.7]   | 65.8         | −0.6       | [−2.2, 1.1]    | 1.00   | 0.0     |
| fp32, random 10% with a longer memory                   | 66.2                | **+34.6**  | [27.5, 41.6] | 22.5         | **−43.9**  | [−49.6, −38.2] | 1.42   | 1.1     |
| fp32, random 10% with a longer memory, state norms kept | 34.0                | **+2.4**   | [0.7, 4.2]   | 64.2         | **−2.1**   | [−3.8, −0.5]   | 1.02   | 0.2     |
| _Nemotron 3 Nano 30B at 64 sequences_                   |                     |            |              |              |            |                |        |         |
| fp32, mean of two runs                                  | 32.6                |            |              | 70.9         |            |                |        | 0.0     |
| bf16                                                    | 50.8                | **+18.2**  | [14.1, 22.3] | 56.8         | **−14.1**  | [−17.8, −10.7] | 1.14   | 0.0     |
| fp32 skipping updates bf16 leaves unchanged             | 53.9                | **+21.3**  | [16.8, 26.0] | 56.0         | **−14.9**  | [−18.5, −11.6] | 1.16   | 0.0     |
| fp32 skipping only the writes of these updates          | 58.7                | **+26.0**  | [21.0, 31.4] | 49.9         | **−21.0**  | [−25.4, −16.6] | 1.17   | 0.0     |

## Appendix F Without preemption

Table 18 compares bf16’s excess budget hits in the main setting against preemption-free runs across seven models on the competition problems. Jamba Reasoning 3B is omitted because its cache already holds every request in the main setting. Main-setting runs did not record preemption counts, but a diagnostic run of Qwen3.6 35B-A3B on AIME 2024 and 2025 at 512 sequences preempted 359 of 480 fp32 responses (993 preemptions in all) and 372 of 480 bf16 responses (965), against none at 48 sequences.

Because those two blocks differ in concurrency as well as preemption, Table 19 isolates rebuilds at fixed load (Qwen3.5 9B, 48 sequences). Each response is preempted through vLLM’s own mechanism every $R$ generated tokens and recomputed from its prompt and generated prefix. At $R=16{,}384$ (0.9 rebuilds per response on average), bf16’s excess budget hits fall from 37.9 to 8.5 points. At $R=4{,}096$, they drop further to 1.9 points (6.6 fewer [3.5, 9.8]). An fp32 state rebuilt every 4,096 tokens remains at its reference even though resumption resets the random stream, confirming that rebuilds act by erasing accumulated rounding error. On Nemotron 3.5 Lightning at 64 sequences, a rebuild every 4,096 tokens removes 81% [72, 90] of bf16’s excess budget hits while rebuilding fp32 at the same interval leaves it at its reference, so the masking holds on Mamba-2 as well. Removing roughly three-quarters of bf16’s damage with a single midpoint rebuild demonstrates that the failure accumulates over more than 16K tokens of uninterrupted rounding. Pan et al. (2026) likewise note that recomputing preempted requests restores exact state, so they cap concurrency to prevent preemption.

Table 20 evaluates the three models that vLLM serves in bf16 by default without preemption, against load-matched fp32 runs. Default bf16 loses accuracy on all three, while bf16 stochastic rounding matches fp32 on each. Because Jamba Reasoning 3B runs quickly, every store runs across three seed sets (averaging 24 responses per problem). Skipping bf16-discarded decay hurts Jamba more than default bf16, producing garbled text and loops in a third of responses, as observed on Nemotron 3.5 Lightning. Repeating Jamba on vLLM 0.34.0 shows the default degradation unchanged, as accuracy falls from 17.3% under fp32 to 6.9% under the default bf16 state, a loss of 10.4 points [7.1, 13.8] against 10.7 [7.5, 14.0] in vLLM 0.30. The same release still defaults to bf16 in every recurrent layer for Qwen3-Next 80B-A3B and Falcon-H1R 7B, whereas OLMo Hybrid Think 7B fails to load. On Falcon-H1R 7B rerun under vLLM 0.34.0 in the main setting (256 sequences, with preemption as in vLLM 0.30), the default bf16 state adds 6.3 budget-hit points [4.0, 8.7] and costs 3.4 accuracy points [1.1, 6.0] relative to the mean of two fp32 runs, compared with 3.9 and 5.3 in vLLM 0.30. Its two fp32 runs achieve 76.5% and 77.6% accuracy, versus 77.6% in vLLM 0.30.

Table 18: Budget hits that bf16 adds when the engine preempts requests and when it preempts none. Each model answers the same problems in the main setting and with few enough concurrent sequences that every request fits in cache. Gray brackets give 95% bootstrap intervals over problems. Bold marks a difference whose interval excludes zero.

|                        | Budget hits added by bf16 |               |            |              |
| ---------------------- | ------------------------- | ------------- | ---------- | ------------ |
| Model                  | Preempted                 | Not preempted | Difference |              |
| Qwen3.5 9B             | +21.4                     | +37.9         | **+16.5**  | [12.1, 21.2] |
| Qwen3.8 27B            | +4.2                      | +7.4          | **+3.2**   | [0.9, 5.8]   |
| Qwen3.6 35B-A3B        | +19.6                     | +28.0         | **+8.4**   | [5.1, 11.8]  |
| Qwen3-Next 80B-A3B     | +5.5                      | +7.6          | +2.1       | [−0.3, 4.5]  |
| Nemotron 3.5 Lightning | +19.2                     | +21.1         | +1.9       | [−0.9, 4.5]  |
| Nemotron 3 Nano 30B    | +14.7                     | +18.2         | **+3.5**   | [0.9, 6.2]   |
| Falcon-H1R 7B          | +3.9                      | +5.5          | +1.6       | [−1.1, 4.3]  |

Table 19: Rebuilds forced by the engine at a fixed load on Qwen3.5 9B and Nemotron 3.5 Lightning. Each response is preempted and rebuilt from its tokens whenever it has generated the given number of tokens since its last rebuild.

|                                          | Rebuilds     | Budget-hit rate (%) |            |              | Accuracy (%) |            |                | Tokens |
| ---------------------------------------- | ------------ | ------------------- | ---------- | ------------ | ------------ | ---------- | -------------- | ------ |
| Store                                    | per response | Value               | Difference |              | Value        | Difference |                | Ratio  |
| _Qwen3.5 9B at 48 sequences_             |              |                     |            |              |              |            |                |        |
| fp32, mean of two runs                   | 0            | 40.9                |            |              | 58.1         |            |                |        |
| fp32 rebuilt every 4,096 tokens          | 5.5          | 41.7                | +0.7       | [−1.4, 2.9]  | 57.0         | −1.1       | [−3.3, 1.1]    | 1.00   |
| bf16                                     | 0            | 78.8                | **+37.9**  | [32.3, 43.4] | 22.1         | **−36.0**  | [−41.5, −30.4] | 1.16   |
| bf16 rebuilt every 16,384 tokens         | 0.9          | 49.4                | **+8.5**   | [5.6, 11.5]  | 50.2         | **−7.9**   | [−10.7, −5.1]  | 1.07   |
| bf16 rebuilt every 4,096 tokens          | 5.7          | 42.8                | +1.9       | [−0.4, 4.2]  | 56.5         | −1.7       | [−4.0, 0.6]    | 1.02   |
| _Nemotron 3.5 Lightning at 64 sequences_ |              |                     |            |              |              |            |                |        |
| fp32, mean of two runs                   | 0            | 31.6                |            |              | 66.3         |            |                |        |
| fp32 rebuilt every 4,096 tokens          | 4.1          | 31.3                | −0.3       | [−2.1, 1.5]  | 67.2         | +0.9       | [−0.8, 2.6]    | 1.00   |
| bf16                                     | 0            | 52.7                | **+21.1**  | [16.8, 25.5] | 46.7         | **−19.6**  | [−23.9, −15.4] | 1.15   |
| bf16 rebuilt every 4,096 tokens          | 4.3          | 35.5                | **+3.9**   | [2.0, 6.1]   | 63.3         | **−3.0**   | [−4.9, −1.2]   | 1.05   |

Table 20: Models that vLLM serves with a bf16 state by default in runs without preemption.

|                                                                 | Budget-hit rate (%) |            |              | Accuracy (%) |            |                | Tokens | Looping |
| --------------------------------------------------------------- | ------------------- | ---------- | ------------ | ------------ | ---------- | -------------- | ------ | ------- |
| Store                                                           | Value               | Difference |              | Value        | Difference |                | Ratio  | (%)     |
| _Qwen3-Next 80B-A3B at 13 sequences_                            |                     |            |              |              |            |                |        |         |
| fp32, mean of two runs                                          | 18.3                |            |              | 74.2         |            |                |        | 0.1     |
| bf16 (the engine’s default)                                     | 25.9                | **+7.6**   | [5.2, 10.3]  | 70.5         | **−3.7**   | [−5.8, −1.8]   | 1.10   | 0.2     |
| bf16 with stochastic rounding                                   | 18.5                | +0.3       | [−1.8, 2.2]  | 74.1         | −0.1       | [−1.8, 1.5]    | 1.00   | 0.2     |
| Ours                                                            | 18.3                | +0.0       | [−1.5, 1.6]  | 75.2         | +0.9       | [−0.5, 2.5]    | 1.00   | 0.2     |
| _Falcon-H1R 7B at 32 sequences_                                 |                     |            |              |              |            |                |        |         |
| fp32, mean of two runs                                          | 23.0                |            |              | 76.1         |            |                |        | 0.4     |
| bf16 (the engine’s default)                                     | 28.5                | **+5.5**   | [3.3, 7.8]   | 70.8         | **−5.2**   | [−7.4, −3.2]   | 1.04   | 0.2     |
| bf16 with stochastic rounding                                   | 23.9                | +0.9       | [−0.9, 2.8]  | 75.1         | −1.0       | [−2.9, 0.9]    | 1.01   | 0.3     |
| _Jamba Reasoning 3B at 256 sequences, three seeds per response_ |                     |            |              |              |            |                |        |         |
| fp32, mean of three runs                                        | 0.0                 |            |              | 17.4         |            |                |        | 0.1     |
| bf16 (the engine’s default)                                     | 2.6                 | **+2.6**   | [1.8, 3.6]   | 6.7          | **−10.7**  | [−14.0, −7.5]  | 2.36   | 3.1     |
| bf16 with stochastic rounding                                   | 0.0                 | +0.0       | [0.0, 0.1]   | 17.2         | −0.2       | [−1.4, 1.1]    | 1.00   | 0.1     |
| fp32 skipping the decay that bf16 discards                      | 14.2                | **+14.2**  | [12.3, 16.2] | 3.0          | **−14.4**  | [−18.3, −10.5] | 3.30   | 30.6    |

## Appendix G A larger budget

Two extended-budget blocks evaluate Qwen3.5 9B and Qwen3.6 35B-A3B on the competition problems with 65,536 new tokens and four responses per problem at 24 sequences (no preemption). A response counts as solved within a smaller budget if it terminates inside that budget with a correct answer (Table 21). On Qwen3.5 9B, 199 of the 482 bf16 responses exceeding 32K tokens finish within 64K (192 of them correctly), while 46% of bf16 responses are still generating at 64K versus 17% for fp32. On Qwen3.6 35B-A3B, most long bf16 responses finish within 64K, reaching the accuracy fp32 achieves around 41K tokens. Shortening the memory of the slowest 10% of heads leaves accuracy 0.7 points below fp32 while using 15% fewer tokens. At this 64K budget, our store misses the margin on Qwen3.6 35B-A3B, trailing fp32 by 1.7 accuracy points (mostly among responses terminating beyond 56K tokens). Stochastic rounding in fp16 meets the margin, although the two stores do not differ significantly.

Table 21: A budget of 64K tokens on two models without preemption. Its first block gives the numbers of Figure 4b. At 64K, 16 of 612 bf16 responses on 9B received credit for a correct boxed answer despite being cut off. Scoring all truncated responses as incorrect widens the 9B accuracy gap from 18.7 to 20.9 points.

|                               | Correct within the budget (%) |      |      |      |      | At 64K     | Accuracy at 64K |                | Tokens | GPU s per |
| ----------------------------- | ----------------------------- | ---- | ---- | ---- | ---- | ---------- | --------------- | -------------- | ------ | --------- |
| Store                         | 16K                           | 32K  | 48K  | 56K  | 64K  | capped (%) | Difference      |                | ratio  | correct   |
| _Qwen3.5 9B_                  |                               |      |      |      |      |            |                 |                |        |           |
| fp32, mean of two runs        | 16.4                          | 57.2 | 71.0 | 72.8 | 73.9 | 17.2       |                 |                |        | 46.2      |
| bf16                          | 8.0                           | 21.2 | 42.2 | 49.2 | 55.2 | 46.2       | **−18.7**       | [−23.0, −14.5] | 1.46   | 98.3      |
| _Qwen3.6 35B-A3B_             |                               |      |      |      |      |            |                 |                |        |           |
| fp32, mean of two runs        | 7.8                           | 54.0 | 79.2 | 83.3 | 86.2 | 9.4        |                 |                |        | 34.3      |
| bf16                          | 4.1                           | 25.5 | 55.9 | 66.3 | 72.7 | 26.5       | **−13.5**       | [−17.3, −9.9]  | 1.31   | 54.9      |
| Ours                          | 8.3                           | 53.4 | 78.4 | 82.4 | 84.5 | 12.4       | −1.7            | [−4.4, 0.9]    | 1.01   | 34.4      |
| fp16 with stochastic rounding | 8.2                           | 54.7 | 78.4 | 83.3 | 85.8 | 10.1       | −0.4            | [−2.5, 1.6]    | 1.01   | 33.6      |
| fp32, slowest 10% shortened   | 19.4                          | 69.6 | 80.9 | 84.0 | 85.5 | 7.0        | −0.7            | [−3.6, 2.0]    | 0.85   | 29.0      |

## Appendix H Beyond the main setting

##### LiveCodeBench.

We evaluate all five core models on LiveCodeBench releases v5 and v6 (342 problems from September 2024 to April 2025), generating two responses per problem and scoring each program in an official network-free sandbox (Table 22). Pooled across the five models, pass-rate losses relative to fp32 are 0.1 points for bf16 stochastic rounding, 0.5 for our store, and 1.3 for fp16 stochastic rounding, all within the margin and statistically indistinguishable from one another. Relative to round-to-nearest bf16, stochastic rounding at the same width gains 5.8 points [4.6, 7.1]. The largest single-model loss among these three stores is 2.6 points for fp16 stochastic rounding on Qwen3.8 27B. We also evaluate Nemotron 3.5 Lightning on the same problems at 64 sequences without preemption. There, bf16 lowers the pass rate by 12.6 points [9.9, 15.4] and adds 13.6 budget-hit points [10.7, 16.5], whereas bf16 stochastic rounding matches fp32 ($-0.4$ [$-2.6$, 1.8] in pass rate and $+0.4$ [$-1.6$, 2.6] in budget-hit rate). In one fp32 run, every truncated response produces no code and fails, while 93.6% of finished responses pass, showing that pass rate directly tracks budget-hit rate on this model.

##### MATH-500 and general-task sampling.

On MATH-500, we evaluate Qwen3.5 9B and Qwen3.6 35B-A3B with two responses per problem at a 16K budget, toggling thinking on and off via the chat template under identical sampling (Table 23). Table 24 reports the competition benchmark under the general-task thinking sampling recommended by the model cards. Under these settings, our store meets the margins on Qwen3.6 35B-A3B but misses the accuracy margin on Qwen3.8 27B by 0.02 points.

##### Kimi Linear 48B-A3B.

We also evaluate Kimi Linear 48B-A3B (Zhang et al., 2025), whose recurrent layers maintain one decay per key channel, on the competition problems at 64 sequences, emulating a bf16 state on vLLM 0.30’s fp32 cache. Here, 53% of fp32 responses already hit the budget, mostly in loops. Emulated bf16 adds 1.1 budget-hit points [$-1.6$, 3.7] and shifts accuracy by $-1.7$ points [$-4.0$, 0.6], showing no measurable degradation on this task. To verify that fp32 looping does not mask a bf16 loss, we restrict evaluation to problems where one fp32 run finishes at least six of its eight responses and compare bf16 against the other fp32 run (avoiding regression to the mean). Across both choices of reference run, bf16 changes accuracy by $-2.0$ points [$-6.7$, 2.9] and $-3.4$ [$-8.4$, 1.9], confirming no measurable loss.

Table 22: LiveCodeBench on the five core models and on Nemotron 3.5 Lightning.

|                                                             | Pass rate (%) |            |               | Budget-hit rate (%) |            |              | Tokens |
| ----------------------------------------------------------- | ------------- | ---------- | ------------- | ------------------- | ---------- | ------------ | ------ |
| Store                                                       | Value         | Difference |               | Value               | Difference |              | Ratio  |
| _Qwen3.5 4B_                                                |               |            |               |                     |            |              |        |
| fp32, mean of two runs                                      | 40.9          |            |               | 54.2                |            |              |        |
| bf16                                                        | 32.9          | **−8.0**   | [−10.7, −5.5] | 63.3                | **+9.1**   | [6.2, 11.9]  | 1.06   |
| bf16 with stochastic rounding                               | 39.5          | −1.5       | [−3.7, 0.7]   | 55.4                | +1.2       | [−1.2, 3.6]  | 1.00   |
| Ours                                                        | 40.4          | −0.6       | [−3.1, 1.8]   | 55.7                | +1.5       | [−1.2, 4.2]  | 1.00   |
| fp16 with stochastic rounding                               | 38.9          | −2.0       | [−4.5, 0.4]   | 55.4                | +1.2       | [−1.5, 3.8]  | 1.00   |
| _Qwen3.5 9B_                                                |               |            |               |                     |            |              |        |
| fp32, mean of two runs                                      | 48.9          |            |               | 47.9                |            |              |        |
| bf16                                                        | 36.8          | **−12.1**  | [−15.1, −9.1] | 61.5                | **+13.7**  | [10.5, 16.8] | 1.07   |
| bf16 with stochastic rounding                               | 47.5          | −1.4       | [−4.2, 1.5]   | 48.4                | +0.5       | [−2.3, 3.4]  | 1.00   |
| Ours                                                        | 48.7          | −0.2       | [−2.9, 2.5]   | 47.4                | −0.5       | [−3.4, 2.3]  | 0.99   |
| fp16 with stochastic rounding                               | 46.6          | −2.3       | [−4.7, 0.2]   | 48.0                | +0.1       | [−2.7, 2.7]  | 1.00   |
| _Qwen3.8 27B_                                               |               |            |               |                     |            |              |        |
| fp32, mean of two runs                                      | 64.8          |            |               | 29.8                |            |              |        |
| bf16                                                        | 61.5          | **−3.3**   | [−5.6, −1.0]  | 33.3                | **+3.5**   | [1.2, 5.8]   | 1.04   |
| bf16 with stochastic rounding                               | 64.0          | −0.8       | [−2.7, 1.2]   | 30.4                | +0.6       | [−1.3, 2.5]  | 1.00   |
| Ours                                                        | 64.0          | −0.8       | [−2.8, 1.2]   | 30.8                | +1.0       | [−0.9, 2.9]  | 1.00   |
| fp16 with stochastic rounding                               | 62.3          | **−2.6**   | [−4.6, −0.6]  | 31.1                | +1.3       | [−0.6, 3.4]  | 1.00   |
| _Qwen3.6 35B-A3B_                                           |               |            |               |                     |            |              |        |
| fp32, mean of two runs                                      | 51.9          |            |               | 43.6                |            |              |        |
| bf16                                                        | 45.3          | **−6.6**   | [−9.4, −3.8]  | 50.9                | **+7.3**   | [4.5, 10.3]  | 1.03   |
| bf16 with stochastic rounding                               | 54.2          | +2.3       | [−0.1, 4.7]   | 42.8                | −0.7       | [−3.1, 1.7]  | 0.99   |
| Ours                                                        | 51.3          | −0.6       | [−2.9, 1.7]   | 45.0                | +1.5       | [−0.8, 3.9]  | 1.01   |
| fp16 with stochastic rounding                               | 52.5          | +0.6       | [−1.8, 2.9]   | 43.3                | −0.3       | [−2.7, 2.3]  | 1.00   |
| _Qwen3-Next 80B-A3B_                                        |               |            |               |                     |            |              |        |
| fp32, mean of two runs                                      | 68.9          |            |               | 16.3                |            |              |        |
| bf16                                                        | 69.0          | +0.1       | [−1.9, 2.0]   | 18.9                | **+2.6**   | [0.7, 4.5]   | 1.04   |
| bf16 with stochastic rounding                               | 69.6          | +0.7       | [−1.3, 2.9]   | 17.1                | +0.8       | [−1.2, 2.9]  | 1.00   |
| Ours                                                        | 68.6          | −0.3       | [−2.2, 1.6]   | 16.7                | +0.4       | [−1.5, 2.2]  | 1.00   |
| fp16 with stochastic rounding                               | 68.4          | −0.4       | [−2.6, 1.7]   | 18.0                | +1.7       | [−0.3, 3.6]  | 1.00   |
| _Pooled over the five models_                               |               |            |               |                     |            |              |        |
| bf16 with stochastic rounding against fp32                  |               | −0.1       | [−1.1, 0.9]   |                     | +0.5       | [−0.6, 1.5]  |        |
| Ours against fp32                                           |               | −0.5       | [−1.5, 0.5]   |                     | +0.8       | [−0.3, 1.8]  |        |
| fp16 with stochastic rounding against fp32                  |               | **−1.3**   | [−2.4, −0.3]  |                     | +0.8       | [−0.3, 1.8]  |        |
| Ours against fp16 with stochastic rounding                  |               | +0.8       | [−0.4, 2.1]   |                     | −0.0       | [−1.2, 1.2]  |        |
| _Nemotron 3.5 Lightning at 64 sequences without preemption_ |               |            |               |                     |            |              |        |
| fp32, mean of two runs                                      | 56.8          |            |               | 39.5                |            |              |        |
| bf16                                                        | 44.2          | **−12.6**  | [−15.4, −9.9] | 53.1                | **+13.6**  | [10.7, 16.5] | 1.08   |
| bf16 with stochastic rounding                               | 56.4          | −0.4       | [−2.6, 1.8]   | 39.9                | +0.4       | [−1.6, 2.6]  | 1.00   |

Table 23: MATH-500 with thinking on and off.

|                   | Budget-hit rate (%) |      |            |             | Accuracy (%) |      |            |               |
| ----------------- | ------------------- | ---- | ---------- | ----------- | ------------ | ---- | ---------- | ------------- |
| Thinking          | fp32                | bf16 | Difference |             | fp32         | bf16 | Difference |               |
| _Qwen3.5 9B_      |                     |      |            |             |              |      |            |               |
| On                | 27.4                | 39.8 | **+12.4**  | [9.3, 15.6] | 77.7         | 70.1 | **−7.6**   | [−10.2, −5.0] |
| Off               | 4.2                 | 4.0  | −0.2       | [−1.5, 1.1] | 94.8         | 95.3 | +0.5       | [−0.8, 1.8]   |
| _Qwen3.6 35B-A3B_ |                     |      |            |             |              |      |            |               |
| On                | 23.5                | 29.1 | **+5.6**   | [3.6, 7.6]  | 76.2         | 70.7 | **−5.5**   | [−7.5, −3.5]  |
| Off               | 0.0                 | 0.0  | 0.0        | [0.0, 0.0]  | 97.9         | 98.6 | +0.7       | [0.0, 1.5]    |

Table 24: Competition problems under the sampling that the model cards recommend.

|                                                               | Accuracy (%) |            |                | Budget-hit rate (%) |            |              | Tokens |
| ------------------------------------------------------------- | ------------ | ---------- | -------------- | ------------------- | ---------- | ------------ | ------ |
| Store                                                         | Value        | Difference |                | Value               | Difference |              | Ratio  |
| _Qwen3.6 35B-A3B at temperature 1.0 and presence penalty 1.5_ |              |            |                |                     |            |              |        |
| fp32, mean of two runs                                        | 57.9         |            |                | 41.7                |            |              |        |
| bf16                                                          | 39.6         | **−18.3**  | [−22.0, −14.6] | 60.0                | **+18.3**  | [14.7, 22.0] | 1.07   |
| Ours                                                          | 57.8         | −0.1       | [−2.1, 1.7]    | 41.6                | −0.1       | [−2.0, 1.9]  | 1.00   |
| _Qwen3.8 27B at temperature 1.0_                              |              |            |                |                     |            |              |        |
| fp32, mean of two runs                                        | 81.0         |            |                | 27.7                |            |              |        |
| bf16                                                          | 77.0         | **−4.0**   | [−5.6, −2.5]   | 34.0                | **+6.2**   | [4.2, 8.4]   | 1.05   |
| Ours                                                          | 79.4         | −1.6       | [−3.3, 0.1]    | 29.2                | +1.4       | [−0.1, 3.0]  | 1.00   |

## Appendix I NVIDIA’s recipe on Nemotron 3.5 Lightning

The Nemotron 3.5 Lightning model card recommends serving its recurrent state in fp16 with stochastic rounding via FlashInfer, which we refer to as _NVIDIA’s recipe_. On GPUs lacking hardware stochastic rounding, FlashInfer rounds in software, but releases up to 0.7.3 flush all values below $2^{-14}$ to zero. FlashInfer developers subsequently measured this flush on Nemotron 3 Nano Omni, where roughly 10% of responses hit the token limit versus 0.5% for fp32 (FlashInfer pull request 8091), and removed it in release 0.7.4 (pull request 6114), which vLLM releases through 0.34.0 do not yet pin. Unless noted otherwise, our experiments evaluate the pinned release. Table 25 separates rounding from backend. Plain fp16 performs identically across vLLM and FlashInfer, ruling out the backend itself as the cause. With subnormals flushed, stochastic rounding performs no better than rounding to nearest, whereas our implementation preserves fp16 subnormals and matches fp32. NVIDIA’s recipe matches fp32 once the flush is removed. Replacing only the pinned FlashInfer release with release 0.7.4 puts the recipe 0.9 accuracy points above fp32 [$-1.2$, 3.1] with 0.2 more budget-hit points [$-1.9$, 2.3], reducing the pinned recipe’s budget-hit rate by 6.5 points [3.7, 9.5]. Tested directly on updates below $2^{-14}$, the pinned kernel flushes every value to zero across all 64 draws, whereas the 0.7.4 kernel flushes none and preserves their values without bias.

Table 25: NVIDIA’s recipe and subnormal flushing on Nemotron 3.5 Lightning. FlashInfer refers to release 0.6.18 except in the last row.

|                                                               |                  | Accuracy (%) |            |               | Budget-hit rate (%) |            |             |
| ------------------------------------------------------------- | ---------------- | ------------ | ---------- | ------------- | ------------------- | ---------- | ----------- |
| Store                                                         | Kernel           | Value        | Difference |               | Value               | Difference |             |
| fp32, mean of two runs                                        | vLLM             | 65.8         |            |               | 31.9                |            |             |
| fp16                                                          | vLLM             | 58.9         | **−6.9**   | [−9.4, −4.5]  | 39.8                | **+7.9**   | [5.5, 10.4] |
| fp16                                                          | FlashInfer       | 59.0         | **−6.8**   | [−9.3, −4.5]  | 40.0                | **+8.2**   | [5.8, 10.7] |
| fp16 with stochastic rounding                                 | vLLM             | 66.3         | +0.6       | [−1.3, 2.4]   | 31.8                | −0.1       | [−1.9, 1.7] |
| NVIDIA’s recipe                                               | FlashInfer       | 59.4         | **−6.4**   | [−8.9, −4.0]  | 38.6                | **+6.7**   | [4.4, 9.2]  |
| fp16 with stochastic rounding, values below $2^{-14}$ flushed | vLLM             | 58.3         | **−7.4**   | [−10.4, −4.7] | 39.5                | **+7.7**   | [5.0, 10.6] |
| NVIDIA’s recipe                                               | FlashInfer 0.7.4 | 66.7         | +0.9       | [−1.2, 3.1]   | 32.1                | +0.2       | [−1.9, 2.3] |

## Appendix J Cost

Table 2 summarizes store efficiency relative to bf16, and Tables 26 through 29 provide full breakdowns. Decode throughput (Tables 26 and 27) is measured on 256-token prompts forced to target generation lengths using greedy decoding and CUDA graphs within a single session per model. The fp32 numbers come from a separate later session and are normalized against the first session’s bf16 baseline. A third session on Qwen3.5 9B, Qwen3.6 35B-A3B, and Nemotron 3.5 Lightning ran every store in forward and then reverse order at the two smaller grid points, adding bf16 with stochastic rounding and Lightning’s fp32 (each normalized to that session’s bf16). It reproduced every ratio of the earlier sessions within 0.004. On Qwen3-Next 80B-A3B, plain fp16 was measured in a diagnostic session alternating with bf16. Its 32-sequence gap matches that of our store, placing the overhead in the fp16 cache path rather than our kernel. Table 28 reports the maximum concurrent requests held in cache at the competition context length (as reported by the engine), and Table 29 reports GPU seconds per correct response, computed as wall-clock time divided by correct responses. In the cache-saturated main setting with preemption, bf16 and fp16 stochastic rounding yield 7% to 17% more correct answers per GPU hour than fp32 on seven models, and our store yields 8% to 14% across the five Qwen models. On OLMo Hybrid Think 7B, our store and fp32 cost the same (45.1 versus 45.3 seconds). Because each store ran in a separate session without the alternation of the throughput benchmarks, and the two fp32 runs per model differ by 0.1% to 6.6% on this metric (largest on Nemotron 3.5 Lightning), the gains on the two Nemotron models are the least certain. Without preemption at 24 or 48 sequences, the gap narrows: fp32 costs the same as these stores on Qwen3.6 35B-A3B at 64K and 7% more on Qwen3.5 9B at 32K.

Table 26: Decode throughput on the core models. SR denotes stochastic rounding.

|                    |                           | bf16       | Relative to bf16 |       |         |         |       |
| ------------------ | ------------------------- | ---------- | ---------------- | ----- | ------- | ------- | ----- |
| Model              | Sequences $\times$ tokens | (tokens/s) | fp32             | fp16  | bf16 SR | fp16 SR | Ours  |
| Qwen3.5 4B         | 32$\times$2K              | 3,806      | 0.908            | –     | –       | 0.994   | 1.000 |
|                    | 128$\times$8K             | 5,717      | 0.834            | –     | –       | 1.003   | 1.002 |
|                    | 512$\times$1K             | 11,649     | 0.712            | –     | –       | 0.985   | 0.995 |
| Qwen3.5 9B         | 32$\times$2K              | 2,434      | 0.943            | –     | 0.994   | 0.992   | 0.997 |
|                    | 128$\times$8K             | 4,723      | 0.860            | –     | 0.998   | 0.995   | 0.996 |
|                    | 512$\times$1K             | 8,643      | 0.781            | –     | –       | 0.981   | 0.997 |
| Qwen3.8 27B        | 32$\times$2K              | 1,310      | 0.898            | –     | –       | 0.995   | 1.002 |
|                    | 128$\times$8K             | 1,807      | 0.816            | –     | –       | 1.000   | 1.005 |
|                    | 512$\times$1K             | 3,069      | 0.773            | –     | –       | 0.979   | 0.996 |
| Qwen3.6 35B-A3B    | 32$\times$2K              | 2,298      | 0.928            | –     | 0.989   | 0.990   | 0.993 |
|                    | 128$\times$8K             | 4,288      | 0.839            | –     | 0.994   | 0.993   | 0.992 |
|                    | 512$\times$1K             | 9,166      | 0.666            | –     | –       | 0.995   | 0.996 |
| Qwen3-Next 80B-A3B | 32$\times$2K              | 2,907      | 0.835            | 0.907 | –       | 0.919   | 0.924 |
|                    | 32$\times$8K              | 2,602      | 0.902            | –     | –       | 0.934   | 0.941 |
|                    | 128$\times$1K             | 5,179      | 0.607            | 1.014 | –       | 0.991   | 1.047 |

Table 27: Decode throughput on Nemotron 3.5 Lightning.

|                           | bf16       | Relative to bf16 |         |       |                 |         |                 |       |
| ------------------------- | ---------- | ---------------- | ------- | ----- | --------------- | ------- | --------------- | ----- |
| Sequences $\times$ tokens | (tokens/s) | fp32             | bf16 SR | fp16  | fp16 FlashInfer | fp16 SR | NVIDIA’s recipe | Ours  |
| 32$\times$2K              | 1,658      | 0.988            | 1.008   | 0.989 | 0.997           | 0.994   | 0.977           | 0.984 |
| 128$\times$8K             | 4,537      | 0.896            | 0.991   | 1.079 | 1.053           | 1.070   | 1.017           | 1.051 |
| 512$\times$1K             | 7,237      | –                | –       | 0.996 | 0.773           | 1.022   | 0.730           | 1.032 |

Table 28: Maximum concurrent requests held in the engine’s cache at the competition-benchmark context length.

| Model                  | bf16    | fp32    | fp16 SR | Ours |
| ---------------------- | ------- | ------- | ------- | ---- |
| Qwen3.5 4B             | 63.6    | 62.2    | 63.5    | 63.5 |
| Qwen3.5 9B             | 55.0    | 53.8    | 54.9    | 54.9 |
| Qwen3.8 27B            | 21.8    | 21.0    | 21.6    | 21.6 |
| Qwen3.6 35B-A3B        | 61.8    | 59.2    | 61.2    | 61.2 |
| Qwen3-Next 80B-A3B     | 14.5    | 13.9    | 14.5    | 14.3 |
| Nemotron 3 Nano 30B    | 80.0    | 72.0    | 82.7    | 80.0 |
| Nemotron 3.5 Lightning | 82.7    | 74.5    | 82.7    | 82.7 |
| Falcon-H1R 7B          | 40.3    | 37.5    | –       | 40.1 |
| Jamba Reasoning 3B     | 1,927.4 | 1,735.5 | –       | –    |

Table 29: GPU seconds per correct response in the main setting and other blocks. fp32 is the mean of two runs.

| Run                                                 | Sequences | fp32 | bf16 | bf16 SR | fp16 SR | Ours | Slowest 10% shortened |
| --------------------------------------------------- | --------- | ---- | ---- | ------- | ------- | ---- | --------------------- |
| _The main setting: the competition problems at 32K_ |           |      |      |         |         |      |                       |
| Qwen3.5 4B                                          | 512       | 26.4 | 42.7 | 24.4    | 24.6    | 24.4 | –                     |
| Qwen3.5 9B                                          | 512       | 22.7 | 37.0 | 20.8    | 20.8    | 21.1 | 16.6                  |
| Qwen3.8 27B                                         | 512       | 25.6 | 25.9 | 22.7    | 23.1    | 23.2 | 21.4                  |
| Qwen3.6 35B-A3B                                     | 512       | 23.2 | 35.2 | 21.1    | 21.0    | 20.3 | –                     |
| Qwen3-Next 80B-A3B                                  | 64        | 21.7 | 22.3 | 19.3    | 19.6    | 19.7 | –                     |
| Nemotron 3 Nano 30B                                 | 256       | 12.2 | 14.3 | 10.5    | 10.4    | 11.1 | –                     |
| Nemotron 3.5 Lightning                              | 256       | 12.8 | 17.3 | 11.2    | 11.0    | 11.6 | –                     |
| OLMo Hybrid Think 7B                                | 512       | 45.3 | 49.9 | –       | –       | 45.1 | –                     |
| _Other blocks_                                      |           |      |      |         |         |      |                       |
| Qwen3.6 35B-A3B at 64K                              | 24        | 34.3 | 54.9 | –       | 33.6    | 34.4 | 29.0                  |
| Qwen3.6 35B-A3B on AIME                             | 48        | 23.3 | 48.1 | –       | –       | –    | –                     |
| Qwen3.6 35B-A3B on AIME                             | 512       | 18.6 | 26.8 | –       | –       | –    | –                     |
| Qwen3.5 9B without preemption                       | 48        | 26.2 | 79.5 | 24.6    | 24.5    | 24.5 | –                     |

## Appendix K Prior and concurrent work

Table 30 compares prior and concurrent studies on rounded recurrent states against our work across every link of the causal chain tested in Section 4.3, verified directly from each paper’s full text.

Table 30: Comparison of prior and concurrent work on rounded recurrent states. Checks and circles follow the criteria in the text.

|             | Longer  | Rounding | Slowest | Decay   | Ending  | Without  |
| ----------- | ------- | -------- | ------- | ------- | ------- | -------- |
| Work        | outputs | bias     | heads   | lost    | delayed | rounding |
| Nemotron 3  | ✓       | ✓        | –       | –       | –       | –        |
| DAMP        | –       | –        | $\circ$ | –       | –       | –        |
| LeapQuant   | –       | –        | –       | –       | –       | –        |
| STEPQuant   | ✓       | –        | ✓       | –       | $\circ$ | –        |
| PACE        | –       | –        | $\circ$ | –       | –       | –        |
| ReplaySSM   | ✓       | $\circ$  | $\circ$ | –       | $\circ$ | –        |
| Dither      | –       | ✓        | ✓       | $\circ$ | –       | $\circ$  |
| Li et al.   | –       | $\circ$  | $\circ$ | –       | –       | –        |
| FlashInfer  | ✓       | ✓        | –       | –       | $\circ$ | –        |
| LoReS       | ✓       | ✓        | ✓       | –       | $\circ$ | –        |
| Weng et al. | ✓       | ✓        | $\circ$ | $\circ$ | ✓       | –        |
| Ours        | ✓       | ✓        | ✓       | ✓       | ✓       | ✓        |

On Gated DeltaNet models, bf16 states reduce accuracy (Zhang et al., 2026; Pan et al., 2026) and integer states lengthen outputs (Yao et al., 2026), whereas on Mamba-2 hybrids, 4-bit states incur their largest losses where responses hit the budget (Liou et al., 2026). Khilar (2026) demonstrates sub-half-step update erasure in small Mamba models and finds unbiased rounding most beneficial for the longest-memory entries. Existing remedies fall into three categories. Mixed precision allocates more bits to persistent channels (Zhang et al., 2026) or to the slowest heads (Yao et al., 2026; Haller et al., 2026). Less frequent state updates use 8- to 16-token windows (Pan et al., 2026; NVIDIA, 2026b; Haller et al., 2026) or periodic checkpoints that replay recent inputs (Liou et al., 2026). Unbiased rounding uses stochastic rounding (NVIDIA, 2026a) or deterministic dithering (Khilar, 2026), and concurrent work (Nazari et al., 2026) and FlashInfer’s software stochastic rounding extend it to INT8 and fp16 states without widening the state format. Closest to our store, Li et al. (2026) accumulate per-head decay in a single fp32 scalar between merges of a 4-bit state, whereas our store absorbs decay into the fp32 scale at every step while keeping an fp16 remainder.

- •

_Longer outputs._ ✓ Measures longer responses or a higher budget-hit rate under a rounded state.

- •

_Rounding bias._ ✓ Ties degradation to round-to-nearest bias and shows that unbiased rounding reduces it. $\circ$ Argues that errors add coherently, or names the bias without linking it to measured degradation.

- •

_Slowest heads._ ✓ Localizes error or recovery to the slowest-decaying heads or entries by measurement. $\circ$ Draws the link only in theory, in a selection score, or across architectures, or tests it without finding such an effect.

- •

_Decay lost._ ✓ Isolates decay discarded by rounding and measures how much survives alongside writes. $\circ$ States that small updates are erased without isolating decay.

- •

_Ending delayed._ ✓ Shows that truncated responses finish under a larger budget or that closing thinking is delayed. $\circ$ Links accuracy loss to long or capped responses without examining how they end.

- •

_Without rounding._ ✓ Reproduces lengthening by perturbing an unrounded state. $\circ$ Perturbs one without reproducing it.
