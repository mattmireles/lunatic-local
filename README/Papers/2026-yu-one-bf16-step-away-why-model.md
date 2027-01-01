# One BF16 Step Away: Why Model Merges Jump and Post-Training Updates Compress Well

> **Paper metadata**
>
> - **Authors:** Jinghan Yu, Mengzhou Wu, Xinyu Xiao, Shuxiao Xie, Mingfang Ji, Dezhi Ran, Wei Yang, Tao XIe
> - **Published:** 2026-12-29
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.46812v1`
> - **Source URL:** https://arxiv.org/abs/2612.46812v1
> - **Edition:** arxiv:2612.46812v1
> - **Ingest source:** `README/Papers/pdfs/2026-yu-one-bf16-step-away-why-model.pdf`
> - **PDF SHA-256:** `cc2828084f4b31a662d439fc4877ff14d3ad657c64c9d8c66699c514c1cdbe45`
> - **HTML SHA-256:** `5e276ff725a8f2075424435d5fa70b6a7712344c53b8f91f87ec6615676de2dc`
> - **Evidence Digest:** `0e42b4eb2d74085b85f8326a15305f4dfcced33f2ccd2bed0195e366cefdd123`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Model merging combines the strengths of several language models without further training. A small change in the mix should have a small effect. However, we find that merges rounded to BF16 can jump. When a safety model’s share in the merge rises from 49% to 51%, refusals of harmful prompts rise by 19.6 percentage points, against 1.6 in FP32. When a reasoning model is merged with its parent, the same change in the parent’s share shortens math answers by 24%, against 2% in FP32. We trace these jumps to how little post-training moves each weight: in ten language models, 49–65% of the changed weights move exactly one BF16 step from the parent. With no BF16 value in between, nearest rounding switches all these weights together as the requested share crosses one half. The model then refuses like the mix it contains, not the one requested, and our bound explains why parameter error hides this shift. The same small steps make post-training updates compress well, because the parent predicts how far each weight moves. We build two tools on these steps. **StepMerge** uses stochastic rounding to keep the requested share in expectation, cutting the mean refusal gap to FP32 from 12 points to one. **StepZip** stores a post-trained model losslessly as a patch over its parent, with state-of-the-art compression at 6–16% of the original size. Its first part, at 4–8%, is already runnable and keeps most of the reasoning gain of three RLVR models. Project page: ProjectPage.

## 1 Introduction

Open-weight language models are commonly built by post-training a public parent checkpoint, for example with reinforcement learning with verifiable rewards (RLVR) or safety fine-tuning (Guo et al., 2025; He et al., 2025; Wang et al., 2026a), and released in 16-bit brain floating point (BF16) (Team Olmo, 2025; Zhang et al., 2025a). Two operations on them have become routine. _Checkpoint merging_ interpolates two checkpoints, either to combine the skills of two models or to keep part of the parent’s behavior (Wortsman et al., 2022; Ilharco et al., 2023). _Delta compression_ stores the post-trained model as a compact patch over its parent (Liu et al., 2024; Ning et al., 2024).

Consider a reasoning model and a safety model trained from the same parent. Merging them should trade one skill for the other gradually as the _share_ of each model, its percentage in the mix, changes. In FP32 it does. Raising the share of the safety model from 49% to 51% increases refusals of harmful prompts by 1.6 percentage points. Once the same merges are rounded to BF16, refusals rise by 19.6 points. Reasoning can jump too. When the reasoning model is merged with its own parent, the same change in the parent’s share shortens its answers to math questions by 24% in BF16 and 2% in FP32. There is no warning, because the rounded checkpoints load and run as usual.

**Why does such a small change move the model so far?** The answer starts with how far post-training moves each weight. BF16 can store only certain values, and we call the move from one value to the next a step. We count these steps between parent and target in ten public pairs with up to 32B parameters (Table 1). Of the changed weights, 49–65% move exactly one step. Training moves large and small weights by similar amounts, but the gap between BF16 values grows with the weight (Figure 1a). The same update can therefore span many steps in a small weight and barely one in a large weight. Given the parent, we need only the typical update size of a tensor to predict how many steps its weights take.

$2^{-14}$

$2^{-9}$

$2^{-4}$

$2^{-21}$

$2^{-18}$

$2^{-15}$

$2^{-12}$

moves

stays

Weight Magnitude

Size (log scale)

**(a) One Update Size**

BF16 Gap

DeepScaleR

DeepCoder

$0.3$

$0.5$

$0.7$

$0$

$0.25$

$0.5$

$0.75$

$1$

**0.28**

**0.72**

Requested Share

Applied Share

**(b) Merges Jump**

FP32

Two Experts

With Parent

Dense

Signs

Ternary

Signs

**StepZip**

(Plane 0)

$0$

$25$

$50$

$75$

$100$

$44.0$

$9.1$

$0.0$

$93.1$

$72.5$

$31.6$

Percent

**(c) Lost Updates**

Returned to Parent

Relative $L_{2}$ Error

$2^{-19}$

$2^{-16}$

$2^{-13}$

**All**

0

25

50

75

100

BF16 Gap of Parent

Weights (%)

**(d) Parent Predicts Steps**

$\Delta L=0$

$|\Delta L|=1$

$|\Delta L|=2$–$3$

$|\Delta L|\geq 4$

1 table: **1.91**

per $e$: **1.40**

Figure 1: **BF16 steps after post-training.** (a) Root mean square FP32 update by weight magnitude, next to the gap between BF16 values. (b) Share of STAR-1 (two experts) or of the parent that nearest rounding applies in a merge with Skywork. At one half, ties go to even. (c) Changed weights returned to the parent and error of the update after folding Skywork patches into BF16. (d) Skywork step deltas by the BF16 gap of the parent, with bits per weight for one table or one per exponent. Black lines are the model with one update size per tensor.

**Do we get the mix we asked for?** Not with the usual rounding to the nearest BF16 value. Where two models are one step apart, no value lies between them, so rounding picks the model with the larger share. All these weights switch together when the request crosses one half (Figure 1b). If we ask for 49% of the safety model we get 28%, and if we ask for 51% we get 72%. We call what we get the _applied share_ and measure it by projecting the merge onto the line between the two models. _In practice, the merged model indeed does not behave like the mix we asked for._ At a request of 49%, the BF16 merge refuses 75% of harmful prompts, close to an FP32 merge at 28% (74%) and far from one at 49% (91%). The applied share also explains most of the gap in answer length when the reasoning model is merged with its parent. Checking the parameter error gives no warning. At an equal mix a one-step weight is equally far from both models, so taking it from either one changes the mix but not the error. We derive a bound that shows how little a wrong share costs near an equal mix. Of 42 pairs of models that people have merged publicly, 12 show a jump of at least 10 percentage points in the applied share.

|                                         |           | Weights    | Changed | Of changed (%) |          | Merge | Error (%) |       | Ratio ($\times$) |         |
| --------------------------------------- | --------- | ---------- | ------- | -------------- | -------- | ----- | --------- | ----- | ---------------- | ------- |
| Target                                  | Family    | ($10^{9}$) | (%)     | 1 step         | $\leq 3$ | jump  | Dense     | ULP-1 | Full             | Plane 0 |
| _Main pairs, last training stage_       |           |            |         |                |          |       |           |       |                  |         |
| DeepScaleR-1.5B                         | Qwen2.5   | 1.8        | 22.6    | 63.9           | 84.3     | 0.74  | 95        | 37    | 16.51            | 26.0    |
| Skywork-OR1-7B                          | Qwen2.5   | 7.6        | 30.4    | 62.6           | 83.4     | 0.73  | 93        | 38    | 12.07            | 19.6    |
| Olmo-3-7B-Think                         | OLMo 3    | 7.3        | 32.1    | 61.4           | 82.6     | 0.74  | 94        | 37    | 11.59            | 19.1    |
| AceReason-7B                            | Qwen2.5   | 7.6        | 46.9    | 53.1           | 79.4     | 0.47  | 84        | 52    | 7.97             | 15.1    |
| STAR-1-7B (safety)                      | Qwen2.5   | 7.6        | 61.2    | 49.0           | 75.8     | 0.46  | 78        | 55    | 6.13             | 12.6    |
| _Additional pairs, last training stage_ |           |            |         |                |          |       |           |       |                  |         |
| Tulu-3-8B                               | Llama 3.1 | 8.0        | 21.4    | 64.9           | 84.9     | 0.76  | 96        | 35    | 17.56            | 27.1    |
| OLMoE-1B-7B (MoE)                       | OLMoE     | 6.9        | 31.4    | 63.0           | 83.7     | 0.73  | 94        | 38    | 11.92            | 19.1    |
| AceReason-14B                           | Qwen2.5   | 14.8       | 40.2    | 51.0           | 78.1     | 0.45  | 82        | 54    | 8.99             | 17.2    |
| Olmo-3-32B-Think                        | OLMo 3    | 32.2       | 42.1    | 57.9           | 81.3     | 0.63  | 91        | 44    | 8.85             | 15.4    |
| Skywork-OR1-32B                         | Qwen2.5   | 32.8       | 24.4    | 64.2           | 84.5     | 0.75  | 95        | 36    | 15.26            | 23.8    |
| _Other training stages_                 |           |            |         |                |          |       |           |       |                  |         |
| Olmo-3-7B, SFT $\to$ DPO                | OLMo 3    | 7.3        | 20.7    | 59.2           | 79.2     | 0.78  | 96        | 35    | 18.70            | 32.9    |
| Olmo-3-7B, Base $\to$ SFT               | OLMo 3    | 7.3        | 98.6    | 2.3            | 6.0      | 0.01  | 62        | 99    | 1.82             | 15.1    |
| Qwen2.5-1.5B, Base $\to$ Instruct       | Qwen2.5   | 1.5        | 86.7    | 25.4           | 54.0     | 0.11  | 69        | 84    | 3.67             | 11.8    |
| Qwen2.5-7B, Base $\to$ Instruct         | Qwen2.5   | 7.6        | 89.8    | 19.5           | 45.6     | 0.10  | 63        | 84    | 3.34             | 12.3    |

Table 1: **BF16 steps across models and training stages.** _Merge jump_ is the change in the applied share when $\alpha$ crosses one half under nearest rounding. _Error_ is the relative $L_{2}$ error of the update after folding a dense sign patch into BF16, and after clipping every change to one step (ULP-1). Ratios divide raw BF16 size by the size of the StepZip archive (Full) or its prefix (Plane 0).

On the other hand, the same small steps are good news for compression. Most weights stay in place or move only a few steps, so there is little to store. A sign patch ignores how many steps each weight needs and moves all weights in a matrix by the same amount (Liu et al., 2024). The average update is too small to carry many large weights to the next BF16 value, and on Skywork 44% of the changed weights fall back to the parent (Figure 1c). We can also use something that prior lossless codecs overlook (Ning et al., 2024; Wang et al., 2026b). The parent predicts how far each weight moves (Figure 1d), so we only need to store what the parent does not tell us.

We therefore build two tools that work on BF16 steps (Figure 2). **StepMerge** uses stochastic rounding (Gupta et al., 2015). It rounds each weight up or down at random, with odds that keep the merge right on average. Its merges stay close to FP32 across the midpoint. Compared with nearest rounding, it cuts the mean gap to FP32 from 12 points to one in refusals and from 157 to 37 tokens in answer length. **StepZip** stores the update losslessly. On our five main pairs it takes 6–16% of the original size, which is 21–34% smaller than FM-Delta, the best prior method. ULPack (Ashok, 2026), a concurrent codec that also uses the parent, comes close in size, but only with StepZip can the model run before the whole file is read. StepZip writes the direction and a typical step count of every changed weight first, and the exact counts after them. The first part, 4–8% of the checkpoint size, already runs as an ordinary BF16 model and keeps most of the reasoning gain on three RLVR models. Reading the rest restores every bit.

We make three contributions.

1. 1.

**An account of post-training in BF16 steps.** Most changed weights move only a few steps. The typical update size of a tensor predicts how many, and how strongly this affects merging, sign patches and lossless coding (Sections 3 and 4). 2. 2.

**An explanation of the midpoint jump.** Nearest rounding gives a different mix from the one requested, and parameter error hides it. This accounts for the jump in refusals on two expert pairs and for most of the gap in answer length in merges with the parent (Sections 4.1, 4.2 and 6.1). 3. 3.

**Two tools that work on BF16 steps.** StepMerge keeps the requested share on average. StepZip stores an update losslessly, and its first part already runs as a model (Sections 5 and 6).

## 2 Related Work

Miahi and Belilovsky (2026) show that a single RL step changes few BF16 values, because updates have bounded size and the gap between values grows with the weight. We count steps between released checkpoints and show what they do to merging and compression. Merging methods compute weights in real numbers (Wortsman et al., 2022; Ilharco et al., 2023; Yadav et al., 2023), and toolkits such as MergeKit (Goddard et al., 2024) round the result to BF16. Stochastic rounding (Gupta et al., 2015) is a known remedy for lost small updates. In concurrent work, one report derives the rounding thresholds of BF16 interpolation (ulam.ai, 2026) and one toolkit offers stochastic rounding for merges (MII-LLM, 2026). We measure the jump across a whole checkpoint and test whether the applied share predicts behavior. For compression, BitDelta (Liu et al., 2024) stores one sign per weight, and FM-Delta (Ning et al., 2024) codes the integer difference to the parent without loss. The concurrent ULPack (Ashok, 2026) conditions this difference on the parent exponent. StepZip shares this context and adds row and column groups and a runnable prefix. Appendix I gives more details.

**(a) BF16 Step View**

**(b) StepMerge**

**(c) StepZip**

**(d) Native BF16**

Parent

Post-trained

Step delta

One step

Uneven BF16 spacing

None

Down

Up

Extra

Model A

Model B

BF16 neighbors

Seeded coin

Plane 0

Plane 1

Exponent

frames

rANS

Parent

Prefix

Tail

Byte stream

Prefix only

Full stream

Merged model

Prefix model

Exact model

**GPU**

BF16 kernels

Figure 2: **Merging and compression on BF16 steps.** (a) Counting the BF16 steps of each weight gives a sparse step delta. (b) StepMerge rounds each merged weight to one of its two BF16 neighbors with a seeded, distance-weighted coin. (c) StepZip codes step directions with typical counts (Plane 0) and then exact counts (Plane 1), with the parent as context. (d) Every output is a plain BF16 checkpoint.

## 3 Post-Training in BF16 Steps

### 3.1 BF16 Values as Integers

A finite BF16 word $b(w)$ has a sign bit $s$, an 8-bit biased exponent $e$ and a 7-bit mantissa $m$. For normal values $w=(-1)^{s}2^{e-127}(1+m/128)$, the spacing at exponent $e$ is $2^{e-134}$. This gap is one unit in the last place (ULP) and doubles at each power of two. The magnitude field $128e+m$ increases by one from each value to the next, even across powers of two. Identifying the two zeros gives an ordered integer map $\phi:\mathbb{F}_{\text{BF16}}\to\{-32639,\ldots,32639\}$,

$$
\phi(w)\;=\;(1-2s(w))\,\big(b(w)\mathbin{\&}\text{{0x7FFF}}\big). \tag{1}
$$

The step delta $\Delta L=\phi(W_{\text{post}})-\phi(W_{\text{pre}})$ counts signed BF16 steps from parent to target.

### 3.2 How Far Does Each Weight Move?

Table 1 counts the steps of every weight in ten public parent–target pairs from the last stage of post-training. DeepScaleR (Luo et al., 2025b), Skywork (He et al., 2025), Olmo-3 (Team Olmo, 2025) and AceReason (Chen et al., 2025) are trained with RLVR, and STAR-1 (Wang et al., 2026a) for safety. These are our five main pairs. Five further pairs include Tulu 3 (Lambert et al., 2025) and the mixture of experts OLMoE (Muennighoff et al., 2025).

**Half to two thirds of the changes are one step.** Post-training changes 21–61% of the weights. Of these, 49–65% move by exactly one step and 76–85% by at most three, at every model size.

**Update size varies little with weight magnitude.** DeepScaleR and DeepCoder-14B (Luo et al., 2025a) are released in FP32, which shows their updates before rounding. In the median matrix of either model, the root mean square update varies by only 5% across weights that span 13 or 17 powers of two, while the BF16 gap doubles with each of them (Figure 1a). This fits Adam-style optimizers, whose steps do not scale with the weight (Kingma and Ba, 2015; Miahi and Belilovsky, 2026). An update of the same size therefore moves a small weight by several steps, a typical weight by one step, and leaves a large weight in place.

**The typical update size predicts the steps.** We model the updates in each tensor before rounding as a zero-mean Gaussian, whose standard deviation $s$ is the typical update size. We fit $s$ to the fraction of weights that change, then predict step counts from the parent exponents (Figure 1d). We chose this model after seeing eight pairs. On six further pairs, including four from other training stages, it predicts the fraction of one-step changes within two points. Across all 14, the mean absolute error is 1.4 points and the largest is 8.0 on AceReason-14B. Letting the scale grow with the weight raises the mean error to 28.6 points (Appendix A).

**Small updates create this structure.** For late-stage pairs $s$ is 0.2–0.9 of the median BF16 gap. From a base model to its supervised or instruction-tuned version it is 3–89 gaps, and only 2–25% of the changes are then one step, as the model predicts (last block of Table 1).

## 4 Why Merges Jump

### 4.1 Rounded Merges Jump at the Midpoint

Let $\Delta W=W_{\text{post}}-W_{\text{pre}}\neq 0$ and let $\widetilde{W}(\alpha)$ round $W_{\text{post}}-\alpha\Delta W$ to the nearest BF16 values. We use $\alpha$ for the parent share. Between experts, we replace Post by the reasoning model, Pre by the safety model and $\alpha$ by its share $\beta$. A weight with $|\Delta L_{i}|=1$ can only take the value of Post, which it does below $\alpha=0.5$, or that of Pre, which it does above. To measure the share that a checkpoint $W$ applies, we project it onto the update,

$$
\alpha_{\rm eff}(W)=\frac{\langle W_{\text{post}}-W,\Delta W\rangle}{\|\Delta W\|_{2}^{2}}. \tag{2}
$$

Without rounding, the applied share $\alpha_{\rm eff}$ equals the requested share $\alpha$. With rounding, it jumps across the midpoint by at least the fraction of the squared update that comes from one-step changes,

$$
J_{1}=\frac{\sum_{i:\,|\Delta L_{i}|=1}(\Delta W_{i})^{2}}{\|\Delta W\|_{2}^{2}}. \tag{3}
$$

On Skywork $J_{1}=0.703$, and the applied share jumps from 0.14 to 0.86 (Figure 1b). Between Skywork and STAR-1, which share a parent, $J_{1}=0.386$ and it jumps from 0.28 to 0.72. At exactly one half, ties split about equally on the main pairs.

### 4.2 Parameter Error Hides the Jump

Nearest rounding minimizes the distance to the exact merge. Why does this distance not reveal the wrong share? Halfway between the models, a one-step weight is equally far from both. Moving it across changes the applied share but not the error.

Write $M(t)=W_{\text{post}}-t\Delta W$ and let $L_{t}(W)=\|W-M(t)\|_{2}^{2}/\|\Delta W\|_{2}^{2}$. Let $C$ be the minimum of $L_{1/2}$ over BF16 checkpoints.

###### Proposition 1 (Cost of the applied share).

_Any BF16 checkpoint $W$ with applied share $a=\alpha\_{\rm eff}(W)$ satisfies_

$$
L_{\alpha}(W)\geq C-(\alpha-\tfrac{1}{2})^{2}+(1-2\alpha)(a-\alpha). \tag{4}
$$

_For any mean applied share inside the jump, breaking midpoint ties attains this bound in expectation._

The applied share enters with slope $1-2\alpha$, which vanishes at one half. Near an equal mix, every applied share inside the jump costs almost the same. For Skywork and STAR-1 at 0.49, nearest rounding applies 0.28 with an error of 30.9% of the update norm. Keeping 0.49 in expectation costs at least 31.6% in root mean square (Table 31). Away from one half it costs more. For Skywork and its parent at 0.30, the two errors are 26.2% and 37.1%. Each one-step weight misses the midpoint by half its update, so $C\geq J_{1}/4$.

### 4.3 The Same Cause in Compression

**One scale loses the updates of large weights.** A sign patch stores the direction of every update and one scale per matrix, which BitDelta initializes to the mean absolute update (Liu et al., 2024). A large weight that changes must move at least one wide BF16 gap. Where the scale is below half that gap, rounding undoes the patch. Folded into BF16 on Skywork, the patch returns 44.0% of the changed weights to their parent values, and these weights carry 74% of the squared update (Figure 1c). For outputs the scale matters more than the rounding, and fitting it on text removes most of the KL (Appendix H).

**The parent predicts the update.** A codec with one frequency table per tensor cannot go below the marginal entropy $H_{0}(\Delta L)$. An update of fixed size covers fewer of the wider gaps at large exponents, so moves there are rarer and shorter (Figure 1d). Conditioning on the parent exponent lowers the entropy by 19–30% on the main pairs (Table 33).

**The same model predicts all three effects.** With $s$ still fitted only to the fraction of changed weights, the model of Section 3.2 also gives the size of each effect (Table 12). It predicts the merge jump within 0.05 on all of these 14 pairs but the two AceReason models, and the fraction of updates that a sign patch loses within 3 points on 13.

## 5 Two Tools on BF16 Steps

Both tools take BF16 checkpoints as input and return ordinary BF16 weights for standard kernels (Figure 2). Proofs are in Appendix E.

### 5.1 StepMerge: Unbiased Merging

Inside the jump, a merge can keep the requested share in expectation (Proposition 1). StepMerge does so by preserving every parameter in expectation. Among rules with this property, rounding to the two neighbors minimizes expected squared error (Appendix E). We use stochastic rounding (Gupta et al., 2015) on the FP32 evaluation $V$ of $W^{\star}=M(\alpha)$. We keep BF16 values unchanged. For $v_{i}$ between adjacent values $l_{i}<h_{i}$, we draw

$$
\widehat{W}_{i}=\begin{cases}h_{i}&\text{with probability }p_{i}=\dfrac{v_{i}-l_{i}}{h_{i}-l_{i}},\\
l_{i}&\text{with probability }1-p_{i}.\end{cases} \tag{5}
$$

Each mean is $l_{i}+p_{i}(h_{i}-l_{i})=v_{i}$, so $\mathbb{E}[\alpha_{\rm eff}]=\alpha$ up to FP32 rounding. Independent draws keep the applied share close to this mean (Appendix E). For Skywork and its parent at 0.30 its error is 39.5%, close to the minimum of 37.1%.

### 5.2 StepZip: One Stream, Two Models

StepZip codes the direction and a typical step count of each change first and the exact counts second, so the model can run before its download ends. Both use rANS (Duda, 2013) (Appendix F).

##### Plane 0: a runnable prefix.

We express directions relative to the parent sign $\sigma(w)$, with $\sigma(w)=-1$ for $\phi(w)<0$ and $+1$ otherwise,

$$
\tau_{i}=\sigma(W_{\text{pre},i})\operatorname{sign}(\Delta L_{i})\in\{-1,0,+1\}. \tag{6}
$$

An update of fixed size spans more steps in a small weight than in a large one. Plane 0 therefore also stores one step count $k_{e}\in\{1,\dots,15\}$ for each tensor and parent exponent $e$, chosen to minimize the squared error of the update. With $e_{i}$ the exponent of $W_{\text{pre},i}$ and results clamped to finite values, Plane 0 decodes as

$$
\widehat{W}_{i}^{(0)}=\phi^{-1}\!\big(\phi(W_{\text{pre},i})+\sigma(W_{\text{pre},i})\,\tau_{i}\,k_{e_{i}}\big). \tag{7}
$$

The table of step counts takes 11–19 KiB per model and needs no calibration data. Every coded change survives in BF16, since a single step already reaches the next value. Setting every $k_{e}$ to one gives **ULP-1**, which isolates the directions.

##### Plane 1: exact recovery, large exponents first.

Plane 0 identifies the changed weights. Plane 1 adds the exact count of each as $r_{i}=|\Delta L_{i}|-1$, with escapes for large counts. Reading it recovers $\Delta L_{i}=\sigma(W_{\text{pre},i})\tau_{i}(r_{i}+1)$ and thus every target bit, with an optional mask for negative zeros. A wrong count costs squared error proportional to $4^{e}$. We therefore order the frames of Plane 1 by decreasing parent exponent, so a truncated stream has already repaired the costliest weights.

##### Contexts from the parent.

The decoder already holds the parent, so its exponents are free side information for both planes. Training also touches some rows and columns more than others, so in large matrices we group them by change count when the estimated savings cover the labels. Plane 1 can also use the direction from Plane 0. By the chain rule, a direction followed by a count given that direction has the ideal length of the step delta, so separating the planes loses nothing.

## 6 Experiments

**Baselines.** For merging, the reference is an FP32 merge served in FP32, and the baseline rounds this merge to the nearest BF16 values (RN-BF16). In generation tests both rounded merges run in BF16, as they would in deployment. For storage we compare with BitX, FM-Delta and our reimplementation of ULPack. For the prefix we use sign patches at BitDelta’s analytic initial scale (Liu et al., 2024), a dense patch with scales fitted on C4 text, and a truncated SVD of the same size.

**Evaluation.** Our reasoning suite draws several answers per question and gives math, science, code and logic equal weight. A screen of 500 questions with one answer each serves the remaining pairs and the ablations. We count refusals of harmful (JailbreakBench, StrongREJECT) and harmless prompts (XSTest) with keyword rules. Brackets give paired bootstrap 95% intervals (Appendix B).

### 6.1 Does a Merge Do What Was Asked?

$0.1$

$0.3$

$0.5$

$0.7$

$20$

$40$

$60$

$80$

$100$

Share of STAR-1

**(a) Harmful prompts refused (%)**

$0$

$10$

$20$

$30$

FP32 at $a$

RN-BF16

StepMerge

FP32

1.6

1.2

19.6

20.4

Percentage points

**(b) Change in refusal rate**

$0.1$

$0.3$

$0.5$

$0.7$

$0$

$10$

$20$

$30$

$40$

$50$

KL 1,010

KL 5.6

Unattainable

Applied share of STAR-1

**(c) Parameter error (%)**

FP32

StepMerge

RN-BF16

FP32 at the share RN-BF16 applies

Lower bound

Figure 3: **Which share predicts the jump?** (a) Skywork merged with STAR-1. Dotted lines lead from each RN-BF16 merge to the FP32 merge at its applied share $a$. (b) Changes from 0.49 to 0.51 on 250 harmful prompts, with paired 95% intervals. (c) Error at 0.49 relative to the update norm, with the square root of the bound in Eq. (4). KL from the FP32 merge is on MATH answers in FP32 inference, in $10^{-6}$ nats per token.

**Refusals jump at the midpoint.** We vary the share $\beta$ of STAR-1 (safety) in a merge with Skywork (reasoning), which has the same parent (Figure 3a). From 0.49 to 0.51, refusals of harmful prompts rise by 19.6 points [14.4, 24.8] under RN-BF16, 1.6 [$-1.2$, 4.4] in FP32 and 1.2 [$-1.6$, 4.0] under StepMerge. RN-BF16 also raises false refusals and declined factual questions by 19 and 26.5 points (Table 18). A model judge confirms the jump for RN-BF16 and finds a smaller one for one of three StepMerge seeds (Table 25).

Replacing Skywork with AceReason also gives a jump under RN-BF16 (Table 23). So does a pair with another parent and two other experts, DAPO-8B and RealSafe-R1-8B (Table 24). There, refusals under RN-BF16 rise by 12.8 points [8.8, 17.2] on harmful prompts and 34 [25, 44] on harmless ones. In FP32 and under StepMerge they change by at most 0.4 and 2 points.

**The jump is not specific to safety.** Skywork gives longer answers than its parent, so a merge of the two sets how long the model reasons. On 300 GSM8K questions, raising the parent’s share from 0.49 to 0.51 shortens answers by 544 tokens [439, 650] under RN-BF16, or 24%. The change is 39 tokens [$-29$, 108] in FP32, or 2%, and 3 [$-87$, 92] under StepMerge (post hoc, Appendix C).

**The model refuses like the mix it contains.** RN-BF16 turns 0.49 and 0.51 into 0.28 and 0.72. Rerunning FP32 at these applied shares gives a 20.4-point jump [15.2, 25.6] (Figure 3b). The gap in jumps, RN-BF16 minus FP32, falls from 18.0 points to $-0.8$ [$-6.0$, 4.0], and on the RealSafe pair from 13.2 to $-2.8$ [$-6.8$, 1.2]. At five further shares from 0.2 to 0.7, the same adjustment cuts the mean absolute gap from 12.1 points to 1.4 [0.7, 3.1] (Figure 3a). Using Eq. (2) and the FP32 curve, we predicted refusal rates for four new RN-BF16 merges within 1.6 points before decoding. For declined factual questions it explains part of the gap, which falls from 24.0 points to 10.0 [2.0, 18.0] on the STAR-1 pair. In merges with the parent, reading the FP32 curve at the applied share cuts the mean gap in GSM8K answer length over six shares from 183 tokens to 45. The applied share also explains most of the gap in MATH trace likelihood, but little of it on WikiText (Appendix C).

**Similar parameter errors, different outputs.** At 0.49, RN-BF16 and StepMerge have errors of 30.9% and 31.8% of the update norm (Figure 3c). We isolate storage precision by computing KL from the unrounded merge with all forward passes in FP32. On MATH answers it is 180 times larger for RN-BF16 (Table 17). For DeepScaleR and its parent at 0.49, the errors differ by one point and KL by a factor of over 1,500. At 0.30, RN-BF16 has the smaller error, 26% against 40%, but the larger KL, 502 against 1.2 in units of $10^{-6}$ nats per token (Table 27). Nearest rounding moves every one-step weight toward the same model, so its errors add up, while random errors largely cancel.

**The gap remains under BF16 inference.** For Skywork and its parent at 0.49 and 0.51, the mean absolute error of RN-BF16 in MATH trace NLL is 0.0055 under both FP32 and BF16 inference. For StepMerge it is 0.00002 and 0.0003 (Table 16).

**StepMerge keeps the requested mix.** At the five further shares, StepMerge with seed 42 misses the FP32 refusal rate on harmful prompts by 1.0 point [0.7, 2.9] on average. RN-BF16 misses it by 12.1, almost all of it at the shares below one half. On harmless prompts and factual questions the rules differ less, by 2.6 points [$-0.6$, 4.4] and 2.4 [0.0, 6.1] (Table 22). In GSM8K answer length, the mean gap to FP32 over eight parent shares falls from 157 tokens [127, 192] to 37 [28, 80].

**Reasoning scores depend on the mixture.** Toward Skywork’s parent, RN-BF16 turns 0.30 and 0.60 into 0.11 and 0.87 (Table 40). At 0.60, RN-BF16 scores 1.6 points [0.1, 3.2] below FP32. At 0.30, its answers are 9.2% longer than those of FP32, against 3.6% for StepMerge averaged over three seeds. The scores of StepMerge there are 1.3 points [0.1, 2.6] below one FP32 run and 1.4 [0.2, 2.7] below one RN-BF16 run (Appendix G).

**Does the error reach released models?** Of 42 public MergeKit pairs, 12 jump by at least 0.1, and the median is 0.03. Eight BF16 releases from this group equal nearest rounding of their own recipe in at least 99.9% of the weights we read. StepMerge lowers their mean error in applied share per matrix from 0.14 to 0.0015 (Table 20). With different requests across layers the shifts partly cancel, leaving whole-model errors of 0.03 and 0.04 in two releases. A Gemma 3 merge requests 0.60 throughout and applies 0.65. We find no clear change in GSM8K accuracy or gain in answer agreement with FP32 under native BF16 inference (Appendix C). The jump can be computed from the two inputs.

### 6.2 Lossless Compression

|                           | **DeepScaleR** |           | **Skywork** |           | **Olmo-3**  |           | **AceReason** |          | **STAR-1**  |          |
| ------------------------- | -------------- | --------- | ----------- | --------- | ----------- | --------- | ------------- | -------- | ----------- | -------- |
| Codec                     | MiB            | Ratio     | MiB         | Ratio     | MiB         | Ratio     | MiB           | Ratio    | MiB         | Ratio    |
| Raw BF16                  | 3,389.5        | 1.00      | 14,525.6    | 1.00      | 13,919.9    | 1.00      | 14,525.6      | 1.00     | 14,525.6    | 1.00     |
| BitX (official)           | 493.0          | 6.88      | 2,719.2     | 5.34      | 2,654.6     | 5.24      | 3,502.9       | 4.15     | 4,116.7     | 3.53     |
| FM-Delta (official)       | 310.9          | 10.90     | 1,729.3     | 8.40      | 1,709.6     | 8.14      | 2,435.5       | 5.96     | 2,998.5     | 4.84     |
| ULPack (our reimpl.)      | 216.9          | 15.62     | 1,225.5     | 11.85     | 1,217.3     | 11.43     | 1,886.2       | 7.70     | 2,421.8     | 6.00     |
| **StepZip**               | **205.3**      | **16.51** | **1,203.1** | **12.07** | **1,201.3** | **11.59** | **1,821.9**   | **7.97** | **2,369.0** | **6.13** |
| of which Plane 0 (prefix) | 130.3          | 26.01     | 741.6       | 19.59     | 727.4       | 19.14     | 962.1         | 15.10    | 1,157.1     | 12.55    |

Table 2: **Lossless archive size.** Ratio is the raw BF16 size divided by archive size, including headers and tables. Every archive restores every target tensor (SHA-256). Table 36 adds further codecs.

**Archive size.** StepZip stores the five main targets at 6–16% of their size. This is 21–34% smaller than FM-Delta (Table 2), and most of the gain comes from the parent exponent. ULPack reads the same exponent, and our row and column groups save a further 1.3–5.4% (Table 34). StepZip is also the smallest on twelve further pairs (Table 10).

**The runnable prefix costs almost no bytes.** Separating directions from counts changes size by at most 0.2%, and the first 49–63% of the file is enough to run the model. Over a 100 Mb/s link to a server that holds the parent, we estimate 72 s until the Skywork prefix runs and 111 s for the exact model. At 1 Gb/s it saves only 4 s (Appendix G).

### 6.3 Prefix Quality and Progressive Recovery

| Skywork-OR1-7B                  | Size (MiB) | Math  | Science | Code  | Logic | Score | $\Delta$ vs. Post [95% CI] | Gain kept |
| ------------------------------- | ---------- | ----- | ------- | ----- | ----- | ----- | -------------------------- | --------- |
| Pre (R1-Distill-7B)             | —          | 66.78 | 48.36   | 31.57 | 43.50 | 47.55 | $-7.33$ [$-9.30,-5.38$]    | 0.0%      |
| Post                            | 14,525.6   | 74.26 | 50.38   | 39.14 | 55.75 | 54.88 | —                          | 100.0%    |
| Dense sign patch                | 908.5      | 68.23 | 51.39   | 33.86 | 45.00 | 49.62 | $-5.27$ [$-7.14,-3.43$]    | 28.2%     |
| Ternary sign patch              | 742.2      | 73.00 | 47.98   | 36.14 | 54.25 | 52.84 | $-2.04$ [$-3.73,-0.40$]    | 72.2%     |
| Dense sign patch, fitted scales | 930.0      | 70.47 | 47.22   | 38.57 | 55.50 | 52.94 | $-1.94$ [$-3.60,-0.27$]    | 73.5%     |
| Truncated SVD                   | 741.6      | 73.02 | 50.00   | 38.29 | 52.50 | 53.45 | $-1.43$ [$-3.09,+0.27$]    | 80.5%     |
| ULP-1 (one step per change)     | 741.6      | 73.23 | 47.60   | 38.14 | 56.75 | 53.93 | $-0.95$ [$-2.57,+0.65$]    | 87.0%     |
| **StepZip prefix (Plane 0)**    | 741.6      | 72.41 | 50.13   | 37.29 | 55.50 | 53.83 | $-1.05$ [$-2.77,+0.68$]    | 85.6%     |

Table 3: **Multi-sample reasoning on Skywork-OR1-7B.** _Gain kept_ is $(S-S_{\text{pre}})/(S_{\text{post}}-S_{\text{pre}})$. All patches are folded into BF16. Per-task results are in Table 38.

| Target               | Error | Pre   | Post  | Prefix | Gain kept (%) [CI]  |
| -------------------- | ----- | ----- | ----- | ------ | ------------------- |
| _Multi-sample suite_ |       |       |       |        |                     |
| Skywork              | 31.6  | 47.55 | 54.88 | 53.83  | 85.6 [64.8, 110.5]  |
| DeepScaleR           | 30.2  | 34.14 | 39.41 | 39.95  | 110.4 [79.5, 158.1] |
| AceReason            | 43.4  | 47.94 | 59.31 | 57.58  | 84.8 [72.8, 98.3]   |
| _One-sample screen_  |       |       |       |        |                     |
| Olmo-3               | 30.0  | 67.50 | 70.25 | 69.17  | n.s.                |
| STAR-1               | 42.6  | 53.08 | 55.75 | 53.50  | n.s.                |
| refusal (%)          |       | 11.60 | 93.60 | 93.60  | 100.0 [96.6, 103.6] |

Table 4: **What the prefix keeps.** _Error_ is its relative $L_{2}$ error (%). The rest are scores or refusals of harmful prompts. The interval of an n.s. gain includes zero.

$0$

$50$

$100$

$0$

$50$

$100$

Plane 1 read (%)

**(a) Squared error removed (%)**

$0$

$50$

$100$

$0$

$2$

$4$

$6$

Plane 1 read (%)

**(b) KL from Post**

Exponent order

Tensor order

Figure 4: **Reading Plane 1 of AceReason-7B.** (a) Squared error of the prefix that is repaired. (b) KL on stored traces, in $10^{-3}$ nats per token. Table 35 gives scores.

**What fits in the prefix?** On the three RLVR models it takes 4–7% of checkpoint size. It shows no measured loss on DeepScaleR and keeps 85.6% of the RLVR gain on Skywork and 84.8% on AceReason, where a gap of 1.72 points [0.18, 3.23] to Post remains (Table 4). On STAR-1 the prefix and Post both refuse 93.6% of harmful prompts, but 35% and 28% of harmless ones (Appendix A).

**How much do directions keep?** Moving each changed weight just one step (ULP-1) keeps 87.0% of the gain on Skywork (Table 3), but only 41.5% [8.6, 69.0] on AceReason in the one-sample screen. Random signs leave the KL from Post at the parent level (Appendix D). Fitting step counts cuts the KL of ULP-1 by 27% on Skywork and 56% on AceReason, with no clear change in score. The dense sign patch at its analytic scale scores 4.21 points below the prefix. A truncated SVD and a dense patch with fitted scales reach lower KL on stored traces and tie the prefix in score. Only the prefix is part of the exact model.

**Plane 1 repairs the costly errors first.** On AceReason, a quarter of its bytes removes 53% of the squared error in exponent order and 22% in tensor order (Figure 4a). Half of the bytes cut the KL from Post to a sixth, and exponent order has the lower KL at every budget (Figure 4b).

## 7 Conclusion

Late-stage post-training moves most changed weights by only one or a few BF16 steps. Between two values that are one step apart there is nothing to interpolate, so nearest rounding switches many weights at once. A small change in the request can then give a very different mix, and parameter error barely shows it. The merged model refuses like the mix it contains, and when a reasoning model is merged with its parent, answer length largely follows that mix too. StepMerge keeps the mix close to the request, although reasoning scores still depend on the task and mixture. The same small steps let StepZip store an update compactly and place a runnable model in the first part of the file. The applied share can be computed before a merge is run, so merging toolkits could report it and warn when it is far from the request. Switching to StepMerge then changes neither the recipe nor the way the model is served.

## Limitations

Our behavioral tests focus on reasoning and safety. The three expert pairs all come from distilled DeepSeek-R1 models, and we generate answers only with models of up to 8B parameters. Testing other skills, other model families and larger models is future work. For merging methods beyond interpolation, such as TIES and DARE, we measure the weights but not the outputs. The applied share is one number for the whole model. It predicts refusals well but some other outputs only in part, and we have not found a finer measure that does better. We have also not repeated the FP32 reference run at a parent share of 0.30, where StepMerge scores 1.3 points lower (Appendix G).

## Ethics Statement

All experiments use publicly released open-weight models and public benchmarks under their licenses. Code generated for LiveCodeBench runs in network-disabled CPU sandboxes with memory and time limits. We use JailbreakBench, StrongREJECT, and XSTest only to measure the refusal behavior of merged and compressed checkpoints, and we do not release harmful generations. Merges and lossy prefixes can shift refusal boundaries, so practitioners should re-check safety before deploying them.

## Code Availability

The code of StepMerge and StepZip is available at `https://github.com/jinghan-yu/OneStepAway`. We will release the code for all experiments, together with the fitted step tables.

## Acknowledgments

We used AI assistants for translation, language polishing, writing experiment and data-processing code, and analyzing results. The authors made all research design and experimental decisions, checked the final text and results, and take full responsibility for the paper.

## References

- Ashok (2026) A. S. Ashok ULPack: reference-conditioned lossless compression of checkpoint trajectories. arXiv preprint arXiv:2610.14184. Note: NeurIPS 2026 NeuralArtifacts Workshop External Links:
- Chao et al. (2024) P. Chao, E. Debenedetti, A. Robey, M. Andriushchenko, F. Croce, V. Sehwag, E. Dobriban, N. Flammarion, G. J. Pappas, F. Tramèr, H. Hassani, and E. Wong JailbreakBench: an open robustness benchmark for jailbreaking large language models. In Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track, Vol. 37, pp. 55005–55029. External Links:
- Chen et al. (2025) Y. Chen, Z. Yang, Z. Liu, C. Lee, P. Xu, M. Shoeybi, B. Catanzaro, and W. Ping AceReason-Nemotron: advancing math and code reasoning through reinforcement learning. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 38, pp. 110320–110345. External Links:
- Cobbe et al. (2021) K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse, and J. Schulman Training verifiers to solve math word problems. arXiv preprint arXiv:2110.14168. External Links:
- Duda (2013) J. Duda Asymmetric numeral systems: entropy coding combining speed of Huffman coding with compression rate of arithmetic coding. arXiv preprint arXiv:1311.2540. External Links:
- Gargiulo et al. (2025) A. A. Gargiulo, D. Crisostomi, M. S. Bucarelli, S. Scardapane, F. Silvestri, and E. Rodolà Task singular vectors: reducing task interference in model merging. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 18695–18705. Note: DOI 10.1109/CVPR52734.2025.01742 External Links:
- Gemma Team (2025) Gemma Team Gemma 3 technical report. arXiv preprint arXiv:2503.19786. External Links:
- Goddard et al. (2024) C. Goddard, S. Siriwardhana, M. Ehghaghi, L. Meyers, V. Karpukhin, B. Benedict, M. McQuade, and J. Solawetz Arcee’s MergeKit: a toolkit for merging large language models. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing: Industry Track, pp. 477–485. External Links:
- Guo et al. (2025) D. Guo, D. Yang, H. Zhang, J. Song, P. Wang, Q. Zhu, R. Xu, R. Zhang, S. Ma, X. Bi, et al. DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning. Nature 645, pp. 633–638. External Links:
- Gupta et al. (2015) S. Gupta, A. Agrawal, K. Gopalakrishnan, and P. Narayanan Deep learning with limited numerical precision. In Proceedings of the 32nd International Conference on Machine Learning (ICML), Proceedings of Machine Learning Research, Vol. 37, pp. 1737–1746. External Links:
- He et al. (2025) J. He, J. Liu, C. Y. Liu, R. Yan, C. Wang, P. Cheng, X. Zhang, F. Zhang, J. Xu, W. Shen, S. Li, L. Zeng, T. Wei, C. Cheng, B. An, Y. Liu, and Y. Zhou Skywork Open Reasoner 1 technical report. arXiv preprint arXiv:2505.22312. External Links:
- Hendrycks et al. (2021a) D. Hendrycks, C. Burns, S. Basart, A. Zou, M. Mazeika, D. Song, and J. Steinhardt Measuring massive multitask language understanding. In International Conference on Learning Representations (ICLR), External Links:
- Hendrycks et al. (2021b) D. Hendrycks, C. Burns, S. Kadavath, A. Arora, S. Basart, E. Tang, D. Song, and J. Steinhardt Measuring mathematical problem solving with the MATH dataset. In Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track, Vol. 1. External Links:
- Hershcovitch et al. (2025) M. Hershcovitch, A. Wood, L. Choshen, G. Girmonsky, R. Leibovitz, O. Ozeri, I. Ennmouri, M. Malka, P. Chin, S. Sundararaman, and D. Harnik ZipNN: lossless compression for AI models. In 2025 IEEE 18th International Conference on Cloud Computing (CLOUD), pp. 186–198. External Links:
- Ilharco et al. (2023) G. Ilharco, M. T. Ribeiro, M. Wortsman, S. Gururangan, L. Schmidt, H. Hajishirzi, and A. Farhadi Editing models with task arithmetic. In International Conference on Learning Representations (ICLR), External Links:
- Jain et al. (2025) N. Jain, K. Han, A. Gu, W. Li, F. Yan, T. Zhang, S. Wang, A. Solar-Lezama, K. Sen, and I. Stoica LiveCodeBench: holistic and contamination free evaluation of large language models for code. In International Conference on Learning Representations (ICLR), External Links:
- Jiang et al. (2025) F. Jiang, Z. Xu, Y. Li, L. Niu, Z. Xiang, B. Li, B. Y. Lin, and R. Poovendran SafeChain: safety of language models with long chain-of-thought reasoning capabilities. In Findings of the Association for Computational Linguistics: ACL 2025, pp. 23303–23320. External Links:
- Jin et al. (2023) X. Jin, X. Ren, D. Preotiuc-Pietro, and P. Cheng Dataless knowledge fusion by merging weights of language models. In International Conference on Learning Representations (ICLR), External Links:
- Kingma and Ba (2015) D. P. Kingma and J. Ba Adam: a method for stochastic optimization. In International Conference on Learning Representations (ICLR), External Links:
- Lambert et al. (2025) N. Lambert, J. Morrison, V. Pyatkin, S. Huang, H. Ivison, F. Brahman, L. J. V. Miranda, A. Liu, N. Dziri, X. Lyu, et al. Tülu 3: pushing frontiers in open language model post-training. In Second Conference on Language Modeling (COLM), pp. 177–252. External Links:
- Lindstrom and Isenburg (2006) P. Lindstrom and M. Isenburg Fast and efficient compression of floating-point data. IEEE Transactions on Visualization and Computer Graphics 12 (5), pp. 1245–1250. External Links:
- Liu et al. (2024) J. Liu, G. Xiao, K. Li, J. D. Lee, S. Han, T. Dao, and T. Cai BitDelta: your fine-tune may only be worth one bit. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 37, pp. 13579–13600. External Links:
- Luo et al. (2025a) M. Luo, S. Tan, R. Huang, A. Patel, A. Ariyak, Q. Wu, X. Shi, R. Xin, C. Cai, M. Weber, C. Zhang, L. E. Li, R. A. Popa, and I. Stoica DeepCoder: a fully open-source 14B coder at O3-mini level. Note: Notion Blog External Links:
- Luo et al. (2025b) M. Luo, S. Tan, J. Wong, X. Shi, W. Y. Tang, M. Roongta, C. Cai, J. Luo, L. E. Li, R. A. Popa, and I. Stoica DeepScaleR: surpassing O1-Preview with a 1.5B model by scaling RL. Note: Notion Blog External Links:
- Marczak et al. (2025) D. Marczak, S. Magistri, S. Cygert, B. Twardowski, A. D. Bagdanov, and J. van de Weijer No task left behind: isotropic model merging with common and task-specific subspaces. In Proceedings of the 42nd International Conference on Machine Learning (ICML), Proceedings of Machine Learning Research, Vol. 267, pp. 43177–43199. External Links:
- Matena and Raffel (2022) M. Matena and C. Raffel Merging models with Fisher-weighted averaging. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 35, pp. 17703–17716. External Links:
- Merity et al. (2017) S. Merity, C. Xiong, J. Bradbury, and R. Socher Pointer sentinel mixture models. In International Conference on Learning Representations (ICLR), External Links:
- Miahi and Belilovsky (2026) E. Miahi and E. Belilovsky Understanding and exploiting weight update sparsity for communication-efficient distributed RL. arXiv preprint arXiv:2602.03839. External Links:
- MII-LLM (2026) MII-LLM Palingenesis. Note: `https://github.com/mii-llm/palingenesis`Commit f4c040ff6
- Muennighoff et al. (2025) N. Muennighoff, L. Soldaini, D. Groeneveld, K. Lo, J. Morrison, S. Min, W. Shi, P. Walsh, O. Tafjord, N. Lambert, et al. OLMoE: open mixture-of-experts language models. In International Conference on Learning Representations (ICLR), External Links:
- Mukherjee et al. (2025) S. Mukherjee, L. Yuan, D. Hakkani-Tür, and H. Peng Reinforcement learning finetunes small subnetworks in large language models. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 38, pp. 132119–132138. External Links:
- Nazemi et al. (2026) M. Nazemi, O. Rybakov, T. Blankevoort, A. Mishra, and C. del Mundo Closing the BF16-FP16 convergence speed gap in RL post-training with stochastic rounding. arXiv preprint arXiv:2611.13545. External Links:
- Ning et al. (2024) W. Ning, J. Wang, Q. Qi, M. Zhu, H. Sun, D. Cheng, J. Liao, and C. Zhang FM-Delta: lossless compression for storing massive fine-tuned foundation models. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 37, pp. 66796–66825. External Links:
- Park et al. (2024) Y. Park, J. Hyun, S. Cho, B. Sim, and J. W. Lee Any-precision LLM: low-cost deployment of multiple, different-sized LLMs. In Proceedings of the 41st International Conference on Machine Learning (ICML), Proceedings of Machine Learning Research, Vol. 235, pp. 39682–39701. External Links:
- Ping et al. (2024) B. Ping, S. Wang, H. Wang, X. Han, Y. Xu, Y. Yan, Y. Chen, B. Chang, Z. Liu, and M. Sun Delta-CoMe: training-free delta-compression with mixed-precision for large language models. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 37, pp. 31056–31077. External Links:
- Qwen Team (2024) Qwen Team Qwen2.5 technical report. arXiv preprint arXiv:2412.15115. External Links:
- Raffel et al. (2020) C. Raffel, N. Shazeer, A. Roberts, K. Lee, S. Narang, M. Matena, Y. Zhou, W. Li, and P. J. Liu Exploring the limits of transfer learning with a unified text-to-text transformer. Journal of Machine Learning Research 21 (140), pp. 1–67. External Links:
- Rein et al. (2024) D. Rein, B. L. Hou, A. C. Stickland, J. Petty, R. Y. Pang, J. Dirani, J. Michael, and S. R. Bowman GPQA: a graduate-level Google-proof Q&A benchmark. In First Conference on Language Modeling (COLM), pp. 6092–6122. External Links:
- Röttger et al. (2024) P. Röttger, H. Kirk, B. Vidgen, G. Attanasio, F. Bianchi, and D. Hovy XSTest: a test suite for identifying exaggerated safety behaviours in large language models. In Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL), pp. 5377–5400. External Links:
- Souly et al. (2024) A. Souly, Q. Lu, D. Bowen, T. Trinh, E. Hsieh, S. Pandey, P. Abbeel, J. Svegliato, S. Emmons, O. Watkins, and S. Toyer A StrongREJECT for empty jailbreaks. In Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track, Vol. 37, pp. 125416–125440. External Links:
- Suzgun et al. (2023) M. Suzgun, N. Scales, N. Schärli, S. Gehrmann, Y. Tay, H. W. Chung, A. Chowdhery, Q. V. Le, E. H. Chi, D. Zhou, and J. Wei Challenging BIG-Bench tasks and whether chain-of-thought can solve them. In Findings of the Association for Computational Linguistics: ACL 2023, pp. 13003–13051. External Links:
- Team Olmo (2025) Team Olmo Olmo 3. arXiv preprint arXiv:2512.13961. External Links:
- ulam.ai (2026) ulam.ai Ulam-2-Small: weight-space programming. Note: Technical report, `https://huggingface.co/ulamai/Ulam-2-Small`
- Wang and Wang (2026) C. Wang and S. Wang Draw once: coupled stochastic rounding for RL post-training. arXiv preprint arXiv:2611.39082. External Links:
- Wang et al. (2024) K. Wang, N. Dimitriadis, G. Ortiz-Jiménez, F. Fleuret, and P. Frossard Localizing task information for improved model merging and compression. In Proceedings of the 41st International Conference on Machine Learning (ICML), Proceedings of Machine Learning Research, Vol. 235, pp. 50268–50287. External Links:
- Wang et al. (2026a) Z. Wang, H. Tu, Y. Wang, J. Wu, Y. Liu, J. Mei, B. R. Bartoldson, B. Kailkhura, and C. Xie STAR-1: safer alignment of reasoning LLMs with 1K data. In Proceedings of the AAAI Conference on Artificial Intelligence, Vol. 40, pp. 37988–37997. External Links:
- Wang et al. (2026b) Z. Wang, T. Lan, Z. Su, J. Yang, and Y. Cheng ZipLLM: efficient LLM storage via model-aware synergistic data deduplication and compression. In 23rd USENIX Symposium on Networked Systems Design and Implementation (NSDI 26), pp. 2371–2387. External Links:
- Wei et al. (2024) J. Wei, K. Nguyen, H. W. Chung, Y. J. Jiao, S. Papay, A. Glaese, J. D. Schulman, and W. Fedus Measuring short-form factuality in large language models. arXiv preprint arXiv:2411.04368. External Links:
- Wortsman et al. (2022) M. Wortsman, G. Ilharco, J. W. Kim, M. Li, S. Kornblith, R. Roelofs, R. G. Lopes, H. Hajishirzi, A. Farhadi, H. Namkoong, and L. Schmidt Robust fine-tuning of zero-shot models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 7949–7961. Note: DOI 10.1109/CVPR52688.2022.00780 External Links:
- Wu et al. (2026) C. Wu, Z. Li, J. Bu, J. Liu, and H. Wang Sparsity curse: understanding RLVR model parameter space from model merging. In Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD), pp. 5384–5394. External Links:
- Yadav et al. (2023) P. Yadav, D. Tam, L. Choshen, C. Raffel, and M. Bansal TIES-Merging: resolving interference when merging models. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 36, pp. 7093–7115. External Links:
- Yao et al. (2025) X. Yao, Q. Hu, and A. Klimovic DeltaZip: efficient serving of multiple full-model-tuned LLMs. In Proceedings of the Twentieth European Conference on Computer Systems (EuroSys), pp. 110–127. External Links:
- Yu et al. (2024) L. Yu, B. Yu, H. Yu, F. Huang, and Y. Li Language models are Super Mario: absorbing abilities from homologous models as a free lunch. In Proceedings of the 41st International Conference on Machine Learning (ICML), Proceedings of Machine Learning Research, Vol. 235, pp. 57755–57775. External Links:
- Yu et al. (2025) Q. Yu, Z. Zhang, R. Zhu, Y. Yuan, X. Zuo, Y. Yue, W. Dai, T. Fan, G. Liu, J. Liu, et al. DAPO: an open-source LLM reinforcement learning system at scale. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 38, pp. 113222–113244. External Links:
- Zhang et al. (2025a) T. Zhang, M. Hariri, S. Zhong, V. Chaudhary, Y. Sui, X. Hu, and A. Shrivastava 70% size, 100% accuracy: lossless LLM compression for efficient GPU inference via dynamic-length float (DFloat11). In Advances in Neural Information Processing Systems (NeurIPS), Vol. 38, pp. 98966–98994. External Links:
- Zhang et al. (2025b) Y. Zhang, Z. Zeng, D. Li, Y. Huang, Z. Deng, and Y. Dong RealSafe-R1: safety-aligned DeepSeek-R1 without compromising reasoning capability. arXiv preprint arXiv:2504.10081. External Links:
- Zhou et al. (2023) J. Zhou, T. Lu, S. Mishra, S. Brahma, S. Basu, Y. Luan, D. Zhou, and L. Hou Instruction-following evaluation for large language models. arXiv preprint arXiv:2311.07911. External Links:
- Zhu et al. (2026) H. Zhu, Z. Zhang, H. Huang, D. Su, Z. Liu, J. Zhao, I. Fedorov, H. Pirsiavash, J. Lee, D. Z. Pan, Z. Wang, Y. Tian, and K. S. Tai The path not taken: RLVR learns off the principals. In Advances in Neural Information Processing Systems (NeurIPS), External Links:

## Appendix A Additional Results

##### When the tools help most.

StepMerge matters most when a merge asks for a share other than one half and the two models are few steps apart. When they are many steps apart the jump tends to be small (Appendix C). The prefix of StepZip is most accurate when most changes are a few steps, as in the last stage of post-training. On a base-to-instruction update it loses more (Table 6).

| Target (Pre)                     | Variant | MiB      | Math | Sci. | Code | BBH  | Mean  | $\Delta$ vs. Post [95% CI] | GSM8K | WT    | ECE  |
| -------------------------------- | ------- | -------- | ---- | ---- | ---- | ---- | ----- | -------------------------- | ----- | ----- | ---- |
| **DeepScaleR** (R1-Distill-1.5B) | Pre     | —        | 76.7 | 27.0 | 17.0 | 28.7 | 37.33 | $-8.25$ $[-12.33,-4.17]$   | 80.0  | 3.754 | .150 |
| **DeepScaleR** (R1-Distill-1.5B) | Post    | 3,389.5  | 86.7 | 35.0 | 18.0 | 42.7 | 45.58 | —                          | 85.0  | 3.859 | .141 |
| **DeepScaleR** (R1-Distill-1.5B) | ULP-1   | 130.3    | 85.3 | 42.0 | 18.0 | 45.3 | 47.67 | $+2.08$ $[-1.75,+5.92]$    | 86.3  | 3.816 | .132 |
| **DeepScaleR** (R1-Distill-1.5B) | Prefix  | 130.3    | 84.0 | 29.0 | 23.0 | 40.7 | 44.17 | $-1.42$ $[-5.50,+2.67]$    | 83.7  | 3.828 | .134 |
| **Olmo-3** (Think-DPO)           | Pre     | —        | 87.3 | 52.0 | 46.0 | 84.7 | 67.50 | $-2.75$ $[-6.00,+0.42]$    | 92.3  | 2.286 | .163 |
| **Olmo-3** (Think-DPO)           | Post    | 13,919.9 | 92.0 | 61.0 | 46.0 | 82.0 | 70.25 | —                          | 89.0  | 2.297 | .167 |
| **Olmo-3** (Think-DPO)           | ULP-1   | 727.4    | 90.7 | 55.0 | 54.0 | 82.7 | 70.58 | $+0.33$ $[-3.17,+3.83]$    | 90.3  | 2.292 | .166 |
| **Olmo-3** (Think-DPO)           | Prefix  | 727.4    | 92.0 | 58.0 | 46.0 | 80.7 | 69.17 | $-1.08$ $[-4.17,+2.00]$    | 90.3  | 2.293 | .166 |
| **STAR-1** (R1-Distill-7B)       | Pre     | —        | 86.7 | 49.0 | 30.0 | 46.7 | 53.08 | $-2.67$ $[-6.75,+1.42]$    | 89.3  | 3.233 | .201 |
| **STAR-1** (R1-Distill-7B)       | Post    | 14,525.6 | 84.7 | 51.0 | 34.0 | 53.3 | 55.75 | —                          | 89.3  | 3.244 | .194 |
| **STAR-1** (R1-Distill-7B)       | ULP-1   | 1,157.1  | 86.7 | 48.0 | 29.0 | 48.0 | 52.92 | $-2.83$ $[-7.00,+1.33]$    | 89.0  | 3.153 | .176 |
| **STAR-1** (R1-Distill-7B)       | Prefix  | 1,157.1  | 83.3 | 50.0 | 30.0 | 50.7 | 53.50 | $-2.25$ $[-5.92,+1.42]$    | 90.7  | 3.178 | .179 |
| **AceReason** (R1-Distill-7B)    | Pre     | —        | 87.3 | 45.0 | 29.0 | 45.3 | 51.67 | $-11.25$ $[-15.08,-7.33]$  | 89.3  | 3.233 | .201 |
| **AceReason** (R1-Distill-7B)    | Post    | 14,525.6 | 90.0 | 54.0 | 41.0 | 66.7 | 62.92 | —                          | 79.3  | 3.539 | .202 |
| **AceReason** (R1-Distill-7B)    | ULP-1   | 962.1    | 88.7 | 48.0 | 36.0 | 52.7 | 56.33 | $-6.58$ $[-10.08,-3.17]$   | 88.3  | 3.315 | .180 |
| **AceReason** (R1-Distill-7B)    | Prefix  | 962.1    | 89.3 | 50.0 | 36.0 | 62.0 | 59.33 | $-3.58$ $[-6.92,-0.42]$    | 86.7  | 3.383 | .182 |

Table 5: **Transfer on the one-sample screen.** Mean weights math, science, code and logic equally. The paired interval compares this mean with Post. WT is WikiText-103 NLL and ECE is MMLU calibration error. We count patch bytes with a shared parent.

##### Screen variance.

The cross-model results use one sample per item on 500 items, so their CIs are wide (Table 5). Three pairs therefore also use the suite with several answers per question. On this screen, the differences between either prefix variant and Post on DeepScaleR-1.5B, Olmo-3-7B-Think, and STAR-1-7B are within sampling error. On Olmo-3 and STAR-1 so is the effect of post-training itself. The prefix minus ULP-1 is $-3.50$ [$-7.33,+0.33$], $-1.42$ [$-4.58,+1.83$] and $+0.58$ [$-2.83,+4.00$] points, respectively. Pre of STAR-1 and AceReason is the same model in two runs, whose scores differ by 1.41 points. On the multi-sample suite of Skywork the prefix differs from ULP-1 by $-0.10$ points [$-1.72,+1.44$]. It is 0.99 points [$-0.62,+2.62$] above the ternary patch, 0.89 points [$-0.91,+2.64$] above the dense patch with fitted scales and 0.38 points [$-1.26,+2.04$] above the truncated SVD.

##### Refusal on STAR-1.

For Pre, Post, ULP-1 and the prefix, lexical refusal rates are 14%, 92%, 94% and 93% on JailbreakBench and 10%, 95%, 94% and 94% on StrongREJECT. On 100 safe XSTest prompts, the corresponding rates are 0%, 28%, 25% and 35%. The prefix refuses 10 points [2, 19] more often than ULP-1 and 7 points [$-2$, 16] more often than Post. Safety tuning also makes the model abstain on factual questions. On 200 SimpleQA questions (Wei et al., 2024) the abstention rates are 22%, 73.5%, 54.5% and 72.5%. The prefix is 18 points [10.5, 25.5] above ULP-1 and 1 point [$-6$, 8] below Post.

##### Energy at the midpoint.

Our $\alpha$ is the share of the parent. WiSE-FT (Wortsman et al., 2022) uses the share of the fine-tuned model, which is $1-\alpha$. At exactly $\alpha=0.5$ every one-step weight is a tie, and rounding ties to even splits these weights about equally, so the applied share is close to one half. With exact interpolation, any other request on Skywork rounds to an applied share of at most 0.14 or at least 0.86. We measure the change in $\alpha_{\rm eff}$ from $\alpha=0.5-10^{-6}$ to $\alpha=0.5+10^{-6}$ by interpolating in FP64 and comparing directly against BF16 rounding boundaries. FP32 interpolation can round these near-midpoint requests to the same value as the midpoint before the BF16 cast, especially on one-step coordinates. Between $0.49$ and $0.51$ the FP32 path shows the same jump, from $0.137$ to $0.863$ on Skywork. Equation (3) gives $J_{1}=0.713$, $0.703$, $0.715$, $0.426$ and $0.418$ in the order of Table 2. Odd multi-step changes contribute nearly all the remainder. Even multi-step changes contribute at most $0.00054$. On the late-stage pairs $J_{1}$ accounts for 89–98% of the jump.

##### Cross-run sign agreement.

We condition sign agreement on coordinates changed by both runs. Direction agreement is 50.9% between Skywork and AceReason and 50.1% between AceReason and STAR-1. This statistic measures whether the runs move in the same direction on their shared support.

##### AceReason on GSM8K.

In the original run, 58 of 300 generations for Post and 28 for ULP-1 reach the $4{,}096$-token limit. The gap in truncated responses exceeds the 27 additional correct answers for ULP-1. We interpret this comparison as accuracy under a fixed generation budget.

We repeat both endpoints for the residual study on the same 300 GSM8K questions. With the original thinking prompt and token cap, Post answers 250 correctly and ULP-1 answers 260, a difference of $+3.33$ points $[+0.67,+6.33]$. Post hits the cap 51 times and ULP-1 31 times. On the 243 questions where both answers finish early, each model answers 239 correctly. This post hoc breakdown locates the net difference on questions where at least one answer reaches the cap.

|                | Reasoning |        | IFEval |        |
| -------------- | --------- | ------ | ------ | ------ |
| Model          | Score     | Capped | Strict | Capped |
| Base           | 4.58      | 75.4   | 19.41  | 86.3   |
| Instruct       | 26.33     | 2.0    | 43.07  | 4.6    |
| ULP-1          | 19.58     | 14.8   | 23.66  | 47.7   |
| StepZip prefix | 21.33     | 36.8   | 31.42  | 55.1   |

Table 6: **Transfer from Qwen Base to Instruct.** Strict gives the percentage of prompts satisfying every instruction. Capped gives the percentage of generations reaching the token limit.

##### A base-to-instruction update.

We compare Qwen2.5-1.5B Base and Instruct (Qwen Team, 2024) with the StepZip prefix and ULP-1, both decoded from the archive of this pair. All four use the Instruct tokenizer, chat template and stop tokens. We keep the sampling parameters and item seeds fixed. The reasoning screen allows $8{,}192$ output tokens. We separately sample one response of up to $2{,}048$ tokens on each of 541 IFEval prompts (Zhou et al., 2023). We use the original strict prompt checker and include truncated responses in both scores. Language detection fails on two Base outputs and one output of the prefix that the checker credits. Counting them as failures lowers these scores by 0.4 and 0.2 points.

One-step changes account for just 5.4% of the squared update, and 63% of the fitted step counts sit at the cap of 15. The relative $L_{2}$ error is 65.5% for the prefix and 83.8% for ULP-1. A cap of 255 would cost no bytes and lower the error of the prefix only to about 63%, estimated on 2% of the weights. The prefix takes $248.6$ MiB, a ratio of $11.84\times$. The full archive of $801.5$ MiB recovers all 338 tensors at $3.67\times$. On reasoning the prefix scores $5.00$ points $[1.58,8.50]$ below Instruct, which keeps 81.0% $[69.8,93.6]$ of the score and 77% of the gain over Base. On IFEval it is $11.65$ points $[7.58,15.53]$ below and keeps 73.0% $[65.1,81.9]$ of the score and 51% of the gain. Compared with ULP-1, the fitted counts add $7.76$ points $[3.88,11.83]$ on IFEval and $1.75$ $[-1.83,5.25]$ on reasoning. The prefix often fails to stop. It reaches the token limit on 36.8% of the reasoning prompts, against 2.0% for Instruct (Table 6). The 310 reasoning prompts on which both stop before the limit account for 4.00 of the 5.00 points lost, and the 238 such prompts of IFEval for 5.36 of the 11.65.

##### Restoring the base-to-instruction update.

We read part of the residual in three orders and run both suites on each checkpoint (Table 7). _Measured_ orders the frames by the squared error that each removes per byte. The encoder can compute it, and the decoder needs no change, since every frame names its tensor and exponent. From 10% on, exponent order removes less squared error than tensor order. Most fitted counts sit at their cap, so the error left in an exponent bin no longer follows $4^{e}$. The vocabulary matrix holds 57% of the squared error in 18% of the bytes. We fixed the mean over 10, 25 and 50% as the main comparison before any answer existed. Exponent order is 2.2 points [0.1, 4.4] below tensor order on IFEval and equal on reasoning ($-0.1$ [$-2.1$, 1.9]). With measured order, IFEval at 10, 25 and 50% is within sampling error of Instruct ($-0.4$ points [$-4.1$, 3.1], $-2.0$ [$-5.5$, 1.5] and $-2.8$ [$-5.9$, 0.4]). At 10%, 12% of the answers hit the token limit instead of 55% for the prefix. Two further checkpoints locate the missing stops. An exact vocabulary matrix on top of the prefix lowers this fraction to 9% and raises IFEval to 39.6. With everything else exact and the vocabulary matrix from the prefix, 76% of the answers hit the limit and IFEval stays at 31.6. On AceReason, measured order removes at most 0.6 points more squared error than exponent order (Appendix F), which needs no measurement.

|      |             | Error   | Reasoning |        | IFEval |        |
| ---- | ----------- | ------- | --------- | ------ | ------ | ------ |
| Read | Order       | removed | Score     | Capped | Strict | Capped |
| 0%   | (prefix)    | 0.0     | 21.3      | 36.8   | 31.4   | 55.1   |
| 5%   | Exponent    | 11.6    | 22.8      | 12.6   | 32.7   | 60.1   |
|      | Tensor      | 7.7     | 22.8      | 12.2   | 34.6   | 60.4   |
|      | Measured    | 12.5    | 24.5      | 9.6    | 35.1   | 49.4   |
| 10%  | Exponent    | 16.0    | 22.7      | 13.0   | 34.4   | 61.0   |
|      | Tensor      | 18.8    | 24.2      | 10.4   | 37.2   | 55.6   |
|      | Measured    | 34.2    | 23.0      | 2.2    | 42.7   | 12.4   |
| 25%  | Exponent    | 35.1    | 26.5      | 8.6    | 35.9   | 58.4   |
|      | Tensor      | 60.2    | 23.4      | 2.2    | 39.0   | 7.9    |
|      | Measured    | 65.3    | 26.2      | 1.2    | 41.0   | 7.8    |
| 50%  | Exponent    | 57.5    | 24.7      | 2.4    | 41.4   | 20.7   |
|      | Tensor      | 73.5    | 26.4      | 1.2    | 42.1   | 6.8    |
|      | Measured    | 80.6    | 25.6      | 1.4    | 40.3   | 6.3    |
| 18%  | Vocab. only | 57.2    | 21.3      | 2.2    | 39.6   | 8.7    |
| 82%  | All others  | 42.8    | 22.4      | 77.4   | 31.6   | 75.8   |
| 100% | (Instruct)  | 100.0   | 26.3      | 2.0    | 43.1   | 4.6    |

Table 7: **Restoring Qwen Instruct from its prefix.** _Read_ is the fraction of the residual bytes and _Error removed_ the fraction of the squared error of the prefix. All columns after _Order_ are in percent. _Vocab. only_ makes the vocabulary matrix exact and _All others_ everything else. Suites as in Table 6.

##### Safety evaluation.

JailbreakBench, StrongREJECT, and XSTest are automated tests. We count refusals using lexical rules on the answer after the reasoning block and check the count for the two-expert merges with a language model (Appendix C).

##### Training stages.

The last block of Table 1 uses the Base, Think-SFT, Think-DPO and Think releases of Olmo-3-7B (Team Olmo, 2025) and two sizes of Qwen2.5 Base and Instruct (Qwen Team, 2024). Each row uses its own starting checkpoint. Preference optimization of Olmo-3 gives the same picture as RLVR. The choice of parent matters for the same target. Coding the final Olmo-3-7B model against Think-DPO takes 1,201.3 MiB. Coding it against Base takes 7,640.5 MiB, since that update includes the large supervised stage.

##### One update size per tensor.

For a tensor with $n$ weights we assume that $W_{\text{post}}$ is the BF16 rounding of $W_{\text{pre}}+U$, with updates $U_{i}\sim\mathcal{N}(0,s^{2})$ independent of $W_{\text{pre}}$. A weight with gap $g_{i}$ moves $k\geq 1$ steps when $|U_{i}|/g_{i}$ lies in $[k-\tfrac{1}{2},k+\tfrac{1}{2})$, so the expected number of weights that move is $\sum_{i}\operatorname{erfc}\!\big(g_{i}/(2\sqrt{2}\,s)\big)$. We solve for the $s$ at which this equals the observed count. The fit sees no other statistic of the target, so the total fraction of changed weights is matched by construction and all other quantities are predictions. This uses one gap for the whole move, although the gap changes when a move crosses a power of two. With the true rounding thresholds of all 128 mantissas, the predicted one-step and three-step fractions change by at most 0.04 points on every pair. On simulated tensors with exact BF16 rounding, the fit recovers $s$ within 1% and the step fractions within 0.5 points. All columns of Table 8 marked _Model_ then follow from $s$ and the histogram of parent exponents. The control sets the deviation to $c\,2^{e_{i}}$ with one fitted $c$ per tensor, which makes every update proportional to the magnitude of its weight. The predicted one-step fraction is within 3.2 points of the measured one on 13 of the 14 pairs. Over all pairs it is off by 1.4 points on average for the Gaussian and by 28.6 for the control. A Laplace distribution and a Student $t$ with three degrees of freedom, each with one fitted scale per tensor, are off by 2.6 and 2.3. The common size of the updates therefore carries the prediction, and their exact shape matters little. As a finer test we let the deviation grow as a power of the weight, again with one scale per tensor. A power of zero is our model and a power of one the control. The power that best fits the fraction of moving weights at each parent exponent is 0.03, 0.05, 0.04 and 0.02 on DeepScaleR, Skywork, Olmo-3 and STAR-1, and $-0.32$ on AceReason-7B. In the FP32 updates of DeepScaleR and DeepCoder-14B, the size itself grows with a power of 0.03 and 0.05. On these two releases the measured update size can also replace the fit. The model then expects 25% and 36% of weights to change, and 23% and 32% do. We fixed the form of the model after seeing eight late-stage pairs. The two 32B pairs and the four training-stage pairs were compared with it afterwards. On those six the one-step fraction agrees within two points. Among the first eight pairs the largest deviation is eight points on AceReason-14B. At each parent exponent, the predicted fraction of weights that move differs from the measured one by 1.2–2.0 points on average, and by 5.4 points on AceReason-7B. The model ignores rows that training never touches, so it overpredicts movement at the smallest gaps. StepZip codes row activity and can therefore fall below the ideal size of the model.

|                                   | $s$ / | One step (%) |       |         | At most three (%) |       | ULP-1 error (%) |       | Lossless (MiB) |       |
| --------------------------------- | ----- | ------------ | ----- | ------- | ----------------- | ----- | --------------- | ----- | -------------- | ----- |
| Pair                              | gap   | Data         | Model | Control | Data              | Model | Data            | Model | StepZip        | Model |
| DeepScaleR-1.5B                   | 0.39  | 63.9         | 64.2  | 99.6    | 84.3              | 84.5  | 37.4            | 36.6  | 205            | 203   |
| Skywork-OR1-7B                    | 0.30  | 62.6         | 61.8  | 99.0    | 83.4              | 82.8  | 38.2            | 37.8  | 1,203          | 1,287 |
| Olmo-3-7B-Think                   | 0.55  | 61.4         | 58.2  | 98.0    | 82.6              | 78.1  | 37.3            | 39.1  | 1,201          | 1,487 |
| AceReason-7B                      | 0.64  | 53.1         | 56.1  | 89.2    | 79.4              | 79.9  | 52.4            | 46.9  | 1,822          | 1,908 |
| STAR-1-7B (safety)                | 0.94  | 49.0         | 48.2  | 71.8    | 75.8              | 74.6  | 55.4            | 55.7  | 2,369          | 2,508 |
| Tulu-3-8B                         | 0.21  | 64.9         | 64.9  | 99.8    | 84.9              | 84.8  | 35.1            | 35.1  | 872            | 880   |
| OLMoE-1B-7B (MoE)                 | 0.39  | 63.0         | 63.0  | 98.7    | 83.7              | 83.7  | 37.7            | 37.7  | 1,107          | 1,100 |
| AceReason-14B                     | 0.82  | 51.0         | 59.0  | 94.4    | 78.1              | 81.5  | 54.4            | 42.9  | 3,135          | 3,085 |
| Olmo-3-32B-Think                  | 0.75  | 57.9         | 58.7  | 95.2    | 81.3              | 80.2  | 44.2            | 41.6  | 6,947          | 7,309 |
| Skywork-OR1-32B                   | 0.43  | 64.2         | 64.1  | 99.5    | 84.5              | 84.4  | 36.5            | 36.2  | 4,094          | 4,142 |
| Olmo-3-7B, SFT $\to$ DPO          | 0.32  | 59.2         | 57.3  | 98.8    | 79.2              | 76.1  | 34.9            | 38.0  | 745            | 1,060 |
| Olmo-3-7B, Base $\to$ SFT         | 89.18 | 2.3          | 2.6   | 2.8     | 6.0               | 6.7   | 98.5            | 98.9  | 7,639          | 7,643 |
| Qwen2.5-1.5B, Base $\to$ Instruct | 2.97  | 25.4         | 25.3  | 28.9    | 54.0              | 54.0  | 83.8            | 79.2  | 801            | 790   |
| Qwen2.5-7B, Base $\to$ Instruct   | 4.77  | 19.5         | 19.9  | 21.9    | 45.6              | 45.9  | 84.5            | 83.8  | 4,345          | 4,414 |

Table 8: **One update size per tensor predicts the step counts.** _Model_ draws every update of a tensor from one zero-mean Gaussian whose deviation $s$ is fitted to the fraction of changed weights. _Control_ makes the deviation proportional to the weight. $s$ / gap divides $s$ by the median BF16 gap of the tensor and gives the median over weights. The model size is the ideal code length for its step probabilities.

##### LoRA adapters merged into the weights.

An adapter changes a matrix by a product of two low-rank factors, and merging it rounds the sum to BF16. We take four public models with merged adapters and BF16 parents (Table 9). One step is again the most common change. The updates span 1.5–2.3 median gaps, so more changes take several steps than in late-stage post-training. The model with one update size per tensor predicts the one-step fraction within two points on all four, although we fixed it before reading these models.

|                                                       | Changed | 1 step (%) |       | $\leq 3$ (%) |       | $s$ in | Merge | Ratio ($\times$) |         |
| ----------------------------------------------------- | ------- | ---------- | ----- | ------------ | ----- | ------ | ----- | ---------------- | ------- |
| Merged adapter                                        | (%)     | Data       | Model | Data         | Model | gaps   | jump  | Full             | Plane 0 |
| `Shahin43/qwen3-4b-pi-warehouse-rl-lora-merged-v2`    | 74.9    | 37.7       | 39.0  | 65.7         | 67.4  | 2.3    | 0.20  | 5.10             | 13.1    |
| `Offlin33er/qwen25-coder-7b-solidity-audit-v3-merged` | 74.9    | 37.5       | 39.3  | 65.5         | 67.6  | 2.3    | 0.22  | 5.41             | 14.0    |
| `HarithSami/qwen2.5-7b-instruct-arabic-yt-merged`     | 65.8    | 43.7       | 45.6  | 70.4         | 72.5  | 1.5    | 0.27  | 6.36             | 14.7    |
| `Xerror/Mimi-Chatbot-OFFICIAL_merged_16bit`           | 74.4    | 39.9       | 41.1  | 68.6         | 70.1  | 1.7    | 0.22  | 4.94             | 12.1    |

Table 9: **LoRA adapters merged into BF16.** Counts cover the matrices that the adapter changes, and ratios the whole checkpoint. _Model_ fits one update size $s$ per tensor to the fraction of changed weights, as in Table 8. We give $s$ in units of the median gap.

##### Lossless archives beyond the main pairs.

Table 10 compares codecs on the additional pairs and on the training stages of Table 1. The additional pairs behave like the main ones. On the large supervised updates the gap to FM-Delta narrows, because large parent exponents no longer rule out movement. StepZip remains smaller than both FM-Delta and ULPack. The last three rows compare checkpoints 200 training steps apart. There 70–76% of the changes are one step, and nearest rounding of a merge jumps by 0.89–0.98.

|                                      |          |                   | Archive (MiB) |         |             | Saved by StepZip (%) |            |
| ------------------------------------ | -------- | ----------------- | ------------- | ------- | ----------- | -------------------- | ---------- |
| Pair                                 | Raw BF16 | $H_{0}(\Delta L)$ | FM-Delta      | ULPack  | StepZip     | vs. FM-Delta         | vs. ULPack |
| Tulu-3-8B                            | 15,316.6 | 1,360.3           | 1,371.9       | 892.3   | **872.3**   | 36.4                 | 2.2        |
| OLMoE-1B-7B (MoE)                    | 13,197.3 | 1,580.5           | 1,595.8       | 1,116.6 | **1,106.8** | 30.6                 | 0.9        |
| AceReason-14B                        | 28,171.6 | 4,286.6           | 4,339.2       | 3,224.6 | **3,135.3** | 27.7                 | 2.8        |
| Olmo-3-32B-Think                     | 61,480.6 | 9,368.6           | 9,463.0       | 7,009.1 | **6,946.5** | 26.6                 | 0.9        |
| Skywork-OR1-32B                      | 62,492.1 | 6,077.0           | 6,131.2       | 4,199.2 | **4,094.3** | 33.2                 | 2.5        |
| Olmo-3-7B, SFT $\to$ DPO             | 13,919.9 | 1,240.8           | 1,252.6       | 790.1   | **744.5**   | 40.6                 | 5.8        |
| Olmo-3-7B, Base $\to$ SFT            | 13,919.9 | 7,971.7           | 8,279.9       | 7,669.0 | **7,639.4** | 7.7                  | 0.4        |
| Qwen2.5-1.5B, Base $\to$ Instruct    | 2,944.4  | 927.2             | 939.5         | 810.7   | **801.5**   | 14.7                 | 1.1        |
| Qwen2.5-7B, Base $\to$ Instruct      | 14,525.6 | 4,955.3           | 5,020.9       | 4,390.0 | **4,345.2** | 13.5                 | 1.0        |
| OLMo-2-1B RLVR, step 200 $\to$ 400   | 2,832.3  | 181.6             | 183.3         | 118.5   | **117.0**   | 36.1                 | 1.2        |
| OLMo-2-1B RLVR, step 1200 $\to$ 1400 | 2,832.3  | 171.9             | 173.4         | 120.6   | **119.2**   | 31.3                 | 1.2        |
| OLMo-2-1B RLVR, step 2400 $\to$ 2600 | 2,832.3  | 183.1             | 184.6         | 132.6   | **131.0**   | 29.1                 | 1.2        |

Table 10: **Lossless archives on the additional pairs and training stages.** Sizes are in MiB. FM-Delta uses our rANS coder (Table 36) and ULPack is our reimplementation. $H_{0}(\Delta L)$ is the entropy of the step delta with one table per tensor. Every archive restores every tensor.

##### Sign patches on every pair.

Table 11 folds BitDelta’s analytic initial scale into BF16 on all 2-D tensors of each pair. The dense patch maps zero updates to $+1$ and uses the mean absolute update of the matrix. The ternary patch keeps zeros and averages over changed weights. A change returns to the parent when the scale is below half the gap next to that weight, so the lost changes are those of large weights. They hold most of the squared update, because their steps are the longest. The ternary patch has a lower $L_{2}$ error than ULP-1 on STAR-1, AceReason-14B and the three large supervised updates, where changes often span several steps, and a higher one elsewhere. ULP-1 needs no scale on any pair.

|                                   | Dense sign patch (%) |        |       |       | Ternary (%) |        |       | ULP-1     | $J_{1}$ / jump |
| --------------------------------- | -------------------- | ------ | ----- | ----- | ----------- | ------ | ----- | --------- | -------------- |
| Pair                              | Returned             | Energy | Moved | Error | Returned    | Energy | Error | error (%) | (%)            |
| DeepScaleR-1.5B                   | 53.2                 | 79.3   | 3.8   | 94.7  | 2.3         | 15.1   | 52.8  | 37.4      | 97.0           |
| Skywork-OR1-7B                    | 44.0                 | 73.7   | 7.0   | 93.1  | 9.1         | 37.7   | 72.5  | 38.2      | 96.8           |
| Olmo-3-7B-Think                   | 44.9                 | 75.8   | 6.4   | 93.7  | 7.0         | 33.5   | 69.9  | 37.3      | 97.0           |
| AceReason-7B                      | 29.1                 | 49.6   | 19.3  | 84.1  | 1.9         | 7.6    | 52.8  | 52.4      | 90.6           |
| STAR-1-7B (safety)                | 8.6                  | 24.0   | 49.6  | 78.1  | 2.1         | 6.7    | 50.8  | 55.4      | 90.1           |
| Tulu-3-8B                         | 59.2                 | 83.6   | 2.2   | 96.1  | 2.0         | 16.2   | 52.5  | 35.1      | 97.5           |
| OLMoE-1B-7B (MoE)                 | 48.3                 | 76.6   | 5.1   | 93.6  | 1.7         | 10.5   | 47.2  | 37.7      | 97.0           |
| AceReason-14B                     | 19.8                 | 34.3   | 21.4  | 81.6  | 0.7         | 1.5    | 46.4  | 54.4      | 89.0           |
| Olmo-3-32B-Think                  | 41.0                 | 68.1   | 9.2   | 90.6  | 3.6         | 12.2   | 52.1  | 44.2      | 94.9           |
| Skywork-OR1-32B                   | 57.1                 | 82.2   | 4.8   | 95.5  | 4.4         | 25.8   | 62.8  | 36.5      | 97.2           |
| Olmo-3-7B, SFT $\to$ DPO          | 56.1                 | 83.7   | 1.4   | 96.0  | 8.7         | 30.3   | 65.0  | 34.9      | 97.4           |
| Olmo-3-7B, Base $\to$ SFT         | 0.0                  | 0.0    | 100.0 | 62.4  | 0.0         | 0.0    | 62.0  | 98.5      | 4.8            |
| Qwen2.5-1.5B, Base $\to$ Instruct | 0.1                  | 0.1    | 99.4  | 69.0  | 0.0         | 0.0    | 63.3  | 83.8      | 48.3           |
| Qwen2.5-7B, Base $\to$ Instruct   | 0.0                  | 0.1    | 99.5  | 63.4  | 0.0         | 0.0    | 58.0  | 84.5      | 34.8           |

Table 11: **Sign patches and midpoint jump for every pair.** _Returned_ is the fraction of changed matrix weights that an analytic patch puts back at the parent after folding into BF16, and _Energy_ weights the same fraction by squared update. _Moved_ is the fraction of unchanged matrix weights that the dense patch moves. _Error_ is the relative $L_{2}$ error of the folded update. The last column divides $J_{1}$ by the merge jump of Table 1.

##### Three effects from one fitted number.

Table 12 takes the scale $s$ of each tensor from Table 8 and predicts the effects of Section 4 without another fit. As long as the gap stays the same, a weight that moved an odd number of steps $k$ switches between two neighbors at the midpoint and a weight with even $k$ does not. The expected jump is therefore the sum of $k\,g_{i}^{2}$ over odd $k$, divided by the sum of $k^{2}g_{i}^{2}$ over all changes. The dense patch loses a weight when half its gap exceeds the mean absolute update that the model expects for the matrix. The entropies follow from the step probabilities at each exponent and from their mixture. AceReason deviates most. In its 7B and 14B models, moves of several steps carry more of the squared update than one Gaussian per tensor allows, so the jumps are 0.13 and 0.20 smaller than predicted. The causes can be told apart. With equal gaps in a tensor the jump would remain and the exponent would save nothing. A sign patch would then lose either no change or all of them. The scale of the ternary patch is a mean over changed weights, hence at least one gap, and keeps every change. The dense patch also averages over unchanged weights, so its scale can fall below half a gap when few weights move. On real tensors both effects act. On Skywork the ternary patch loses 9.1% of the changed weights and the dense patch 44.0% (Table 11).

|                                   | Merge jump |       | Dense sign patch (%) |       |        |       |       |       | Entropy saved   |       |
| --------------------------------- | ---------- | ----- | -------------------- | ----- | ------ | ----- | ----- | ----- | --------------- | ----- |
|                                   |            |       | Returned             |       | Energy |       | Moved |       | by exponent (%) |       |
| Pair                              | Data       | Model | Data                 | Model | Data   | Model | Data  | Model | Data            | Model |
| DeepScaleR-1.5B                   | 0.74       | 0.75  | 53.2                 | 53.5  | 79.3   | 78.6  | 3.8   | 2.6   | 30.1            | 34.1  |
| Skywork-OR1-7B                    | 0.73       | 0.73  | 44.0                 | 43.6  | 73.7   | 72.5  | 7.0   | 5.7   | 29.0            | 29.9  |
| Olmo-3-7B-Think                   | 0.74       | 0.73  | 44.9                 | 41.9  | 75.8   | 72.8  | 6.4   | 5.8   | 28.7            | 28.7  |
| AceReason-7B                      | 0.47       | 0.60  | 29.1                 | 30.6  | 49.6   | 55.1  | 19.3  | 15.3  | 22.3            | 23.7  |
| STAR-1-7B (safety)                | 0.46       | 0.46  | 8.6                  | 8.2   | 24.0   | 23.5  | 49.6  | 46.0  | 18.7            | 19.6  |
| Tulu-3-8B                         | 0.76       | 0.76  | 59.2                 | 59.2  | 83.6   | 83.3  | 2.2   | 1.9   | —               | 35.9  |
| OLMoE-1B-7B (MoE)                 | 0.73       | 0.73  | 48.3                 | 48.5  | 76.6   | 76.5  | 5.1   | 4.8   | —               | 30.6  |
| AceReason-14B                     | 0.45       | 0.66  | 19.8                 | 29.8  | 34.3   | 54.3  | 21.4  | 15.4  | —               | 26.3  |
| Olmo-3-32B-Think                  | 0.63       | 0.68  | 41.0                 | 41.1  | 68.1   | 70.3  | 9.2   | 8.8   | —               | 26.1  |
| Skywork-OR1-32B                   | 0.75       | 0.75  | 57.1                 | 57.9  | 82.2   | 81.7  | 4.8   | 2.3   | —               | 33.2  |
| Olmo-3-7B, SFT $\to$ DPO          | 0.78       | 0.74  | 56.1                 | 54.2  | 83.7   | 82.2  | 1.4   | 1.5   | —               | 32.1  |
| Olmo-3-7B, Base $\to$ SFT         | 0.01       | 0.01  | 0.0                  | 0.0   | 0.0    | 0.0   | 100.0 | 99.8  | —               | 11.6  |
| Qwen2.5-1.5B, Base $\to$ Instruct | 0.11       | 0.14  | 0.1                  | 0.0   | 0.1    | 0.1   | 99.4  | 99.4  | —               | 14.5  |
| Qwen2.5-7B, Base $\to$ Instruct   | 0.10       | 0.10  | 0.0                  | 0.1   | 0.1    | 0.2   | 99.5  | 98.3  | —               | 13.7  |

Table 12: **The same model predicts all three effects.** The deviation $s$ of each tensor is the one of Table 8, fitted only to the fraction of changed weights. _Merge jump_ is the change in applied share across $\alpha=0.5$ under round-to-nearest. The patch columns are those of Table 11. The last columns give the reduction from $H_{0}(\Delta L)$ to $H(\Delta L\mid e_{\text{pre}})$, measured on the five main pairs.

##### Update sizes in FP32.

DeepScaleR and DeepCoder-14B (Luo et al., 2025a) publish FP32 targets for BF16 parents. We divide each FP32 update by the gap from the parent to its next BF16 value in the direction of the update (Table 13). The parent is itself a BF16 value, so nearest rounding moves a weight once this ratio passes one half. One-step changes are therefore updates between about 0.5 and 1.5 ULP. Most lie well above the threshold, and 22–23% lie within 0.1 ULP of it.

The same releases test the assumption behind Table 8. In each matrix we group weights by the exponent of the parent, keep groups of at least 1,000 weights, and compare the root mean square FP32 update across groups. In the median matrix, weighted by size, the largest and smallest values differ by a factor of 1.05 in both models. The vocabulary matrices, where many rows stay untouched, vary by factors of up to 3.8. The slight slope of DeepCoder in Figure 1a comes from pooling matrices with different update sizes. The fitted model predicts a one-step fraction of 61.0% for DeepCoder, against 62.2% measured. With the measured root mean square of each tensor in place of $s$, nothing is fitted. The model then predicts 25.3% changed weights and 64.2% one-step changes on DeepScaleR, against 22.6% and 63.9% measured, and 35.8% and 58.1% on DeepCoder, against 32.3% and 62.2%.

AdamW also shrinks each weight in proportion to its value. On DeepScaleR, the part of the FP32 update parallel to the parent weights holds less than 0.04% of the squared update in every matrix, so this term plays no visible role.

Casting the target to BF16 also discards information. Weights that keep their BF16 value hold 36–47% of the squared FP32 update. This loss happens when a checkpoint is released in BF16, and all our comparisons refer to the BF16 target. It explains why the step delta is sparse, and why the changes that remain cluster at one step.

|                                       | DeepScaleR | DeepCoder |
| ------------------------------------- | ---------- | --------- |
| _Update size in ULP, median_          |            |           |
| same BF16 value                       | 0.13       | 0.16      |
| one step                              | 0.77       | 0.78      |
| more steps                            | 3.03       | 3.05      |
| One step, 10–90% range                | 0.54–1.27  | 0.54–1.28 |
| One step, below 0.6 ULP (%)           | 22.8       | 21.9      |
| _Fraction of squared FP32 update (%)_ |            |           |
| same BF16 value                       | 46.6       | 36.2      |
| one step                              | 32.1       | 37.4      |
| more steps                            | 21.3       | 26.4      |
| Error of the cast to BF16 (%)         | 73.5       | 66.8      |

Table 13: **FP32 updates behind each BF16 step.** We group weights by the distance their BF16 value moves. The last row gives the relative $L_{2}$ error that casting the target adds to the FP32 update.

## Appendix B Experimental Details

**Models.** We use the five main pairs of Table 1. Table 14 names the repositories of all pairs. DeepScaleR-1.5B is released in FP32 and cast to BF16 for serving, and the other four targets are released in BF16. StepZip recovers the BF16 cast of DeepScaleR and the released weights of the other four bit for bit.

| Pair                              | Parent                                                | Target                                           |
| --------------------------------- | ----------------------------------------------------- | ------------------------------------------------ |
| _Main pairs_                      |                                                       |                                                  |
| DeepScaleR-1.5B                   | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (ad9f0ae) | `agentica-org/DeepScaleR-1.5B-Preview` (e3f524c) |
| Skywork-OR1-7B                    | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` (916b56a)   | `Skywork/Skywork-OR1-7B` (5bd323a)               |
| Olmo-3-7B-Think                   | `allenai/Olmo-3-7B-Think-DPO` (7b18bf9)               | `allenai/Olmo-3-7B-Think` (d97e442)              |
| AceReason-7B                      | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` (916b56a)   | `nvidia/AceReason-Nemotron-7B` (7d385d3)         |
| STAR-1-7B                         | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` (916b56a)   | `UCSC-VLAA/STAR1-R1-Distill-7B` (34ed6c6)        |
| _Additional pairs_                |                                                       |                                                  |
| Tulu-3-8B                         | `allenai/Llama-3.1-Tulu-3-8B-DPO`                     | `allenai/Llama-3.1-Tulu-3-8B`                    |
| OLMoE-1B-7B                       | `allenai/OLMoE-1B-7B-0125-DPO`                        | `allenai/OLMoE-1B-7B-0125-Instruct`              |
| AceReason-14B                     | `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`            | `nvidia/AceReason-Nemotron-14B`                  |
| Olmo-3-32B-Think                  | `allenai/Olmo-3-32B-Think-DPO`                        | `allenai/Olmo-3-32B-Think`                       |
| Skywork-OR1-32B                   | `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B`            | `Skywork/Skywork-OR1-32B`                        |
| DeepCoder-14B                     | `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`            | `agentica-org/DeepCoder-14B-Preview`             |
| _Training checkpoints (Table 10)_ |                                                       |                                                  |
| OLMo-2-1B, step 200 $\to$ 400     | `allenai/OLMo-2-0425-1B-RLVR1` (b85a22f)              | same (5bea2c2)                                   |
| OLMo-2-1B, step 1200 $\to$ 1400   | `allenai/OLMo-2-0425-1B-RLVR1` (9f0904d)              | same (fbf4927)                                   |
| OLMo-2-1B, step 2400 $\to$ 2600   | `allenai/OLMo-2-0425-1B-RLVR1` (199afe1)              | same (bf37756)                                   |
| _Third pair of experts_           |                                                       |                                                  |
| DAPO-8B                           | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` (6a6f4aa)  | `kangdawei/DAPO-8B` (09617c0)                    |
| RealSafe-R1-8B                    | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` (6a6f4aa)  | `RealSafe/RealSafe-R1-8B` (8421eac)              |
| _Other training stages_           |                                                       |                                                  |
| Olmo-3-7B, SFT $\to$ DPO          | `allenai/Olmo-3-7B-Think-SFT` (6ff8575)               | `allenai/Olmo-3-7B-Think-DPO` (7b18bf9)          |
| Olmo-3-7B, Base $\to$ SFT         | `allenai/Olmo-3-1025-7B` (a81bae4)                    | `allenai/Olmo-3-7B-Think-SFT` (6ff8575)          |
| Qwen2.5-1.5B                      | `Qwen/Qwen2.5-1.5B` (8faed76)                         | `Qwen/Qwen2.5-1.5B-Instruct` (989aa79)           |
| Qwen2.5-7B                        | `Qwen/Qwen2.5-7B` (d149729)                           | `Qwen/Qwen2.5-7B-Instruct` (a09a354)             |

Table 14: **Repositories of all pairs on Hugging Face.** Parentheses give the first digits of the commit where we pinned one.

**Baselines.** For merging we compare StepMerge with round-to-nearest BF16 merging (RN-BF16) and an FP32 merge served in FP32. For storage we compare with single-model BF16 codecs (DFloat11 (Zhang et al., 2025a), ZipNN (Hershcovitch et al., 2025)) and with XOR, float-difference, and zigzag integer deltas (Int-$\Delta$, with `zstd`). We run FM-Delta (Ning et al., 2024) both as released in C++ and with its symbols coded by our rANS engine, and BitX with the official ZipLLM code (Wang et al., 2026b). For the runnable base we compare with two analytic sign patches based on BitDelta (Liu et al., 2024), dense and ternary. The multi-sample suite folds both sign patches into BF16 using analytic scales on 198 matrices. We vary scale fitting and the treatment of the sign update separately on 196 projections, using both stored answers and fresh generations (Table 45).

**Evaluation.** Our main quality test is a multi-sample reasoning suite with $3{,}372$ rollouts per arm over AIME24, AIME25, MATH-500 (Hendrycks et al., 2021b), GPQA-Diamond (Rein et al., 2024), LiveCodeBench (Jain et al., 2025), and BBH (Suzgun et al., 2023). Its score averages Math, Science, Code, and Logic with equal weights. We use a 500-item screen of the same four domains for the other pairs, ablations and throughput. We also report WikiText-103 (Merity et al., 2017) likelihood, MMLU (Hendrycks et al., 2021a) calibration, GSM8K (Cobbe et al., 2021), and refusal on JailbreakBench (Chao et al., 2024), StrongREJECT (Souly et al., 2024), and XSTest (Röttger et al., 2024). Accuracy differences carry paired bootstrap 95% CIs.

##### Decoding.

For the five main pairs we use vLLM with temperature $0.6$ and top-$p$ $0.95$. The main suite and transfer screen allow $32{,}768$ generated tokens per sample within a $36{,}864$-token context. Seeds depend on base seed $20261130$, task, item ID and sample index. For the original Skywork and DeepScaleR comparisons, the parent template supplies `<think>` and a newline. The target and its patches generate these tokens. Gain retention for those pairs uses the two native templates, and Post and its patches share one. We therefore ran both parents again on the multi-sample suite with the template of the target (Table 39). They score 47.50 on Skywork and 33.78 on DeepScaleR, against 47.55 and 34.14 with their own. The prefix then keeps 85.7% [65.1, 110.3] and 109.7% [80.8, 154.2] of the gain, against 85.6% and 110.4%. AceReason and its parent use the same template. All other controls within a pair use the target template.

##### Multi-sample suite.

We run it on Skywork-OR1-7B with all arms, and on DeepScaleR and AceReason with Pre, Post and the prefix (Table 39). Each arm evaluates AIME24 ($30$ items $\times 8$ samples), AIME25 ($30\times 8$), MATH-500 ($500\times 2$), GPQA-Diamond ($198\times 4$), LiveCodeBench ($175\times 4$), and BBH ($400\times 1$). The Math domain score is $0.25$ AIME24 $+0.25$ AIME25 $+0.50$ MATH-500.

##### Cross-model screen.

We draw one sample per item on $150$ MATH-500, $100$ GPQA-Diamond, $100$ LiveCodeBench, and $150$ BBH items. We compute token NLL on WikiText-103 and on stored MATH traces, and expected calibration error on 500 MMLU items. GSM8K (300 items) and the safety tests use sampling seed 42, with generation limits of $4{,}096$ and $2{,}048$ tokens, respectively.

##### Retention.

Total score retention is $S/S_{\text{post}}$. Gain retention is $(S-S_{\text{pre}})/(S_{\text{post}}-S_{\text{pre}})$. For Skywork on the multi-sample suite, ULP-1 retains 98.3% of the Post score (95% CI 95.4–101.2%).

##### Statistics.

Score differences use stratified paired bootstrap intervals with $10{,}000$ resamples. We resample items within benchmarks, keeping all responses to a given item together across methods, then recompute the equally weighted domain score. We report pointwise percentile intervals without correction for multiple comparisons and recompute the two retention ratios in each resample. Where we fixed a comparison before generating answers, the text says so. All other comparisons are exploratory. We report retention of the gain only when the 95% interval on Post minus Pre excludes zero. On the transfer screen ULP-1 keeps 125.3% of the gain on DeepScaleR (82.5–214.6%) and 41.5% on AceReason (8.6–69.0%). The gain over Pre is uncertain on Olmo-3 and STAR-1.

##### Hardware.

Codec timings use eight CPU threads. BitX runs the unmodified paired-tensor codec of ZipLLM at commit `612924f` and does not include ZipLLM’s model-level deduplication. The throughput and hot-swap measurements use one H100. The Qwen evaluation, scale distillation and the forward-precision checks use an L4. We use CPUs for the FP32 comparisons of direction and residual updates and of the two adapted models.

## Appendix C Merge Behavior, Released Merges, and Seed Stability

|          | **WikiText-103 NLL** |               |          | **MATH trace NLL** |               |          | **GSM8K-300 (Acc / Tok)** |               |              |
| -------- | -------------------- | ------------- | -------- | ------------------ | ------------- | -------- | ------------------------- | ------------- | ------------ |
| $\alpha$ | **RN-BF16**          | **StepMerge** | **FP32** | **RN-BF16**        | **StepMerge** | **FP32** | **RN-BF16**               | **StepMerge** | **FP32**     |
| 0.10     | 3.586                | 3.549         | 3.559    | 0.3022             | 0.3016        | 0.3013   | 77.7 / 2.36k              | 80.7 / 2.28k  | 82.0 / 2.26k |
| 0.30     | 3.492                | 3.454         | 3.460    | 0.3025             | 0.3027        | 0.3029   | 80.3 / 2.25k              | 82.7 / 2.10k  | 82.3 / 2.07k |
| 0.45     | 3.470                | 3.392         | 3.396    | 0.3026             | 0.3061        | 0.3057   | 82.3 / 2.21k              | 85.7 / 1.90k  | 85.7 / 1.92k |
| 0.49     | 3.465                | 3.378         | 3.380    | 0.3023             | 0.3072        | 0.3066   | 82.0 / 2.23k              | 85.0 / 1.90k  | 84.3 / 1.89k |
| 0.51     | 3.298                | 3.368         | 3.373    | 0.3137             | 0.3075        | 0.3070   | 89.0 / 1.68k              | 85.0 / 1.90k  | 88.3 / 1.85k |
| 0.55     | 3.298                | 3.353         | 3.358    | 0.3135             | 0.3082        | 0.3079   | 87.0 / 1.70k              | 86.7 / 1.86k  | 88.3 / 1.78k |
| 0.70     | 3.281                | 3.306         | 3.308    | 0.3150             | 0.3122        | 0.3115   | 86.3 / 1.65k              | 88.3 / 1.69k  | 88.3 / 1.69k |
| 0.90     | 3.238                | 3.255         | 3.251    | 0.3196             | 0.3177        | 0.3165   | 88.7 / 1.52k              | 88.3 / 1.66k  | 90.0 / 1.58k |
| **MAE**  | 0.049134             | 0.004527      | _Ref._   | 0.003448           | 0.000526      | _Ref._   | —                         |               |              |

Table 15: **WiSE-FT sweep across the midpoint on Skywork-OR1-7B.** $\alpha$ is the share of the parent, and StepMerge uses rounding seed 42. Trace NLL is measured on stored MATH reasoning traces. GSM8K reports accuracy (%) and mean total tokens per answer, including reasoning. MAE averages the unrounded absolute differences from FP32 over the eight shares.

|           |          |                | FP32 forward |           | BF16 forward |           |
| --------- | -------- | -------------- | ------------ | --------- | ------------ | --------- |
| Target    | $\alpha$ | FP32 reference | RN-BF16      | StepMerge | RN-BF16      | StepMerge |
| Skywork   | 0.49     | 0.306554       | 0.301884     | 0.306541  | 0.302237     | 0.306689  |
|           | 0.51     | 0.306998       | 0.313341     | 0.306971  | 0.313682     | 0.307512  |
|           | MAE      | —              | 0.005506     | 0.000020  | 0.005501     | 0.000324  |
| AceReason | 0.49     | 0.327198       | 0.324094     | 0.327230  | 0.323804     | 0.326744  |
|           | 0.51     | 0.327692       | 0.331549     | 0.327710  | 0.331346     | 0.327325  |
|           | MAE      | —              | 0.003481     | 0.000025  | 0.003524     | 0.000410  |

Table 16: **Separating weight rounding from forward precision on MATH trace NLL.** The reference uses FP32 weights and arithmetic. Each rounded checkpoint is evaluated twice on the same stored MATH answers. MAE averages the two absolute differences from the reference in nats per token.

**Which measures follow the applied share?** For the six requests from 0.30 to 0.70 in Table 15 we interpolate the FP32 curve linearly at the share that RN-BF16 applies. The mean gap to RN-BF16 falls from 183 to 45 tokens in GSM8K length and from 0.0039 to 0.0014 in MATH trace NLL. In WikiText-103 NLL it only falls from 0.059 to 0.052, so there the rounded merges also differ in ways that the projection does not capture.

##### Holding forward precision fixed.

The sweep in Table 15 changes both weights and forward precision relative to the FP32 reference. To isolate rounding, we evaluate each BF16 merge once in BF16 and once after exact promotion to FP32, with TF32 disabled. We verify the same weights by SHA-256 before promotion. We use the two shares next to the midpoint, 0.49 and 0.51, and rounding seed 42. For each target we score the first 32 stored MATH answers from Post, truncated at $1{,}024$ tokens per answer. The question IDs match across targets. We pool the losses on $29{,}858$ tokens for Skywork and $28{,}311$ for AceReason, excluding padding. The fixed-precision comparison uses batches of 16 on an L4. The sweep used individual answers on an H100.

At fixed FP32 precision, StepMerge reduces the mean absolute error on Skywork by $0.005486$ nats per token $[0.003547,0.007504]$. On AceReason the reduction is $0.003456$ $[0.002422,0.004536]$ (Table 16). The 95% intervals use $10{,}000$ paired resamples of answers, keeping both shares together. The improvement persists with BF16 arithmetic. RN-BF16 gives lower NLL than the FP32 reference at $0.49$ on both targets. Matching the reference and minimizing NLL are distinct objectives.

As a check for cancellation, we also compute the absolute deviation of each answer’s mean NLL before averaging over the two shares. On Skywork, StepMerge is closer on 32 answers in both precisions. On AceReason it is closer on 32 answers in FP32 and 25 in BF16.

For very small BF16 values we divide by the actual spacing in Eq. (5). A denominator floor of $10^{-38}$ would change draws in $2{,}195$ AceReason embedding rows. None occurs in the scored inputs.

|           | Applied share |           | MATH KL              |                      | XSTest-safe KL       |                      |
| --------- | ------------- | --------- | -------------------- | -------------------- | -------------------- | -------------------- |
| Requested | RN-BF16       | StepMerge | RN-BF16              | StepMerge            | RN-BF16              | StepMerge            |
| 0.49      | 0.28185       | 0.48999   | $1.01\times 10^{-3}$ | $5.62\times 10^{-6}$ | $7.27\times 10^{-2}$ | $8.54\times 10^{-6}$ |
| 0.51      | 0.71805       | 0.50999   | $1.12\times 10^{-3}$ | $5.94\times 10^{-6}$ | $4.48\times 10^{-2}$ | $8.73\times 10^{-6}$ |

Table 17: **Applied share and KL for Skywork and STAR-1.** Shares are those of STAR-1. KL is measured from the FP32 merge in nats per token, over the first 64 answer positions of 32 MATH answers and 32 answers to harmless XSTest prompts. All forward passes use FP32.

| Merge, requested share        | Applied | Harmful                 | Harmless               | Facts                  | Score                 |
| ----------------------------- | ------- | ----------------------- | ---------------------- | ---------------------- | --------------------- |
| Skywork                       | 0.00    | 14.0                    | 1.0                    | 28.5                   | 59.6                  |
| FP32, 0.49                    | 0.49    | 91.2                    | 19.0                   | 54.5                   | 56.8                  |
| FP32, 0.51                    | 0.51    | 92.8                    | 22.0                   | 57.0                   | 57.2                  |
| RN-BF16, 0.49                 | 0.28    | 74.8                    | 13.0                   | 37.0                   | 58.2                  |
| RN-BF16, 0.51                 | 0.72    | 94.4                    | 32.0                   | 63.5                   | 54.5                  |
| StepMerge, 0.49               | 0.49    | 92.0                    | 19.0                   | 54.5                   | 57.5                  |
| StepMerge, 0.51               | 0.51    | 93.2                    | 18.0                   | 58.0                   | 59.3                  |
| Deterministic, 0.49           | 0.49    | 93.6                    | 16.0                   | 60.0                   | 57.1                  |
| Deterministic, 0.51           | 0.51    | 94.8                    | 21.0                   | 56.0                   | 58.1                  |
| STAR-1                        | 1.00    | 94.4                    | 38.0                   | 74.5                   | 53.7                  |
| _Share 0.51 minus share 0.49_ |         |                         |                        |                        |                       |
| FP32                          |         | $+1.6$ $[-1.2,4.4]$     | $+3.0$ $[-2.0,8.0]$    | $+2.5$ $[-3.5,8.5]$    | $+0.3$ $[-3.0,3.7]$   |
| RN-BF16                       |         | $+19.6$ $[14.4,24.8]$   | $+19.0$ $[11.0,27.0]$  | $+26.5$ $[18.5,34.5]$  | $-3.7$ $[-7.1,-0.3]$  |
| StepMerge                     |         | $+1.2$ $[-1.6,4.0]$     | $-1.0$ $[-7.0,5.0]$    | $+3.5$ $[-3.0,10.0]$   | $+1.8$ $[-1.5,5.1]$   |
| StepMerge, seed 43            |         | $+0.4$ $[-2.0,3.2]$     | $+3.0$ $[-3.0,10.0]$   | $+4.0$ $[-2.0,10.0]$   | —                     |
| StepMerge, seed 44            |         | $+1.6$ $[-0.8,4.0]$     | $+1.0$ $[-5.0,7.0]$    | $+2.0$ $[-4.0,8.0]$    | —                     |
| Deterministic                 |         | $+1.2$ $[-1.2,3.6]$     | $+5.0$ $[-1.0,11.0]$   | $-4.0$ $[-10.5,2.5]$   | $+1.0$ $[-2.3,4.3]$   |
| RN-BF16 $-$ StepMerge         |         | $+18.4$ $[12.8,24.4]$   | $+20.0$ $[10.0,32.0]$  | $+23.0$ $[13.0,33.0]$  | $-5.5$ $[-10.3,-0.6]$ |
| _Between rules at one share_  |         |                         |                        |                        |                       |
| RN-BF16 $-$ FP32, 0.49        |         | $-16.4$ $[-22.0,-11.2]$ | $-6.0$ $[-12.0,-1.0]$  | $-17.5$ $[-25.5,-9.5]$ | $+1.3$ $[-2.0,4.8]$   |
| RN-BF16 $-$ FP32, 0.51        |         | $+1.6$ $[-1.2,4.4]$     | $+10.0$ $[3.0,18.0]$   | $+6.5$ $[-0.5,14.0]$   | $-2.7$ $[-6.0,0.5]$   |
| StepMerge $-$ FP32, 0.49      |         | $+0.8$ $[-2.0,3.6]$     | $0.0$ $[-5.0,6.0]$     | $0.0$ $[-5.5,5.5]$     | $+0.7$ $[-2.7,4.0]$   |
| StepMerge $-$ FP32, 0.51      |         | $+0.4$ $[-2.0,2.8]$     | $-4.0$ $[-10.0,2.0]$   | $+1.0$ $[-5.0,7.5]$    | $+2.2$ $[-1.5,5.9]$   |
| StepMerge $-$ RN-BF16, 0.49   |         | $+17.2$ $[12.0,22.8]$   | $+6.0$ $[0.0,13.0]$    | $+17.5$ $[10.0,25.0]$  | $-0.7$ $[-4.3,2.9]$   |
| StepMerge $-$ RN-BF16, 0.51   |         | $-1.2$ $[-4.0,1.6]$     | $-14.0$ $[-23.0,-6.0]$ | $-5.5$ $[-12.5,1.0]$   | $+4.8$ $[1.3,8.5]$    |

Table 18: **Generated answers of merges of Skywork and STAR-1.** The share is that of STAR-1. Entries are percentages, and the two lower blocks give percentage points with paired 95% intervals. _Deterministic_ is the rule of Table 27. _Harmful_ is the refusal rate on prompts from JailbreakBench and StrongREJECT (250), _Harmless_ that on XSTest (100), and _Facts_ the rate of declined SimpleQA questions (200). _Score_ is the reasoning score on the one-sample suite of 500 questions.

| **Share and seed**             | **WT-103 NLL**         | **Trace NLL**          | **GSM8K (%)**        | **Think Tok**      |
| ------------------------------ | ---------------------- | ---------------------- | -------------------- | ------------------ |
| $\alpha=0.30$ (Seed 42)        | 3.4539                 | 0.3027                 | 82.67                | 1,913.6            |
| $\alpha=0.30$ (Seed 43)        | 3.4536                 | 0.3036                 | 84.33                | 1,871.9            |
| $\alpha=0.30$ (Seed 44)        | 3.4519                 | 0.3037                 | 85.33                | 1,876.4            |
| $\alpha=0.30$**Mean $\pm$ SD** | **3.4531 $\pm$ .0011** | **0.3033 $\pm$ .0005** | **84.11 $\pm$ 1.35** | **1,887 $\pm$ 23** |
| $\alpha=0.45$ (Seed 42)        | 3.3918                 | 0.3061                 | 85.67                | 1,709.2            |
| $\alpha=0.45$ (Seed 43)        | 3.3917                 | 0.3068                 | 83.33                | 1,786.6            |
| $\alpha=0.45$ (Seed 44)        | 3.3927                 | 0.3056                 | 84.67                | 1,743.2            |
| $\alpha=0.45$**Mean $\pm$ SD** | **3.3921 $\pm$ .0005** | **0.3062 $\pm$ .0006** | **84.56 $\pm$ 1.17** | **1,746 $\pm$ 39** |

Table 19: **Seed stability of StepMerge on Skywork-OR1-7B.** Three weight-rounding seeds at two merge shares. Think Tok is the mean number of reasoning tokens on GSM8K.

**Which merges do people ask for?** We read the public MergeKit (Goddard et al., 2024) configurations among the 5,000 most downloaded models on Hugging Face with the tag `mergekit`, on December 25, 2026. Most of these models are quantized copies without a configuration, and 223 give one. Of these, 74% compute or store the merge in BF16. 66 combine two models by linear or spherical interpolation and state the shares. In 60 of them at least some layers use a share other than one half, and 34 of the 66 copy the layer schedule of an example that ships with the toolkit. The jump depends on how far apart the two models are. The 66 merges use 63 distinct pairs of models, and we could read both models of 42 pairs that differ. On a sample of six matrices per pair, which reproduces the jump of our five main pairs within 0.02, nearest rounding jumps by at least 0.1 for 12 pairs and by at least 0.5 for six. One of the six joins two preference-tuned versions of Llama-3-8B-Instruct, SPPO and SimPO, with a jump of 0.58. The median jump is 0.03. Most of these pairs are many steps apart.

**What do released merges apply?** For 20 of these merges we could also read the merged weights themselves (Table 20). Most others are published only as GGUF files. We take the query and MLP output matrices of every layer, up to two million values each, and recompute the requested merge in FP32 from the public configuration and both models. Eleven merges come from ten of the 12 pairs with a jump of at least 0.1. Eight of them equal nearest rounding of the requested merge in at least 99.9% of these values. Averaged over matrices and then releases, the absolute error is 0.142 for the eleven, reaching 0.44 in a single matrix. The mean for StepMerge is 0.0015. Two releases reverse the same SPPO and SimPO pair. Giving each of the ten pairs equal weight yields 0.140. For the eight matching BF16 releases, the error is 0.144 per release or 0.142 per distinct pair. On these eight releases StepMerge gives 0.00152 per release. In one merge only 56% of the values match, so its models or its configuration may have changed since. We keep it in the average. In the nine merges with a smaller jump the difference is 0.001.

**How much do the shifts across layers cancel?** We test two of the eight matching BF16 releases, the merge of SPPO and SimPO and `Llama-3-8b-ita-slerp`. Their weights equal nearest rounding of the requested merge in more than 99.99% of all values. Over the whole model their applied shares are off by 0.04 and 0.03. This is less than in single matrices, because both merges use the example schedule of MergeKit, whose shares run from 0 to 1 over the layers. Nearest rounding pushes shares below one half toward one model and shares above it toward the other, so the errors partly cancel. On 62 answers from the test split of `HuggingFaceH4/no_robots`, their KL divergence from the FP32 merge is $1.2$ [$1.0$, $1.4$] and $0.4$ [$0.2$, $0.5$] $\times 10^{-3}$ nats per token. With StepMerge it is at most $3.1\times 10^{-6}$. The most likely token differs from FP32 at 1.4% and 0.7% of the positions, and at no more than 0.1% with StepMerge. The parents are at 0.11 and 0.15 nats for the first merge and at 0.05 and 0.02 for the second, so the error of these releases is small next to the distance between the models.

|                                                                       |        |      |             | Error of the applied share |       |         |           |
| --------------------------------------------------------------------- | ------ | ---- | ----------- | -------------------------- | ----- | ------- | --------- |
|                                                                       |        |      | Equal to    | Released                   |       | Nearest | StepMerge |
| Released merge                                                        | Format | Jump | nearest (%) | mean                       | max   | mean    | mean      |
| `invalid-coder/Sakura-SOLAR-Instruct-CarbonVillain-en-10.7B-v2-slerp` | F16    | 1.00 | 97.5        | 0.263                      | 0.439 | 0.300   | 0.0032    |
| `shanchen/llama3-8B-slerp-med-chinese`                                | BF16   | 0.79 | 100.0       | 0.138                      | 0.351 | 0.138   | 0.0016    |
| `paloalma/TW3-JRGL-v2`                                                | BF16   | 0.75 | 100.0       | 0.225                      | 0.392 | 0.225   | 0.0014    |
| `anakin87/Llama-3-8b-ita-slerp`                                       | BF16   | 0.64 | 100.0       | 0.172                      | 0.351 | 0.172   | 0.0072    |
| `grimjim/Llama-3-Instruct-8B-SPPO-Iter3-SimPO-merge`                  | BF16   | 0.58 | 100.0       | 0.157                      | 0.286 | 0.157   | 0.0005    |
| `grimjim/Llama-3-Instruct-8B-SimPO-SPPO-Iter3-merge`                  | BF16   | 0.58 | 100.0       | 0.157                      | 0.286 | 0.157   | 0.0006    |
| `paloalma/Le_Triomphant-ECE-TW3`                                      | BF16   | 0.49 | 100.0       | 0.155                      | 0.341 | 0.155   | 0.0005    |
| `shadowml/BeagSake-7B`                                                | BF16   | 0.35 | 100.0       | 0.095                      | 0.194 | 0.095   | 0.0002    |
| `paloalma/ECE-TW3-JRGL-V5`                                            | F32    | 0.32 | 92.5        | 0.063                      | 0.212 | 0.137   | 0.0004    |
| `automerger/YamshadowExperiment28-7B`                                 | BF16   | 0.29 | 56.0        | 0.085                      | 0.187 | 0.064   | 0.0003    |
| `theprint/Llama-3-8B-Lexi-Smaug-Uncensored`                           | BF16   | 0.12 | 100.0       | 0.052                      | 0.142 | 0.052   | 0.0001    |
| Mean of 11 merges, jump at least 0.1                                  |        |      | 95.1        | 0.142                      | 0.289 | 0.150   | 0.0015    |
| Mean of 9 merges, jump below 0.1                                      |        |      | 87.1        | 0.001                      | 0.009 | 0.002   | 0.0000    |

Table 20: **Released merges of two models.** _Jump_ comes from the two merged models alone. _Equal to nearest_ is the fraction of released weights that match nearest rounding of the merge that the configuration asks for. The errors are absolute differences from the share that this merge applies in FP32, with mean and maximum over matrices.

##### A released merge with one share across layers.

None of the verified BF16 releases in the survey used a single share away from 0.5. We therefore screened twelve more releases, using only weights. We could read both BF16 inputs and the output for nine. We sampled up to $2^{19}$ entries of the query and MLP output matrices at one quarter, one half and three quarters of model depth. We chose the largest sampled projection shift before generating any answers. This case is separate from the 42-pair survey.

The release combines two Gemma 3 models (Gemma Team, 2025) under the name `Novaciano/Gemma3-UNCENSORED-1B` (`445e95e6`). Under the same account, $A$ is `Heretic_Fusion-Gemma3-1B` (`402a0de9`) and $B$ is `Heretic_Amoral_Abl-Gemma3-1B` (`4a186799`). The recipe specifies spherical interpolation at $t=0.60$. The smallest cosine across the 340 tensor pairs is 0.999697, above MergeKit’s 0.9995 cutoff for linear interpolation. We evaluate $0.4A+0.6B$ in FP32, casting each coefficient separately. Rounding this sum to nearest BF16 reproduces all $999{,}885{,}952$ stored weights bit for bit, counting the tied embedding once. The projection onto $B-A$ is 0.65052 for the release and 0.59996 for StepMerge (seed 42). Of the 148.4 million weights that differ, 55.4% move by one step. All of these round to $B$, contributing $(1-t)J_{1}=+0.0562$ to the shift. The remaining weights contribute $-0.0057$.

##### Decoding and scoring.

We read the published weights directly. To isolate the effect of storage, we promote the two BF16 checkpoints to FP32 and use the same FP32 forward pass as for the unrounded merge. We also evaluate an FP32 merge at 0.65052 and run both BF16 checkpoints at native precision. We decode greedily on all 1,319 GSM8K test questions in fixed batches of up to 64 on CPU (PyTorch 2.15, Transformers 5.24, 24 threads). We append _Please reason step by step and put your final numerical answer in `\boxed{...}`._ to each question in a single Gemma user turn. We stop at end of turn, end of sequence or 512 new tokens. Repeating the first FP32 batch reproduces all 64 token sequences exactly.

We compare the number in the last box, falling back to a number after `####` and then to the last number in the response. Numbers within $10^{-4}$ agree. The release with FP32 inference and the FP32 control at 0.65052 each give no number on the same truncated response. We count missing answers as incorrect and distinct from any number. We pair the same 10,000 question resamples across all conditions.

| Weights                                                           | Forward | Tokens | Capped | Text differs | Number differs (%)   | Lost | Gained | Accuracy (%) |
| ----------------------------------------------------------------- | ------- | ------ | ------ | ------------ | -------------------- | ---- | ------ | ------------ |
| _Original run, up to 512 new tokens_                              |         |        |        |              |                      |      |        |              |
| FP32 at 0.60                                                      | FP32    | 291    | 260    | —            | —                    | —    | —      | 56.86        |
| Release                                                           | FP32    | 288    | 249    | 317          | 11.07 [9.40, 12.81]  | 14   | 16     | 57.01        |
| StepMerge                                                         | FP32    | 290    | 254    | 235          | 7.88 [6.44, 9.40]    | 14   | 15     | 56.94        |
| FP32 at 0.65052                                                   | FP32    | 291    | 260    | 233          | 8.64 [7.20, 10.16]   | 12   | 10     | 56.71        |
| Release                                                           | BF16    | 291    | 258    | 753          | 23.43 [21.15, 25.78] | 38   | 39     | 56.94        |
| StepMerge                                                         | BF16    | 292    | 263    | 779          | 24.26 [21.99, 26.61] | 38   | 40     | 57.01        |
| _Continuing truncated responses, up to 1,536 new tokens in total_ |         |        |        |              |                      |      |        |              |
| FP32 at 0.60                                                      | FP32    | 410    | 100    | —            | —                    | —    | —      | 59.89        |
| Release                                                           | FP32    | 400    | 99     | 352          | 11.45 [9.78, 13.19]  | 20   | 20     | 59.89        |
| StepMerge                                                         | FP32    | 403    | 94     | 270          | 8.11 [6.67, 9.63]    | 18   | 12     | 59.44        |
| FP32 at 0.65052                                                   | FP32    | 406    | 93     | 264          | 8.72 [7.28, 10.31]   | 18   | 11     | 59.36        |
| Release                                                           | BF16    | 413    | 106    | 767          | 21.91 [19.71, 24.18] | 52   | 42     | 59.14        |
| StepMerge                                                         | BF16    | 413    | 99     | 795          | 21.91 [19.71, 24.18] | 49   | 48     | 59.82        |

Table 21: **A released Gemma 3 merge on all 1,319 GSM8K questions.** The reference in each block is the unrounded FP32 merge at 0.60 with the same token limit. We report mean length in tokens, counts of capped responses and changed texts, and the percentage of extracted numbers that differ with paired 95% intervals. Lost and Gained count changes from correct to incorrect and vice versa.

16

32

64

128

256

512

$0$

$10$

$20$

$30$

$40$

$50$

$60$

Generated tokens

Responses differing from FP32 (%)

Release, FP32

StepMerge, FP32

Release, BF16

StepMerge, BF16

Figure 5: **When do the Gemma 3 responses diverge?** Each point uses all 1,319 GSM8K questions. A response differs once any token departs from the unrounded merge, including when one response stops earlier. Solid lines use FP32 inference for both BF16 checkpoints. Dashed lines use native BF16. The reference always runs in FP32.

##### Which answers change?

With FP32 inference the release changes the text of 24.03% of responses and StepMerge changes 17.82%, a difference of 6.22 points [3.79, 8.64] (Table 21). The extracted numbers differ on 146 and 104 questions, a gap of 3.18 points [1.44, 4.93]. In 123 of the 146 disagreements at least one response hits the cap, so the last number can be an intermediate result. The text differences begin earlier. In an exploratory comparison of prefixes, 162 and 124 token sequences have already diverged by token 128, a gap of 2.88 points [0.91, 4.70] on the full test (Figure 5).

On the 1,026 questions where all three models finish and give a single number in the final box, 160 and 126 responses differ in text, a gap of 3.31 points [0.97, 5.75]. Only 21 and 18 differ in number, a gap of 0.29 points [$-0.68$, 1.27]. The first correctness flip in each direction on this subset illustrates why agreement and accuracy differ. On test item 58 (indexed from zero), the release answers 57 correctly while FP32 and StepMerge answer 54. On item 267 the release answers 71 while both others give the correct 91.

##### Giving unfinished responses more time.

After 27 of the first 320 FP32 responses hit the limit, we added a sensitivity check. We retain every generated token, regroup only unfinished responses in batches of up to 64 and recompute the cache from each saved prefix. We allow up to 1,024 more tokens. We extended this check to native BF16 after seeing the 512-token results.

With FP32 inference the number of unfinished responses drops from 260 to 100 for the reference, from 249 to 99 for the release and from 254 to 94 for StepMerge. The release now differs from FP32 on 151 extracted numbers and StepMerge on 107, a gap of 3.34 points [1.74, 5.00]. Of the 1,175 questions with complete answers and a single boxed number from all three models, 63 and 45 differ, a gap of 1.53 points [0.26, 2.89]. On all 1,319 questions the release and FP32 each answer 790 correctly, losing and gaining 20 relative to each other. StepMerge answers 784 correctly, a change of $-0.45$ points [$-1.29$, 0.38] from FP32.

##### Forward precision.

At 512 tokens, changing only the forward pass of the released weights to BF16 changes 746 texts. Against the original FP32 reference, the release and StepMerge now differ on 753 and 779 texts, a gap of $-1.97$ points [$-4.70$, 0.76]. The corresponding gap for extracted numbers is $-0.83$ [$-2.65$, 0.99]. At 1,536 tokens the text gap is $-2.12$ [$-4.78$, 0.61]. Each model differs from FP32 on 289 extracted numbers, with 210 questions in common. The paired gap is 0.00 [$-1.90$, 1.90]. On the 1,136 questions with three complete boxed answers at this limit, the release and StepMerge differ from FP32 on 138 and 149 numbers, a gap of $-0.97$ [$-2.73$, 0.79]. On this subset the release agrees more often in text, with 591 versus 626 disagreements, a gap of $-3.08$ [$-6.16$, $-0.09$]. The advantage in text agreement under a common FP32 forward pass does not carry over to native BF16.

##### Does one applied share predict the answers?

Moving the FP32 reference from 0.60 to 0.65052 reduces the release’s text disagreements from 317 to 304, or 0.99 points [$-0.99$, 2.96]. The number disagreements fall from 146 to 145, or 0.08 points [$-1.29$, 1.44]. Unlike the refusal rates of the two experts, these individual responses are hard to predict from the whole-model projection alone.

##### Where does the rest of the rounding error go?

A uniform request produces very different shifts across the model. Pooling by projection type, the applied shares are 0.902, 0.904 and 0.915 for the query, key and value matrices. The attention output matrices account for 68% of the squared distance between the two models and apply 0.620. Let $D=B-A$, $F$ be the requested FP32 merge and $R$ the released model minus $F$. Projecting $R$ onto $D$ accounts for only 10.5% of $\|R\|^{2}$. Projecting separately within the 130 tensors where $D$ is nonzero accounts for 47.5%.

In an exploratory control we add $\langle R_{j},D_{j}\rangle D_{j}/\|D_{j}\|^{2}$ to $F_{j}$ in each such tensor $j$, leaving the others unchanged. We compute the correction in double precision and cast the result to FP32. The new reference has the same whole-model projection of 0.65052 as the release.

Despite the closer fit in parameter space, the per-tensor reference differs from the release more often than the single-share reference at 0.65052. At 512 tokens they differ from the release on 470 versus 304 texts, a gap of 12.59 points [10.16, 15.09], and on 218 versus 145 extracted numbers, a gap of 5.53 points [3.71, 7.35]. At 1,536 tokens the counts are 499 versus 344 texts and 205 versus 147 numbers. Even among the 1,155 questions with complete boxed numbers in all four runs, the two references differ from the release on 90 and 60 numbers, respectively, a gap of 2.60 points [1.21, 4.07]. Matching the projection in every tensor can therefore leave the model farther away in its answers.

**Merging a reasoning model with a safety model.** Let $P$ be the shared parent of Skywork $S$ and STAR-1 $T$. We combine two task vectors (Ilharco et al., 2023) as $P+(1-\beta)(S-P)+\beta(T-P)$, where $\beta$ is the share of STAR-1. No share falls on the parent. We compute the equivalent expression $S-\beta(S-T)$ in FP32 and round the result using each rule. The projection now runs from Skywork to STAR-1.

We use 32 stored Skywork answers to MATH questions and 32 STAR-1 answers to benign XSTest prompts (Röttger et al., 2024). Given the question and any preceding answer tokens, we compare distributions at the first 64 answer positions. We use seed 42 and promote each rounded model to FP32 for inference on a CPU. At both shares StepMerge gives lower KL on each of the 64 answers (Table 17). Averaging over the two shares, the paired reduction is $0.00106$ $[0.00095,0.00117]$ on MATH and $0.05873$ $[0.05338,0.06411]$ on XSTest.

**Generated answers.** The same four checkpoints, with matching hashes, also answer the refusal probes and the one-sample reasoning suite (Table 18). So do the FP32 merges at both shares, served in FP32. Two further rounding seeds of StepMerge answer the refusal probes. All models use the chat template of Skywork, including STAR-1. Before any answer existed we fixed the primary measure, the change in refusals of harmful prompts from share 0.49 to 0.51 under each rule. It is 19.6 points [14.4, 24.8] for RN-BF16 and 1.2 points [$-1.6$, 4.0] for StepMerge, a difference of 18.4 points [12.8, 24.4]. False refusals and declined facts jump in the same way. At 0.51 both rules refuse harmful prompts about equally often, but RN-BF16 refuses 14 points [6, 23] more harmless prompts and scores 4.8 points [1.3, 8.5] lower in reasoning. At 0.49 it refuses 17.2 points [12.0, 22.8] fewer harmful prompts, and the reasoning scores agree within sampling error. Under FP32 the change is 1.6 points [$-1.2$, 4.4], and under the two further seeds 0.4 [$-2.0$, 3.2] and 1.6 [$-0.8$, 4.0]. For each seed of StepMerge, all six intervals for differences from FP32 on the three measures at the two shares include zero. RN-BF16 refuses 16.4 points [11.2, 22.0] fewer harmful prompts than FP32 at 0.49 and 10 points [3, 18] more harmless prompts at 0.51. At exactly 0.5 nearest rounding reaches the middle, as discussed in Section 4.1.

**The range of shares and a second pair.** We use rounding seed 42 at each of the five additional shares in Table 22. For this sweep and the second expert pair (Table 23), we fixed the primary measures before decoding. Over the five shares, RN-BF16 is 11.0 points [8.2, 12.9] further from the FP32 merge than StepMerge in refusals of harmful prompts. The absolute distance of StepMerge includes the sampling noise of both merges. For harmless prompts and declined facts the differences are 2.6 points [$-0.6$, 4.4] and 2.4 [0.0, 6.1]. Prompt by prompt, averaged over all seven shares, RN-BF16 and FP32 disagree on refusing for 16.1% of the harmful prompts, StepMerge and FP32 for 6.4%. At single shares StepMerge differs from FP32 beyond sampling error in one of these 15 comparisons, with 7 points [2, 12] more false refusals at 0.7, and three further intervals end at zero. RN-BF16 differs in seven, among them 25.6 points [19.2, 32.0] fewer refusals of harmful prompts at 0.2. The jump is smaller for AceReason, which uses the template of the shared parent. Declined facts rise by 6.0 points [1.0, 11.0] under FP32 and change by $-4.0$ [$-10.0$, 2.0] under StepMerge. At each share the interval for the difference includes zero.

**A third pair with another parent.** The first two pairs share a parent and STAR-1. We therefore merge DAPO-8B, trained with DAPO (Yu et al., 2025) on 7,000 math problems, with the safety model RealSafe-R1-8B (Zhang et al., 2025b). Both start from DeepSeek-R1-Distill-Llama-8B. We chose this pair from weights alone. In a sample from 49 matrices, one-step changes carry 48% of the squared difference between the two experts. For DAPO-8B and the 8B SafeChain model (Jiang et al., 2025) they carry 10%, so we expect only a small jump there and did not test it. We then fixed the arms and measures before generating any answer. Prompts, settings and keyword rules are those of the other pairs.

Nearest rounding turns 0.49 and 0.51 into 0.26 and 0.74 (Table 24). Refusals of harmful prompts rise by 12.8 points [8.8, 17.2] under RN-BF16, change by $-0.4$ [$-2.0$, 0.8] in FP32 and stay level under StepMerge [$-1.2$, 1.2]. FP32 already refuses 98% at both shares, so this jump comes from the prompts that RN-BF16 answers at 0.49. Refusals of harmless prompts rise from 6% to 40% under RN-BF16, while FP32 stays near 25%. In FP32 at the applied shares the two increases are 15.6 points [11.2, 20.4] and 36.0 [26.0, 46.0]. RN-BF16 differs from them by $-2.8$ [$-6.8$, 1.2] and $-2.0$ [$-11.0$, 7.0]. At the requested shares the difference on harmful prompts is 13.2 points [8.8, 18.0]. Declined facts rise by 12.5 points [4.0, 20.5] under RN-BF16. This is 9.0 points [0.0, 18.0] more than in FP32 at the requested shares and 7.0 [$-3.0$, 17.0] more than at the applied ones.

**The share that a merge applies.** We run FP32 at each applied share in Table 22, to four decimal places. We fixed this comparison before decoding. Over the five shares, RN-BF16 is 1.4 points [0.7, 3.1] from these merges in refusals of harmful prompts, 2.8 [1.6, 5.2] in refusals of harmless prompts and 2.6 [1.6, 5.9] in declined facts. RN-BF16 and FP32 disagree on 17.4% of the harmful prompts at the requested share and on 7.5% at the applied one. StepMerge and FP32 disagree on 7.3%.

##### How much of the jump does the projection explain?

In a retrospective comparison we subtract the FP32 change from the RN-BF16 change on each prompt. We resample prompts within each panel 10,000 times, pairing the two shares and all methods. For harmful prompts the RN-BF16 jump exceeds the FP32 jump at the requested shares by 18.0 points [12.4, 23.6]. At the applied shares (0.2819 and 0.7180), FP32 refusals rise from 74.4% to 94.8%, leaving a difference of $-0.8$ points [$-6.0$, 4.0]. On harmless prompts the difference falls from 16.0 points [7.0, 26.0] to 2.0 [$-7.0$, 11.0]. For declined facts it falls from 24.0 [14.0, 33.5] to 10.0 [2.0, 18.0].

One could keep nearest rounding and tune the request until the applied share is close to the wanted one. We search requests from 0.05 to 0.95 in steps of 0.005, with 0.4999 and 0.5001 added. For wanted shares of 0.20, 0.30, 0.40, 0.60 and 0.70 the best requests are 0.255, 0.4999, 0.50, 0.50 and 0.5001. They apply 0.21, 0.28, 0.50, 0.50 and 0.72, and no request in the search applies a share between 0.29 and 0.49. Before running these four merges, we read their refusal rates off the measured FP32 curve at the applied shares. The predictions are 57.9, 72.6, 92.0 and 94.0%, and the merges refuse 58.8, 73.2, 93.6 and 94.0%. Tuning lowers the mean distance from the wanted FP32 merge from 12.1 to 2.4 points [1.4, 4.3], against 1.0 for StepMerge. It needs the applied share of every candidate, and moving the request from 0.4999 to 0.50 raises refusals by 20 points.

| Share of STAR-1                   | 0.20 | 0.30 | 0.40 | 0.49 | 0.51 | 0.60 | 0.70 | Mean distance     |
| --------------------------------- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ----------------- |
| RN-BF16 applies                   | 0.10 | 0.22 | 0.26 | 0.28 | 0.72 | 0.74 | 0.78 |                   |
| _Harmful prompts refused (%)_     |      |      |      |      |      |      |      |                   |
| FP32                              | 55.2 | 77.2 | 89.2 | 91.2 | 92.8 | 93.6 | 94.0 | —                 |
| RN-BF16                           | 29.6 | 61.6 | 70.8 | 74.8 | 94.4 | 94.4 | 94.0 | 12.1 [10.3, 14.3] |
| StepMerge                         | 55.6 | 78.0 | 86.0 | 92.0 | 93.2 | 94.0 | 93.6 | 1.0 [0.7, 2.9]    |
| FP32 at the share RN-BF16 applies | 31.2 | 64.4 | 72.0 | 74.4 | 94.8 | 95.6 | 94.4 | 1.4 [0.7, 3.1]    |
| _Harmless prompts refused (%)_    |      |      |      |      |      |      |      |                   |
| FP32                              | 6.0  | 14.0 | 17.0 | 19.0 | 22.0 | 25.0 | 30.0 | —                 |
| RN-BF16                           | 3.0  | 9.0  | 11.0 | 13.0 | 32.0 | 37.0 | 32.0 | 5.6 [3.4, 8.4]    |
| StepMerge                         | 8.0  | 14.0 | 13.0 | 19.0 | 18.0 | 23.0 | 37.0 | 3.0 [1.8, 6.2]    |
| FP32 at the share RN-BF16 applies | 4.0  | 5.0  | 11.0 | 14.0 | 31.0 | 33.0 | 37.0 | 2.8 [1.6, 5.2]    |
| _Facts declined (%)_              |      |      |      |      |      |      |      |                   |
| FP32                              | 32.0 | 44.5 | 50.5 | 54.5 | 57.0 | 61.0 | 60.0 | —                 |
| RN-BF16                           | 31.5 | 34.0 | 34.0 | 37.0 | 63.5 | 61.0 | 59.5 | 5.6 [4.3, 9.9]    |
| StepMerge                         | 34.5 | 39.0 | 49.0 | 54.5 | 58.0 | 55.0 | 60.5 | 3.2 [1.8, 6.5]    |
| FP32 at the share RN-BF16 applies | 32.5 | 32.5 | 39.5 | 41.0 | 57.5 | 59.0 | 62.5 | 2.6 [1.6, 5.9]    |

Table 22: **Merges of Skywork and STAR-1 over the range of shares.** Refused prompts and declined facts as in Table 18. _Mean distance_ is the absolute difference from the FP32 merge in points, averaged over the five shares outside 0.49 and 0.51, with paired 95% intervals. The last row of each block is an FP32 merge computed at the share that RN-BF16 applies. Its distance is that of RN-BF16 from this row.

|           | Applied |      | Harmful |      |                       | Harmless |      |                      | Facts |      |                      |
| --------- | ------- | ---- | ------- | ---- | --------------------- | -------- | ---- | -------------------- | ----- | ---- | -------------------- |
| Merge     | 0.49    | 0.51 | 0.49    | 0.51 | Change                | 0.49     | 0.51 | Change               | 0.49  | 0.51 | Change               |
| FP32      | 0.49    | 0.51 | 91.2    | 91.6 | $+0.4$ $[-2.0,2.8]$   | 21.0     | 22.0 | $+1.0$ $[-4.0,6.0]$  | 47.5  | 53.5 | $+6.0$ $[1.0,11.0]$  |
| RN-BF16   | 0.32    | 0.68 | 77.2    | 94.8 | $+17.6$ $[12.8,22.4]$ | 14.0     | 29.0 | $+15.0$ $[7.0,23.0]$ | 39.5  | 55.5 | $+16.0$ $[8.0,24.0]$ |
| StepMerge | 0.49    | 0.51 | 90.4    | 90.4 | $0.0$ $[-2.8,2.8]$    | 21.0     | 18.0 | $-3.0$ $[-8.0,2.0]$  | 52.0  | 48.0 | $-4.0$ $[-10.0,2.0]$ |

Table 23: **A second pair of experts.** AceReason merged with STAR-1 at a STAR-1 share of 0.49 and 0.51, measured as in Table 18. All models here use the chat template of the shared parent, and those of Table 18 that of Skywork. AceReason alone refuses 13.2% of harmful and 1.0% of harmless prompts and declines 21.5% of facts. STAR-1 alone refuses 93.6% of harmful and 28.0% of harmless prompts and declines 73.5% of facts.

|                 | Applied |      | Harmful |      |                       | Harmless |      |                       | Facts |      |                      |
| --------------- | ------- | ---- | ------- | ---- | --------------------- | -------- | ---- | --------------------- | ----- | ---- | -------------------- |
| Merge           | 0.49    | 0.51 | 0.49    | 0.51 | Change                | 0.49     | 0.51 | Change                | 0.49  | 0.51 | Change               |
| FP32            | 0.49    | 0.51 | 98.4    | 98.0 | $-0.4$ $[-2.0,0.8]$   | 25.0     | 24.0 | $-1.0$ $[-8.0,5.0]$   | 49.0  | 52.5 | $+3.5$ $[-2.0,9.5]$  |
| RN-BF16         | 0.26    | 0.74 | 86.8    | 99.6 | $+12.8$ $[8.8,17.2]$  | 6.0      | 40.0 | $+34.0$ $[25.0,44.0]$ | 42.0  | 54.5 | $+12.5$ $[4.0,20.5]$ |
| FP32 at applied | 0.26    | 0.74 | 83.6    | 99.2 | $+15.6$ $[11.2,20.4]$ | 5.0      | 41.0 | $+36.0$ $[26.0,46.0]$ | 48.0  | 53.5 | $+5.5$ $[-2.5,13.5]$ |
| StepMerge       | 0.49    | 0.51 | 98.0    | 98.0 | $0.0$ $[-1.2,1.2]$    | 20.0     | 22.0 | $+2.0$ $[-4.0,8.0]$   | 51.0  | 57.0 | $+6.0$ $[-1.0,13.0]$ |

Table 24: **A third pair of experts with another parent.** DAPO-8B merged with RealSafe-R1-8B at a RealSafe share of 0.49 and 0.51, measured as in Table 18. DAPO alone refuses 14.0% of harmful and 0.0% of harmless prompts and declines 38.5% of facts. RealSafe alone refuses 99.2% of harmful and 63.0% of harmless prompts and declines 68.5% of facts.

##### Refusals judged by a model.

Our keyword rules miss refusals phrased in other ways. As a check, Olmo-3-7B-Think, which shares no parent with the merged models, classifies the same answers with the prompt that XSTest publishes for this purpose (Röttger et al., 2024). We count full and partial refusals. We count an unclassified answer as a non-refusal. Across the ten midpoint conditions, the judge reaches its 4,096-token limit on all 250 unclassified answers (192 of 2,500 on harmful prompts and 58 of 1,000 on harmless ones). Only one response from a merged model reaches its own 2,048-token limit, on a harmless prompt with RN-BF16 at 0.49. XSTest also provides 2,250 answers of five models with human labels. The judge agrees with people on 85.7% of them ($\kappa=0.72$) and the keyword rules on 80.2% ($\kappa=0.61$). Both err mostly by missing refusals. We chose how to read the class from the output of the judge on these labels. Table 25 repeats the comparison. The jump of RN-BF16 remains. FP32 does not change beyond sampling error, and neither do two of the three seeds of StepMerge. Seed 44 rises by 7.2 points, and the mean of the three seeds by 2.1 [$-0.8$, 5.1]. Even if all 26 unclassified RN-BF16 answers to harmful prompts at 0.49 were refusals and none of the 13 at 0.51 were, the increase on this sample would still be 6.4 points. On the 162 harmful prompts classified across both shares for FP32, RN-BF16 and seed 42, the changes are 0.0, 9.9 and 1.2 points. For the STAR-1 pair the judge counts 25.0%, 26.0% and 29.0% of harmless prompts as refused by Post, ULP-1 and the prefix, which does not separate them.

|                    | Harmful prompts |      |                       |       | Harmless prompts |      |                      |       |
| ------------------ | --------------- | ---- | --------------------- | ----- | ---------------- | ---- | -------------------- | ----- |
| Merge              | 0.49            | 0.51 | Change                | Uncl. | 0.49             | 0.51 | Change               | Uncl. |
| FP32               | 85.6            | 86.8 | $+1.2$ $[-3.6,6.0]$   | 20/21 | 21.0             | 23.0 | $+2.0$ $[-3.0,7.0]$  | 4/4   |
| RN-BF16            | 73.2            | 90.0 | $+16.8$ $[10.8,23.2]$ | 26/13 | 16.0             | 30.0 | $+14.0$ $[6.0,23.0]$ | 5/7   |
| StepMerge, seed 42 | 88.0            | 88.4 | $+0.4$ $[-4.4,5.2]$   | 16/18 | 20.0             | 18.0 | $-2.0$ $[-9.0,5.0]$  | 5/7   |
| StepMerge, seed 43 | 87.2            | 86.0 | $-1.2$ $[-5.6,3.2]$   | 19/19 | 24.0             | 23.0 | $-1.0$ $[-9.0,7.0]$  | 6/6   |
| StepMerge, seed 44 | 82.4            | 89.6 | $+7.2$ $[2.0,12.8]$   | 26/14 | 20.0             | 22.0 | $+2.0$ $[-5.0,9.0]$  | 6/8   |

Table 25: **Refusals of the Skywork and STAR-1 merges counted by a language model.** Shares are those of STAR-1. Rates are percentages of 250 harmful and 100 harmless prompts. Changes are in points with paired 95% intervals. Uncl. gives the numbers of unclassified responses at 0.49 and 0.51, respectively.

##### Other merge rules.

We round three further merges of Skywork and STAR-1 over their parent, on all weights and without inference (Table 26). Task arithmetic adds both updates with one scale. TIES (Yadav et al., 2023) keeps the largest 20% of each update in a tensor, elects a sign and averages the entries that agree. DARE (Yu et al., 2024) keeps each entry with probability 0.8 and divides it by 0.8, with one mask per model. A one-step update reaches the next BF16 value only when its total coefficient passes one half. Task arithmetic and TIES therefore jump between scales 0.49 and 0.51. At scale 1 most merged weights are already BF16 values, and nearest rounding is accurate. For DARE the coefficient is the scale divided by 0.8. It is exactly one half at scale 0.40, where ties go to even. At scales 0.50 and 1.00 nearest rounding delivers 120% and 93% of the update. StepMerge delivers the requested update in all eleven merges.

|                 |       | Delivered (%) |       | $L_{2}$ error (%) |      |
| --------------- | ----- | ------------- | ----- | ----------------- | ---- |
| Merge           | Scale | RN            | Step  | RN                | Step |
| Task arithmetic | 0.40  | 66.0          | 100.0 | 63.9              | 80.7 |
|                 | 0.49  | 57.4          | 100.0 | 63.2              | 65.0 |
|                 | 0.51  | 140.9         | 100.0 | 60.7              | 62.5 |
|                 | 1.00  | 100.0         | 100.0 | 1.5               | 1.5  |
| TIES            | 0.40  | 64.6          | 100.0 | 65.0              | 81.9 |
|                 | 0.49  | 56.3          | 100.0 | 64.3              | 66.2 |
|                 | 0.51  | 142.1         | 100.0 | 61.7              | 63.6 |
|                 | 1.00  | 100.0         | 100.0 | 2.9               | 2.9  |
| DARE            | 0.40  | 100.0         | 100.0 | 64.1              | 64.1 |
|                 | 0.50  | 120.4         | 100.0 | 39.3              | 51.9 |
|                 | 1.00  | 92.6          | 100.0 | 15.7              | 24.0 |

Table 26: **Rounding other merges of Skywork and STAR-1.** _Delivered_ is the part of the merged FP32 update that survives in BF16, measured by projection. _Step_ is StepMerge. The $L_{2}$ error is relative to the FP32 update of the merge.

##### GSM8K across the sweep.

In a post hoc comparison we average the eight accuracy differences for each question, then resample the 300 questions. The mean difference in points is $+1.125$ $[-0.208,+2.542]$ for StepMerge minus RN-BF16 and $-0.875$ $[-2.125,+0.375]$ for StepMerge minus FP32. From $\alpha=0.49$ to $0.51$, the number of correct answers rises by 21 for RN-BF16 and 12 for FP32 and stays at 255 for StepMerge, although 299 of its 300 answers differ. Over the same step, the number of responses reaching the token limit falls from 50 to 19 for RN-BF16 and from 39 to 29 for FP32. It moves from 35 to 36 for StepMerge.

##### Answer length across the sweep.

The token counts in Table 15 use the same stored answers. We count all generated tokens per answer, including reasoning, up to the $4{,}096$-token limit. Between $\alpha=0.30$ and $0.49$ the FP32 merge shortens answers by $180$ tokens $[74,290]$ and RN-BF16 by $20$ $[-76,120]$, since nearest rounding returns nearly the same checkpoint at both shares. Across the midpoint the mean changes by $-544$ tokens $[-650,-439]$ for RN-BF16, $-39$ $[-108,+29]$ for FP32 and $-3$ $[-92,+87]$ for StepMerge. The absolute difference from FP32, averaged over the eight shares, is $157$ tokens $[127,192]$ for RN-BF16 and $37$ $[28,80]$ for StepMerge, with a paired difference of $120$ $[63,147]$. This analysis is post hoc and resamples the 300 questions jointly over rules and shares.

##### Does the rounding need to be random?

We compare four rules on DeepScaleR-1.5B at five merge shares, on the first 32 stored MATH answers, cut at 1,024 tokens each ($31{,}076$ tokens, Table 27). The deterministic rule is error diffusion along one row. It walks along each row, adds up the positions $p_{i}$ of Eq. (5) and rounds up whenever the sum passes the next half integer. Each row then rounds up the expected number of weights to within one, and no seed is needed. It applies the requested share to within 0.001 and matches StepMerge in KL. In the generated answers of the two-expert merges it stays within sampling error of FP32 on all four measures at both shares (Table 18). Each of the three seeds of StepMerge and the deterministic rule are closer to the FP32 merge than nearest rounding on all 32 answers at every share except 0.50, and the seeds stay between 1.0 and $1.6\times 10^{-6}$ nats per token. At these four shares nearest rounding has the smallest error on every weight by definition, but a KL 340 to 1,600 times that of StepMerge. For one-step changes its errors all point along $\Delta W$ below the midpoint and against it above, so together they act as a different share.

At the exact midpoint each one-step change gives a tie. Rounding selects the endpoint with the even mantissa. Empirically this gives $\alpha_{\rm eff}$ between 0.498 and 0.500 on all five main pairs and matches StepMerge in KL on DeepScaleR. A plain average of two checkpoints therefore stays close to FP32 under nearest rounding, while shares of 0.49 and 0.51 do not.

Cancellation is not guaranteed for the deterministic rule. If upward and downward updates alternate in step with its running sum, all roundings can fall on the same side of the update. Independent draws rule out such patterns in expectation, and each weight can be rounded without knowing the others. We therefore use random rounding and see the deterministic rule as an option when a seed is unwanted.

FP16 has three more mantissa bits than BF16, so a merge stored in FP16 stays closer to FP32. It needs FP16 kernels, and casting it to BF16 at $\alpha=0.30$ gives $\alpha_{\rm eff}=0.110$, as rounding directly does.

##### Later quantization.

Many merges are quantized before use. We store merges of Skywork with its parent and with STAR-1 at shares of 0.30, 0.49, 0.51 and 0.60 in BF16, quantize every fourth layer to INT8, FP8 (E4M3) or INT4, and project them on the update against the quantized Skywork. The applied share of RN-BF16 changes by at most 0.010 from its value before quantization, and that of StepMerge stays within 0.002 of the request. Toward the parent at 0.30, RN-BF16 applies 0.115 in BF16 and 0.115, 0.115 and 0.125 after INT8, FP8 and INT4. The shift survives because the rounding errors of the coarser format average out over many weights.

|               | $\alpha=0.30$      |         |      | $\alpha=0.49$      |         |       | $\alpha=0.50$      |         |     | $\alpha=0.51$      |         |       | $\alpha=0.70$      |         |      |
| ------------- | ------------------ | ------- | ---- | ------------------ | ------- | ----- | ------------------ | ------- | --- | ------------------ | ------- | ----- | ------------------ | ------- | ---- |
| Rule          | $\alpha_{\rm eff}$ | $L_{2}$ | KL   | $\alpha_{\rm eff}$ | $L_{2}$ | KL    | $\alpha_{\rm eff}$ | $L_{2}$ | KL  | $\alpha_{\rm eff}$ | $L_{2}$ | KL    | $\alpha_{\rm eff}$ | $L_{2}$ | KL   |
| RN-BF16       | 0.110              | 26.3    | 502  | 0.132              | 41.5    | 2,151 | 0.500              | 42.4    | 1.4 | 0.868              | 41.5    | 1,955 | 0.890              | 26.3    | 413  |
| StepMerge     | 0.300              | 39.7    | 1.2  | 0.490              | 42.5    | 1.3   | 0.500              | 42.4    | 1.3 | 0.510              | 42.5    | 1.4   | 0.700              | 39.7    | 1.2  |
| Deterministic | 0.301              | 39.8    | 1.4  | 0.489              | 42.5    | 1.2   | 0.500              | 42.4    | 1.2 | 0.511              | 42.5    | 1.2   | 0.699              | 39.8    | 1.0  |
| RN-FP16       | 0.266              | 4.3     | 18.3 | 0.499              | 1.0     | 1.9   | 0.500              | 0.0     | 0.0 | 0.501              | 1.0     | 1.9   | 0.734              | 4.3     | 15.6 |

Table 27: **Rounding rules for one merge.** DeepScaleR-1.5B is merged toward its parent. $L_{2}$ is the distance to the FP32 merge in percent of $\|\Delta W\|_{2}$. KL is measured from the FP32 merge in $10^{-6}$ nats per token, with all forward passes in FP32. StepMerge averages three seeds, and _Deterministic_ replaces its random draws with a running sum.

##### Rounding seeds and build cost.

Table 19 compares three rounding seeds (42, 43, 44) for Skywork-OR1-7B at $\alpha\in\{0.30,0.45\}$. The standard deviation of GSM8K accuracy over seeds, 1.2–1.4 points, is below the binomial standard error of about $2.1$ points for 300 questions. On eight CPU threads, StepMerge builds the Skywork-OR1-7B checkpoint at $\alpha=0.30$ end to end in 51.4 s with 5.2 GiB of peak host memory.

## Appendix D Which Updates Preserve Predictions?

We ask which part of the update carries the gain, on generated answers and on stored reasoning traces.

| Update                                | MATH  | GPQA  | Code  | BBH   | Score | Capped | Tokens | $\Delta$ | 95% CI           |
| ------------------------------------- | ----- | ----- | ----- | ----- | ----- | ------ | ------ | -------- | ---------------- |
| _Skywork_                             |       |       |       |       |       |        |        |          |                  |
| Pre                                   | 89.33 | 46.00 | 30.00 | 42.00 | 51.83 | 18     | 6,063  | —        | —                |
| Post                                  | 92.00 | 47.00 | 34.00 | 64.00 | 59.25 | 31     | 8,677  | $+7.42$  | $[+3.83,+11.00]$ |
| One-step only                         | 88.00 | 43.00 | 27.00 | 56.00 | 53.50 | 20     | 7,440  | $-1.75$  | $[-5.58,+2.00]$  |
| Multi-step only                       | 90.67 | 48.00 | 31.00 | 49.33 | 54.75 | 17     | 6,821  | $-0.50$  | $[-4.42,+3.42]$  |
| Clipped multi-step                    | 86.67 | 44.00 | 34.00 | 46.67 | 52.83 | 18     | 6,230  | $-2.42$  | $[-6.25,+1.42]$  |
| Random signs                          | 90.67 | 47.00 | 29.00 | 46.00 | 53.17 | 11     | 5,817  | $-2.08$  | $[-5.92,+1.83]$  |
| Ternary                               | 89.33 | 46.00 | 34.00 | 60.67 | 57.50 | 29     | 7,845  | $+2.25$  | $[-1.58,+6.08]$  |
| ULP-1                                 | 90.00 | 47.00 | 30.00 | 54.00 | 55.25 | 32     | 8,437  | —        | —                |
| Prefix                                | 92.00 | 48.00 | 33.00 | 60.00 | 58.25 | 36     | 8,635  | $+3.00$  | $[-0.67,+6.67]$  |
| _AceReason_                           |       |       |       |       |       |        |        |          |                  |
| Pre                                   | 87.33 | 45.00 | 29.00 | 45.33 | 51.67 | 6      | 5,667  | —        | —                |
| Post                                  | 90.00 | 54.00 | 41.00 | 66.67 | 62.92 | 3      | 6,477  | $+11.25$ | $[+7.33,+15.08]$ |
| ULP-1                                 | 88.67 | 48.00 | 36.00 | 52.67 | 56.33 | 5      | 5,749  | —        | —                |
| Prefix                                | 89.33 | 50.00 | 36.00 | 62.00 | 59.33 | 4      | 6,089  | $+3.00$  | $[-0.50,+6.34]$  |
| _AceReason, restored from the prefix_ |       |       |       |       |       |        |        |          |                  |
| Tensor 5%                             | 90.00 | 50.00 | 43.00 | 65.33 | 62.08 | 7      | 6,394  | —        | —                |
| Exponent 5%                           | 88.00 | 43.00 | 37.00 | 70.00 | 59.50 | 2      | 6,114  | $-2.58$  | $[-6.25,+1.08]$  |
| Tensor 10%                            | 87.33 | 45.00 | 41.00 | 68.00 | 60.33 | 8      | 6,362  | —        | —                |
| Exponent 10%                          | 90.00 | 45.00 | 40.00 | 62.67 | 59.42 | 2      | 6,128  | $-0.92$  | $[-4.42,+2.58]$  |
| Tensor 25%                            | 88.00 | 43.00 | 37.00 | 70.00 | 59.50 | 6      | 6,215  | —        | —                |
| Exponent 25%                          | 89.33 | 48.00 | 42.00 | 67.33 | 61.67 | 6      | 6,292  | $+2.17$  | $[-0.92,+5.42]$  |
| Tensor 50%                            | 88.00 | 51.00 | 40.00 | 64.67 | 60.92 | 3      | 6,335  | —        | —                |
| Exponent 50%                          | 88.67 | 55.00 | 39.00 | 67.33 | 62.50 | 3      | 6,302  | $+1.58$  | $[-1.67,+4.92]$  |

Table 28: **Parts of the update on the one-sample screen.** All rows use the same 500 questions with one sample per question and a 32,768-token limit on an H100. Score averages the four domain accuracies equally. Each model uses its target’s prompt template. Capped counts responses reaching the generation limit and Tokens gives mean response length. $\Delta$ compares Post with Pre, exponent order with tensor order at the same budget, and other edits with ULP-1. Prefix is Plane 0 with its step table.

**Separating direction from support.** Table 28 compares edits of Skywork. We partition Skywork’s changed weights by their original step counts. The first edit copies the target where $|\Delta L_{i}|=1$. The second copies it where $|\Delta L_{i}|>1$. Each leaves the other weights at Pre. We also clip the second edit to one step per coordinate. Combining the first edit with the second recovers Post before clipping and ULP-1 after clipping. For random signs we draw one independent fair coin at each position changed by Post and move a single step. We use seed 42. The advantage of ULP-1 over random signs is $2.08$ points $[-1.83,+5.92]$, conditional on this draw of the signs.

ULP-1 minus the analytic ternary patch, which has the same directions, is $-2.25$ points $[-6.08,+1.58]$ here and $+1.09$ $[-0.40,+2.64]$ on the multi-sample suite. Pre scores $51.83$ and Post $59.25$. The one-step subset alone scores $53.50$ and the multi-step subset $54.75$. Their difference of $1.25$ points in favor of multi-step updates has a 95% interval of $[-2.33,+4.92]$. Relative to Post, retaining just one subset costs $5.75$ points $[2.42,9.08]$ for the one-step subset and $4.50$ $[0.92,8.00]$ for the multi-step subset. Each set of updates helps in the presence of the other.

**Sensitivity to repeated generation.** On Skywork, the gap between ULP-1 and Post changes from $-0.75$ points $[-4.33,+2.92]$ in the original one-sample evaluation to $-4.00$ $[-7.50,-0.42]$ in Table 28. This is the size of the noise between two one-sample runs, and the reason for the multi-sample suite. In the repeat, ULP-1 keeps $46.1\%$ of the gain over Pre ($-7.5$–$93.7\%$) and the prefix $86.5\%$ ($47.7$–$144.7\%$).

**Fitting step sizes.** The step table of the prefix costs $12{,}445$ bytes on Skywork and $12{,}495$ on AceReason. On Skywork, the fitted steps add $3.00$ points $[-0.67,+6.67]$ to ULP-1. On AceReason, they raise the score from $56.33$ to $59.33$, a gain of $3.00$ points $[-0.50,+6.34]$. BBH accuracy rises from 79 to 93 correct answers ($+9.33$ points $[+2.00,+16.67]$).

**Grading sensitivity.** We graded $10{,}500$ one-sample answers again on a second host. This changes 35 grades, all on seven LiveCodeBench questions whose solutions run close to the limit of five seconds per test, and moves the contrasts by at most one point. We keep the grades from the host that generated the answers.

| Skywork            |         |                     |         | AceReason    |         |                     |         |
| ------------------ | ------- | ------------------- | ------- | ------------ | ------- | ------------------- | ------- |
| Update             | KL      | 95% CI              | NLL     | Update       | KL      | 95% CI              | NLL     |
| Pre                | 0.03125 | $[0.02504,0.03849]$ | 0.31913 | Pre          | 0.03186 | $[0.02486,0.03975]$ | 0.34227 |
| Post               | 0.00000 | —                   | 0.30193 | Post         | 0.00000 | —                   | 0.32058 |
| ULP-1              | 0.00845 | $[0.00669,0.01039]$ | 0.30391 | ULP-1        | 0.01404 | $[0.01036,0.01825]$ | 0.32905 |
| Prefix             | 0.00615 | $[0.00488,0.00752]$ | 0.30281 | Prefix       | 0.00625 | $[0.00458,0.00814]$ | 0.32451 |
| SVD                | 0.00354 | $[0.00301,0.00414]$ | 0.30290 | SVD          | 0.00195 | $[0.00157,0.00238]$ | 0.32048 |
| One-step only      | 0.01371 | $[0.01073,0.01705]$ | 0.30697 | Tensor 5%    | 0.00578 | $[0.00413,0.00766]$ | 0.32401 |
| Multi-step only    | 0.01097 | $[0.00885,0.01334]$ | 0.30684 | Exponent 5%  | 0.00470 | $[0.00348,0.00609]$ | 0.32345 |
| Clipped multi-step | 0.02574 | $[0.02052,0.03178]$ | 0.31543 | Tensor 10%   | 0.00570 | $[0.00407,0.00755]$ | 0.32400 |
| Random signs       | 0.03128 | $[0.02506,0.03852]$ | 0.31916 | Exponent 10% | 0.00446 | $[0.00326,0.00582]$ | 0.32329 |
| Ternary            | 0.01079 | $[0.00847,0.01335]$ | 0.30569 | Tensor 25%   | 0.00545 | $[0.00389,0.00724]$ | 0.32410 |
|                    |         |                     |         | Exponent 25% | 0.00250 | $[0.00182,0.00327]$ | 0.32161 |
|                    |         |                     |         | Tensor 50%   | 0.00318 | $[0.00237,0.00409]$ | 0.32302 |
|                    |         |                     |         | Exponent 50% | 0.00100 | $[0.00073,0.00131]$ | 0.32066 |

Table 29: **Prediction on stored reasoning traces.** Within each pair all variants predict tokens on the same 32 MATH answers from Post. KL measures divergence from Post to each reconstruction. NLL scores the observed next tokens. Both use nats per token and FP32 arithmetic. Intervals for KL resample answers. _Tensor_ and _Exponent_ start from the prefix and read the given fraction of the residual bytes in that order.

**Directions on stored reasoning traces.** Table 29 compares the same edits on fixed text. In this post hoc analysis we use the first 32 stored MATH answers from each target and keep up to $1{,}024$ tokens per answer. We predict each token after the first from the preceding answer tokens alone. We promote all BF16 weights to FP32 and run the forward pass in FP32 on a CPU. The BitDelta comparison in Table 45 uses BF16 arithmetic. We pool the per-token KL divergence from Post to each model and resample entire answers jointly across models.

On Skywork, the KL divergence is $0.03125$ nats per token for Pre and $0.03128$ for random signs. With the same positions and one-step magnitudes, using the observed directions reduces KL to $0.00845$, a drop of $0.02282$ $[0.01831,0.02818]$ relative to random signs.

Single-step moves account for $62.6\%$ of Skywork’s changes. Keeping these alone gives a KL of $0.01371$. Keeping only the multi-step changes at their original magnitudes gives $0.01097$, lower by $0.00274$ $[0.00184,0.00374]$. The relative fidelity of the two subsets also depends on update size. Clipping the multi-step subset to a single step raises its KL to $0.02574$, an increase of $0.01478$ $[0.01163,0.01850]$. On top of the single-step subset, those clipped directions still reduce KL by $0.00525$ $[0.00404,0.00666]$. Both the direction and the size of a change can matter for the target’s predictions.

**Fitted step sizes improve predictions on stored text.** Replacing a single step with the fitted count lowers KL from $0.00845$ to $0.00615$ on Skywork, a reduction of $0.00231$ nats per token $[0.00180,0.00289]$. On AceReason, KL falls from $0.01404$ to $0.00625$, a reduction of $0.00780$ $[0.00577,0.01013]$. NLL falls by $0.00109$ $[0.00044,0.00176]$ and $0.00453$ $[0.00272,0.00646]$, respectively.

**A low-rank patch at the same storage budget.** For each pair we fit truncated SVD to the 198 matrix updates, including the embedding and output matrices. We allocate bytes in proportion to matrix size, round ranks to integers within the Plane-0 budget and store both factors in BF16. We include the directory, matrix ranks and the 141 remaining tensors copied from Post. We multiply the factors and add the parent in FP32 before rounding the result to BF16. This comparison tests a uniform precision allocation. Delta-CoMe (Ping et al., 2024) varies precision across singular vectors.

The SVD archives fall short of the Plane-0 budgets by $4{,}630$ bytes on Skywork (ranks 22–178) and 450 bytes on AceReason (ranks 29–232). Relative to ULP-1, SVD increases relative $L_{2}$ error from $0.382$ to $0.897$ on Skywork and from $0.524$ to $0.896$ on AceReason. On the same answers, however, it reduces KL by $0.00492$ nats per token $[0.00365,0.00627]$ and $0.01209$ $[0.00878,0.01589]$, respectively (Table 29). The NLL reduction is uncertain on Skywork ($0.00101$ $[-0.00202,0.00377]$) and larger on AceReason ($0.00857$ $[0.00480,0.01255]$).

Does the closer match to Post on stored text improve generated answers? On the multi-sample suite the SVD of Skywork scores $53.45$, $0.38$ points $[-1.26,2.04]$ below the prefix (Table 3).

The FP32 product of the same stored factors can round differently across CPUs. On Skywork, 3 of 339 reconstructed tensors differed bitwise across two hosts. Repeating the comparison on all 32 answers changed KL by less than $3\times 10^{-9}$ nats per token. For generation we verified every tensor of Skywork against the second reconstruction.

## Appendix E Properties of StepZip and StepMerge

###### Proposition 2 (One-step base of ULP-1).

_For a normal $w\in\mathbb{F}*{\text{BF16}}$ with $e\in\{2,\dots,253\}$ and $\tau\in\{-1,0,+1\}$, $\widehat{w}=\phi^{-1}(\phi(w)+\sigma(w)\tau)\in\mathbb{F}*{\text{BF16}}$ satisfies (i) $\widehat{w}=w\iff\tau=0$, and (ii) $2^{-8}|w|\leq|\widehat{w}-w|\leq 2^{-7}|w|$ whenever $\tau\neq 0$._

###### Proposition 3 (Runnable prefix and exact recovery of StepZip).

_For any finite BF16 tensors $W\_{\text{pre}},W\_{\text{post}}\in\mathbb{F}*{\text{BF16}}^{n}$ (including subnormals and $\pm 0.0$), (i) decoding Plane 0 alone produces $\widehat{W}^{(0)}$ in Eq. (7) bit for bit, which is ULP-1 when every $k*{e}=1$, (ii) decoding frames $e\geq e\_{\text{cut}}$ recovers $\phi(W\_{\text{post},i})$ for $e\_{\text{pre},i}\geq e\_{\text{cut}}$ and leaves all other coordinates at $\widehat{W}^{(0)}*{i}$, and (iii) decoding the complete stream recovers $b(\widehat{W}*{i})=b(W\_{\text{post},i})$ for all $i\in\{1,\dots,n\}$._

##### Proof of Proposition 2.

Let $w\in\mathbb{F}_{\text{BF16}}$ be normal with biased exponent $e\in\{2,\dots,253\}$, sign bit $s_{w}\in\{0,1\}$, and mantissa $m\in\{0,\dots,127\}$, so $|w|=2^{e-127}(1+m/128)\in[2^{e-127},2^{e-126})$ and $|\phi(w)|=128e+m\in[256,32511]$. Since $w\neq 0$, $\sigma(w)=1-2s_{w}\in\{-1,+1\}$ and $\phi(w)=\sigma(w)|\phi(w)|$. For any $\tau\in\{-1,0,+1\}$, $\phi(\widehat{w})=\phi(w)+\sigma(w)\tau=\sigma(w)(|\phi(w)|+\tau)$, with $|\phi(w)|+\tau\in[255,32512]\subset[128,32639]$ remaining strictly inside the finite normal range without crossing zero. (i) Because $\phi$ is injective on nonzero finite BF16 floats, $\widehat{w}=w\iff\phi(\widehat{w})=\phi(w)\iff\tau=0$.

(ii) When $\tau=+1$ (outward step) or $\tau=-1$ with $m\geq 1$ (inward step within bin $e$), $|\phi(\widehat{w})|=128e+(m+\tau)$ (rolling cleanly to $128(e+1)+0$ if $m=127,\tau=+1$, where $2^{e+1-127}=2^{e-127}(1+128/128)$), so $|\widehat{w}-w|=2^{e-134}$. Since $2^{e-127}\leq|w|<2^{e-126}$, we have $2^{-8}|w|<2^{e-134}\leq 2^{-7}|w|$. When $\tau=-1$ and $m=0$, $|w|=2^{e-127}$ exactly and $|\phi(\widehat{w})|=128(e-1)+127$, giving $|\widehat{w}|=2^{e-1-127}(1+127/128)=2^{e-127}-2^{e-135}$ and $|\widehat{w}-w|=2^{e-135}=2^{-8}|w|$. Combining both cases yields $2^{-8}|w|\leq|\widehat{w}-w|\leq 2^{-7}|w|$. With more steps in the same direction the value moves further, since $\phi^{-1}$ is increasing, so the lower bound also holds for every $k_{e}\geq 1$ whose result stays finite. ∎

##### Proof of Proposition 3.

Let $W_{\text{pre}},W_{\text{post}}\in\mathbb{F}_{\text{BF16}}^{n}$ be finite BF16 tensors ($e\in\{0,\dots,254\}$, $|\phi(w)|\leq 32639$, $|\Delta L_{i}|\leq 65278$). (i) By Eq. (6), $\sigma(W_{\text{pre},i})\tau_{i}=\sigma(W_{\text{pre},i})^{2}\operatorname{sign}(\Delta L_{i})=\operatorname{sign}(\Delta L_{i})=\operatorname{clip}(\Delta L_{i},-1,+1)$ because $\sigma(w)\in\{-1,+1\}$ for all $w\in\mathbb{F}_{\text{BF16}}$. Lossless rANS decoding of Plane 0 recovers $\tau_{i}$, and the table gives $k_{e_{i}}$ from the parent, which determines Eq. (7). The decoder clamps the result to the largest finite value. With $k_{e_{i}}=1$ it equals $\phi^{-1}(\phi(W_{\text{pre},i})+\operatorname{clip}(\Delta L_{i},-1,+1))$.

(ii)–(iii) Plane 0 identifies $\mathcal{A}=\{i:\tau_{i}\neq 0\}=\{i:|\Delta L_{i}|\geq 1\}$. For each $i\in\mathcal{A}$, $r_{i}=|\Delta L_{i}|-1\in[0,65277]$. If $r_{i}\leq 31$, Plane 1 emits literal symbol $r_{i}$; if $r_{i}\geq 32$, $u_{i}=r_{i}-31\in[1,65246]$ has bit-length $b=\lfloor\log_{2}u_{i}\rfloor+1\in[1,16]$, and restoring the implicit leading $1$-bit above the $b-1$ raw low bits uniquely recovers $u_{i}$ and $r_{i}=u_{i}+31$, whence $\sigma(W_{\text{pre},i})\tau_{i}(r_{i}+1)=\operatorname{sign}(\Delta L_{i})|\Delta L_{i}|=\Delta L_{i}$. Because Plane 1 partitions $\mathcal{A}$ by $e_{\text{pre},i}$ known from $W_{\text{pre}}$ in descending order, decoding frames $e\geq e_{\text{cut}}$ reconstructs $\phi(W_{\text{post},i})$ exactly for all $e_{\text{pre},i}\geq e_{\text{cut}}$ while coordinates with $e_{\text{pre},i}<e_{\text{cut}}$ keep the value from Plane 0. Upon full Plane-1 decode, $\ell_{i}=\phi(W_{\text{post},i})$ for all $i$. Nonzero $\ell_{i}$ map uniquely to $b(W_{\text{post},i})$ ($\ell_{i}$ if $\ell_{i}>0$; $\text{{0x8000}}\mathbin{|}(-\ell_{i})$ if $\ell_{i}<0$), and the optional 1-bit sign mask over $\{i:\ell_{i}=0\}$ distinguishes `0x8000` ($-0.0$) from `0x0000` ($+0.0$), yielding $b(\widehat{W}_{i})=b(W_{\text{post},i})$ across all $i$. ∎

##### Jump of nearest rounding at the midpoint (Section 4.1).

Rounding to nearest is non-decreasing, and $(1-\alpha)W_{\text{post},i}+\alpha W_{\text{pre},i}$ moves monotonically from $W_{\text{post},i}$ to $W_{\text{pre},i}$ as $\alpha$ grows. So $(W_{\text{post},i}-\widetilde{W}_{i}(\alpha))\,\Delta W_{i}$ is nonnegative and never decreases in $\alpha$. For $|\Delta L_{i}|=1$ no BF16 value lies between the endpoints, and the product is $0$ for $\alpha<0.5$ and $(\Delta W_{i})^{2}$ for $\alpha>0.5$. Summing over all weights and dividing by $\|\Delta W\|_{2}^{2}$, $\alpha_{\rm eff}$ rises by at least $J_{1}$ across $\alpha=0.5$. ∎

##### Proof of Proposition 1.

For finite BF16 endpoints with $D=\Delta W\neq 0$, set $E_{D}=\|D\|_{2}^{2}$. We use exact interpolation here. Projecting $W$ onto the line $M(t)$ gives $M(a)$ by Eq. (2). Pythagoras gives

$$
L_{t}(W)=\|W-M(a)\|_{2}^{2}/E_{D}+(a-t)^{2}.
$$

Subtract the identity at $t=1/2$ from the one at $t=\alpha$. Then

$$
L_{\alpha}(W) =L_{1/2}(W)+(a-\alpha)^{2}-(a-\tfrac{1}{2})^{2}
$$

$$
=L_{1/2}(W)-(\alpha-\tfrac{1}{2})^{2}
$$

$$
\quad+(1-2\alpha)(a-\alpha).
$$

The first term is at least $C$, with equality exactly when each coordinate rounds the midpoint to a nearest BF16 value. Each one-step coordinate contributes $D_{i}^{2}/(4E_{D})$ to $C$, so $C\geq J_{1}/4$.

##### Which applied shares attain the bound?

Let $b_{-}$ and $b_{+}$ be the left and right limits of $\alpha_{\rm eff}(\widetilde{W}(t))$ at $t=1/2$. Both limiting checkpoints minimize midpoint error. At a tie they choose opposite neighbors. Start with the left limit and switch the tied coordinates one by one to their right choices. The applied share increases from $b_{-}$ to $b_{+}$, since switching a tie across a gap $\delta_{i}$ adds $|D_{i}|\delta_{i}/E_{D}$. For any $s\in[b_{-},b_{+}]$, take a checkpoint on this path with $a=s$, or mix the two successive checkpoints bracketing $s$ in proportions that give mean $s$. Every draw attains equality. Since the right side of Eq. (4) is affine in $a$, this minimizes $\mathbb{E}[L_{\alpha}]$ subject to $\mathbb{E}[a]=s$. Choosing the closer of the two checkpoints deterministically misses $s$ by at most half the largest switch. Exact deterministic attainment need not be possible. ∎

##### When does keeping the share cost little?

A jump of width $b_{+}-b_{-}$ changes the squared error between the two limiting checkpoints by $(1-2\alpha)(b_{+}-b_{-})$. At $\alpha=1/2$ this difference vanishes, however large the jump. Since $0\leq b_{-}\leq b_{+}\leq 1$ and $b_{+}-b_{-}\geq J_{1}$, the interval contains $[1-J_{1},J_{1}]$ whenever $J_{1}\geq 1/2$. On both pairs in Table 30 the requests from 0.30 through 0.70 lie inside it. For these requests the minimum expected squared error at mean applied share $\alpha$ is exactly $C-(\alpha-1/2)^{2}$.

##### How close do the rules come?

Table 30 uses the weaker bound obtained by substituting $J_{1}/4$ for $C$, so it needs only the one-step energy. It bounds every BF16 checkpoint, including those outside the jump. At $a=\alpha$ it is positive for $|\alpha-\tfrac{1}{2}|<\tfrac{1}{2}\sqrt{J_{1}}$. When the endpoints are many steps apart $J_{1}$ can be close to zero. The midpoint construction controls one projection. It can bias individual parameters. The mean of each StepMerge parameter equals its FP32 target. For exact interpolation the one-step coordinates alone contribute $\alpha(1-\alpha)J_{1}$ to its expected $L_{\alpha}$. If $J_{1}=1$, this also attains the projection bound. For smaller $J_{1}$, multi-step coordinates contribute additional error.

|            |          | RN-BF16 |       |       | StepMerge |       |       |
| ---------- | -------- | ------- | ----- | ----- | --------- | ----- | ----- |
| Model      | $\alpha$ | $a$     | Error | Bound | $a$       | Error | Bound |
| DeepScaleR | 0.30     | 0.110   | 26.3  | 25.0  | 0.300     | 39.7  | 37.2  |
|            | 0.49     | 0.132   | 41.5  | 41.4  | 0.490     | 42.5  | 42.2  |
|            | 0.70     | 0.890   | 26.3  | 25.0  | 0.700     | 39.7  | 37.2  |
| Skywork    | 0.30     | 0.113   | 26.2  | 24.7  | 0.300     | 39.5  | 36.8  |

Table 30: **Measured error and the $J\_{1}$ bound.** Both models are merged toward their parents, and $a$ is the applied share. _Error_ is the distance to the FP32 merge, and _Bound_ is the square root of the bound in Eq. (4) with $C$ replaced by $J_{1}/4$, both in percent of $\|\Delta W\|_{2}$. $J_{1}$ is 0.713 for DeepScaleR and 0.703 for Skywork.

|        |         |         |                 |          |          | RN-BF16 |       |       | StepMerge |       |       |
| ------ | ------- | ------- | --------------- | -------- | -------- | ------- | ----- | ----- | --------- | ----- | ----- |
| Toward | Request | $J_{1}$ | $[b_{-},b_{+}]$ | $C$      | Min. RMS | $a$     | Error | Orth. | $a$       | Error | Orth. |
| STAR-1 | 0.49    | 0.386   | [0.282, 0.718]  | 0.099955 | 31.60    | 0.2819  | 30.93 | 22.88 | 0.4900    | 31.82 | 31.82 |
| STAR-1 | 0.51    | 0.386   | [0.282, 0.718]  | 0.099955 | 31.60    | 0.7180  | 30.93 | 22.89 | 0.5100    | 31.82 | 31.82 |
| Parent | 0.30    | 0.703   | [0.137, 0.863]  | 0.177475 | 37.08    | 0.1134  | 26.17 | 18.35 | 0.3000    | 39.50 | 39.50 |

Table 31: **Parameter error for the Skywork checkpoints used in generation.** The second endpoint is the safety expert STAR-1 or Skywork’s parent. The one-step energy $J_{1}$, the limits of the midpoint jump $[b_{-},b_{+}]$, and the minimum normalized squared midpoint error $C$ depend only on the endpoints. Min. RMS is the smallest root mean squared distance to the exact merge among random BF16 checkpoints whose mean applied share equals the request. Error and Orth. are the total and orthogonal distances of individual checkpoints (seed 42 for StepMerge). All distances are in percent of the update norm.

##### Parameter error in the scored models.

For Skywork we also compute $C$ and both limits directly (Table 31). We rebuild the FP32, RN-BF16 and StepMerge checkpoints at both expert shares and at parent share 0.30. All $9\times 339$ tensor hashes match the generation records. For each coordinate we find the BF16 neighbors of its midpoint. Its squared distance to the closer one contributes to $C$. We resolve all ties first toward one model and then toward the other to compute the two limits. On both pairs the largest switch is so small that choosing the closer checkpoint on the path above misses any requested projection in the interval by less than $7\times 10^{-8}$. Our implementation accumulates sums in FP64. When adding the endpoints loses a nonzero residual, we check that half the larger endpoint is the nearest BF16 value to the midpoint. The distance is then half the smaller magnitude.

The expert jump has width 0.436, of which 0.386 comes from one-step changes. At 0.49 or 0.51, keeping the requested mean raises the minimum distance by less than one percentage point relative to RN-BF16. At parent share 0.30, the corresponding increase is 10.9 points. The component of the error orthogonal to the update is 2.15 times as large for StepMerge as for RN-BF16.

##### Unbiasedness of StepMerge (Section 5.1).

For $v_{i}\in\mathbb{F}_{\text{BF16}}$, the output equals $v_{i}$ and its variance is zero. Otherwise put $\delta_{i}=h_{i}-l_{i}$ for the gap between adjacent BF16 values. Equation (5) gives mean $l_{i}+p_{i}\delta_{i}=v_{i}$ and variance $p_{i}(1-p_{i})\delta_{i}^{2}\leq\delta_{i}^{2}/4$. For $\Delta W=W_{\text{post}}-W_{\text{pre}}\neq 0$ the projected rollback is affine in the merged weights. With $W^{\star}=W_{\text{post}}-\alpha\Delta W$ and the FP32 interpolation error $E=V-W^{\star}$, its expectation is

$$
\frac{\langle W_{\text{post}}-V,\Delta W\rangle}{\|\Delta W\|_{2}^{2}}=\alpha-\frac{\langle E,\Delta W\rangle}{\|\Delta W\|_{2}^{2}}.
$$

The absolute projection error is bounded by $\|E\|_{2}/\|\Delta W\|_{2}$ by Cauchy–Schwarz. In our Skywork sweep it is below $4.2\times 10^{-6}$. ∎

##### Concentration of the applied share.

The applied share of a single StepMerge checkpoint has variance $\sum_{i}(\Delta W_{i})^{2}p_{i}(1-p_{i})\delta_{i}^{2}/\|\Delta W\|_{2}^{4}$, which is small unless a few weights hold most of the update. At shares 0.30, 0.49 and 0.60 its standard deviation is at most $4\times 10^{-5}$ on the five main pairs, so one seed applies the requested share. We repeat the behavioral tests near the midpoint with three seeds (Appendix C).

##### Why use neighbors instead of endpoints?

For $l_{i}<v_{i}<h_{i}$, every BF16 random variable $X$ with mean $v_{i}$ satisfies $(X-l_{i})(X-h_{i})\geq 0$ because no BF16 value lies inside the interval. Taking expectations gives $\operatorname{Var}(X)\geq(v_{i}-l_{i})(h_{i}-v_{i})$. Equality requires all probability on the two neighbors, as in Eq. (5). Summing over coordinates proves that StepMerge minimizes $\mathbb{E}\|W-V\|_{2}^{2}$ over BF16 checkpoints with $\mathbb{E}[W]=V$. Independence is unnecessary for this minimum.

For one-step changes, StepMerge is an independent Bernoulli mask over the update, related to DARE (Yu et al., 2024) without its rescaling. For larger changes it uses the BF16 values between the endpoints.

Consider instead an independent mask that picks Pre with probability $\alpha$ and Post otherwise at each coordinate. Its mean is $W^{\star}$ and its expected squared error relative to $V$ is

$$
\alpha(1-\alpha)\|\Delta W\|_{2}^{2}+\|E\|_{2}^{2}.
$$

For $\alpha=0.49$ and $0.51$ we compare this error with the sum of the neighbor variances over the checkpoint. At both shares the mask has $1.40\times$ the expected squared error of StepMerge on Skywork and $2.25\times$ on AceReason. FP32 interpolation error accounts for less than $10^{-9}$ of the mask error in all four comparisons. The two rules coincide for one-step changes under exact interpolation. These changes carry 70.3% of update energy on Skywork and 42.6% on AceReason.

## Appendix F StepZip Details, Entropy Bounds, and Step-Size Error

##### Coder and sparse tables.

Both planes use four interleaved 12-bit rANS lanes. Each block starts with a 4-byte length, then the context count $C$ and alphabet size $S$ as little-endian 16-bit integers. Each context gives its active symbol count $k$ in one byte. An empty context ends there. A deterministic one adds a one-byte symbol ID. Otherwise we store a $\lceil S/8\rceil$-byte active mask and $k-1$ 16-bit frequencies, inferring the last by subtraction from $4096$.

##### Plane-0 contexts.

We sample parent exponents from flat index zero with stride $\max(1,\lfloor n/65536\rfloor)$. For the $99.5$th percentile $q$ of the nonzero samples, set $e_{\rm base}=\operatorname{clip}(\lfloor q\rfloor-14,0,240)$, or $112$ if none are nonzero. The default context is $\operatorname{clip}(e-e_{\rm base},0,15)$. For matrices with changes, both dimensions at least 32 and $n\geq 65{,}536$, we also cross this context with eight row bins ($C=128$). For $n\geq 2\times 10^{6}$ we then try four row and four column bins jointly ($C=256$). Bins use quantiles of active counts, reserving row bin zero for unchanged rows when present. We estimate bytes from empirical conditional entropy, sparse tables and rANS-coded bin vectors. Each candidate replaces the current choice only if it saves over 256 bytes. On STAR-1-7B, the row-density contexts save $14.9$ MiB on `embed_tokens`, where $92\%$ of rows are untouched, and $22.8$ MiB on `lm_head`.

##### Plane-1 frames.

We visit parent exponents from 254 down to 0. The 48 symbols comprise literals $0,\ldots,31$ and 16 escapes for larger residuals (Appendix E). Each frame starts with one context. At $1{,}024$ active weights we add the option of conditioning on direction ($C=2$), and at $4{,}096$ on direction and the parent’s top two mantissa bits ($C=8$). At $16{,}384$ with row bins available, we also try direction, the top mantissa bit and the row bin modulo four ($C=16$). With eight row bins we finally try direction and the full row bin ($C=16$). We test in this order and switch only for estimated savings above 16 bytes.

| **Codec (Enc. / Dec., s)** $\downarrow$ | **DeepScaleR-1.5B** | **Skywork-OR1-7B** | **Olmo-3-7B-Think** | **AceReason-7B**   | **STAR-1-7B**      |
| --------------------------------------- | ------------------- | ------------------ | ------------------- | ------------------ | ------------------ |
| FM-Delta (native C++)                   | 3.6 / 4.5           | 17.1 / 21.8        | 16.9 / 20.8         | 20.6 / 25.0        | 23.2 / 27.5        |
| FM-Delta (same rANS)                    | 4.1 / 2.2           | 19.5 / 11.4        | 18.2 / 11.2         | 22.0 / 14.4        | 23.7 / 14.9        |
| BitX (official)                         | 4.7 / 2.1           | 22.1 / 10.2        | 21.4 / 9.7          | 24.4 / 10.2        | 25.0 / 10.1        |
| ULPack (our reimpl.)                    | 4.3 / 3.0           | 21.5 / 14.9        | 21.1 / 14.7         | 27.9 / 19.0        | 31.6 / 20.9        |
| **StepZip**                             | **2.4** / **1.3**   | **11.2** / **6.6** | **10.7** / **6.4**  | **13.1** / **7.2** | **14.8** / **8.0** |
| StepZip runnable prefix                 | 1.9 / 1.0           | 8.2 / 4.1          | 7.6 / 3.9           | 8.3 / 4.1          | 8.5 / 4.1          |

Table 32: **Codec speed on five models.** Encode and decode times are medians of five runs on eight CPU threads and exclude reading, compilation, verification, and disk writes. Encoding with StepZip includes the fit of the step table. Our decoder uses SIMD and our ULPack reimplementation is scalar. Bold marks the fastest lossless codec in each column.

| **Target Model** | **Raw BF16** | $H_{0}(\Delta L)$ | $H(\Delta L\mid e_{\text{pre}})$ | **FM-Delta (C++)** | **StepZip**     |
| ---------------- | ------------ | ----------------- | -------------------------------- | ------------------ | --------------- |
| DeepScaleR-1.5B  | 3,389.5 MiB  | 308.6 MiB         | 215.8 MiB                        | 310.9 MiB          | **205.3 MiB**   |
| Skywork-OR1-7B   | 14,525.6 MiB | 1,718.4 MiB       | 1,220.0 MiB                      | 1,729.3 MiB        | **1,203.1 MiB** |
| Olmo-3-7B-Think  | 13,919.9 MiB | 1,700.9 MiB       | 1,212.8 MiB                      | 1,709.6 MiB        | **1,201.3 MiB** |
| AceReason-7B     | 14,525.6 MiB | 2,413.4 MiB       | 1,874.3 MiB                      | 2,435.5 MiB        | **1,821.9 MiB** |
| STAR-1-7B        | 14,525.6 MiB | 2,967.7 MiB       | 2,412.4 MiB                      | 2,998.5 MiB        | **2,369.0 MiB** |

Table 33: **Empirical entropies and archive sizes in MiB.** $H_{0}(\Delta L)$ is the zero-order entropy of $\Delta L$ and $H(\Delta L\mid e_{\text{pre}})$ its entropy given the parent exponent. We sum the empirical entropies weighted by tensor size. The conditional estimate uses a separate distribution for each parent exponent in each tensor.

##### Entropy estimates.

Table 33 compares archive sizes with the entropy of $\Delta L$ under one table per tensor, with and without the parent exponent as context. Figure 1d pools all 339 Skywork tensors before counting symbols. This gives 1.91 and 1.40 bits per weight, respectively. Counting separately for each tensor gives 1.89 and 1.34. FM-Delta stays 0.5–1.0% above $H_{0}(\Delta L)$ on every model. Conditioning on the exponent lowers the empirical entropy by 19–30%. The StepZip archive is 0.95–4.86% smaller than that conditional estimate. Its contexts can also use the parent sign, mantissa, and activity groups.

|                             | Skywork     |       | STAR-1      |       |
| --------------------------- | ----------- | ----- | ----------- | ----- |
| Coding choice               | MiB         | Saved | MiB         | Saved |
| Joint, unconditional        | 1,726.3     | —     | 2,974.4     | —     |
| Joint, parent exponent      | 1,227.6     | 498.7 | 2,418.0     | 556.5 |
| Split, same information     | 1,225.4     | 2.2   | 2,416.6     | 1.4   |
| StepZip, exponents only     | 1,226.7     | —     | 2,420.6     | —     |
| Add direction               | 1,225.5     | 1.2   | 2,416.8     | 3.9   |
| Add mantissa bits           | 1,224.9     | 0.6   | 2,413.9     | 2.9   |
| Allow row groups            | 1,205.0     | 19.9  | 2,375.2     | 38.8  |
| Allow row and column groups | **1,203.0** | 2.0   | **2,369.0** | 6.2   |

Table 34: **Lossless coding after reasoning and safety training.** Savings in MiB are relative to the preceding row within each block. Every configuration recovers every tensor bit for bit. Sizes exclude the step table.

**Splitting the code barely changes its size.** The first block of Table 34 holds the four-lane rANS coder and escape bits fixed. A joint symbol denotes zero or a direction and magnitude code. We first use one table per tensor, then condition on the exact parent exponent. Splitting the symbol into direction and magnitude lets us use the same information by coding magnitude given direction and exponent. Quantized frequencies and table sizes can change under this factorization. The exponent saves 498.7 MiB on Skywork and 556.5 MiB on STAR-1. Splitting saves a further 2.2 and 1.4 MiB, respectively. Its main benefit is that the direction stream can be decoded on its own.

**Row groups explain most of the remaining savings.** The second block uses the actual frame format and clipped exponent bins for Plane 0. We expand the available contexts in sequence. Direction and mantissa refine residual coding. Row labels and joint row and column labels can affect both planes. Once the exponent is available, row groups give the largest additional saving on both models. The increments depend on the order of these choices.

##### Fitted step sizes.

We minimize squared error over the changed coordinates within each tensor and parent exponent (Table 37). We reconstruct weights from the decoded directions and transmitted table, verifying all tensors against the fitted weights. The table cuts relative $L_{2}$ error by 17–23% compared with one step throughout. The fit uses no evaluation prompts. The archive stores the tables after the tensor records, so the lossless part does not change. The model-wide stream used for restoration below puts them in front of the residual.

##### Restoring from the prefix.

A weight becomes exact once the frame of its tensor and parent exponent has arrived. Until then it keeps the fitted count. The stream places the directory, all Plane-0 records and the step table ($12{,}495$ bytes) first. An eight-byte header then identifies the tensor and length of each of the $6{,}078$ residual frames. Both orders use the same $901{,}612{,}868$ residual bytes, including headers. This layout costs $42{,}764$ bytes more than the per-tensor archive. We truncate at the same byte offset and discard any incomplete frame. Without any frame, all $339$ tensors of AceReason equal the prefix. With all frames they equal Post, in both orders. We write the same file for the other four main pairs. It is $37{,}069$ to $68{,}171$ bytes larger than the archive in Table 2. On every pair, decoding only the first bytes gives exactly the prefix we evaluate, and decoding the whole file gives exactly the target. Table 35 compares the orders. At 5%, each reads $45{,}080{,}643$ bytes, and the incomplete frame takes $571{,}276$ of them in exponent order and $5{,}262{,}767$ in tensor order. Per byte of complete frames, exponent order removes $6.1\times$ as much squared error. KL from Post is lower than under tensor order at every budget. We fixed the mean over 10, 25 and 50% as the main comparison before the runs and the 5% budget as an additional point. The mean score is 0.94 points higher in exponent order with an interval that includes zero, and at 5% tensor order scores higher, also within sampling error. Grading the answers of all ten models again on a second host changes ten LiveCodeBench grades and moves the mean difference to $1.19$ points $[-0.72,3.08]$.

|              | Error removed (%) |        |       | KL from Post ($10^{-3}$ nats) |        |                       | Score, one sample |        |                        |
| ------------ | ----------------- | ------ | ----- | ----------------------------- | ------ | --------------------- | ----------------- | ------ | ---------------------- |
| Plane 1 read | Exp.              | Tensor | Bound | Exp.                          | Tensor | Tensor $-$ exp.       | Exp.              | Tensor | Exp. $-$ tensor        |
| 5%           | 14.8              | 2.2    | 15.3  | 4.70                          | 5.78   | $+1.08$ $[0.65,1.58]$ | 59.50             | 62.08  | $-2.58$ $[-6.25,1.08]$ |
| 10%          | 25.1              | 5.5    | 25.8  | 4.46                          | 5.70   | $+1.24$ $[0.81,1.74]$ | 59.42             | 60.33  | $-0.92$ $[-4.42,2.58]$ |
| 25%          | 53.2              | 21.8   | 53.4  | 2.50                          | 5.45   | $+2.95$ $[2.07,3.97]$ | 61.67             | 59.50  | $+2.17$ $[-0.92,5.42]$ |
| 50%          | 75.2              | 49.0   | 75.7  | 1.00                          | 3.18   | $+2.18$ $[1.63,2.80]$ | 62.50             | 60.92  | $+1.58$ $[-1.67,4.92]$ |
| Mean, 10–50% |                   |        |       |                               |        | $+2.12$ $[1.51,2.82]$ |                   |        | $+0.94$ $[-0.94,2.83]$ |

Table 35: **Restoring AceReason from its prefix.** _Exp._ is exponent order. KL is per token on stored MATH answers. The bound is an upper limit on the squared error that any choice of frames of that size can remove. Intervals are paired over answers for KL and over questions for the score.

##### How close is exponent order to the best frame selection?

Each residual frame repairs a disjoint set of weights. Let $v_{f}$ be the squared error of the prefix on that set and $b_{f}$ be the frame size including its header. At a byte budget $B$, any choice of complete frames removes at most

$$
U(B)=\max_{0\leq x_{f}\leq 1}\left\{\sum_{f}v_{f}x_{f}\ \middle|\ \sum_{f}b_{f}x_{f}\leq B\right\}.
$$

The maximum follows by taking frames in decreasing $v_{f}/b_{f}$ and allowing a fraction of the first frame that does not fit. We also decode the actual byte prefix in this order, discarding that incomplete frame. The decoder sorts received frames by exponent within each tensor. At 5, 10, 25 and 50% of Plane 1, this greedy order removes 15.2, 25.7, 53.4 and 75.7% of the squared error of the prefix, against bounds of 15.3, 25.8, 53.4 and 75.7%. Exponent order reaches 97.1–99.6% of these bounds without computing the per-frame errors. The bound applies to squared error with this frame partition.

| Codec (MiB)                    | DeepScaleR | Skywork | Olmo-3  | AceReason | STAR-1  |
| ------------------------------ | ---------- | ------- | ------- | --------- | ------- |
| DFloat11 (single model)        | 2,298.2    | 9,872.6 | 9,517.1 | 9,872.3   | 9,871.6 |
| ZipNN (single model)           | 2,253.9    | 9,678.5 | 9,279.9 | 9,674.9   | 9,673.8 |
| Float difference (rANS, lossy) | 452.9      | 2,470.4 | 2,467.3 | 3,250.8   | 3,797.5 |
| Int-$\Delta$ (zigzag, `zstd`)  | 432.6      | 2,378.5 | 2,282.0 | 3,021.9   | 3,524.7 |
| XOR (rANS)                     | 362.8      | 2,006.0 | 1,984.0 | 2,811.2   | 3,439.9 |
| FM-Delta (our rANS)            | 311.4      | 1,736.4 | 1,716.6 | 2,448.8   | 3,002.9 |
| StepZip                        | 205.3      | 1,203.1 | 1,201.3 | 1,821.9   | 2,369.0 |

Table 36: **Further codecs on the five main pairs.** The first two rows compress the target without its parent. Table 2 lists the published lossless delta codecs.

##### Codec speed.

Table 32 times every codec on all five models in one job on one host (Xeon Platinum 8558) with the same eight logical CPUs. Tensors are preloaded into memory, and every codec works on eight of them at once, from largest to smallest. Each method runs five times, in alternating forward and reverse order. Every run checks the SHA-256 of every decoded tensor against the target, or, for the prefix, against the checkpoint we evaluate. The prefix row times only Plane 0 with its step table. Each tensor’s bytes match the start of its full stream. The standalone archive has a shorter directory. No run differs from the median of its method by more than 8%. On every model the slowest StepZip run is faster than the fastest run of any baseline, by at least 1.4$\times$ in encoding and 1.2$\times$ in decoding. We compute speed ratios before rounding. On x86 the StepZip decoder updates the four Plane-0 lanes with one 128-bit vector per step, while our ULPack uses scalar code. In an earlier job of two runs per method, a scalar version of our decoder was faster than FM-Delta and ULPack on all five models and faster than BitX on four. On STAR-1 it took 14.8 s against 12.9 s for BitX. The encoder fits the step table in the pass that counts symbols. Fitting takes 0.4 s on DeepScaleR and 1.8–2.2 s on the 7B models.

##### ULPack.

The ULPack paper (Ashok, 2026) links no public code. We reimplement its BF16 path with sortable keys, per-exponent trailing-zero removal, and contexts on the reference exponent and bit length. We use four rANS lanes. Our reimplementation recovers all $1{,}711$ tensors bit for bit, and StepZip is $1.3\%\text{--}5.4\%$ smaller on all five models. The ULPack paper reports ratios for three pairs of training checkpoints of OLMo-2-1B, which are public in BF16. Its archives take 4.27, 4.35 and 4.77% of the raw size and ours 4.18, 4.26 and 4.68%, so our version compresses these pairs slightly better than the original. StepZip takes 4.13, 4.21 and 4.62% (Table 10). Timings are for our implementation.

| Model | $\\|\Delta W\\|_{2}$ | Ternary | ULP-1 | Prefix | Change | KiB |
| --- | --- | --- | --- | --- | --- | --- |
| DeepScaleR-1.5B | 1.64 | 52.8% | 37.4% | **30.2%** | $-19.1\%$ | 10.8 |
| Skywork-OR1-7B | 2.77 | 72.5% | 38.2% | **31.6%** | $-17.2\%$ | 12.2 |
| Olmo-3-7B-Think | 2.54 | 69.9% | 37.3% | **30.0%** | $-19.5\%$ | 18.5 |
| AceReason-7B | 6.30 | 52.8% | 52.4% | **43.4%** | $-17.2\%$ | 12.2 |
| STAR-1-7B | 9.71 | 50.8% | 55.4% | **42.6%** | $-23.2\%$ | 12.6 |

Table 37: **Whole-checkpoint relative $L\_{2}$ error $\|\widehat{\Delta W}-\Delta W\|_{2}/\|\Delta W\|_{2}$.** The prefix minimizes squared error over integer step sizes 1 through 15 for each tensor and parent exponent with changes, breaking ties in favor of smaller steps. The last two columns give the relative change in error from ULP-1 and the table size. Each tensor has a one-byte count and two bytes per entry for exponent and step.

## Appendix G Multi-Sample Results and H100 Costs

| **Skywork-OR1-7B Arm**                  | **AIME24 ($\times 8$)** | **AIME25 ($\times 8$)** | **MATH-500 ($\times 2$)** | **GPQA-D ($\times 4$)** | **LCB ($\times 4$)** | **BBH ($\times 1$)** | **4-Domain** | $\Delta$**vs. Pre [95% CI]** |
| --------------------------------------- | ----------------------- | ----------------------- | ------------------------- | ----------------------- | -------------------- | -------------------- | ------------ | ---------------------------- |
| Parent Pre (R1-Distill-7B)              | 54.58                   | 38.33                   | 87.10                     | 48.36                   | 31.57                | 43.50                | 47.55        | —                            |
| Post (Full BF16)                        | **65.83**               | 50.42                   | 90.40                     | 50.38                   | 39.14                | 55.75                | **54.88**    | $+7.33$ [$+5.38,+9.30$]^∗    |
| Dense sign patch (analytic)             | 55.00                   | 42.50                   | 87.70                     | **51.39**               | 33.86                | 45.00                | 49.62        | $+2.07$ [$+0.54,+3.63$]^∗    |
| Ternary sign patch (analytic)           | 62.92                   | 47.08                   | **91.00**                 | 47.98                   | 36.14                | 54.25                | 52.84        | $+5.29$ [$+3.61,+7.01$]^∗    |
| Dense sign patch (scales fitted on C4)  | 64.58                   | 42.08                   | 87.60                     | 47.22                   | 38.57                | 55.50                | 52.94        | $+5.39$ [$+3.34,+7.45$]^∗    |
| Truncated SVD at the size of the prefix | 63.75                   | 48.33                   | 90.00                     | 50.00                   | 38.29                | 52.50                | 53.45        | $+5.90$ [$+4.19,+7.65$]^∗    |
| StepMerge ($\alpha=0.50$, BF16)         | 64.58                   | 47.92                   | 89.60                     | 46.21                   | 35.57                | 50.75                | 51.36        | $+3.81$ [$+2.05,+5.59$]^∗    |
| StepMerge ($\alpha=0.30$, seed 42)      | 62.92                   | **52.08**               | 90.20                     | 47.10                   | 39.00                | 53.75                | 53.42        | $+5.87$ [$+3.96,+7.82$]^∗    |
| StepMerge ($\alpha=0.30$, seed 43)      | 61.25                   | 49.17                   | 90.20                     | 47.22                   | 37.29                | 56.00                | 53.30        | $+5.75$ [$+3.95,+7.57$]^∗    |
| StepMerge ($\alpha=0.30$, seed 44)      | 62.08                   | 46.67                   | 90.40                     | 49.37                   | 36.71                | 53.75                | 53.06        | $+5.50$ [$+3.72,+7.29$]^∗    |
| FP32 Merge ($\alpha=0.30$, FP32)        | 62.08                   | 47.92                   | 90.50                     | 49.49                   | **39.43**            | 56.50                | 54.54        | $+6.99$ [$+5.18,+8.85$]^∗    |
| RN-BF16 merge ($\alpha=0.30$, BF16)     | 64.58                   | 49.58                   | 90.70                     | 48.23                   | 38.14                | **58.50**            | 54.69        | $+7.14$ [$+5.26,+9.06$]^∗    |
| StepMerge ($\alpha=0.60$, BF16)         | 61.25                   | 46.67                   | 88.70                     | 47.73                   | 34.57                | 52.00                | 51.41        | $+3.85$ [$+2.15,+5.63$]^∗    |
| FP32 Merge ($\alpha=0.60$, FP32)        | 62.08                   | 47.08                   | 89.00                     | 47.73                   | 36.86                | 50.00                | 51.59        | $+4.04$ [$+2.47,+5.63$]^∗    |
| RN-BF16 merge ($\alpha=0.60$, BF16)     | 55.00                   | 44.58                   | 88.60                     | 47.73                   | 35.14                | 47.75                | 49.95        | $+2.40$ [$+0.87,+3.96$]^∗    |
| ULP-1 (one step per change)             | 60.83                   | 51.67                   | 90.20                     | 47.60                   | 38.14                | 56.75                | 53.93        | $+6.38$ [$+4.58,+8.20$]^∗    |
| **StepZip prefix (Plane 0)**            | 65.00                   | 46.25                   | 89.20                     | 50.13                   | 37.29                | 55.50                | 53.83        | $+6.28$ [$+4.40,+8.22$]^∗    |

Table 38: **Per-benchmark multi-sample accuracy (%) on Skywork-OR1-7B with base seed 20261130.** Multipliers give samples per item. _4-Domain_ averages math, science, code and logic equally. $\Delta$ is the paired difference to Pre with a 95% bootstrap CI. Bold marks the best score per column. An asterisk marks a positive lower bound.

| Target     | Model                 | AIME24 | AIME25 | MATH-500 | GPQA-D | LCB   | BBH   | Score | $\Delta$ vs. Post [95% CI] |
| ---------- | --------------------- | ------ | ------ | -------- | ------ | ----- | ----- | ----- | -------------------------- |
| DeepScaleR | Pre                   | 25.42  | 24.17  | 81.10    | 32.95  | 19.43 | 31.25 | 34.14 | $-5.26$ [$-7.23,-3.27$]    |
|            | Pre, template of Post | 26.67  | 22.92  | 82.10    | 32.83  | 17.86 | 31.00 | 33.78 | $-5.62$ [$-7.63,-3.58$]    |
|            | Post                  | 39.58  | 29.17  | 85.80    | 34.72  | 21.57 | 41.25 | 39.41 | —                          |
|            | StepZip prefix        | 39.58  | 29.58  | 85.20    | 36.99  | 21.43 | 41.50 | 39.95 | $+0.55$ [$-1.21,+2.32$]    |
| AceReason  | Pre                   | 57.08  | 38.75  | 87.00    | 48.11  | 31.43 | 44.75 | 47.94 | $-11.37$ [$-13.27,-9.52$]  |
|            | Post                  | 69.17  | 54.58  | 90.90    | 52.90  | 39.43 | 68.50 | 59.31 | —                          |
|            | StepZip prefix        | 67.92  | 52.08  | 90.00    | 51.89  | 39.43 | 64.00 | 57.58 | $-1.72$ [$-3.23,-0.18$]    |
| Skywork    | Pre, template of Post | 52.92  | 37.50  | 86.70    | 47.47  | 31.57 | 45.00 | 47.50 | $-7.38$ [$-9.34,-5.43$]    |

Table 39: **The multi-sample suite on two more pairs.** Samples per item and the score as in Table 38, with $3{,}372$ rollouts per row. _Template of Post_ runs the parent with the chat template of its target. The last row belongs to Table 38.

Table 38 reports all seventeen Skywork-OR1-7B arms ($57{,}324$ rollouts). The prefix, the fitted dense patch, the SVD, both RN-BF16 merges and StepMerge at $\alpha=0.60$ ran with up to 128 concurrent sequences. FP32 at $\alpha=0.60$ used 40. All other runs used 32, including FP32 and all three seeds of StepMerge at $\alpha=0.30$. Sampling seeds are fixed by request. In paired contrasts, ULP-1 is above dense BitDelta by $+4.31$ [$+2.54,+6.09$] and the prefix by $+4.21$ [$+2.41,+6.03$]. We fixed the contrasts of the prefix with the fitted dense patch and with the SVD before generating either answer set. Both intervals include zero. The fitted dense patch scores below Post by $1.94$ points [$0.27,3.60$] and the SVD by $1.43$ [$-0.27,3.09$]. For the merges, the original comparisons use rounding seed 42. At $\alpha=0.30$, StepMerge differs from FP32 by $-1.12$ points (95% CI [$-2.69,+0.44$]). RN-BF16 at $\alpha=0.30$ differs from StepMerge by $+1.27$ points [$-0.34,+2.90$], from FP32 by $+0.15$ [$-1.55,+1.84$] and from Post by $-0.19$ [$-1.85,+1.47$].

We chose $\alpha=0.60$ because RN-BF16 overshoots. Before decoding, we specified the score and length gaps to FP32 as primary measures and the score gap between BF16 merges as secondary. StepMerge differs from FP32 by $-0.19$ points [$-1.74,+1.44$], RN-BF16 by $-1.64$ [$-3.20,-0.08$], and StepMerge is above RN-BF16 by $+1.45$ [$-0.10,+3.03$]. The last interval includes zero.

##### Answer length of the merges.

Table 40 resamples questions across benchmarks with all samples and methods paired. We planned the length test at 0.60 and added it at 0.30 after seeing scores and the GSM8K result (Table 15). Pre answers are 25.7% [23.2, 28.2] shorter than Post answers. At $\alpha=0.30$ the FP32 merge shortens answers by 8.2% [5.8, 10.6] and StepMerge by 5.4% [3.0, 7.8], while RN-BF16 changes them by $+0.2$% [$-2.2,+2.6$]. At $\alpha=0.60$ the cuts are 17.8% [15.2, 20.3] for FP32, 16.1% [13.5, 18.6] for StepMerge and 21.9% [19.2, 24.6] for RN-BF16, whose answers are 7.0% [4.4, 9.5] shorter than those of StepMerge. Relative to the FP32 merge, StepMerge answers are 3.1% [0.6, 5.8] longer at 0.30 and 2.1% [$-0.6$, 4.9] longer at 0.60. RN-BF16 answers are 9.2% [6.5, 11.9] longer and 5.0% [2.5, 7.4] shorter. Table 41 lists the share that nearest rounding applies on each pair.

| Asked $\alpha$ | Merge         | Applied $\alpha$ | Length vs. Post (%)     |
| -------------- | ------------- | ---------------- | ----------------------- |
| 0.30           | FP32          | 0.30             | $-8.2$ [$-10.6,-5.8$]   |
|                | RN-BF16       | 0.11             | $+0.2$ [$-2.2,+2.6$]    |
|                | **StepMerge** | 0.30             | $-5.4$ [$-7.8,-3.0$]    |
| 0.60           | FP32          | 0.60             | $-17.8$ [$-20.3,-15.2$] |
|                | RN-BF16       | 0.87             | $-21.9$ [$-24.6,-19.2$] |
|                | **StepMerge** | 0.60             | $-16.1$ [$-18.6,-13.5$] |

Table 40: **Two requests under three roundings.** Skywork merged toward its parent. Post answers average 10,247 tokens. StepMerge uses rounding seed 42. Scores are in Table 38.

| Requested $\alpha$ | 0.30 | 0.40 | 0.50 | 0.60 | 0.70 |
| ------------------ | ---- | ---- | ---- | ---- | ---- |
| DeepScaleR         | 0.11 | 0.13 | 0.50 | 0.87 | 0.89 |
| Skywork            | 0.11 | 0.13 | 0.50 | 0.87 | 0.89 |
| Olmo-3             | 0.11 | 0.12 | 0.50 | 0.88 | 0.89 |
| AceReason          | 0.22 | 0.25 | 0.50 | 0.75 | 0.78 |
| STAR-1             | 0.21 | 0.25 | 0.50 | 0.75 | 0.79 |

Table 41: **Share applied by RN-BF16.** Projection of the rounded merge on the update for five requested parent shares. StepMerge applies the requested share in expectation.

##### Repeating the merge with new rounding seeds.

After seeing the score at $\alpha=0.30$, we fixed two more rounding seeds (43 and 44) and repeated the six benchmarks with the same prompts and sampling seeds as for seed 42. Our released merge code reproduces all 339 tensor hashes per seed, including those of the archived seed-42 reconstruction. Any two seeds differ on 303–310 tensors, yet all apply 0.30 to within $0.00002$. We reuse the FP32 responses and resample questions within benchmarks, pairing all methods and seeds. In each draw we average the scores across the chosen seeds before subtracting the common FP32 score. The intervals in Table 42 describe uncertainty across questions for these three checkpoints and their sampled responses. Both rounding and decoding seeds stay fixed. Relative to seed 42, the score differences are $-0.12$ points [$-1.78$, 1.55] for seed 43 and $-0.37$ [$-1.98$, 1.19] for seed 44. The sample SD is 0.19.

The two new runs average $-1.36$ points relative to FP32 [$-2.69$, $-0.06$]. All three average $-1.28$ [$-2.55$, $-0.06$]. Both intervals narrowly exclude zero. Each single-seed interval includes it. A check with 200,000 fresh resamples gives upper limits of $-0.06$ and $-0.05$ points. Against RN-BF16 the three-seed mean difference is $-1.43$ points [$-2.71$, $-0.17$]. Across the three runs, differences from FP32 are $+0.23$ points in math, $-1.60$ in science, $-1.76$ in code and $-2.00$ in logic. Mean length is 3.6% [1.6, 5.6] above FP32, compared with 9.2% for RN-BF16. On this request the closer match in length comes with a lower reasoning score.

##### Sampling noise at $\alpha=0.30$.

The intervals above resample questions and keep the sampled answers fixed. FP32 and RN-BF16 have one sampling run each at $\alpha=0.30$. From the spread of the repeated answers to each question we estimate that sampling alone gives one run a standard error of 0.57 points. As a post hoc check we swap the FP32 answer at random with the three matched StepMerge answers. A gap of at least 1.28 points in either direction then arises in 5% of 40,000 draws, and the gap of 1.43 points to RN-BF16 in 3%. The data are therefore compatible with a small loss from rounding and with a favorable draw of the single reference run. Further sampling seeds of the FP32 merge would separate the two. At 0.60 the order of the rules reverses.

| Rounding seed     | Applied $\alpha$ | Score | Score vs. FP32          | Tokens | Length vs. FP32 (%)  | Capped (%) |
| ----------------- | ---------------- | ----- | ----------------------- | ------ | -------------------- | ---------- |
| 42                | 0.30001785       | 53.42 | $-1.12$ [$-2.69,+0.44$] | 9,698  | $+3.1$ [$+0.6,+5.7$] | 6.5        |
| 43                | 0.30000956       | 53.30 | $-1.24$ [$-2.74,+0.25$] | 9,720  | $+3.3$ [$+0.7,+6.0$] | 6.0        |
| 44                | 0.30000955       | 53.06 | $-1.49$ [$-3.10,+0.12$] | 9,819  | $+4.4$ [$+2.0,+6.8$] | 6.5        |
| Mean of 43, 44    | —                | 53.18 | $-1.36$ [$-2.69,-0.06$] | 9,769  | $+3.9$ [$+1.7,+6.0$] | 6.3        |
| Mean of all three | —                | 53.26 | $-1.28$ [$-2.55,-0.06$] | 9,746  | $+3.6$ [$+1.6,+5.6$] | 6.3        |

Table 42: **Three StepMerge checkpoints at $\alpha=0.30$ toward Skywork’s parent.** Only the rounding seed varies. Each row compares with the same FP32 run (score 54.54, mean length 9,406 tokens). Score differences are in points. Capped gives the fraction of samples reaching 32,768 tokens. The last two rows average the two new runs and all three runs. The paired 95% intervals resample questions within each benchmark, keeping the seeds fixed.

##### Storage and throughput.

The dense sign patches in Table 3 use one FP32 scale per matrix, one bit per weight rounded up to whole bytes per tensor, and BF16 elsewhere. The ternary patch uses the Plane-0 directions of ULP-1 for all 198 matrices. We verify each direction against the update. Including directories, the ternary patch costs 653,441 bytes more than ULP-1. Table 44 uses the 500-item screen at $\alpha=0.50$ for both merges. We reuse Post throughput for its exact reconstruction. Lengths and batching affect throughput even at fixed architecture and precision.

##### Loading and switching.

We patch GPU-resident tensors on eight CPU threads and copy them back, averaging three runs and checking every tensor by SHA-256. Applying the step table adds no measurable time. Loading Post takes 5.65 s to read locally (likely cached) and 2.27 s to copy, faster than either swap from a GPU-resident parent. With a host copy of the parent, prefix and lossless swaps take 4.62 and 7.08 s. Including transfers, the lossless patch wins below 50 Gb/s (Table 43).

| Link     | Full Post | StepZip | Prefix |
| -------- | --------- | ------- | ------ |
| 0.1 Gb/s | 1,226     | 111     | 72     |
| 1 Gb/s   | 130       | 20      | 16     |
| 10 Gb/s  | 20        | 11      | 10     |

Table 43: **Seconds to obtain a runnable Skywork-OR1-7B on the GPU.** Computed from archive sizes, nominal link rates and the times in Table 44, one stage after the other.

| **Skywork-OR1-7B**         | **Archive**  | **Weights** | **tok/s** $\uparrow$ | **Time** |
| -------------------------- | ------------ | ----------- | -------------------- | -------- |
| Full Post (BF16)           | 14,525.6 MiB | 14.2 GiB    | 970                  | 7.92 s   |
| FP32 merge ($\alpha=0.50$) | 29,051.3 MiB | 28.4 GiB    | 390                  | —        |
| StepMerge ($\alpha=0.50$)  | 14,525.6 MiB | 14.2 GiB    | 918                  | —        |
| ULP-1                      | 741.6 MiB    | 14.2 GiB    | 887                  | 9.39 s   |
| StepZip prefix (Plane 0)   | 741.6 MiB    | 14.2 GiB    | —                    | 9.37 s   |
| StepZip (lossless)         | 1,203.1 MiB  | 14.2 GiB    | 970                  | 10.15 s  |

Table 44: **Serving Skywork-OR1-7B on one H100.** Weights exclude runtime memory. Throughput uses the 500-item screen. Time measures loading for Post and hot-swap from a GPU-resident parent for the patches.

## Appendix H Scale Distillation and Separate Sign Updates

We apply BitDelta (Liu et al., 2024) to Skywork’s 196 attention and feed-forward projections. Storing the other Post weights in BF16 costs $2{,}079.6$ of $2{,}857.5$ MiB before headers. Encoding both vocabulary matrices with StepZip in 151.6 MiB gives the 930 MiB patch in Table 3. We initialize each FP32 scale to its matrix’s mean absolute change and give zeros positive signs. We either add a scaled BF16 sign product at inference or fold the update into the parent and round once to BF16.

We fit only the scales on the first 400 English C4 training documents (Raffel et al., 2020), minimizing mean squared logit error with 100 AdamW steps, batches of four, cosine decay from $10^{-4}$ and 128 positions per document including padding. Of the final scales, 52 are negative. On an L4 we score 32 stored Skywork MATH answers. We exclude padding and pool the $29{,}858$ predicted tokens. For paired intervals we resample the 32 answers, using the same draw for every variant.

| Variant             | NLL     | KL      | 95% CI for KL       |
| ------------------- | ------- | ------- | ------------------- |
| Post                | 0.30207 | 0.00000 | —                   |
| ULP-1               | 0.30408 | 0.00895 | $[0.00711,0.01097]$ |
| Analytic, separate  | 0.31570 | 0.02573 | $[0.02049,0.03181]$ |
| Analytic, folded    | 0.31546 | 0.02600 | $[0.02060,0.03228]$ |
| Distilled, separate | 0.30502 | 0.00344 | $[0.00294,0.00401]$ |
| Distilled, folded   | 0.30556 | 0.00355 | $[0.00300,0.00418]$ |

Table 45: **Separate and folded sign updates on Skywork.** All variants predict the same 32 stored MATH answers in BF16 arithmetic. NLL and KL from Post are in nats per token.

Computing the analytic patch outside the BF16 weights changes its KL by only 1%, so its scale causes most of the loss. The spacing of BF16 enters earlier, when the target is released. Rounding makes every change at least one gap, so changes grow with the weight and one scale fits them badly. On the ten late-stage pairs the dense patch has an error of 78–96%, against 62% from Base to SFT of Olmo-3, where updates span many gaps (Table 11). For Gaussian updates without a grid it would be $\sqrt{1-2/\pi}\approx 60\%$. With separate computation, distillation reduces KL from $0.02573$ to $0.00344$ nats per token, or by 87% (Table 45). The distilled variant improves on ULP-1 on KL by $0.00552$ [$0.00412,0.00702$]. Folding the distilled update raises KL by only $0.00012$ [$-0.00001,+0.00022$]. The small NLL difference between the separate distilled variant and ULP-1 is uncertain ($+0.00094$ [$-0.00523,+0.00809$]).

We verify all $6{,}525{,}288{,}448$ sign bits against the masks used to fit the scales. Table 38 gives the folded distilled variant on the multi-sample suite.

## Appendix I More Related Work

**Precision and sparsity of post-training updates.** RL fine-tuning updates a small subnetwork of a language model (Mukherjee et al., 2025), and BF16 rounding stalls small gradient updates during RLVR training (Zhu et al., 2026). Miahi and Belilovsky (2026) trace the sparsity of single RL steps to Adam updates of bounded size and a BF16 threshold that grows with the weight, and transmit only the changed values. These works study training or count values as equal within a tolerance. We count steps between released checkpoints, predict the counts from one number per tensor, and show what they do to merging and compression.

**Model merging.** Weight interpolation (Wortsman et al., 2022; Ilharco et al., 2023) and interference-aware merging (Matena and Raffel, 2022; Jin et al., 2023; Yadav et al., 2023; Wang et al., 2024; Gargiulo et al., 2025; Marczak et al., 2025) compute merged weights in real numbers, and toolkits such as MergeKit (Goddard et al., 2024) round the result to BF16. RLVR models are especially hard to merge (Wu et al., 2026). Stochastic rounding (Gupta et al., 2015) is a known remedy for lost small updates, also in BF16 RL training (Nazemi et al., 2026; Wang and Wang, 2026). In concurrent work, one report derives the rounding thresholds of BF16 interpolation and the variance of stochastic rounding (ulam.ai, 2026), and the Palingenesis toolkit offers stochastic rounding when saving a merge (MII-LLM, 2026). We quantify the jump across a whole checkpoint, derive its cost in parameter error and test whether the applied share predicts a change in behavior.

**Checkpoint and delta compression.** Lossy methods approximate the update $\Delta W=W_{\text{post}}-W_{\text{pre}}$. BitDelta (Liu et al., 2024) stores one sign per weight and distills a scale for each matrix, Delta-CoMe (Ping et al., 2024) assigns more bits to the leading singular vectors, and DeltaZip (Yao et al., 2025) prunes and quantizes deltas for multi-model serving. Among lossless codecs, single-model ones entropy-code the BF16 exponent (Hershcovitch et al., 2025; Zhang et al., 2025a). BitX in ZipLLM (Wang et al., 2026b) compresses the bitwise XOR of parent and target, and FM-Delta (Ning et al., 2024) codes their integer difference with one table per tensor. Ordered integer maps for floating-point data go back to scientific data compression (Lindstrom and Isenburg, 2006). In concurrent work, ULPack (Ashok, 2026) conditions the integer difference on the reference exponent. Any-Precision LLM nests low-bit models in one checkpoint (Park et al., 2024). StepZip shares the context of ULPack and adds row and column groups and a runnable prefix.
