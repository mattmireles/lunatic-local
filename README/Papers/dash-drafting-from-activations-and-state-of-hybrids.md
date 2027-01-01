# DASH: Drafting from Activations and State of Hybrids

> **Paper metadata**
>
> - **Authors:** Wentao Lu, Li Wan, Jesse Clark
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-23
> - **Identifier:** arXiv:2612.38234v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.38234v1)
> - **Ingest source:** `README/Papers/pdfs/dash-drafting-from-activations-and-state-of-hybrids.pdf` ([PDF](https://arxiv.org/pdf/2612.38234))
> - **Source SHA-256:** `bb9d3ced8a04f5b4d4ccb5f602bf586109629a7b4f26d6903543fad4126656ae`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [Component-Aware Self-Speculative Decoding in Hybrid Language Models](./component-aware-self-speculative-decoding-in-hybrid-language-models.md) — Identify which target state the proposer reads and which it must not change.
- [OVERTONE: Decoupling Block-Diffusion Proposals from Evolving Autoregressive Backbones](./overtone-decoupling-block-diffusion-proposals-from-evolving-autoregressive-backbones.md) — Identify which target state the proposer reads and which it must not change.
- **Papers:** [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](./medusa-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads.md) — cited in references (arXiv:2401.10774)
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Sequoia: Scalable and Robust Speculative Decoding](./sequoia-scalable-and-robust-speculative-decoding.md) — cited in references (arXiv:2402.12374)
- **Papers:** [TreeWY: Speculative Verification for Gated DeltaNet Hybrids](./treewy-speculative-verification-for-gated-deltanet-hybrids.md) — cited in references (arXiv:2608.20961)
- **Papers:** [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](./eagle-speculative-sampling-requires-rethinking-feature-uncertainty.md) — cited in references (arXiv:2401.15077)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cited in references (arXiv:2406.16858)
- **Papers:** [LumoTree: Path-Parallel Speculative Verification for Hybrid Language Models](./lumotree-path-parallel-speculative-verification-for-hybrid-language-models.md) — cited in references (arXiv:2609.23900)
- **Papers:** [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](./specinfer-accelerating-large-language-model-serving-with-tree-based-speculative.md) — cited in references (arXiv:2305.09781)
- **Papers:** [Twig: Parallel and Memory-Efficient Tree Speculative Decoding for Hybrid-Attention LLMs](./twig-parallel-and-memory-efficient-tree-speculative-decoding-for-hybrid-attention.md) — cited in references (arXiv:2608.01651)
- **Papers:** [SpecLA: Efficient Speculative Decoding for Linear-Attention Models](./specla-efficient-speculative-decoding-for-linear-attention-models.md) — cited in references (arXiv:2607.16673)

---

# DASH: Drafting from Activations and State of Hybrids

Wentao Lu Li Wan Jesse Clark Celeris

December 2026

## Abstract

Speculative decoding speeds up generation by letting a small drafter propose several tokens that the target model verifies in one forward pass. Current block drafters condition on the target’s hidden states, a design built for attention-only models. Hybrid targets that interleave gated linear-attention (GDN) layers with full attention carry much of their context in a recurrent state, which these drafters never see. We present Dash (Drafting from Activations and State of Hybrids), a block drafter for hybrid targets that reads the target’s GDN recurrent state alongside its hidden states. Three further parts sit on top of that read: a weight-shared second drafting pass, a low-rank refiner on the draft logits, and a carry of the target’s hidden states at rejected positions into the next round. Its candidates are verified as a tree ranked by a learned selector.

We train Dash on Qwen3.8-27B, distilling the target’s own greedy continuations: 2.6M rows, 5.85B tokens, thinking on and off. Across 14 benchmarks spanning math, code, tool use and chat, Dash accepts 7.07 tokens per verify round on average, against 4.37 for the released DFlash2 drafter (1.62×). On math and code it reaches 9.28 on MATH-500 (DFlash2: 5.47), 9.23 on HumanEval (5.32) and 8.97 on GSM8K (5.41). It leads on every one of the 14 benchmarks, from 1.51× on Arena-Hard v2 to 1.73× on HumanEval. With thinking on, where accepted lengths are shorter for both drafters, Dash accepts 4.58 tokens per round on eight public benchmarks against DFlash2’s 3.03 (1.51×). Every output is checked token by token against the target’s greedy decode; all of Dash’s divergences are bf16 near-ties.

## 1 Introduction

Large language models generate one token per forward pass, and at small batch sizes each pass is bound by reading the weights from memory, leaving the arithmetic unused. Speculative decoding [20, 2] uses that idle arithmetic: a small drafter proposes several tokens, and the target model checks them all in one forward pass, keeping the longest prefix it agrees with. Under greedy decoding the output is exactly the target’s own. The speed-up is set by how many draft tokens the target accepts per verify round, and by how cheap the drafter is.

The strongest recent drafters are block drafters. DFlash2 [3, 47] drafts a whole block of positions in parallel, conditioned on hidden states tapped from several of the target’s layers, and a learned selector ranks the candidate tokens. This conditioning assumes the target is a transformer, where the hidden states, together with the attention cache, are the target’s whole view of the context.

Hybrid targets break that assumption. Qwen3.8-27B [33] interleaves 48 gated linear-attention (Gated DeltaNet, GDN) [45] layers with 16 full-attention layers, one in every four. A GDN layer does not keep a cache of past tokens. Instead it compresses the context into a fixed-size recurrent state that it updates at every token. Most of the model’s layers therefore carry their memory of the context in state that a hidden-state drafter never reads. Hybrids are becoming a common choice for long-context serving [32, 16, 29, 24], so a drafter that sees only the hidden states is missing much of what the target knows about the context.

Figure 1: Accepted tokens per verify round for Dash and the released DFlash2 drafter on Qwen3.8-27B, grouped by domain. Labels give Dash’s multiple over DFlash2. Left: 14 benchmarks with thinking off; Dash leads on every one, by 1.62× on average (7.07 vs 4.37). Right: 8 public benchmarks with thinking on, where both drafters accept fewer tokens; Dash leads on every one, by 1.51× pooled (4.58 vs 3.03). Each drafter runs in its own decoding loop; section 4 adds a like-loop comparison.

We present Dash (Drafting from Activations and State of Hybrids), a drafting recipe for hybrid targets. Dash starts from DFlash2’s block drafter and its fused read of the target’s hidden states, and adds four parts:

- a state read: drafter layers attend to the target’s GDN recurrent state at four GDN layers spread through its depth;

- a second drafting pass, with shared weights, that re-drafts the block from the first pass’s guesses;

- a low-rank refiner on the draft logits, adapted from xPress [39];

- a carry of the target’s hidden states at the rejected positions of one round into the next, which applies carryover drafting [17] to our drafter.

At decode time Dash’s candidates are verified as a tree of up to 16 nodes, ranked by the selector [30, 28, 4]. Each new part starts at zero, so at the moment it is added the drafter is unchanged.

We train Dash on Qwen3.8-27B by distilling the target’s own greedy continuations: 2.6M rows and 5.85B tokens, with thinking both on and off. The result is a large gain in acceptance (fig. 1). Across 14 benchmarks spanning math, code, tool use and chat, Dash accepts 7.07 tokens per verify round on average, against 4.37 for the released DFlash2 drafter (1.62×), and it leads on every benchmark. With thinking on it accepts 4.58 tokens per round against 3.03 (1.51×). Every output is checked token by token against the target’s greedy decode.

Part of that gap is the decoding loop, since the released DFlash2 runs its own chain at block 8 and Dash runs a tree. We therefore also compare drafters inside one loop. Under Dash’s tree loop, a DFlash2-architecture drafter fine-tuned on the same target trails Dash on all 14 benchmarks, by 0.54 tokens per round on average. Section 4 gives the full like-loop table, and section 6 ablations of the decoding loop and of training.

Figure 2: One round of Dash. (1) The drafter reads the target after the committed prefix: the fused hidden states, as in DFlash2, and the GDN states (section 2.2). (2) It drafts the 16-slot block twice with the same weights; pass 2 sees pass 1’s best tokens (section 2.3). (3) A refiner corrects the logits from the drafted prefix. (4) The selector ranks candidates, a tree of 15 nodes is picked best-first, and the target verifies it in one forward pass (section 2.4). (5) The hidden states at the rejected positions join the next round’s context (section 2.5). Blue parts are added by Dash and start at zero, so each leaves the drafter unchanged when it is added.

Our contributions are:

1. Dash, a drafting recipe for hybrid targets that combines a read of the target’s GDN recurrent state with a weight-shared second pass, a logit refiner, a rejected-position carry and a selector-ranked tree (section 2).

2. A training procedure that grows the drafter in three warm-started stages, each new part starting at zero (sections 3 and 6).

3. Acceptance results on Qwen3.8-27B across 14 benchmarks, thinking on and off, with every output checked token by token against the target’s greedy decode and like-loop comparisons that separate the drafter from the decoding loop (section 4).

## 2 The Dash drafter

Figure 2 shows one round of Dash. The subsections below follow it in order.

### 2.1 Preliminaries

**Notation.** The target has 64 layers: 48 Gated DeltaNet (GDN) layers and 16 full-attention layers, one in every four. A round starts at an anchor position $a$, the last token the target has committed. The drafter proposes tokens for the positions $a{+}1, \ldots, a{+}15$, and the target verifies them in one forward pass.

**Acceptance.** Let $A_r$ be the number of draft tokens the target accepts in round $r$: the length of the longest prefix of the draft that matches the target’s greedy choice at each position. We report

$$
\tau = \frac{\sum_r A_r}{\#\text{rounds}},
$$

the accepted draft tokens per verify round. We do not count the bonus token that the target itself produces at the first mismatch. Papers that count it report $\tau + 1$. With a 16-slot block, $A_r$ is at most 15.

**GDN layers.** A GDN layer [45] keeps no cache of past tokens. Per value head it keeps a recurrent state $S \in \mathbb{R}^{128 \times 128}$ and updates it at every token $t$:

$$
S \leftarrow e^{g_t} S,
$$

$$
S \leftarrow S + k_t \left(\beta_t (v_t - S^\top k_t)\right)^\top,
$$

$$
o_t = S^\top q_t,
$$

where $q_t$ and $k_t$ are L2-normalised, $\beta_t \in (0, 1)$ is a learned write strength, and $g_t \le 0$ a learned decay. In Qwen3.8-27B each GDN layer has 16 key heads and 48 value heads, both of dimension 128, and the state is kept in fp32. The state after position $a$ is a fixed-size summary of the whole prefix.

**The DFlash2 base.** Dash starts from DFlash2’s block drafter [3, 47], a 5-layer transformer of the target’s width (hidden 5,120, MLP 17,408). Its block has 16 slots: slot 0 holds the true anchor token and slots 1–15 a mask token, embedded with the target’s frozen embedding. Slot $k$ predicts the token at $a{+}k$ through the target’s frozen output head. Inside the block, attention is not causal, so all 15 slots are drafted in one forward. The drafter conditions on the target through a fused read: the target’s hidden states at layers 5, 19, 33, 47 and 61 are concatenated, projected to the drafter width, and supplied as attention context in every drafter layer. We use a 4,096-token context window behind the anchor. A grouped causal convolution along the block (kernel 2, groups 16) sits around each layer’s attention and MLP, as in DFlash2.

**The selector.** DFlash2’s selector re-ranks each slot’s 16 most likely tokens, given the token chosen at the slot before:

$$
s_j(c \mid p) = l_j(c) + \left\langle A(p) \odot P h_j, B(c) \right\rangle,
$$

where $l_j$ is slot $j$’s logit, $h_j$ its final hidden state, $P$ a projection to rank 256, and $A$ and $B$ per-token codebooks of rank 256 for the preceding token $p$ and the candidate $c$. Under greedy decoding the drafter walks the block left to right, taking the best-scoring candidate at each slot, with the anchor as slot 0’s predecessor. We write $p_{\text{sel}}(c \mid p)$ for the softmax of these 16 scores.

**Lossless verification.** In a chain, the target runs one forward over $[a, d_1, \ldots, d_{15}]$ and accepts the longest prefix that matches its own greedy choices. On a hybrid target this needs one step more than on a transformer: the verify forward also advances every GDN state through the rejected tokens, and the state cannot be cropped back the way a KV cache can. We therefore save the GDN and convolution states before verifying, restore them after acceptance, and re-run the committed tokens. In a tree, each branch needs its own copy of the GDN state; we duplicate the states at each branch point and verify every branch in the same forward. Either way the committed output is exactly the target’s own greedy decode, which we check token by token for every output (section 4).

### 2.2 Reading the hybrid target

Dash keeps the fused read of hidden states unchanged and adds a state read: four drafter layers read the target’s GDN state directly.

**The state read.** Drafter layers 2, 3, 4 and 5 each read one target GDN layer, at depths 9, 25, 41 and 57, spread through the target. The first drafter layer has no state read. The read reuses the GDN layer’s own operation, with the query taken from the drafter: for a drafter hidden state $h_t$ at slot $t$,

$$
q_t = \text{normalise}(W_q h_t),
$$

$$
o_t = S^\top q_t,
$$

$$
\text{out}_t = W_o \text{RMSNorm}(o_t),
$$

where $q_t$ has 16 heads of 128 dimensions, shared across the 48 value heads as in GDN, $o_t$ is computed per value head in fp32, and $W_o$ maps back to width 5,120. The result is added to the residual stream after the layer’s attention and before its MLP: $h_t \leftarrow h_t + \text{out}_t$. $S$ is the target’s state after the committed prefix, so all slots in the block read the same state. $W_o$ starts at zero, so a newly added state read leaves the drafter’s output unchanged. Each read adds 41.9M parameters, 167.8M for the four.

**The form of the read.** GDN’s own output is a linear read of its state with a learned query, $o = S^\top q$. The state read asks the same state a different question: the query comes from what the drafter is drafting rather than from the token the target is processing. The cost is one small matrix product per head per slot, independent of the context length.

### 2.3 Drafting the block

**Two passes.** A single non-causal pass drafts every slot without knowing what the other slots chose. Dash runs the drafter twice with the same weights. Pass 2’s input at each slot $j \ge 1$ is pass 1’s input plus a projection of the embedding of pass 1’s best token at that slot:

$$
x_j^{(2)} = x_j^{(1)} + P_2 E\left(\arg\max \text{pass 1}_j\right),
$$

where $P_2$ is a $5{,}120 \times 5{,}120$ matrix that starts at zero, so pass 2 starts identical to pass 1. The context (fused read, state read) is computed once per round and shared by both passes. Pass 2’s output is the draft. $P_2$ adds 26.2M parameters.

**Refiner.** A low-rank refiner [39] corrects pass 2’s logits using the tokens drafted before each slot. For slots $k = 0, \ldots, 14$ it forms a rank-256 code $a_k$ from the slot’s hidden state, the block’s mean hidden state, and the embedding of the token drafted at the slot before; mixes the codes causally along the block with a strictly lower-triangular per-channel matrix $L$; passes them through a small MLP; and adds the result to the logits:

$$
c_k = a_k + \sum_{j < k} L_{k,j} \odot a_j,
$$

$$
z_k = c_k + \text{MLP}(c_k),
$$

$$
l'_k = l_k + \text{lm\_head}(W_r z_k).
$$

$W_r$ and $L$ start at zero, so a newly added refiner leaves the logits unchanged. In the tree loop we use, each refined row is computed on the node’s own prefix, so the refiner needs no iteration. It adds 5.8M parameters.

### 2.4 Selecting and verifying a tree

**Selector training.** The selector is trained with a 16-way cross-entropy on the true next token among the slot’s 16 candidates. Where the true token is not among them, DFlash2’s recipe drops the position; we instead put the true token in place of the weakest candidate, so every position trains the selector, and we weight the term by 0.25 against the distillation loss. We call this term W4-bc.

**The tree.** The verify forward has room for 16 tokens, which are the anchor and 15 draft nodes. A chain spends all 15 on one path. Dash spends them on a tree around the selector’s chain, chosen best-first by the probability that each node is reached:

- Chain nodes: the selector’s walk $w_1, \ldots, w_{15}$. The yield of the chain up to slot $j$ is the product of $p_{\text{sel}}$ along it.

- Siblings: at slot $j$, the selector’s next three candidates after $w_j$ (conditional ranks 2–4). A sibling’s yield is the chain’s yield up to $j{-}1$ times its own $p_{\text{sel}}$. Siblings are allowed at any slot up to one past the chain’s current end.

- Children: each chosen sibling may take one child, the selector’s best token at slot $j{+}1$ given that sibling. The tree is at most two nodes deep off the chain.

At each of the 15 picks we add the candidate node with the highest yield, breaking ties chain first, then sibling, then child, then earlier slot. The target verifies the whole tree in one forward with a tree attention mask and a GDN state copy per branch (section 2.1), and accepts the longest path that matches its greedy decode. Best-first expansion over path-probability products follows BASTION [30]; our node set is a restriction of theirs, scored with the selector’s probabilities, at a fixed budget of 16. Figure 3 shows an example: the chain alone would have accepted 3 tokens; a sibling at slot 4 and its child raise that to 5.

### 2.5 Carrying the rejected positions

When the target rejects part of a block, the verify forward has still computed its hidden states at every rejected position. A normal round throws them away. Dash keeps them for one round, following carryover drafting [17]. After a round that accepts $A < 15$ tokens, the target’s tapped hidden states at the rejected positions $a{+}A{+}1, \ldots, a{+}15$ pass through the drafter’s fused-read projection, receive a learned marker vector, and join the next block’s attention context at their true positions. They are replaced every round. The marker starts at zero, so a newly added carry leaves the drafter unchanged; it adds 5,120 parameters. In the tree loop we carry the chain’s rejected nodes, not the siblings. The carry costs no extra target compute: the states come from a verify forward that already ran.

The final drafter has 2,124,179,968 parameters, against 1,924,404,480 for the released DFlash2 drafter.

## 3 Training

### 3.1 Data

Dash is distilled from the target’s own outputs. For each training prompt we generate the target’s greedy continuation (temperature 0, bf16, the target’s own chat template) and train the drafter to predict it. Each prompt is used twice, once with thinking off and once with thinking on (reasoning effort “xhigh”), so a single drafter serves both modes. Continuations are capped at 1,024 tokens. A seeded 25 % of the thinking-on rows with short or medium prompts are extended to 4,096.

Figure 3: How Dash builds and verifies its tree. The selector’s chain runs along the top ($w_1, \ldots, w_{11}$); siblings ($s'$, the selector’s next-ranked token at a slot) and each sibling’s one child hang below it. The 15 nodes are picked best-first by the probability of being reached; the small numbers give the order. The target verifies all 16 tokens (the anchor $a$ and the 15 nodes) in one forward pass. Here it rejects the chain at $w_4$ but accepts the sibling $s'_4$ and its child $c_5$, so the round accepts 5 tokens where the chain alone would accept 3. Probabilities are illustrative; the tree is built by the same rule as the decode loop.

Table 1: Training data. Each prompt appears twice, with thinking off and on; each row is the prompt plus the target’s own greedy continuation. Tokens in millions.

| Set | Content (prompts) | Prompts | Rows | Prompt tok. | Cont. tok. |
|---|---|---|---|---|---|
| Short | math 291,200; chat 127,296; code 3,411 | 421,907 | 843,814 | 105.5 | 570.5 |
| Short, extension | math 260,000; chat 227,500; code 162,500 | 650,000 | 1,300,000 | 224.2 | 1,171.4 |
| Long | 2k, 4k, 8k, 16k-token prompts | 183,043 | 366,086 | 2,005.5 | 340.5 |
| Long, 16k fill | 16k-token prompts | 44,135 | 88,270 | 1,345.4 | 84.9 |
| Total | | 1,299,085 | 2,598,170 | 3,680.5 | 2,167.3 |

The pool has 2,598,170 rows: 1,299,085 prompts in two modes, 5.85B tokens in all, of which 3.68B are prompt and 2.17B continuation (table 1). Prompts come from chat (WildChat [49], UltraChat [10]), math (GSM8K [6], MATH [13], NuminaMath-1.5 [31, 21], OpenMathInstruct-2 [36]), code (evol-codealpaca [35, 26], self-oss-instruct-sc2 [41, 42], UltraInteract [46], github-code-clean [7]), general instruction data (open-perfectblend [19, 44], MT-Bench [50]), and long documents (Qasper [9], arXiv [8] and GovReport [14], Wikipedia [43], Multi-News [11]) for prompts of 2k–16k tokens. Training balances the two modes by supervised positions, 50/50 within a 48/52 band.

**Decontamination.** We drop a training prompt if it matches an evaluation prompt exactly after normalisation, shares a 13-token span with one, or (for math) has the same set of numbers. The DSpine evaluation subsamples (section 4) were then drawn only from prompts with no exact or $\ge$ 50 % 13-gram overlap with the training pool. MACRO-14 has no exact and two $\ge$ 50 % overlaps with the pool. FT27 (section 3.3) saw some HumanEval and MT-Bench test prompts in training; Dash’s lead is about the same on them.

### 3.2 Objective

**Anchors.** Each training sequence is a prompt and its continuation. We pick 16 anchors per sequence at 64-token boundaries in the continuation (all of them if there are fewer), and at each anchor the drafter drafts the next block of 15 tokens from the target’s state at that anchor.

**Distillation.** At each drafted slot the drafter matches the target’s next-token distribution: we take the target’s 64 most likely tokens at temperature 1, renormalise them to $q$, and minimise the cross-entropy $-\sum_i q_i \log p(i)$. Earlier slots matter more, because a block is accepted from the left: slot $k$ ($k = 0, \ldots, 14$) is weighted by $e^{-k/7}$. The teacher runs online, in the same step, rather than from stored distributions.

**Selector.** The W4-bc term of section 2.4 is added with weight 0.25.

**Two passes and the refiner.** The loss is applied to both passes, with pass 1 at half weight:

$$
\mathcal{L} = \mathcal{L}(\text{pass 2}) + 0.5\,\mathcal{L}(\text{pass 1}) + 0.25\,\mathcal{L}_{\text{sel}}(\text{pass 2}).
$$

The refiner’s output is trained the same way, with the base logits’ loss kept beside it at a weight that falls from 0.6 to 0.2 over training, plus a term on the refined logits given the drafter’s own (not the true) earlier tokens.

**Carry.** The carry of section 2.5 is trained the way it is used: draft, verify, draft again. For half of the anchors (a seeded coin), the drafter first drafts the block without gradients, the target verifies it, and the drafter is then trained at the first rejected position with the rejected positions’ hidden states in its context. The other half train without a carry. Rows longer than 10,329 tokens always train without one, to fit in memory.

### 3.3 Growing the drafter one part at a time

Dash was not trained from scratch. It was grown in three stages, each starting from the last, and each new part entered at zero, so the drafter it was added to was unchanged at the first step:

1. FT27: the released DFlash2 drafter for Qwen3.8-27B, fine-tuned from block 8 to block 16 on the target’s continuations of 10,142 prompts (1,899 steps, learning rate $6 \times 10^{-5}$).

2. V1: FT27 plus the state read, trained on 1.19M rows (9,321 steps).

3. Dash: V1 plus the second pass, the refiner and the carry, trained on the full pool of section 3.1 (19,730 steps).

### 3.4 Optimisation

We use Muon [15, 25] for the matrices (Newton–Schulz with coefficients (2, −1.5, 0.5), momentum 0.95, weight decay $10^{-4}$) and AdamW for 1-D parameters and the selector codebooks. The target’s embedding and output head stay frozen. The learning rate is $10^{-4}$, with 200 warm-up steps and a cosine decay to zero over 19,730 steps, one pass over the pool. Gradients are clipped at 1.0. We keep an exponential moving average of the weights (decay 0.999) beside them; all acceptance numbers in this paper use the raw weights, which the EMA does not beat (+0.008 [−0.035, +0.047] thinking off, −0.012 [−0.068, +0.046] thinking on).

Training ran on one node of 8 H200 GPUs, 16 sequences per GPU (128 per step).

## 4 Acceptance results

### 4.1 Setup

**Target and decoding.** The target is Qwen3.8-27B at a fixed revision, decoding greedily in bf16. We report $\tau$, the accepted draft tokens per verify round, without the bonus token (section 2.1); add 1 to compare with papers that count it.

**Benchmarks.** We evaluate on two suites: MACRO-14 with thinking off, and DSpine with thinking off and on.

- **MACRO-14**: 14 benchmarks across math (GSM8K, MATH-500, AIME 2024, 2025 and 2026), code (HumanEval, MBPP, LBPP, LiveCodeBench, SWE-bench), tool use (BFCL) and chat (MT-Bench, AlpacaEval, Arena-Hard v2); 506 prompts, 30–64 per benchmark, up to 2,048 new tokens.

- **DSpine**: 8 public benchmarks (GSM8K, MATH-500, MBPP, HumanEval, LiveCodeBench, both MT-Bench turns, Arena-Hard); 100 prompts per benchmark with thinking off and 50 with thinking on (79 and 50 for MT-Bench), up to 2,048 new tokens. The prompts are a seeded subsample of prompts with no overlap with our training pool (section 3.1).

**Comparisons.** We compare against the released DFlash2 drafter for the same target, run in its own decoding loop [3, 47]. Its loop is a selector-ranked chain at its native block of 8. Section 4.3 adds drafters run inside Dash’s loop for a like-for-like comparison.

**Statistics.** Every comparison is paired: both drafters run on the same prompts, and we report the difference with a 95 % confidence interval from a bootstrap over prompts (2,000 resamples; MT-Bench resampled by question).

**Losslessness.** Every output of every run is compared token by token with the target’s own greedy decode. An output passes if it is identical, or if it first differs at a position where the two candidate tokens are within 2 bf16 ulps of each other in the target’s logits (a numerical tie that the target’s own kernels can break either way). Any other divergence withholds the prompt from the run. Across all runs in this section, three outputs were withheld, none of them Dash’s: one DFlash2 output (DSpine Arena-Hard, thinking on), and the V1 and Uno outputs for the same MACRO-14 LBPP prompt. Section A gives the details.

Table 2: MACRO-14, thinking off. $\tau$ is accepted draft tokens per round; ∆ = Dash − DFlash2, paired, with its 95 % confidence interval.

| Benchmark | $n$ | Dash | DFlash2 | Ratio | ∆ [95 % CI] |
|---|---|---|---|---|---|
| GSM8K | 64 | 8.97 | 5.41 | 1.66 | +3.56 [3.07, 4.07] |
| MATH-500 | 64 | 9.28 | 5.47 | 1.70 | +3.82 [3.55, 4.10] |
| AIME 2024 | 30 | 8.33 | 5.17 | 1.61 | +3.16 [2.75, 3.61] |
| AIME 2025 | 30 | 8.38 | 5.28 | 1.59 | +3.10 [2.62, 3.61] |
| AIME 2026 | 30 | 8.23 | 4.99 | 1.65 | +3.24 [2.89, 3.59] |
| HumanEval | 32 | 9.23 | 5.32 | 1.74 | +3.91 [3.63, 4.19] |
| MBPP | 32 | 7.47 | 4.78 | 1.56 | +2.69 [2.44, 3.06] |
| LBPP | 32 | 7.31 | 4.56 | 1.60 | +2.76 [2.50, 3.06] |
| LiveCodeBench | 32 | 6.92 | 4.27 | 1.62 | +2.65 [2.38, 2.96] |
| SWE-bench | 32 | 5.08 | 3.35 | 1.51 | +1.72 [1.58, 1.87] |
| BFCL | 32 | 7.64 | 4.60 | 1.66 | +3.04 [2.63, 3.47] |
| MT-Bench | 32 | 3.93 | 2.59 | 1.52 | +1.34 [1.16, 1.60] |
| AlpacaEval | 32 | 3.61 | 2.37 | 1.52 | +1.24 [1.13, 1.39] |
| Arena-Hard v2 | 32 | 4.57 | 3.03 | 1.51 | +1.54 [1.25, 1.89] |
| Average | | 7.07 | 4.37 | 1.62 | |

### 4.2 Main results

Dash leads on every benchmark in both suites and both modes, and every confidence interval is far from zero (tables 2 and 3). The lead is largest on math and most code benchmarks (up to 1.82×, DSpine HumanEval) and smallest on open-ended chat (1.45–1.57×). Thinking on lowers acceptance for both drafters, by about a quarter for Dash (6.36 to 4.58 pooled) and DFlash2 alike (3.95 to 3.03), so the ratio falls only from 1.61× to 1.51×.

### 4.3 Separating the drafter from the loop

The comparison above changes two things at once: the drafter and the decoding loop. To separate them we run two earlier drafters in Dash’s own tree loop, on the same prompts:

- **FT27**: the released DFlash2 drafter fine-tuned to block 16 on the target’s outputs (section 3.3), i.e. DFlash2’s architecture with our loop and some of our training;

- **V1**: FT27 plus the state read.

On MACRO-14, FT27 and V1 trail Dash on all 14 benchmarks, by 0.54 and 0.46 tokens per round on average (table 4). Read down the table: moving DFlash2’s architecture into Dash’s loop and training it on the target’s outputs (DFlash2 → FT27) accounts for most of the gap, and the rest of Dash’s recipe adds 0.24–0.62 tokens per round on top, 6–11 %.

### 4.4 Comparison with Uno

Uno [34, 37] drafts differently: rather than a separate drafter, the target itself carries a low-rank second weight set that drafts a block in one forward. We compare against a Uno drafter for the same target, decoded with a 16-token tree. Its loop differs from Dash’s, so like the DFlash2 rows of section 4.2 this compares two systems, not two drafters (table 5).

With thinking off, Dash leads Uno on all eight benchmarks, by 0.93 tokens per round pooled. With thinking on the two are tied pooled (−0.01 [−0.09, 0.06]): Dash leads on GSM8K and MBPP, Uno on the second MT-Bench turn, and the rest are within noise. On MACRO-14, Dash leads Uno on 13 of the 14 benchmarks, by 0.25 to 2.06 tokens per round; on Arena-Hard v2 the two are tied (+0.04 [−0.26, 0.39]).

Table 3: DSpine, thinking off and on. Columns as in table 2; “pooled” is total accepted tokens over total rounds across all prompts. With thinking on, one DFlash2 Arena-Hard output was withheld (section 4.1); its rows pair 49 and 399 prompts.

| Benchmark | $n$ | Dash | DFlash2 | Ratio | ∆ [95 % CI] |
|---|---|---|---|---|---|
| *Thinking off* | | | | | |
| GSM8K | 100 | 9.11 | 5.14 | 1.77 | +3.97 [3.44, 4.58] |
| MATH-500 | 100 | 8.92 | 5.20 | 1.72 | +3.72 [3.46, 3.99] |
| MBPP | 100 | 8.21 | 4.94 | 1.66 | +3.26 [2.87, 3.72] |
| HumanEval | 100 | 9.90 | 5.44 | 1.82 | +4.46 [3.81, 5.24] |
| LiveCodeBench | 100 | 6.76 | 4.28 | 1.58 | +2.48 [2.32, 2.65] |
| MT-Bench t1 | 79 | 4.59 | 2.93 | 1.57 | +1.66 [1.49, 1.88] |
| MT-Bench t2 | 79 | 4.60 | 2.98 | 1.54 | +1.62 [1.46, 1.84] |
| Arena-Hard | 100 | 5.06 | 3.25 | 1.56 | +1.81 [1.67, 1.99] |
| Pooled | 758 | 6.36 | 3.95 | 1.61 | +2.41 [2.29, 2.54] |
| *Thinking on* | | | | | |
| GSM8K | 50 | 7.10 | 4.33 | 1.64 | +2.77 [2.43, 3.29] |
| MATH-500 | 50 | 5.43 | 3.53 | 1.54 | +1.90 [1.66, 2.23] |
| MBPP | 50 | 5.15 | 3.25 | 1.59 | +1.91 [1.75, 2.09] |
| HumanEval | 50 | 5.23 | 3.43 | 1.52 | +1.79 [1.56, 2.09] |
| LiveCodeBench | 50 | 4.21 | 2.83 | 1.49 | +1.38 [1.24, 1.52] |
| MT-Bench t1 | 50 | 4.20 | 2.81 | 1.49 | +1.39 [1.24, 1.55] |
| MT-Bench t2 | 50 | 4.06 | 2.70 | 1.50 | +1.36 [1.23, 1.51] |
| Arena-Hard | 50 | 4.01 | 2.76 | 1.45 | +1.27 [1.12, 1.42] |
| Pooled | 400 | 4.58 | 3.03 | 1.51 | +1.55 [1.48, 1.63] |

## 5 Serving throughput on H200

Higher acceptance only helps if it survives a real serving engine, where Dash’s larger drafter and its tree verification cost time. We integrated Dash into vLLM 0.28 [18]: the target’s GDN states are read in place, the tree is verified in one forward with a tree attention mask and a GDN state per branch, and the tree is selected on the GPU. All of it is written in Triton and PyTorch.

At batch size 1 on one H200, Dash is 3.6 % faster than DFlash2: 264.6 against 255.4 tokens per second. Both ran on the same GPU, on 96 prompts from GSM8K, HumanEval and MT-Bench, and the output is lossless.

We also ported Dash to SGLang 0.5.23 [51], which already verifies trees on GDN targets with a state per tree node. At batch size 1 on one H200, Dash (one-pass) is 9.3 % faster than SGLang’s own DFlash2 support: 266.4 against 243.6 tokens per second, on the same 96 prompts.

## 6 Ablations

In this section, we remove one part of Dash at a time and measure what its contribution was. Decoding ablations use the final drafter (section 6.1) while training ablations come from the live training runs (section 6.2).

Table 4: Like-loop comparison: all drafters but the last run in Dash’s tree loop (16 tokens). $\tau$, and the paired ∆ against Dash with its 95 % confidence interval.

| Drafter | MACRO-14 $\tau$ | DSpine off, pooled $\tau$ | DSpine off, pooled ∆ [95 % CI] | DSpine on, pooled $\tau$ | DSpine on, pooled ∆ [95 % CI] |
|---|---|---|---|---|---|
| Dash | 7.07 | 6.36 | | 4.58 | |
| V1 | 6.60 | 5.83 | −0.54 [−0.59, −0.49] | 4.34 | −0.24 [−0.32, −0.16] |
| FT27 | 6.52 | 5.74 | −0.62 [−0.67, −0.57] | 4.24 | −0.33 [−0.41, −0.26] |
| DFlash2, own loop | 4.37 | 3.95 | −2.41 [−2.54, −2.29] | 3.03 | −1.55 [−1.63, −1.48] |

Table 5: Dash against Uno on DSpine. $\tau$, and ∆ = Dash − Uno, paired, with its 95 % confidence interval. The loops differ (section 4.4).

| Benchmark | Dash | Uno | ∆ [95 % CI] | Dash | Uno | ∆ [95 % CI] |
|---|---|---|---|---|---|---|
| GSM8K | 9.11 | 6.98 | +2.13 [1.76, 2.60] | 7.10 | 6.54 | +0.56 [0.33, 0.95] |
| MATH-500 | 8.92 | 6.97 | +1.96 [1.73, 2.20] | 5.43 | 5.45 | −0.03 [−0.22, 0.23] |
| MBPP | 8.21 | 6.10 | +2.10 [1.69, 2.60] | 5.15 | 4.64 | +0.52 [0.32, 0.75] |
| HumanEval | 9.90 | 8.52 | +1.38 [1.09, 1.75] | 5.23 | 5.04 | +0.19 [−0.13, 0.51] |
| LiveCodeBench | 6.76 | 5.48 | +1.29 [1.11, 1.45] | 4.21 | 4.31 | −0.10 [−0.23, 0.04] |
| MT-Bench t1 | 4.59 | 4.11 | +0.48 [0.31, 0.70] | 4.20 | 4.35 | −0.16 [−0.39, 0.09] |
| MT-Bench t2 | 4.60 | 4.39 | +0.21 [0.05, 0.42] | 4.06 | 4.28 | −0.23 [−0.33, −0.12] |
| Arena-Hard | 5.06 | 4.65 | +0.42 [0.28, 0.57] | 4.01 | 4.15 | −0.14 [−0.28, 0.01] |
| Pooled | 6.36 | 5.44 | +0.93 [0.82, 1.04] | 4.58 | 4.59 | −0.01 [−0.09, 0.06] |

### 6.1 Decoding

We turn off one decoding part at a time on DSpine with thinking off (8 benchmarks, 758 prompts, up to 2,048 new tokens), and compare each run with the full Dash loop on the same prompts and the same GPU (table 6). Every output passed the losslessness check; none was withheld.

**Tree.** Replacing the 16-node tree with the selector-ranked chain, at the same drafter, lowers acceptance by 0.72 tokens per round pooled, 13 % of the chain’s 5.64. The tree is ahead on all eight benchmarks; only GSM8K’s interval touches zero.

**Carry.** Turning off the carry of rejected positions lowers acceptance by 0.30 tokens per round pooled, 5 % of the no-carry loop’s 6.06. It is ahead on all eight benchmarks, and the interval excludes zero on seven (not HumanEval).

### 6.2 Training

**Warm start.** We also trained the same architecture from scratch, at the same scale. After 6,000 steps it reached only 0.744 and 0.716 of FT27’s acceptance (thinking off / on), with the shortfall at the first three slots. Starting from V1 keeps what the earlier stages learned, and the new parts add to it.

**Training to the end.** The final drafter beats its own 6,000-step checkpoint by 0.168 tokens per round on MACRO-14 [0.084, 0.258].

Table 6: Decoding ablations on DSpine, thinking off. $\tau$ with one part removed from Dash’s loop, and ∆ = full − variant, paired, with its 95 % confidence interval. Full = Dash as in table 3.

| Benchmark | Full | Chain instead of tree $\tau$ | Chain instead of tree ∆ [95 % CI] | No carry $\tau$ | No carry ∆ [95 % CI] |
|---|---|---|---|---|---|
| GSM8K | 9.11 | 8.77 | +0.34 [−0.01, 0.60] | 8.88 | +0.23 [0.08, 0.36] |
| MATH-500 | 8.92 | 8.37 | +0.55 [0.38, 0.72] | 8.71 | +0.21 [0.06, 0.37] |
| MBPP | 8.21 | 7.45 | +0.76 [0.58, 0.93] | 7.90 | +0.31 [0.02, 0.55] |
| HumanEval | 9.90 | 9.50 | +0.40 [0.10, 0.70] | 9.80 | +0.10 [−0.29, 0.44] |
| LiveCodeBench | 6.76 | 5.99 | +0.77 [0.59, 0.94] | 6.53 | +0.24 [0.08, 0.38] |
| MT-Bench t1 | 4.59 | 3.89 | +0.70 [0.61, 0.79] | 4.33 | +0.26 [0.19, 0.33] |
| MT-Bench t2 | 4.60 | 3.89 | +0.72 [0.60, 0.85] | 4.36 | +0.25 [0.08, 0.37] |
| Arena-Hard | 5.06 | 4.35 | +0.71 [0.62, 0.82] | 4.71 | +0.36 [0.26, 0.45] |
| Pooled | 6.36 | 5.64 | +0.72 [0.67, 0.78] | 6.06 | +0.30 [0.24, 0.36] |

## 7 Related work

**Drafters.** Speculative decoding [20, 2] pairs a target with a cheap drafter and verifies the draft losslessly. Drafters that read the target’s hidden states, such as Medusa and the EAGLE family [1, 22, 23, 48], draft one token per step. Block drafters draft many positions in one forward: DFlash and DFlash2 [3, 47] condition a block drafter on hidden states from several target layers, and Dash starts from DFlash2. Uno [34, 37] instead adds a low-rank weight set to the target itself and drafts a block from it (section 4.4).

**Hybrid and recurrent targets.** Speculative decoding on targets with linear or state-space layers needs state handling that a key-value cache does not: the state cannot be rolled back, and each tree branch needs its own copy. SpecLA [40] gives a serving runtime for Gated DeltaNet targets, with tree verification and a drafter trained on the target’s recurrent features; other work verifies trees on GDN layers as well [12, 38, 27]. Mamba drafters [5] use a recurrent model as the drafter. Dash differs in where the state goes: its block drafter reads the target’s GDN state directly, at four depths.

**Tree verification.** Verifying a tree of candidates rather than one chain raises acceptance for the same verify cost [28, 1, 23, 4]. Dash builds its tree best-first by path probability, as in BASTION [30], scored with its selector.

**Parts we adapt.** Dash’s refiner is adapted from xPress [39], and its carry of rejected positions applies carryover drafting [17] to a block drafter on a hybrid target.

## 8 Conclusion

Hybrid models keep most of their context in the GDN state. Current drafters never look at it. Dash does. It also drafts each block twice, fixes up the logits, reuses the rejected positions, and verifies a tree.

On Qwen3.8-27B, Dash accepts 7.07 tokens per round on average over 14 benchmarks. DFlash2 accepts 4.37. Dash also beats a DFlash2-style drafter run in the same loop, on all 14. In serving it is faster than DFlash2 in both vLLM and SGLang. And we check every output against the target’s own greedy decode.

## References

- [1] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. *arXiv preprint arXiv:2401.10774*, 2024.

- [2] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling. *arXiv preprint arXiv:2302.01318*, 2023.

- [3] Jian Chen et al. DFlash: Block diffusion for flash speculative decoding. *arXiv preprint arXiv:2602.06036*, 2026.

- [4] Zhuoming Chen, Avner May, Ruslan Svirschevski, Yuhsun Huang, Max Ryabinin, Zhihao Jia, and Beidi Chen. Sequoia: Scalable, robust, and hardware-aware speculative decoding. *arXiv preprint arXiv:2402.12374*, 2024.

- [5] Daewon Choi et al. Mamba drafters for speculative decoding. *arXiv preprint arXiv:2506.01206*, 2025.

- [6] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.

- [7] CodeParrot. github-code-clean. `https://huggingface.co/datasets/codeparrot/github-code-clean`, 2022. Hugging Face dataset.

- [8] Arman Cohan, Franck Dernoncourt, Doo Soon Kim, Trung Bui, Seokhwan Kim, Walter Chang, and Nazli Goharian. A discourse-aware attention model for abstractive summarization of long documents. In *Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 2 (Short Papers)*, pages 615–621, 2018.

- [9] Pradeep Dasigi, Kyle Lo, Iz Beltagy, Arman Cohan, Noah A. Smith, and Matt Gardner. A dataset of information-seeking questions and answers anchored in research papers. In *Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, pages 4599–4610, 2021.

- [10] Ning Ding, Yulin Chen, Bokai Xu, Yujia Qin, Shengding Hu, Zhiyuan Liu, Maosong Sun, and Bowen Zhou. Enhancing chat language models by scaling high-quality instructional conversations. In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, pages 3029–3051, 2023.

- [11] Alexander Fabbri, Irene Li, Tianwei She, Suyi Li, and Dragomir Radev. Multi-News: A large-scale multi-document summarization dataset and abstractive hierarchical model. In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, pages 1074–1084, 2019.

- [12] Sneha Murthy Ghantasala et al. TreeWY: Speculative verification for gated DeltaNet hybrids. *arXiv preprint arXiv:2608.20961*, 2026.

- [13] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the MATH dataset. In *Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks*, 2021.

- [14] Luyang Huang, Shuyang Cao, Nikolaus Parulian, Heng Ji, and Lu Wang. Efficient attentions for long document summarization. In *Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, pages 1419–1436, 2021.

- [15] Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, and Jeremy Bernstein. Muon: An optimizer for hidden layers in neural networks. `https://kellerjordan.github.io/posts/muon/`, 2024.

- [16] Kimi Team, Yu Zhang, Zongyu Lin, Xingcheng Yao, Jiaxi Hu, Fanqing Meng, Chengyin Liu, Xin Men, Songlin Yang, Zhiyuan Li, Wentao Li, Enzhe Lu, Weizhou Liu, Yanru Chen, Weixin Xu, et al. Kimi Linear: An expressive, efficient attention architecture. *arXiv preprint arXiv:2510.26692*, 2025.

- [17] Jahyun Koo, Sunghyeon Woo, Jaeeun Kil, et al. Carryover drafting: Recycling rejected states for speculative decoding. *arXiv preprint arXiv:2609.14717*, 2026.

- [18] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention. In *Proceedings of the 29th Symposium on Operating Systems Principles*, 2023.

- [19] Maxime Labonne. Open-PerfectBlend. `https://huggingface.co/datasets/mlabonne/open-perfectblend`, 2024. Hugging Face dataset.

- [20] Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In *International Conference on Machine Learning*, 2023.

- [21] Jia Li, Edward Beeching, Lewis Tunstall, Ben Lipkin, Roman Soletskyi, Shengyi Huang, Kashif Rasul, Longhui Yu, Albert Q. Jiang, Ziju Shen, Zihan Qin, Bin Dong, Li Zhou, Yann Fleureau, Guillaume Lample, and Stanislas Polu. NuminaMath: The largest public dataset in AI4Maths with 860k pairs of competition math problems and solutions. `https://github.com/project-numina/aimo-progress-prize/blob/main/report/numina_dataset.pdf`, 2024. Technical report.

- [22] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE: Speculative sampling requires rethinking feature uncertainty. *arXiv preprint arXiv:2401.15077*, 2024.

- [23] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-2: Faster inference of language models with dynamic draft trees. *arXiv preprint arXiv:2406.16858*, 2024.

- [24] Opher Lieber, Barak Lenz, Hofit Bata, Gal Cohen, Jhonathan Osin, Itay Dalmedigos, Erez Safahi, Shaked Meirom, Yonatan Belinkov, Shai Shalev-Shwartz, Omri Abend, Raz Alon, Tomer Asida, Amir Bergman, Roman Glozman, Michael Gokhman, Avashalom Manevich, Nir Ratner, Noam Rozen, Erez Shwartz, Mor Zusman, and Yoav Shoham. Jamba: A hybrid Transformer-Mamba language model. *arXiv preprint arXiv:2403.19887*, 2024.

- [25] Jingyuan Liu, Jianlin Su, Xingcheng Yao, Zhejun Jiang, Guokun Lai, Yulun Du, Yidao Qin, Weixin Xu, Enzhe Lu, Junjie Yan, Yanru Chen, Huabin Zheng, Yibo Liu, Shaowei Liu, Bohong Yin, Weiran He, Han Zhu, Yuzhi Wang, Jianzhou Wang, Mengnan Dong, Zheng Zhang, Yongsheng Kang, Hao Zhang, Xinran Xu, Yutao Zhang, Yuxin Wu, Xinyu Zhou, and Zhilin Yang. Muon is scalable for LLM training. *arXiv preprint arXiv:2502.16982*, 2025.

- [26] Ziyang Luo, Can Xu, Pu Zhao, Qingfeng Sun, Xiubo Geng, Wenxiang Hu, Chongyang Tao, Jing Ma, Qingwei Lin, and Daxin Jiang. WizardCoder: Empowering code large language models with Evol-Instruct. In *The Twelfth International Conference on Learning Representations*, 2024.

- [27] Zhiyuan Ma et al. LumoTree: Path-parallel speculative verification for hybrid language models. *arXiv preprint arXiv:2609.23900*, 2026.

- [28] Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, et al. SpecInfer: Accelerating generative large language model serving with tree-based speculative inference and verification. *arXiv preprint arXiv:2305.09781*, 2023.

- [29] MiniMax, Aonian Li, Bangwei Gong, Bo Yang, Boji Shan, Chang Liu, Cheng Zhu, Chunhao Zhang, Congchao Guo, Da Chen, Dong Li, Enwei Jiao, Gengxin Li, Guojun Zhang, Haohai Sun, et al. MiniMax-01: Scaling foundation models with lightning attention. *arXiv preprint arXiv:2501.08313*, 2025.

- [30] Soowon Oh, Nam Cao, Yujin Kim, et al. Bastion: Budget-aware speculative decoding with tree-structured block diffusion drafting. *arXiv preprint arXiv:2605.29727*, 2026.

- [31] Project Numina. NuminaMath 1.5. `https://huggingface.co/datasets/AI-MO/NuminaMath-1.5`, 2025. Hugging Face dataset.

- [32] Zihan Qiu, Zekun Wang, Xiao Li, Yanpeng Li, Yang Xu, Yixuan Wang, Huaqing Zhang, Rui Men, Bochao Mao, Chengruidong Zhang, Fan Zhou, Hao Luo, Haofeng Huang, Haoran Lian, Haoyan Huang, et al. On the design of Qwen3.8-Next architecture: Evaluation, efficiency, and training stability. *arXiv preprint arXiv:2608.30320*, 2026.

- [33] Qwen Team. Qwen3.8-Max: A new bar for coding and cowork. `https://qwen.ai/blog?id=qwen3.8`, August 2026. Citation given on the `Qwen/Qwen3.8-27B` Hugging Face model card.

- [34] Subham Sekhar Sahoo, Lingjie Chen, Khiem Pham, Jonathan Geuter, Chaitanya Dwivedi, Varad Pimpalkhute, Yash Akhauri, Alexander Moreno, Mikhail Yurochkin, Zhenting Wang, Mostafa Elhoushi, Nolan Dey, Shane Bergsma, Joel Hestness, John Thickstun, Eric Xing, and Zhengzhong Liu. Unlocking lossless speedups in LLMs via discrete diffusion. *arXiv preprint arXiv:2609.04010*, 2026.

- [35] theblackcat102. evol-codealpaca-v1. `https://huggingface.co/datasets/theblackcat102/evol-codealpaca-v1`, 2023. Hugging Face dataset.

- [36] Shubham Toshniwal, Wei Du, Ivan Moshkov, Branislav Kisacanin, Alexan Ayrapetyan, and Igor Gitman. OpenMathInstruct-2: Accelerating AI for math with massive open-source instruction data. In *The Thirteenth International Conference on Learning Representations*, 2025.

- [37] Li Wan, Wentao Lu, and Jesse Clark. Making self-drafting fast on a hybrid model: A study of Uno on Qwen3.8-27B. *arXiv preprint arXiv:2612.33910*, 2026.

- [38] Li Wang, Yi Su, Xiabao Wu, Chiran You, Yongchao Liu, Zhan Qiu, Juelu Zhang, Jiajun Zheng, Fangxin Liu, Jie Zhang, Chen Tian, and Chengying Huan. Twig: Parallel and memory-efficient tree speculative decoding for hybrid-attention LLMs. *arXiv preprint arXiv:2608.01651*, 2026.

- [39] Zheng Wang, Davis Wertheimer, Yu Chin Fabian Lim, et al. XPress: Parallel refinement for diffusion drafters in speculative decoding. *arXiv preprint arXiv:2608.02438*, 2026.

- [40] Zhibin Wang et al. SpecLA: Efficient speculative decoding for linear-attention models. *arXiv preprint arXiv:2607.16673*, 2026.

- [41] Yuxiang Wei, Federico Cassano, Jiawei Liu, Yifeng Ding, Naman Jain, Harm de Vries, Leandro von Werra, Arjun Guha, and Lingming Zhang. StarCoder2-Instruct: Fully transparent and permissive self-alignment for code generation. `https://huggingface.co/blog/sc2-instruct`, 2024. Hugging Face blog; dataset `https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k`.

- [42] Yuxiang Wei, Federico Cassano, Jiawei Liu, Yifeng Ding, Naman Jain, Zachary Mueller, Harm de Vries, Leandro von Werra, Arjun Guha, and Lingming Zhang. SelfCodeAlign: Self-alignment for code generation. In *Advances in Neural Information Processing Systems*, 2024.

- [43] Wikimedia Foundation. Wikimedia downloads. `https://huggingface.co/datasets/wikimedia/wikipedia`, 2023. Hugging Face dataset, 20231101 dump; source `https://dumps.wikimedia.org`.

- [44] Tengyu Xu, Eryk Helenowski, Karthik Abinav Sankararaman, Di Jin, Kaiyan Peng, Eric Han, Shaoliang Nie, Chen Zhu, Hejia Zhang, Wenxuan Zhou, Zhouhao Zeng, Yun He, Karishma Mandyam, Arya Talabzadeh, Madian Khabsa, Gabriel Cohen, Yuandong Tian, Hao Ma, Sinong Wang, and Han Fang. The perfect blend: Redefining RLHF with mixture of judges. *arXiv preprint arXiv:2409.20370*, 2024.

- [45] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated delta networks: Improving Mamba2 with delta rule. In *The Thirteenth International Conference on Learning Representations*, 2025.

- [46] Lifan Yuan, Ganqu Cui, Hanbin Wang, Ning Ding, Xingyao Wang, Boji Shan, Zeyuan Liu, Jia Deng, Huimin Chen, Ruobing Xie, Yankai Lin, Zhenghao Liu, Bowen Zhou, Hao Peng, Zhiyuan Liu, and Maosong Sun. Advancing LLM reasoning generalists with preference trees. In *The Thirteenth International Conference on Learning Representations*, 2025.

- [47] z-lab. Qwen3.8-27B-DFlash2. `https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2`, 2026.

- [48] Lefan Zhang, Xiaodan Wang, Yanhua Huang, and Ruiwen Xu. Learning harmonized representations for speculative sampling. In *International Conference on Learning Representations*, 2025.

- [49] Wenting Zhao, Xiang Ren, Jack Hessel, Claire Cardie, Yejin Choi, and Yuntian Deng. WildChat: 1m ChatGPT interaction logs in the wild. In *The Twelfth International Conference on Learning Representations*, 2024.

- [50] Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric P. Xing, Hao Zhang, Joseph E. Gonzalez, and Ion Stoica. Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. In *Advances in Neural Information Processing Systems, Datasets and Benchmarks Track*, 2023.

- [51] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. SGLang: Efficient execution of structured language model programs. In *Advances in Neural Information Processing Systems*, 2024.

## A Evaluation protocol details

**Reference decode.** For every prompt we first run the target alone, with no drafter, at temperature 0. We run it twice: once with deterministic kernels and once with the default ones. We keep both outputs, and the target’s logits at every position.

**The check.** We compare each output of a speculative run with both reference outputs, token by token. There are three outcomes:

- Identical: the output matches a reference exactly.

- Floor: against at least one reference, the output first differs where the target is at a tie. That means the emitted token’s logit is within 2 bf16 ulps of the reference’s top-1 logit at that position. Two kernel paths of the same model can break such a tie either way, so this is not an error of the drafter.

- Not floor: any other divergence. We withhold that prompt from the run and report it.

The margin is tight. Real divergences sit far above it: in one earlier loop they had a median of 10 ulps and a maximum of 103. bf16 ties are not rare on this target. In one 24-prompt reference run, the top two logits were exactly equal at 58 of 5,947 positions.

**Determinism.** Target-only and DFlash2 runs give the same output bits every time. Dash in a serving engine does not always: the drafted tree can differ from run to run, which changes the verify forward’s shape and so its rounding at a tie. We checked every run-to-run difference we saw. All of them were floor cases.

**Pairing and intervals.** Every comparison runs both drafters on the same prompts. We report the difference in accepted tokens per round with a 95 % percentile bootstrap over prompts. For the main tables we use 2,000 resamples, and MT-Bench is resampled by question, so its two turns stay together. For the ablations we use 10,000 resamples with seed 0. Each resample recomputes accepted tokens per round as total accepted over total rounds.
