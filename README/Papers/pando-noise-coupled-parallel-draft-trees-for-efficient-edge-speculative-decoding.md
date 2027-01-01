# Pando: Noise-Coupled Parallel Draft Trees for Efficient Edge Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Joren Dumoulin, Hyoukjun Kwon, Subhankar Pal, Steven Li, Vignesh Vivekraja, Marian Verhelst
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-11-24
> - **Identifier:** arXiv:2611.32269v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2611.32269v1)
> - **Ingest source:** `README/Papers/pdfs/pando-noise-coupled-parallel-draft-trees-for-efficient-edge-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2611.32269))
> - **Source SHA-256:** `10fe120d379f62653bbff39b714cae61d31c6c4f26f4aa6c5cd9d7804589dcc7`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Treat a normalized roofline projection as a model, not timing on the local GPU. Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — C · How does verification cost change with the row count and commit path?
- [Glimpse: Exploiting Draft Attention for Bandwidth-Efficient Verification in Mobile Edge Speculative Decoding](./glimpse-exploiting-draft-attention-for-bandwidth-efficient-verification-in-mobile.md) — Compare verification cost across device partitions and shared memory.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Sequoia: Scalable and Robust Speculative Decoding](./sequoia-scalable-and-robust-speculative-decoding.md) — cited in references (arXiv:2402.12374)
- **Papers:** [Lossless but Not Free: An Empirical Anatomy of Speculative Decoding on Consumer Hardware](./lossless-but-not-free-an-empirical-anatomy-of-speculative-decoding-on-consumer.md) — cited in references (arXiv:2607.17283)
- **Papers:** [Coupling without Communication and Drafter-Invariant Speculative Decoding](./coupling-without-communication-and-drafter-invariant-speculative-decoding.md) — cited in references (arXiv:2408.07978)
- **Papers:** [An Interpretable Latency Model for Speculative Decoding in LLM Serving](./an-interpretable-latency-model-for-speculative-decoding-in-llm-serving.md) — cited in references (arXiv:2605.15051)
- **Papers:** [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](./specinfer-accelerating-large-language-model-serving-with-tree-based-speculative.md) — cited in references (arXiv:2305.09781)
- **Papers:** [Twig: Parallel and Memory-Efficient Tree Speculative Decoding for Hybrid-Attention LLMs](./twig-parallel-and-memory-efficient-tree-speculative-decoding-for-hybrid-attention.md) — cited in references (arXiv:2608.01651)
- **Papers:** [Ghidorah: Fast LLM Inference on Edge with Speculative Decoding and Hetero-Core Parallelism](./ghidorah-fast-llm-inference-on-edge-with-speculative-decoding-and-hetero-core.md) — cited in references (arXiv:2505.23219)
- **Papers:** [Cost-Aware Diffusion Draft Trees for Speculative Decoding](./cost-aware-diffusion-draft-trees-for-speculative-decoding.md) — cited in references (arXiv:2606.01813)
- **Papers:** [SpecMamba: Accelerating Mamba Inference on FPGA with Speculative Decoding](./specmamba-accelerating-mamba-inference-on-fpga-with-speculative-decoding.md) — cited in references (arXiv:2509.19873)
- **Papers:** [TreeSpark: Calibrated, Load-Adaptive Draft Trees for Semi-Autoregressive Speculative Decoding](./treespark-calibrated-load-adaptive-draft-trees-for-semi-autoregressive-speculative.md) — cited in references (arXiv:2609.22098)

---

# PANDO: NOISE-COUPLED PARALLEL DRAFT TREES FOR EFFICIENT EDGE SPECULATIVE DECODING

Joren Dumoulin^1^ Hyoukjun Kwon^2^ Subhankar Pal^2^ Steven Li^2^ Vignesh Vivekraja^2^ Marian Verhelst^1^

^1^KU Leuven, Leuven, Belgium ^2^Meta. Correspondence to: Joren Dumoulin <joren.dumoulin@kuleuven.be>. Preprint.

## ABSTRACT

Autoregressive (AR) decoding emits one token per forward pass, reloading the full model each time, so LLM inference on edge devices is memory-bound while the compute units sit idle. Speculative decoding puts that idle compute to work by verifying several drafted tokens in a single pass. State-of-the-art parallel drafters such as DFlash and DSpark propose an entire block of draft tokens in one forward pass, which makes drafting compute-efficient. However, they are deployed with draft chains whose length is capped by the block size they are trained for, leaving most of the computational budget for verification unused.

To tackle this problem, we propose _Pando_, which builds dynamic draft trees on top of a parallel drafter and thereby removes this cap. Pando employs _noise-coupled pruning_, which draws the target model’s sampling noise before drafting and ranks candidate branches under that noise, so the tree retains the branches the target will actually sample. Noise coupling is lossless and requires no retraining or additional model pass, yet increases acceptance length by up to 8.4% on Qwen3-8B. To optimize and evaluate Pando configurations across hardware, we normalize an operator-level roofline to AR decoding, reducing every platform to its ridge point. On a representative edge device, a 16-node Pando tree attains 5.3× speedup and 4.2× energy reduction over AR decoding: 25% faster than DSpark’s released chain, and 27% faster and 72% more energy-efficient than an EAGLE-3 tree. The best configurations remain memory-bound on every edge device we model, so added compute capacity does not reduce their latency.

## 1 INTRODUCTION

Large language models (LLMs) are moving from the cloud to personal devices, where applications such as on-device assistants must generate text under tight latency, memory, and power constraints. The computational cost of LLM deployment is dominated by the decode phase: autoregressive (AR) decoding produces one token per forward pass, and each pass must stream the entire set of model weights from memory. Decode is therefore memory-bound, and severely so on edge devices, whose memory bandwidth is limited by package pins and power while their matrix compute is not.

Speculative decoding (Leviathan et al., 2023) breaks this one-token-per-pass barrier. A lightweight drafter proposes several candidate tokens, and the target model verifies all of them in a single forward pass using tree attention (Cai et al., 2024). If a round commits $\tau$ tokens on average, the number of computationally expensive target forwards per token drops to $1/\tau$, turning idle compute into decoding speed. The design question is how to allocate a computational budget of $N$ verified tokens to make $\tau$ as large as possible.

Two families of drafters answer this question differently (Fig. 1). Autoregressive drafters such as EAGLE (Li et al., 2024c; 2025b) condition on the full prefix, so they can produce a _draft tree_—several alternative continuations—and prune it dynamically to the computational budget, but a tree of depth $d$ requires $d$ drafter forwards. Parallel drafters, including the recent block diffusion drafters DFlash (Chen et al., 2026) and DSpark (Cheng et al., 2026), instead emit an entire block of draft tokens with one forward, which makes drafting compute-efficient and shifts almost all of the computational cost of an iteration to verification. The catch is that a single parallel forward returns one distribution per position, independent of which tokens were drafted earlier, so it cannot score alternative branches. These drafters are consequently evaluated only with _chains_, capped at their trained block length.

Parallel drafters were designed for high-concurrency serving, where concurrent requests already consume the available compute and short chains suffice. Single-stream edge decoding inverts this: with one request in flight, most of the compute sits idle while the weights stream in, leaving a far larger computational budget than a chain can use—and that a tree can. Limited battery and cooling also make energy, not just latency, a first-class objective. The best computational budget, the drafting method for using it, and how both depend on the device remain open questions.

_Figure 1._ (a) Speculative decoding: a drafter proposes several tokens and the target verifies them in one pass, keeping the accepted prefix plus one token of its own. (b) With the same computational budget, a draft chain bets on one continuation, while a draft tree also covers alternatives the target may sample. (c) The tree in (b) is obtained by pruning a larger candidate tree to the computational budget, keeping the most likely nodes best first.

We study how to optimally deploy parallel drafters for single-stream edge decoding, and make two observations. First, parallel drafters _can_ build trees. DSpark’s lightweight Markov head rescores each candidate against the token preceding it, supplying exactly the parent-conditioned probabilities that tree expansion requires. We use this to build **Pando**, a dynamic draft tree for parallel drafters: one backbone forward proposes per-position candidates, the head expands them level by level, and the tree is pruned to the $N$ most probable proposals. Pando adds almost no drafting computational cost over a chain while lifting the block-length cap.

Second, and more fundamentally, conventional pruning is blind to how the target samples. Current methods rank paths by cumulative draft probability, which measures how likely a path is on average, independently of the target’s sampling. Under temperature sampling, however, verification descends only along the token the target actually draws, and that token is frequently one of moderate draft probability whose path a tree constrained to $N$ nodes has already pruned: the tree concentrates its nodes on the draft’s modes and misses the realized sample. To address this mismatch, we introduce **noise-coupled pruning**. The Gumbel-max trick (Maddison et al., 2014) isolates all of the target’s sampling randomness into a noise vector that depends only on the prefix, not on any model output, so it can be drawn _before_ drafting. We predraw it and use it twice: to rescore and prune the tree, and to sample the target (Fig. 2). The tree is thus biased toward the outcomes the target will actually sample, at essentially no computational cost—no retraining, and no additional drafter or target forward. Because the committed token is always the target’s own draw, decoding remains lossless.

_Figure 2._ “New York” and “Hong Kong” are both possible answers to the initial prompt. Unconditioned pruning always retains the “New York” branch, so the tree misses the target’s sample 30% of the time. Noise coupling prunes the tree conditioned on pre-drawn sampling noise and keeps the branch this draw favors.

To compare configurations across devices rather than one platform, we map the energy–latency design space across drafters, drafting methods, computational budgets for verification, and platforms, combining measured acceptance with an analytical computational cost model that counts the arithmetic operations and off-chip bytes of every operator under an operator-level roofline (Williams et al., 2009; Hill & Reddi, 2019; Choi et al., 2013; Yuan et al., 2024). Normalizing by the computational cost of one AR decode step cancels absolute peak compute and bandwidth, leaving a single platform parameter: the _ridge point_, the ratio of peak compute to peak bandwidth. Evaluating a configuration then takes milliseconds, so we can cover the whole design space.

We summarize our contributions as follows:

1. **Pando**, a dynamic draft tree for parallel drafters, which lifts their block-length cap at negligible computational cost.

2. **Noise-coupled draft-tree pruning**: a lossless method that biases the draft tree toward the target’s sampled outcomes. It improves acceptance length over plain tree pruning at every computational budget we evaluate, most at small ones (§5.2).

3. **A design space map of tree-based speculative decoding** across drafters, drafting methods, and computational budgets, which reduces hardware to a single axis, the ridge point. It yields three insights. Parallel drafters shift most computational work to the target’s verification, so optimizations that exploit drafter–target asymmetry lose effect. The optimal computational budget grows with the ridge point but saturates beyond roughly 64 FLOP/byte, below the 128–1024 FLOP/byte of modern GPUs and NPUs, so the best configurations remain memory-bound and extra compute for verification is futile; the optimal computational budget is also independent of the target platform. Finally, the computational budget trades energy for latency: larger computational budgets favor speed, smaller ones energy efficiency (Fig. 3).

_Figure 3._ Speedup and energy reduction over AR decoding of DSpark with Pando, with and without noise coupling, at $T$=1 and computational budgets $N$. Trees use larger computational budgets than DSpark’s chain, and noise coupling improves both metrics further. Larger computational trade energy efficiency for speed.

## 2 BACKGROUND

**Speculative decoding.** Each iteration of speculative decoding has two steps. A drafter proposes candidate tokens, and the target model verifies all of them in a single forward pass. The target keeps the longest prefix of the proposal that it accepts and then emits one more token of its own, the bonus token. We write $N$ for the number of tokens the target verifies per pass (the computational budget), and $\tau$ for the number of tokens committed per iteration, including the bonus token. Autoregressive decoding has $N = \tau = 1$.

The draft can be a chain or a tree. A chain is a single continuation, so rejecting a token discards every token after it. A tree holds several continuations: each node is a candidate token, its children are alternative next tokens, and rejecting one child lets verification continue with a sibling. The target verifies the whole tree in one pass by flattening it into a sequence and masking attention so that each node sees only its ancestors (Miao et al., 2024). For a tree, $N$ counts all nodes, including the root.

Verification decides which draft tokens are accepted, while keeping the distribution of the output tokens equal to that of the target alone. Let $p$ be the target distribution and $q$ the draft distribution. Rejection sampling accepts a draft token $x$ with probability $\min(1, p(x)/q(x))$ and, on rejection, samples a replacement from the residual $\max(0, p - q)$ (Leviathan et al., 2023; Chen et al., 2023). On a chain this yields the highest possible acceptance probability per position, $\sum_x \min(p(x), q(x))$ (Sun et al., 2023). The rule is correct only if the draft tokens were sampled from $q$, so trees verified this way must sample their children—with replacement in SpecInfer (Miao et al., 2024), without replacement in Sequoia (Chen et al., 2024). Sampled children can repeat a token or pick an unlikely one, and their number per node must be fixed before sampling, so both methods commit to a tree shape in advance: a fixed expansion per level in SpecInfer, and one shape optimized offline per computational budget and platform in Sequoia.

Target sampling removes the requirement that draft tokens are sampled, and this is what makes dynamic trees possible. At each node the target samples its own next token; if that token is one of the node’s children, verification moves to that child, and otherwise the iteration stops and the sampled token becomes the bonus token. The output is the target’s own sample whatever the tree contains, so the drafter may choose both the tokens and the shape of the tree in every iteration. Dynamic tree methods use this flexibility: they pick the most probable children deterministically, grow the tree where the draft is confident, and prune it to the $N$ nodes with the highest cumulative draft probability (Wang et al., 2025; Li et al., 2024b; Xiong et al., 2025). A fixed computational budget $N$ then goes to deep chains when the draft is confident and to wide branching when it is not. This is the rule we use for all trees. The ranking, however, uses only draft probabilities and ignores which token the target will sample, so under sampling a small tree can spend its nodes on likely paths that the sampled continuation does not take.

**Drafters.** Drafters differ in how many forward passes they need to produce a draft, and in what distributions those passes return.

Autoregressive drafters produce one draft token per forward pass: either a smaller model of the same family as the target (Leviathan et al., 2023; Chen et al., 2023), or, in the EAGLE drafters, a small autoregressive model run on the target’s hidden features (Li et al., 2024c;b; 2025b). Conditioning on the full prefix gives them a separate next-token distribution for every branch of a tree, at a computational cost of $d$ passes for depth $d$.

Parallel drafters produce a whole block of draft tokens in one forward pass. DFlash fills a block of placeholder positions in a single denoising step from the target’s hidden features (Chen et al., 2026); PARD and P-EAGLE obtain the same one-pass structure with parallel draft heads (An et al., 2025; Hui et al., 2026). The pass returns one distribution per position, each independent of the token drafted at the previous position, so a parallel drafter cannot distinguish branches and is used with chains. DSpark is a partial exception: a small sequential Markov head on top of the parallel backbone rescores each candidate given the token before it (Cheng et al., 2026), with so little computational overhead that a block still requires about one pass. Even so, DFlash and DSpark are evaluated only with chains, capped at the block size. Parallel drafters thus make drafting compute-efficient, but offer no established way to use a computational budget larger than their block.

**Hardware.** We target single-stream inference on edge devices. With only one request to serve, every decode step loads the full model from memory to produce a single token, and most of the compute sits idle while the weights stream in. How much is left idle varies across devices, and the roofline model (Williams et al., 2009) captures it in a single number, the ridge point: the ratio of a device’s peak compute to its memory bandwidth. For devices built for LLM inference it ranges from about 100 to 1000 FLOP/byte (Appendix C).

Speculative verification puts this idle compute to work. The target checks all draft tokens in the same pass, reusing every weight it loads, so a larger tree incurs little additional latency as long as the device has compute to spare. How large a tree still provides benefits therefore depends on the device, yet existing work fixes the computational budget for a single platform (Chen et al., 2024; Liu et al., 2026a).

## 3 NOISE-COUPLED PARALLEL TREE DRAFTING

DSpark proposes a whole draft block from one parallel backbone pass and refines it with a lightweight Markov head, but its drafts are trained for fixed blocks, so a computational budget beyond the block calls for a tree. Throughout this section, $p$ is the target distribution, $q$ the draft distribution, and the target samples at temperature $T$; noise-coupled results use $T = 1$.

### 3.1 Drafting under a computational budget of $N$ nodes

We follow the dynamic trees of EAGLE-2 and OPT-Tree (Li et al., 2024b; Wang et al., 2025), which build the tree in two steps. The first step expands it. The root is the last committed token. Each node is scored by the draft probability of its whole path from the root,

$$s(x_{\le t}) = \prod_{j \le t} q(x_j \mid x_{<j}). \tag{1}$$

At each level, only the $k$ highest-scoring nodes of the previous level are expanded. The drafter provides a distribution over the next token for each of them, and each receives its $k$ most probable tokens as children. After $d$ levels the tree holds up to $1 + k + (d - 1)k^2$ nodes, usually more than the computational budget. The second step prunes it to the $N$ nodes with the highest score. A path’s score can only drop as the path gets longer, so a node never scores above its parent. The kept nodes therefore always form a tree: no node is kept without its ancestors. The pruned tree is verified with target sampling (§2).

This expansion needs a separate distribution for the children of every node, because which token is likely next depends on the path that leads to it. An autoregressive drafter provides this by running once per level on the expanded nodes. A parallel drafter does not. DFlash, for instance, returns one distribution $q_t(x_t)$ per position $t$, computed without knowing which tokens were drafted at earlier positions. Every node at depth $t - 1$ would then get the same candidate children with the same probabilities, and the score of Eq. (1) could not tell whether consecutive tokens fit together.

DSpark restores the dependence on the previous token (Cheng et al., 2026). Its parallel backbone still returns one distribution $q_t(x_t)$ per position in a single pass. A small pretrained head $m$, a rank-256 Markov model over the vocabulary, then rescores each candidate given the token directly before it. The draft probability of a child $x_t$ under a parent token $x_{t-1}$ becomes

$$q(x_t \mid x_{t-1}) \propto q_t(x_t)\, m(x_t \mid x_{t-1}), \tag{2}$$

which differs between branches that end in different tokens. This is what tree expansion needs. We run the backbone once and reuse its distributions for the whole tree. Level by level, we pick the $k$ highest-scoring nodes of the previous level, apply the head to each, give each its $k$ most probable children under Eq. (2), and score paths with Eq. (1), using Eq. (2) as the per-token factor. We then prune to $N$ exactly as in the reference construction (Fig. 4). The head runs once per level over the $k$ expanded nodes together, so the tree adds little drafting computational cost over a chain. Because the head only sees the parent token, two branches that end in the same token receive the same children. We call these DSpark draft trees _Pando_.

### 3.2 Pruning is blind to the sample

Under target sampling, verification descends the tree along the tokens the target draws: at each depth the target samples a token, and the walk continues only if that token is a child of the current node. Otherwise, the target’s distribution for the next token is unavailable, and a new draft–verify iteration must start. To use the target’s sample during pruning, which precedes verification, we need a sampling method whose randomness can be fixed before the target’s distribution is known.

_Figure 4._ Noise-coupled tree drafting with DSpark. One backbone pass proposes per-position candidates, and the Markov head of the DSpark model rescores them against their parent to expand the draft tree. Pre-drawn Gumbel noise $g$ rescores the candidates before pruning to the $N$ best nodes; the target samples with the same noise via the Gumbel-max trick.

The Gumbel-max trick (Maddison et al., 2014) enables this: sampling from softmax($\log p/T$) is identical in distribution to perturbing every scaled log-probability with independent Gumbel noise over the model’s vocabulary, and taking the argmax, so the target’s draw at output position $j$ can be written as

$$y_j = \arg\max_x \left( \frac{1}{T} \log p(x \mid y_{<j}) + g_{y_{<j}}(x) \right), \qquad g_{y_{<j}}(x) \sim \mathrm{Gumbel}(0, 1), \tag{3}$$

For example, let the target continue “I am going to” with “New” at probability 0.7 and “Hong” at 0.3, at $T$=1. Their scores are $\log 0.7 + g(\text{New}) = -0.36 + g(\text{New})$ and $\log 0.3 + g(\text{Hong}) = -1.20 + g(\text{Hong})$. A noise draw $g(\text{New}) = 0.1$, $g(\text{Hong}) = 1.3$ yields $-0.26$ against $0.10$, so the target samples “Hong”; over many draws this happens 30% of the time, as sampling from $p$ requires. Given the noise, the draw is a deterministic function of the target’s probabilities: all of the sampling randomness sits in the noise vector $g_{y_{<j}}$, attached to the prefix $y_{<j}$, which does not depend on the model and can therefore be drawn before drafting. In the example, once this draw is known, a tree that keeps only the “New” branch is certain to miss. As $T \to 0$, the draw reduces to the argmax of $p$ and the noise has no effect, so coupling the tree to the noise only matters for sampled decoding.

Ranking by cumulative draft probability does not use this information: it allocates the computational budget to the draft’s modes. At $T = 1$ the target often draws a token of moderate draft probability whose path is among the first pruned, ending the iteration early even though the drafter assigned the token non-negligible mass. Once drawn, however, the noise already favors some tokens over others, and a tree that knows it can spend its computational budget on them. In Fig. 2, “New” is the more likely token on average, but this noise draw favors “Hong”, information that probability ranking leaves unused.

### 3.3 Noise-coupled scoring

To couple drafting and verification, we draw the noise before drafting and use it twice: to build the tree, and to sample the target with Eq. (3). Each node $v$ carries one noise vector $g_v$ for the position after it: the same vector the target will use if it samples at $v$. Its children share that vector, since they compete to be the target’s draw at $v$, while different prefixes get independent vectors. For a candidate edge from $v$ to token $x$, DSpark’s parent-conditioned probability $q_x = q(x \mid v)$ is perturbed by the noise and mixed with its unperturbed form,

$$\tilde{q}_x = \lambda q_x + (1 - \lambda)\,\mathrm{softmax}\!\left( \frac{1}{T} \log q_x + g_v(x) \right), \tag{4}$$

where the softmax runs over the expanded children of $v$ plus one aggregate category for the remaining draft mass, which receives its own Gumbel draw. This draw is a simplification: it is independent of the target’s noise on the unexpanded tokens, which cannot enter the tree but still compete for the target’s draw. A path’s score is the cumulative product of $\tilde{q}$ along it. As shown in Figure 4, the expanded tree is rescored this way and then pruned to the highest-scoring ancestor-connected tree of $N$ nodes, as in §3.1.

The second term in Eq. (4) is a Gumbel-softmax sample (Jang et al., 2017; Maddison et al., 2017): a smoothed form of the drafter’s own estimate of the target’s draw, $\arg\max_x \left( \frac{1}{T} \log q_x + g_v(x) \right)$, which coincides with that draw when $q = p$. Unlike the one-hot argmax, it keeps a graded ranking of the alternatives. Because the drafter is not the target, its estimate can favor the wrong token; the $\lambda q_x$ term keeps probability on the draft modes as a safeguard against that mismatch. $\lambda = 1$ recovers cumulative-probability ranking. Acceptance peaks at $\lambda$ between 0.25 and 0.3 at every computational budget (Appendix A); we use $\lambda = 0.25$ for all computational budgets and call Pando with noise-coupled scoring _Pando+NC_.

### 3.4 Losslessness

Noise coupling changes how fast the target generates text, not what it generates. The output keeps exactly the target’s distribution for any target model and task, so a speedup needs no separate accuracy evaluation.

The reason is that the target makes the final decision. At each position, the committed token is the target’s own draw $y_j$ from Eq. (3), made with its own probabilities and the pre-drawn noise. The tree only decides whether that token was proposed in advance, and therefore how many tokens one pass can commit.

The drafter observes the noise, but only to form an estimate. The noise for a position is drawn independently of everything before it, so knowing it does not change which prefix led there. Whatever tree the drafter builds, $y_j$ remains an exact sample from softmax($\log p(\cdot \mid y_{<j})/T$).

This holds only if each position’s noise is drawn once and then kept. If it were drawn again in every iteration, a token that the tree happened to propose would get additional opportunities to be committed, and the output would drift toward the drafter’s estimates. We therefore derive $g_v$ deterministically from the prefix that ends at $v$, so the same position always sees the same noise.

### 3.5 Computational overhead

Noise coupling is nearly computationally free. It retrains no drafter and adds no backbone or target pass; the only new work is generating the noise, plus the mixture and ranking, which reuse the drafter’s existing outputs. Because the noise depends only on the prefix, not on any model output, a counter-based generator keyed by the prefix can produce exactly the entries needed, on demand: the noise of the children the drafter expands, and the noise over the vocabulary at the nodes where the target samples. The target’s Gumbel-max sampling incurs approximately the same computational cost as the standard sampling it replaces.

## 4 METHODOLOGY

We rate each configuration by its speedup and energy reduction over autoregressive (AR) decoding of the same target, at the same context and on the same platform, using measured acceptance and modeled computational cost. A configuration consists of a target and drafter pair, a drafting method, and a computational budget $N$ for verification. Chains are verified with rejection sampling and trees with target sampling; for DSpark, the trees are Pando and Pando+NC (§3).

### 4.1 Speedup and energy reduction

One speculative round has two sequential phases, drafting and verification. Let $\ell_{\mathrm{draft}}$, $\ell_{\mathrm{verify}}$, and $\ell_{\mathrm{decode}}$ be the latency of drafting, of verification, and of one AR decode step, and $e_{\mathrm{draft}}$, $e_{\mathrm{verify}}$, and $e_{\mathrm{decode}}$ the corresponding energies. A round commits $\tau$ tokens where an AR step commits one, so the speedup $S$ and energy reduction $R$ are

$$S = \frac{\tau \times \ell_{\mathrm{decode}}}{\ell_{\mathrm{draft}} + \ell_{\mathrm{verify}}}, \qquad R = \frac{\tau \times e_{\mathrm{decode}}}{e_{\mathrm{draft}} + e_{\mathrm{verify}}}. \tag{5}$$

A larger tree raises $\tau$ in the numerator but also the verification computational cost in the denominator, differently for latency and energy. Since $\tau$ depends only on the models and the decoding protocol, not on the platform, we measure it on a GPU and model latency and energy for each platform.

### 4.2 Acceptance measurement

We evaluate two drafters, EAGLE-3 and DSpark (Li et al., 2025b; Cheng et al., 2026), with Qwen3-8B as the target. We use the checkpoints of DeepSeek’s DeepSpec release (DeepSeek-AI, 2026), which trains both drafters in the same setup for blocks of 7 draft tokens. All runs decode a single stream on nine benchmarks (AIME25, Alpaca, Arena-Hard, GSM8K, HumanEval, LiveCodeBench, MATH500, MBPP, MT-Bench), averaged with equal weight. Each drafter runs at $T$=0 and $T$=1, with chains of 5 to 17 nodes and with trees of 4 to 128 nodes built as in §3.1.

### 4.3 Computational cost model

The computational cost model rests on one observation: two devices with very different absolute speed can benefit equally from speculative decoding. The decode step and the verification pass both stream the full set of weights from memory, so a faster device speeds both up equally. What differs is how much extra arithmetic a pass can do before it waits for compute instead of memory, which is set by the ratio of peak compute to bandwidth, the ridge point. Expressed relative to an AR decode step, a platform’s latency depends on that number alone.

We count, for every operator of the target and the drafter, the arithmetic operations $F$ and the bytes $B$ moved to and from off-chip memory, for bf16 weights and activations and a 512-token context.

An operator takes as long as the slower of its compute and its memory traffic (Williams et al., 2009):

$$L = \max\left( \frac{F}{F_{\max}}, \frac{B}{B_{\max}} \right) = \frac{B}{B_{\max}} \max\left( \frac{I}{I^*}, 1 \right), \tag{6}$$

where $I = F/B$ is the operator’s arithmetic intensity and $I^* = F_{\max}/B_{\max}$ the ridge point of the platform. The maximum assumes that compute and memory traffic overlap within an operator. The latency of a phase is the sum over its operators, which assumes that operators run one after the other. To obtain speedup, we normalize the latency of a phase ph $\in \{\text{draft}, \text{verify}\}$ by the latency of an autoregressive decode step, which yields

$$\frac{\ell_{\mathrm{ph}}}{\ell_{\mathrm{decode}}} = \frac{\sum_{i \in \mathrm{ph}} B_i \max(I_i/I^*, 1)}{\sum_{j \in \mathrm{decode}} B_j \max(I_j/I^*, 1)}. \tag{7}$$

Evaluating Eq. (7) for ph = draft and ph = verify yields the $\ell_{\mathrm{draft}}$ and $\ell_{\mathrm{verify}}$ terms of Eq. (5). Every term includes the same factor $1/B_{\max}$, so the peak bandwidth and peak compute cancel from this equation. What remains depends on the platform only through its ridge point $I^*$, the ratio of its peak compute to its peak bandwidth.

Two devices with the same ridge point therefore yield the same speedup for every configuration: the Apple M5 and the RTX 5090 differ by more than 10× in peak compute but share a ridge point. Instead of modeling devices one by one, we sweep a single axis, $I^*$.

Table 3 in Appendix C places eleven devices targeting LLM inference on this axis. All of them lie between 100 and 947 FLOP/byte. Devices built for AI pack dense matrix units, tensor cores or NPUs, next to memory whose bandwidth is limited by package pins and power, so their compute grows much faster than their bandwidth. General-purpose CPUs have far less matrix compute per byte: server parts such as the AMD EPYC 9654 and Intel Xeon Max sit around 35 to 50 FLOP/byte. Edge AI devices therefore offer far more compute per byte than single-stream decoding uses, and this spare compute is what speculative verification can use. Although the roofline is coarse, the normalized verification computational cost is accurate. It matches the detailed ZigZag-LLM model (Geens et al., 2024) within 6% on a cloud and an edge accelerator, and on an A100 it reproduces the measured weight-bound plateau, with the measured computational cost 5 to 18% higher between 16 and 128 nodes (Appendix D). Unlike these tools, it evaluates a configuration in milliseconds, fast enough to sweep the whole design space.

For energy, every operation and every off-chip byte consumes a fixed amount of energy (Choi et al., 2013):

$$E = F\,\epsilon_{\mathrm{op}} + B\,\epsilon_{\mathrm{byte}}. \tag{8}$$

Summing over a phase and dividing by the energy of a decode step yields

$$e_{\mathrm{ph}} = \frac{F_{\mathrm{ph}}\,\rho + B_{\mathrm{ph}}}{F_{\mathrm{decode}}\,\rho + B_{\mathrm{decode}}}, \qquad \rho = \epsilon_{\mathrm{op}}/\epsilon_{\mathrm{byte}}. \tag{9}$$

Energy reduces to a single number in the same way: a platform affects $e_{\mathrm{ph}}$ only through the ratio $\rho$, so scaling both coefficients by the same factor, as a move to another process node roughly does, leaves $e_{\mathrm{ph}}$ unchanged. We use $\epsilon_{\mathrm{byte}} = 28$ pJ/byte for LPDDR5X (Dally et al., 2020; NVIDIA, 2023) and $\epsilon_{\mathrm{op}} = 0.5$ pJ/op (2 TOPS/W) for bf16 (Horowitz, 2014), and hold $\rho$ fixed across the ridge-point sweep.

## 5 ACCEPTANCE LENGTH ACROSS COMPUTATIONAL BUDGETS

This section measures the numerator of Eq. (5): how the acceptance length grows with the computational budget.

_Figure 5._ Acceptance length $\tau$ against the computational budget for verification on Qwen3-8B, at $T$=0 (a) and $T$=1 (b). At $T$=1, Pando and Pando+NC are evaluated at every computational budget up to 128 nodes, with $\lambda$=0.25. (c) Relative improvement in acceptance length $\tau$ from noise coupling.

Fig. 5 shows all methods on Qwen3-8B, averaged over nine benchmarks; Appendix B lists them per benchmark.

### 5.1 Acceptance against the computational budget

Chains stop improving beyond the 8-node block the drafters are trained for, while trees keep improving up to 128 nodes (Fig. 5a,b); EAGLE-3’s chain levels off near $\tau = 4.7$ even when extended to 17 nodes. At 8 nodes, a tree improves little on a chain, 6.2% for EAGLE-3 and 2.0% for Pando at $T$=0. Sampling hurts small trees further. A tree is accepted only if it contains the target’s own sample (§2), and with 8 nodes ranked by draft probability it often does not (§3.2).

The tree’s advantage is that it keeps improving with a larger computational budget. At 128 nodes, $\tau$ reaches 7.57 for EAGLE-3 and 7.65 for Pando at $T$=0, 86% and 55% above the 8-node chains. The incremental improvement diminishes: from 16 to 128 nodes, each doubling adds about 0.65 to $\tau$ for EAGLE-3 and 0.47 for Pando. EAGLE-3 conditions every level on the full prefix, so deeper levels stay informative, but it requires a drafter pass per level. DSpark sees the branch only through the parent token of its Markov head, so deeper levels add less.

### 5.2 Noise-coupled pruning

Noise coupling raises acceptance at every computational budget, most at small ones (Fig. 5b,c). At $T$=0 the target’s draw is the argmax of $p$, so the noise has no effect. The improvement (Fig. 5c) is largest at small computational budgets, where the tree can hold only a few alternatives and choosing the ones this sample favors matters most. Live decoding with Pando+NC confirms the improvement (+7.0% at 8 nodes and +7.3% at 16) with no measurable change in wall-clock time.

## 6 COMPUTATIONAL COST OF ITERATIONS

The computational cost of an iteration, the denominator of Eq. (5), depends on only two quantities: the number of nodes $N$ sent to verification and the platform’s ridge point $I^*$. Drafting adds only a small constant, because DSpark drafts a tree at almost the same computational cost at any computational budget. Every Pando configuration on every device is therefore a point on one map of the iteration computational cost relative to an AR decode step (Fig. 6).

_Figure 6._ The computational cost of one Pando iteration as a function of two factors: (1) the number of nodes sent to verification and (2) the platform’s ridge point. Plotted values present the combined drafting and verification computational cost, normalized to one autoregressive decode step for Qwen3-8B. (a) Computational cost contours. (b) The three regions in which execution is weight-bound, activation-bound, and compute-bound, separated by the speed-optimal computational budget. (c) Horizontal slices of (a) for five devices.

### 6.1 Three regions of the computational cost map

Combining this computational cost with the acceptance lengths of §5 gives the speed-optimal computational budget as a function of the ridge point, the line in Fig. 6b. At low ridge points it is small: with little spare compute, only a few nodes can be verified usefully. It rises with the ridge point but saturates at about 64 FLOP/byte, and divides the map into three regions:

_Weight-bound_: This is the regime of AR decoding, where compute is idle and performance is dominated by LLM weight data transfers. The computational budget in this region is heavily underutilized, and larger draft trees would improve speculative decoding speedup.

_Compute-bound_: The added arithmetic of the extra nodes in the draft tree no longer fits under the compute roof, and each node incurs latency. This increase in latency is steep enough that the additional acceptance length of larger trees does not make up for the added computational cost.

_Activation-bound_: Beyond about 64 nodes on platforms with a high ridge point, the draft tree has grown considerably but still remains within the computational capabilities of the platform. Each additional node now adds memory traffic for its activations. While the model weights still dominate the total traffic, the diminishing improvement from larger draft trees no longer justifies this additional traffic.

### 6.2 System implications

With the optimal computational budget, Pando never becomes compute-bound on typical edge devices. This has three implications.

**Compute beyond the computational budget is futile.** The speed-optimal computational budget saturates at about 64 nodes above roughly 64 FLOP/byte, where acceptance grows too slowly to justify larger trees. A platform needs a ridge point that matches the computational budget it runs, $I^* \approx N$; beyond that, more compute per byte adds no speed, and the optimal computational budget and speedup are the same on every device.

**The best configurations are memory-bound.** The speed-optimal computational budget, and the smaller most efficient one, lie in the weight-bound region on every edge AI device. Adding compute, such as larger matrix units, does not speed them up; only more bandwidth or less memory traffic, for example keeping activations on chip, does.

**Drafting is no longer the bottleneck.** A parallel drafter is a small, constant fraction of an iteration’s computational cost, so accelerating or offloading drafting helps little; the computational cost lies in the target’s verification.

## 7 END-TO-END SPEEDUP AND ENERGY

We now combine the measured acceptance with the modeled computational cost through Eq. (5) and ask what speculative decoding achieves end to end during the decode stage, in latency and in energy, and what Pando and noise coupling add. The baseline is the way DSpark is released: a chain of 7 draft tokens (8 nodes). We compare it with Pando and Pando+NC, and include EAGLE-3 as an autoregressive drafter. Fig. 7 shows the speedup and energy reduction of every configuration.

_Figure 7._ Speedup against energy reduction over AR decoding, Qwen3-8B, at $T$=0 (a) and $T$=1 (b). Trees trade energy for speed: a 16-node Pando tree is the most efficient, larger trees are faster but less efficient. Pando outperforms DSpark’s chain and EAGLE-3 at every computational budget, and noise coupling (dashed) adds to both speed and efficiency under sampling.

### 7.1 Speed and energy across computational budgets

Pando converts DSpark’s idle computational budget into speed. Under greedy decoding, the released chain reaches 4.22× speedup and 3.77× energy reduction over AR decoding. A 16-node Pando tree raises both, to 5.27× and 4.22× (+25% and +12% over the chain), and a 64-node Pando tree reaches 5.95× (+41%). Beyond 16 nodes, however, the energy reduction falls: at 64 nodes it is 3.07×, and at 128 nodes only 2.13×, about half of the 16-node tree’s (Fig. 7a). Verification adds almost no latency up to 128 nodes (§6), but every additional node still consumes arithmetic energy, while acceptance improves by only about 0.5 per doubling of the computational budget.

Speed and energy therefore favor different computational budgets. The fastest computational budget is about 64 nodes; the most energy-efficient is about 16 nodes, which reduces speed by 11% while improving energy reduction by 37%.

At $T$=1, noise coupling moves every Pando tree further up and to the right (Fig. 7b). The improvement is largest at the small computational budgets that the energy optimum favors, where ranking by draft probability misses the target’s sample most often (§3.2). The 16-node Pando+NC tree reaches 5.17× speedup and 4.13× energy reduction, 6% above Pando on both and the most efficient configuration at $T$=1. At larger computational budgets, where Pando already covers most likely continuations, the improvement shrinks to about 1% at 128 nodes.

### 7.2 Comparison with an autoregressive drafter

Under greedy decoding, the EAGLE-3 tree at 128 nodes matches the acceptance length of Pando, yet EAGLE-3 trails Pando on both speedup and energy reduction at every computational budget and at both temperatures (Fig. 7). EAGLE-3 runs one drafter pass per tree level, so the depth that raises its acceptance also raises its drafting computational cost, while DSpark drafts a tree at almost the same small computational cost at any computational budget.

Compared as they are usually deployed, EAGLE-3 with a dynamic tree of about 64 nodes and DSpark with its released chain, the two drafters are close in speed: under greedy decoding the chain is about as fast (4.22× against 4.14×) but 54% more energy-efficient. The parallel drafter’s advantage is then mainly efficiency. Pando’s trees are what add speed: the 16-node Pando tree is 27% faster than the EAGLE-3 tree and 72% more efficient, and the 64-node Pando tree is 44% faster.

## 8 RELATED WORK

In the terms of Eq. (5), most work on speculative decoding raises the acceptance length, while parallel drafters and hardware designs lower the computational cost terms. Better drafters raise acceptance through autoregressive draft heads (Li et al., 2024c; 2025b; Cai et al., 2024; Ankner et al., 2024) or by drafting with part of the target (Zhang et al., 2024b; Liu et al., 2024; Elhoushi et al., 2024). Parallel drafters lower the drafting computational cost by emitting a block per forward pass (An et al., 2025; Hui et al., 2026; Xiao et al., 2024; Bhendawade et al., 2024; Cheng et al., 2026) or by diffusion (Chen et al., 2026; Liu et al., 2025). Recent work builds draft trees for them (Ringel & Romano, 2026; Li et al., 2026b; Zhou et al., 2026). Closest to Pando, PCTree (Li et al., 2026b) and TreeSpark (Zhou et al., 2026) also expand DSpark trees with its Markov head. PCTree evaluates only greedy decoding, and TreeSpark adapts the tree size to the load of a server with concurrent requests. Neither couples the tree to the target’s sampling noise, and neither relates the computational budget to the device’s ridge point or energy. Tree methods decide how to allocate a computational budget over nodes (Miao et al., 2024; Li et al., 2024b; Wang et al., 2025; Oh et al., 2026; Zhang et al., 2026), and verification rules raise acceptance for a fixed set of nodes (Leviathan et al., 2023; Chen et al., 2023; Sun et al., 2023; Hu et al., 2025; Sun et al., 2025; Weng et al., 2025; Bachmann et al., 2025; Holsman et al., 2025).

Noise coupling is closest to work that shares randomness between drafter and target. Daliri et al. (2024) couple the two samplers through shared noise so that the output does not depend on the drafter, and multi-draft methods (Sun et al., 2023; Hu et al., 2025) couple several drafts with the target through optimal transport. These methods couple to verify a given draft, whereas we use the target’s noise earlier, to choose which branches the tree contains.

Our computational cost model builds on the roofline (Williams et al., 2009; Ilic et al., 2014; Hill & Reddi, 2019) and the LLM computational cost models derived from it (Yuan et al., 2024; Isaev et al., 2023; Zhang et al., 2024a; Agrawal et al., 2024; Sun et al., 2026), which we extend to tree verification and energy (Choi et al., 2013; Ghane et al., 2018; Prashanthi S. K. et al., 2025; Chung et al., 2025; Tschand et al., 2025; Wang et al., 2026a; Liu et al., 2026c). Selection of the computational budget has been treated as a computational cost decision (Kong et al., 2026; Wang & Zhou, 2026), made hardware-aware for one platform (Chen et al., 2024), or derived from profiling (Chordiya, 2026; Liu et al., 2026b; Dutta et al., 2026; Li et al., 2026a). Closest to our analysis, Liu et al. (2026a) use a roofline-derived metric to size a tree on one FPGA. We answer the same question as a function of the ridge point, which covers any device.

Hardware and runtime designs each target one platform and one drafter: they place drafting or verification in memory (Li et al., 2024a; He et al., 2025; Zirui et al., 2026), build dedicated accelerators (Dong et al., 2026; Ha et al., 2026a;b), split drafter and target across processors (Zhang et al., 2025; Lv et al., 2025; Wei et al., 2025; Ruiz y Mesa et al., 2026; Li et al., 2025a), manage storage and power (Wang et al., 2026c; Yang & Xia, 2026), or speed up tree verification kernels (Zhong et al., 2025; Wang et al., 2026b; Guan et al., 2025). With a parallel drafter, designs that accelerate drafting act on a computational cost that is already small (§7.2).

## 9 CONCLUSION

This paper presents noise-coupled pruning, a lossless method for constructing draft trees that are tailored to the target model’s sampling outcome. By drawing the target’s sampling noise before drafting and incorporating it into the ranking of candidate branches, it retains the branches most likely to be accepted, without retraining the drafter or adding model passes. On Qwen3-8B, it increases the acceptance length by up to 8%, with the largest improvement at small computational budgets. Applied to Pando, our tree-drafting extension of the DSpark parallel drafter, it further improves both speedup and energy efficiency under sampling. To evaluate these configurations across hardware platforms, we introduce a roofline-based computational cost model normalized to autoregressive decoding, which characterizes each platform by its ridge point alone. This analysis shows that a 16-node Pando tree is the most energy-efficient configuration on every edge device we model, and that its verification remains memory-bound, so additional compute capacity does not further reduce its latency.

## REFERENCES

- Agrawal, A., Kedia, N., Mohan, J., Panwar, A., Kwatra, N., Gulavani, B., Ramjee, R., and Tumanov, A. Vidur: A Large-Scale Simulation Framework For LLM Inference, 2024. Proceedings of the 7th MLSys Conference, 2024.

- An, Z., Bai, H., Liu, Z., Li, D., and Barsoum, E. PARD: Accelerating LLM Inference with Low-Cost PARallel Draft Model Adaptation, 2025. arXiv:2504.18583.

- Ankner, Z., Parthasarathy, R., Nrusimha, A., Rinard, C., Ragan-Kelley, J., and Brandon, W. Hydra: Sequentially-Dependent Draft Heads for Medusa Decoding, 2024. arXiv:2402.05109.

- Bachmann, G., Anagnostidis, S., Pumarola, A., Georgopoulos, M., Sanakoyeu, A., Du, Y., Schönfeld, E., Thabet, A., and Kohler, J. Judge Decoding: Faster Speculative Sampling Requires Going Beyond Model Alignment. In _International Conference on Learning Representations (ICLR)_, 2025.

- Bhendawade, N., Belousova, I., Fu, Q., Mason, H., Rastegari, M., and Najibi, M. Speculative Streaming: Fast LLM Inference without Auxiliary Models, 2024. arXiv:2402.11131.

- Cai, T., Li, Y., Geng, Z., Peng, H., Lee, J. D., Chen, D., and Dao, T. Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads. In _International Conference on Machine Learning (ICML)_, 2024.

- Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., and Jumper, J. Accelerating Large Language Model Decoding with Speculative Sampling, 2023. arXiv:2302.01318.

- Chen, J., Liang, Y., and Liu, Z. DFlash: Block Diffusion for Flash Speculative Decoding, 2026. ICML 2026.

- Chen, Z., May, A., Svirschevski, R., Huang, Y., Ryabinin, M., Jia, Z., and Chen, B. Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding, 2024. URL https://arxiv.org/abs/2402.12374. Advances in Neural Information Processing Systems 37 (NeurIPS 2024).

- Cheng, X., Yu, X., Shao, C., Li, J., Xiong, Y., Qian, Y., Zhu, J., Ma, S., Zhang, X., Ye, J., Chen, Q., Deng, C., Yu, J., Dai, D., Zhang, Z., Wei, Y., Tan, Y., Yang, W., Xu, R., Wu, Y., Xu, Z., Wang, X., Chen, M., Tian, R., Bi, X., Hao, Z., Chen, S., Cao, H., Zhang, W., Xu, A., Zhang, H., Zhao, D., and Liang, W. DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation, 2026. arXiv:2607.05147.

- Choi, J. W., Bedard, D., Fowler, R., and Vuduc, R. A Roofline Model of Energy. In _IEEE International Symposium on Parallel and Distributed Processing (IPDPS)_, pp. 661–672, 2013. doi: 10.1109/IPDPS.2013.77.

- Chordiya, P. Lossless but Not Free: An Empirical Anatomy of Speculative Decoding on Consumer Hardware, 2026. arXiv:2607.17283.

- Chung, J.-W., Ma, J. J., Wu, R., Liu, J., Kweon, O. J., Xia, Y., Wu, Z., and Chowdhury, M. The ML.ENERGY Benchmark: Toward Automated Inference Energy Measurement and Optimization, 2025. NeurIPS Datasets and Benchmarks 2025.

- Daliri, M., Musco, C., and Suresh, A. T. Coupling without Communication and Drafter-Invariant Speculative Decoding, 2024. arXiv:2408.07978.

- Dally, W. J., Turakhia, Y., and Han, S. Domain-Specific Hardware Accelerators. _Communications of the ACM_, 63 (7):48–57, 2020. doi: 10.1145/3361682.

- DeepSeek-AI. DeepSpec. https://github.com/deepseek-ai/DeepSpec, 2026. Draft model checkpoints deepseek-ai/dspark-qwen3-8b-block7 and deepseek-ai/eagle3-qwen3-8b-ttt7.

- Dong, P., Tan, Y., Liu, X., Luo, P., Liu, Y., Pang, D., Ma, S., Huang, X., Liu, S.-Y., Zhang, D., Lu, Z., Liang, L., Tsui, C.-Y., Tu, F., Zhao, L., and Cheng, K.-T. A 14.08-to-135.69 Token/s ReRAM-on-Logic Stacked Outlier-Free Large-Language-Model Accelerator with Block-Clustered Weight-Compression and Adaptive Parallel-Speculative-Decoding. In _IEEE International Solid-State Circuits Conference (ISSCC)_, 2026. doi: 10.1109/ISSCC49663.2026.11409211.

- Dutta, R., Koley, P., Poddar, S., Misra, J., Podder, S., Balani, N., Ghosh, S., and Ganguly, N. Benchmarking the Energy Savings with Speculative Decoding Strategies, 2026. Findings of EACL 2026.

- Elhoushi, M., Shrivastava, A., Liskovich, D., Hosmer, B., Wasti, B., Lai, L., Mahmoud, A., Acun, B., Agarwal, S., Roman, A., Aly, A. A., Chen, B., and Wu, C.-J. LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding, 2024. ACL 2024.

- Geens, R., Shi, M., Symons, A., Fang, C., and Verhelst, M. Energy Cost Modelling for Optimizing Large Language Model Inference on Hardware Accelerators. In _2024 IEEE 37th International System-on-Chip Conference (SOCC)_, pp. 1–6, 2024. doi: 10.1109/SOCC62300.2024.10737844. URL https://doi.org/10.1109/SOCC62300.2024.10737844.

- Ghane, M., Larkin, J., Shi, L., Chandrasekaran, S., and Cheung, M. S. Power and Energy-efficiency Roofline Model for GPUs, 2018. arXiv:1809.09206.

- Guan, Y., Yu, C., Fang, S., Hu, W., Pan, Z., Wang, Z., Liu, Z., Zhou, Y., Ding, Y., Guo, M., and Leng, J. Yggdrasil: Bridging Dynamic Speculation and Static Runtime for Latency-Optimal Tree-Based LLM Decoding, 2025. URL https://arxiv.org/abs/2512.23858. NeurIPS 2025.

- Ha, S., Lee, J., Moon, Y., Whang, S., Jo, W., Park, G., Kim, S., Um, S., Ryu, J., Jo, Y., and Yoo, H.-J. SMoLPU: An Energy-Efficient Sparse Mixture-of-Experts-Based Speculative Decoding Language Processing Unit. _IEEE Journal of Solid-State Circuits_, 2026a. doi: 10.1109/JSSC.2026.3726852. URL https://doi.org/10.1109/JSSC.2026.3726852.

- Ha, S., Seo, H., Jo, Y., Moon, Y., and Yoo, H.-J. EdgeXpert: An Edge Device for Memory-Efficient LLM Inference with Mixture-of-Experts and Speculative Decoding, 2026b. URL https://arxiv.org/abs/2608.05303. MICRO 2026.

- He, S., Zhu, Z., He, Y., and Jia, T. LP-Spec: Leveraging LPDDR PIM for Efficient LLM Mobile Speculative Inference with Architecture-Dataflow Co-Optimization, 2025. URL https://arxiv.org/abs/2508.07227. ICCAD 2025.

- Hill, M. D. and Reddi, V. J. Gables: A Roofline Model for Mobile SoCs. In _IEEE International Symposium on High Performance Computer Architecture (HPCA)_, pp. 317–330, 2019. doi: 10.1109/HPCA.2019.00047.

- Holsman, M., Huang, Y., and Dhingra, B. Fuzzy Speculative Decoding for a Tunable Accuracy-Runtime Tradeoff. In _Findings of the Association for Computational Linguistics: ACL 2025_, pp. 26257–26273, 2025.

- Horowitz, M. Computing’s Energy Problem (and what we can do about it). In _IEEE International Solid-State Circuits Conference (ISSCC)_, 2014.

- Hu, Z., Zheng, T., Viswanathan, V., Chen, Z., Rossi, R. A., Wu, Y., Manocha, D., and Huang, H. Towards Optimal Multi-draft Speculative Decoding. In _International Conference on Learning Representations (ICLR)_, 2025.

- Hui, M., Huang, X., Salas, J. C., Sun, Y., Pemberton, N., Song, X., Khetan, A., and Karypis, G. P-EAGLE: Parallel-Drafting EAGLE with Scalable Training, 2026. arXiv:2602.01469.

- Ilic, A., Pratas, F., and Sousa, L. Cache-Aware Roofline Model: Upgrading the Loft. _IEEE Computer Architecture Letters 13(1)_, 2014. doi: 10.1109/L-CA.2013.6.

- Isaev, M., McDonald, N., Dennison, L., and Vuduc, R. Calculon: a methodology and tool for high-level co-design of systems and large language models. In _Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC ’23)_, 2023. doi: 10.1145/3581784.3607102.

- Jang, E., Gu, S., and Poole, B. Categorical Reparameterization with Gumbel-Softmax. In _International Conference on Learning Representations (ICLR)_, 2017.

- Kong, L., Flynn, M., Peng, M., Shavit, N., Kurtz, M., and Marques, A. An Interpretable Latency Model for Speculative Decoding in LLM Serving, 2026. arXiv:2605.15051.

- Leviathan, Y., Kalman, M., and Matias, Y. Fast Inference from Transformers via Speculative Decoding, 2023. ICML 2023.

- Li, C., Zhou, Z., Zheng, S., Zhang, J., Liang, Y., and Sun, G. SpecPIM: Accelerating Speculative Inference on PIM-Enabled System via Architecture-Dataflow Co-Exploration. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3_, pp. 950–965, 2024a. doi: 10.1145/3620666.3651352. URL https://doi.org/10.1145/3620666.3651352.

- Li, X., Spatharakis, D., Ghafouri, S., Fan, J., Vandierendonck, H., John, D., Ji, B., and Nikolopoulos, D. SLED: A Speculative LLM Decoding Framework for Efficient Edge Serving, 2025a. URL https://arxiv.org/abs/2506.09397. ACM/IEEE SEC 2025.

- Li, X., Ghafouri, S., Fan, J., Ali, B., Vandierendonck, H., and Nikolopoulos, D. S. ConfigSpec: Profiling-Based Configuration Selection for Distributed Edge–Cloud Speculative LLM Serving. In _4th International Workshop on Testing Distributed Internet of Things Systems (TDIS)_, 2026a.

- Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees, 2024b. EMNLP 2024.

- Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty. In _International Conference on Machine Learning (ICML)_, 2024c.

- Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2025b.

- Li, Z., Li, T., Xie, C., Song, X., and Lu, H. From Chains to Trees: Parent-Conditioned Drafting for Semi-Autoregressive Speculative Decoding, 2026b. arXiv:2608.02123.

- Liu, F., Tang, Y., Liu, Z., Ni, Y., Tang, D., Han, K., and Wang, Y. Kangaroo: Lossless Self-Speculative Decoding for Accelerating LLMs via Double Early Exiting. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2024.

- Liu, J., Dong, X., Ye, Z., Mehta, R., Fu, Y., Singh, V., Kautz, J., Zhang, C., and Molchanov, P. TiDAR: Think in Diffusion, Talk in Autoregression, 2025. arXiv:2511.08923.

- Liu, T., Li, G., Mo, Z., Zhu, Z., Pei, M., and Cheng, J. Boosting the Performance of Tree-Based Speculative Decoding of LLMs on FPGAs. In _Design, Automation & Test in Europe Conference (DATE)_, pp. 1–7, 2026a. doi: 10.23919/DATE69613.2026.11539704.

- Liu, X., Yu, J., Park, J., Stoica, I., and Cheung, A. Speculative Decoding: Performance or Illusion? In _Conference on Machine Learning and Systems (MLSys)_, 2026b.

- Liu, X., Yuan, S., Tang, Z., Dong, P., Zhao, K., Wang, Q., Li, B., and Chu, X. Position: LLM Inference Should Be Evaluated as Energy-to-Token Production, 2026c. arXiv:2605.11733.

- Lv, K., Guo, H., Guo, Q., and Qiu, X. DuoDecoding: Hardware-aware Heterogeneous Speculative Decoding with Dynamic Multi-Sequence Drafting, 2025. URL https://arxiv.org/abs/2503.00784. arXiv:2503.00784.

- Maddison, C. J., Tarlow, D., and Minka, T. A* Sampling. In _Advances in Neural Information Processing Systems 27 (NeurIPS 2014)_, 2014.

- Maddison, C. J., Mnih, A., and Teh, Y. W. The Concrete Distribution: A Continuous Relaxation of Discrete Random Variables. In _International Conference on Learning Representations (ICLR)_, 2017.

- Mei, L., Houshmand, P., Jain, V., Giraldo, S., and Verhelst, M. ZigZag: Enlarging Joint Architecture-Mapping Design Space Exploration for DNN Accelerators. _IEEE Transactions on Computers_, 70(8):1160–1174, 2021. doi: 10.1109/TC.2021.3059962. URL https://doi.org/10.1109/TC.2021.3059962.

- Miao, X., Oliaro, G., Zhang, Z., Cheng, X., Wang, Z., Zhang, Z., Wong, R. Y. Y., Zhu, A., Yang, L., Shi, X., Shi, C., Chen, Z., Arfeen, D., Abhyankar, R., and Jia, Z. SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification, 2024. URL https://arxiv.org/abs/2305.09781. ASPLOS 2024.

- NVIDIA. NVIDIA Grace Performance Tuning Guide. https://docs.nvidia.com/grace-performance-tuning-guide.pdf, 2023.

- Oh, S., Cao, N., Kim, Y., Jung, H., Ahmad, H., Bae, S., and Yun, S.-Y. Bastion: Budget-Aware Speculative Decoding with Tree-structured Block Diffusion Drafting. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2026.

- Prashanthi S. K., Sahoo, K. K., Saikia, A. R., Gupta, P., Joshi, A. V., Pansari, P., and Simmhan, Y. Pagoda: An Energy and Time Roofline Study for DNN Workloads on Edge Accelerators, 2025. arXiv:2509.20189.

- Ringel, L. and Romano, Y. Accelerating Speculative Decoding with Block Diffusion Draft Trees, 2026. arXiv:2604.12989.

- Ruiz y Mesa, A., Korol, G., Riesterer, M., de Lima, J. P. C., and Castrillon, J. Compiler-Assisted Speculative Sampling for Accelerated LLM Inference on Heterogeneous Edge Devices, 2026. URL https://arxiv.org/abs/2602.08060. AccML @ HiPEAC 2026.

- Sun, L., Jiang, J., Ding, Y., Li, F., Song, Y., Zhang, H., Ying, J., Ren, L., Zhan, K., Chen, W., Xie, Y., and Deng, C. Hardware Co-Design Scaling Laws via Roofline Modelling for On-Device LLMs, 2026. arXiv:2602.10377.

- Sun, Z., Suresh, A. T., Ro, J. H., Beirami, A., Jain, H., and Yu, F. SpecTr: Fast Speculative Decoding via Optimal Transport, 2023. NeurIPS 2023.

- Sun, Z., Mendlovic, U., Leviathan, Y., Aharoni, A., Ro, J. H., Beirami, A., and Suresh, A. T. Block Verification Accelerates Speculative Decoding. In _International Conference on Learning Representations (ICLR)_, 2025.

- Tschand, A., Rajan, A. T. R., Idgunji, S., Ghosh, A., Holleman, J., Kiraly, C., Ambalkar, P., Borkar, R., Chukka, R., Cockrell, T., Curtis, O., Fursin, G., Hodak, M., Kassa, H., Lokhmotov, A., Miskovic, D., Pan, Y., Manmathan, M. P., Raymond, L., John, T. S., Suresh, A., Taubitz, R., Zhan, S., Wasson, S., Kanter, D., and Reddi, V. J. MLPerf Power: Benchmarking the Energy Efficiency of Machine Learning Systems from Microwatts to Megawatts for Sustainable AI. In _IEEE International Symposium on High-Performance Computer Architecture (HPCA)_, pp. 1201–1216, 2025.

- Wang, H., Jiao, L., Zhu, K., and Zhang, L. Online Scheduling of Battery-Aware Speculative Decoding for Energy-Efficient Cloud-Edge Collaborative LLM Inference. In _Proceedings of the 55th International Conference on Parallel Processing (ICPP)_, pp. 542–552. ACM, 2026a. doi: 10.1145/3832810.3832825.

- Wang, J., Su, Y., Li, J., Xia, Q., Ye, Z., Duan, X., Wang, Z., and Zhang, M. OPT-Tree: Speculative Decoding with Adaptive Draft Tree Structure, 2025. TACL 13, 2025.

- Wang, L. and Zhou, P. SMART: When is it Actually Worth Expanding a Speculative Tree? In _European Conference on Computer Vision (ECCV)_, 2026.

- Wang, L., Su, Y., Wu, X., You, C., Liu, Y., Qiu, Z., Zhang, J., Zheng, J., Liu, F., Zhang, J., Tian, C., and Huan, C. Bole: Efficient Tree Speculation for Hybrid-Attention Language Models, 2026b. URL https://arxiv.org/abs/2608.01651. arXiv:2608.01651.

- Wang, T., Li, F., Sun, Y., Gao, W., and Ren, J. Lever: Speculative LLM Inference on Smartphones, 2026c. URL https://arxiv.org/abs/2605.16786. arXiv:2605.16786.

- Wei, J., Huang, Y., Zhou, Y., Jiang, J., Du, J., and Lu, Y. Ghidorah: Fast LLM Inference on Edge with Speculative Decoding and Hetero-Core Parallelism, 2025. URL https://arxiv.org/abs/2505.23219. arXiv:2505.23219.

- Weng, Y., Hu, Q., Chen, X., Liu, L., Mei, D., Qiu, H., Tian, J., and Shi, Z. Traversal Verification for Speculative Tree Decoding, 2025. NeurIPS 2025.

- Williams, S., Waterman, A., and Patterson, D. Roofline: An Insightful Visual Performance Model for Multicore Architectures. _Communications of the ACM_, 52(4), 2009. doi: 10.1145/1498765.1498785.

- Xiao, Z., Zhang, H., Ge, T., Ouyang, S., Ordonez, V., and Yu, D. ParallelSpec: Parallel Drafter for Efficient Speculative Decoding, 2024. arXiv:2410.05589.

- Xiong, Y., Zhang, R., Li, Y., Wu, T., and Zou, L. DySpec: Faster Speculative Decoding with Dynamic Token Tree Structure. _World Wide Web_, 28:36, 2025.

- Yang, W. and Xia, S. PELM: Power Efficient On-Device LLM Inference with Speculative Decoding and Dynamic Voltage Frequency Scaling, 2026. URL https://arxiv.org/abs/2609.09662. ACM/IEEE SenSys 2026.

- Yuan, Z., Shang, Y., Zhou, Y., Dong, Z., Zhou, Z., Xue, C., Wu, B., Li, Z., Gu, Q., Lee, Y. J., Yan, Y., Chen, B., Sun, G., and Keutzer, K. LLM Inference Unveiled: Survey and Roofline Model Insights, 2024. arXiv:2402.16363.

- Zhang, H., Ning, A., Prabhakar, R., and Wentzlaff, D. LLMCompass: Enabling Efficient Hardware Design for Large Language Model Inference, 2024a. ISCA 2024.

- Zhang, J., Wang, J., Li, H., Shou, L., Chen, K., Chen, G., and Mehrotra, S. Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding, 2024b. ACL 2024.

- Zhang, L., Zhang, Z., Xu, B., Li, R., Tian, Z., Mei, S., and Li, D. Dovetail: A CPU/GPU Heterogeneous Speculative Decoding for LLM inference. In _Conference on Empirical Methods in Natural Language Processing (EMNLP)_, 2025. URL https://aclanthology.org/2025.emnlp-main.879.

- Zhang, S., Qiu, H., He, H., and Dai, Y. Cost-Aware Diffusion Draft Trees for Speculative Decoding, 2026. arXiv:2606.01813.

- Zhong, L., Xu, S., Wen, H., Xie, T., Guo, Q., Wang, Y., and Li, M. SpecMamba: Accelerating Mamba Inference on FPGA with Speculative Decoding, 2025. URL https://arxiv.org/abs/2509.19873. ICCAD 2025.

- Zhou, H., Wang, H., and Wang, X. TreeSpark: Calibrated, Load-Adaptive Draft Trees for Semi-Autoregressive Speculative Decoding, 2026. arXiv:2609.22098.

- Zirui, M., Zhihua, F., Wenxing, L., Haibin, W., Fulin, Z., Xiaochun, Y., and Wenming, L. AHASD: Asynchronous Heterogeneous Architecture for LLM Adaptive Drafting Speculative Decoding on Mobile Devices, 2026. URL https://arxiv.org/abs/2604.25326. DAC 2026.

## A NOISE COUPLING DETAILS

Fig. 8 shows the acceptance length of Pando and Pando+NC and the effect of the mixing weight. Acceptance peaks at $\lambda = 0.25$ for 8 nodes and at 0.3 for 16 and 32 nodes, within 0.03% of 0.25, and stays within 1% of the peak for $\lambda$ between 0 and 0.4; it falls toward Pando at $\lambda = 1$. We use $\lambda = 0.25$ at every computational budget. We chose $\lambda$ on the evaluation prompts, but because the curve is shallow around its peak, the choice inflates the improvement little.

A live run on Qwen3-8B (six prompts, 64 tokens) confirms the improvement at small computational budgets: the acceptance length of Pando+NC is 7.0% above Pando at 8 nodes and 7.3% above at 16, with no measurable change in wall-clock time. Its outputs can differ from Pando’s in bf16: the tree pass and the AR pass compute slightly different logits, which can flip a near-tied Gumbel draw. In the cases we audited with an fp32 target, the outputs match.

_Figure 8._ Noise coupling on DSpark, Qwen3-8B, $T$=1. (a) Acceptance length of Pando and Pando+NC ($\lambda$=0.25) against the computational budget. (b) Acceptance length against the mixing weight $\lambda$ at 8, 16 and 32 nodes; $\lambda$=0 uses only the noise-perturbed distribution and $\lambda$=1 is Pando (dashed lines). (c) Improvement over Pando.

## B ACCEPTANCE LENGTH PER BENCHMARK

Tables 1 and 2 list the acceptance length behind Fig. 5 for each of the nine benchmarks. Acceptance varies strongly across tasks: math and code (AIME25, GSM8K, MATH500, livecodebench) are the most predictable, open-ended chat (Alpaca, Arena-Hard, MT-Bench) the least. Trees improve on every benchmark as the computational budget grows, and noise coupling raises acceptance at small computational budgets on all but livecodebench.

_Table 1._ Acceptance length $\tau$ per benchmark on Qwen3-8B at $T$=0, for the 8-node chains and for trees at five computational budgets $N$. The last column is the mean over benchmarks used in the main text; bold marks the highest value of each column. LCB is livecodebench.

|Method|$N$|AIME25|Alpaca|Arena-Hard|GSM8K|HumanEval|LCB|MATH500|MBPP|MT-Bench|Mean|
|---|---|---|---|---|---|---|---|---|---|---|---|
|DSpark chain|8|5.74|2.52|3.17|6.48|5.89|6.80|6.22|4.73|2.94|4.94|
|Pando|8|5.91|3.87|3.55|5.70|4.86|5.74|5.89|5.51|4.34|5.04|
||16|7.80|4.45|3.95|7.40|5.96|6.84|7.91|6.72|5.20|6.25|
||32|8.37|5.01|4.16|8.03|6.69|7.50|8.85|7.50|5.82|6.88|
||64|8.66|5.49|4.42|8.36|7.23|8.01|9.25|8.19|6.29|7.32|
||128|9.07|**5.87**|**4.59**|8.64|**7.65**|8.28|**9.50**|**8.78**|**6.49**|**7.65**|
|EAGLE-3 chain|8|4.93|2.23|2.38|5.73|4.49|5.37|5.37|3.68|2.38|4.06|
|EAGLE-3 tree|8|5.07|3.27|2.81|4.72|4.15|5.74|5.27|4.13|3.65|4.31|
||16|7.26|3.90|3.44|6.25|5.35|7.58|7.17|5.21|4.31|5.61|
||32|8.08|4.43|3.92|7.58|6.06|8.29|8.25|6.10|5.20|6.44|
||64|9.14|4.85|4.25|8.26|6.71|8.87|8.70|6.71|5.70|7.02|
||128|**9.79**|5.23|4.50|**8.92**|7.12|**9.41**|9.49|7.43|6.22|7.57|

_Table 2._ Acceptance length $\tau$ per benchmark on Qwen3-8B at $T$=1, as in Table 1, including Pando+NC.

|Method|$N$|AIME25|Alpaca|Arena-Hard|GSM8K|HumanEval|LCB|MATH500|MBPP|MT-Bench|Mean|
|---|---|---|---|---|---|---|---|---|---|---|---|
|DSpark chain|8|4.72|2.57|2.69|5.88|4.86|6.20|5.81|5.28|2.91|4.55|
|Pando|8|4.76|3.72|3.18|5.22|3.79|6.16|5.74|5.06|3.72|4.59|
||16|6.11|4.52|3.62|6.65|5.25|7.59|7.43|6.16|4.77|5.79|
||32|6.99|5.20|3.74|7.30|6.02|8.05|8.18|7.08|5.55|6.46|
||64|7.51|5.64|3.98|7.78|6.36|8.67|9.10|7.32|6.16|6.95|
||128|7.83|5.99|4.19|8.49|6.98|8.98|9.70|8.19|6.51|7.43|
|Pando+NC|8|5.12|4.02|3.32|5.87|4.58|6.20|6.04|5.34|4.28|4.98|
||16|6.51|4.85|3.68|7.28|5.58|7.56|7.87|6.56|5.22|6.12|
||32|7.29|5.39|3.90|8.04|6.17|8.09|8.65|7.34|5.81|6.74|
||64|7.71|5.79|4.09|8.54|6.61|8.58|9.25|7.86|6.24|7.18|
||128|7.96|**6.05**|**4.27**|8.90|**7.00**|8.97|**9.71**|**8.26**|**6.54**|**7.52**|
|EAGLE-3 chain|8|3.74|1.79|2.10|4.47|3.84|4.62|5.21|3.69|2.20|3.52|
|EAGLE-3 tree|8|4.68|3.29|2.64|4.41|3.58|6.83|4.96|4.31|3.73|4.27|
||16|6.21|4.04|3.14|5.47|4.24|8.78|6.33|5.48|4.32|5.33|
||32|6.72|4.40|3.55|7.04|4.91|9.34|7.33|6.43|4.82|6.06|
||64|7.50|4.87|3.90|8.06|5.85|9.67|8.03|7.28|5.39|6.73|
||128|**8.04**|5.15|4.25|**9.13**|6.25|**10.37**|8.58|7.63|6.23|7.29|

## C DEVICES AND COMPUTATIONAL COST OF VERIFICATION

Table 3 lists the peak compute, memory bandwidth and ridge point of the devices we use as reference points. Read at each device’s ridge point, the verification computational cost of Fig. 6 stays within 1.02× of a decode step at 16 nodes on every device. At 128 nodes, the seven devices above 160 FLOP/byte stay within 1.13×, the RTX 5090 and the Apple M5 chips reach 1.2×, and the Snapdragon 1.4×.

_Table 3._ Peak compute, memory bandwidth and ridge point of eleven well-known devices, sorted by $I^*$.

|Device|$F_{\max}$ [TFLOP/s]|$B_{\max}$ [GB/s]|$I^*$ [FLOP/B]|
|---|---|---|---|
|Jetson AGX Thor|258.5|273.0|946.9|
|NVIDIA DGX Spark|118.8|273.0|435.2|
|NVIDIA H100 SXM|989.4|3350.0|295.3|
|Intel Core Ultra 9 288V|33.6|136.5|246.2|
|Ryzen AI Max+ 395|59.4|256.0|232.0|
|Jetson AGX Orin|42.6|204.8|208.0|
|Jetson Orin Nano Super|17.0|102.0|166.7|
|NVIDIA RTX 5090|210.0|1792.0|117.2|
|Apple M5 (Metal)|17.9|153.0|117.1|
|Apple M5 Max (Metal)|71.7|614.0|116.7|
|Snapdragon 8 Gen 3|7.7|77.0|100.0|

Context enters through the KV cache, which the tree mask reads once for all rows. A longer context adds traffic that every row shares, so it moves the activation-bound region to larger computational budgets. With unlimited compute, the computational cost of a 128-node pass of Qwen3-8B falls from 1.12× at 512 tokens to 1.09× at 32k.

## D ACCURACY OF THE COMPUTATIONAL COST MODEL

All computational costs in this paper are predictions from operator counts and peak specifications. The roofline is the standard first-order model of LLM decoding (Yuan et al., 2024; Sun et al., 2026), and prior work on tree speculation sizes its computational budget with a roofline-derived metric (Liu et al., 2026a). To test it, we time one verification pass of Qwen3-8B on an A100-SXM4-40GB at its default clock, under the model’s assumptions: bf16, a 512-token KV cache, $N$ rows under a tree mask, and the forward captured in a CUDA graph. Each point is the median of 40 passes. The model uses the measured ceilings of a large bf16 matrix product and a streaming read, 275 TFLOP/s and 1377 GB/s ($I^* \approx 200$ FLOP/byte). As two further operating points, we model the same pass with ZigZag-LLM (Geens et al., 2024), which maps every layer onto the compute array and memory hierarchy of an accelerator (Mei et al., 2021). We use its cloud accelerator, a 256 × 256 array with a 32 MB on-chip buffer ($I^*$ = 512 FLOP/byte), and its edge accelerator, a 32 × 32 array with a 2 MB buffer ($I^*$ = 64 FLOP/byte). Fig. 9 compares all three, relative to the AR step, with the roofline model.

_Figure 9._ Qwen3-8B verification computational cost relative to one AR decode step, measured on an A100 (dots) and modeled by ZigZag-LLM for a cloud and an edge accelerator (squares), each against the roofline model at its ridge point (dashed).

On both ZigZag-LLM accelerators the roofline matches within 6% at every computational budget, and within 4% up to 128 nodes, including the corner at $N \approx I^*$ on the edge accelerator; it is slightly high because it sends all activations off chip, while the accelerators keep much of this traffic on chip. On the A100 the weight-bound plateau also holds: up to 64 nodes, the pass stays within 1.15× of a decode step. Between 16 and 128 nodes, however, the measured computational cost is 5 to 18% above the model, with a step between 64 and 96 nodes. The A100 is probably somewhat underutilized at these sizes: a pass over 64 to 128 rows splits each weight matrix into fewer output tiles than the GPU has streaming multiprocessors, so part of the chip idles while the weights stream in, and the step marks where the matrix-multiply kernel switches tile shape. Kernels tuned for such thin matrices, or an accelerator that maps them well, should narrow this gap. At 512 nodes the model predicts 2.93× and the A100 takes 2.67×. All three operating points reproduce the weight-bound plateau and where it ends, on which the conclusions of the paper rest.
