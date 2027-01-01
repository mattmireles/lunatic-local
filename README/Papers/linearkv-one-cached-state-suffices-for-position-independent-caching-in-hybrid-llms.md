# LinearKV: One Cached State Suffices for Position-Independent Caching in Hybrid LLMs

> **Paper metadata**
>
> - **Authors:** Yirui Liu, Ruoling Qi, Longwen Wang, Xuaner Wu, Jian Chen, Yuxin Jin, Jiawei Shao, Xuelong Li
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-07-31
> - **Identifier:** arXiv:2608.11231v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2608.11231v1)
> - **Ingest source:** `README/Papers/pdfs/linearkv-one-cached-state-suffices-for-position-independent-caching-in-hybrid-llms.pdf` ([PDF](https://arxiv.org/pdf/2608.11231))
> - **Source SHA-256:** `bc9331e800dba4afb143423b8c44ae5f298da01ecbe0b3bd6ce3aa4cbdf8fbc0`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [HYPIC: Position-Independent Caching for Hybrid-Attention LLM Serving](./hypic-position-independent-caching-for-hybrid-attention-llm-serving.md) — Compare reconstructing a segment with approximating an unavailable earlier state.
- [Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs](./tail-replay-escaping-the-curse-of-linear-attention-in-prefix-caching-for-hybrid-llms.md) — Compare reconstructing a segment with approximating an unavailable earlier state.
- **Papers:** [Baton: Cross-Model Cache Reuse for Hybrid Language Models](./baton-cross-model-cache-reuse-for-hybrid-language-models.md) — cites this paper (arXiv:2608.11231)
- **Papers:** [Just Let Linear States Forget the Distant Past: Prefix Caching via Suffix Replay for Hybrid LLMs](./just-let-linear-states-forget-the-distant-past-prefix-caching-via-suffix-replay-for.md) — cites this paper (arXiv:2608.11231)
- **Papers:** [Marconi: Prefix Caching for the Era of Hybrid LLMs](./marconi-prefix-caching-for-the-era-of-hybrid-llms.md) — cited in references (arXiv:2411.19379)
- **Papers:** [SGLang: Efficient Execution of Structured Language Model Programs](./sglang-efficient-execution-of-structured-language-model-programs.md) — cited in references (arXiv:2312.07104)
- **Papers:** [SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving](./sinkstate-on-the-fly-svd-of-recurrent-states-for-efficient-hybrid-llm-serving.md) — cites this paper (arXiv:2608.11231)

---

# LinearKV: One Cached State Suffices for Position-Independent Caching in Hybrid LLMs

**Yirui Liu**<sup>1,∗</sup> **Ruoling Qi**<sup>2,1,∗</sup> **Longwen Wang**<sup>3,1</sup> **Xuaner Wu**<sup>1</sup> **Jian Chen**<sup>4</sup> **Yuxin Jin**<sup>1</sup> **Jiawei Shao**<sup>1</sup> **Xuelong Li**<sup>1,†</sup>

1Institute of Artificial Intelligence, China Telecom (TeleAI)
2Shanghai Jiao Tong University
3Xi’an Jiaotong University
4University at Buffalo
∗Equal contribution. †Corresponding author.
Yirui Liu: yiruiliu926@gmail.com
Ruoling Qi: qiruoling760@sjtu.edu.cn
Xuelong Li: xuelong li@ieee.org

## ABSTRACT

LLM serving is increasingly accelerated by position-independent caching (PIC). Existing PIC methods, however, are built for full-attention models, where a token-indexed KV cache underlies its core operations: matching reusable token chunks, concatenating their KV entries, and selectively recomputing a few tokens to restore cross-chunk context. Hybrid LLMs break these primitives—they replace most attention layers with linear recurrences that expose only a fixed-size state, leaving no token-indexed KV to concatenate or to locally repair. This raises a natural question: can PIC benefit hybrid models, and what would it take? We present LinearKV, a training-free hybrid-PIC framework. Its key insight is a *decoupled initialization*: each linear layer maps its *K* matched local states to a single initial state, while full-attention layers concatenate their KV as before. LinearKV is therefore compatible with existing PIC methods, reusing their token selection and recomputation as-is. Under this framework, we find that a single cached state suffices as the linear layer’s initializer. The algebraically principled alternative—composing all *K* cached states into the exact full-prefix state, as concurrent work HYPIC does—is unnecessary and, on some architectures, even harmful. We compare the two across three hybrid models (one Mamba-2, two GDN) and three PIC selectors (CacheBlend, EPIC, ProphetKV). On the two GDN models the two tie, both recovering most of full quality (up to 92%); on the Mamba-2 model, exact composition instead collapses under every selector—under EPIC, for instance, it recovers only 46.6% of full quality, versus 86.8% for a single cached block initializer. A single state initializer is also cheaper, cutting time-to-first-token to 0.46× full prefill versus a further 5–17% overhead for exact composition; results hold across LongBench QA and RULER at 8K–32K.

## 1 INTRODUCTION

Long-context LLM applications—multi-turn conversations, agentic workflows, long-document understanding—incur a prefill cost that grows with prompt length, inflating time to first token (TTFT) and reducing throughput. Context (or prompt) caching mitigates this by storing KV-cache entries for previously processed tokens and reusing them across requests. Standard implementations are prefix-based (Kwon et al., 2023; Zheng et al., 2024): a cached entry is reusable only when the same tokens follow the same prefix, limiting the hit rate.

Position-independent caching (PIC) relaxes this constraint, letting an independently cached chunk be reused at any position. Reuse then becomes lossy—a chunk prefilled in isolation lacks the cross-chunk attention a joint prefill would supply—so PIC methods selectively recompute a small subset of tokens to restore the cross-chunk attention (Yao et al., 2025; Hu et al., 2025; Yang et al., 2025b; Wang et al., 2026). Offline, each chunk is prefilled independently and its KV stored under an identifier; online, a request retrieves the matching chunks, concatenates their KV in context order, recomputes selected positions, and serves from the repaired cache.

Figure 1: Why token-KV PIC does not transfer directly to hybrid models. **(a)** Full attention: every layer stores per-token KV that concatenates across chunks. **(b)** Hybrid: recurrent layers expose only a per-chunk state, which does not.

The PIC methods above are designed for full-attention models. Hybrid architectures, however, have emerged as a promising long-context backbone: they interleave a few full-attention (FA) layers with a majority of recurrent layers such as Mamba-2 (Dao & Gu, 2024) and Gated DeltaNet (GDN) (Yang et al., 2025d). This raises a natural question: Can PIC benefit hybrid models, and what would it take? Answering it exposes two challenges. **(C1) Can the existing PIC machinery be reused, or must hybrid PIC be redesigned?** The reuse step is where the mismatch surfaces (Figure 1): FA layers still expose a per-token KV cache to concatenate, but each recurrent layer summarizes its whole chunk into a single fixed-size state, leaving no per-token entries to concatenate or selectively recompute. Chunk matching still works by identifier, but PIC’s other core operations—concatenation and selective repair—assume a token-indexed cache the recurrent path lacks, so whether PIC can work on this stateful representation at all is unclear. **(C2) Does hybrid PIC generalize across models?** Hybrids vary in recurrence family (Mamba-2 vs. GDN) and recurrent-to-FA ratio, so whether one construction stays beneficial across these designs—or must be re-tuned per architecture—is unknown.

We present LinearKV, a training-free PIC framework for hybrid models. Its key insight is a *decoupled initialization* applied right after token-chunk matching: each FA layer is initialized by concatenating its cached KV entries, exactly as in full-attention PIC, while each linear layer is initialized by a function that maps the *K* matched local states to a single initial state. As it leaves the FA path and the selector interface untouched, this decoupling lets LinearKV reuse existing PIC methods as a plug-in for choosing which tokens to recompute (C1): LinearKV then applies that choice across both layer types—overwriting the selected FA KV while updating each linear state through the selected positions in context order. Moreover, LinearKV shows that *one cached state suffices as the linear-layer initializer*: keeping just a single matched chunk’s cached linear state is remarkably robust across architectures (C2). It matches the algebraically principled alternative—composing all *K* cached states into the exact full-prefix state, as concurrent HYPIC (Liu et al., 2026b) does—on the two GDN models, while on Mamba-2, exactly where that exact composition collapses, a single cached state initializer lifts quality from 46.6% to 86.8% of full. A random single block works as well (Appendix A), so it is the single-source construction, not the specific block, that matters.

We evaluate LinearKV on three hybrid models—Granite (Mamba-2), and OLMo and Qwen (GDN)—covering both recurrence families and different linear-to-FA ratios. On each, CacheBlend, EPIC, and ProphetKV serve as three token-recomputation selectors, and we compare the last-block initializer against exact composition under identical selection and recomputation. Across LongBench QA and RULER at 8K–32K, the same architecture-dependent boundary holds—exact composition collapses on Mamba-2 under every selector, while the last-block initializer stays robust and matches it on the two GDN models—and LinearKV also reduces TTFT relative to full prefill in all evaluated settings.

In summary, this paper makes three contributions:

- We formalize position-independent caching for hybrid LLMs as a decoupled-initialization framework, identifying *linear-state initialization*—mapping the *K* cached states to one initial state—as the single hybrid-specific operation, within which existing full-attention PIC selectors are reused unchanged.

- We show that the natural choice—composing all *K* cached states (exact composition, as in concurrent HYPIC)—is unnecessary and architecture-fragile: *one cached state suffices*. A single-block initializer with ordered recomputation matches exact composition on GDN, lifts Mamba-2 from 46.6% to 86.8% of full quality, and avoids its per-request composition cost; a random single block does as well (Appendix A), isolating single-source construction, not the specific block, as the operative factor.

- We evaluate LinearKV across three hybrid models and three PIC selectors on LongBench QA and RULER (8K–32K), where a training-free last-block initializer is robust across architectures and reduces TTFT relative to full prefill in all evaluated settings.

## 2 PRELIMINARIES

Hybrid LLMs interleave a small number of FA layers for global token–token interaction with a majority of recurrent layers, such as Mamba-2 (Dao & Gu, 2024) and Gated DeltaNet (GDN) (Yang et al., 2025d), that summarize the processed prefix in fixed-size state.

An FA layer retains a token-indexed KV cache $\{(K_i, V_i)\}_{i=1}^N$. A recurrent layer instead compresses the processed prefix into a fixed-size state $S_i^\ell \in \mathbb{R}^{d_k \times d_v}$, updated token by token through the general affine recurrence

$$S_i^\ell = T_i^\ell S_{i-1}^\ell + u_i^\ell, \tag{1}$$

where $T_i^\ell$ transports the previous state and $u_i^\ell$ is a token-dependent outer-product update. The two recurrence families instantiate $T_i^\ell$ differently. Suppressing the layer superscript for clarity,

$$\text{Mamba-2:}\quad S_i = a_i S_{i-1} + u_i,\quad T_i = a_i I, \tag{2}$$

$$\text{GDN:}\quad S_i = T_i S_{i-1} + u_i,\quad T_i = \alpha_i (I - \beta_i k_i k_i^\top), \tag{3}$$

where $a_i \in (0, 1]$ is a per-head scalar decay, $\alpha_i = \exp(g_i)$ is a learned gate, and $I - \beta_i k_i k_i^\top$ is a token-dependent rank-1 correction. Mamba-2 therefore transports every state direction within a head using the same scalar, whereas GDN applies a direction-dependent dense transition. This difference later helps interpret the depth-wise reuse error analyzed below. After prefill, only the final state is required for subsequent decoding; the intermediate states do not form a persistent token-indexed cache.

## 3 METHOD: LINEARKV

We propose LinearKV, a training-free PIC framework for hybrid LLMs such as Granite, OLMo, and Qwen. Its key idea is a *decoupled linear-state initialization*: each full-attention (FA) layer is initialized by concatenating its cached KV entries, exactly as in full-attention PIC, while each linear layer is initialized by a function $f$ that maps the $K$ matched local states to a single initial state. Because this decoupling leaves the FA path and the selector interface untouched, LinearKV requires only that a PIC selector emit a set of token positions to recompute; any selector meeting that interface plugs in unchanged—LinearKV reuses its token selection and recomputation as-is—and the design space collapses to the one remaining choice, the linear-state initializer $f$. We validate this with three selectors (CacheBlend, EPIC, ProphetKV). This section first gives an overview of LinearKV, then studies the choice of $f$ in depth, showing that the algebraically exact composition fails on some architectures while a simple last-block initialization is robust across models and selectors—recovering most of full quality on the GDN models and, on Mamba-2, far exceeding exact composition.

### 3.1 OVERVIEW

Figure 2 summarizes the pipeline. *Offline*, each reusable chunk $C$ is prefilled independently and cached as its per-chunk FA KV together with each recurrent layer’s local state $S^{\text{local}}$ (the last-block initializer needs nothing more; exact composition additionally uses each chunk’s transition, obtained as described in *Linear-State Initialization* below). *Online*, given the $K$ matched chunks, the FA path proceeds as in full-attention PIC, while each recurrent layer forms its initial state through the initializer $f$:

$$S_{\text{init}} = f\left(S_1^{\text{local}}, \ldots, S_K^{\text{local}}\right). \tag{4}$$

LinearKV then adopts existing PIC method—CacheBlend, EPIC, or ProphetKV—to select a token position set $U = \{i_1 < \cdots < i_m\}$ for recomputation, with $m \approx rN$ under budget $r$, and repairs the cache by processing *only* these $m$ tokens in context order (Algorithm 1). The intervening unselected tokens are never re-run: each FA layer recomputes the selected tokens against the assembled cache and overwrites their KV, while each recurrent layer advances its state from $S_{\text{init}}$ through the selected tokens alone (Eq. 1), keeping the final state. Dropping the unselected transitions makes the recomputation itself an approximation—one whose cost is $m \approx rN$ token-steps rather than a full prefill—after which the query is prefilled against the repaired cache and served.

Figure 2: Overview of LinearKV. **(1)** Each reusable token chunk $C$ is prefilled offline into one hybrid cache—per-chunk FA KV together with, for every recurrent layer, an end state $S^{\text{local}}$; online retrieval returns the matched chunks $C_{1:K}$. **(2)** *Decoupled initialization*: FA layers concatenate their cached KV along the token axis (fixed), while each recurrent layer folds the $K$ cached states into one initial state $S_{\text{init}} = f(S_1^{\text{local}}, \ldots, S_K^{\text{local}})$. Only $f$ changes—exact composition versus LinearKV’s last block $f_{\text{last}} = S_K^{\text{local}}$—and everything downstream is shared. **(3)** Any existing selector $\Pi(q, C_{1:K}, r)$ outputs repair positions $U = \{i_1 < \cdots < i_m\}$; LinearKV replays $U$ in original context order, advancing each recurrent state from $S_{\text{init}}$ while overwriting the FA KV at those positions. **(4)** The query is served from the repaired context cache.

**Algorithm 1** LinearKV serving of one request

**Require:** matched chunks $C_{1:K}$ (cached FA KV + recurrent end states $S_j^{\text{local}}$; exact composition also uses transitions $T_{C_j}$); query $q$; selector $\Pi$; budget $r$

- 1: **Init (decoupled):** FA layers concatenate cached KV in context order; each recurrent layer sets $S_{\text{init}} \leftarrow f(S_1^{\text{local}}, \ldots, S_K^{\text{local}})$ ($f$ = last block or exact)

- 2: $U \leftarrow \Pi(q, C_{1:K}, r) = \{i_1 < \ldots < i_m\}$, $m \approx rN$ {selector unchanged}

- 3: **Recompute:** over the $m$ selected tokens $U$ only, in context order, per layer—FA recomputes against the assembled cache and overwrites KV at $U$; each recurrent layer advances $S$ from $S_{\text{init}}$ through $U$ (Eq. 1) and keeps the final $S$

- 4: prefill $q$ against the repaired cache and decode

### 3.2 LINEAR-STATE INITIALIZATION

The decoupled design of Eq. (4) leaves one function unspecified: how each recurrent layer maps its $K$ cached local states $\{S_j^{\text{local}}\}$ into a single initial state $S_{\text{init}}$. This subsection compares two choices, and finds—counterintuitively—that the algebraically principled one is the fragile one.

**Exact composition.** The algebra of the recurrence points to a mathematically intuitive first choice. Because the recurrence (Eq. (1)) is linear in the state, running it through a whole chunk is itself an affine operator: the chunk takes whatever state $S_{\text{in}}$ enters it, scales it by a cumulative transition $T_{C_j} = \prod_{t \in C_j} T_t$ (the product of the per-token transitions), and adds its own contribution $S_j^{\text{local}}$—the state the chunk reaches from an empty start, which is exactly what we cache offline:

$$S_{\text{out}} = T_{C_j} S_{\text{in}} + S_j^{\text{local}}. \tag{5}$$

To assemble the $K$ matched chunks, we apply these operators back to back in context order—chunk 1’s output is chunk 2’s input, and so on. This telescopes into a single closed form that composes the cached chunks with no approximation *of its own*:

$$S_{\text{init}}^{\text{exact}} = \sum_{j=1}^{K} \left(\prod_{m>j} T_{C_m}\right) S_j^{\text{local}}, \tag{6}$$

each chunk’s contribution carried forward by the transitions of all later chunks. This is the natural, algebraically principled choice, and the one concurrent HYPIC (Liu et al., 2026b) adopts. The two families differ only in what the transition $T_{C_m}$ is: Mamba-2’s per-token transition is a scalar (Eq. (2)), so $T_{C_m}$ is a single scalar decay, whereas GDN’s is a dense rank-1 update (Eq. (3)), so $T_{C_m}$ is a dense $d_k \times d_k$ matrix.

**Exactness is conditional.** The exactness, though, is only relative to the chunk operators it composes—and each such operator, built offline from a chunk prefilled *in isolation*, is not the operator that chunk would have inside a full prefill. Because an isolated chunk sees none of its predecessors, its operator is conditioned on inputs that omit all earlier context. This is harmless at the first layer, where every chunk starts from the same empty history, but not above it: each layer reads the previous layer’s outputs, which in a full prefill already carry the earlier chunks’ context. Composing exact algebra over these mis-conditioned operators therefore need not reproduce the true state. Concretely, let $e_j$ be the gap between the composed state and the true full-prefix state after chunk $j$; it follows a simple recursion,

$$e_j = T_{C_j} e_{j-1} + \delta_j, \tag{7}$$

where the first term carries the accumulated error forward and $\delta_j$ is the fresh mismatch injected because a chunk’s isolated operator differs from its full-prefill operator. Whether the accumulated error is retained or damped as it is carried forward is modulated by the transition $T_{C_j}$—a scalar decay can only retain and sum it, whereas a dense gated transition can also suppress or overwrite particular directions. The injected term $\delta_j$ itself is not set by $T_{C_j}$: it also depends on the layer’s hidden inputs, its depth and placement relative to the FA layers, and normalization. So the recurrence family shapes error *propagation* but is not the sole cause of the outcome; whether exact composition actually helps is therefore an empirical question, which we settle next.

**Diagnosis via relative error.** We answer it by probing the constructed initial state directly, measuring its per-layer relative error against the true full-prefix state $S_*$—i.e. $\|S_{\text{init}}^\ell - S_*^\ell\|/\|S_*^\ell\|$ at each recurrent layer $\ell$, before any recomputation (Figure 3). At layer 0 the error is $\sim 0.01$ on every model—near-exact, at the bf16/convolution-boundary rounding floor rather than truly zero—confirming that composition is faithful where the operators are correct (a numerical sanity check that the divergence at depth is model behavior, not an implementation artifact). At depth the two recurrence families diverge. On the GDN models (OLMo, Qwen) the error stays bounded ($< 1$) at every layer. On Granite (Mamba-2) it compounds: one deep layer (L32) spikes to $\sim 2\times$ the state norm—stable across all five benchmarks (range 1.7–2.3)—with several other layers above 1.0. This is exactly the split Eq. (7) allows: Mamba-2’s scalar decay retains and sums transported mismatch without a direction-dependent correction, whereas GDN’s gate and dense rank-1 update can suppress or overwrite particular state directions. Neither the number nor the fraction of recurrent layers explains the split: Qwen has *more* recurrent layers than Granite in absolute terms (48 GDN vs. 36 Mamba-2), and Granite has the *highest* recurrent fraction of the three (90% vs. 75%), yet Granite is the one that compounds—so within these models the governing factor tracks the recurrence dynamics, not how many layers are recurrent. We observe this on one Mamba-2 and two GDN hybrids; we therefore report it as an empirical boundary over the evaluated models, consistent with the error recursion of Eq. (7), rather than a proven law for every hybrid, and Eq. (7) makes the prediction testable as more hybrids of each family appear.

Figure 3: Per-layer relative error of the constructed initial state vs. the true full-prefix state, at construction time (before recomputation), mean over five LongBench QA datasets.

**Single-block initialization.** The diagnosis points to a fix. The failure is not inaccurate algebra but the aggregation of $K$ independently conditioned deep operators; a construction that reads from a *single* cached block avoids it entirely. It discards $K-1$ of the states and keeps just one as the initial state, $S_{\text{init}} = S_b^{\text{local}}$ for some block $b$; by default we take the last matched chunk ($b = K$)—the most recent context, already cached and needing no extra selection—and *which* block is kept turns out to barely matter, a random one doing as well (see Appendix A). Such a single cached state throws away information exact composition preserves and is provably not the full-prefix state, so on its face it should be worse. The relative-error curves say otherwise (Figure 3, blue): the single block tracks exact composition on the GDN models—exactness buys nothing there—and on Granite it stays near 0.3 exactly where exact composition explodes, with no spike at any depth. The algebraically principled construction is the fragile one; a single cached state is the robust one. Relative error, though, is only a construction-time proxy—it scores the starting point recomputation is handed, not the served answer, and being norm-normalized it can be inflated where the target state norm is small. What ultimately matters is that this better starting point carries through to end-to-end quality once the selector’s recomputation runs. That end-to-end quality is not norm-sensitive, and it moves the same way: the next section shows the Granite collapse and the GDN tie reappear in served accuracy across all three models and all three selectors (Tables 1 and 2), confirming the proxy is tracking a real effect rather than a normalization artifact.

## 4 EXPERIMENTS

### 4.1 SETUP

**Models.** We evaluate three hybrid LLMs spanning both recurrence families, two scales, and different linear-to-FA ratios. **Granite-4.0-H-Tiny** (Granite Team, IBM, 2025) (7B, MoE) has *Mamba-2* (scalar-decay) linear layers—4 FA and 36 Mamba-2 of 40 layers (1:9, 90% recurrent). **OLMoHybrid-7B-Instruct** (Merrill et al., 2026) (7B) and **Qwen3.6-27B** (Qwen Team, 2026) (27B) use *Gated DeltaNet* (GDN; dense transition): 8 FA/24 GDN of 32 layers and 16 FA/48 GDN of 64 layers, respectively (both 1:3, 75% recurrent).

**Data and metrics.** Following prior PIC work (Yao et al., 2025; Hu et al., 2025; Wang et al., 2026), we use long-context benchmarks whose prompts pair a large reusable context with a short query (the retrieval-augmented generation, RAG, setting) (Lewis et al., 2020): (i) five LongBench QA datasets (Bai et al., 2024)—HotpotQA (HQA), 2WikiMQA (2Wiki), MuSiQue (MSQ), NarrativeQA (NQA), Qasper (Qsp); (ii) RULER (Hsieh et al., 2024) at 8K–32K, with subtasks common-/frequent-word extraction (CWE, FWE), single/multi-key/multi-query/multi-value needle retrieval (N-S, N-MK, N-MQ, N-MV), SQuAD-style QA, and variable tracking (VT); and (iii) three LongBench summarization datasets (QMSum, GovReport, MultiNews; 512-token generation). LongBench QA uses $n=200$; RULER (both 8K and 32K) and LongBench summarization use $n=100$. Quality is token-level F1 for QA (averaged as Avg-F1), string-match recall for RULER, and ROUGE-L (Lin, 2004) for summarization; we also report %-of-full = score/full-recompute×100. Following ProphetKV, each context is split into fixed, contiguous 512-token chunks, each prefilled and cached independently. Decoding is greedy and every selector is deterministic, so runs are reproducible up to the recurrent fla/Mamba-2 Triton kernels’ nondeterminism, which leaves a small run-to-run spread on Mamba-2; we therefore read the two GDN initializers (paired EX/LB gap $\le 0.013$ Avg-F1 and sign-changing) as interchangeable, while the Granite gaps we highlight (e.g. 0.145 vs. 0.270 under EPIC) are an order of magnitude larger.

**Methods.** The selector $\Pi$ is CacheBlend, EPIC, or ProphetKV; we pair exact composition and LinearKV under the same selected positions and recomputation. Two anchors bound every table: *full recompute* ($r=1$, lossless upper bound) and *naïve reuse* ($r=0$, the last-block state with no recomputation, lower bound). The *effective recompute ratio* is $r = |U|/N$, the fraction of the $N$ context tokens the selector recomputes; since both initializers process the identical $U$ through identical layers, any quality difference is attributable to $S_{\text{init}}$ alone. Main-table runs use matched $r\approx 0.2$; sweeps cover $r \in \{0.03, 0.05, 0.1, 0.2, 0.3, 0.4\}$.

**Environment.** Experiments run on NVIDIA H800 GPUs (80 GB) using HuggingFace Transformers (Wolf et al., 2020) with flash-linear-attention kernels (Yang & Zhang, 2024) in bfloat16; each model fits one device, so GPUs shard the workload across datasets. Cached artifacts—per-chunk FA KV and each recurrent layer’s end state (plus, for exact composition, the per-token key/gate stream folded online)—are stored in bfloat16 and loaded from host memory at serving time. TTFT (Table 3) is measured on a single exclusive GPU.

### 4.2 MAIN RESULTS

Tables 1 and 2 evaluate LinearKV as a hybrid-PIC framework: three existing PIC selectors—CacheBlend, EPIC, and ProphetKV—plug in unchanged, each run with two initializers under identical selected positions and recomputation—exact composition (EX) and LinearKV’s last-block state (LB)—at a matched $\sim 20\%$ budget, with full recompute and naïve reuse as anchors. All four benchmarks are reported per dataset or subtask: token-F1 on LongBench QA and ROUGE-L on LongBench summarization (Table 1), and string-match recall on RULER at 8K and 32K (Table 2). Summarization and RULER-32K confirm the split holds under generation and at longer context.

Our first finding concerns the framework itself: with nothing more than the decoupled initialization, every existing selector transfers to hybrid models. On the two GDN models the choice of linear-state initializer is immaterial—the paired EX/LB gap is at most 0.013 Avg-F1 and even changes sign across selectors—yet both recover most of full quality, reaching 92% under ProphetKV (OLMo, RULER-8K Avg; Table 2).

The second finding is more surprising: the equivalence breaks on Mamba-2, and in the counterintuitive direction the principled construction is the fragile one. On Granite, EX collapses under *every* selector while LB stays robust (Avg-F1 0.063/0.145/0.125 vs. 0.118/0.270/0.205 for CacheBlend/EPIC/ProphetKV). The gap is largest under EPIC, where changing *only* the initializer—not the selector or the recomputed positions—lifts quality from 46.6% to 86.8% of full. RULER reproduces the split under a recall metric (Table 2; Granite Avg 0.030/0.110/0.362 vs. 0.375/0.596/0.622), and it persists at $4\times$ context (RULER-32K Avg, Granite 0.043/0.069/0.077 vs. 0.419/0.631/0.607) and under generation on summarization (Table 1, Summ Avg, Granite 0.146/0.197/0.198 vs. 0.245/0.269/0.257).¹ Because last-block matches exact composition on GDN yet dominates it on Mamba-2 under every selector, LinearKV adopts it as the default; the ablations below trace the collapse to the multi-source construction, not the architecture.

¹One cell warrants explicit comment: Granite’s full-recompute score on RULER CWE is 0.003, *below* its own naïve-reuse score of 0.192. This is a model-level failure on that subtask, not a reuse artifact or a scoring bug: under the identical pipeline, prompt, and metric, OLMo and Qwen reach 0.869 and 0.998, and Granite’s answers there are well formed but list words with no overlap with the reference set. Excluding CWE, Granite’s RULER-8K full-recompute average is 0.800 rather than 0.700, and the %-of-full figures we report for Granite on RULER shift by at most 2.3pp; we retain CWE in the average rather than dropping an unfavorable subtask.

Table 1: LongBench results under a matched $\sim$20% recompute budget ($r$=0.2): QA token-F1 per dataset and summarization ROUGE-L per dataset, each with its Avg highlighted. EX = exact composition, LB = LinearKV’s last-block initial state (shaded rows). Summarization uses 512-token generation and the LongBench-official rouge implementation; naïve reuse already reaches 74–98% of full there, so the spread between methods is compressed. ‡Qwen anchors in the QA columns only are from an earlier torch build (method-independent). RULER is in Table 2.

| Method | HQA | 2Wiki | MSQ | NQA | Qsp | Avg | QMSum | GovRep | MultiNews | Avg |
|---|---|---|---|---|---|---|---|---|---|---|
| *Granite-4.0-H-Tiny (Mamba-2)* | | | | | | | | | | |
| Full recompute | 0.386 | 0.351 | 0.210 | 0.186 | 0.421 | 0.311 | 0.237 | 0.325 | 0.265 | 0.276 |
| Naïve reuse | 0.204 | 0.149 | 0.103 | 0.112 | 0.190 | 0.152 | 0.203 | 0.196 | 0.211 | 0.204 |
| CacheBlend + EX | 0.043 | 0.085 | 0.024 | 0.025 | 0.140 | 0.063 | 0.186 | 0.090 | 0.161 | 0.146 |
| CacheBlend + LB | 0.087 | 0.124 | 0.077 | 0.103 | 0.199 | 0.118 | 0.209 | 0.283 | 0.243 | 0.245 |
| EPIC + EX | 0.194 | 0.180 | 0.083 | 0.060 | 0.205 | 0.145 | 0.200 | 0.162 | 0.229 | 0.197 |
| EPIC + LB | 0.353 | 0.242 | 0.222 | 0.212 | 0.320 | 0.270 | 0.242 | 0.302 | 0.263 | 0.269 |
| ProphetKV + EX | 0.128 | 0.168 | 0.042 | 0.059 | 0.226 | 0.125 | 0.209 | 0.180 | 0.206 | 0.198 |
| ProphetKV + LB | 0.189 | 0.231 | 0.132 | 0.159 | 0.314 | 0.205 | 0.224 | 0.296 | 0.252 | 0.257 |
| *OLMo-Hybrid-7B-Instruct (GDN)* | | | | | | | | | | |
| Full recompute | 0.568 | 0.468 | 0.312 | 0.219 | 0.394 | 0.392 | 0.213 | 0.292 | 0.227 | 0.244 |
| Naïve reuse | 0.306 | 0.206 | 0.109 | 0.086 | 0.237 | 0.189 | 0.206 | 0.285 | 0.224 | 0.238 |
| CacheBlend + EX | 0.244 | 0.171 | 0.119 | 0.083 | 0.191 | 0.162 | 0.203 | 0.298 | 0.220 | 0.240 |
| CacheBlend + LB | 0.227 | 0.174 | 0.110 | 0.086 | 0.186 | 0.157 | 0.212 | 0.296 | 0.217 | 0.242 |
| EPIC + EX | 0.469 | 0.346 | 0.246 | 0.162 | 0.350 | 0.315 | 0.207 | 0.309 | 0.229 | 0.248 |
| EPIC + LB | 0.459 | 0.337 | 0.240 | 0.164 | 0.352 | 0.310 | 0.203 | 0.307 | 0.227 | 0.246 |
| ProphetKV + EX | 0.510 | 0.413 | 0.278 | 0.182 | 0.359 | 0.348 | 0.199 | 0.287 | 0.153 | 0.213 |
| ProphetKV + LB | 0.518 | 0.421 | 0.306 | 0.179 | 0.380 | 0.361 | 0.198 | 0.285 | 0.163 | 0.216 |
| *Qwen3.6-27B (GDN)* | | | | | | | | | | |
| Full recompute‡ | 0.683 | 0.682 | 0.553 | 0.331 | 0.505 | 0.551 | 0.242 | 0.331 | 0.249 | 0.274 |
| Naïve reuse‡ | 0.458 | 0.423 | 0.232 | 0.182 | 0.414 | 0.342 | 0.204 | 0.307 | 0.239 | 0.250 |
| CacheBlend + EX | 0.545 | 0.496 | 0.388 | 0.252 | 0.463 | 0.429 | 0.211 | 0.327 | 0.245 | 0.261 |
| CacheBlend + LB | 0.540 | 0.504 | 0.361 | 0.259 | 0.459 | 0.425 | 0.212 | 0.323 | 0.243 | 0.259 |
| EPIC + EX | 0.624 | 0.544 | 0.420 | 0.286 | 0.488 | 0.473 | 0.220 | 0.326 | 0.248 | 0.265 |
| EPIC + LB | 0.615 | 0.539 | 0.410 | 0.290 | 0.484 | 0.468 | 0.220 | 0.324 | 0.249 | 0.264 |
| ProphetKV + EX | 0.620 | 0.498 | 0.408 | 0.273 | 0.397 | 0.439 | 0.221 | 0.327 | 0.244 | 0.264 |
| ProphetKV + LB | 0.613 | 0.477 | 0.396 | 0.258 | 0.388 | 0.426 | 0.228 | 0.323 | 0.248 | 0.266 |

Table 2: RULER results (string-match recall) under the same matched $\sim$20% budget ($r$=0.2): per subtask at 8K and at 32K, each with its Avg highlighted. Row conventions follow Table 1. Only four subtasks are run at 32K, so the two Avg columns are over different subtask sets and are not directly comparable. Subtasks: common-/frequent-word extraction (CWE, FWE), single/multi-key/multi-query/multi-value needle retrieval (N-S, N-MK, N-MQ, N-MV), SQuAD-style QA, variable tracking (VT). Granite’s full-recompute CWE cell (0.003, below its own naïve-reuse score) is a model-level failure on that subtask rather than a reuse or scoring artifact.

| Method | CWE | FWE | N-S | N-MK | N-MQ | N-MV | QA | VT | Avg | N-S | N-MK | VT | QA | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *Granite-4.0-H-Tiny (Mamba-2)* | | | | | | | | | | | | | | |
| Full recompute | 0.003 | 0.963 | 1.000 | 0.930 | 0.960 | 0.760 | 0.670 | 0.314 | 0.700 | 1.000 | 0.650 | 0.498 | 0.340 | 0.622 |
| Naïve reuse | 0.192 | 0.897 | 0.110 | 0.230 | 0.263 | 0.212 | 0.240 | 0.134 | 0.285 | 0.010 | 0.010 | 0.018 | 0.120 | 0.040 |
| CacheBlend + EX | 0.002 | 0.020 | 0.000 | 0.000 | 0.000 | 0.000 | 0.220 | 0.000 | 0.030 | 0.000 | 0.000 | 0.000 | 0.170 | 0.043 |
| CacheBlend + LB | 0.052 | 0.547 | 0.970 | 0.220 | 0.297 | 0.318 | 0.460 | 0.140 | 0.375 | 0.960 | 0.270 | 0.036 | 0.410 | 0.419 |
| EPIC + EX | 0.040 | 0.183 | 0.030 | 0.070 | 0.100 | 0.090 | 0.320 | 0.044 | 0.110 | 0.010 | 0.000 | 0.004 | 0.260 | 0.069 |
| EPIC + LB | 0.129 | 0.913 | 0.900 | 0.670 | 0.820 | 0.542 | 0.550 | 0.240 | 0.596 | 1.000 | 0.730 | 0.214 | 0.580 | 0.631 |
| ProphetKV + EX | 0.021 | 0.133 | 0.930 | 0.370 | 0.510 | 0.320 | 0.370 | 0.238 | 0.362 | 0.030 | 0.000 | 0.030 | 0.250 | 0.077 |
| ProphetKV + LB | 0.027 | 0.810 | 1.000 | 0.720 | 0.848 | 0.745 | 0.510 | 0.320 | 0.622 | 1.000 | 0.520 | 0.306 | 0.600 | 0.607 |
| *OLMo-Hybrid-7B-Instruct (GDN)* | | | | | | | | | | | | | | |
| Full recompute | 0.869 | 0.850 | 1.000 | 0.990 | 0.990 | 0.983 | 0.750 | 0.394 | 0.853 | 1.000 | 0.990 | 0.234 | 0.770 | 0.749 |
| Naïve reuse | 0.316 | 0.903 | 0.810 | 0.540 | 0.260 | 0.168 | 0.410 | 0.302 | 0.464 | 0.020 | 0.140 | 0.074 | 0.210 | 0.111 |
| CacheBlend + EX | 0.374 | 0.937 | 0.980 | 0.420 | 0.302 | 0.175 | 0.490 | 0.122 | 0.475 | 0.760 | 0.190 | 0.254 | 0.330 | 0.384 |
| CacheBlend + LB | 0.331 | 0.933 | 0.980 | 0.430 | 0.300 | 0.172 | 0.460 | 0.140 | 0.468 | 0.750 | 0.160 | 0.274 | 0.290 | 0.368 |
| EPIC + EX | 0.537 | 0.913 | 1.000 | 0.700 | 0.767 | 0.388 | 0.660 | 0.232 | 0.650 | 1.000 | 0.590 | 0.252 | 0.470 | 0.578 |
| EPIC + LB | 0.533 | 0.900 | 1.000 | 0.710 | 0.760 | 0.378 | 0.660 | 0.266 | 0.651 | 1.000 | 0.610 | 0.272 | 0.460 | 0.586 |
| ProphetKV + EX | 0.616 | 0.873 | 1.000 | 0.940 | 0.970 | 0.940 | 0.580 | 0.382 | 0.788 | 1.000 | 0.730 | 0.428 | 0.540 | 0.674 |
| ProphetKV + LB | 0.600 | 0.877 | 1.000 | 0.900 | 0.968 | 0.950 | 0.580 | 0.430 | 0.788 | 1.000 | 0.750 | 0.420 | 0.540 | 0.677 |
| *Qwen3.6-27B (GDN)* | | | | | | | | | | | | | | |
| Full recompute | 0.998 | 0.997 | 1.000 | 1.000 | 1.000 | 1.000 | 0.870 | 1.000 | 0.983 | 1.000 | 1.000 | 1.000 | 0.920 | 0.980 |
| Naïve reuse | 0.079 | 0.993 | 0.990 | 0.470 | 0.370 | 0.302 | 0.710 | 0.100 | 0.502 | 0.950 | 0.390 | 0.204 | 0.580 | 0.531 |
| CacheBlend + EX | 0.807 | 0.993 | 0.980 | 0.660 | 0.708 | 0.318 | 0.670 | 0.294 | 0.679 | 0.980 | 0.380 | 0.218 | 0.700 | 0.570 |
| CacheBlend + LB | 0.811 | 0.993 | 0.980 | 0.660 | 0.688 | 0.320 | 0.680 | 0.266 | 0.675 | 0.980 | 0.370 | 0.226 | 0.690 | 0.567 |
| EPIC + EX | 0.945 | 1.000 | 0.970 | 0.680 | 0.782 | 0.403 | 0.830 | 0.306 | 0.740 | 0.990 | 0.610 | 0.270 | 0.830 | 0.675 |
| EPIC + LB | 0.961 | 1.000 | 0.970 | 0.680 | 0.765 | 0.415 | 0.830 | 0.280 | 0.738 | 0.990 | 0.610 | 0.268 | 0.840 | 0.677 |
| ProphetKV + EX | 0.719 | 0.983 | 0.990 | 0.860 | 0.873 | 0.660 | 0.580 | 0.918 | 0.823 | 0.950 | 0.690 | 0.978 | 0.700 | 0.829 |
| ProphetKV + LB | 0.696 | 0.977 | 0.990 | 0.880 | 0.885 | 0.645 | 0.600 | 0.922 | 0.824 | 0.950 | 0.690 | 0.978 | 0.700 | 0.829 |

Table 3: TTFT across models and context lengths at a matched recomputation ratio $r$=0.2, with the initial-state construction held side by side: LB = LinearKV and EX = exact composition. Each cell is TTFT in milliseconds (median over 4 documents × 3 repeats; p90 within 2%).

| Model | Ctx | Full | Naïve | CacheBlend LB | CacheBlend EX | EPIC LB | EPIC EX | ProphetKV LB | ProphetKV EX |
|---|---|---|---|---|---|---|---|---|---|
| Granite (Mamba-2) | 32K | 782 | 112 | **397** | 438 | **377** | 429 | **482** | 543 |
| | 16K | 429 | 102 | **261** | 291 | **258** | 287 | **367** | 399 |
| | 8K | 329 | 117 | **264** | 283 | **266** | 284 | **296** | 314 |
| OLMo (GDN) | 32K | 1129 | 44 | **520** | 593 | **518** | 595 | **571** | 649 |
| | 16K | 524 | 41 | **220** | 253 | **217** | 253 | **266** | 300 |
| | 8K | 248 | 43 | **116** | 136 | **116** | 134 | **161** | 179 |
| Qwen (GDN) | 32K | 3843 | 90 | **1810** | 1967 | **1827** | 1984 | **1955** | 2109 |
| | 16K | 1750 | 81 | **666** | 750 | **663** | 747 | **775** | 859 |
| | 8K | 841 | 90 | **342** | 396 | **343** | 395 | **419** | 457 |

Figure 4: Exact composition init vs. last-block init across recompute ratios (EPIC selector; Granite, OLMo).

### 4.3 EFFICIENCY: TTFT COMPARISON

Having shown that the last-block initial state matches or exceeds exact composition on quality, we turn to cost. Table 3 reports TTFT at $r=0.2$. Both initializers make reuse a clear win over full prefix recomputation: in every model, context, and selector, TTFT stays well below a full recompute—at 32K last-block needs only 0.46–0.62× full-recomputation TTFT and exact composition $\le 0.69\times$, and the benefit already holds at 8K. Hybrid PIC therefore pays off regardless of how the linear state is initialized.

Between the two, last-block is uniformly cheaper: it is faster than exact composition in *all* 27 measured pairs, by 5–17%: on GDN, exact composition must online-fold a dense per-chunk transition $T_{C_j}$, whereas last-block reads a single state and folds nothing. Last-block thus wins on *both* axes—the better end-to-end quality of Table 1 *and* the lower TTFT here—further confirming its advantage. Efficiency is single-request TTFT on an idle GPU; batched serving and host-to-device cache transfer are future work.

### 4.4 ABLATION STUDIES

Having shown that the last-block initial state wins on both quality (Table 1) and latency (Table 3), we now examine exact composition’s failure: more recompute does not fix it, and it tracks the multi-source construction rather than the architecture.

**A bad initializer cannot be rescued by more recompute.** We hold the selector, its positions, and the recomputation fixed, and vary *only* the linear-state initializer—exact composition versus last-block—across recompute budgets $r \in \{0.03, 0.05, 0.1, 0.2, 0.3, 0.4\}$ (Figure 4, EPIC selector). On Granite (Mamba-2), exact composition stays flat at 41–52% of full quality at *every* budget while last-block reaches 76–89%; the 35–40pp gap never closes, even at $r=0.4$. The initializer therefore sets a quality ceiling that added recompute cannot lift—a bad initial state is not bought back with more repair. This also locates the failure: because last-block, a *different* initializer, recovers most of full quality on the *same* model, exact’s collapse is a property of its multi-source construction, not a Mamba-2 reuse ceiling (on OLMo the two coincide at every budget). The same gap holds across selectors at $r=0.2$: on Granite, exact composition loses 0.055–0.125 Avg-F1 to the last-block initial state under CacheBlend, EPIC, and ProphetKV—largest under EPIC, whose cell drops from 0.270 to 0.145, i.e. from 86.8% to 46.6% of full quality—while on the two GDN models the paired gap stays within ±0.013 and changes sign. This asymmetry matches the depth-wise error diagnosis of Figure 3: on Mamba-2 the composition error compounds through depth, while on GDN it stays bounded.

Figure 5: End-to-end comparison of LinearKV and HYPIC. For fairness both use HYPIC’s seam selector; the only variable is the initializer—HYPIC’s exact composition vs. LinearKV’s last-block init.

**Comparison with a HYPIC-style seam selector.** Concurrent HYPIC pairs a *seam* selector—recomputing a fixed window around each chunk boundary—with exact composition. We compare LinearKV against HYPIC’s initializer under this shared seam selector, holding the seam positions fixed and changing only the linear-state initializer—HYPIC’s exact composition vs. LinearKV’s last block (Figure 5); to keep the initializer the sole variable, neither side adds HYPIC’s remaining pipeline stages (boundary-token exclusion, per-seam recomposition, causal-convolution warm-up). The main-table pattern survives intact. At a matched $\sim 20\%$ budget (Figure 5a), replacing exact composition with the last-block initializer lifts Granite from 47.6% to 67.8% of full recompute—a 20pp gain from the initializer alone—while OLMo and Qwen stay within 2pp. Sweeping the seam window on Granite (Figure 5b) shows the same separation at every budget, with no sign of closing. LinearKV’s last-block initializer therefore dominates HYPIC’s exact composition under the shared seam selector: it removes the Mamba-2 fragility and costs nothing on GDN.

## 5 RELATED WORK

**Position-independent caching for LLMs.** PIC reuses independently prefilled chunks regardless of prefix, recomputing a few tokens to restore cross-chunk context. For full-attention models, CacheBlend (Yao et al., 2025), EPIC (Hu et al., 2025), KVShare (Yang et al., 2025b), ProphetKV (Wang et al., 2026), KVLink (Yang et al., 2025c), PromptCache (Gim et al., 2024), CacheClip (Yang et al., 2025a), Cache-Craft (Agarwal et al., 2025), CacheSlide (Liu et al., 2026a), and MiniPIC (Ordonez & Parnell, 2026) vary the chunking, token-selection, repair, and engine-integration policies, while MEPIC (Wang et al., 2025) and $C^2$KV (Du et al., 2026) make the reused KV memory-efficient and composable. A parallel line adapts PIC to non-token-indexed representations: Irminsul (Ma et al., 2026) for multi-head latent attention, COMB (Zhao et al., 2026) via a retrained encoder, and concurrent HYPIC (Liu et al., 2026b) for hybrid LLMs via exact operator composition. LinearKV joins this line for the recurrent-state representation, training-free: it keeps the compile/link workflow and existing selectors unchanged, and its contribution begins where the token-indexed abstraction ends—how the same selected positions initialize and advance recurrent states to jointly repair a hybrid cache.

**SSM and hybrid-state caching.** Marconi (Pan et al., 2025), sparse prefix caching (Shirokikh & Nikolenko, 2026), and compiler-level SSD caching (Santoni & Thapar, 2026) reuse recurrent states only at exact prefix checkpoints, not under lossy assembly of independently prefilled segments. Recurrent-state error has been studied from an error-control view (Chung et al., 2026); we identify independent-prefill hidden-input mismatch as a concrete source.

**AI-infrastructure positioning.** Cache reuse instantiates the computation–memory leg of the computation–bandwidth–memory trade-off (Fan et al., 2026); the same lens motivates generative, task-oriented transmission when bandwidth binds (Chen et al., 2026). Hybrid LLMs are natural device–edge targets (An et al., 2026), where a principled quality–recompute dial beats an all-or-nothing cache.

## 6 CONCLUSION

We studied cross-request cache reuse for hybrid LLMs and showed that composing all $K$ cached states into the exact full-prefix state is input-conditional and architecture-fragile—harmful on the evaluated Mamba-2 model and unnecessary on two GDN models—because independently prefilled deep operators are built from context-mismatched hidden inputs. LinearKV instead keeps a single cached block as the initial state and turns any existing selector’s positions into an ordered recomputation stream that repairs recurrent states and FA KV jointly, raising Mamba-2 quality from 46.6% to 86.8% of full under a matched budget while avoiding exact composition’s 5–17% online overhead. The result holds across LongBench QA and RULER at 8K–32K.

## REFERENCES

- Shubham Agarwal, Sai Sundaresan, Subrata Mitra, Debabrata Mahapatra, Archit Gupta, Rounak Sharma, Nirmal Joshua Kapu, Tong Yu, and Shiv Saini. Cache-Craft: Managing chunk-caches for efficient retrieval-augmented generation. In *Proceedings of the ACM on Management of Data (SIGMOD)*, 2025. arXiv:2502.15734.

- Hongjun An, Wenhan Hu, Sida Huang, Siqi Huang, Ruanjun Li, Yuanzhi Liang, Jiawei Shao, Yiliang Song, Zihan Wang, Cheng Yuan, Chi Zhang, Hongyuan Zhang, Wenhao Zhuang, and Xuelong Li. AI flow: Perspectives, scenarios, and approaches. *Vicinagearth*, 2026. arXiv:2506.12479.

- Yushi Bai, Xin Lv, Jiajie Zhang, Hongchang Lyu, Jiankai Tang, Zhidian Huang, Zhengxiao Du, Xiao Liu, Aohan Zeng, Lei Hou, Yuxiao Dong, Jie Tang, and Juanzi Li. LongBench: A bilingual, multitask benchmark for long context understanding. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL)*, 2024. arXiv:2308.14508.

- Xiangyu Chen, Jixiang Luo, Yuankai Fan, Haibin Huang, Chi Zhang, and Xuelong Li. Generative transmission: Rethinking computation, bandwidth, and memory in communication, 2026.

- Jiwan Chung, Heechan Choi, and Seon Joo Kim. Rethinking state tracking in recurrent models through error control dynamics, 2026.

- Tri Dao and Albert Gu. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In *Proceedings of the 41st International Conference on Machine Learning (ICML)*, 2024. arXiv:2405.21060.

- Chuheng Du, Junyi Chen, Hanlin Tang, Kan Liu, Tao Lan, Lin Qu, Chaoyue Niu, Shengzhong Liu, Guihai Chen, and Fan Wu. C²KV: Compressed and composable KV cache reuse for efficient LLM inference, 2026. arXiv:2607.17715.

- Yuankai Fan, Qizhen Weng, and Xuelong Li. Computation-bandwidth-memory trade-offs: A unified paradigm for AI infrastructure, 2026.

- In Gim, Guojun Chen, Seung-Seob Lee, Nikhil Sarda, Anurag Khandelwal, and Lin Zhong. Prompt cache: Modular attention reuse for low-latency inference. In *Proceedings of Machine Learning and Systems (MLSys)*, volume 6, 2024.

- Granite Team, IBM. Granite 4.0 language models. https://huggingface.co/collections/ibm-granite/granite-40-language-models, 2025. IBM Research.

- Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Ginsburg. RULER: What’s the real context size of your long-context language models? In *Conference on Language Modeling (COLM)*, 2024. arXiv:2404.06654.

- Junhao Hu, Wenrui Huang, Weidong Wang, Haoyi Wang, Tiancheng Hu, Qin Zhang, Hao Feng, Xusheng Chen, Yizhou Shan, and Tao Xie. EPIC: Efficient position-independent caching for serving large language models. In *Proceedings of the 42nd International Conference on Machine Learning (ICML)*, 2025. arXiv:2410.15332.

- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In *Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP)*, 2023. arXiv:2309.06180.

- Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich K¨uttler, Mike Lewis, Wen-tau Yih, Tim Rockt¨aschel, Sebastian Riedel, and Douwe Kiela. Retrieval-augmented generation for knowledge-intensive NLP tasks. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2020. arXiv:2005.11401.

- Chin-Yew Lin. ROUGE: A package for automatic evaluation of summaries. In *Text Summarization Branches Out, ACL Workshop*, 2004.

- Yang Liu, Yunfei Gu, Liqiang Zhang, Chentao Wu, Guangtao Xue, Jie Li, Minyi Guo, Junhao Hu, and Jie Meng. CacheSlide: Unlocking cross position-aware KV cache reuse for accelerating LLM serving. In *Proceedings of the 24th USENIX Conference on File and Storage Technologies (FAST)*, pp. 83–99, 2026a.

- Yifei Liu, Juntong Wu, Yang Liu, Junhao Hu, Minghao Li, Xiaoxu Chen, and Weihang Chen. HYPIC: Accelerating hybrid-attention LLM serving with position-independent caching, 2026b.

- Bole Ma, Jan Eitzinger, and Harald K¨ostler. Irminsul: MLA-native position-independent caching for agentic LLM serving, 2026. arXiv:2605.05696.

- William Merrill, Yanhong Li, Tyler Romero, Anej Svete, Caia Costello, Pradeep Dasigi, Dirk Groeneveld, David Heineman, Bailey Kuehl, Nathan Lambert, Chuan Li, Kyle Lo, Saumya Malik, Benjamin Minixhofer, Jacob Morrison, Luca Soldaini, Pete Walsh, Noah A. Smith, Hannaneh Hajishirzi, and Ashish Sabharwal. Olmo Hybrid: From theory to practice. https://allenai.org/papers/olmo-hybrid, 2026. Allen Institute for AI.

- Nathan Ordonez and Thomas Parnell. MiniPIC: Flexible position-independent caching in <100 LOC, 2026. arXiv:2606.13126.

- Rui Pan, Zhuang Wang, Zhen Jia, Can Karakus, Luca Zancato, Tri Dao, Yida Wang, and Ravi Netravali. Marconi: Prefix caching for the era of hybrid LLMs. In *Proceedings of Machine Learning and Systems (MLSys)*, 2025. arXiv:2411.19379.

- Qwen Team. Qwen3.6. https://github.com/QwenLM/Qwen3.6, 2026. Alibaba Group.

- C. Santoni and Anmol Thapar. Compiler-first state space duality and portable $O(1)$ autoregressive caching for inference. *Transactions on Machine Learning Research*, 2026. arXiv:2603.09555.

- Mikhail Shirokikh and Sergey Nikolenko. Sparse prefix caching for hybrid and recurrent LLM serving, 2026.

- Qian Wang, Zahra Yousefijamarani, Morgan Lindsay Heisler, et al. MEPIC: Memory efficient position independent caching for LLM serving, 2025. arXiv:2512.16822.

- Shihao Wang, Jiahao Chen, Yanqi Pan, Hao Huang, Yichen Hao, Xiangyu Zou, Wen Xia, Wentao Zhang, Chongyang Qiu, and Pengfei Wang. ProphetKV: User-query-driven selective recomputation for efficient KV cache reuse in retrieval-augmented generation, 2026.

- Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, Pierric Cistac, Tim Rault, R´emi Louf, Morgan Funtowicz, Joe Davison, Sam Shleifer, Patrick von Platen, Clara Ma, Yacine Jernite, Julien Plu, Canwen Xu, Teven Le Scao, Sylvain Gugger, Mariama Drame, Quentin Lhoest, and Alexander M. Rush. Transformers: State-of-the-art natural language processing. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP): System Demonstrations*, 2020. arXiv:1910.03771.

- Bin Yang, Qiuyu Leng, Jun Zeng, and Zhenhua Wu. CacheClip: Accelerating RAG with effective KV cache reuse, 2025a. arXiv:2510.10129.

- Huan Yang, Renji Zhang, Mingzhe Huang, Weijun Wang, Yin Tang, Yuanchun Li, Yunxin Liu, and Deyu Zhang. KVShare: An LLM service system with efficient and effective multi-tenant KV cache reuse, 2025b.

- Jingbo Yang, Bairu Hou, Wei Wei, Yujia Bao, and Shiyu Chang. KVLink: Accelerating large language models via efficient KV cache reuse. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2025c. arXiv:2502.16002.

- Songlin Yang and Yu Zhang. FLA: A triton-based library for hardware-efficient implementations of linear attention mechanism. https://github.com/fla-org/flash-linear-attention, 2024.

- Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated delta networks: Improving Mamba2 with delta rule. In *The Thirteenth International Conference on Learning Representations (ICLR)*, 2025d. arXiv:2412.06464.

- Jiayi Yao, Hanchen Li, Yuhan Liu, Siddhant Ray, Yihua Cheng, Qizheng Zhang, Kuntai Du, Shan Lu, and Junchen Jiang. CacheBlend: Fast large language model serving for RAG with cached knowledge fusion. In *Proceedings of the Twentieth European Conference on Computer Systems (EuroSys)*, 2025. arXiv:2405.16444.

- Shiju Zhao, Junhao Hu, Jiaqi Zheng, and Guihai Chen. You need an encoder for native position-independent caching, 2026. arXiv:2602.01519.

- Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. SGLang: Efficient execution of structured language model programs. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024. arXiv:2312.07104.

## A SINGLE-SOURCE ABLATION: LAST BLOCK VS. RANDOM BLOCK

A natural worry is that our result hinges on the last block in particular—its recency, or its adjacency to the query—rather than on using a single source. It does not. We add a *random-block* control that initializes each recurrent layer from one *randomly chosen* matched chunk’s cached state (seeded; same selector, positions, and budget), and compare all three initializers at $r=0.2$ (Table 4). On Granite (Mamba-2) the random block tracks the last block—within 0.014 Avg-F1 at every selector—and both roughly double exact composition, so what matters is reading from a *single* cached source, not which source. On the two GDN models all three initializers agree within 0.02 Avg-F1, as expected where composition does not compound.

Two further controls delimit the effect: naïve reuse (Table 1)—last-block *without* recomputation—trails every recomputed single-source initializer, so recomputation is necessary; and the three selectors, choosing different positions, all clear naïve reuse, so the selected positions matter too. Last-block is therefore not a special trick but the natural zero-cost instance of single-source initialization—the most recent chunk, already cached, needing no extra selection—which is why we adopt it as the default.

Table 4: Single-block init (random vs. last-block) compared with exact composition. Granite (Mamba-2), Avg-F1 at $r$=0.2.

| Granite (Mamba-2) | exact | last-block | random-block |
|---|---|---|---|
| Avg-F1 @ *r*=0.2 | (multi-source) | (single) | (single) |
| CacheBlend | 0.063 | 0.118 | 0.129 |
| EPIC | 0.145 | 0.270 | 0.256 |
| ProphetKV | 0.125 | 0.205 | 0.214 |
