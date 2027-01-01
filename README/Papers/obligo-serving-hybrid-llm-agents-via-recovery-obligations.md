# Obligo: Serving Hybrid LLM Agents via Recovery Obligations

> **Paper metadata**
>
> - **Authors:** Shanfeng Huang, Zhou Fang, Song Xiao, Hai Du
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-18
> - **Identifier:** arXiv:2612.30793v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.30793v1)
> - **Ingest source:** `README/Papers/pdfs/obligo-serving-hybrid-llm-agents-via-recovery-obligations.pdf` ([PDF](https://arxiv.org/pdf/2612.30793))
> - **Source SHA-256:** `0da21b6e3b94ffc3be5a1c9d217e27abb01eeaa964af02f4473297b783f32d26`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads](./histate-hierarchical-prefix-cache-management-for-hybrid-llm-serving-in-agentic.md) — Compare the boundary required for an exact recurrent cache hit.
- [FrontierReplay: Split-Free Exact Prefix Caching for Hybrid Language Models](./frontierreplay-split-free-exact-prefix-caching-for-hybrid-language-models.md) — Compare the boundary required for an exact recurrent cache hit.
- [AutoCache: Agentic Search for LLM Prefix Cache Compression](./autocache-agentic-search-for-llm-prefix-cache-compression.md) — Compare reuse value with the cost of storing or restoring a prefix.
- [Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention](./cost-efficient-large-language-model-serving-for-multi-turn-conversations.md) — Compare reuse value with the cost of storing or restoring a prefix.
- **Papers:** [Tandem: Serving Hybrid Linear-Attention GUI Agents on Mobile NPUs](./tandem-serving-hybrid-linear-attention-gui-agents-on-mobile-npus.md) — cited in references (arXiv:2610.26660)
- **Papers:** [Just Let Linear States Forget the Distant Past: Prefix Caching via Suffix Replay for Hybrid LLMs](./just-let-linear-states-forget-the-distant-past-prefix-caching-via-suffix-replay-for.md) — cited in references (arXiv:2609.33477)
- **Papers:** [Sparse Prefix Caching for Hybrid and Recurrent LLM Serving](./sparse-prefix-caching-for-hybrid-and-recurrent-llm-serving.md) — cited in references (arXiv:2605.05219)

---

# Obligo: Serving Hybrid LLM Agents via Recovery Obligations

Shanfeng Huang <sup>1</sup> Zhou Fang <sup>1</sup> Song Xiao <sup>1</sup> Hai Du <sup>1</sup>

## Abstract

Serving multi-turn agents on hybrid language models requires both attention KV pages and a matching recurrent checkpoint to reuse a prefix. Physical cache occupancy can mislead admission control in two directions: eviction during tool waits frees pages that returning sessions will need again, while context edits can leave obsolete suffixes in memory. We present Obligo, which bases admission on each session’s recovery obligation—the pages needed to restore its retained prefix. A persistent ledger counts these pages even after eviction, while an asymmetric shield prioritizes returning turns with high prefix reuse and lets them reclaim otherwise protected pages. Obligo uses recent message ranks to predict where the next prompt will diverge; capturing a checkpoint before this boundary lets Obligo trim the suffix, reduce the obligation, and admit more sessions. On Qwen3.5 and Nemotron-H with tool waits, Obligo improves mean peak online goodput by 14–31% over FlashStates under the same admission policy. Under workload shifts, Obligo raises standard Session-SLO attainment by 11.8–29.3 percentage points over external systems and, without retuning, outperforms the best fixed concurrency limit on the same backend by 5.3 points under standard targets and 8.1 points under strict targets. On live $\tau^2$-Bench Retail tasks with rolling edits, fork capture cuts coupled recovery loss by 60% and wall time by 15% relative to tail-only checkpointing at comparable task rewards.

## 1. Introduction

Multi-turn agents repeatedly process long, overlapping contexts as they alternate between model inference and external tool calls (Yang et al., 2024; Wang et al., 2025). Efficient prefix reuse is therefore critical to reducing computation and latency. Hybrid language models such as Qwen3.5 (Qwen Team, 2026) and Nemotron-H (NVIDIA, 2025) reduce KV cache memory by interleaving a small number of full-attention (FA) layers with constant-state recurrent layers such as Gated DeltaNet (Yang et al., 2025) and Mamba-2 (Dao & Gu, 2024). This memory efficiency, however, comes with a stricter requirement for prefix reuse. Unlike attention-only models, hybrid models require both the FA KV pages covering a prefix and a matching recurrent checkpoint at its boundary (Figure 1a). Losing either can force recomputation of an otherwise reusable prefix. Simply storing more checkpoints is expensive: on Nemotron-H, a single recurrent checkpoint occupies as much memory as the attention KV cache for 9,184 tokens.

> 1Baidu Inc. Correspondence to: Shanfeng Huang <huangshanfeng@baidu.com>, Zhou Fang <fangzhou07@baidu.com>, Song Xiao <xiaosong@baidu.com>, Hai Du <duhai02@baidu.com>.
>
> _Preprint._

Existing approaches largely address checkpoint management and agent scheduling in isolation. Hybrid caches such as Marconi (Pan et al., 2025) and HiState (Pan et al., 2026) optimize state retention, and FlashStates (Li et al., 2026) groups each recurrent checkpoint with its supporting KV pages for cache admission and eviction. Agent schedulers such as CONCUR (Chen et al., 2026a) and ThunderAgent (Kang et al., 2026) determine how many sessions to serve concurrently. Even with a cache that manages complete recovery units, the scheduler must decide how much memory to budget for a session whose next request has yet to arrive.

Physical cache occupancy can misstate this demand in either direction (Figure 1b). Eviction during a tool wait frees pages that a session will need again upon return, potentially causing over-admission. Conversely, a context edit can leave an obsolete suffix in memory even when only the preceding prefix remains reusable. The pages needed to restore a session’s retained prefix define its *recovery obligation*; we call the discrepancy between this obligation and the pages in memory the *residency–obligation gap*.

**Eviction leaves a session’s recovery obligation intact. Trimming the retained prefix reduces it.** This distinction lets a serving system control concurrency by choosing how much state to retain per session. Turning this principle into a serving policy raises three challenges.

**First, eviction costs are amplified.** An attention-only model that loses its last KV page recomputes one block, whereas losing that same page (or any page of the tail recurrent checkpoint) can force a hybrid model to recompute the entire prefix if no earlier checkpoint survives (Figure 1a).

**Second, a higher cache hit rate does not guarantee better serving performance.** Restricting concurrency can preserve more cached state while delaying other sessions. On OpenHands with tool waits, Gateway Budgeter (Huang & Liu, 2026) achieves a higher prefix hit rate than Obligo (92.4% vs. 84.9%; §4.2) yet takes 54.7% longer to finish.

**Third, checkpoint placement errors have asymmetric costs.** A checkpoint placed before an edit boundary remains usable, requiring recomputation only of the intervening tokens. A checkpoint placed even one token beyond the boundary becomes unusable and, without an earlier checkpoint, can cost the entire shared prefix. Minimizing prediction error is therefore not equivalent to minimizing recovery cost.

We present Obligo, a tuning-free serving framework that records each session’s selected KV pages and recurrent checkpoints in a *dynamic obligation chain* (Figure 1c). A *persistent ledger* counts these obligations across tool waits so that evicting a waiting session’s pages does not by itself open capacity for new arrivals.

The ledger governs admission, yet returning turns still compete for physical pages. Because returning turns with substantial prefix reuse require far fewer new pages than low-reuse turns, Obligo prioritizes high-reuse turns and lets them reclaim pages that its *asymmetric shield* protects from low-reuse turns and new sessions. On Gated DeltaNet backends, Obligo further predicts edit boundaries from a quantile of recent message ranks; this *safe-side fork capture* favors earlier checkpoint positions and, once recurring edits are confirmed, trims the chain to an interior checkpoint to immediately lower the session’s admission charge.

We evaluate Obligo on Qwen3.5 and Nemotron-H with a single admission configuration. Across three workloads with tool waits, Obligo reduces makespan by 3.5–18.2% relative to the fastest external baseline on each workload. When workloads shift on a single server, tightening latency targets changes the best fixed limit from 20 sessions to 12, whereas Obligo leads at both targets without retuning. On live $\tau^2$-Bench tasks, Obligo achieves the lowest p95 call latency on both Airline and Retail, cutting Retail p95 latency by 22.3–35.0% relative to external baselines.

We make three contributions:

1. **From cache residency to recovery obligations.** We show how discounting waiting sessions and overlooking recurrent checkpoint costs compound memory pressure. Obligo uses the same obligation chain to budget for returning sessions and identify the resident pages to protect.

2. **Cost-aware fork capture and trimming.** We derive when moving a checkpoint earlier reduces expected recomputation and develop a causal quantile predictor for edit boundaries. By preserving a recovery point before the next edit, fork capture lets Obligo shorten the retained prefix and admit more sessions.

3. **State retention as concurrency control.** We show that the same serving policy can improve performance by adjusting concurrency in opposite directions. On OpenHands, Obligo curbs excess concurrency and cuts makespan by 26.9%. On SWE-agent, selective trimming increases uncached prefill by 3.6% but raises mean live concurrency by 40.1% and cuts makespan by 15.2%.

_Figure 1._ **Physical cache residency misstates future recovery demand in hybrid agent serving. (a)** Losing one tail page in an attention-only cache costs one block, whereas the same eviction in a hybrid model strands all surviving KV pages and the tail checkpoint when no earlier checkpoint exists, forcing full-prefix recomputation. **(b)** Tool-wait evictions lower residency while obligations persist, triggering over-admission; context edits leave cached obsolete suffixes while tail-only checkpoints fail to recover shared prefixes without a safe-side checkpoint before the edit. **(c)** Obligo governs session admission, warm/cold page protection, and suffix trimming around each session’s dynamic obligation chain.

## 2. The Cost of Prefix Reuse in Hybrid LLMs

### 2.1. Decomposing Prefix Recovery Loss

How many tokens must a hybrid model recompute even when their KV pages remain in cache? We answer this question by comparing three prefix lengths at admission.

**From prefix overlap to exact reuse.** For turn $t$ of session $s$, let $d_{s,t}$ be the length of the longest prefix that prompt $x_{s,t}$ shares with any earlier prompt, including prompts from other sessions. We measure overlap at the cache’s matching granularity (§4.1). Within this overlap, let $f_{s,t}$ be the length of the longest prefix for which all full-attention (FA) KV pages are resident.

An attention-only model can reuse all $f_{s,t}$ tokens; a hybrid model additionally requires a complete recurrent checkpoint at $p \le f_{s,t}$. Let $C$ denote resident pages and $R_{s,t}(p)$ the checkpoint pages matching the first $p$ tokens of $x_{s,t}$ (from any session), with $R_{s,t}(0) = \emptyset$. The longest reusable prefix is

$$h_{s,t} = \max\left\{0 \le p \le f_{s,t} \mid R_{s,t}(p) \subseteq C\right\}, \tag{1}$$

recomputing $f_{s,t} - h_{s,t}$ tokens whose KV pages are resident.

**Two sources of recovery loss.** We sum each length over the same set of turns and normalize by the total number of prompt tokens,

$$(H_{\mathrm{pot}}, H_{\mathrm{KV}}, H_{\mathrm{hyb}}) = \frac{\sum_{s,t}(d_{s,t}, f_{s,t}, h_{s,t})}{\sum_{s,t} |x_{s,t}|}.$$

These fractions measure potential reuse, resident KV coverage, and realized hybrid reuse, respectively. Since $h_{s,t} \le f_{s,t} \le d_{s,t}$, total prefix recovery loss decomposes into two nonnegative terms,

$$H_{\mathrm{pot}} - H_{\mathrm{hyb}} = \underbrace{(H_{\mathrm{pot}} - H_{\mathrm{KV}})}_{G_{\mathrm{KV}}} + \underbrace{(H_{\mathrm{KV}} - H_{\mathrm{hyb}})}_{G_{\mathrm{ckpt}}}. \tag{2}$$

The *KV residency gap* $G_{\mathrm{KV}}$ measures the loss due to incomplete KV coverage. The *coupled recovery loss* $G_{\mathrm{ckpt}}$ measures the additional loss incurred when a matching recurrent checkpoint is unavailable despite the presence of the corresponding KV pages. This checkpoint may never have been saved or may have been evicted. For attention-only models, $H_{\mathrm{hyb}} = H_{\mathrm{KV}}$ and $G_{\mathrm{ckpt}} = 0$.

Similar total losses can mask different bottlenecks. In two Qwen3.5-4B workloads with tool waits, realized reuse falls about 44 percentage points short of potential reuse. On OpenHands with ThunderAgent, incomplete KV coverage accounts for nearly all of this loss (Table 2). On SWE-agent with tail-only checkpointing, missing checkpoints account for 23.6 points, over half the loss (Table 3, Seed 96).

### 2.2. Checkpoint Retention and Session Concurrency

How much memory should a session reserve for future reuse? An additional checkpoint can save recomputation on the next turn, but it leaves less memory for other sessions.

**A shared memory budget.** Full-attention and recurrent layers share a pool of $B_{\mathrm{pool}}$ equal-sized pages (Kwon et al., 2023). Each KV page stores the states of $B$ tokens. A checkpoint across all recurrent layers occupies $g$ pages, the same space as the KV states of $gB$ tokens (Table 1).

Consider one prefix chain per session, with no shared pages across sessions. Let $K_s$ denote the set of checkpoint offsets selected for retention by session $s$. All checkpoints along the same prefix chain share the underlying KV pages. The KV footprint therefore depends on the retained prefix length $\ell_s = \max(\{0\} \cup K_s)$, while the recurrent state footprint depends on the number of checkpoints $K_s = |K_s|$. We define the session’s *recovery obligation*, measured in pages, as

$$w_s = \underbrace{\left\lceil \frac{\ell_s}{B} \right\rceil}_{\text{KV pages}} + \underbrace{gK_s}_{\text{Checkpoint pages}}.$$

Eviction alone leaves this obligation unchanged. For fixed $\ell_s$ and $K_s$, checkpoint placement can substantially affect prefix reuse without changing memory demand. Trimming, in contrast, reduces the obligation by shortening the retained prefix and removing checkpoints. Under a shared memory budget, we jointly optimize session admission and checkpoint retention:

$$\max_{\mathcal{L}, \{K_s\}} \mathrm{Goodput}\left(\mathcal{L}, \{K_s\}\right) \quad \text{s.t.} \quad \sum_{s \in \mathcal{L}} w_s \le B_{\mathrm{pool}}. \tag{3}$$

Equation (3) describes the budget for retaining all selected state. In practice, the system must choose what to retain before it knows when a session will return or how its prompt will change.

**Placement and eviction.** Equation (2) identifies which state is missing at admission; to guide retention and protection, we next separate losses due to checkpoint placement from those due to eviction. Let $d$ denote the overlap between two consecutive prompts in one session, restricting reuse to the earlier prompt’s chain. If all selected state survives, the model can reuse $a = a_K(d) = \max(\{0\} \cup \{p \in K : p \le d\})$ tokens. Let $h$ denote the length actually reused from these selected states. Since $h \le a \le d$, the expected number of shared tokens recomputed per turn is

$$E[d - h] = \underbrace{E[d - a]}_{R_{\mathrm{place}}} + \underbrace{E[a - h]}_{R_{\mathrm{ev}}}. \tag{4}$$

Here $R_{\mathrm{place}}$ measures the cost of the selected offsets, including any deliberate trimming. Evicting a checkpoint while its KV pages remain can contribute to $G_{\mathrm{ckpt}}$ in (2) and to $R_{\mathrm{ev}}$ in (4).

**Proposition 1** (Memory Pressure and Recovery Cost). *Consider independent sessions, each retaining $M$ full KV pages and $K \ge 1$ recurrent checkpoints, including a tail checkpoint at $c = MB$. (i) **Eviction.** Suppose $d \ge c$ and the chain is fully resident. Losing either the final KV page or any page of the tail checkpoint invalidates reuse at $c$. The model must recompute at least the distance $\Delta_p$ to the preceding checkpoint, or to the start if none remains. With a single checkpoint ($K = 1$), this requires recomputing all $MB$ tokens, $M$ times the cost of evicting the final KV page in an attention-only model. (ii) **Admission.** Each session requires $w = M + gK$ pages, allowing at most $\lfloor B_{\mathrm{pool}}/w \rfloor$ complete chains to coexist. Suppose a controller estimates the footprint of an active session as $\hat{w} > 0$ pages and discounts waiting sessions by assigning them a relative weight $\bar{\delta} \in [0, 1]$. Let $\alpha$ denote the fraction of waiting sessions, with $\alpha(1 - \bar{\delta}) < 1$. Under a continuous approximation, filling the admission budget $\theta B_{\mathrm{pool}}$ ($0 < \theta \le 1$) yields a demand-to-capacity ratio of*

$$\rho = \frac{\theta}{1 - \alpha(1 - \bar{\delta})} \cdot \frac{M + gK}{\hat{w}}. \tag{5}$$

*The selected states exceed the available memory whenever $\rho > 1$. (iii) **Trimming.** Suppose the policy selects only an interior checkpoint $p$ and the tail $c$, with $0 < p < c$. Trimming to $p$ reduces the obligation by $M - \lceil p/B \rceil + g$ pages. The increase in placement loss on the next turn is $a_{\{p,c\}}(d) - a_{\{p\}}(d) = (c - p)\mathbf{1}_{\{d \ge c\}}$. Taking conditional expectations gives $\Delta R_{\mathrm{trim}} = (c - p)\Pr(d \ge c \mid p, c)$.*

Equation (5) reveals two sources of oversubscription. Discounting waiting sessions increases memory pressure even when footprint estimates are accurate. At $\theta = 0.85$, a controller that ignores waiting sessions exceeds capacity once their fraction surpasses 15%. A token-based controller that additionally overlooks recurrent states ($\hat{w} = M$) amplifies this pressure by a further factor of $1 + gK/M$. Together with the recomputation amplification in part (i), these effects explain why hybrid serving can be particularly sensitive to over-admission. Adding evenly spaced checkpoints shortens the fallback distance but leaves room for fewer chains. Appendix A proves the proposition, bounds expected placement loss, and extends the analysis to time-decayed accounting (§4.2).

Keeping the tail costs memory throughout the wait and saves work only if the next prompt matches through $c$, whereas an interior checkpoint before an edit preserves shared-prefix reuse (§3.3).

## 3. Obligo: Obligation-Driven Serving

Obligo represents each session’s recovery obligation as a *dynamic obligation chain* $C_s$ of KV pages and complete recurrent checkpoints selected at turn completion (Figure 1c). Its size determines the session’s admission charge across tool waits (§3.1), its resident pages guide protection during scheduling (§3.2), and selective trimming shortens $C_s$ after recurring context edits (§3.3).

### 3.1. Persistent Admission Ledger

Occupancy-based controllers treat pages evicted during tool waits as free admission capacity, triggering a feedback loop of over-admission and cascading evictions. To address both sources of underestimation in (5), Obligo charges for both KV and checkpoint pages and gives waiting chains full weight until they return or expire within horizon $\tau$ (the empirical 80th percentile of recent inter-turn gaps, clipped to [2, 60] s; Appendix A.2).

Let $\mathcal{L}$ denote the set of tracked sessions that are running, queued, or waiting within $\tau$. Each session $s \in \mathcal{L}$ contributes a budgeted obligation

$$\hat{w}_s = \begin{cases} |C_s| & \text{if } s \text{ is waiting within } \tau, \\ \lceil L_s/B \rceil + 2g & \text{if } s \text{ is running or queued}, \end{cases}$$

where $L_s$ is the current token count of session $s$ and $2g$ budgets for up to two checkpoints. While $s$ waits within $\tau$, $|C_s|$ remains fixed even if some of its pages are evicted. Summing over tracked sessions defines the persistent ledger

$$W_{\mathrm{door}} = \sum_{s \in \mathcal{L}} \hat{w}_s + n_{\mathrm{tip}}, \tag{6}$$

where $n_{\mathrm{tip}}$ counts additional resident pages protected on earlier prompt branches (Appendix A.2). A new session $r$ enters $\mathcal{L}$ only upon admission; to leave headroom for suffix growth, we charge its full prompt, including shared tokens, at $w_{\mathrm{new}}(r) = \lceil L_r/B \rceil + 2g$. Normal admission requires $W_{\mathrm{door}} + w_{\mathrm{new}}(r) \le \theta_d B_{\mathrm{pool}}$ together with the step-level checks below. The allocator can therefore reclaim a waiting session’s physical pages for active requests without reducing that session’s budgeted obligation $\hat{w}_s$ (Appendix A).

### 3.2. Asymmetric Page Protection

Accounting for future demand prevents over-admission, yet a returning turn can still displace another waiting session’s cached state. Classify a returning turn as *warm* if its intact cached prefix at arrival covers at least half of its prompt, and *cold* otherwise. Protecting every waiting chain equally carries an opportunity cost, because it can delay a returning turn that requires only a few additional pages. On OpenHands with tool waits, covering the uncached suffix and one checkpoint takes a median of 5 pages for warm turns and 32 for cold turns (Table 5). We therefore allow warm turns to reclaim softly protected pages within the execution budget, while requiring cold turns and new sessions to preserve them.

At each step, $D_{\mathrm{exec}}$ counts running and pinned pages, protected queued arrival hits and branch tips, newly released chains (up to 2 s), and pending prefill. On Gated DeltaNet (GDN), $n_{\mathrm{soft}}$ counts additional resident pages of chains waiting in (2 s, $\tau$]; these pages remain eligible for eviction behind unprotected free pages.

Starting from $D = D_{\mathrm{exec}}$, Algorithm 1 accumulates each admitted request’s incremental demand $\Delta(r)$ (its uncached KV pages not yet in $D_{\mathrm{exec}}$ plus one $g$-page checkpoint), explicitly budgeting known recovery obligations while reserving headroom for uncertain tool outputs and token generation. New sessions must satisfy both the persistent ledger budget ($\theta_d = 0.85$ on $W_{\mathrm{door}}$) and a stricter execution and mean-growth limit ($\theta_a = 0.75$ on $D$, including projected commitment $(n+1)\hat{m}$). Returning turns may use a larger execution budget ($\theta_p = 0.93$ on $D$), leaving headroom for subsequent decoding. For a warm turn, we check only $D + \Delta(r) \le \theta_p B_{\mathrm{pool}}$. Cold turns and new sessions must also satisfy

$$D + n_{\mathrm{soft}} + \Delta(r) \le B_{\mathrm{pool}}. \tag{7}$$

Holding the initial soft-protected count $S_0 = n_{\mathrm{soft}}$ fixed throughout a scheduling pass guarantees that once admitted warm turns displace a protected page, no subsequent cold turn or new session can pass (7) in that pass (Proposition 2, with liveness bypasses in Appendix A.2).

### 3.3. Checkpoint Placement and Trimming

An edit before the turn-$t$ tail $c_t$ prevents reuse of that checkpoint (Figure 1b). Obligo decides where to save an interior checkpoint during prefill and whether to retain the tail at turn completion.

**Asymmetric placement loss.** Consider consecutive prompts in one session with overlap $d < c_t$. With one interior checkpoint $p$ and no eviction, the placement loss from (4) is discontinuous:

$$d - a_{\{p,c_t\}}(d) = \begin{cases} d - p & \text{if } p \le d, \\ d & \text{if } p > d. \end{cases} \tag{8}$$

Moving to an earlier offset $0 < p' < p$ gains $p'$ tokens if $p' \le d < p$, loses $p - p'$ tokens if $d \ge p$, and has no effect if $d < p'$. For fixed candidates, moving earlier lowers expected placement loss exactly when

$$p' \Pr(p' \le d < p) > (p - p') \Pr(d \ge p), \tag{9}$$

```
Algorithm 1 Normal-Step Admission Pass
input Requests ordered by session start within each class,
      (θa, θd, θp) = (0.75, 0.85, 0.93)
1: D ← Dexec, S0 ← nsoft, W ← Wdoor, n ← |L|
2: A ← ∅, held ← false
3: for class Q in (Qwarm, Qcold) do
4:   for each r in Q do
5:     if D + ∆(r) > θpBpool or (r is cold and D + S0 +
       ∆(r) > Bpool) then
6:       held ← true; break this class
7:     end if
8:     A ← A ∪ {r}, D ← D + ∆(r)
9:   end for
10: end for
11: if held then return A
12: for each new session r in Qdoor do
13:   m̂ ← D/n if n > 0, else 0
14:   if W + wnew(r) > θdBpool or D + S0 + ∆(r) > Bpool
      then break
15:   if max{D + ∆(r), (n + 1) m̂} > θaBpool then break
16:   A ← A ∪ {r}, D ← D + ∆(r), W ← W + wnew(r),
      n ← n + 1
17: end for
18: return eligible requests A to the engine scheduler
```

where probabilities condition on the observed history and $d < c_t$ (Appendix A). A long prefix $p'$ can justify moving a short distance $p - p'$ earlier even when edits between the two candidates have modest probability.

**Predicting the next edit.** We number messages backward from the last message at rank zero. For each edit, Obligo records the rank of the first affected message in the previous prompt and predicts the next edit rank using the empirical $q$-quantile of the last eight observed edit ranks, $\hat{k} = \lceil Q_q(\mathrm{editRanks}) \rceil$ ($q \in [0.5, 1]$; Algorithm 2). When observed edit ranks are constant, all quantiles select the same checkpoint location. Under variable edit windows, (9) favors larger $q$, selecting earlier checkpoints to reduce the risk of overshooting the next fork.

**Selective suffix trimming.** Obligo trims a chain only when edits exceed half of recent transitions and the last evaluated prediction fell on the safe side, leaving chains intact on append-only or irregular traces (Proposition 1(iii)). Trimming shortens $C_s$ to the deepest complete checkpoint $p^\star \le \hat{p}_{\mathrm{div}}$ without invalidating the excluded pages’ cached hashes: the ledger immediately drops $|C_s| - |C_s^{\mathrm{trim}}|$ pages and releases protection on the suffix, leaving those pages available for opportunistic reuse until reclaimed. If the next prompt matches through $p^\star$ and its prefix and checkpoint remain resident, reuse reaches at least $p^\star$, adding at most $\min(d, c_t) - p^\star$ prefill tokens over the untrimmed chain (Proposition 3, Appendix A).

```
Algorithm 2 Causal Quantile Placement and Selective Trimming
input Prompt xt, message starts Mt, grid unit U, quantile q ∈ [0.5, 1]
1: Maintain last eight edit ranks editRanks, eight transition
   flags editHist, and check lastValid (initially false)
2: if a previous prompt xt−1 exists then
3:   dprev ← LCP(xt−1, xt), isEdit ← (dprev < |xt−1| − 8)
4:   Append isEdit to editHist
5:   if isEdit then append |{m ∈ Mt−1 : m > dprev}| to editRanks
6:   if pprev > 0 then lastValid ← (isEdit ∧ pprev ≤ dprev)
7: end if
8: p̂div ← 0
9: if editRanks ≠ ∅ and |Mt| > 0 then
10:  k̂ ← ⌈Qq(editRanks)⌉, j ← |Mt| − 1 − k̂
11:  if j ≥ 0 then set p̂div ← U⌊(Mt[j] + 1)/U⌋ if strictly
     inside (0, ct)
12: end if
13: Store (xt, Mt) and pprev ← p̂div for the next turn
14: During prefill: export checkpoints at ct and at p̂div (if p̂div > 0)
15: if turn completes with p̂div > 0, lastValid, and > 50% edits in editHist then
16:   P ← {p ∈ complete(Cs) : p ≤ p̂div}
17:   if P ≠ ∅ then shorten Cs through p⋆ = max P
18: end if
```

_Table 1._ Checkpoint export and waiting-state protection across hybrid backends sharing Obligo’s admission layer.

| | **Qwen3.5** | **Nemotron-H** |
|---|---|---|
| | 4B / 9B / 27B (GDN) | 9B (Mamba-2) |
| Tokens per KV page $B$ | 528–784 | 1,312 |
| Pages per checkpoint $g$ | 3–4 | 7 (143 MB) |
| Page pool $B_{\mathrm{pool}}$ | 1,277–1,837 | 1,460 |
| Checkpoint locations | Interior and tail | Chunk end only |
| Suffix trimming | Selective (post-fork) | Not supported |
| Protection during waits | Soft ($n_{\mathrm{soft}}$) after 2 s | Releasable pins |

### 3.4. Backend Support and Overhead

Obligo applies the same admission rules across Gated DeltaNet (GDN) and Mamba-2 (Table 1). On GDN (Qwen3.5), a fused Triton kernel exports interior and tail checkpoints without splitting prefill chunks, supporting selective post-fork trimming and soft waiting protection ($n_{\mathrm{soft}}$); our Mamba-2 backend (Nemotron-H 9B, 143 MB per checkpoint) retains chunk-end checkpoints with releasable pins, and both backends suppress optional states under memory pressure (Appendix A.2). Checkpoint reuse matches uncached top-1 predictions at 99.5–99.6% of teacher-forced positions (Appendix G), and ledger passes average 0.21–0.40 ms (< 0.8% of wall time).

## 4. Experiments

### 4.1. Experimental Setup

**Models and hardware.** We evaluate Qwen3.5-4B, 9B, and 27B and Nemotron-H 9B on NVIDIA A800-80GB GPUs using vLLM 0.31 (16-token hash grid, FP32 recurrent states). Qwen3.5-27B runs with two-way tensor parallelism, and the other models use one GPU per replica (Table 1; memory settings in Appendix A.3).

**Workloads.** We replay five trace families with tool-wait durations from CacheWise (Tiwari et al., 2026): append-only OpenHands, SWE-agent (87.6% fixed-window context edits), OpenHands Token-Budget Mask (variable-rank edits under a 3K-token budget), a 1:1 OpenHands/SWE-agent Mix, and SWE-Summary, plus an uninterrupted single-server 3-phase shift (SWE-agent → OpenHands → SWE-agent). For live autoregressive execution, we run $\tau^2$-Bench (Barrès et al., 2025) on Qwen3.5-9B across Airline, Retail, and rolling-masked Retail.

**Baselines and controls.** Main comparisons share the same vLLM engine, checkpoint export, and queued-hit protection (Appendix A.3). We compare against **TTL pinning** ($C = 36$, plus uncapped on live tasks and Appendix F), **ThunderAgent** (Kang et al., 2026), **Gateway Budgeter** (Huang & Liu, 2026), **CONCUR** (Chen et al., 2026a), and **FlashStates** (Li et al., 2026) (paired with $C = 36$, Gateway Budgeter, CONCUR, and Refault-AIMD). Two controls isolate each layer: pairing FlashStates with **Obligo admission**, and running the Obligo backend under fixed limits $C$ (4–72) and a **tuned static window** (36 sessions plus a working-set check, within 3.8% of per-setting static optima on development sweeps).

**Reporting protocol and metrics.** Obligo’s thresholds (Algorithm 1; Table 6) were set once on Qwen3.5-4B (Seed 75) and held fixed across all models and workloads. Unless noted otherwise, trace-replay results average three held-out seeds (Seeds 96–98; Appendices C and D), measuring prefix reuse once per turn at first admission alongside batch *makespan*, *uncached prefill*, tracked *live* sessions, and $(G_{\mathrm{KV}}, G_{\mathrm{ckpt}})$ in (2). Online Poisson runs at rate $r$ count a session as meeting the standard *Session-SLO* if it finishes with first-turn TTFT $T_1 \le 120$ s (including admission queueing) and $\ge 95\%$ of follow-ups $\le 10$ s (60 s and 5 s under the strict SLO); *peak goodput* averages per-seed maxima $\max_r r \cdot \mathrm{Att}(r)$.

### 4.2. Closed-Loop Performance

**Performance under tool waits.** Obligo outperforms every external baseline across all three tool-wait workloads in Table 2, reducing makespan by 3.5–18.2% below each workload’s fastest external system and up to 37.8% overall. Competing controllers fail at opposite extremes: on OpenHands, Gateway Budgeter restricts concurrency to preserve 92.4% reuse ($G_{\mathrm{KV}} = 3.2$ pp) yet takes 54.7% longer than Obligo, whereas ThunderAgent discounts waiting sessions and loses $G_{\mathrm{KV}} = 30.6$–46.4 pp (+22.3–46.1% slower). Reactive controllers paired with FlashStates (CONCUR and six Refault-AIMD settings) likewise over-admit or oscillate under tool waits (+18.9% to 4.9× slower; Appendix C).

_Table 2._ **With tool waits, Obligo outperforms every external baseline on all three workloads, reducing makespan by up to 18.2% over each workload’s fastest external baseline (and up to 37.8% overall).** Mix uses Nemotron-H 9B and the other workloads use Qwen3.5-4B. Time is batch makespan in seconds; bold marks the shortest time per workload. Hit rates are percentages, with $(G_{\mathrm{KV}}, G_{\mathrm{ckpt}})$ in percentage points relative to potential reuse $H_{\mathrm{pot}}$ (§2.1).

| System | OpenHands, waits ($H_{\mathrm{pot}} = 95.6\%$) Time ↓ | $H_{\mathrm{hyb}}$ (gaps) | SWE-agent, waits ($H_{\mathrm{pot}} = 64.7\%$) Time ↓ | $H_{\mathrm{hyb}}$ (gaps) | Mix, waits ($H_{\mathrm{pot}} = 81.9\%$) Time ↓ | $H_{\mathrm{hyb}}$ (gaps) | OpenHands, no waits ($H_{\mathrm{pot}} = 95.6\%$) Time ↓ | $H_{\mathrm{hyb}}$ (gaps) |
|---|---|---|---|---|---|---|---|---|
| **External baselines** | | | | | | | | |
| TTL pinning ($C = 36$) | 4,165 | 54.9 (40.7, 0.0) | 4,140 | 47.2 (17.3, 0.2) | 6,484 | 50.3 (29.1, 2.5) | 1,540 | 83.3 (12.0, 0.3) |
| ThunderAgent | 3,648 | 52.1 (43.5, 0.0) | 4,649 | 34.0 (30.6, 0.1) | 7,722 | 33.8 (46.4, 1.6) | 996 | 93.2 (2.2, 0.2) |
| Gateway Budgeter | 4,614 | 92.4 (3.2, 0.1) | 5,111 | 55.9 (8.6, 0.2) | 5,473 | 63.7 (15.9, 2.3) | 1,120 | 93.8 (1.7, 0.1) |
| FlashStates ($C = 36$) | 4,698 | 49.3 (46.2, 0.0) | 4,598 | 40.2 (24.3, 0.2) | 7,162 | 39.5 (39.3, 3.1) | 2,224 | 70.8 (24.7, 0.1) |
| FlashStates + Gateway Budgeter | 4,794 | 69.4 (25.6, 0.6) | 5,537 | 22.7 (29.4, 12.6) | 6,753 | 44.5 (33.7, 3.7) | 1,152 | 93.2 (2.4, 0.0) |
| FlashStates + CONCUR | 4,718 | 49.4 (46.2, 0.0) | 5,126 | 35.6 (28.8, 0.2) | 6,282 | 54.9 (23.9, 3.0) | 991 | 95.5 (0.1, 0.0) |
| **Obligo and component controls** | | | | | | | | |
| FlashStates + Obligo admission | 3,601 | 77.0 (15.8, 2.8) | 4,649 | 48.5 (14.0, 2.1) | 5,245 | 66.9 (10.6, 4.4) | 1,217 | 94.9 (0.6, 0.1) |
| Obligo (tuned static window) | 3,015 | 83.6 (11.8, 0.2) | 3,941 | 53.0 (11.2, 0.4) | **5,143** | 68.4 (9.0, 4.5) | **942** | 95.2 (0.3, 0.1) |
| **Obligo** | **2,983** | 84.9 (10.6, 0.2) | **3,783** | 54.2 (10.1, 0.4) | 5,284 | 62.1 (11.8, 7.9) | 1,004 | 95.6 (0.0, 0.0) |

$C$ limits in-flight sessions (including sessions waiting on tools). With tool waits, both $C = 36$ baselines adapt the pin duration to the 80th percentile of recent return intervals. The tuned 36-session window adds a working-set check.

**Admission and cache attribution.** Without retuning, Obligo beats the tuned static window on OpenHands with waits (−1.1%) and SWE-agent (−4.0%) while staying within 2.7–6.6% on Mix and no-wait OpenHands (and exceeding it in online 27B goodput; Table 15). Makespan remains flat across $\theta_d \in [0.75, 0.90]$, whereas the best fixed limit shifts from $C = 8$ with waits to $C = 24$ without waits and still trails Obligo by 2.6–6.9% (Figure 2c). On FlashStates, switching from $C = 36$ to Obligo admission cuts makespan by 23.4% on OpenHands with waits and 26.8% on Mix (8.0% on SWE-agent with trimming; Table 12); holding Obligo admission fixed, Obligo’s GDN backend reduces makespan by a further 10.5–17.5% (with trimming on both SWE-agent backends; Tables 3 and 11). Without host DRAM, the GPU-only tuned window also beats 48 GiB host KV offloading by 5.4–14.6% and runs 4.1–4.4× faster than Marconi eviction and SGLang (Appendix F).

**Checkpoint size and wait duration.** Scaling tool waits by $\gamma \in [0, 1]$ and effective checkpoint size $g_{\mathrm{eff}} \in \{3, 6, 9, 12\}$ on Qwen3.5-4B directly tests Proposition 1 (Figure 2a–b). At $\gamma = 0.25$, tripling checkpoint size from 3 to 9 pages raises ThunderAgent’s makespan by 89.5% versus 7.1% for Obligo (151.3% slower at $g_{\mathrm{eff}} = 9$), and Eq. (5)’s pressure $\rho_{\mathrm{TA}}(g_{\mathrm{eff}}, \gamma)$ tracks both refault rate and makespan across all 14 settings without fitting ($r_s = 0.92$; Appendix A). Under identical tool waits, ThunderAgent sustains a 95.1% hit rate on attention-only Qwen3-4B ($g = 0$) versus 52.1% on hybrid Qwen3.5-4B ($g = 3$; Appendix C.2).

_Table 3._ **Obligo adjusts concurrency in opposite directions across tool-wait and context-edit regimes.** Qwen3.5-4B with tool waits. Live is mean tracked sessions; Teardowns count discarded waiting chains; Prefill is uncached prompt tokens in millions; gaps are in percentage points.

| Variant | Live | Teardowns | Prefill | $G_{\mathrm{KV}}$ | $G_{\mathrm{ckpt}}$ | Time (s) |
|---|---|---|---|---|---|---|
| *A. OpenHands, cumulative admission and protection* | | | | | | |
| Execution budget only | 106.7 | 1,604 | 48.9 | 37.1 | 0.4 | 4,079 |
| + Persistent ledger | 53.6 | 592 | 29.7 | 20.8 | 0.3 | 3,498 |
| + Warm-first priority | 50.4 | 0 | 27.2 | 18.7 | 0.2 | 3,381 |
| + Asymmetric shield (**Obligo**) | 41.0 | 0 | 17.6 | 10.6 | 0.2 | **2,983** |
| *B. SWE-agent, checkpoint placement and trimming* | | | | | | |
| Tail checkpoint only<sup>†</sup> | 55.0 | 0 | 69.9 | 20.5 | 23.6 | 4,738 |
| *FlashStates + Obligo admission* | | | | | | |
| Without trimming | 47.3 | 0 | 45.8 | 14.0 | 2.1 | 4,649 |
| With trimming | 53.7 | 0 | 46.7 | 14.2 | 3.0 | **4,228** |
| *Obligo* | | | | | | |
| Without trimming | 40.2 | 0 | 39.3 | 8.6 | 0.4 | 4,459 |
| With trimming (**full**) | 56.3 | 0 | 40.8 | 10.1 | 0.4 | **3,783** |

†Seed 96 only; matched Obligo takes 3,494 s with $G_{\mathrm{ckpt}} = 0.39$ pp. Bold marks the best time in each group.

### 4.3. Admission and Page Protection

**Persistent accounting and physical protection.** On OpenHands with tool waits (Table 3, Panel A), the persistent ledger cuts mean live concurrency from 106.7 to 53.6 sessions, reducing $G_{\mathrm{KV}}$ from 37.1 to 20.8 pp and makespan from 4,079 to 3,498 s. Warm-first priority eliminates all 592 waiting-chain teardowns, and the asymmetric shield in (7) blocks cold overwrites, cutting $G_{\mathrm{KV}}$ to 10.6 pp, slashing follow-up p95 TTFT 6.3× (18.3 → 2.89 s), and shortening makespan by 26.9% overall (2,983 s).

**Why protection must be asymmetric.** Applying the same shield symmetrically to warm turns improves hit rate by only 0.7 pp (84.9% → 85.6%) while increasing scheduling deferrals 2.8× (425 → 1,169), raising follow-up p95/p99 TTFT to 3.67/110.1 s, and lengthening makespan by 2.7% (Table 13).

_Figure 2._ **Obligo remains stable across checkpoint sizes, tool-wait durations, and admission thresholds.** Controlled sweeps on Qwen3.5-4B (Seed 96; no-wait curve in (c) uses development Seed 75): **(a)** 2D $(g_{\mathrm{eff}}, \gamma)$ sweep ($g_{\mathrm{eff}} \in \{3, 6, 9, 12\}$, $\gamma \in \{0.25, 0.5, 1.0\}$), where ThunderAgent takes up to 151% longer than Obligo; **(b)** wait-duration sweep across waiting-session fraction $\alpha$ ($\gamma \in [0, 1]$, $g_{\mathrm{eff}} = 3$), where $\rho_{\mathrm{TA}}(g_{\mathrm{eff}}, \gamma)$ tracks refaults and makespan without fitting ($r_s = 0.92$); **(c)** normalized makespan across admission threshold $\theta_d \in [0.75, 0.90]$ (top) versus fixed session limit $C$ (4–64, bottom).

### 4.4. Checkpoint Placement and Trimming

**Capturing edited prefixes and trading prefill for concurrency.** On SWE-agent with tool waits, retaining only the tail checkpoint leaves $G_{\mathrm{ckpt}} = 23.6$ pp (4,738 s on Seed 96; Table 3, Panel B), whereas fork capture cuts $G_{\mathrm{ckpt}}$ 60× to 0.39 pp (3,494 s). Obligo achieves a 9.6-token offline MAE and finishes within 0.3% of a next-edit oracle, whereas predicting a token offset increases makespan by 24.7% (Tables 8–9). Holding placement fixed (Table 3, Panel B), selective trimming adds 3.6% uncached prefill (39.34 → 40.75M) to expand live concurrency by 40.1% (40.2 → 56.3) and cut makespan by 15.2% (4,459 → 3,783 s; −9.1% on FlashStates + Obligo admission). Together with Panel A, Obligo improves completion time by adjusting concurrency in opposite directions across regimes.

**Safe-side quantiles under variable edit windows.** On OpenHands Token-Budget Mask (Table 10), raising the rank quantile from $q = 0.50$ to 0.90 or 1.00 lowers edit overshoot from 45.2% to 21.6% or 16.6%, cutting follow-up p95 TTFT by 26.5–29.0% under tool waits while $q = 1.00$ reduces uncached prefill by 9.4%.

_Table 4._ **Obligo leads on both SLOs under workload shifts.** Single uninterrupted Qwen3.5-4B server shifting SWE-agent → OpenHands → SWE-agent without retuning. Phase 2 reports standard SLO attainment for OpenHands arrivals; all rates are percentages.

| Policy | Completed | Standard | Strict | Phase 2 | $H_{\mathrm{hyb}}$ | Follow-up TTFT p95 (s) ↓ |
|---|---|---|---|---|---|---|
| **External baselines** | | | | | | |
| ThunderAgent | 67.5 | 30.6 | 16.4 | 13.5 | 37.8 | 47.66 |
| CONCUR | 90.7 | 38.8 | 37.0 | 35.7 | 58.7 | 12.63 |
| **Obligo and component controls** | | | | | | |
| FlashStates<sup>*</sup> | 89.3 | 53.7 | 51.3 | 60.2 | 61.6 | 2.04 |
| 12 sessions | 95.1 | 51.8 | 50.2 | 54.5 | 70.5 | **1.45** |
| 20 sessions | 91.0 | 54.6 | 48.3 | 62.0 | 59.9 | 3.10 |
| 36 sessions | 80.0 | 48.6 | 42.7 | 50.4 | 47.8 | 7.13 |
| 56 sessions | 76.9 | 48.8 | 42.3 | 52.0 | 43.8 | 8.93 |
| 72 sessions | 76.7 | 46.9 | 41.6 | 47.2 | 43.0 | 10.99 |
| **Obligo** | **95.9** | **59.9** | **58.3** | **76.1** | 69.2 | 1.67 |

<sup>*</sup>Uses Obligo admission; session counts denote fixed limits on the Obligo backend. Table 17 reports all 13 systems, and Figure 5 compares policies on the same backend.

### 4.5. Online Goodput and Workload Shifts

**Online goodput and bursts.** Under tool waits, Obligo improves mean peak Session-SLO goodput over FlashStates + Obligo admission by 14.2% on Nemotron-H 9B and 30.7% on Qwen3.5-4B (+37–94% over external baselines; Figure 3, Table 15). At $r = 0.120$ sess/s on Qwen3.5-4B, 546 of 660 sessions receive their first token within 120 s under Obligo versus 362 under FlashStates + Obligo admission (544 vs. 362 meeting the full SLO), cutting server queueing and execution time per session by 2.3× (3.7–7.6× vs. external baselines; Appendix D). Obligo also leads both no-wait settings (Figure 3c–d) and holds follow-up p95 TTFT at 1.35 s during 3-phase traffic bursts and 1.25 s afterward (Figure 4).

**Workload shifts.** On an uninterrupted SWE-agent → OpenHands → SWE-agent stream without retuning, the best fixed limit on our backend flips from 20 sessions under the standard SLO to 12 under the strict SLO. Obligo beats these respective optima by 5.3 and 8.1 pp (leading on every seed; Tables 4 and 17), exceeds all external systems by 11.8–29.3 pp (16.7–41.9 pp strict), lifts OpenHands overload attainment from 62.0% ($C = 20$) to 76.1%, and completes 195 of 227 Phase-3 arrivals (85.9%) by drain end versus 73–160 across external baselines and $C \ge 20$.

_Figure 3._ **Obligo lifts online Session-SLO attainment across models and arrival rates without retuning.** Mean and min–max range across three seeds on all four panels; dashed line marks 90% attainment ($T_1 \le 120$ s, $\ge 95\%$ follow-ups $\le 10$ s). Callouts in (a)–(b) mark attainment gains over FlashStates + Obligo admission; Table 15 reports mean peak goodput.

### 4.6. Live Agent Tasks

**Standard tasks.** On $\tau^2$-Bench, each model response shapes the next tool call and prompt. Across 984 runs per system, Obligo achieves the lowest p95 call latency on both Airline (45.3 s) and Retail (62.4 s, 22.3–35.0% below external baselines, including the highest-throughput baseline, TTL pinning at $C = 36$) at comparable task rewards (Table 18).

**Rolling observation masking.** Masking all but the two latest tool outputs on Retail (684 runs per system) repeatedly invalidates prior tail checkpoints. Relative to Obligo without fork capture, fork capture cuts coupled recovery loss by 60% (8.22 → 3.25 pp, accounting for 89% of the +5.6-point reuse gain), lowers uncached prefill from 9.96 to 7.68M tokens, and cuts mean wall time by 15% (1,412 → 1,201 s), achieving the highest throughput (27.7k tok/s) and lowest p95 call latency (68.6 s) at comparable rewards (Table 19).

## 5. Related Work

**Cache and session admission.** Hybrid-model systems reduce state overhead via approximate reconstruction (Liu et al., 2026) or SSD tiering (Pan et al., 2026), while FlashStates (Li et al., 2026) groups each recurrent checkpoint with its supporting KV pages for cache admission and eviction. On attention-only models, HAServe (Qu et al., 2026) plans request admission and KV retention from visible demand. Obligo extends admission accounting to the recovery obligations of sessions awaiting follow-up turns.

**Memory demand during tool waits.** Atop prefix-caching engines (Kwon et al., 2023; Zheng et al., 2024; Gao et al., 2024), agent schedulers regulate concurrency via eviction feedback in CONCUR (Chen et al., 2026a), token budgets in Gateway Budgeter (Huang & Liu, 2026), or peak-context reservations in Basin (Lu et al., 2026); across tool delays, Continuum (Li et al., 2025) and MORI (Xia et al., 2026) pin KV pages for bounded durations, whereas ThunderAgent (Kang et al., 2026) discounts waiting footprints over time. Obligo maintains a waiting session’s recovery charge across eviction while allowing high-reuse turns to reclaim softly protected pages.

**Checkpoint placement and context edits.** Sparse Prefix Caching (Shirokikh & Nikolenko, 2026) selects checkpoint spacing via offline dynamic programming, Marconi (Pan et al., 2025) retains checkpoints at high-utility branch points, and Tandem (Chen et al., 2026b) saves checkpoints after observed divergence. Obligo predicts upcoming edit boundaries from recent message ranks and trims obsolete suffixes to convert interior checkpoints into admission capacity.

## 6. Discussion and Conclusion

Obligo governs hybrid agent serving through dynamic obligation chains rather than physical cache residency. With one admission policy across Gated DeltaNet and Mamba-2 backends without per-workload tuning, Obligo shortens batch completion time, improves steady-state online goodput, raises SLO attainment under workload shifts, and lowers live agent tail latency. Under sustained overload, admission gating trades initial queue delay for responsive in-session execution instead of cache thrashing; selective suffix trimming targets recurring context edits (falling back to full retention under irregular edits) on backends with interior checkpoint export, currently implemented for GDN.

Beyond these system gains, our results point to a broader principle for stateful agent serving. Accounting for waiting sessions’ recovery obligations curbed concurrency to avoid costly recomputation on tool-wait-heavy workloads, whereas trimming low-value suffixes traded bounded extra prefill for higher concurrency on edit-heavy workloads—shortening completion time in both regimes (Table 3). Under a fixed memory budget, choosing how much state to retain per session is itself a form of concurrency control.

## Impact Statement

This paper presents algorithms and systems mechanisms for memory management and request scheduling in hybrid language model inference servers. By reducing redundant prompt recomputation during multi-turn agent execution, the proposed methods lower GPU energy consumption and latency per completed task without altering model weights or training data. We do not foresee specific negative societal consequences beyond those shared generally by efficient LLM serving infrastructure.

## References

- Barrès, V., Dong, H., Ray, S., Si, X., and Narasimhan, K. $\tau^2$-Bench: Evaluating conversational agents in a dual-control environment. arXiv:2506.07982, 2025.

- Chen, Q., Ye, Z., Tang, T., Sun, P., Tian, B., Wang, G., Li, S., Wen, Y., Han, Z., and Zhang, T. CONCUR: High-throughput agentic batch inference of LLM via congestion-based concurrency control. In *Proceedings of the 43rd International Conference on Machine Learning (ICML)*, 2026a.

- Chen, Z., Ni, J., Zheng, X., Chen, Y., Sha, M., Cheng, W., and Luo, D. Tandem: Serving hybrid linear-attention GUI agents on mobile NPUs. arXiv:2610.26660, 2026b.

- Dao, T. and Gu, A. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In *Proceedings of the 41st International Conference on Machine Learning (ICML)*, 2024.

- Gao, B., He, Z., Sharma, P., Kang, Q., Jevdjic, D., Deng, J., Yang, X., Yu, Z., and Zuo, P. Cost-efficient large language model serving for multi-turn conversations with CachedAttention. In *USENIX Annual Technical Conference (ATC)*, 2024.

- Huang, W. and Liu, J. Bursts that outlast themselves: Persistent degradation in prefix-cached agent serving. arXiv:2611.13412, 2026.

- Kang, H., Li, Z., Xu, W., Yang, X., Chen, Y., Wang, J., Chen, B., Krishna, T., Xu, C., and Arora, S. ThunderAgent: A simple, fast and program-aware agentic inference system. arXiv:2602.13692, 2026.

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with PagedAttention. In *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*, 2023.

- Li, C., Xu, W., Zhang, T., Wang, J., Zhou, Z., and Xu, C. FlashStates: Unlocking flexible hybrid state management for agentic LLM inference. Preprint and vLLM RFC #66844, https://github.com/FutureMLS-Lab/FlashStates, 2026.

- Li, H., He, R., Mang, Q., Zhang, Q., Mao, H., Chen, X., Zhou, H., Zhang, H., Cheung, A., Gonzalez, J., and Stoica, I. Continuum: Efficient and robust multi-turn LLM agent scheduling with KV cache time-to-live. arXiv:2511.02230, 2025.

- Liu, Y., Qi, R., Wu, X., Jin, Y., Chen, J., Liu, P., Huang, Y., Shao, J., and Li, X. Just let linear states forget the distant past: Prefix caching via suffix replay for hybrid LLMs. arXiv:2609.33477, 2026.

- Lu, C., Zhou, B., Lin, Y., and Ustiugov, D. When cache pressure becomes a trap: Metastability in agent serving. arXiv:2611.02543, 2026.

- NVIDIA. NVIDIA Nemotron Nano 2: An accurate and efficient hybrid Mamba-Transformer reasoning model. arXiv:2508.14444, 2025.

- Pan, R., Wang, Z., Jia, Z., Karakus, C., Zancato, L., Dao, T., Wang, Y., and Netravali, R. Marconi: Prefix caching for the era of hybrid LLMs. In *Proceedings of Machine Learning and Systems (MLSys)*, 2025.

- Pan, Z., Wang, L., Qiang, X., Zhou, Y., Chen, C., Hu, Z., Guan, Y., and Ding, Y. HiState: Hierarchical prefix cache management for hybrid LLM serving in agentic workloads. arXiv:2610.41508, 2026.

- Qu, X., Lin, T., Li, Y., Chen, Z., and Wang, S. HAServe: Horizon-aware scheduling and memory co-design for efficient LLM serving. arXiv:2605.08581, 2026.

- Qwen Team. Qwen3.5: Hybrid linear-attention and full-attention language models. https://huggingface.co/Qwen/Qwen3.5-4B, 2026.

- Shirokikh, M. and Nikolenko, S. Sparse prefix caching for hybrid and recurrent LLM serving. arXiv:2605.05219, 2026.

- Tiwari, S., Chugh, T., Rickert, N., Peter, S., Mahajan, R., and Shen, H. CacheWise: Understanding workloads and optimizing KVCache management for efficiently serving LLM coding agents. arXiv:2606.16824, 2026.

- vLLM Contributors. [RFC]: Waiting-queue-informed LRU for prefix cache eviction. vLLM issue #48485, https://github.com/vllm-project/vllm/issues/48485, 2026a.

- vLLM Contributors. [RFC]: Checkpoint-aware cache eviction and segmented recomputation for hybrid models. vLLM issue #57111, https://github.com/vllm-project/vllm/issues/57111, 2026b.

- vLLM Contributors. [Perf][GDN] Triton GDN internal checkpoint export to paged state cache. vLLM pull request #65186, https://github.com/vllm-project/vllm/pull/65186, 2026c.

- Wang, X., Li, B., Song, Y., Xu, F. F., Tang, X., Zhuge, M., Pan, J., Song, Y., Li, B., Singh, J., Tran, H. H., Li, F., Ma, R., Zheng, M., Qian, B., Shao, Y., Muennighoff, N., Zhang, Y., Hui, B., Lin, J., Brennan, R., Peng, H., Ji, H., and Neubig, G. OpenHands: An open platform for AI software developers as generalist agents. In *International Conference on Learning Representations (ICLR)*, 2025.

- Xia, T., Li, H., Li, Z., Chen, X., Kang, H., Qiao, Y., Xu, Y., and Stoica, I. Idleness is relative: Exploiting tool-call idle windows for offloading in agentic systems with MORI. arXiv:2606.00866, 2026.

- Yang, J., Jimenez, C. E., Wettig, A., Lieret, K., Yao, S., Narasimhan, K., and Press, O. SWE-agent: Agent-computer interfaces enable automated software engineering. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.

- Yang, S., Kautz, J., and Hatamizadeh, A. Gated delta networks: Improving Mamba2 with delta rule. In *International Conference on Learning Representations (ICLR)*, 2025.

- Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., and Sheng, Y. SGLang: Efficient execution of structured language model programs. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.

## A. Analysis, Implementation, and Baselines

### A.1. Recovery Cost and Admission

*Proof of Proposition 1.* (i) **Eviction.** An attention-only model can reuse the first $M - 1$ KV pages after losing the last one, so it recomputes $B$ tokens. In a hybrid model, losing either the final KV page or any page of the tail checkpoint rules out reuse at $c$ by (1). Let $p$ be the preceding checkpoint, or 0 if there is none. Reuse can reach at most $p$, so recomputation costs at least $c - p = \Delta_p$ tokens. With only the tail checkpoint, the cost is $MB$, a factor of $M$ higher.

(ii) **Admission.** Each chain occupies $w = M + gK$ pages, so the pool holds $N^\star(g, K) = \lfloor B_{\mathrm{pool}}/w \rfloor$ complete chains. The controller charges an average of $[(1 - \alpha) + \alpha\bar{\delta}]\hat{w}$ pages per session. The budget thus admits $\theta B_{\mathrm{pool}}/([1 - \alpha(1 - \bar{\delta})]\hat{w})$ sessions. Their combined demand relative to capacity is

$$\rho = \frac{\theta}{1 - \alpha(1 - \bar{\delta})} \cdot \frac{M + gK}{\hat{w}}.$$

With $\hat{w} = w$ and $\bar{\delta} < 1$, demand exceeds capacity when $\alpha > (1 - \theta)/(1 - \bar{\delta})$. Counting only KV pages multiplies $\rho$ by $1 + gK/M$.

(iii) **Trimming.** Dropping the tail reduces the charge from $M + 2g$ to $\lceil p/B \rceil + g$ pages. For $d < c$, the tail is already unusable, so trimming costs nothing. For $d \ge c$, reuse falls from $c$ to $p$. The expected increase in placement loss is therefore $(c - p)\Pr(d \ge c \mid p, c)$.

**Pressure under time-decayed accounting.** ThunderAgent assigns a waiting session weight $2^{-u}$ after $u$ seconds. A wait of length $\gamma W$ therefore counts as $\int_0^{\gamma W} 2^{-u}\,du = (1 - 2^{-\gamma W})/\ln 2$ seconds at full weight. Adding the mean compute time $T_0$ to both durations gives the actual and charged time per turn. The ratio of their means yields the first factor in (5) at $\theta = 1$. With one checkpoint and token-based accounting, we obtain

$$\rho_{\mathrm{TA}}(g_{\mathrm{eff}}, \gamma) = \left(1 + \frac{g_{\mathrm{eff}}}{M}\right) \frac{T_0 + \gamma E[W]}{T_0 + E[1 - 2^{-\gamma W}]/\ln 2}.$$

For the sweep in §4.2, we use $T_0 = 6.87$ s from the run without tool waits, a mean of $M = 36.64$ KV pages per prompt, and the empirical CacheWise wait distribution ($E[W] = 21.63$ s). These inputs give $\rho_{\mathrm{TA}}$ from 1.08 to 4.69 across the 14 settings.

**The ledger during a tool wait.** When the allocator overwrites a waiting session’s page, the old contents lose protection but the page entry stays in $C_s$. The session therefore keeps its charge $|C_s|$ until it returns or the tracking horizon expires. Equation (6) counts additional resident pages on earlier branches separately in $n_{\mathrm{tip}}$.

**Proposition 2** (Protection within a scheduling step). *In a normal pass of Algorithm 1, let $F = B_{\mathrm{pool}} - D_{\mathrm{exec}} - S_0 \ge 0$ be the initial number of unprotected pages available for allocation, with $S_0 = n_{\mathrm{soft}}$ fixed. Suppose the allocator uses these pages first and $\Delta(r)$ covers each request’s allocations in the step. Warm turns with total demand $\Delta_{\mathrm{warm}}$ can displace at most $\max\{0, \Delta_{\mathrm{warm}} - F\}$ softly protected pages. If the pass admits any cold turn or new session, the entire batch fits in the unprotected pages.*

*Proof.* Warm turns go first and can reach protected pages only after exhausting $F$. The last cold turn or new session admitted must pass (7) with all earlier admissions included in $D$. Thus the batch’s total incremental demand is at most $B_{\mathrm{pool}} - S_0 - D_{\mathrm{exec}} = F$.

**Expected placement loss.** Suppose a selected checkpoint $\hat{p}_{\mathrm{div}}$ satisfies $0 \le d - \hat{p}_{\mathrm{div}} \le b$ with probability at least $1 - \epsilon$. On this event $a_K(d) \ge \hat{p}_{\mathrm{div}}$, so at most $b$ shared tokens need recomputation. In the remaining cases the cost is at most the maximum prompt length $L_{\max}$. Hence $R_{\mathrm{place}}(K) \le (1 - \epsilon)b + \epsilon L_{\max}$.

*Derivation of* (9). Condition on the observed history and an interior edit $d < c_t$. By (8), a checkpoint at $p$ saves $p$ tokens exactly when $d \ge p$. Moving to $p' < p$ changes expected reuse by

$$p' \Pr(d \ge p') - p \Pr(d \ge p) = p' \Pr(p' \le d < p) - (p - p') \Pr(d \ge p).$$

The earlier checkpoint reduces expected loss precisely when the first term exceeds the second, as in (9).

**Proposition 3** (Reuse after trimming). *Suppose Algorithm 2 trims the turn-$t$ chain to $p^\star$. If the next prompt shares $d \ge p^\star$ prefix tokens with $x_{s,t}$ and the corresponding KV prefix and recurrent checkpoint remain resident, then $h_{s,t+1} \ge p^\star$. Relative to the untrimmed chain, this adds at most $\min(d, c_t) - p^\star$ prefill tokens.*

*Proof.* Trimming removes $|C_s| - |C_s^{\mathrm{trim}}|$ pages from the ledger and leaves their cached contents available for reuse. The retained prefix and checkpoint satisfy (1) at $p^\star$, while the original chain can supply at most $\min(d, c_t)$ tokens. Subtracting gives the bound.

### A.2. Scheduling and Checkpoint Management

**Page accounting.** At each scheduling step, Obligo checks the recorded page identifiers and content hashes against the cache. It counts queued hits and recently released chains first, then adds the distinct pages protected on earlier branches that these sets do not already cover. This last count is $n_{\mathrm{tip}}$ in (6).

**Scheduling under pressure.** A cold turn waiting for 120 s can bypass admission checks. If the GPU would otherwise sit idle, the scheduler can dispatch a pending request. On Nemotron-H, when fewer than $2g$ pages are free, Obligo can release pins from the newest sessions first. Across the four workloads in Table 5, we observed no queued-hit teardowns or emergency pin releases.

_Table 5._ Page demand and scheduling events across 83,003 requests (12 Obligo runs, three seeds per workload). Only returning turns enter the warm and cold groups. Failed checks count each step in which a cold turn fails (7) despite meeting the execution budget.

| Workload | Requests | Returning turns Warm | Returning turns Cold | Median pages Warm | Median pages Cold | Scheduling events Failed checks | Scheduling events Age bypasses | Scheduling events Idle bypasses |
|---|---|---|---|---|---|---|---|---|
| OpenHands, waits | 18,348 | 15,331 | 2,357 | 5 | 32 | 39,108 | 207 | 0 |
| SWE-agent, waits | 26,393 | 15,945 | 9,848 | 8 | 16 | 13,758 | 10 | 0 |
| Mix, waits | 21,669 | 11,254 | 9,755 | 8 | 14 | 0 | 38 | 0 |
| OpenHands, no waits | 16,593 | 15,987 | 6 | 4 | 24 | 0 | 0 | 10 |

We classify turns by the prefix hit at arrival. For each turn we count the KV pages for the uncached prompt suffix plus one checkpoint, $\lceil (L - h)/B \rceil + g$, using the realized hit $h$.

**Adaptive checkpoint gating and state release.** Under memory pressure on GDN, Obligo suppresses low-value optional checkpoints (recent message starts, block boundaries, and partial-block tails) and releases unexported intermediate states as soon as a deeper state is available. At each returning turn, Obligo measures evicted KV tokens within the block-aligned prefix shared with the session’s last two prompts (using KV hits so skipped checkpoints do not register as evictions); when the exponentially smoothed missing fraction (weight 0.05) exceeds 4% (deactivating below 2%), it estimates the refault cost $\lambda$ in tokens per allocated page over the last 256 returning turns. Each candidate type $k$ tracks its marginal token savings over the next deepest alternative, smoothed within the session and blended with the global mean (weight 4); under active pressure, exporting type $k$ requires estimated savings above $3g_k\lambda$ ($g_k = g$ for interior checkpoints and $g + 1$ for partial-block tails, falling back to the last full block boundary otherwise). On Nemotron-H, if an allocation fails for a running request, the scheduler releases retained historical states from the newest sessions and retries before preempting execution.

_Table 6._ Default settings for admission and checkpoint management.

| Setting | Default | Use |
|---|---|---|
| Admission limits | $\theta_a = 0.75$, $\theta_d = 0.85$, $\theta_p = 0.93$ | Reserve room for growth, cap the ledger, and limit step demand, respectively. |
| Return horizon $\tau$ | 80th percentile, 2–60 s | Use the last 512 return gaps. Start at 2 s and update every 5 s after 32 observations. |
| Warm turns | Arrival hit $\ge 50\%$ | Classify returning turns by the fraction of the prompt cached at arrival. |
| Trimming | Edit rate $> 50\%$ | Use the last eight transitions and require the last evaluated prediction to fall at or before the edit. |
| Message checkpoints | Two recent starts | Consider message starts at least 256 tokens before the tail. |

**Trace replay and open-loop arrivals.** Trace replay caps outputs at 1,024 tokens and ends a session when its prompt reaches 32,767 tokens. With tool waits, Poisson arrivals dispatch up to 220 sessions per seed over 2,400 s, followed by a 2,700 s drain. Without waits, these intervals are 1,500 and 1,200 s. In the burst experiment, the arrival rate rises from 0.095 to 0.240 sessions/s at 400 s and returns to 0.095 at 750 s. Arrivals stop at 1,750 s, followed by a 2,100 s drain.

### A.3. Baselines and Controls

**Shared engine.** All vLLM systems use version 0.31 on eight NVIDIA A800-80GB GPUs (16-token hash grid, FP32 recurrent states, split single-query FA2) with identical block release ordering and queued-hit protection (vLLM Contributors, 2026a;b): Qwen3.5-4B (24 GDN + 8 FA layers; $B_{\mathrm{pool}} = 1{,}837$ pages at 0.5 memory utilization with waits and 1,345 at 0.4 without waits), Qwen3.5-9B (0.5 utilization on live $\tau^2$-Bench, $B_{\mathrm{pool}} = 1{,}277$), Qwen3.5-27B (TP2 at 0.9 utilization, $B_{\mathrm{pool}} = 1{,}748$), and Nemotron-H 9B (Mamba-2 + 4 FA layers; 0.6 utilization, $B_{\mathrm{pool}} = 1{,}460$). The engine supports block-aligned GDN checkpoints on Qwen3.5 (vLLM Contributors, 2026c) and chunk-end Mamba-2 checkpoints on Nemotron-H. Table 1 describes how Obligo also exports interior GDN checkpoints.

**TTL pinning.** With tool waits, both TTL pinning and FlashStates at $C = 36$ set the pin duration to the 80th percentile of recent return intervals, clipped to [2, 300] s. Without tool waits and on live local-tool tasks, the duration is 2 s. ThunderAgent uses a 2 s guard alongside its time-decayed admission policy.

**Tuned static window.** This control uses the Obligo cache with a fixed session limit and a working-set budget of 90% of the pool. We tested limits of 16, 24, 36, 48, and 64 sessions on ten development settings without tool waits. The 36-session window minimized the mean makespan gap to each setting’s best tested window (3.8%).

**FlashStates.** We implement FlashStates (Li et al., 2026) on the shared engine. A recovery unit $u$ spans token offsets $a$ to $b$ and occupies $s(u)$ pages. Its eviction score is

$$H(u) = \frac{\mathrm{clock} + (b - a)[1 + \beta(a + b)/2]}{s(u)}.$$

We use $\beta = 1.6 \times 10^{-5}$ for Qwen3.5-4B and 9B, $7.3 \times 10^{-6}$ for Qwen3.5-27B, and $4.6 \times 10^{-6}$ for Nemotron-H 9B. Table 7 summarizes how the engine manages these units.

_Table 7._ FlashStates on the shared vLLM engine.

| Mechanism | Implementation |
|---|---|
| Checkpoint export | Qwen3.5 saves prompt-end and block-boundary states, with additional message checkpoints on SWE-agent. Nemotron-H saves states at chunk ends and prompt tails. |
| Eviction order | The engine evicts orphans first, then internal units, then leaves, favoring low scores within each group. Only leaf evictions advance the clock. Non-branch leaves lose leaf priority after 60 s of inactivity. |
| Branch protection | A unit retains leaf priority if it has multiple hits, multiple live children, or descendants that diverge immediately after its prefix. On eviction, the parent inherits the live children. |
| Cache admission | If the free queue starts with cached data, the engine compares a released unit with the lowest live score. A lower-scoring unit loses its cache entries and its pages move to the front of the queue. |

## B. Checkpoint Placement under Context Edits

Under fixed-window masking, edits often recur at the same message rank even as their token offsets change. On SWE-agent, Obligo and a token-based predictor both trim on about 87% of large edits, yet their mean placement errors are 9.6 and 1,495.6 tokens, respectively (Table 8).

**Offline replay.** In this replay, Obligo runs Algorithm 2 at $q = 0.50$ (requiring the previous predicted offset $p$ to land within one page before $d$, $0 \le d - p < B$; on fixed-rank SWE-agent, all $q \in [0.5, 1]$ select the same rank). *Last rank* uses only the latest observed edit rank. *Token offset* chooses a distance from the prompt end that maximizes expected prefix reuse over the last 256 observed edit distances. All three trim only when edits account for a majority of recent transitions, while *Next-edit oracle* rounds the true next edit boundary down to the 16-token grid.

_Table 8._ Offline replay under fixed-window masking. We count a trim as a true positive if the next prompt replaces more than one page ($L - d > B$, $B = 528$). We measure mean absolute error (MAE) on these true positives.

| Predictor | Precision (%) | Recall (%) | MAE (tokens) | Early (%) | Extra prefill (%) | KV saved (%) |
|---|---|---|---|---|---|---|
| *SWE-agent (200 sessions, 87.6% large edits)* | | | | | | |
| Token offset | 96.5 | 86.7 | 1,495.6 | 47.55 | 8.668 | 62.2 |
| Last rank | 96.5 | 86.8 | 9.6 | 0.06 | 0.091 | 72.9 |
| **Obligo** | 96.6 | 86.7 | 9.6 | 0.04 | 0.086 | 72.9 |
| Next-edit oracle | 100.0 | 100.0 | 7.6 | 0.00 | 0.068 | 100.0 |
| *OpenHands-Mask (50 sessions, 90.4% large edits)* | | | | | | |
| Token offset | 99.4 | 95.5 | 2,541.4 | 41.58 | 5.531 | 72.2 |
| Last rank | 99.4 | 95.5 | 8.6 | 0.48 | 0.266 | 93.5 |
| **Obligo** | 99.5 | 93.6 | 8.5 | 0.42 | 0.222 | 91.8 |
| Next-edit oracle | 100.0 | 100.0 | 7.5 | 0.00 | 0.046 | 100.0 |

Early counts trims more than one page before $d$ as a share of all transitions. Extra prefill estimates shared tokens lost to trimming and grid rounding as a share of next-prompt tokens. KV saved is the fraction of obsolete KV pages removed from the plan.

**End-to-end performance.** On SWE-agent with tool waits, Obligo finishes within 0.3% of the next-edit oracle. Keeping the suffix improves the hit rate but reduces concurrency and increases makespan by 17.9% (Tables 3 and 9).

_Table 9._ SWE-agent with tool waits on Qwen3.5-4B. We report mean ± standard deviation for makespan and the change in mean makespan relative to Obligo.

| Policy | $H_{\mathrm{hyb}}$ (%) | $G_{\mathrm{ckpt}}$ (pp) | Prefill (M tokens) | Makespan (s) | Change (%) |
|---|---|---|---|---|---|
| Token offset | 39.2 | 12.54 | 54.04 | 4,718 ± 445 | +24.7 |
| Obligo without trimming | 55.7 | 0.35 | 39.34 | 4,459 ± 429 | +17.9 |
| **Obligo** | 54.2 | 0.40 | 40.75 | 3,783 ± 341 | ref. |
| Next-edit oracle | 54.7 | 0.39 | 40.25 | 3,773 ± 422 | −0.3 |

**When to stop trimming.** None of the three online policies trims on any of the 5,398 append-only OpenHands transitions. To test how quickly they adapt, we switch 88 SWE-agent sessions to ten synthetic append-only turns after the first ten prompts. The median delay before trimming stops is one turn for Obligo and four for both alternatives.

On SWE-Summary (24.5% large edits), Obligo trims 7 times in 5,616 offline transitions, compared with 746 for Last rank. In the end-to-end run with tool waits (Seed 96), Obligo trims 4 times versus 229 and lowers uncached prefill from 25.7 to 25.0 million tokens. Of the 200 sessions, 145 finish earlier with Obligo.

**Variable edit windows.** Under a 3K-token observation budget, the number of retained messages changes across turns. We compare quantiles in Algorithm 2 with identical rounding and validation. With waits, $q = 0.90$ gives the lowest follow-up p95 time to first token (TTFT), while $q = 1.00$ minimizes prefill (Table 10).

_Table 10._ OpenHands with token-budget masking (220 sessions). Among edits with a prediction, overshoot is the fraction with $\hat{p}_{\mathrm{div}} > d$. Prefill is in millions of tokens, TTFT is the follow-up p95, and all times are in seconds.

| Placement | With tool waits Overshoot (%) | With tool waits $H_{\mathrm{hyb}}$ (%) | With tool waits $G_{\mathrm{ckpt}}$ (pp) | With tool waits Prefill (M) | With tool waits TTFT (s) | With tool waits Completion p50 | With tool waits Completion p95 | Without tool waits $H_{\mathrm{hyb}}$ (%) | Without tool waits $G_{\mathrm{ckpt}}$ (pp) | Without tool waits Prefill (M) | Without tool waits TTFT (s) | Without tool waits Makespan (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tail only | N/A | 61.05 | 12.98 | 42.09 | 9.67 | 1,692 | 2,992 | 78.58 | 8.80 | 23.14 | 2.33 | 1,854 |
| $q = 0.50$ | 45.2 | 68.67 | 7.56 | 33.86 | 7.16 | 1,540 | 2,727 | 80.51 | 7.41 | 21.06 | **2.27** | 1,779 |
| $q = 0.90$ | 21.6 | 71.06 | 5.82 | 31.27 | **5.08** | 1,458 | **2,580** | 80.86 | 7.01 | 20.68 | 2.42 | 1,769 |
| $q = 1.00$ | **16.6** | **71.63** | **5.44** | **30.66** | 5.26 | **1,454** | 2,586 | **81.21** | **6.66** | **20.31** | 2.41 | **1,737** |

## C. Closed-Loop Performance and Ablations

_Table 11._ Per-seed batch makespans (Seeds 96–98), run-level mean ± standard deviation, realized hybrid hit rates $H_{\mathrm{hyb}}$, recovery-loss decompositions $(G_{\mathrm{KV}}, G_{\mathrm{ckpt}})$, and uncached prefill volumes across all four core closed-loop workloads. Bold marks the shortest mean makespan per workload.

| System | 96 | 97 | 98 | Mean ± SD | $H_{\mathrm{hyb}}$ (%) | $G_{\mathrm{KV}}$ (pp) | $G_{\mathrm{ckpt}}$ (pp) | Prefill (M) |
|---|---|---|---|---|---|---|---|---|
| *OpenHands with tool waits, Qwen3.5-4B, 220 sessions ($H_{\mathrm{pot}} = 95.6\%$)* | | | | | | | | |
| TTL pinning ($C = 36$) | 4,392 | 3,845 | 4,258 | 4,165 ± 285 | 54.9 | 40.7 | 0.0 | 52.6 |
| ThunderAgent | 3,648 | 3,596 | 3,699 | 3,648 ± 52 | 52.1 | 43.5 | 0.0 | 55.9 |
| Gateway Budgeter | 4,888 | 4,498 | 4,455 | 4,614 ± 239 | 92.4 | 3.2 | 0.1 | 8.9 |
| FlashStates ($C = 36$) | 4,613 | 4,702 | 4,778 | 4,698 ± 83 | 49.3 | 46.2 | 0.0 | 59.1 |
| FlashStates + Gateway Budgeter | 5,125 | 4,712 | 4,545 | 4,794 ± 298 | 69.4 | 25.6 | 0.6 | 35.7 |
| FlashStates + CONCUR | 5,148 | 4,922 | 4,085 | 4,718 ± 560 | 49.4 | 46.2 | 0.0 | 59.1 |
| FlashStates + Obligo admission | 3,165 | 3,914 | 3,724 | 3,601 ± 389 | 77.0 | 15.8 | 2.8 | 26.9 |
| Persistent ledger | 3,458 | 3,668 | 3,369 | 3,498 ± 154 | 74.5 | 20.8 | 0.3 | 29.7 |
| Persistent ledger + warm-first | 3,158 | 3,482 | 3,502 | 3,381 ± 193 | 76.7 | 18.7 | 0.2 | 27.2 |
| Obligo (tuned static window) | 2,834 | 3,003 | 3,208 | 3,015 ± 187 | 83.6 | 11.8 | 0.2 | 19.1 |
| **Obligo** | 2,824 | 3,224 | 2,902 | **2,983 ± 212** | 84.9 | 10.6 | 0.2 | 17.6 |
| *SWE-agent with tool waits, Qwen3.5-4B, 200 sessions ($H_{\mathrm{pot}} = 64.7\%$)* | | | | | | | | |
| TTL pinning ($C = 36$) | 3,721 | 4,486 | 4,213 | 4,140 ± 388 | 47.2 | 17.3 | 0.2 | 47.0 |
| ThunderAgent | 5,043 | 4,460 | 4,445 | 4,649 ± 341 | 34.0 | 30.6 | 0.1 | 58.7 |
| Gateway Budgeter | 4,824 | 5,133 | 5,375 | 5,111 ± 276 | 55.9 | 8.6 | 0.2 | 39.2 |
| FlashStates ($C = 36$) | 3,865 | 5,213 | 4,716 | 4,598 ± 682 | 40.2 | 24.3 | 0.2 | 53.2 |
| FlashStates + Gateway Budgeter | 5,264 | 5,589 | 5,758 | 5,537 ± 251 | 22.7 | 29.4 | 12.6 | 68.7 |
| FlashStates + CONCUR | 4,732 | 5,532 | 5,113 | 5,126 ± 400 | 35.6 | 28.8 | 0.2 | 57.3 |
| FlashStates + Obligo admission | 4,187 | 5,139 | 4,622 | 4,649 ± 477 | 48.5 | 14.0 | 2.1 | 45.8 |
| FlashStates + Obligo admission + trim | 3,804 | 4,574 | 4,307 | 4,228 ± 391 | 47.4 | 14.2 | 3.0 | 46.7 |
| Obligo without trimming | 3,984 | 4,818 | 4,574 | 4,459 ± 429 | 55.7 | 8.6 | 0.4 | 39.3 |
| Obligo (tuned static window) | 3,550 | 4,353 | 3,920 | 3,941 ± 402 | 53.0 | 11.2 | 0.4 | 41.7 |
| **Obligo** | 3,494 | 4,159 | 3,697 | **3,783 ± 341** | 54.2 | 10.1 | 0.4 | 40.8 |
| *Mix with tool waits, Nemotron-H 9B, 220 sessions ($H_{\mathrm{pot}} = 81.9\%$)* | | | | | | | | |
| TTL pinning ($C = 36$) | 6,509 | 6,521 | 6,423 | 6,484 ± 53 | 50.3 | 29.1 | 2.5 | 51.0 |
| ThunderAgent | 7,166 | 8,050 | 7,951 | 7,722 ± 484 | 33.8 | 46.4 | 1.6 | 67.9 |
| Gateway Budgeter | 4,991 | 5,912 | 5,516 | 5,473 ± 462 | 63.7 | 15.9 | 2.3 | 37.2 |
| FlashStates ($C = 36$) | 7,237 | 7,183 | 7,065 | 7,162 ± 88 | 39.5 | 39.3 | 3.1 | 62.1 |
| FlashStates + Gateway Budgeter | 6,166 | 7,205 | 6,889 | 6,753 ± 533 | 44.5 | 33.7 | 3.7 | 57.0 |
| FlashStates + CONCUR | 6,297 | 6,181 | 6,367 | 6,282 ± 94 | 54.9 | 23.9 | 3.0 | 46.3 |
| FlashStates + Obligo admission | 4,833 | 5,580 | 5,322 | 5,245 ± 380 | 66.9 | 10.6 | 4.4 | 34.0 |
| Obligo (tuned static window) | 5,038 | 5,219 | 5,172 | **5,143 ± 94** | 68.4 | 9.0 | 4.5 | 32.5 |
| **Obligo** | 5,502 | 5,027 | 5,324 | 5,284 ± 240 | 62.1 | 11.8 | 7.9 | 38.9 |
| *OpenHands without tool waits, Qwen3.5-4B, 200 sessions ($H_{\mathrm{pot}} = 95.6\%$)* | | | | | | | | |
| TTL pinning ($C = 36$) | 1,499 | 1,583 | 1,538 | 1,540 ± 42 | 83.3 | 12.0 | 0.3 | 17.6 |
| ThunderAgent | 997 | 1,006 | 985 | 996 ± 11 | 93.2 | 2.2 | 0.2 | 7.2 |
| Gateway Budgeter | 1,119 | 1,143 | 1,098 | 1,120 ± 22 | 93.8 | 1.7 | 0.1 | 6.5 |
| FlashStates ($C = 36$) | 2,216 | 2,227 | 2,230 | 2,224 ± 7 | 70.8 | 24.7 | 0.1 | 30.7 |
| FlashStates + Gateway Budgeter | 1,163 | 1,165 | 1,127 | 1,152 ± 22 | 93.2 | 2.4 | 0.0 | 7.2 |
| FlashStates + CONCUR | 1,012 | 989 | 973 | 991 ± 20 | 95.5 | 0.1 | 0.0 | 4.7 |
| FlashStates + Obligo admission | 1,237 | 1,200 | 1,214 | 1,217 ± 18 | 94.9 | 0.6 | 0.1 | 5.3 |
| Obligo (tuned static window) | 942 | 945 | 938 | **942 ± 4** | 95.2 | 0.3 | 0.1 | 5.1 |
| **Obligo** | 1,012 | 1,010 | 990 | 1,004 ± 12 | 95.6 | 0.0 | 0.0 | 4.7 |

### C.1. Admission, Page Protection, and Checkpoint Management

**Admission with and without trimming.** On OpenHands with tool waits, switching FlashStates from $C = 36$ (4,698 s; Table 11) to Obligo admission cuts makespan by 23.4% (3,601 s), and upgrading to Obligo’s backend reaches 2,983 s (Table 12). On SWE-agent, tightening admission without trimming charges the ledger for edited suffixes, slowing Obligo’s backend from 4,158 to 4,459 s (and leaving FlashStates at 4,649 s); enabling selective trimming reverses this trend, accelerating Obligo monotonically across dynamic admission layers to 3,783 s (and reducing FlashStates + Obligo admission to 4,228 s; Table 11).

_Table 12._ Mean makespan (s) across cache backends and matched dynamic admission policies (static $C = 36$ and tuned-window controls appear in Tables 2 and 11). Bold marks the shortest time per workload.

| Workload | Cache | Execution budget only | Persistent ledger | Obligo admission |
|---|---|---|---|---|
| OpenHands, waits | FlashStates | 4,619 | 3,938 | 3,601 |
| | **Obligo** | 4,079 | 3,498 | **2,983** |
| SWE-agent, waits | FlashStates (without trimming) | 4,899 | 4,649 | 4,649 |
| | Obligo without trimming | 4,158 | 4,468 | 4,459 |
| | **Obligo** | 3,921 | 3,794 | **3,783** |
| Mix, waits | FlashStates | 7,084 | 6,354 | **5,245** |
| | **Obligo** | 5,385 | 5,325 | 5,284 |
| OpenHands, no waits | FlashStates | 1,221 | 1,220 | 1,217 |
| | **Obligo** | **963** | 974 | 1,004 |

**Protecting waiting sessions and accounting for recurrent pages.** Holding the persistent ledger and warm-first priority fixed on OpenHands with tool waits (Table 13, Panel A), applying soft page protection symmetrically to warm turns gains 0.7 pp in hit rate (85.6% vs. 84.9%) at the cost of 2.8× more deferred turns (1,169 vs. 425), higher follow-up p95/p99 TTFT (3.67/110.1 s vs. 2.89/71.5 s), and 2.7% longer makespan. Conversely, Page-Aware ThunderAgent charges for recurrent checkpoint pages while still discounting waiting sessions, leaving its hit rate and makespan (52.2%, 3,665 s) nearly identical to token-only ThunderAgent (52.1%, 3,648 s).

_Table 13._ Page-protection and checkpoint-export isolations on Qwen3.5-4B with tool waits. Panel A counts each deferred turn once; Panel B keeps fork capture and selective trimming enabled. Bold marks the lowest latency and shortest makespan in each panel.

*A. OpenHands: page protection and waiting-session accounting*

| Variant | $H_{\mathrm{hyb}}$ (%) | $G_{\mathrm{KV}}$ (pp) | $G_{\mathrm{ckpt}}$ (pp) | Prefill (M) | Deferred turns | Follow-up TTFT p95 | Follow-up TTFT p99 | Makespan (s) |
|---|---|---|---|---|---|---|---|---|
| Page-Aware ThunderAgent | 52.2 | 43.4 | 0.0 | 55.78 | 0 | 347.12 | 985.45 | 3,665 |
| Symmetric shield | 85.6 | 10.0 | 0.1 | 16.84 | 1,169 | 3.67 | 110.07 | 3,063 |
| **Obligo (Asymmetric shield)** | 84.9 | 10.6 | 0.2 | 17.64 | 425 | **2.89** | **71.48** | **2,983** |

*B. SWE-agent: checkpoint export and adaptive gating*

| Export | Adaptive gating | Chunk splits | $H_{\mathrm{hyb}}$ (%) | $G_{\mathrm{KV}}$ (pp) | $G_{\mathrm{ckpt}}$ (pp) | Prefill (M) | Makespan (s) |
|---|---|---|---|---|---|---|---|
| Chunked | Off | 9,606 | 51.2 | 12.9 | 0.5 | 43.35 | 3,968 |
| Chunked | On | 3,067 | 53.1 | 11.3 | 0.2 | 41.65 | 3,797 |
| Fused | Off | 0 | 52.5 | 11.6 | 0.5 | 42.19 | 3,800 |
| **Fused (Obligo)** | **On** | 0 | 54.2 | 10.1 | 0.4 | 40.75 | **3,783** |

**Exporting checkpoints.** Adaptive gating reduces the number of fused exports from 31,000 to 16,100 per batch. Its effect on makespan is larger with chunked export, where an interior checkpoint can split a prefill chunk: gating avoids 6,539 splits and saves 171 s with chunked export, compared with 17 s with fused export (Table 13, Panel B).

### C.2. Checkpoint Size, Tool Waits, and Admission Limits

At a quarter of the original tool wait ($\gamma = 0.25$), increasing checkpoint size from three to nine pages raises ThunderAgent’s refault rate from 33.3% to 85.2%, while Obligo stays below 12% (Table 14, Panel A; under full tool waits, ThunderAgent sustains a 95.1% hit rate on attention-only Qwen3-4B with $g = 0$ across Seeds 90–92 versus 52.1% on hybrid Qwen3.5-4B with $g = 3$). Across all 14 settings, the pressure $\rho_{\mathrm{TA}}$ derived in Appendix A has rank correlation 0.92 with both ThunderAgent’s refault rate and its makespan.

**Fixed limits, reactive feedback, and checkpoint density.** The best tested fixed limit on OpenHands shifts from $C = 8$ sessions with tool waits to $C = 24$ without waits, and to $C = 16$ on Mix, trailing Obligo on every tested setting (Table 14, Panel B). Under tool waits, Refault-AIMD repeatedly expands and contracts its admission window: its fastest OpenHands setting takes 7,184 s (vs. 3,020 s for FlashStates at $C = 8$ and 2,824 s for Obligo), while its 5 s update setting takes 11,686 s on Mix and completes 193 of 200 SWE-agent sessions within the 4 h cutoff. Finally, denser uniform checkpoints shorten fallback distance while consuming more pages per session (Proposition 1); under execution-budget-only admission on OpenHands with waits, dense checkpointing finishes in 3,880 s versus 3,813 s with a single tail checkpoint (Seed 96). Varying Obligo’s secondary thresholds on OpenHands with tool waits—transit floor $\tau_s \in \{0.5, 2.0, 5.0\}$ s, warm-turn hit threshold $\theta_{\mathrm{warm}} \in \{0.25, 0.50, 0.75\}$, or return-gap quantile (0.60–0.90)—shifts makespan by at most 7.1%, outperforming every default external baseline across all settings.

_Table 14._ Controlled single-seed sweeps on OpenHands and Mix (Seed 96, except OpenHands without waits in Panel B on development Seed 75). Panel A scales OpenHands tool waits by $\gamma$ and varies pages per checkpoint $g_{\mathrm{eff}}$. Panel B compares each regime’s best tested fixed limit $C$ against Obligo ($\theta_d = 0.85$) on the same seed. Panel C sweeps admission-only FlashStates + Refault-AIMD hyperparameters on OpenHands with tool waits.

*A. OpenHands 2D $(g_{\mathrm{eff}}, \gamma)$ surface*

| $\gamma$ | $g_{\mathrm{eff}}$ | $\rho_{\mathrm{TA}}$ | ThunderAgent Refault (%) | Tokens/turn | Time (s) | Obligo Refault (%) | Tokens/turn | Time (s) |
|---|---|---|---|---|---|---|---|---|
| 0.00 | 3 | 1.08 | 4.5 | 501 | 1,095 | 0.0 | 4 | 1,050 |
| 0.05 | 3 | 1.17 | 11.8 | 1,559 | 1,389 | 3.1 | 445 | 1,139 |
| 0.10 | 3 | 1.30 | 18.8 | 2,461 | 1,649 | 5.6 | 790 | 1,295 |
| 0.15 | 3 | 1.43 | 25.0 | 3,343 | 1,925 | 8.3 | 1,135 | 1,399 |
| 0.25 | 3 | 1.70 | 33.3 | 4,429 | 2,205 | 11.4 | 1,523 | 1,553 |
| 0.25 | 6 | 1.83 | 57.3 | 7,427 | 3,090 | 11.1 | 1,491 | 1,610 |
| 0.25 | 9 | 1.96 | 85.2 | 10,795 | 4,179 | 11.7 | 1,568 | 1,663 |
| 0.50 | 3 | 2.40 | 48.2 | 6,515 | 2,888 | 13.9 | 1,819 | 2,088 |
| 0.50 | 6 | 2.58 | 70.8 | 9,255 | 3,694 | 17.3 | 2,209 | 2,099 |
| 0.50 | 9 | 2.76 | 87.6 | 11,231 | 4,315 | 13.9 | 1,865 | 2,080 |
| 1.00 | 3 | 3.83 | 62.8 | 8,665 | 3,648 | 16.0 | 2,005 | 2,824 |
| 1.00 | 6 | 4.11 | 81.5 | 10,721 | 4,141 | 19.2 | 2,503 | 2,965 |
| 1.00 | 9 | 4.40 | 88.3 | 11,391 | 4,419 | 16.6 | 2,145 | 2,852 |
| 1.00 | 12 | 4.69 | 95.1 | 12,225 | 4,746 | 16.6 | 2,107 | 3,087 |

For each returning turn, we measure how many tokens of the previous prompt must be recomputed at first admission, rounding the previous length down to the 16-token hash grid. Refault reports the share losing at least one KV page (528 tokens), and Tokens/turn reports mean lost shared tokens per turn.

*B. Fixed session limits*

| Workload | Cache policy | Limits tested | Best $C$ | Best time (s) | Obligo (s) |
|---|---|---|---|---|---|
| OpenHands, waits | FlashStates | 4, 8, 12, 16, 24, 36, 48, 64 | 8 | 3,020 | **2,824** |
| OpenHands, waits | TTL pinning | 4, 8, 12, 16, 24, 36, 48, 64 | 8 | 3,017 | **2,824** |
| Mix, waits | FlashStates | 16, 24, 36 | 16 | 5,647 | **5,502** |
| OpenHands, no waits | TTL pinning | 16, 24, 36, 48, 64 | 24 | 1,082 | **1,019** |

*C. FlashStates + Refault-AIMD on OpenHands with tool waits*

| Update (s) | Threshold (%) | Increase | Multiplier | Min. window | Median window | Time (s) |
|---|---|---|---|---|---|---|
| 5 | 10 | 2 | 0.75 | 4 | 6.0 | 8,788 |
| 20 | 10 | 2 | 0.75 | 4 | 4.5 | 13,824 |
| 20 | 10 | 2 | 0.90 | 4 | 6.8 | 13,224 |
| 20 | 20 | 2 | 0.85 | 4 | 8.0 | 9,817 |
| 30 | 20 | 4 | 0.90 | 4 | 12.0 | 8,354 |
| 30 | 25 | 2 | 0.90 | 16 | 18.2 | 7,184 |

## D. Online Serving under Varying Load

### D.1. Steady Arrival Rates

On Qwen3.5-4B at 0.120 sessions/s, Obligo raises standard SLO attainment from 54.8% to 82.4% over FlashStates under the same admission policy (Table 15). Almost the entire gain comes at the first turn: of 660 OpenHands sessions, 546 receive their first token within 120 s under Obligo, compared with 362 under FlashStates (the corresponding counts meeting the full SLO are 544 and 362). Single-rate overload probes of admission-only FlashStates + Refault-AIMD on Seed 96 similarly attain only 19.1% on Nemotron-H at 0.105 sessions/s (53 unfinished sessions) and 23.6% on Qwen3.5-4B at 0.120 sessions/s (78 unfinished sessions).

_Table 15._ Online goodput and latency on OpenHands across Seeds 96–98. The left columns summarize each arrival-rate sweep; the right columns report standard SLO attainment and mean per-seed p95 TTFT at the indicated critical rate $r$. Capacity, peak goodput, and $r$ are in sessions/s. Bold marks the best value per column in each group.

| System | 96 | 97 | 98 | Mean peak goodput | $r$ | SLO (%) | First | Follow-up |
|---|---|---|---|---|---|---|---|---|
| *Nemotron-H 9B with tool waits* | | | | | | | | |
| TTL pinning ($C = 36$) | 0.085 | 0.095 | < 0.085 | 0.0717 | 0.105 | 46.1 | 1,229.3 | 13.14 |
| ThunderAgent | < 0.085 | 0.085 | < 0.085 | 0.0508 | 0.105 | 31.8 | 2,176.1 | 26.19 |
| FlashStates ($C = 36$) | < 0.085 | 0.095 | < 0.085 | 0.0549 | 0.105 | 37.6 | 1,800.2 | 18.82 |
| FlashStates + CONCUR | < 0.085 | < 0.085 | < 0.085 | 0.0317 | 0.105 | 27.1 | 1,162.0 | 22.07 |
| FlashStates + Obligo admission | 0.095 | 0.095 | 0.085 | 0.0861 | 0.105 | 65.6 | 286.6 | 3.19 |
| **Obligo** | **0.105** | **0.105** | **0.095** | **0.0983** | 0.105 | **89.1** | **130.7** | **2.35** |
| *Qwen3.5-4B with tool waits* | | | | | | | | |
| TTL pinning ($C = 36$) | 0.105 | 0.120 | 0.095 | 0.1034 | 0.120 | 62.9 | 384.3 | 9.99 |
| ThunderAgent | 0.105 | 0.120 | 0.095 | 0.1034 | 0.120 | 47.0 | **134.8** | 30.34 |
| CONCUR | 0.105 | 0.105 | 0.095 | 0.1015 | 0.120 | 58.2 | 432.5 | 13.73 |
| FlashStates ($C = 36$) | 0.095 | 0.105 | < 0.095 | 0.0869 | 0.120 | 55.0 | 696.6 | 10.88 |
| FlashStates + CONCUR | < 0.095 | < 0.095 | < 0.095 | 0.0570 | 0.120 | 40.3 | 1,073.8 | 17.96 |
| FlashStates + Obligo admission | 0.095 | 0.095 | < 0.095 | 0.0812 | 0.120 | 54.8 | 493.2 | 1.57 |
| **Obligo** | **0.120** | **0.120** | **0.095** | **0.1061** | 0.120 | **82.4** | 167.9 | **1.25** |
| *Qwen3.5-27B (TP2) without tool waits* | | | | | | | | |
| TTL pinning ($C = 36$) | 0.100 | 0.100 | 0.090 | 0.0963 | 0.130 | 38.0 | 401.8 | 0.98 |
| Obligo (tuned static window) | 0.130 | 0.130 | 0.110 | 0.1205 | 0.140 | 53.6 | 225.4 | **0.83** |
| **Obligo** | **0.140** | **0.140** | **0.120** | **0.1250** | 0.140 | **79.9** | **152.0** | 0.91 |
| *Nemotron-H 9B without tool waits* | | | | | | | | |
| TTL pinning ($C = 36$) | 0.160 | 0.160 | 0.140 | 0.1533 | 0.200 | 43.2 | 272.1 | 0.67 |
| CONCUR | 0.160 | 0.160 | 0.140 | 0.1533 | 0.200 | 41.5 | 290.8 | 0.65 |
| FlashStates ($C = 36$) | 0.220 | 0.220 | 0.200 | 0.2121 | 0.220 | 84.1 | 123.2 | 0.50 |
| Obligo (tuned static window) | 0.220 | 0.220 | 0.200 | 0.2118 | 0.220 | 84.5 | 123.2 | **0.49** |
| **Obligo** | **0.220** | **0.240** | **0.220** | **0.2142** | 0.220 | **97.1** | **89.0** | 0.53 |

Capacity is the highest tested rate achieving $\ge 90\%$ standard SLO attainment at that rate and all lower tested rates (e.g., $< 0.085$ indicates attainment fell below 90% at the lowest tested rate of 0.085 sessions/s). Peak goodput and p95 TTFT are computed per seed before averaging. On Nemotron-H with tool waits, FlashStates + Obligo admission uses one checkpoint per chain.

**Session duration and cohort breakdown.** At 0.120 sessions/s on Qwen3.5-4B, where all systems complete all 660 arriving sessions across Seeds 96–98, Obligo finishes sessions in a mean arrival-to-completion duration (including admission delays and tool waits) of 717 s, compared with 890 s under FlashStates + Obligo admission and 1,084–1,615 s across external baselines; excluding external tool waits, total server queueing and execution time per session averages 135.2 s under Obligo versus 308.2 s for FlashStates + Obligo admission (2.3×) and 501.6–1,033.2 s across external baselines (3.7–7.6×). On Nemotron-H 9B at 0.105 sessions/s, switching from FlashStates + Obligo admission to Obligo similarly cuts mean arrival-to-completion duration across the 660 completed sessions from 919 to 792 s (and server time from 341.5 to 214.9 s, 1.6×). Grouping closed-loop OpenHands sessions into shorter and longer halves by turn count shows consistent reductions across both cohorts (587/680 s under Obligo vs. 882/1,055 s for FlashStates + Obligo admission and 1,528–2,391/1,967–2,530 s across external baselines; 615/944 s vs. 743–1,162/1,144–1,846 s on SWE-agent).

**Stricter latency targets.** Under the strict SLO in §4.1 ($T_1 \le 60$ s and follow-up $\le 5$ s), Obligo widens its mean peak goodput advantage over FlashStates + Obligo admission to 19.3% on Nemotron-H 9B (0.0897 vs. 0.0752 sess/s; +36–269% over external baselines at 0.0243–0.0658 sess/s) and 32.3% on Qwen3.5-4B (0.0946 vs. 0.0715 sess/s).

### D.2. Traffic Bursts

On Qwen3.5-4B running OpenHands with tool waits, the arrival rate rises from 0.095 to 0.240 sessions/s during [400, 750) s and returns to 0.095 thereafter. While new arrivals continue to drain through the admission queue after the burst subsides, Obligo holds follow-up p95 TTFT at 1.35 s for sessions arriving during the burst and 1.25 s for sessions arriving afterward (Table 16). With the same admission policy, both FlashStates and Obligo complete all 284 post-burst sessions, while Obligo’s backend cuts post-burst first-turn p95 from 598.9 to 353.8 s and lifts standard SLO attainment from 4.1% to 38.3%.

_Table 16._ Session outcomes by arrival phase across the 3-phase traffic burst on Qwen3.5-4B OpenHands with tool waits: before ([0, 400) s), during ([400, 750) s), and after ([750, 1,750) s) the burst.

| System | Standard SLO Before | Standard SLO During | Standard SLO After | First-turn p95 During | First-turn p95 After | Follow-up p95 During | Follow-up p95 After |
|---|---|---|---|---|---|---|---|
| TTL pinning ($C = 36$) | **100.0** | 67.1 | 4.8 | **0.7** | 807.7 | 9.71 | 15.78 |
| ThunderAgent | 64.4 | 16.9 | 0.4 | 5.4 | **221.5** | 113.90 | 53.67 |
| FlashStates + Obligo admission | **100.0** | 82.3 | 4.1 | 346.1 | 598.9 | 2.37 | 2.97 |
| **Obligo** | **100.0** | **86.4** | **38.3** | 246.7 | 353.8 | **1.35** | **1.25** |

_Figure 4._ **Obligo keeps follow-up latency low as the first-turn queue drains.** Individual requests are grouped by submission time in 150 s bins (100 s in the final bin), averaging per-seed p95s across three seeds. Under Obligo, first-turn p95 peaks at 381 s after the burst and drains to 115 s in the final bin (vs. 455 s for FlashStates + Obligo admission), while follow-up p95 remains below 2.3 s in every bin.

### D.3. Workload Shifts

A single uninterrupted Qwen3.5-4B server handles three successive streams with tool waits: SWE-agent at 0.20 sessions/s for 400 s, OpenHands at 0.16 sessions/s for 550 s, and SWE-agent at 0.18 sessions/s for 400 s, keeping all cache and admission parameters unchanged across transitions (Table 17). On the Obligo backend, a 12-session limit keeps follow-up p95 at 1.45 s, whereas raising the limit to 20 lifts OpenHands Phase-2 attainment from 54.5% to 62.0% at the cost of more than doubling follow-up p95 (3.10 s) and spiking above 50 s after Phase 2 (Figure 5b). The best fixed limit therefore shifts with the latency target, while Obligo achieves the highest mean attainment under both standard (+5.3 pp over $C = 20$, leading on every seed) and strict (+8.1 pp over $C = 12$) SLOs.

_Table 17._ Single-server 3-phase workload-shift evaluation across Seeds 96–98 (221, 294, and 229 arriving sessions). Overall SLO attainment and completion cover all arrivals; Phase 2 reports standard SLO attainment among OpenHands arrivals; Phase 3 counts sessions completed by the end of the drain out of 227 Phase-3 arrivals pooled across the three seeds.

| System | Standard SLO 96 | Standard SLO 97 | Standard SLO 98 | Standard SLO Mean | Strict SLO (%) | Overall Done (%) | Phase 2 SLO (%) | Phase 3 Done | Follow-up p95 (s) |
|---|---|---|---|---|---|---|---|---|---|
| TTL pinning ($C = 36$) | 54.8 | 40.1 | 49.3 | 48.1 | 41.6 | 79.5 | 49.3 | 92 | 7.66 |
| ThunderAgent | 35.3 | 25.9 | 30.6 | 30.6 | 16.4 | 67.5 | 13.5 | 110 | 47.66 |
| CONCUR | 48.9 | 29.9 | 37.6 | 38.8 | 37.0 | 90.7 | 35.7 | 157 | 12.63 |
| FlashStates ($C = 24$) | 52.9 | 39.1 | 49.8 | 47.3 | 41.2 | 81.4 | 46.2 | 99 | 6.45 |
| FlashStates ($C = 36$) | 52.9 | 39.5 | 48.9 | 47.1 | 40.3 | 77.9 | 47.4 | 85 | 7.97 |
| FlashStates ($C = 64$) | 53.4 | 36.7 | 45.0 | 45.0 | 39.7 | 74.4 | 44.7 | 73 | 10.88 |
| FlashStates + Obligo admission | 60.2 | 47.3 | 53.7 | 53.7 | 51.3 | 89.3 | 60.2 | 145 | 2.04 |
| Obligo ($C = 12$) | 57.9 | 40.1 | 57.2 | 51.8 | 50.2 | 95.1 | 54.5 | 189 | **1.45** |
| Obligo ($C = 20$) | 57.5 | 50.0 | 56.3 | 54.6 | 48.3 | 91.0 | 62.0 | 160 | 3.10 |
| Obligo ($C = 36$) | 55.2 | 40.5 | 50.2 | 48.6 | 42.7 | 80.0 | 50.4 | 95 | 7.13 |
| Obligo ($C = 56$) | 54.8 | 40.1 | 51.5 | 48.8 | 42.3 | 76.9 | 52.0 | 83 | 8.93 |
| Obligo ($C = 72$) | 53.4 | 38.4 | 48.9 | 46.9 | 41.6 | 76.7 | 47.2 | 82 | 10.99 |
| **Obligo** | **67.9** | **52.4** | **59.4** | **59.9** | **58.3** | **95.9** | **76.1** | **195** | 1.67 |

_Figure 5._ **The best fixed concurrency limit changes with the latency target. (a)** Standard and strict Session-SLO attainment across fixed session limits $C$ and Obligo on the same backend. **(b)** Time-binned follow-up p95 TTFT (150 s bins, log scale) across the SWE-agent → OpenHands → SWE-agent shift and drain.

## E. Live Agent Tasks on $\tau^2$-Bench

On $\tau^2$-Bench (Barrès et al., 2025), generated responses drive subsequent tool calls. We run Qwen3.5-9B on three seed pairs (316–317, 318–319, 320–321). For agent and user-simulator calls, we average wall time and throughput over runs and pool calls for p95 latency. Grading requests share the server and bypass session admission.

### E.1. Standard Airline and Retail Tasks

On Retail, Obligo lowers p95 call latency by 22.3–35.0% relative to the five external baselines (80.3 to 62.4 s against TTL pinning at $C = 36$, the highest-throughput system). On Airline, it achieves the lowest p95 latency (45.3 s) alongside the highest observed mean reward (0.737). Pooled across both domains, Obligo meets the reward non-inferiority criterion against all seven comparators (Table 18).

_Table 18._ **Obligo has the lowest p95 call latency on both domains.** Both tables report prompt throughput in thousands of tokens/s, p95 in seconds, and reward differences (Obligo minus comparator) with paired 95% bootstrap intervals.

| System | Airline (300 task runs) Throughput | Airline (300 task runs) p95 | Airline (300 task runs) Reward | Retail (684 task runs) Throughput | Retail (684 task runs) p95 | Retail (684 task runs) Reward | Pooled reward ∆[95% CI] |
|---|---|---|---|---|---|---|---|
| TTL pinning ($C = 36$) | 19.9 | 47.9 | 0.717 | **31.5** | 80.3 | 0.595 | +0.011 [−.022, +.043] |
| TTL pinning (uncapped) | 19.4 | 53.7 | 0.730 | 21.3 | 96.1 | 0.607 | −0.001 [−.030, +.028] |
| ThunderAgent | 19.2 | 53.3 | 0.703 | 22.4 | 94.8 | 0.614 | +0.002 [−.027, +.034] |
| CONCUR | 19.4 | 76.3 | 0.710 | 23.7 | 81.4 | 0.640 | −0.018 [−.049, +.011] |
| FlashStates ($C = 36$) | 22.0 | 57.0 | 0.710 | 24.3 | 85.5 | 0.617 | −0.002 [−.034, +.028] |
| FlashStates + Obligo admission | 20.2 | 46.1 | 0.713 | 28.7 | 67.3 | 0.589 | +0.016 [−.016, +.048] |
| Obligo (tuned static window) | **22.7** | 51.0 | 0.723 | 29.7 | 82.6 | 0.626 | −0.012 [−.043, +.018] |
| **Obligo** | 22.0 | **45.3** | 0.737 | 28.0 | **62.4** | 0.602 | ref. |

Both TTL policies pin for 2 s. Reward differences are paired by domain, task, and seed across 984 runs (983 for CONCUR) and pooled across domains; all 95% bootstrap confidence intervals have lower bounds above the non-inferiority margin of −0.05.

On Airline, Obligo handles 16.43 million prompt tokens per run versus 13.78 million for the tuned static window at similar throughput. Wall time varies least under Obligo (standard deviation 17 s vs. 91–335 s across the other systems).

### E.2. Retail with Rolling Observation Masking

With SWE-agent-style masking, we hide all but the two latest tool outputs in the agent’s prompt. When the third arrives, a placeholder replaces the first and invalidates the previous tail checkpoint. A checkpoint just before the edit still matches. Masking affects 49–51% of interaction calls across systems. We leave the simulator and grader unchanged.

_Table 19._ **Fork capture cuts coupled recovery loss by 60% and wall time by 15% relative to Obligo without fork capture.** Each system completes 684 task runs. We count cache hits once per server request at first admission.

| System | Prefix reuse and work per run $H_{\mathrm{KV}}$ | Prefix reuse and work per run $G_{\mathrm{ckpt}}$ | Prefix reuse and work per run $H_{\mathrm{hyb}}$ | Prefix reuse and work per run Prefill | Prefix reuse and work per run Trims | Serving Time | Serving Throughput | Serving p95 | Task reward Mean | Task reward ∆[95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| TTL pinning ($C = 36$) | 78.84 | 2.74 | 76.11 | 7.76 | 0 | 1,275 ± 77 | 25.2 | 76.6 | 0.526 | −0.001 [−.040, +.038] |
| ThunderAgent | 69.75 | 1.23 | 68.52 | 10.52 | 0 | 1,548 ± 261 | 21.5 | 79.5 | 0.523 | +0.001 [−.038, +.041] |
| FlashStates ($C = 36$) | 77.28 | 3.21 | 74.07 | 8.32 | 0 | 1,207 ± 54 | 26.2 | 88.6 | 0.528 | −0.003 [−.042, +.038] |
| Obligo without fork capture | 79.68 | 8.22 | 71.46 | 9.96 | 97 | 1,412 ± 147 | 24.4 | 71.6 | 0.531 | −0.006 [−.042, +.032] |
| **Obligo** | 80.30 | 3.25 | 77.05 | 7.68 | 967 | **1,201 ± 169** | **27.7** | **68.6** | 0.525 | ref. |

Hit rates are percentages, $G_{\mathrm{ckpt}}$ is in percentage points, prefill in millions of uncached tokens, and time in seconds (mean ± SD).

Fork capture raises KV coverage by 0.62 percentage points and realized reuse by 5.6 points (Table 19, last two rows). The drop in $G_{\mathrm{ckpt}}$ from 8.22 to 3.25 points accounts for 89% of the reuse gain (Eq. 2).

Both policies can trim at existing checkpoints under the same admission rules. Fork capture raises the mean trim count from 97 to 967 per run. Uncached prefill falls from 9.96 to 7.68 million tokens and mean wall time from 1,412 to 1,201 s. Obligo lowers p95 by 10–23% over capped TTL pinning and FlashStates. Mean rewards span 0.523–0.531.

## F. Cache Capacity and Session Admission

We replay 200 sessions per batch with 64 clients and no tool waits. Unless noted otherwise, we use Qwen3.5-4B at 0.5 GPU memory utilization and development Seed 75.

**Host KV offloading.** On OpenHands, increasing vLLM’s host KV cache from 0 to 48 GiB cuts makespan by 66%, from 3,063 to 1,042 s. The Obligo cache with the tuned 36-session window finishes in 890 s with all cached state on the GPU (Table 20). Against the 48 GiB host-offloading baseline, this reduces makespan by 14.6% on OpenHands and 5.4% on SWE-agent.

_Table 20._ **The GPU-only tuned window outperforms up to** 48 GiB **of host KV offloading on both workloads.** The uncapped baseline prioritizes older sessions and uses vLLM’s native offloading when host storage is enabled.

| Cache and admission policy | Host KV (GiB) | OpenHands (s) | SWE-agent (s) |
|---|---|---|---|
| Block-aligned cache, uncapped | 0 | 3,063 | 2,663 |
| | 8 | 2,844 | 2,544 |
| | 16 | 1,847 | 2,405 |
| | 48 | 1,042 | 2,259 |
| **Obligo (tuned static window)** | 0 | **890** | **2,137** |

**Eviction order and session limits.** We replace LRU with Marconi’s eviction score (Pan et al., 2025), which combines recency with FLOP savings per byte, varying the FLOP-savings weight over $\{0.5, 1, 2\}$. On OpenHands, the best setting takes 3,792 s on Qwen3.5-4B and 6,107 s on Nemotron-H 9B (0.6 GPU memory utilization), compared with 3,764 and 5,953 s under matched LRU without session-age priority; all settings finish within 4% of their matched LRU runs.

With TTL pinning held fixed on Qwen3.5-4B OpenHands, changing only the session limit cuts mean makespan by 63.5%. Capping admission at 36 sessions raises hybrid reuse from 63.3% to 94.2%, while mean uncached prefill falls from 38.68 to 6.08 million tokens and makespan drops from 2,577 to 939 s (Seeds 90, 91, and 98).

**SGLang.** We replay the OpenHands batch in Table 20 on SGLang 0.5.22 (Zheng et al., 2024) with mixed chunked prefill. Both engines allocate about 30 GiB of GPU cache. Across recurrent-to-KV memory ratios of 0.5, 0.9, and 2.0, SGLang takes 3,693–3,941 s, close to uncapped vLLM with LRU (3,764 s). The GPU-only tuned window achieves a 4.1–4.4× speedup over these SGLang configurations and 4.3× over the best Marconi eviction setting on this batch.

## G. Numerical Fidelity of Checkpoint Reuse

For each model, we construct 132 probes from consecutive turns in six SWE-agent sessions. After processing one turn, we take the shared prefix of the next prompt and up to 50 tokens beyond the first divergence, then feed each configuration the same 32-token continuation. This teacher-forced comparison covers 4,224 full-vocabulary distributions per model and configuration.

_Table 21._ **Checkpoint reuse preserves the reference’s top prediction at 99.48–99.60% of positions.** We compute $D_{\mathrm{KL}}(P_{\mathrm{ref}} \| P)$ against the reference with prefix caching disabled. Matches count positions with the same top-ranked token as the reference.

| Model | Checkpoint policy | Mean KL | p99 KL | Matches | Top-1 agreement |
|---|---|---|---|---|---|
| Qwen3.5-4B | Block-aligned GDN | 0.00171 | 0.01736 | 4,203 | 99.50% |
| | Obligo (fused export) | 0.00104 | 0.01745 | 4,202 | 99.48% |
| Nemotron-H 9B | Chunk-end Mamba-2 | 0.00022 | 0.00231 | 4,207 | 99.60% |
| | Obligo (tail checkpoint) | 0.00023 | 0.00252 | 4,207 | 99.60% |

Top-1 match counts differ by one on Qwen3.5-4B and are identical on Nemotron-H 9B (Table 21). Repeating the uncached run gives zero KL divergence and total variation at every position. All 29 unit test suites passed, including checks of page accounting, suffix trimming, and admission under pressure.
