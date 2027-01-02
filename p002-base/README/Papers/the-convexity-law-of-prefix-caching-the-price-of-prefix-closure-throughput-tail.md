# The Convexity Law of Prefix Caching: The Price of Prefix-Closure, Throughput-Tail-Latency Tradeoffs, and Competitive Eviction

> **Paper metadata**
>
> - **Authors:** Yuyang Zhang
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-27
> - **Identifier:** arXiv:2612.43476v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.43476v1)
> - **Ingest source:** `README/Papers/pdfs/the-convexity-law-of-prefix-caching-the-price-of-prefix-closure-throughput-tail-latency.pdf` ([PDF](https://arxiv.org/pdf/2612.43476v1))
> - **Source SHA-256:** `780b210000d3777537858e977d60334f17ba4b238858512c9334b68b9c6fe869`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [Revisiting Execution and Persistence Granularity for Hybrid LLM Prefill](./revisiting-execution-and-persistence-granularity-for-hybrid-llm-prefill.md) — Compare reuse value with the cost of storing or restoring a prefix.

---

# The Convexity Law of Prefix Caching: The Price of Prefix-Closure, Throughput–Tail-Latency Tradeoffs, and Competitive Eviction

Yuyang Zhang  
Chengdu University of Technology  
https://github.com/OdeenChang

## Abstract

In LLM prefix caching, recomputing a missing KV block at depth $d$ incurs prefill cost $c(d) = \alpha + \beta d$: cumulative prefix cost $F(s) = \alpha s + \frac{\beta}{2}s^2$ is strictly convex in $s$, making missing-suffix recomputation $F(L) - F(s)$ strictly concave in $s$ and evicted tail length $x = L - s$. Governed by $\rho(L) = \beta L/(2\alpha)$, this duality raises a core question: even for an omniscient offline oracle, how much unavoidable recomputation does prefix-closure impose? First, we prove a tight **Offline-Optimal Price of Prefix-Closure** (Theorem 1): prefix-closure is free at $\beta = 0$ (OPTPC = OPTGT), yet incurs a tight $\Theta(1 + \rho(L))$ worst-case penalty for $\beta > 0$, lower-bounded by $1 + \frac{\beta(L-1)}{2\alpha}$ (within $\varepsilon$ from empty cache) and upper-bounded by $\mathrm{OPTPC} \le \left(1 + \frac{\beta(L_{\max}-1)}{\alpha}\right)\mathrm{OPTGT}$. Second, for disjoint trajectories we prove a **Concave-Tail Conservation Law** (Theorem 2): uniform tail eviction minimizes maximum first-return cost $C_{\max}$ while maximizing aggregate compute (up to $(2 - 1/m) \times \mathrm{LRU}$ as $\rho \to \infty$), whereas gap-tolerant head eviction reverses both to $(1/m) \times$ compute and $(1/m^2) \times C_{\max}$ as $\rho \to \infty$. Third, we prove an explicit $\frac{k}{2} + \frac{\beta}{4\alpha}k(k-2)$ competitive lower bound for `Radix-LRU`, `Radix-RR`, and pinned `Gap-SIEVE` ($k \ge 6$, Theorem 3), and prove exact-min **Adaptive-Prefix-Landlord (APL)** is $\frac{M_{\max}}{r_{\min}} k$-competitive under pinning and batch eviction (Theorem 4). Exact MILP sweeps, 1.26B real KV accesses, 20-seed CRN queues, and RTX 5060 Qwen2.5-7B runs validate our bounds; both `Gap-APL` variants beat `LRU` in CSR across all six `freeinference`/`chutes` settings (full: $+11.79$ pp at 16k, $-39.6\%$ TurnP99 at 64k; no-ghost: $+12.30$ pp at 16k).

## 1 Introduction

Modern Large Language Model (LLM) serving engines such as vLLM [3], SGLang [15], and Mooncake [7] rely on *prefix caching*: retaining Key-Value (KV) tensor blocks across turns so that multi-turn dialogues, coding agents, and shared system prompts bypass redundant prefill computation. As context lengths reach 128K–262K tokens and concurrent agent trajectories saturate GPU HBM, eviction decisions govern both prefill compute savings and serving stability.

Recent empirical studies exposed three striking phenomena in prefix caching:

1. **Traditional heuristics struggle against LRU, while shallow eviction unlocks large compute savings.** Liu et al. [4] (`PrefixSim`) evaluated 14+ classical heuristics on 20B+ production tokens, showing that `S3-FIFO` [11], `SIEVE` [14], and LFU rarely outperform plain `LRU`, and demonstrating depth-weighted shallow-block eviction (including contiguous shallow eviction in modified vLLM and `PartialNode RandomCompute`). Independently, `AsymCache` [8] realized non-contiguous KV reuse via Multi-Segment Attention (MSA) kernels and position-aware eviction.
2. **Uniform tail eviction targets tail latency.** Pan et al. [6] (`RR-Evict`) showed that `LRU` wipes entire idle agent histories at once and proposed evicting small tail chunks round-robin across idle trajectories to reduce open-loop P99 TTFT.
3. **Transient bursts trigger persistent degradation.** Huang and Liu [2] showed in real serving engines that under closed-loop Little's Law feedback, burst-induced recomputation inflates per-turn response time $R$ and active session concurrency $N$, locking servers into metastable cache-thrashing collapse even after the burst ends.

While these systems demonstrated shallow-first eviction, tail-chunk spreading, and metastable collapse empirically, a foundational theoretical question remained open:

*Even if an eviction algorithm knows the entire future request sequence, how much unavoidable recomputation cost does enforcing prefix-closure impose?*

**Key Insight: Convex Prefix Cost vs. Concave Suffix Recomputation.** Recomputing a missing KV block at 0-based prefix depth $d$ incurs Transformer prefill cost $c(d) = \alpha + \beta d$, combining position-invariant projection/FFN work ($\alpha$) with causal self-attention over the $d$ preceding blocks ($\beta d$). Consequently, the cumulative prefill cost of a prefix $[0, s]$ is $F(s) = \alpha s + \frac{\beta}{2}s^2$, which is strictly convex in $s$ whenever $\beta > 0$. Conversely, recomputing a missing suffix $[s, L]$ costs $F(L) - F(s) = (\alpha + \beta L)x - \frac{\beta}{2}x^2$ as a function of evicted tail length $x = L - s$, which is strictly concave in both $s$ and $x$. This convexity/concavity duality governs both offline architectural limits and online eviction behavior:

**Contributions.**

- **Tight Offline-Optimal Price of Prefix-Closure (Theorem 1):** We prove that under unit weights ($\beta = 0$), prefix-closed and gap-tolerant offline optima coincide identically (OPTPC = OPTGT) via a two-pass single-block Belady reduction. For $\beta > 0$, enforcing prefix-closure incurs a tight worst-case $\Theta(1+\rho(L))$ recomputation penalty: universally upper-bounded by $\mathrm{OPTPC}(\sigma) \le \left(1 + \frac{\beta(L_{\max}-1)}{\alpha}\right)\mathrm{OPTGT}(\sigma)$ and lower-bounded by $1 + \frac{\beta(L-1)}{2\alpha}$ (exact from a shared warmed state, and within arbitrary $\varepsilon > 0$ from an empty cache). We verify both directly via exact MILP solvers on 500 random prefix trees, the worst-case family, and fixed production slices sweeping $\beta/\alpha$.
- **Concave-Tail Conservation Law & Head Reversal (Theorem 2):** For $m ≥ 2$ disjoint homogeneous idle trajectories with $β > 0$ and $B ∈ (0, mL)$, uniform tail eviction (`Tail-RR`) uniquely minimizes maximum first-return cost $C_{\max}$ while uniquely *maximizing* aggregate compute—reaching $(2 - 1/m) × \mathrm{LRU}$ as $ρ → ∞$. Under gap-tolerant caching, uniform shallow-head eviction (`Head-RR`) reverses both metrics to $(1/m) ×$ aggregate compute and $(1/m^2) × C_{\max}$ as $ρ → ∞$ ($(2m - 1) ×$ separation against `Tail-RR`).
- **Per-Policy Competitive Lower Bounds & `APL` Upper Bound (Theorems 3–4):** On a shared-system-prompt branching tree, we give explicit state-invariant proofs of an exact $\frac{k}{2} + \frac{\beta}{4\alpha}k(k-2)$ post-warmup competitive lower bound for `Radix-LRU` and hit-refreshed `Radix-RR` (even $k \ge 4$), and for multi-block pinned `Gap-SIEVE` (even $k \ge 6$, via a 2-phase periodic invariant), while empirically measuring `S3-FIFO` ($19{,}726.5\times$ at $k = 128$, $\beta/\alpha = 5$). We then design **Adaptive-Prefix-Landlord (`APL`)**, combining Young's Landlord [12, 13] with a 2-float adaptive reuse estimator and bounded $O(k)$ ghost FIFO under a single fixed default configuration. Theorem 4 proves that exact-min `Gap-APL` achieves a cost-independent $\frac{M_{\max}}{r_{\min}} k$ competitive ratio under multi-block pinning and batch eviction.
- **Large-Scale Trace, Exact MILP, Closed-Loop CRN, Ablation, and Real-GPU Validation:** Across 1.26B real KV block accesses on four production traces (`freeinference`, `chutes`, `Mooncake-Conv`, `Mooncake-Tool`), only the two `Gap-APL` variants (`Gap-APL` and no-ghost `Gap-APL(nG)`, $S = 128$ sampled) strictly exceed `Radix-LRU` in CSR across all six `freeinference` and `chutes` settings (full `Gap-APL`: $+11.79$ pp CSR at 16k and $-39.6\%$ TurnP99 at 64k on `freeinference`, $61.18\%$/$67.09\%$/$69.61\%$ on `chutes`; `Gap-APL(nG)`: $+12.30$ pp at `freeinference` 16k), while full `Gap-APL` additionally beats fixed `Gap-Landlord` on all 14/14 configurations. A 3-stage component ablation isolates the EWMA and ghost tradeoffs, 20-seed CRN closed-loop simulations with no-burst controls isolate burst-triggered metastability and `RR-Evict` P99 reversal, and RTX 5060 Qwen2.5-7B runs confirm $c(d)$ ($R^2 = 0.99979$) and Theorem 2's wall-clock ordering.

## 2 Formal Model and Architectural Regimes

Consider a KV-block prefix cache holding at most $k \in \mathbb{Z}_{>0}$ fixed-size blocks (e.g., 16 tokens/block in vLLM/`PrefixSim` [4] or 512 tokens/block in Mooncake [7]). Requests arrive sequentially as root-to-leaf paths $r_t = (v_0, v_1, \ldots, v_{L_t-1})$ in a prefix tree $\mathcal{T}$ of maximum path length $L_{\max} = \max_t L_t \le k$, where node $v_d$ uniquely encodes the prefix $(v_0, \ldots, v_d)$ at 0-based depth $d$. Serving $r_t$ requires all $L_t$ blocks of $r_t$ to reside simultaneously in the cache (*serving-pin constraint*): blocks in $r_t \cap S_{t-1}$ cannot be evicted while allocating room for $r_t$'s misses [4].

**Depth-Weighted Prefill Cost.** Following Transformer prefill FLOP scaling and `PrefixSim` [4], recomputing a missing block at 0-based depth $d$ incurs cost:

$$c(d) = \alpha + \beta d, \quad \alpha > 0, \quad \beta \ge 0. \tag{1}$$

For a trajectory of length $L$, define the dimensionless **Quadratic Dominance Ratio**:

$$\rho(L) \triangleq \frac{\beta L}{2\alpha}, \tag{2}$$

the ratio of quadratic attention work ($\frac{\beta}{2}L^2$) to linear projection/FFN work ($\alpha L$). Under `PrefixSim`'s `qwen3coder30b blksz 16` profile ($\alpha = 865$, $\beta = 2$), a 16K-token prompt has $\rho(1024) = 1.18$, while a 262K-token coding trajectory ($L = 16{,}374$ blocks) reaches $\rho = 18.93$.

### Two Cache Regimes

- **Regime I (Prefix-Closed / Radix Cache):** Used by standard vLLM and SGLang [3, 15]. The resident set $S_t \subseteq \mathcal{T}$ must stay prefix-closed ($u \in S_t \Rightarrow \mathrm{parent}(u) \in S_t$), so only resident leaves may be evicted. Matching stops at the first miss $h_t = \min\{d : v_d \notin S_{t-1}\}$, costing $\sum_{d=h_t}^{L_t-1} c(d)$.
- **Regime II (Gap-Tolerant / Non-Contiguous Cache):** Enabled by Multi-Segment Attention (`AsymCache` [8]) and modeled in `PrefixSim` [4]. Any subset $S_t \subseteq \mathcal{T}$ with $|S_t| \le k$ is feasible; missing blocks are recomputed at cost $\sum_{d : v_d \notin S_{t-1}} c(d)$ and stitched with resident deeper blocks.

We measure prefill compute efficiency via the **Compute-Saving Ratio** $\mathrm{CSR} = \frac{\sum_t \mathrm{saved}_t}{\sum_t \mathrm{total}_t}$ and returning-session recomputation tail via **Multi-Turn P99 Recomputation** (`TurnP99`), while reporting end-to-end queueing TTFT and GPU wall-clock time separately where directly measured.

## 3 Theoretical Analysis

We begin with our headline structural result characterizing the exact worst-case cost of enforcing prefix-closure for omniscient offline caching.

**Lemma 1** (Unit-Cost Equivalence of Regimes I and II). *Under unit block costs ($\beta = 0$, $c(d) \equiv \alpha$), for every capacity $k \ge 1$ and every prefix-tree request sequence $\sigma = (r_1, \ldots, r_N)$ with $L_t \le k$ starting from any prefix-closed initial cache $S_0$ (in particular $S_0 = \emptyset$),*

$$\mathrm{OPT}^{(1)}_{\mathrm{PC}}(\sigma) = \mathrm{OPT}^{(1)}_{\mathrm{GT}}(\sigma). \tag{3}$$

*Proof.* Expand each multi-block request $r_t = (v_{t,0}, v_{t,1}, \ldots, v_{t,L_t-1})$ (ordered strictly shallow-to-deep, depth 0 to $L_t - 1$) into a two-pass single-block sequence of length $2L_t$:

$$\tilde{\sigma}_t = (v_{t,0}, \ldots, v_{t,L_t-1}, v_{t,0}, \ldots, v_{t,L_t-1}), \quad \tilde{\sigma} = \tilde{\sigma}_1 \circ \cdots \circ \tilde{\sigma}_N.$$

Any valid pinned multi-block Gap-Tolerant schedule on $σ$ holds all blocks of $r_t$ simultaneously at the end of Pass 1 of $σ̃_t$ and incurs zero misses during Pass 2, so the single-block offline optimum satisfies $OPT^{(1)}_{single}(σ̃) ≤ OPT^{(1)}_{GT}(σ)$.

Conversely, run classical single-block Belady's MIN policy $B_{\mathrm{single}}$ on $\tilde{\sigma}$ from $S_0$, breaking ties among blocks never accessed again (next $= +\infty$) by evicting strictly deeper blocks first (largest depth first, then deterministic ID). We verify two invariants:

- *Serving-pin feasibility & Gap-Tolerant optimality:* During Pass 1 of $\tilde{\sigma}_t$, every block of $r_t$ currently in cache (whether previously resident or just loaded in Pass 1) has its next single-block access *inside* $\tilde{\sigma}_t$ (either later in Pass 1 or in Pass 2), whereas every cached block $w \notin r_t$ has its next access strictly *after* $\tilde{\sigma}_t$ (or $+\infty$). Because $|r_t| \le k$, whenever a miss in Pass 1 requires an eviction from a full cache, at least one resident block $w \notin r_t$ exists; hence $B_{\mathrm{single}}$ never evicts any block of $r_t$ during Pass 1. Consequently, $r_t \subseteq S_t$ holds upon completing Pass 1, Pass 2 incurs zero misses, and $B_{\mathrm{single}}$ induces a valid pinned Gap-Tolerant schedule on $\sigma$ with the exact same miss count. By optimality of Belady's MIN for single-block caching, $\mathrm{Cost}(B_{\mathrm{single}}, \tilde{\sigma}) = \mathrm{OPT}^{(1)}_{\mathrm{single}}(\tilde{\sigma}) = \mathrm{OPT}^{(1)}_{\mathrm{GT}}(\sigma)$.
- *Prefix-closure preservation:* Induct on single-block steps inside $σ̃_t$, assuming $S_{t-1}$ is prefix-closed. Loading missing blocks of $r_t$ in shallow-to-deep order $v_{t,0}, …, v_{t,L_t-1}$ never introduces a node without its parent. Whenever Pass 1 evicts a victim from $S_{cur} ∖ r_t$, consider any $u ∈ S_{cur} ∖ r_t$ with a resident child $v ∈ S_{cur}$. Because $r_t$ is a root-to-leaf path, $v ∉ r_t$ as well. Every future request containing $v$ also contains $u$, so either: (i) $v$'s next batch $t''$ is strictly later than $u$'s next batch $t'$; (ii) $t'' = t' < ∞$, in which case $u$ strictly precedes $v$ in Pass 1 of $σ̃_{t'}$ (shallow-to-deep order); or (iii) $t'' = t' = ∞$, in which case our tie-breaker orders deeper $v$ ahead of $u$. In every case, $B_{single}$ evicts $v$ strictly before $u$, keeping the cache prefix-closed at every step.

Thus $B_{\mathrm{single}}$ is feasible in Regime I, yielding $\mathrm{OPT}^{(1)}_{\mathrm{PC}}(\sigma) \le \mathrm{Cost}(B_{\mathrm{single}}, \tilde{\sigma}) = \mathrm{OPT}^{(1)}_{\mathrm{GT}}(\sigma) \le \mathrm{OPT}^{(1)}_{\mathrm{PC}}(\sigma)$.

**Theorem 1** (Tight Offline-Optimal Price of Prefix-Closure). *Under depth-linear prefill cost $c(d) = \alpha + \beta d$ ($\alpha > 0$, $\beta \ge 0$):*

1. ***Universal Upper Bound:*** *For every capacity $k \ge 1$ and every finite prefix-tree request sequence $\sigma$ with maximum path length $L_{\max} \le k$ (starting from any prefix-closed initial state, including $S_0 = \emptyset$ and all-hit sequences),*

$$\mathrm{OPTPC}(\sigma) \le \left(1 + \frac{\beta(L_{\max}-1)}{\alpha}\right)\mathrm{OPTGT}(\sigma) = \left(1 + 2\rho(L_{\max}) - \frac{\beta}{\alpha}\right)\mathrm{OPTGT}(\sigma). \tag{4}$$

2. ***Matching Lower Bound:*** *For every capacity $k \ge 3$ and prefix length $2 \le L \le k - 1$: (a) starting from a shared warmed prefix-closed state $S_{\mathrm{warm}}$ of size $k$, there exists for every $R \ge 1$ a finite sequence $\sigma_R$ with $L_{\max} = L$ satisfying*

$$\frac{\mathrm{OPTPC}(\sigma_R \mid S_{\mathrm{warm}})}{\mathrm{OPTGT}(\sigma_R \mid S_{\mathrm{warm}})} \ge 1 + \frac{\beta(L-1)}{2\alpha} = 1 + \rho(L) - \frac{\beta}{2\alpha}; \tag{5}$$

*and (b) starting from an empty cache $S_0 = \emptyset$, for every $\varepsilon > 0$ there exists a finite sequence $\sigma$ with $L_{\max} = L$ satisfying*

$$\frac{\mathrm{OPTPC}(\sigma)}{\mathrm{OPTGT}(\sigma)} \ge 1 + \frac{\beta(L-1)}{2\alpha} - \varepsilon. \tag{6}$$

*Hence the worst-case Price of Prefix-Closure is tightly characterized as $\Theta(1 + \rho(L_{\max}))$ to within a constant factor of 2.*

*Proof. Upper Bound:* Let $M^*(σ)$ be the minimum number of unit-cost misses on $σ$. By Lemma 1, the prefix-closed policy $B_{\mathrm{single}}$ incurs exactly $M^*(σ)$ misses, each of cost at most $c(L_{\max} - 1) = α + β(L_{\max} - 1)$, so $\mathrm{OPTPC}(σ) ≤ (α + β(L_{\max} - 1))M^*(σ)$. Conversely, any Gap-Tolerant policy incurs at least $M^*(σ)$ misses, each costing at least $c(0) = α$, so $\mathrm{OPTGT}(σ) ≥ α M^*(σ)$. Combining both inequalities yields (4) (including the all-hit case $M^*(σ) = 0$).

*Lower Bound:* Let $M = k - L \ge 1$. Construct one deep chain $P = (v_0, \ldots, v_{L-1})$ of length $L$ and $M + 1$ depth-0 blocks $a_0, \ldots, a_M$ (cost $\alpha$ each). Define the shared warmed prefix-closed cache $S_{\mathrm{warm}} = P \cup \{a_0, \ldots, a_{M-1}\}$ ($|S_{\mathrm{warm}}| = k$), which is reached from $S_0 = \emptyset$ by the exact warmup prefix $W = (P, a_0, \ldots, a_{M-1})$ of cost $C_{\mathrm{warm}} = \sum_{i=0}^{L-1}(\alpha + \beta i) + M\alpha$. Fix $T = (M + 1)\lceil 2 + \beta(L - 1)/\alpha \rceil$, and let $\sigma_R$ consist of $R \ge 1$ rounds, each issuing $T$ cyclic requests to $a_M, a_0, \ldots, a_{M-1}$ (starting with the missing block $a_M$) followed by one request to $P$.

- **Upper bound on OPTGT:** Starting from $S_{warm}$ (missing only one shallow block $a_j$, initially $a_M$), when $a_j$ arrives in a round, OPTGT evicts only the root $v_0$ of $P$ (paying $α$ to load $a_j$); now $\{v_1, …, v_{L-1}, a_0, …, a_M\}$ ($k$ blocks) all fit, so the remaining $T - 1$ shallow requests hit. When $P$ returns, OPTGT recomputes only $v_0$ (cost $α$) and evicts one shallow block, returning to a symmetric state holding $P$ plus $M$ shallow blocks. Thus each round costs exactly $2α$, giving $OPTGT(σ_R ∣ S_{warm}) ≤ 2α R$ and $OPTGT(W ∘ σ_R) ≤ C_{warm} + 2α R$.
- **Lower bound on OPTPC:** Entering any round immediately after $P$ was served (or from $S_{warm}$ in round 1), at most $M$ shallow blocks are resident alongside $P$. If OPTPC keeps all $L$ blocks of $P$ throughout the $T$ shallow requests, only $M$ slots hold $M + 1$ cyclic items, incurring at least $\lfloor T/(M + 1) \rfloor ≥ 2 + β(L - 1)/α$ shallow misses (cost $≥ 2α + β(L - 1)$). Otherwise, OPTPC evicts at least one block of $P$ during the phase; by prefix-closure, the leaf $v_{L-1}$ must be evicted (cost $≥ α + β(L - 1)$ when $P$ returns), and because at most $M$ shallow blocks were resident entering the round while all $M + 1$ are requested, at least one shallow miss (cost $≥ α$) also occurs. Hence every round costs at least $2α + β(L - 1)$, giving $OPTPC(σ_R ∣ S_{warm}) ≥ R(2α + β(L - 1))$ and $OPTPC(W ∘ σ_R) ≥ C_{warm} + R(2α + β(L - 1))$.

Dividing yields (5) exactly for every $R \ge 1$; for empty-cache start on $W \circ \sigma_R$, choosing $R$ sufficiently large absorbs $C_{\mathrm{warm}}$ and yields (6) for any $\varepsilon > 0$.

Next, we quantify the exact compute vs. worst-case per-return latency tradeoff across homogeneous idle trajectories in both regimes.

**Theorem 2** (Concave-Tail Conservation Law & Regime Reversal). *Consider $m \ge 2$ homogeneous idle trajectories of continuous length $L > 0$ whose KV blocks are pairwise disjoint (no shared prefix blocks across trajectories), under cost density $c(u) = \alpha + \beta u$ on $u \in [0, L]$ with $\alpha > 0$, $\beta > 0$, from which a non-degenerate budget $B \in (0, mL)$ must be evicted before all $m$ trajectories return once. Let $C_i$ denote the direct first-return recomputation cost of trajectory $i$ caused by this eviction, and $C_{\max} = \max_{i=1}^{m} C_i$.*

1. ***Regime I (Prefix-Closed Concave-Tail Penalty):*** *Let trajectory $i$ retain prefix $[0, s_i]$ (evicting tail length $x_i = L - s_i \in [0, L]$ with $\sum_{i=1}^{m} x_i = B$). The per-trajectory recomputation cost $C_{\mathrm{tail}}(x_i) = (\alpha + \beta L)x_i - \frac{\beta}{2}x_i^2$ is strictly concave in $x_i$ (and in $s_i$), and the aggregate cost is*

$$C_{\mathrm{tot}}(s_1, \ldots, s_m) = \alpha B + \frac{\beta}{2}\left(mL^2 - \sum_{i=1}^{m} s_i^2\right). \tag{7}$$

*Over all feasible Prefix-Closed allocations, $C_{\mathrm{tot}}$ is strictly minimized by extreme corner eviction (`LRU`: at most one $s_i \in (0, L)$) and uniquely maximized by uniform tail eviction $x_i = B/m$ (`Tail-RR` / `RR-Evict`), which simultaneously minimizes $C_{\max}$. For $B = L$:*

$$\frac{C_{\mathrm{tot}}^{\mathrm{Tail\text{-}RR}}}{C_{\mathrm{tot}}^{\mathrm{LRU}}} = \frac{1 + \rho(2 - 1/m)}{1 + \rho} \xrightarrow{\rho \to \infty} 2 - \frac{1}{m}. \tag{8}$$

2. ***Regime II (Gap-Tolerant Convex-Head Reversal):*** *Evicting shallow head $[0, x_i]$ incurs strictly convex cost $C_{\mathrm{head}}(x_i) = \alpha x_i + \frac{\beta}{2}x_i^2$. Uniform head eviction $x_i = L/m$ (`Head-RR`, $B = L$) uniquely minimizes both $C_{\mathrm{tot}}$ and $C_{\max}$, yielding $C_{\mathrm{tot}}^{\mathrm{Head\text{-}RR}} = \alpha L(1 + \rho/m)$ and $C_{\max}^{\mathrm{Head\text{-}RR}} = \frac{\alpha L}{m}(1 + \rho/m)$, with exact ratios (and attention-dominated $\rho \to \infty$ limits):*

$$\frac{C_{\mathrm{tot}}^{\mathrm{Tail\text{-}RR}}}{C_{\mathrm{tot}}^{\mathrm{Head\text{-}RR}}} = \frac{C_{\max}^{\mathrm{Tail\text{-}RR}}}{C_{\max}^{\mathrm{Head\text{-}RR}}} = \frac{1 + \rho(2 - 1/m)}{1 + \rho/m} \xrightarrow{\rho \to \infty} 2m - 1, \tag{9}$$

$$\frac{C_{\mathrm{tot}}^{\mathrm{LRU}}}{C_{\mathrm{tot}}^{\mathrm{Head\text{-}RR}}} = \frac{1 + \rho}{1 + \rho/m} \xrightarrow{\rho \to \infty} m, \tag{10}$$

$$\frac{C_{\max}^{\mathrm{LRU}}}{C_{\max}^{\mathrm{Head\text{-}RR}}} = \frac{m(1 + \rho)}{1 + \rho/m} \xrightarrow{\rho \to \infty} m^2. \tag{11}$$

*Proof.* Integrating $c(u) = \alpha + \beta u$ over $[L - x_i, L]$ gives $C_{\mathrm{tail}}(x_i) = (\alpha + \beta L)x_i - \frac{\beta}{2}x_i^2$, with $C_{\mathrm{tail}}''(x_i) = -\beta < 0$. Summing over $i$ yields $C_{\mathrm{tot}} = \alpha B + \frac{\beta}{2}(mL^2 - \sum s_i^2)$. Because $s \mapsto s^2$ is strictly convex and $B \in (0, mL)$ is non-degenerate, Bauer's Maximum Principle places the global minimum of $C_{\mathrm{tot}}$ exclusively at extreme vertices of $\{s \in [0, L]^m : \sum s_i = mL - B\}$, whereas Jensen's inequality places the unique global maximum at $s_i = L - B/m$. Since $C_{\mathrm{tail}}(x_i)$ strictly increases in $x_i$, $\min \max_i C_{\mathrm{tail}}(x_i)$ is also uniquely attained at $x_i = B/m$. (Note that $C_{\max}$ cannot be replaced by nearest-rank P99 in general: for $m = 100$, $B = L$, LRU leaves 99 trajectories untouched so its nearest-rank P99 is 0, whereas Tail-RR has positive P99.) For (2), $C_{\mathrm{head}}(x_i) = \int_0^{x_i}(\alpha + \beta u)\,du = \alpha x_i + \frac{\beta}{2}x_i^2$ is strictly convex ($C_{\mathrm{head}}'' = \beta > 0$), so Jensen's inequality implies $x_i = B/m$ uniquely minimizes both $C_{\mathrm{tot}}$ and $C_{\max}$. Substituting $B = L$ and dividing gives all ratios directly.

**Shared-Prefix Scope and Closed-Loop Consequence.** Theorem 2 requires pairwise disjoint KV blocks so that evicting $x_i$ blocks from each trajectory frees $\sum_i x_i = B$ distinct physical blocks (if trajectories share a common prefix, evicting a shared head block frees only one physical slot while triggering recomputation on multiple trajectories—a shared-system-prompt regime analyzed separately in Theorem 3). In a closed-loop server with prefill service rate $\mu_{\mathrm{FLOP}}$, per-turn recomputation cost $\bar{C}$, session arrival rate $\lambda_{\mathrm{session}}$ (sessions/s), mean $\bar{T}$ turns/session, and think time $Z$ between consecutive turns (with immediate exit after the final turn, so a $T$-turn session incurs $T - 1$ think intervals), stable steady-state Little's Law concurrency is $N = \lambda_{\mathrm{turn}}\bar{R} + \lambda_{\mathrm{session}}(\bar{T} - 1)Z$ [2], where $\lambda_{\mathrm{turn}} = \bar{T}\lambda_{\mathrm{session}}$ (turns/s) is the turn processing rate. `Tail-RR`'s concave-tail compute inflation directly raises GPU utilization $\lambda_{\mathrm{turn}}\bar{C}/\mu_{\mathrm{FLOP}}$ and queueing wait $\bar{R}$, which can erase or even reverse `Tail-RR`'s open-loop tail-latency advantage in end-to-end P99 TTFT (Section 5.5).

We now turn to online competitive analysis, proving that depth-oblivious eviction policies suffer quadratic blowup in $k$ and $\beta/\alpha$ whereas bounded adaptive Landlord remains cost-independent.

**Theorem 3** (Quadratic Competitive Blowup of Depth-Oblivious Policies). *Under cost $c(i) = \alpha + \beta i$, each of: (i) `Radix-LRU` and (ii) hit-refreshed `Radix-RR` (round-robin over idle leaves re-enqueued to the queue tail on hit) for every even capacity $k = 2d \ge 4$, and (iii) multi-block pinned `Gap-SIEVE` [14] (FIFO list tail-to-head with 1-bit `visited` flag and scanning `hand`, regardless of intra-request insertion order) for every even capacity $k = 2d \ge 6$, incurs asymptotic competitive ratio*

$$\mathrm{CR}(A) \ge \frac{k}{2} + \frac{\beta}{4\alpha}k(k - 2) = \Omega\left(k + \frac{\beta}{\alpha}k^2\right), \tag{12}$$

*even against Prefix-Closed OPTPC.*

*Proof.* Construct a shared-system-prompt branching tree with: (i) a shared root chain $R = (r_0, \ldots, r_{d-1})$ of length $d = k/2$; (ii) $m = d - 1$ distinct single-block leaves $h_1, \ldots, h_m$ attached to $r_{d-1}$ at depth $d$ (cost $\alpha + \beta d$ each); and (iii) two depth-0 blocks $a, b$ (cost $\alpha$). After warming with $(R, h_1), \ldots, (R, h_m), a$, repeat $P$ phases; in phase $t \ge 1$ ($s_t = b$ for odd $t$, $s_t = a$ for even $t$), issue the $(m + 2)$-request cycle:

$$s_t, (R, h_1), (R, h_2), \ldots, (R, h_m), s_t.$$

OPTPC pins $R$ ($d$ slots) and $h_1, \ldots, h_m$ ($d - 1$ slots), alternating $a \leftrightarrow b$ in the single remaining slot for exact post-warmup cost $\alpha$ per phase.

*(i) `Radix-LRU` (1-phase invariant):* At the start of phase $t$, cache holds $R \cup \{h_1, \ldots, h_m, s_{t-1}\}$ with leaves ordered oldest-to-newest $(h_1, \ldots, h_m, s_{t-1})$. Request $s_t$ misses ($\alpha$) and evicts $h_1$; each $(R, h_j)$ pins $R$, misses on $h_j$ ($\alpha + \beta d$), and evicts $h_{j+1}$ (with $(R, h_m)$ evicting $s_{t-1}$). The trailing hit on $s_t$ refreshes $s_t$ to MRU at cost 0, restoring $(h_1, \ldots, h_m, s_t)$. Per-phase cost is $\alpha + m(\alpha + \beta d)$.

*(ii) Hit-refreshed `Radix-RR` (1-phase invariant):* Maintain the leaf FIFO queue front-to-back as $[h_1, \ldots, h_m, s_{t-1}]$. Request $s_t$ pops $h_1$ and enqueues $s_t$; each $(R, h_j)$ pops $h_{j+1}$ (and $s_{t-1}$ for $j = m$) and enqueues $h_j$. The trailing hit on $s_t$ re-enqueues $s_t$ to the back, restoring $[h_1, \ldots, h_m, s_t]$ with identical per-phase cost $\alpha + m(\alpha + \beta d)$.

*(iii) Multi-block pinned `Gap-SIEVE` ($k \ge 6$, 2-phase periodic invariant):* List items oldest-to-newest with `(id, visited)`. Because $k \ge 6$ implies $m = d - 1 \ge 2$, the warmup $(R, h_1), \ldots, (R, h_m), a$ hits $R$ at least once, establishing $R(1)$ regardless of intra-request insertion order (whereas at $k = 4$, $m = 1$, $R$ is touched only once and stays $R(0)$ under prefix-order insertion). Thus after warmup, the list contains $R(1)$ alongside $h_1(0), \ldots, h_m(0), a(0)$ with `hand` at the oldest entry. In phase 1 ($s_1 = b$), $b$ clears $R$'s visited bits, evicts $h_1$, and appends $b(0)$; $(R, h_1) \ldots (R, h_m)$ restore $R(1)$, evict $h_2, \ldots, h_m, a$, and leave `hand` at $b$; trailing hit $b$ sets $b(1)$. In phase 2 ($s_2 = a$), $a$ clears $b(1) \to b(0)$ and evicts $h_1$; $(R, h_1) \ldots (R, h_m)$ evict $h_2, \ldots, h_m, a$, placing `hand` at $h_1$; trailing $a$ misses ($\alpha$) and evicts $h_1$. From phase $t = 3$ onward, verify the exact 2-phase invariant: before every odd phase $2q + 1$ ($s = b$), the list holds $R(1), b(1), h_2(0), \ldots, h_m(0), a(0)$ with `hand` at $h_2$: leading $b$ hits (0, keeping $b(1)$), $(R, h_1) \ldots (R, h_m)$ miss on all $m$ leaves (evicting $h_2, \ldots, h_m, a$ and landing `hand` at $h_1$), and trailing $b$ hits (0), costing $m(\alpha + \beta d)$ and leaving $R(1), b(1), h_1(0), \ldots, h_m(0)$ with `hand` at $h_1$. In the subsequent even phase $2q + 2$ ($s = a$), leading $a$ misses ($\alpha$, evicting $h_1$), $(R, h_1) \ldots (R, h_m)$ miss on all $m$ leaves (evicting $h_2, \ldots, h_m, a$ and landing `hand` at $h_1$), and trailing $a$ misses again ($\alpha$, evicting $h_1$), costing $2\alpha + m(\alpha + \beta d)$ and restoring the exact odd-phase invariant. Across every 2-phase pair, `Gap-SIEVE` pays $2(\alpha + m(\alpha + \beta d))$ against OPTPC's $2\alpha$.

Taking $P \to \infty$ absorbs the constant warmup cost $C_{\mathrm{cold}}$ and gives $\frac{\alpha + m(\alpha + \beta d)}{\alpha} = \frac{k}{2} + \frac{\beta}{4\alpha}k(k - 2)$ for all three policies.

**Theorem 4** (Cost-Independent Competitiveness of Exact-Min `Gap-APL`). *Consider exact-minimum `Gap-APL` in Regime II, where upon every load or hit of block $u$ at depth $d_u$, its Landlord credit is refreshed to $m_u \cdot c(d_u)$ with $r_{\min} \le m_u \le M_{\max}$ ($0 < r_{\min} \le M_{\max}$), and $m_u$ is non-decreasing upon cache hits. Even under multi-block serving pinning ($L_t \le k$) and batch eviction before loading (Algorithm 1), for every request sequence $\sigma$ and every $(\alpha, \beta)$:*

$$\mathrm{Cost}_{\mathrm{Gap\text{-}APL}}(\sigma) \le \frac{M_{\max}}{r_{\min}} \cdot k \cdot \mathrm{OPTGT}(\sigma) + \mathrm{const}. \tag{13}$$

*Proof.* Define virtual remaining credit $c_r(u) \triangleq \max(0, \mathrm{key}(u) - L_{\mathrm{clk}}) \in [0, M_{\max}c(d_u)]$ for $u \in \mathrm{ALG}$ and $c_r(u) \triangleq 0$ for $u \notin \mathrm{ALG}$, with non-negative potential

$$\Phi \triangleq \frac{k}{r_{\min}}\sum_{u \in \mathrm{OPT}}\left(M_{\max}c(d_u) - c_r(u)\right) + \frac{k - 1}{r_{\min}}\sum_{u \in \mathrm{ALG}} c_r(u). \tag{14}$$

For each multi-block request $r_t$ ($|r_t| \le k$), first let OPT execute its evictions and loads so that $r_t \subseteq \mathrm{OPT}$ and $|\mathrm{OPT}| \le k$: each OPT eviction gives $\Delta\Phi \le 0$, and each OPT load of $q$ increases $\Phi$ by at most $\frac{M_{\max}}{r_{\min}} k \cdot c(d_q)$. Next, let $q_{\mathrm{miss}} = |r_t \setminus \mathrm{ALG}|$ be the number of misses for ALG, and consider the batch eviction loop (`while` $|\mathrm{ALG}| + q_{\mathrm{miss}} > k$ before loading misses; Algorithm 1). Because all $q_{\mathrm{miss}} \ge 1$ missing blocks of $r_t$ lie in $\mathrm{OPT} \setminus \mathrm{ALG}$ while $|\mathrm{OPT}| \le k$, at every loop iteration we have: (i) $a \triangleq |\mathrm{ALG} \cap \mathrm{OPT}| \le k - q_{\mathrm{miss}} \le k - 1$; and (ii) $|\mathrm{ALG} \setminus \mathrm{OPT}| = |\mathrm{ALG}| - a > (k - q_{\mathrm{miss}}) - a \ge 0$, hence $|\mathrm{ALG} \setminus \mathrm{OPT}| \ge 1$. Moreover, every $u \in \mathrm{ALG} \setminus \mathrm{OPT}$ satisfies $u \notin r_t$ (as $r_t \subseteq \mathrm{OPT}$) and is therefore unpinned. Advancing $L_{\mathrm{clk}}$ by $\delta = \min_{v \in \mathrm{ALG} \setminus r_t} c_r(v)$ decreases $c_r(u)$ by the full $\delta$ for every $u \in \mathrm{ALG} \setminus \mathrm{OPT}$, and by $\delta_u \in [0, \delta]$ for every $u \in \mathrm{ALG} \cap \mathrm{OPT}$:

$$\Delta\Phi = \frac{1}{r_{\min}}\sum_{u \in \mathrm{ALG} \cap \mathrm{OPT}}\delta_u - \frac{k - 1}{r_{\min}}|\mathrm{ALG} \setminus \mathrm{OPT}|\delta \le \frac{a - (k - 1)}{r_{\min}}\delta \le 0, \tag{15}$$

since $a \le k - 1$ (valid identically for both batch and one-by-one eviction). Evicting the zero-credit victim gives $\Delta\Phi = 0$. Subsequently loading each miss $q \in r_t \setminus \mathrm{ALG} \subseteq \mathrm{OPT}$ pays $c(d_q)$ and sets $c_r(q) = m_q c(d_q) \ge r_{\min}c(d_q)$, giving $\Delta\Phi = -\frac{m_q}{r_{\min}}c(d_q) \le -c(d_q)$, so $\Delta\mathrm{ALG} + \Delta\Phi \le 0$. Finally, on each hit $q \in r_t \cap \mathrm{ALG} \subseteq \mathrm{OPT}$, $m_q$ is non-decreasing so $\Delta c_r(q) \ge 0$ and $\Delta\Phi = -\frac{\Delta c_r(q)}{r_{\min}} \le 0$. Telescoping over $\sigma$ completes the proof.

## 4 Adaptive-Prefix-Landlord (APL)

Pure `Landlord` ($m_u \equiv 1$) guarantees $k$-competitiveness, yet real LLM traces exhibit drastically different single-turn pollution rates: on coding/agent gateways (`freeinference`, `Mooncake`), many long one-shot prompts are never reused and pollute a cost-weighted cache if granted full credit $c(d)$; on conversational proxies (`chutes`), turn-0 prompts exhibit high continuation rates, so static admission filters prematurely drop active sessions.

`Adaptive-Prefix-Landlord (APL)` addresses both extremes with a **single fixed default configuration** (zero workload-specific tuning) via a 2-float self-correcting expected-value credit heuristic and a bounded $O(k)$ FIFO ghost queue $G$ (Algorithm 1):

- **Online Self-Correcting Feedback:** `APL` maintains EWMA reuse-rate estimates $\hat{p}_{\mathrm{new}}$ (for blocks admitted unverified) and $\hat{p}_{\mathrm{ver}}$ (for verified blocks) using fixed smoothing $η = 2^{-11}$. Upon evicting $v$, its binary reuse outcome $I[\mathrm{hits}(v) ≥ 1]$ updates $\hat{p}_{\mathrm{new}}$ or $\hat{p}_{\mathrm{ver}}$, and $v$ enters $G$. If an evicted block reappears in $G$ (*ghost rescue*), `APL` nudges $\hat{p}_{\mathrm{new}} \leftarrow (1 - η)\hat{p}_{\mathrm{new}} + η$, counteracting over-filtering.
- **Bounded Multiplier:** Unverified blocks receive discounted credit $\hat{r} \cdot c(d)$ with $\hat{r} = \mathrm{clamp}(\hat{p}_{\mathrm{new}} / \max(0.05, \hat{p}_{\mathrm{ver}}), r_{\min}, 1.0)$ ($r_{\min} = 0.08$). Verified blocks (hits or ghost rescues) receive $\min(M_{\max}, 1 + 0.2\ln(1 + \mathrm{hits})) \cdot c(d)$ ($M_{\max} = 2.0$). Because $m_u \in [0.08, 2.0]$ is bounded and non-decreasing on hits, exact-min `Gap-APL` satisfies Theorem 4 with factor $25k$, invariant to $(\alpha, \beta)$ and $L$.
- **Unified Algorithm Across Scales:** Every experiment uses the exact same Algorithm 1 credit, EWMA, and ghost rules ($\eta = 2^{-11}$, $r_{\min} = 0.08$, $M_{\max} = 2.0$); only victim selection adapts to simulation scale: exact min-heap in Theorem 3's adversarial verifier (Figure 5a), $S = 128$ single-block sampling in the closed-loop queue (Figure 4), and $S = 128$ micro-batch-16 sampling (matching `PrefixSim`'s batched `evict n`) for 1.26B-block production traces (Table 1). `Radix-APL` maintains an exact prefix-tree leaf min-heap using **Parallel-Decay**: all blocks of $r_t$ are anchored at $r_t$'s $L_{\mathrm{clk}}$ without resetting parent leases upon child eviction. As Section 5.6 shows, resetting parent keys on child eviction causes a *Zombie-Tail Effect* where dead trajectories linger for $\Theta(L^2)$ clock ticks; Parallel-Decay eliminates this pathology ($+3.3$ to $+6.4$ pp CSR).

**Algorithm 1** Adaptive-Prefix-Landlord (`APL`)

```text
1: State: Cache C (cap. k), bounded FIFO ghost ID set G (cap. k, stores IDs only), clock L_clk ← 0, EWMAs p̂_new ← 0.5, p̂_ver ← 0.9, fixed defaults η = 2^-11, r_min = 0.08, M_max = 2.0.
2: function ServeRequest(r_t = (b_0, . . . , b_{L−1}))
3:   Probe and pin resident blocks of r_t; needed ← |C| + misses − k.
4:   while needed > 0 do
5:     Select unpinned victim v with min key[v] (leaf min-heap in Radix-APL; exact-min in Thm. 4; S=128 sample in Gap-APL).
6:     L_clk ← max(L_clk, key[v]).
7:     y ← I[hits[v] ≥ 1]; update p̂_new (if unv[v] = 1) or p̂_ver (if unv[v] = 0) with η.
8:     Evict v from C (in Radix-APL, decrement parent's child count and push parent to leaf heap if it becomes a leaf, keeping its existing key); push v to G; needed ← needed−1.
9:   end while
10:  r̂ ← clamp(p̂_new / max(0.05, p̂_ver), r_min, 1.0). ▷ snapshot for r_t
11:  Order I ← (L−1, . . . , 0) in Gap-APL; (0, . . . , L−1) in Radix-APL.
12:  for i ∈ I do
13:    g ← (b_i ∉ C) ∧ (b_i ∈ G).
14:    if g then p̂_new ← (1 − η)p̂_new + η. ▷ affects r̂ on r_{t+1}
15:    end if
16:    if b_i ∉ C then
17:      Insert b_i; hits[b_i] ← 0 (ghost does not carry old counts); unv[b_i] ← 0 if g else 1.
18:    else
19:      hits[b_i] ← min(65000, hits[b_i] + 1).
20:    end if
21:    ver ← (b_i was hit) ∨ g.
22:    m ← min(M_max, 1 + 0.2 ln(1 + hits[b_i])) if ver else r̂.
23:    key[b_i] ← L_clk + m · (α + βi).
24:  end for
25:  In Radix-APL: update parent child counts along r_t (invalidating former leaf entries) and push b_{L−1} to leaf heap if it has 0 resident children.
26: end function
```

## 5 Evaluation

### 5.1 Setup and Bit-Exact Simulator Validation

Our streaming C++20/OpenMP simulator uses `libzstd` and $O(k)$-memory flat hash maps across four public production traces totaling **1.26 billion KV block accesses**:

- **Harvard** `freeinference` [4]: 327,548 requests, 656.2M block accesses (16 tok/blk, max 16,374 blocks $\approx 262$K ctx), coding/agent traffic; `qwen3coder30b` `blksz 16` ($\alpha = 865$, $\beta = 2$).
- **Harvard** `chutes` [4]: 515,817 requests, 603.6M block accesses (16 tok/blk, 139.5M unique blocks), chat/roleplay; same cost model ($\alpha = 865$, $\beta = 2$).
- **Mooncake** `Conv` & `Tool` [7]: 12,031 / 23,608 requests (512 tok/blk, max 247 blocks $\approx 126$K ctx), MoE cost $\alpha = 10$, $\beta = 1$.

On `freeinference` at $k = 16$k ($\alpha = 865$, $\beta = 2$), our simulator matches `PrefixSim`'s published `LRU` benchmark [4] to four decimal places: hit ratio **61.07%** (`0.6107`) and CSR **53.33%** (`0.5333`). Moreover, `Radix-LRU` and `Gap-LRU` agree to $0.0000\%$ across all 14 configurations.

### 5.2 Direct Exact-MILP Verification of Theorem 1

Because online `Radix-APL` vs. `Gap-APL` differences conflate policy mechanics with architectural constraints, we directly verify Lemma 1 and Theorem 1 via an exact Mixed-Integer Linear Program (HiGHS via `scipy.optimize.milp`, zero optimality gap) solving global $\mathrm{OPTPC}(\sigma)$ and $\mathrm{OPTGT}(\sigma)$ on *identical* prefix-tree sequences:

1. **Unit-Cost Equivalence ($\beta = 0$):** Across 500 randomized prefix trees (12–22 nodes, depth up to 6, 18–30 requests), exact MILP OPTPC, exact MILP OPTGT, and our constructive $B_{\mathrm{PC}}$ match identically with **0/500 mismatches**.
2. **Worst-Case Tight Sandwich (Figure 1a):** On Theorem 1's uncapped construction ($L ∈ \{4, 8, 12\}$, $k = L + 1$) starting from the shared warmed state $S_{\mathrm{warm}} = P ∪ \{a_0, …, a_{M-1}\}$ across $β/α ∈ [0, 5]$, exact MILP matches the theoretical lower bound $1 + \frac{β(L-1)}{2α}$ to $0.00\%$ across all 18 points (e.g., at $L = 8$, $β/α = 1$, $R = 5$: exact MILP $45/10 = \mathbf{4.50×} = \mathrm{LB}$, UB $8.00×$; at $L = 12$, $β/α = 5$, $R = 3$: exact MILP $171/6 = \mathbf{28.50×} = \mathrm{LB}$, UB $56.00×$), and starting from $S_0 = ∅$ on $W \circ σ_R$ confirms $\mathrm{OPT}(W \circ σ_R) - C_{\mathrm{warm}} = \mathrm{OPT}(σ_R ∣ S_{\mathrm{warm}})$ identically on all 18 points.
3. **Fixed Production Slices Sweeping $β/α$ (Figure 1b):** We extract dense multi-turn prefix-tree slices from `freeinference` (coarsened 256-tok superblocks, $N = 70$, $L_{\max} = 24$, $k = 30$), `Mooncake-Tool` ($N = 80$, $L_{\max} = 20$, $k = 25$), and `Mooncake-Conv` ($N = 80$, $L_{\max} = 24$, $k = 30$), fixing each trace and sweeping $β/α$ from 0 to 5. At $β = 0$, $\mathrm{OPTPC}/\mathrm{OPTGT} = \mathbf{1.0000×}$ identically on all slices. As $β/α$ rises to $5.0$, the exact offline non-cold capacity-miss ratio $(\mathrm{OPTPC} - C_{\mathrm{cold}})/(\mathrm{OPTGT} - C_{\mathrm{cold}})$ climbs monotonically to $\mathbf{3.92×}$ on `freeinference` ($+2.59$ pp exact offline CSR gap), $\mathbf{2.33×}$ on `Mooncake-Tool` ($+1.92$ pp), and $\mathbf{1.55×}$ on `Mooncake-Conv` ($+2.06$ pp). Comparing exact MILP OPTGT against our heuristic `BeladyC` baseline confirms that `BeladyC` tracks the true optimum within $0.08$–$0.48$ pp CSR across all tested slices, justifying its use as an *approximate compute-weighted offline baseline* at 1.26B-block scale.

### 5.3 Real-GPU Calibration and Theorem 2 Validation

We profiled a 28-layer `Qwen2.5-7B-Instruct` model (4-bit NF4 weights, `bf16` SDPA) on an NVIDIA RTX 5060 Laptop GPU via CUDA hardware events (Figure 2b):

1. **Depth-Linear Law ($R^2 = 0.99979$):** Across all 9 measured prefix depths (median of repeated CUDA hardware-event timings, Figure 2b), marginal 256-token prefill latency is $192.82$ ($d=0$), $201.80$ (512), $208.25$ (1024), $222.18$ (2048), $249.86$ (4096), $278.58$ (6144), $306.89$ (8192), $359.88$ (12288), and $414.13$ ms (16384, $2.15\times$ slower). Ordinary least-squares regression over all 9 points yields $T_{256}(d) = 194.614 + 0.013472\,d$ ms ($R^2 = 0.99979$, crossover $14{,}446$ tokens).
2. **Empirical Head-Recompute Stitching Fidelity:** Evicting prefix head $[0, 512)$ of a 2048-token prompt, causally recomputing $[0, 512)$, stitching onto cached $[512, 2048)$, and decoding token 2049 yields mean KV relative $L_2$ error $0.0075$ (max $0.0122$ across 28 `bf16` layers), next-token logit cosine similarity $0.999967$ (max logit abs. diff. $0.156$), and identical top-1 next token on the tested prompt.
3. **Theorem 2 Wall-Clock Ordering ($m = 4$, $L = 8192$):** Using 2048-token chunked prefill with total eviction budget $B = 8192$ tokens across $m = 4$ homogeneous trajectories, we time a single representative return (median of 4 CUDA hardware-event repeats) and multiply by 4 for `Tail-RR` and `Head-RR` to obtain estimated aggregate recomputation time: `LRU` takes **5,158.1 ms** (1 full-trajectory recomputation, representative per-return time $5{,}158.1$ ms); `Tail-RR` takes **6,292.5 ms** estimated aggregate time ($1.22\times$ `LRU`, representative per-return time $1{,}573.1$ ms); and `Head-RR` takes **3,950.5 ms** estimated aggregate time ($0.77\times$ `LRU`, representative per-return time $987.6$ ms—$5.2\times$ lower than `LRU`'s full recomputation and $1.59\times$ faster than `Tail-RR` in both metrics).

Figure 1: Direct exact-MILP verification of Theorem 1. (a) From shared warmed state $S_{\mathrm{warm}}$ ($L = 8$, $k = 9$), exact MILP matches the lower bound $1 + \frac{β(L-1)}{2α}$ to $0.00\%$ across all $β/α$ inside the tight factor-of-2 band $[\mathrm{LB}, \mathrm{UB}]$ and equals $1.00×$ at $β = 0$ (0/500 mismatches on random trees). (b) On fixed real production slices sweeping $β/α$, exact non-cold capacity-miss penalty rises monotonically from $1.00×$ to $3.92×$ (`freeinference`), $2.33×$ (`Mooncake-Tool`), and $1.55×$ (`Mooncake-Conv`).

Figure 2: (a) Analytical Theorem 2: `Tail-RR` inflates aggregate compute up to $(2 - 1/m) \times \mathrm{LRU}$, whereas `Head-RR` reverses both total compute and $C_{\max}$. (b) Real RTX 5060 `Qwen2.5-7B-Instruct` measurements confirm $c(d) = \alpha + \beta d$ ($R^2 = 0.99979$) and Theorem 2's estimated aggregate wall-clock ordering (`Tail-RR` 6.29s $>$ `LRU` 5.16s $>$ `Head-RR` 3.95s).

### 5.4 Multi-Scale Production Trace Benchmark

Table 1 and Figure 3 report all 14 (trace, capacity) benchmarks (14 online/offline policies, $\sim 51$B block operations):

1. **Concave-Tail Penalty in Production Traces:** `Radix-RR(16)` loses CSR relative to `Radix-LRU` across all moderately loaded points: $-1.73$ to $-4.29$ pp on `freeinference`, $-2.64$ to $-5.73$ pp on `chutes` (where it also raises `TurnP99` by $+21\%$ to $+28\%$ at 32k–64k), and $-1.35$ to $-1.95$ pp on Mooncake at 8k–16k.
2. **Empirical Regime Gap vs. Context Depth:** Consistent with Theorem 1's $\Theta(1 + \rho(L))$ scaling, the online CSR gap between `Radix-APL` and `Gap-APL` at 16k widens from $+1.25$ pp on short-context `chutes` ($59.93\% \to 61.18\%$) to $+9.94$ pp on 262K coding `freeinference` ($55.18\% \to 65.12\%$). (Unlike Section 5.2's exact MILP comparison, this online gap also reflects differences between leaf-heap and $S = 128$ sampled selection.)
3. **Cross-Workload Robustness Without Tuning:** On `chutes` at 32k, every prior online baseline (`S3-FIFO`, `SIEVE`, `GDSF-C`, `RR-Evict`, `RandComp`, and fixed `Gap-Landlord`) falls below `LRU` ($66.82\%$); at 64k, `S3-FIFO`, `SIEVE`, `RR-Evict`, `RandComp`, and `Gap-Landlord` fall below `LRU` ($69.35\%$), while `GDSF-C` ties `LRU` in rounded CSR ($69.35\%$, exact $69.348\%$ vs. $69.353\%$) with lower `TurnP99` ($3.06$M vs. $3.65$M). Among all evaluated online policies, only the two `Gap-APL` variants (`Gap-APL` and `Gap-APL(nG)`) strictly exceed `Radix-LRU` in CSR across all six `freeinference` and `chutes` settings (full `Gap-APL`: $61.18\%$/$67.09\%$/$69.61\%$ on `chutes`, $-28.5\%$ `TurnP99` at 16k; $+11.79$ pp CSR at `freeinference` 16k and $-39.6\%$ `TurnP99` at 64k; `Gap-APL(nG)`: $60.59\%$/$67.01\%$/$69.61\%$ on `chutes` and $+12.30$ pp CSR at `freeinference` 16k), while full `Gap-APL` beats `LRU`, `RR-Evict`, `S3-FIFO`, `SIEVE`, `RandComp`, and fixed `Gap-Landlord` on all 8 Mooncake settings. Under strict Prefix-Closure, `Radix-APL` beats `Radix-LRU` and `Radix-RR(16)` on 11/14 settings and remains within $0.52$ pp of `LRU` on `chutes` while cutting `TurnP99` by $-11.1\%$ at 16k.

Table 1: Compute-Saving Ratio (**CSR %**) and Multi-Turn P99 Recomputation (`TurnP99`, M for Harvard traces, k for Mooncake) across 4 production traces (1.26B block accesses). **Bold** marks the best online policy per regime; <u>underlined</u> marks the overall best online policy. `BeladyC*` denotes the approximate compute-weighted offline baseline. Both `Gap-APL` variants (`Gap-APL` and `Gap-APL(nG)`) strictly exceed `Radix-LRU` in CSR across all six `freeinference` and `chutes` settings.

| Trace | Cap. | Regime I: Prefix-Closed (vLLM/SGLang) | | | Regime II: Gap-Tolerant (`PrefixSim`/MSA) | | | | | | Approx. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| | | `Radix-LRU` | `Radix-RR(16)` | `Radix-APL` | `S3-FIFO` | `SIEVE` | `GDSF-C` | `RandComp` | `Gap-APL(nG)` | `Gap-APL` | `BeladyC*` |
| `freeinf.` | 16k | 53.33 / 208.5M | 51.60 / 196.0M | **55.18** / 206.7M | 55.30 / 194.8M | 54.59 / 199.9M | 64.49 / 160.0M | 65.39 / 166.6M | **65.63** / 163.0M | 65.12 / 169.2M | 72.70 / 143.9M |
| `freeinf.` | 32k | 82.31 / 146.9M | 78.02 / 112.3M | **83.96** / 122.7M | 82.84 / 129.6M | 82.62 / 131.7M | 84.21 / 91.4M | 86.68 / 86.2M | **86.69** / 85.0M | 86.65 / 87.4M | 90.64 / 58.3M |
| `freeinf.` | 64k | 92.59 / 47.5M | 90.21 / 47.3M | **92.99** / 35.5M | 92.54 / 43.4M | 92.55 / 44.1M | 92.27 / 41.0M | 93.29 / 29.7M | 93.34 / 28.8M | **93.34** / 28.7M | 94.58 / 15.7M |
| `chutes` | 16k | **59.98** / 12.83M | 54.25 / 11.87M | 59.93 / **11.40M** | 57.30 / 13.65M | 57.07 / 13.31M | 59.67 / 10.30M | 60.65 / 9.56M | 60.59 / 9.51M | **61.18** / **9.17M** | 68.37 / 4.44M |
| `chutes` | 32k | **66.82** / 5.88M | 62.34 / 7.12M | 66.30 / **5.48M** | 64.09 / 7.75M | 64.28 / 7.74M | 66.33 / 5.00M | 66.67 / 5.19M | 67.01 / 4.87M | **67.09** / **4.86M** | 71.38 / 2.13M |
| `chutes` | 64k | **69.35** / 3.65M | 66.71 / 4.68M | 69.17 / 3.68M | 68.15 / 4.94M | 68.02 / 5.28M | 69.35 / 3.06M | 69.28 / 3.62M | 69.61 / 3.31M | **69.61** / 3.33M | 72.56 / 1.64M |
| `MC-Conv` | 2k | 2.13 / 15.0k | 2.81 / 13.5k | **6.26** / 12.0k | 4.71 / 13.5k | 2.75 / 14.8k | 4.40 / 12.8k | 4.05 / 13.0k | 5.56 / 11.8k | **6.32** / 11.9k | 22.88 / 5.7k |
| `MC-Conv` | 4k | 4.91 / 14.8k | 6.37 / 12.2k | **9.48** / 11.6k | 9.50 / 12.2k | 5.31 / 13.5k | 10.26 / 9.7k | 9.16 / 10.7k | **10.56** / 9.6k | 9.88 / 10.1k | 28.96 / 3.8k |
| `MC-Conv` | 8k | 13.78 / 12.2k | 11.88 / 9.7k | **15.22** / 9.8k | 15.55 / 10.5k | 9.17 / 12.2k | **17.33** / 7.2k | 15.80 / 8.6k | 16.33 / 7.2k | 16.58 / 8.3k | 32.59 / 2.7k |
| `MC-Conv` | 16k | 21.72 / 10.1k | 19.77 / 6.7k | **23.92** / **5.1k** | 20.14 / 8.9k | 14.88 / 10.5k | **24.98** / 5.0k | 24.19 / 5.4k | 22.81 / 6.2k | 24.71 / 5.3k | 32.81 / 2.7k |
| `MC-Tool` | 2k | 16.79 / 5.0k | 17.62 / 4.9k | **20.62** / 4.3k | 19.20 / 4.4k | 17.26 / 4.9k | 19.29 / 4.6k | 18.96 / 4.6k | 20.24 / 4.4k | **20.98** / **4.3k** | 35.72 / 2.0k |
| `MC-Tool` | 4k | 19.49 / 4.6k | 21.26 / 4.0k | **23.86** / 3.6k | 23.93 / 3.8k | 19.75 / 4.4k | 24.96 / 3.3k | 23.92 / 3.5k | **24.99** / 3.6k | 24.34 / 3.5k | 40.80 / 1.3k |
| `MC-Tool` | 8k | 28.11 / 3.0k | 26.76 / 3.2k | **29.88** / 2.4k | 29.23 / 2.7k | 23.32 / 3.8k | **31.50** / 2.3k | 30.12 / 2.4k | 30.36 / 2.4k | 30.83 / 2.4k | 42.60 / 1.2k |
| `MC-Tool` | 16k | 35.28 / 2.0k | 33.59 / 2.2k | **37.23** / **1.7k** | 33.68 / 2.3k | 28.61 / 2.8k | **37.90** / 1.7k | 37.19 / 1.8k | 36.19 / 1.8k | 37.73 / **1.7k** | 42.60 / 1.2k |

4. **Automatic $\hat{p}_{\mathrm{new}}$ Adaptation:** Under a single fixed default configuration, $\hat{p}_{\mathrm{new}}$ self-adjusts $16\times$: from $0.048$–$0.081$ on heavily polluted `freeinference` (16k), to $0.122$–$0.202$ on Mooncake, to $0.623$–$0.795$ on high-continuation `chutes`.

### 5.5 Closed-Loop Metastability (20-Seed True-CRN + No-Burst Control)

We simulate a closed-loop FCFS prefill queue ($k = 1200$, $\alpha = 5$, $\beta = 1$, $\mu_{\mathrm{FLOP}} = 6 \times 10^4$/s, mean think time $Z = 2.5$ s) driven by an exogenous piecewise-constant non-homogeneous Poisson *session arrival rate* $\lambda_{\mathrm{session}}$ (sessions/s) across **20 paired true common-random-number (CRN) seeds** per $\lambda_{\mathrm{session}}$. To guarantee strict CRN with zero cross-policy RNG coupling, we pre-generate the entire exogenous session trace—every session's arrival timestamp (switching rate cleanly at burst boundaries $t = 40, 55$ s), turn count, block lengths, and per-turn think times—once per seed before invoking any cache policy (`Gap-APL` uses exact Algorithm 1 with $S = 128$ single-block sampling on an independent `policy` rng). Nominal steady-state turn rate is $\bar{T}\lambda_{\mathrm{session}}$ ($\bar{T} = 5.0$ on homogeneous agents; $\bar{T} = 3.05$ on the heterogeneous mix: 45% 1-turn, 35% 4-turn, 20% 6-turn); we also report measured post-burst completed turn rate $\hat{\lambda}_{\mathrm{turn}}$ in $t \in [80, 140]$ s. Comparing a 15-second $2\times$ burst ($t \in [40, 55]$ s) against a **no-burst control** (3,800 runs total; Figure 4), we define persistent collapse as post-burst P99 TTFT $> 5.0$ s or max queue depth $> 50$:

- **Queueing Erodes and Can Reverse `RR-Evict`'s P99 Benefit:** On homogeneous agents at $\lambda_{\mathrm{session}} = 0.8$ sessions/s (measured $\hat{\lambda}_{\mathrm{turn}} = 3.64$ turns/s), `Radix-RR`'s concave-tail compute inflation drops post-burst CSR by $-13.1$ pp below `Radix-LRU` ($56.5\%$ vs. $69.6\%$), raising mean TTFT by $+23.1\%$ ($0.054$s vs. $0.043$s) and reversing end-to-end P99 TTFT to *worse* than `LRU` ($0.130$s vs. $0.113$s; median P99 $0.118$s vs. $0.095$s). At $\lambda_{\mathrm{session}} = 1.0$–$1.2$ sessions/s ($\hat{\lambda}_{\mathrm{turn}} = 4.94$–$6.11$ turns/s), `Radix-RR` loses $12.3$–$16.3$ pp CSR and inflates mean TTFT by $+12.3\%$ to $+23.7\%$, while queueing erases its open-loop tail benefit so end-to-end P99 essentially ties `LRU` ($0.177$s vs. $0.177$s at $1.0$; $0.264$s vs. $0.267$s at $1.2$). By contrast, `Gap-APL` sustains $53.6\%$ CSR and cuts P99 TTFT by $-32\%$ to $0.180$s at $\lambda_{\mathrm{session}} = 1.2$.
- **Burst-Triggered Metastability Confirmed by No-Burst Control:** On homogeneous agents at $\lambda_{\mathrm{session}} = 2.2$ sessions/s (nominal $11.0$ turns/s; measured $\hat{\lambda}_{\mathrm{turn}} = 11.02$ no-burst vs. $11.88$–$11.90$ burst), **no-burst collapse is 0/20 (0%) for all five policies** (mean TTFT $0.36$–$0.46$s), jumping to 9/20 (45%) post-burst across all five policies, with `Gap-APL` retaining the highest CSR ($2.1\%$ vs. $0.1\%$ `LRU`) and lowest mean ($2.48$s vs. $2.66$s) and P99 TTFT ($3.82$s vs. $4.00$s). Under heterogeneous skew + 45% single-turn floods at $\lambda_{\mathrm{session}} = 4.0$ ($\hat{\lambda}_{\mathrm{turn}} = 12.92$–$13.18$), `Gap-APL` incurs 0/20 collapses (vs. 1/20 others), $34.7\%$ CSR ($4.8\times$ `LRU`'s $7.2\%$), and $-37.5\%$ P99 TTFT ($1.06$s vs. $1.70$s `LRU`). At $\lambda_{\mathrm{session}} = 4.5$ (nominal $13.7$ turns/s; measured $\hat{\lambda}_{\mathrm{turn}} = 13.79$–$13.84$ no-burst vs. $14.96$–$15.05$ burst; Figure 4b), **no-burst collapse is 0/20 for all five policies**; post-burst, `Gap-APL` lowers collapse to 9/20 (45%) vs. 11/20 (55%) for all four other policies, retaining $15.0\%$ CSR ($12.0\times$ `LRU`'s $1.3\%$) and the lowest mean ($1.58$s vs. $2.24$s `LRU`) and P99 TTFT ($2.89$s vs. $3.56$s `LRU`; median $2.84$s vs. $4.17$s).

Figure 3: Compute-Saving Ratio (CSR %) across 4 production traces (1.26B block accesses). Both `Gap-APL` variants (`Gap-APL` and `Gap-APL(nG)`, Table 1) strictly exceed `Radix-LRU` in CSR across all six `freeinference` and `chutes` settings.

Figure 4: 20-seed true-CRN (pre-generated exogenous trace) closed-loop metastability with no-burst controls (3,800 runs; exact Algorithm 1 with $S = 128$ single-block sampling; collapse defined as post-burst P99 TTFT $> 5$s or max queue $> 50$). (a) Homogeneous agents ($\bar{T} = 5.0$): no-burst collapse is 0/20 at $\lambda_{\mathrm{session}} = 2.2$ sessions/s vs. 9/20 post-burst for all policies. (b) Heterogeneous skew + 1-turn floods ($\bar{T} = 3.05$): at $\lambda_{\mathrm{session}} = 4.5$ sessions/s (no-burst 0/20 all), `Gap-APL` lowers collapse to 9/20 vs. 11/20 for all four baselines while cutting P99 TTFT from 3.56s to 2.89s.

### 5.6 Adversarial Verification and Component Ablations

**Exact Theorem 3 Verification (Figure 5a).** Running Theorem 3's branching tree at $k = 128$ across $β/α ∈ \{0.2, 1.0, 5.0\}$ ($P = 40$ phases, reporting post-warmup steady-state ratios, which equal the asymptotic empty-cache ratios as $P → ∞$; full-sequence ratio including $C_{\mathrm{cold}} = 30{,}368α$ is $27.6×$ at $P = 40$) matches $\frac{k}{2} + \frac{β}{4α}k(k - 2)$ to $0.00\%$ error: `Radix-LRU`, `Radix-RR`, and multi-block pinned `Gap-SIEVE` reach **870.4**$×$, **4,096.0**$×$, and **20,224.0**$×$. Empirically, `S3-FIFO` reaches **19,726.5**$×$ at $k = 128$, $β/α = 5$, whereas exact-min `Radix-Landlord` and exact-min `Gap-APL` (running the exact Algorithm 1 credit rule on a min-heap) both sit strictly invariant at $1.0×$ (`Gap-Landlord`: $2.0×$). Across 1,200 randomized red-team prefix-tree workloads ($k = 64$, $α = β = 1$) evaluated by cost relative to the approximate offline baseline `Gap-BeladyComp` (`BeladyC*`), `Gap-APL` ranks #1 in mean ratio ($1.54×$) and ties `Gap-Landlord` for #1 in worst-case ratio ($11.75×$) vs. `Gap-Landlord` ($1.67×$/$11.75×$), `RandComp` ($1.62×$/$14.08×$), `S3-FIFO` ($2.07×$/$34.40×$), `Radix-LRU` ($2.50×$/$34.59×$), and `SIEVE` ($2.37×$/$171.25×$). (Because `BeladyC*` has cost $≥ \mathrm{OPTGT}$, ratios relative to `BeladyC*` are lower bounds on ratios relative to exact OPTGT.)

**3-Stage `APL` Component Ablation & Ghost-Rescue Tradeoff (Figure 5b).** To isolate where `Gap-APL`'s gains originate—and when ghost feedback helps versus hurts—we evaluated fixed-multiplier `Gap-Landlord` ($m \equiv 1$, $S = 128$) across all 14 production benchmarks:

- **Fixed Landlord ($m \equiv 1$)** captures depth weighting but still falls below `LRU` on `chutes` 32k ($66.74\% < 66.82\%$) and 64k ($69.34\% < 69.35\%$) and trails on single-turn floods (`freeinference` 16k: $64.33\%$; `MC-Conv` 2k: $3.87\%$).
- **Adding EWMA without ghost (`Gap-APL(nG)`)** strongly suppresses single-turn pollution ($+1.30$ pp on `freeinference` 16k; $+1.69$ pp on `MC-Conv` 2k; $+1.48$ pp on `MC-Tool` 2k), but can over-filter returning sessions at larger capacities ($-1.32$ pp on `MC-Conv` 16k; $-0.97$ pp on `MC-Tool` 16k; $-0.12$ pp on `chutes` 16k).
- **Adding bounded ghost rescue (`Gap-APL`)** trades a modest cost on tight, flood-heavy caches for uniform cross-regime protection: on `freeinference` 16k, occasional ghost rescues slow $\hat{p}_{\mathrm{new}}$'s downward adaptation so both `Gap-APL(nG)` ($65.63\%$/$163.0$M) and `RandComp` ($65.39\%$/$166.6$M) dominate full `Gap-APL` ($65.12\%$/$169.2$M) on both CSR and `TurnP99`. At `MC-Conv` 4k, `Gap-APL(nG)` likewise beats full `Gap-APL` on both metrics ($10.56\%$/$9.6$k vs. $9.88\%$/$10.1$k), whereas at `MC-Tool` 4k it trades higher CSR ($24.99\%$ vs. $24.34\%$) for slightly worse `TurnP99` ($3.6$k vs. $3.5$k), and `RandComp` trails full `Gap-APL` in CSR at both 4k points. Conversely, on high-continuation and larger-capacity workloads, ghost rescue eliminates EWMA over-filtering ($+1.91$ pp on `MC-Conv` 16k; $+1.54$ pp on `MC-Tool` 16k; $+0.60$ pp on `chutes` 16k), enabling full `Gap-APL` to strictly beat `Gap-Landlord` on **14/14** configurations and `LRU` on **14/14** configurations.

**Eliminating the Zombie-Tail Effect (Figure 5c).** In `Radix-APL`, resetting a parent's credit to $L_{\mathrm{clk}} + m \cdot c(d)$ on child eviction causes dead $L$-block trajectories to linger for $\Theta(L^2)$ clock ticks. Parallel-Decay removes this pathology and recovers **+3.3 to +6.4 pp** CSR across all four traces.

## 6 Related Work and Limitations

### Related Work

Classical weighted caching introduced `GreedyDual`/`Landlord` [12, 13] (establishing cost-independent $k$-competitiveness for single-item requests) and `GDSF` [1], while modern $O(1)$ caches introduced `S3-FIFO` [11] and `SIEVE` [14]. In LLM serving, vLLM [3], SGLang [15], Mooncake [7], and Alibaba's study [9] established prefix caching at scale. Two closely related predictive/utility-aware systems are **Marconi** [5] (which combines reuse likelihood and recomputation savings for hybrid-LLM prefix admission and eviction) and **LPC** [10] (which trains a lightweight session-continuation predictor over conversation content to guide eviction). Compared to `Marconi` and `LPC`, `APL` uses no content model or workload-specific tuning—relying solely on a 2-float online reuse-rate feedback loop plus bounded ghost rescue—while providing a formal cost-independent competitive ratio under multi-block pinning. Closest to our setting are `PrefixSim` [4] (which introduced weighted offline ILPs, `PartialNode RandomCompute`, and shallow-first eviction in modified vLLM), `AsymCache` [8] (MSA non-contiguous reuse kernels), `RR-Evict` [6] (tail-chunk round-robin eviction), and Huang and Liu [2] (real-engine metastable degradation). Our distinct theoretical contributions are: (i) the tight $\Theta(1 + \rho(L))$ offline-optimal Price of Prefix-Closure (Theorem 1), (ii) the exact concave-tail vs. convex-head quantitative conservation law (Theorem 2), and (iii) per-policy quadratic lower bounds alongside multi-block pinned adaptive Landlord competitiveness (Theorems 3–4).

### Limitations

First, Theorem 4 covers exact-minimum `Gap-APL`, whereas our 1.26B-block evaluation uses $S = 128$ sampling (and `APL` relies on fixed default constants $\eta, r_{\min}, M_{\max}$ rather than being strictly constant-free). Second, our production benchmark evaluates single-tier HBM caching via `PrefixSim`'s cost model; realizing Regime II gains in end-to-end serving requires low-overhead MSA kernels [8] and direct engine integration alongside `PartialNode RandomCompute`. Third, our GPU fidelity check evaluates one 2048-token prompt's next-token logits in 4-bit/`bf16` rather than full multi-turn generation benchmarks; extending the Price of Prefix-Closure to multi-tier HBM–DRAM–SSD hierarchies (where I/O cost is depth-independent while recomputation grows with $d$) remains exciting future work.

Figure 5: (a) Exact Theorem 3 post-warmup verification at $k = 128$ (`Gap-APL` uses exact min-heap Algorithm 1; `S3-FIFO` measured empirically). (b) 3-stage component ablation ($\Delta\mathrm{CSR}$ vs. fixed $m \equiv 1$ `Gap-Landlord`, $S = 128$ batched): EWMA suppresses floods while ghost rescue eliminates over-filtering. (c) Parallel-Decay eliminates the Zombie-Tail Effect in `Radix-APL` ($+3.3$ to $+6.4$ pp).

## 7 Conclusion

Under Transformer depth-linear prefill cost $c(d) = \alpha + \beta d$, enforcing prefix-closure imposes an unavoidable, tight $\Theta(1 + \rho(L))$ worst-case offline recomputation tax even for omniscient oracles (zero at $\beta = 0$, with worst-case bounds growing linearly in $\rho(L)$ and non-cold penalties rising empirically across $\beta/\alpha$ on all three tested production slices), while concave suffix recomputation explains `Tail-RR`'s aggregate compute penalty and why closed-loop queueing can erase or reverse its open-loop P99 gain. Pairing these laws with `Adaptive-Prefix-Landlord` yields cost-independent theoretical competitiveness and state-of-the-art cross-workload compute savings across 1.26 billion real production KV block accesses.

## References

- [1] Pei Cao and Sandy Irani. Cost-aware WWW proxy caching algorithms. In *USENIX Symposium on Internet Technologies and Systems (USITS)*, 1997.
- [2] Wen Huang and Jack Liu. Bursts that outlast themselves: Persistent degradation in prefix-cached agent serving. arXiv:2611.13412, 2026.
- [3] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*, 2023.
- [4] Yiyu Liu, Minlan Yu, and Juncheng Yang. When fancy eviction fails: Rethinking cache replacement for LLM prefix reuse. arXiv:2609.28870, 2026.
- [5] Rui Pan, Zhuang Wang, Zhen Jia, Can Karakus, Luca Zancato, Tri Dao, Ravi Netravali, and Yida Wang. Marconi: Prefix caching for the era of hybrid LLMs. In *Proceedings of Machine Learning and Systems (MLSys)*, 2025.
- [6] Zaifeng Pan, Chris Wu, Zhengding Hu, Xinwei Qiang, Zhongkai Yu, and Yufei Ding. RR-Evict: Fine-grained prefix cache eviction beyond LRU for agentic LLM serving. arXiv:2609.32278, 2026.
- [7] Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, and Xinran Xu. Mooncake: A KVCache-centric disaggregated architecture for LLM serving. In *23rd USENIX Conference on File and Storage Technologies (FAST 25)*, 2025.
- [8] Chunan Shi, Yilei Chen, Yilin Chen, Xupeng Miao, and Bin Cui. Multi-segment attention: Enabling efficient KV-cache management for faster large language model serving. arXiv:2606.02964, 2026.
- [9] Jiahao Wang, Jinbo Han, Xingda Wei, Sijie Shen, Dingyan Zhang, Chenguang Fang, Rong Chen, Wenyuan Yu, and Haibo Chen. KVCache cache in the wild: Characterizing and optimizing KVCache cache at a large cloud provider. In *2025 USENIX Annual Technical Conference (USENIX ATC 25)*, 2025.
- [10] Dongsheng Yang, Austin Li, Kai Li, and Wyatt Lloyd. Learned prefix caching for efficient LLM inference. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2025.
- [11] Juncheng Yang, Yazhuo Zhang, Ziyue Qiu, Yao Yue, and Rashmi Vinayak. FIFO queues are all you need for cache eviction. In *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*, 2023.
- [12] Neal E. Young. The $k$-server dual and loose competitiveness for paging. *Algorithmica*, 11(6):525–541, 1994.
- [13] Neal E. Young. On-line file caching. *Algorithmica*, 33(3):371–383, 2002.
- [14] Yazhuo Zhang, Juncheng Yang, Yao Yue, Ymir Vigfusson, and K. V. Rashmi. SIEVE is simpler than LRU: an efficient turn-key eviction algorithm for web caches. In *21st USENIX Symposium on Networked Systems Design and Implementation (NSDI 24)*, 2024.
- [15] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. SGLang: Efficient execution of structured language model programs. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.
