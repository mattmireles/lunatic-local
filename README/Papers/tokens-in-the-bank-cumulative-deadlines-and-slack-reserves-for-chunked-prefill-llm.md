# Tokens in the Bank: Cumulative Deadlines and Slack Reserves for Chunked-Prefill LLM Serving

> **Paper metadata**
>
> - **Authors:** Chao Wang, Ye Liu, Siyu Li, Qing Yang, Jin Wei, Gai Liu
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-06
> - **Identifier:** arXiv:2612.10091v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.10091v1)
> - **Ingest source:** `README/Papers/pdfs/tokens-in-the-bank-cumulative-deadlines-and-slack-reserves-for-chunked-prefill-llm-serving.pdf` ([PDF](https://arxiv.org/pdf/2612.10091))
> - **Source SHA-256:** `c1125696ac7e55efbabfd8d90463227bc6383a0727b46117842c02814f045954`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — B · What can concurrent requests share without delaying active streams?
- [VelServe: Taming Decode Jitters in LLM Inference with Tail-Calibrated Scheduling](./velserve-taming-decode-jitters-in-llm-inference-with-tail-calibrated-scheduling.md) — Compare chunk admission against the worst gap of an active decoder.
- **Papers:** [DeepSpeed-FastGen: High-throughput Text Generation for LLMs via MII and DeepSpeed-Inference](./deepspeed-fastgen-high-throughput-text-generation-for-llms-via-mii-and-deepspeed.md) — cited in references (arXiv:2401.08671)
- **Papers:** [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](./flashinfer-efficient-and-customizable-attention-engine-for-llm-inference-serving.md) — cited in references (arXiv:2501.01005)

---

# Tokens in the Bank: Cumulative Deadlines and Slack Reserves for Chunked-Prefill LLM Serving

**Chao Wang**<sup>1</sup>, **Ye Liu**<sup>1</sup>, **Siyu Li**<sup>2</sup>, **Qing Yang**<sup>3</sup>, **Jin Wei**<sup>3</sup>, **Gai Liu**<sup>1</sup>

<sup>1</sup>School of Computer Science and Engineering, Central South University  
<sup>2</sup>School of Information Science and Engineering, Chongqing Jiaotong University  
<sup>3</sup>School of Computing and Artificial Intelligence, Southwest Jiaotong University

## Abstract

Chunked prefill lets a serving system mix prompt processing into decoding iterations, and deadline-aware schedulers size each chunk so that the iteration finishes before the earliest next-token deadline. Measuring that deadline from the last emitted token discards the slack a request accumulates when earlier iterations run fast, and filling the budget exactly leaves no room for mispredictions. We present RESERVOIR, which uses *cumulative* token deadlines, so that the $m$-th token after the first is due at $mD$, with a jitter cap on single gaps. Slack banked by fast iterations funds larger chunks and a reserve, sized by an online quantile of prediction residuals, that absorbs mispredictions. For time to first token (TTFT), RESERVOIR orders waiting prefills by laxity, packs several per iteration, and stops spending work on requests that provably cannot meet their deadline. Serving Qwen2.5-7B with vLLM at 85% load, RESERVOIR raises goodput by 19.9% over per-token deadlines and TTFT attainment from 69.6% to 82.7%, with the largest gains at 85–100% load. Its reserve adds up to 9.8 points of mean-SLO attainment under host stalls, although rare long stalls still exceed its target miss rate.

## 1 Introduction

Interactive LLM services stream tokens to users and are judged by two latency objectives: time to first token (TTFT), which depends on how quickly a prompt is prefilled, and time per output token (TPOT), which depends on how regularly decoding iterations complete. Continuous batching schedules work at the granularity of iterations (Yu et al., 2022; Kwon et al., 2023), and chunked prefill splits long prompts so that their processing can be mixed into decoding iterations without stalling them (Agrawal et al., 2024). How much prefill to admit into each iteration is then the central scheduling decision: too little delays first tokens, too much delays every decoding request in the batch.

Deadline-aware schedulers answer this by sizing each chunk so that the predicted iteration time fits before the earliest next-token deadline of the active requests, a design that VelServe identifies in SLO-aware schedulers (Chen et al., 2025; Datta et al., 2026). Two aspects of this rule leave performance and robustness on the table. First, the deadline is usually measured from each request’s last emitted token, so a request that has run ahead of its target for many iterations has no more budget than one that is barely on time; the slack it accumulated is discarded. Second, filling the budget exactly leaves no margin: when an iteration runs longer than predicted, because of a host stall or a misprediction, every request in the batch misses together, and long responses accumulate many such misses (Datta et al., 2026). Prefill selection, finally, is usually first-come first-served, which spends prefill work on long prompts that will miss their TTFT deadline anyway while shorter prompts behind them also miss.

We present RESERVOIR (Figure 1), which treats decoding slack as a reservoir that fills when iterations run fast and is drawn down when a large chunk is worth admitting. Each active request carries a *cumulative* deadline schedule: its $m$-th token after the first is due at $mD$, which is exactly the condition that its average token interval stays within $D$ at every point of the response, and a jitter cap $J$ bounds any single gap. The iteration budget is the earliest of these deadlines minus a *reserve*, an online estimate of the upper quantile of prediction residuals, so that mispredictions are absorbed by banked slack rather than by deadline misses. For waiting prompts, RESERVOIR orders requests by laxity, packs several into one iteration when the budget allows, and applies a futility test that identifies requests that cannot meet their TTFT deadline under any schedule, so that their work can be redirected.

Serving Qwen2.5-7B with vLLM on long-prompt workloads at 85% load, RESERVOIR raises goodput by 19.9% over the same scheduler with per-token deadlines and by 28% over a fixed chunk, mostly by meeting more first-token deadlines (82.7% against 69.6%) while keeping more than 93% of responses within their TPOT and jitter objectives. The gain is largest between 85% and 100% load and shrinks under sustained overload, the reserve recovers 3.5 to 9.8 points of attainment under mispredictions and host stalls, and the futility test never prunes a request that could have met its deadline.

Figure 1: Overview of RESERVOIR on a toy example (Appendix B). **Left:** a decoding request emits its first four tokens every 15 ms, ahead of the cumulative deadlines $kD$ with $D = 25$ ms. At 60 ms, the next cumulative deadline is 125 ms and the jitter cap is 120 ms, so the banked budget is 60 ms instead of the 25 ms a per-token deadline allows; keeping a 10 ms reserve, RESERVOIR admits a prefill chunk predicted to take 50 ms, and the 4 ms misprediction is absorbed. **Right:** waiting prefills are ordered by laxity, the time left before their TTFT deadline minus a lower bound on their remaining prefill time. $r_3$ is served first, and $r_1$ cannot meet its deadline under any schedule, so it is redirected instead of consuming prefill budget.

Our contributions are:

- **Cumulative token deadlines:** a deadline schedule with a jitter cap that banks the slack of fast iterations and provably never yields a smaller budget than per-token deadlines for requests on schedule.
- **Slack reserves:** a residual-quantile reserve kept out of every budget, which makes deadlines robust to mispredictions up to its size and is funded by banked slack rather than by smaller chunks.
- **Laxity-ordered packing with futility pruning:** TTFT-aware selection and packing of several prefills per iteration, with a futility test that is sound for any schedule.

## 2 Preliminaries

**Iteration model.** At iteration $t$, starting at time $s_t$, the scheduler runs one decoding step for every request in the active set $A_t$ and admits $c$ prefill tokens from one or more waiting requests. The iteration takes $T(n, c)$ time for $n = |A_t|$, where $T$ is nondecreasing in both arguments; a runtime provides a profiled or fitted predictor $\hat{T}$. Kernel and cache improvements change the shape of $T$ (Dao et al., 2022; Ye et al., 2025; Xiong et al.) but not the need to decide $c$.

**Per-token deadlines.** A deadline-aware chunked-prefill scheduler gives active request $i$, whose last token completed at $\ell_i$, the deadline $\ell_i + D$, and admits the largest $c$ with $\hat{T}(n, c) \le \min_i(\ell_i + D) - s_t$. With an exact predictor, this choice is safe for the next token of every active request and maximizes immediate prefill progress, and it can be found by binary search because $T$ is monotone in $c$.

**Objectives.** Request $r$ arriving at $a_r$ has a TTFT deadline $a_r + F$. Let its first token complete at $t_0$ and its $m$-th subsequent token at $t_m$. Its mean time per output token over the first $m$ intervals is $(t_m - t_0)/m$, and the request meets the *prefix-mean* TPOT objective if

$$
\frac{t_m - t_0}{m} \le D \quad \text{for every } m \ge 1,
\tag{1}
$$

which is stronger than bounding only the mean over the whole response, since it also forbids a slow start followed by a fast finish. A jitter cap $J$ additionally bounds every single interval, $t_m - t_{m-1} \le J$. A request attains its mean SLO when it meets the TTFT deadline and Equation 1, and goodput is the rate of such requests.

**Where per-token deadlines lose slack.** Suppose $D = 50$ ms and a decoding batch runs at 30 ms per iteration. After ten tokens, a request is 200 ms ahead of the prefix-mean objective, yet a per-token deadline still allows the next iteration only 50 ms, the same as for a request that is exactly on time. The 200 ms could have funded one much larger prefill chunk, or absorbed a stall, without any request missing Equation 1. Per-token deadlines thus enforce a stricter objective than the one users are promised, and pay for it with smaller chunks.

## 3 RESERVOIR

### 3.1 Cumulative Token Deadlines

Let request $i$ emit its first token at $f_i$ and, by time $s_t$, $m_i$ further tokens, the last at $\ell_i$. Its next token is due at

$$
d_i = \min\left(f_i + (m_i + 1)D,\ \ell_i + J\right),
\tag{2}
$$

where $J \ge D$ is a jitter cap. The first term is the cumulative schedule: meeting it for every token means that, after any number of tokens, the average interval since the first token is at most $D$, which is the usual definition of mean TPOT applied to every prefix of the response. The second term bounds any single gap, which keeps a stream from stalling visibly even when it is far ahead. When a request falls behind its schedule, $f_i + (m_i + 1)D < \ell_i + D$, and the deadline tightens until the request catches up.

**Joining, leaving, and heterogeneous objectives.** A request joins the active set when its prefill completes and its first token is emitted, which fixes $f_i$; its schedule then starts with zero banked slack, so a newly admitted request never borrows against tokens it has not produced. A finishing request leaves the minimum in Equation 2, which can only enlarge the budget. If the runtime preempts a request and swaps its cache out, its schedule keeps running, so on resumption the request is behind and its tight deadline gives it priority in the budget. Requests may carry their own $D_i$ and $J_i$, for example an interactive class and a batch class; the budget is the earliest deadline across classes, so a strict class automatically limits chunks only when its own slack is low.

### 3.2 Slack Reserves

The iteration budget is

$$
B_t = \min_{i \in A_t} d_i - s_t - R_t,
\tag{3}
$$

where $R_t$ is a reserve kept out of every budget, and RESERVOIR admits the largest prefill admission whose predicted time fits, found by binary search as before. The reserve tracks the $(1 - \varepsilon)$-quantile of the residual $e = T_{\text{actual}} - \hat{T}$ of recent iterations with a stochastic approximation update (Robbins and Monro, 1951),

$$
R_{t+1} = R_t + \eta\left(\mathbf{1}[e_t > R_t] - \varepsilon\right),
\tag{4}
$$

which raises the reserve after an underestimate and lowers it slowly otherwise. Under per-token deadlines, a reserve directly shrinks every chunk; under cumulative deadlines, it is paid from banked slack whenever the batch is ahead of schedule, so robustness costs chunk size only when slack runs out.

**Reserve details.** The reserve starts at a high quantile of residuals measured while profiling the cost model, so the first iterations are conservative. Residuals grow with the batch size and the admitted tokens, so RESERVOIR keeps one tracker per bucket of batch size and uses the tracker of the current bucket. The constant step $\eta$ lets the reserve follow slow changes in the residual distribution, such as a warming cache or a change in prompt mix, at the cost of fluctuations of order $\eta$ around the quantile; a cap $R_{\max}$ prevents a burst of stalls from disabling prefill entirely. Unlike a multiplicative margin on $\hat{T}$, the reserve is an additive time that does not grow with the chunk, which matches host stalls and launch jitter that occur regardless of how much prefill an iteration carries.

### 3.3 Laxity-Ordered Packing and Futility

Let $\theta = \min_{1 \le c \le C_{\max}} T(0, c)/c$ be the smallest prefill time per token the device achieves. A waiting request $r$ with $L_r$ prompt tokens left cannot finish its prefill before $s_t + L_r\theta$, so its *laxity*

$$
\lambda_r = a_r + F - s_t - L_r\theta
\tag{5}
$$

is the time it can afford to wait. RESERVOIR fills the budget in increasing order of laxity, least-laxity first, giving each request either its whole remaining prompt or the largest chunk that still fits, so that a short prompt that would finish in this iteration is not held behind a long one. A request with $\lambda_r < 0$ cannot meet its TTFT deadline under any schedule (Proposition 5); RESERVOIR stops spending prefill on it and hands it to the system’s overload policy, such as redirection to another replica or completion as a best-effort request. Algorithm 1 summarizes one iteration.

**Algorithm 1** RESERVOIR for one iteration at time $s$.

| Line | Statement |
|---|---|
| 1 | $B \leftarrow \min_{i \in A} \min(f_i + (m_i + 1)D,\ \ell_i + J) - s - R$ |
| 2 | $P \leftarrow$ waiting requests with $\lambda_r \ge 0$, by increasing $\lambda_r$ |
| 3 | Mark requests with $\lambda_r < 0$ as futile |
| 4 | $c \leftarrow 0$ |
| 5 | **for** $r \in P$ **do** |
| 6 | $\quad x \leftarrow$ largest $x \le L_r$ with $\hat{T}(\lvert A \rvert, c + x) \le B$ |
| 7 | $\quad$ admit $x$ tokens of $r$; $c \leftarrow c + x$ |
| 8 | $\quad$ **if** $x < L_r$ **then break** |
| 9 | $\quad$ **end if** |
| 10 | **end for** |
| 11 | Run the iteration; observe $e = T_{\text{actual}} - \hat{T}(\lvert A \rvert, c)$ |
| 12 | $R \leftarrow R + \eta(\mathbf{1}[e > R] - \varepsilon)$ |

**Cost of packed prefills.** A prefill chunk that starts at offset $o$ of its prompt attends to the $o$ tokens before it, so its cost grows with $o$ as well as with its length. RESERVOIR therefore queries the predictor with the offsets of all admitted chunks, $\hat{T}(n, (c_1, o_1), \ldots, (c_k, o_k))$, which is still nondecreasing in the length of the last chunk, so the binary search for each packed request remains valid. The futility constant $\theta$ is measured at offset zero; since the cost per token only grows with the offset, it remains a lower bound for every chunk.

### 3.4 Overload Behavior

When the earliest deadline is already close, the budget of Equation 3 is non-positive and RESERVOIR runs a decoding-only iteration. This happens in two situations. A request that has fallen behind its schedule has a tight cumulative deadline until it catches up, and decoding-only iterations shorter than $D$ reduce its lateness at every step (Proposition 6). Under sustained overload, many requests are behind at once and budgets stay small; RESERVOIR then degrades to the behavior of a per-token scheduler with a reserve, and the futility test directs prefill work to the requests that can still be served. As long as a decoding-only iteration takes clearly less than $D - R$, every late request recovers within a bounded number of iterations, after which on-schedule requests leave a positive budget at the start of each iteration and prefill resumes; admission control remains responsible for keeping the arrival rate within capacity.

## 4 Analysis

**Proposition 1** (Prefix means). *A request meets every cumulative deadline $f_i + mD$ for $m \ge 1$ if and only if it meets the prefix-mean objective of Equation 1.*

Cumulative deadlines are therefore not a relaxation of the promised objective but an exact implementation of it, and the jitter cap adds the only per-token constraint.

**Proposition 2** (Banked budgets). *If active request $i$ has met all of its cumulative deadlines so far, then $d_i \ge \ell_i + D$. Consequently, if every active request is on schedule, the budget of Equation 3 is at least the per-token budget $\min_i(\ell_i + D) - s_t$ with the same reserve, and it exceeds that budget by at least $\min_i(d_i - \ell_i - D) \ge 0$.*

Banking therefore never shrinks a chunk for requests on schedule, and the chunk grows by the slack of the tightest request.

**Proposition 3** (Bounded banking). *For any active set, the cumulative budget exceeds the per-token budget with the same reserve by at most $J - D$.*

The jitter cap thus bounds how far RESERVOIR departs from per-token behavior in a single iteration; with $J = D$, budgets are never larger than per-token ones, and they are smaller only for requests that are behind schedule.

**Proposition 4** (Reserve). *If the admitted work satisfies $\hat{T} \le B_t$ and the actual duration satisfies $T_{\text{actual}} \le \hat{T} + R_t$, then every active request meets the deadline $d_i$ of Equation 2. If residuals are i.i.d. and $R_t$ is at least their $(1 - \varepsilon)$-quantile, each iteration misses some deadline with probability at most $\varepsilon$.*

The reserve thus converts prediction error into consumed slack. When it is funded by banked slack, the chunk is as large as it would be without a reserve under per-token deadlines.

**Proposition 5** (Sound futility). *For any schedule that admits at most $C_{\max}$ prefill tokens per iteration, request $r$ completes its prefill no earlier than $s_t + L_r\theta$. Hence $\lambda_r < 0$ implies that $r$ cannot meet its TTFT deadline.*

The test uses only a device constant and the remaining prompt length, so it never prunes a request that some schedule could still serve on time.

**Proposition 6** (Catch-up). *Let request $i$ be late by $\Delta > 0$, that is, $\ell_i = f_i + m_iD + \Delta$, and let every subsequent iteration take at most $\tau < D$. Then the request is back on its cumulative schedule after at most $\lceil \Delta / (D - \tau) \rceil$ iterations.*

With decoding-only iterations, $\tau$ is the cost of one decoding step for the current batch, so a request recovers quickly whenever decoding alone is well within the target.

**Overhead.** Computing the budget takes the minimum of the active deadlines, which a heap maintains in $O(\log |A|)$ per update. Each packed request costs a binary search with $O(\log C_{\max})$ predictor queries, the laxity order is a heap over a key that does not depend on time, and the reserve update is constant time. All of this runs on the host while the previous iteration executes.

Proofs are in Appendix A.

## 5 Experiments

### 5.1 Setup

We serve Qwen2.5-7B-Instruct in BF16 with vLLM (Kwon et al., 2023) and a custom scheduler, one replica per A100-80GB GPU, and run four independent replicas. The workload mixes long prompts of 2K to 32K tokens with outputs of 128 to 512 tokens. The objectives are a TTFT deadline of $F = 2.5$ s, a mean time per output token of $D = 50$ ms, and a jitter cap of $J = 100$ ms. RESERVOIR uses $C_{\max} = 2{,}048$, $\varepsilon = 0.01$, and a reserve step of $\eta = 0.5$ ms. Each configuration runs for 15 minutes with three arrival seeds, discarding a two-minute warm-up, and the main load is 85% of the saturation throughput of one replica. A request attains TTFT if its first token meets the deadline, prefix-mean TPOT if every prefix of its response has mean interval at most $D$, and jitter if no interval exceeds $J$. *Mean-SLO attainment* requires both the TTFT and the prefix-mean TPOT objectives, jitter attainment and the 99th-percentile token interval are reported separately, and goodput is the rate of requests that attain the mean SLO. Requests marked futile count as misses, so the futility test cannot raise goodput by discarding work. We compare with first-come first-served vLLM scheduling and Sarathi-Serve’s fixed chunk (Agrawal et al., 2024), and we isolate the two deadline mechanisms with two variants of RESERVOIR that keep laxity ordering, multi-request packing, and futility pruning: *per-token deadline* replaces cumulative deadlines with per-token ones and removes the reserve, and *per-token + reserve* replaces only the deadlines.

### 5.2 Main Results

Table 1 shows that RESERVOIR raises mean-SLO attainment from 65.2% with per-token deadlines to 78.4%, and goodput from 1.96 to 2.35 requests per second, a 19.9% gain; against Sarathi’s fixed chunk the gain is 28%. Because both per-token variants use the same prefill selection as RESERVOIR, this difference isolates the deadlines: banked slack admits larger chunks, so RESERVOIR meets the TTFT deadline for 82.7% of requests against 69.6%, while keeping TPOT and jitter attainment above 93%. Adding the reserve to per-token deadlines shows why the reserve must be funded by banked slack: it raises TPOT and jitter attainment to 95.2% and 94.6%, slightly above RESERVOIR, but lowers TTFT attainment to 66.8% because the reserve can only shrink chunks, so mean-SLO attainment falls to 64.1%. The ablations make the mechanism visible: with cumulative deadlines, the mean admitted chunk is 768 tokens, against 405 with per-token deadlines and the same reserve (Table 4), so each long prompt needs about half as many iterations to reach its first token. First-come first-served vLLM scheduling, which admits prefill without regard to decoding deadlines, attains only 48.8%, and its TPOT and jitter attainment are the lowest of all schedulers.

| Scheduler | TTFT | TPOT | Jitter | Mean | Goodput |
|---|---|---|---|---|---|
| vLLM FCFS | 59.4 | 80.7 | 77.9 | 48.8 | 1.46 |
| Sarathi fixed chunk | 71.8 | 84.2 | 80.5 | 61.0 | 1.83 |
| Per-token deadline | 69.6 | 91.3 | 89.6 | 65.2 | 1.96 |
| Per-token + reserve | 66.8 | **95.2** | **94.6** | 64.1 | 1.92 |
| RESERVOIR | **82.7** | 94.6 | 93.7 | **78.4** | **2.35** |

Table 1: Results at 85% load: attainment (%) of the TTFT deadline, prefix-mean TPOT, and the jitter cap, mean-SLO attainment (TTFT and TPOT), and goodput in requests per second per replica. Both per-token rows share RESERVOIR’s prefill selection.

Figure 2: Mean-SLO attainment as load grows from 50% to 115% of the saturation throughput of one replica.

Figure 2 sweeps the load. At 50%, all schedulers attain almost every request, and RESERVOIR’s lead over per-token deadlines is 0.4 points. The lead grows to 4.5 points at 70% and peaks at 13.2 points at 85%, where decoding is often ahead of schedule and banked slack is plentiful, and it is still 9.5 points at full load. Under sustained overload, at 115%, slack runs out and the lead shrinks to 3.5 points. The shape matches the mechanism: at light load, budgets rarely bind and every scheduler admits whole prompts; near saturation, decoding iterations are long enough that per-token budgets admit little prefill, while banked slack still funds large chunks; and in overload, requests fall behind their schedules, cumulative deadlines tighten to per-token ones, and RESERVOIR behaves like the per-token variant (Section 3.4).

| | Mean-SLO attainment | | Iteration |
|---|---|---|---|
| Perturbation | No reserve | RESERVOIR | misses |
| Exact prediction | **80.2** | 79.5 | 0.3 |
| Real residuals | 74.9 | **78.4** | 1.2 |
| 2% stalls of 20 ms | 68.3 | **74.8** | 2.4 |
| 5% stalls of 50 ms | 51.7 | **61.5** | 5.8 |

Table 2: Robustness to cost-model errors (%): mean-SLO attainment of RESERVOIR without and with its reserve, and the share of RESERVOIR’s iterations that miss some deadline.

| Prefill policy | TTFT | Mean | Wasted |
|---|---|---|---|
| FCFS | 69.6 | 67.1 | 15.2 |
| Least-laxity first | 76.8 | 72.9 | 10.1 |
| + multi-request packing | 80.5 | 75.9 | 7.3 |
| + futility test | **82.7** | **78.4** | **3.8** |

Table 3: Prefill selection under cumulative deadlines and the reserve (%): TTFT attainment, mean-SLO attainment, and the share of prefill work spent on requests that finally miss their objectives. Rows add components cumulatively.

### 5.3 Mispredictions and Host Stalls

Table 2 perturbs the cost model. With exact predictions, the reserve is unnecessary and costs 0.7 points of mean-SLO attainment. With the runtime’s real residuals, it adds 3.5 points, and the online reserve settles between 7 and 9 ms. Injected host stalls make it more valuable: it adds 6.5 points when 2% of iterations stall for 20 ms and 9.8 points when 5% stall for 50 ms. The reserve does not, however, meet the target miss rate $\varepsilon = 1\%$ in every setting: iterations miss some deadline in 1.2% of cases with real residuals, and in 2.4% and 5.8% of cases under stalls, because a quantile estimated from recent residuals cannot anticipate rare stalls much longer than itself (Proposition 4 assumes i.i.d. residuals).

### 5.4 TTFT and Futility

Table 3 adds the prefill-selection components one at a time. Ordering by laxity instead of arrival raises TTFT attainment from 69.6% to 76.8%, packing several prefills into an iteration raises it to 80.5%, and the futility test to 82.7%. The share of prefill work spent on requests that eventually miss falls from 15.2% to 3.8%. The futility test marks 6.9% of requests as futile; all of them miss their TTFT deadline, as Proposition 5 guarantees when $\theta$ is a true lower bound, and they account for about 40% of the final TTFT misses (6.9/17.3). Redirecting their prefill work adds 2.5 points of mean-SLO attainment.

| Configuration | Mean | Chunk | p99 gap |
|---|---|---|---|
| RESERVOIR | 78.4 | 768 | 94 |
| −cumulative deadlines | 64.1 | 405 | 57 |
| −reserve | 74.9 | 823 | 128 |
| −laxity ordering | 71.6 | 751 | 96 |
| −multi-request packing | 75.2 | 702 | 93 |
| −futility test | 75.9 | 779 | 96 |
| $J = D = 50$ ms | 63.8 | 397 | **55** |
| No jitter cap | **81.1** | **936** | 174 |
| Static 8 ms reserve | 76.8 | 721 | 91 |

Table 4: Ablations at 85% load: mean-SLO attainment (%), mean admitted chunk in tokens, and 99th-percentile token interval in ms. Removing cumulative deadlines is the per-token + reserve variant of Table 1.

### 5.5 Ablations

Table 4 removes one component at a time. Cumulative deadlines matter most: without them, the mean chunk shrinks from 768 to 405 tokens and mean-SLO attainment falls by 14.3 points. Without the reserve, chunks grow slightly, but the 99th-percentile token interval rises to 128 ms, beyond the jitter cap, and attainment falls by 3.5 points. Among the prefill components, removing laxity ordering costs 6.8 points, removing packing 3.2, and removing the futility test 2.5, matching its contribution in Table 3. A static 8 ms reserve, the level at which the online reserve settles, is 1.6 points worse than the adaptive one. The jitter cap controls the tail: RESERVOIR’s 99th-percentile interval of 94 ms stays below $J = 100$ ms, and setting $J = D$ enforces a strict per-token bound with a 55 ms tail but reduces attainment to 63.8% and the mean chunk to 397 tokens, essentially the per-token variant (64.1% and 405): as Proposition 3 implies, $J = D$ leaves no room for banking, so it matches per-token scheduling while requests are on schedule and is stricter when they fall behind. Removing the jitter cap instead raises mean-SLO attainment to 81.1% and the mean chunk to 936 tokens but lets single intervals reach 174 ms, because mean-SLO attainment does not include the jitter cap; the cap of $J = 2D$ therefore trades a few points of attainment for a bounded stall that users can see, and lies between the two extremes. The adaptive reserve also matters for the tail: without any reserve, the 99th-percentile interval rises to 128 ms, above the cap, because mispredicted iterations overrun budgets that were filled exactly.

## 6 Discussion

**Choosing the jitter cap and the reserve target.** The cap $J$ is a product decision: it is the longest pause a user should see in a stream that is ahead of schedule. Proposition 3 shows that it also bounds the extra budget per iteration, so a cap of $2D$, as in our experiments, lets an iteration take at most one additional interval. The reserve target $\varepsilon$ trades chunk size for robustness when slack is scarce; because banked slack pays for the reserve most of the time, a small $\varepsilon$ costs little at moderate load. Rare stalls much longer than typical residuals are not captured by a quantile of recent residuals, and are better handled by detecting the stall and pausing admission for the next iteration.

**Disaggregated and speculative serving.** When prefill and decoding run on different devices (Zhong et al., 2024; Patel et al., 2024), decoding iterations carry no prefill, but the same cumulative deadlines apply to how many decoding requests a device accepts and to when transferred caches must arrive. Speculative decoding emits several tokens in some iterations and none in others; cumulative deadlines judge such bursts by the prefix mean, which is what users perceive, whereas per-token deadlines would charge the gaps between bursts.

**What banking does not provide.** Banked slack redistributes time within a request’s response; it does not create capacity. Under sustained overload, schedules run behind, budgets shrink to per-token ones, and the remaining levers are admission control and the futility test, which at least prevents prefill work from going to requests that will miss. Banking also does not change TTFT directly: its effect on first tokens comes from the larger chunks it allows for waiting prompts.

## 7 Related Work

**LLM serving.** Orca introduced iteration-level scheduling (Yu et al., 2022), and vLLM’s paged key–value cache enlarges continuous batches (Kwon et al., 2023). FastServe preempts at the granularity of output tokens (Wu et al., 2023), DeepSpeed-FastGen composes prompt and generation work dynamically (Holmes et al., 2024), Llumnix migrates requests across instances (Sun et al., 2024), and Mooncake reorganizes serving around the key–value cache (Qin et al., 2024). RESERVOIR operates inside one iteration and composes with these systems.

**Chunked prefill and SLO-aware budgets.** Sarathi-Serve introduced chunked prefill with stall-free batching (Agrawal et al., 2024), and SLOs-Serve allocates tokens across chunked prefill and decoding under multiple SLOs with dynamic programming (Chen et al., 2025). VelServe shows that budgets filled exactly up to the predicted time-between-tokens target leave no room for mispredictions, and calibrates schedules to tail latency (Datta et al., 2026). RESERVOIR keeps a reserve as well, but funds it from slack banked under cumulative deadlines, so robustness does not require smaller chunks while requests are ahead of schedule. DistServe and Splitwise instead separate prefill and decoding onto different devices (Zhong et al., 2024; Patel et al., 2024); RESERVOIR applies to colocated serving and to the prefill pool of a disaggregated system.

**Streaming quality of experience.** Andes defines the quality of experience of text streaming by comparing token delivery with each user’s expected reading timeline and schedules requests to improve it (Liu et al., 2024). RESERVOIR uses the same view of token delivery as a timeline to set per-iteration budgets, turning the timeline into cumulative deadlines with a jitter cap.

**Real-time scheduling.** Earliest-deadline-first and least-laxity-first are classical policies for real-time tasks (Liu and Layland, 1973). RESERVOIR applies least laxity to prefill selection with a lower bound on remaining work that makes the futility test sound, and adapts its reserve with stochastic approximation (Robbins and Monro, 1951).

## 8 Conclusion

RESERVOIR treats decoding slack as a reservoir: cumulative token deadlines let it fill when iterations run fast, larger prefill chunks draw it down, and a residual-quantile reserve kept out of every budget absorbs mispredictions without shrinking chunks while requests are ahead of schedule. With laxity-ordered packing and a sound futility test, it raises goodput by 19.9% over per-token deadlines at high load, mostly by meeting first-token deadlines that per-token budgets miss.

## Limitations

RESERVOIR’s banked budgets matter most when decoding requests often run ahead of their targets, as at moderate to high load; under sustained overload, slack runs out and admission control remains necessary. The reserve absorbs ordinary prediction residuals, and rare stalls much longer than the recent residuals are better handled by combining it with stall detection or a larger tail reserve. Cumulative deadlines implement mean time per output token at every prefix with a jitter cap, so services that need a strict per-token bound can set $J = D$ at a cost in attainment.

## References

- Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, and Ramachandran Ramjee. 2024. Taming throughput-latency tradeoff in llm inference with sarathi-serve. In *18th USENIX Symposium on Operating Systems Design and Implementation*.
- Siyuan Chen, Zhipeng Jia, Samira Khan, Arvind Krishnamurthy, and Phillip B. Gibbons. 2025. SLOs-Serve: Optimized serving of multi-SLO LLMs. *arXiv preprint arXiv:2504.08784*.
- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. 2022. Flashattention: Fast and memory-efficient exact attention with io-awareness. In *Advances in Neural Information Processing Systems*.
- Ishaan Datta, Alind Khare, Koushik Kumar Dey, Ratnesh Jamidar, Anand Kumar Singh, et al. 2026. VelServe: Taming decode jitters in LLM inference with tail-calibrated scheduling. *arXiv preprint arXiv:2611.18392*.
- Connor Holmes, Masahiro Tanaka, Michael Wyatt, Ammar Ahmad Awan, Jeff Rasley, Samyam Rajbhandari, Reza Yazdani Aminabadi, Heyang Qin, Arash Bakhtiari, Lev Kurilenko, and Yuxiong He. 2024. Deepspeed-fastgen: High-throughput text generation for llms via mii and deepspeed-inference. *arXiv preprint arXiv:2401.08671*.
- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient memory management for large language model serving with pagedattention. *Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles*, pages 611–626.
- Chung Laung Liu and James W. Layland. 1973. Scheduling algorithms for multiprogramming in a hard-real-time environment. *Journal of the ACM*, 20(1):46–61.
- Jiachen Liu, Jae-Won Chung, Zhiyu Wu, Fan Lai, Myungjin Lee, and Mosharaf Chowdhury. 2024. Andes: Defining and enhancing quality-of-experience in LLM-based text streaming services. *arXiv preprint arXiv:2404.16283*.
- Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini. 2024. Splitwise: Efficient generative llm inference using phase splitting. In *Proceedings of the 51st Annual International Symposium on Computer Architecture*.
- Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, and Xinran Xu. 2024. Mooncake: A kvcache-centric disaggregated architecture for llm serving. *arXiv preprint arXiv:2407.00079*.
- Herbert Robbins and Sutton Monro. 1951. A stochastic approximation method. *The Annals of Mathematical Statistics*, 22(3):400–407.
- Biao Sun, Ziming Huang, Hanyu Zhao, Wencong Xiao, Xinyi Zhang, Yong Li, and Wei Lin. 2024. Llumnix: Dynamic scheduling for large language model serving. In *18th USENIX Symposium on Operating Systems Design and Implementation*.
- Bingyang Wu, Yinmin Zhong, Zili Zhang, Shengyu Liu, Fangyue Liu, Yuanhang Sun, Gang Huang, Xuanzhe Liu, and Xin Jin. 2023. Fast distributed inference serving for large language models. In *2023 USENIX Annual Technical Conference*.
- Siheng Xiong, Joe Zou, Faramarz Fekri, and Yae Jee Cho. Long-context modeling with dynamic hierarchical sparse attention for memory-constrained llm inference. In *Forty-third International Conference on Machine Learning*.
- Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, and Luis Ceze. 2025. Flashinfer: Efficient and customizable attention engine for llm inference serving. *arXiv preprint arXiv:2501.01005*.
- Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. 2022. Orca: A distributed serving system for transformer-based generative models. In *16th USENIX Symposium on Operating Systems Design and Implementation*, pages 521–538.
- Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. 2024. Distserve: Disaggregating prefill and decoding for goodput-optimized large language model serving. In *18th USENIX Symposium on Operating Systems Design and Implementation*.

## A Proofs

**Proposition 1.** With $f_i = t_0$, the deadline of the $m$-th subsequent token is met when $t_m \le t_0 + mD$, which is equivalent to $(t_m - t_0)/m \le D$ because $m > 0$. The equivalence holds for each $m$, hence for all $m$ simultaneously.

**Proposition 2.** Request $i$ met its cumulative deadline for its last token, so $\ell_i \le f_i + m_iD$, and therefore $f_i + (m_i + 1)D \ge \ell_i + D$. Since $J \ge D$, also $\ell_i + J \ge \ell_i + D$, so $d_i \ge \ell_i + D$. Taking the minimum over active requests and subtracting $s_t$ and the same reserve gives the comparison of budgets. For the difference, let $j$ attain $\min_i d_i$; then $\min_i d_i = d_j = (\ell_j + D) + (d_j - \ell_j - D) \ge \min_i(\ell_i + D) + \min_i(d_i - \ell_i - D)$.

**Proposition 3.** Let $j$ attain $\min_i(\ell_i + D)$. Then $\min_i d_i \le d_j \le \ell_j + J = \min_i(\ell_i + D) + (J - D)$, and subtracting $s_t$ and the same reserve from both budgets gives the claim.

**Proposition 4.** The iteration ends at $s_t + T_{\text{actual}} \le s_t + \hat{T} + R_t \le s_t + B_t + R_t = \min_i d_i$, so every active request’s next token completes by its deadline. If residuals are i.i.d. and $R_t$ is at least their $(1 - \varepsilon)$-quantile, the event $T_{\text{actual}} > \hat{T} + R_t$ has probability at most $\varepsilon$, and outside it no deadline is missed.

**Proposition 5.** Consider any iteration that admits $c$ prefill tokens, of which $c_r$ belong to $r$. Its duration is $T(n, c) \ge T(0, c) \ge c\,\theta \ge c_r\theta$, because $T$ is nondecreasing in $n$ and $\theta$ is the minimum of $T(0, c)/c$ over admissible $c$. Iterations are sequential, so finishing the remaining $L_r$ tokens takes total time at least $L_r\theta$, and the prefill completes no earlier than $s_t + L_r\theta$. If $\lambda_r < 0$, this time exceeds $a_r + F$, and the first token, which requires the completed prefill, misses the TTFT deadline.

**Proposition 6.** After an iteration of duration $\tau' \le \tau$, the request has emitted one more token at $\ell_i + \tau'$, and its lateness becomes $(\ell_i + \tau') - f_i - (m_i + 1)D = \Delta + \tau' - D \le \Delta - (D - \tau)$. After $k$ iterations the lateness is at most $\Delta - k(D - \tau)$, which is non-positive for $k \ge \Delta / (D - \tau)$.

## B Worked Example

In Figure 1, the request’s first token is at time 0 and its next four tokens are emitted every 15 ms, at 15, 30, 45, and 60 ms, ahead of their cumulative deadlines of 25, 50, 75, and 100 ms. At 60 ms, the next cumulative deadline is $5 \cdot 25 = 125$ ms and the jitter cap with $J = 60$ ms is 120 ms, so $d = 120$ ms. A per-token deadline would be $60 + 25 = 85$ ms. With a 10 ms reserve, the cumulative budget is $120 - 60 - 10 = 50$ ms, against $85 - 60 - 10 = 15$ ms under per-token deadlines, so RESERVOIR admits a prefill chunk predicted to take 50 ms. The iteration actually takes 54 ms, and the token at 114 ms still meets both its cumulative deadline and the jitter cap. The following tokens at 129, 144, and 159 ms are again ahead of their deadlines of 150, 175, and 200 ms.

On the right, the device’s best prefill rate is $\theta = 0.09$ ms per token. Request $r_3$ has 2,000 tokens left and 300 ms until its TTFT deadline, so its laxity is $300 - 180 = 120$ ms; $r_2$ has 4,000 tokens and 800 ms, laxity $800 - 360 = 440$ ms; and $r_1$ has 16,000 tokens and 1,200 ms, laxity $1{,}200 - 1{,}440 = -240$ ms. RESERVOIR serves $r_3$ first, then $r_2$, and marks $r_1$ as futile.

## C Catch-Up Example

With $D = 50$ ms, suppose a host stall makes a request emit its token 80 ms late relative to its cumulative schedule, $\Delta = 80$ ms, and decoding-only iterations for the current batch take $\tau = 30$ ms. Each iteration reduces the lateness by $D - \tau = 20$ ms, so by Proposition 6 the request is back on schedule after $\lceil 80/20 \rceil = 4$ iterations, after which its deadline returns to the banked form and prefill admission resumes. Under a per-token rule, iterations may still take up to $D$ each, so the lateness of 80 ms need never shrink, and the request may violate the prefix-mean objective for the rest of its response; the cumulative rule forces the recovery instead of ignoring the lateness.

## D Parameter Guidance

The TPOT target $D$ and the TTFT deadline $F$ come from the service objective. The jitter cap $J$ should be the longest pause acceptable in a stream that is ahead of schedule; $J = 2D$ is a natural default, and $J = D$ gives budgets no larger than per-token deadlines. The reserve target $\varepsilon$ should be at least the iteration miss rate the service tolerates; the step $\eta$ should be a small fraction of typical residuals, so that the reserve moves by at most a few milliseconds per hundred iterations. The cap $C_{\max}$ bounds the largest prefill chunk and should be set where the cost model is still well calibrated, since budgets are only as reliable as predictions at their largest chunk. The futility constant $\theta$ should be measured as the best prefill rate on the device with an empty batch, which keeps it a lower bound.

## E Implementation

The scheduler keeps, for every active request, its first-token time, its token count, and its last-token time, from which Equation 2 is computed; a heap over the deadlines yields the earliest in $O(\log |A|)$. The binary search over admitted tokens queries the cost predictor $O(\log C_{\max})$ times per packed request. Laxities change only when time advances or prefill is admitted, so the waiting queue is kept in a heap keyed by $a_r + F - L_r\theta$, which is independent of $s_t$. The reserve update of Equation 4 needs only the predicted and measured duration of each iteration. Futile requests are reported to the overload policy with their laxity, so the decision can be logged as an explicit SLO exception. For monitoring, the scheduler exports per iteration the budget, the reserve, the admitted tokens, the predicted and measured durations, and the banked slack of the tightest request, which together explain every chunk decision and every deadline miss.
