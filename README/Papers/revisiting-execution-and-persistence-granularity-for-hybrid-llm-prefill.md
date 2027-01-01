# Revisiting Execution and Persistence Granularity for Hybrid LLM Prefill

> **Paper metadata**
>
> - **Authors:** Pengyu Li, Lei Tong, Hao Xiang, Chaoyu Guan, Hang Yao
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-28
> - **Identifier:** arXiv:2612.44169v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.44169v1)
> - **Ingest source:** `README/Papers/pdfs/revisiting-execution-and-persistence-granularity-for-hybrid-llm-prefill.pdf` ([PDF](https://arxiv.org/pdf/2612.44169))
> - **Source SHA-256:** `69ad27a1bc6ae0fd7ec2b94a018d1ab9256412914742d1c842d780c63e59151e`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — B · What can concurrent requests share without delaying active streams?
- [CacheFlow: Efficient LLM Serving via Automated 3D-Parallel KV Cache Restoration](./cacheflow-efficient-llm-serving-via-automated-3d-parallel-kv-cache-restoration.md) — Compare reuse value with the cost of storing or restoring a prefix.
- [The Convexity Law of Prefix Caching: The Price of Prefix-Closure, Throughput-Tail-Latency Tradeoffs, and Competitive Eviction](./the-convexity-law-of-prefix-caching-the-price-of-prefix-closure-throughput-tail.md) — Compare reuse value with the cost of storing or restoring a prefix.
- **Papers:** [Inference without Interference: Disaggregate LLM Inference for Mixed Downstream Workloads](./inference-without-interference-disaggregate-llm-inference-for-mixed-downstream.md) — cited in references (arXiv:2401.11181)
- **Papers:** [PrefixChain: Compact Prefix Caching for Hybrid LLMs](./prefixchain-compact-prefix-caching-for-hybrid-llms.md) — cited in references (arXiv:2611.40264)
- **Papers:** [StateCake: Compiling Versioned Recurrent State for Branched LLM Inference](./statecake-compiling-versioned-recurrent-state-for-branched-llm-inference.md) — cited in references (arXiv:2612.14411)

---

# Revisiting Execution and Persistence Granularity for Hybrid LLM Prefill

**Pengyu Li**<sup>1,2*</sup> **Lei Tong**<sup>1</sup> **Hao Xiang**<sup>1</sup> **Chaoyu Guan**<sup>1</sup> **Hang Yao**<sup>1</sup>

1Tsingmao Intelligence Technology (Beijing) Co., Ltd. 2Beihang University

lipengyu2002@buaa.edu.cn, {tonglei, xianghao, frozenmad, mlguider}@tsingmao.com

## Abstract

Prefill–decode (PD) disaggregation eliminates interference between prefill and decode, improving the overall throughput of online serving systems. Meanwhile, executing prefill and decode on heterogeneous hardware to meet SLAs reduces inference cost. For prefill on PCIe-only GPU clusters, pipeline parallelism reduces communication to improve throughput compared with tensor parallelism, but introduces pipeline bubbles. Splitting long prompts into chunks can reduce these bubbles, but overly small chunks lead to queuing under heavy load. Therefore, the chunk size is critical yet difficult to choose under changing traffic. Existing dynamic chunking methods, such as SGLang, model dense self-attention cost and cannot adapt to open-source hybrid models with recurrent state and sparse attention. Moreover, inference engines often couple the execution chunk with recurrent-state checkpointing. Smaller chunks can therefore increase state-cache pressure, evict reusable prefixes, and amplify future recomputation.

To this end, we present a two-timescale scheduler that decouples execution granularity from state-persistence granularity. A fast load-aware controller selects the execution chunk, while a slower checkpoint-stride controller manages recurrent-state persistence. We implement our techniques within SGLang on an 8-GPU PCIe cluster serving both dense (Qwen2.5-14B) and MoE (GLM-5.3-Flash) models. Our method outperforms fixed chunk sizes and SGLang’s dynamic chunking method.

## 1 Introduction

Large language models have demonstrated remarkable capabilities across a broad range of tasks (OpenAI, 2023; Qwen Team, 2025; Tencent Hunyuan Team, 2026). However, serving them efficiently remains challenging in practice (Yu et al., 2022). Online workloads vary in concurrency, prompt length, and prefix reuse. Prefill and decode interfere with each other due to their distinct workload characteristics. Heterogeneous prefill–decode (PD) disaggregation separates them onto different nodes to improve throughput and reduce serving cost (Zhong et al., 2024; Patel et al., 2024; Hu et al., 2024; Qin et al., 2025; Jiang et al., 2025).

* Corresponding author.

| Metric | PP8 | TP2×PP4 | TP×CP 8 interleave |
|---|---|---|---|
| Max. SLA TPM | **22M** | 19M | 8M |
| P50 TTFT (s) | 1.421 | 1.753 | 1.302 |

Table 1: Prefill parallelism for GLM-5.3-Flash (NVFP4) on eight Pro6000D GPUs at the max SLA-compliant rate (P50 ≤ 1.8 s, P90 ≤ 4.8 s, P99 ≤ 10 s).

In our production deployment, as shown in Table 1, we find that pipeline parallelism is a promising approach for running prefill on PCIe-only GPU clusters. Pipeline parallelism partitions the model across GPUs by layer and transfers only intermediate activations between neighboring stages, reducing communication relative to tensor-parallel alternatives (Shoeybi et al., 2019; Narayanan et al., 2021). However, the sequential execution of pipeline stages introduces pipeline bubbles (Huang et al., 2019; Narayanan et al., 2019). A common way to alleviate this problem is to divide the prefill workload into chunks and overlap their execution across stages (Agrawal et al., 2024; Hwang and Ahn, 2026).

Small chunks reduce pipeline bubbles and suit lightly loaded, latency-sensitive workloads; large chunks process more tokens per step and improve throughput under heavy load. Online traffic changes over time, however, so a fixed chunk cannot adapt to all operating conditions, even when the system serves prefill alone. This yields our first insight: **the preferred execution granularity is load-dependent, rather than fixed to a single value in online serving.**

Figure 1: **Chunked pipeline prefill and KDA prefix caching.**

Recent engines such as SGLang (Zheng et al., 2024) support dynamic chunking for pipeline-parallel prefill by fitting a quadratic latency model to profiled samples and solving for the chunk size whose incremental time matches a fixed target latency. However, this design has two limitations. First, the quadratic form assumes dense self-attention scaling, which mismatches hybrid models combining recurrent state (e.g., Kimi Delta Attention, KDA), sparse attention, and MoE (Kimi Team et al., 2025; GLM-5 Team, 2026). Second, the chunk size depends solely on the request’s processed prefix length and ignores queue pressure, preventing adaptation to changing load.

Besides execution cost, current inference engines often couple the execution chunk with the recurrent-state checkpoint stride (Figure 1), forcing one parameter to control two granularities: when every execution boundary also creates a checkpoint, a small chunk that reduces pipeline bubbles also produces more recurrent-state checkpoints, introducing cache eviction and recomputation.

This leads to our second insight: **execution granularity and state-persistence granularity should be decoupled in hybrid LLM serving.** Execution chunks should track pipeline efficiency and queue pressure, whereas checkpoint strides should be governed independently by state-cache capacity, eviction, and prefix reuse.

Based on these two insights, we make the following contributions:

- **Decoupling insight.** We identify why load-agnostic dynamic chunking and coupled recurrent-state checkpointing fall short in chunked pipeline-parallel prefill for hybrid LLMs.

- **Two-timescale scheduler.** We design an online scheduler that separates these decisions across timescales: a fast execution controller selects chunks per step from pending uncached work and profiled pipeline cost, while a slow persistence controller adapts checkpoint stride from state-pool telemetry and observed reuse.

- **Implementation and evaluation.** We implement our scheduler on an eight-GPU PCIe Pro6000D cluster and evaluate it on both hybrid (GLM-5.3-Flash) and dense (Qwen2.5-14B) LLMs, reducing geometric-mean P50 TTFT by 1.44–2.89× over fixed chunks, 2.48× over SGLang dynamic chunking, and 4.4–38.6× under eviction stress.

## 2 Background and Motivation

### 2.1 KDA Prefix Caching in Chunked Pipeline Prefill

Chunked pipeline parallelism assigns consecutive layers to different GPUs and lets chunks (microbatches) flow through each stage to reduce pipeline bubbles. In Figure 1a, request A (10k tokens) is split into 4k, 4k, and 2k chunks. Request B (2k tokens) joins A’s last chunk with independent states. With *P* stages and bottleneck stage time *T*(*c*) for a *c*-token chunk, draining *n* pending tokens takes *L*(*n, c*) = (⌈*n/c*⌉ + *P* − 1) *T*(*c*), where (*P* − 1) *T*(*c*) is the bubble. Small chunks shrink the bubble but lower throughput *µ*(*c*) = *c/T*(*c*).

By convention, the execution chunk size also sets recurrent-state checkpoint granularity: checkpoints are saved at chunk boundaries and at each request’s final token (Figure 1b). A request resumes only from a saved state, so request C, sharing 5k tokens with A, restarts from A’s 4k checkpoint and recomputes the remaining 1k.

| Chunk | Stride | Hit rate | Load-back tokens | Recompute tokens | P50 TTFT (s) |
|---|---|---|---|---|---|
| 1,024 | Coupled | 10.6% | 0.52M | 4.42M | 40.24 |
|  | 4,096 | 77.1% | 3.81M | 1.13M | **0.54** |
|  | HBM ref.† | 80.5% | 3.98M† | 0.97M | 0.45 |
| 2,048 | Coupled | 29.7% | 1.47M | 3.48M | 15.25 |
|  | 4,096 | 77.6% | 3.84M | 1.11M | **0.62** |
|  | HBM ref.† | 80.5% | 3.98M† | 0.97M | 0.54 |

Table 2: Checkpoint policies under host-DRAM offload (4.94M tokens, 1.0 RPS). †HBM-resident reference.

Figure 2: Homogeneous warm (90k shared + 10k unique) and cold (32k uncached) traffic ramps.

### 2.2 Why Use Dynamic Chunking and Decoupled Checkpointing?

Two observations motivate our design. First, as shown in Figure 2, a 1,024-token chunk produces lower TTFT under lower TPM. However, its TTFT rises significantly under higher TPM compared with a 4,096-token chunk. Therefore, a fixed chunk size cannot be best across varying loads.

Second, we find that checkpoint persistence is another key factor that affects TTFT. We evaluate our production trace under load exceeding HBM KV and recurrent-state capacity, where cached states offload to host memory. Under coupled checkpointing, small execution chunks create dense checkpoints that exhaust the host state pool and trigger eviction-induced recomputation. By fixing the execution chunk size and increasing persistence granularity to a 4,096-token stride, prefix-cache hit rate rises from 10.6% to 77.1% at a 1,024-token chunk (reducing P50 TTFT from 40.24 s to 0.54 s, a 74× speedup) and from 29.7% to 77.6% at a 2,048-token chunk (15.25 s to 0.62 s, 25× speedup), as shown in Table 2. Crucially, this speedup stems from eliminating eviction-induced recomputation rather than from host-DRAM load-back overhead: decoupling increases cached load-back volume by 2.6×–7.3× (0.52M→3.81M at *c* = 1,024 and 1.47M→3.84M at *c* = 2,048) yet finishes in 0.54–0.62 s—within 0.09 s of the HBM-resident reference without host offload—whereas coupled checkpointing forces 4.42M and 3.48M recomputed tokens that saturate the prefill queue.

Figure 3: **Design overview.**

## 3 Decoupled Execution and State Persistence

### 3.1 Design Overview

Figure 3 summarizes our two-timescale scheduler, which decouples execution granularity from state-persistence granularity through two independent controllers. At every scheduling step, the *fast execution controller* (Section 3.2) chooses the execution chunk *c*<sub>exec</sub> from queue pressure, pending uncached work, arrival rate, and profiled pipeline cost. Over longer decision windows, the *slow persistence controller* (Section 3.3) independently sets the recurrent-state checkpoint stride *s*<sub>ckpt</sub> from state-pool occupancy, eviction telemetry, and observed prefix reuse.

### 3.2 Fast Execution Controller

At each scheduling step, the fast controller selects an execution chunk *c*<sub>exec</sub> for the next prefill step. Small chunks reduce the pipeline bubble and improve responsiveness when little work is queued.

At startup, the controller profiles every candidate chunk on all pipeline stages to obtain the bottleneck latency *T*(*c*) and throughput *µ*(*c*) of Section 2.1. We retain only the strict throughput Pareto frontier, yielding a discrete candidate set *C* that reflects the deployed model and hardware instead of an assumed dense-transformer cost model.

At runtime, the controller estimates the work that must actually be computed. The uncached portion of each waiting request—accounting for alignment recomputation under the active checkpoint stride—together with the unfinished work of the request in flight forms the pending work *n*<sub>work</sub>, and its recent rate forms the uncached arrival rate *λ̂*.

The controller then discards candidates whose throughput cannot sustain the observed arrival rate, keeping *C*<sub>feas</sub> = {*c* ∈ *C* : *λ̂* ≤ *ρ*<sub>max</sub>*µ*(*c*)}, and among these minimizes a queueing-penalized drain objective,

$$c^*_{\text{exec}} = \arg\min_{c \in C_{\text{feas}}} \frac{(\lceil n_{\text{work}}/c \rceil + P - 1)\,T(c)}{1 - \hat{\lambda}/\mu(c)} \tag{1}$$

The numerator is the drain time *L*(*n*<sub>work</sub>, *c*) of Section 2.1, including fill and drain. The denominator penalizes candidates operating close to their sustainable throughput, where queueing would otherwise grow. If no candidate is feasible, the controller selects the largest candidate to drain the queue promptly.

Upshifts apply immediately, because an undersized chunk amplifies queue growth. Downshifts require a sustained cost advantage over a pipeline-calibrated hold period and commit only at a safe chunk boundary, although that advantage accumulates even while a request is still being processed. The selected chunk governs only the current prefill step; checkpoint persistence is chosen independently by the slow controller in Section 3.3.

### 3.3 Slow Persistence Controller

The slow controller updates the checkpoint stride over longer decision windows using rank-wise state-pool telemetry. It selects from a small discrete set of coarse strides and applies each decision only to newly admitted requests (per-request stride pinning), never rewriting in-flight state layouts. Following the same feasibility-first structure as the fast controller, it separates proactive capacity protection from soft reuse optimization.

Let *D* denote the active document working set and *C*<sub>state</sub> the available recurrent-state capacity. The controller approximates the steady-state occupancy of a candidate stride *s* with the conservative heuristic

$$\hat{o}(s) = \frac{\sum_{d \in D} \lceil |d|/s \rceil}{C_{\text{state}}} \tag{2}$$

and defines the feasible set *S*<sub>safe</sub> = {*s* : *ô*(*s*) ≤ *ρ*<sub>safe</sub>} under target headroom *ρ*<sub>safe</sub>. Because stride changes apply only to newly admitted requests, Eq. 2 is a steady-state projection rather than a strict physical bound: during transitions, older fine-grained checkpoints, final-token states, and branching prefixes remain co-resident until evicted. To cover this transient mixed-stride lag under streaming traffic, an observed-pressure guard floors *ô*(*s*) from measured physical pool occupancy whenever sustained evictions or multi-stride eviction holes appear. When the current stride leaves *S*<sub>safe</sub>, this proactive capacity guard immediately commits the smallest feasible coarser candidate (or steps coarser if none is feasible) without waiting for cost confirmation, mitigating state-pool thrashing and the resulting prefix recomputation.

When the current stride is feasible, the controller treats prefix-reuse alignment as a soft optimization. Since a request resumes only from a saved checkpoint, tokens between its last reusable recurrent state and its KV prefix match must be recomputed. Let *R*(*s*) be this expected alignment residual under stride *s*, weighted by the forecast reuse rate and normalized by the window’s uncached work. Within *S*<sub>safe</sub>, the controller balances reuse alignment against state-pool headroom by minimizing

$$s^* = \arg\min_{s \in S_{\text{safe}}} R(s) + \omega_{\text{state}} \frac{\hat{o}(s)}{\rho_{\text{safe}}} \tag{3}$$

where *ω*<sub>state</sub> weights occupancy relative to recomputation. Cost-driven switches require sufficient reuse evidence, no active eviction churn, a predicted gain above *g*<sub>min</sub>, and consecutive confirming windows, followed by a cooldown to prevent oscillation. Closed-form estimators for *D* and *R*(*s*) and full parameters are given in Appendix A.

## 4 Evaluation

### 4.1 Experimental Setup

We evaluate the hybrid GLM-5.3-Flash-NVFP4 model (320B total, 18B active) (GLM-5 Team, 2026) and the dense Qwen2.5-14B-Instruct-AWQ model on eight PCIe-only Pro6000D GPUs, against SGLang dynamic chunking and fixed chunk sizes. Traffic comes from synthetic mixtures derived from our production trace (std_mixed, agent_burst, and rag_heavy), public multi-turn workloads (ShareGPT (OpenChat Team, 2023) and ToolBench (Qin et al., 2024)), and a mixed stress trace combining SWE-agent (Yang et al., 2024) trajectories with LongBench (Bai et al., 2024) documents. std_mixed mixes deep-, shallow-, and partial-prefix hits with cold requests. agent_burst adds bursty arrivals, and rag_heavy emphasizes long cold contexts. We report P50/P90/P99 TTFT (ms unless noted) and cache hit rate at an offered load given in TPM (M input tokens/min) and RPS (requests/s). Bars report the mean over three runs with ± standard deviation.

Figure 4: Geometric-mean TTFT normalized to the per-point best across all 29 operating points.

Figure 5: Low-memory-pressure TTFT on ShareGPT, ToolBench, and synthetic std_mixed.

### 4.2 End-to-End TTFT

Figure 4 aggregates all 29 operating points (17 production-trace, 8 ShareGPT/ToolBench, and 4 mixed-trace phases), normalized to the per-point best among the five methods. In geometric mean, OURS stays within 1.02× of the per-point best (1.01× at P50; 1.02× at P90/P99), versus 2.93×, 2.24×, 1.46×, and 2.52× for Fixed 1024, Fixed 2048, Fixed 4096, and SGLang-Dyn at P50 (2.57×, 1.95×, 1.30×, and 2.14× at P99).

**Public workloads.** Figure 5 (top) reports ShareGPT under light memory pressure. All configurations perform similarly at light load; as the rate grows, OURS and Fixed 1024 pull ahead, with OURS achieving the lowest P50 at 0.5 and 3.0 RPS, the lowest P90 at three of four rates (0.5–2.0 RPS), and the lowest P99 at 0.5 and 1.0 RPS. The middle row reports ToolBench, a causal multi-round tool-use workload (60 sessions, 248 rounds). At 0.5 and 1 RPS all arms are within 4 ms on P50, and at 2 RPS OURS and Fixed 1024 are tied at the top while the larger fixed chunks and SGLang-Dyn trail on P90/P99. At 3 RPS OURS has the lowest P50 and P99, reducing P50 by up to 7.6% and P99 by up to 31.2% relative to the strongest baseline. Prefix-cache hit rates are 50.3% for ShareGPT and 60.3–60.7% for ToolBench.

Figure 6: Eviction-stress TTFT on replayed production traces (log scale).

Figure 7: Mixed SWE-agent and LongBench flood stress trace across four phases.

**Production-trace workloads.** Figure 5 (bottom) reports std_mixed under light memory pressure. No fixed chunk size wins everywhere: Fixed 1024 is competitive at light load, while Fixed 2048 is strongest at the highest rate. OURS tracks this shift, staying second-best on P50 at all four rates (within 0.8–6.7% of the per-rate best fixed chunk) and best on P90 at three of four rates, reducing P50 TTFT by 29–42% relative to SGLang-Dyn, with a prefix-cache hit rate of 80.5–82.2%. The remaining two light-pressure mixtures (agent_burst and rag_heavy, six operating points, Appendix B, Figure 11) show the same trend and are included in the 29-point aggregate of Figure 4. Under eviction stress (Figure 6; Appendix Table 6), coupled checkpointing dominates. Small fixed chunks create dense checkpoints that are evicted before reuse, so Fixed 1024 and Fixed 2048 fall to 12–17% and 31–36% hit rate and reach tens of seconds of TTFT. SGLang-Dyn, which also emits small chunks, retains only 40–48%. By decoupling the stride, OURS keeps a 75–87% hit rate and achieves the best P50 at all seven points, 4.4–38.6× lower than SGLang-Dyn (an end-to-end gain over coupled baselines that we factorize into decoupling, fast execution control, and slow stride control in Section 4.3).

**Mixed agentic-flood trace.** To check that this ordering is not specific to the synthetic mixtures above, we evaluate a constructed stress trace built from public data: 100 SWE-agent trajectories each issue three causal rounds at 2 req/s, 50 distinct LongBench documents (Bai et al., 2024) arrive as a 50-request flood at 1 req/s for 50 s (about 0.81M prompt tokens), and the trajectories then resume for two more rounds (Figure 7). Under light memory pressure the flood erases the SWE prefix states only when checkpointing is coupled to small chunks: in SWE r4, cache hit rate drops from 81% to 31.3% for Fixed 1024 and 47.1% for Fixed 2048 and still lags in SWE r5 (76.5%/78.3%), while OURS, Fixed 4096, and SGLang-Dyn keep 85.4% in SWE r4 and 83.7% in SWE r5. OURS achieves the lowest P50/P90 TTFT in every phase except SWE pre (where Fixed 1024 leads by 12 ms; after the flood, OURS reaches 668 vs. 850 and 838 ms for SGLang-Dyn and Fixed 4096) and 2.5–2.6× lower flood-phase P50 TTFT than SGLang-Dyn and Fixed 4096 (832 vs. 2,081 and 2,150 ms), whose chunk size grows to 3–4k tokens during the flood.

Figure 8: Controller ablation across execution, credit assignment, and persistence (log TTFT scale).

Figure 9: One-at-a-time (OAT) hyperparameter sensitivity of both controllers around default settings.

### 4.3 Ablation

**Controller ablation.** Figure 8 isolates each mechanism of OURS. Under light memory pressure on std_mixed (top), no state is evicted and all arms hold identical 80.5–82.2% cache hit rates; Fixed 1024 leads at 0.5–1.0 RPS, Fixed 2048 takes over at 2.0–3.0 RPS, and OURS tracks the crossover. Under heavy memory pressure on hicache_std (middle), we factorize the end-to-end speedup into three separate contributions (full chunk–stride matrix in Appendix Table 7): (1) *static decoupling alone* (adding *s*=4096 to SGLang-Dyn) raises hit rates from 40.2–45.2% to 75.8–77.4% and cuts P50 TTFT by 1.74–12.95× (32.56 s to 7.92 s at 3 RPS); (2) *the fast execution controller under identical s*=4096 *decoupling* (OURS (fast-only, *s*=4096) vs. SGLang-Dyn (*s*=4096)) cuts P50 by an additional 1.61–2.92× (7.92 s to 2.72 s at 3 RPS), because our profiled load-aware selector avoids SGLang-Dyn’s queue-agnostic chunk sizing even when both share the same checkpoint stride; and (3) *the slow persistence controller* trims steady-state P50 by a further 0.4–9.7% on hicache_std (giving OURS a 1.75–3.23× speedup over decoupled SGLang-Dyn, *s*=4096). To stress-test the slow controller across changing working sets, Figure 8 (bottom) evaluates OURS over the four-stride lattice *S*4 = {2,048, 4,096, 8,192, 16,384} against all four static decoupled strides (*c* = Dyn) across four causal non-flushing phases whose offered load decreases from 6.5 to 2.0 RPS as the working set grows from 40 to 320 64k-token documents (1,715 host state slots; Appendix B.1, Table 9). No static stride wins everywhere: Fixed *s*=2,048 and 4,096 lead in Phases A–B but their P90 degrades in Phase C and they collapse in Phase D (hit rates under 46%, P50 above 9.6 s); Fixed *s*=8,192 lags in Phases A–B and suffers Phase D tail degradation; Fixed *s*=16,384 leads in Phase D only by paying up to 13× higher P90 in Phase A from alignment recomputation. In one causal run, OURS traverses all four strides (4,096→2,048 in Phase A via candidate_cost, 2,048→4,096 at Phase B via capacity_feasibility, and 4,096→8,192→16,384 through Phase C via capacity_feasibility and observed_capacity_pressure), achieving the best 4-phase mean hit rate (91.50%) and the lowest P50/P90: 5.50×/6.34× faster than Fixed *s*=4,096, and 30.7%/75.1% lower P90 than *s*=8,192 and *s*=16,384.

Figure 10: Dense Qwen2.5-14B-Instruct-AWQ generalization across SLA-feasible rates (log scale).

**Hyperparameter sensitivity.** We also run a 57-run one-at-a-time (OAT) sensitivity sweep around the defaults (Figure 9; Appendix Table 8): 55 of 57 runs stay within ±5% of default P50 TTFT, with stable hit rates, zero errors, and zero PP relay fallbacks. Varying the four fast-controller parameters across 9 settings on std_mixed (1.0 and 3.0 RPS) keeps P50 TTFT within 548–577 ms at 1.0 RPS and 1,797–1,923 ms at 3.0 RPS (−1.0% to +6.0%, with only the short 6 s rate window exceeding +2.3%, at +5.3% and +6.0%) while holding an 80.4–80.5% hit rate. Varying the six slow-controller parameters across 13 settings on hicache_std (0.5, 1.0, and 3.0 RPS) keeps P50 within 0.488–0.496 s (±1.0%), 0.705–0.766 s (−4.6% to +3.7%), and 2.401–2.524 s (−3.1% to +1.9%), preserving 74.3–80.2% hit rates.

**Study of Marconi and OURS.** Marconi (Pan et al., 2025) targets admission and utility-aware eviction of existing checkpoints without modeling execution chunks or periodic strides, and is complementary to our controller. In a calibrated trace-driven simulation (Appendix B.2, Table 10), branch-only Marconi drops to 49.1%–59.2% hit rate on partial-prefix long-document traces, whereas grafting Marconi’s eviction onto fixed fine strides incurs 1.7–3.6× more writes and 2.7–7.4× more evictions than OURS + LRU. Pairing OURS with slot-adapted Marconi eviction reaches 90.5%–92.1% hit rate at the lowest churn, confirming orthogonality.

### 4.4 Scheduler Overhead

Table 3 reports controller cost inside the SGLang container. The execution selector takes 2.03, 3.02, and 7.14 µs per decision with 1, 4, and 16 queued requests, and the persistence selector 2.96 µs per 30-second window. Offline profiling dominates cold start (61–64 s), followed by 2–3 s to service readiness.

### 4.5 Generalization to Dense Models

To test transfer beyond hybrid models, we evaluate dense Qwen2.5-14B-Instruct-AWQ across two 8-GPU configurations (pure pipeline TP1×PP8 and hybrid TP2×PP4) and one 4-GPU configuration (pure pipeline TP1×PP4) using the same prewarm protocol and 24k-shared / 4k-private stream, isolating execution chunking (Figure 10).

Our controller selects near-optimal chunks across all three parallelism regimes, automatically pruning the 7-bucket startup grid (512–8,192) to the hardware frontier. To separate grid coverage from dynamic adaptation, we include Fixed 512 alongside Fixed 1024/2048/4096 and SGLang-Dyn. On TP1×PP8, OURS matches Fixed 512 at low load (1–3M TPM, within 1% on P50 while 3.65–4.96× faster than SGLang-Dyn and Fixed 4096), stays within the 1.8 s P50 SLA at 6M TPM (2.49× faster than Fixed 512, which already exceeds the P50/P90 SLA at 4.11/6.07 s, and 2.00–2.05× faster than SGLang-Dyn and Fixed 4096), and upshifts at 9–12M TPM to avoid small-chunk queueing collapse (2.11–3.79× faster than Fixed 512, 1.24–1.55× faster than Fixed 1024, and within 1.5% of Fixed 4096). The same crossover holds on TP2×PP4: OURS matches Fixed 512 at 1–3M TPM (2.52–3.64× faster than SGLang-Dyn and Fixed 4096), transitions conservatively at 6M TPM (where Fixed 512 still benefits from lower pipeline bubbles), and avoids small-chunk saturation at 9–12M TPM (1.15–1.28× faster than Fixed 512, 1.69–2.35× faster than Fixed 1024, and within 1.1% of Fixed 4096). On TP1×PP4, OURS matches Fixed 512 and Fixed 1024 at 1–2M TPM (2.43–3.49× faster than SGLang-Dyn and Fixed 4096), achieves the lowest latency of all arms at 4M TPM—where Fixed 512 collapses to 19.34/32.72 s P50/P90 (6.30×/7.76× slower than OURS)—and tracks Fixed 4096 within 3.0% at 6–8M TPM (1.80–2.03× faster than Fixed 512). Thus, the advantage of OURS comes from dynamically moving across the candidate grid as load shifts, rather than from access to the 512-token bucket alone.

| Component | Cost |
|---|---|
| ChunkSizePredictor (per call) | 1.11 µs |
| Execution selector (1/4/16 waiting) | 2.03/3.02/7.14 µs |
| Persistence selector (per 30 s win.) | 2.96 µs |
| Cold start, init→profile ready | 61–64 s (64 s off) |
| Cold start, profile→server ready | 2–3 s |

Table 3: Scheduler cost measured inside the SGLang container.

## 5 Related Work

**Chunked prefill and dynamic chunking.** Production engines (Agrawal et al., 2024; Kwon et al., 2023; Zheng et al., 2024) typically expose the prefill chunk size as a static parameter; SGLang’s dynamic policy fits a dense-attention quadratic model to a fixed target latency (Section 1) without accounting for queue load or hybrid state persistence. FlowPrefill (Hsieh et al., 2026) separates preemption granularity from scheduling frequency via operator-level preemption and event-driven scheduling to mitigate head-of-line blocking under heterogeneous TTFT SLOs, whereas our execution controller targets pipeline-parallel prefill and selects among offline-profiled candidates using pending uncached work and pipeline drain cost (Eq. 1).

**SLO-driven chunking in colocated serving.** Hwang and Ahn (2026) select chunks online for colocated serving to keep mixed prefill–decode iterations within a TPOT SLO. In PD-disaggregated prefill, no decode tokens share the iteration and an undersized chunk hurts utilization and queue drain rather than latency; without decode tokens, this upper bound reduces to a load-independent per-step latency cap like SGLang-Dyn.

**Hybrid execution and recurrent-state persistence.** Linear-attention layers update state in place, so prefixes are reusable only at saved checkpoints. Recent work studies model–runtime co-design to adapt Attention–SSM layer layouts per request (Chen et al., 2026), or decides which checkpoints to retain (Pan et al., 2025), compress (Wang et al., 2026), or version across branches (Wu et al., 2026). Closest to our persistence axis, FlashStates (Li et al., 2026) enables arbitrary-position checkpointing (such as prompt and turn boundaries) and groups each recurrent checkpoint with its supporting KV blocks for cost-aware admission and eviction in agentic serving. In contrast, OURS operates on unmodified hybrid models, decouples pipeline-parallel execution chunking (*c*<sub>exec</sub>) from periodic checkpoint placement (*s*<sub>ckpt</sub>), and adapts *s*<sub>ckpt</sub> online to host state-pool capacity and observed prefix reuse—making it complementary to retention and joint-eviction policies such as Marconi and FlashStates.

## 6 Conclusion

Chunked pipeline-parallel prefill of hybrid LLMs ties two granularities to one parameter: the execution chunk, whose best value depends on load, and the recurrent-state checkpoint stride, which depends on state-pool capacity and prefix reuse. Our two-timescale scheduler decouples them with a fast execution-chunk controller and a slow checkpoint-stride controller. On eight PCIe-only Pro6000D GPUs serving GLM-5.3-Flash, it stays within 1.02× of the per-point best TTFT across P50, P90, and P99 (1.01× at P50) across 29 operating points and is 1.44–2.89× faster than Fixed 4096, Fixed 2048, Fixed 1024, and SGLang’s dynamic chunking (2.48×) in geometric mean. As hybrid models spread, the two should be scheduled separately.

## Limitations

**Hardware coverage.** All experiments run on one eight-GPU Pro6000D node with PCIe-only interconnect; we have not evaluated other PCIe-only accelerators or multi-node prefill. Profiling *T*(*c*) adapts the controller to the hardware, but gains may differ under other compute-to-bandwidth ratios.

**Discrete, offline-profiled candidates.** Both controllers select from discrete sets—Pareto-pruned execution chunks *C* = {1,024, 2,048, 4,096} (spanning the hardware throughput–bubble knee in Table 5) and checkpoint strides (default {4,096, 8,192} in the main matrix, and extended to {2,048, 4,096, 8,192, 16,384} in Section 4.3)—using startup profiling and fixed offline thresholds. Because the scheduler neither searches outside these sets nor re-profiles online, its gains come from tracking load and decoupling persistence rather than surpassing the best fixed candidate at a single point, and persistent stage-latency shifts are not tracked.

**Prefill-only scope.** Our scheduler targets the prefill instance of a PD-disaggregated deployment and does not address colocated serving with decode-bound mixed iterations (Section 5); extending decoupled chunk and stride control to colocated TPOT-constrained scheduling is future work.

## References

- Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav Gulavani, Alexey Tumanov, and Ramachandran Ramjee. 2024. Taming throughput-latency tradeoff in LLM inference with sarathi-serve. In *18th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*.

- Yushi Bai, Xin Lv, Jiajie Zhang, Hongchang Lyu, Jiankai Tang, Zhidian Huang, Zhengxiao Du, Xiao Liu, Aohan Zeng, Lei Hou, Yuxiao Dong, Jie Tang, and Juanzi Li. 2024. LongBench: A bilingual, multitask benchmark for long context understanding. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL)*, pages 3119–3137.

- Fahao Chen, Xuzhe Yan, Qi Zhang, Peng Li, Dongxiao Yu, and Song Guo. 2026. Request-adaptive execution for efficient hybrid LLM inference. *arXiv preprint arXiv:2610.37432*.

- GLM-5 Team. 2026. GLM-5: from vibe coding to agentic engineering. *Preprint*, arXiv:2602.15763.

- Chia-chi Hsieh, Zan Zong, Xinyang Chen, Jianjiang Li, Jidong Zhai, and Lijie Wen. 2026. FlowPrefill: Decoupling preemption from prefill scheduling granularity to mitigate head-of-line blocking in LLM serving. *arXiv preprint arXiv:2602.16603*.

- Cunchen Hu, Heyang Huang, Liangliang Xu, Xusheng Chen, Jiang Xu, Shuang Chen, Hao Feng, Chenxi Wang, Sa Wang, Yungang Bao, Ninghui Sun, and Yizhou Shan. 2024. Inference without interference: Disaggregate LLM inference for mixed downstream workloads. *arXiv preprint arXiv:2401.11181*.

- Yanping Huang, Youlong Cheng, Ankur Bapna, Orhan Firat, Mia Xu Chen, Dehao Chen, HyoukJoong Lee, Jiquan Ngiam, Quoc V. Le, Yonghui Wu, and Zhifeng Chen. 2019. GPipe: Efficient training of giant neural networks using pipeline parallelism. In *Advances in Neural Information Processing Systems (NeurIPS)*.

- Soonjae Hwang and Jeongseob Ahn. 2026. Revisiting pipeline parallelism for LLM serving. In *20th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*.

- Youhe Jiang, Ran Yan, and Binhang Yuan. 2025. HexGen-2: Disaggregated generative inference of LLMs in heterogeneous environment. In *International Conference on Learning Representations (ICLR)*.

- Kimi Team, Yu Zhang, Zongyu Lin, Xingcheng Yao, et al. 2025. Kimi Linear: An expressive, efficient attention architecture. *arXiv preprint arXiv:2510.26692*.

- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient memory management for large language model serving with pagedattention. In *29th ACM Symposium on Operating Systems Principles (SOSP)*.

- Chenxi Li, Weili Xu, Tianyi Zhang, Jue Wang, Zhongzhu Zhou, and Chenfeng Xu. 2026. FlashStates: Unlocking flexible hybrid state management for agentic LLM inference. Preprint and vLLM RFC #66844, https://github.com/FutureMLS-Lab/FlashStates.

- Deepak Narayanan, Aaron Harlap, Amar Phanishayee, Vivek Seshadri, Nikhil R. Devanur, Gregory R. Ganger, Phillip B. Gibbons, and Matei Zaharia. 2019. PipeDream: Generalized pipeline parallelism for DNN training. In *27th ACM Symposium on Operating Systems Principles (SOSP)*, pages 1–15.

- Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley, Mostofa Patwary, Vijay Anand Korthikanti, Dmitri Vainbrand, Prethvi Kashinkunti, Julie Bernauer, Bryan Catanzaro, Amar Phanishayee, and Matei Zaharia. 2021. Efficient large-scale language model training on GPU clusters using Megatron-LM. In *International Conference for High Performance Computing, Networking, Storage and Analysis (SC)*.

- OpenAI. 2023. Gpt-4 technical report. *arXiv preprint arXiv:2303.08774*.

- OpenChat Team. 2023. ShareGPT conversations (GPT4 subset of OpenChat V3). https://huggingface.co/datasets/openchat/openchat_sharegpt_v3.

- Rui Pan, Zhuang Wang, Zhen Jia, Can Karakus, Luca Zancato, Tri Dao, Yida Wang, and Ravi Netravali. 2025. Marconi: Prefix caching for the era of hybrid LLMs. In *Proceedings of Machine Learning and Systems (MLSys)*.

- Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini. 2024. Splitwise: Efficient generative LLM inference using phase splitting. In *ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA)*.

- Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, and Xinran Xu. 2025. Mooncake: Trading more storage for less computation — a KVCache-centric architecture for serving LLM chatbot. In *23rd USENIX Conference on File and Storage Technologies (FAST)*, pages 155–170.

- Yujia Qin, Shihao Liang, Yining Ye, Kunlun Zhu, Lan Yan, Yaxi Lu, Yankai Lin, Xin Cong, Xiangru Tang, Bill Qian, Sihan Zhao, Lauren Hong, Runchu Tian, Ruobing Xie, Jie Zhou, Mark Gerstein, Dahai Li, Zhiyuan Liu, and Maosong Sun. 2024. ToolLLM: Facilitating large language models to master 16000+ real-world APIs. In *International Conference on Learning Representations (ICLR)*.

- Qwen Team. 2025. Qwen3 technical report. *arXiv preprint arXiv:2505.09388*.

- Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. 2019. Megatron-LM: Training multi-billion parameter language models using model parallelism. *arXiv preprint arXiv:1909.08053*.

- Tencent Hunyuan Team. 2026. Hunyuan-A13B technical report. *arXiv preprint arXiv:2609.27284*.

- Genglin Wang, Wangsong Yin, Liekang Zeng, Yeerzhati Abudunuer, Haoxuan Xu, Zhenyu Yan, and Guoliang Xing. 2026. PrefixChain: Compact prefix caching for hybrid LLMs. *arXiv preprint arXiv:2611.40264*.

- Feiyang Wu, Zhuohang Bian, and Youwei Zhuo. 2026. StateCake: Compiling versioned recurrent state for branched LLM inference. *arXiv preprint arXiv:2612.14411*.

- John Yang, Carlos E. Jimenez, Alexander Wettig, Kilian Lieret, Shunyu Yao, Karthik Narasimhan, and Ofir Press. 2024. SWE-agent: Agent-computer interfaces enable automated software engineering. In *Advances in Neural Information Processing Systems (NeurIPS)*.

- Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. 2022. Orca: A distributed serving system for transformer-based generative models. In *16th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*.

- Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. 2024. SGLang: Efficient execution of structured language model programs. In *Advances in Neural Information Processing Systems (NeurIPS)*.

- Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. 2024. DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving. In *18th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*.

## A Implementation Details

We implement both controllers inside the prefill scheduler of SGLang v0.5.23. Pipeline stages publish rank-wise state-pool telemetry via shared memory; stage PP0 aggregates the rank-wise maxima, runs the controllers, and propagates decisions along the pipeline. Table 4 lists the parameters used in Section 4.

**Fast controller.** The deployed candidate chunks are 1,024, 2,048, 3,072, and 4,096 tokens, from which startup profiling prunes 3,072 (Pareto-dominated by 2,048) to leave {1,024, 2,048, 4,096}. Extended profiling across 512–16,384 tokens (Table 5) confirms that this range captures the hardware’s throughput–bubble knee: 512 drops throughput by 29.5% for only 65 ms less bubble, 2,048–4,096 already reach 96–98% of peak throughput, 8,192 adds only 2.1% throughput while nearly doubling the bubble to 1.42 s, and 12,288–16,384 are strictly Pareto-dominated (with 16,384 OOMing on PP1 at mem_fraction_static = 0.82). The uncached arrival rate *λ̂* is estimated over a 12 s wall-clock sliding window of newly observed uncached prompt tokens (probing up to 16 waiting requests per step, with host-cache hit lengths aligned to the active checkpoint stride). The utilization cap *ρ*<sub>max</sub> in the feasibility test is 0.94, with no separate token-backlog override beyond Eq. 1 and feasibility. An upshift applies once the cost advantage exceeds *δ*↑= 2%, while a downshift requires *δ*↓= 8% sustained over a hardware-calibrated hold period *P T*(*c*) (≈0.83 s at 4,096 tokens) before committing at a safe chunk boundary.

**Slow controller.** The controller evaluates a stride every *Ws* = 30 s window over rank-wise snapshots using stride candidates 4,096 and 8,192 (initial stride 4,096). The proactive capacity guard enforces a target headroom *ρ*<sub>safe</sub> = 0.90 on *ô*(*s*) and floors *ô*(*s*) from physical pool occupancy when rank-max *o*<sub>state</sub> ≥ *ρ*<sub>safe</sub> coincides with sustained evictions (∆*e*<sub>state</sub> ≥5 and ≥0.5 evictions/request) or multi-stride eviction-hole fraction ≥5%; infeasible strides upshift immediately. When the current stride is feasible, Eq. 3 uses occupancy weight *ω*<sub>state</sub> = 0.15 and minimum predicted gain *g*<sub>min</sub> = 5%, requiring at least 8 requests, no active eviction churn (≤2.0 evictions/request and < 5% holes), and *K* = 2 consecutive confirming windows before committing. Each switch is followed by a *T*<sub>cd</sub> = 60 s cooldown, and decisions hold under host KV pressure (*o*<sub>kv</sub> ≥0.85).

| Parameter | Value | Parameter | Value |
|---|---|---|---|
| *Fast execution controller* |  | *Slow persistence controller* |  |
| Candidate chunks (tokens) | 1,024 / 2,048 / 4,096 | Stride candidates / initial (tokens) | 4,096, 8,192 / 4,096 |
| Arrival-rate window *Wr* | 12 s | Window / confirmations / cooldown | 30 s / 2 / 60 s |
| Downshift hold period | auto (*P T*(*c*)) | Safety margin *ρ*<sub>safe</sub> | 0.90 |
| Max probed waiting reqs | 16 | Occupancy weight *ω*<sub>state</sub> | 0.15 |
| Utilization cap *ρ*<sub>max</sub> | 0.94 | Min. predicted gain *g*<sub>min</sub> | 5% |
| Upshift / downshift margin (*δ↑/δ↓*) | 2% / 8% | Observed-pressure guard | *o*<sub>state</sub> ≥ *ρ*<sub>safe</sub> with evict/hole |
| *Serving stack* |  | Min. reqs / KV-pressure hold | ≥8 / *o*<sub>kv</sub> ≥0.85 |
| Engine / Parallelism / Write policy | SGLang v0.5.23 / PP8 / write-back | Eviction-churn cap (evict/req, hole) | ≤2.0, < 5% |

Table 4: Controller parameters used in the main evaluation.

| Chunk (tokens) | Stage latency (ms) | Pipeline bubble (ms) | Throughput (k tok/s) | % of peak | Operating regime |
|---|---|---|---|---|---|
| 512 | 22.5 | 158 | 22.7 | 56.1% | Launch-bound (−29.5% vs. 1,024) |
| **1,024** | **31.8** | **222** | **32.2** | **79.7%** | **Active Pareto frontier** |
| **2,048** | **52.5** | **368** | **39.0** | **96.4%** | **Active Pareto frontier** |
| 3,072† | 80.4 | 563 | 38.2 | 94.5% | Pruned (dominated by 2,048) |
| **4,096** | **103.4** | **724** | **39.6** | **97.9%** | **Active Pareto frontier** |
| 6,144 | 154.7 | 1,083 | 39.7 | 98.2% | Saturated (+0.3% tok/s, +50% bubble) |
| 8,192 | 202.5 | 1,418 | 40.5 | 100.0% | Saturated (+2.1% tok/s, 1.96× bubble) |
| 12,288† | 313.9 | 2,197 | 39.1 | 96.8% | Dominated by 4,096 |
| 16,384† | 424.9 | 2,974 | 38.6 | 95.3% | Dominated by 2,048; OOM at 0.82 |

Table 5: Startup profile on eight Pro6000D stages (three-run mean at mem_fraction_static = 0.45; spread < 0.5%; within 0.3 ms of 0.82 for 512–8,192). †Pareto-dominated and pruned.

**Closed-form estimators for *D*, *ô*(*s*), and *R*(*s*).** Without external document IDs, the slow controller identifies each admitted request *q* of prompt length *L*<sub>q</sub> ≥ 64 using a prefix fingerprint *k*(*q*) = *h*(ids<sub>q</sub>[: min(*L*<sub>q</sub>, 1024)]). When a multi-turn session grows past 1,024 tokens with matched KV prefix *ℓ*<sup>kv</sup><sub>q</sub> ∈ [64, 1024) and *ℓ*<sup>kv</sup><sub>q</sub> < *L*<sub>q</sub>, the prior short-prefix key *h*(ids<sub>q</sub>[: *ℓ*<sup>kv</sup><sub>q</sub>]) is merged into *k*(*q*) so the growing conversation is not double-counted. The working set *D*<sub>t</sub> retains keys active within the sliding horizon *H* = max(120 s, 4*Ws*) (120 s at default *Ws* = 30 s), recording |*d*| = max<sub>*q*∈*d*</sub> *L*<sub>q</sub> and base occupancy *ô*<sub>base</sub>(*s*) = *C*<sub>state</sub><sup>−1</sup> ∑<sub>*d*∈*D*<sub>t</sub></sub> max(1, ⌈|*d*|/*s*⌉). When physical pool occupancy *o*<sub>state</sub> ≥*ρ*<sub>safe</sub> coincides with sustained evictions (∆*e*<sub>state</sub> ≥5 and ∆*e*<sub>state</sub>/*N*<sub>w</sub> ≥0.5) or eviction-hole fraction ≥5%, the controller applies the physical occupancy floor

$$\hat{o}(s) = \max\left(\hat{o}_{\text{base}}(s),\, o_{\text{state}} \frac{s_{\text{cur}}}{s}\right) \tag{4}$$

For each request *q* in window *w* with KV prefix match *ℓ*<sup>kv</sup><sub>q</sub> > 0 and reusable recurrent-state match *ℓ*<sup>state</sup><sub>q</sub>, let *g*<sub>q</sub> = max(0, *ℓ*<sup>kv</sup><sub>q</sub> − *ℓ*<sup>state</sup><sub>q</sub>). Requests with *g*<sub>q</sub> > *s*<sub>cur</sub> are classified as eviction holes (counted toward the hole guard rather than alignment cost). Over the remaining matched requests *Q*<sub>w</sub> = {*q* ∈ *w* : *ℓ*<sup>kv</sup><sub>q</sub> > 0, *g*<sub>q</sub> ≤ *s*<sub>cur</sub>}, the counterfactual alignment residual for any candidate *s* on the nested power-of-two stride lattice is accumulated online in *O*(|*S*|) space:

$$r_q(s) = \begin{cases} g_q, & s = s_{\text{cur}}, \\ g_q \bmod s, & s < s_{\text{cur}}, \\ g_q + \min\left(\ell^{\text{state}}_q, \left\lfloor (s - s_{\text{cur}})/2 \right\rfloor\right), & s > s_{\text{cur}}. \end{cases} \tag{5}$$

To keep the reuse forecast independent of state-pool eviction, intrinsic prefix reuse is tracked from KV match lengths via a window-level EWMA with *α* = 0.5:

$$u_w = \frac{\sum_{q \in w} \ell^{\text{kv}}_q}{\max(1, \sum_{q \in w} L_q)}, \qquad \hat{u}_w = \alpha u_w + (1-\alpha)\hat{u}_{w-1} \tag{6}$$

initialized with *û*<sub>0</sub> = *u*<sub>0</sub>. Normalizing by window uncached work *U*<sub>w</sub> = ∑<sub>*q*∈*w*</sub> max(1, *L*<sub>q</sub> − *ℓ*<sup>state</sup><sub>q</sub>) yields the alignment residual term in Eq. 3:

$$R(s) = \frac{\max(0.05, \hat{u}_w) \sum_{q \in Q_w} r_q(s)}{U_w} \tag{7}$$

## B Additional Experimental Results

This appendix provides additional experimental results referenced in Section 4: the remaining light-pressure synthetic workloads (agent_burst and rag_heavy, Figure 11), the numerical eviction-stress results (Table 6), the full chunk–stride ablation matrix under heavy memory pressure (Table 7), the full OAT hyperparameter sensitivity sweep (Table 8), a four-stride multi-regime capacity-crossing study (Section B.1, Table 9), and a trace-driven comparison and orthogonality study with Marconi eviction (Section B.2, Table 10).

Figure 11: Additional light-pressure production-trace workloads.

| Configuration | 0.5 RPS 1.632 TPM | 1 RPS 3.075 TPM | 2 RPS 5.719 TPM | 3 RPS 7.733 TPM |
|---|---|---|---|---|
| **hicache_std (heavy memory pressure / eviction stress)** |  |  |  |  |
| OURS | 0.493±0.003/1.710±0.132/2.138±0.059<br>80.06±0.13% | 0.724±0.015/2.017±0.091/2.813±0.027<br>75.46±1.32% | 1.355±0.029/2.854±0.144/4.598±0.162<br>75.50±1.28% | 2.453±0.010/5.068±0.130/6.618±0.459<br>75.55±1.34% |
| SGLang-Dyn | 2.159±0.269/5.763±0.680/7.453±1.174<br>40.24±5.12% | 11.569±5.734/22.301±8.146/25.769±9.099<br>42.59±6.68% | 30.753±5.035/40.092±7.986/42.927±8.040<br>44.32±6.34% | 32.560±4.019/46.662±8.396/48.234±8.353<br>45.18±6.68% |
| Fixed 1024 | 3.863±0.224/6.925±0.540/8.830±0.558<br>12.42±2.66% | 40.070±0.352/48.998±2.880/51.938±2.075<br>12.20±2.78% | 61.786±0.416/77.022±0.420/78.748±0.192<br>12.20±2.78% | 67.327±2.368/78.708±0.820/81.225±1.358<br>11.87±2.22% |
| Fixed 2048 | 2.151±0.178/4.364±0.481/5.944±0.650<br>31.86±3.40% | 14.447±1.629/23.894±1.459/25.185±1.069<br>30.99±2.22% | 34.908±1.923/43.365±1.981/45.302±2.213<br>33.58±2.21% | 35.753±1.998/51.743±3.590/53.023±3.606<br>34.01±2.96% |
| Fixed 4096 | 1.051±0.110/2.036±0.199/2.647±0.343<br>80.13±0.05% | 1.382±0.278/2.456±0.360/3.218±0.296<br>75.55±1.49% | 1.931±0.408/4.118±0.884/6.825±1.743<br>75.56±1.48% | 2.770±0.509/4.721±0.534/6.451±0.445<br>75.56±1.48% |
| Fixed 8192 | 1.813±0.311/3.092±0.396/4.418±0.590<br>78.13±0.04% | 1.973±0.742/3.435±0.739/4.368±0.703<br>79.07±1.93% | 3.242±0.904/4.208±0.913/5.589±0.790<br>77.22±0.34% | 4.115±1.045/6.648±1.153/7.671±1.274<br>77.22±0.34% |
| **hicache_agent (heavy memory pressure / eviction stress)** |  |  |  |  |
| Configuration | — | 1 RPS 3.346 TPM | 2 RPS 6.375 TPM | 3 RPS 8.375 TPM |
| OURS | — | 0.544±0.010/1.459±0.090/2.605±0.053<br>87.13±0.16% | 0.787±0.008/2.013±0.028/3.586±0.015<br>87.26±0.09% | 1.187±0.062/2.741±0.142/3.909±0.122<br>87.16±0.18% |
| SGLang-Dyn | — | 10.087±6.370/22.894±8.978/28.255±9.206<br>44.88±5.40% | 30.417±3.969/39.521±8.185/42.528±9.226<br>48.18±3.71% | 35.019±2.895/51.095±10.587/52.968±11.777<br>45.79±4.82% |
| Fixed 1024 | — | 46.166±2.695/56.066±8.926/60.010±8.249<br>14.79±6.43% | 64.513±5.256/81.064±7.696/85.365±6.680<br>16.98±8.13% | 69.132±7.398/84.538±6.287/87.014±6.103<br>16.58±8.01% |
| Fixed 2048 | — | 14.962±2.848/28.495±2.941/31.296±2.442<br>31.83±6.37% | 37.568±6.087/46.906±4.101/48.642±4.369<br>35.97±7.43% | 40.107±5.584/56.469±5.730/58.163±5.731<br>35.18±6.99% |
| Fixed 4096 | — | 1.193±0.074/2.308±0.320/3.403±0.503<br>82.50±5.97% | 1.756±0.051/3.656±1.188/5.138±1.172<br>82.51±5.98% | 2.886±1.332/5.237±2.570/6.253±2.499<br>82.49±5.97% |
| Fixed 8192 | — | 1.990±0.362/3.182±0.408/4.290±0.661<br>86.44±0.31% | 2.827±0.793/3.990±0.893/5.494±0.742<br>86.50±0.26% | 3.287±0.956/4.766±1.177/5.868±1.144<br>86.46±0.31% |

Table 6: Eviction-stress results for Figure 6: P50/P90/P99 TTFT (s) over hit rate (%) (three-run mean ± std).

| Configuration | 0.5 RPS 1.632 TPM | 1 RPS 3.075 TPM | 2 RPS 5.719 TPM | 3 RPS 7.733 TPM |
|---|---|---|---|---|
| **Execution-chunk ablation (stride fixed at 4,096)** |  |  |  |  |
| Fixed 1024 | 0.484±0.002/1.904±0.010/4.694±0.432<br>80.09±0.00% | 0.717±0.002/2.308±0.004/3.530±0.005<br>74.61±0.00% | 1.668±0.004/3.234±0.011/6.420±0.005<br>74.70±0.00% | 4.424±0.019/7.038±0.007/11.477±0.026<br>74.70±0.00% |
| Fixed 2048 | 0.600±0.001/1.880±0.006/4.405±0.020<br>80.55±0.02% | 0.894±0.003/2.051±0.002/2.946±0.010<br>75.06±0.02% | 1.345±0.023/2.788±0.006/4.414±0.011<br>75.11±0.02% | 2.322±0.018/4.447±0.019/6.929±0.002<br>75.12±0.02% |
| Fixed 4096 (coupled) | 1.051±0.110/2.036±0.199/2.647±0.343<br>80.13±0.05% | 1.382±0.278/2.456±0.360/3.218±0.296<br>75.55±1.49% | 1.931±0.408/4.118±0.884/6.825±1.743<br>75.56±1.48% | 2.770±0.509/4.721±0.534/6.451±0.445<br>75.56±1.48% |
| SGLang-Dyn, *s*=4096 | 1.240±0.014/2.487±0.075/4.899±0.140<br>77.39±0.15% | 1.570±0.039/2.415±0.043/3.794±0.024<br>75.84±0.14% | 2.375±0.079/4.302±0.055/5.666±0.077<br>76.07±0.19% | 7.923±0.089/9.391±0.165/10.466±0.219<br>76.07±0.19% |
| Dynamic chunk | 0.495±0.004/1.773±0.018/2.174±0.030<br>80.02±0.20% | 0.752±0.030/2.094±0.036/2.928±0.045<br>74.57±0.22% | 1.477±0.045/3.087±0.024/4.998±0.107<br>74.64±0.17% | 2.716±0.164/5.403±0.054/7.254±0.088<br>74.64±0.17% |
| Dynamic + selector (OURS) | 0.493±0.003/1.710±0.132/2.138±0.059<br>80.06±0.13% | 0.724±0.015/2.017±0.091/2.813±0.027<br>75.46±1.32% | 1.355±0.029/2.854±0.144/4.598±0.162<br>75.50±1.28% | 2.453±0.010/5.068±0.130/6.618±0.459<br>75.55±1.34% |
| **Stride ablation (execution chunk fixed; *s*=4096 rows above)** |  |  |  |  |
| Fixed 1024 (coupled) | 3.863±0.224/6.925±0.540/8.830±0.558<br>12.42±2.66% | 40.070±0.352/48.998±2.880/51.938±2.075<br>12.20±2.78% | 61.786±0.416/77.022±0.420/78.748±0.192<br>12.20±2.78% | 67.327±2.368/78.708±0.820/81.225±1.358<br>11.87±2.22% |
| Fixed 1024, *s*=8192 | 0.597±0.004/1.958±0.003/4.498±0.017<br>75.90±0.00% | 0.782±0.007/1.924±0.007/3.542±0.005<br>74.42±0.00% | 1.837±0.010/3.808±0.014/5.198±0.016<br>74.67±0.00% | 8.275±0.036/9.603±0.036/10.836±0.230<br>75.42±0.00% |
| Fixed 2048 (coupled) | 2.151±0.178/4.364±0.481/5.944±0.650<br>31.86±3.40% | 14.447±1.629/23.894±1.459/25.185±1.069<br>30.99±2.22% | 34.908±1.923/43.365±1.981/45.302±2.213<br>33.58±2.21% | 35.753±1.998/51.743±3.590/53.023±3.606<br>34.01±2.96% |
| Fixed 2048, *s*=8192 | 0.770±0.009/1.961±0.004/4.440±0.005<br>76.37±0.02% | 0.942±0.005/1.866±0.002/2.967±0.006<br>75.46±0.20% | 1.431±0.038/2.554±0.017/4.062±0.082<br>76.31±0.46% | 2.921±0.140/5.771±0.150/6.554±0.052<br>76.40±0.53% |
| Fixed 4096, *s*=8192 | 1.282±0.017/2.477±0.142/4.713±1.567<br>77.45±0.02% | 1.100±0.016/2.233±0.001/3.004±0.010<br>80.00±0.00% | 2.102±0.009/3.094±0.025/4.609±0.014<br>77.47±0.01% | 3.380±0.346/5.487±0.190/6.786±0.256<br>77.47±0.01% |
| Dynamic chunk (coupled) | 0.636±0.019/4.108±0.107/5.298±0.060<br>62.65±1.45% | 1.654±0.059/9.866±0.719/12.336±0.808<br>58.64±0.82% | 8.136±0.484/14.246±1.030/15.524±1.034<br>61.66±0.85% | 16.012±0.892/19.253±0.969/21.224±0.925<br>61.66±0.86% |
| Dynamic chunk, *s*=8192 | 0.562±0.002/1.838±0.001/2.133±0.004<br>77.43±0.05% | 0.764±0.009/1.937±0.023/2.893±0.061<br>75.87±0.06% | 1.388±0.069/2.913±0.023/4.899±0.081<br>76.19±0.08% | 3.247±0.065/6.156±0.067/7.096±0.087<br>76.24±0.04% |
| Fixed 4096, selector on | 1.128±0.006/2.173±0.038/2.865±0.001<br>80.13±0.02% | 1.560±0.010/2.720±0.011/3.698±0.057<br>74.69±0.01% | 2.188±0.030/5.928±1.299/16.074±13.360<br>74.72±0.01% | 3.179±0.043/5.274±0.060/7.107±0.012<br>74.73±0.01% |

Table 7: Chunk × stride ablation matrix on hicache_std: P50/P90/P99 TTFT (s) over hit rate (%) (three-run mean ± std).

**(a) Fast execution controller OAT sensitivity on std_mixed (TTFT in ms: P50/P90/P99, Hit%)**

| Setting | 1.0 RPS (P50/P90/P99) | Hit% | 3.0 RPS (P50/P90/P99) | Hit% |
|---|---|---|---|---|
| Default (*ρ*<sub>max</sub>=0.94, *δ*↑=2%, *δ*↓=8%, *Wr*=12 s) | 548.1/1688.5/2595.3 | 80.44% | 1815.3/3671.4/5264.9 | 80.48% |
| *ρ*<sub>max</sub> = 0.90 | 555.7/1732.0/2572.3 | 80.45% | 1815.8/3733.0/5276.9 | 80.48% |
| *ρ*<sub>max</sub> = 0.97 | 555.8/1765.6/2572.2 | 80.44% | 1831.3/3659.6/5354.0 | 80.48% |
| Upshift margin *δ*↑= 1% | 556.7/1730.6/2569.2 | 80.44% | 1815.4/3678.9/5277.3 | 80.48% |
| Upshift margin *δ*↑= 4% | 557.4/1728.0/2596.9 | 80.44% | 1817.3/3684.7/5283.8 | 80.48% |
| Downshift margin *δ*↓= 4% | 556.2/1725.7/2571.0 | 80.44% | 1827.4/3684.4/5285.0 | 80.48% |
| Downshift margin *δ*↓= 12% | 560.7/1760.3/2569.9 | 80.44% | 1822.1/3688.3/5292.8 | 80.48% |
| Arrival-rate window *Wr* = 6 s | 577.4/1759.1/2571.1 | 80.44% | 1923.4/3661.0/5162.9 | 80.48% |
| Arrival-rate window *Wr* = 24 s | 556.6/1725.5/2571.1 | 80.44% | 1796.7/3543.9/4838.8 | 80.48% |

**(b) Slow persistence controller OAT sensitivity on hicache_std (TTFT in s: P50/P99 (Hit%))**

| Setting | 0.5 RPS | 1.0 RPS | 3.0 RPS |
|---|---|---|---|
| Default (*ρ*<sub>safe</sub>=0.90, *ω*=0.15, *g*<sub>min</sub>=5%, *Ws*=30 s, *K*=2, *T*<sub>cd</sub>=60 s) | 0.491/2.170 (80.1%) | 0.739/2.811 (74.7%) | 2.477/6.949 (74.7%) |
| Safety margin *ρ*<sub>safe</sub> = 0.85 | 0.490/2.182 (80.1%) | 0.738/2.810 (74.7%) | 2.431/6.878 (74.8%) |
| Safety margin *ρ*<sub>safe</sub> = 0.95 | 0.492/2.176 (80.2%) | 0.732/2.808 (74.7%) | 2.422/6.870 (74.8%) |
| Occupancy weight *ω*<sub>state</sub> = 0.05 | 0.491/2.170 (80.1%) | 0.730/2.813 (74.7%) | 2.474/6.878 (74.8%) |
| Occupancy weight *ω*<sub>state</sub> = 0.30 | 0.488/2.174 (80.2%) | 0.741/2.810 (74.7%) | 2.439/6.965 (74.8%) |
| Min. predicted gain *g*<sub>min</sub> = 2% | 0.495/2.125 (79.8%) | 0.759/2.827 (74.3%) | 2.524/7.093 (74.4%) |
| Min. predicted gain *g*<sub>min</sub> = 10% | 0.490/2.179 (80.2%) | 0.740/2.814 (74.7%) | 2.401/6.870 (74.8%) |
| Stride window *Ws* = 15 s | 0.496/2.138 (79.8%) | 0.766/2.820 (74.3%) | 2.500/6.998 (74.5%) |
| Stride window *Ws* = 60 s | 0.491/2.120 (80.1%) | 0.705/2.796 (77.2%) | 2.496/6.248 (77.3%) |
| Confirmations *K* = 1 | 0.491/2.177 (80.1%) | 0.735/2.849 (74.7%) | 2.452/6.903 (74.7%) |
| Confirmations *K* = 3 | 0.496/2.173 (80.1%) | 0.744/2.813 (74.7%) | 2.432/6.656 (74.8%) |
| Cooldown *T*<sub>cd</sub> = 30 s | 0.492/2.175 (80.1%) | 0.741/2.844 (74.7%) | 2.471/6.831 (74.7%) |
| Cooldown *T*<sub>cd</sub> = 120 s | 0.494/2.175 (80.1%) | 0.734/2.839 (74.7%) | 2.459/6.903 (74.7%) |

Table 8: OAT hyperparameter sensitivity results for Figure 9.

### B.1 Multi-Regime Capacity Crossing Over Four Strides

Table 9 reports the full numerical results for the four-stride capacity-crossing ablation in Section 4.3. All five arms run on GLM-5.3-Flash with dynamic execution chunking (*c* = Dyn) and mem_fraction_static = 0.45 (1,715 host Mamba state slots and 33.4M host KV tokens). The workload steps causally without flushing caches through 40, 80, 160, and 320 64k-token documents across four 90 s phases that issue 585, 450, 225, and 180 requests at 6.5, 5.0, 2.5, and 2.0 RPS (1,440 requests in total, uniform prefix cut lengths in [24,576, 57,344) at step 512). Each phase keeps host KV occupancy ≤61.3% while matching one stride’s 0.75× state-pool footprint (1,280 of 1,715 slots) and pushing finer strides into 1.49×–5.97× oversubscription. All 20 arm-phase runs finish with zero request errors and zero PP relay fallbacks. In Phase D, OURS trails Fixed *s*=16,384 (0.546 vs. 0.533 s P50) solely because causal non-flushing transitions leave earlier denser checkpoints from Phases A–C in the pool until evicted.

| Configuration | Phase A 40 docs, 6.5 RPS | Phase B 80 docs, 5.0 RPS | Phase C 160 docs, 2.5 RPS | Phase D 320 docs, 2.0 RPS | 4-Phase Mean (1,440 reqs) |
|---|---|---|---|---|---|
| OURS (*S*4={2k, 4k, 8k, 16k}) | 0.576/0.686/0.759<br>95.75% | 0.553/0.647/0.723<br>95.76% | 0.360/0.715/1.058<br>93.05% | 0.546/1.141/1.828<br>81.45% | 0.509/0.797/1.092<br>91.50% |
| Fixed *s*=2,048 | 0.578/0.688/0.765<br>95.79% | 0.551/0.650/0.724<br>95.90% | 0.382/1.212/1.984<br>88.58% | 14.078/24.786/25.759<br>40.92% | 3.897/6.834/7.308<br>80.30% |
| Fixed *s*=4,096 | 0.569/0.667/0.729<br>96.06% | 0.577/0.665/0.723<br>95.44% | 0.370/0.890/2.130<br>90.37% | 9.673/17.983/19.227<br>45.51% | 2.797/5.051/5.702<br>81.85% |
| Fixed *s*=8,192 | 0.668/0.878/1.074<br>92.97% | 0.647/0.835/0.961<br>91.99% | 0.397/0.760/0.821<br>91.20% | 0.914/2.132/2.800<br>75.89% | 0.656/1.151/1.414<br>88.01% |
| Fixed *s*=16,384 | 1.765/8.905/9.469<br>89.79% | 1.018/1.688/2.202<br>87.72% | 0.616/1.079/1.469<br>85.16% | 0.533/1.135/1.314<br>82.40% | 0.983/3.202/3.614<br>86.27% |

Table 9: Four-stride capacity-crossing results for Figure 8: P50/P90/P99 TTFT (s) over hit rate (%) (best, second-best).

### B.2 Comparison and Orthogonality with Marconi Eviction

Marconi’s open-source artifact (Pan et al., 2025) is a CPU trace-driven radix-tree simulator without GPU prefill execution, chunked pipeline parallelism, or separated KV and recurrent-state pools. To compare directly under identical state-pool constraints, we evaluate Marconi’s admission and utility-aware eviction (evict_v2) inside a calibrated hybrid checkpoint simulator (*C*<sub>state</sub>=1,715 slots) on two traces: (a) the four-phase capcross4_v1 trace (720 requests at constant 2.0 RPS), the constant-rate variant of the 1,440-request capcross4_varrps_v1 trace in Table 9, where simulated OURS (V4) + LRU matches the hardware hit rate closely (88.00% vs. 89.59% on GLM-5.3-Flash), and (b) a skewed Zipf (*s*=1.0, 320 64k-token documents, 720 requests) trace testing hot/cold document popularity skew. We evaluate three Marconi variants: Marconi-Orig (leaf and branch-off checkpointing only), Marconi-OrigMem (periodic strides with evict_v2 using its original combined KV+SSM byte denominator, reporting the best efficiency weight *α*∗∈{0, 0.5, 1, 2, 5, 20}), and Marconi-Slot (a stronger adaptation for separated pools that normalizes FLOP savings by unit slot cost).

Table 10 highlights three findings. First, Marconi-Orig achieves only 49.12% mean hit rate on capcross4_v1 and 59.18% on Zipf because branch-only placement cannot serve arbitrary partial-prefix cuts without periodic checkpoints. Second, grafting evict_v2 onto fixed fine strides does not remove the cost of over-dense checkpointing: Marconi-OrigMem still drops to 38.83%–55.58% in Phase D (trailing OURS + LRU at 73.76%/88.00% mean), while even the strongest oracle-tuned Marconi-Slot (*α*∗=20) incurs 1.72–3.63× more checkpoint writes (4,997–10,566 vs. 2,912) and 2.74–7.39× more evictions (3,282–8,851 vs. 1,197) on capcross4_v1—and 2.0–4.2× more writes on Zipf—by continually writing fine checkpoints and thinning intermediate nodes via eviction. Third, our source-rate stride controller and Marconi’s eviction are complementary: pairing OURS (V4) with Marconi-Slot at default *α*=1.0 achieves 92.05% mean hit rate on capcross4_v1 and the highest Zipf hit rate overall (90.45%) while keeping checkpoint writes and evictions at the minimum (2,620–2,845 writes and 905–1,130 evictions).

**(a) Four-phase capacity crossing (capcross4_v1, 1,715 state slots, 720 reqs)**

| Policy | Phase A | Phase B | Phase C | Phase D | Mean Hit% | Writes | Evictions |
|---|---|---|---|---|---|---|---|
| Fixed *s*=2,048 + LRU | 97.96% | 77.54% | 41.30% | 23.03% | 59.96% | 15,221 | 13,506 |
| Fixed *s*=4,096 + LRU | 95.38% | 95.38% | 73.30% | 40.32% | 76.10% | 6,145 | 4,430 |
| Marconi-Orig (branch-only, *α*=1) | 53.38% | 57.96% | 49.68% | 35.47% | 49.12% | 1,012 | 0 |
| Fixed *s*=2,048 + Marconi-OrigMem (*α*∗=0.5) | 97.96% | 90.76% | 69.86% | 38.83% | 74.35% | 13,213 | 11,498 |
| Fixed *s*=4,096 + Marconi-OrigMem (*α*∗=2.0) | 95.38% | 95.38% | 90.39% | 55.58% | 84.18% | 5,581 | 3,866 |
| Fixed *s*=2,048 + Marconi-Slot (*α*∗=20) | 97.96% | 96.38% | 93.29% | 85.69% | 93.33% | 10,566 | 8,851 |
| Fixed *s*=4,096 + Marconi-Slot (*α*∗=20) | 95.38% | 95.38% | 93.49% | 85.97% | 92.56% | 4,997 | 3,282 |
| OURS (V4) + LRU | 95.38% | 95.72% | 87.12% | 73.76% | 88.00% | 2,912 | 1,197 |
| OURS (V4) + Marconi-Slot (*α*=1.0) | 95.38% | 95.72% | 92.00% | 85.11% | 92.05% | 2,845 | 1,130 |

**(b) Skewed Zipf workload (*s*=1.0, 320 docs, 1,715 state slots, 720 reqs)**

| Policy | Hit% | Uncached | Writes | Evictions |
|---|---|---|---|---|
| Fixed *s*=2,048 + LRU | 60.28% | 11.65M | 15,331 | 13,616 |
| Fixed *s*=4,096 + LRU | 69.47% | 8.95M | 6,669 | 4,954 |
| Marconi-Orig (branch-only, *α*=1) | 59.18% | 11.97M | 926 | 0 |
| Fixed *s*=2,048 + Marconi-Slot (*α*=1.0) | 88.66% | 3.33M | 11,268 | 9,553 |
| Fixed *s*=4,096 + Marconi-Slot (*α*=1.0) | 87.78% | 3.58M | 5,358 | 3,643 |
| OURS (V4) + LRU | 73.70% | 7.71M | 2,706 | 991 |
| OURS (V4) + Marconi-Slot (*α*=1.0) | 90.45% | 2.80M | 2,620 | 905 |

Table 10: Trace-driven comparison with Marconi (Pan et al., 2025) (best, second-best hit rate and periodic-checkpointing churn).
