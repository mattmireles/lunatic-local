# Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving

> **Paper metadata**
>
> - **Authors:** Runguo Li, Dezhen Lu, Lingxiang Gao
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-04; revision 2026-12-07
> - **Identifier:** arXiv:2612.07603v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.07603v2)
> - **Ingest source:** `README/Papers/pdfs/run-exact-rest-compressed-slot-efficient-recurrent-state-caching-for-hybrid-llm-serving.pdf` ([PDF](https://arxiv.org/pdf/2612.07603))
> - **Source SHA-256:** `51fe31b1c493b3099ec63608caeaca9bc65b093c41b4c7f536272c608579c978`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [Shallow Encoding Emits Deep Memories](./shallow-encoding-emits-deep-memories.md) — Distinguish compressed checkpoint storage from the live state used for updates.
- [SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving](./sinkstate-on-the-fly-svd-of-recurrent-states-for-efficient-hybrid-llm-serving.md) — Distinguish compressed checkpoint storage from the live state used for updates.

---

# Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving

Runguo Li<sup>1</sup>   Dezhen Lu<sup>2</sup>   Lingxiang Gao<sup>3</sup>

<sup>1</sup>University of Illinois Urbana-Champaign, Urbana, IL, USA <sup>2</sup>University of Tübingen, Tübingen, Germany <sup>3</sup>Swan College, Central South University of Forestry and Technology, China. Correspondence to: Runguo Li <runguol2@illinois.edu>.

_Preprint. December 8, 2026._

_Figure 1._ **Run exact, rest compressed.** (a) State held by one running request of Qwen3.5-9B under three designs, and the requests that then fit in the same GPU memory. Exact engines reserve fp32 slots for the copies that prefix caching needs; a compressed running state fits more requests but perturbs every decoding step; STATETIER keeps one exact running state and stores each copy as an int8 checkpoint on demand. (b) Accuracy change against throughput on Nemotron-Nano-9B-v2 (band: within one standard error of fp32). STATETIER is the fastest configuration that leaves accuracy unchanged.

## Abstract

Hybrid language models replace most attention layers with linear-attention or state-space layers that carry a fixed-size recurrent state. In serving, this state is the scarce resource: prefix caching needs copies of it, and engines either reserve several full-precision state slots per request, which caps concurrency while memory sits idle, or compress the running state, which costs up to 11 points of reasoning accuracy. We show that this dilemma comes from giving one precision to two different uses of the state. A _running_ state is rewritten at every token, so its rounding errors accumulate in proportion to a head’s memory length; a _resting_ state, held as a snapshot or a cached prefix, is rounded once, and we prove that the recurrence contracts this error and bounds it per output channel when the state is quantized along its value axis. STATETIER therefore runs exact and rests compressed: each request owns a single fp32 running state, every resting copy is an int8 checkpoint allocated on demand, and one elastic memory pool is shared by running states, checkpoints and the KV cache. On production hybrid models from two architecture families, STATETIER preserves fp32 accuracy and delivers up to 2.2× the serving throughput of the best exact configuration of SGLang, with no calibration data and no memory split to tune.

## 1. Introduction

Hybrid language models keep a few attention layers and replace the rest with linear-attention or state-space layers (Lieber et al., 2024; NVIDIA, 2025b; Yang et al., 2025; Kimi Team, 2025). A recurrent layer summarizes the context in a state of fixed size instead of a key-value (KV) cache that grows with every token, which makes long generation cheaper and has carried these architectures into production model families such as Qwen3.5 and Nemotron Nano (Qwen Team, 2026; NVIDIA, 2025a). Their most demanding workloads are agents and multi-turn conversations, which return to the same long context many times and rely on prefix caching to avoid recomputing it (Zheng et al., 2024; Qin et al., 2025; Gao et al., 2024).

The recurrent state changes what a prefix cache must store. A cached prefix is reusable only if the engine also holds the state at the end of that prefix, so the cache keeps state checkpoints next to its KV entries (Pan et al., 2025). Two properties make these checkpoints expensive. The state is large: one request of Nemotron-Nano-9B-v2 carries 137 MiB of fp32 state, as much memory as 8,800 tokens of its KV cache. And whereas KV is append-only, the state is overwritten at every decoding step, so each checkpoint is a full copy that the engine must take while the request runs.

Existing engines pay for these copies in one of two ways (Figure 1a). Exact engines keep the state in fp32 and reserve several state slots per request to hold its copies; SGLang reserves five (SGLang Team, 2026). The reservation then determines how many requests can run: on Qwen3.5-9B, decoding stops at 43 concurrent requests while more than a third of the state pool is never used (Section 2). The alternative is to shrink the state itself, to bf16 or to a calibrated low-bit format (Pan et al., 2026a; Zhang et al., 2026; Yao et al., 2026). Concurrency rises, but every decoding step now computes with a rounded state, and the damage surfaces where reasoning is long: on MATH-500, a bf16 state costs Qwen3.5-9B 11 points of accuracy, and the best calibrated low-bit formats still cost 6 to 7. Serving a hybrid model today thus trades exactness against concurrency.

We show that this trade-off is an artifact of storing one object at one precision when it is used in two different ways. A _running_ state belongs to a request that is decoding. It is read and rewritten at every token, so a low-precision format injects a fresh rounding error at every step, and these errors accumulate in proportion to the memory length of a head. A _resting_ state is a copy that no kernel updates: a snapshot of a running request, or a checkpoint in the prefix cache. It is written once and read once, when a request resumes from it, so its rounding error enters the computation a single time, as a perturbation of the initial state. We prove that the recurrence contracts this perturbation at the rate at which each head forgets, and that quantizing the state along its value axis bounds the error of every output channel by that channel’s own magnitude (Section 3). Precision should therefore follow the use of a copy, and existing designs spend it in the wrong place: exact engines hold resting copies in fp32, and low-bit formats take precision away from the running state.

We build STATETIER on the resulting principle, _run exact, rest compressed_, in three steps. First, each running request owns exactly one fp32 state, and decoding performs the arithmetic of the unmodified model. Second, every resting copy is an int8 checkpoint with one scale per value channel, a quarter of the size and allocated on demand instead of reserved at admission. Third, with the reservation gone, running states, checkpoints and KV share a single elastic memory pool: the checkpoint region floats between the other two, requests are admitted by byte feasibility, and a checkpoint is evicted together with the KV that only it keeps alive, in order of the prefill it saves per byte. The engine has no state-to-KV ratio left to tune, and the checkpoint format needs no calibration data.

On production hybrids from two architecture families, STATETIER leaves accuracy unchanged, both on zero-shot reasoning and when every request resumes from a compressed checkpoint, whereas every compressed running state we evaluate loses accuracy. In online multi-turn serving, STATETIER delivers up to 2.2× the throughput of the best exact configuration of SGLang and lowers the median time to first token by up to two orders of magnitude; on agent workloads it is up to 1.95× faster than vLLM (Kwon et al., 2023) (Figure 1b). In summary, this paper makes the following contributions.

- **Characterization.** We quantify the two costs of serving the recurrent state today: slot reservation caps exact engines far below their memory, and a compressed running state costs up to 11 points of accuracy (Section 2).

- **Principle and analysis.** We separate the precision requirements of running and resting state, to our knowledge for the first time: a resting error is contracted by the recurrence and bounded per output channel without calibration, whereas a running error sums such errors over all decoded steps (Section 3).

- **System.** We design an elastic state pool in which running states, int8 checkpoints and KV share one byte budget, with byte-feasible admission and value-aware eviction (Section 4).

- **Evaluation.** On Qwen3.5, Qwen3.8 and Nemotron models, STATETIER matches fp32 accuracy at up to 2.2× the throughput of the best exact SGLang configuration (Section 5).

## 2. Background and Motivation

### 2.1. Recurrent State in Hybrid Models

A linear-attention head with a gated delta rule (Yang et al., 2025; 2024b) keeps a matrix state $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ that is updated and read at every token $t$:

$$
\mathbf{S}_t = \mathbf{S}_{t-1}\,\alpha_t\left(I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top, \qquad \mathbf{o}_t = \mathbf{S}_t \mathbf{q}_t, \tag{1}
$$

with a key $\|\mathbf{k}_t\|_2 = 1$, a write strength $\beta_t \in [0, 1]$, and a decay gate $\alpha_t \in (0, 1)$. Mamba-2 (Dao & Gu, 2024) is the special case with a scalar gate and no delta term, $\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ in our notation. We write both as $\mathbf{S}_t = \mathbf{S}_{t-1} A_t + B_t$ with $\|A_t\|_2 \le \alpha_t$. A hybrid model stacks such layers with a few attention layers: Qwen3.5 uses three linear layers per attention layer, and Nemotron Nano 2 interleaves Mamba-2 and attention (Qwen Team, 2026; NVIDIA, 2025a). Summed over layers and heads and kept in fp32 as the model cards specify, the state of one request takes 49 MiB for Qwen3.5-9B and 137 MiB for Nemotron-Nano-9B-v2; a token of KV costs 32 and 16 KiB.

### 2.2. Prefix Caching Needs State Checkpoints

Serving engines cache the KV of past requests in a radix tree and reuse the longest matching prefix of a new request (Zheng et al., 2024; Kwon et al., 2023). In a hybrid model, a match is usable only up to a position where the tree also holds a recurrent state, because the state at a position summarizes the whole prefix before it (Pan et al., 2025). Engines therefore snapshot the running state while a request runs: at prefill chunk boundaries, at branch points of the tree, and every few hundred decoded tokens. When the request finishes, its latest snapshots enter the tree as checkpoints; a later request that matches the prefix copies a checkpoint into a fresh running state and continues from there. Checkpoints, running states and KV compete for the same GPU memory.

### 2.3. The Exactness–Concurrency Dilemma

Engines make room for these snapshots in one of two ways, each at a cost.

**Observation 1: the slot reservation, not memory, caps concurrency.** An exact engine must have room for every snapshot a running request may take. SGLang reserves five fp32 state slots per request for this purpose (four or three in its leaner configurations) and derives the maximum number of running requests from the reservation (SGLang Team, 2026). Figure 2a shows the consequence for a decode-heavy math workload on Qwen3.5-9B. With five slots per request the engine runs 43 requests; each slot removed from the reservation admits more requests and raises throughput almost linearly, up to 1.67× when the prefix cache, and with it every snapshot, is switched off. At every cap, more than a third of the state pool stays unused. Switching the cache off is no remedy, since it gives up the reuse that agentic workloads depend on: the same engine is 5× slower without it on our agentic rollout workload.

**Observation 2: a compressed running state costs reasoning accuracy.** The direct way to fit more requests is a smaller state: bf16 or fp16 instead of fp32, or a calibrated low-bit format (Pan et al., 2026a; Zhang et al., 2026; Yao et al., 2026; Chiang et al., 2025). Figure 2b measures these choices on MATH-500 (Hendrycks et al., 2021; Lightman et al., 2024) with the sampling settings of the model card and generations of up to 16K tokens. A bf16 running state costs 11 points, the two value-scaled low-bit formats cost 6 to 7, and fp16 still costs 2. The losses come with longer generations and more answers cut off at the token limit, the signature of an error that accumulates during decoding.

Both costs follow from one decision: every copy of the state is stored in the format of the running state. Exact engines pay fp32 for copies that are read once, and low-bit engines impose on the running state a precision that only its copies can tolerate. Section 3 shows why the two uses tolerate different precisions, and Section 4 how an engine divides memory between them.

_Figure 2._ The two costs of serving the recurrent state today. (a) Qwen3.5-9B decoding MATH-500 rollouts: each fp32 slot removed from the per-request reservation admits more requests and raises throughput, although the state pool is at most 62% used at every cap. (b) Change in MATH-500 accuracy when the running state is compressed (paired over 500 problems, two samples each, ± 1 s.e.); STATETIER compresses only resting copies.

## 3. Run Exact, Rest Compressed

The dilemma of Section 2.3 assumes that every copy of the state needs the precision of the copy that decodes. Following a rounding error through each use of the state shows that it does not (Section 3.1), and the two storage rules of STATETIER follow: the running state stays exact (Section 3.2), and every resting copy is compressed (Section 3.3).

### 3.1. Two Uses, Two Error Regimes

A _running_ state belongs to a decoding request and is rewritten at every token. A _resting_ state is a copy that no kernel updates, a snapshot of a running request or a checkpoint in the prefix cache; it is written once and read once, when a request resumes from it.

**A resting error is contracted.** Consider a request that resumes at position $p$ from a resting state $\mathbf{S}'_p = \mathbf{S}_p + E_p$, where $E_p$ is the rounding error of the copy, and then processes the same tokens as an exact run. Write $\Phi(t, p) = A_{p+1} \cdots A_t$ for the transition of a head from $p$ to $t$, and $P(t, p) = \prod_{i=p+1}^{t} \alpha_i \le 1$ for the product of its decay gates.

**Lemma 3.1** (Contraction of a resting error). _For every $t > p$ the state error is_ $\mathbf{S}'_t - \mathbf{S}_t = E_p \Phi(t, p)$, _and every row $v$ satisfies_

$$
\left\|(\mathbf{S}'_t - \mathbf{S}_t)_{v,:}\right\|_2 \le P(t, p)\,\left\|(E_p)_{v,:}\right\|_2,
$$

_with equality for Mamba-2._

The error never grows, and it shrinks at the rate at which the head forgets. Rows evolve independently because the update multiplies the state from the right, a property that Section 3.3 turns into a guarantee for each output channel.

**A running error accumulates.** A running state in a low-precision format is rounded again after every update, and each rounding starts a new error of the kind that Lemma 3.1 describes.

**Proposition 3.2** (Accumulation of a running error). _Let a running state be rounded after every update,_ $\tilde{\mathbf{S}}_t = \tilde{\mathbf{S}}_{t-1} A_t + B_t + N_t$. _Then_

$$
\left\|\tilde{\mathbf{S}}_t - \mathbf{S}_t\right\|_F \le \sum_{s \le t} P(t, s)\,\left\|N_s\right\|_F.
$$

_If the rounding errors are zero-mean and uncorrelated across steps with_ $\mathbb{E}\|N_t\|_F^2 = \sigma_t^2$, _then also_

$$
\mathbb{E}\left\|\tilde{\mathbf{S}}_t - \mathbf{S}_t\right\|_F^2 \le \sum_{s \le t} P(t, s)^2 \sigma_s^2,
$$

_with equality for Mamba-2._

The two regimes differ by a sum. A resting state contributes the single term $s = p$ of Proposition 3.2; a running state contributes one term for every step it has decoded, and the sum is attained by Mamba-2 and nearly attained by the gated delta rule, whose delta term removes at most one direction of the error per step (Appendix A). For a constant gate $\alpha$ the sum grows with the memory of the head: a head that remembers about a thousand tokens ($\alpha = 0.999$) carries up to the error of a thousand roundings, and the variance of 500 if they are uncorrelated (Widrow & Kollár, 2008). The heads that hold long-range information are thus the ones a low-precision running state damages most, which matches the losses on long generations in Figure 2b. A conversation that rests between its turns is rounded once per turn, where a low-precision running state is rounded once per token.

Both statements require only $\|A_t\|_2 \le \alpha_t$, so they cover every recurrence whose transition multiplies the state from the right by a contraction. They hold exactly for the first recurrent layer; in the layers above it, the perturbation of the inputs is forgotten at the same rate (Appendix A).

### 3.2. Run Exact: One fp32 State per Request

Errors accumulate in the running state, so STATETIER spends its precision there. Each running request owns exactly one fp32 state. The decoding kernels read and write it as in an unmodified engine, so every decoding step performs the arithmetic of fp32 serving, and on the same batch the outputs are bit-identical to the unmodified engine whenever no checkpoint is restored. Every other state a request needs is resting. The snapshots taken at chunk boundaries, at branch points and during decoding are written into resting storage, never into a second fp32 slot. A request holds a single resting entry, and each new snapshot takes its place; when no storage is free for the new snapshot, it overwrites the previous one in place or is skipped. A later request may then miss a cache hit, and correctness is unaffected. One slot per running request is the minimum any engine needs, so the reservation of Section 2.3 disappears.

### 3.3. Rest Compressed: int8 Checkpoints along the Value Axis

A resting error is contracted, so STATETIER saves its memory there. A resting state is stored in int8 with one floating-point scale per value channel of each head: for $\mathbf{S} \in \mathbb{R}^{d_v \times d_k}$, row $v$ gets the scale $s_v = \max_k |\mathbf{S}_{vk}|/127$ and the codes $\mathrm{round}(\mathbf{S}_{vk}/s_v)$. A resting state thus takes a quarter of the bytes of its running counterpart, plus one scale per row. Quantization happens inside the copy that a snapshot performs anyway, and dequantization inside the copy of a restore, so neither adds a pass over memory.

The quantization axis decides how much of the int8 range each output channel receives. The read-out $\mathbf{o}_t = \mathbf{S}_t \mathbf{q}_t$ takes the inner product of each row of the state with the query, so the rows (value channels) of a head feed different output channels, and their magnitudes can differ by orders of magnitude. A scale per row adapts to each output channel. A scale per key column, which is how SGLang stores its optional int8 checkpoints, is set by the largest row of the head and leaves the small rows with few effective bits.

_Figure 3._ A resting error is harmless. (a) Fraction of a state perturbation that remains after $L$ decoded tokens, over all linear-attention heads of Qwen3.5-9B on four input sources (solid: median head; dotted: 90th-percentile head on agent traces); it never exceeds its initial size (Lemma 3.1). (b) Agreement of the next agent action with an uncached reference on multi-turn agent traces, where every turn resumes from a cached state. Value-axis int8 checkpoints (ours) match fp32 checkpoints; key-axis checkpoints do not.

Running-state quantizers also scale along the value axis (Pan et al., 2026a; Zhang et al., 2026); for a resting state, Lemma 3.1 turns the same choice into a guarantee that needs no calibration.

**Proposition 3.3** (Value-axis quantization). _With one int8 scale per value row, the error of output channel $v$ at any step $t > p$ after a restore is_

$$
\left|o'_{t,v} - o_{t,v}\right| \le \frac{\sqrt{d_k}}{254} P(t, p)\,\left\|(\mathbf{S}_p)_{v,:}\right\|_\infty \left\|\mathbf{q}_t\right\|_2.
$$

_With one scale per key column, the same argument gives the bound with_ $\|(\mathbf{S}_p)_{v,:}\|_\infty$ _replaced by_ $\max_{v'} \|(\mathbf{S}_p)_{v',:}\|_\infty$, _the magnitude of the largest row of the head._

Under value-axis scaling, the error of each output channel is bounded relative to that channel’s own magnitude, at the restore and at every later step.

**Measured behavior.** Figure 3a propagates a perturbed state through Qwen3.5-9B in fp64 on agent traces, code, documents and books. Across 1.2 million head-windows the error never exceeds the bound of Lemma 3.1, and for the median head less than 4% of it survives 256 tokens. The slowest heads retain more, but only of a rounding error that value-axis scaling keeps below 0.4% of each row’s magnitude; on the same heads, a bf16 running state carries more than twenty times the error of one int8 rounding after 4,096 decoded tokens (Figure 7 in Appendix C). Figure 3b measures what reaches the output. On multi-turn agent traces, where each turn resumes from a cached state, value-axis int8 checkpoints reproduce the next agent action as often as fp32 checkpoints on both models. The fp32 bars are the noise floor, since even an exact checkpoint does not reproduce every greedy action of an uncached run; key-axis checkpoints fall far below it, from 80% to 46% agreement on Qwen3.5-9B.

_Figure 4._ The elastic state pool. Running states, resting checkpoints and KV share one byte buffer, and the checkpoint region floats between the other two. A state rests in int8 between turns and is copied back into an fp32 running state when the conversation resumes.

## 4. An Elastic State Pool

Running exact and resting compressed removes the reservation and exposes the next constraint: how GPU memory is divided among running states, resting checkpoints and KV. Engines fix this division at start-up; SGLang splits its memory between a state pool and a KV pool by a ratio. The best ratio depends on the workload: an agent workload with long shared contexts needs checkpoints and KV, a math workload with nothing to reuse needs running states, and in our measurements no single ratio of stock SGLang is best for both. STATETIER replaces the ratio with a pool whose regions follow demand.

### 4.1. One Byte Budget for Three Kinds of State

STATETIER places all three kinds of state in one GPU buffer (Figure 4). Running states are allocated from the low end and KV from the high end, as in SGLang’s unified memory pool, and int8 checkpoints live in a region that floats between them. A region that needs room beyond its current extent first lets its neighbor compact and then moves the checkpoint region by copying whole pages, so the region boundaries follow demand. On a workload without reuse, running states and KV take the whole buffer; on an agent workload, checkpoints fill whatever the running requests leave free. The number of requests that can run is bounded by the whole buffer, where a static split bounds it by the state share.

### 4.2. Admission by Byte Feasibility

A reservation guarantees memory in advance; without one, admission must guarantee that a request can obtain its memory later. STATETIER admits a request when its running state and its prefill KV fit into the free bytes plus the bytes that eviction and region moves can release, and it counts the bytes of a region move in whole pages, the unit in which the region moves. The pool then maintains one invariant: every allocation that admission promises can be completed by compaction, moves and eviction. It held in every serving run of Section 5 (Appendix B).

### 4.3. Value-Aware Eviction of Checkpoint Units

A checkpoint is useful only together with the KV of the prefix before it, and KV beyond the last checkpoint of a path cannot be resumed from at all. STATETIER therefore evicts _units_, a checkpoint together with the KV that only it keeps alive, following FlashStates (Li et al., 2026a). Because an int8 checkpoint is a quarter of the size of an fp32 one, the same memory holds four times as many checkpoints. Units are ranked by GreedyDual-Size (Cao & Irani, 1997):

$$
H(u) = L_{\mathrm{acc}}(u) + n(u)\,\frac{\Delta(u)}{b(u)}, \tag{2}
$$

where $\Delta(u)$ is the number of prefill tokens that a restore from $u$ saves over the nearest ancestor checkpoint, $b(u)$ the bytes that its eviction frees, $n(u)$ one plus the number of restores it has served, and $L_{\mathrm{acc}}(u)$ the inflation value $L$ at the unit’s last access. $L$ rises to the value of each evicted unit, so idle units age out. The ranking separates two populations that recency alone confuses: checkpoints of shared system prompts serve many restores and save thousands of tokens each, whereas most checkpoints created by agent and chat traffic are used at most once. Algorithm 1 in Appendix B summarizes the life cycle of a request’s state.

## 5. Evaluation

We implement STATETIER in SGLang (Zheng et al., 2024) and test three claims: running exact and resting compressed preserves accuracy (Section 5.2), removing the reservation and the static split raises serving throughput (Section 5.3), and each design step contributes to the gain (Section 5.4).

### 5.1. Setup

**Models and hardware.** We use four gated-delta-rule hybrids, Qwen3.5-0.8B, 9B and 27B and Qwen3.8-27B (accuracy only), and one Mamba-2 hybrid, Nemotron-Nano-9B-v2 (Qwen Team, 2026; NVIDIA, 2025a), all with fp32 recurrent states, as their model cards specify. Throughput is measured on an RTX 4090 (0.8B), an RTX 6000 Ada with 48 GB (9B, Nemotron) and an RTX PRO 6000 with 96 GB (27B), and 27B accuracy on a B200.

**Workloads.** Accuracy uses MATH-500 (Lightman et al., 2024) with each model card’s sampling settings, two samples per problem and up to 16K generated tokens, in two regimes: _zero-shot_, and _restore-heavy_, where a 16-shot prefix of about 6K tokens is shared by all problems so that every request resumes from a cached state. Offline throughput uses an agent workload (OpenHands trajectories (Wang et al., 2025) as shared contexts, eight continuations each) and a math workload without reuse. Online serving uses a multi-turn workload (16 groups of 8 conversations that share an 8K-token system prompt, four turns each, with Poisson arrivals) and the Mooncake tool-agent trace (Qin et al., 2025).

**Baselines.** We compare against the exact configurations of SGLang 0.5.23: its default (five state slots per request), _nobuffer_ (three slots), prefix cache off (one slot), and unified memory. We also include SGLang with fp16 and bf16 running states, vLLM 0.33 with fp32 states and prefix caching on or off, whichever is faster per workload, and, for accuracy, two low-bit running-state formats: STEPQuant (released code) and the format of DAMP (our reimplementation from the paper). Every SGLang configuration runs with the engine’s default state-to-KV split, and STATETIER runs one configuration everywhere; Appendix C additionally tunes the split of each SGLang configuration on Qwen3.5-9B.

### 5.2. Accuracy

STATETIER preserves the accuracy of fp32 serving. Table 1 compares each serving configuration with fp32 serving of the same model on the same problems. In all six settings the change under STATETIER is at most 0.7 points and within run-to-run noise, including the restore-heavy regime, where every request resumes from an int8 checkpoint. Every compressed running state, by contrast, loses accuracy on the long zero-shot generations of Qwen3.5-9B, from 2 points for fp16 to 11 points for bf16; Nemotron loses 2 points with bf16. On GPQA-Diamond (Appendix C), STATETIER is 2.2 ± 1.0 points below fp32, as far as two fp32 runs are apart, and bf16 loses 16.5. STATETIER is the only configuration that is faster than fp32 serving and leaves the running computation unchanged.

_Table 1._ MATH-500 accuracy change vs. fp32 serving (points, paired over 500 problems, ± 1 s.e.). ZS: zero-shot; RH: restore-heavy (every request resumes from a cached state). The first row gives the fp32 accuracy. –: not run; Figure 2b adds the low-bit running-state formats on zero-shot Qwen3.5-9B.

| Recurrent state | Qwen3.5-9B | | Qwen3.8-27B | | Nemotron-9B | |
|---|---|---|---|---|---|---|
| | ZS | RH | ZS | RH | ZS | RH |
| fp32 (accuracy) | 67.5 | 83.0 | 86.9 | 88.3 | 89.8 | 88.0 |
| _Compressed running state_ | | | | | | |
| fp16 | −2.1±0.8 | −1.9±1.2 | −0.6±0.7 | – | −0.9±0.5 | −0.1±0.7 |
| bf16 | −11.1±1.2 | – | – | – | −2.1±0.7 | – |
| _Exact running state, int8 resting state_ | | | | | | |
| **STATETIER (ours)** | **−0.6±0.9** | **+0.2±0.8** | **+0.7±0.5** | **+0.2±0.5** | **+0.3±0.5** | **+0.6±0.5** |

_Table 2._ Offline throughput (output tok/s). Agent: 48 shared long contexts with eight continuations each (384 requests); math: 512 problems, no reuse.

| | 0.8B | | 9B | | 27B | | Nemotron | |
|---|---|---|---|---|---|---|---|---|
| | agent | math | agent | math | agent | math | agent | math |
| SGLang default | 7.8k | 8.4k | 1,231 | 1,349 | 373 | 401 | 580 | 605 |
| SGLang no-buffer | 7.0k | 7.1k | 1,308 | 1,733 | 532 | 592 | 713 | 789 |
| SGLang cache off | 4.3k | 9.1k | 664 | 2,151 | 379 | 1,228 | 682 | 1,358 |
| vLLM | 7.9k | **10.9k** | 869 | 2,193 | 796 | **1,230** | 906 | 1,453 |
| **STATETIER (ours)** | **8.0k** | 8.8k | **1,695** | **2,251** | **898** | 1,213 | **1,229** | **1,455** |

### 5.3. Serving Throughput

**Online serving.** STATETIER serves more traffic at lower latency than every exact baseline (Figure 5). The gain is largest on Nemotron, whose state is the largest: about twice the throughput of no-buffer, the best exact SGLang configuration, at every load. SGLang’s unified memory shares bytes between states and KV but keeps the five-slot reservation, and gains little. On Qwen3.5-9B and the tool-agent trace, STATETIER is 1.2–1.3× faster than no-buffer. Latency improves more than throughput, because conversations resume from cached states instead of queueing for slots: at the lowest load, the median time to first token on Nemotron falls from 92 s to 0.5 s.

Against a static split whose running cap we tuned by hand per model (dashed), the elastic pool is a third faster on Nemotron and 3–7% faster on Qwen3.5-9B at the two higher loads. vLLM keeps a full-precision state per cached block, fills its cache memory and recomputes most prompt tokens; STATETIER delivers at least twice its throughput on both multi-turn workloads and 1.14× on the tool-agent trace.

**Offline throughput.** On the offline agent workload (Table 2), STATETIER is the fastest system on every model, and its lead over the best exact SGLang configuration grows with the size of the state, from 1.03× on 0.8B to 1.7× on 27B and Nemotron; over vLLM it reaches 1.95×. Tuning SGLang’s memory split for this workload narrows the 9B gap from 1.30× to 1.16× (Appendix C). On math, where nothing is reused, the strongest baselines turn caching off, a choice that makes SGLang 1.8–2.6× slower than STATETIER on the agent workload. With caching on, STATETIER matches or exceeds the best of them on 9B and Nemotron and is within 2% on 27B. On 0.8B, whose state is the smallest, the engines differ more than the state designs, and vLLM leads every SGLang-based configuration on math.

**Composing with a compressed running state.** A deployment that accepts the accuracy cost of a 16-bit state can run one fp16 state per request in STATETIER and still rest in int8, which is 1.34× faster than SGLang with an fp16 state on the Nemotron agent workload (Figure 1b).

_Figure 5._ Online serving on an RTX 6000 Ada: output throughput (top) and median time to first token (TTFT; bottom, log scale). Labels give the throughput of STATETIER relative to the best exact baseline. STATETIER uses one configuration in every panel (mean of four runs; runs differ by at most 6%). Dashed: STATETIER on a static memory split with a running cap tuned by hand per model.

### 5.4. Where the Gains Come From

Figure 6 adds the components of STATETIER one at a time on the Nemotron multi-turn workload, and each step removes a different limit. Sharing bytes alone, as SGLang’s unified memory does, changes little, because the five-slot reservation still caps concurrency. Running exact and resting compressed removes the cap, but on a static split the engine then admits more conversations than its checkpoint share can keep cached, and throughput recovers only with a hand-tuned running cap. The elastic pool makes the cap unnecessary: checkpoints take the bytes that the running set leaves free, and throughput rises by another 21–31%. Value-aware eviction adds 6–14% over least-recently-used (LRU) eviction and steadies the engine: at the higher load its runs span 2%, and the LRU runs 13%. Holding a single snapshot entry per request, the layout of Section 3.2, contributes the last 3–4%. The reservation, the static split and the eviction order thus bind in turn.

_Figure 6._ Ablation on Nemotron multi-turn serving: throughput at 1 conv/s (bars) and 2 conv/s (markers) as the components of STATETIER are added, with the gain over the best exact baseline in parentheses. Hatched: a diagnostic step that is not part of STATETIER. Run counts are in Appendix C.

### 5.5. Costs and Scope

STATETIER changes no decoding kernel, so a decoding step costs what it costs in fp32 serving at the same batch size. Snapshots and restores quantize inside copies that the engine already performs, and region moves take at most 1% of wall time on the workloads with reuse and 3% on math. The exact running state is the price of the guarantee: at equal concurrency, an fp32 state moves twice the bytes of a 16-bit state per decoded token, a cost that the fp16 composition above removes. The implementation covers gated-delta-rule and Mamba-2 hybrids on a single GPU with prefix caching in GPU memory. Host and SSD tiers for resting checkpoints (Pan et al., 2026b) and speculative decoding are natural extensions.

## 6. Related Work

**Hybrid models and LLM serving.** Linear-attention and state-space layers with data-dependent gates (Gu & Dao, 2024; Dao & Gu, 2024; Yang et al., 2024a;b; 2025) reach the quality of attention at a constant per-token cost. Serving systems are organized around KV memory: paged allocation (Kwon et al., 2023), continuous batching (Yu et al., 2022), radix-tree prefix caching (Zheng et al., 2024), KV tiers for multi-turn traffic (Gao et al., 2024; Qin et al., 2025), and KV compression and eviction (Liu et al., 2024; Zhang et al., 2023; Sheng et al., 2023). Under a fixed byte budget, the number of cached tokens and their precision trade off against each other (Li, 2026). Hybrid models add a second kind of state with a different access pattern: it is small per token of context, large per request, and rewritten at every step. Our analysis builds on the contraction of stable recurrent models (Miller & Hardt, 2019). The serving speed of looped language models, which reuse one block of layers several times per token, is graded by exactness: each optimization is classed as bitwise-identical or as needing an accuracy check (Lu et al., 2026c), and self-speculative decoding under concurrency packs its speculative positions into the rows a step reads anyway (Li & Lu, 2026).

**Caching hybrid models.** Marconi (Pan et al., 2025) first showed that prefix caching for hybrids needs state checkpoints, and admits and evicts them by the compute they save. FlashStates (Li et al., 2026a) checkpoints at request ends and evicts a state together with its KV by GreedyDual-Size; HiState (Pan et al., 2026b) keeps historical checkpoints on SSD; HYPIC (Liu et al., 2026) composes the states of reordered segments. These systems decide which checkpoints to keep and where; STATETIER decides how a checkpoint is represented and how running and resting states share memory, and adopts the eviction unit and ranking of FlashStates. Windowed caching of looped models, which store one key-value plane per loop, needs a per-model test before recent positions can stand in for the rest (Lu et al., 2026a).

**Low-precision recurrent state.** Other work compresses the running state. LeapQuant (Pan et al., 2026a) buffers updates over a low-bit state with per-value-channel scales, DAMP (Zhang et al., 2026) keeps decay-critical key channels in fp16, STEPQuant (Yao et al., 2026) allocates precision by error lifetime, LinQuant (Tumma et al., 2026) exploits invariances of the recurrence, and Quamba (Chiang et al., 2025) quantizes selective state-space models after training. ReplaySSM (Liou et al., 2026) instead caches recent inputs and replays them. These methods shrink every state and manage the accumulated error of Proposition 3.2 by calibration; STATETIER compresses only the copies whose error Lemma 3.1 contracts and keeps the running state exact. The two approaches compose (Section 5.3). Where a low-precision copy loses information also depends on the structure of the cache: in looped models, the change in the output distribution is dominated by keys with larger quantization errors (Lu et al., 2026b), and in RL, where rollouts come from a lower-precision engine than the trainer, part of the mismatch survives every weight refresh (Li et al., 2026b). In RL-tuned diffusion models, late activation hands sampling from the base model to the adapter only below a noise threshold, which keeps most of the reward gain while restoring diversity (Li et al., 2026c).

## 7. Conclusion

The recurrent state is both the most precision-sensitive and the most memory-hungry object in a hybrid serving engine, and separating its two uses removes the trade-off between exactness and concurrency. A running state accumulates every rounding, so it stays in fp32, one per request; a resting state is rounded once and contracted by the recurrence, so every copy becomes an int8 checkpoint; an elastic pool divides memory among running states, checkpoints and KV on demand. STATETIER serves hybrid models with fp32 accuracy at up to 2.2× the throughput of the best exact configuration of SGLang, with no memory ratio to tune and no calibration. In any layer with a contractive recurrent state, precision belongs to the copy that is rewritten.

## Impact Statement

This paper presents work whose goal is to advance the field of Machine Learning. There are many potential societal consequences of our work, none which we feel must be specifically highlighted here.

## References

- Cao, P. and Irani, S. Cost-aware WWW proxy caching algorithms. In _USENIX Symposium on Internet Technologies and Systems (USITS)_, 1997.

- Chiang, H.-Y., Chang, C.-C., Frumkin, N., Wu, K.-C., and Marculescu, D. Quamba: A post-training quantization recipe for selective state space models. In _International Conference on Learning Representations (ICLR)_, 2025.

- Dao, T. and Gu, A. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In _International Conference on Machine Learning (ICML)_, 2024.

- Gao, B., He, Z., Sharma, P., Kang, Q., Jevdjic, D., Deng, J., Yang, X., Yu, Z., and Zuo, P. Cost-efficient large language model serving for multi-turn conversations with CachedAttention. In _USENIX Annual Technical Conference (ATC)_, 2024.

- Gu, A. and Dao, T. Mamba: Linear-time sequence modeling with selective state spaces. In _Conference on Language Modeling (COLM)_, 2024.

- Hendrycks, D., Burns, C., Kadavath, S., Arora, A., Basart, S., Tang, E., Song, D., and Steinhardt, J. Measuring mathematical problem solving with the MATH dataset. In _NeurIPS Datasets and Benchmarks Track_, 2021.

- Kimi Team. Kimi linear: An expressive, efficient attention architecture. _arXiv preprint arXiv:2510.26692_, 2025.

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with PagedAttention. In _ACM Symposium on Operating Systems Principles (SOSP)_, 2023.

- Li, C., Xu, W., Zhang, T., Wang, J., Zhou, Z., and Xu, C. FlashStates: Unlocking flexible hybrid state management for agentic LLM inference. https://github.com/FutureMLS-Lab/FlashStates, 2026a.

- Li, R. Spend bytes on breadth: Precision-count trade-offs for decode-time KV compression in long chain-of-thought reasoning. _arXiv preprint arXiv:2610.05685_, 2026.

- Li, R. and Lu, D. PackLoop: Row-packed self-speculative decoding for looped language models under concurrency. _arXiv preprint arXiv:2611.30205_, 2026.

- Li, R., Lu, D., and Gao, L. Refresh or reweight? two kinds of training-inference mismatch in LLM reinforcement learning. _arXiv preprint arXiv:2612.02058_, 2026b.

- Li, R., Wang, Z., Wang, M., Aiersilan, A., He, L., Xiao, X., Wang, Z., Lu, D., and Wu, Q. Late activation: A better reward-diversity trade-off for RL-tuned flow models. _arXiv preprint arXiv:2612.02142_, 2026c.

- Lieber, O., Lenz, B., Bata, H., Cohen, G., Osin, J., Dalmedigos, I., Safahi, E., Meirom, S., Belinkov, Y., Shalev-Shwartz, S., Abend, O., Alon, R., Asida, T., Bergman, A., Glozman, R., Gokhman, M., Manevich, A., Ratner, N., Rozen, N., Shwartz, E., Zusman, M., and Shoham, Y. Jamba: A hybrid transformer-Mamba language model. _arXiv preprint arXiv:2403.19887_, 2024.

- Lightman, H., Kosaraju, V., Burda, Y., Edwards, H., Baker, B., Lee, T., Leike, J., Schulman, J., Sutskever, I., and Cobbe, K. Let’s verify step by step. In _International Conference on Learning Representations (ICLR)_, 2024.

- Liou, Z.-W., Nover, H., Naik, A., Skliar, A., Shovkun, I., Shahaf, I., and Dao, T. ReplaySSM: Cache SSM inputs, not state. _arXiv preprint arXiv:2610.13778_, 2026.

- Liu, Y., Wu, J., Liu, Y., Hu, J., Li, M., Chen, X., and Chen, W. HYPIC: Position-independent caching for hybrid-attention LLM serving. _arXiv preprint arXiv:2607.01299_, 2026.

- Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., and Hu, X. KIVI: A tuning-free asymmetric 2bit quantization for KV cache. In _International Conference on Machine Learning (ICML)_, 2024.

- Lu, D., Li, R., Ni, Z., Tang, Y., Kong, X., Yang, J., and Guo, J. Recency is the wrong axis: A negative result on windowed deepest-plane KV caching in looped language models. _arXiv preprint arXiv:2610.34436_, 2026a.

- Lu, D., Li, R., Ni, Z., Tang, Y., Kong, X., Yang, J., Guo, J., and Gao, L. Where KV-cache error lives in looped language models: A diagnostic study of Ouro and Huginn. _arXiv preprint arXiv:2610.41825_, 2026b.

- Lu, D., Li, R., Ni, Z., Tang, Y., Kong, X., Yang, J., Guo, J., and Gao, L. What sets the serving speed of looped language models? measurements and optimizations graded by exactness. _arXiv preprint arXiv:2611.05150_, 2026c.

- Miller, J. and Hardt, M. Stable recurrent models. In _International Conference on Learning Representations (ICLR)_, 2019.

- NVIDIA. NVIDIA Nemotron Nano 2: An accurate and efficient hybrid Mamba-transformer reasoning model. _arXiv preprint arXiv:2508.14444_, 2025a.

- NVIDIA. Nemotron-H: A family of accurate and efficient hybrid Mamba-transformer models. _arXiv preprint arXiv:2504.03624_, 2025b.

- Pan, R., Wang, Z., Jia, Z., Karakus, C., Zancato, L., Dao, T., Wang, Y., and Netravali, R. Marconi: Prefix caching for the era of hybrid LLMs. In _Conference on Machine Learning and Systems (MLSys)_, 2025.

- Pan, Y., Xi, H., Zhu, K., Li, X., Wu, Y., Mishra, M., Zhang, H., Zheng, W. X., Kasikci, B., Han, S., Keutzer, K., Iyer, R., and Stoica, I. LeapQuant: Efficient linear attention with accurate recurrent state quantization. _arXiv preprint arXiv:2609.38166_, 2026a.

- Pan, Z., Wang, L., Qiang, X., Zhou, Y., Chen, C., Hu, Z., Guan, Y., and Ding, Y. HiState: Hierarchical prefix cache management for hybrid LLM serving in agentic workloads. _arXiv preprint arXiv:2610.41508_, 2026b.

- Qin, R., Li, Z., He, W., Cui, J., Ren, F., Zhang, M., Wu, Y., Zheng, W., and Xu, X. Mooncake: Trading more storage for less computation — a KVCache-centric architecture for serving LLM chatbot. In _USENIX Conference on File and Storage Technologies (FAST)_, 2025.

- Qwen Team. Qwen3.5 and Qwen3.8 model cards. https://huggingface.co/Qwen, 2026.

- SGLang Team. Hybrid model memory pools. https://docs.sglang.io/docs/advanced_features/hybrid_model_memory, 2026.

- Sheng, Y., Zheng, L., Yuan, B., Li, Z., Ryabinin, M., Chen, B., Liang, P., Ré, C., Stoica, I., and Zhang, C. FlexGen: High-throughput generative inference of large language models with a single GPU. In _International Conference on Machine Learning (ICML)_, 2023.

- Tumma, N., Nazari, P., Cherukuri, R., Rus, D., and Rusch, T. K. LinQuant: Functional invariances for low-precision linear recurrences. _arXiv preprint arXiv:2610.39418_, 2026.

- Wang, X., Li, B., Song, Y., Xu, F. F., Tang, X., Zhuge, M., Pan, J., Song, Y., Li, B., Singh, J., Tran, H. H., Li, F., Ma, R., Zheng, M., Qian, B., Shao, Y., Muennighoff, N., Zhang, Y., Hui, B., Lin, J., Brennan, R., Peng, H., Ji, H., and Neubig, G. OpenHands: An open platform for AI software developers as generalist agents. In _International Conference on Learning Representations (ICLR)_, 2025.

- Widrow, B. and Kollár, I. _Quantization Noise: Roundoff Error in Digital Computation, Signal Processing, Control, and Communications_. Cambridge University Press, 2008.

- Yang, S., Wang, B., Shen, Y., Panda, R., and Kim, Y. Gated linear attention transformers with hardware-efficient training. In _International Conference on Machine Learning (ICML)_, 2024a.

- Yang, S., Wang, B., Zhang, Y., Shen, Y., and Kim, Y. Parallelizing linear transformers with the delta rule over sequence length. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2024b.

- Yang, S., Kautz, J., and Hatamizadeh, A. Gated delta networks: Improving Mamba2 with delta rule. In _International Conference on Learning Representations (ICLR)_, 2025.

- Yao, B., Xu, H., Lin, H., Wu, Y., Guo, Z., Zhang, R., Lu, Z., Sun, Z., and Wei, Y. STEPQuant: When and where errors matter in delta-rule recurrent state quantization. _arXiv preprint arXiv:2609.38169_, 2026.

- Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., and Chun, B.-G. Orca: A distributed serving system for transformer-based generative models. In _USENIX Symposium on Operating Systems Design and Implementation (OSDI)_, 2022.

- Zhang, T., Tan, J., Sun, P., Yu, Y., Su, Z., Jiang, Z., Xie, Y., Cai, X., and Zeng, Z. DAMP: Decay-aware mixed-precision recurrent-state quantization. _arXiv preprint arXiv:2608.27513_, 2026.

- Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian, Y., Ré, C., Barrett, C., Wang, Z., and Chen, B. H2O: Heavy-hitter oracle for efficient generative inference of large language models. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2023.

- Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., and Sheng, Y. SGLang: Efficient execution of structured language model programs. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2024.

## A. Proofs

Throughout, a head’s state is $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ and evolves as $\mathbf{S}_t = \mathbf{S}_{t-1} A_t + B_t$ with $A_t \in \mathbb{R}^{d_k \times d_k}$. For the gated delta rule, $A_t = \alpha_t (I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$ with $\|\mathbf{k}_t\|_2 = 1$ and $\beta_t \in [0, 1]$; the matrix $I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ is symmetric with eigenvalues 1 (multiplicity $d_k - 1$) and $1 - \beta_t \in [0, 1]$, so $\|A_t\|_2 \le \alpha_t$. For Mamba-2, $A_t = \alpha_t I$. We write $\Phi(t, s) = A_{s+1} \cdots A_t$ and $P(t, s) = \prod_{i=s+1}^{t} \alpha_i$, with $\Phi(t, t) = I$ and $P(t, t) = 1$.

_Proof of Lemma 3.1._ Both runs receive the same $A_t$ and $B_t$ for $t > p$. The difference $D_t = \mathbf{S}'_t - \mathbf{S}_t$ satisfies $D_t = D_{t-1} A_t$, hence $D_t = E_p \Phi(t, p)$. Row $v$ of $D_t$ is $(E_p)_{v,:}\Phi(t, p)$, so $\|(D_t)_{v,:}\|_2 \le \|(E_p)_{v,:}\|_2 \prod_{i=p+1}^{t}\|A_i\|_2 \le P(t, p)\|(E_p)_{v,:}\|_2$. For Mamba-2, $\Phi(t, p) = P(t, p) I$ and the inequality is an equality.

_Proof of Proposition 3.2._ Let $D_t = \tilde{\mathbf{S}}_t - \mathbf{S}_t$. Both runs receive the same $A_t$ and $B_t$, so $D_t = D_{t-1} A_t + N_t$ with $D_0 = 0$, and unrolling gives $D_t = \sum_{s \le t} N_s \Phi(t, s)$. With $\|N_s \Phi(t, s)\|_F \le \|N_s\|_F \|\Phi(t, s)\|_2 \le P(t, s)\|N_s\|_F$, the triangle inequality gives the first bound for any rounding errors. If they are zero-mean and uncorrelated across steps, the cross terms of $\mathbb{E}\|D_t\|_F^2$ vanish and $\mathbb{E}\|D_t\|_F^2 = \sum_{s \le t}\mathbb{E}\|N_s \Phi(t, s)\|_F^2 \le \sum_{s \le t}\|\Phi(t, s)\|_2^2 \mathbb{E}\|N_s\|_F^2 \le \sum_{s \le t} P(t, s)^2 \sigma_s^2$. For Mamba-2, $\Phi(t, s) = P(t, s) I$ and both inequalities are equalities. With $\alpha_t = \alpha$ and $\sigma_t = \sigma$ the sum is $\sigma^2 \sum_{j \ge 0} \alpha^{2j} = \sigma^2/(1 - \alpha^2)$ in the limit.

_Tightness for the gated delta rule._ The bound of Proposition 3.2 is nearly attained for the most recent roundings, which dominate the sum. The matrix $\Phi(t, s)/P(t, s) = \prod_{i=s+1}^{t}(I - \beta_i \mathbf{k}_i \mathbf{k}_i^\top)$ acts as the identity on the orthogonal complement of $\mathrm{span}\{\mathbf{k}_{s+1}, \ldots, \mathbf{k}_t\}$ and maps that span into itself, so at least $d_k - \min(t - s, d_k)$ of its singular values equal one. For rounding errors with uncorrelated entries of equal variance, $\mathbb{E}\|N_s \Phi(t, s)\|_F^2 = \sigma_s^2 \|\Phi(t, s)\|_F^2/d_k \ge P(t, s)^2 \sigma_s^2 (1 - \min(t - s, d_k)/d_k)$. The delta term removes at most one direction of the error per step.

_Proof of Proposition 3.3._ Per-row quantization with scale $s_v = \|(\mathbf{S}_p)_{v,:}\|_\infty/127$ and round-to-nearest gives $|(E_p)_{vk}| \le s_v/2$, so $\|(E_p)_{v,:}\|_2 \le \sqrt{d_k}\,s_v/2 = \sqrt{d_k}\|(\mathbf{S}_p)_{v,:}\|_\infty/254$. The output error is $o'_{t,v} - o_{t,v} = (D_t)_{v,:}\mathbf{q}_t$, so by Cauchy–Schwarz and Lemma 3.1, $|o'_{t,v} - o_{t,v}| \le \|(D_t)_{v,:}\|_2 \|\mathbf{q}_t\|_2 \le P(t, p)\sqrt{d_k}\|(\mathbf{S}_p)_{v,:}\|_\infty\|\mathbf{q}_t\|_2/254$. With per-column scales $t_k = \max_{v'} |(\mathbf{S}_p)_{v'k}|/127$, $|(E_p)_{vk}| \le t_k/2 \le \max_{v'}\|(\mathbf{S}_p)_{v',:}\|_\infty/254$, and the same steps give the second bound.

**Perturbed inputs.** In a restored model, the layers above the first recurrent layer also see slightly perturbed inputs, so their $A_t$ and $B_t$ differ from the exact run. Let $\delta_t = \|\mathbf{S}'_t - \mathbf{S}_t\|$ and $e_t = \|A'_t - A_t\|\,\|\mathbf{S}'_{t-1}\| + \|B'_t - B_t\|$. Then $\mathbf{S}'_t - \mathbf{S}_t = (\mathbf{S}'_{t-1} - \mathbf{S}_{t-1})A_t + \mathbf{S}'_{t-1}(A'_t - A_t) + (B'_t - B_t)$, so $\delta_t \le \alpha_t \delta_{t-1} + e_t$, and by induction (a discrete Gronwall inequality for a contraction)

$$
\delta_t \le P(t, p)\,\delta_p + \sum_{s=p+1}^{t} P(t, s)\,e_s.
$$

Input perturbations are forgotten at the same rate as the initial error. Because the perturbation of each layer’s output decays along the sequence by Lemma 3.1, $e_s$ is largest right after the restore, where it is multiplied by the smallest products $P(t, s)$.

## B. Implementation Details

Algorithm 1 summarizes how the recurrent state of a request moves through the pool; the paragraphs below give the details of each step.

**Snapshots and restores.** A decode-time snapshot quantizes the running states of all layers in a single kernel launch that is compatible with captured CUDA graphs; a prefill-time snapshot quantizes each layer at the chunk boundary where the engine already materializes the state. When a request finishes, the radix tree adopts its latest int8 snapshot without a copy. A restore dequantizes a checkpoint directly into the fp32 slot of the resuming request.

**Pool layout.** The pool extends SGLang’s unified memory pool with a third region. Entries are addressed through virtual-to-physical tables, so compaction and region moves relocate pages without touching the radix tree or the scheduler. The checkpoint region moves in chunks of whole pages. The request table has one row for every request that could run if the whole buffer held running states with one int8 snapshot each.

**Algorithm 1** Life cycle of a request’s recurrent state in STATETIER.

1. **Admit** request $r$: find the longest cached prefix of $r$ that ends at a checkpoint unit $u$
2. **if** the fp32 state and the prefill KV of $r$ fit in free memory plus the page-exact credit
3. allocate one fp32 running state; if $u$ exists, dequantize $u$ into it while copying
4. **Snapshot** at a chunk boundary, a branch point, or every $T$ decoded tokens:
5. **if** an int8 entry can be allocated (evicting units of lowest $H$ if needed)
6. quantize the running state into it while copying, one scale per value row
7. **else** skip the snapshot
8. **Finish** $r$: insert its KV and latest snapshots into the radix tree as checkpoint units; free its running state
9. **Evict** while memory is short: remove the unit $u$ of smallest $H(u)$ (Equation (2)); set $L \leftarrow H(u)$

**Page-exact admission credit.** Free space on the far side of the checkpoint region becomes usable only after the region moves, and the region moves in whole pages. A credit counted in bytes can exceed what a move delivers by up to one checkpoint page (37 MiB on Nemotron), which is enough to fail an allocation that admission has promised. STATETIER therefore counts the credit in whole pages of the region that the allocation must cross.

**Fallbacks.** Admission counts free and evictable state entries as SGLang does, but evicting an int8 checkpoint frees only about a quarter of an fp32 state, so binding an admitted request can find no running slot. STATETIER then evicts further checkpoints, SGLang’s own eviction first, until the slot fits. SGLang also copies a cached state into a running slot when it matches a waiting request, before admission; if no slot can be freed there, STATETIER treats the match as a miss and the request later prefills from scratch. A request that finds no free int8 entry at a snapshot boundary overwrites its previous snapshot in place, as SGLang does without a spare snapshot slot, and a finished request that finds none keeps no final checkpoint. Outputs are unchanged in all these cases; only reuse of a prefix can be lost. Across the final runs of Section 5, binding never needed further evictions and no match fell back to a miss; under memory pressure, a fifth to two thirds of the snapshots were written in place, and at most 15 requests per run kept no final checkpoint.

**Eviction.** Value-aware eviction is implemented in SGLang’s Python radix-tree backend, which serves within 2% of the throughput of the default backend on our workloads. The scheduler matches every waiting request against the cache in each round, which refreshes the units that queued requests will resume from. In our multi-turn traces, none of the checkpoints taken at the end of a reply is ever restored: the next turn shares only the previous prompt with the cached path, so restores come from checkpoints at the end of a prompt and at chunk boundaries inside it.

**Sizes and checks.** An int8 checkpoint, which is also the page by which the checkpoint region moves, takes 5.3 MiB on Qwen3.5-0.8B, 13.5 MiB on Qwen3.5-9B, 39.9 MiB on Qwen3.5-27B and 36.7 MiB on Nemotron, 27–28% of an fp32 running state (18.6, 49.1, 146.8 and 136.9 MiB); the scales and the convolution windows, which stay in native precision, make up the part above a quarter. A unit test checks the admission credit against the allocator: with the checkpoint region walled in, it frees memory on the far side one KV token or one fp32 state at a time and verifies at every step, from five offsets of the page grid, that an allocation of the credited size succeeds and that the credit falls short of it by less than one page. No allocation that admission had promised failed in any final run of Section 5.

## C. Additional Results

**Running versus resting error, measured.** Figure 7 replays every linear-attention head of Qwen3.5-9B (24 layers, 32 heads) in fp64 on twelve inputs, three each from agent traces, code, documents and books: from the exact state after 4,096 tokens, the recurrence runs for another 4,096 tokens with the real gates and inputs, once exactly, once rounding the state to bf16 or fp16 after every update, and once from a copy rounded to int8 at the start. Across all 9,216 head runs the resting error never grew, as Lemma 3.1 requires. For heads that remember fewer than about 300 tokens, the running error matches the uncorrelated estimate of Proposition 3.2 (median ratio 0.87–0.96). For longer memories the cross terms are positive, so successive roundings are correlated, and the bf16 error exceeds the estimate by a median factor of 1.5 (300–1,000 tokens) to 3.6 (beyond 3,000 tokens), within the deterministic bound. After 4,096 tokens, the median head with a memory of at least 1,000 tokens carries a relative state error of 9.2% with a bf16 running state, 1.3% with fp16, and 0.4% from a single int8 rounding.

_Figure 7._ Running and resting errors on every linear-attention head of Qwen3.5-9B (fp64 replay, 4,096 decoded tokens). (a) Growth of a bf16 running error relative to one rounding, against the prediction of Proposition 3.2 for uncorrelated rounding (dashed); long-memory heads lie above it. (b) Relative state error after 4,096 tokens against the memory length of the head; median per bin with interquartile band.

**Tuning the memory split of the baselines.** Table 3 sweeps the state-to-KV memory ratio of every SGLang configuration on the Qwen3.5-9B agent workload. The best exact SGLang configuration reaches 1,466 tok/s at a ratio of 2, and the best ratio differs between configurations. STATETIER has no ratio: its elastic pool reaches 1,695 tok/s (Table 2; mean of three runs), 1.16× the best tuned exact baseline. On a static split, STATETIER is fastest at the default ratio (1,759 tok/s), so on this workload the elastic pool gives up 4% against the best static split in exchange for having no ratio to set.

_Table 3._ Output throughput (tok/s) on the Qwen3.5-9B agent workload with 48 shared contexts (384 requests) as a function of SGLang’s state-to-KV memory ratio; mean of three runs. Bold: best ratio of each configuration.

| Configuration | 0.9 (default) | 1.3 | 2 | 3 |
|---|---|---|---|---|
| SGLang default | 1,231 | 1,317 | **1,414** | 1,396 |
| SGLang no-buffer | 1,308 | 1,436 | **1,466** | 1,342 |
| SGLang, fp16 state | 1,578 | **1,755** | 1,634 | 1,577 |
| SGLang, bf16 state | 1,580 | **1,756** | 1,635 | 1,568 |
| STATETIER (ours), static split | **1,759** | 1,749 | 1,519 | 1,390 |
| STATETIER (ours), static split, fp16 state | 1,866 | **1,900** | 1,720 | 1,654 |

**Running cap of the static split.** The dashed lines of Figure 5 show STATETIER on a static split with a running cap picked by hand; Table 4 gives the sweep behind them. On Nemotron, a cap of 36 is best at every load. Above about 50, the static split admits more conversations than its checkpoint share can keep cached, and throughput falls by a third. The elastic pool needs no cap and is 30–36% faster than the best one. A cap also makes requests queue: at a cap of 36 the median time to first token is 30–72 s, against 0.5–41 s for STATETIER. On Qwen3.5-9B, the static split keeps two snapshot entries per request, its faster layout there (with one, caps of 64–96 reach 905–926 tok/s at 1 conv/s and 843–876 at 2 conv/s, one run each). A cap of 64 is best at the two higher loads, and at 0.5 conv/s every cap from 48 up is within 1.5%. At that cap, throughput varies more from run to run than with STATETIER: 901–947 tok/s at 1 conv/s and 842–939 at 2 conv/s over eight runs on three days, against 940–964 and 936–961. STATETIER is 3% and 7% faster than the mean of the eight runs; in one job that alternates the two configurations, which removes drift between days, it is 2.5% and 9.5% faster. The median time to first token at a cap of 64 is 13 and 33 s at these loads, against 2.2 and 8.5 s for STATETIER.

_Table 4._ Output throughput (tok/s) of STATETIER on a static memory split as a function of the running cap, on the multi-turn workloads of Figure 5. Runs: runs averaged at 1 and 2 conv/s. The first Qwen3.5-9B sweep did not run 0.5 conv/s, which leaves 5 runs there at a cap of 64, 3 at 80 and 1 at 48 and 96. Bold: best cap.

| Running cap | Runs | 0.5 conv/s | 1 conv/s | 2 conv/s |
|---|---|---|---|---|
| _Nemotron-Nano-9B-v2, one snapshot entry per request_ | | | | |
| 27 | 1 | 556 | 552 | 549 |
| 36 | 1 | **576** | **582** | **568** |
| 45 | 1 | 495 | 553 | 554 |
| 54 | 1 | 356 | 342 | 402 |
| 64 | 1 | 367 | 341 | 407 |
| STATETIER (ours), elastic pool, no cap | 4 | 778 | 758 | 774 |
| _Qwen3.5-9B, two snapshot entries per request_ | | | | |
| 32 | 1 | – | 745 | 722 |
| 48 | 2 | 793 | 850 | 812 |
| 56 | 1 | **802** | 881 | 833 |
| 64 | 8 | 794 | **930** | **888** |
| 80 | 4 | 793 | 885 | 843 |
| 96 | 2 | 790 | 861 | 877 |
| 112 | 1 | – | 729 | 726 |
| STATETIER (ours), elastic pool, no cap | 4 | 797 | 955 | 953 |

**Restore fidelity.** Table 5 gives the measurements behind Figure 3b. Each of 153 agent turns resumes from the cached state of the previous turn, and the reference is fp32 serving without a prefix cache. Value-axis int8 checkpoints are at the level of fp32 checkpoints on every metric, and key-axis checkpoints roughly double to triple the log-probability error.

_Table 5._ Restore fidelity on multi-turn agent traces (153 turns) against an uncached fp32 reference. \|∆NLL\|: mean absolute change of the per-turn negative log-likelihood of the reference action.

| Checkpoint format | Qwen3.5-9B | | Qwen3.8-27B | |
|---|---|---|---|---|
| | \|∆NLL\| | identical action | \|∆NLL\| | identical action |
| fp32 | 0.0020 | 80.4% | 0.0018 | 56.9% |
| int8, one scale per key channel | 0.0062 | 45.8% | 0.0038 | 43.8% |
| int8, one scale per value channel (ours) | 0.0024 | 76.5% | 0.0022 | 62.1% |

**GPQA-Diamond.** To test a benchmark outside mathematics, Qwen3.5-9B answers the 198 GPQA-Diamond questions with the model card’s sampling and a 32K-token budget: two runs of four samples per question each for fp32 and STATETIER, one run for a bf16 running state. A sample counts as correct only if it answers within the budget. Over eight samples, STATETIER scores 66.2% and fp32 68.3%, a paired difference of −2.2 ± 1.0 points, and 1.7 points more of its samples run out of budget (26.1% vs. 24.4%). The gap is as large as the variation of fp32 itself: its two runs differ by 2.5 ± 1.3 points, and its second run is only 0.4 and 1.4 points above the two STATETIER runs. Restores are rare in this setting (5% of prefill batches reuse a cached state), so int8 checkpoints touch few of the generations. A bf16 running state loses 16.5 ± 1.8 points against the first fp32 run, and 43% of its samples run out of budget. At a 16K budget, where most samples of every configuration run out of budget, STATETIER is +1.8 ± 1.4 points from fp32 and bf16 −11.5 ± 1.7.

**Ablation runs.** In Figure 6, the steps from the elastic pool on are means of three to four runs and the earlier steps of one to two; every step before the last holds two snapshot entries per running request. Under a tighter memory fraction of 0.70, value-aware eviction is 12% and 2% faster than LRU at the two loads (one run each).

**Run-to-run variation.** Cells measured more than once vary little. In Table 2, the three runs of the 9B agent cell of STATETIER span 1.1%, and the two runs of each 27B cell differ by at most 0.1%; the 9B agent cells of SGLang default and no-buffer are the three-run means of Table 3, and the other cells are single runs. In Table 3, the three runs of a cell span at most 3% at the two lower ratios and up to 9% at the two higher ones. In Figure 5, the four runs of STATETIER span 1.4–5.9% per load on Nemotron, at most 2.7% on Qwen3.5-9B and at most 3.7% on the tool-agent trace; the static split at a cap of 64 on Qwen3.5-9B spans 5% and 12% (see above). In Figure 6, value-aware eviction spans 2% over four runs at 2 conv/s, and LRU eviction 13% over three.
