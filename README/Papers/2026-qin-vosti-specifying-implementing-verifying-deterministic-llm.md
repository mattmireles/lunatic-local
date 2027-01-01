# Vosti: Specifying, Implementing, and Verifying Deterministic LLM Inference

> **Paper metadata**
>
> - **Authors:** Jianxing Qin, Alexander Du, Danfeng Zhang, Matthew Lentz, Danyang Zhuo
> - **Published:** 2026-09-30
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2609.38981v1`
> - **Source URL:** https://arxiv.org/abs/2609.38981v1
> - **Edition:** arxiv:2609.38981v1
> - **Ingest source:** `README/Papers/pdfs/2026-qin-vosti-specifying-implementing-verifying-deterministic-llm.pdf`
> - **PDF SHA-256:** `52713a8b57507721ae5a70f0856eb155c8db0d1abe62a9c82083275787ab0146`
> - **HTML SHA-256:** `913d7b1d269228fe748e3e09fc32ed7fff324ccdfc168645fa90e3eb7d02da38`
> - **Evidence Digest:** `5076e9a7a800a32c6dc4675d99bc831a5df312110efe1bc834fd62d0a3b801aa`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [Where Greedy Evaluation Noise Comes From: Request Order, Compile Cache, Device, and Server State in vLLM on Blackwell GPUs](./2026-md-where-greedy-evaluation-noise-comes-request.md) — cites this paper (arXiv:2609.38981)
- **Papers:** [BlockLock: Reproducible LLM Inference with Fixed Batch Geometry](./2026-qi-blocklock-reproducible-llm-inference-fixed-batch.md) — cites this paper (arXiv:2609.38981)
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [MarginGate: Sparse Margin-Triggered Verification for Batch-Invariant LLM Inference](./2026-chu-margingate-sparse-margin-triggered-verification-batch.md) — cited in references (arXiv:2605.30218)
- **Papers:** [Correctness Forensics for Batch Speculative Decoding: Diagnosing the Ragged Tensor Problem](./correctness-forensics-for-batch-speculative-decoding-diagnosing-the-ragged-tensor.md) — cited in references (arXiv:2510.22876)
- **Papers:** [Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](./understanding-and-mitigating-numerical-sources-of-nondeterminism-in-llm-inference.md) — cited in references (DOI 10.52202/085713-5653)
- **Papers:** [SGLang: Efficient Execution of Structured Language Model Programs](./sglang-efficient-execution-of-structured-language-model-programs.md) — cited in references (DOI 10.52202/079017-2000)
- **Papers:** [Making every stage of medical device document assessment with large language models deterministic](./2026-suzuki-making-every-stage-medical-device-document.md) — cites this paper (arXiv:2609.38981)
- **Papers:** [What Must Match for Reproducible Speculative Decoding? Auditing Tokens, Target State, and Draft Trees](./what-must-match-for-reproducible-speculative-decoding-auditing-tokens-target-state.md) — cites this paper (arXiv:2609.38981)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract.

LLM inference systems may vary batch composition, prompt chunking, prefill/decode execution, and KV-cache reuse, eviction, or recomputation. These optimizations should not affect system outputs. Production systems, including vLLM’s batch-invariant mode and SGLang’s deterministic mode, target this goal but lack a formal system-level specification.

We formalize deterministic LLM inference: under a fixed model and deployment configuration, requests with the same prompt and initial sampler state produce bitwise-identical logits at corresponding output positions across executions. Our tests find that these production modes produce different logits under some execution variations. To address this limitation, we present Vosti, an inference engine designed and verified against this specification. Vosti chooses kernels independently of runtime engine state and ties cached KV values to their logical token prefixes. Its proof decomposes at the engine/GPU kernel boundary: a Verus inductive proof establishes that scheduling and the paged, prefix-sharing KV-cache preserve output logits, while a Triton analyzer proves bitwise-equal selected kernel outputs across batches, query lengths, and paged KV-cache layouts. Vosti produces bitwise-identical logits across every tested execution variation and achieves performance comparable to vLLM’s batch-invariant mode on decode-heavy workloads, while providing a stronger, formally verified determinism guarantee.

## 1. Introduction

LLM inference frameworks rarely execute a request in one fixed way. As load and GPU memory pressure change, the server may co-batch the request with different companions (Yu et al., 2022), split its prompt into prefill chunks of different sizes (Agrawal et al., 2024), compute a multi-token prefill or a single-token decode through speculative decoding (Leviathan et al., 2023; Chen et al., 2023), and evict, relocate, share, or recompute its KV-cache state (Kwon et al., 2023). These choices may affect performance but should not affect model results: for a fixed model, prompt, and sampler state, the logits at a logical token position should not depend on how the server computes it. Yet they can produce different logits. GPU kernels select tilings and reduction orders based on execution shapes, and floating-point results depend on the resulting operation order (He and Thinking Machines Lab, 2025). The scheduler and paged cache also determine the tokens and KV state supplied to those kernels, so different executions can change kernel inputs.

Recent work addresses one source of these differences: batch-dependent kernels. In under a year, batch-invariant kernels went from a blog post (He and Thinking Machines Lab, 2025) to production modes: vLLM ships a batch-invariant mode (vLLM and TorchTitan Teams, 2025; The vLLM Team, 2026) and SGLang ships a deterministic mode (The SGLang Team, 2025); DeepSeek-V4 builds end-to-end batch-invariant kernels into its training stack (DeepSeek-AI et al., 2026). But batch composition is only one way a server varies execution, and no formal definition states what deterministic inference requires from the system as a whole.

**Specification.** Our first contribution is a system-level definition of deterministic LLM inference. An LLM inference system is _deterministic_ if, for a fixed model, deployment configuration, prompt, and sampler state, every observed execution produces bitwise-identical logits at each output position; equal sampler states then yield prefix-comparable output traces. The definition constrains observable outputs only; it does not assume batching, prompt chunking, or a KV-cache. We vary batch sizes, chunked-prefill budgets, prefill versus decode, and prefix reuse in production LLM inference systems. Both vLLM’s batch-invariant mode and SGLang’s deterministic mode produce logit mismatches. Representative mismatches arise from shape-dependent kernel specialization and different attention reduction arithmetic across execution paths. These results expose scope limits rather than necessarily indicating bugs: one kernel configuration’s batch invariance does not establish determinism across chunking, prefill/decode transitions, or cache reuse.

**Vosti.** Our second contribution is the design and implementation of Vosti, an LLM inference system designed and verified to provide deterministic inference. Vosti’s engine is implemented and formally verified using Verus (Lattuada et al., 2024). It continuously batches prefill chunks and decode tokens, where each may carry arbitrary KV-cache pages.

We prove in Verus that each engine step produces logits determined solely by the request’s token history. The proof maintains a central KV-cache invariant alongside request, layout, and write-isolation invariants. The KV-cache invariant ensures that every live or retained reusable KV entry equals the value obtained by recomputing its token prefix without cache. Induction over engine steps then establishes request determinism.

Vosti preserves engine optimizations such as continuous batching, chunked prefill, and KV-cache reuse, while constraining kernel choices that could change floating-point results. It uses fixed, runtime-independent kernel configurations, retaining tiling and independent parallelism. Dispatch among bitwise-equivalent kernels remains a future extension. Our analyzer translates annotated Triton (Tillet et al., 2019) into a tile-level IR and uses Z3 (de Moura and Bjørner, 2008) to prove bitwise equality of selected kernel outputs across kernel invocations. At runtime, Vosti rejects a missing configuration rather than autotuning.

**Evaluation.** Vosti passes all 5,488 bitwise comparisons across seven Llama and Gemma models, covering batching, chunked prefill, prefill–decode equivalence, and prefix reuse. Its performance is comparable to production inference engines on decode-heavy workloads. On an H200 GPU, Vosti achieves $1.36$–$3.19\times$ the decode throughput of vLLM’s batch-invariant modes and completes sessions $1.14$–$2.20\times$ faster in a synthetic agentic workload, while remaining slower than both default modes and SGLang’s deterministic modes.

## 2. Specifying Deterministic LLM Inference

Table 1. Motivating determinism tests of Vosti and production inference engines. Each cell reports bitwise-matched logit pairs divided by total compared pairs. Green denotes full agreement; red denotes at least one mismatch.

| **Engine**  | **Attn.** | **Model**   | **Batch** | **Chunk** | **P–D** | **Prefix** |
| ----------- | --------- | ----------- | --------- | --------- | ------- | ---------- |
| vLLM        | FA3       | Llama3.1-8B | 177/296   | 49/90     | 53/384  | 3/14       |
| vLLM Inv.   | FA3       | Llama3.1-8B | 296/296   | 90/90     | 384/384 | 14/14      |
| vLLM Inv.   | Triton    | Llama3.1-8B | 296/296   | 90/90     | 384/384 | 14/14      |
| SGLang      | FA3       | Llama3.1-8B | 156/296   | 50/90     | 59/384  | 4/14       |
| SGLang Det. | FA3       | Llama3.1-8B | 296/296   | 90/90     | 384/384 | 14/14      |
| SGLang Det. | Triton    | Llama3.1-8B | 296/296   | 90/90     | 3/384   | 13/14      |
| Vosti       | Triton    | Llama3.1-8B | 296/296   | 90/90     | 384/384 | 14/14      |
| vLLM        | FA3       | Gemma3-4B   | 70/296    | 0/90      | 5/384   | 3/14       |
| vLLM Inv.   | FA3       | Gemma3-4B   | 193/296   | 0/90      | 5/384   | 11/14      |
| vLLM Inv.   | Triton    | Gemma3-4B   | 242/296   | 0/90      | 192/384 | 13/14      |
| SGLang      | FA3       | Gemma3-4B   | 81/296    | 42/90     | 5/384   | 2/14       |
| SGLang Det. | FA3       | Gemma3-4B   | 206/296   | 70/90     | 5/384   | 10/14      |
| SGLang Det. | Triton    | Gemma3-4B   | 256/296   | 70/90     | 3/384   | 9/14       |
| Vosti       | Triton    | Gemma3-4B   | 296/296   | 90/90     | 384/384 | 14/14      |

### 2.1. Why Deterministic Inference?

An LLM server can realize one output token sequence through many executions. Continuous batching changes a request’s companions as requests arrive and finish; chunked prefill partitions a prompt according to a token budget; speculative decoding computes several candidate positions in an extend step; and a paged KV-cache may share, relocate, evict, or recompute a logical prefix (Yu et al., 2022; Kwon et al., 2023; Leviathan et al., 2023; Chen et al., 2023). These choices should change performance, not model results.

Both GPU kernels and the inference engine can change these results. GPU kernels select tilings, reduction orders, and sometimes entire implementations based on tensor shapes. As floating-point addition is not associative, changing the reduction order can change the resulting bit pattern (He and Thinking Machines Lab, 2025). The scheduler and cache determine the tokens, positions, cached prefix, and metadata supplied to those kernels. Determinism must therefore hold across the whole system: invariant kernels cannot compensate for an engine that supplies a different input, and correct engine state is insufficient if a kernel changes its value-relevant operation order.

Different logits can change stochastic draft acceptance (Leviathan et al., 2023; Chen et al., 2023) and violate the prefill–decode equivalence expected by speculative verification (Zhang et al., 2026a). They can also create a mismatch between rollout and training log-probabilities in reinforcement learning (vLLM and TorchTitan Teams, 2025), make a continuation depend on whether KV state was retained or recomputed, and prevent an operator from reproducing one request independently of the load and cache history under which it originally ran.

### 2.2. Measuring Production Deterministic Modes

We measure whether production inference engines and Vosti preserve bitwise logit equality under different execution variations. We run vLLM 0.28.0 in its default and batch-invariant modes, and SGLang (Zheng et al., 2024) 0.5.19 in its default and deterministic modes. For both production deterministic modes, we test FlashAttention 3 (FA3) (Shah et al., 2024) and Triton attention backends. Default modes select their backends automatically; both select FA3 for both models. We also run Vosti using its verified Triton kernels. All experiments use Llama3.1-8B and text-only Gemma3-4B in BF16 on one NVIDIA H200. Each comparison checks bitwise equality of the complete raw next-token logit vectors. Table 1 reports matched pairs over total compared pairs.

**Test construction.** _Batch composition_ runs the same prompts individually and in batches of different sizes and orders. We compare each prompt’s last logits. _Chunked prefill_ prefills the same prompt under different chunk budgets, including an unchunked reference, and compares the last logits. _Prefill–decode_ generates a fixed-length response, then prefills the original prompt plus successive prefixes of that response in a separate engine. We compare the logits at corresponding prediction positions, ensuring identical token histories. _Prefix reuse_ compares cold-prefill logits against those obtained after another request populates the cache in the same engine as the warm request. Cases cover full and partial prefix reuse; recorded cache-hit counts validate reuse where required.

**Results.** Vosti matches all pairs per model. On Llama3.1-8B, both vLLM batch-invariant backends and SGLang deterministic FA3 match every pair. SGLang deterministic Triton matches all batch and chunk comparisons, but only 3/384 prefill–decode pairs and 13/14 prefix pairs. On Gemma3-4B, all four production deterministic configurations exhibit mismatches in every category. These modes usually reduce mismatches relative to defaults, but bitwise logit agreement still depends on model, backend, and execution variation.

These tests are not exhaustive verification: passing does not establish determinism beyond the tested cases. Conversely, a mismatch demonstrates numerical variation, not necessarily a bug for the intended use case.

### 2.3. A System-Level Formulation

Fix an inference configuration $W$, comprising the model weights, numerical dtypes, and all value-relevant aspects of the platform and implementation. An output record is a pair

$$
(\ell,y)\in\mathsf{Logits}\times\mathsf{Token},
$$

where $\ell$ is the logit bit pattern and $y$ is the emitted token.

Let $\mathsf{Id}$ be the set of request identifiers. At each engine step, the observable output is a finite partial map

$$
O_{i}:\mathsf{Id}\rightharpoonup(\mathsf{Logits}\times\mathsf{Token}).
$$

Thus, an engine step may emit one output record for each of zero or more requests, without imposing an order among requests processed in the same step.

For a request $r$, let $s_{0}$ be any engine state reachable under $W$ immediately after $r$ is admitted and before it produces any output. This state may contain other requests and retained cache state. A finite execution starting from $s_{0}$ has the form

$$
s_{0}\xrightarrow{O_{1}}s_{1}\xrightarrow{O_{2}}\cdots\xrightarrow{O_{n}}s_{n}.
$$

We identify its observable trace with the finite sequence

$$
T=(O_{1},O_{2},\ldots,O_{n}).
$$

Define the per-request view of $r$ by

$$
\mathsf{view}_{r}(T)=\bigl(O_{i}(r.\mathsf{id})\mathrel{\big|}1\leq i\leq n\ \land\ r.\mathsf{id}\in\operatorname{dom}(O_{i})\bigr),
$$

where the records are ordered by increasing $i$. This view retains the observable history of $r$, but does not retain its identifier, its batch position, steps in which it produced no output, or outputs belonging to other requests.

###### Definition 2.1 (Deterministic LLM inference).

An inference system is _deterministic_ if, for every pair of finite executions $T_{1},T_{2}$ that share configuration $W$, and every pair of requests $r_{1},r_{2}$ newly admitted in their respective initial states as above, whenever their prompts and initial sampler states are the same:

$$
r_{1}.\mathsf{prompt}=r_{2}.\mathsf{prompt}\quad\text{and}\quad r_{1}.\mathsf{sampler}_{0}=r_{2}.\mathsf{sampler}_{0},
$$

their per-request views are prefix-comparable:

$$
\mathsf{view}_{r_{1}}(T_{1})\preceq\mathsf{view}_{r_{2}}(T_{2})\quad\lor\quad\mathsf{view}_{r_{2}}(T_{2})\preceq\mathsf{view}_{r_{1}}(T_{1}).
$$

Here, $\preceq$ denotes the prefix relation. Equality of logit components means equality of their bit patterns.

Intuitively, a global execution may interleave many requests and may batch them differently at each engine step. The operation $\mathsf{view}_{r}$ removes these scheduling details and retains only the observable history of request $r$. It also erases the request identifier: identifiers distinguish request instances but must not affect corresponding outputs.

Because the executions are finite and may schedule requests differently, their per-request views need not have equal lengths. Prefix comparability requires the shorter view to agree exactly with the beginning of the longer one. Equivalently, corresponding requests produce identical logit bits and tokens at every output index reached by both executions.

This definition is not a liveness property. It constrains outputs whenever both executions produce the corresponding records, but does not require an admitted request to be scheduled, to make progress, or to complete. It is also not a functional-correctness specification: a system may satisfy determinism while producing logits or tokens that differ from those prescribed by the intended model semantics.

## 3. Overview

**Request determinism**

§ 2

$r_{\mathsf{1}},r_{\mathsf{2}}$: same prompt + initial sampler state; fixed model/deployment

$T_{\mathsf{1}}$

$T_{\mathsf{2}}$

$o_{\mathsf{0}}$

$o_{\mathsf{1}}$

$o_{\mathsf{2}}$

$o_{\mathsf{0}}$

$o_{\mathsf{1}}$

$\mathsf{view}_{r_{\mathsf{1}}}$

$\mathsf{view}_{r_{\mathsf{2}}}$

$o_{\mathsf{0}}$

$o_{\mathsf{1}}$

$o_{\mathsf{0}}$

$o_{\mathsf{1}}$

$o_{\mathsf{2}}$

Same logit bits

and tokens on

common prefix

Output: $o_{i}=(\ell_{i},y_{i})$

**Inference engine**

§ 4

Scheduler KV-cache manager Model executor

**Engine proof** Preserves invariants $\ell=\operatorname{Forward}(W,h)$

Inductive proof

**External APIs**

**Kernel launch code**

**Compiled kernel**

**Triton compiler**

invokes

**Kernel contracts** Bitwise equality of selected outputs

Imported

**GPU kernels**

§ 5

**Triton source + annotations** Fixed configuration

Batched

Alone

$x_{r}$

$z_{r}$

$x_{r}$

$z_{r}$

$K$

$f_{K}$

Bitwise

equal

**Verus + Z3** Uses contracts as assumptions

**Our kernel verifier** **+ Z3** Checks kernels satisfy contracts

Trusted component

Code / proof artifact

Selected request data

Other request data

Data / execution

Projection / correspondence

Proof composition

Tool check / scope

Figure 1. Vosti’s inference system and two-layer verification. Brackets show each verifier’s scope; Verus assumes the shared kernel contracts, while our kernel verifier proves them.The center stacks request determinism, the inference engine, shared kernel contracts, and GPU kernel source. Two sequences of output events interleave the selected requests' blue boxes with other requests' gray boxes. Request r1 in trace T1 and request r2 in trace T2 have the same prompt and initial sampler state under a fixed model and deployment. Their projected views contain three and two outputs, respectively, with identical logit bits and tokens on their common prefix. Spacing denotes order, not elapsed time. On the left, trusted external APIs and kernel launch code lie outside the engine verification scope. The launch code invokes compiled GPU kernels; the trusted Triton compiler produces these kernels from the annotated source. Kernel contracts require bitwise equality of selected outputs and support the engine's invariant-preservation proof and request determinism by induction. On the right, an upper orange bracket connects Verus plus Z3 to the inference engine, its proof, the induction, and the request-determinism statement, with the kernel contracts as assumptions. The contracts enter the engine proof through a blue arrow labeled Imported. A lower orange bracket connects our kernel verifier plus Z3 to the entire GPU kernels box and the kernel contracts. The two brackets end just above and below the vertical midpoint of the kernel contracts box, with a small gap separating them. Subtitles inside the tool boxes distinguish their roles: Verus uses contracts as assumptions, while our kernel verifier checks that kernels satisfy them. The verifier takes the annotated Triton source and fixed configuration as input and proves the contracts. Directly below the contracts, an example compares bitwise-equal selected outputs of batched and singleton runs. A unified legend shows orange boxes for trusted components, neutral boxes for code and proof artifacts, blue boxes for selected request data, and gray boxes for other request data. Its arrow samples distinguish data flow and execution, projection and correspondence, proof composition, and tool checks with their scope brackets. Background colors denote layers, not trust.

Vosti is a deterministic LLM inference system that produces bitwise-identical logits for a request across the system’s execution variations. Figure 1 shows Vosti’s implementation and proof composition; brackets mark each verifier’s scope. The inference engine schedules and batches tokens, manages cached prefixes, and invokes GPU kernels.

Vosti follows one design rule: _for a fixed model and deployment configuration, the runtime may vary token batching, state storage, or state access, while preserving each position’s floating-point operation sequence_. This rule does not intrinsically require a unique kernel or tiling. However, rather than proving bitwise equivalence across alternative implementations, Vosti pins kernels and launch configurations selected solely based on the fixed model and environment. Machine-checked engine proofs and the kernel verifier then establish that runtime variation (e.g., batch size, KV-cache hit length, and request scheduling) changes neither a position’s logical inputs nor its floating-point operation sequence. For example, matmul block sizes may vary with the layer’s weight dimensions while remaining fixed across runtime batch sizes.

We verify Vosti in two layers. At the engine layer, each GPU operation $K$ is represented by an uninterpreted function $f_{K}$ that gives the operation’s single-request result. Verus checks that engine steps preserve request and cache invariants and that each emitted logit vector depends only on the request’s token history, assuming that the result selected for request $r$ is $f_{K}(x_{r})$ for its logical input $x_{r}$. The proof reasons about request states, page tables, and cache sharing and updates without modeling Triton or floating-point arithmetic. Assuming the kernel contracts, Verus also checks the induction over engine steps: requests with the same prompt and initial sampler state produce per-request views that agree on their common prefix, as illustrated at the top of Figure 1.

Our kernel verifier proves the contracts in Figure 1 under the stated assumptions. For each kernel, it proves that the selected output of invocation $K(X)$ equals $f_{K}(x_{r})$ when $x_{r}$ denotes the same logical input. The linear-projection example at the bottom of Figure 1 illustrates this relation for batched and singleton invocations. The two invocations may differ in batch layout, query length, whether the position is computed during prefill or decode, and physical page tables. The proof establishes that both invocations perform the same operations, in the same order, on the selected input. Configuration checks then bind the proved launch parameters to the runtime invocation. The trusted Triton compiler compiles the source into the GPU kernel that Vosti invokes.

The two proofs meet at $f_{K}$. The engine proof establishes the logical input $x_{r}$ and uses $f_{K}(x_{r})$ without interpreting its arithmetic; the kernel proof establishes that the deployed GPU invocation returns that result. Verus checks each call’s preconditions and assumes its postconditions through a trusted import. It does not recheck the kernel proofs; contract translation and tensor-representation correspondence remain trusted (§5.1). Composing the proofs yields the main invariant in §4.2. §4 describes the engine implementation and proof, while §5 describes the kernel verifier.

## 4. Engine Implementation and Verification

We design our engine and structure our proofs around the intermediate goal of demonstrating that each engine step produces logits determined solely by the token history for any request. To build up to this, we refer to an engine step as $E\xrightarrow{O}E^{\prime}$, with the finite partial output map $O$ defined in §2.3, and write $o_{u}=O(u)$ with components $o_{u}.\mathsf{logits}$ and $o_{u}.\mathsf{token}$. For any engine state $E$, we let $E.\mathsf{requests}$ map live request identifiers to records, and write $r_{u}=E.\mathsf{requests}[u]$. Given this, we want to show that for any engine step $E\xrightarrow{O}E^{\prime}$, all request IDs $u\in\operatorname{dom}(O)$ must have their logits ($o_{u}.\mathsf{logits}$) equal to the result of a deterministic function $\operatorname{Forward}$, which depends only on the configuration ($W$) and the history of the request ($r_{u}.\mathsf{history}$ using the pre-step state $E$, which is equal to the prompt followed by emitted tokens). $\operatorname{Forward}$ outputs the last-position logits based on a _cold forward_ (i.e., from an empty KV-cache).

To prove this inductively, we need to introduce several invariants whose conjunction forms $\operatorname{Inv}(E,W)$. Therefore, our goal is to prove the following theorem:

###### Theorem 4.1 (Engine-step preservation).

_Under the fixed deployment assumptions and imported kernel contracts,_

$$
\begin{gathered}\operatorname{Inv}(E,W)\land E\xrightarrow{O}E^{\prime}\\
\Longrightarrow\quad\left[\begin{aligned} &\operatorname{Inv}(E^{\prime},W)\\
&{}\land\forall u\in\operatorname{dom}(O),\\
&\quad o_{u}.\mathsf{logits}=\operatorname{Forward}(W,r_{u}.\mathsf{history})\end{aligned}\right].\end{gathered}
$$

To prove our engine meets Definition 2.1, we subsequently need to account for the token sampled from the logits (which $\operatorname{Forward}$ says nothing about). Sampling is a deterministic function of logits and explicit per-request sampler state. Two requests with the same prompt and initial sampler state begin with equal histories and sampler states; whenever both reach their next output, Theorem 4.1 gives equal logits; in turn, sampling gives equal tokens and successor sampler states, so appending those tokens preserves history equality. Steps without an output do not advance this per-request sequence. Verus checks the induction over finite executions: corresponding requests agree at every output index reached by both, regardless of their interleaving with other requests. Their views are therefore prefix-comparable.

In the rest of the section, we will first discuss three design choices that support the verification of determinism, followed by the invariants that form $\operatorname{Inv}(E,W)$ and how they are preserved.

### 4.1. Engine Implementation

Vosti follows vLLM’s architecture (Kwon et al., 2023), with continuous batching, paged KV storage, and prefix caching. We implement the engine in Rust with Verus annotations and invoke Triton kernels through Python. Three implementation choices support determinism and its verification.

**Fixed kernel choices.** At initialization, the engine binds the model to an immutable runtime configuration containing the selected kernel specializations and tile parameters. These choices depend on the fixed model and deployment configuration, not the current batch size, prefill chunk size, or whether a request is prefilling or decoding. The inference path performs no runtime autotuning and does not fall back to configurations outside the verified set. §5 describes the kernels and their numerical guarantees.

**Exact prefix matching.** A cached page is reusable only for the token prefix that produced it. The cache manager uses rolling hashes to find candidate pages, then checks their exact tokens, depth in the prefix, and physical parent page. A hash collision therefore cannot justify reuse. Under memory pressure, the manager evicts only unreferenced leaves of this parent chain, so a parent identifier cannot be recycled while a retained child still refers to it.

**Separate cache reuse from generation.** The scheduler resolves all prefix-cache hits before registering any pages that the current step will produce. Those pages can be reused only in later steps, after their KV values have been computed. Previously computed shared or registered prefix pages remain immutable; new KV values are written to private suffix slots. This discipline separates the cache contents a step may reuse from the values it must compute.

These choices do not require identical scheduling decisions across executions. Batch composition, scheduling order, and physical page allocation may vary. The proof must establish that these choices do not change a request’s logits.

**1  Share**

A, B live

$P_{\mathsf{7}}:\ [a,b]$ refs = 2

$P_{\mathsf{2}}:\ [c,d]$ refs = 1

$P_{\mathsf{9}}:\ [e,f]$ refs = 1

A

B

**2  Retain**

A, B finished

$P_{\mathsf{7}}:\ [a,b]$ refs = 0

$P_{\mathsf{2}}:\ [c,d]$ refs = 0

$P_{\mathsf{9}}:\ [e,f]$ refs = 0

**3  Evict**

$P_{\mathsf{7}}:\ [a,b]$ refs = 0

$P_{\mathsf{2}}$ free

$P_{\mathsf{9}}:\ [e,f]$ refs = 0

**4  Reuse + recompute**

C: $[a,b,c,d]$

$P_{\mathsf{7}}:\ [a,b]$ refs = 1

$P_{\mathsf{2}}:\ [c,d]$ refs = 1

$P_{\mathsf{9}}:\ [e,f]$ refs = 0

C

Initial KV state

Final KV state

Cold

Reuse

$P_{\mathsf{7}}$

$\varnothing$

$\mathrm{KV}_{a}$

$\mathrm{KV}_{b}$

$\mathrm{KV}_{a}$

$\mathrm{KV}_{b}$

$\mathrm{KV}_{c}$

$\mathrm{KV}_{d}$

$\mathrm{KV}_{a}$

$\mathrm{KV}_{b}$

$\mathrm{KV}_{c}$

$\mathrm{KV}_{d}$

$[a,b,c,d]$

$[c,d]$

Final KV states: bitwise equal at every layer

Stored parent

Prefill

refs: live references

Prefix

Suffix

Other branch

Other pages omitted

Figure 2. The KV-cache invariant across sharing, retention, eviction, and recomputation: every initialized live or retained entry equals the KV value from a cold forward on its corresponding causal prefix. $P_{i}$ denotes physical KV-cache page $i$; each page holds KV values for two tokens in this example.Four snapshots in a two-by-two grid, read left to right and then top to bottom, show registered two-token prompt pages. Requests A and B share page P7 for tokens a and b, with separate suffix pages P2 for c and d and P9 for e and f. After both requests finish, all three pages remain cached with zero live references. Memory pressure evicts leaf P2, but P7 cannot be evicted while retained child P9 names it as a parent. Request C then reuses P7 and recomputes c and d in a new allocation of P2. Sharing and retention preserve KV equality; eviction removes the obligation for P2 while preserving it for P7 and P9; recomputation re-establishes it for P2. Two aligned rows compare initial and final logical KV states, with both prefill arrows pointing left to right. The cold row starts with an empty cache and prefills a, b, c, d. The reuse row starts with cached KV for a and b in P7 and prefills c and d. Each row ends with four cells for a, b, c, d; a bracket and a statement beneath both rows mark the final states as bitwise equal at every layer. These cells show KV values, not the logits returned by prefill. Under the same model and deployment, these values are bitwise equal at every layer, regardless of physical page allocation. Blue cells identify the prefix and purple cells the suffix. P7 and P2 hold these values in snapshots 1, 2, and 4; there is no content obligation for free P2 in snapshot 3. Gray arrows point to stored parents; blue arrows show prefill transitions. Private tails and unrelated pages are omitted.

### 4.2. Engine Invariants

To establish request determinism across batching, scheduling, and cache reuse, we maintain a central KV-cache invariant alongside request, layout, and write-isolation invariants. The KV-cache invariant ensures that every live or retained reusable KV entry equals the value obtained by recomputing its token prefix without cache. Our mechanized proof uses ghost state representing logical request histories and cache provenance; this state does not affect runtime.

**Logical values and notation.** $\operatorname{Forward}(W,h)$, for a non-empty request history $h$, composes the fixed single-request uninterpreted kernel functions $f_{K}$ introduced in §3. For $0\leq p<|h|$, define $f_{\mathsf{KV}}(W,h,p)$ as the collection of KV pairs across all decoder layers produced at position $p$ by a cold forward on the first $p+1$ tokens of $h$. We call this the _canonical_ KV value. It depends only on the causal prefix ending at $p$; the kernel contracts establish that processing later tokens does not change this value. The fields $r_{u}.\mathsf{sampler}$ and $r_{u}.\mathsf{cached}$ hold the request’s current sampler state and initialized-cache length, respectively. The lookup $r_{u}.\mathsf{slot}(p)$ maps logical position $p$ to a physical slot through its page table, and $E.\mathsf{kv}[s]$ denotes the collection of KV pairs across all layers at slot $s$. This notation groups values logically, without requiring contiguous storage across layers. Equality of KV values means bitwise equality at every layer; logit equality is also bitwise.

**Request and layout consistency.** Queues and request maps agree on live identifiers, and request records track their histories, sampler states, and stopping states consistently. Initialized cache lengths satisfy $0\leq r_{u}.\mathsf{cached}\leq|r_{u}.\mathsf{history}|$, and page tables map these prefixes to allocated, in-range slots. Tensor shapes, permissions, capacity, and the fixed runtime configuration satisfy the engine’s readiness conditions. Planning establishes the corresponding kernel-call premises, including the mapping from each packed row to its request and logical token position.

**KV-value consistency.** Let $E.\mathsf{prefixes}$ collect initialized live-request prefixes (including private tails) and retained reusable prefixes. Each prefix record $q$ has a token sequence $q.\mathsf{tokens}$ and an equally long sequence $q.\mathsf{slots}$ of physical slots in token order. These records are ghost views of request and page metadata.

Write $h[0:c]$ for the first $c$ tokens of a history $h$. For every live request identifier $u$, the collection contains a record $q_{u}$ satisfying

$$
q_{u}.\mathsf{tokens} =r_{u}.\mathsf{history}[0:r_{u}.\mathsf{cached}],
$$

$$
q_{u}.\mathsf{slots}[p] =r_{u}.\mathsf{slot}(p)\quad(0\leq p<r_{u}.\mathsf{cached}).
$$

The collection also contains a record for every resident chain with published prefix provenance: its tokens and slots are reconstructed from exact token blocks, logical depths, and parent links. This coverage includes chains with no live references and those not currently selected by the hash index.

For every $q\in E.\mathsf{prefixes}$ and $0\leq p<|q.\mathsf{tokens}|$, the KV-value invariant requires

$$
E.\mathsf{kv}[q.\mathsf{slots}[p]]=f_{\mathsf{KV}}(W,q.\mathsf{tokens},p).
$$

The coverage conditions and this equality are part of $\operatorname{Inv}$. Together they give canonical values for every initialized request position and every retained prefix, independently of whether its creating request is still live. Uninitialized slots are not readable and carry no KV-value obligation.

Figure 2illustrates this persistence. Requests A and B share $P_{7}$ and retain separate suffix pages $P_{2}$ and $P_{9}$. Their KV-value obligations survive request completion. Evicting leaf $P_{2}$ removes its obligation without affecting $P_{7}$ or $P_{9}$; $P_{7}$ cannot be evicted while $P_{9}$ refers to it. A later request reuses $P_{7}$ and recomputes the suffix, re-establishing the same canonical values in newly allocated storage.

**Sharing and write isolation.** Shared and registered prefix pages are immutable, and writable suffix slots are private. Each execution plan assigns in-range, mutually disjoint write slots that do not overlap other requests’ initialized prefixes or retained values. Consequently, extending one request’s cache preserves the values available to other requests.

### 4.3. Invariant Preservation

**Initialization and admission.** Initialization establishes $\operatorname{Inv}$: request records contain their initial histories and sampler states. Initialized-cache lengths are zero and no prefixes are retained, so the KV-value invariant holds vacuously. Admission adds a request in this state at a stable engine boundary, preserving existing cache values and the invariant.

**Planning and forward execution.** Planning may combine cold prefill, cached partial prefill, and decode work. It resolves prefix hits, allocates private suffix storage, and evicts only unreferenced leaves. Row mappings and write-slot checks establish the kernel-contract premises (§5).

For a cache hit, let $q\in E.\mathsf{prefixes}$ represent the retained chain being reused, and let $c=|q.\mathsf{tokens}|$. Exact prefix matching establishes

$$
r_{u}.\mathsf{history}[0:c]=q.\mathsf{tokens}.
$$

Let $E^{+}$ denote the intermediate state after attaching the prefix, and let $r^{+}=E^{+}.\mathsf{requests}[u]$. Attachment preserves the request’s history and the reused values, and maps each position $p<c$ to $q.\mathsf{slots}[p]$. Consequently, for every $0\leq p<c$,

$$
E^{+}.\mathsf{kv}[r^{+}.\mathsf{slot}(p)] =E.\mathsf{kv}[q.\mathsf{slots}[p]]
$$

$$
=f_{\mathsf{KV}}(W,q.\mathsf{tokens},p)
$$

$$
=f_{\mathsf{KV}}(W,r^{+}.\mathsf{history},p).
$$

The KV-value invariant gives the second equality; dependence only on the causal prefix gives the third. Thus, adding the reused prefix to the request’s initialized cache preserves consistency, even if no earlier request remains live.

The forward proof proceeds by decoder layer and scheduled token position. The kernel contracts establish cold-forward equality for cold prefill. For cached work, the KV invariant supplies a canonical prefix, and a continuation lemma establishes that every processed position yields the same logits and new KV values that a cold forward would. Layout mappings connect these logical values to packed tensors and physical cache slots. When a request emits an output, its selected row corresponds to the last position of its pre-step history, yielding the output equality in Theorem 4.1.

**State updates.** Newly written KV values are canonical; write isolation preserves the values of other requests and retained pages. Extending a request’s initialized prefix extends its record in the prefix collection. Publishing a newly computed full page also establishes a retained-prefix record for these canonical values, so their KV-value obligation survives the creating request’s completion. Leaf-only eviction preserves the obligations of surviving pages. After sampling for request $u$, the engine appends the emitted token, updates its sampler state and cache length, then adjusts queues and reference counts. Finished requests may be removed without discarding retained pages’ KV-value obligations. Steps without an output for a request preserve its history and sampler state but may extend its initialized cache. Together, these updates re-establish $\operatorname{Inv}$ at the next engine-step boundary.

## 5. Kernel Implementation and Verification

Kernel contracts require equal logical inputs and guarantee bitwise-equal selected outputs despite changes in batch size, query length, or KV cache hits. Equal inputs alone do not ensure this property: changes in the operation sequence can affect floating-point rounding. Our verifier establishes two facts: corresponding computations apply matching value-relevant operations in the same order, and those operations receive equal inputs. We develop the structural analysis using matmul, then extend it with value analysis for attention causality, under the verification assumptions stated below.

### 5.1. Relational Kernel Contracts

Each contract relates input and output regions of two kernel invocations. Regions select tensor cells by logical indices; specified equality is bitwise and other inputs need not agree.

For example, consider matmul with $M\times K$ activations $a$, $K\times N$ weights $b$, and $M\times N$ output $c$. Each row in $a$ represents one token; a request may contribute multiple rows. The contract compares any selected token row with its singleton run, requiring equal inputs for that row and the weights. All other token rows remain unconstrained.

Kernel annotations are comments and do not affect execution. `@params` declares tensor shapes, strides, element kinds, and typed scalars; `@grid` declares the launch grid; and `@verif` states a relation between invocations. The verifier treats `@params` and `@grid` as the invocation model and `same` and `pre` as premises, and proves the output equality specified by `post`. Figure 3 combines the annotation, tile IR, and dependency analysis, with callouts identifying the obligations checked by Z3. We abbreviate strides and use mathematical notation. With fixed tile dimensions $B_{M},B_{N},B_{K}$, ceiling division covers the output with $B_{M}\times B_{N}$ tiles.

Here, subscripts $L$ and $R$ denote the packed-token and singleton runs. The free integer variable $x$ is automatically universally quantified: the contract holds for every selected row satisfying $0\leq x<M_{L}$ whenever the remaining premises hold. Both invocations share weight dimensions and tile constants. This row-level guarantee supports request-level batch invariance and independence from how tokens are grouped into matmul invocations.

The engine proof establishes kernel-call preconditions and imports kernel contracts as trusted assumptions in Verus. Contract translation and the correspondence between tensor representations remain trusted.

### 5.2. Relational Structural Analysis

Kernel runs: $L$: arbitrary $M>0$; $R$: $M=1$.

Compare row $x$ ($0\leq x<M$) in $L$ with row $0$ in $R$.

`@params(`

`tensor($a$, float, shape($M,K$), strides(...)),`

`tensor($b$, float, shape($K,N$), strides(...)),`

`tensor($c$, float, shape($M,N$), strides(...)))`

`@grid($\lceil M/B_{M}\rceil,\ \lceil N/B_{N}\rceil$)`

`@verif(batch_invariance,`

`same($N,K$),`

`pre($0\leq x<M_{L},\ M_{R}=1$,`

$a_{L}[x:x+1,\ 0:K]=a_{R}[0:1,\ 0:K]$,

$b_{L}[0:K,\ 0:N]=b_{R}[0:K,\ 0:N]$`),`

`post($c_{L}[x:x+1,\ 0:N]=c_{R}[0:1,\ 0:N]$))`

**Z3: pairing and bounds**

`parfor $i$ in range($\lceil M/B_{M}\rceil$):`

`parfor $j$ in range($\lceil N/B_{N}\rceil$):`

$m\leftarrow iB_{M},\quad n\leftarrow jB_{N}$

$S\leftarrow\mathop{\text{{{zeros}}}}(B_{M},B_{N})$

`for $k$ in range($\lceil K/B_{K}\rceil$):`

$t\leftarrow kB_{K}$

$A\leftarrow a[m:m+B_{M},\ t:t+B_{K}]$

$B\leftarrow b[t:t+B_{K},\ n:n+B_{N}]$

$S\leftarrow\mathop{\text{{{mma}}}}(A,B,S)$

$c[m:m+B_{M},\ n:n+B_{N}]\leftarrow S$

1

2

3

4

$i_{L}=\lfloor x/B_{M}\rfloor\leftrightarrow i_{R}=0$

$j_{L}=j_{R}$

$k_{L}=k_{R}$ in order

Rows within tiles: $r_{L}=x\bmod B_{M}$; $r_{R}=0$.

$A$

$B$

$S$

$a[m+r,\ldots]$

$b[\ldots,\ldots]$

$c[m+r,\ldots]$

1

2

3

3

4

**Z3:** stores cover

`post`

`pre`: input equalities

**Z3:** input-region coverage

and matching load masks

Figure 3. Matmul contract, tile IR, and Z3 checks. Numbers link statements to backward dependencies. Slices are half-open; loads are zero-padded and stores bounds-masked. $\operatorname{mma}$ denotes `tl.dot`; `parfor` denotes independent grid iterations.The annotation declares tensor shapes, an output-tile grid, equal input regions, and the required output equality. The left kernel run has arbitrary positive M; the right kernel run has M equal to one. Two outer parallel loops enumerate the row and column axes of the launch grid. Each program initializes an accumulator, loads activation and weight tiles in a reduction loop, applies a multiply–accumulate update, and stores the output. The two runs pair the same ordered reduction iterations. The left program contains token row x and the right program contains singleton row zero. A backward dependency diagram starts from a region of output tensor c, reaches the compared accumulator row S, and branches through activation tile A and weight tile B to the required regions of input tensors a and b. The compared output, accumulator row, and required inputs are blue. A self-loop on the accumulator denotes dependence on the same row in its preceding state. Other rows remain unconstrained. Z3 callouts identify program pairing and loop-bound checks, coverage of declared outputs by stores, and coverage of the required activation and weight regions by annotated input equalities with matching load masks. The prior accumulator row is related by loop induction rather than by the input annotation.

**Tile representation.** Our kernels use a restricted subset of Triton, compiled by the unmodified Triton compiler. The verifier specializes tile constants and translates block pointers, masked accesses, tile operations, structured loops, and scalar branches into a typed tile IR. Block-pointer geometry and scalar metadata identify tensor regions. Unsupported constructs and unresolved shapes are rejected.

For matmul (Figure 3), each program starts with a zero FP32 accumulator of shape $B_{M}\times B_{N}$. It loads activation and weight tiles, accumulates their products over $\lceil K/B_{K}\rceil$ iterations, then stores the output tile. Tile-size selection depends on fixed $N$ and $K$, not runtime $M$.

**Relational control-flow alignment.** The verifier seeks a _control-flow isomorphism_ pairing program instances and operations relevant to the selected outputs. Straight-line operations pair in source order with matching operators, types, static parameters, and operand order. Branches require equal value-relevant guards and recursively aligned paths. Reduction loops pair iterations in the same order, requiring equal ranges, related initial state, and corresponding state updates. Parallel grid loops (`parfor` in Figure 3) may instead pair only the independent iterations producing the selected regions. Z3 checks the scalar, guard, and range obligations under the contract premises.

In matmul, the verifier pairs the program containing left token row $x$ with the singleton program containing right row zero, for each output-column tile. Shared $K$ and $B_{K}$ give equal loop ranges. The zero initializations, accumulation operations, and stores align, while the selected rows may have different offsets within their tiles.

**Backward rules.** Along this correspondence, backward rules determine which operand regions must agree given output regions. Elementwise operations require corresponding regions; broadcasts map them to source coordinates; reductions extend them over the reduced axis. For a matrix-product tile $D=\texttt{tl.dot}(A,B)$, let $I$ and $J$ select output rows and columns, and let $H$ be the complete contracted index range. Writing $A[I,H]$ for the subregion selected by these indices, the rule is $D[I,J]\leftarrow A[I,H],\ B[H,J]$. The arrow maps a selected output region to its required input regions; rows of $A$ outside $I$ remain unconstrained. For $\operatorname{mma}$, the required inputs additionally include the corresponding region of the incoming accumulator. Z3 checks that annotated input equalities cover these dependencies, relevant load masks agree, and stores cover the declared outputs.

Applying these rules to matmul, the selected output row requires the corresponding final accumulator row. As Figure 3 illustrates, each accumulation step requires its preceding accumulator row, the selected activation-row segment, and the corresponding weight tile. The annotated input equalities cover those segments and tiles. Starting from equal zero accumulators, induction over the aligned iterations gives equal accumulator rows; the paired stores then give the contract’s output equality under the trusted tile-operation rules.

### 5.3. Value-Aware Regional Analysis

Prefill: $i=3$, $q_{\mathit{len}}=k_{\mathit{len}}=6$

Decode: $i=0$, $q_{\mathit{len}}=1$, $k_{\mathit{len}}=4$

$q_{\mathsf{0}}$

$q_{\mathsf{1}}$

$q_{\mathsf{2}}$

$q_{\mathsf{4}}$

$q_{\mathsf{5}}$

$q_{\mathsf{3}}$

$q_{\mathsf{3}}$

$q$:

$q$:

Attention

Attention

$\mathrm{KV}_{\mathsf{0}}$

$\mathrm{KV}_{\mathsf{0}}$

$\mathrm{KV}_{\mathsf{1}}$

$\mathrm{KV}_{\mathsf{1}}$

$\mathrm{KV}_{\mathsf{2}}$

$\mathrm{KV}_{\mathsf{2}}$

$\mathrm{KV}_{\mathsf{3}}$

$\mathrm{KV}_{\mathsf{3}}$

$\mathrm{KV}_{\mathsf{4}}$

$\mathrm{KV}_{\mathsf{5}}$

$P_{\mathsf{7}}$

$P_{\mathsf{2}}$

$P_{\mathsf{9}}$

$P_{\mathsf{4}}$

$P_{\mathsf{8}}$

KV:

KV:

Masked

$o_{\mathsf{3}}$

$o_{\mathsf{3}}$

Output

Bitwise equal

$p=k_{\mathit{len}}-q_{\mathit{len}}+i=3$ in both invocations

Selected input/output

Equal KV prefix

Other data

Data flow

$P_{j}$: physical KV page

Figure 4. Prefill and decode use equal queries and KV prefixes despite different query indices and physical pages, yielding bitwise-equal outputs. Here, $q_{p}$, $\mathrm{KV}_{p}$, and $o_{p}$ are indexed by logical position. Future KV positions are causally masked.Attention compares query index three in a six-token prefill with query index zero in a decode with four key positions. Both select logical position three and have equal query values and KV values through that position. The prefill uses physical KV pages seven and two for this prefix; the decode uses pages four and eight. Future KV positions four and five in the prefill are masked. The contract requires bitwise equality of the selected outputs.

Structural analysis alone cannot establish attention causality: it conservatively retains dependencies on masked KV cells and requires matching loop ranges. Value analysis can remove these dependencies and establish that extra key-tile iterations preserve the selected state.

**The causal contract.** Let $q_{\mathit{len}}$ and $k_{\mathit{len}}$ be an invocation’s query and key lengths, with $0<q_{\mathit{len}}\leq k_{\mathit{len}}$. Query row $i$, where $0\leq i<q_{\mathit{len}}$, has logical position

$$
p=k_{\mathit{len}}-q_{\mathit{len}}+i.
$$

The contract requires equal selected queries at equal $p$ and equal logical KV values through $p$, with shared head geometry, scale, page size, and tile constants (Figure 4). Lengths, row indices, and physical page mappings may differ.

**Forward value analysis.** The kernel verifier uses conservative abstract interpretation (Cousot and Cousot, 1977) to track regions known to contain zero, one, or negative infinity, Boolean mask values, and unchanged state. Unknown positions remain unconstrained. This information refines the backward dependencies: a false mask selects its false branch; masked scores become negative infinity; subsequent numerical rules identify zeroed tensor regions and restrict the following matrix product’s value dependencies. Rules may carry explicit side conditions, such as finiteness of affected values.

**From value analysis to causal equivalence.** Shared key-tile iterations align in order, with selected KV dependencies confined to the causal prefix. Extra iterations have all-false masks for the selected row, for which the kernel explicitly retains its incoming state. The value analysis establishes this exact identity transition. We relax §5.2’s equal-range requirement only for iterations proved to preserve the selected state bitwise, extending control-flow alignment _up to identity steps_. Equal initial states and aligned updates then give equal outputs without cancellation or reassociation. Appendix A develops the attention contract, tile IR, and relational argument in more detail.

Figure 5. Prefill (top) and decode (bottom) throughput (higher is better) versus cached context length.Eight line plots arranged in two rows and four model columns, with prefill above decode, comparing seven engine configurations at cached contexts of 0, 4096, 8192, 12288, and 16384 tokens. Prefill rates are in thousands of tokens per second and decode rates in tokens per second. \sysexceeds both vLLM invariant modes in decode throughput at every tested context, while prefill remains slower than invariant FA3.

**Verification assumptions.** The verifier checks IR-level rule applications and relational obligations. It assumes that compiled Triton operations preserve the stated regional dependencies, operation correspondences, and numerical transfer rules; tests support these assumptions on the evaluated configurations. The translator, solver encoding, structural-to-value argument, engine/kernel interface, and compiler/GPU execution remain trusted. Attention assumes input-dependent finiteness, unchecked at runtime. Full numerical correctness against a reference semantics remains outside our scope.

## 6. Evaluation

### 6.1. Determinism and Numerical Variation

We detail the tests in §2.2, extend Vosti’s model coverage, and investigate selected production-engine mismatches.

**Test coverage.** Prompts are random token sequences with lengths chosen near batching, chunking, and attention-window boundaries. Batch tests use 32 prompts of 17–8,193 tokens and batch sizes 2, 4, and 8, yielding 296 comparisons including order variations. Chunk tests use 18 prompts of 63–32,768 tokens and budgets of 64, 128, 256, 512, and 1,024 tokens against an unchunked reference with a 32,768-token budget, yielding 90 comparisons. Prefill–decode tests start from prompts of 257, 8,192, and 32,768 tokens and compare 128 prediction positions each, yielding 384 pairs. The 14 prefix-reuse comparisons cover full and partial reuse, divergent continuations, and generated-prefix reuse. Together, these give 784 comparisons per model and configuration.

Using the criteria of §2.2, Vosti passes all 784 comparisons for each of seven models: Llama3.1-8B, Llama3.2-3B, Gemma3-4B, Gemma3-12B, Gemma3-27B, Gemma4-12B, and Gemma4-31B, totaling 5,488 bitwise-matched pairs.

**Metadata-dependent specialization.** In both vLLM and SGLang, FA3 uses a batch-wide K-length bound to determine whether local-window masking is needed. This choice also affects kernel specialization and tiling, so batch composition can change attention outputs. SGLang’s decode graphs expose a related dependence on storage metadata: their wider KV page tables affect a similar specialization decision, even when the valid keys are unchanged. These behaviors account for selected batch and prefill–decode differences in the Gemma3-4B measurements.

**Path-dependent numerical behavior.** SGLang’s Triton prefill and decode paths use different numerical algorithms; fixing the decode split-KV count does not make their attention outputs bitwise identical. In vLLM’s invariant Triton path, query partitioning changes which fully masked softmax tiles are visited. Processing such a tile can also replace a running maximum of $-\infty$ with zero, affecting subsequent rounding. Thus, numerical variation can arise within an attention implementation as well as from specialization choices.

**Scope.** Controlled tests support these explanations, which cover some mismatches in Table 1. The differences characterize numerical behavior under tested execution variations and need not indicate engine bugs.

### 6.2. Performance

Figure 6. End-to-end session time (lower is better). Solid segments show decode time, from first output token to response completion; hatched segments combine initial-turn and follow-up prefill (request submission to first output token) with inter-turn user delay and client/scheduling gaps. N/A indicates an unsupported engine configuration.Four model panels share seven mode rows. The color legend identifies \sysin blue, vLLM in orange, and SGLang in green. Each horizontal bar shows mean session completion time, with solid decode time followed by hatched prefill and other time. Integer totals appear at the bar ends. Each model has its own time scale; an unsupported configuration is marked N/A.

For Gemma4-31B, the vLLM invariant FA3 configuration uses FA3 for local attention and Triton for global attention because FA3 does not support its 512-dimensional heads. SGLang’s deterministic FA3 configuration is unsupported for this model (shown as N/A or omitted).

**Throughput.** To separate prefill and decode costs, we vary cached context length from 0 to 16K tokens on a single H200 NVL GPU, holding the batch size at 4 and the per-sequence query/decode length fixed. Figure 5 shows engines’ prefill and decode throughput at different cached context lengths. Timing excludes cache warmup. Vosti achieves $1.36$–$3.19\times$ the decode throughput of vLLM’s invariant configurations, while prefill throughput remains lower than that of both engines.

These trends are consistent with the engines’ kernel choices. SGLang benefits from DeepGEMM (Zhao et al., 2025) and efficient attention, including FA3 and split-KV in its Triton decode path. Both Vosti and vLLM’s invariant modes use Triton matmul, but vLLM’s larger tiles favor prefill, whereas Vosti’s smaller tiles favor decode. This trade-off helps explain Vosti’s lower prefill throughput and its decode advantage over vLLM’s invariant modes despite comparable or slower attention.

**Session completion time.** Coding agents and document-analysis sessions  (Anthropic, 2025; Shihipar, 2026) reuse long-lived reference material or project context across calls, while new messages and tool results extend the history. With effective cache retention, such agentic workloads can be decode-dominated (Yuan et al., 2026). We capture this pattern with a synthetic LLM-serving trace of four concurrent sessions of six turns each on an H200 NVL GPU. Initial-turn prefill processes a 16K-token prompt, reusing an 8K shared prefix already cached. Follow-up prefill adds 256 input tokens to the retained conversation. Each turn produces 768 output tokens. Each session issues its next turn after the preceding response completes and a 0.5 s inter-turn user delay. Initial requests are randomly staggered. Figure 6 reports mean session completion time, broken down into decode and combined prefill and other delays.

Decode accounts for 91–93% of Vosti’s session time, limiting the impact of prefill overhead in this decode-heavy workload. Vosti completes sessions $1.14$–$2.20\times$ faster than vLLM’s invariant modes, while remaining slower than the default modes and SGLang’s deterministic modes.

### 6.3. Implementation and Verification Effort

Table 2reports implementation, specification, and proof lines of code for Vosti’s core components, together with verification time. The engine specification comprises two parts. The abstract specification defines request correspondence, execution traces, and observable output agreement. Runtime contracts express the assumptions at external-operation boundaries, including Verus counterparts of the kernel contracts and assumptions about certain CUDA calls used at runtime.

We measure wall-clock verification time with two AMD EPYC 9355 32-core CPUs (128 hyperthreads). Verus uses 127 workers; the kernel verifier runs on a single core, with mean times per kernel configuration reported.

Table 2. Core implementation and verification effort (lines of code), and wall-clock verification time of Vosti. Kernel times are per configuration.

| **Component**              | **Impl.** | **Spec** | **Proof** | **Time** |
| -------------------------- | --------- | -------- | --------- | -------- |
| Engine and model execution | 14,043    | 876      | 64,952    | 52.9s    |
| Triton kernels             | 3,028     | 500      | 0         | 17.3s    |
| Attention (Full & SWA)     | 1,189     | 213      | 0         | 15.8s    |
| Linear                     | 387       | 45       | 0         | 0.4s     |
| Normalization              | 665       | 99       | 0         | 0.5s     |
| Activation & others        | 787       | 143      | 0         | 0.6s     |
| Kernel verifier            | 17,182    | 0        | 0         | -        |

**Engine specification breakdown:** Abstract specification: 168; runtime contracts: 708 LoC.

## 7. Discussion

**Determinism and functional correctness.** A consistently incorrect implementation can still be deterministic. As an extreme example, an engine that always returns all-zero logits and token ID zero produces identical outputs across executions while failing to implement the intended model. Vosti’s verification establishes determinism but not functional correctness. Our guarantee also fixes the model and value-relevant deployment configuration. It does not establish bitwise agreement across numerical dtypes, kernel configurations, compiler versions, or hardware platforms.

**Cross-kernel relational verification.** Fixing kernel and launch choices simplifies verification, but a single implementation may be suboptimal across workload regimes. DeepSeek-V4 uses two decoding-attention kernels: one assigns a single SM per sequence for full waves, while the other uses multiple SMs to reduce latency in partially filled waves. Both preserve the same accumulation order for bitwise identity (DeepSeek-AI et al., 2026). Extending our relational analysis to verify bitwise equivalence across distinct kernels could enable workload-dependent dispatch while preserving deterministic outputs.

**Additional model architectures.** Linear-attention architectures such as Gated DeltaNet summarize token history in a recurrent state (Yang et al., 2025). Supporting them would require extending our cache invariant to associate retained states with token prefixes and establishing bitwise agreement across chunked prefill and recurrent decode, whose mathematically equivalent formulations may group floating-point operations differently. Mixture-of-experts (MoE) models introduce data-dependent routing and token regrouping; expert-capacity limits in some designs can also make computation depend on co-batched tokens (Fedus et al., 2022). Extending Vosti to MoE would require batch-independent routing policies, invariants preserving token identity through regrouping, and relational contracts for expert computation and output accumulation.

**Multi-GPU inference.** Vosti currently supports single-GPU execution. Extending determinism to parallel inference introduces both numerical and distributed-state obligations. Tensor parallelism requires preserving value-relevant accumulation order across local kernels and collective reductions, while pipeline execution and distributed KV storage require tracking request and token provenance across devices. Our approach could extend through relational contracts for distributed operations and invariants for communication and state ownership. An initial target is determinism within a fixed parallel configuration; bitwise agreement across GPU counts or partitionings requires additional constraints (Zhang et al., 2026b).

## 8. Related Work

**Deterministic LLM inference.** Thinking Machines Lab introduced batch-invariant kernels, and vLLM, SGLang, and DeepSeek have brought related modes into production inference stacks (He and Thinking Machines Lab, 2025; The SGLang Team, 2025; vLLM and TorchTitan Teams, 2025; The vLLM Team, 2026; DeepSeek-AI et al., 2026). Yuan et al. empirically characterize numerical variation across batch sizes, GPU types, and parallel configurations (Yuan et al., 2025), while Zhang et al. study invariance across tensor-parallel sizes  (Zhang et al., 2026b). These efforts control numerical variation through kernel design and empirical validation. Vosti combines engine invariants with relational kernel contracts to establish per-request determinism across batching, chunking, prefill–decode transitions, and cache reuse under its stated assumptions.

LLM-42 (Gond et al., 2026) uses fixed-shape verification and rollback to recover deterministic decoding. MarginGate (Chu et al., 2026) selectively verifies low-margin steps and repairs the current KV column, with thresholds calibrated for sequence-level agreement. Vosti verifies the implementation ahead of execution, avoiding per-request replay.

**Reproducible floating-point computation.** The HPC community has developed bitwise-reproducible reductions whose results are independent of data partitioning or summation order (Demmel and Nguyen, 2013). Vosti targets a fixed deployment, preserving each position’s logical inputs and value-relevant operation sequence across execution variations. This requires engine invariants alongside kernel-level guarantees.

**KV-cache sharing security.** HijackKV (Zhang et al., 2026c) shows that position-independent reuse can carry attacker-controlled context into another request through cached KV values. This motivates tracking the full causal prefix, as captured by Vosti’s cache-provenance invariant. PromptPeek (Wu et al., 2025) reconstructs other users’ prompts through serving-order side channels induced by shared prefix caches. Vosti constrains output values across cache reuse; confidentiality of timing and serving order remains outside its guarantee.

**GPU kernel verification.** GPUVerify proves race freedom and barrier safety for CUDA and OpenCL kernels (Betts et al., 2012). Volta checks optimized ML kernels against reference implementations at the PTX level using real-number arithmetic (Driscoll et al., 2026), and ProofWright verifies memory, thread, and functional properties of generated CUDA kernels (Chatterjee et al., 2025). Product programs reduce relational verification to verification of a combined program (Barthe et al., 2011). Vosti relates two invocations of the same Triton kernel with different packed-row indices, query lengths, and physical page tables. Its tile-level analysis aligns the selected computations and establishes equal dependencies. Like translation validation (Pnueli et al., 1998) and Alive2 (Lopes et al., 2021), it checks concrete programs’ relational obligations; our translator, cross-language bridge, and compiler remain trusted.

## 9. Conclusion

We presented Vosti, an LLM inference system designed and verified against a system-level specification of determinism. For a fixed model and deployment, its proof combines engine invariants checked in Verus with relational Triton kernel contracts. The engine preserves each position’s logical inputs across scheduling and KV-cache reuse, while the kernel verifier establishes equal selected outputs by aligning value-relevant operations and their dependencies. Together, they establish per-request bitwise determinism under the stated assumptions and trusted computing base.

Vosti passes all 5,488 bitwise comparisons across seven Llama and Gemma models. On the evaluated decode-heavy serving workload, it completes sessions $1.14$–$2.20\times$ faster than vLLM’s batch-invariant modes, while remaining slower than the default configurations and SGLang’s deterministic modes. These results demonstrate how engine invariants and relational kernel verification can support deterministic inference with practical performance. Vosti’s source code is publicly available at `https://github.com/QDelta/Vosti`.

###### Acknowledgements.

This work was supported in part by National Science Foundation grants CNS-2625580, CNS-2238665, CNS-2402696, and OAC-2503010, as well as by gifts from Amazon, Google, and Meta. This research was also supported by the National Science Foundation through the ACCESS program and AWS through the CloudBank project, which is supported by National Science Foundation grant 1925001.

## References

- Agrawal et al. (2024) Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav Gulavani, Alexey Tumanov, and Ramachandran Ramjee. 2024. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. In _Symposium on Operating Systems Design and Implementation (OSDI)_. 117–134. `https://www.usenix.org/conference/osdi24/presentation/agrawal`
- Anthropic (2025) Anthropic. 2025. Prompt caching with Claude. `https://claude.com/blog/prompt-caching`.
- Barthe et al. (2011) Gilles Barthe, Juan Manuel Crespo, and César Kunz. 2011. Relational Verification Using Product Programs. In _International Symposium on Formal Methods (FM)_. 200–214. doi:10.1007/978-3-642-21437-0_17
- Betts et al. (2012) Adam Betts, Nathan Chong, Alastair Donaldson, Shaz Qadeer, and Paul Thomson. 2012. GPUVerify: a verifier for GPU kernels. In _ACM SIGPLAN Conference on Object-Oriented Programming, Systems, Languages, and Applications (OOPSLA)_. 113–132. doi:10.1145/2384616.2384625
- Chatterjee et al. (2025) Bodhisatwa Chatterjee, Drew Zagieboylo, Sana Damani, Siva Hari, and Christos Kozyrakis. 2025. ProofWright: Towards Agentic Formal Verification of CUDA. arXiv:2511.12294 [cs.SE] `https://arxiv.org/abs/2511.12294`
- Chen et al. (2023) Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating Large Language Model Decoding with Speculative Sampling. arXiv:2302.01318 [cs.CL] `https://arxiv.org/abs/2302.01318`
- Chu et al. (2026) Kexin Chu, Yang Zhou, and Wei Zhang. 2026. MarginGate: Sparse Margin-Triggered Verification for Batch-Invariant LLM Inference. arXiv:2605.30218 [cs.LG] `https://arxiv.org/abs/2605.30218`
- Cousot and Cousot (1977) Patrick Cousot and Radhia Cousot. 1977. Abstract interpretation: a unified lattice model for static analysis of programs by construction or approximation of fixpoints. In _ACM SIGPLAN-SIGACT Symposium on Principles of Programming Languages (POPL)_. 238–252. doi:10.1145/512950.512973
- Dao et al. (2022) Tri Dao, Dan Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. In _Conference on Neural Information Processing Systems (NeurIPS)_. 16344–16359. doi:10.52202/068431-1189
- de Moura and Bjørner (2008) Leonardo de Moura and Nikolaj Bjørner. 2008. Z3: An Efficient SMT Solver. In _International Conference on Tools and Algorithms for the Construction and Analysis of Systems (TACAS)_. 337–340. doi:10.1007/978-3-540-78800-3_24
- DeepSeek-AI et al. (2026) DeepSeek-AI et al. 2026. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. arXiv:2606.19348 [cs.CL] `https://arxiv.org/abs/2606.19348`
- Demmel and Nguyen (2013) James Demmel and Hong Diep Nguyen. 2013. Fast Reproducible Floating-Point Summation. In _IEEE Symposium on Computer Arithmetic (ARITH)_. 163–172. doi:10.1109/ARITH.2013.9
- Driscoll et al. (2026) Benjamin Driscoll, Kshitij Dubey, Anjiang Wei, Neeraj Kayal, Rahul Sharma, and Alex Aiken. 2026. Equivalence Checking of ML GPU Kernels. In _ACM SIGPLAN Conference on Object-Oriented Programming, Systems, Languages, and Applications (OOPSLA)_. `https://arxiv.org/abs/2511.12638` To appear.
- Fedus et al. (2022) William Fedus, Barret Zoph, and Noam Shazeer. 2022. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. _Journal of Machine Learning Research_ 23, 120 (2022), 1–39. `https://jmlr.org/papers/v23/21-0998.html`
- Gond et al. (2026) Raja Gond, Aditya K Kamath, Ramachandran Ramjee, and Ashish Panwar. 2026. LLM-42: Enabling Determinism in LLM Inference with Verified Speculation. In _ACM Symposium on Operating Systems Principles (SOSP)_. `https://www.microsoft.com/en-us/research/publication/llm-42-enabling-determinism-in-llm-inference-with-verified-speculation/` To appear.
- He and Thinking Machines Lab (2025) Horace He and Thinking Machines Lab. 2025. Defeating Nondeterminism in LLM Inference. `https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/`. doi:10.64434/tml.20250910
- Kwon et al. (2023) Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient Memory Management for Large Language Model Serving with PagedAttention. In _ACM Symposium on Operating Systems Principles (SOSP)_. 611–626. doi:10.1145/3600006.3613165
- Lattuada et al. (2024) Andrea Lattuada, Travis Hance, Jay Bosamiya, Matthias Brun, Chanhee Cho, Hayley LeBlanc, Pranav Srinivasan, Reto Achermann, Tej Chajed, Chris Hawblitzel, Jon Howell, Jacob R. Lorch, Oded Padon, and Bryan Parno. 2024. Verus: A Practical Foundation for Systems Verification. In _ACM Symposium on Operating Systems Principles (SOSP)_. 438–454. doi:10.1145/3694715.3695952
- Leviathan et al. (2023) Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast Inference from Transformers via Speculative Decoding. In _International Conference on Machine Learning (ICML)_. 19274–19286. `https://proceedings.mlr.press/v202/leviathan23a.html`
- Lopes et al. (2021) Nuno P. Lopes, Juneyoung Lee, Chung-Kil Hur, Zhengyang Liu, and John Regehr. 2021. Alive2: bounded translation validation for LLVM. In _ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)_. 65–79. doi:10.1145/3453483.3454030
- Pnueli et al. (1998) Amir Pnueli, Michael Siegel, and Eli Singerman. 1998. Translation Validation. In _International Conference on Tools and Algorithms for the Construction and Analysis of Systems (TACAS)_. 151–166. doi:10.1007/BFb0054170
- Shah et al. (2024) Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao. 2024. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision. In _Conference on Neural Information Processing Systems (NeurIPS)_. 68658–68685. doi:10.52202/079017-2193
- Shihipar (2026) Thariq Shihipar. 2026. Lessons from building Claude Code: Prompt caching is everything. `https://claude.com/blog/lessons-from-building-claude-code-prompt-caching-is-everything`.
- The SGLang Team (2025) The SGLang Team. 2025. Towards Deterministic Inference in SGLang and Reproducible RL Training. `https://www.lmsys.org/blog/2025-09-22-sglang-deterministic/`.
- The vLLM Team (2026) The vLLM Team. 2026. Batch Invariance. `https://docs.vllm.ai/en/latest/features/batch_invariance/`. Accessed on 2026-09-08.
- Tillet et al. (2019) Philippe Tillet, H. T. Kung, and David Cox. 2019. Triton: an intermediate language and compiler for tiled neural network computations. In _ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL)_. 10–19. doi:10.1145/3315508.3329973
- vLLM and TorchTitan Teams (2025) vLLM and TorchTitan Teams. 2025. No More Train-Inference Mismatch: Bitwise Consistent On-Policy Reinforcement Learning with vLLM and TorchTitan. `https://vllm.ai/blog/2025-11-10-bitwise-consistent-train-inference`.
- Wu et al. (2025) Guanlong Wu, Zheng Zhang, Yao Zhang, Weili Wang, Jianyu Niu, Ye Wu, and Yinqian Zhang. 2025. I Know What You Asked: Prompt Leakage via KV-Cache Sharing in Multi-Tenant LLM Serving. In _Network and Distributed System Security Symposium (NDSS)_. doi:10.14722/ndss.2025.241772
- Yang et al. (2025) Songlin Yang, Jan Kautz, and Ali Hatamizadeh. 2025. Gated Delta Networks: Improving Mamba2 with Delta Rule. In _International Conference on Learning Representations (ICLR)_. `https://proceedings.iclr.cc/paper_files/paper/2025/hash/4904fad153f6434a7bcf04465d4be2cc-Abstract-Conference.html`
- Yu et al. (2022) Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. 2022. Orca: A Distributed Serving System for Transformer-Based Generative Models. In _Symposium on Operating Systems Design and Implementation (OSDI)_. 521–538. `https://www.usenix.org/conference/osdi22/presentation/yu`
- Yuan et al. (2025) Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. 2025. Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference. In _Conference on Neural Information Processing Systems (NeurIPS)_. 169819–169851. doi:10.52202/085713-5653
- Yuan et al. (2026) Yichao Yuan, Ankita Nayak, Souvik Kundu, and Nishil Talati. 2026. Agentic AI Workload Characteristics. arXiv:2605.26297 [cs.DC] `https://arxiv.org/abs/2605.26297`
- Zhang et al. (2026a) Ranran Haoran Zhang, Soumik Dey, Ashirbad Mishra, Hansi Wu, Binbin Li, and Rui Zhang. 2026a. Correctness Forensics for Batch Speculative Decoding: Diagnosing the Ragged Tensor Problem. In _Findings of the Association for Computational Linguistics: EMNLP_. `https://arxiv.org/abs/2510.22876` To appear.
- Zhang et al. (2026c) Yichi Zhang, Zhiqi Wang, Huan Zhang, and Yuchen Yang. 2026c. HijackKV: New Threat in Position-Independent KV Cache Reuse. In _USENIX Security Symposium_. `https://www.usenix.org/conference/usenixsecurity26/presentation/zhang-yichi`
- Zhang et al. (2026b) Ziyang Zhang, Xinheng Ding, Jiayi Yuan, Rixin Liu, Huizi Mao, Jiarong Xing, and Zirui Liu. 2026b. Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch. In _International Conference on Machine Learning (ICML)_. `https://openreview.net/forum?id=5eZmlUyFpl`
- Zhao et al. (2025) Chenggang Zhao, Zhean Xu, Liang Zhao, Jiashi Li, Chenhao Xu, Anyi Xu, Shengyu Liu, Kexing Zhou, and Kuai Yu. 2025. DeepGEMM: Clean and Efficient BLAS Kernel Library on GPU. `https://github.com/deepseek-ai/DeepGEMM`.
- Zheng et al. (2024) Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. 2024. SGLang: Efficient Execution of Structured Language Model Programs. In _Conference on Neural Information Processing Systems (NeurIPS)_. 62557–62583. doi:10.52202/079017-2000

## Appendix A Verifying Paged Attention

We expand §5.3 using a mathematical presentation of the attention tile IR.

### A.1. Properties and Logical Inputs

Fix the element types, head geometry, scale, page size $P$, and tile sizes $B_{M},B_{N}$, with $B_{N}\mid P$. Consider one query head of dimension $d$ and its KV head. Invocation $X$ has query/key lengths $0<s_{X}\leq n_{X}$; query row $0\leq i_{X}<s_{X}$ represents position $p_{X}=n_{X}-s_{X}+i_{X}$.

Let $Q_{X},O_{X}$ denote queries and outputs. Logical cache matrices $K_{X},V_{X}$ use page table $\pi_{X}$: for key position $j$,

$$
K_{X}[j,:]=K_{X}^{\mathrm{phys}}[\pi_{X}(\lfloor j/P\rfloor),j\bmod P,:],
$$

and similarly for $V_{X}$. The engine supplies valid lengths and layouts; physical addresses may differ.

_Batch invariance_ relates a packed request to its singleton run with equal queries and logical cache. A second contract requires equal output rows at the same logical token position across singleton runs with different query/key lengths and row indices. Writing $\equiv_{b}$ for bitwise equality, this contract requires

$$
\begin{gathered}p_{L}=p_{R}=p,\qquad Q_{L}[i_{L},:]\equiv_{b}Q_{R}[i_{R},:],\\
K_{L}[0:p+1,:]\equiv_{b}K_{R}[0:p+1,:],\\
V_{L}[0:p+1,:]\equiv_{b}V_{R}[0:p+1,:]\\
\Longrightarrow\quad O_{L}[i_{L},:]\equiv_{b}O_{R}[i_{R},:].\end{gathered}
$$

This implication uses the assumptions below; concrete annotations conservatively require equality of whole pages intersecting the prefix. The two properties together relate packed prefill to decode.

### A.2. A Simplified Tile IR

Omitting $X$, the selected query tile starts at $a=B_{M}\lfloor i/B_{M}\rfloor$. Its $B_{M}\times d$ query matrix $Q_{t}$ processes key tiles $t=0,\ldots,N-1$, where

$$
N=\left\lceil\frac{n-s+\min(s,a+B_{M})}{B_{N}}\right\rceil.
$$

Page lookups supply $B_{N}\times d$ tiles $K_{t},V_{t}$, with zero-padded out-of-range loads. For lanes $0\leq r<B_{M}$, $0\leq b<B_{N}$, and $j=tB_{N}+b$, the mask is

$$
M_{t}[r,b]=(a+r<s)\land(j<n)\land(j\leq n-s+a+r).
$$

Following FlashAttention’s tiled online-softmax computation (Dao et al., 2022), the FP32 state holds row maxima $m$, normalization sums $z$, and weighted values $U$, of shapes $B_{M}$, $B_{M}$, and $B_{M}\times d$, initialized to $(-\infty,0,0)$. With shared base-two scale $c$, each iteration proceeds as follows. Operations retain fixed floating-point types, parameters, and value-relevant order; reductions run over key lanes and row scalars broadcast over columns.

$$
G \leftarrow\operatorname{dot}(Q_{t},K_{t}^{\mathsf{T}})\,c,
$$

$$
\widehat{G} \leftarrow\operatorname{select}(M_{t},G,-\infty),
$$

$$
h \leftarrow\operatorname{any}_{b}M_{t},
$$

$$
\widehat{m} \leftarrow\max(m,\operatorname{max}_{b}\widehat{G}),
$$

$$
\alpha \leftarrow\operatorname{exp}_{2}(m-\widehat{m}),
$$

$$
A \leftarrow\operatorname{select}(M_{t},\operatorname{exp}_{2}(G-\widehat{m}),0),
$$

$$
\widehat{z} \leftarrow z\alpha+\operatorname{sum}_{b}A,
$$

$$
\widehat{U} \leftarrow\operatorname{dot}(\operatorname{cast}_{V}(A),V_{t},U\alpha),
$$

$$
(m,z,U) \leftarrow\operatorname{select}(h,(\widehat{m},\widehat{z},\widehat{U}),(m,z,U)).
$$

Here $\operatorname{dot}$ is the fixed tile product, its optional third operand is an accumulator, and $\operatorname{select}$ chooses componentwise. The weights are cast to the cache element type before the second dot; the normalization sum uses the uncast weights. The stored output is

$$
O_{t}=\operatorname{cast}_{O}\!\left(U\operatorname{select}(z>0,1/z,0)\right).
$$

Here $\operatorname{cast}_{O}$ converts to the output element type. We omit the auxiliary log-sum-exp output from this selected-row contract.

### A.3. Forward Value Analysis

The analysis tracks index predicates for known zero, one, negative-infinity, and Boolean values, plus provenance identifying unchanged incoming state. Unclassified cells remain unknown. Masking and selection give

$$
\neg M_{t}[r,b] \Longrightarrow\widehat{G}[r,b]=-\infty,
$$

$$
\neg M_{t}[r,b] \Longrightarrow A[r,b]=0,
$$

$$
(\forall b,\neg M_{t}[r,b]) \Longrightarrow h[r]=\mathsf{false}.
$$

The false selection arm establishes zero weights, preserved by the cast. When $h[r]$ is false, the final selection copies the incoming state bit for bit, including when unused candidate intermediates contain exceptional values.

### A.4. Backward Regional Dependencies

Backward analysis starts from the selected output’s $U$ and $z$ rows. For $r_{X}=i_{X}-a_{X}$, define the visible key lanes

$$
J_{t}^{X}=\{b\mid 0\leq b<B_{N}\ \land\ M_{t}^{X}[r_{X},b]\}.
$$

Omitting $X$ again, the masked maximum and weights require scores only on $J_{t}$. The dot rule maps these dependencies to $Q_{t}[r,:]$ and $K_{t}[J_{t},:]$, preserving the full head-dimension reduction and its order.

Zero weights outside $J_{t}$ restrict dependencies to $V_{t}[J_{t},:]$. This assumes finite entries in the loaded $V_{t}$, including masked lanes, and the trusted masked-dot rule’s bit-level treatment of zero products and accumulation. Finiteness is not checked at runtime. The rule removes equality obligations on masked values while retaining every executed lane.

The verifier checks the raw query–key product and state update separately, aligning operators, operand order, and shared scalars. Z3 checks region and scalar obligations. Equal incoming state, selected queries, visible KV, and masks then give equal selected next state.

### A.5. Relational Alignment and Composition

For full attention with corresponding queries at $p$, both runs visit the first $C=\lceil(p+1)/B_{N}\rceil$ tiles in order. Their selected lanes $r_{L},r_{R}$ satisfy, for $0\leq t<C$ and $0\leq b<B_{N}$,

$$
M_{t}^{L}[r_{L},b]=M_{t}^{R}[r_{R},b]=(tB_{N}+b\leq p).
$$

Since $p<n_{L},n_{R}$, both masks agree despite different lengths and padding. Page mappings supply the required logical KV equalities.

Extra tiles for later queries have $t\geq C$ and all-false selected masks, hence preserve selected state exactly. This gives control-flow correspondence up to identity steps: induction over paired updates establishes equal state, extra iterations preserve it, and common normalization gives equal outputs.

Sliding-window attention adds $j>p-w$ for shared window size $w>0$. The implemented traversal starts at

$$
L_{X}=\left\lfloor\frac{\max(0,n_{X}-s_{X}+a_{X}-w+1)}{B_{N}}\right\rfloor
$$

and ends at $N_{X}-1$. Both runs include all tiles intersecting the selected window, from $\lfloor\max(0,p-w+1)/B_{N}\rfloor$ through $C-1$, in order. Any extra leading or trailing tiles have all-false selected masks and preserve state exactly. Thus the same alignment argument applies even when the loop starts differ. The contract retains full-prefix equality and supplies no cache-eviction guarantee.

Z3 checks the region, mask, and loop-geometry obligations. Lifting these checks to bitwise value equality and composing the iteration argument rely on the trusted verifier reasoning and operation rules in §5.3, together with the compiler/GPU assumptions. Tests support those assumptions on our configurations; input-dependent finiteness remains an explicit premise.
