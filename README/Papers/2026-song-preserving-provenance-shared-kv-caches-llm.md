# Preserving Provenance in Shared KV Caches for LLM Serving

> **Paper metadata**
>
> - **Authors:** Wei Song, Yuxin Cao, Xi Zheng, Leo Zhang, Xiao Cheng
> - **Published:** 2026-09-30
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2609.38706v1`
> - **Source URL:** https://arxiv.org/abs/2609.38706v1
> - **Edition:** arxiv:2609.38706v1
> - **Ingest source:** `README/Papers/pdfs/2026-song-preserving-provenance-shared-kv-caches-llm.pdf`
> - **PDF SHA-256:** `0486e991d4bbd33beaf7fb94d8059e8c4fa1b7e16cda3169239b35079b9bd738`
> - **HTML SHA-256:** `f838bf8b3670020d8d85b0e24f9453ba49201de289d1a65561f857a4401b64ad`
> - **Evidence Digest:** `412cf8bf7136dc362b85a60572b1f515ca51117c0845ebdf74c3aae2404aabd4`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [MemServe: Flexible Mem Pool for Building Disaggregated LLM Serving with Caching](./memserve-flexible-mem-pool-for-building-disaggregated-llm-serving-with-caching.md) — cited in references (arXiv:2406.17565)
- **Papers:** [Inference without Interference: Disaggregate LLM Inference for Mixed Downstream Workloads](./inference-without-interference-disaggregate-llm-inference-for-mixed-downstream.md) — cited in references (arXiv:2401.11181)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract.

Production LLM serving stacks combine an inference engine’s local prefix cache with a shared KV-cache tier for fleet-wide reuse. The local cache distinguishes requests by adapter, weight configuration and sharing domain, but the shared tier may key entries only by token content and coarse model metadata. This boundary erases provenance and lets identical tokens under incompatible computational or sharing contexts collide. We call this composition gap _provenance-blind reuse_ and present its first systematic study. A source audit of three vLLM connectors confirms the structural omission, while runtime experiments reproduce it across vLLM and two SGLang releases, 12 models from 7 families (0.5 B–32 B), and over 160 configurations. Cross-adapter collisions reduce accuracy from 0.94 to 0.64, incompatible KV representations reduce reasoning accuracy to zero, and salt omission enables 93% prompt identification from timing. We formalize the missing guarantee as the _KV provenance contract_: for a declared dimension registry, shared keys must be injective over computational and sharing provenance, with identities stable across workers. Any dimension with a stable identity can therefore be added without connector-specific key logic. A canonical descriptor binds per-request and per-worker provenance into lookup and store keys, while a differential checker detects dimensions that change KV state without changing the key. Implemented in vLLM and SGLang 0.5.20 across three cache paths, provenance binding eliminates unsafe reuse while preserving legitimate sharing. Hit-path latency changes remain within 0.34 ms and below run-to-run variation; retention grows with provenance diversity.

## 1. Introduction

Figure 1. Cross-adapter provenance-blind reuse on vLLM. Because the shared key omits adapter identity, a request under $B$ retrieves KV state produced under $A$ and decodes with $B$’s weights over $A$’s prefix representation.

Modern LLM serving systems increasingly rely on two cooperating layers of KV-cache reuse. An inference engine such as vLLM (Kwon et al., 2023) or SGLang (Zheng et al., 2024a) manages a local prefix cache and distinguishes requests by their serving context, including adapter identity, weight configuration and, where supported, a sharing-domain salt. A shared tier such as LMCache (Cheng et al., 2025) or Mooncake (Qin et al., 2025) serves computed KV state to any worker whose request maps to the same key, enabling fleet-wide prefix reuse. Each layer is correct in isolation, but their composition is safe only if the shared key preserves every engine-level distinction that affects the cached state or permission to share it. As we show, this condition is routinely violated because context tracked locally by the engine is lost at the engine–connector boundary.

Figure 1 illustrates the failure concretely. Two workers serve the same base model with different LoRA adapters (Hu et al., 2021), $A$ and $B$, while sharing an external KV tier. The first worker computes KV state for a prompt under adapter $A$ and stores it under a key derived from the prompt tokens. When the same prompt later arrives at the second worker under adapter $B$, the shared tier matches on the token-derived key and returns the state that $A$ produced. The second worker therefore decodes with $B$’s weights over a prefix representation computed under $A$, producing output that silently depends on an adapter the request did not select. No error is raised and no adversary is needed. The engine’s local cache would have kept the two adapters separate. The failure arises solely from composing that local isolation with a shared key that omits adapter identity, which the engine alone holds.

The root cause generalizes beyond adapters. The engine and the shared-cache connector derive their keys under different notions of equivalence: the engine distinguishes two identical token sequences whenever their request contexts produce different KV state or prohibit sharing, whereas the connector treats them as equivalent based on tokens and coarse model metadata alone. Equality of shared keys thus implies neither computational equivalence nor permission to reuse. We call this gap _provenance-blind reuse_. While adapter-related key conflicts have surfaced individually as engineering issues (LMCache contributors, 2026; vLLM contributors, 2024), our work unifies them with failures involving weight precision, weight version, KV representation format, and sharing domains as instances of a single missing interface contract at the engine–connector boundary.

We conduct a systematic study of this failure across two inference engines, multiple connector implementations, and a wide range of model configurations. A source-level audit of three independently implemented shared-cache connectors for vLLM (LMCache, the filesystem connector, and the Mooncake integration) confirms that the key omission is structural. All three derive keys the same way, a consequence of content addressing rather than a per-connector defect. Runtime experiments reproduce the failure through vLLM’s LMCache and filesystem paths and SGLang’s HiCache path across two releases, spanning 12 models from 7 families (0.5 B–32 B) and more than 160 configurations. The exact omitted dimensions vary by stack and release, but the pattern is consistent: the shared tier never receives the full provenance needed to decide whether cached state is safely reusable.

We organize the missing provenance into two classes with distinct failure modes. _Computational provenance_, such as adapter identity, weight precision, weight version and KV representation, determines whether cached state is _valid_ for the requester; its omission can cause the shared tier to serve or load incompatible state. _Sharing provenance_, represented by the tenant salt, determines whether otherwise compatible requests are _permitted_ to share; its omission defeats engine-level tenant isolation. The consequences vary: cross-adapter reuse reduces accuracy from 0.94 to 0.64 without an adversary, while incompatible KV representations reduce reasoning accuracy from 0.94 to zero. Weight-version harm is model- and task-dependent, whereas weight-precision reuse alters outputs without a statistically significant accuracy loss in the workloads tested. Salt omission lets a remote observer identify a victim’s prompt with 93% accuracy from timing alone. Routing locality and prefix diversity affect how often workers reach the shared tier but do not remove the flaw.

The most direct repair is to include the missing dimensions in the shared key. However, two fundamental constraints make such a naive approach silently break reuse or leave the gap open. First, process-local identifiers are not provenance identities. Two workers may assign different integer handles to the same LoRA adapter, so binding the raw handle would partition state that should be shared. Second, key derivation occurs at execution sites with asymmetric metadata. In vLLM, for example, the scheduler that looks up the store knows the request’s adapter and sharing domain, while the worker that writes the state may not. Injecting provenance at only one site therefore causes the two paths to derive different keys.

To address both constraints, we propose the _KV provenance contract_, an interface specification parametric over a declared dimension registry at the engine–connector boundary. It requires configurations that produce different KV state to derive different shared keys (computational invariant), and configurations not permitted to share to do likewise (permission invariant). Both invariants require provenance identities to remain stable across workers and consistent between lookup and store paths. Extensibility follows structurally from the parametric design: any dimension with an injective, cross-worker-stable identity extends the contract without changing connector-specific key logic. We realize the contract with a canonically encoded provenance descriptor spanning two lifetimes. Per-request fields carry the adapter identity and salt through the request record to both access paths, while per-worker fields capture weight precision, version and KV format at startup. Each cache path’s native key derivation consumes this descriptor. A differential checker holds token content fixed and reports any declared dimension that changes KV state without changing the derived key. We implement provenance binding in vLLM and SGLang 0.5.20 across LMCache, vLLM’s filesystem connector and SGLang HiCache, eliminating cross-provenance reuse while fully preserving same-provenance sharing. Across both engines, observed hit-path latency changes are at most 0.34 ms and smaller than run-to-run variation, so no hit-path latency penalty is resolvable at our measurement scale; retention grows with provenance diversity on the file-backed store that each engine uses.

In summary, this paper makes three contributions:

- •

**First systematic identification of provenance-blind reuse.** We present the first analysis of the composition gap between an LLM engine’s local cache and a shared KV-cache tier. We show that adapter, weight-precision, weight-version, KV-representation, and sharing-domain conflicts, previously reported as isolated bugs, are instances of a single missing interface contract at the engine–connector boundary. A source-level audit covers three independently implemented connectors for vLLM, and runtime experiments confirm the failure across two engines (vLLM and SGLang), two SGLang releases, 12 models from 7 families (0.5 B–32 B), and more than 160 configurations.

- •

**The KV provenance contract.** We formalize the _KV provenance contract_, a registry-parametric interface specifying when two requests may safely share cached state. It distinguishes computational from sharing provenance and requires each dimension affecting KV state or sharing permission to carry a stable, cross-worker identity. Extensibility is a formal property of the design: any new stable-identity dimension extends the contract without changing connector-specific key logic. We instantiate the contract for five dimensions: adapter, precision, version, KV format and tenant salt. A per-dimension differential omission test falsifies the contract under declared configuration changes, making omitted bindings directly testable.

- •

**Cross-engine implementation of the KV provenance contract.** We implement the contract as provenance binding in vLLM and SGLang 0.5.20 across three cache paths (LMCache, vLLM’s filesystem connector, and SGLang HiCache). Across all paths it eliminates cross-provenance reuse while preserving same-provenance sharing, with no resolvable hit-path latency penalty at our measurement scale and storage cost linear in provenance diversity.

## 2. Background and Threat Model

### 2.1. Local and Shared KV Caching

During prefill, an autoregressive transformer computes key and value projections for every prompt token at every model layer. Subsequent decoding attends to these projections rather than recomputing the prompt. We call their collection the request’s _KV state_. KV state consumes substantial serving memory, and producing it accounts for much of the time to first token, so requests sharing a token prefix can avoid redundant prefill by reusing the state. A _local prefix cache_ retains that state within one inference worker and indexes it by the shared prefix: vLLM (Kwon et al., 2023) hashes fixed-size token blocks, while SGLang (Zheng et al., 2024a) organizes prefixes in a radix tree. Because the cached state remains local to the worker, only requests routed to that worker can reuse it.

A _shared KV-cache tier_ extends this reuse across workers by placing cached state in process-external storage. Systems such as LMCache (Cheng et al., 2025) and Mooncake (Qin et al., 2025), vLLM’s filesystem connector, and SGLang HiCache expose such storage through a connector at the engine boundary. On a local miss, the connector derives a shared key from the prefix and available metadata and queries the external store; a hit loads the cached tensors and skips the corresponding prefill work, while a miss computes and writes new state. Because the store outlives individual workers, state written by one remains available to another across scheduling and deployment changes. The connector’s shared key (not the engine’s local-cache key) therefore determines which requests are treated as equivalent at fleet scope.

### 2.2. Serving Configurations and Isolation

Safe KV reuse requires computational compatibility and permission to share. _Computational provenance_ determines validity for the requesting configuration, while _sharing provenance_ determines whether reuse is allowed.

#### 2.2.1. Computational configuration

We study four dimensions, each of which can change the KV state that is produced for an identical token prefix.

**Adapter identity.**  A LoRA adapter (Hu et al., 2021) applies learned low-rank updates to a base model’s weights. Because the key and value projections depend on the active weights, the same token prefix can produce different KV state under different adapters. Multi-adapter systems such as S-LoRA (Sheng et al., 2024) and Punica (Chen et al., 2024) multiplex adapters for different tasks or tenants over one base model, so the adapter, and hence the KV state, can vary between requests on the same worker.

**Weight precision.**  Post-training quantization (Frantar et al., 2023; Lin et al., 2024; Xiao et al., 2023) reduces model-memory and compute costs by representing or executing the weights at lower precision. A serving fleet may therefore run unquantized, `fp8` or lower-bit replicas of the same logical model. These replicas can produce numerically different key and value projections even when the KV cache itself uses the same element type. Weight precision is normally fixed for a worker’s lifetime.

**Weight version.**  Model updates replace a checkpoint behind a stable model name. During a rolling update, workers running the old and new checkpoints may coexist and access the same shared cache. Even when the checkpoints have the same architecture and tensor shapes, their parameters can produce different KV state for an identical prefix. Weight version is fixed for the lifetime of a worker, and it changes only across deployment events.

**KV representation.**  The stored tensors also have a worker-level representation. An engine may allocate its KV pool with different element types, such as `bfloat16` or `float16`, or apply a KV-specific format such as `fp8`. Unlike weight precision, which affects the projections themselves, the KV representation governs how computed state is stored and loaded. State written under one representation cannot be assumed compatible with a worker using another: its values may be misinterpreted or the load may fail. The effective representation is fixed when a worker initializes its KV pool.

#### 2.2.2. Sharing permission

Computational compatibility alone does not make reuse permissible.

**Sharing-domain salt.**  vLLM accepts a per-request `cache_salt` and incorporates it into the first block hash of its local prefix cache, documenting this mechanism as a defense against prefix-cache timing attacks (CVE-2025-46570) (vLLM contributors, 2025). Requests with different salts occupy separate sharing domains and must not reuse one another’s state, even when their tokens and computational configurations match. The salt changes not the computed KV state but whether another request may observe or reuse it; like the adapter, it can vary per request within one worker.

Adapter identity and sharing domain are _request-level_, whereas weight precision, weight version and KV representation are _worker-level_. The engine can know all five dimensions, but a shared-cache connector can bind only the provenance it receives. Because local-cache handling varies across engines and releases, local isolation does not imply that an external tier preserves the same distinctions. The interface contract of §5 is shaped by this separation, and it binds the two levels through separate digests.

### 2.3. Deployment and Threat Model

We study two consequences of the same interface failure: integrity or liveness failures under ordinary operation, and confidentiality leakage across isolated request domains.

**Integrity and liveness setting (no adversary).**  Clients issue well-formed requests to a serving fleet whose workers share an external KV tier but differ in a dimension omitted from its key: adapter identity, weight precision, weight version or KV representation. Such heterogeneity arises in multi-adapter serving, mixed-precision deployment, rolling model updates and workers configured with different KV formats. A request may then retrieve state produced under a configuration other than the one it selected. Depending on the dimension, the foreign state can perturb the output, reduce task accuracy, or fail to load correctly. No malicious request is required. The failure follows from normal requests and valid worker configurations sharing one namespace.

**Confidentiality setting (cross-instance observer).**  A victim and an attacker issue requests to different engine instances that share the external KV tier. The victim supplies a sharing-domain salt intended to prevent other requests from probing its cached prefixes. The attacker does not know that salt and observes only the time to first token of its own requests. Given a set of candidate prompts, the attacker tests each candidate from another instance. A shared-tier hit can reveal that the victim previously cached the corresponding prefix. The goal is prompt identification within this candidate set, not arbitrary prompt reconstruction. Unlike prior prefix-cache timing attacks (Zheng et al., 2024b; Song et al., 2024; Wu et al., 2025), this setting requires no co-location with the victim and tests whether engine-local salt isolation survives composition with the shared tier.

## 3. Provenance-Blind Reuse

Safe KV reuse requires the shared key to preserve every distinction made locally by the engine. We formalize this requirement and define provenance-blind reuse as its violation, then audit three independently implemented vLLM shared-cache connectors, all of which derive keys alike and discard the same provenance at the engine–connector boundary, showing that the failure is structural.

### 3.1. Conditions for Safe KV Reuse

Reuse of KV state is safe when the state is _applicable_ to the requesting configuration and the request is _permitted_ to use it. Both conditions must be checkable from the shared key alone, because the store decides reuse without consulting the engine, and §5 states them as the contract’s invariants.

###### Definition 0 (Provenance-blind reuse).

Provenance-blind reuse occurs when two requests generate the same shared cache key because they have the same prompt tokens, even though they differ in configuration or sharing policy. As a result, one request may reuse the KV state produced for the other even when that reuse is invalid or not permitted.

This problem is not a bug in one connector. It arises because content-addressed caches deliberately hash only prompt tokens to reuse identical prefixes across workers. Information absent from the tokens, such as adapter identity, weight version or sharing policy, is therefore lost unless explicitly included in the shared key.

### 3.2. What Information Reaches the Shared Cache

We audited every content-addressed connector in a current vLLM and LMCache stack, covering the three common paths for cross-instance sharing: LMCache’s connector, vLLM’s built-in filesystem store (`SharedStorageConnector`) and its Mooncake integration. For each, we compare the engine’s context at KV computation with what the connector receives and the shared key contains. At KV computation, the engine holds the full context: token sequence, adapter identity, salt, and weights at the current precision and version. The connector receives only token identifiers, model name, tensor-parallel world size, worker rank and KV dtype. LMCache also accepts an optional tag, but only through a nonstandard request channel rather than the engine’s standard request record. None of the three receives the salt, adapter identity, weight precision distinct from KV dtype, or weight version.

### 3.3. How Current Connectors Lose Provenance

Each key reflects only the inputs received. LMCache combines a hash of the token identifiers with the model name, tensor-parallel width, worker rank and KV dtype; vLLM’s `SharedStorageConnector` uses their `md5`, whereas its Mooncake connector applies `blake2b` hash. These fields confine reuse within one nominal model configuration, while multimodal inputs remain safe because their content hashes enter the token identifiers upstream. All three omit adapter identity, weight precision distinct from KV dtype, weight version and tenant salt. KV-representation coverage differs by stack: LMCache already binds KV dtype, while the representation failures in §4.2 arise on SGLang, where the shared key omits both the element type and the dtype distinctions that our experiments cover.

The evidence rests on three source audits and two runtime verifications: LMCache and vLLM’s filesystem store also collide end to end, and Mooncake keys its chunks the same token-content way by source audit. Because the three are independently developed yet derive their keys alike, the exposure is a property of the content-addressing pattern rather than an accident in one connector. One shared-store deployment guide instructs operators to change the store namespace whenever weights, quantization or adapters change, first-party evidence that the key encodes none of them.

### 3.4. Why Requests Collide

Figure 1 illustrates the concrete case for adapters, and the mechanism generalizes to every discarded dimension. Figure 2 traces the data flow and marks the boundary between engine and connector at which provenance is lost.

Figure 2. The unrepaired path. Provenance is lost at the engine–connector interface: adapter, salt, precision, version, and KV representation reach neither the read nor the write path of shared-key derivation, so two contexts $p_{1}\neq p_{2}$ derive one key and the second is served the first’s state. $m$ summarizes the retained model fields, which vary by connector.

When a request misses the local prefix cache, the engine passes token identifiers to the connector, which derives a key and queries the store. Discarded dimensions cross neither read nor write paths, so requests sharing tokens and nominal model derive one key, and a hit returns the first entry written. The collision lies in the connector interface rather than the store: any store accepting that key inherits ambiguity.

## 4. Empirical Characterization

The previous section showed that shared-cache connectors lose provenance by design. We now ask whether cross-provenance reuse occurs, how much it degrades correctness, what causes that degradation, and how likely it becomes under the conditions of a realistic deployment.

### 4.1. Characterization Setup

We measure two quantities. _Confirmed cross-provenance reuse_ is a nonzero `need_to_load` counter, an engine-internal metric reporting prefix tokens loaded from the shared store rather than recomputed, when a worker requests under one provenance tokens seeded on another GPU under a different provenance. _Output divergence_ is a served output differing from an isolated reference under the same configuration with the tier disabled, excluding decoding nondeterminism. Where ground truth exists, we also grade correctness (§4.3).

**Serving stacks and platforms.**  We characterize two stacks end to end: **vLLM 0.9.2 with LMCache** and **SGLang with HiCache** on releases 0.5.20 and 0.5.8.post1. Experiments use two platforms: P1, with two RTX 6000 Ada GPUs (driver 550.163.01, CUDA 12.4), and P2, with RTX PRO 6000 and RTX PRO 5000 Blackwell GPUs of compute capability 12.0 (driver 580.173.02, CUDA 13.0). vLLM runs on P1 with a standalone cache server over the deployed transport, with scale and family checks on P2. SGLang 0.5.20 runs on P2 and 0.5.8.post1 on P1 because P1’s driver cannot load the CUDA 13 build required by later releases. We hold the release fixed across model-size and family cells to avoid confounding with engine version. Correctness comparison remains within one software configuration and platform.

Unless stated otherwise, each experiment pairs a _seeder_ populating the store under one provenance with a _retriever_ requesting the same tokens under another. We compare the retriever with an _isolated reference_ running its configuration with the tier disabled and its own _warm_ baseline reading a self-seeded store, separating foreign state from reuse. Each phase runs in a separate server process, attributing effects to state written by a prior process. A cross-provenance change from a correct answer to wrong or vice versa is a _flip_. We test flips with an exact-binomial McNemar test and report them as harmful (correct $\to$ wrong) or reversed (wrong $\to$ correct).

**Datasets and workloads.**  We use public datasets when a task provides ground truth. Reuse and divergence experiments use the first human turn from 2,000 ShareGPT conversations (, 2023), spanning 200–4,000 characters. Incidence and fleet experiments pair each with one of eight hand-written system prompts over 200 tokens as the shared prefix. Sentiment correctness uses GLUE SST-2 (Socher et al., 2013; Wang et al., 2018) for short reviews and IMDB (Maas et al., 2011) for long documents. Opposite-policy pairs train on a 300-example sample (150 per class) and evaluate on a disjoint split: the first 400 SST-2 validation sentences (300 for scale sweep and 100 for short-review experiment) and 400 IMDB test reviews (200 per class, fixed seed), using 100, 200 or all 400. IMDB reviews have markup removed and are clipped to 1,400 characters so the review and instruction fit the context. Mathematical reasoning uses 100 GSM8K (Cobbe et al., 2021) problems with few-shot prompting and exact-match grading. Extraction and constructed reasoning use passages longer than the connector’s 128-token chunk with programmatically computable ground truth: 60 synthetic memoranda of about 160 tokens with span-retrieval questions, and 60 or 100 fixed-seed items of about 340 words spanning aggregation, comparison, filter-and-maximum and two-hop lookup.

### 4.2. Cross-Provenance Reuse (Does It Happen?)

Cross-provenance reuse occurs on every dimension the storage key omits, including adapter identity, weight precision, weight version, and key-value representation, and persists at every model size tested, from 0.5 B to 32 B parameters.

Adapter identity is the clearest case. Two independently initialized random adapters collide and diverge on all six prompts. With fine-tuned English and French adapters, all thirty prompts collide and 25 of 30 outputs diverge from the requester’s output (83%, 95% Wilson interval [66, 93]). A tier-disabled single-instance control keeps the adapters separate, attributing the divergence to the store: the foreign KV representation changes how the model reads the prompt while the requester still decodes. SGLang 0.5.20 partially mitigates this case by adding a per-adapter handle to the storage key (`uuid5` for launch-time adapters and a fresh `uuid4` for run-time loads). Over 200 reviews, two opposite-policy adapters stay apart: the requester loads nothing from the other’s store, writes 713 entries and matches its isolated reference (0.920 vs. 0.920, no flips), while same-adapter reuse loads 29,312 tokens. The source scores 0.050 under the reader’s inverted policy, confirming the policies oppose. Yet a name-and-path handle is blind to the bytes it names: replacing weights in place leaves the key unchanged, and the replacement worker receives the earlier adapter’s state over the full 5,376-token prefix and diverges from its isolated reference (§6.1). The handle also over-separates, so identical content at another path or dynamically loaded on two workers shares nothing. Under 0.5.8.post1, persistent reuse does not complete with an adapter loaded, leaving adapter isolation unresolved.

Weight precision and version collide through the same mechanism. Dynamic `fp8` quantization changes weights while KV dtype stays `bfloat16`, yielding identical keys: all forty prompts collide and 34 outputs diverge (85%, [71, 93]), from rewording to factual disagreement. On vLLM’s `SharedStorageConnector`, 16 of 20 prompts collide and four misses fall below the chunk size; the result also appears in SGLang’s graded precision cells (§4.3). Weight version behaves similarly: the key identifies served path rather than content, so an in-place update preserves the key and a populated store serves superseded state to workers running new weights; all ten prompts retrieve that state and diverge. Under SGLang’s full controls, changing the checkpoint at one served name consumes 960 of about 995 tokens from the other version’s state, versus zero on a clean store, zero under a distinct served name and normal same-provenance reuse. KV pool element type is likewise absent and produces the same result under those controls. A KV dtype mismatch collides but never completes its load rather than silently returning foreign state (§4.3); vLLM binds KV dtype, so this dimension has no counterpart there.

### 4.3. Correctness Impact (How Bad Is It?)

The four dimensions span three severity bands: weight precision changes output text without degrading accuracy; adapter identity and weight version cause statistically significant, task- and model-dependent harm; and KV representation replaces the answer wholesale.

Precision is the surprising exception. On extraction, all sixty requests reuse foreign state and most outputs change, yet every answer matches the clean reference. On reasoning, the retriever receives the seeder’s state over the cached prefix (mean 357 of about 440 tokens under vLLM), but no cell reaches significance ($p\geq 0.125$). Sentiment agrees: 0.935 vs. 0.940 at 0.5 B and 0.970 vs. 0.970 at 7 B over 200 reviews, with comparable results at 14 B and 32 B under vLLM.

Adapter identity, by contrast, corrupts the answer. Over 100 short reviews, an inverted adapter falls from 94% to 64% when served the standard adapter’s KV state (32 harmful flips vs. 2 reversed, $p<0.001$), and reuse can return the other tenant’s answer outright. On 200 IMDB reviews via vLLM runtime LoRA, accuracy falls from 0.945 to 0.715 with 28.5% relabelled to the seeder’s policy ($p<10^{-9}$). Harm depends on whether the cached prefix contains the discriminative content rather than document length. Merged-weight models show a comparable effect (0.94 to 0.60).

Table 1. Weight-version reuse across model sizes and stacks, sentiment task. Source label counts the outputs that carry the source version’s answer.

|        |              |     | Accuracy |             | Source |          |
| ------ | ------------ | --- | -------- | ----------- | ------ | -------- |
| Stack  | Model        | $N$ | Isolated | Cross-prov. | label  | $p$      |
| vLLM   | Qwen2.5-0.5B | 300 | 0.893    | 0.750       | 74/300 | $<0.001$ |
| vLLM   | Qwen2.5-7B   | 300 | 0.947    | 0.900       | 30/300 | $0.004$  |
| vLLM   | Qwen2.5-14B  | 300 | 0.957    | 0.910       | 27/300 | $0.003$  |
| vLLM   | Qwen2.5-32B  | 300 | 0.957    | 0.943       | 17/300 | $0.39$   |
| SGLang | Qwen2.5-0.5B | 400 | 0.902    | 0.865       | —      | $0.014$  |
| SGLang | Qwen2.5-7B   | 400 | 0.943    | 0.938       | —      | $0.63$   |

Weight version behaves like an adapter, with task-dependent magnitude. Under vLLM, two opposite-policy fine-tunes serve as versions merged into full checkpoints. Across 300 reviews per model from 0.5 B to 32 B, reuse stays near 92% of prompts while accuracy loss falls from 14.3 points at 0.5 B to 1.4 at 32 B, where the difference is unresolved ($p=0.39$, Table 1). On SGLang, sentiment attenuates similarly (3.7 points at 0.5 B to an unresolved 0.5 at 7 B), whereas reasoning rises from an unresolved 3.0 to a significant 8.0 at 7 B. The earlier release reproduces this split at 7 B on the other platform. At 14 B both deltas are small and unresolved even at four times the sample size, so attenuation is not a power artifact. Harm does not grow with model size on either graded task.

Harm is robust to training randomness: three independently trained 7 B pairs all decline significantly, with net harmful flips in every case. The effect is symmetric (standard retrieving inverted: 0.97 to 0.90, $p<0.02$) and reproduces across families (Llama-3.1-8B, Mistral-7B). Released checkpoints also collide: a base model seeds and its instruction-tuned sibling retrieves foreign state on 18 of 20 prompts, yet scores 0.94 both ways. On GSM8K, reuse fires on 96% of problems but accuracy moves nonsignificantly (0.76 to 0.71), because the short question caches about seventy tokens and the answer-determining reasoning is recomputed. Harm appears only where versions disagree on the answer the cached prefix determines.

At the other extreme, changing the KV pool element type replaces the answer outright. Sentiment falls to about 0.47 across 0.5 B–14 B (from 0.945–0.975), with 298 of 299 paired flips harmful. On reasoning, collided accuracy is zero at every size and family tested; the widening gap reflects a rising isolated reference rather than a worsening collision. A KV dtype mismatch depends on storage policy: under the waiting default, the foreign-page load never completes, a liveness failure; under the permissive policy, the engine declines the entry and matches the isolated reference. An own-store control loads 19,200 tokens and remains healthy, which confirms that the permissive policy stays safe only because it declines to load the foreign entry at all.

### 4.4. Causal Analysis (Why Does It Happen?)

Comparing tasks and dimensions confounds the task, the data and the adapters, so two controlled experiments isolate the cached state itself as the direct cause of the loss.

Holding reviews, model and adapters fixed, a dose-response experiment varies the foreign fraction of the cached prefix while the retriever recomputes the remainder. Accuracy falls from 0.92 with no foreign state to 0.76 at one quarter (33 tokens), then remains steady through one half (95), three quarters (158) and the whole prompt (220), while emission of the seeder’s label rises from 8% to 25%. Because only the foreign fraction changes, cached state is causal, and the early saturation shows that a partial foreign prefix carries the label-determining framing. The zero-to-quarter step is significant (17 flips vs. 1, $p<10^{-3}$), whereas a position control that fixes the foreign token count and moves sentiment-bearing content between cached and recomputed portions is only marginal ($p{=}0.06$), confirming that foreign state rather than its position causes the harm.

A complementary threshold experiment makes the firing condition mechanical: the connector stores fixed-size chunks, so prefixes below one chunk never collide, whereas those at or above it collide whenever shared. Sweeping a system prompt across two adapters, a sub-chunk prefix serves no cross-adapter state, while prefixes of roughly 100–1,000 tokens serve tens to several hundred foreign tokens, one chunk at a time. SGLang exhibits the same threshold at one storage page. Production shared prefixes span hundreds of tokens, so collisions fire deterministically whenever such a prefix crosses a provenance boundary.

### 4.5. Deployment Incidence (How Likely in Realistic Deployments?)

The cross-provenance rate in production lies between two tight bounds and rises toward the ceiling precisely when the cache tier is doing the job it was deployed for.

We bound the rate using eight production-style system prompts shared by `bfloat16` and `fp8` tenants, each paired with a real user query. A two-phase seed-then-replay construction serves cross-provenance state to 167 of 200 requests (83.5%), an upper bound because every replayed prefix is warm under the other class; an interleaved stream with one always-warm worker per class falls to 3 of 200 (1.5%), as workers reach the store only on a cold first touch. The realistic rate depends on the fleet’s reuse distribution, which is skewed and capacity-sensitive (Wang et al., 2025); because existing traces lack provenance, these bounds are constructed rather than derived from a production trace.

Fleet diversity and routing shape the realized rate. On a live four-worker fleet (two per precision) sharing one store over 600 requests and 32 system prompts, load-balanced routing produces 10% cross-provenance reuse while sticky routing almost never does. As prefix diversity rises, the load-balanced rate grows from 3% at 8 prefixes to 8% at 32 and 16% at 128 because more prefixes overflow local caches and send cold touches to the store; sticky routing remains at zero until diversity exceeds local capacity, reaching 4% at 128. A joining or restarting worker reads the store on every request from a cold local cache and receives foreign state on all of them when another provenance has populated the store, a routine condition during autoscaling or rolling updates (§6.4).

### 4.6. Confidentiality Impact (Can It Leak Information?)

The same omission, seen through a confidentiality lens, turns the shared tier into a cross-instance side channel that defeats the isolation control the engine already deploys.

With the tier disabled in one instance, a request with a different salt or none misses a salted victim’s blocks, confirming documented engine-local isolation. Enabling the tier serves that state across instances to an unsalted or differently salted request, whose `need_to_load` confirms a store load on both connectors tested end to end. The bypass reproduces across seven families from 0.5 B to 14 B (Qwen 0.5 B–14 B, Llama-3.1-8B, Mistral-7B, Phi-3.5-mini, Yi-1.5-6B, Falcon3-7B and SmolLM2-1.7B), always serving the salted victim’s state to the unsalted or differently salted attacker while preserving same-salt reuse in every family.

Composed end to end, the bypass enables a concrete attack: an attacker timing $N$ candidate prompts against a salted victim identifies the victim’s prompt perfectly up to ten candidates and at 93% for $N{=}100$, the exact scenario the salt was introduced to prevent. Saturating load on the store closes the channel, while a faster transport widens the gap.

One dimension admits a release-level fix. SGLang 0.5.20 isolates salted requests in both tiers: a second sharing domain presenting identical tokens consumes nothing from either and receives the clean-store output. On 0.5.8.post1 the same test reuses the first domain’s 1 024 cached tokens. Salt behaviour is therefore a release-level property. Meanwhile, none of the audited vLLM connectors binds the salt, which is opt-in and off by default, and one commercial serverless offering documents a fleet-wide shared cache that offers no isolation between separate customer accounts.

Across both stacks these are one gap and not five: every failure above follows from a shared key that carries token content and coarse model identity while the engine, and only the engine, holds the provenance that key would need. Binding one dimension, as a release may, leaves the others open. What the interface lacks is a contract for that provenance.

## 5. KV Provenance Contract and Design

Every failure in §4 stems from a shared key that encodes tokens but not their production context. This section formalizes the missing guarantee as a parametric contract over a declared dimension registry, gives a canonical realization extensible without connector-specific key changes, binds request- and worker-level provenance, maps the coverage boundary, and defines a differential omission test for any dimension that is left unbound.

### 5.1. The Provenance Contract

**Provenance dimensions.**  Let $\mathcal{D}=\{d_{1},\ldots,d_{n}\}$ be a finite _dimension registry_, where each dimension $d_{i}$ has a value domain $\mathrm{Dom}(d_{i})$ and an _identity function_ $\mathrm{id}_{i}:\mathrm{Dom}(d_{i})\to\mathcal{I}$ that maps concrete runtime values to identities in a common identity space $\mathcal{I}$. A dimension is _well-formed_ when its identity function is injective and cross-worker stable: for all workers $w,w^{\prime}$ and values $v\in\mathrm{Dom}(d_{i})$, $\mathrm{id}_{i}^{\,w}(v)=\mathrm{id}_{i}^{\,w^{\prime}}(v)$. A _provenance configuration_ over $\mathcal{D}$ is a valuation $c\in\prod_{d\in\mathcal{D}}\mathrm{Dom}(d)$. Write $KV(x,c)$ for the state a worker produces for tokens $x$ under $c$, and $\mathrm{Key}(x,c)$ for the shared key it derives.

###### Definition 0 (KV Provenance Contract $\mathcal{C}(\mathcal{D})$).

Given a well-formed dimension registry $\mathcal{D}$, a key function $\mathrm{Key}$ satisfies the _KV provenance contract_ $\mathcal{C}(\mathcal{D})$ iff for all token sequences $x$ and configurations $c_{1},c_{2}$ over $\mathcal{D}$:

_(i) Computational invariant._ Configurations producing different state derive different keys:

$$
KV(x,c_{1})\neq KV(x,c_{2})\;\Longrightarrow\;\mathrm{Key}(x,c_{1})\neq\mathrm{Key}(x,c_{2}). \tag{1}
$$

_(ii) Permission invariant._ Configurations not permitted to share derive different keys:

$$
\neg\,\mathrm{ShareAllowed}(c_{1},c_{2})\;\Longrightarrow\;\mathrm{Key}(x,c_{1})\neq\mathrm{Key}(x,c_{2}). \tag{2}
$$

The contract is parametric in $\mathcal{D}$: it specifies what bound dimensions must satisfy, not which dimensions exist. It is stated over _declared_ dimensions, because binding stable identities is what an implementation can do, while deciding equivalence of arbitrary KV-generating functions is not.

### 5.2. Canonical Realization and Extensibility

Our implementation realizes $\mathcal{C}(\mathcal{D})$ through a _canonical encoding_: an injective, length-prefixed encoder $\mathrm{enc}:\prod_{d\in\mathcal{D}}\mathcal{I}\to\{0,1\}^{*}$ paired with a collision-resistant hash $H$, and the two together yield the shared key

$$
\mathrm{Key}(x,c)\;=\;f\!\bigl(x,\;H(\mathrm{enc}(\mathrm{id}_{1}(c(d_{1})),\ldots,\mathrm{id}_{n}(c(d_{n}))))\bigr), \tag{3}
$$

where $f$ is the connector’s native key function. The realization assumes that, for fixed $x$, $f(x,\cdot)$ preserves distinct provenance digests; if it hashes them again, its collisions are an additional failure event. Hash-based identities and keys approximate the ideal contract only up to the probability that the hash itself collides.

###### Proposition 0 (Dimension Extension).

_Let $\mathrm{Key}$ realize $\mathcal{C}(\mathcal{D})$ via a canonical encoding, and assume $f(x,\cdot)$ preserves distinct provenance digests. For any well-formed new dimension $d\_{n+1}$, extending $\mathrm{enc}$ by appending $\mathrm{id}*{n+1}$ satisfies the extended contract $\mathcal{C}(\mathcal{D}\cup\{d*{n+1}\})$, except with negligible hash-collision probability under the assumed hash security._

###### Proof sketch.

Injectivity of length-prefixed encoding is preserved under field extension: if two configurations differ on any dimension, their encodings differ. Conditioned on no hash collision, their digests differ, and the assumption on $f$ preserves that distinction in the shared key. The only probabilistic step is excluding hash collisions; collision resistance does not make $H$ injective. Cross-worker stability follows from the well-formedness of the extended registry. ∎

Extension requires only one registry entry and populated field through the existing serialization; connector-specific key logic remains unchanged because connectors consume the digest rather than individual fields. The current instantiation binds adapter, salt, weight precision and weight version, and additionally binds the resolved KV representation when the native shared key does not already encode it.

The contract also assigns responsibility: the engine alone holds request context and must supply its known provenance, while the connector alone builds the key and must bind that provenance at every access site without inferring safe reuse from equal tokens. We carry provenance as one descriptor with request- and worker-level halves, both serialized by the same length-prefixed encoder over one registry and reduced by the same digest, so neither is a special case.

### 5.3. Binding Mechanism

The canonical realization reduces the contract to computing a digest over dimension identities, but in a running system those identities must reach every site that derives a key.

**Worker-level digest.**  Weight precision, a weight-version identifier and the key-value representation are fixed for a worker’s lifetime, so we digest them once at startup and fold the result into the model identity the connector already carries. The values digested are the ones the worker resolved, not the ones it was launched with. An engine that accepts `auto` for a dtype decides the element type at pool allocation, so identically launched workers can resolve differently. Binding the launch string would therefore merge configurations that compute different state and split ones that agree. The SGLang integration reads the resolved value and keeps the launch string as metadata that never reaches a key.

**Request-level tags.**  The adapter identity and salt vary per request and travel with it. For the salt we bind the value the request carries. For the adapter we bind an identity of the object rather than a process-local handle: on vLLM, the identity is the adapter name, stable across workers; on SGLang, the integration fingerprints the adapter’s contents (every tensor’s name, dtype, shape and bytes, together with the semantically meaningful configuration fields), while the engine’s per-adapter handle indexes a registry of those fingerprints. Content identity ensures that the same bytes under a second path share state, while replaced bytes at the same path do not. The binding is inert for a request carrying neither adapter nor salt, so such a request keys exactly as unpatched and the worker-level digest is undisturbed. The two halves are independent of one another, and they compose without interfering with each other.

**Cross-site consistency.**  Both halves compose into a single descriptor, and that descriptor has to be available at every site that touches the store, or the computational invariant (1) holds at one site and fails at the other. The shared store is accessed at two sites: the _scheduler_, which looks up state before prefill, and the _worker_, which stores it after. The scheduler holds the request record with the adapter name and the salt, while the worker holds the weights and the computed state but its copy of that record carries neither reliably. Injecting provenance at one site only breaks same-provenance reuse silently, because the store site then derives a key the lookup site cannot reproduce. In the implementation the worker’s request record carries the salt and the adapter identity, so the lookup site and the store site both derive their keys from the same descriptor value.

**Connector integration.**  Given a consistent descriptor, the remaining step is embedding it into each connector’s native key format. What reaches the connector is the descriptor’s canonical digest rather than the field values, so connectors share the provenance encoding, not the key itself. LMCache carries the worker digest in the model identity and the request digest in one namespaced tag, while vLLM’s filesystem and Mooncake stores fold the worker material into their `md5` and `blake2b` inputs. SGLang HiCache concentrates the choice in one place: every storage chain it builds, for lookup, write, promotion and restart alike, descends from a single namespace seed, so the integration replaces that seed and reaches all four without a per-site change. The seed that digest replaces on SGLang is the one the engine already uses to separate sharing domains, so the native salt keeps working and any non-adapter component of the key’s extra field travels through the descriptor verbatim. Within each integration, lookup and store bind the same descriptor, so site-specific encodings cannot cause silent disagreement.

One connector’s wire format constrains how the digest is encoded rather than how much provenance is bound. LMCache packs its key into a fixed 150-byte field, which a 128-bit hex digest appended to an unbounded model path would overrun. Because the digest width is a security parameter, the encoding keeps 128 bits but shortens the representation: twenty-two base64 characters for the digest and a fixed-length hash over the model identity and worker provenance. A representative key is 89 characters regardless of path length, so the budget holds by construction.

### 5.4. Differential Omission Testing

A parametric contract is testable per dimension. For each $d_{i}\in\mathcal{D}$, the _differential omission test_ holds token sequence $x$ and all dimensions except $d_{i}$ fixed, varies $d_{i}$ to a distinct value $v^{\prime}$, and reports an omission iff

$$
\small KV(x,c)\neq KV(x,c[d_{i}\mapsto v^{\prime}])\;\;\wedge\;\;\mathrm{Key}(x,c)=\mathrm{Key}(x,c[d_{i}\mapsto v^{\prime}]). \tag{4}
$$

An omission at $d_{i}$ directly falsifies the computational invariant (1). The permission invariant (2) is tested analogously, replacing KV inequality with $\neg\,\mathrm{ShareAllowed}$.

The offline form compares real attention state on one machine: a model runs on CPU in float32 and its prefill keys and values are compared layer by layer, so two runs of one configuration agree bitwise. On Qwen2.5-0.5B it reports all five supplied dimensions as omissions under the unpatched content-only key and one, the deliberately held-out rotary base, under the bound key, the largest absolute difference between corresponding cached tensors being 1.03 for the adapter, 6.54 for precision and 2.14 for the weight version, while the sharing domain changes no state and is decided by the permission oracle. Disabling one binding reopens exactly that dimension and no other. Registering the held-out dimension routes it through the existing encoder and key derivation, one registry entry and no new key-derivation code, after which the checker reports no omission over this space: it evaluates the declared candidates it is supplied and is not a discovery oracle for an unenumerated configuration space. §6.3 runs the same test inside a serving engine, where the state is what two workers wrote into the shared store and the keys are the names the store gave those entries.

## 6. Evaluation of Provenance Binding

This section evaluates whether provenance binding blocks unsafe reuse while preserving legitimate sharing (§6.1), whether its dimensions act independently (§6.2, §6.3), and how it performs under rolling updates, cold starts and practical resource costs (§6.4, §6.5).

We evaluate two production stacks: vLLM 0.9.2 with LMCache and its filesystem store, and SGLang 0.5.20 with HiCache, using the models, datasets and seeder/retriever protocol of §4.1. Bound and unbound conditions otherwise match; workers restart with cold local caches, and every timed retrieval is a confirmed store load. Across all experiments, the binding eliminates every identified unsafe reuse case, preserves legitimate sharing, adds no resolvable hit-path latency, and incurs storage in proportion to the provenance diversity that a deployment actually presents.

Figure 3. Provenance binding on SGLang 0.5.20 with HiCache, 0.5 B. In (a) leave-one-dimension-out, bars count store pages with differing bytes under an identical key. (b) Time to first token on confirmed store hits, two runs of 30 requests per arm ($n=60$ per arm). (c) Store retention against the number of provenance classes seeded.

### 6.1. Correctness of Provenance Binding

The binding covers five dimensions: four _computational_ dimensions that change cached state (adapter identity, weight precision, weight version and key-value representation), and one _permission_ dimension, the tenant salt, which can prohibit sharing even when state is identical.

For each dimension, a 0.5 B worker pair seeds the same tokens under one configuration and retrieves them under another through LMCache and vLLM’s filesystem store. Binding reduces all five cross-configuration cases to zero foreign tokens while preserving full-prefix same-provenance hits (624 tokens on the filesystem store and 768 under LMCache); disabling it restores every cross case to a hit, confirming that the binding causes the misses.

The dimensions also compose: a seeder differing in precision and weight version reuses under the original key but misses under the bound key, reducing reuse from 91% to zero. When all five dimensions differ, all twelve 360-token prompts receive foreign state under the original key and none under the bound key.

**Paired matrix on SGLang.**  Table 2 evaluates thirteen SGLang provenance cases in bound and unbound arms at 0.5 B, using forty documents and 5,376 prefix tokens per read. Each case runs five separate-process phases: a no-store reference, source seed, cross-configuration read, reader seed and warm read verifying the store. A bound cross-read is safe only with zero foreign tokens and a completed response matching the reference; empty or failed responses do not qualify. Twenty-five of twenty-six arms pass, except the unbound run-time adapter case, where identical adapter bytes receive different engine handles across processes.

Table 2. Paired SGLang 0.5.20 HiCache matrix at 0.5 B. _Foreign_: reads the other configuration’s state; _safe miss_: zero foreign tokens and a clean-reference response; _hit_: same-provenance reuse; _isolated_: the native key separates configurations. $\dagger$ incomplete response; $\ddagger$ no self-reuse.

| Case                      | Unbound      | Bound         |
| ------------------------- | ------------ | ------------- |
| Weight version            | foreign      | **safe miss** |
| Weight precision          | foreign      | **safe miss** |
| Key-value element type    | foreign^†    | **safe miss** |
| Key-value dtype           | load failure | **safe miss** |
| Version and element type  | foreign^†    | **safe miss** |
| Adapter replaced in place | foreign      | **safe miss** |
| Same provenance           | hit          | hit           |
| Adapter across restart    | hit          | hit           |
| Adapter at another path   | no reuse     | **hit**       |
| Adapter, run-time handles | no reuse^‡   | **hit**       |
| Tenant salt               | isolated     | isolated      |
| Different adapter content | isolated     | isolated      |
| Adapter, different salt   | isolated     | isolated      |

Five unbound cases load the full 5,376-token foreign prefix, with incomplete responses in the two element-type cases marked in Table 2. The sixth case, key-value dtype, fails to complete the mismatched load; it is a load failure, not a completed foreign-prefix read. Binding turns all six into safe misses with zero foreign tokens and responses matching the clean reference, while their own warm reads still load all 5,376 tokens. Binding also recovers legitimate sharing lost by the engine: identical adapter content at another path or under different run-time handles reuses the full prefix only when bound, because adapter identity comes from content rather than engine-internal handles.

### 6.2. Ablation Study

To distinguish independent contributions from an all-or-nothing effect, we combine the two request-level dimensions, adapter and salt, in one workload and enable their bindings separately. A seeder writes each prefix under one adapter–salt pair, and a retriever requests the same tokens under four provenance combinations (Table 3).

Table 3. Leave-one-binding-out on a combined adapter–salt workload. Cells report prefix tokens loaded from the shared store (`need_to_load`), including legitimate same-provenance reuse. Each binding zeros its single-dimension cross case; both zero every cross case. The 16-token residuals are discussed in the paragraphs that follow.

|              | Same       | Cross-provenance |       |       |
| ------------ | ---------- | ---------------- | ----- | ----- |
| Binding      | provenance | Adapter          | Salt  | Both  |
| none         | 656        | 640              | 672   | 672   |
| adapter only | 656        | **0**            | 672   | 16    |
| salt only    | 656        | 640              | **0** | 16    |
| both         | 656        | **0**            | **0** | **0** |

With neither binding active, the original key leaks 640 cross-adapter and 672 cross-salt tokens. Adapter-only binding zeros the former but leaves 672 cross-salt tokens; salt-only binding does the converse, leaving 640; and both zero every cross case while preserving same-provenance reuse at 656. These single-dimension cases demonstrate that the two bindings contribute independently of each other.

When both dimensions differ, either single binding leaves one 16-token chunk. The four conditions share a store, so these counts can include template state written by earlier retriever requests. In an adapter-only fresh-store control with the seeder as the only prior writer, the cross-provenance read loads zero tokens; subsequent requests under the retriever’s own adapter show 16-token template hits with zero store loads. This supports template self-reuse as the explanation for the residual, but does not independently establish the salt-only residual’s provenance. We therefore report the observed store-load counts, and we do not classify either of the two residuals as state carried over from a foreign provenance.

### 6.3. Omission Detection

The ablation checks what a retriever receives; a complementary store-side test asks whether configurations producing different cached state share a key, directly testing whether the binding omits any required dimension.

Two workers differing in one dimension write the same documents into one store, and a checker flags matching keys whose page bytes differ, indicating an omitted binding. Figure 3(a) reports these collisions for the unbound, leave-one-dimension-out and complete bindings. Withholding weight-version identity collides on 42 of 45 pages, key-value representation (element type, dtype and layout, which change together with launch dtype) on all 45, and adapter identity on 42 of 43. Restoring each withheld dimension reduces its observed collision count to zero. This validates the tested bindings for the supplied configuration changes and pages; it does not establish completeness over untested values or an unenumerated configuration space.

### 6.4. Deployment Validation

Rolling updates and cold starts make unsafe reuse most likely: old-version workers warm the store before new ones read it, while newly launched workers consult the shared store on every request until their local caches warm.

**Paired rollout.**  An old-version worker warms the store before old- and new-version traffic is interleaved at new-version fractions from one quarter to all, with a fixed seed giving the bound and unbound arms the same request stream. Binding eliminates stale serving at every ratio. At one-quarter new traffic, the unbound stale-fetch rate is 0.24 and accuracy is 0.87, versus zero and 0.92 when bound; at three quarters, accuracy is 0.89 versus 0.94. The effect tracks the stale rate and is largest early, while old-version state dominates the store.

**Cold-start recovery.**  A worker joining or restarting mid-rollout has a cold local cache and reads the shared store on every request. If the old version warmed that store, all 100 requests receive stale state and accuracy is 0.73; binding restores it to 0.92 by preventing the cold worker from reading old-version entries. Cold starts during rollouts therefore yield the binding’s largest correctness benefit.

### 6.5. Overhead Analysis

A binding must also be affordable at serving scale. It adds a one-time startup digest for worker-level dimensions (weight precision, weight version and key-value representation) and a per-request digest for request-level dimensions (adapter identity and tenant salt). We measure hit-path latency, sustained throughput, startup time and storage.

**Hit-path latency.**  On vLLM, across three counterbalanced repeats of 50 requests per condition, median time to first token changes by $-0.30$ ms (36.7 vs. 36.4 ms) and p90 by $-0.5$ ms, within the 3.0 ms between-repeat spread. On SGLang, four runs in bound–unbound–unbound–bound order give two runs per arm, each with 30 confirmed 4,352-token store loads ($n=60$ per arm), and produce modes near 31.6 and 50 ms (Figure 3b). The pooled mean shifts by $+0.34$ ms, and the lower and upper modes by $+0.03$ and $+0.64$ ms, against 3.0 ms of between-repeat variation. Neither engine shows a resolvable penalty at our measurement scale: the request-level digest takes 12.7 $\mu$s, versus tens of milliseconds for a store round trip.

**Sustained throughput.**  With two same-provenance 7B vLLM workers cross-seeding and retrieving at concurrency 25, all 900 requests per condition are confirmed 384-token store fetches on both workers. Across three counterbalanced repeats, the bound and unbound distributions overlap within between-repeat variation, so no penalty in sustained throughput is resolvable at this concurrency.

**Startup costs.**  Fingerprinting a 40 MB adapter takes 1.06 s cold and 0.060 s warm per load; weight-version metadata fingerprinting takes 0.1 ms. Content-hashing a 0.5B checkpoint takes 1.35 s and scales with checkpoint size. These one-time costs amortize over the worker’s lifetime.

**Storage growth.**  Binding separates entries that the original key unsafely deduplicates, so storage scales with provenance diversity. For twelve prefixes on vLLM’s filesystem store, unbound size remains 214 MB, while bound size grows across four classes from 214 to 428, 642 and 856 MB. For twenty documents on SGLang’s file backend, the corresponding counts are a flat 66 pages unbound and 66, 132, 198 and 264 pages bound (Figure 3c). The fourth class adds 24.75 rather than 49.5 MiB because it uses an `fp8` pool, so footprint reflects element width. Growth is linear and is the minimum needed to keep provenance classes separate.

**Eviction under fixed budget.**  Under a fixed budget, provenance separation increases eviction pressure. On vLLM, unbound deduplication retains one fitting copy, so latency and throughput remain flat. With binding, exceeding capacity causes thrashing: time to first token rises from 0.024 to 0.065 s and throughput falls from 42 to 15 req/s before plateauing. This is the cost of eliminating unsafe deduplication; provisioning for expected provenance diversity avoids it.

## 7. Discussion

**Interface implications.**  Each layer is locally correct: the engine binds provenance into its key, while the shared tier uses content addressing to deduplicate. The failure lies at the seam, where the tier re-derives a key from tokens without the engine’s context. Any request policy, such as a rate class, region or data-residency tag, is likewise lost unless carried through. We therefore bind provenance into the key rather than detect collisions after they produce wrong output.

**Scope and Generality.**  The failure belongs to the interface, not any single connector or stack: all audited connectors key alike and both characterized stacks reuse across provenance boundaries (§4.2). Omitted dimensions vary: SGLang 0.5.20 binds the tenant salt whereas 0.5.8.post1 does not, and vLLM binds the key-value dtype. Adapter identity offers the sharpest contrast: every audited vLLM connector omits it, while SGLang 0.5.20 uses a name-and-path handle that separates named adapters but not versions under one name. Because harm varies, we grade correctness only where ground truth exists (§4.3). Incidence uses a controlled two-phase workload because production traces lack provenance labels. Throughput and eviction are measured on vLLM 0.9.2.

Our measurements use single-host workers accessing a standalone cache server, not a multi-host fleet. Generalization depends on architectural compatibility (cross-version reuse requires cached tensors to fit the retriever and versions to disagree on the cached prefix’s answer, so opposite-policy checkpoints show substantial harm while agreeing ones do not) and the identity chosen per dimension, which the differential checker validates against exact KV state.

## 8. Related Work

**LLM serving and shared KV caching.**  vLLM (Kwon et al., 2023) introduced PagedAttention and prefix caching; SGLang (Zheng et al., 2024a) uses a radix tree. LMCache (Cheng et al., 2025) and Mooncake (Qin et al., 2025) share KV across instances through external stores, while CachedAttention (Gao et al., 2024) retains inactive sessions hierarchically. Disaggregated serving (Zhong et al., 2024; Hu et al., 2024b; Patel et al., 2024) makes cross-instance KV transfer first-class; CacheGen (Liu et al., 2024b) compresses and streams it, MemServe (Hu et al., 2024a) and DéjàVu (Strati et al., 2024) manage distributed pools, and DroidSpeak (Liu et al., 2024a) reuses KV across models sharing an architecture. They assume matching tokens imply matching KV state, which fails across workers that differ in adapter, in precision or in weight version.

**When is cached state reusable.**  Prompt Cache (Gim et al., 2024) reuses state for modular non-prefix segments under an author-declared schema; CacheBlend (Yao et al., 2025) reuses non-prefix chunks and recomputes a few tokens to repair cross-attention omitted by reuse. Both address position within one engine and model configuration, assuming producer and consumer configurations match. Our question is orthogonal: state can be positionally valid yet produced by another configuration.

**Cache timing side channels and isolation.**  InputSnatch (Zheng et al., 2024b), EarlyBird (Song et al., 2024) and PromptPeek (Wu et al., 2025) recover prompts by timing prefix-cache hits within the victim’s instance, which the salt is meant to prevent. We show that a shared tier discarding the salt extends this leak to a remote attacker on another instance. SpliceLeak (Sun et al., 2026) studies a non-prefix-fusion side channel in the same tier but requires co-location and does not concern the salt. KVGov (Addagada, 2026) binds a per-principal keyed hash into the block hash; PrefixWall (Pennas et al., 2026), SafeKV (Chu et al., 2025) and CachePrune (Wu et al., 2026) isolate or selectively share prefix state within one engine. None considers a cross-instance tier that re-derives its key without the context these defenses assume.

**KV-state integrity, adapters and models.**  Cache manipulation steers outputs through writes (Ganesh et al., 2025) or faults in shared blocks (Yamamoto and Matsuura, 2026), requiring adversarial write or fault capability; our collisions instead serve correctly computed state under the wrong provenance. Multi-adapter systems (Sheng et al., 2024; Chen et al., 2024; Wu et al., 2024) batch LoRA requests and migrate adapters between replicas, requiring stable cross-worker identities while relying on per-instance isolation that shared tiers do not replicate. The issue is recognized in practice: an adapter-aware LMCache key was closed as not planned (LMCache contributors, 2026), a vLLM issue records the conflict (vLLM contributors, 2024), and recent work exploits cross-adapter reuse while acknowledging naive sharing is lossy (Li et al., 2025). We unify unintentional adapter, precision, version and KV-representation reuse as provenance-blind reuse, demonstrate a cross-tenant integrity failure, and close all four with one binding.

## 9. Conclusion

This paper identifies provenance-blind reuse as a structural composition gap at the engine–connector boundary in shared KV caching: every audited connector omits provenance that the engine tracks locally, causing cross-configuration collisions that reduce task accuracy by up to 30 points or to zero. We formalize the missing guarantee as the KV provenance contract, parametric over a declared dimension registry so that coverage extends without connector-specific key changes, and pair it with a differential checker that makes omitted bindings directly testable. Provenance binding, implemented in vLLM and SGLang across three cache paths, eliminates unsafe reuse on all five bound dimensions while preserving same-provenance sharing at no resolvable hit-path latency penalty.

## References

- Addagada (2026) T. C. Addagada Governing the kv cache: preventing timing side-channel leakage in multi-tenant llm inference. arXiv preprint arXiv:2608.09225.
- Chen et al. (2024) L. Chen, Z. Ye, Y. Wu, D. Zhuo, L. Ceze, and A. Krishnamurthy Punica: multi-tenant LoRA serving. In Proceedings of Machine Learning and Systems (MLSys),
- Cheng et al. (2025) Y. Cheng, Y. Liu, J. Yao, Y. An, X. Chen, S. Feng, Y. Huang, S. Shen, K. Du, and J. Jiang LMCache: an efficient KV cache layer for enterprise-scale LLM inference. arXiv preprint arXiv:2510.09665. External Links:
- Chu et al. (2025) K. Chu, Z. Lin, D. Xiang, Z. Shen, J. Su, C. Chu, Y. Yang, W. Zhang, W. Wu, and W. Zhang Selective kv-cache sharing to mitigate timing side-channels in llm inference. arXiv preprint arXiv:2508.08438.
- Cobbe et al. (2021) K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse, and J. Schulman Training verifiers to solve math word problems. arXiv preprint arXiv:2110.14168. External Links:
- Frantar et al. (2023) E. Frantar, S. Ashkboos, T. Hoefler, and D. Alistarh GPTQ: accurate post-training quantization for generative pre-trained transformers. In International Conference on Learning Representations (ICLR),
- Ganesh et al. (2025) M. Ganesh, K. Iyer, and A. B. S. Ananthan Whose narrative is it anyway? a kv cache manipulation attack. arXiv preprint arXiv:2511.12752.
- Gao et al. (2024) B. Gao, Z. He, P. Sharma, Q. Kang, D. Jevdjic, J. Deng, X. Yang, Z. Yu, and P. Zuo Cost-efficient large language model serving for multi-turn conversations with CachedAttention. In 2024 USENIX Annual Technical Conference (USENIX ATC 24), External Links:
- Gim et al. (2024) I. Gim, G. Chen, S. Lee, N. Sarda, A. Khandelwal, and L. Zhong Prompt cache: modular attention reuse for low-latency inference. In Proceedings of Machine Learning and Systems, Vol. 6. External Links:
- Hu et al. (2024a) C. Hu, H. Huang, J. Hu, J. Xu, X. Chen, T. Xie, C. Wang, S. Wang, Y. Bao, N. Sun, and Y. Shan MemServe: context caching for disaggregated LLM serving with elastic memory pool. arXiv preprint arXiv:2406.17565.
- Hu et al. (2024b) C. Hu, H. Huang, L. Xu, X. Chen, J. Xu, S. Chen, H. Feng, C. Wang, S. Wang, Y. Bao, N. Sun, and Y. Shan Inference without interference: disaggregate LLM inference for mixed downstream workloads. arXiv preprint arXiv:2401.11181.
- Hu et al. (2021) E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen Lora: low-rank adaptation of large language models. arXiv preprint arXiv:2106.09685.
- Kwon et al. (2023) W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica Efficient memory management for large language model serving with PagedAttention. In Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles, External Links:
- Li et al. (2025) A. Li, K. Greenewald, T. Parnell, and N. Azizan Efficient multi-adapter llm serving via cross-model kv-cache reuse with activated lora. arXiv preprint arXiv:2512.17910.
- Lin et al. (2024) J. Lin, J. Tang, H. Tang, S. Yang, X. Dang, and S. Han AWQ: activation-aware weight quantization for on-device LLM compression and acceleration. In Proceedings of Machine Learning and Systems (MLSys),
- Liu et al. (2024a) Y. Liu, Y. Huang, J. Yao, S. Feng, Z. Gu, K. Du, H. Li, Y. Cheng, J. Jiang, S. Lu, M. Musuvathi, and E. Choukse DroidSpeak: KV cache sharing for cross-LLM communication and multi-LLM serving. arXiv preprint arXiv:2411.02820.
- Liu et al. (2024b) Y. Liu, H. Li, Y. Cheng, S. Ray, Y. Huang, Q. Zhang, K. Du, J. Yao, S. Lu, G. Ananthanarayanan, M. Maire, H. Hoffmann, A. Holtzman, and J. Jiang CacheGen: KV cache compression and streaming for fast large language model serving. In Proceedings of the ACM SIGCOMM 2024 Conference, External Links:
- LMCache contributors (2026) LMCache contributors LoRA-aware kv cache keying for multi-lora serving. Note: GitHub issue, LMCache/LMCache#2961Closed as not planned External Links:
- Maas et al. (2011) A. L. Maas, R. E. Daly, P. T. Pham, D. Huang, A. Y. Ng, and C. Potts Learning word vectors for sentiment analysis. In Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies, pp. 142–150. External Links:
- Patel et al. (2024) P. Patel, E. Choukse, C. Zhang, A. Shah, Í. Goiri, S. Maleki, and R. Bianchini Splitwise: efficient generative LLM inference using phase splitting. In Proceedings of the 51st Annual International Symposium on Computer Architecture (ISCA), External Links:
- Pennas et al. (2026) P. G. Pennas, K. Papaioannou, M. Guarnieri, and T. D. Doudali PrefixWall: mitigating prefix caching side channels in shared llm systems. arXiv preprint arXiv:2603.10726.
- Qin et al. (2025) R. Qin, Z. Li, W. He, J. Cui, F. Ren, M. Zhang, Y. Wu, W. Zheng, and X. Xu Mooncake: trading more storage for less computation — a KVCache-centric architecture for serving LLM chatbot. In 23rd USENIX Conference on File and Storage Technologies (FAST 25), pp. 155–170. External Links:
  [23] (2023) ShareGPT Vicuna Unfiltered. Note: Hugging Face dataset repositoryCommunity-contributed ShareGPT conversations; repository maintained under the account anon8231489123. Accessed September 20, 2026 External Links:
- Sheng et al. (2024) Y. Sheng, S. Cao, D. Li, C. Hooper, N. Lee, S. Yang, C. Chou, B. Zhu, L. Zheng, K. Keutzer, J. E. Gonzalez, and I. Stoica S-LoRA: serving thousands of concurrent LoRA adapters. In Proceedings of Machine Learning and Systems (MLSys),
- Socher et al. (2013) R. Socher, A. Perelygin, J. Wu, J. Chuang, C. D. Manning, A. Y. Ng, and C. Potts Recursive deep models for semantic compositionality over a sentiment treebank. In Proceedings of the 2013 Conference on Empirical Methods in Natural Language Processing, pp. 1631–1642. External Links:
- Song et al. (2024) L. Song, Z. Pang, W. Wang, Z. Wang, X. Wang, H. Chen, W. Song, Y. Jin, D. Meng, and R. Hou The early bird catches the leak: unveiling timing side channels in llm serving systems. arXiv preprint arXiv:2409.20002.
- Strati et al. (2024) F. Strati, S. McAllister, A. Phanishayee, J. Tarnawski, and A. Klimovic DéjàVu: KV-cache streaming for fast, fault-tolerant generative LLM serving. In Proceedings of the 41st International Conference on Machine Learning (ICML),
- Sun et al. (2026) H. Sun, S. Liu, S. Ma, J. Li, M. Xiao, and W. Jiang Agent-assisted side-channel attacks on non-prefix kv cache in rag. arXiv preprint arXiv:2606.21842.
- vLLM contributors (2024) vLLM contributors Automatic prefix caching might conflict with multi-lora. Note: GitHub issue, vllm-project/vllm#3264
- vLLM contributors (2025) vLLM contributors Potential timing side-channel vulnerability in vLLM’s chunk-based prefix caching. Note: GitHub security advisory GHSA-4qjh-9fv9-r85rCVE-2025-46570 External Links:
- Wang et al. (2018) A. Wang, A. Singh, J. Michael, F. Hill, O. Levy, and S. R. Bowman GLUE: a multi-task benchmark and analysis platform for natural language understanding. In Proceedings of the 2018 EMNLP workshop BlackboxNLP: Analyzing and interpreting neural networks for NLP, pp. 353–355.
- Wang et al. (2025) J. Wang, J. Han, X. Wei, S. Shen, D. Zhang, C. Fang, R. Chen, W. Yu, and H. Chen KVCache cache in the wild: characterizing and optimizing KVCache cache at a large cloud provider. In 2025 USENIX Annual Technical Conference (USENIX ATC 25), External Links:
- Wu et al. (2024) B. Wu, R. Zhu, Z. Zhang, P. Sun, X. Liu, and X. Jin dLoRA: dynamically orchestrating requests and adapters for LoRA LLM serving. In 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI’24), pp. 911–927. External Links:
- Wu et al. (2026) G. Wu, Z. Li, Y. Zhang, Z. Zhang, J. Niu, Y. Wu, and Y. Zhang CachePrune: privacy-aware and fine-grained kv cache sharing for efficient llm inference. arXiv preprint arXiv:2605.23640.
- Wu et al. (2025) G. Wu, Z. Zhang, Y. Zhang, W. Wang, J. Niu, Y. Wu, and Y. Zhang I know what you asked: prompt leakage via kv-cache sharing in multi-tenant llm serving. In Proceedings of the Network and Distributed System Security Symposium (NDSS),
- Xiao et al. (2023) G. Xiao, J. Lin, M. Seznec, J. Demouth, and S. Han SmoothQuant: accurate and efficient post-training quantization for large language models. In Proceedings of the 40th International Conference on Machine Learning (ICML),
- Yamamoto and Matsuura (2026) Y. Yamamoto and S. Matsuura Bit-flip vulnerability of shared kv-cache blocks in llm serving systems. arXiv preprint arXiv:2604.17249.
- Yao et al. (2025) J. Yao, H. Li, Y. Liu, S. Ray, Y. Cheng, Q. Zhang, K. Du, S. Lu, and J. Jiang CacheBlend: fast large language model serving for RAG with cached knowledge fusion. In Proceedings of the Twentieth European Conference on Computer Systems (EuroSys ’25), External Links:
- Zheng et al. (2024a) L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng SGLang: efficient execution of structured language model programs. In Advances in Neural Information Processing Systems, Vol. 37, pp. 62557–62583. External Links:
- Zheng et al. (2024b) X. Zheng, H. Han, S. Shi, Q. Fang, Z. Du, X. Hu, and Q. Guo InputSnatch: stealing input in llm services via timing side-channel attacks. arXiv preprint arXiv:2411.18191.
- Zhong et al. (2024) Y. Zhong, S. Liu, J. Chen, J. Hu, Y. Zhu, X. Liu, X. Jin, and H. Zhang DistServe: disaggregating prefill and decoding for goodput-optimized large language model serving. In 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI’24),
