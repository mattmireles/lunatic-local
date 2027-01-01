# Grammar-as-a-Drafter: More Tokens per Speculative Decoding Step on Grammar-Constrained Structured Outputs

> **Paper metadata**
>
> - **Authors:** John Zhang, Silky Arora
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-11-20; revision 2026-12-14
> - **Identifier:** arXiv:2611.28349v3
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2611.28349v3)
> - **Ingest source:** `README/Papers/pdfs/grammar-as-a-drafter-more-tokens-per-speculative-decoding-step-on-grammar-constrained-structured.pdf` ([PDF](https://arxiv.org/pdf/2611.28349))
> - **Source SHA-256:** `fc7ffd668c35fd29d3292f9de36ae441291241d396332161fa3e109e080328b3`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [Native Draft Architectures for Speculative Decoding in the Coding Era](./native-draft-architectures-for-speculative-decoding-in-the-coding-era.md) — Compare proposal quality with total verification work.
- [FLASHLight: Preserving Accepted Prefixes in Low-Bit Speculative Decoding](./flashlight-preserving-accepted-prefixes-in-low-bit-speculative-decoding.md) — Compare proposal quality with total verification work.
- **Papers:** [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](./medusa-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads.md) — cited in references (arXiv:2401.10774)
- **Papers:** [Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](./break-the-sequential-dependency-of-llm-inference-using-lookahead-decoding.md) — cited in references (arXiv:2402.02057)
- **Papers:** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — cited in references (arXiv:2503.01840)
- **Papers:** [SGLang: Efficient Execution of Structured Language Model Programs](./sglang-efficient-execution-of-structured-language-model-programs.md) — cited in references (arXiv:2312.07104)

---

# Grammar-as-a-Drafter: More Tokens per Speculative Decoding Step on Grammar-Constrained Structured Outputs

John Zhang<sup>_∗_</sup> Silky Arora

Google

> _∗_ Corresponding author: `johnqiangzhang@google.com`

Implementation: `https://github.com/vllm-project/vllm-torchtpu/pull/3321`

December 15, 2026

## Abstract

Speculative decoding speeds up generation by letting a lightweight drafter propose tokens that the target model verifies in one forward pass. Under structured outputs (JSON schemas, regular expressions, tool-call formats) the drafter works against a constraint it does not know: its proposals for keys, delimiters and indentation are often rejected or invalid. Meanwhile the grammar engine knows exactly which tokens must come next.

We present **Grammar-as-a-Drafter (GaaD)** , a technique that improves speculative decoding for structured outputs by making the grammar a second drafter. Before each verify step, the scheduler merges the drafter’s proposal with grammar-forced tokens (tokens uniquely determined by the grammar, i.e., out-degree 1 in the grammar automaton) into one draft row of width _K_ (which can exceed the drafter’s proposal length _KM_ ): proposed tokens that match the forced token are promoted to `GRAMMAR` , the proposal is truncated where it disagrees, and grammar tokens fill the remaining slots. The verify step accepts `GRAMMAR` drafts without computing their logits, so GaaD composes with any drafter and adds no kernel and no compilation on the critical path. Accepting a `GRAMMAR` draft with probability 1 gives up the lossless guarantee of standard speculative decoding: every output still satisfies the grammar, but the grammar fixes text, not tokens, so committing the canonical tokenization of forced text changes the output distribution at and after `GRAMMAR` slots relative to grammar-masked decoding of the target.

We implement GaaD in three serving engines—vLLM on TPU ( `vllm-torchtpu` ), an independent Rust serving runtime on TPU v7x, and upstream `vLLM` on an NVIDIA A100-80GB GPU—and evaluate it across MTP, DFlash, and n-gram drafters on four structured-output suites. On the JSON character-profile benchmark in `vllm-torchtpu` , GaaD raises the average acceptance length (tokens per verify step, including the bonus token) from 2.06 to 5.43 for MTP on Qwen3.5-0.8B (1.99 to 5.31 on Qwen3.5-35B-A3B), from 1.57 to 4.13 for DFlash, and from 1.30 to 3.64 for n-gram on Qwen3-4B, decoding 2.66–2.81 _×_ faster than the best configuration of each drafter alone at batch size 1 and 1.14–1.70 _×_ faster at batch size 64. In the Rust runtime, MTP with GaaD is 2.70 _×_ faster on Qwen3.5-0.8B and 2.59 _×_ faster on Qwen3.5-397B-A17B-FP8, retaining 2.29–2.38 _×_ at high concurrency. Across real-world JSON Schema benchmarks (JSONSchemaBench, BFCL v4 tool calling, and GSM8K JSON) under both greedy ( _T_ =0) and sampled ( _T_ =0.6) decoding, GaaD raises acceptance length on every workload, preserves downstream task accuracy, and yields 1.05–1.58 _×_ end-to-end speedups in the Rust runtime. On an NVIDIA A100-80GB GPU (Qwen3.5-9B), upstream `vLLM` reproduces the gain at 2.24 _×_ over MTP (2.97 _×_ over autoregressive decoding) at _B_ =1, 1.23 _×_ over MTP at _B_ =64, and 1.06–1.15 _×_ across the JSON Schema benchmarks at _B_ =16. Under mixed traffic, with a quarter to half of the requests structured, GaaD finishes the workload 1.03–1.23 _×_ sooner and each structured request 2.2–3.2 _×_ sooner in `vllm-torchtpu` , while plain-text requests sharing a batch see a 7–42% higher time per output token. We also show that grammar-masked greedy decoding can pick a non-canonical tokenization of forced text, so committing grammar drafts can yield a different, equally valid output that an fp32 reference rates equally likely.

## 1 Introduction

Structured outputs are now routine in LLM serving: function calls, JSON extraction and agent actions are generated under a grammar that the engine enforces with a token mask [8, 28, 33]. Speculative decoding is equally routine: a drafter—an n-gram table [25], an MTP head [11], EAGLE [17, 18], or a block-diffusion model such as DFlash [5]—proposes several tokens, and the target model verifies them in one forward pass [4, 15]. Engines combine the two by masking the target’s logits at every draft position with the grammar’s bitmask.

The combination leaves performance on the table. The drafter does not see the grammar, so on the deterministic parts of a structured output—keys, quotes, colons, indentation—it often proposes tokens the grammar forbids or spells the text differently, and those drafts are rejected. At the same time, the grammar engine knows the next tokens with certainty: in our character-profile JSON benchmark (Section 5), which has ten value fields, every key and delimiter is fixed and only the values are chosen by the model. Each step thus pays for a draft that is partly wrong while the right tokens are available on the host.

**Grammar-as-a-Drafter (GaaD)** closes this gap by treating the grammar as a second drafter. For each request and step, the scheduler builds one draft row from the drafter’s proposal and the grammar. Drafter tokens that match the forced tokens are kept, the proposal is cut where it leaves the forced path, and forced tokens fill the rest of the row (Figure 2). Every slot carries its provenance, `MODEL` or `GRAMMAR` . The verify step that the engine already runs processes the row, with one change: it accepts `GRAMMAR` slots.

The verify step accepts `GRAMMAR` drafts without comparing them with the target, so it skips their logits and the row can be wider than the drafter’s proposal. Accepting grammar drafts is attractive—the grammar admits no other text—but gives up the lossless guarantee of standard speculative decoding: the grammar fixes text, not tokenization, so committing canonical tokens for `GRAMMAR` slots changes the output distribution at and after them relative to grammar-masked decoding, under both sampling and (via tokenization drift) greedy decoding (Section 3.5). Under sampling, dropping forbidden drafts before verification (which vLLM already does) also shifts free-slot distributions (Section 7, Appendix E). Section 5.4 quantifies these output differences and Section 5.5 verifies downstream accuracy.

GaaD also subsumes jump-forward decoding [35, 36], which appends forced strings with a separate variable-length prefill. On an engine that compiles shapes ahead of time, such as vLLM on TPU, that prefill requires either extra compiled shapes or padding an additional forward pass to a precompiled bucket, and it discards the drafter’s proposals for the same positions (Figure 1). Writing forced strings as draft tokens avoids both: it reuses the verify step’s precompiled buckets with no extra forward pass and merges with the drafter’s proposal instead of discarding it.

This paper makes four contributions:

1. **GaaD** , a drafting technique that merges grammar-forced tokens with any drafter’s proposal in one draft row, with per-slot provenance. It is lightweight: it needs no new kernel and only a one-flag change to the verify step (Section 3).

2. **Three implementations across TPU and GPU** : in `vllm-torchtpu` [30, 32], composing with MTP, DFlash and n-gram drafters (Section 4); in an independent Rust serving runtime on TPU v7x with MTP (Section 5.3);<sup>1</sup> and in upstream `vLLM` on an NVIDIA A100-80GB GPU without custom CUDA kernels (Section 5.6).

3. **A comprehensive evaluation** across batch sizes, drafters, mixed traffic, and four structured-output benchmarks—character-profile JSON, JSONSchemaBench, BFCL v4 tool calling, and GSM8K JSON—covering greedy and sampled ( _T_ =0.6) decoding, downstream task accuracy, ablations separating grammar drafts from row width, and cross-hardware TPU/GPU scaling (Section 5).

4. **An analysis of tokenization drift** : why committing grammar drafts can change greedy output, confirmed against an fp32 reference (Sections 3.5 and 5.4, Appendix C).

## 2 Background

**Grammar-masked decoding.** A grammar engine such as XGrammar [8] keeps a matcher per request and, before each sampling step, computes a bitmask of the tokens the grammar allows next. The engine sets the logits of all other tokens to _−∞_ and samples. XGrammar can also return the _jump-forward string_ : the longest string the grammar forces from the matcher’s current state.

**Speculative decoding.** A drafter proposes up to _K_ tokens; the target model scores all of them in one forward pass over _K_ +1 positions, accepts a prefix of them, and samples one more token itself; rejection sampling keeps the output distribution that of the target [4, 15]. Under greedy decoding the accepted prefix is the longest one that matches the target’s own choices, and the output is identical to decoding without drafts. Drafters range from host-side n-gram lookup [25] to small models run on the accelerator [5, 11, 18]. With structured outputs, vLLM masks the target’s logits at each draft position with the bitmask the grammar gives after the preceding drafts, so the verify step enforces the grammar too [31].

**Static shapes on TPU.** `vllm-torchtpu` compiles the model ahead of time for a fixed set of token-count buckets ( _bucketization_ ) and pads each step to the nearest bucket. A verify step flattens every request’s draft row, up to _K_ drafts plus the bonus position, into one token batch padded to a bucket, so rows of any length up to _K_ reuse the same precompiled shapes with no extra forward pass. By contrast, a separate variable-length jump-forward prefill either adds new compiled shapes or pays for an extra padded forward pass on the critical path.

> 1The Rust runtime is internal and not publicly released at the time of writing; we use it only to corroborate results obtained in `vllm-torchtpu` .

Figure 1: Forced tokens as a separate prefill need a new shape per jump length and compete with drafts for the same positions. GaaD writes them into the draft row, which the verify step already handles.

## 3 Design

### 3.1 Grammar tokens as draft slots

For each running request, the scheduler builds a draft row of at most _K_ tokens. As in speculative decoding generally, _K_ is the number of draft tokens a row holds; we write _KM ≤ K_ for the model drafter’s share, and without GaaD _K_ = _KM_ . Each slot carries a flag: `MODEL` for a token proposed by a drafter, `GRAMMAR` for a token the grammar forces. The verify step treats `MODEL` slots as usual and accepts a `GRAMMAR` slot without comparing it with the target’s choice. The first rejected slot still rejects every slot after it. Because `GRAMMAR` slots are accepted without verification, the verify step only needs their forward pass to populate the KV cache and skips their LM-head computation.

### 3.2 The grammar’s own draft

From the current grammar state, GaaD builds the grammar’s draft in two steps: (1) query the grammar engine for the longest _jump-forward string_ uniquely forced before the next free choice, encode it with the canonical tokenization, and check that the grammar accepts every token in order (without retokenizing prior history; if nothing is forced or any token is rejected, the draft is empty); and (2) truncate the verified tokens to at most _K_ slots. Although a forced string may admit multiple tokenizations, GaaD always drafts this canonical one (Section 3.5).

### 3.3 Combining with a model drafter

A model drafter (MTP, DFlash or n-gram) proposes up to _KM ≤ K_ tokens (its maximum proposal length) without seeing the grammar. The planner merges the two drafts position by position, starting from the request’s committed grammar state; at each position it asks the grammar, from the state reached so far, whether it forces a token there (Figure 2):

1. **Both draft the same token.** At a forced position, if the model token equals the forced token, it is kept and flagged `GRAMMAR` .

2. **Only the model drafts.** At a free position the grammar forces no token. Here a model token allowed by the grammar is kept and flagged `MODEL` , and the verify step checks it as usual.

3. **Drafts disagree.** At the first model token that differs from the grammar’s token, or that the grammar does not allow, the planner truncates the model draft early and drops all remaining model tokens (which were conditioned on that discarded token anyway). This early truncation avoids wasting verify-step compute on invalid or mismatched model slots and frees the remaining row capacity for `GRAMMAR` tokens whenever the grammar forces a continuation.

4. **The grammar continues.** After the last kept model token, the planner keeps asking the grammar from the state reached there and appends each forced token, flagged `GRAMMAR` , until the grammar forces nothing or the row has _K_ slots.

A row of _K_ =8 with an MTP drafter proposing _KM_ =3 costs the drafter nothing extra, and the verify step computes logits only for the model slots and the bonus slot. During planning, the planner speculatively advances the grammar matcher over each planned token and rolls it back afterwards; the committed grammar state advances only over the tokens accepted in the verify step.

Because the model drafter proposes its tokens during step _t_ (on device for MTP and DFlash) before the host computes the grammar draft, both drafts start at the same position. The planner therefore cannot shift model tokens past a forced string—drafting _after_ a forced string would require an extra drafter pass on the critical path. Instead, whenever the drafter already predicts the forced tokens (common on fixed syntax), case 1 promotes them to `GRAMMAR` and keeps the drafter’s subsequent tokens for free.

**Why not mask the drafter directly?** Masking every drafter step faces three obstacles on accelerators such as TPU: (1) compiled autoregressive drafters (MTP) would need per-step bitmasks and _KM_ host–device syncs, coupling the grammar engine to every drafter; (2) block-parallel drafters (DFlash) predict all _KM_ tokens in one pass without intermediate sequential steps; and (3) free and forced tokens would compete for the same _KM_ neural slots while still paying verify LM-head logits on every slot. GaaD keeps every drafter unmodified, chains neural drafts with grammar continuations in a wider row ( _K > KM_ ), and skips LM-head logits on `GRAMMAR` slots.

Figure 2: Illustrative example of combining the grammar’s draft with a model drafter’s (Qwen tokenization, _KM_ =5, _K_ =7). Model tokens at free positions are kept as `M` , those that agree with a forced token as `G` ; the model draft stops where the two disagree, and forced tokens fill the remaining slots.

### 3.4 Synchronous row planning

To compute the jump-forward string for step _t_ +1, the host needs the grammar state after step _t_ ’s accepted tokens— which are only available once the device finishes step _t_ and returns them to the host. With GaaD enabled, step _t_ +1 therefore cannot overlap with step _t_ under asynchronous scheduling: the host waits for step _t_ ’s accepted tokens, advances the grammar matcher, plans the rows of step _t_ +1, and only then dispatches it, leaving the device idle while the host works (Figure 4 in Appendix A).

Because whether step _t_ +1 will hit a forced string is unknown until step _t_ ’s tokens arrive, both runtimes decide per batch: any batch containing a GaaD-eligible structured request runs synchronously (including plain-text requests sharing that batch), while plain-only batches— and structured batches without GaaD when using a device drafter (MTP or DFlash)—stay asynchronous. With host-side n-gram drafting or GaaD alone, `vllm-torchtpu` disables asynchronous scheduling engine-wide. Section 5.4 and Appendices B–D measure this synchronization cost, including its impact on plain-text requests under mixed traffic.

### 3.5 What grammar drafts change

A grammar constrains text, whereas the model generates tokens, and the same forced string can admit multiple valid tokenizations. Under a grammar mask, greedy decoding picks the highest-logit valid prefix token, which need not match the tokenizer’s canonical encoding. Because GaaD commits canonical tokens for `GRAMMAR` slots (except when a row ends mid-string and the target samples the bonus token under the mask), every subsequent step is conditioned on the canonical tokenization instead of the model’s own choice.

This choice can be fragile. For Qwen3.5-0.8B on our workload, an fp32 CPU reference (Hugging Face Transformers, Appendix C) scores a single space barely above the canonical three spaces after `{\n` (logits 16.88 vs. 16.63, a margin of 0.25; Qwen’s tokenizer merges the fourth space with the quote into `␣"` ). Greedy decoding picks the single space and continues that finer tokenization (four single-space tokens, `"house"` as `"h` _|_ `ous` _|_ `e` ), emitting about 40% more tokens overall.

Both tokenizations spell valid text, so neither is an error; in fact, the canonical tokenization matches the tokenizer’s encoding of training text [3, 7, 29] and is more compact. However, accepting canonical `GRAMMAR` slots without verification replaces the target’s distribution over tokenizations (and the values conditioned on it), which is where GaaD departs from lossless speculative decoding. We call this effect _tokenization drift_ : GaaD and the drafter alone can produce different valid outputs, and because canonical tokenization uses fewer tokens, part of GaaD’s speedup comes from it.

## 4 Implementation in vLLM on TPU

We implement GaaD in `vllm-torchtpu` [30] on top of vLLM 0.33, touching only the scheduler, step loop, speculative-decoding metadata, and rejection sampler, with no new kernel and no critical-path compilation. Before allocating tokens, the scheduler plans each eligible request’s row (up to width _K_ , keeping _KM_ model drafts) and attaches per-slot flags; with MTP or DFlash, asynchronous scheduling stays enabled and only batches holding a GaaD-eligible request commit synchronously (Section 3.4). On the worker, LM-head logits are computed only for `MODEL` and bonus slots (mapping to pre-warmed smaller token buckets), and both greedy and random rejection samplers accept `GRAMMAR` slots unconditionally. Full architecture and implementation details appear in Appendix A.

## 5 Evaluation

### 5.1 Setup

**Implementations.** We evaluate GaaD in two serving engines. `vllm-torchtpu` [32] is vLLM’s TPU backend, written in Python on TorchTPU ( `torch.compile` ) with JAX/Pallas kernels, with GaaD as described in Section 4. The second is a serving runtime written in Rust that executes ahead-of-time exported StableHLO programs through the PJRT C API; it implements the same planning rule, row width, drafter share and LM-head skip, and runs a step synchronously whenever its batch holds a GaaD-eligible structured request (keeping MTP alone asynchronous). The two share the model weights, the tokenizer, XGrammar, and the workload, but differ in everything else, so a result that holds in both is a property of GaaD rather than of one engine.

**Platform.** One TPU v7x slice of four chips (eight TensorCores, topology 2x2x1) for both engines. Tensor parallelism is 1 for Qwen3.5-0.8B and Qwen3-4B, 4 for Qwen3.5-35B-A3B and 8 for Qwen3.5-397B-A17B-FP8.

**Models and drafters.** MTP with Qwen3.5-0.8B and Qwen3.5-35B-A3B ( `vllm-torchtpu` ), and with Qwen3.5-0.8B and Qwen3.5-397B-A17B-FP8 (Rust runtime); DFlash [5] (the z-lab checkpoint, block size 16) and n-gram with Qwen3-4B [34] ( `vllm-torchtpu` ). Each drafter alone uses its usual _K_ = _KM_ : 3 for MTP and 7 for DFlash and n-gram. With GaaD, in both engines, _K_ =8 and the drafter keeps its _KM_ , as in the Rust runtime’s default.

**Workload.** The JSON character-profile benchmark [35]: 50 prompts, cycled to 256 requests for Table 1 and the Rust runtime and to 64 for the output comparison, each answered under a regular expression for a JSON object with eleven fixed keys (one of them, `wand` , holds a nested object) and fixed indentation, whose ten value fields are four enumerations, one number and five free-text strings; greedy decoding, at most 256 output tokens, prefix caching off.

**Arms.** We compare no-GaaD against GaaD on a best-against-best basis. The baseline is each drafter alone at its standard _K_ = _KM_ , using the faster of synchronous and asynchronous scheduling at each batch size (n-gram drafts on the host and runs synchronously only; MTP runs asynchronously in both TPU engines). GaaD keeps the same _KM_ , widens the row to _K_ =8, and runs synchronously on structured batches (Section 3.4). Two ablations isolate the two changes: the drafter alone with _K_ =8 (MTP, asynchronous), and GaaD constrained to _K_ = _KM_ .

**Metrics.** We report two metrics. _Average acceptance length τ_ [17] is total output tokens divided by total target forward passes—equivalently, the average number of accepted draft tokens per verify step plus the bonus token. _Speedup_ is the baseline’s end-to-end wall time divided by GaaD’s on the same request set at the same maximum concurrency _B_ (measured after warm-up; median of multiple passes in `vllm-torchtpu` ).

### 5.2 GaaD with model drafters

Table 1 is the main result. With only the drafters, acceptance length reaches _τ_ = 1.30–2.06. With GaaD the drafter keeps its _KM_ slots and the grammar fills the rest of a row of 8: _τ_ rises to 5.26–5.43 with MTP, 4.11–4.13 with DFlash and 3.61–3.64 with n-gram, at every batch size. Against the best configuration of each drafter alone, decoding is 2.68 _×_ (MTP, Qwen3.5-0.8B), 2.81 _×_ (MTP, Qwen3.5-35B-A3B), 2.66 _×_ (DFlash) and 2.75 _×_ (n-gram) faster at _B_ =1, 1.44–2.09 _×_ faster at _B_ =16 and 1.14–1.70 _×_ faster at _B_ =64 (Figure 3). Wall time is computed as the number of output tokens divided by _τ_ , and multiplied by the wall time each request step takes (a request step is one verify step of one request). So the speedup is the product of three measured factors (Table 5 in Appendix B): the reference’s output tokens over GaaD’s, GaaD’s _τ_ over the reference’s, and the reference’s wall time per request step over GaaD’s. The first comes from tokenization (Section 3.5) and is 1.31–1.38 at every point: GaaD’s outputs are as long as the drafter alone’s in characters (within 1%) but use fewer tokens, because the drafter alone’s greedy output uses a finer tokenization of the same kind of text. The second is 2.62–2.81, also at every batch size. The third is below one everywhere, and the whole decline with _B_ is in it (Section 5.4). Section 5.3 shows the same trend in a second engine, and Section 5.4 examines why the gain shrinks with _B_ .

The ablations separate GaaD’s two changes. A wider row alone does not help: under the same asynchronous scheduling, MTP alone with _K_ =8 is 0.81–0.95 _×_ as fast as with _K_ =3 on Qwen3.5-0.8B and 0.67–0.89 _×_ on Qwen3.5-35B-A3B (with _K_ =7, synchronous, 0.84–0.98 _×_ on Qwen3.5-0.8B), so against MTP alone at the same _K_ =8, GaaD is 1.49–3.58 _×_ faster. Grammar drafts without a wider row help less: GaaD with _K_ = _KM_ is 1.03–2.52 _×_ faster than the best drafter alone, and GaaD with _K_ =8 is faster than with _K_ = _KM_ at every batch size.

Table 1: GaaD with model drafters in `vllm-torchtpu` (256 requests): average acceptance length _τ_ for the drafter alone ( _K_ = _KM_ ) versus with GaaD ( _K_ =8), and end-to-end speedup. _Best vs. best_ : GaaD ( _K_ =8) over the best drafter-alone baseline ( _K_ = _KM_ , faster of sync/async). _vs. K_ =8: GaaD ( _K_ =8) over MTP alone widened to _K_ =8 (async). _GaaD (K_ = _KM )_ : GaaD restricted to _K_ = _KM_ (grammar drafts without a wider row) over the best drafter-alone baseline.

| Drafter | Model | _B_ | _τ_ alone | _τ_ + GaaD | Speedup best vs. best | Speedup vs. _K_=8 | Speedup GaaD (_K_=_KM_) |
|---|---|---|---|---|---|---|---|
| MTP | Qwen3.5-0.8B | 1 | 2.06 | 5.43 | 2.68_×_ | 3.39_×_ | 1.85_×_ |
| MTP | Qwen3.5-0.8B | 4 | 2.06 | 5.43 | 1.85_×_ | 2.31_×_ | – |
| MTP | Qwen3.5-0.8B | 16 | 2.06 | 5.40 | 1.59_×_ | 1.96_×_ | 1.26_×_ |
| MTP | Qwen3.5-0.8B | 64 | 2.05 | 5.41 | 1.14_×_ | 1.49_×_ | 1.03_×_ |
| MTP | Qwen3.5-35B-A3B | 1 | 1.99 | 5.31 | 2.81_×_ | 3.58_×_ | – |
| MTP | Qwen3.5-35B-A3B | 16 | 1.99 | 5.29 | 1.44_×_ | 2.00_×_ | – |
| MTP | Qwen3.5-35B-A3B | 64 | 1.99 | 5.26 | 1.21_×_ | 1.81_×_ | – |
| DFlash | Qwen3-4B | 1 | 1.57 | 4.13 | 2.66_×_ | – | 2.48_×_ |
| DFlash | Qwen3-4B | 4 | 1.57 | 4.12 | 1.95_×_ | – | – |
| DFlash | Qwen3-4B | 16 | 1.57 | 4.11 | 1.60_×_ | – | 1.46_×_ |
| DFlash | Qwen3-4B | 64 | 1.57 | 4.12 | 1.27_×_ | – | 1.26_×_ |
| n-gram | Qwen3-4B | 1 | 1.30 | 3.64 | 2.75_×_ | – | 2.52_×_ |
| n-gram | Qwen3-4B | 16 | 1.30 | 3.61 | 2.09_×_ | – | 1.81_×_ |
| n-gram | Qwen3-4B | 64 | 1.30 | 3.62 | 1.70_×_ | – | 1.43_×_ |

Figure 3: Speedup of GaaD ( _K_ =8) over the best configuration of the drafter alone at each point, in `vllm-torchtpu` .

### 5.3 A second implementation in Rust

The Rust runtime reproduces the result in a second implementation (Table 2): MTP with GaaD is 2.70 _×_ faster than MTP alone on Qwen3.5-0.8B and 2.59 _×_ on Qwen3.5-397B-A17B-FP8 at concurrency 1. The gain also shrinks as concurrency grows, but much less steeply than in `vllm-torchtpu` : on the 0.8B model it is 2.38 _×_ at 64 concurrent requests and still 2.31 _×_ at 128, against 1.14 _×_ for MTP on the same model at _B_ =64 in `vllm-torchtpu` ; on the 397B model it is 2.29 _×_ at 32. As in `vllm-torchtpu` , GaaD emits 27.4–27.6% fewer output tokens than MTP alone on 0.8B and 22.8–23.0% fewer on 397B due to canonical tokenization of forced spans, producing identical text at concurrency 1 for 23 of 256 requests on 0.8B and 89 of 256 on 397B.

Table 2: Rust runtime: speedup of MTP + GaaD over MTP alone (MTP alone’s wall time over MTP + GaaD’s, for the same 256 requests) at each concurrency.

| Model | Conc. | Speedup |
|---|---|---|
| Qwen3.5-0.8B | 1 | 2.70_×_ |
| Qwen3.5-0.8B | 16 | 2.43_×_ |
| Qwen3.5-0.8B | 64 | 2.38_×_ |
| Qwen3.5-0.8B | 128 | 2.31_×_ |
| Qwen3.5-397B-A17B-FP8 | 1 | 2.59_×_ |
| Qwen3.5-397B-A17B-FP8 | 8 | 2.27_×_ |
| Qwen3.5-397B-A17B-FP8 | 32 | 2.29_×_ |

### 5.4 Tokenization drift, batch scaling, mixed traffic, and host cost

**Output equivalence and tokenization drift.** Across all eight configurations in `vllm-torchtpu` ( _B ∈{_ 1 _,_ 16 _}_ , 64 requests), GaaD matches 0/64 outputs token-for-token and emits 24–28% fewer tokens; an fp32 CPU reference confirms that `vllm-torchtpu` ’s baseline follows the model’s own non-canonical greedy tokenization while GaaD emits canonical tokens. Every output satisfies the grammar, and under fp32 rescoring with canonical encoding neither side is systematically more likely (GaaD is more likely on 31/64 requests for both Qwen3.5-0.8B MTP and Qwen3-4B n-gram, median difference 0; full breakdown in Appendix C).

**Large-batch scaling, mixed traffic, and host cost.** The speedup decline with _B_ is not due to lower _τ_ (which stays constant across _B_ ), but to two per-step factors (Table 5, Appendix B): compute-bound wider verify rows ( _K_ =8 vs. _K_ =3) and synchronous Python/cross-process host overhead in `vllm-torchtpu` , which the Rust runtime avoids (retaining 2.38 _×_ vs. 1.14 _×_ at _B_ =64). Planning itself is cheap: 0.136 ms at _B_ =1 to 2.74 ms at _B_ =64, or 1.0–1.3% of step time (Table 6, Appendix D). Under mixed traffic (0–50% structured, Qwen3.5-0.8B MTP), plain-only batches remain asynchronous with unchanged TPOT (1.00–1.01 _×_ in Rust), while in shared batches (25–50% structured) plain requests pay +7–42% TPOT in `vllm-torchtpu` (+7–47% in Rust) and structured requests run 2.2–3.2 _×_ faster (1.59–1.88 _×_ lower TPOT in Rust), improving or preserving aggregate performance (1.03–1.23 _×_ faster total wall time in `vllm-torchtpu` , 0.94–1.03 _×_ throughput in Rust; Appendix D).

### 5.5 Multi-workload generalization, task accuracy, and sampling

To test GaaD beyond the fixed-indentation character-profile regex, Table 3 evaluates three real-world JSON Schema benchmarks spanning decreasing forced-token density in both engines: two subsets of JSONSchemaBench [10] ( `Glaiveai2K` and `Github_easy` , 128 diverse schemas each, Qwen3.5-0.8B), tool calling on BFCL v4 [23] ( `live_simple` , 256 requests, Qwen3.5-35B-A3B), and mathematical reasoning with strict JSON output ( `{"reasoning": ..., "answer": ...}` ) on GSM8K [6] (256 requests, Qwen3.5-35B-A3B), under both greedy decoding ( _T_ =0) and random sampling ( _T_ =0.6, top-_p_ =0.95).

Three findings emerge. First, **GaaD raises acceptance length across every workload and temperature** : in `vllm-torchtpu` , _τ_ increases by 1.29–1.64 _×_ across all eight pairs (from 2.93–3.38 to 3.97–5.28), even when both arms share the same JSON whitespace grammar so output token counts match within 1% (100.0% exact text match on `Glaiveai2K` at _B_ =1, 94.5% on BFCL at _T_ =0). Second, **downstream task accuracy is preserved** : when both arms share the whitespace grammar ( `vllm-torchtpu` ), BFCL v4 accuracy is identical at _T_ =0 (74.2% vs. 74.2%, _p_ =1.00) and improves at _T_ =0.6 (71.1% vs. 75.8%, _p_ =0.03), and GSM8K JSON accuracy is statistically indistinguishable at both temperatures (95.3% vs. 94.9%, _p_ =1.00; 89.8% vs. 90.6%, _p_ =0.87). In the Rust runtime, GaaD defaults to compact JSON (no optional whitespace, for longer jump-forward spans) while the baseline allows whitespace; GSM8K JSON accuracy remains indistinguishable (95.3% vs. 93.8%, _p_ =0.42; 90.2% vs. 94.1%, _p_ =0.10), while BFCL v4 shows a modest optional-field drift from compact formatting ( _−_ 3.9 pp, _p_ =0.08 at _T_ =0; _−_ 5.5 pp, _p_ =0.04 at _T_ =0.6) that disappears when both arms share whitespace rules. Third, **runtime overhead determines whether** _τ_ **gains translate to wall-time speedup on low-forced-token workloads** : in `vllm-torchtpu` , Python host synchronization and re-expanding logits before masking absorb the _τ_ gain at _B_ =16—yielding 1.05–1.18 _×_ on JSB and BFCL ( _T_ =0), breaking even (0.99–1.00 _×_ ) on `Github_easy` ( _B_ =16), BFCL ( _T_ =0.6), and GSM8K ( _T_ =0), and slowing to 0.82 _×_ on free-text-dominated GSM8K at _T_ =0.6. In the Rust runtime, where row compaction spans the full logits-mask-sample path with minimal host overhead, GaaD delivers positive wall-time speedups on all eight pairs: 1.36–1.58 _×_ on JSB, 1.32–1.36 _×_ on BFCL v4, and 1.05–1.08 _×_ even on GSM8K JSON.

Table 3: Multi-workload generalization, downstream task accuracy, and non-greedy sampling ( _T_ =0.6, top-_p_ =0.95) across both engines: MTP alone ( _K_ =3) versus MTP + GaaD ( _K_ =8, _KM_ =3). JSONSchemaBench (JSB) subsets use 128 requests (256 max tokens); BFCL v4 and GSM8K JSON use 256 requests (256 and 512 max tokens, respectively; valid JSON is 99.2–99.6% across all 35B runs). _p_ is the two-sided exact McNemar test on paired task accuracy.

**JSB / Glaiveai2K · Qwen3.5-0.8B** · $B=1$, $T=0.0$ · $\tau$ (MTP $\to$ GaaD): $2.93 \to 3.97$

$$
\begin{array}{lcc}
& \text{Spd} & \text{Acc. }(p) \\
\text{vllm-torchtpu} & 1.09\times & \text{—} \\
\text{Rust runtime} & 1.58\times & \text{—}
\end{array}
$$

**JSB / Glaiveai2K · Qwen3.5-0.8B** · $B=16$, $T=0.0$ · $\tau$ (MTP $\to$ GaaD): $3.12 \to 4.01$

$$
\begin{array}{lcc}
& \text{Spd} & \text{Acc. }(p) \\
\text{vllm-torchtpu} & 1.05\times & \text{—} \\
\text{Rust runtime} & 1.49\times & \text{—}
\end{array}
$$

**JSB / Github_easy · Qwen3.5-0.8B** · $B=1$, $T=0.0$ · $\tau$ (MTP $\to$ GaaD): $3.19 \to 4.58$

$$
\begin{array}{lcc}
& \text{Spd} & \text{Acc. }(p) \\
\text{vllm-torchtpu} & 1.18\times & \text{—} \\
\text{Rust runtime} & 1.53\times & \text{—}
\end{array}
$$

**JSB / Github_easy · Qwen3.5-0.8B** · $B=16$, $T=0.0$ · $\tau$ (MTP $\to$ GaaD): $3.38 \to 4.70$

$$
\begin{array}{lcc}
& \text{Spd} & \text{Acc. }(p) \\
\text{vllm-torchtpu} & 1.00\times & \text{—} \\
\text{Rust runtime} & 1.36\times & \text{—}
\end{array}
$$

**BFCL v4 (live_simple) · Qwen3.5-35B-A3B** · $B=16$, $T=0.0$ · $\tau$ (MTP $\to$ GaaD): $3.35 \to 5.27$

$$
\begin{array}{lcc}
& \text{Spd} & \text{Acc. }(p) \\
\text{vllm-torchtpu} & 1.08\times & 74.2 \to 74.2\% (1.00) \\
\text{Rust runtime} & 1.32\times & 73.8 \to 69.9\% (0.08)
\end{array}
$$

**BFCL v4 (live_simple) · Qwen3.5-35B-A3B** · $B=16$, $T=0.6$ · $\tau$ (MTP $\to$ GaaD): $3.22 \to 5.28$

$$
\begin{array}{lcc}
& \text{Spd} & \text{Acc. }(p) \\
\text{vllm-torchtpu} & 0.99\times & 71.1 \to 75.8\% (0.03) \\
\text{Rust runtime} & 1.36\times & 73.4 \to 68.0\% (0.04)
\end{array}
$$

**GSM8K JSON · Qwen3.5-35B-A3B** · $B=16$, $T=0.0$ · $\tau$ (MTP $\to$ GaaD): $3.33 \to 4.89$

$$
\begin{array}{lcc}
& \text{Spd} & \text{Acc. }(p) \\
\text{vllm-torchtpu} & 1.00\times & 95.3 \to 94.9\% (1.00) \\
\text{Rust runtime} & 1.08\times & 95.3 \to 93.8\% (0.42)
\end{array}
$$

**GSM8K JSON · Qwen3.5-35B-A3B** · $B=16$, $T=0.6$ · $\tau$ (MTP $\to$ GaaD): $3.21 \to 4.36$

$$
\begin{array}{lcc}
& \text{Spd} & \text{Acc. }(p) \\
\text{vllm-torchtpu} & 0.82\times & 89.8 \to 90.6\% (0.87) \\
\text{Rust runtime} & 1.05\times & 90.2 \to 94.1\% (0.10)
\end{array}
$$

### 5.6 Cross-hardware validation on NVIDIA GPU

To verify that GaaD is not TPU-specific, we ported the same planner and one-flag rejection rule to upstream `vLLM` (v0.34.0) on a single NVIDIA A100-SXM4-80GB GPU. The GPU integration requires no custom CUDA kernels: the Triton rejection sampler checks a per-position draft flag ( `GRAMMAR` accepts unconditionally; `EMPTY` rejects and samples the bonus token), the scheduler skips `fill_bitmask` on `GRAMMAR` and trailing `EMPTY` slots, and short draft rows are padded to uniform length _K_ with `EMPTY` slots so full decode CUDA graphs continue to hit.

Table 4 reports Qwen3.5-9B results across all four benchmarks. On character-profile regex, MTP + GaaD achieves 2.24 _×_ wall-time speedup over MTP alone (2.97 _×_ over autoregressive decoding) at _B_ =1, and 1.39 _×_ over MTP (1.45 _×_ over autoregressive) at _B_ =16. At _B_ =64, where verifying _K_ =3 model drafts crosses the A100 compute roofline and makes MTP alone slower than autoregressive decoding (0.87 _×_ ), GaaD recovers a net speedup over both baselines: 1.23 _×_ over MTP and 1.07 _×_ over autoregressive decoding. Across the multi-workload JSON Schema suite at _B_ =16, MTP + GaaD delivers consistent wall-time speedups of 1.06 _×_ on JSB/ `Glaiveai2K` , 1.12–1.15 _×_ on BFCL v4 ( _T_ =0 and _T_ =0.6), and 1.15 _×_ on GSM8K JSON at both temperatures, confirming that the same draft-row mechanism transfers directly to GPU serving.

Table 4: Cross-hardware validation on one NVIDIA A100-SXM4-80GB in upstream `vLLM` (v0.34.0, Qwen3.5-9B): autoregressive baseline, MTP ( _K_ =3), and MTP + GaaD ( _K_ =8, _KM_ =3). JSON Schema workloads disable optional whitespace on both arms; valid output is 98.4–100.0% across all runs.

| Workload | _B_ | _T_ | Base (s) | MTP (s) | MTP+GaaD (s) | Spd (vs. MTP / Base) |
|---|---|---|---|---|---|---|
| Character-profile (64 req) | 1 | 0.0 | 111.41 | 84.07 | 37.50 | 2.24_×_ / 2.97_×_ |
| Character-profile (128 req) | 16 | 0.0 | 26.43 | 25.40 | 18.28 | 1.39_×_ / 1.45_×_ |
| Character-profile (128 req) | 64 | 0.0 | 15.62 | 18.05 | 14.64 | 1.23_×_ / 1.07_×_ |
| JSB / Glaiveai2K (128 req) | 16 | 0.0 | — | 7.97 | 7.50 | 1.06_×_ / — |
| BFCL v4 (256 req) | 16 | 0.0 | — | 13.46 | 11.98 | 1.12_×_ / — |
| BFCL v4 (256 req) | 16 | 0.6 | — | 13.72 | 11.93 | 1.15_×_ / — |
| GSM8K JSON (256 req) | 16 | 0.0 | — | 8.63 | 7.53 | 1.15_×_ / — |
| GSM8K JSON (256 req) | 16 | 0.6 | — | 9.93 | 8.67 | 1.15_×_ / — |

## 6 Related Work

**Constrained decoding.** Outlines [33] and SynCode [28] compile grammars to automata and mask logits per step; XGrammar [8] makes the mask nearly free and provides the jump-forward strings GaaD uses, and XGrammar-2 [16] extends it to dynamic agentic schemas via tag-triggered dispatch and cross-grammar caching. DOMINO [1] aligns grammar constraints with subword tokens and uses speculative lookahead to make constrained decoding cheap; it argues that constraining text without regard to tokenization distorts the model’s output, a phenomenon formalized by canonical tokenization theory [3, 7, 29] and quantified for grammar drafts in our tokenization-drift measurements. Grammar-aligned decoding [22] further shows that local per-step masking distorts the true grammar-conditional distribution in autoregressive decoding, and recent work extends this impossibility result to speculative decoding via future-validity (Φ) estimation [20], motivating our discussion of distribution preservation (Appendix E).

**Jump-forward and fast-forward tokens.** SGLang’s compressed FSM [35, 36] introduced separate-extend jump-forward decoding, later removed by maintainers who noted it should instead be built via speculative decoding [26]; Outlines coalescence [13] merges deterministic paths and notes tokenization-induced distribution shifts; llguidance [12] exposes fast-forward tokens. Two concurrent works also serve constraint-forced tokens as speculative drafts: FactorSpec [27] compiles JSON schemas and relational constraints into factor graphs with lossless tree verification and full logit evaluation, and `colibri` [24] drafts lossless grammar spans for single-request local MoE inference. In contrast, GaaD targets general CFGs/regexes in batched serving within one static fixed-width row ( _K > KM_ ) fitting TPU buckets and GPU CUDA graphs, fuses model/lookup drafts with grammar continuations at the slot level, skips LM-head logits on `GRAMMAR` slots, and characterizes batch scaling, mixed traffic, and tokenization drift.

**Speculative decoding.** Draft models [4, 15], Medusa [2], EAGLE [17, 18], MTP [11], DFlash [5], SpecInfer [19], lookahead [9] and prompt-lookup [25] decoding propose tokens from a model or from the context. GaaD adds a symbolic source whose tokens the verify step accepts without computing their logits.

**Serving systems.** vLLM [14, 31] and TensorRT-LLM [21] support structured outputs together with speculative decoding; vLLM masks the verify step’s logits at every draft position. GaaD reuses that verify step as the jump-forward mechanism.

## 7 Limitations

**Mixed traffic.** Batches containing a structured request run synchronously (Section 3.4), raising plain-text TPOT in shared batches by 7–42% in `vllm-torchtpu` and 7–47% in Rust while accelerating structured requests by 1.6–3.2 _×_ (Section 5.4). **Not lossless.** Accepting canonical `GRAMMAR` drafts with probability 1 alters token boundaries at forced positions (Section 3.5); while every output is grammar-valid, fp32 rescoring is balanced (Appendix C), and BFCL v4 and GSM8K JSON accuracy is preserved at _T_ =0 and _T_ =0.6 (Section 5.5), strict distribution identity requires verifying `GRAMMAR` slots. **Workload regime.** Speedup scales with forced-token density; free-text-dominated schemas (e.g., GSM8K) narrow or regress at large _B_ when host sync and a fixed wide row ( _K_ =8) outweigh the _τ_ gain. Asynchronous lookahead, batch-adaptive _K_ , and distribution-preserving sampling are discussed in Appendix E.

## 8 Conclusion

On structured outputs, a speculative drafter wastes much of its row on tokens the grammar already knows. Grammar-as-a-Drafter writes those tokens into the row itself, merged with the drafter’s proposal, in a row wider than the drafter fills, and accepted without computing their logits. On the JSON character-profile benchmark in `vllm-torchtpu` , it raises average acceptance length to 3.6–5.4 for MTP, DFlash, and n-gram drafters and decodes up to 2.8 _×_ faster than the best configuration of each drafter alone; an independent Rust runtime reproduces the speedup with MTP up to 397B parameters (2.59–2.70 _×_ at concurrency 1, and 2.29–2.38 _×_ at high concurrency), and upstream `vLLM` on an NVIDIA A100-80GB GPU confirms cross-hardware transfer on Qwen3.5-9B (2.24 _×_ over MTP at _B_ =1 and 1.23 _×_ at _B_ =64). Across real-world JSON Schema suites (JSONSchemaBench, BFCL v4, and GSM8K JSON) under both greedy and sampled ( _T_ =0.6) decoding, GaaD preserves downstream task accuracy while delivering 1.05–1.58 _×_ speedups in Rust on TPU and 1.06–1.15 _×_ on A100. For structured outputs, the grammar is the cheapest drafter an engine has.

## AI Use Statement

AI coding and writing assistants were used to help draft code, run benchmark automation, and polish prose; all technical claims, experiments, and final text were verified by the authors.

## References

- [1] Luca Beurer-Kellner, Marc Fischer, and Martin Vechev. Guiding LLMs the right way: Fast, noninvasive constrained generation. In _International Conference on Machine Learning (ICML)_ , 2024. arXiv:2403.06988.

- [2] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In _International Conference on Machine Learning (ICML)_ , 2024. arXiv:2401.10774.

- [3] Ivi Chatzi, Nina Corvelo Benz, Stratis Tsirtsis, and Manuel Gomez-Rodriguez. Tokenization multiplicity leads to arbitrary price variation in LLM-as-a-service. _arXiv preprint arXiv:2506.06446_ , 2025.

- [4] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling. _arXiv preprint arXiv:2302.01318_ , 2023.

- [5] Jian Chen, Yesheng Liang, and Zhijian Liu. DFlash: Block diffusion for flash speculative decoding. In _International Conference on Machine Learning (ICML)_ , 2026. arXiv:2602.06036, `https://github.com/z-lab/dflash` .

- [6] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems. _arXiv preprint arXiv:2110.14168_ , 2021.

- [7] Marco Cognetta and Naoaki Okazaki. Tokenization as finite-state transduction. _Computational Linguistics_ , 51(4):1119–1149, 2025. arXiv:2410.15696.

- [8] Yixin Dong, Charlie F. Ruan, Yaxing Cai, Ruihang Lai, Ziyi Xu, Yilong Zhao, and Tianqi Chen. XGrammar: Flexible and efficient structured generation engine for large language models. In _Proceedings of Machine Learning and Systems (MLSys)_ , 2025. arXiv:2411.15100.

- [9] Yichao Fu, Peter Bailis, Ion Stoica, and Hao Zhang. Break the sequential dependency of LLM inference using lookahead decoding. In _International Conference on Machine Learning (ICML)_ , 2024. arXiv:2402.02057.

- [10] Saibo Geng, Hudson Cooper, Michał Moskal, Samuel Jenkins, Julian Berman, Nathan Ranchin, Robert West, Eric Horvitz, and Harsha Nori. JSONSchemaBench: A rigorous benchmark of structured outputs for language models. _arXiv preprint arXiv:2501.10868_ , 2025.

- [11] Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, and Gabriel Synnaeve. Better & faster large language models via multi-token prediction. In _International Conference on Machine Learning (ICML)_ , 2024.

- [12] Guidance AI. llguidance: Super-fast structured outputs. `https://github.com/guidance-ai/llguidance` , 2024.

- [13] Will Kurt. Coalescence: Making LLM inference 5x faster. .txt blog, `https://blog.dottxt.ai/coalescence.html` , 2024. Accessed November 2026.

- [14] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In _ACM Symposium on Operating Systems Principles (SOSP)_ , 2023.

- [15] Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In _International Conference on Machine Learning (ICML)_ , 2023.

- [16] Linzhang Li, Yixin Dong, Guanjie Wang, Ziyi Xu, Alexander Jiang, and Tianqi Chen. XGrammar-2: Dynamic and efficient structured generation engine for agentic LLMs. In _ACM Conference on AI and Agentic Systems (CAIS)_ , 2026. arXiv:2601.04426.

- [17] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE: Speculative sampling requires rethinking feature uncertainty. In _International Conference on Machine Learning (ICML)_ , 2024.

- [18] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2025. arXiv:2503.01840.

- [19] Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, and Zhihao Jia. SpecInfer: Accelerating generative large language model serving with tree-based speculative inference and verification. In _ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)_ , 2024.

- [20] Wenhua Nie, Zijie Meng, Kun Zou, Zheng Lin, Ziwei Li, Haoran Zheng, Jyh-Shing Roger Jang, and Hao Zhang. Future validity is the missing statistic: From impossibility to Φ-estimation for grammar-faithful speculative decoding. _arXiv preprint arXiv:2605.07698_ , 2026.

- [21] NVIDIA. TensorRT-LLM. `https://github.com/NVIDIA/TensorRT-LLM` , 2023.

- [22] Kanghee Park, Jiayu Wang, Taylor Berg-Kirkpatrick, Nadia Polikarpova, and Loris D’Antoni. Grammar-aligned decoding. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2024. arXiv:2405.21047.

- [23] Shishir G. Patil, Huanzhi Mao, Fanjia Yan, Charlie Cheng-Jie Ji, Vishnu Suresh, Ion Stoica, and Joseph E. Gonzalez. The berkeley function calling leaderboard (BFCL): From tool use to agentic evaluation of large language models. In _International Conference on Machine Learning (ICML)_ , 2025.

- [24] Fabio Rovai. Grammar-forced speculative drafts in colibri. `https://github.com/JustVugg/colibri/pull/70` , 2026. Pull request #70, merged July 2026.

- [25] Apoorv Saxena. Prompt lookup decoding. `https://github.com/apoorvumang/prompt-lookup-decoding` , 2023.

- [26] SGLang Project. Misc clean up; remove the support of jump forward. `https://github.com/sgl-project/sglang/pull/4032` , 2025. Pull request #4032, merged March 2025.

- [27] Jianchang Su, Dawei Xiang, and Wei Zhang. FactorSpec: Serving exact relational constraints as speculative drafts. _arXiv preprint arXiv:2611.02297_ , 2026.

- [28] Shubham Ugare, Tarun Suresh, Hangoo Kang, Sasa Misailovic, and Gagandeep Singh. SynCode: LLM generation with grammar augmentation. _Transactions on Machine Learning Research (TMLR)_ , 2025. arXiv:2403.01632.

- [29] Tim Vieira, Tianyu Liu, Clemente Pasti, Yahya Emara, Brian DuSell, Benjamin LeBrun, Mario Giulianelli, Juan Luis Gastaldi, Timothy J. O’Donnell, and Ryan Cotterell. Language models over canonical byte-pair encodings. In _International Conference on Machine Learning (ICML)_ , 2025. arXiv:2506.07956.

- [30] vLLM Project. [Structured Decoding][SpecDecode] Implement Grammar-as-a-Draft (GaaD) on v0.33.0. `https://github.com/vllm-project/vllm-torchtpu/pull/3321` , 2026. Pull request #3321.

- [31] vLLM Project. vLLM structured output manager. `https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/structured_output/__init__.py` , 2026. Grammar bitmask over speculative draft tokens, v0.33.0.

- [32] vLLM Project. vLLM TorchTPU. `https://github.com/vllm-project/vllm-torchtpu` , 2026.

- [33] Brandon T. Willard and Rémi Louf. Efficient guided generation for large language models. _arXiv preprint arXiv:2307.09702_ , 2023.

- [34] An Yang et al. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_ , 2025.

- [35] Liangsheng Yin, Ying Sheng, and Lianmin Zheng. Fast JSON decoding for local LLMs with compressed finite state machine. LMSYS Org Blog, `https://lmsys.org/blog/2024-02-05-compressed-fsm/` , February 2024.

- [36] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. SGLang: Efficient execution of structured language model programs. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2024. arXiv:2312.07104.

## A System Architecture and Implementation Details

Figure 4 illustrates how GaaD integrates into the serving loop of `vllm-torchtpu` [32] on top of vLLM 0.33. The implementation touches the scheduler, the engine’s step loop, the speculative-decoding metadata, and the rejection sampler; it adds no kernel, and the graphs it uses are compiled at start-up rather than on the critical path.

Figure 4: GaaD in the engine. The scheduler plans each row from the grammar state and the drafter’s proposal before the step is dispatched; the worker runs the verify step on token buckets compiled at start-up and accepts `G` slots.

**Scheduler.** The scheduler plans every running request’s row before it allocates tokens, and the row replaces the request’s draft tokens. Requests are skipped while they are still prefilling, while a reasoning parser reports that the grammar does not yet apply, when they report log-probabilities or apply presence, frequency or repetition penalties, which we leave to drafters alone, or when the grammar has terminated. The scheduler sends the flags of each scheduled row to the worker in the scheduler output. The forced tokens reach the model through the same path as any draft tokens.

**Synchronous steps.** With MTP or DFlash, asynchronous scheduling stays on. The engine commits the step in flight before scheduling the next one whenever a running request is eligible for GaaD, so the scheduler plans that step from committed grammar state and the drafter’s proposals on the host; every other step stays asynchronous (Section 3.4). With n-gram or GaaD alone there are no device drafts to feed asynchronous steps, and asynchronous scheduling is off.

**Drafter share.** The speculative-decoding configuration sets the total row width _K_ , while GaaD’s configuration sets the drafter’s share _KM_ ; EAGLE-3 and MTP drafters run only _KM_ draft steps, and every request’s drafts are cut to _KM_ before planning.

**Verify step.** The worker computes target logits only for `MODEL` drafts and bonus slots, except in steps whose requests need every verify row, such as those with a minimum output length. It passes each draft’s flag to both the greedy and random rejection samplers, which accept a `GRAMMAR` draft without their usual test. Fewer logit rows map to smaller token buckets for the LM head and logits gather, which the engine warms at start-up along with the samplers’ flagged graph, so GaaD adds no compilation on the critical path.

## B Speedup Factor Decomposition and Large-Batch Scaling

Table 5 decomposes the best-vs.-best speedups of Table 1 at _B_ =1 and _B_ =64 into three multiplicative factors: reference-to-GaaD output tokens ( _Tokens_ ), GaaD-to-reference acceptance length ( _τ_ ), and reference-to-GaaD wall time per request step ( _Per step_ ).

Why does the gain shrink with batch size? Not because the grammar drafts stop being accepted— _τ_ stays at 5.26–5.43 with MTP, 4.11–4.13 with DFlash and 3.61–3.64 with n-gram at every _B_ in Table 1. Table 5 locates the decline: the tokenization and _τ_ factors do not change with _B_ , while the third factor, wall time per request step, falls from 0.73–0.80 at _B_ =1 to 0.31–0.46 at _B_ =64. Two main effects drive this decline:

1. **Wider verify rows.** Once the batch is large enough that the verify step is no longer memory-bandwidth bound, step time grows with the positions processed: MTP alone with _K_ =8 is only 0.81 _×_ as fast as with _K_ =3 at _B_ =64 on Qwen3.5-0.8B, and 0.67 _×_ on Qwen3.5-35B-A3B. GaaD’s grammar drafts still more than recover that cost (GaaD with _K_ =8 beats _K_ = _KM_ at every _B_ ), but the net margin narrows with _B_ . This holds in both engines (including Rust, Section 5.3), though it hardly affects DFlash and n-gram, whose rows grow only from 8 to 9 positions.

2. **Synchronous host overhead.** Because every batch on this workload holds a structured request, `vllm-torchtpu` runs every GaaD step synchronously (Section 3.4), exposing per-step Python scheduler and cross-process host work that grows with _B_ . The Rust runtime runs GaaD steps synchronously too (against an asynchronous MTP baseline) but has no Python scheduler or process boundary, so it retains more speedup at _B_ =64 on Qwen3.5-0.8B with MTP: 2.38 _×_ (Table 2) versus 1.14 _×_ in `vllm-torchtpu` .

At _B_ =64, part of the remaining per-request-step gap may also come from lower average batch fill near the tail of a run if GaaD shortens average requests more than the longest free-text-heavy requests; separating per-step time from batch fill requires counting engine steps (Appendix E).

Table 5: Factor decomposition of the best-vs.-best speedup of Table 1 at the endpoints _B_ =1 and _B_ =64 (intermediate batch sizes follow the same monotonic trend): reference-to-GaaD output tokens ( _Tokens_ ), GaaD-to-reference acceptance length ( _τ_ ), and reference-to-GaaD wall time per request step ( _Per step_ ), whose product equals _Speedup_ . _Reference_ : scheduling of the faster drafter-alone baseline.

| Drafter | Model | _B_ | Reference | Tokens | _τ_ | Per step | Speedup |
|---|---|---|---|---|---|---|---|
| MTP | Qwen3.5-0.8B | 1 | sync | 1.38 | 2.64 | 0.73 | 2.68_×_ |
| MTP | Qwen3.5-0.8B | 64 | sync | 1.38 | 2.64 | 0.31 | 1.14_×_ |
| MTP | Qwen3.5-35B-A3B | 1 | sync | 1.32 | 2.66 | 0.80 | 2.81_×_ |
| MTP | Qwen3.5-35B-A3B | 64 | async | 1.32 | 2.65 | 0.35 | 1.21_×_ |
| DFlash | Qwen3-4B | 1 | async | 1.31 | 2.62 | 0.77 | 2.66_×_ |
| DFlash | Qwen3-4B | 64 | sync | 1.31 | 2.62 | 0.37 | 1.27_×_ |
| n-gram | Qwen3-4B | 1 | sync | 1.32 | 2.81 | 0.74 | 2.75_×_ |
| n-gram | Qwen3-4B | 64 | sync | 1.31 | 2.79 | 0.46 | 1.70_×_ |

## C Output Equivalence and fp32 Reference Analysis

Across all eight drafter, model, and batch-size configurations in `vllm-torchtpu` ( _B ∈{_ 1 _,_ 16 _}_ , 64 requests), GaaD matches 0/64 outputs token-for-token against the drafter alone and emits 24–28% fewer tokens. This is not batching noise: at _B_ =1 the drafter alone produces identical outputs under both schedulers (64/64), and differences between schedulers at _B_ =16 (5–48 of 64 identical) begin inside model-chosen values, where bfloat16 arithmetic flips near-ties.

The difference is the tokenization drift of Section 3.5, which we confirm with an fp32 reference: Hugging Face Transformers on CPU, decoding Qwen3.5-0.8B greedily under the same grammar mask. For the first three prompts it produces, token for token, the finer-grained outputs `vllm-torchtpu` produces without GaaD; the margin between the two best allowed tokens is 0.25, 0.72 and 0.69 at the first indentation and 7.5–9.1 at the next two choices. `vllm-torchtpu` ’s baseline is therefore the model’s own greedy output, and GaaD’s shorter outputs are the canonical tokenization of the same syntax.

Overall the two outputs compare as follows. Every output of every arm matches the regular expression. GaaD and the drafter alone choose the same value for 85–96% of the enumeration fields, but for only 47–69% of the numbers and 50–74% of the free-text fields: once the tokenization differs, later choices differ too. Under the model itself, neither side is systematically more likely. Rescored by the fp32 reference with both texts encoded canonically, GaaD’s text is the more likely one for 31 of 64 requests with Qwen3.5-0.8B (MTP) and for 31 of 64 with Qwen3-4B (n-gram), and the median per-request difference is zero for both; the mean log-likelihood is _−_ 178.58 against _−_ 178.51 for Qwen3.5-0.8B and _−_ 137.51 against _−_ 135.03 for Qwen3-4B, where a few requests favour the drafter alone. Section 5.5 evaluates downstream task accuracy directly on tool calling and math reasoning.

## D Mixed Traffic and Host Planning Overhead

**Mixed traffic.** Because serving traffic mixes structured and unconstrained requests, we test whether GaaD hurts plain-text requests sharing an engine (Qwen3.5-0.8B with MTP, varying the structured share in `vllm-torchtpu` and keeping _N_ structured requests in flight among _c_ plain requests in the Rust runtime). Three findings hold across both engines. First, on **plain-only traffic** (0% structured), per-batch synchronization keeps plain requests asynchronous; in the Rust runtime plain TPOT is unchanged (1.00–1.01 _×_ ), and in `vllm-torchtpu` plain requests maintain the exact same acceptance length ( _τ_ = 3.49–3.51). Second, on **mixed traffic** (25–50% structured), plain requests in shared batches pay a modest TPOT penalty (+7–42% in `vllm-torchtpu` , +7–47% in Rust, on top of the slowdown structured requests already cause without GaaD), while structured requests finish 2.2–3.2 _×_ faster in `vllm-torchtpu` (1.59–1.88 _×_ lower TPOT in Rust). Third, **aggregate performance improves or holds** : total wall time is 1.03–1.23 _×_ faster in `vllm-torchtpu` under per-batch synchronization, and total output throughput stays within 0.94–1.03 _×_ in Rust. In short, GaaD shifts step time from plain requests to structured ones within a shared batch rather than adding net overhead.

**Host planning cost.** Planning itself is cheap (Table 6): 0.136 ms per engine step at _B_ =1, 0.91 ms at _B_ =16 and 2.74 ms at _B_ =64, or 1.0%, 1.3% and 1.2% of the step.

Table 6: Host time GaaD spends planning rows per engine step (MTP + GaaD on Qwen3.5-0.8B, _K_ =8, _KM_ =3, 256 requests, single-process engine), and its share of the engine step’s wall time, which includes prefill and the single-process engine’s synchronous overhead.

| _B_ | Planning, ms/step | Share of step |
|---|---|---|
| 1 | 0.136 | 1.0% |
| 16 | 0.910 | 1.3% |
| 64 | 2.743 | 1.2% |

## E Extended Discussion and Future Work

**Asynchronous grammar drafting.** Host-side synchronization is GaaD’s largest remaining overhead at high concurrency and under mixed traffic (Section 3.4 and Appendix D). Because a grammar draft depends only on the previous step’s accepted tokens, moving lightweight deterministic lookahead closer to the verify step—or isolating structured batches from unconstrained requests in the scheduler—would remove the synchronization penalty for both structured and plain traffic.

**Batch-adaptive row width** _K_ **.** Wider rows pay off most in the memory-bandwidth-bound regime (small _B_ ) and cost more as the verify step becomes compute-bound (Appendix B). Dynamically scheduling _K_ by batch size—wide at low concurrency and narrower at high concurrency—can preserve large-batch throughput while keeping low-latency gains.

**Distribution-preserving sampling and richer deterministic sources.** Under non-greedy sampling, accepting a single canonical tokenization alters the token-level distribution, and local per-step masking itself diverges from the exact grammar-conditional distribution without accounting for future validity [20, 22]; designing a rejection rule that aggregates probability mass across valid tokenizations of a forced string remains open. Finally, the same one-flag `GRAMMAR` slot generalizes beyond regex and JSON grammars to any deterministic span— such as fixed tool-call templates, API call skeletons, or constrained prompt copies—without changing the verify kernel.

**Grammar-masked drafters with GaaD.** In this work, the model drafter proposes tokens without seeing the grammar, so GaaD’s gains on forced stretches must offset drafts that the grammar forbids at open-choice positions. An alternative is to mask the drafter’s logits at each draft step—eliminating invalid proposals and raising acceptance at constrained choice points—while still using GaaD’s widened verify row ( _K > KM_ ) to absorb forced stretches longer than the drafter’s horizon _KM_ . Combining the two is expected to improve acceptance length _τ_ over either mechanism alone, especially on schemas with frequent constrained branching (such as optional keys, enums, typed literals, or flexible whitespace) where unmasked drafts incur higher rejection rates. The central systems trade-off on TPU depends on the drafter architecture (Section 3): masking autoregressive drafters such as MTP would require up to _KM_ host–device bitmask synchronizations that break fused draft loops, whereas block-parallel drafters such as DFlash predict all _KM_ tokens in a single pass without intermediate sequential steps. Evaluating selective or device-side draft masking—such as masking only the first draft step, skipping masks during deterministic `GRAMMAR` spans, or co-designing lightweight on-device grammar state tracking and mask generation—against unmasked GaaD and standalone grammar-masked drafting across diverse production schemas remains important future work.
