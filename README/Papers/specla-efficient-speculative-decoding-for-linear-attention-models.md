# SpecLA: Efficient Speculative Decoding for Linear-Attention Models

> **Paper metadata**
>
> - **Authors:** Zhibin Wang, Xuying Han, Zhaohua Yang, Fuliang Liu, Xue Li, Rong Gu, Sheng Zhong, Chen Tian
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-07-18
> - **Identifier:** arXiv:2607.16673v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2607.16673v1)
> - **Ingest source:** `README/Papers/pdfs/specla-efficient-speculative-decoding-for-linear-attention-models.pdf` ([PDF](https://arxiv.org/pdf/2607.16673))
> - **Source SHA-256:** `c3c65241e85d3f9e7ea639698821b3ef655e7b03844ed18423dfd2cbf85206b5`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — C · How does verification cost change with the row count and commit path?
- [CoPI: Efficient Near-State Replay for Speculative Decoding with Linear Attention](./copi-efficient-near-state-replay-for-speculative-decoding-with-linear-attention.md) — Compare accepted-input replay with snapshot restore and deferred state writes.
- [KVBuffer: IO-aware Serving for Linear Attention](./kvbuffer-io-aware-serving-for-linear-attention.md) — Compare accepted-input replay with snapshot restore and deferred state writes.
- **Papers:** [DASH: Drafting from Activations and State of Hybrids](./dash-drafting-from-activations-and-state-of-hybrids.md) — cites this paper (arXiv:2607.16673)
- **Papers:** [HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models](./hybridspec-throughput-aware-speculative-decoding-for-hybrid-gdn-moe-models.md) — cites this paper (arXiv:2607.16673)
- **Papers:** [LumoTree: Path-Parallel Speculative Verification for Hybrid Language Models](./lumotree-path-parallel-speculative-verification-for-hybrid-language-models.md) — cites this paper (arXiv:2607.16673)
- **Papers:** [Only Accepted Tokens Count: An Energy Accounting of Speculative Decoding Under Latency Targets](./only-accepted-tokens-count-an-energy-accounting-of-speculative-decoding-under.md) — cites this paper (arXiv:2607.16673)
- **Papers:** [PASTree: Pairwise-Scored Tree-Based Speculative Decoding for Block-Parallel Drafters](./pastree-pairwise-scored-tree-based-speculative-decoding-for-block-parallel-drafters.md) — cites this paper (arXiv:2607.16673)
- **Papers:** [PlateauTree: Hardware-Tile-Aligned Draft-Tree Speculative Decoding on Ascend NPUs](./plateautree-hardware-tile-aligned-draft-tree-speculative-decoding-on-ascend-npus.md) — cites this paper (arXiv:2607.16673)
- **Papers:** [ReaDy: Recurrent States as Dynamic Context for Speculative Drafting in Hybrid Linear Attention Large Language Models](./ready-recurrent-states-as-dynamic-context-for-speculative-drafting-in-hybrid-linear.md) — cites this paper (arXiv:2607.16673)
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cited in references (arXiv:2406.16858)
- **Papers:** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — cited in references (arXiv:2503.01840)
- **Papers:** [STree: Speculative Tree Decoding for Hybrid State-Space Models](./stree-speculative-tree-decoding-for-hybrid-state-space-models.md) — cited in references (arXiv:2505.14969)
- **Papers:** [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](./specinfer-accelerating-large-language-model-serving-with-tree-based-speculative.md) — cited in references (DOI 10.1145/3620666.3651335)

---

# SpecLA: Efficient Speculative Decoding for Linear-Attention Models

Zhibin Wang, Xuying Han, Zhaohua Yang, Fuliang Liu, Xue Li, Rong Gu, Sheng Zhong, Chen Tian

State Key Laboratory of Novel Software Technology, Nanjing University, Nanjing, China
Alibaba Group, Hangzhou, China

## Abstract

Linear-attention models replace the growing KV cache with recurrent states, but autoregressive decoding still reads, updates, and writes these states one token at a time. Speculative decoding can reduce this cost by verifying several draft tokens in one target pass, yet existing speculative systems are designed for Transformer KV caches. For stateful linear-attention targets, verification must follow recurrent dependencies across chains and branches, acceptance must update only the accepted state trajectory, and the drafter must avoid submitting candidates that waste stateful verification work. This paper presents SpecLA, a speculative decoding runtime for stateful linear-attention models. SpecLA verifies chains and trees with topology-aware kernels, stores compact factors produced during verification to recover accepted states, and uses confidence pruning plus a target-aligned EAGLE-style drafter to feed useful candidates to the verifier. On an NVIDIA H100 with a public GDN-1.3B target, SpecLA achieves up to 1.70× end-to-end speedup over autoregressive decoding.

## 1 Introduction

Autoregressive decoding remains a central bottleneck in large language model serving. Each generated token requires a target-model invocation, and for memory-bound decode paths the latency is dominated not only by arithmetic but also by cache access, state movement, synchronization, and kernel launch overheads [8, 19]. Speculative decoding attacks this bottleneck by separating generation into a fast draft stage and a target verification stage: a draft model proposes several future tokens, and the target model verifies them together while preserving the target distribution through posterior acceptance [4, 9]. This has become a practical acceleration strategy for Transformer serving, with follow-on systems using feature-level drafting, auxiliary draft heads, and tree-structured verification [1, 3, 10–12, 14, 23], because a submitted draft can be represented as a token-indexed extension of the existing KV-cache history [8].

At the same time, linear-attention and stateful sequence models are changing the serving substrate. Instead of storing a growing KV cache, these models compress the prefix into recurrent state and update that state with each new token [5, 6, 25, 26]. Gated DeltaNet (GDN) further combines gating with Delta-rule updates and appears in recent hybrid and open-weight model stacks [15, 18, 24]. Efficient kernels for these layers already require specialized prefill and decode implementations [2, 17, 26, 27], and the stateful design does not make decode free: each token still reads, updates, and writes a dense recurrent state [7]. Thus, linear-attention decode remains a natural target for speculation, because verifying multiple draft tokens in one target-side pass could amortize recurrent-state movement and fixed launch costs across multiple accepted tokens.

Two direct adaptations fail to transfer speculative decoding to stateful linear-attention targets. 1) Decode-kernel replay preserves the recurrence, but it also preserves the per-token recurrent-state round trip that speculation is meant to amortize; for branching proposals, different branches additionally require different intermediate recurrent states [7, 27]. 2) Prefill-kernel reuse exposes token parallelism, but speculative windows are too short to amortize long-prefill setup costs, and branching proposals do not follow the regular causal dependency assumed by prefill kernels [2, 24, 26, 27].

In this paper, we aim to make speculative decoding effective for stateful linear-attention targets, which requires addressing three coupled challenges. 1) SRAM-resident verification: the target kernel must keep recurrent state tiles resident for chain-like candidates, preserve ancestor-only dependencies for branching candidates, and avoid prefill-style setup costs on short speculative windows. 2) Dense-state acceptance: posterior selection must advance only the accepted recurrent-state updates without full-state snapshots, token replay, or an extra state-access pass at every iteration boundary. 3) Target-aligned drafting: the proposal path must submit useful candidate work by pruning low-confidence paths, aligning draft features with the recurrent target dynamics, and packing retained candidates into the topology representation consumed by the verifier.

We present SpecLA, a speculative decoding runtime that preserves the external draft–verify–accept loop but replaces KV-cache suffix manipulation with three target-aware mechanisms: topology-aware verification that uses the submitted topology as the target-kernel schedule, accepted-factor state management that logs compact verification factors instead of dense state endpoints, and target-aligned draft integration that treats proposal generation as cost-aware scheduling for the verifier.

**Topology-aware verification (Section 4).** SpecLA treats the submitted topology as a target-kernel scheduling signal rather than forcing every proposal through decode replay or prefill reuse. Because draft tokens are known before target execution, chain-like candidates can be verified layer by layer while keeping V-tiled recurrent-state slices resident on chip. Branching proposals instead require ancestor-only state flow: a tree-masked factorized GDN path gives the fully parallel endpoint, while a chain-decomposed hybrid path keeps the lower-overhead serial kernel within dependency-respecting chains and parallelizes across ready chains.

**Accepted-factor state management (Section 5).** Because rejected candidates cannot be removed by truncating recurrent state, the runtime separates speculative progress from durable state. The key observation is that verification already produces the compact layer-specific factors needed to reconstruct accepted state updates, so SpecLA buffers factors instead of full states or token-only logs. After posterior selection, it gathers only the accepted path and delays the state update so the pending factor buffer is applied inside the next verification kernel rather than through a standalone state-update pass.

**Target-aligned draft integration (Section 6).** The draft side is adapted to the recurrent target rather than treated as a Transformer plug-in. Since target-side cost depends on the submitted topology, proposal generation also acts as a scheduling problem: confidence-guided pruning removes low-probability paths before verification, and an EAGLE-style drafter trained on recurrent target features makes these pruning scores reflect the target dynamics [10, 11]. The retained candidates are then packed as parent-pointer topologies consumed by the target kernels.

**Evaluation (Section 8).** We implement SpecLA in PyTorch [16] and Triton [20] and evaluate it on an NVIDIA H100 GPU with a public GDN-1.3B target [13]. End-to-end, SpecLA achieves 1.42×, 1.70×, and 1.06× speedup over autoregressive decoding on the mixed suite, GSM8K, and HumanEval. Microbenchmarks show that chain-decomposed hybrid verification improves over root-to-leaf replay by 1.80–7.11×, factor-buffer reuse reduces accepted-state recovery latency by 2.74–4.28×, and delayed state update reduces commit-boundary latency by 1.15–1.44×.

## 2 Background and Motivation

In this section, we first review two technical areas: speculative decoding and linear attention. We then establish why speculative decoding does not transfer directly to stateful linear-attention models through a naive adaptation. Finally, we identify three challenges for efficiently employing speculative decoding with linear attention, from kernel design to state management to runtime-stack integration.

### 2.1 Speculative Decoding

Speculative decoding is an inference-time acceleration technique for autoregressive generation: a fast approximation model drafts several future tokens, and the target model verifies them together so that one expensive target invocation can produce multiple accepted tokens while preserving the target model’s output distribution through a rejection-sampling-style acceptance rule [4, 9]. This is especially useful for memory-bound decoding because target-side cache access, state movement, synchronization, and launch overheads can be paid once for a block of candidates instead of once per generated token. Figure 1 shows the workflow, which we group into three stages throughout this paper. We use speculative decoding under Transformer architectures as the running example.

**Draft construction.** The runtime starts from an accepted prefix and constructs speculative work conditioned on that prefix. In the original formulation, the accepted history is represented by token-indexed KV-cache entries, and a faster but less powerful draft model proposes a short token continuation that approximates what the target model will generate [4, 9]. Later systems instantiate the same step with feature-level drafting [10–12], auxiliary draft heads [1, 3], or tree-structured proposals [14, 23]. This stage fits Transformer runtimes because the draft can be represented as additional token positions, or paths of token positions, extending an already token-indexed history.

**Target verification.** The target model scores the submitted candidates in one batched forward pass rather than decoding them one by one, producing the target-side probabilities used by the acceptance rule. This amortizes one expensive target invocation over multiple possible output tokens: parallel scoring of a short continuation can be comparable to a single target decode call, while potentially confirming multiple future tokens [4]. Tree-based verification extends the same idea by checking multiple candidate continuations in the same target pass [14, 23]. This stage is well matched to Transformers because the committed KV cache can be reused as a shared prefix, while draft-token KV entries form a compact speculative suffix that is produced and accessed in one batched verification pass. For memory-bound Transformer decoding, verification turns repeated per-token KV-cache access into a regular batched access pattern, making cache traffic easier to amortize across accepted tokens.

**Acceptance and cache commitment.** Posterior selection applies a modified rejection-sampling rule to keep the accepted prefix of the proposal while preserving the target model’s output distribution [4, 9]. When a candidate is rejected, generation falls back to a corrected target-side distribution for the next output; the runtime commits the accepted output tokens and removes the rejected suffix from the KV cache. This is cheap because the speculative window is stored as token positions after the committed prefix: rejection is a suffix-truncation operation, not a reconstruction of model state [8]. This cache-commit step is therefore especially convenient for Transformers, whose generation progress is already organized as a token-indexed cache history.

**Figure 1.** Suffix truncation in Transformer-oriented speculative decoding. Accepted draft tokens remain in the KV cache, while rejected tokens are discarded as a cache suffix.

### 2.2 Linear Attention and Stateful Sequence Models

Long-context serving scenarios, including long-document understanding, streaming or multi-turn generation, and retrieval- or code-heavy workloads with large prefixes, put sustained pressure on full-attention models [8, 19]. Full attention forms pairwise token interactions, giving prefill and training cost that grows quadratically with sequence length [21]; during decoding, the growing KV cache further creates capacity and bandwidth pressure, and per-token cache access remains tied to prefix length [8]. Linear-attention layers change this execution model: the prefix is compressed into a recurrent state whose size is independent of sequence length, and each new token updates and queries that state through linear-size operations [5, 6, 25]. This changes what the runtime treats as history: instead of appending independent cache slots, the model carries forward a compact state that every new token mutates.

To make this execution model concrete, we use a minimal recurrent update and omit normalization, query activations, and output projection:

$$S_t = S_{t-1} + v_t k_t^\top. \tag{1}$$

Here $S_t$ summarizes the prefix through projected factors $k_t$ and $v_t$; adding a token mutates this state instead of appending an independently addressable cache slot. This stateful line of work progresses from Mamba’s selective SSM backbone [6], to gated matrix-state linear attention in GLA [25], the SSM-attention duality of Mamba2 [5], and DeltaNet’s retrieval-oriented delta rule [26]. GDN combines gating with delta-rule updates and improves language modeling, reasoning, retrieval, length extrapolation, and long-context performance [24]; it is also used in practical hybrid models such as Qwen3-Next, which reports higher long-context throughput than Qwen3-32B-Base [18], and the official implementation reports integration into Qwen3-Next and Qwen3.5 [15]. We therefore focus on GDN as the target layer and treat it as a recurrent-state layer whose dense persistent state is updated by projected token factors.

**Existing linear-attention kernels.** Existing kernels for linear attention can be classified into two categories as follows:

*Long-sequence prefill kernels.* Existing prefill kernels for linear attention and gated variants such as GLA parallelize long, regular sequences by tiling or chunking the input, summarizing local recurrent updates, and combining block summaries with scan-style parallelization [2, 17, 27]. Delta-rule variants such as DeltaNet and Gated DeltaNet introduce stronger state dependencies, so long-sequence kernels use the UT transform to rewrite token-level dependencies into block-local lower-triangular solves before merging the result into the recurrent state [24, 26]. These prefill kernels are effective when hundreds or thousands of tokens amortize layout conversion, synchronization, launch overheads, and intermediate tensors.

*Single-token decode kernels.* Autoregressive decode uses the opposite execution shape: a fused recurrent kernel advances the state one token at a time and keeps the per-step computation close to the recurrence itself [27]. This path avoids long-sequence block scans, layout conversion, and intermediate summaries. However, each step still reads the previous recurrent state and writes the updated state back at the token boundary, so the fixed state traffic remains exposed.

**Decode remains memory-bound.** Removing the growing KV cache reduces the asymptotic memory footprint, but it does not make decode compute-bound. Stateful linear-attention models keep a dense recurrent state that must be read before each token update and written back afterward. For key and value dimensions $d_k$ and $d_v$, a GDN-style state has $\Theta(d_k d_v)$ elements per value head; each token performs $\Theta(d_k d_v)$ arithmetic while moving the same dense state through memory. With $h_v$ value heads and element width $w$, the persistent state occupies $h_v d_k d_v w$ bytes, and each decode step moves $\Theta(h_v d_k d_v w)$ bytes in each direction. For the Qwen3-Next-style configuration studied by Gupta et al. [7] ($h_v=32$, $d_k=d_v=128$, FP32), the recurrent state is 2 MiB, and prior work characterizes batch-1 GDN decode as having arithmetic intensity below 1 FLOP/B. Thus, the bottleneck shifts from a growing KV cache to repeated movement of a fixed but large recurrent state. This memory-bound decode path also creates an opportunity: if speculative decoding can verify multiple draft tokens in one target-side invocation, fixed launch and state-movement costs can be shared across accepted tokens. We therefore explore combining speculative decoding with linear-attention targets.

### 2.3 Naive Solutions of Speculative Decoding with Linear Attention

Given this opportunity, a natural question is whether speculative decoding can be obtained by simply plugging existing linear-attention kernels into a Transformer-style runtime. The answer is no: speculative verification creates short chain- or tree-shaped candidate workloads, while existing kernels are optimized for either single-token decode or long regular prefill.

**Naive adaptation 1: replay candidates with decode kernels.** The first baseline treats speculative verification as a sequence of ordinary recurrent decode steps. For a chain proposal, the target applies the single-token GDN decode kernel to each draft token in order and then runs posterior selection. This preserves the original recurrence, but it also preserves the main bottleneck: each candidate step reads the dense recurrent state from memory and writes the updated state back before the next candidate can run. For tree proposals, different branches require different intermediate states, so the runtime must either snapshot full recurrent states, replay shared prefixes, or serialize branch verification through a shared state object. *Problem: decode-kernel replay keeps the per-token recurrent-state round trip, while tree proposals further enlarge this cost.*

**Naive adaptation 2: use prefill kernels on draft chains.** The second baseline starts from the opposite end and treats the submitted draft as a short prefill sequence. For a chain proposal, this means packing the draft tokens as a short causal sequence and invoking an existing parallel linear-attention or GDN prefill kernel. This exposes token-level parallelism, but the speculative window is too short to amortize the setup costs that make prefill kernels efficient, including layout conversion, block summaries, scan or UT-transformed solves, synchronization, and intermediate tensors. A tree proposal further breaks the regular sequence assumption: ordinary causal prefill lets every earlier candidate affect every later one, while each candidate should only see updates along its own prefix path. *Problem: prefill-kernel reuse pays long-prefill setup costs on short chain proposals and its regular causal dependency model does not match tree proposals.*

These failures expose an abstraction mismatch rather than a single kernel inefficiency. Prior SSM and hybrid speculation work reaches a similar lesson [22, 23]; GDN further requires the Delta-rule factorization developed in Section 4.2.

### 2.4 Challenges

The memory-bound decode path motivates speculation, but the naive adaptations above show that batching draft tokens is not enough. Combining speculative decoding with stateful linear-attention targets raises three challenges across target verification, accepted-state recovery, and draft construction.

**Challenge 1: speculative verification struggles to reuse recurrent state in SRAM.** Linear-attention decode is efficient only if recurrent-state movement is amortized, but speculative verification gives the target a short candidate workload rather than a long regular sequence. Reusing single-token decode kernels writes the dense state back between adjacent candidates, while invoking long-sequence kernels on a small window pays layout conversion, scan or UT-solve, synchronization, and intermediate-tensor overheads that were meant to be amortized over much longer inputs [2, 27]. Branching drafts add another mismatch: candidate dependencies follow proposal topology rather than a regular causal sequence. The target operator therefore needs verification paths that keep state tiles resident when the workload is chain-like, preserve ancestor-only dependencies when it branches, and avoid prefill-style setup costs when the window is short.

**Challenge 2: speculative acceptance lacks cheap rollback for dense recurrent state.** During verification, each candidate can produce state-update factors before posterior selection knows whether that candidate lies on the accepted path. Unlike Transformer KV entries, these updates cannot be committed speculatively and later removed by truncating a suffix. Full-state snapshots provide rollback but move dense endpoint states, while token replay avoids snapshots but reruns factor generation that verification already performed. Prior stateful-speculation work identifies the same need for explicit state advancement [22, 23]. The challenge is to recover the accepted recurrent state from compact verification artifacts and commit it without adding another full recurrent-state access pass.

**Challenge 3: speculative drafting must adapt to recurrent target dynamics and costs.** Even with efficient target-side mechanisms, speculation helps only if the submitted candidates are likely to be useful. Existing draft heads and tree-construction policies are largely designed around Transformer hidden states and KV-cache verification [3, 10, 11]; their scores and features may not match a linear-attention target’s recurrent execution path. Draft construction also has a different cost profile: low-confidence long paths or broad branches waste state-dependent verification work even though final acceptance remains target-side. The runtime therefore needs target-aligned proposal scores, confidence-guided pruning, and a topology representation that the verifier can consume directly.

Together, these challenges require shifting the runtime abstraction from KV-cache suffix manipulation to the three-layer design of SpecLA: topology-aware verification, accepted-factor state management, and target-aligned draft construction.

## 3 System Overview

SpecLA follows the three stages of speculative decoding introduced in Section 2, but optimizes them in a bottom-up order. Level 1 corresponds to the target-verification stage: the target kernel must first make verification over short chain or branching candidate workloads efficient, otherwise speculative decoding cannot amortize recurrent-state movement. Level 2 corresponds to the acceptance and state-update stage: once verification produces candidate factors, the runtime must commit only accepted progress without polluting the durable recurrent state. Level 3 corresponds to the draft-construction stage: after the target-side cost and state semantics are fixed, the drafter is adapted to prune and pack candidate work that those lower-level mechanisms can use effectively.

**Level 1: topology-aware target verification.** Given a committed recurrent state and a packed draft topology, the verifier cannot assume that candidates form a regular causal sequence. Section 4 specializes execution to the candidate shape: a state-resident serial path keeps state tiles live across adjacent same-layer updates for short chains; a tree-masked factorized path inserts the tree dependency mask into the GDN UT transform for branching drafts; and a chain-decomposed hybrid route runs serial kernels within dependency-respecting chains while exposing parallelism across ready chains.

**Level 2: speculative state lifecycle.** Unlike a Transformer KV cache, a recurrent linear-attention state cannot be rolled back by truncating cache slots. Section 5 keeps speculative factors separate from durable state: instead of snapshotting full candidate states or replaying accepted tokens, the runtime buffers the factors produced during verification and gathers only the accepted path after posterior selection. The accepted factors are then kept as a pending buffer and applied inside the next verification kernel, avoiding a standalone state-update pass.

**Level 3: integration with the speculative decoding stack.** Efficient target-side mechanisms only help when the submitted candidates are likely to be useful. Section 6 prunes low-probability proposal paths before verification, reducing wasted recurrent work while leaving final acceptance to the target. It also trains an EAGLE-style drafter on recurrent features from the linear-attention target, then packs the retained candidates as parent pointers consumed by the topology-aware verifier.

**Figure 2.** Overview of SpecLA.

## 4 Topology-Aware Verification Kernels

As discussed in Section 2, existing linear-attention kernels mainly target two cases: long-sequence prefill and single-token decode. In this section, we first propose two optimized kernels: 1) a state-resident serial kernel optimized for memory access in verification; 2) a tree-masked parallel kernel that fully resolves tree dependencies of prefill kernels to support tree-structured verification. Observing that the serial kernel suffers from limited token-level parallelism while the parallel kernel suffers from additional reduction overhead, we further propose a chain-decomposed hybrid verification kernel that decomposes the draft tree into dependency-respecting chains, verifies each chain with the state-resident serial kernel, and executes chains in parallel once their boundary states are ready.

### 4.1 State-Resident Serial Verification

**Employing decoding kernels for verification.** As shown in Figure 3(a), directly applying autoregressive decoding kernels will repeatedly forward each token through all layers, while the state is written back to HBM after each token and read again for the next token. This creates a large state round-trip cost between the GPU and HBM, which is especially expensive as the state size is up to 2 MiB per layer, resulting in a 4 MiB read–write round trip per token.

To avoid this cost, we reorganize the execution order from token-major to layer-major as shown in Figure 3(b). In speculative verification, the draft tokens are already known. The target can verify them layer by layer, so adjacent tokens at the same layer execute consecutively. This schedule removes the layer gap between neighboring token updates, provides an opportunity to keep the recurrent state resident on SRAM across candidate tokens, and therefore avoids the round-trip cost of writing the state back to HBM after each token.

However, the state size is still too large to fit on SRAM of each SM: the GDN-1.3B recurrent state is 2 MiB per layer, while an H100 SM has only 228 KiB SRAM. We therefore tile the state and use V-dimension tiling in the serial verification kernel.

**Tiling.** The linear-attention update in Equation (1) adds an outer product $v_t k_t^\top$ to the recurrent state, so the state can be tiled along either the key or value dimension. K-dimension tiling reduces the local state footprint but partitions $o_j = q_j^\top S_j$ across blocks, requiring a cross-block reduction for every token. We instead tile along the value dimension $V$ while keeping the full $K$ dimension inside each block, as shown in Figure 4. Each block updates a $K \times V$ tile slice, computes the corresponding output slice locally, and writes back the updated slice, avoiding cross-block reductions while preserving the serial token recurrence.

**Figure 3.** Execution order in autoregressive decoding and speculative verification.

**Figure 4.** Serial chain verification with V-dimension tiling.

### 4.2 Tree-Masked Parallel Verification

The state-resident serial kernel is a low-overhead path for short chains, but it still verifies candidate tokens in dependency order and therefore cannot exploit the branch parallelism in tree-shaped drafts. The opposite prefill-style path exposes token-level parallelism, but a submitted tree is not a regular causal sequence: flattening it into root-to-leaf chains duplicates shared-prefix work, while a standard causal mask would incorrectly let sibling branches influence each other. We therefore build a fully factorized tree verifier directly around the draft topology.

Given a submitted draft tree with $L$ candidate nodes, we follow tree-based speculative verification [14, 23]: the nodes are ordered topologically, and the tree mask $M_{\mathrm{tree}} \in \{0,1\}^{L \times L}$ encodes ancestor-descendant state-flow dependencies while preventing sibling leakage across branches. For a standard linear-attention update such as Equation (1), this mask is sufficient to compute the outputs $o_j$ for all $L$ nodes using the tree-masked parallel form shown in Figure 5.

For GDN, the tree mask is inserted inside the Delta-rule UT factorization, because each corrected candidate update recursively depends on earlier corrected updates and the previous recurrent state [24, 26]. The verifier constructs the GDN token factors $K_a$, $K_b$, $U_{\mathrm{src}}$, and $\hat{Q}$, and replaces the regular sequence dependency with the tree-local transform

$$A_{\mathrm{tree}} = M_{\mathrm{tree}} \odot (K_b K_a^\top), \quad T_{\mathrm{tree}} = \mathrm{solve\_tril}(I - A_{\mathrm{tree}}).$$

It then derives the compact factors W, U, and Attn from $T_{\mathrm{tree}}$ and computes

$$O_{\mathrm{GDN}} = \hat{Q} S_0^\top - \mathrm{Attn}\, W S_0^\top + \mathrm{Attn}\, U.$$

Here $S_0$ is the committed recurrent state; the first two terms read and correct its shared contribution, and the last term aggregates corrected candidate-window updates. Since $T_{\mathrm{tree}}$ is built from $M_{\mathrm{tree}}$, all candidate logits are produced from the same committed state while updates propagate only along ancestor paths, avoiding root-to-leaf replay and full recurrent-state snapshots. After posterior selection, Section 5 gathers only the factors on the accepted path.

The fully factorized tree verifier is therefore the clean parallel endpoint of topology-aware verification: it preserves the exact tree dependencies, avoids root-to-leaf replay, and exposes parallel work across the submitted nodes. Its cost structure, however, is closer to short prefill than to recurrent decode. Constructing $A_{\mathrm{tree}}$, solving for $T_{\mathrm{tree}}$, deriving W, U, and Attn, and moving these intermediate tensors require multiple stages that are hard to amortize over the short speculative windows used at runtime. The next subsection therefore introduces chain-decomposed hybrid verification, which preserves proposal topology but executes dependency-respecting chains with the lower-overhead state-resident serial kernel.

**Figure 5.** Tree-masked parallel verification.

### 4.3 Chain-Decomposed Hybrid Verification

The serial and fully factorized kernels optimize opposite ends of the verification space. The serial kernel in Section 4.1 has low setup overhead and keeps a state tile live on chip, but it exposes little token-level parallelism. The tree-masked parallel kernel in Section 4.2 exposes token-dimension parallelism, but constructing T, W, U, and Attn requires separate kernel stages and intermediate reads and writes. For speculative windows, where the number of tokens is much smaller than in prefill, this setup cost and the reduction overhead from $K$-dimension partitioning are difficult to amortize.

We therefore use a chain-decomposed hybrid schedule: the submitted draft topology is decomposed into dependency-respecting chains, each chain is verified by the state-resident serial kernel, and chains whose boundary states are ready execute in parallel. We construct the chain decomposition with a heavy-light-decomposition policy, which partitions the submitted topology into node-disjoint chains that together cover all candidate nodes.

Figure 6 shows the scheduling unit used by this design. The submitted topology in Figure 6(a) is decomposed into three chains in Figure 6(b): Chain A contains nodes [1, 2, 4, 7], Chain B contains nodes [3, 6, 9], and Chain C contains node [5, 8]. Figure 6(c) then compresses each chain into one scheduling node. Chain A is the parent chain, while Chain B and Chain C start from boundary states produced inside Chain A.

For each model layer, execution follows the chain-compressed schedule in Figure 6(c). Chain A is verified by the state-resident serial kernel from Section 4.1; when the kernel reaches the red boundary nodes, it writes their updated recurrent states back because those states are consumed by Chain B and Chain C. Non-boundary nodes within the same chain continue to use the V-tiled state-resident execution, so their intermediate states do not need to be materialized between adjacent nodes.

The hybrid schedule is serial across model layers and parallel within a model layer. That is, layer $\ell + 1$ starts only after the chain-decomposed schedule for layer $\ell$ finishes, preserving the normal layer dependency. Inside layer $\ell$, however, chains whose boundary states are ready can execute in parallel. In the example, Chain B and Chain C can be launched concurrently after the corresponding red boundary states from Chain A have been produced. This schedule preserves shared prefixes exactly once, avoids the full UT setup of the tree-masked parallel path, and still exposes parallelism across independent chains.

**Figure 6.** Hybrid tree verification schedule.

## 5 Speculative State Management

Linear-attention targets need explicit state management for draft candidates. The verifier evaluates draft continuations before knowing which prefix will be accepted, yet only that accepted prefix should advance the durable recurrent state. Transformer runtimes can remove rejected draft tokens by truncating token-indexed KV-cache slots. A recurrent linear-attention state has no such suffix boundary: each candidate token updates the same dense state object, so writing draft updates into the committed state holder would let rejected candidates pollute durable model state.

In this section, we first validate two straightforward methods to recover state for accepted draft tokens: full-state snapshotting, which suffers from excessive memory consumption, and token replay, which suffers from heavy redundant computation. We then leverage the intermediate factorization of linear-attention state updates, namely factors, to trade off between memory and computation. Finally, we propose delayed state update, which applies the accepted-factor buffer at the next verification iteration rather than immediately after selection to reduce cross-kernel recurrent-state round trips.

### 5.1 State Recovery for Accepted Drafts

Before delving into our factor-buffering design, we consider two straightforward solutions to the state-recovery problem: state snapshotting and token replay.

**State snapshotting** maintains a full state snapshot for each candidate token. As discussed in Section 4, the recurrent state of a linear-attention layer is a large dense tensor, so snapshotting $L$ candidates requires $L$ times the state memory. For GDN-1.3B, this is 16 MiB per layer when $L=8$, which overflows the SRAM capacity of the GPU and needs to be offloaded to HBM. Despite the large memory cost, snapshotting facilitates efficient recovery: after posterior selection, the runtime copies the accepted candidate’s endpoint state from HBM into the committed state holder in SRAM. However, the large memory cost and costly state copy make this approach impractical because it preserves one dense endpoint per candidate, exposing the same per-candidate state footprint that speculative decoding is meant to amortize. **Token replay** stores only the token of each candidate and replays the accepted token sequence through the target after selection. Specifically, for each accepted token, we compute the updated state, i.e., delta state, by running the target forward on that token. Subsequently, the delta state is applied to the state to update it. Formally, we have

$$S_A = S_0 + \sum_{t=1}^{A} \Delta S_t, \qquad \Delta S_t = \mathrm{DeltaConstruct}\bigl(\mathrm{FactorGenerate}(x_t)\bigr). \tag{2}$$

$S_0$ is the initial state before accepting any tokens, and $S_A$ is the final state after accepting $A$ tokens. $\Delta S_t$ is the state update contributed by the accepted token $x_t$, which can be constructed from two steps: 1) FactorGenerate($x_t$) produces the intermediate factors for token $x_t$, which can be obtained by running the target forward on $x_t$ in the first layer or on output of previous layers; 2) DeltaConstruct maps these factors to the state update $\Delta S_t$. However, token replay requires redundant forward computation for the accepted tokens, which is costly and negates the efficiency gain of speculative decoding.

**Our approach: factor buffering.** As illustrated in Equation (1), the state update from accepted tokens can be decomposed into two steps: factor generation and delta construction. As illustrated in Figure 7(a), the FactorGenerate step dominates the overall computation of the state update: with a four-token accepted prefix, token replay costs 29.73 ms, while reusing buffered factors costs 8.62 ms, giving a 3.45× reduction. The DeltaConstruct step is relatively cheap. This is because the factor generation step involves heavy feedforward computation and attention projection, while the delta construction step is a lightweight vector cross-product and elementwise operations.

Regarding memory cost, the intermediate factors $f_t = \mathrm{FactorGenerate}(x_t)$ only involve a few small tensors per token, including the projected key and value vectors $k_t$ and $v_t$, the decay factor $\alpha_t$, and the Delta-rule coefficient $\beta_t$. Compared to the full recurrent state, these factors are much smaller in size: 128.5 KiB per layer when $L=8$.

Therefore, we cache the factors for all candidate tokens during verification and store them in a factor buffer. After posterior selection, we gather the accepted factors and apply the corresponding delta constructions to advance the state as follows:

$$S_A = S_0 + \sum_{t=1}^{A} \mathrm{DeltaConstruct}(f_t). \tag{3}$$

This factor-buffering design achieves a better trade-off between memory and computation. It avoids the large memory cost of full-state snapshotting while also eliminating the majority of redundant computation in token replay. The factor buffer is small enough to be staged on chip tile by tile, and applying the accepted factors after selection is efficient because it only involves the cheap delta construction step.

**Remark:** We notice stateful linear layers expose different factor records: GLA-style layers need key, value, and gate/decay factors but no Delta-rule $\beta$ [25]; DeltaNet needs key, value, and $\beta$ but no GDN-style decay $\alpha$ [26]; Mamba-style SSMs use selective state-space parameters rather than a Delta-rule $\beta$ [6]. Despite these differences, factor buffering remains effective because it preserves the layer-specific quantities consumed by state advancement; for each layer type, storing the relevant factors is sufficient to reconstruct accepted updates without full-state snapshots or token replay.

**Comparison of three approaches.** Figure 7(a) summarizes the trade-off. Full-state buffering minimizes post-selection computation, but it materializes one dense endpoint state per verified candidate. Token replay has the smallest speculative storage cost, but it reintroduces the target-side factor generation that verification has already performed. Factor buffering occupies the middle point: it stores more than token identifiers, but far less than full states, and turns accepted-state recovery into a lightweight delta-construction pass over the accepted records. For the GDN-1.3B dimensions in the figure, factor buffering uses $\approx 16L$ KiB per layer, about 128× smaller than full-state buffering’s $2L$ MiB, while avoiding replay’s repeated factor generation.

**Figure 7.** State management in SpecLA. The left side compares full-state buffering, factor buffering, and token replay at the draft-verification boundary. The right side shows how delayed state update applies the accepted-factor buffer inside the next verification kernel, reusing the same state tiles loaded from HBM and avoiding a standalone recurrent-state round trip.

### 5.2 Delayed State Update

**Immediate update.** A straightforward implementation updates the durable recurrent state immediately after posterior selection. Once the accepted sequence is known, the runtime gathers the accepted factors, launches a standalone state-update kernel, applies those factors to produce the base state for the next iteration, and writes the updated state back to HBM. The next verification iteration then reads this updated state again as its base state. As shown in Figure 7(b), the standalone state-update kernel creates an extra state-access pass at every iteration boundary: the state is read and written once for the immediate update, then read again for the following verification.

**Our approach: delayed state update.** To eliminate the extra state-access pass, we delay the state update to the next verification iteration and fuse it with the verification kernel. In other words, instead of applying the accepted factors immediately after selection, we keep them in a pending accepted-factor buffer and apply that buffer at the beginning of the next iteration’s verification.

This kernel fusion is possible because the updated state can be directly consumed by the next verification without an intermediate write-back. Specifically, the updated state tile can be kept in on-chip SRAM, eliminating the redundant read/write round trip to HBM. We partition the state-update operation so that each thread block loads a state tile, applies the relevant accepted factors, and then maps the same tile to the following verification work.

**Execution workflow.** The delayed state-update path proceeds in three steps: 1) each iteration receives the pending accepted-factor buffer from the previous iteration together with the current draft; 2) the fused kernel applies the buffered accepted factors to the recurrent state tile and immediately verifies the current draft from the updated tile; 3) after posterior selection, the runtime gathers the factors on the newly accepted path as the pending accepted-factor buffer for the next iteration and releases all other verification artifacts, including rejected candidate factors and intermediate outputs.

## 6 Integration with the SD Stack

Sections 4 and 5 define the target-side mechanisms: topology-aware verification, factor buffering, and delayed state update. This section describes the draft-side integration needed to feed those mechanisms with useful candidate work. SpecLA keeps the external draft–verify–accept loop unchanged, but changes how candidates are formed before verification: the runtime prunes low-confidence proposals, and the drafter is trained on target-aligned recurrent features rather than borrowed from a foreign Transformer stack.

### 6.1 Confidence-Guided Draft Pruning

The kernels in Section 4 make verification efficient, but they do not make every candidate worth verifying. A poor draft can still submit long chains or broad trees that the target rejects immediately, wasting recurrent verification work. SpecLA therefore treats draft construction as a runtime scheduling problem: the drafter should expose enough work to amortize target execution, but stop expanding branches whose scores indicate low expected acceptance.

**Tree pruning.** For tree-shaped drafts, the runtime must retain a *set* of promising paths under a node budget. SpecLA prunes by cumulative path log-probability. After a per-layer beam top-$k$ rollout, each candidate node $v$ carries

$$q(v) = \sum_{i=1}^{\mathrm{depth}(v)} \log p^{\mathrm{draft}}_{t_i}(\mathrm{prefix}, t_{<i}),$$

i.e., the log of the path’s joint draft probability. Let $q^\star = \max_v q(v)$. With tree margin $\tau_{\mathrm{tree}}$, the proposal stage keeps nodes satisfying

$$q(v) \geq q^\star - \tau_{\mathrm{tree}}.$$

Because $q$ is monotonically non-increasing along any root-to-leaf path, one threshold prunes width and depth jointly—deeper paths drift below $q^\star$ even when individual steps are confident—and the window is ancestor-closed by construction. A token budget $T$ can still truncate the score-ranked selection; the runtime then joins each retained candidate’s missing root-to-node ancestors until $T$ is exhausted, so the final tree size reflects both the score window and the budget.

Figure 8 summarizes the tree-pruning policy. $\tau_{\mathrm{tree}}$ is a global window on cumulative log-probabilities that decides which paths to retain before target verification. This pruning changes only the submitted candidate set and preserves correctness because final acceptance remains target-side. The submitted tree size therefore measures the verification work that survives pruning, while accepted length measures what the target actually commits.

**Figure 8.** Confidence-guided tree pruning. Nodes within $\tau_{\mathrm{tree}}$ of $q^\star$ are kept; monotonicity of $q$ makes the window ancestor-closed, and budget $T$ then truncates the selection (e.g., cutting $B1$).

### 6.2 Target-Aligned Drafting

Draft pruning reduces wasted verification only if draft scores are meaningful for the target. Pure linear-attention targets lack pretrained same-family drafters; reusing a generic Transformer drafter reduces acceptance because its hidden-state dynamics do not match the target’s recurrent execution path.

SpecLA uses a target-aligned EAGLE-style draft layer trained on features collected from the target’s own recurrent execution. During training and inference, the feature extractor observes the same recurrent-state holders used by the target decode path; the draft head learns to propose next tokens from those states. Without this alignment, the pruning signals in §6.1 would be computed on features that do not reflect the target’s recurrent dynamics, and margin-based scheduling would trim or retain candidates for the wrong reason. The resulting draft layer emits candidate tokens and scores, while the target runtime packs retained candidates into the chain or tree representation consumed by Section 4.

We deliberately keep the drafter Transformer-style rather than converting it to linear attention. The drafter proposes only a small window of tokens; at $L \leq 8$, quadratic attention is cheap—with $h=16$, $d=64$, and $L=8$, the KV cache is only $\approx 32$ KiB and $O(L^2)$ work is dominated by projection and launch overhead. Making the drafter recurrent would add speculative-state management to the proposal path without exercising linear attention’s asymptotic benefit at these short draft lengths. Distribution preservation and recurrent-state advancement therefore remain on the target verifier and committer.

## 7 Implementation

We implement SpecLA in PyTorch [16] and Triton [20, 27], integrated into an EAGLE-style generation runtime [10, 11]. The target is a single GDN layer configured to match GDN-1.3B: $h_v = 8$, $d_k = d_v = 256$, with a causal depthwise convolution (kernel size 4) and SiLU gating, following the GDN component in current hybrid open-weight models [15, 18]. The recurrent state is stored in FP32 (2 MiB per layer); projected activations are in BF16.

We implement four custom Triton kernels corresponding to Sections 4 and 5: a serial tree-state verifier, a parallel factorized tree-state verifier, a parallel chain verifier specialized to $p_j = j - 1$, and a fused commit-and-verify kernel. All kernels use Triton tile size 32 over the head dimension and process the key dimension in blocks of $BK=32$; factorized kernels pad the speculative length to a multiple of 16 to control register pressure. Each kernel is validated against a sequential GDN reference advancing the recurrent state token by token.

The SD runtime is modified in four places: the cache holder stores per-layer fixed-size FP32 recurrent state (S, C) instead of KV-cache tensors; the target layer wrapper exposes a two-output forward (candidate logits and factor records $f_j$); the proposal converter transforms the drafter’s tree mask into the parent array p; and the generation loop calls GatherAcceptedBuffer to extract accepted factor records instead of truncating KV-cache slots.

## 8 Evaluation

We implement SpecLA in PyTorch [16] and Triton [20, 27], integrated into an EAGLE-style generation runtime [10, 11]. The target is a single GDN layer configured to match GDN-1.3B: $h_v = 8$, $d_k = d_v = 256$, with a causal depthwise convolution (kernel size 4) and SiLU gating, following the GDN component in current hybrid open-weight models [15, 18]. The recurrent state is stored in FP32 (2 MiB per layer); projected activations are in BF16.

### 8.1 Experimental Setup

**Target model and runtime.** Our end-to-end experiments use a public GDN-1.3B checkpoint [13] as the target model and an EAGLE-style GDN draft layer as the proposal model. The target is a pure Gated DeltaNet model, so the speculative runtime manages recurrent linear-attention state rather than Transformer KV-cache suffixes. The recurrent state is stored in FP32; end-to-end experiments use the correctness-first runtime path, while kernel microbenchmarks use the precision specified by the corresponding implementation path.

**Datasets and generation.** We evaluate end-to-end generation on an EAGLE-style mixed prompt suite, GSM8K, and HumanEval. The mixed suite contains 480 prompts across conversation, instruction following, mathematical reasoning, code generation, question answering, and summarization; the GSM8K and HumanEval suites contain 1,319 and 164 prompts, respectively. All end-to-end routes use greedy decoding and generate up to 128 new tokens per prompt. The chain route uses an 8-token draft budget, while SpecLA uses up to 16 draft nodes with top-$k=4$ branching.

**Baselines and metrics.** The end-to-end study compares *Autoregressive*, which decodes one target token per step; *FLA-SD*, which applies the same GDN drafter through the native FLA/GDN source path; *Chain*; and SpecLA. The primary metric is speedup over autoregressive target decoding, computed from measured end-to-end generation latency. We also report average accepted length and first-token match, where first-token match is the fraction of speculative rounds in which the selected draft root agrees with the target greedy next token. Exact output hashes are checked against autoregressive decoding for all reported speculative routes.

**Hardware and kernels.** All reported experiments run on an NVIDIA H100 GPU. End-to-end experiments measure the full generation call with synchronization. In the full-test data, each prompt-route pair is timed once, and dataset-level speedups are computed from summed workload latencies over matched prompts rather than from averages of per-prompt ratios. Kernel microbenchmarks repeat the same shape after warmup and report the median latency from the timing method used by the benchmark. Each custom Triton kernel is checked against a sequential or standalone GDN reference before timing.

### 8.2 End-to-End Performance

**Figure 9.** End-to-end performance.

Figure 9 reports speedup, average accepted length, and first-token match for the same routes; whiskers are 95% bootstrap confidence intervals over prompts. It shows that the optimized runtimes improve end-to-end decoding. SpecLA is the fastest route on all three evaluation sets, achieving 1.42×, 1.70×, and 1.06× speedup on the EAGLE-style mixed suite, GSM8K, and HumanEval, respectively. The chain route also improves over autoregressive decoding, reaching 1.26×, 1.54×, and 1.03× speedup.

FLA-SD uses the same drafter but keeps the native target-side path. It is competitive when speculative progress is sufficient, but it falls below autoregressive decoding on HumanEval.

We use SpecLA-Tree to denote the hybrid chain-decomposed implementation of the tree route. The speedup follows accepted speculative progress: on GSM8K, SpecLA-Tree increases average accepted length from 3.47 to 5.00 tokens and first-token match from 0.68 to 0.81 relative to the chain route. The mixed suite shows the same trend, with accepted length increasing from 3.08 to 3.92 and first-token match from 0.59 to 0.73. HumanEval remains the hardest workload: the tree route accepts only 2.34 tokens on average, so all speedups are smaller. These results show that target-side optimization is most useful when the drafter supplies enough accepted work to amortize recurrent verification and commitment.

### 8.3 Tree Verification Efficiency

Chain-shaped verification is evaluated with the verification-kernel design in Section 4. Here we focus on tree verification because it is the runtime path that differs most from ordinary recurrent decoding. Figure 10 reports ten example proposal trees from the recorded end-to-end benchmark at the target shape ($h_v=8$, $d_k=d_v=256$). We restrict this illustrative subset to runtime-like EAGLE proposals with 16–32 nodes and finite serial, parallel, and hybrid measurements, excluding pure chains and extremely wide all-root cases. Table 1 averages over the full filtered subset.

**Figure 10.** Tree verification examples.

Figure 10 explains the target-side cost of the measured tree route. Each mini-plot compares serial tree-state verification (S), factorized parallel verification (P), and the hybrid chain-decomposed kernel (Hy), normalized to serial verification. The labels show the selected tree id and proposal metadata $(k, d, n)$ for top-$k$, configured depth, and total nodes. The per-tree figure uses serial verification as the local baseline, whereas Table 1 switches to root-to-leaf replay as a common cross-shape baseline. On these runtime-like trees, Hybrid improves over serial verification by 1.39–1.92×, while the parallel route remains below serial and does not amortize setup cost at the actual target shape.

Table 1 aggregates the full actual-shape runtime-like subset by proposal shape using root-to-leaf replay as the common baseline. The route columns are normalized to root-to-leaf replay of the same proposal tree, and the R2L column reports that replay baseline latency in milliseconds.

**Table 1.** Average tree-verification speedup by proposal shape.

| Top-$k$ | Config. depth | Nodes | R2L (ms) | Serial | Parallel | Hybrid |
|---|---|---|---|---|---|---|
| 2 | 12 | 16 | 22.5 | 1.31× | 0.58× | 2.20× |
| 2 | 24 | 32 | 55.0 | 1.36× | 1.02× | 2.55× |
| 4 | 4 | 16 | 37.8 | 3.73× | 1.70× | 5.14× |
| 4 | 4 | 32 | 91.2 | 4.74× | 3.47× | 7.11× |
| 4 | 12 | 16 | 19.0 | 1.19× | 0.52× | 1.80× |
| 4 | 24 | 32 | 41.0 | 1.30× | 0.95× | 2.19× |

Serial tree-state verification already removes duplicated prefix work, while Hybrid further reduces state traffic on the branching proposal trees used by the end-to-end route. The average Hybrid speedup over root-to-leaf replay is at least 1.80× in every group and reaches 7.11× on the 32-node top-$k=4$ runtime-like shape.

### 8.4 State-Management Overhead

Verification alone is not sufficient for recurrent speculative decoding. After posterior selection, only the accepted path may advance the durable linear-attention state. We evaluate two state-management choices from Section 5: factor-buffer reuse, which avoids replaying accepted tokens through the target body, and delayed state update through a fused commit-and-verify path, which merges accepted-state commitment with the next verification round. In this subsection, $B$ is batch size, $h_v$ is the number of GDN value heads, and $d_k$ and $d_v$ are the key and value dimensions per head.

**Figure 11.** State-management latency.

Figure 11(a) compares packed token replay against flushing the accepted-factor buffer over 24 layers with $h_v=8$ and $d_k=d_v=256$. It uses the same packed replay boundary as the commit path: the accepted prefix is replayed through the target body, while factor-buffer reuse directly flushes the accepted factors produced by verification. The benchmark uses the same replay boundary for both routes and measures each commit length after warmup. Token replay median latency is 19.70 ms at commit length 1 and 35.96 ms at commit length 8, while factor-buffer reuse grows from 5.15 ms to 13.10 ms, a 2.74–4.28× median latency reduction. The committed state is unchanged in the FP32 check: the recurrent-state max difference is at most $9.54 \times 10^{-7}$ and the convolution-state difference is zero.

Figure 11(b) shows the delayed state-update effect with $B=1$, verify length 4, $h_v=8$, and $d_k=d_v=256$. The separate route verifies a draft from the durable base state and then runs the accepted-state commit kernel, while the fused path reads the durable state once, applies the accepted-factor buffer, verifies the current draft from the advanced state, and writes the state back. For accepted lengths 1–8, the measured separate verify-then-commit workflow grows from 0.102 ms to 0.153 ms, while fused latency grows from 0.071 ms to 0.133 ms, giving a 1.15–1.44× latency reduction. All recorded fused and standalone outputs and states match exactly in the FP32 comparison.

### 8.5 Controlled Upper- and Lower-Bound Study

To isolate proposal quality, we run a controlled study on the same measured 1.3B GDN target/runtime pair as the end-to-end experiments. The target, drafter, and runtime costs are measured, while token acceptance is synthetically sampled with probability $p \in \{0.5, 0.6, \ldots, 1.0\}$ for chain draft lengths $L \in \{5, \ldots, 12\}$. The speculative route is the optimized chain runtime with draft generation, target verification, posterior acceptance, and accepted-state commitment. Because accepted tokens are forced by the assumed process, this study reports latency ratios only; correctness-preserving end-to-end results are shown in Figure 9.

We also include a calibrated 9B-scale projection to understand how the operating region shifts when the autoregressive target-only term becomes larger. This projection is not a measured 9B speculative setup. It replaces only the autoregressive target-only latency with a local Qwen3.5-9B proxy, while keeping speculative-side overhead calibrated from the measured GDN-1.3B chain runtime.

**Figure 12.** Controlled acceptance regimes.

Figure 12 shows that proposal quality determines the useful draft budget. On the measured 1.3B pair, $p=0.5$ and $p=0.6$ remain below 1× for every reported draft length. The transition region is around $p=0.7$: short drafts can slightly exceed 1×, but longer drafts still lose because too few proposed tokens are committed. Once $p$ reaches 0.8, all reported draft lengths become beneficial; with oracle acceptance, speedup reaches 3.71× at $L=12$. The calibrated 9B-scale projection shifts the profitable region upward: all $p=0.7$ settings become profitable, $p=0.8$ gives 1.36–1.62× projected speedup, and oracle acceptance reaches 4.61×. Thus, larger draft budgets raise the upper bound, but they require a sufficiently accurate drafter to pay off.

## 9 Conclusion

In this paper, we studied how to make speculative decoding effective for stateful linear-attention models, where autoregressive decoding still moves dense recurrent states one token at a time. We presented SpecLA, a runtime that verifies submitted chains and trees with topology-aware kernels, recovers accepted states from compact verification factors with delayed state update, and feeds the verifier with confidence-pruned candidates from a target-aligned drafter. On an NVIDIA H100 with a public GDN-1.3B target, SpecLA achieves up to 1.70× end-to-end speedup over autoregressive decoding.

## References

- [1] Zachary Ankner, Rishab Parthasarathy, Aniruddha Nrusimha, Christopher Rinard, Jonathan Ragan-Kelley, and William Brandon. 2024. Hydra: Sequentially-Dependent Draft Heads for Medusa Decoding. arXiv preprint arXiv:2402.05109. doi:10.48550/arXiv.2402.05109

- [2] Maximilian Beck, Korbinian Pöppel, Phillip Lippe, and Sepp Hochreiter. 2025. Tiled Flash Linear Attention: More Efficient Linear RNN and xLSTM Kernels. arXiv preprint arXiv:2503.14376. doi:10.48550/arXiv.2503.14376 Accepted at NeurIPS 2025.

- [3] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. 2024. Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads. In *Proceedings of the 41st International Conference on Machine Learning (Proceedings of Machine Learning Research, Vol. 235)*. PMLR, Vienna, Austria, 5209–5235.

- [4] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating Large Language Model Decoding with Speculative Sampling. arXiv preprint arXiv:2302.01318. doi:10.48550/arXiv.2302.01318

- [5] Tri Dao and Albert Gu. 2024. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. In *Proceedings of the 41st International Conference on Machine Learning (Proceedings of Machine Learning Research, Vol. 235)*. PMLR, Vienna, Austria, 7805–7845.

- [6] Albert Gu and Tri Dao. 2024. Mamba: Linear-Time Sequence Modeling with Selective State Spaces. arXiv preprint arXiv:2312.00752. doi:10.48550/arXiv.2312.00752

- [7] Neelesh Gupta, Peter Wang, Rajgopal Kannan, and Viktor K. Prasanna. 2026. A Persistent-State Dataflow Accelerator for Memory-Bound Linear Attention Decode on FPGA. arXiv preprint arXiv:2603.05931. doi:10.48550/arXiv.2603.05931

- [8] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient Memory Management for Large Language Model Serving with PagedAttention. In *Proceedings of the 29th ACM Symposium on Operating Systems Principles*. Association for Computing Machinery, Koblenz, Germany, 611–626. doi:10.1145/3600006.3613165

- [9] Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast Inference from Transformers via Speculative Decoding. In *Proceedings of the 40th International Conference on Machine Learning (Proceedings of Machine Learning Research, Vol. 202)*. PMLR, Honolulu, HI, USA, 19274–19286.

- [10] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024. EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees. arXiv preprint arXiv:2406.16858. doi:10.48550/arXiv.2406.16858

- [11] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024. EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty. In *Proceedings of the 41st International Conference on Machine Learning (Proceedings of Machine Learning Research, Vol. 235)*. PMLR, Vienna, Austria, 28935–28948.

- [12] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2025. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test. arXiv preprint arXiv:2503.01840. doi:10.48550/arXiv.2503.01840

- [13] m-a-p. 2026. 1.3B-100B-GatedDeltaNet-pure Model Card. Hugging Face model card. https://huggingface.co/m-a-p/1.3B-100B-GatedDeltaNet-pure

- [14] Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, and Zhihao Jia. 2024. SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3*. Association for Computing Machinery, La Jolla, CA, USA, 932–949. doi:10.1145/3620666.3651335

- [15] NVIDIA Research. 2026. GatedDeltaNet: Official PyTorch Implementation of Gated Delta Networks. GitHub repository. https://github.com/NVlabs/GatedDeltaNet

- [16] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, Alban Desmaison, Andreas Köpf, Edward Yang, Zachary DeVito, Martin Raison, Alykhan Tejani, Sasank Chilamkurthy, Benoit Steiner, Lu Fang, Junjie Bai, and Soumith Chintala. 2019. PyTorch: An Imperative Style, High-Performance Deep Learning Library. In *Advances in Neural Information Processing Systems*, Vol. 32. Curran Associates, Inc., Vancouver, BC, Canada, 8024–8035.

- [17] Zhen Qin, Weigao Sun, Dong Li, Xuyang Shen, Weixuan Sun, and Yiran Zhong. 2024. Various Lengths, Constant Speed: Efficient Language Modeling with Lightning Attention. In *Proceedings of the 41st International Conference on Machine Learning (Proceedings of Machine Learning Research, Vol. 235)*. PMLR, Vienna, Austria, 41517–41535.

- [18] Qwen Team. 2025. Qwen3-Next-80B-A3B-Instruct Model Card. Hugging Face model card. https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct

- [19] Qwen Team. 2025. Qwen3 Technical Report. arXiv preprint arXiv:2505.09388. doi:10.48550/arXiv.2505.09388

- [20] Philippe Tillet, H. T. Kung, and David Cox. 2019. Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations. In *Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages*. Association for Computing Machinery, Phoenix, AZ, USA, 10–19. doi:10.1145/3315508.3329973

- [21] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. 2017. Attention Is All You Need. In *Advances in Neural Information Processing Systems*, Vol. 30. Curran Associates, Inc., Long Beach, CA, USA, 5998–6008.

- [22] Yangchao Wu, Yonatan Dukler, Matthew Trager, Alessandro Achille, Wei Xia, and Stefano Soatto. 2024. Snakes and Ladders: Accelerating SSM Inference with Speculative Decoding. In *Proceedings of the 4th NeurIPS Efficient Natural Language and Speech Processing Workshop*, Vol. 262. PMLR, Vancouver, BC, Canada, 292–304.

- [23] Yangchao Wu, Zongyue Qin, Alex Wong, and Stefano Soatto. 2025. STree: Speculative Tree Decoding for Hybrid State-Space Models. arXiv preprint arXiv:2505.14969. doi:10.48550/arXiv.2505.14969

- [24] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. 2025. Gated Delta Networks: Improving Mamba2 with Delta Rule. arXiv preprint arXiv:2412.06464. doi:10.48550/arXiv.2412.06464 ICLR 2025 camera-ready version.

- [25] Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim. 2024. Gated Linear Attention Transformers with Hardware-Efficient Training. In *Proceedings of the 41st International Conference on Machine Learning (Proceedings of Machine Learning Research, Vol. 235)*. PMLR, Vienna, Austria, 56501–56523.

- [26] Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. 2024. Parallelizing Linear Transformers with the Delta Rule over Sequence Length. In *Advances in Neural Information Processing Systems*, Vol. 37. Curran Associates, Inc., Vancouver, BC, Canada, 137230–137264.

- [27] Songlin Yang and Yu Zhang. 2024. FLA: A Triton-Based Library for Hardware-Efficient Implementations of Linear Attention Mechanism. GitHub repository. https://github.com/sustcsonglin/flash-linear-attention
