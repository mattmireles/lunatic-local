# Premix: Towards Optimal Caching for Hybrid LLM Serving

> **Paper metadata**
>
> - **Authors:** Yi Pan, Yibo Wu, Kan Zhu, Ziming Mao, Shu Liu, Hanfei Yu, Yiyu Liu, William X. Zheng, Ziyun Chen, Xingyang Li, Hongtao Zhang, Yichuan Wang, Yibo Peng, Kunjun Li, Baris Kasikci, Ion Stoica
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-10
> - **Identifier:** arXiv:2612.17776v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.17776v1)
> - **Ingest source:** `README/Papers/pdfs/premix-towards-optimal-caching-for-hybrid-llm-serving.pdf` ([PDF](https://arxiv.org/pdf/2612.17776))
> - **Source SHA-256:** `d70eb2a36ce0cf9c69816fd216fb05f67cabc0c1312356d080e6902232ab909b`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [Sparse Prefix Caching for Hybrid and Recurrent LLM Serving](./sparse-prefix-caching-for-hybrid-and-recurrent-llm-serving.md) — Compare the boundary required for an exact recurrent cache hit.
- [HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads](./histate-hierarchical-prefix-cache-management-for-hybrid-llm-serving-in-agentic.md) — Compare the boundary required for an exact recurrent cache hit.

---

# PREMIX: Towards Optimal Caching for Hybrid LLM Serving 

Yi Pan, Yibo Wu, Kan Zhu, Ziming Mao, Shu Liu, Hanfei Yu, Yiyu Liu, William X. Zheng, Ziyun Chen, Xingyang Li, Hongtao Zhang, Yichuan Wang, Yibo Peng, Kunjun Li, Baris Kasikci, Ion Stoica

UC Berkeley
University of Washington
Harvard University
MIT
Perplexity AI 

## Abstract 

Prefix caching is essential for serving agentic workloads, yet it remains inefficient for hybrid LLMs, which combine standard attention with linear or sliding-window attention. Reusing a prefix requires the caches of all layers, but existing serving systems evict the key-value (KV) cache and the recurrent state separately, so much of their memory holds data that no request can reuse. Managing the two jointly is fundamentally harder than managing a single KV cache, because the value of each cached object depends on which other objects are cached. 

We present PREMIX, a serving system that jointly manages all caches of a hybrid LLM on RadixGraph to serve agentic workloads efficiently. RadixGraph models the dependencies among different caches and the cost of recovering each of them, which enables provably near-optimal cache eviction. PREMIX further extends RadixGraph to tiered memory, request scheduling, and data-parallel replicas. On three hybrid LLMs and realistic agentic workloads, PREMIX achieves 2.8–7.1× higher throughput, 1.9–2.0 _×_ lower mean time-to-first-token (TTFT), and 2.2–3.5 _×_ lower P99 TTFT on average than state-of-the-art LLM serving systems. In terms of cache miss penalty, it closes 59–99% of the gap between vLLM and an offline optimal cache. 

## 1 Introduction 

Recent large language models (LLMs) have increasingly adopted hybrid attention architectures that combine standard attention with linear or sliding-window attention for efficient long-context training and inference. For instance, recent models in the Qwen, Kimi, GLM, and Muse Spark families [18, 31, 39, 57] replace many standard attention layers with linear attention, such as Gated DeltaNet (GDN) and Kimi Delta Attention (KDA) [17, 50], or with sliding-window attention [5]. These layers keep a fixed-size recurrent state or a bounded window of keys and values instead of a key-value (KV) cache that grows with the context, making long-context inference more efficient [10, 50]. Meanwhile, LLMs are increasingly deployed for agentic workloads, in which an agent reuses its context across many rounds of model calls and tool executions [2, 40, 62]. Prefix caching has therefore become essential for reducing prefill cost and time-to-first-token (TTFT) [12, 19, 37, 47, 59], and in real coding-agent sessions it already serves about 96% of the prompt tokens from the cache [62]. Long contexts stay idle during tool calls and branch at edits and forks [40, 62], so the caches of many contexts compete for the same memory.

Figure 1: Caches that each kind of layer needs to resume a request at position _p_ . The tokens after _p_ are computed through all layers.

For hybrid LLMs, a request can reuse a prefix up to a position _p_ only if the caches of all layers are present at _p_ . Full attention only appends to its KV cache, so it can reuse the KV cache of any cached prefix up to an arbitrary _p_ , whereas linear attention overwrites its recurrent state and sliding-window attention keeps only the last window, so they need the state or the window that ends exactly at _p_ [33, 58] (Figure 1). To make such reuse efficient, recent work decides where to save recurrent states and which prefixes to evict together with their states [33, 42], or reduces the memory of recurrent states by compression and recomputation [22, 23, 56]. Serving frameworks such as vLLM and SGLang integrate these techniques on top of a unified memory pool, in which the KV cache and the recurrent states share memory but are still evicted separately [19, 46, 58, 59]. 

However, our experience of serving hybrid LLMs for agentic workloads shows that prefix caching remains inefficient. On our production trace, SGLang spends 2.2 _×_ as much time recomputing and reloading prefixes as an offline optimal cache. We find that existing systems overlook two kinds of dependency among the caches. First, reusing a prefix requires both its KV cache and the recurrent state at the resume position, which we call the _reuse dependency_ . Because existing systems evict the two separately [19, 59], each cache keeps data that the other has already made unusable (Figure 2(a)). Second, the value of keeping a cache depends on which other caches are kept, which we call the _value dependency_ . A request resumes only from the latest position at which the caches of all layers are present, so a state at an earlier position is unused while a later state is cached and becomes valuable only once the later one is evicted. Because existing systems value each object on its own, they keep many states from which no request will resume. The caches must therefore be managed and priced jointly.

Figure 2: Caches of one agent context of six KV blocks, with recurrent states after blocks 2, 4, and 6. (a) Separate eviction evicts the state after block 4 and the last two KV blocks, so only the first two blocks stay usable and the next request recomputes four blocks. (b) RadixGraph tracks the requires (solid) and derives (dashed) relations and demotes the last two blocks with their state, so every restore point stays usable.

To solve both problems, we propose RadixGraph, which models the caches of a hybrid LLM as a graph with two kinds of edges (Figure 2(b)). First, _requires_ edges capture the reuse dependency. Each object links to the objects without which it cannot be used, so a request finds the latest position from which it can resume by following these edges. Second, _derives_ edges capture the value dependency. Each records how long it takes to recompute an object from earlier ones, so the value of an object becomes the recomputation time that a request would lose without it, and a change in the cache updates only the values of nearby objects along the derives edges. Our eviction algorithm then weighs these values against the memory that each object occupies and how recently it was used, and its competitive ratio is provably within<sup>9</sup> _/_ 8 of that of the best deterministic online algorithm. 

However, deploying this algorithm in a real serving system reveals gaps between theory and practice at three levels. At the object level, the theory assumes a single tier of memory, whereas a serving system backs GPU memory with host memory, where an evicted object can be demoted at a migration cost instead of being recomputed. At the request level, the theory serves one request at a time, whereas a serving system schedules a queue of requests in batches, which requires co-design between the scheduler and the cache policy. At the cluster level, the theory manages a single cache, whereas a serving system runs many data-parallel replicas, where routing must balance the cache hits of each request against the load of each replica. 

We build PREMIX, which extends RadixGraph to these three levels. First, _hierarchical caching_ values an object in GPU memory by its migration cost and an object in host memory by its recomputation time, so that a single policy decides both demotion and eviction across the tiers. Second, _coordinated scheduling_ lets the cache protect the objects of queued requests and lets the scheduler preempt long recomputations at chunk boundaries to prioritize cache hits. Third, _cache-aware routing_ routes each request by its cache hits on RadixGraph and the load of each replica, and performs load-aware migration of contexts across replicas. 

We implement PREMIX on vLLM [19] and evaluate it with three hybrid LLMs, Qwen3.8-27B, GLM-5.3-Flash, and Muse Spark Open, on NVIDIA B200 GPUs, using two public agentic traces and a production trace. Compared with state-of-the-art systems, PREMIX achieves 2.8–7.1 _×_ higher throughput, 1.9–2.0 _×_ lower mean TTFT, and 2.2–3.5 _×_ lower P99 TTFT on average. In terms of cache miss penalty, it closes 59–99% of the gap between vLLM and an offline optimal cache. 

In summary, this paper makes the following contributions: 

- We analyze production agentic traces on hybrid LLMs and show that evicting the KV cache and the recurrent state separately wastes much of the cache. 

- We propose RadixGraph, which models the caches of a hybrid LLM as a graph, and prove that our eviction algorithm on RadixGraph is near-optimal. 

- We build PREMIX, extending RadixGraph with hierarchical caching, coordinated scheduling, and cache-aware routing to close the gaps between theory and practice. 

- We implement PREMIX on vLLM and evaluate it with three hybrid LLMs and three agentic traces, where it achieves 2.8–7.1 _×_ higher throughput, 1.9–2.0 _×_ lower mean TTFT, and 2.2–3.5 _×_ lower P99 TTFT on average than state-of-the-art systems. 

## 2 Background and Motivation 

### 2.1 Background 

**Hybrid LLMs.** Standard attention dominates the cost of long-context inference, since its prefill computation grows quadratically with the context length and its KV cache grows linearly. Hybrid LLMs therefore keep a few standard attention layers and replace the rest with linear attention, which replaces the softmax with a recurrence over a fixed-size state [10, 17, 50], or sliding-window attention, which attends only to the last _W_ tokens [5]. For instance, Qwen3.8-27B and GLM-5.3-Flash use three linear attention layers per standard attention layer [38, 57], and Muse Spark Open uses 46 sliding-window and 16 standard attention layers [31]. Each kind of layer reuses its cache under a different rule (Figure 1). The KV cache of standard attention serves any prefix of the cached tokens. The recurrent state serves only requests that resume exactly at its position, so engines save _checkpoints_ of the state at selected positions. Sliding-window attention needs only the KV cache of the last _W_ tokens before the resume position. A missing cache can only be recomputed by running the whole model from an earlier position, so the caches of one prefix are useful only together.

Figure 3: Characteristics of the production trace (Prod) and two public agentic traces. (a) Context length per call. (b) New tokens per call, which no earlier call has processed. (c) Time between two uses of the same prefix. (d) Number of model calls per session.

**Prefix caching in serving systems.** Prefix caching keeps the caches of processed prompts and reuses them for later requests that share a prefix [19, 59]. The engine indexes the cached prefixes with a radix tree over fixed-size token blocks, reuses the caches of the longest usable prefix of each request, and computes only the remaining tokens. It also copies computed blocks to host memory and loads them back on a later hit [12, 37, 47, 48]. 

For hybrid LLMs, vLLM and SGLang allocate the KV cache and recurrent states from a unified memory pool and match each request against both [19, 58, 59], but they evict the two separately. They save checkpoints at the end of each prefill chunk and each prompt, and they evict the cached blocks of each kind in least-recently-used (LRU) order without considering which objects depend on each other. A request can thus reuse its prefix only up to the deepest position at which the caches of all layers are present. 

### 2.2 Motivation 

**Agentic workloads.** We first share observations from a production trace of our computer-use agent, with 189K model calls from 8.9K sessions. The trace records only metadata, and no prompt, output, or user content was collected or analyzed. TraceLab [62] and AgentX [40] show the same patterns (Figure 3). 

- **P1: Reuse dominates.** The median call carries 59K tokens of context but only 1K new tokens (Figure 3(a)(b)), and 96.4% of the prompt tokens are reusable. 

- **P2: Long idle gaps.** The median reuse interval is 14 s, but 16.8% of the reuses occur after more than one minute (Figure 3(c)), so many idle contexts occupy GPU and host memory. 

- **P3: Diverse resume points.** A session issues 10 calls at the median and 57 at the 90th percentile (Figure 3(d)), and edits and retries resume inside contexts. Keeping only the latest state of each context would recompute 53% of the prefill tokens, yet one state of Qwen3.8-27B is as large as the KV cache of 2,350 tokens. 

**Existing systems waste reuse.** We then replay the trace with vLLM and SGLang on the three setups of §6.1, at request rates from low load to saturation with a P99 TTFT SLO of 10 s, and find that they suffer from frequent cache misses and recompute a large share of the reusable prefixes. Since almost every prompt token is reusable (P1), each miss turns into recomputation. At the first rate that violates the SLO, recomputation accounts for 79% of the prefill tokens of SGLang on Qwen3.8-27B, and vLLM shows the same trend. Together with the time that later requests wait for it, recomputation accounts for 66–88% of the P99 TTFT around this rate (Figure 4(a)). This waste stems from cache decisions, not memory capacity. With the same memory, the offline optimum avoids at least 54% of this recomputation and loading time and cuts the P99 TTFT by 2.5 _×_ . 

**Caches depend on one another.** We further find that this waste arises because the caches depend on one another, so a better policy for each kind of cache cannot avoid it. Even a _per-kind_ offline optimum, which manages the KV cache and the recurrent states optimally under the best split of the memory, has a 28–123% higher P99 TTFT than the _joint_ offline optimum when memory is the bottleneck. First, the caches have a reuse dependency. A KV hit cannot be reused without a recurrent state at its end, and vice versa (Figure 5(b)–(d), (g)). When serving GLM-5.3-Flash, SGLang recomputes 52% of the reusable tokens, and missing states cause 62% of this recomputation (Figure 4(b)). Second, the caches have a value dependency. A request resumes only from the latest position at which all caches are present, so an earlier checkpoint is unused while a later one is cached, unless a request resumes inside the context (Figure 5(e), (f)). Yet states take 46% of the GPU memory of SGLang, although 95% of them are never used again (Figure 4(c)).

Figure 4: Prefix caching in SGLang on the production trace, with Qwen3.8-27B in (a) and GLM-5.3-Flash in (b) and (c).

Figure 5: How a request is served from the caches of a hybrid LLM. Each panel shows the cached blocks and checkpoints of a context and, below them, which tokens of the next request are reused, recomputed, loaded, or new.

### 2.3 Analysis 

To understand why managing the caches jointly is hard, we formalize prefix caching for LLMs as a dependency-aware caching problem [9]. 

**Definition 1** (Cache model). Cache objects form a dependency graph _O_ = ( _V, E_<sup>_r_</sup> ), in which a _requires_ edge _u → v_ in _E_<sup>_r_</sup> means that _u_ is usable only if _v_ is cached. A cache state is a subset _C ⊆ V_ . Let _f_ : 2<sup>_V_</sup> _× V →_ R _≥_ 0 give the time _f_ ( _S, v_ ) to compute an object _v_ from a cache state _S_ . A request _x_ whose prompt ends at the object _Px_ has the recompute cost _cx_ ( _C_ ) = _f_ ( _C, Px_ ). 

A policy serves a sequence of requests with a cache of capacity _k_ . Serving _x_ costs _cx_ ( _C_ ) and adds the objects that its prefill computes, after which the policy evicts objects to fit in _k_ , so as to minimize the total recompute cost. 

**KV caching is simple.** For a KV cache, each block requires only its parent, so _O_ is the radix tree of prompts, and _f_ ( _S, v_ ) = _d_ ( _a, v_ ) is a distance on the tree, where _a_ ends the longest prefix of _v_ in _S_ . Differences along the tree, _w_ ( _k_ ) = _f_ (∅ _, k_ ) _− f_ (∅ _, k_<sup>_′_</sup> ), turn it into vertex weights, so each block is valued independently by its recompute cost _w_ ( _k_ ) and its next use. LRU exploits this by refreshing every block on the path of a request and evicting the least recently used leaf, so a block never leaves the cache before its descendants. 

**Proposition 1.** _With unit block sizes and recompute costs, (a) the KV caching problem can be solved in polynomial time offline, and (b) LRU achieves the best competitive ratio of any deterministic online policy._ 

**Hybrid caching is hard.** In hybrid LLMs, the recompute cost of an object depends not only on the KV blocks before it but also on the earlier state from which prefill resumes. The two dependencies of §2.2 change the structure of the problem. By the reuse dependency, a state or a window and the KV blocks before it are useful only together, so they are _complementary_ , and the time they save is _supermodular_ over them, that is, worth more together than apart. By the value dependency, states on the same path replace each other, since _x_ restores from only one of them, so they are _substitutable_ , and the time they save is _submodular_ , that is, worth less together. No edge weights on _O_ capture these interactions, so _f_ is no longer a distance, and no object can be valued on its own, which makes the problem extremely hard even in offline settings. 

**Theorem 1.** _Offline hybrid caching is strongly NP-hard, even with unit recomputation costs (Appendix A)._ 

## 3 RadixGraph 

### 3.1 Definition 

We formalize the hybrid caching problem of §2.3 by RadixGraph, which extends the dependency graph _O_ . 

**Definition 2** (RadixGraph). The RadixGraph of _O_ = ( _V, E_<sup>_r_</sup> ) is the graph _G_ = ( _V, E_<sup>_r_</sup> _∪ E_<sup>_d_</sup> ), which adds a set _E_<sup>_d_</sup> of _derives_ edges. Let π( _u_ ) _⊆ V_ be the restore point of _u ∈ V_ , containing _u_ and every object that _u_ reaches along requires edges. For objects _u̸_ = _v_ , a derives edge _u ⇒ v_ is in _E_<sup>_d_</sup> and has the weight _wu,v_ = _f_ (π( _u_ ) _, v_ ) if and only if _f_ (π( _u_ ) _, v_ ) _< f_ (π( _u_ ) _\{u}, v_ ). 

Figure 6(a) shows the RadixGraph of an agent context with linear attention, in which a subagent forks after block _k_ 4. A prompt of _p_ blocks ends at the state σ _p_ , which requires _kp_ , and each KV block requires its parent. Prefill resumes only from a state, so every earlier state σ _q_ derives σ _p_ with the weight _wq,p_ , and _w_ 0 _,p_ = _f_ (∅ _,_ σ _p_ ) computes σ _p_ from scratch. The restore point π(σ _q_ ) holds σ _q_ and _k_ 1 _,..., kq_ , and we write it π<sup>_q_</sup> , or π<sup>_q_</sup> _x_<sup>on the prompt of</sup><sup>_x_.</sup> 

### 3.2 Algorithms 

We now design the algorithms of PREMIX on RadixGraph, which rest on two properties of derives edges. 

**Lemma 1.** _(a) The derives edges form a DAG, in which every edge points to a later position on a prompt. (b) If a ⇒ v and q ⇒ v with a before q, then a ⇒ q and wa,v_ = _wa,q_ + _wq,v._ 

Both follow from prefill, which resumes at one position and computes the blocks after it in order, so a later restore point leaves less to recompute. Since a restore point is usable only as a whole, we transform the cache model of §2.3 so that restore points become its objects. 

**Theorem 2.** _Let_ φ( _O,C, f_ ) = ( _O_ π _,C_ π _, f_ π) _with O_ π = (π( _V_ ) _,_ ∅) _, C_ π = _{_ π( _u_ ) : π( _u_ ) _⊆ C}, and f_ π( _S,_ π( _v_ )) = min (︁ _{ f_ (∅ _, v_ ) _} ∪{wu,v_ : _u ⇒ v,_ π( _u_ ) _∈ S}_ )︁ _. For a request x with_ π( _Px_ ) _̸ ⊆ C, (a)_ φ _keeps the cost of x, cx_ ( _C_ ) = _f_ π( _C_ π _,_ π( _Px_ )) _, and (b) f_ π( _C_ π _,_ π( _Px_ )) = _wq,Px for the latest vertex q of_ Π _x_ ( _C_ ) = _{_ 0 _} ∪{u ⇒ Px_ : π( _u_ ) _∈ C_ π _} on the prompt of x._ 

The map φ thus turns hybrid caching into a problem with the same costs that behaves like KV caching. _O_ π has no requires edges, since the complementarity stays inside each restore point, and by (b), _f_ π is a distance along derives edges, so the substitutability reduces to taking the latest usable restore point, as a KV cache takes its longest cached prefix. Taking differences, Lemma 1(b) splits the time that _C_ saves for _x_ , _w_ 0 _,Px − cx_ ( _C_ ), into the weights _wa,q_ between consecutive vertices _a_ and _q_ of Π _x_ ( _C_ ), so each usable restore point is valued on its own. The algorithms below work on φ( _O,C, f_ ). 

**Planning.** By Theorem 2(b), a request _x_ restores from the latest usable restore point π( _q_ ) on its prompt. Planning finds _q_ in one pass that walks the KV blocks of _x_ and stops at the first missing one, since every later restore point needs it. The last position before this block whose state is cached is _q_ . Prefill then recomputes the blocks after _q_ and adds the objects it computes to the cache as restore points for later requests. 

**Pricing.** Restore points share objects in _O_ , so pricing charges the value _wa,q_ of π( _q_ ) to the objects that it adds to π( _a_ ), which form the _segment_ π( _q_ ) _\_ π( _a_ ) of _q_ . The segments on a path are disjoint. The _price_ of an object in the segment of _q_ is _wa,q_ , which is intuitively its value in a cache, and an object in no usable restore point has price zero. 

**Proposition 2.** _Fix C and a request x. (a) For U ⊆_ Π _x_ ( _C_ ) _, the loss_ min _u∈_ Π _x_ ( _C_ ) _\U wu,Px − cx_ ( _C_ ) _is supermodular in U. (b) Let q and a be the latest vertices of_ Π _x_ ( _C_ ) _and_ Π _x_ ( _C \ {o}_ ) _. Evicting an object o increases cx_ ( _C_ ) _by wa,q if o ∈_ π( _q_ ) _, and leaves it unchanged otherwise._ 

By Proposition 2(b), the price is exactly what a request that restores from π( _q_ ) loses without the object. In Figure 7, evicting _k_ 3 costs its price _w_ 2 _,_ 4, whereas σ2 costs nothing while π<sup>4</sup> _x_<sup>is usable. A price changes only when an adjacent restore</sup> point becomes usable or unusable, which reprices only the objects in the segments around it. 

**Eviction.** The prices drive a Landlord policy [54] over the contexts in the cache. Each context is credited with the price of its last segment, the time to recompute it from the previous usable restore point, and loses this segment when the credit runs out, so every eviction costs exactly its price. Each context also protects the few restore points that its next rewinds may need. We prove that it is near-optimal under practical agentic workloads (Appendix B). 

**Theorem 3.** _The competitive ratio of the eviction algorithm on RadixGraph is within_ 9 _/_ 8 _of that of the best deterministic online algorithm._ 

### 3.3 Gaps between Theory and Practice 

Theorem 3 holds for an idealized system, from which a serving system departs at three levels.

**Object level.** The theory assumes a single tier of memory, in which an evicted object is lost. A serving system backs GPU memory with a finite host memory, so an evicted object can be demoted and later loaded at a migration cost instead of being recomputed. Tiering thus changes the cost of a miss rather than only its occurrence, so an object in GPU memory is worth its load time and one in host memory its recomputation time. Since every demotion displaces an object in host memory, the system must decide jointly which objects to keep, demote, and drop. §4.2 closes this gap with hierarchical caching.

Figure 6: RadixGraph and the overview of PREMIX. Panel (a) omits the derives edges into KV blocks and from σ2 to σ<sup>_′_</sup> 6<sup>.</sup>

Figure 7: Restore points and the loss of evicting an object. A request restores at the end of a context with two restore points, π<sup>2</sup> _x_<sup>and π4</sup> _x_<sup>, each of which groups a state with the KV blocks</sup> before it.

**Request level.** The theory serves one request at a time without knowing the next. A serving system batches and orders a queue of requests, so part of the future is known and the order of service is a decision. A cache that ignores the queue may evict objects that queued requests need, and a request that recomputes an evicted context delays the requests behind it, even fully cached ones. §4.3 closes this gap by coordinating scheduling with caching.

**Cluster level.** The theory manages a single cache. A deployment runs many data-parallel replicas, so the replica that serves a request determines what it can reuse. Existing routers balance prefix affinity against load [26, 41, 44], but they estimate reuse from the matched prefix, whereas a hybrid LLM reuses a prefix only up to its latest usable restore point. §4.4 closes this gap with cache-aware routing.

## 4 Design

### 4.1 Overview

PREMIX is a serving system for hybrid LLMs that manages their caches and requests on RadixGraph. The key idea of PREMIX is to extend RadixGraph at the three levels of §3.3, to tiered memory at the object level, to the scheduler at the request level, and across data-parallel replicas, or ranks, at the cluster level.

Figure 6(b) presents the architecture of PREMIX, in which the RadixGraphs of all data-parallel ranks form a hierarchy over the GPU memory of each rank and the host memory that the ranks share. Within each rank, RadixGraph decides which objects to keep in GPU memory, demote to host memory, or discard, and it stages the objects of queued requests before they run (§4.2). On top of it, the scheduler forms batches from the plans of queued requests and coordinates with RadixGraph in both directions (§4.3). Across ranks, the router dispatches each request to the rank with the highest affinity for it (§4.4).

### 4.2 Hierarchical Caching 

Hierarchical caching closes the gap at the object level by extending the eviction policy of RadixGraph to tiered memory. Every object is priced in the tier where it resides, so that the same prices decide which objects stay in GPU memory, which move to the shared host memory, and which are dropped. 

**Tiered planning and pricing.** With host memory, a request _x_ restores from the restore point in Π _x_ ( _C_ ) with the lowest cost

$$
\mathrm{cost}(u) = \sum_{v \in \pi(u)} \mathrm{load}(v) + w_{u,Px}, \tag{1}
$$

**Algorithm 1** Planning and Pricing in Tiered Memory

```
1: function PLAN(x)
2:   best ← (0, w_{0,Px}); sum ← 0
3:   for each position p on the prompt of x do
4:     if k_p is not cached then break
5:     sum ← sum + load(k_p)   ▷ prefix sum
6:     if π_p is usable then
7:       c ← sum + load(σ_p) + w_{σ_p,Px}
8:       if c < best.cost then best ← (p, c)
9:     end if
10:  end for
11:  return best.pos
12: end function
13: function PRICE(o)
14:  R ← {p : π_p is usable and o ∈ π_p}
15:  if R = ∅ then return 0  ▷ useless
16:  if o.tier = GPU then return load(o)  ▷ demote
17:  q ← min R; a ← max{r < q : π_r is usable}
18:  return w_{a,q}  ▷ drop
19: end function
20: function UPDATE(p)  ▷ π_p written or lost
21:  a ← max{r < p : π_r is usable}
22:  for all o after a up to the next usable restore point do
23:    o.price ← PRICE(o)
24:  end for
25: end function
```

**Algorithm 2** Eviction in a Tier

```
1: function TOUCH(o)  ▷ o used or written
2:   credit(o) ← o.price
3: end function
4: function ENSURESPACE(τ, b)  ▷ free b bytes in tier τ
5:   drop the objects in τ whose price is zero
6:   while the free memory of τ is less than b do
7:     E ← unpinned objects in τ
8:     if τ is host memory then E ← {o ∈ E : no cached object requires o}
9:     U ← {o ∈ E : o is not referenced}
10:    if U = ∅ then  ▷ known future
11:      o ← object in E with the latest next use
12:    else
13:      δ ← min_{u∈U} credit(u)/size(u)
14:      for all u ∈ U do
15:        credit(u) ← credit(u) − δ·size(u)
16:      end for
17:      o ← object in U with zero credit  ▷ Landlord
18:    end if
19:    if τ is GPU memory then
20:      ENSURESPACE(host, size(o)); demote o
21:    else
22:      q ← min{p : o ∈ π_p}  ▷ π_q loses o
23:      drop o; UPDATE(q)
24:    end if
25:  end while
26: end function
```

where load(v) is zero for an object in GPU memory and the time to load it otherwise. PLAN in Algorithm 1 finds it in one pass along the path of _x_ . Its only constants are the measured bandwidth between host and GPU memory and the prefill time. PRICE charges an object in host memory its price of §3.2, and an object in GPU memory its load time, since demotion keeps every restore point usable. UPDATE reprices only the objects in the segments around a changed restore point. 


**Price-driven eviction.** PREMIX runs the Landlord policy of §3.2 in each tier on individual objects rather than whole contexts, with the prices that RadixGraph maintains as credits (Algorithm 2). When an object is used or written, its credit resets to its price. When a tier runs short of memory, PREMIX lowers the credits of all candidates in proportion to their sizes until some credit reaches zero, and it evicts that object, demoting it from GPU memory to host memory or discarding it from host memory. An object thus remains in a tier only while its recovery time per byte exceeds the memory pressure accumulated since its last use. With equal prices per byte, this policy reduces to LRU, and replacing it with the LRU policy and host offloading of vLLM lowers the throughput by 27–47% (§6.3). In GPU memory, demotion keeps every restore point usable, so an object costs only its own load time, and a checkpoint can leave GPU memory while its KV blocks stay, or the other way around (Figure 8(a)). In host memory, an object is dropped only after every object that requires it, so the state of the last segment of a context leaves first, and its KV blocks then fall to price zero and follow it, as in §3.2. The state of an earlier restore point stays in a tier while its price justifies its size, so later rewinds can still use it. Prices themselves change with the cache. The price of an object rises when the object is demoted or loses the restore point that it falls back to, and it drops to zero when no usable restore point contains the object, which is then dropped first (Figure 8(b)).

**Checkpoint placement.** PREMIX treats checkpoint placement as proposing restore points rather than committing memory to them, since price-driven eviction later retains only the checkpoints whose saved recomputation justifies their size. Writing a checkpoint only copies a state that the prefill already holds, but the engine can write only a few checkpoints per chunk. PREMIX assigns these slots to the positions at which requests are known or likely to resume. A request that resumes at a position without a checkpoint restores from the nearest restore point before it, so a misplaced checkpoint costs at most this recomputation. 

**Proactive tier maintenance.** Beyond eviction on demand, PREMIX maintains both tiers proactively. It reclaims first the objects that no longer serve any request, since UPDATE sets the price of every object outside all usable restore points to zero. It also stages the objects that queued requests will soon need, loading them from host memory in the service order of the queue while earlier batches run.

Figure 8: Eviction in PREMIX. (a) A checkpoint is demoted to host memory while its KV blocks stay in GPU memory. (b) The price of _k_ 5 in (a) changes as it is demoted and as the restore points around it are lost.

Figure 9: Cache-aware routing of a request whose prefix resides on a congested rank.

### 4.3 Coordinated Scheduling 

Coordinated scheduling closes the gap at the request level by letting RadixGraph exchange hints with the scheduler of each rank. The queue tells RadixGraph which objects will be used soon, and RadixGraph tells the scheduler how much each queued request will cost. 

**Scheduling hints.** The scheduler passes the plans of queued requests to the cache as hints, which adjust both the eviction order and the prefetching order to the near future of the workload. Every object in the plan of a queued request carries a reference, and referenced objects are excluded from the Landlord candidates until no unreferenced candidate remains. Among referenced objects, PREMIX evicts the one whose next use in the service order is the latest, following Belady’s rule [4]. 

**Cache-aware batching.** Conversely, the scheduler forms every batch from the plans in the queue, so that the state of the cache determines which requests run first (Algorithm 3 in Appendix E). At each chunk boundary, it lets a request whose plan recomputes an evicted context yield to queued requests whose plans are full hits. The paused prefill retains its recurrent state at the chunk boundary, so it later resumes without recomputation (Figure 6(b)). A request yields only while doing so keeps the largest predicted TTFT _T_<sup>ˆ</sup> _y_ of any queued request _y_ within its value under FCFS. Algorithm 3 is therefore starvation-free.

### 4.4 Cache-Aware Routing 

Cache-aware routing closes the gap at the cluster level by extending RadixGraph across ranks. Each rank runs its own engine with its own GPU memory, while the ranks of a node share host memory and are connected by NVLink. The router sees where and at what cost each prefix can be reused on every rank, and balances this reuse against the load of each rank. 

**Rank affinity.** PREMIX plans each request against the hierarchical RadixGraph from the viewpoint of every rank, pricing each object by its location relative to that rank. An object in the GPU memory of the rank costs nothing, an object in the shared host memory costs its transfer over PCIe, an object in the GPU memory of another rank costs its transfer over NVLink, and a missing object costs its recomputation. The affinity of a rank for a request is the time that its plan saves over computing the request from scratch, minus the backlog of that rank, and the router dispatches the request to the rank with the highest affinity (Figure 9). Successive requests of a session are routed independently, so a session stays on the rank that holds its prefix while that rank keeps up, and every rank can restore the objects that any rank has demoted to the shared host memory. 

**Cache migration.** When the prefix of a request resides in the GPU memory of another rank but a different rank has the highest affinity, typically because the owning rank is congested, PREMIX migrates the objects of the selected restore point instead of recomputing or reloading them. Migration moves only the objects of that restore point rather than the whole context, and PREMIX issues the transfers in the service order of the destination rank, so that they overlap with the batches that run before the request. Since the plan prices migration with the measured NVLink bandwidth, PREMIX migrates only when the transfer is cheaper than loading from host memory or recomputing. 

## 5 Implementation 

We implement RadixGraph as a standalone library in about 4.3K lines of Rust with a Python binding. A model declares only its object kinds and requires edges, and an engine calls the library through a small interface (Appendix D). Porting PREMIX to another serving system therefore needs only a thin adapter between this interface and the memory of the engine. We developed PREMIX with Claude Code [2], an AI coding agent, under strict human review and CI/CD.

Figure 10: P99 and mean TTFT of SGLang, vLLM, Marconi, and PREMIX under different throughputs.

**Integration with vLLM.** We integrate PREMIX into vLLM 0.34 [19] with about 3.0K lines of Python. vLLM keeps the physical allocation of memory, and its block pool asks the library which objects to demote or drop whenever it runs out of free pages. The library also selects the restore point of each request, orders the waiting queue, and issues the transfers between GPU and host memory, which vLLM executes through its offloading connector.

**Simulator.** We extend the ServingStudio simulator [61] to model the memory layouts and schedulers that SGLang and vLLM use for hybrid LLMs. The simulator runs the same RadixGraph library as vLLM, and we use it to compute the offline optimum and the per-kind optimum (Appendix C). We calibrate it with latencies measured on each setup, and its predictions agree with real runs of SGLang (Appendix F).

## 6 Evaluation

### 6.1 Evaluation Setup

**Testbeds and models.** We evaluate three hybrid LLMs on NVIDIA B200 GPUs, covering three combinations of caches to test whether RadixGraph applies to each of them. Qwen3.8-27B [38] is a dense model with 48 Gated DeltaNet layers and 16 full-attention layers, which we serve with tensor parallelism on 2 GPUs (Setup A, TP = 2). GLM-5.3-Flash [57] is a mixture-of-experts (MoE) model with 18B of 320B parameters active, whose 34 KDA layers keep recurrent states and whose 11 sparse-attention layers keep a latent KV cache; we serve it with data parallelism with expert parallelism on 4 GPUs (Setup B, DEP = 4). Muse Spark Open [31] is an MoE model with 42B of 816B parameters active, with 46 sliding-window layers ( _W_ = 2048), 16 full-attention layers, and no recurrent state; we serve it with data and tensor parallelism ranks with expert parallelism on 8 GPUs (Setup C, DP = 4, TP = 2, EP = 8). We allocate 190 GB of host memory in proportion for each GPU with 1.5 TB in total for 8 GPUs. We consider a prefill-decode disaggregation scenario and measure time-to-first-token (TTFT) on the prefill node.

**Workloads.** We replay the three traces of §2.2 on every setup. The traces record lengths but not text, so we synthesize tokens that preserve the prefix relations of each trace. To vary the load, we scale the intervals between session arrivals and keep the intervals within each session unchanged.

**Baselines.** We compare PREMIX with (1) SGLang v0.5.23 with prefix caching, HiCache, and the unified memory support<sup>1</sup> [46, 47, 59], (2) vLLM v0.34.0 with automatic prefix caching, its hybrid-model support, and CPU offloading [19], and (3) Marconi [33] on vLLM, for which we use the best configuration with FLOP-aware eviction. All systems use the same hardware, parallelism, precision, block sizes, partition of GPU memory, and host memory. We keep these versions fixed throughout the evaluation.

> 1We found its performance unstable across workloads during evaluation, so for each workload, we report the best performance across configurations.

Figure 11: Comparison with the offline optimum. (a) Share of the gap between vLLM and the offline optimum that PREMIX closes. (b) Share of the gap between PREMIX and the offline optimum that PREMIX closes on Setup A with Prod when it sees the next _H_ requests. 

### 6.2 End-to-End Performance 

**Comparison with existing systems.** Figure 10 shows the P99 and mean TTFT of all systems as the throughput, counted in prompt tokens of completed requests per second, grows from low load until every system saturates. Under a 10-second P99 TTFT target, PREMIX sustains up to 25.6 _×_ , 4.1 _×_ , and 4.7 _×_ higher throughput than SGLang, vLLM, and Marconi, respectively. Below these loads, it lowers mean TTFT by up to 5.2 _×_ , 4.1 _×_ , and 4.1 _×_ , and P99 TTFT by up to 7.5 _×_ , 3.8 _×_ , and 4.3 _×_ . On average, it sustains 7.1 _×_ , 2.8 _×_ , and 3.3 _×_ higher throughput, and it lowers the mean TTFT by 1.9 _×_ , 1.9 _×_ , and 2.0 _×_ and the P99 TTFT by 3.5 _×_ , 2.2 _×_ , and 2.3 _×_ . Marconi performs slightly worse than vLLM, because its FLOP-aware eviction favors long sequences over recently used ones, which lowers its usable hit rate by 1.4–8.3 percentage points near the SLO. On Setup A, every system keeps most contexts cached at low request rates, and PREMIX performs on par with the baselines. On Setups B and C, PREMIX is ahead from the lowest load, because it sends each request to the replica where RadixGraph finds the latest usable restore point of its prefix. As the load grows, the working set of live contexts exceeds the cache, and the baselines start to recompute long prefixes, which delays the requests behind them. PREMIX keeps the objects that save the most time per byte and schedules requests around the cache, so its TTFT grows more slowly. On Setup A, which serves all requests with a single replica, PREMIX still sustains 1.3–2.0 _×_ the throughput of vLLM. 

**Optimality analysis.** We compute the offline optimum on RadixGraph in the simulator, which makes the cache decisions that minimize the total time of recomputation and loading under exactly the same request arrivals, knowing every future request in advance (Appendix C). For a baseline, we report the share of its gap to the optimum that PREMIX closes, (costbase _−_ costPREMIX) _/_ (costbase _−_ costopt), where cost is the cache miss penalty, that is, the total time of recomputation and loading. Figure 11(a) shows that PREMIX closes 59–99% of the gap between vLLM and the offline optimum across setups and traces.

Figure 12: Performance breakdown. P99 and mean TTFT of vLLM, PREMIX without each extension, and PREMIX as the request rate grows.

To understand the remaining gap, Figure 11(b) lets PREMIX see the next _H_ requests on Setup A with Prod. As _H_ grows, PREMIX closes 80% of its gap to the optimum with _H_ = 256 and 95% with _H_ = 1 _,_ 024. The remaining gap therefore comes mostly from requests that have not yet arrived. 

### 6.3 Ablation Study 

We first remove each extension of PREMIX as a whole, and then the components within each extension one at a time. 

**Performance breakdown.** Figure 12 removes one extension of PREMIX at a time and compares the end-to-end performance with that of vLLM and PREMIX. Without hierarchical caching, PREMIX sustains 0.53–0.73 _×_ of its throughput. Without coordinated scheduling, it sustains 0.64–0.98 _×_ , and without cache-aware routing, 0.32–0.74 _×_ . Near the SLO, recomputation and the time that requests wait for the recomputation of others account for 68–79% of the P99 TTFT under vLLM and 33–36% under PREMIX. For a model without recurrent states, PREMIX uses the same algorithms with only a different declaration of its object kinds and requires edges, and removing hierarchical caching still lowers its throughput by 46%. 

**Hierarchical caching.** Figure 13(a) shows the throughput of PREMIX without each component of hierarchical caching. Without exact prices, the throughput drops by 22%. With constant prices, the policy values the state or window at the end of a long context like a KV block of the same size, although it saves far more recomputation. Writing checkpoints only at chunk ends lowers the throughput by 4%, because requests that resume at a fork or at the end of a prompt then recompute from an earlier checkpoint. Without staging, the throughput drops by 6% with half of the GPU memory, where queued requests find more of their objects in host memory. Without reclaim, and with host memory keeping copies of the objects in GPU memory as in vLLM, the throughput drops by 29%, because the copies occupy 64% of host memory.

Figure 13: Ablation study. Each bar is the throughput of PREMIX without one component, normalized to PREMIX.

Figure 14: Throughput, normalized to vLLM with the default resources, as the memory varies.

**Coordinated scheduling.** Figure 13(b) shows the same for coordinated scheduling. Scheduling hints barely change the throughput under the SLO, but they decide how fast PREMIX degrades beyond it. With half of the GPU memory and a load 13% above the SLO, removing them raises the mean TTFT by 4.9 _×_ and the P99 TTFT by 3.1 _×_ , because the cache then evicts the objects of queued requests. With FCFS, the throughput drops by 41%, since long recomputations delay the full hits behind them. 

**Cache-aware routing.** Figure 13(c) compares the routing of PREMIX with routing every session to the rank that holds its prefix and with round-robin routing. Prefix-affinity routing overloads the ranks of long sessions and lowers the throughput by 20%. Round-robin routing sends most requests away from the rank that holds their prefix. Migration then moves their contexts, which keeps the usable hit rate within one percentage point but triples the migration traffic, and the throughput still drops by 34%. PREMIX routes by service time plus waiting time, which keeps a usable hit rate of 95% while balancing the load across ranks. Without migration, the throughput drops by 36%, and without the shared host pool by 48%. With the balancer of vLLM instead, PREMIX recomputes 5.9 _×_ as many tokens. 

### 6.4 Sensitivity and Overhead 

Figure 14 varies one resource at a time and keeps the others at their defaults. The gain of PREMIX over vLLM grows with the GPU memory, from 1.22 _×_ at half of it to 1.50 _×_ at 1.15 _×_ of it. Host memory matters more. vLLM gains nothing from half the host memory over none, since a write-through host tier smaller than GPU memory holds only copies of GPU content, whereas PREMIX with half the host memory already sustains more than vLLM with all of it. With twice the host memory, PREMIX sustains 1.53 _×_ the throughput of vLLM.

Figure 15: Scheduling time per step of PREMIX as the number of live requests grows. 

Figure 16: P99 and mean TTFT of vLLM, the distilled rules, and PREMIX on Setup A as the request rate grows. 

Figure 15 shows the time that PREMIX spends in each scheduling step, including planning, eviction, and ordering. Its median stays below 0.42 ms and its P99 below 1.4 ms with up to 953 live requests. 

## 7 Distilling RadixGraph 

Adopting RadixGraph requires replacing the cache manager of a serving system. We therefore distill the decisions of PREMIX into three rules that need neither the graph nor its prices, and we measure how much of the gain they keep. Each rule follows from the prices on RadixGraph.

**Proactive state offloading.** Recurrent states can be offloaded aggressively to lower-tier memory or storage, without keeping a copy in higher-tier memory. A recurrent state has a fixed size regardless of the context length, so fetching it back takes a short and bounded time, whereas the KV cache that it requires grows with the context. Under the prices of RadixGraph, a state in GPU memory is thus worth only its small load time, and offloading states first leaves GPU memory to the KV cache. 

**Sparse state checkpoints.** The retention of checkpoints in higher-tier memory can follow sparsity. A request resumes from the latest checkpoint of its context, so an earlier checkpoint serves only rewinds and forks, and it saves only the recomputation from the checkpoint before it. Higher-tier memory therefore keeps a checkpoint at position _p_ only if _p − q ≥_ ( _T − p_ ) _/_ 2, where _q_ is the previous checkpoint and _T_ is the latest position of the context, unless a fork branches after _p_ , and it leaves the other checkpoints to lower-tier memory. The distances of the retained checkpoints from _T_ then grow geometrically, so a context keeps _O_ (log _T_ ) checkpoints in higher-tier memory. 

**Grouped Landlord.** Eviction can run Landlord on groups instead of individual objects. Each group is the tail of a context, which consists of its latest checkpoint and the KV cache back to the previous checkpoint, and it is credited with its recomputation time. Evicting a whole group never leaves KV blocks without their state or a state without its KV cache, so every eviction costs exactly its credit. Before any group, both tiers drop the objects that no request can use. 

**Evaluation.** We implement the rules in vLLM and compare them with vLLM and PREMIX on Setup A (Figure 16). The rules keep much of the gain of PREMIX over vLLM. They sustain 1.12–1.22 _×_ the throughput of vLLM, and near the SLO of PREMIX, they keep 70–83% of its reduction in mean TTFT. However, the rules still fall short of PREMIX, which sustains 1.32–2.04 _×_ the throughput of vLLM due to lack of adaptability to the real-time workload. 

## 8 Related Work 

**Prefix caching for LLM serving.** vLLM [19] and SGLang [59] reuse the KV cache of shared prefixes with paged blocks and radix trees. Other systems share it across prompts [14, 52], extend it to host memory and storage [12, 37, 47, 48, 55], compress it [25], reuse chunks that are not prefixes [51], or prefetch it for agent workflows [34], and LRU is competitive with more complex eviction policies on production traces [24]. These systems manage only the KV cache of full attention. 

**Prefix caching for hybrid LLMs.** Hybrid LLMs combine full attention with linear attention [10,15,17,20,32,50] or sliding windows [5, 13]. Prior work selects where to save recurrent states [33, 42], compresses or recomputes them [23, 56], reuses caches regardless of their positions [22], or allocates all caches from one pool [46,58], but keeps each kind of cache under its own policy. PREMIX represents all caches in one graph and evicts by recovery costs computed on it. 

**Cost-aware caching.** Belady’s algorithm [4, 29] is optimal offline for objects of equal size and cost, and LRU achieves the best deterministic competitive ratio for paging [43]. GreedyDual-Size [7], Landlord [53, 54], and others [3, 16] handle different sizes and costs, for which offline caching is NP-hard [8, 11]. Practical policies [28, 30, 35, 49] improve hit rates, and tree and dependency caching [6, 9] cache the dependencies of an object with it. All of them value each object on its own. 

**Scheduling and routing with caches.** Serving systems disaggregate prefill and decoding [36, 37, 60], chunk prefills [1], migrate requests [45], schedule the calls of applications and agents [21, 27], and route requests for prefix reuse [26, 41, 44], but they estimate reuse from the matched prefix alone, whereas PREMIX computes the service time of each request on RadixGraph. 

## 9 Conclusion 

Hybrid LLMs keep several kinds of caches for the same prefix, and agentic workloads reuse these caches in ways that make their dependencies matter. We showed that existing serving systems ha, which manage each kind of cache separately, waste many reuse opportunities, and that most of the waste comes from interactions between caches. We presented PREMIX, which represents all caches of a model and their dependencies with RadixGraph and computes eviction, tier placement, prefetching, scheduling, and routing on it. On three hybrid LLMs and three agentic traces, PREMIX achieves 2.8–7.1× higher throughput, 1.9–2.0 _×_ lower mean TTFT, and 2.2–3.5 _×_ lower P99 TTFT on average than state-of-the-art systems, and closes 59–99% of the gap in cache miss penalty between vLLM and an offline optimal cache. 

## References 

- [1] Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, and Ramachandran Ramjee. Taming throughput-latency tradeoff in LLM inference with Sarathi-Serve. In _USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , 2024.

- [2] Anthropic. Claude Code, 2025. 

- [3] Nikhil Bansal, Niv Buchbinder, and Joseph Naor. Randomized competitive algorithms for generalized caching. _SIAM Journal on Computing_ , 41(2):391–414, 2012. 

- [4] L. A. Belady. A study of replacement algorithms for a virtual-storage computer. _IBM Systems Journal_ , 5(2):78– 101, 1966. 

- [5] Iz Beltagy, Matthew E. Peters, and Arman Cohan. Longformer: The long-document transformer. _arXiv preprint arXiv:2004.05150_ , 2020. 

- [6] Marcin Bienkowski, Jan Marcinkowski, Maciej Pacut, Stefan Schmid, and Aleksandra Spyra. Online tree caching. In _ACM Symposium on Parallelism in Algorithms and Architectures (SPAA)_ , pages 329–338, 2017. 

- [7] Pei Cao and Sandy Irani. Cost-aware WWW proxy caching algorithms. In _USENIX Symposium on Internet Technologies and Systems (USITS)_ , 1997. 

- [8] Marek Chrobak, Gerhard J. Woeginger, Kazuhisa Makino, and Haifeng Xu. Caching is hard—even in the fault model. _Algorithmica_ , 63(4):781–794, 2012. 

- [9] Julien Dallot, Amirmehdi Jafari Fesharaki, Maciej Pacut, and Stefan Schmid. Dependency-aware online caching. In _IEEE Conference on Computer Communications (INFOCOM)_ , 2024. 

- [10] Tri Dao and Albert Gu. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_ , volume 235 of _PMLR_ , pages 10041–10071, 2024. 

- [11] Lukáš Folwarczný and Jiˇrí Sgall. General caching is hard: Even with small pages. _Algorithmica_ , 79(2):319– 339, 2017. 

- [12] Bin Gao, Zhuomin He, Puru Sharma, Qingxuan Kang, Djordje Jevdjic, Junbo Deng, Xingkun Yang, Zhou Yu, and Pengfei Zuo. Cost-efficient large language model serving for multi-turn conversations with CachedAttention. In _2024 USENIX Annual Technical Conference (USENIX ATC)_ , pages 111–126, 2024. 

- [13] Gemma Team. Gemma 2: Improving open language models at a practical size. _arXiv preprint arXiv:2408.00118_ , 2024. 

- [14] In Gim, Guojun Chen, Seung seob Lee, Nikhil Sarda, Anurag Khandelwal, and Lin Zhong. Prompt cache: Modular attention reuse for low-latency inference. In _Proceedings of Machine Learning and Systems (MLSys)_ , 2024. 

- [15] Albert Gu and Tri Dao. Mamba: Linear-time sequence modeling with selective state spaces. In _Conference on Language Modeling (COLM)_ , 2024. 

- [16] Sandy Irani. Page replacement with multi-size pages and applications to web caching. In _ACM Symposium on Theory of Computing (STOC)_ , pages 701–710, 1997. 

- [17] Kimi Team. Kimi linear: An expressive, efficient attention architecture. _arXiv preprint arXiv:2510.26692_ , 2025. 

- [18] Kimi Team. Kimi K3: Open frontier intelligence. _arXiv preprint arXiv:2607.24653_ , 2026. 

- [19] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)_ , pages 611–626, 2023. 

- [20] Opher Lieber, Barak Lenz, Hofit Bata, et al. Jamba: A hybrid Transformer-Mamba language model. _arXiv preprint arXiv:2403.19887_ , 2024. 

- [21] Chaofan Lin, Zhenhua Han, Chengruidong Zhang, Yuqing Yang, Fan Yang, Chen Chen, and Lili Qiu. Parrot: Efficient serving of LLM-based applications with semantic variable. In _USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , 2024. 

- [22] Yifei Liu, Juntong Wu, Yang Liu, Junhao Hu, Minghao Li, Xiaoxu Chen, and Weihang Chen. HYPIC: Accelerating hybrid-attention LLM serving with position-independent caching. _arXiv preprint arXiv:2607.01299_ , 2026. 

- [23] Yirui Liu, Ruoling Qi, Xuaner Wu, Penghang Liu, and Jian Chen. Tail-Replay: Escaping the curse of linear attention in prefix caching for hybrid LLMs. _arXiv preprint arXiv:2608.30310_ , 2026. 

- [24] Yiyu Liu, Minlan Yu, and Juncheng Yang. When fancy eviction fails: Rethinking cache replacement for LLM prefix reuse. _arXiv preprint arXiv:2609.28870_ , 2026. 

- [25] Yuhan Liu, Hanchen Li, Yihua Cheng, Siddhant Ray, Yuyang Huang, Qizheng Zhang, Kuntai Du, Jiayi Yao, Shan Lu, Ganesh Ananthanarayanan, Michael Maire, Henry Hoffmann, Ari Holtzman, and Junchen Jiang. CacheGen: KV cache compression and streaming for fast large language model serving. In _Proceedings of the ACM SIGCOMM Conference_ , 2024. 

- [26] llm-d Project. llm-d, 2025.

- [27] Michael Luo, Xiaoxiang Shi, Colin Cai, Tianjun Zhang, Justin Wong, Yichuan Wang, Chi Wang, Yanping Huang, Zhifeng Chen, Joseph E. Gonzalez, and Ion Stoica. Agentix: An efficient serving engine for LLM agents as general programs. In _USENIX Symposium on Networked Systems Design and Implementation (NSDI)_ , 2026. 

- [28] Thodoris Lykouris and Sergei Vassilvitskii. Competitive caching with machine learned advice. In _Proceedings of the International Conference on Machine Learning (ICML)_ , 2018. 

- [29] R. L. Mattson, J. Gecsei, D. R. Slutz, and I. L. Traiger. Evaluation techniques for storage hierarchies. _IBM Systems Journal_ , 9(2):78–117, 1970. 

- [30] Nimrod Megiddo and Dharmendra S. Modha. ARC: A self-tuning, low overhead replacement cache. In _USENIX Conference on File and Storage Technologies (FAST)_ , 2003. 

- [31] Meta. Muse Spark Open, 2026. 

- [32] MiniMax. MiniMax-01: Scaling foundation models with lightning attention. _arXiv preprint arXiv:2501.08313_ , 2025. 

- [33] Rui Pan, Zhuang Wang, Zhen Jia, Can Karakus, Luca Zancato, Tri Dao, Yida Wang, and Ravi Netravali. Marconi: Prefix caching for the era of hybrid LLMs. In _Proceedings of Machine Learning and Systems (MLSys)_ , volume 7, 2025. 

- [34] Zaifeng Pan, Ajjkumar Dahyalal Patel, Yipeng Shen, Zhengding Hu, Yue Guan, Wan-Lu Li, Lianhui Qin, Yida Wang, and Yufei Ding. KVFlow: Efficient prefix caching for accelerating LLM-based multi-agent workflows. In _Advances in Neural Information Processing Systems (NeurIPS)_ , volume 38, pages 126246–126265, 2025. 

- [35] Nitish K. Panigrahy, Philippe Nain, Giovanni Neglia, and Don Towsley. A new upper bound on cache hit probability for non-anticipative caching policies. _ACM Transactions on Modeling and Performance Evaluation of Computing Systems_ , 7(2–4):1–24, 2022. 

- [36] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini. Splitwise: Efficient generative LLM inference using phase splitting. In _2024 ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA)_ , pages 118–132, 2024. 

- [37] Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, and Xinran Xu. Mooncake: Trading more storage for less computation — a KVCache-centric architecture for serving LLM chatbot. In _23rd USENIX Conference on File and Storage Technologies (FAST)_ , pages 155–170, 2025. 

- [38] Qwen Team. Qwen3.8-27B, 2026. 

- [39] Qwen Team. Qwen3.8-Flash-Next: A new architecture, towards ultimate cost-efficiency, August 2026. 

- [40] SemiAnalysis. CC traces: Weka, with subagents, v7 only. Hugging Face dataset, June 2026. 

- [41] SGLang Team. SGLang Router, 2025. 

- [42] Mikhail Shirokikh and Sergey Nikolenko. Sparse prefix caching for hybrid and recurrent LLM serving. _arXiv preprint arXiv:2605.05219_ , 2026. 

- [43] Daniel D. Sleator and Robert E. Tarjan. Amortized efficiency of list update and paging rules. _Communications of the ACM_ , 28(2):202–208, 1985. 

- [44] Vikranth Srivatsa, Zijian He, Reyna Abhyankar, Dongming Li, and Yiying Zhang. Preble: Efficient distributed prompt scheduling for LLM serving. In _International Conference on Learning Representations (ICLR)_ , 2025. 

- [45] Biao Sun, Ziming Huang, Hanyu Zhao, Wencong Xiao, Xinyi Zhang, Yong Li, and Wei Lin. Llumnix: Dynamic scheduling for large language model serving. In _USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , 2024. 

- [46] Cheng Wan, Caihua Li, Yonghao Zhuang, Seokwoo Song, Shuwen Wang, and Lianmin Zheng. Unified memory in SGLang: One arena for every token lifetime. LMSYS Org Blog, November 2026. 

- [47] Zhiqiang Xie. SGLang HiCache: Fast hierarchical KV caching with your favorite storage backends. LMSYS Org Blog, September 2025. 

- [48] Zhiqiang Xie, Ziyi Xu, Mark Zhao, Yuwei An, Vikram Sharma Mailthody, Scott Mahlke, Michael Garland, and Christos Kozyrakis. Strata: Hierarchical context caching for long context language model serving. In _20th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , pages 1–16, 2026. 

- [49] Juncheng Yang, Yazhuo Zhang, Ziyue Qiu, Yao Yue, and K. V. Rashmi. FIFO queues are all you need for cache eviction. In _Proceedings of the ACM Symposium on Operating Systems Principles (SOSP)_ , 2023. 

- [50] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated delta networks: Improving Mamba2 with delta rule. In _International Conference on Learning Representations (ICLR)_ , 2025.

- [51] Jiayi Yao, Hanchen Li, Yuhan Liu, Siddhant Ray, Yihua Cheng, Qizheng Zhang, Kuntai Du, Shan Lu, and Junchen Jiang. CacheBlend: Fast large language model serving for RAG with cached knowledge fusion. In _Proceedings of the European Conference on Computer Systems (EuroSys)_ , 2025. 

- [52] Lu Ye, Ze Tao, Yong Huang, and Yang Li. ChunkAttention: Efficient self-attention with prefix-aware KV cache and two-phase partition. In _Proceedings of the Annual Meeting of the Association for Computational Linguistics (ACL)_ , 2024.

- [53] Neal E. Young. The k-server dual and loose competitiveness for paging. _Algorithmica_ , 11(6):525–541, 1994.

- [54] Neal E. Young. On-line file caching. _Algorithmica_ , 33(3):371–383, 2002.

- [55] Lingfan Yu, Jinkun Lin, and Jinyang Li. Stateful large language model serving with Pensieve. In _Proceedings of the European Conference on Computer Systems (EuroSys)_ , 2025.

- [56] Yanqi Yu, Pingwei Sun, Jianchao Tan, Tao Zhang, Yuchen Xie, Xunliang Cai, and Yao Liu. DASC: Decay-aware state compression for hybrid linear-attention serving. _arXiv preprint arXiv:2608.30386_ , 2026.

- [57] Z.ai. GLM-5.3-Flash, 2026.

- [58] Chen Zhang, Kuntai Du, Shu Liu, Woosuk Kwon, Xiangxi Mo, Yufeng Wang, Xiaoxuan Liu, Kaichao You, Zhuohan Li, Mingsheng Long, Jidong Zhai, Joseph Gonzalez, and Ion Stoica. Jenga: Effective memory management for serving LLM with heterogeneity. In _ACM Symposium on Operating Systems Principles (SOSP)_ , pages 446–461, 2025.

- [59] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. SGLang: Efficient execution of structured language model programs. In _Advances in Neural Information Processing Systems (NeurIPS)_ , volume 37, pages 62557–62583, 2024.

- [60] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , pages 193–210, 2024.

- [61] Kan Zhu, Michael Gu, Sheetal Sriram, Mathew Jacob, Keisuke Kamahori, Vic Li, Yi Pan, Dedong Xie, Stephanie Wang, Arvind Krishnamurthy, and Baris Kasikci. Introducing ServingStudio: An integrated workbench for simulating, analyzing, and optimizing LLM serving systems. SyFI Lab Blog, University of Washington, September 2026. https://github.com/SyFI-ServingStudio/ServingStudio.

- [62] Kan Zhu, Mathew Jacob, Chenxi Ma, Yi Pan, Stephanie Wang, Arvind Krishnamurthy, and Baris Kasikci. TraceLab: Characterizing coding agent workloads for LLM serving. _arXiv preprint arXiv:2606.30560_ , 2026.

## A Proofs

We use the notation of §2.3 and §3. 

**Proposition 1.** Part (a) follows from Proposition 3 in Appendix A.1, whose rule runs in polynomial time. For (b), we show that LRU is _k/_ ( _k − h_ + 1)-competitive for a cache of _k_ blocks against an offline optimum with _h ≤ k_ blocks, and that no deterministic online policy achieves a lower ratio. Every block has size and cost one, and every prompt fits in a cache of _h_ blocks. Expand each request into the blocks of its path, from the leaf to the root, so that every block is referenced after its descendants on the path. A block is then never less recently used than any of its cached descendants, so LRU on the expanded sequence evicts only leaves and is exactly the LRU of §2.3. Because its cache stays closed under prefixes, the blocks that a request recomputes are exactly its missing blocks, and its cost equals its number of faults on the expanded sequence. The same holds for the offline optimum, which we may assume closed under prefixes, since a cached block whose ancestor is missing cannot be used before the ancestor is recomputed. LRU is conservative, that is, it faults at most _k_ times on any part of the sequence that references at most _k_ distinct blocks, and every conservative algorithm is _k/_ ( _k − h_ + 1)-competitive against an optimum with _h_ blocks [53]. For the lower bound, prompts of a single block turn the problem into paging, for which no deterministic online algorithm achieves a ratio below _k/_ ( _k − h_ + 1) [43]. 

**Prefill.** Lemma 1 rests on how prefill computes a prompt, which we make precise as follows. Every object _v_ lies at a position pos( _v_ ) on its prompt, the number of blocks up to its end, and requires only objects on its prompt at positions at most pos( _v_ ), with no cycle of requires edges. Prefill resumes at one position and computes the blocks after it in order. To resume at a position _p >_ 0 of a prompt, it needs exactly the restore point π( _up_ ) of one object _up_ at position _p_ on this prompt, such as the state σ _p_ , and to resume at _p_ = 0 it needs nothing. Computing the blocks after _p_ up to position _p_<sup>_′_</sup> takes the time _t_ ( _p, p_<sup>_′_</sup> ), which is additive, _t_ ( _p, p_<sup>_′_</sup> )+ _t_ ( _p_<sup>_′_</sup> _, p_<sup>_′′_</sup> ) = _t_ ( _p, p_<sup>_′′_</sup> ), and positive for _p < p_<sup>_′_</sup> . Hence _f_ ( _S, v_ ) = 0 if π( _v_ ) _⊆ S_ , and otherwise _f_ ( _S, v_ ) = _t_ ( _p,_ pos( _v_ )) for the latest position _p <_ pos( _v_ ) of the prompt of _v_ at which prefill can resume from _S_ . In particular, _f_ ( _S, v_ ) does not grow as _S_ grows, and _w_ 0 _,v_ = _f_ (∅ _, v_ ) = _t_ (0 _,_ pos( _v_ )). 

**Lemma 1.** We first show that _u ⇒ v_ implies _u_ = _u_ pos( _u_ ), _u_ lies on the prompt of _v_ with pos( _u_ ) _<_ pos( _v_ ), and _wu,v_ = _t_ (pos( _u_ ) _,_ pos( _v_ )). If π( _v_ ) _⊆_ π( _u_ ), then either _u ∈/_ π( _v_ ), so π( _v_ ) _⊆_ π( _u_ ) _\ {u}_ and _f_ (π( _u_ ) _\ {u}, v_ ) = 0, or _u ∈_ π( _v_ ), so _u_ and _v_ reach each other along requires edges, which form no cycle. In both cases _u̸ ⇒ v_ . Hence π( _v_ ) _̸ ⊆_ π( _u_ ), and _f_ (π( _u_ ) _, v_ ) = _t_ ( _p,_ pos( _v_ )) for the latest position _p_ at which prefill can resume from π( _u_ ). If _p_ = 0 or _u ∈/_ π( _up_ ), prefill can resume at _p_ from π( _u_ ) _\{u}_ as well, so _f_ (π( _u_ ) _\{u}, v_ ) _≤ f_ (π( _u_ ) _, v_ ) and _u̸ ⇒ v_ . Hence _u ∈_ π( _up_ ) _⊆_ π( _u_ ), so _u_ and _up_ reach each other along requires edges, and _u_ = _up_ since there is no cycle. Positions thus strictly increase along derives edges, which gives (a). For (b), let _a_ be before _q_ . Both lie on the prompt of _v_ , so _a_ lies on the prompt of _q_ . Prefill can resume from π( _a_ ) or from π( _a_ ) _\ {a}_ only at positions at most pos( _a_ ) _<_ pos( _q_ ), and neither set contains _q_ or _v_ . By additivity, _f_ ( _S, v_ ) = _f_ ( _S, q_ )+ _t_ (pos( _q_ ) _,_ pos( _v_ )) for both sets _S_ . Hence _a ⇒ q_ , and _wa,v_ = _wa,q_ + _t_ (pos( _q_ ) _,_ pos( _v_ )) = _wa,q_ + _wq,v_ . The same argument with ∅ in place of π( _a_ ) gives _w_ 0 _,v_ = _w_ 0 _,q_ + _wq,v_ , so (b) also holds for the empty prompt _a_ = 0. 

**Theorem 2.** Since π( _Px_ ) _̸ ⊆ C_ , _cx_ ( _C_ ) = _t_ ( _p,_ pos( _Px_ )) for the latest position _p <_ pos( _Px_ ) of the prompt of _x_ at which prefill can resume from _C_ . If _p_ = 0, this is _f_ (∅ _, Px_ ). Otherwise, π( _up_ ) _⊆ C_ , and prefill can resume from π( _up_ ) at _p_ but from π( _up_ ) _\{up}_ only before _p_ , so _up ⇒ Px_ with _wup,Px_ = _cx_ ( _C_ ). Conversely, _wu,Px_ = _f_ (π( _u_ ) _, Px_ ) _≥ cx_ ( _C_ ) for every _u ⇒ Px_ with π( _u_ ) _⊆ C_ , and _f_ (∅ _, Px_ ) _≥ cx_ ( _C_ ), because _f_ does not grow with its set. Since π( _u_ ) _∈ C_ π exactly when π( _u_ ) _⊆ C_ , this gives (a). For (b), the proof of Lemma 1 shows that every vertex _u̸_ = 0 of Π _x_ ( _C_ ) is _u_ pos( _u_ ), so the vertices lie at distinct positions on the prompt of _x_ . For _a_ before _q_ , Lemma 1(b) gives _wa,Px_ = _wa,q_ + _wq,Px > wq,Px_ , so the minimum lies at the latest vertex. 

**Proposition 2(a).** Write Π = Π _x_ ( _C_ ). We take 0 _∈/ U_ , since the empty prompt never becomes unusable. For _U ⊆_ Π _\ {_ 0 _}_ , let _qU_ be the latest vertex of Π _\ U_ . By Lemma 1(b), _wu,Px_ decreases along the prompt of _x_ , so the loss is _L_ ( _U_ ) = _wqU ,Px − wq_ ∅ _,Px_ . Take _U ⊆ W ⊆_ Π _\ {_ 0 _}_ and a vertex _v ∈_ Π _\_ ( _W ∪{_ 0 _}_ ). Adding _v_ to _U_ changes the loss only if _v_ = _qU_ , and then also _v_ = _qW_ , because Π _\ W ⊆_ Π _\ U_ and _v ∈/ W_ . In this case, Lemma 1(b) gives the marginal losses _L_ ( _U ∪ {v}_ ) _− L_ ( _U_ ) = _wqU∪{v},v_ and _L_ ( _W ∪{v}_ ) _− L_ ( _W_ ) = _wqW ∪{v},v_ . The vertex _qW ∪{v}_ is not later than _qU∪{v}_ , so by Lemma 1(b) again the second marginal loss is at least the first. If _v̸_ = _qU_ , the marginal loss for _U_ is zero, which is at most that for _W_ . Hence the loss is supermodular. 

**Proposition 2(b).** As in Theorem 2, π( _Px_ ) _̸ ⊆ C_ , so _cx_ ( _C_ ) = _wq,Px_ . Evicting _o_ makes unusable exactly the restore points that contain _o_ . If _o ∈/_ π( _q_ ), then _q_ is still the latest vertex, _a_ = _q_ , and _cx_ does not change. Otherwise, _a_ is before _q_ , and the cost grows to _wa,Px_ = _wa,q_ + _wq,Px_ by Lemma 1(b). 

### A.1 Complexity 

The following results complete §2.3, where _V_ ( _C_ ) = ∑ _x_ (︁ _w_ 0 _,Px − cx_ ( _C_ ))︁ is the time that a cache state _C_ saves.

Proposition 3 is the offline part of Proposition 1, and Theorem 4 implies Theorem 1. 

**Proposition 3.** _With standard attention and unit sizes and costs, evicting the cached leaf of the prefix tree with the farthest next use minimizes the total recomputation._ 

**Proposition 4.** _For hybrid LLMs, V is neither submodular nor supermodular, and evicting the object with the farthest next use is not optimal, even with unit sizes and costs._ 

**Theorem 4** (Hardness). _If recurrent states are saved only at prompt ends, possibly also at branch points or at chunk boundaries every c ≥_ 3 _S_ + 4 _blocks, where S is the state size in blocks, computing the offline optimum is strongly NP-hard for every fixed S, even with unit recomputation costs._ 

**Proposition 3.** Every block has size and cost one, the cache holds _k_ blocks, and a request whose prompt follows a root path of the prefix tree recomputes every block of that path after the first missing one. Compare this cost with paging, where a request for a set of pages pays one for each missing page. For a cache that is closed under prefixes, the cached blocks of a path form a prefix of it, so the two costs coincide. For any other cache, our cost is at least the paging cost. Hence the optimum of our problem is at least the paging optimum, which Belady’s rule of evicting the page with the farthest next use attains [4, 29]. It remains to show that this rule can always evict a leaf, so that it keeps the cache closed under prefixes and its paging cost equals our cost. Let _v_ be a cached block with the farthest next use, and let _u_ be a cached descendant of _v_ . Every request that uses _u_ also uses _v_ , so the next use of _u_ is no earlier than that of _v_ , and _u_ also has the farthest next use. Following descendants from _v_ reaches a cached leaf with the farthest next use. 

**Proposition 4.** Take a prompt of _n_ blocks, boundaries 0 _< p_<sup>_′_</sup> _< p < n_ , and one request with this prompt. Let _K_ = _{k_ 1 _,..., kp}_ . Then _V_ ( _{_ σ _p}_ ) _− V_ (/0) = 0, while _V_ ( _K ∪ {_ σ _p}_ ) _−V_ ( _K_ ) = _w_ 0 _,p >_ 0. The marginal value of σ _p_ grows from /0 to _K_ , so _V_ is not submodular. Also _V_ ( _K ∪{_ σ _p′ }_ ) _− V_ ( _K_ ) = _w_ 0 _,p′ >_ 0, while _V_ ( _K ∪{_ σ _p,_ σ _p′}_ ) _−V_ ( _K ∪{_ σ _p}_ ) = 0. The marginal value of σ _p′_ shrinks from _K_ to _K ∪{_ σ _p}_ , so _V_ is not supermodular. 

**Proposition 4, farthest next use.** Let a KV block and a state both occupy one unit, the capacity be _k_ = 3, and the recomputation cost be one per block. Blocks _a_ and _c_ are children of the root, and _b_ is a child of _a_ . The prompts are _P_ = _ab_ and _R_ = _c_ , and the requests arrive in the order _R, P, R, P_ . Each request leaves the KV blocks and the states at the boundaries that it computes, and farthest next use evicts, among the states and the KV leaves without a state, the object whose block appears latest in a future prompt. After the first _P_ , the objects of _R_ are next used at the third request and those of _P_ at the fourth, so farthest next use evicts σ _a_ , σ _b_ , and the KV block of _b_ . The second _P_ then finds no usable state, and the total recomputation is 1 + 2 + 0 + 2 = 5 blocks. Keeping the KV blocks of _a_ and _b_ together with σ _b_ instead, and letting the second _R_ miss, recomputes 1 + 2 + 1 + 0 = 4 blocks. The result holds for every tie-breaking rule, and also when the next use is defined by the resume point that a request would choose on the current cache. 

**Theorem 4.** We reduce from general caching in the bit model with the optional policy, which is strongly NP-hard even when every page has a size in _{_ 1 _,_ 2 _,_ 3 _}_ [11]. Its instance consists of pages _q_ with sizes _s_ ( _q_ ), a capacity _C_ , and a request sequence. A request for a cached page is free, and a request for any other page costs _s_ ( _q_ ) and may then load the page. Without loss of generality, a page enters the cache only when it is requested [11]. For the policy with states at prompt ends, with or without chunk boundaries, let λ = _S_ + 1. We build a shared trunk of _S_ blocks below the root, and below it, for each page _q_ , a private branch of λ _s_ ( _q_ ) _− S_ blocks that ends at a node _eq_ . A request for _q_ becomes a prompt that ends at _eq_ , and the capacity is _k_ = λ _C_ + _S_ . Every prompt has at most 3 _S_ + 3 blocks, so no chunk boundary of at least 3 _S_ + 4 blocks lies inside a prompt, and states exist only at the nodes _eq_ . A request for _q_ therefore either resumes at _eq_ , which needs σ _eq_ and the KV blocks of its whole path, or recomputes all λ _s_ ( _q_ ) blocks. Call _q held_ if σ _eq_ and the KV blocks of its branch are cached. The objects of distinct held pages are disjoint and occupy λ _s_ ( _q_ ) units each, so the held pages satisfy λ∑ _s_ ( _q_ ) _≤ k_ , that is, ∑ _s_ ( _q_ ) _≤ C_ + _S/_ λ _< C_ + 1, and hence ∑ _s_ ( _q_ ) _≤ C_ . A page becomes held only when it is requested, since only its own requests create its objects. Conversely, any caching schedule can be realized by holding the same pages, together with the trunk whenever some page is held. The two problems therefore have the same feasible schedules, and every hit saves λ _s_ ( _q_ ) blocks in place of _s_ ( _q_ ), so the optimal recomputation equals λ times the optimal fault cost. For the policy with states at prompt ends and branch points, we drop the trunk, give each page a private path of λ _s_ ( _q_ ) blocks with λ = _SC_ + 1, and set _k_ = λ _C_ + _SC_ . No node has two children, so branch points add no states, and the same argument applies with λ _s_ ( _q_ )+ _S_ units per held page. All numbers are polynomial in the size of the instance, so the hardness is strong. 

## B Online Eviction 

This appendix defines the model, the eviction algorithm, and the workloads of Theorem 3, and then proves the theorem.

**Model.** We use the single-tier model of §3 for linear attention with unit costs. A KV block occupies one block of memory, a recurrent state occupies _S_ blocks, and computing a block costs one, so the restore point π<sup>_p_</sup> = _{_ σ _p, k_ 1 _,..., kp}_ occupies _p_ + _S_ blocks and _wq,p_ = _p − q_ . Requests act on contexts, which share no blocks. A request on a context of length _L_ starts it with _l ≥_ 1 blocks if _L_ = 0, continues it at its end with _l ≥_ 0 new blocks, or rewinds it to a position _x < L_ and then appends _l ≥_ 0 new blocks. With _x_ = _L_ for a continuation, the context keeps its first _x_ blocks and ends at _L_<sup>_′_</sup> = _x_ + _l ≥_ 1 after the request. An algorithm serves the request from a usable restore point π<sup>_c_</sup> with _c ≤ x_ , or from scratch with _c_ = 0, and pays _L_<sup>_′_</sup> _− c_ . Its prefill computes the blocks and states after _c_ up to _L_<sup>_′_</sup> , and the algorithm may keep any of them. As in paging, every algorithm keeps π<sup>_L′_</sup> after the request, and _L_<sup>_′_</sup> + _S ≤ h_ always holds. The online algorithm holds _k_ blocks and does not know future requests. The offline optimum holds _h ≤ k_ blocks and knows them, and OPT denotes its cost. An online algorithm is ρ-competitive if, for some constant β, its cost is at most ρ _·_ OPT + β on every sequence of requests, and its competitive ratio is the least such ρ. 

**Cost.** The cost of an algorithm counts the blocks that its prefills compute, new blocks included, that is, the prompt blocks that it cannot reuse from its cache. On a given workload, a ratio of costs is therefore a ratio of miss ratios, one minus the hit ratio, and not a ratio of hit ratios. 

**Algorithm.** The eviction algorithm sets aside Λ blocks for protected states and runs Landlord [54] over the contexts in the other _kG_ = _k −_ Λ blocks. A request resumes from its latest usable restore point, as in Planning in §3.2. The item of a context of length _L_ in Landlord holds its KV blocks and its state σ _L_ , and has size _L_ + _S_ . After a request on a context, the algorithm keeps no state of the context other than σ _L′_ and its protected states, and resets the credit of the context to _L_<sup>_′_</sup> . The protected states stay outside Landlord, so the last segment of a context in Landlord is the whole context, and its price is _w_ 0 _,L′_ = _L_<sup>_′_</sup> . To make room for a context of size _s_ , the algorithm repeatedly lowers the credit _cr j_ of every other context _j_ that it holds by δ( _L j_ + _S_ ), with the largest δ that keeps every credit nonnegative, and evicts a context with zero credit together with its protected states, until _s_ blocks are free. 

**Protection.** Let _r_ = ( _h − S −_ 1) _/_ ( _kG − h_ + 1), and let _xi_ be the target of the previous rewind of context _i_ , or zero if there is none. The _window_ of a position _y_ of a context of length _L_ is [ _y − r_ ( _L − y_ ) _, y_ ]. A set of positions _covers_ context _i_ if it meets the window of every _y_ with _xi ≤ y < Li_ and _y − r_ ( _Li − y_ ) _>_ 0. Each context _i_ that the algorithm holds protects the states at the positions of a cover _Pi_ . After every request on _i_ , the algorithm replaces _Pi_ by the _greedy_ cover. It serves the windows from the end down and, for the latest window that no position taken so far meets, takes its earliest position whose state the algorithm holds or the prefill computes. The greedy cover depends only on the request and the states that the algorithm holds, so the algorithm computes it before the prefill, drops the states that leave _Pi_ , and keeps the new ones as the prefill computes them. The algorithm uses _h_ only through _r_ , and a cover for some ratio is also a cover for every larger ratio. 

**Agentic workloads.** Contexts start, continue, and interleave in any order, and we restrict only shallow rewinds. A rewind of a context of length _L_ to _x_ is _deep_ if _x ≤ r_ ( _L − x_ ), that is, if it discards at least a fraction 1 _/_ (1 + _r_ ) = ( _k −_ Λ _− h_ + 1) _/_ ( _k −_ Λ _− S_ ) of the context. A workload is _agentic_ if every rewind that is not deep lands at or above the target of the previous rewind of the same context. Continuations, deep rewinds, and repeated retries from the same turn or a later one are thus all allowed. 

**Conditions.** Let λ( _L_ ) = _⌈_ log1+ _r_ ( _L/_ (1 + _r_ )) _⌉_<sup>+</sup> . By Lemma 2 below, the greedy cover of a context of length _L_ has at most 2λ( _L_ ) positions, so the protected states fit in Λ blocks if Λ _≥_ 2 _S_ ∑ _j_ λ( _L j_ ) at all times, where _j_ runs over the contexts that the algorithm holds. A context of length at most 1 + _r_ needs no protected state, since every rewind of it is deep, and a context of moderate length, between 1 + _r_ and (1 + _r_ )<sup>2</sup> , needs at most two. Theorem 3 holds on agentic workloads when the online algorithm has a few more states of memory than the offline optimum for each long context, that is, when the protected states fit in Λ blocks and _k − h ≥_ 9Λ + 16 _S_ . Since λ grows only logarithmically with the length of a context, so does this extra memory. For example, if the algorithm never holds more than _m_ contexts longer than 1 + _r_ , and none longer than (1 + _r_ )<sup>2</sup> , then Λ = 2 _mS_ suffices, and the condition becomes _k − h ≥_ (18 _m_ + 16) _S_ . 

**Lemma 2.** _Let A be a set of positions of a context of length L that contains a cover. The greedy cover from A has at most_ 2ν _positions, where_ ν _≤_ λ( _L_ ) _is the size of the greedy cover from all positions._ 

**Proposition 5.** _On agentic workloads, if k −_ Λ _≥ h and the protected states always fit in_ Λ _blocks, the cost_ ALG _of the eviction algorithm satisfies_ ( _k −_ Λ _− h_ + 1) ALG _≤_ ( _k −_ Λ _− S_ ) OPT _._ 

**Proposition 6.** _Let K_ = _⌊k/_ ( _S_ + 1) _⌋ and H_ = _⌊h/_ ( _S_ + 1) _⌋. On agentic workloads, every deterministic online algorithm has a competitive ratio of at least K/_ ( _K − H_ + 1) _._ 

**Lemma 2.** Let _g_ ( _y_ ) = _y − r_ ( _L − y_ ), which increases with _y_ . The positions _y_ whose windows a cover must meet form an interval _Y_ of integers that ends at _L −_ 1, or is empty. Let _p_ 0 = _L_ , and let _p_ 1 _> p_ 2 _> ···_ be the greedy cover from _A_ . The position _p j_ +1 is the earliest one of _A_ in the window of _y j_ = _p j −_ 1, and it meets the window of every _y_ with _p j_ +1 _≤ y ≤ y j_ , since _g_ ( _y_ ) _≤ g_ ( _y j_ ) _≤ p j_ +1 _≤ y_ . The greedy thus takes _p j_ +1 exactly when _y j ∈ Y_ . By the choice of _p j_ +1, _A_ has no position in [ _g_ ( _y j_ ) _, y j_ +1], but it meets the window [ _g_ ( _y j_ +1) _, y j_ +1] when _y j_ +1 _∈ Y_ , so _p j_ +2 _< g_ ( _y j_ ). Let _o_ 0 = _L_ , and let _o_ 1 _> ··· > o_ ν be the greedy cover from all positions, so that _o j_ +1 = _⌈g_ ( _o j −_ 1) _⌉_ . By induction, _p_ 2 _j ≤ o j_ , since _p_ 2 _j_ +2 _< g_ ( _p_ 2 _j −_ 1) _≤ g_ ( _o j −_ 1) _≤ o j_ +1. No position of _Y_ lies below _o_ ν, so none lies below _p_ 2ν, and the greedy from _A_ stops after at most 2ν positions. To bound ν, let _d j_ = _L − o j_ . Then _d_ 0 = 0 and _d j_ +1 = _⌊_ (1 + _r_ )( _d j_ + 1) _⌋_ , so _d j_ + 1 _≥_ (1 + _r_ )<sup>_j_</sup> . The greedy takes _o j_ +1 only if _g_ ( _o j −_ 1) _>_ 0, that is, _L >_ (1 + _r_ )( _d j_ + 1) _≥_ (1 + _r_ )<sup>_j_+1</sup> , so ν _≤_ λ( _L_ ). 

**Proposition 5.** Write _kG_ = _k −_ Λ, _D_ = _kG − h_ + 1, α = _h − S −_ 1, and β = _kG − S_ , so that β = _D_ + α and _r_ = α _/D_ . The algorithm never exceeds _k_ blocks, since Landlord keeps its contexts within _kG_ blocks and every context fits, _L_<sup>_′_</sup> + _S ≤ h ≤ kG_ . 

We first show that whenever the algorithm holds a context _i_ of length _L_ and a request continues it or rewinds it to _x_ , the algorithm resumes at some _c ≥ x − r_ ( _L − x_ ). A continuation has _c_ = _x_ = _L_ . A deep rewind has _x − r_ ( _L − x_ ) _≤_ 0 _≤ c_ . Any other rewind has _x ≥ xi_ , since the workload is agentic. It thus suffices that _Pi_ covers _i_ whenever the algorithm holds _i_ . The algorithm then holds the state at some _p_ in the window of _x_ , together with all KV blocks before it, and resumes at its latest usable restore point _c ≥ p ≥ x − r_ ( _L − x_ ). Every request on _i_ rebuilds _Pi_ , and no other request changes _Li_ or _xi_ , so it suffices that the positions available to the greedy contain a cover. After a continuation from _L_ to _L_<sup>_′_</sup> of a context that the algorithm holds, each _y < L_ to serve also needed a position for length _L_ , since _y − r_ ( _L − y_ ) _≥ y − r_ ( _L_<sup>_′_</sup> _− y_ ), and its window has only grown, so the old cover still meets it. Each _y_ with _L ≤ y < L_<sup>_′_</sup> is available itself, since the algorithm holds σ _L_ and the prefill computes the states after _L_ . After a rewind to _x_ , every _y_ to serve satisfies _x ≤ y < L_<sup>_′_</sup> , and the prefill computes every state after _c ≤ x_ , so each _y_ is available. After a request on a context that the algorithm does not hold, _c_ = 0, so every position is available. 

Let _L j_ be the length of context _j_ , _cr j_ its credit if the algorithm holds it and zero otherwise, and _a j_ the latest position _p_ of _j_ at which the offline optimum holds π<sup>_p_</sup> , or zero. Let

$$
\Phi = \alpha \sum_j cr_j + \beta \sum_j a_j \left(1 - \frac{cr_j}{L_j}\right).
$$

Φ starts at zero and stays nonnegative, since 0 _≤ cr j ≤ L j_ and α _≥_ 0. We show that every event satisfies _D ·_ ∆ALG + ∆Φ _≤_ β _·_ ∆OPT. Summing over all events then gives _D ·_ ALG _≤_ β _·_ OPT. We account for the room that the algorithm makes for a request after the request itself, which changes neither the costs nor the final state, since making room touches only other contexts. 

When the offline optimum drops objects, some _a j_ can only fall, so Φ does not grow, at no cost. 

Consider a request on context _i_ . Let _L_ , _cr_ , and _a_ be the values for _i_ before it, _f_ = _cr/L_ , or _f_ = 0 for a new context, and let _x_ be its target, _L_<sup>_′_</sup> its end, _c_ the resume point of the algorithm, and _q ≤_ min( _a, x_ ) that of the offline optimum. The algorithm pays _L_<sup>_′_</sup> _− c_ and the optimum _L_<sup>_′_</sup> _− q_ . Afterwards, _Li_ = _cri_ = _ai_ = _L_<sup>_′_</sup> , so the terms of _i_ in Φ change from α _cr_ + β _a_ (1 _− f_ ) to α _L_<sup>_′_</sup> . Since β = _D_ + α,

$$
\begin{aligned}
&\beta(L' - q) - D(L' - c) - \alpha L' + \alpha cr + \beta a(1 - f) \\
&= Dc + \beta(1 - f)(a - q) + f(\alpha L - \beta q) \\
&\ge D\bigl(c - f(x - r(L - x))\bigr),
\end{aligned}
$$

where the last step uses _a ≥ q_ and α _L −_ β _q_ = _D_ (︁ _r_ ( _L − q_ ) _− q_ )︁ _≥ D_ (︁ _r_ ( _L − x_ ) _− x_ )︁ for _q ≤ x_ . If the algorithm does not hold _i_ , then _f_ = 0 and the bound is nonnegative. Otherwise, _c ≥ x − r_ ( _L − x_ ) by the first part of the proof, and since 0 _≤ f ≤_ 1 and _c ≥_ 0, the bound is again nonnegative. 

When the algorithm makes room for context _i_ of size _s_ = _L_<sup>_′_</sup> + _S_ , the other contexts that it holds occupy at least _kG −s_ +1 blocks. The offline optimum holds π<sup>_L′_</sup> of _i_ , so it holds at most _h − s_ blocks of other contexts, and at least _a j_ + _S ≥ a j_ ( _L j_ + _S_ ) _/L j_ of them on each context _j_ with _a j >_ 0. Lowering every other credit by δ( _L j_ + _S_ ) therefore changes Φ by at most

$$
\delta\bigl(\beta(h - s) - \alpha(kG - s + 1)\bigr) = -\delta(s - S - 1)D \le 0,
$$

at no cost. Evicting a context with zero credit, or dropping a state, leaves Φ unchanged. 

**Proposition 6.** Take contexts of one block each, each started once and then continued without new blocks. Such a request costs zero if the algorithm holds the restore point π<sup>1</sup> of its context, which occupies _S_ + 1 blocks, and one otherwise, and holding part of a context saves nothing. An algorithm with _k_ blocks thus holds at most _K_ contexts, and one with _h_ blocks at most _H ≥_ 1. These workloads are therefore paging with a cache of _K_ pages for the online algorithm and _H_ pages for the offline optimum, in which the requested page enters the cache. No deterministic online algorithm for this paging problem has a competitive ratio below _K/_ ( _K − H_ + 1) [43]. These workloads have no rewinds, and their contexts need no protected state, so they satisfy every condition above. 

**Theorem 3.** Write ∆ = _k − h_ + 1, _a_ = _k −_ ( _S_ + 1) _K_ , and _b_ = _h−_ ( _S_ +1) _H_ , so that 0 _≤ a, b ≤ S_ and _K −H_ +1 = (∆+ _S−a_ + _b_ ) _/_ ( _S_ + 1). The condition _k − h ≥_ 9Λ + 16 _S_ gives _k −_ Λ _≥ h_ . By Proposition 5, the eviction algorithm has a competitive ratio of at most ( _k −_ Λ _− S_ ) _/_ (∆ _−_ Λ). By Proposition 6, every deterministic online algorithm has a ratio of at least ( _k − a_ ) _/_ (∆ + _S − a_ + _b_ ). Since _a ≤ S_ , _b ≤ S_ , and ∆ _≥_ 9Λ + 16 _S_ , the quotient of the two satisfies

$$
\frac{k - \Lambda - S}{k - a} \cdot \frac{\Delta + S - a + b}{\Delta - \Lambda} \le \frac{\Delta + 2S}{\Delta - \Lambda} \le \frac{9}{8}.
$$

Both ratios count prefilled blocks, as defined under Cost. Both are close to _k/_ ( _k − h_ ), the size of the cache over its slack beyond the offline optimum. The eviction algorithm loses the Λ blocks of protected states from this slack, and the lower bound gains up to 2 _S_ blocks of slack because it counts memory in whole contexts of _S_ + 1 blocks. When _k − h ≥_ 9Λ + 16 _S_ , these two changes alter the slack by at most a factor of 9 _/_ 8, which bounds the quotient of the two ratios. For any ε _>_ 0, the same argument gives 1 + ε when _k − h_ + 1 _≥_ (︁(1 + ε)Λ + 2 _S_ )︁ _/_ ε. 

## C Offline Optimum on RadixGraph 

This appendix formulates the offline optimum that we use as a reference in §2.2 and §6. 

**Problem.** The input is a replayed trace on one setup: the requests in the order and at the times at which they run, the objects that each request creates, and their dependency graph _O_ . The decisions are, for every object, the tier in which it stays during each interval between two consecutive events that involve it, and, for every request, the restore point from which it restores. Requests run in the replayed order, so the optimum measures the benefit of cache decisions alone. 

**Solution.** For small traces, we solve the integer program exactly. For full traces, we relax the capacity constraints with Lagrange multipliers, which decomposes the problem into independent problems per prefix and yields a lower bound, and we round the relaxed solution to a feasible one, which yields an upper bound. We report each result as an interval over the two bounds, which differ by less than 2 points except at the most saturated cells. To round, we rank every pair of an object and one of its intervals by the recomputation that it saves per byte and per unit of time, guided by the average of the solutions of the Lagrangian subproblems over every 40 iterations. We then assign each pair to GPU memory if it fits over its whole interval, otherwise to host memory if it fits there, and otherwise drop it. An independent evaluator replays these decisions and finds no capacity violation. Re-solving disjoint windows of 250 requests exactly does not improve the rounded solution. 

**Variants.** The lookahead policy of Figure 11(b) runs PREMIX but evicts by Belady’s rule [4] over the queue and the next _H_ admissions, that is, it evicts the object whose next use by these requests is the latest. The per-kind optimum used in §2.2 gives each kind of cache a separate capacity. For each kind, it solves the problem above with only the objects of that kind, assuming that the objects of every other kind are always available. It then evaluates the combined decisions with the full rules of the model, and it searches over the split of capacity for the one with the lowest cost. 

## D Interface of RadixGraph 

**Variables.** For every object _v_ , interval _k_ of _v_ , and tier τ _∈ {_ G _,_ H _}_ , the binary variable _yv,k,_ τ indicates that _v_ stays in tier τ during interval _k_ ; _v_ is dropped if it stays in neither tier. For every request _x_ and every _u ∈_ Π _x_ ( _V_ ), that is, _u_ = 0 or _u ⇒ Px_ , the binary variable _zx,u_ indicates that _x_ restores from π( _u_ ), where π(0) = ∅. 

**Constraints.** Every request restores from exactly one restore point, ∑ _u zx,u_ = 1. A request can restore from π( _u_ ) only if every object in π( _u_ ) is cached in some tier when the request runs, which gives _zx,u ≤_ ∑τ _yv,k,_ τ for every _v ∈_ π( _u_ ) and the interval _k_ of _v_ that contains the request. An object can be cached during an interval only if it was cached during the previous interval or was produced at the event that starts the interval, either by the computation of a request that passed its position or by a load from host memory, which encodes the derives edges. Finally, at every event time, the objects cached in tier τ fit its capacity: ∑ _v,k_ size( _v_ ) _yv,k,_ τ _≤_ κτ, where the sum runs over the intervals that contain the event.

**Objective.** The objective is the total time of recomputation and loading, ∑ _x_ ∑ _u zx,u_ cost _x_ ( _u_ ), where cost _x_ ( _u_ ) is given by Equation (1) for _x_ with the tiers chosen by _y_ .

Table 1 lists the interface of the RadixGraph library. vLLM calls these functions where it would otherwise match prefixes, allocate memory, or form a batch. 

## E Cache-Aware Batching 

Algorithm 3 forms each batch as described in §4.3. 

## F Simulator Alignment 

We align the simulator with real runs of SGLang under its default policy, at request rates from low load to saturation. Table 2 lists the errors below saturation.

Table 1: Interface of the RadixGraph library.

| Function | Effect |
|---|---|
| declare_model(spec) | Declare the object kinds and requires edges |
| plan(req) | Return the plan of a request (Algorithm 1) |
| schedule(queue, budget) | Return the next batch (Algorithm 3) |
| commit(req, plan) | Pin the objects of the plan and add pending objects for its outputs |
| complete(req) | Make the pending objects usable and unpin the plan |
| ensure_space(tier, bytes) | Return demotions and drops (Algorithm 2) |
| prefetch(queue) | Return the objects to load, in service order |
| route_summary() | Summarize the cached prefixes of a rank for the router |
| check_invariants() | Validate the graph (testing only) |

Table 2: Alignment between the simulator and SGLang below saturation.

| Metric | Setup | Error |
|---|---|---|
| Step latency, 90th percentile | A | 2.5–7.8% |
| P99 TTFT within 10% | A | 12 of 12 cells |
| Effective hit rate | A | ≤0.04 pp |
| Per-rank TTFT and hit checks passed | B | 147 of 160 |
| Per-rank P50 and P99 TTFT within 10% | C | 63 of 64 |
| Effective hit rate | C | ≤0.57 pp |

**Algorithm 3** Cache-Aware Batching

```
1: function FORMBATCH(Q, b)  ▷ queue Q, token budget b
2:   B ← ∅; T* ← max_{y∈Q} T̂_y under FCFS
3:   H ← {x ∈ Q : x is ready and a full hit}
4:   for all x ∈ Q in FCFS order do
5:     if x is not ready then
6:       continue  ▷ objects in flight
7:     end if
8:     d ← (max_{y∈Q} T̂_y ≤ T* if x is deferred)
9:     if x recomputes and H ≠ ∅ and d then
10:      continue  ▷ yield at the chunk boundary
11:    end if
12:    c ← min(b, size of the next chunk of x)
13:    B ← B ∪ {(x, c)}; b ← b − c
14:    if b = 0 then break
15:  end for
16:  return B
17: end function
```
