# Ferry: Coordinated Expert Movement in Lossless Batched MoE Offloading

> **Paper metadata**
>
> - **Authors:** Lingtao Tang, Tiancheng Fei, Gaoqiang Ji, Di Wang, Yulong Zhao, Lufei Zhang, Shengyun Liu, Zuoning Chen
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-09
> - **Identifier:** arXiv:2612.14885v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.14885v1)
> - **Ingest source:** `README/Papers/pdfs/ferry-coordinated-expert-movement-in-lossless-batched-moe-offloading.pdf` ([PDF](https://arxiv.org/pdf/2612.14885))
> - **Source SHA-256:** `9ee4ad0e0066d138270c15bdf754a55e289db89cf2825b69588bcb20a173a32b`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — B · What can concurrent requests share without delaying active streams?
- [BASE: Batch-Aware Selection of Experts Using Predicted Removal Error for Efficient MoE Decoding](./base-batch-aware-selection-of-experts-using-predicted-removal-error-for-efficient.md) — Separate unchanged routing from expert-selection changes when amortizing reads.
- [Opportunistic Expert Activation: Batch-Aware Expert Routing for Faster Decode Without Retraining](./opportunistic-expert-activation-batch-aware-expert-routing-for-faster-decode-without.md) — Separate unchanged routing from expert-selection changes when amortizing reads.

---

# Ferry: Coordinated Expert Movement in Lossless Batched MoE Offloading

Lingtao Tang<sup>1</sup> Tiancheng Fei<sup>1</sup> Gaoqiang Ji<sup>1</sup> Di Wang<sup>1</sup> Yulong Zhao<sup>1</sup> Lufei Zhang<sup>1,</sup><sup>_∗_</sup> Shengyun Liu<sup>2</sup> Zuoning Chen<sup>3</sup>

_1State Key Laboratory of Mathematical Engineering and Advanced Computing_

_2Shanghai Jiao Tong University_

_3National Research Center of Parallel Computer Engineering and Technology_

> _∗_ Corresponding author. Email: Lingtao Tang (tangbdy@gmail.com), Lufei Zhang (zhanglf04@126.com).

## Abstract

Batching amortizes weight transfers when offloading dense LLMs, yet it can backfire for mixture-of-experts (MoE) models. Because requests in a batch can activate different experts, a larger batch may require more experts than the GPU cache can hold and more PCIe transfers than computation can hide. Addressing these bottlenecks in isolation falls short: better caching leaves fewer reliable prefetch candidates, while shorter transfers allow more prefetches to fit within the compute–transfer overlap window. We present Ferry, a lossless MoE offloading system that coordinates expert movement to minimize exposed transfer time. Built on an expert activation predictor and a shared GPU frame pool, Ferry integrates three components: (1) a lookahead cache that combines decayed access history with next-step forecasts to retain experts with high near-term demand; (2) a window-aware prefetcher that measures the overlap window online and adjusts prefetch depth to maximize expected latency savings; and (3) an expert transport pipeline that overlaps transfers of losslessly compressed weights with GPU decompression. Across Switch-large-128, Qwen3-30B-A3B, and Mixtral-8x7B on RTX 4090D and A40 at batch sizes 1–32, Ferry achieves 1.18–2.95 _×_ the decode throughput of the fastest baseline among vLLM, llama.cpp, DeepSpeed, MoE-Infinity, and Diff-MoE, and reduces time to first token by 34.0% on average relative to the lowest-latency baseline. 

## 1 Introduction

Mixture-of-experts (MoE) models increase capacity while activating only a subset of experts [11, 17, 42]. Each token in Qwen3-30B-A3B activates just eight of 128 experts per layer, yet the model’s expert weights occupy 54 GB in BF16, exceeding the memory of both a 24 GB consumer GPU (RTX 4090D) and a 48 GB data center GPU (A40). Expert offloading keeps expert weights in host memory and transfers them to the GPU over PCIe as needed [33, 41]. Quantization shortens these transfers [7, 10, 36] but changes weight values, which can flip answers to individual questions even when aggregate benchmark accuracy is nearly unchanged [5]; the degradation grows at lower bit widths and on harder reasoning tasks [26]. We focus on lossless offloading to preserve the model as released. When a needed expert is absent from the GPU, fetching its weights on demand can stall decoding. In our Qwen3 measurements, these transfers account for about 80% of Transformer-block execution time (§2.2.3).

Batching can make this bottleneck worse. In a dense model, fetching a layer’s weights from host memory serves the entire batch. In MoE offloading, however, each additional request may activate different experts, expanding the active expert set. Once this set exceeds GPU cache capacity, the layer must fetch more expert weights over PCIe. These transfers can overlap with concurrent compute kernels, forming an _overlap window_ . With larger batches, however, transfer time often grows faster than this window, stalling decoding (§2.2). In llama.cpp, for example, increasing the batch size from 1 to 8 cuts Qwen3 decode throughput by more than half (§7.3). 

Reducing these stalls requires minimizing the transfer time not hidden by computation, which we call a layer’s _exposed transfer time_ (§3.2). Three decisions shape it. _Caching_ avoids transfers by retaining expert weights for reuse across decoding steps. _Prefetching_ starts selected transfers early so they can overlap with computation. _Transport_ sets the weight format for PCIe transfers, determining both the bytes sent per expert and GPU decompression cost. 

Integrated prefetching and caching is a classic file-system problem [1, 31]. In MoE offloading, the prefetcher must anticipate which experts a batch will use, and the weight format determines how many experts fit in the overlap window. AdapMoE and MoE-APEX prefetch further ahead when the predicted experts for the next layer are already cached [36, 50]. MoE-CORE coordinates expert residency with transfer scheduling [43], and SpecMD compares combinations of caching and prefetching policies [15]. None of these studies evaluates batched decoding, and AdapMoE and MoE-APEX skip experts or load them at reduced precision. Diff-MoE [24] targets batched decoding but fixes the prefetch depth for each batch size and transfers uncompressed weights. Other systems use lossless compression at different points in the memory hierarchy. ZipMoE [44] stores compressed expert weights on SSD to reduce read traffic on unified-memory devices. FluxMoE [25] stores some experts compressed on the GPU while fetching others uncompressed from the host over PCIe. These designs leave open how the benefit of prefetching varies with cache policy and transfer format.

Figure 1: Avoiding, hiding, and shortening expert transfers.

To our knowledge, this is the first systematic study of these interactions in batched, lossless MoE offloading. Our ablations show that caching and compression can have opposite effects on the throughput gain from prefetching (§7.4). _Caching diminishes the benefit of prefetching._ A cache that retains frequently reused experts leaves fewer candidates to prefetch, and predictions for the remaining experts are less precise. On Qwen3 at batch size 8, adding prefetching raises decode throughput by 66% with LRU but by only 5% with our cache (§4). _Compression can amplify the benefit of prefetching._ Shorter transfers allow more experts to be prefetched within the same overlap window. On Qwen3 at batch size 4, compression raises the best fixed prefetch depth from two to three experts. Prefetching then improves throughput by 26%, up from 19% with uncompressed weights. A prefetcher must therefore consider both prediction precision after cache filtering and per-expert transfer time. 

We apply these findings in Ferry, an MoE offloading system that keeps the router’s expert selections, restores weights bit for bit, and coordinates caching, prefetching, and transport to reduce exposed transfer time (Figure 1). 

**Avoiding transfers.** When a batch activates more experts than fit in a layer’s cache, admitting every miss can evict experts needed later in the same step. In Qwen3 trace replay with 32 slots per layer, LRU’s cache hit rate falls below 0.01% at batch size 8. Serving resident experts first [7] prevents these intra-step evictions and raises the cache hit rate to 41.7%. Admitting every miss can still displace experts needed in later steps, which helps explain the gap to the offline optimum of 64.2% (§2.2.1). _Lookahead Decayed LFU caching (LADL)_ therefore decouples fetching from retention: missed experts are loaded into transient frames, and LADL updates each layer’s cache once per step from decayed scores and a next-step forecast (§4). 

**Hiding transfers.** A high-confidence prediction may identify an expert that LADL already retains. _Window-Aware Rank-Prioritized Prefetching (WARP)_ ranks predicted experts by batch-wide votes and confidence, then skips those already cached. The time available to prefetch the remaining experts varies with the model, hardware, and batch size. WARP therefore measures this overlap window and the per-expert transfer time online to set its prefetch depth without offline profiling or manual tuning. It prefetches beyond the window only when the expected saving outweighs the delay it adds to on-demand fetches. On Qwen3 and Mixtral, WARP matches the block latency of the best fixed depth with both raw and compressed weights (§5, §7.6). 

**Shortening transfers.** Lossless compression can shorten both the transfers that WARP schedules and subsequent on-demand fetches. Encoding the exponents of Qwen3’s BF16 expert weights reduces their size to about 69% of the original (Table 3). _Lossless Compressed Expert Transport (LCET)_ sends the compressed weights over PCIe and reconstructs them on the GPU using a layer-shared lookup table. When fetching several experts in succession, it overlaps each expert’s decompression with the next expert’s PCIe transfer. Only the final decompression remains exposed, so its cost is amortized across the experts fetched together (§6). 

We make three contributions. 

- We study batched, lossless MoE offloading, show that caching, prefetching, and compressed transport interact asymmetrically, and model exposed transfer time to explain these interactions (§2, §3.2, §7.4). 

- We present Ferry, an MoE offloading system that coordinates caching (LADL), prefetching (WARP), and compressed transport (LCET) to reduce exposed transfer time in batched MoE inference (§3–6). 

- We implement Ferry on FasterTransformer and evaluate it on three MoE models and two GPUs at batch sizes 1–32. Across 30 configurations, Ferry delivers 1.18–2.95 _×_ the fastest baseline’s decode throughput and reduces time to first token by 34.0% on average relative to the lowest-latency baseline (§7.3). 

## 2 Background and Motivation

### 2.1 MoE Inference with Expert Offloading

A mixture-of-experts (MoE) layer routes each token to its top- _k_ expert feed-forward networks and combines their outputs using routing weights. After prefill, each decoding step generates one token per request. Across a batch, requests routed to the same expert share its weights, whereas requests routed to different experts expand the layer’s active set.

| Model | MoE layers | Experts | Top-\(k\) | Expert size |
| --- | --- | --- | --- | --- |
| Switch-large-128 | 24 | 128 | 1 | 16 MB |
| Qwen3-30B-A3B | 48 | 128 | 8 | 9 MB |
| Mixtral-8x7B | 32 | 8 | 2 | 336 MB |

Table 1: MoE model characteristics (BF16 weights). 

With expert offloading, non-expert weights stay on the GPU, while expert weights reside in host memory with a subset cached in GPU memory for cross-step reuse. In Figure 2, expert 2 is cached and expert 5 must cross PCIe. Routing determines the active set, and uncached weights must arrive before the corresponding expert computation. 

We chose the three models in Table 1 to study how expert size and routing shape the cost of offloading as batch size grows. Switch routes each token to just one of 128 medium-sized experts. Mixtral has only eight large experts per layer, and each token activates a quarter of them, so even a moderate batch can use nearly all eight. Qwen3 illustrates a fine-grained MoE design in which each token activates eight of 128 small experts. As requests select different experts, the batch’s active set can outgrow the GPU cache, and the resulting weight transfers can reduce decode throughput. 

### 2.2 Motivation

Using Qwen3-30B-A3B as a running example, we examine how batched decoding pushes active expert demand past both GPU cache capacity (§2.2.1) and the overlap window (§2.2.2) while making per-expert transport cost dominant (§2.2.3). 

#### 2.2.1 Cache Thrashing and Frozen Residency

Standard LRU and LFU policies admit fetched experts immediately on a cache miss, evicting a resident if the cache is full. During batched MoE decoding, the union of experts activated across tokens can exceed the per-layer cache capacity. In Qwen3 traces from 16 ShareGPT sequences, each step activates an average of 27.9 distinct experts per layer at batch size 4 and 47.6 at batch size 8. 

Figure 3 compares LRU, resident-first LRU (LRU-RF), and LFU with Static and offline optimal (OPT) caching across per-layer cache capacities _C_ of 8–64 slots. Prior offloading work improves on naive LRU by serving cached experts before loading misses [7]; LRU-RF models this resident-first policy and admits misses in random order. Static pins each layer’s _C_ most frequently activated experts, profiled offline on disjoint ShareGPT sequences. OPT uses full future knowledge to retain, after each step, up to _C_ experts per layer whose next uses occur soonest. Fetched experts may bypass the cache, yielding an idealized hit-rate upper bound.

Figure 3: Cache hit rate under expert-activation trace replay.

**Thrashing under unconditional admission.** At 32 slots, increasing batch size from 4 to 8 reduces LRU’s hit rate from 51.4% to below 0.01%, while LFU reaches 1.47%. Static and OPT achieve 42.0% and 64.2%, respectively, showing that substantial reuse remains despite the capacity constraint. Under on-demand fetching in ascending ID order, early misses can evict cached experts needed later in the same step. At batch size 8 with 32 slots, these evictions eliminate 99.99% (LRU) and 96.6% (LFU) of potential hits. LRU-RF prevents these intra-step evictions, yet under tight capacity it barely matches Static and lags far behind OPT (41.7% versus 64.2% at 32 slots), because admitting every miss still flushes useful residents across steps. 

**Frozen residency across steps.** At batch size 4, LFU trails Static even when capacity exceeds the number of active experts. At batch size 1, each layer activates only eight experts per step, yet a 16-slot LFU cache hits 19.5% of accesses, versus 55.4% for LRU. Standard LFU tracks accesses only during residency, never decays counts, and resets them on readmission. Consequently, long-standing residents outlive their utility, while returning experts remain vulnerable to eviction. At the trace midpoint, 93.6% of residents with 16 slots and 96.9% with 32 slots stay cached for the rest of the trace. Combined with low hit rates, this persistent residency suggests rankings dominated by stale popularity. 

These observations motivate decoupling fetching from retention so cold experts can bypass the cache, while adapting resident selection to both recent and upcoming demand (§4).

Figure 4: Window capacity versus H2D demand from uncached active experts (_C_ LRU cache slots per layer).

#### 2.2.2 Prefetching with a Limited Overlap Window

Let _W_ denote the time available for prefetches to overlap with computation before a layer needs its expert weights. The window capacity is _W /Te_ expert transfers, where _Te_ is the per-expert host-to-device (H2D) transfer time. 

**Transfer demand can exceed window capacity.** Figure 4 compares H2D demand with measured window capacity ( _W /Te_ ). Capacity increases with batch size as _W_ grows with computation while _Te_ changes little. At batch size 4, the window holds 2.5 experts on Qwen3 and 0.6 on Switch. Even with a 32-slot LRU cache, Qwen3 must fetch an average of 9.7 experts per layer from host memory at this batch size. The gap between demand and capacity widens as the batch grows. On Switch, a cache with at least 32 slots per layer keeps average remaining transfer demand within the window at every tested batch size. 

**Unused prefetches erode overlap savings.** At batch size 4, Qwen3’s predicted set contains 11.5 experts per layer, more than four times the overlap window’s transfer capacity. Once prefetch transfers extend beyond the overlap window, incorrect prefetches consume bandwidth without replacing an on-demand transfer. This erodes the overlap savings and can make prefetching slower than on-demand fetching alone. 

**Caching leaves less reliable prefetch candidates.** Filtering cache-resident experts lowers precision from 91.6% over the predicted set to about 80% among nonresident candidates. Many correct predictions are already served by the cache, so high overall precision does not imply equally reliable prefetch opportunities. This motivates candidate ranking (§5). 

#### 2.2.3 Low-Entropy Exponents in Expert Weights

On Qwen3 with batch size 4 on the RTX 4090D, on-demand expert transfers account for 79.7% of Transformer-block execution time even with a 32-slot LRU cache per layer. Compression can further shorten expert transfers. 

**Only exponents compress well.** We measure the empirical Shannon entropy of the sign, mantissa, and exponent fields of BF16 expert weights in layer 10 of Qwen3. The sign bit has an entropy of nearly 1 bit, and the 7-bit mantissa has an entropy of 6.973 bits. Both leave little room for compression. Only the 8-bit exponent field has low entropy (2.559 bits), making it the primary target for lossless compression.

Figure 5: Exponent distributions of BF16 expert weights. Left: pooled counts across experts. Right: per-expert percentages.

**Layer-consistent exponent distributions.** The exponents of expert weights are highly concentrated and share similar distributions across experts within a layer. In layer 10, the 604 M weights across all 128 experts have exponents confined to the range 93–126, and the 8 most frequent values cover 98.34% of all elements (Figure 5, left). Every expert shows the same dominant band (118–122) and decay pattern; differences are limited to sparse, low-mass entries at the extremes (Figure 5, right). These properties make exponent fields well suited to layer-wise lossless compression (§6). 

## 3 Ferry Overview

### 3.1 Architecture and Execution Flow

Ferry stores compressed expert weights in host memory (Figure 6). On the GPU, a shared pool of expert-sized memory frames backs the prefetch buffer, per-layer cache, and working slots without copying weights (§3.4). WARP and LADL share a per-layer predictor whose two heads forecast activations in the next MoE layer and the next decoding step (§3.3). 

During decoding, Ferry processes each MoE layer through three stages, numbered in Figure 6: 

**1 Predict and prefetch.** The predictor’s cross-layer (xlayer) head uses the preceding MoE layer’s router input to forecast which experts the current layer will activate (§3.3). WARP ranks predicted candidates using prediction confidence, excludes cache-resident experts, and determines prefetch depth from the available overlap window. Selected weights cross PCIe in compressed form and are decompressed by LCET on the GPU. Transfer and decompression overlap with intervening computation.

**2 Verify predictions and fetch missing weights.** Once the router identifies the active experts, Ferry checks the ranked predictions against this set (§5). Only active experts that are neither cached nor scheduled for prefetch require an on-demand transfer with LCET decompression. The current cache residents remain available throughout this step.

**3 Run the FFN and update the cache.** With the weights ready, the expert GEMMs read them in place. LADL then updates the layer cache, selecting the next resident set from the union of cached and active experts using decayed activation history and the cross-step (xstep) forecast (§4).

Figure 6: Overview of the Ferry architecture.

Ferry leaves expert selection and gating weights to the original router and restores transferred weights bit for bit. Predictions guide only data movement and cache retention. 

### 3.2 Coordinating Expert Transfers

For one layer in a decoding step, let _A_ be the experts activated across the batch, _R_ the cache-resident experts, and _P_ the selected nonresident experts to prefetch. With _W_ and _Te_ as defined in §2.2.2, we assume a common _Te_ and on-demand transfers queued behind prefetches. Under these assumptions, the exposed transfer time is

$$T_{\mathrm{exp}} = \max\left(0, |P|T_e - W\right) + |A \setminus (P \cup R)|T_e. \tag{1}$$

The first term captures prefetch transfers that extend beyond the overlap window; the second captures transfers of activated experts that are neither cached nor prefetched. 

LADL avoids transfers for the active experts already in its resident set ( _A ∩ R_ ). WARP chooses _P_ to reduce on-demand transfers while limiting prefetch time beyond _W_ . LCET reduces the per-expert transfer time _Te_ in both terms by compressing the weights sent over PCIe. 

### 3.3 Expert Activation Prediction

At layer _l_ and decoding step _t_ , the predictor projects router input **_x_** _l,t_ to **_h_** _l,t_ = ReLU( **_x_** _l,t_ **_U_** _l_ ) using learned layer-specific weights **_U_** _l_ . Two linear heads share this representation. 



<!-- Start of picture text -->
GPU frame pool Host memory 2 3 9<br>Predictor → Predicted: 1, 2, 3, 4 H2D<br>1 Prefetch 1 4 5 6 7 8 10 11 2 3<br>Router → Activated: 1, 2, 7, 9 H2D<br>2 On-demand 1 4 5 6 7 8 10 11 2 9<br>fetch<br>LADL → Admit 2, 9; evict 7, 11 ∥ FFN runs<br>3 Cache 1 4 5 6 7 8 10 2 9<br>update<br>FFN done → Release 1, 2, 7, 9<br>Frame<br>1 4 5 6 8 10 2 9<br>reclaim<br>Cache ref Prefetch ref Working-slot ref Free<br><!-- End of picture text -->

Figure 7: GPU frame lifecycle for one MoE layer. 

**Cross-layer prediction.** The xlayer head predicts expert activations at (_l_ + 1, _t_). Its per-request softmax scores guide WARP’s prefetch ranking (§5).

**Cross-step prediction.** The xstep head uses a sigmoid to estimate $p_{i,e}$, the probability that request $i$ activates expert $e$ at (_l_, _t_ + 1). LADL combines these forecasts across requests with activation history to select experts for retention (Eq. 2). The final MoE layer uses only this head.

For Qwen3 and Switch, we keep the pretrained xlayer projection fixed when adding the xstep head. For Mixtral, we train both heads and their shared projection jointly. Appendix A.3 describes predictor training and reports inference cost and the precision of Qwen3’s cross-layer predictions across datasets.

### 3.4 GPU Frame Management

During batched decoding, each layer’s FFN computation and cache update overlap with prefetching for the next layer (Figure 6). Separating prefetch buffers, layer caches, and working storage wastes GPU memory and incurs device-to-device copies whenever a prefetched or on-demand expert is executed or admitted into the cache. Sharing storage in place avoids those copies, but requires tracking frame lifetimes. Otherwise, concurrent cache updates and next-layer prefetches either force per-layer synchronization stalls or risk overwriting weights still in transit or in use by an active FFN. 

**Shared physical pool, per-layer quotas.** Ferry avoids both problems by decoupling logical cache ownership from physical GPU storage. Logically, each layer maintains an independent _C_ -slot cache quota, preventing cross-layer eviction, alongside transient prefetch and working views. Physically, layers share a common pool of fixed-size GPU frames. Each frame stores one expert’s uncompressed weights contiguously as a single allocation and transfer target, while transient prefetch and on-demand frames are amortized across layers rather than duplicated per layer. 

**Reference-counted frame lifecycle.** Each frame is reference-counted across three logical structures: the expert cache, the prefetch buffer, and the working slots. It becomes free when its reference count reaches zero (Figure 7). In stage **1** , predictions _{_ 1 _,_ 2 _,_ 3 _,_ 4 _}_ prefetch nonresident experts 2 and 3 into free frames with prefetch references. In stage **2** , once routing activates _A_ = _{_ 1 _,_ 2 _,_ 7 _,_ 9 _}_ , working slots attach references to cached experts 1 and 7, take over prefetched expert 2’s frame, and allocate a free frame for expert 9. Once expert 3’s weights arrive, Ferry drops the prefetch reference to its frame. The expert GEMMs then read all four frames in place via working-slot pointers. In stage **3** , while the FFN runs alongside next-layer prefetching, Ferry adds cache references to the frames of experts 2 and 9 and drops cache references for 7 and 11. Expert 11 is inactive, so its frame can be reused immediately. Evicting expert 7 also frees its logical cache slot, but its working-slot reference keeps the frame in use. Ferry releases all working-slot references when a compute-stream CUDA event signals FFN completion (§7.1).

**Algorithm 1** LADL cache update for one decoding step

**Inputs** Active experts $A$; optional per-request forecasts $p_{i,e}$ of next-step activation.
**Parameters** Capacity $C$, decay $\gamma$, lookahead weight $\lambda$.
**State** Residents $R$, step counter $t$, scores $s_e$, last activation steps $t_e^{\mathrm{last}}$.

1. $t \leftarrow t + 1$; $t_e^{\mathrm{last}} \leftarrow t$ for $e \in A$
2. $s_e \leftarrow \gamma s_e + \mathbf{1}[e \in A]$ for every expert $e$
3. $U \leftarrow R \cup A$; $\kappa_e \leftarrow s_e$ for $e \in U$
4. **if** a forecast is available **then**
5. &nbsp;&nbsp;&nbsp;&nbsp;$s_{\max} \leftarrow \max_j s_j$ over all experts in the layer
6. &nbsp;&nbsp;&nbsp;&nbsp;**for all** $e \in U$ **do**
7. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$q_e \leftarrow 1 - \prod_i (1 - p_{i,e})$
8. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$\kappa_e \leftarrow \lambda q_e + (1 - \lambda) s_e / s_{\max}$
9. Select the first $\min(C, |U|)$ experts from $U$ for $R_{\mathrm{next}}$, ordered by $(\kappa_e \downarrow, t_e^{\mathrm{last}} \downarrow, e \uparrow)$
10. Release cache references for $R \setminus R_{\mathrm{next}}$
11. Add cache references to frames of $R_{\mathrm{next}} \setminus R$
12. $R \leftarrow R_{\mathrm{next}}$

## 4 LADL: Lookahead Decayed LFU Caching

LADL manages the resident set _R_ in Eq. 1 to avoid repeated transfers of hot experts (Algorithm 1). It keeps _R_ intact during fetching and, once all active experts are ready, updates it using decayed activation scores and next-step forecasts. 

**Decoupling fetching from retention.** When a layer activates more experts than its cache holds ( _|A| > C_ ), admitting every miss flushes useful residents even when cached hits are served first (§2.2.1). Skipping cache updates altogether, however, prevents the cache from adapting. Using the shared frame pool (§3.4), LADL keeps the resident set _R_ intact while misses are loaded into transient frames. Once all active experts are ready for the FFN, it makes a single retention decision over _R ∪ A_ . In stage **3** (Figure 7), LADL selects up to _C_ experts from _R ∪ A_ : low-scoring misses bypass the cache, unused prediction 3 is never admitted, and inactive resident 4 remains eligible for retention alongside the active experts.

**Global scoring with temporal decay.** Each MoE layer has a fixed set of experts, so a fixed-size table suffices to track the activation history of every expert in the layer. LADL keeps each expert’s score $s_e$ and most recent activation step $t_e^{\mathrm{last}}$ even after eviction. At each retention decision, it scales all scores by $\gamma \in (0,1)$ before adding the contribution from the current step:

$$s_e \leftarrow \gamma s_e + \begin{cases} \mathbf{1}[e \in A], & \text{decode}, \\ \beta f_e, & \text{prefill}. \end{cases}$$

During decoding, an expert receives one increment if any request activates it. During prefill, a binary increment would ignore how often prompt tokens activate each expert. LADL instead weights each expert’s update by its activation frequency. Here, _fe_ is the fraction of prompt tokens in the batch that activate expert _e_ , and β scales the prefill contribution. The first decoding step inherits the resident set and activation history from prefill. 

**Lookahead.** Because experts are shared across the batch, a cached expert is useful even if only one request needs it. Assuming independence across requests, LADL estimates the probability that at least one request activates expert _e_ in the next step as $q_e = 1 - \prod_i (1 - p_{i,e})$, using the xstep head’s per-request forecasts $p_{i,e}$ (§3.3). During decoding, LADL combines $q_e$ with the historical score $s_e$ to rank candidates in $R \cup A$ using

$$\kappa_e = \lambda q_e + (1 - \lambda)\frac{s_e}{s_{\max}}, \tag{2}$$

where _s_ max is the largest historical score in the layer and λ _∈_ [0 _,_ 1] sets the weight of the forecast. With a strong next-step forecast, LADL can therefore retain an inactive resident instead of a candidate with a higher historical score. During prefill or when no forecast is available, LADL ranks candidates by _se_ alone. It retains up to _C_ experts in rank order, breaking ties by most recent activation and then by lowest expert ID. 

## 5 WARP: Window-Aware Rank-Prioritized Prefetching

WARP chooses the prefetch set _P_ in Eq. 1 to balance window overruns against on-demand fetches for active experts outside _P ∪ R_ . To do so, it ranks predicted candidates before cache filtering, selects the prefetch depth _D_ = _|P|_ that minimizes expected exposed transfer time, and estimates the overlap window, per-expert transfer time, and candidate precision online. 

**Rank-prioritized candidate selection.** At each MoE layer, the xlayer head predicts a top- _k_ expert set for each request (§3.3). WARP takes their union and orders the candidates by (votes _↓,_ maxprob _↓,_ id _↑_ ): the number of requests predicting an expert, its highest softmax probability among them, and its expert ID. WARP assigns each candidate its rank _r_ before excluding cached experts in _R_. Because many high-confidence predictions hit the cache (§2.2.2), filtering first would promote weaker nonresident candidates into top ranks and inflate their estimated activation probabilities. WARP then prefetches the first _D_ nonresident candidates, with ranks _r_ 1 _,..., rD_ , where _D_ = _|P|_ is the prefetch depth.

Figure 8: FFN stalls at different prefetch depths (_W_ = 2.5_Te_). F denotes the MoE FFN, N attention and norm, R routing, P prediction, and V verification.

**Window-aware depth selection.** Figure 8 illustrates the transfer stall _T_ exp before a layer’s FFN at different prefetch depths. After routing selects _A_ , verification identifies _A \_ ( _R ∪ P_ ) for on-demand transfers. The overlap window _W_ spans from prefetch initiation, at the start of the preceding layer’s FFN, until this verification finishes. 

Let _pr_ be the probability that a candidate at pre-filter rank _r_ is activated. Given _W_ and _Te_ , prefetching the first _D_ nonresident candidates _r_ 1 _,..., rD_ yields the expected exposed transfer time under Eq. 1:

$$\begin{aligned}
\mathbb{E}[T_{\mathrm{exp}}(D)] &= T_e\mathbb{E}[|A \setminus R|] - \sum_{j=1}^{D} p_{r_j} T_e + \max(0, D T_e - W),\\
D^\star &= \arg\min_D \mathbb{E}[T_{\mathrm{exp}}(D)].
\end{aligned} \tag{3}$$

Let _m_ = _⌊W /Te⌋_ be the largest prefetch depth that fits within the window. For _D < m_ , the next prefetch fits entirely within the window and reduces expected _T_ exp by _prD_ +1 _Te_ . At _D_ = _m_ , the next transfer overruns the window by δ = _Te −_ ( _W − mTe_ ), while its expected saving is _prm_ +1 _Te_ . For _D ≥ m_ + 1, each additional transfer adds a full _Te_ to the exposed time and can save at most _Te_ by replacing an on-demand transfer, so it cannot reduce expected _T_ exp. Thus, it suffices to compare depths _m_ and _m_ + 1:

$$D^\star = m + 1 \iff p_{r_{m+1}} > \delta / T_e. \tag{4}$$

Relative to stopping at _m_ (Figure 8c), prefetching one more expert (Figure 8b) shortens the stall by _Te −_ δ if that expert is used and lengthens it by δ if it is unused. 



Figure 9: Offline compression and online decompression in LCET using Huffman coding and a layer-shared LUT.

**Online estimation of** _W_ **,** _Te_ **, and** _pr_ **.** To avoid offline calibration across models, batch sizes, weight formats, and hardware, WARP estimates all three inputs online without stalling the fetch path. Using CUDA events (§7.1), it brackets the overlap window _W_ on the compute stream and each layer’s prefetched H2D transfers to sample per-expert _Te_ . Both timings are read lazily on the next layer’s prefetch after the events complete and smoothed across layers with an exponential moving average. For each pre-filter rank _r_ , WARP maintains a discounted Beta posterior over _pr_ . At each verified layer, WARP decays accumulated counts and updates the posterior for every predicted candidate, including cached and budget-skipped candidates. Because exact routing is independent of prefetching, labeling skipped candidates avoids selection bias and lets dropped ranks recover when activation rates rise. Each posterior starts with mean one, giving a cold-start depth of _m_ + 1 until updates lower the estimate to at most δ _/Te_ . 

## 6 LCET: Lossless Compressed Expert Transport

LCET shortens the per-expert transfer time _Te_ in Eq. 1 for both prefetches and on-demand fetches by compressing expert weights in host memory (Figure 9). Each expert matrix is encoded offline as sign–mantissa bytes (sm), a Huffman-coded exponent stream (encoded), and segment-location metadata (offset). During inference, the GPU reconstructs the original BF16 weights using a lookup table (LUT) shared across experts in the layer. Decompression of one expert can overlap the transfer of the next. 

**Layer-wise Huffman compression.** For each layer, LCET selects the _K_ most frequent exponent values as its symbol set. All remaining values map to a single escape symbol (ESC), whose frequency equals their combined count. LCET builds a Huffman code over these _K_ + 1 symbols. A frequent exponent emits its Huffman code; any other exponent emits the ESC code followed by its original 8-bit value in the same bit stream.

Increasing _K_ may lengthen some codes and enlarge the LUT. LCET selects _K_ separately for each layer through an offline sweep during compression. It chooses the smallest _K_ that yields a near-minimal compressed size while keeping the LUT within the shared-memory capacity of one thread block. 

LCET constructs a $2^L$-entry LUT per layer, where _L_ is the maximum Huffman code length. A code of length _ℓ_ is replicated into the $2^{L-\ell}$ entries whose low _ℓ_ bits match the code, and each entry stores the symbol and code length. Because Huffman codes are prefix-free, each entry maps to exactly one symbol. Sharing one LUT across all expert tensors in a layer avoids per-tensor table storage and transfer. For parallel decompression, LCET partitions encoded into segments and records their starting bit offsets. These offsets account for only a small fraction of the total transfer size. 

**Pipelined transfer and decompression.** The kernel assigns one segment to each thread and decodes them in parallel. Starting at the offset, each thread uses an _L_ -bit sliding window to retrieve each symbol and its code length in a single LUT lookup. For a regular symbol, the thread advances the window by the corresponding code length; for ESC, it advances the window by the ESC code length and then consumes the next 8 raw bits as the exponent value. Both paths share the same sliding window, keeping the stream bit-contiguous and avoiding byte alignment. 

LCET uses separate CUDA streams and two staging buffers synchronized by CUDA events to overlap one expert’s decompression with the next expert’s transfer. Across all three models, transferring a compressed expert takes substantially longer than decompressing it (Table 3). For consecutive fetches, each subsequent transfer can therefore hide the preceding expert’s decompression time, leaving only the final decompression exposed. 

Ferry caches the reconstructed BF16 weights, which expert GEMMs read in place on a cache hit. Under the same GPU memory budget, caching compressed weights could keep more experts resident [25] and reduce PCIe transfers. However, on every hit to a compressed entry, Ferry would need to decompress its weights into a separate BF16 frame. We leave the design of a compressed expert cache for Ferry to future work. 

## 7 Implementation and Evaluation

### 7.1 System Implementation

**Prototype integration.** We implement Ferry on top of FasterTransformer with approximately 4,500 lines of new or modified C++/CUDA code. We extend it to support Qwen3 and Mixtral, porting both models with the assistance of AI coding agents; we reviewed and tested all generated code. 

**Offline preparation.** Before deployment, Ferry trains per-layer predictors on traced router activations (Appendix A.3) and encodes expert weights into LCET payloads (Figure 9). Both steps are excluded from inference timing. 

**Streams and synchronization.** During decoding, Ferry uses four CUDA streams: a compute stream for model kernels, predictor kernels, and host readback, a fetch stream that orders prefetch and on-demand transfers, and two LCET streams that overlap GPU decompression of one expert with the host-to-device transfer of the next (§6). The compute stream waits on a CUDA event until all required weights are ready before launching the expert GEMMs. A post-FFN completion event tells the runtime when it can release the working-slot references (§3.4). WARP measures _W_ using compute-stream events recorded immediately before the preceding layer’s first expert GEMM and prior to waiting for the current layer’s weights (§5). Auxiliary streams are non-blocking, so they do not synchronize implicitly with the legacy default stream. Pinned readback buffers persist across layers, because freeing pinned host memory synchronizes the device. 

### 7.2 Experimental Setup

**Platform and models.** We evaluate Ferry on two GPU platforms over PCIe Gen4 _×_ 16, each with a 100 GB host-memory limit. The RTX 4090D platform pairs a 24 GB GPU with 10 AMD EPYC 7742 CPU cores, and the A40 platform pairs a 48 GB GPU with 6 Intel Xeon Gold 6334 CPU cores. Our evaluation uses the three MoE models in Table 1: Qwen3-30B-A3B [42], Switch-large-128 [11], and Mixtral-8x7B [17]. 

**Baselines and configurations.** We compare Ferry with five offloading baselines and also evaluate the CPU–GPU hybrid engine KTransformers [3] (§7.3). MoE-Infinity [41] and DeepSpeed [32] run all three models. llama.cpp [12] and vLLM [20] do not support Switch’s encoder–decoder MoE architecture, so we evaluate them on Qwen3 and Mixtral, while the public implementation of Diff-MoE [24] supports only Switch. MoE-Infinity matches each request’s expert activations against traced activation patterns to guide prefetching and caching in a GPU expert pool shared across layers. DeepSpeed uses ZeRO-3 CPU offload with parameter prefetching and no persistent expert cache. llama.cpp executes experts on the GPU with a segmented LRU expert cache. vLLM combines layer-granular transfers with static expert residency. Diff-MoE combines learned expert prediction with a per-layer expert cache. Where supported, we give all systems the same GPU expert cache budget: 13.5, 6, and 10.5 GB for Qwen3, Switch, and Mixtral on the RTX 4090D (32, 32, and 1 slot per layer) and 27, 12, and 31.5 GB on the A40 (64, 64, and 3 slots per layer). We also compare Ferry and the baselines at matched peak GPU memory use (Figure 11). Ferry uses λ = 0.6, γ = 0.9, and β = 10 for all models. Appendix A.4 evaluates sensitivity to these hyperparameters.

Figure 10: End-to-end inference performance across models, batch sizes, and GPU platforms.

**Workloads and datasets.** Our default workload uses held-out ShareGPT prompts with static batches _B∈{_ 1 _,_ 4 _,_ 8 _,_ 16 _,_ 32 _}_ , 256 input and 256 output tokens per request, and greedy decoding. To test generalization, we also evaluate WildChat [48] and XSum [28] prompts and output sequences up to 2,048 tokens (Figure 12). 

**Metrics and measurement.** We report time to first token (TTFT), defined as the mean first-token latency across requests in a batch, and aggregate decode throughput in tokens per second (TPS) excluding TTFT. Reported metrics are arithmetic means over three runs following warm-up. 

### 7.3 End-to-End Performance

**Decode throughput and batch scaling.** Ferry achieves the highest decode throughput in all 30 configurations (Figure 10). Across models and batch sizes, it delivers 1.31–2.82 _×_ the throughput of the fastest baseline on the 4090D and 1.18–2.95 _×_ on the A40. Diff-MoE leads the baselines on Switch, while llama.cpp or vLLM leads on Qwen3 and Mixtral. At _B_ = 32 on the A40, Ferry’s cache hit rate exceeds Diff-MoE’s by 7.5 percentage points on Switch and llama.cpp’s by 63.2 points on Qwen3. 

Batching helps most when additional requests can reuse expert weights already on the GPU or fetched for other requests. Increasing _B_ from 1 to 32 on the 4090D raises Ferry’s throughput by a factor of 13.21 on Switch and 7.78 on Mixtral, but only 1.23 on Qwen3. This is because the number of active experts per layer grows much faster with batch size on Qwen3 than on Switch or Mixtral. Switch routes each token to one expert per layer. Even at _B_ = 32, only 9.7 experts per decoder layer are active on average, well within its 32-slot cache. Mixtral has only eight experts per layer, so its active set quickly saturates. At _B_ = 16, an average of 7.8 are already active, and doubling the batch nearly doubles throughput. Qwen3 routes each token to eight of 128 experts. Its mean active set grows from 8 experts per layer at _B_ = 1 to 92.1 at _B_ = 32, far beyond the 32 cache slots. Under this pressure, a larger batch can even reduce throughput. As _B_ grows from 1 to 8, llama.cpp’s cache hit rate falls from 77.8% to 0.6% and its decode throughput drops by more than half. On the A40, with 64 slots per layer, Ferry’s Qwen3 throughput rises across the tested batch sizes. 

**Throughput at matched peak GPU memory.** Equal expert cache budgets can yield different peak GPU memory use because buffer and workspace sizes differ. For example, Diff-MoE reserves a 6 GB transfer buffer alongside its 6 GB cache. At matched peak GPU memory on the 4090D, Ferry delivers 1.41–3.69 _×_ the decode throughput of the fastest caching baseline for each model (Figure 11). To match the peaks, we enlarge llama.cpp’s cache on Qwen3 and Mixtral and Ferry’s cache on Switch. On Qwen3, the larger cache raises llama.cpp’s throughput by 6–7% at _B ≤_ 4 but does not improve throughput at _B ≥_ 8, where the active expert set still exceeds cache capacity. On Mixtral, enlarging llama.cpp’s shared cache yields no additional cache hits. Between successive executions of a layer, the other 31 layers access at least 62 distinct experts, exceeding even the largest cache’s 46 slots. Ferry’s per-layer cache prevents these cross-layer evictions. On Switch at _B_ = 32, expanding Ferry’s cache from 32 to 72 slots per layer raises its cache hit rate from 77% to 97% and its throughput by 37%.

Figure 11: Ferry’s decode speedup at matched peak GPU memory. Top: speedup over llama.cpp and Diff-MoE. Bottom: measured peaks, with lines for the fixed-cache system and markers for the system whose cache is enlarged to match peak memory (coincident markers appear filled).

Figure 12: Ferry’s decode speedup over llama.cpp across datasets and output lengths using ShareGPT-trained predictors. (a) Qwen3 and Mixtral with 256 output tokens per request. (b) Qwen3 on WildChat up to 2,048 output tokens.

**Time to first token.** Ferry achieves the lowest TTFT in 29 of 30 configurations and reduces it by 34.0% on average relative to the lowest-latency baseline in each configuration. On Switch, Ferry fetches encoder experts on demand during prefill. Compressing their weights reduces the amount of data that must cross PCIe before the first token can be produced. Across both GPUs, Ferry’s Switch TTFT is 32.3–35.6% lower than Diff-MoE’s. For Mixtral on the A40 at _B_ = 32, however, Ferry’s TTFT is 6.84 s, compared with 5.58 s for DeepSpeed and 6.40 s for vLLM. During prefill, both baselines overlap layerwise weight transfers with computation, while Ferry fetches experts synchronously. 

**Generalization across datasets and output lengths.** With predictors trained on ShareGPT, Ferry retains its decode throughput advantage over llama.cpp on both WildChat and XSum across all tested batch sizes for Qwen3 and Mixtral (Figure 12(a), Appendix A.5). For example, at _B_ = 8 on Qwen3, Ferry achieves 2.79–2.82 _×_ llama.cpp’s decode throughput across all three datasets. When Qwen3 generates 2,048 tokens per request on WildChat, Ferry still delivers 1.39 _×_ llama.cpp’s decode throughput at _B_ = 1 and 2.83 _×_ at _B_ = 8 (Figure 12(b), Appendix A.6).

Figure 13: Decode throughput of all eight combinations of LADL (1), WARP (2), and LCET (3), normalized to Base (on-demand fetching, per-layer LRU, raw weights).

**Comparison with CPU–GPU hybrid execution.** We compare Ferry with KTransformers [3] on Qwen3 using BF16 weights and 32 GPU cache slots per layer on the 4090D (Appendix A.1). During decoding, KTransformers executes nonresident experts on the CPU, avoiding the PCIe weight transfers that Ferry needs for GPU execution. On the AMD EPYC 7742 host, Ferry delivers 1.94–3.52 _×_ KTransformers’ decode throughput. Moving KTransformers to an Intel Xeon Gold 6430 with AVX-512 and AMX for BF16 operations raises its throughput by 1.64–1.84 _×_ at _B ≥_ 4. Across all tested batch sizes, Ferry on EPYC delivers 1.06–3.95 _×_ the throughput of KTransformers on Xeon. With GPU prefill in both systems, Ferry reduces TTFT by 62.8–82.8%. 

### 7.4 Ablation Study

We ablate all eight combinations of LADL, WARP, and LCET on the RTX 4090D (Figure 13) to measure their individual and interaction effects (Eq. 1). Base keeps Ferry’s frame pool (§3.4), runtime (§7.1), and per-layer cache while fetching raw weights on demand with LRU, isolating these mechanisms from backend differences and cross-layer eviction. The full system achieves the highest decode throughput in all four settings, delivering 1.93–2.77 _×_ Base on Qwen3 and 1.61–2.23 _×_ on Switch. 

**Compression gives a batch-insensitive gain.** LCET alone achieves 1.33–1.38 _×_ on Qwen3 and 1.23–1.32 _×_ on Switch, varying less with batch size than LADL or WARP. Because LCET is lossless, it leaves expert activations and cache decisions unchanged; every transfer simply becomes cheaper by the same fraction, so the speedup stays nearly constant as batch size changes the number of misses. 

**Capacity pressure shifts the advantage toward caching.** LADL’s gain grows with batch size, rising from 1.27 _×_ to 1.93 _×_ on Qwen3 and from 1.25 _×_ to 1.58 _×_ on Switch. Unlike compression, which makes each transfer cheaper, LADL avoids transfers altogether, and avoided transfers grow in value as the active expert set grows relative to cache capacity. Under over-capacity pressure, LRU thrashes while LADL preserves cross-step reuse (§7.5).

| Cache pressure | Cache hit rate (%) | | | | | TPS speedup (×) | | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | LRU | LFU | LADLD | LADLDG | LADL | LADLD | LADLDG | LADL |
| 0.25 | 77.3 | 69.7 | 72.3 | 80.7 | **82.4** | 0.86 | 1.12 | **1.16** |
| 0.50 | 55.0 | 44.4 | 48.2 | 58.1 | **63.7** | 0.90 | 1.07 | **1.18** |
| 0.87 | 49.4 | 36.6 | 49.6 | 57.2 | **61.8** | 1.00 | 1.16 | **1.27** |
| 1.49 | 0.2 | 10.1 | 42.5 | 48.0 | **50.6** | 1.69 | 1.84 | **1.93** |
| 1.74 | 0.0 | 0.1 | 29.6 | 35.1 | **38.6** | 1.39 | 1.50 | **1.57** |
| 2.98 | 0.0 | 0.0 | 21.8 | 28.1 | **28.8** | 1.26 | **1.37** | 1.34 |

Table 2: Comparison of cache policies. Cache pressure is the mean number of distinct active experts divided by the per-layer cache capacity in slots. Speedup is relative to LRU. Starting from LFU, LADLD decouples fetching from retention, LADLDG adds global decayed scoring (λ = 0), and LADL adds lookahead. 

**Compression and prefetching reinforce each other.** In three of the four settings (all except Switch at _B_ = 16), WARP+LCET exceeds the product of their standalone speedups. On Qwen3 at _B_ = 4, WARP+LCET reaches 1.68 _×_ versus a 1.59 _×_ product, lifting WARP’s gain from 19% over Base to 26% over LCET. LCET shrinks _Te_ without removing candidates, so WARP packs more experts into the same overlap window (§7.6), hiding a larger share of the shortened step time (Appendix A.2). 

**Better caching leaves less for prefetching to hide.** By contrast, LADL retains likely experts, leaving fewer and less reliable uncached candidates (§2.2.2). With the same predictor, WARP’s gain drops from 66% over Base to 5% over LADL on Qwen3 at _B_ = 8, and from 18–34% to 9–10% in the other three settings. Adding WARP to LADL+LCET raises decode throughput by 6–15% across all four settings.

### 7.5 Cache Retention Under Capacity Pressure

On Qwen3, we vary batch size _B_ and per-layer cache capacity _C_ to test when higher cache hit rates translate into higher decode throughput (Table 2). All policies fetch uncompressed expert weights on demand. In table order, the ( _B,C_ ) settings are (1 _,_ 32), (1 _,_ 16), (4 _,_ 32), (8 _,_ 32), (4 _,_ 16), and (8 _,_ 16). 

**Decoupled retention prevents over-capacity thrashing.** At a cache pressure of 1.49, decoupled retention lets cold experts bypass the cache and raises LFU’s hit rate from 10.1% to 42.5%. LADLDG also tracks experts after eviction and discounts older activations, lifting hit rates by another 5.5–6.3 percentage points across the three settings where demand exceeds capacity. At lower pressure (0.25–0.50), undecayed LADLD still suffers from frozen residency (§2.2.1) and trails LRU at 0.86–0.90 _×_, whereas temporal decay in LADLDG recovers a 1.07–1.12 _×_ speedup.

Figure 14: MoE-block latency across prefetch depths at _B_ = 4 (_D_ =0: on-demand). Bars decompose uncompressed (Raw) latency; WARP markers sit at the mean selected depth.

**Lookahead helps most under moderate pressure.** At a cache pressure of 0.50, lookahead raises the cache hit rate from 58.1% to 63.7% and the throughput speedup over LRU from 1.07 _×_ to 1.18 _×_ . At the highest cache pressure of 2.98, even correctly predicted experts compete for limited cache slots. The cache hit rate rises from 28.1% to 28.8%, but the speedup falls from 1.37 _×_ to 1.34 _×_ , as the 0.7-point hit-rate gain does not offset predictor overhead. 

**Hyperparameter sensitivity.** Across Table 2, LADL’s hit rate varies little around the default settings (γ=0.9, λ=0.6, β=10; Appendix A.4): tuning γ and λ at _B∈{_ 4 _,_ 8 _}_ adds at most 0.25 percentage points, shifting λ to 0.5 or 0.7 changes it by under 0.35 points, and varying β _∈{_ 5 _,_ 10 _,_ 20 _}_ by at most 0.06 points. Weighting prefill activations (β=10 versus 0) mainly helps early decoding, lifting hit rate by 1.27–8.29 points over the first 16 steps. 

### 7.6 Prefetch Depth and Candidate Selection

**Finite windows bound useful prefetch depth.** At _B_ = 4, deeper prefetching initially hides more transfer time, but incorrect predictions beyond the overlap window add queueing delay (Figure 14). On Qwen3, shorter transfers with LCET shift the best fixed depth from 2 to 3, while the mean depth chosen by the WARP depth selector rises from 2.01 to 3.00. On Mixtral, both depths are 1 with either weight format. Across all four settings, the selector matches the best fixed depth and block latency without per-configuration tuning. 

**The WARP depth selector improves on fixed rounding.** On Qwen3 with LCET at _B_ = 1, mean MoE-block latency across three runs is 0.676 ms when rounding _W /Te_ down, 0.675 ms when rounding up, and 0.600 ms with the selector (an 11% reduction). In a traced run, the selector prefetches one additional expert beyond _⌊W /Te⌋_ in 25.1% of decisions (6,022 of 23,970). For example, two decisions at the same Qwen3 layer have _W /Te ≈_ 1.33, giving _m_ = 1 and a threshold δ _/Te ≈_ 0.67. The selector prefetches the second uncached candidate when its prediction rank is 5 (_p_ = 0.97) and skips it when its rank is 8 (_p_ = 0.58).

| Model | Weights (GB) | | Per expert (ms) | | |
| --- | --- | --- | --- | --- | --- |
| | Raw | LCET | _T_<sub>e</sub><sup>raw</sup> | _T_<sub>e</sub><sup>lcet</sup> | _T_<sub>dec</sub> |
| Qwen3 | 54.00 | 37.45 | 0.362 | 0.274 | 0.060 |
| Switch | 48.00 | 33.08 | 0.664 | 0.457 | 0.070 |
| Mixtral | 84.00 | 57.35 | 13.50 | 9.74 | 0.752 |

Table 3: Expert weight sizes, per-expert transfer (_T_<sub>e</sub><sup>raw</sup>, _T_<sub>e</sub><sup>lcet</sup>), and decompression times (_T_<sub>dec</sub>) on the 4090D.

### 7.7 Compression and Decompression

**Decompression overlaps with transfer.** LCET reduces expert weights to about 68–69% of their original size across the three models (Table 3). Because _T_ dec _< Te_<sup>lcet</sup> for all three models, each expert’s decompression is hidden by the next transfer, exposing only the final _T_ dec. On the 4090D, even a single expert fetch reduces combined transfer and decompression time by 8–22%. As more experts are fetched, the final decompression is amortized, and the reduction approaches the 24–31% saving in transfer time alone. 

**Layer-wise tables balance size and compression.** Figure 15(a) compares per-tensor, per-layer, and per-model sharing on layer 0 of Qwen3 as the symbol-set size _K_ varies. It reports compressed size as a percentage of original size (the compression ratio). Per-tensor tables lower this ratio by at most 0.9 percentage points for _K≤_ 14, but incur substantial storage overhead: at _K_ =16, they occupy 1.58 GB across the model, compared with only 2.9 MB for per-layer tables. A per-model table matches per-layer tables on most layers, but increases the ratio by at least 1.0 percentage point on layer 0 for _K_ =14–20. 

**Small tables preserve decompression efficiency.** A larger _K_ enlarges the lookup table and slows decompression. On the 4090D, decoding one expert takes 0.051–0.061 ms for tables up to 64 KB, versus 0.126–0.130 ms once tables exceed the 99 KB shared-memory limit per thread block (a 2.1–2.5 _×_ slowdown; Figure 15(b)). Yet the compression ratio varies by less than 0.1 percentage points over _K_ =14–20 (Figure 15(a)), supporting LCET’s choice of a small per-layer _K_ whose lookup table fits in shared memory (§6). 

## 8 Related Work

**Expert prefetching and caching.** MoE offloading systems use gate reuse [7, 10, 50], gate retraining [16], learned predictors [4, 24, 33, 54], activation-pattern retrieval [41, 45], training-free activation correlations [49], or misprediction correction [13]. Prefetch depth follows fixed budgets [10, 24], cumulative probability thresholds [45], or cache-dependent stopping rules [36, 50]. vLLM [38] prefetches parameters at layer granularity. Ferry ranks candidates by batch-wide votes and confidence, prefetches top-ranked nonresident ones, and adapts depth online to measured overlap and transfer times.

Figure 15: Compression efficiency and decompression cost on Qwen3. (a) Compression ratios for layer 0. (b) Decompression time per expert.

Expert caches use shared pools [12,41], per-layer allocation adjusted online [13] or based on profiles [10, 50], or tiered hierarchies [24]; some pin active experts within a step or bypass large batches [7, 12, 41]. Beyond classical history-based policies [6,21,27,30,37,47], MoE caches use routing history [43], reuse estimates from retrieved activation maps [41, 45], staleness [15], or transfer cost [36]. Ferry decouples fetching from retention so over-capacity misses can bypass the cache, combining decayed history with next-step forecasts. 

**Weight compression and approximate inference.** DFloat11 [46], ZipNN [14], and Unweight [29] entropy-code weight exponents, while ZipServ [8] fuses decompression with GEMM. ZipMoE [44] decompresses expert exponents on CPUs in unified-memory devices, while FluxMoE [25] stores losslessly compressed experts on the GPU but transfers uncompressed weights from the host. Approximate approaches use quantization [10, 35, 36], lossy compression [52], or expert substitution [39,43,53] and omission [50]. Others alter routing [55] or commit to predicted experts [22]. Ferry pipelines compressed PCIe transfers with GPU decompression while preserving exact weights and routing. 

**CPU–GPU hybrid inference.** PowerInfer [34] partitions dense-model neurons, whereas Fiddler [18], KTransformers [3], HybriMoE [51], and Weaver [23] split expert execution between CPU and GPU. MoNDE [19] uses near-data processing units in host memory for cold experts. MoE-Lightning [2], Klotski [9], and MoE-Gen [40] pipeline computation and I/O across the memory hierarchy. Ferry executes experts on the GPU and targets PCIe transfer stalls. 

## 9 Conclusion

We presented Ferry, a lossless MoE offloading system for batched inference on memory-constrained GPUs. By coordinating lookahead caching, window-aware prefetching, and compressed expert transport around their asymmetric interactions, Ferry reduces exposed PCIe transfer time without altering routing decisions or model weights. Our evaluation across three models and two GPUs shows consistent decode throughput and TTFT gains over state-of-the-art baselines. 

## References

- [1] Pei Cao, Edward W. Felten, Anna R. Karlin, and Kai Li. A study of integrated prefetching and caching strategies. In _Proceedings of the 1995 ACM SIGMETRICS Joint International Conference on Measurement and Modeling of Computer Systems_ , pages 188–197, 1995. 

- [2] Shiyi Cao, Shu Liu, Tyler Griggs, Peter Schafhalter, Xiaoxuan Liu, Ying Sheng, Joseph E. Gonzalez, Matei Zaharia, and Ion Stoica. MoE-Lightning: High-throughput MoE inference on memory-constrained GPUs. In _Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1 (ASPLOS ’25)_ , pages 715–730, 2025. 

- [3] Hongtao Chen, Weiyu Xie, Boxin Zhang, Jingqi Tang, Jiahao Wang, Jianwei Dong, Shaoyuan Chen, Ziwei Yuan, Chen Lin, Chengyu Qiu, Yuening Zhu, Qingliang Ou, Jiaqi Liao, Xianglin Chen, Zhiyuan Ai, Yongwei Wu, and Mingxing Zhang. KTransformers: Unleashing the full potential of CPU/GPU hybrid inference for MoE models. In _Proceedings of the 31st Symposium on Operating Systems Principles (SOSP ’25)_ , pages 1014–1029, 2025. 

- [4] Zhixu Du, Shiyu Li, Yuhao Wu, Xiangyu Jiang, Jingwei Sun, Qilin Zheng, Yongkai Wu, Ang Li, Hai Helen Li, and Yiran Chen. SiDA-MoE: Sparsity-inspired data-aware serving for efficient and scalable large mixture-of-experts models. In _Proceedings of Machine Learning and Systems_ , volume 6, 2024. 

- [5] Abhinav Dutta, Sanjeev Krishnan, Nipun Kwatra, and Ramachandran Ramjee. Accuracy is not all you need. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2024. 

- [6] Gil Einziger, Roy Friedman, and Ben Manes. TinyLFU: A highly efficient cache admission policy. _ACM Transactions on Storage_ , 13(4), 2017. Article 35. 

- [7] Artyom Eliseev and Denis Mazur. Fast inference of mixture-of-experts language models with offloading, 2023. arXiv:2312.17238v1. 

- [8] Ruibo Fan, Xiangrui Yu, Xinglin Pan, Zeyu Li, Weile Luo, Qiang Wang, Wei Wang, and Xiaowen Chu. ZipServ: Fast and memory-efficient LLM inference with hardware-aware lossless compression. In _Proceedings of the 31st ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS ’26)_, pages 2264–2280, 2026. 

- [9] Zhiyuan Fang, Yuegui Huang, Zicong Hong, Yufeng Lyu, Wuhui Chen, Yue Yu, Fan Yu, and Zibin Zheng. Klotski: Efficient mixture-of-expert inference via expert-aware multi-batch pipeline. In _Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS ’25)_ , pages 574–588, 2025. 

- [10] Zhiyuan Fang, Xingfan Yu, Yuegui Huang, Zicong Hong, Yufeng Lyu, Wuhui Chen, Yue Yu, and Fan Yu. Fate: Fast edge inference of mixture-of-experts models via cross-layer gate. In _Proceedings of the ACM Web Conference 2026 (WWW ’26)_ , pages 5537–5546, 2026. 

- [11] William Fedus, Barret Zoph, and Noam Shazeer. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. _Journal of Machine Learning Research_ , 23(120):1–39, 2022. 

- [12] ggml-org. llama.cpp: LLM inference in C/C++. https://github.com/ggml-org/llama.cpp, 2023. Base commit 4b77dee05, accessed 2026-12-07. 

- [13] Xin He, Shunkang Zhang, Kaijie Tang, Shaohuai Shi, Yuxin Wang, Zihao Zeng, Zhenheng Tang, Xiaowen Chu, Haiyan Yin, Ivor W. Tsang, and Yew Soon Ong. ExpertFlow: Efficient mixture-of-experts inference via predictive expert caching and token scheduling. In _63rd ACM/IEEE Design Automation Conference (DAC ’26)_ , 2026. 

- [14] Moshik Hershcovitch, Andrew Wood, Leshem Choshen, Guy Girmonsky, Roy Leibovitz, Or Ozeri, Ilias Ennmouri, Michal Malka, Peter Chin, Swaminathan Sundararaman, and Danny Harnik. ZipNN: Lossless compression for AI models. In _2025 IEEE 18th International Conference on Cloud Computing (CLOUD)_ , pages 186–198, 2025. 

- [15] Duc N.M Hoang, Mohammad Samragh, Ajay Kumar Jaiswal, and Minsik Cho. SpecMD: A comprehensive study on speculative expert prefetching. In _Proceedings of the 43rd International Conference on Machine Learning (ICML)_ , volume 306 of _PMLR_ , pages 43336–43350, 2026. 

- [16] Ranggi Hwang, Jianyu Wei, Shijie Cao, Changho Hwang, Xiaohu Tang, Ting Cao, and Mao Yang. Pregated MoE: An algorithm-system co-design for fast and scalable mixture-of-expert inference. In _2024 ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA)_ , pages 1018–1031, 2024.

- [17] Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Emma Bou Hanna, Florian Bressand, Gianna Lengyel, Guillaume Bour, Guillaume Lample, Lélio Renard Lavaud, Lucile Saulnier, Marie-Anne Lachaux, Pierre Stock, Sandeep Subramanian, Sophia Yang, Szymon Antoniak, Teven Le Scao, Théophile Gervet, Thibaut Lavril, Thomas Wang, Timothée Lacroix, and William El Sayed. Mixtral of experts, 2024. arXiv:2401.04088. 

- [18] Keisuke Kamahori, Tian Tang, Yile Gu, Kan Zhu, and Baris Kasikci. Fiddler: CPU-GPU orchestration for fast inference of mixture-of-experts models. In _The Thirteenth International Conference on Learning Representations (ICLR)_ , 2025. 

- [19] Taehyun Kim, Kwanseok Choi, Youngmock Cho, Jaehoon Cho, Hyuk-Jae Lee, and Jaewoong Sim. MoNDE: Mixture of near-data experts for large-scale sparse models. In _Proceedings of the 61st ACM/IEEE Design Automation Conference (DAC ’24)_ , 2024. 

- [20] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP ’23)_ , pages 611–626, 2023. 

- [21] Donghee Lee, Jongmoo Choi, Jong-Hun Kim, Sam H. Noh, Sang Lyul Min, Yookun Cho, and Chong Sang Kim. LRFU: A spectrum of policies that subsumes the least recently used and least frequently used policies. _IEEE Transactions on Computers_ , 50(12):1352–1361, 2001. 

- [22] Han Li, Jingwei Sun, Junqing Lin, and Guangzhong Sun. CommitMoE: Efficient fallback-free MoE inference with offloading under GPU memory constraints. In _Proceedings of the AAAI Conference on Artificial Intelligence_ , pages 22904–22912, 2026. 

- [23] Han Li, Jingwei Sun, Junqing Lin, and Guangzhong Sun. Weaver: Stratified expert scheduling for memory-constrained MoE inference. In _Proceedings of the 63rd ACM/IEEE Design Automation Conference (DAC ’26)_, pages 1–7, 2026. 

- [24] Kexin Li, Wenkan Huang, Qinggang Wang, Long Zheng, Xiaofei Liao, Hai Jin, and Jingling Xue. Diff-MoE: Efficient batched MoE inference with priority-driven differential expert caching. In _Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC ’25)_ , pages 1951–1965, 2025. 

- [25] Qingxiu Liu, Yongchao He, Runhan Jiang, Zion Wang, Bohan Zhao, Mi Zhang, and Patrick P. C. Lee. FluxMoE: Decoupling expert residency for high-performance MoE serving, 2026. arXiv:2604.02715. 

- [26] Ruikang Liu, Yuxuan Sun, Manyi Zhang, Haoli Bai, Xianzhi Yu, Tiezheng Yu, Chun Yuan, and Lu Hou. Quantization hurts reasoning? An empirical study on quantized reasoning models. In _Conference on Language Modeling (COLM)_ , 2025. 

- [27] Nimrod Megiddo and Dharmendra S. Modha. ARC: A self-tuning, low overhead replacement cache. In _Proceedings of the 2nd USENIX Conference on File and Storage Technologies (FAST ’03)_ , 2003. 

- [28] Shashi Narayan, Shay B. Cohen, and Mirella Lapata. Don’t give me the details, just the summary! Topic-Aware convolutional neural networks for extreme summarization. In _Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing_ , pages 1797–1807. Association for Computational Linguistics, 2018. 

- [29] Ivan Nikulin. Unweight: Lossless MLP weight compression for LLM inference. Technical Report Cf-TR2026.04.v1, Cloudflare, Inc., April 2026. 

- [30] Elizabeth J. O’Neil, Patrick E. O’Neil, and Gerhard Weikum. The LRU-K page replacement algorithm for database disk buffering. In _Proceedings of the 1993 ACM SIGMOD International Conference on Management of Data_ , pages 297–306, 1993. 

- [31] R. H. Patterson, G. A. Gibson, E. Ginting, D. Stodolsky, and J. Zelenka. Informed prefetching and caching. In _Proceedings of the Fifteenth ACM Symposium on Operating Systems Principles (SOSP ’95)_ , pages 79–95, 1995. 

- [32] Samyam Rajbhandari, Olatunji Ruwase, Jeff Rasley, Shaden Smith, and Yuxiong He. ZeRO-Infinity: Breaking the GPU memory wall for extreme scale deep learning. In _Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC ’21)_ , pages 1–14, 2021. 

- [33] Xiaoniu Song, Zihang Zhong, Rong Chen, and Haibo Chen. ProMoE: Fast MoE-based LLM serving using proactive caching, 2025. arXiv:2410.22134v3. 

- [34] Yixin Song, Zeyu Mi, Haotong Xie, and Haibo Chen. PowerInfer: Fast large language model serving with a consumer-grade GPU. In _Proceedings of the 30th Symposium on Operating Systems Principles (SOSP ’24)_, pages 590–606, 2024.

- [35] Peng Tang, Jiacheng Liu, Xiaofeng Hou, Yifei Pu, Jing Wang, Pheng-Ann Heng, Chao Li, and Minyi Guo. HOBBIT: A mixed precision expert offloading system for fast MoE inference, 2024. arXiv:2411.01433. 

- [36] Peng Tang, Jiacheng Liu, Xiaofeng Hou, Yifei Pu, Jing Wang, Pheng-Ann Heng, Chao Li, and Minyi Guo. MoE-APEX: An efficient MoE inference system with adaptive precision expert offloading. In _Proceedings of the 31st ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS ’26)_ , pages 1185–1200, 2026. 

- [37] Giuseppe Vietri, Liana V. Rodriguez, Wendy A. Martinez, Steven Lyons, Jason Liu, Raju Rangaswami, Ming Zhao, and Giri Narasimhan. Driving cache replacement with ML-based LeCaR. In _10th USENIX Workshop on Hot Topics in Storage and File Systems (HotStorage ’18)_, 2018. 

- [38] vLLM Project. vLLM weight offloading configuration. https://docs.vllm.ai/en/v0.26.0/api/vllm/config/offload/, 2026. Version 0.26.0, accessed 2026-12-07. 

- [39] Yun Wang, Lingyun Yang, Senhao Yu, Yixiao Wang, Ruixing Li, Zhixiang Wei, James Yen, and Zhengwei Qi. BuddyMoE: Exploiting expert redundancy to accelerate memory-constrained mixture-of-experts inference, 2025. arXiv:2511.10054. 

- [40] Tairan Xu, Leyang Xue, Zhan Lu, Adrian Jackson, and Luo Mai. MoE-Gen: High-throughput MoE inference on a single GPU with module-based batching, 2025. arXiv:2503.09716. 

- [41] Leyang Xue, Yao Fu, Zhan Lu, Chuanhao Sun, Luo Mai, and Mahesh Marina. MoE-Infinity: Efficient MoE inference on personal machines with sparsity-aware expert cache, 2025. arXiv:2401.14361v3. 

- [42] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. Qwen3 technical report, 2025. arXiv:2505.09388. 

- [43] Ke Yang, Yongji Gao, Xushi Li, Kui Luo, Sicheng Zhang, Tianming Zhou, Keyi Liu, Shufang Lu, Aoxuan Chen, Jie Meng, Jingchun Gao, Dan Li, Xinkai You, Dan Li, Zhixiang Xia, Yan Shi, Yang Liu, Yanjia Zeng, and Liangjun Feng. MoE-CORE: Coordinated expert offloading and residency for memory-constrained MoE inference, 2026. arXiv:2610.01950. 

- [44] Yuchen Yang, Yaru Zhao, Pu Yang, Shaowei Wang, and Zhi-Hua Zhou. ZipMoE: Efficient on-device MoE serving via lossless compression and cache-affinity scheduling. In _Proceedings of the 43rd International Conference on Machine Learning (ICML)_ , volume 306 of _PMLR_ , pages 147261–147284, 2026. 

- [45] Hanfei Yu, Xingqi Cui, Hong Zhang, Hao Wang, and Hao Wang. Taming latency-memory trade-off in MoE-based LLM serving via fine-grained expert offloading. In _Proceedings of the 21st European Conference on Computer Systems_ , pages 176–191, 2026. 

- [46] Tianyi Zhang, Mohsen Hariri, Shaochen (Henry) Zhong, Vipin Chaudhary, Yang Sui, Xia Hu, and Anshumali Shrivastava. 70% size, 100% accuracy: Lossless LLM compression for efficient GPU inference via dynamic-length float (DFloat11). In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2025. 

- [47] Yazhuo Zhang, Juncheng Yang, Yao Yue, Ymir Vigfusson, and K.V. Rashmi. SIEVE is simpler than LRU: an efficient turn-key eviction algorithm for web caches. In _21st USENIX Symposium on Networked Systems Design and Implementation (NSDI ’24)_ , pages 1229–1246, 2024. 

- [48] Wenting Zhao, Xiang Ren, Jack Hessel, Claire Cardie, Yejin Choi, and Yuntian Deng. WildChat: 1M ChatGPT interaction logs in the wild. In _The Twelfth International Conference on Learning Representations_ , 2024. 

- [49] Yingnan Zhao, Razvan Bunescu, Ahmed Louri, Avinash Karanth, and Ke Wang. A spatio-temporal expert prefetching framework for efficient MoE-based LLM inference, 2026. arXiv:2606.15453. 

- [50] Shuzhang Zhong, Ling Liang, Yuan Wang, Runsheng Wang, Ru Huang, and Meng Li. AdapMoE: Adaptive sensitivity-based expert gating and management for efficient MoE inference. In _Proceedings of the 43rd IEEE/ACM International Conference on Computer-Aided Design_ , 2024. 

- [51] Shuzhang Zhong, Yanfan Sun, Ling Liang, Runsheng Wang, Ru Huang, and Meng Li. HybriMoE: Hybrid CPU-GPU scheduling and cache management for efficient MoE inference. In _Proceedings of the 62nd ACM/IEEE Design Automation Conference (DAC ’25)_ , 2025.

- [52] Yuxin Zhou, Zheng Li, Jun Zhang, Jue Wang, Yiping Wang, Zhongle Xie, Ke Chen, and Lidan Shou. FloE: On-the-fly MoE inference on memory-constrained GPU. In _Proceedings of the 42nd International Conference on Machine Learning (ICML)_ , volume 267 of _PMLR_ , pages 78859–78882, 2025. 

- [53] Guoying Zhu, Meng Li, Haipeng Dai, Xuechen Liu, Weijun Wang, Keran Li, Jun Xiao, Ligeng Chen, and Wei Wang. SMoE: An algorithm-system co-design for pushing MoE to the edge via expert substitution. In _Proceedings of the 53rd Annual International Symposium on Computer Architecture (ISCA)_ , 2026. 

- [54] Shien Zhu, Samuel Bohl, Robin Oester, and Gustavo Alonso. Pre-attention expert prediction and prefetching for mixture-of-experts large language models, 2025. arXiv:2511.10676. 

- [55] Xiongwei Zhu, Xiaojian Liao, Tianyang Jiang, Yusen Zhang, Liang Wang, and Limin Xiao. ReMoE: Boosting expert reuse through router fine-tuning in memory-constrained MoE LLM inference. In _Proceedings of the 43rd International Conference on Machine Learning (ICML)_ , volume 306 of _PMLR_ , pages 167311–167336, 2026.

## A Appendix

### A.1 CPU–GPU Hybrid Execution

**Setup.** We compare Ferry with KTransformers [3] (v0.7.2) on Qwen3 under the workload and resource limits of §7.2, giving both systems 32 GPU-resident experts per layer and using KTransformers’ native layerwise GPU prefill and dynamic expert updates. To keep the comparison lossless, KTransformers uses BF16 weights and KV cache with exact top-8 routing. Both systems reach similar peak GPU memory of about 21 GB. Because hybrid execution depends on the host CPU, we run KTransformers on both the AVX2-based EPYC 7742 host and a Xeon Gold 6430 host with AMX and AVX-512; Ferry runs only on the EPYC host. 

Table A1: End-to-end Qwen3 performance on the RTX 4090D with 32 GPU-resident experts per layer. Ferry runs on EPYC and KTransformers (KT) on both EPYC and Xeon. 

| _B_ | Ferry | | KT EPYC | | KT Xeon | |
| --- | --- | --- | --- | --- | --- | --- |
| | TPS | TTFT (s) | TPS | TTFT (s) | TPS | TTFT (s) |
| 1 | **33.61** | **0.699** | 9.54 | 4.066 | 8.51 | 3.071 |
| 4 | **28.18** | **1.148** | 12.44 | 4.349 | 20.44 | 3.232 |
| 8 | **29.30** | **1.281** | 14.27 | 4.698 | 25.11 | 3.445 |
| 16 | **31.67** | **1.436** | 16.31 | 5.436 | 29.97 | 3.984 |
| 32 | **41.36** | **1.678** | 18.95 | 6.816 | 34.68 | 4.877 |



**Results.** Ferry achieves higher decode TPS than KTransformers at every batch size on both hosts, 1.94–3.52 _×_ on EPYC and 1.06–3.95 _×_ on Xeon, and 62.8–82.8% lower TTFT (Table A1). Hybrid decode depends strongly on the host CPU: moving KTransformers from EPYC to Xeon raises its TPS by 1.64–1.84 _×_ at _B≥_ 4, owing to AVX-512 BF16 execution and higher DDR5 bandwidth. Even on Xeon, Ferry’s lead narrows only to 1.06 _×_ at _B_ =16 and widens again to 1.19 _×_ at _B_ =32, consistent with GPU compute scaling better with batch size than CPU memory bandwidth. Raising KTransformers’ GPU prefill threshold so that small batches prefill on the Xeon CPU with AMX lowers its _B_ =1 TTFT to 0.665 s, slightly below Ferry’s 0.699 s, but skips dynamic expert updates and cuts its decode TPS by 23.7% at _B_ =4. 

### A.2 Compression and Prefetch Depth

On Qwen3, compression shifts the best fixed prefetch depth from two to three (§7.6). To explain this shift, we vary the prefetch limit from zero to four nonresident experts per layer, using LADL with 32 cache slots per layer in both weight formats. Each configuration generates 64 tokens per request for eight ShareGPT batches of four 256-token prompts on the RTX 4090D. CUDA events measure how long each FFN waits for weights after route verification. 

For each additional prefetch, WARP estimates the extra transfer time beyond the overlap window and subtracts the expected saving in on-demand transfer time (Eq. 3). Raising the limit from two to three reduces on-demand transfers from 5.68 to 4.93 experts per layer in both formats. With uncompressed BF16, the third prefetch adds more time beyond the window than it saves. With LCET, more of the third transfer overlaps computation. The FFN wait falls by 40.6 _µ_ s on average, less than the 114.5 _µ_ s that WARP predicts (Table A2). A fourth prefetch increases the measured wait in both formats.

| Weights | Depth | WARP prediction | | | GPU measurement |
| --- | --- | --- | --- | --- | --- |
| | | Overrun | Saving | Net | Net [95% CI] |
| BF16 | 2→3 | 350.17 | 307.42 | +42.8 | +53.1 [33.1,75.4] |
| LCET | 2→3 | 104.94 | 219.43 | −114.5 | −40.6 [−73.2,−8.7] |
| BF16 | 3→4 | 325.10 | 269.83 | +55.3 | +78.6 [62.4,97.0] |
| LCET | 3→4 | 228.98 | 194.35 | +34.6 | +51.3 [38.1,66.6] |

Table A2: Change in FFN wait per layer (_µ_s) with one more prefetch. Intervals are paired 95% bootstrap CIs over the eight batches, each averaged over three independent runs. 

**Condition for super-multiplicative speedup.** Because the overlap window _W_ spans one MoE layer’s computation (§5), per-layer latency is approximately _W_ + _T_ exp, giving _W_ + _|A\R| Te_<sup>raw</sup> for Base and _W_ + _|A\R| Te_<sup>lcet</sup> for LCET alone (Eq. 1). When WARP fills the window ( _|P| Te ≈ W_ ) with mean candidate precisions _p_ ¯raw and _p_ ¯lcet, it hides _p_ ¯raw _W_ under raw weights and _p_ ¯lcet _W_ under LCET, reducing layer latency by fractions

$$\frac{\bar{p}_{\mathrm{raw}} W}{W + |A \setminus R| T_e^{\mathrm{raw}}} \quad \text{and} \quad \frac{\bar{p}_{\mathrm{lcet}} W}{W + |A \setminus R| T_e^{\mathrm{lcet}}}, \tag{A1}$$

respectively. Under this approximation, WARP+LCET exceeds the product of their standalone speedups exactly when WARP’s fractional reduction over LCET exceeds its reduction over Base, i.e., _p_ ¯lcet _/_ ¯ _p_ raw _>_ ( _W_ + _|A \ R| Te_<sup>lcet</sup> ) _/_ ( _W_ + _|A \ R| Te_<sup>raw</sup> ). Because _Te_<sup>lcet</sup> _< Te_<sup>raw</sup> , the right-hand side is below one (about 0.75 on Qwen3 at _B_ = 4), so adapting depth to pack more compressed experts into _W_ yields super-multiplicative speedup when enough accurate uncached candidates remain. By contrast, when prefetch depth _D ≤ W /Te_<sup>raw</sup> does not increase under LCET, the same _D_ experts are prefetched in both formats: hidden time scales down with _Te_ while _W_ does not, so the hidden fraction shrinks and the combined speedup becomes sub-multiplicative. 

### A.3 Predictor Training and Cost

**Training data.** As the model generates responses to prompts, we record each MoE router’s input vector and output logits at every decoding step. For cross-layer prediction, we pair a router input with the next MoE layer’s router output at the same step. For cross-step prediction, we pair it with the set of experts selected by the same layer at the next step of the sequence. For our end-to-end experiments with Qwen3 and Mixtral, we use 64 ShareGPT sequences per model for predictor training and 16 each for validation and testing. With 255 decoding steps per sequence, each cross-layer head has 16,320 training and 4,080 test examples, and each cross-step head has 16,256 training and 4,064 test examples. 

**Training objectives.** The cross-layer head predicts routing at the next MoE layer in the same step. Switch uses cross-entropy against the expert selected by the router. Qwen3 and Mixtral minimize _T_<sup>2</sup> _D_ KL( _pT ∥p_ ˆ _T_ ), where _pT_ and _p_ ˆ _T_ are the router and predictor distributions at temperature _T_ (2 for Qwen3, 1 for Mixtral). The cross-step head predicts which experts the same layer will activate at the next step, using binary cross-entropy averaged over valid step–expert pairs. We train the cross-step heads with AdamW (learning rate 10<sup>_−_3</sup> , weight decay 10<sup>_−_2</sup> ) with validation-based early stopping. 

We evaluate two training strategies for the predictor on all three models. Joint training optimizes the shared projection and both heads together using a combined loss. Two-stage training first fits the cross-layer predictor, then freezes it while training the cross-step head. On Mixtral, joint training improves cross-step top-2 coverage by 7.23 percentage points and reduces cross-layer top-2 coverage by 3.00 points relative to two-stage training. Despite this trade-off, expert-weight traffic differs by only 0.26% between the two strategies. 

**Training and inference cost.** Using the collected router traces, we trained and exported all 32 Mixtral predictors in 94 seconds on a single RTX 4090D. We timed the predictor’s BF16 GEMMs and ReLU operations in isolation across all decoder MoE layers, taking the median per-step time over seven trials of 100 steps each. Across the three models, these kernels took 0.261–1.041 ms per step, equivalent to 0.13–2.04% of mean decoding step time (Table A3). 

Table A3: Expert predictor size and latency per decoding step. 

||Switch|Qwen3|Mixtral|
|---|---|---|---|
|Input width|1,024|2,048|4,096|
|Hidden width|512|512|512|
|Output width per head|128|128|8|
|Decoder MoE layers|12|48|32|
|Predictor parameters|7.8M|56.6M|67.4M|
|Batch size / cache slots per layer|16 / 16|8 / 16|1 / 1|
|Isolated forward (ms/step)|0.261|1.041|0.639|
|Full decoding step (ms)|12.79|398.6|485.2|
|Forward / full step (%)|2.04|0.26|0.13|



**Cross-dataset prediction generalization.** Averaged across layers, the Qwen3 cross-layer predictor trained on ShareGPT achieves 98.9% precision on ShareGPT for its four highest-ranked experts and 88.8% for all eight (Figure A1). Without retraining, precision remains 97.8–99.3% for the top four and 85.4–90.1% for all eight across five unseen datasets (SQuAD, GSM8K, CodeAlpaca, FinQA, and XSum). Higher precision at the top ranks directly benefits WARP when the overlap window permits only a small prefetch depth. 



Figure A1: Cross-dataset generalization of a ShareGPT-trained predictor on Qwen3 for (a) Top-4 and (b) all 8 predicted experts.

### A.4 Sensitivity to LADL Hyperparameters

We replay Qwen3 routes and next-step forecasts for 16 held-out ShareGPT prompts at the six ( _B,C_ ) settings in Table 2, starting each batch with an empty cache. 



Figure A2: Sensitivity of LADL cache hit rate to γ and λ at β = 10. Color shows the gap to the best setting (_•_) in percentage points. The open circle (_◦_) marks the default. 

At batch sizes 4 and 8, tuning the decay and lookahead weights improves the cache hit rate by at most 0.25 percentage points over the defaults (γ _,_ λ) = (0.9 _,_ 0.6) (Figure A2). The largest gain occurs at _B_ = 1, _C_ = 32, where slower decay (γ = 0.99) alone raises the cache hit rate from 83.31% to 84.53%. At γ = 0.9, moving the lookahead weight from 0.6 to 0.5 or 0.7 changes the cache hit rate by less than 0.35 points in every setting. 

Weighting prefill activations helps most at the start of decoding. With γ and λ at their defaults, raising β from 0 to 10 improves the cache hit rate by 1.27–8.29 percentage points over the first 16 steps and by 0.08–0.56 points over all 255. Across the full decode, cache hit rates for β _∈{_ 5 _,_ 10 _,_ 20 _}_ differ by at most 0.06 points in each setting. 

### A.5 Throughput Across Datasets

We evaluate Ferry on WildChat [48] and XSum [28] on the RTX 4090D, reusing the ShareGPT-trained predictors (Appendix A.3) without retraining. We compare against llama.cpp under the cache budgets and 256/256-token setup of §7.2. Table A4 reports Ferry’s decode throughput and speedups backing Figure 12(a) (with ShareGPT from Figure 10). 

Table A4: Ferry decoding throughput (TPS) and speedup over llama.cpp across datasets on the RTX 4090D, using ShareGPT-trained predictors without retraining. 

|Model|_B_|ShareGPT|WildChat|XSum|
|---|---|---|---|---|
|Qwen3|1|33.61 (1.52_×_)|30.49 (1.45_×_)|34.64 (1.33_×_)|
||8|29.30 (2.82_×_)|25.90 (2.82_×_)|47.88 (2.79_×_)|
||32|41.36 (2.15_×_)|39.34 (2.10_×_)|70.95 (2.28_×_)|
|Mixtral|1|1.97 (1.73_×_)|2.55 (2.23_×_)|2.34 (2.02_×_)|
||8|4.47 (1.66_×_)|3.96 (1.52_×_)|4.85 (1.70_×_)|
||32|15.29 (1.64_×_)|15.31 (1.64_×_)|15.57 (1.69_×_)|



Across the two additional datasets, Ferry delivers 1.33–2.82 _×_ llama.cpp’s decode throughput on Qwen3 and 1.52–2.23 _×_ on Mixtral, closely tracking its ShareGPT speedups at every batch size. At _B_ =8 on Qwen3 and _B_ =32 on Mixtral, the speedup stays within 2.79–2.82 _×_ and 1.64–1.69 _×_ across all three datasets, showing that Ferry’s ShareGPT-trained predictors and offloading policies generalize across domains without retraining. Throughput reaches 70.95 TPS on Qwen3 and 15.57 TPS on Mixtral at _B_ =32 on XSum, while TTFT drops by 30.6–86.9% on Qwen3 and 11.3–85.7% on Mixtral. 

### A.6 Long-Horizon Decoding Stability

We compare Ferry and llama.cpp on Qwen3 at 256, 1,024, and 2,048 output tokens. At _B ∈{_ 1 _,_ 8 _}_ , we draw a fresh batch of 256-token prompts from the WildChat pool in Appendix A.5 and reuse it across all three output lengths. Both systems have 32 cache slots per layer on the RTX 4090D, and Ferry uses its ShareGPT-trained predictor. We average three runs per configuration. Within each engine, shorter outputs match the prefixes of the longest run. At _B_ =1, the two engines also agree on all 2,048 output tokens. 

Table A5: Qwen3 decode performance as output length increases. Expert traffic is measured in MB transferred over PCIe per decoded token. 

| _B_ | Output tokens | Decode TPS | | | Expert traffic | |
| --- | --- | --- | --- | --- | --- | --- |
| | | Ferry | llama.cpp | Speedup | Ferry | llama.cpp |
|1|256|29.84|20.06|1.49_×_|566|877|
||1,024|31.25|21.70|1.44_×_|517|783|
||2,048|32.85|23.70|1.39_×_|463|681|
|8|256|26.09|9.24|2.83_×_|886|2,558|
||1,024|26.35|9.29|2.84_×_|880|2,534|
||2,048|26.49|9.36|2.83_×_|873|2,505|






Figure A3: Staged prediction precision (top) and replay cache hit rates (bottom) over 2,047 decode steps. Live precision is the fraction of staged experts subsequently requested, differenced across steps 1–255, 256–1,023, and 1,024–2,047. Replay curves report cache hit rates on recorded routes per 256-step window (255 in the last). The dashed line marks the 256-token training length. 


**Decode speedups persist through 2,048 output tokens.** At _B_ =8, Ferry sustains 2.83–2.84 _×_ the decode throughput of llama.cpp and transfers 65.1–65.4% fewer expert-weight bytes per decoded token across all three lengths (Table A5). The fraction of staged experts subsequently requested changes little, from 93.7% in the first interval to 93.1% in the last (Figure A3(b)). At _B_ =1, Ferry rises from 29.84 to 32.85 TPS, but llama.cpp improves more, from 20.06 to 23.70 TPS, narrowing the speedup from 1.49 _×_ to 1.39 _×_ . 

**LFU retains stale experts during long decodes.** In replay at _B_ =1, 96.9% of the experts in LFU’s cache after step 1,024 remain there through step 2,047, even as its cache hit rate falls from 61.1% in the first window to 38.9% in the last (Figure A3(a)). With decoupled retention and global decayed scoring, LADLDG retains only 11.3% of its midpoint residents throughout the same interval, and its cache hit rate rises from 75.9% to 85.2%. At _B_ =8, LADLDG maintains a cache hit rate of 50.2–51.4% across windows, while LRU stays below 0.01% (Figure A3(b)).
