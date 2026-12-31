# SplitVerify: CPU-GPU Speculative Verification for Exact Long-Context Decoding

> **Paper metadata**
>
> - **Authors:** Aswin Raj R
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-11-29
> - **Identifier:** arXiv:2611.39543v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2611.39543v1)
> - **Ingest source:** `README/Papers/pdfs/splitverify-cpu-gpu-speculative-verification-for-exact-long-context-decoding.pdf` ([PDF](https://arxiv.org/pdf/2611.39543))
> - **Source SHA-256:** `ada5fcd50e06529347dcf7a84095bb266fcdf0d9ec2857f0c73dc679fbda619d`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — C · How does verification cost change with the row count and commit path?
- [Glimpse: Exploiting Draft Attention for Bandwidth-Efficient Verification in Mobile Edge Speculative Decoding](./glimpse-exploiting-draft-attention-for-bandwidth-efficient-verification-in-mobile.md) — Compare verification cost across device partitions and shared memory.
- [Ghidorah: Fast LLM Inference on Edge with Speculative Decoding and Hetero-Core Parallelism](./ghidorah-fast-llm-inference-on-edge-with-speculative-decoding-and-hetero-core.md) — Compare verification cost across device partitions and shared memory.

---

# SplitVerify: CPU-GPU Speculative Verification for Exact Long-Context Decoding

Aswin Raj R  
Microsoft  
aswinrajr@microsoft.com

## Abstract

When a long context’s KV cache exceeds GPU memory capacity, it must be offloaded to host memory and transferred over PCIe, which often becomes the performance bottleneck. Speculative decoding amortizes this transfer cost across multiple drafted tokens. However, some existing systems either transfer the entire offloaded KV cache to the GPU for each verification step or perform approximate attention on the CPU. The former leaves the CPU underutilized, despite its ability to read KV cache 6–12× faster than PCIe, while the latter compromises model accuracy. We observe that speculative decoding’s verification phase creates an opportunity for efficient CPU attention by increasing memory reuse: verification processes _𝛾_ + 1 tokens at a time, allowing the CPU to reuse each fetched KV block across multiple query tokens.

In this paper, we present **SplitVerify** , which partitions each layer’s verification attention between the host CPU and GPU, allowing the CPU to attend to a portion of the offloaded KV cache in place. We develop a simple cost model to determine when CPU-GPU partitioning is beneficial and how to optimally divide attention computation between the two processors. Since SplitVerify modifies only the verification phase, it is compatible with any drafter and preserves exactness by computing full attention over the entire KV cache. On A100 and H100 servers with 128K-token contexts, SplitVerify achieves up to 2.5× higher decoding throughput than our reimplementation of SpecStream and up to 4.3× higher throughput than TriForce, using TriForce’s own evaluated model.

## 1 Introduction

A large language model generates text one token at a time. For each new token, it computes attention over the keys and values of all earlier tokens, which it stores in a _KV cache_ . As the context length increases, the size of the KV cache outgrows the GPU memory capacity. For example, Llama-3.1-8B [14] stores 128 KiB per token, so a 128K-token request needs 16 GiB of cache on top of 15 GiB of weights. Similarly, Qwen3-32B [50] needs 32 GiB of cache next to 61 GiB of weights, more than an 80 GB H100 can hold. The usual solution is to offload the KV cache to host memory [21, 40, 43].

Figure 1: Splitting each layer’s attention keeps both the CPU and PCIe busy. Streaming leaves the CPU idle and CPU-only leaves PCIe idle. SplitVerify gives each path part of the tokens, so both finish together, and merges the two results exactly. One verification layer of Llama-3.1-8B at 128K context on the A100 server (24 cores, _𝛾_ =8). The CPU time is measured, the PCIe time is the layer’s KV at the measured 26.7 GB/s, and the split time is the ideal from §5.

Offloading moves the bottleneck to PCIe, because the GPU must copy the offloaded cache over PCIe to decode each token. With plain offloading, Llama-3.1-8B at 128K context decodes only 1.2–1.6 tokens/s on an A100 GPU. Prior systems take one of two approaches. Some _approximate_ attention by reading only a selected part of the cache [7, 21, 28, 43, 45], which is fast but loses accuracy. Others use speculative decoding [22]: a cheap _drafter_ proposes _𝛾_ tokens and the target model checks them all in one _verification_ pass over _𝛾_ +1 positions. One read of the cache then serves several tokens, and the output is exactly what the target model would produce on its own.

Exact systems such as TriForce [42] and the concurrent SpecStream [24] still copy the whole offloaded cache to the GPU in every verification round. While SpecStream hides part of that copy behind attention, it still transfers every byte across the slow PCIe interface. In contrast, the host CPU is capable of reading KV cache 6–12× faster than PCIe can move it to the GPU. We ask whether the CPU can take over part of verification, where the KV cache already lives.

**Why verification suits the CPU.** In grouped-query attention [GQA; 1], several query heads share one KV head; Llama-3.1-8B has _𝐺_ = 4 query heads per KV head. Ordinary decoding reads each KV head to serve only _𝐺_ query rows. It spends most of its time waiting on memory, and most of its arithmetic units sit idle. Verification puts these units to work: it reads each KV head once for all ( _𝛾_ +1) _𝐺_ rows, 36 at _𝛾_ = 8. While the CPU stays memory-bound, the extra rows cost almost nothing, so the cost per checked token falls almost ( _𝛾_ +1) times. Streaming also serves all positions with one copy, but the CPU reads the cache from DRAM much faster than PCIe can move it. Attending in place also keeps the cache off PCIe: only the queries and partial results cross it, about 0.3 MB per layer at _𝛾_ = 8, against about 530 MB to copy the layer’s offloaded cache at 128K.

|System|Exact|Spec. decoding|CPU attention|CPU+GPU split|
|---|---|---|---|---|
|ShadowKV [43]|✗|✗|✗|✗|
|MagicPIG [7]|✗|✗|✓|✓|
|HGCA [10]|✗|✗|✓|✓|
|ScoutAttention [56]|✗|✗|✓|✓|
|NEO [17]|✓|✗|✓|✗|
|TriForce [42]|✓|✓|✗|✗|
|SpecStream [24]|✓|✓|✗|✗|
|Dovetail [55]|✓|✓|✓|✗|
|**SplitVerify**|✓|✓|✓|✓|

Table 1: SplitVerify and prior systems that keep the KV cache in host memory. _CPU+GPU split_ : CPU and GPU attend different parts of one request’s KV in the same layer at the same time.

CPU compute, however, is limited. Once ( _𝛾_ +1) _𝐺_ rows exceed what the cores can process at memory speed, CPU time grows with _𝛾_ , whereas the cost of a copy does not depend on _𝛾_ at all. Which path wins thus depends on the draft length, the GQA factor, the PCIe generation and, most of all, the number of host cores (§3, §5). Because the two paths use different resources, they can also run at the same time on different tokens (Figure 1).

**SplitVerify** leverages both CPUs and GPUs to accelerate long-context decoding. During each verification step, it uses CPU cores to attend to a portion of the offloaded tokens while streaming the remaining tokens to the GPU for parallel attention computation. The two partial results are then combined using the log-sum-exp identity, as in FlashAttention [9] when aggregating results across tiles. The optimal partition between CPU and GPU depends on several factors, including _𝛾_ , the context length, and the compute and memory bandwidth capabilities of both devices. We develop a simple cost model to systematically determine the best partition for attention computation. When CPU–GPU partitioning is not beneficial, SplitVerify falls back to performing attention entirely on either the CPU or the GPU.

Prior work has explored CPU attention and partial-result merging in different settings. NEO [17] and FastDecode [15] perform attention on CPUs during ordinary decoding, while HGCA [10] and ScoutAttention [56] partition attention between CPU and GPU, offloading only selected tokens to the CPU and thereby introducing approximation. SplitVerify takes a different approach: it computes exact attention over the entire offloaded range, exploits the multi-query structure of verification to make CPU attention compute-efficient, and balances CPU computation against PCIe streaming at every layer (Table 1).

**Results.** At 128K context, SplitVerify decodes up to 2.5× faster than an equally tuned streaming baseline and our reimplementation of SpecStream, and 4.3× faster than TriForce’s official implementation on TriForce’s own model, while matching full-KV accuracy on RULER. With all host cores, most of this gain comes from verifying on the CPU. On the A100 server, SplitVerify keeps almost every token on the CPU and is as fast as CPU-only. The split matters when cores are scarce. With one GPU’s share of the cores, CPU-only is up to 1.81× slower than streaming, whereas SplitVerify moves work to PCIe and is as fast as streaming or faster. On the A100 server at this budget, where the two paths take similar time, SplitVerify is 1.53× faster than streaming and 1.49× faster than CPU-only, with drafting overlapped in both. Our model predicts that the gain shrinks with faster PCIe and larger GQA groups, and grows with more host compute. Our contributions are:

- We show that speculative verification makes CPU attention over a host-resident cache competitive with PCIe streaming, and give a simple model that predicts which is faster (§3, §5).

- We design and implement SplitVerify, which splits each layer’s offloaded cache between CPU attention and PCIe streaming, merges the results exactly, and balances the split at run time (§4, §6).

- We evaluate SplitVerify on two servers and four models, including Llama-3.1-70B on two GPUs, and at batch sizes up to eight, against TriForce’s official code and our reimplementations of TriForce and SpecStream, each at its best drafter and draft length (§7). We also report where SplitVerify does not help.

## 2 Background

**Offloaded KV cache.** A model with _𝐿_ layers and _𝐻_ kv KV heads of dimension _𝑑_ stores 2 _𝐿𝐻_ kv _𝑑𝑠_ bytes per token at _𝑠_ bytes per element, and with grouped-query attention, _𝐺_ query heads share each KV head. When the KV cache is offloaded to host DRAM, the PCIe bandwidth bounds decoding throughput. On our servers, host-to-device bandwidth is 26.7 GB/s (PCIe Gen4) and 56.7 GB/s (PCIe Gen5), compared to 329–344 GB/s host DRAM bandwidth (Table 2).

**Speculative decoding.** A drafter proposes _𝛾_ tokens, and the target model processes all _𝛾_ +1 positions in one pass. Under greedy decoding it accepts the longest matching prefix plus one token of its own [22]. We call one draft-then-verify cycle a _round_ . If _𝑡𝑑_ is the time to draft a token and _𝑡𝑣_ ( _𝛾_ ) is the time taken for verification in a round, the total time taken during the round is _𝛾𝑡𝑑_ + _𝑡𝑣_ ( _𝛾_ ). If the round commits _𝜏_ ( _𝛾_ ) tokens, throughput is _𝜏_ /( _𝛾𝑡𝑑_ + _𝑡𝑣_ ). At long context the drafter would need a long cache of its own, so TriForce [42] and MagicDec [38] give it a small compressed cache instead. The drafter is either the target model itself [ _self-speculation_ ; 54] or a small model.

Figure 2: Time to attend one layer’s offloaded KV cache at 128K context (Llama-3.1-8B) during verification. Streaming time does not depend on _𝛾_ , while CPU time stays low for short drafts and then grows.

**Exact attention over partitioned keys.** If disjoint key subsets give partial outputs _𝑜𝑖_ with log-sum-exp normalizers lse _𝑖_ , the full attention output is

$$
\mathrm{lse} = \log \sum_i e^{\mathrm{lse}_i}, \qquad o = \sum_i e^{\mathrm{lse}_i - \mathrm{lse}}\, o_i. \tag{1}
$$

This identity underlies the online softmax [35], FlashAttention [8, 9] and split-KV kernels [52]. The merge is exact and SplitVerify uses it to combine the partial attention output of CPU and GPU.

## 3 Motivation

There are two exact ways to attend one layer’s offloaded KV during verification: copy it to the GPU, or attend it in place on the CPU. Figure 2 shows that neither is always faster.

**Streaming latency is independent of** _𝛾_ **.** For Llama-3.1-8B at 128K context, one layer’s offloaded KV cache occupies about 530 MB in bf16. Copying it over PCIe takes about 20 ms (Gen4) or 9.4 ms (Gen5), however many positions the round verifies.

**CPU attention grows with** _𝛾_ **.** Our kernel processes all ( _𝛾_ +1) _𝐺_ query rows of a KV head in one pass over its keys and values. Up to _𝛾_ = 2 the kernel is memory-bound, and one layer takes about 2 ms with all cores of either host, 9× faster than the Gen4 transfer and 4× faster than Gen5. Beyond that it becomes compute-bound and its time grows with _𝛾_ .

**Neither path dominates.** On the A100 server (PCIe Gen4; 24 host cores), CPU attention becomes slower than PCIe streaming beyond _𝛾_ = 11. On the H100 server (PCIe Gen5; 16 host cores), this happens beyond _𝛾_ = 3. Each path also leaves the other’s resource idle, so running both on disjoint parts of the cache can ideally add their throughput. In Figure 1, an ideal split would cut the layer’s attention time to 8.5 ms from 14.9 ms on the CPU alone and 19.5 ms with PCIe streaming.

## 4 Design

Figure 3 gives an overview. Each round drafts _𝛾_ tokens on the GPU and then verifies all _𝛾_ +1 positions with exact attention over the whole context. Within every verification layer, the CPU and PCIe work in parallel on disjoint tokens, and the GPU merges their results.

**KV placement.** The full KV cache (after rotary embedding) lives in host memory in two copies: a pinned copy that the GPU streams from, and a copy split by KV head across the memory (NUMA) nodes, so that each CPU worker reads only local memory. The second copy doubles the cache’s host footprint (to 32 GiB for Llama-3.1-8B at 128K). The GPU holds the weights, the drafter’s state and a small _resident window_ : the first 64 tokens (an attention sink [49], which common long-context caches also keep) and the most recent 1024 tokens, whose KV was just computed on the GPU. Together they are under 1% of a 128K context and are attended on the GPU and merged with the two other parts. Only the KV of accepted tokens is appended to the host cache.

**Drafting.** We use the two long-context drafters of MagicDec [38]: _self-speculation_ , in which the target model drafts from a SnapKV-compressed [25] copy of its own cache, and a _small draft model_ of the same family [Llama-3.2-1B; 34] with its own SnapKV cache. Both caches hold 2K–4K tokens (§7.1), so the cost of a draft step does not depend on the total context length of the request.

**CPU attention.** We wrote our own CPU attention kernel, with one version tuned for each server. On the A100 server, whose Zen 3 CPUs lack AVX-512, the kernel widens keys and values to fp32 in registers and uses AVX2 fused multiply-adds. On the H100 server (Zen 4), it uses AVX-512 to multiply queries and keys directly in bf16, accumulating in fp32. Both versions share the key idea: read each key and value only once and process all ( _𝛾_ +1) _𝐺_ query rows that share a head. In each layer, SplitVerify copies the queries of the _𝛾_ +1 positions (about 150 KB at _𝛾_ = 8) to the host, where the host cores attend them to the first _𝑥_ offloaded tokens, [0 _, 𝑥_ ). The cache stays in bf16 in host memory. Each core takes a range of tokens, and when it finishes, takes over work from slower cores. This makes sure one delayed core does not stall the layer. The cores’ partial results are merged with Eq. (1). With 24 cores and _𝐺_ = 4 on the A100 server, the AVX2 version is 1.3–2.8× faster than the fastest PyTorch CPU attention we tried. The GPU reads the small CPU result directly from host memory, because an explicit copy would wait behind the large KV transfer on the GPU’s copy engine.

Figure 3: SplitVerify overview. The host holds two copies of the KV cache: one sharded across NUMA nodes for CPU workers, one pinned for streaming. ① The drafter proposes _𝛾_ tokens from GPU-resident state. ② In each verification layer, host cores attend the first _𝑥_ offloaded tokens while the rest are streamed to the GPU and attended there. ③ The GPU merges three partial attentions (resident, streamed, CPU). ④ A cost model sets _𝑥_ per layer from fitted slopes and measured times.

**Split and merge.** While the CPU works on tokens [0 _, 𝑥_ ), the remaining tokens [ _𝑥, 𝑁_ ) are copied to the GPU. The copies use two alternating buffers, so that the next layer’s copy overlaps this layer’s compute. The GPU thread first enqueues all of the layer’s GPU work and only then waits for the CPU, so the GPU and CPU run at the same time. The layer has three partial results from the resident tokens, the streamed tokens and the CPU, which are then merged exactly using FlashInfer’s `merge_states` [52].

**Choosing the split.** The CPU part and the streamed part run at the same time, so a layer is done only when the slower of the two is done. The best split therefore gives both parts the same amount of time. To find it, we predict each part’s time from its number of tokens by fitting a straight line. The CPU attends _𝑥_ tokens and takes _𝑡_ cpu = _𝑎𝑐_ ( _𝛾_ ) _𝑥_ + _𝑏𝑐_ ; streaming handles the other _𝑁_ − _𝑥_ tokens and takes _𝑡_ str = _𝑎𝑠_ ( _𝑁_ − _𝑥_ ) + _𝑏𝑠_ . Here _𝑎_ is the time per token and _𝑏_ the fixed time. The CPU does more work for each extra verified position, so only its time per token depends on _𝛾_ ; a copy costs the same however many positions are verified. Setting _𝑡_ cpu = _𝑡_ str gives the balanced split

$$
x^{*} = \frac{a_s N + b_s - b_c}{a_c + a_s}. \tag{2}
$$

Because _𝑥_<sup>∗</sup> can fall outside the range, we limit it to [0 _, 𝑁_ ], and we round it to whole blocks of the CPU kernel.

**When not to split.** Splitting has a fixed cost. Each streamed part adds an overhead per layer ( _𝑜ℎ_ ) for launching the copy, producing an extra partial result and contending for memory. When one part is much faster than the other, this cost can outweigh the gain. A _guard_ adds _𝑜ℎ_ to the predicted split time and keeps a single path unless the split is predicted to save at least 5% and to stream at least 4096 tokens.

**Calibration.** The fixed time _𝑏_ , the times per token _𝑎_ and the overhead _𝑜ℎ_ are measured once at startup for each model, core budget and _𝛾_ , and reused across requests. _𝑜ℎ_ is set to the median amount by which a layer’s measured time exceeds the prediction over a few verification rounds at the model’s split, or zero if the measured time is not higher.

**Correction at run time.** At run time the two paths interfere, since a busy CPU delays copy launches and copies compete with CPU attention for memory bandwidth. SplitVerify therefore re-estimates each slope after every layer. If a part attended _𝑛_ tokens in time _𝑡_ , its measured time per token is _𝑎_ ˆ = ( _𝑡_ − _𝑏_ )/ _𝑛_ , and the slope is updated as

$$
a \leftarrow 0.7\,a + 0.3\,\hat{a}.
$$

A single noisy layer therefore moves the slope only a little. **Core reservation.** Out of its _𝐶_ cores, SplitVerify reserves one for the thread that launches GPU work and leaves another free for the CUDA driver. Attention workers therefore do not delay copies or kernel launches. Without this reservation, rounds on the H100 server take 40% longer (§7.7).

**Overlapping drafting with verification.** Drafting can be hidden behind verification, as in PEARL [31] and SpecStream [24]. Following PEARL, we give SplitVerify and the streaming baseline the same optional overlap. While round _𝑟_ verifies, a side stream keeps drafting _𝛾_ +1 further tokens, assuming that all current drafts will be accepted. These early drafts are kept only if the assumption holds: round _𝑟_ accepts all its drafts, and the target’s own next token matches the first early draft. Otherwise they are discarded, so the output is the same as without overlap.

**Exactness.** By Eq. (1), SplitVerify computes full attention over every cached token. Like any change of attention kernel, it adds numbers in a different order and so rounds some of them differently: the partial results are rounded to bf16 before the merge, as in FlashInfer, and the CPU kernel uses fused multiply-adds. SplitVerify therefore accepts the same tokens as full-attention decoding except where rounding flips a near-tie between the top two candidates. Because the online split depends on timing, outputs are not bit-reproducible. For testing, we use two optional modes: a fixed split makes runs bit-reproducible, and fp32 partial results avoid the rounding to bf16 before the merge (§7.4), at a cost of 0.5% in round time (§7.7).

## 5 When Does the Split Help?

The CPU path wins when the host has a lot of compute per unit of PCIe bandwidth, and the split helps most when the two paths take similar time. A roofline-style model [47] makes this precise.

**Model.** Consider one layer with _𝑁_ offloaded tokens. Streaming copies _𝐵_ = 2 _𝑁𝐻_ kv _𝑑𝑠_ bytes over PCIe. The CPU reads the same bytes from DRAM and performs _𝐹_ = 4( _𝛾_ +1) _𝐺𝐻_ kv _𝑑𝑁_ FLOPs, because each element meets ( _𝛾_ +1) _𝐺_ query rows, with one multiply-add for scores and one for values. In bf16 ( _𝑠_ =2), this is ( _𝛾_ +1) _𝐺_ FLOPs per byte. Hence

$$
T_{\mathrm{str}} = \frac{B}{\mathrm{BW}_{\mathrm{pcie}}}, \qquad T_{\mathrm{cpu}} = \max\left(\frac{B}{\mathrm{BW}_{\mathrm{dram}}}, \frac{F}{P_{\mathrm{cpu}}}\right). \tag{3}
$$

where BWdram is the DRAM bandwidth available to the cores in use and _𝑃_ cpu is the FLOP rate our kernel achieves. **Crossover.** Once compute-bound, the CPU beats streaming while _𝐹_ / _𝑃_ cpu _< 𝐵_ /BWpcie, that is, while

$$
\gamma + 1 < \frac{P_{\mathrm{cpu}}}{G \cdot \mathrm{BW}_{\mathrm{pcie}}}. \tag{4}
$$

At _𝛾_ = 8, our kernel achieves _𝑃_ cpu = 3.4 and 1.3 TFLOP/s with 96 and 24 cores on the A100 server, and 4.2 and 1.2 TFLOP/s with 64 and 16 cores on the H100 server. Eq. (4) then places the crossover at _𝛾_ ≈ 31, 11, 18 and 4. These are close to the crossovers measured in Figure 2: about 26, 11, 23 and 3, interpolated between measured points.

**Gain from splitting.** When both paths run at once on disjoint tokens, an ideal split finishes in _𝑇_ cpu _𝑇_ str/( _𝑇_ cpu + _𝑇_ str). Compared with the faster path alone, it saves the fraction min( _𝑇_ cpu _,𝑇_ str)/( _𝑇_ cpu + _𝑇_ str): one half when the two paths take equal time, and little when one is much faster.

**Predictions.** More cores, slower PCIe, and smaller _𝐺_ favor the CPU. Faster PCIe, fewer cores, and larger _𝐺_ (Qwen3-32B and Llama-3.1-70B have _𝐺_ = 8) favor streaming. The split helps most between these extremes. Without GQA ( _𝐺_ = 1), CPU attention stays memory-bound for much longer drafts, and its advantage approaches the ratio of DRAM to PCIe bandwidth. CPUs with bf16 matrix units (AMX), which our hosts lack, would raise _𝑃_ cpu and move the crossover to longer drafts. Finally, because streaming time does not grow with _𝛾_ , streaming prefers long drafts, CPU verification prefers short ones, and SplitVerify lands in between (§7.5).

| |A100 server|H100 server|
|---|---|---|
|GPUs (PCIe, 80 GB)|4×A100|4×H100|
|Host-to-GPU link|Gen4, 26.7 GB/s|Gen5, 56.7 GB/s|
|CPU|2×EPYC 7V13 (Zen 3)|EPYC 9554 (Zen 4)|
|Cores; NUMA nodes|96; 4|64; 1|
|Host memory|866 GiB|1.5 TiB|
|DRAM read bandwidth|329 GB/s|344 GB/s|
|Core budgets _𝐶_ (share, all)|24, 96|16, 64|

Table 2: Details of the experimental platforms. Bandwidths are measured. Each experiment uses one GPU, except Llama-3.1-70B (two H100s connected by NVLink) and the four-request test (§7.6).

## 6 Implementation

All systems we evaluate, except TriForce’s official code and Hugging Face’s offloaded cache, run in one PyTorch decoding engine. They differ only in how they attend the offloaded KV. The CPU attention kernel is written in C++. Each layer’s GPU work is captured as a CUDA graph. GPU attention uses FlashInfer [52] with its FlashAttention-2 backend. CPU attention runs in a C++ thread pool whose workers are pinned to cores on the NUMA node that holds their KV. For Llama-3.1-70B, the engine uses tensor parallelism across two GPUs: each GPU holds half of the attention heads and attends their offloaded KV with half of the host cores.

## 7 Evaluation

We ask four questions. How fast is SplitVerify compared to the strongest exact alternatives, including on larger models, at larger batch sizes and on a second workload (§7.2, §7.3)? Does it keep full-KV accuracy (§7.4)? Where does its time go, and how many host cores does it need (§7.5, §7.6)? Which design choices matter and how accurate is its cost model (§7.7, §7.8)?

### 7.1 Setup

**Servers and core budgets.** Table 2 lists the two servers. Each server has four GPUs, so one GPU’s share of the host is a quarter of its cores: 24 on the A100 server and 16 on the H100 server. We report two core budgets: the _host share_ , as when every GPU serves its own request, and _all cores_ (96 and 64), as on a server with one GPU. Llama-3.1-70B runs on two GPUs, so its host share is 32 cores. §7.6 varies the budget. Both servers run PyTorch 2.13, CUDA 13.0, and FlashInfer 0.6.18.

**Models and memory.** Our main model is Llama-3.1-8B-Instruct [14] (32 layers, _𝐺_ = 4), run in bf16 with greedy decoding. To model a 24 GB-class GPU, we cap the PyTorch allocator at 30% of device memory (23.8 GiB on both servers). At 128K our offloaded systems peak at 22.4 GiB or less with one request and at 23.1 GiB with eight, whereas full-KV decoding needs 34.3–35.4 GiB. For the comparison with TriForce we use its model, LWM-Text-Chat-128K [30], which has the Llama-2 architecture and no GQA ( _𝐺_ = 1), under the same cap. Two larger models run without the cap, because their 128K caches do not fit on the GPU anyway. Qwen3-32B [50] (64 layers, _𝐺_ = 8) is extended to 128K with YaRN [36] (factor 4), as its model card recommends, and runs on one H100; with the full cache it would need 100 GiB. Llama-3.1-70B (80 layers, _𝐺_ =8) runs with tensor parallelism on two H100s, where its weights and its 40 GiB cache do not fit together. Because offloading leaves GPU memory free for these two models, every system gets the same larger resident window (§4): the most recent 21,504 tokens for Qwen3-32B and 16,384 for Llama-3.1-70B, the largest that keeps every system under 76 GiB per GPU. Qwen3-8B [50], whose layers have the same attention shape as Llama-3.1-8B, appears only in two side experiments: EAGLE-3 acceptance and the exactness gate.

**Drafters.** We use MagicDec’s two drafters (§4). Self-speculation uses a 2049-token SnapKV cache (4096 for Qwen3-32B), the best size in a small pilot. The small drafter, Llama-3.2-1B, uses a 2049-token SnapKV cache on the A100 server and a 4096-token one on the H100 server. For Llama-3.1-8B, each system uses whichever drafter is faster for it, except in the batching study, where SD+Offload uses self-speculation only. Qwen3-32B and LWM use self-speculation, and Llama-3.1-70B uses the small drafter.

**Workloads.** We measure throughput on PG-19 [37] continuations, the dataset used by TriForce [42] and MagicDec [38], at 128K context on both servers and also at 32K and 64K on the A100 server. On PG-19, “128K” means a 130,560-token prompt (130,048 for LWM), and each request generates 256 tokens. We use 10 prompts per setting, except 9 at 128K for Llama-3.1-8B and Llama-3.1-70B and 16 in the batching study; the TriForce comparison and plain offloading use fewer, as their tables state. As a second workload, we use LongBench-v2 [3] with chain-of-thought answers capped at 1024 tokens: 10 questions with 96–120K-token inputs, the range used by Vegas [53], and 10 with 24–32K-token inputs. We measure accuracy with RULER [16] at 64K and 128K.

**Baselines** (Table 3). Our main baseline is **SD+Offload** , named after the baseline in SpecStream [24]. It is speculative decoding whose verification copies the offloaded KV to the GPU layer by layer, overlapping each layer’s copy with the previous layer’s attention; we also call this path “streaming”.

|System|Where offloaded KV is attended|
|---|---|
|TriForce [42] (official)|GPU, streamed per round|
|TriForce (ours)|GPU, streamed per round|
|SpecStream (ours)|GPU, streamed in chunks|
|SD+Offload (+ov)|GPU, streamed per round|
|Plain offloading|GPU, streamed per token|
|CPU-only (+ov)|host CPU (_𝑥_=_𝑁_)|
|SplitVerify (+ov)|host CPU and GPU, split|
|Full-KV|no offloading (exceeds the cap)|
|SnapKV|no offloading (compressed cache)|

Table 3: Systems compared. All are exact except SnapKV, which serves only as an accuracy reference. All systems except TriForce run in our engine; plain offloading also runs in Hugging Face Transformers [48]. +ov: drafting overlaps verification (§4). §7.3 checks both reimplementations.

**SD+Offload+ov** also overlaps drafting with verification (§4). SD+Offload shares our engine, drafters, and memory cap, so the comparison isolates where the offloaded KV is attended. It also runs close to the hardware limit: in a traced A100 run (128K, _𝛾_ =16), its copies keep PCIe 99% busy during verification, and every layer finishes within 3% of the time needed just to copy its KV at the 26.6 GB/s our engine achieves. No design that moves the whole offloaded cache every round can be much faster on this hardware. **Plain offloading** decodes without speculation and copies the cache for every token. **TriForce** runs unmodified from its official code, which supports only Llama-2-based models, on its own model; §7.3 describes our reimplementations of TriForce and SpecStream. **Full-KV** keeps the whole cache on the GPU without the cap and serves as an upper bound. We also tried EAGLE-3 [26] with public drafters in SGLang [58] and vLLM [19], but at 128K it commits only 1.08–1.24 tokens per round for Llama-3.1-8B and Qwen3-8B and is slower than plain autoregressive decoding, consistent with the low long-context acceptance reported by OWL [20]. We therefore use MagicDec’s long-context drafters.

**Tuning.** Every system gets its best configuration. For each system and drafter, we sweep the draft length over one shared grid, _𝛾_ ∈{1 _,_ 2 _,_ 4 _,_ 8 _,_ 16 _,_ 32 _,_ 48 _,_ 64}, stop once throughput falls, and keep the drafter and _𝛾_ with the highest mean throughput over prompts. Overlapped variants are tuned the same way. Every selected optimum of SD+Offload, CPU-only, and SplitVerify lies inside its sweep. TriForce and our reimplementation of it use their own grids (both choose _𝛾_ =24), and the reimplementation’s retrieval budget is limited by the memory cap (§7.3). Full-KV on the H100 server was run only at _𝛾_ =8.

**Statistics.** Comparisons are paired: on each prompt, we divide one system’s speed by the other’s, and we report the geometric mean of these ratios with a 95% _𝑡_ -interval and the number of prompts won. SplitVerify and CPU-only results are the mean of three runs; the ablations, LongBench-v2, and TriForce’s own setting (Table 7) use one run. The Qwen3-32B and A100 LongBench-v2 results use a version of the guard without the overhead term _𝑜ℎ_ , which changes round time by only 0.1% (§7.7).

**Metric.** We report decode throughput, as in the released code of TriForce and MagicDec [38, 42]: generated tokens divided by the total time of all decoding rounds. It excludes prefill and per-request setup (building the drafter’s cache, capturing CUDA graphs, and one warm-up round). At 128K, setup takes a median of 4.3 s per request on the A100 server and 10.4 s on the H100 server, and 21–25 s more with TriForce’s two-level drafter. Including these costs shrinks the gain: on the H100 server, SplitVerify’s 1.87× decode speedup at 128K with all cores and overlap becomes 1.42× [1.26, 1.59] over the whole generation call and 1.14× [1.08, 1.21] once the 34 s prefill is added.

|Server|_𝐶_|Context|SplitVerify vs. SD+Offload (no overlap)|SplitVerify vs. SD+Offload (+ov)|CPU-only vs. SD+Offload (no overlap)|SplitVerify vs. CPU-only (no overlap)|SplitVerify vs. CPU-only (+ov)|
|---|---|---|---|---|---|---|---|
|A100|24|32K|1.19|1.19|0.97<sup>◦</sup>|1.22|1.10|
|A100|24|64K|1.10<sup>◦</sup>|1.17<sup>◦</sup>|0.74|1.48|1.44|
|A100|24|128K|1.41|1.53|0.96<sup>◦</sup>|1.47|1.49|
|A100|96|32K|1.68|1.62|1.72|0.98<sup>◦</sup>|0.99<sup>◦</sup>|
|A100|96|64K|1.52|1.56|1.52|0.99<sup>◦</sup>|0.97<sup>◦</sup>|
|A100|96|128K|2.19|2.50|2.19|1.00<sup>◦</sup>|1.00<sup>◦</sup>|
|H100|16|128K|1.07<sup>◦</sup>|1.14<sup>◦</sup>|0.55|1.94|2.09|
|H100|64|128K|1.65|1.87|1.48|1.12|1.14|

Table 4: Paired speedups on Llama-3.1-8B (PG-19, 23.8 GiB GPU memory cap), each system at its best drafter and _𝛾_ . Each entry is the first system’s speed divided by the second’s; _𝐶_ is the number of host cores. Geometric mean over 9–10 prompts (SplitVerify and CPU-only: mean of three runs);<sup>◦</sup> : 95% CI includes 1. _+ov_ : both systems overlap drafting with verification.

|System|A100 server|H100 server|
|---|---|---|
|Plain offloading (HF<sup>‡</sup> / ours)|1.17 / 1.57|—|
|SD+Offload|11.89 (16)|21.04 (16)|
|SD+Offload+ov|12.19 (32)|21.80 (16)|
|CPU-only, all cores|24.96 (2)|29.36 (4)|
|SplitVerify, host share|16.29 (8)|22.22 (16)|
|SplitVerify+ov, host share|17.47 (8)|24.42 (16)|
|SplitVerify, all cores|24.92 (2)|33.27 (8)|
|SplitVerify+ov, all cores|**28.68** (8)|**38.72** (4)|
|Full-KV (uncapped)|88.0|92.7|

Table 5: Decode speed on Llama-3.1-8B at 128K (tokens/s, mean over 9 prompts; best _𝛾_ in parentheses). Full-KV does not fit the 23.8 GiB cap. Plain offloading: 5 prompts, timed over 64 generated tokens.<sup>‡</sup> Hugging Face’s offloaded cache, run without the cap.

### 7.2 Main results

**Llama-3.1-8B** (Tables 4 and 5). With all cores, SplitVerify is up to 2.50× faster than SD+Offload. At 128K with overlap it reaches 28.7 tokens/s against 12.2 tokens/s on the A100 server and 38.7 against 21.8 on the H100 server, winning on every prompt. Most of this gain comes from verifying on the CPU: with all cores, CPU-only is as fast as SplitVerify on the A100 server, and SplitVerify is only 1.12–1.14× faster than it on the H100 server. With one GPU’s share of cores, the result changes. CPU-only is then up to 1.81× _slower_ than streaming, while SplitVerify shifts work to PCIe. It is up to 1.53× faster than SD+Offload on the A100 server and level with it on the H100 server (1.07–1.14×, not significant).

**Why the split adds little with all cores.** On the A100 server with 96 cores, the non-overlapped configuration uses _𝛾_ =2, where CPU attention takes about 2 ms per layer against about 20 ms to stream. An ideal split would save under 10% (0.2 ms), less than the fixed cost of a streamed part, so the guard keeps essentially every token on the CPU. The overlapped configuration uses _𝛾_ =8, where CPU attention takes 5.5 ms. Splitting then pays off, and SplitVerify streams 22% of the tokens over PCIe; on the H100 server it streams 23–32%.

**Why the gain is smaller on the H100 server.** Gen5 PCIe doubles streaming bandwidth, which favors streaming (§5). With 16 cores, the CPU is slower than Gen5 streaming beyond _𝛾_ ≈3 (Figure 2), so the two systems end up close. The servers also differ in core count, CPU generation, NUMA layout, and GPU, so this is not a controlled comparison of PCIe generations.

**Overlap and plain offloading.** Overlapping drafting with verification gains 3–16% at 128K (Table 5). It helps SD+Offload least (3–4%), because early drafts are useful only when the whole previous draft is accepted, which is rare at the long drafts streaming prefers. Compared with plain offloading in our engine, SplitVerify+ov is 19.3× [13.7, 27.2] faster (A100 server, 128K, 5 prompts).

Figure 4: SplitVerify’s advantage carries over to LongBench-v2 and is largest on long inputs with all cores. Speedup over SD+Offload (Llama-3.1-8B, chain-of-thought answers; short: 24–32K-token inputs, long: 96–120K), with 95% CIs.

**Larger models.** On Qwen3-32B with all cores, SplitVerify is 1.54× [1.37, 1.73] faster than SD+Offload, and 1.62× [1.38, 1.90] with overlap (13.9 against 8.8 tokens/s), winning on every prompt. With 16 cores, the two are level (1.04× and 1.15×, not significant). The gain is smaller than for Llama-3.1-8B (1.65–1.87×), as §5 predicts for _𝐺_ = 8: each KV byte meets twice as many query rows, so the CPU runs out of compute at about half the draft length. On Llama-3.1-70B, also with _𝐺_ = 8, SplitVerify is 1.70× [1.50, 1.93] faster than SD+Offload with all 64 cores (10.2 against 6.2 tokens/s) and 1.33× [1.12, 1.56] with 32 cores. With both GPUs copying at once, host-to-device bandwidth is about 35.6 GB/s per GPU, and SD+Offload keeps its copy engine 99% busy. With 32 cores, CPU-only reaches only 0.87× the speed of streaming, and SplitVerify is 1.52× faster than it. vLLM [19] cannot serve this model at 128K on the same two GPUs; it limits the context to 28,928 tokens.

**Batches.** We also run 4 or 8 requests per GPU (A100 server, 128K, each system re-tuned). Batching does not raise total throughput for offloaded systems, because each request brings its own cache, so a larger batch moves proportionally more bytes. The total throughput of SD+Offload drops as the batch grows, while that of SplitVerify stays about the same, so its lead grows from 2.40× at one request to 2.87× at eight with all cores, and from 1.43× to 1.62× with 24.

**A second workload.** LongBench-v2 tests on real questions with chain-of-thought answers of variable length (about 470–510 tokens on average), rather than fixed-length book continuations. The PG-19 results carry over (Figure 4). On the A100 server with 96 cores, SplitVerify is 2.06× [1.47, 2.90] faster than SD+Offload on 96–120K-token inputs, and 2.12× [1.86, 2.41] with overlap (35.5 against 17.0 tokens/s, winning on every question). On 24–32K-token inputs, it is 1.49–1.62× faster. With 24 cores it is 1.39–1.44× faster on long inputs and 1.11× on short ones, all significant. On the H100 server, SplitVerify is 1.32–1.73× faster with 64 cores. With 16 cores, it is 1.13–1.14× faster on long inputs and level with SD+Offload on short inputs (0.92–1.02×, not significant), where SD+Offload uses the faster small drafter.

|System|_𝐶_|tok/s|vs. SD+Offload|
|---|---|---|---|
|Plain offload.|–|1.57|0.14× [0.11, 0.18]|
|SD+Offload|–|11.89|—|
|SD+Offload+ov|–|12.17|0.98×<sup>◦</sup> [0.85, 1.13]|
|SpecStream (ours)|–|11.44|0.89×<sup>◦</sup> [0.70, 1.12]|
|TriForce (ours)|–|14.95|1.20×<sup>◦</sup> [0.87, 1.65]|
|CPU-only|24|10.88|0.95×<sup>◦</sup> [0.78, 1.17]|
|CPU-only+ov|24|11.50|1.01×<sup>◦</sup> [0.83, 1.21]|
|SplitVerify|24|15.75|1.36× [1.22, 1.52]|
|SplitVerify+ov|24|17.14|**1.48**× [1.31, 1.68]|
|CPU-only|96|24.25|2.13× [1.73, 2.62]|
|CPU-only+ov|96|27.06|2.37× [1.96, 2.87]|
|SplitVerify|96|23.96|2.10× [1.71, 2.59]|
|SplitVerify+ov|96|26.63|2.25× [2.00, 2.54]|
|Full-KV (uncapped)|–|87.23|7.62× [6.28, 9.26]|

Table 6: All exact systems in one run: Llama-3.1-8B, PG-19 128K, A100 server, 23.8 GiB cap except Full-KV. Mean tokens/s and paired speedup over SD+Offload (95% CI);<sup>◦</sup> : CI includes 1. _𝐶_ : host cores; systems marked – do not attend on the host.

### 7.3 Comparison with other systems

**All systems in one run.** In other sections, we compare SplitVerify against other systems one by one. To see all exact systems side by side, we ran them in one session on the A100 server (Llama-3.1-8B, 128K, the same nine PG-19 prompts). Each system keeps the configuration selected earlier; nothing was re-tuned.

With 24 cores, SplitVerify+ov has the highest speed (Table 6): 1.48× that of SD+Offload and 1.67× that of SpecStream (ours), but its lead over TriForce (ours) is not significant (1.23× [0.92, 1.65]). With 96 cores, SplitVerify is 2.10× faster than SD+Offload, 2.37× faster than SpecStream (ours) and 1.75× faster than TriForce (ours), winning on every prompt, and CPU-only is about as fast (SplitVerify 0.99× [0.98, 1.00]). SpecStream (ours) is level with SD+Offload at batch size 1, for reasons we give below. Here each system uses its own drafting overlap, so SplitVerify does not use SpecStream’s co-drafting as in Table 8. The rest of this subsection covers TriForce’s official code and our two reimplementations.

**TriForce in its own setting** (Table 7). On TriForce’s own model and code, LWM-Text-Chat-128K on the A100 server, SplitVerify is 1.92× faster than TriForce with 24 cores and 4.30× with 96, winning on every prompt. To give TriForce its best, we tuned it on two held-out prompts over eight configurations of draft length and retrieval budget around its published ones. The best, _𝛾_ = 24 with a budget of 8192 tokens, lies inside the range we tried. The next larger budget, 12,288 tokens, needs 25.3 GiB, more than the 23.8 GiB cap our systems run under. Our systems’ _𝛾_ was chosen on twelve other prompts. TriForce’s code supports only sampling, so we run it at temperature 10<sup>−37</sup> , which is effectively greedy.

|System|tok/s|vs. TriForce|
|---|---|---|
|Autoregressive, offloaded<sup>†</sup>|0.40|—|
|TriForce|3.46|—|
|SD+Offload|3.02|0.85× [0.74, 0.98]|
|CPU-only, 24 cores|5.62|1.74× [1.33, 2.27]|
|SplitVerify, 24 cores|6.49|**1.92**× [1.59, 2.31]|
|CPU-only, 96 cores|13.95|**4.30**× [3.37, 5.50]|
|SplitVerify, 96 cores|13.94|**4.30**× [3.37, 5.49]|

Table 7: TriForce’s own setting: LWM-Text-Chat-128K on the A100 server. Mean tokens/s and paired speedup over TriForce on six test prompts (95% CI); each system’s configuration was chosen on other prompts.<sup>†</sup> TriForce’s offloaded autoregressive decoding (default sampling), two prompts.

TriForce’s drafter is better than ours on this model: it commits 10.4 tokens per round against 9.4, with half the draft length, which makes TriForce 1.17× faster than SD+Offload. SplitVerify nevertheless wins by a wide margin, because LWM has no GQA ( _𝐺_ = 1). Its cache is 4× larger per token, making streaming 4× slower, and each byte meets 4× fewer query rows, so CPU attention stays memory-bound for longer drafts. With 96 cores, the guard keeps every offloaded token on the CPU, and SplitVerify is as fast as CPU-only (1.00×): here the advantage over TriForce comes entirely from verifying on the CPU. With 24 cores the split matters. SplitVerify attends 65% of the offloaded tokens on the CPU and is 1.11× [0.93, 1.32] faster than CPU-only and 2.25× [1.90, 2.67] faster than SD+Offload. Some setup differences favor TriForce: it runs in fp16 rather than bf16, counts the tokens its last round produces beyond 256, runs without our memory cap (peak 23.3 against 21.3 GiB) and may use all 96 cores (48 OpenMP threads).

**TriForce’s algorithm on Llama-3.1-8B.** To compare beyond TriForce’s own model, whose official code supports only Llama-2-based models, we reimplemented its algorithm in our engine. A small model with a StreamingLLM cache drafts for the target model, which in turn drafts from a retrieval cache of chunks chosen by TriForce’s scoring rule, and the full cache is verified by streaming. On LWM with the official configuration ( _𝛾_ = 24, budget 8192), our reimplementation commits 1.07× [0.92, 1.25] as many tokens per round and runs 1.13× [0.95, 1.33] as fast as the official code over eight prompts; neither difference is significant. TriForce’s timer does not wait for queued GPU work, whereas ours does. On Llama-3.1-8B at 128K we use Llama-3.2-1B as the small model and tune the draft length and retrieval budget on held-out prompts, growing the budget until the next step no longer fits our memory cap (best: _𝛾_ = 24, 24,576 tokens). The reimplementation reaches 15.0 tokens/s, 1.20× [0.87, 1.65] the speed of SD+Offload. SplitVerify with the settings of Table 4 is 1.82× [1.28, 2.59] faster than it with 96 cores, winning on every prompt, while with 24 cores the difference (1.18× [0.86, 1.62]) is not significant. Given TriForce’s drafter, SplitVerify is 2.00× [1.48, 2.70] faster than TriForce’s algorithm with 96 cores and 1.34× [1.01, 1.77] faster with 24.

|Context|SpecStream (ours) tok/s|SpecStream (ours) vs. SD+Offload+ov|SplitVerify vs. SpecStream 24 cores|SplitVerify vs. SpecStream 96 cores|
|---|---|---|---|---|
|32K|37.7|1.02<sup>◦</sup>|1.08<sup>◦</sup>|1.51|
|64K|27.7|0.89<sup>◦</sup>|1.28|1.59|
|128K|11.5|0.91<sup>◦</sup>|**1.71**|**2.49**|

Table 8: SpecStream (our reimplementation) at batch size 1 (A100 server, Llama-3.1-8B). SpecStream (ours) and SplitVerify both use SpecStream’s co-drafting scheduler; SD+Offload+ov uses our original drafting overlap; co-drafting is 0–4% faster for it (not significant). Speedups are paired;<sup>◦</sup> : 95% CI includes 1.

**SpecStream.** The concurrent SpecStream [24] is also exact. We found no code release linked from its paper and reimplemented it in our engine. For details the paper leaves open, we followed a public SGLang codebase that implements its design [23]. SpecStream streams the offloaded cache in 2048-token chunks (four per transfer, two staging buffers, prefetching into the next layer) and attends each chunk as it arrives, merging partial results in fp32. A cost-based controller picks the draft length per round from {2 _,_ 4 _,_ 6 _,_ 8}. While verification waits for transfers, the drafter generates one token at a time, taking a step only if it fits in the remaining wait. We give the same co-drafting scheduler to SplitVerify and SD+Offload.

The reimplementation passes the same exactness gate as every other system (§7.4) and reproduces the direction of each ablation in SpecStream’s paper at 16K. Chunked streaming is 3.8× faster than restoring the whole layer before attention, prefetching adds 4%, the width controller matches a fixed width, and co-drafting adds 21%. Not all of the 3.8× comes from early attention, because the slower path also concatenates history on the CPU and copies it in one blocking transfer. Two aspects could not be matched. SpecStream confines the drafter to a subset of GPU compute units through a driver hook that our driver does not support, so our drafter runs on a low-priority stream instead. We also run one request on one GPU rather than batched requests with tensor parallelism.

|System|64K|128K|
|---|---|---|
|Full-KV (exact)|91.6|83.9|
|SplitVerify (exact)|91.6|83.9|
|SnapKV 4K (lossy)|85.6|70.4|
|SnapKV 2K (lossy)|80.4|63.8|

Table 9: RULER accuracy (%, average of 11 tasks, Llama-3.1-8B). SplitVerify matches Full-KV; decoding from a compressed cache does not.

Our results evaluate SpecStream’s design at batch size 1 and do not reproduce its batched results.

SpecStream’s controller is limited to _𝛾_ ≤ 8, while streaming prefers 16–32, and a fixed _𝛾_ from our grid was always faster (11.5 against 7.7 tokens/s at 128K); we report the faster. Even so, SpecStream (ours) is no faster than SD+Offload+ov at any context (0.89–1.02×, not significant; Table 8). This is expected at batch size 1: SD+Offload already keeps PCIe 99% busy, so starting attention earlier on each chunk cannot move bytes faster. SplitVerify instead removes bytes from the link. With the same co-drafting it is 2.49× [1.73, 3.59] faster than SpecStream (ours) at 128K with 96 cores and 1.71× [1.26, 2.32] with 24, on every prompt. Co-drafting is 0–4% faster than our original overlap for SD+Offload (not significant) and 0.90–1.01× as fast for SplitVerify, whose shorter rounds leave less time to hide drafting.

### 7.4 Exactness and accuracy

SplitVerify computes full attention, but like any change of attention kernel, it adds numbers in a different order and so can round differently. In all 153 places where an exact system (SD+Offload, SplitVerify or CPU-only; PG-19 at 64K and 128K) first departs from full-KV decoding, the top two tokens are at most 0.15 logits apart. Because SplitVerify’s split depends on timing, its output can also vary between runs: on the A100 server without overlap, all three runs gave the same 256-token output on only 20–56% of prompts, whereas CPU-only always did.

**Logit accuracy.** We test whether SplitVerify’s numerical error is larger than that of other exact kernels. We feed every system the same tokens and compare its logits at each position with a reference computed entirely in fp32. As a yardstick we use nine exact bf16 runs: three attention kernels (FlashInfer, PyTorch SDPA and an fp32-math kernel), each verifying 1, 9 or 33 positions at a time. A configuration passes if it meets the tolerance for each of four measures relative to these kernels: top-1 agreement with fp32, the size of the logit error, whether the error grows with position or split, and the number of outlier positions.

SplitVerify with fixed splits and CPU-only pass at both core budgets for Llama-3.1-8B and Qwen3-8B at 32K and 128K, and for Qwen3-32B at 32K. The online split passes for Llama-3.1-8B at 128K, and all five tested configurations pass for Llama-3.1-70B with tensor parallelism at 32K. On LWM, we can test only 32K, the longest context whose fp32 reference fits on the GPU. We tested CPU-only verification and fixed splits at that length. One fixed split fails only the outlier measure, with one position in 768 (96 cores, _𝑥_ / _𝑁_ = 0.25). With fp32 partials it has none, so the outlier comes from rounding partial results to bf16 before the merge (§4). Our engine itself agrees with Hugging Face Transformers [48] on the top token at 255 of 256 positions; the exception is the most nearly tied one (0.09 logits).

Figure 5: Time per generated token at 128K on the A100 server (Llama-3.1-8B, each system at its best _𝛾_ ). Splitting cuts verification time when cores are few; with all cores, SplitVerify keeps every token on the CPU.

**Task accuracy.** Table 9 reports RULER on the 11 tasks used by ShadowKV [43], scored with RULER’s own metrics (96 samples per task at 64K, and 16 at 128K to bound run time). SplitVerify matches Full-KV: its outputs are token-identical on 98% of samples, and the rest diverge at near-ties. Decoding directly from a SnapKV cache of the drafter’s size (2K) or twice that loses 6–20 points on average and up to 94 on a single task ( `niah_single_3` at 128K falls from 100 to 6.25). The self-speculative drafter works from such a cache, so exact verification over the whole cache is what preserves accuracy.

### 7.5 Where the time goes

Figure 5 breaks down the A100 result at 128K. SD+Offload spends 70.0 ms per generated token on verification, because each round streams the whole offloaded cache (about 20 ms per layer), and its best _𝛾_ = 16 spreads that over only 9.6 tokens per round. With 24 cores, CPU-only verification is slower still at 80.5 ms, but splitting brings it down to 48.0 ms. With 96 cores, SplitVerify keeps all tokens on the CPU and verifies in 31.2 ms. Since CPU verification cost grows with _𝛾_ , SplitVerify prefers short drafts ( _𝛾_ = 8 with 24 cores and 2 with 96), which waste fewer drafted tokens, so drafting costs 14.9 and 8.4 ms per token against 21.7 ms for SD+Offload.

### 7.6 How many host cores are needed?

Figure 6 varies the host cores given to one GPU on the H100 server from 8, half of one GPU’s share, to all 64. Streaming does not use host cores, so its speed does not change. CPU-only grows steadily from 5.2 to 29.4 tokens/s and overtakes streaming only between 32 and 64 cores. SplitVerify with overlap is level with streaming at 8 and 16 cores (1.06× and 1.14×) and clearly faster at 32 and 64 (1.46× [1.27, 1.68] and 1.87× [1.56, 2.25]). Without overlap, SplitVerify is 3.9× faster than CPU-only at 8 cores, because it moves work to PCIe.

Figure 6: Decode speed as the host cores given to one GPU vary (H100 server, Llama-3.1-8B, 128K, best _𝛾_ per point; SD+Offload at its best _𝛾_ =16 throughout). The vertical dotted line marks one GPU’s share (16 cores). SplitVerify matches streaming with few cores and pulls ahead with more.

**CPU cost.** The speedup is paid for in host CPU time. In the same runs, SplitVerify+ov occupied 0.29 core-seconds per generated token at 8 cores and 1.68 at 64, against 0.05 for streaming, measured as process CPU time over the decoding rounds. Worker threads stay busy for the whole decode, so this is CPU time occupied rather than the minimum needed. SplitVerify is therefore best suited to hosts whose cores are otherwise idle.

**Four requests at once.** The results so far run one request while the other GPUs are idle. To test contention, we ran four 128K requests at once on the A100 server, one per GPU, each confined to its own NUMA node’s 24 cores (streaming too), and ran the whole schedule twice. Shared host memory slows CPU attention: CPU-only loses 21% of its isolated speed and SplitVerify 13%, while streaming is unaffected. SplitVerify still beats streaming by 1.23× [1.10, 1.38] (1.39× with overlap), and the four GPUs together decode 57.0 tokens/s against 47.6. Its lead over CPU-only grows from 1.47× in isolation to 1.62× [1.46, 1.80], because it moves more work to PCIe as the CPU slows.

### 7.7 Ablations

Figure 7 removes one component at a time. Because acceptance varies between runs, we compare wall time per round, paired over prompts, rather than throughput. Core reservation matters most: without it, rounds take 40% longer, longer even than with CPU-only. The online split beats every fixed split we tried: its rounds are 1.5% faster than with the best fixed split in hindsight (CPU fraction 0.7), and 3% and 8.5% faster than with fractions 0.6 and 0.8. Online correction, the guard and the overhead term _𝑜ℎ_ each change round time by less than 1% on this dedicated host, and fp32 partials add 0.5%.

Figure 7: Removing one component at a time (H100 server, Llama-3.1-8B, 128K, 64 cores, _𝛾_ =8 for every bar, no overlap, one run). Bars show wall time per round relative to the default, geometric mean over prompts; lower is better.

### 7.8 Accuracy of the cost model

What matters for speed is the split the model picks, not the precision of its time estimates. We froze the calibration and measured per-layer time at four splits in 16 settings on the A100 server spanning _𝛾_ ∈{2 _,_ 4 _,_ 8 _,_ 16}, 32K and 128K, and both core budgets. In all 16, the split the model chooses is within 10% of the fastest split measured, and within 1% in 12. Streaming time is predicted within 0.3%. CPU and split times are slightly under-predicted, by a fixed cost per layer (median 0.3–0.5 ms) that does not grow with the number of tokens and that the guard’s overhead term _𝑜ℎ_ accounts for (§4).

## 8 Related Work

**Speculative decoding for long contexts.** TriForce [42] drafts hierarchically from a retrieval-based partial cache and a small model. MagicDec [38] shows that speculation pays at long context and drafts from StreamingLLM or SnapKV caches. LongSpec [51] and OWL [20] train drafters for long contexts, QuantSpec [46] drafts from a quantized cache, and SparseSpec [57] drafts with sparse attention for long reasoning outputs while keeping part of the cache in host memory. SplitVerify is orthogonal to the drafter and changes where verification attends an offloaded cache. The concurrent SpecStream [24] starts verification attention on each chunk of the host-resident cache as it arrives and overlaps drafting with it, targeting batched serving. SplitVerify is complementary: it computes part of verification on the host instead of moving it, and its streamed part could adopt SpecStream’s chunked streaming (§7.3). Also concurrent, Adaptive DHiSparse [2] combines speculative decoding with a host-memory KV hierarchy from which selected rows are fetched. SpecExec [44] and Sequoia [6] use speculation to amortize offloaded _weights_ .

**KV offloading and sparse attention.** FlexGen [40] schedules offloaded tensors for throughput-oriented batch inference. InfiniGen [21], ShadowKV [43], Quest [45], RetrievalAttention [28], and MagicPIG [7] attend to a selected or sampled subset of the cache, which is fast but approximate; Table 9 shows how much accuracy a compressed cache can lose. LMCache [32] and HiCache [39] use host memory to reuse prefixes across requests.

**CPUs in LLM inference.** NEO [17] runs decoding attention on the local host CPU and FastDecode [15] on CPUs across several nodes, both to free GPU memory for larger batches. APEX [12] schedules such hybrid execution, and FlexGen [40] and MoE-Lightning [4] can also attend on the CPU. All of these target ordinary decoding, with one new query position per request and step. HGCA [10, 11] attends to recent tokens on the GPU and to selected salient tokens on the CPU and merges the two parts with the log-sum-exp identity, and ScoutAttention [56] keeps critical blocks on the GPU while attending further selected blocks on the CPU. Because their CPU side attends only a selected subset, these hybrids are approximate. HybridGen [27] also divides attention between CPU and GPU, on hosts with CXL-expanded memory, without speculation. Dovetail [55] runs the draft model on the GPU and the target model on the CPU. DirectKV [33] lets GPU kernels read host-resident KV directly over the NVLink-C2C link of Grace Hopper systems, and ECHO [29] prefetches offloaded KV losslessly for models with native sparse attention, whereas we target PCIe-attached GPUs and dense attention. Fiddler [18], KTransformers [5], and llama.cpp [13] split layers or experts between CPU and GPU, and PowerInfer [41] splits neurons. Unlike all of these, SplitVerify attends the _whole_ offloaded cache exactly during speculative verification and divides each layer’s attention between host cores and PCIe according to a cost model.

## 9 Limitations and Conclusion

**Limitations.** SplitVerify targets long-context requests at small batch sizes (we test up to eight per GPU) and relies on host cores that would otherwise be idle. Keeping a second, NUMA-sharded copy of the cache doubles its host memory footprint (16 GiB extra for Llama-3.1-8B at 128K). Our speedups are for decoding; once setup and prefill are included, the gain on a single 128K request falls to 1.14× on the H100 server. Faster interconnects (PCIe Gen6, CPU–GPU links such as NVLink-C2C) and larger GQA factors shrink the advantage, while CPUs with matrix units (AMX), which our hosts lack, should grow it. With all host cores, verifying on the CPU alone is as fast as SplitVerify on the A100 server and at most 12% slower for Llama-3.1-8B on the H100 server (14% for Llama-3.1-70B), so the split pays off mainly when cores are scarce or shared. Finally, online splitting is not bit-reproducible across runs, although a fixed-split mode is.

**Conclusion.** When the KV cache lives in host memory, speculative verification can attend part of it in place, because checking many drafted tokens at once makes CPU attention efficient. SplitVerify splits each layer’s verification attention between host cores and PCIe streaming, merges the parts exactly and chooses the split with a simple cost model. It therefore follows whichever path is faster on a given host and is faster than both when they take similar time. At 128K it decodes up to 2.5× faster than exact streaming and 4.3× faster than TriForce on its own model, with full-KV accuracy.

## References

- [1] Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. In _Conference on Empirical Methods in Natural Language Processing (EMNLP)_ , 2023.

- [2] Naji Alazhar and Wassel Alazhar. Adaptive DHiSparse: Speculative Decoding over a Load-Adaptive KV Hierarchy. _arXiv preprint arXiv:2610.13708_ , 2026.

- [3] Yushi Bai, Shangqing Tu, Jiajie Zhang, Hao Peng, Xiaozhi Wang, Xin Lv, Shulin Cao, Jiazheng Xu, Lei Hou, Yuxiao Dong, Jie Tang, and Juanzi Li. LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks. In _Annual Meeting of the Association for Computational Linguistics (ACL)_ , 2025.

- [4] Shiyi Cao, Shu Liu, Tyler Griggs, Peter Schafhalter, Xiaoxuan Liu, Ying Sheng, Joseph E. Gonzalez, Matei Zaharia, and Ion Stoica. MoE-Lightning: High-Throughput MoE Inference on Memory-constrained GPUs. In _ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)_ , 2025.

- [5] Hongtao Chen, Weiyu Xie, Boxin Zhang, Jingqi Tang, Jiahao Wang, Jianwei Dong, Shaoyuan Chen, Ziwei Yuan, Chen Lin, Chengyu Qiu, Yuening Zhu, Qingliang Ou, Jiaqi Liao, Xianglin Chen, Zhiyuan Ai, Yongwei Wu, and Mingxing Zhang. KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models. In _ACM Symposium on Operating Systems Principles (SOSP)_ , 2025.

- [6] Zhuoming Chen, Avner May, Ruslan Svirschevski, Yuhsun Huang, Max Ryabinin, Zhihao Jia, and Beidi Chen. Sequoia: Scalable and Robust Speculative Decoding. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2024.

- [7] Zhuoming Chen, Ranajoy Sadhukhan, Zihao Ye, Yang Zhou, Jianyu Zhang, Niklas Nolte, Yuandong Tian, Matthijs Douze, Léon Bottou, Zhihao Jia, and Beidi Chen. MagicPIG: LSH Sampling for Efficient LLM Generation. In _International Conference on Learning Representations (ICLR)_ , 2025.

- [8] Tri Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. In _International Conference on Learning Representations (ICLR)_ , 2024.

- [9] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2022.

- [10] Weishu Deng, Yujie Yang, Peiran Du, Lingfeng Xiang, Zhen Lin, Chen Zhong, Song Jiang, Hui Lu, and Jia Rao. HGCA: Hybrid GPU-CPU Attention for Long Context LLM Inference. _arXiv preprint arXiv:2507.03153_ , 2025.

- [11] Weishu Deng, Yujie Yang, Peiran Du, Lingfeng Xiang, Zhen Lin, Chen Zhong, Faraz Ahmed, Lianjie Cao, Puneet Sharma, Song Jiang, Hui Lu, and Jia Rao. Scaling Attention Beyond GPUs for LLM Inference. In _International Symposium on High-Performance Parallel and Distributed Computing (HPDC)_ , 2026.

- [12] Jiakun Fan, Yanglin Zhang, Xiangchen Li, and Dimitrios S. Nikolopoulos. APEX: Asynchronous Parallel CPU-GPU Execution for Online LLM Inference on Constrained GPUs. In _IEEE International Parallel and Distributed Processing Symposium (IPDPS)_ , 2026.

- [13] Georgi Gerganov et al. llama.cpp. `https://github.com/ggml-org/llama.cpp` , 2026.

- [14] Aaron Grattafiori, Abhimanyu Dubey, et al. The Llama 3 Herd of Models. _arXiv preprint arXiv:2407.21783_ , 2024.

- [15] Jiaao He and Jidong Zhai. FastDecode: High-Throughput GPU-Efficient LLM Serving using Heterogeneous Pipelines. _arXiv preprint arXiv:2403.11421_ , 2024.

- [16] Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, and Boris Ginsburg. RULER: What’s the Real Context Size of Your Long-Context Language Models? In _Conference on Language Modeling (COLM)_ , 2024.

- [17] Xuanlin Jiang, Yang Zhou, Shiyi Cao, Ion Stoica, and Minlan Yu. NEO: Saving GPU Memory Crisis with CPU Offloading for Online LLM Inference. In _Conference on Machine Learning and Systems (MLSys)_ , 2025.

- [18] Keisuke Kamahori, Tian Tang, Yile Gu, Kan Zhu, and Baris Kasikci. Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models. In _International Conference on Learning Representations (ICLR)_ , 2025.

- [19] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient Memory Management for Large Language Model Serving with PagedAttention. In _ACM Symposium on Operating Systems Principles (SOSP)_ , 2023.

- [20] Jaeseong Lee, Seung-won Hwang, Aurick Qiao, Gabriele Oliaro, Ye Wang, and Samyam Rajbhandari. OWL: Overcoming Window Length-Dependence in Speculative Decoding for Long-Context Inputs. _arXiv preprint arXiv:2510.07535_ , 2025.

- [21] Wonbeom Lee, Jungi Lee, Junghwan Seo, and Jaewoong Sim. InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management. In _USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , 2024.

- [22] Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast Inference from Transformers via Speculative Decoding. In _International Conference on Machine Learning (ICML)_ , 2023.

- [23] LfLab-AI. SpecStream (SGLang fork). `https://github.com/LfLab-AI/SpecStream` , commit e0b82d5, 2026.

- [24] Fei Li, Song Liu, Shiqiang Nie, Jinyu Wang, and Weiguo Wu. Resource-Efficient Speculative Decoding for Long-Context LLM Serving. _arXiv preprint arXiv:2609.33184_ , 2026.

- [25] Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, and Deming Chen. SnapKV: LLM Knows What You are Looking for Before Generation. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2024.

- [26] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2025.

- [27] Mao Lin, Xi Wang, Guilherme Cox, Dong Li, and Hyeran Jeon. HybridGen: Efficient LLM Generative Inference via CPU-GPU Hybrid Computing. _arXiv preprint arXiv:2604.18529_ , 2026.

- [28] Di Liu, Meng Chen, Baotong Lu, Huiqiang Jiang, Zhenhua Han, Qianxi Zhang, Qi Chen, Chengruidong Zhang, Bailu Ding, Kai Zhang, Chen Chen, Fan Yang, Yuqing Yang, and Lili Qiu. RetrievalAttention: Accelerating Long-Context LLM Inference via Vector Retrieval. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2025.

- [29] Guangda Liu, Wenhao Chen, Chengwei Li, Zhenyu Ning, Jing Lin, Yiwu Yao, Quan Chen, Shixuan Sun, Jieru Zhao, and Minyi Guo. ECHO: Efficient KV Cache Offloading with Lossless Prefetching for Serving Native Sparse Attention LLMs. In _USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , 2026.

- [30] Hao Liu, Wilson Yan, Matei Zaharia, and Pieter Abbeel. World Model on Million-Length Video and Language with Blockwise RingAttention. In _International Conference on Learning Representations (ICLR)_ , 2025.

- [31] Tianyu Liu, Yun Li, Qitan Lv, Kai Liu, Jianchen Zhu, Winston Hu, and Xiao Sun. PEARL: Parallel Speculative Decoding with Adaptive Draft Length. In _International Conference on Learning Representations (ICLR)_ , 2025.

- [32] Yuhan Liu, Yihua Cheng, Jiayi Yao, Yuwei An, Xiaokun Chen, Shaoting Feng, Yuyang Huang, Samuel Shen, Rui Zhang, Kuntai Du, and Junchen Jiang. LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference. _arXiv preprint arXiv:2510.09665_ , 2025.

- [33] Shutian Luo and Haiying Shen. No Buffer, No Bottleneck: Efficient Zero-Copy KV Cache Offloading for Long-Context LLMs. In _USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , 2026.

- [34] Meta AI. Llama 3.2: Revolutionizing Edge AI and Vision with Open, Customizable Models. `https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/` , 2024.

- [35] Maxim Milakov and Natalia Gimelshein. Online normalizer calculation for softmax. _arXiv preprint arXiv:1805.02867_ , 2018.

- [36] Bowen Peng, Jeffrey Quesnelle, Honglu Fan, and Enrico Shippole. YaRN: Efficient Context Window Extension of Large Language Models. In _International Conference on Learning Representations (ICLR)_ , 2024.

- [37] Jack W. Rae, Anna Potapenko, Siddhant M. Jayakumar, Chloe Hillier, and Timothy P. Lillicrap. Compressive Transformers for Long-Range Sequence Modelling. In _International Conference on Learning Representations (ICLR)_ , 2020.

- [38] Ranajoy Sadhukhan, Jian Chen, Zhuoming Chen, Vashisth Tiwari, Ruihang Lai, Jinyuan Shi, Ian En-Hsu Yen, Avner May, Tianqi Chen, and Beidi Chen. MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding. In _International Conference on Learning Representations (ICLR)_ , 2025.

- [39] SGLang Team. Hierarchical KV Caching (HiCache). SGLang Documentation, `https://docs.sglang.io/docs/advanced_features/hicache` , 2025.

- [40] Ying Sheng, Lianmin Zheng, Binhang Yuan, Zhuohan Li, Max Ryabinin, Beidi Chen, Percy Liang, Christopher Ré, Ion Stoica, and Ce Zhang. FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU. In _International Conference on Machine Learning (ICML)_ , 2023.

- [41] Yixin Song, Zeyu Mi, Haotong Xie, and Haibo Chen. PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU. In _ACM Symposium on Operating Systems Principles (SOSP)_ , 2024.

- [42] Hanshi Sun, Zhuoming Chen, Xinyu Yang, Yuandong Tian, and Beidi Chen. TriForce: Lossless Acceleration of Long Sequence Generation with Hierarchical Speculative Decoding. In _Conference on Language Modeling (COLM)_ , 2024.

- [43] Hanshi Sun, Li-Wen Chang, Wenlei Bao, Size Zheng, Ningxin Zheng, Xin Liu, Harry Dong, Yuejie Chi, and Beidi Chen. ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference. In _International Conference on Machine Learning (ICML)_ , 2025.

- [44] Ruslan Svirschevski, Avner May, Zhuoming Chen, Beidi Chen, Zhihao Jia, and Max Ryabinin. SpecExec: Massively Parallel Speculative Decoding for Interactive LLM Inference on Consumer Devices. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2024.

- [45] Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao, Baris Kasikci, and Song Han. Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference. In _International Conference on Machine Learning (ICML)_ , 2024.

- [46] Rishabh Tiwari, Haocheng Xi, Aditya Tomar, Coleman Hooper, Sehoon Kim, Maxwell Horton, Mahyar Najibi, Michael W. Mahoney, Kurt Keutzer, and Amir Gholami. QuantSpec: Self-Speculative Decoding with Hierarchical Quantized KV Cache. In _International Conference on Machine Learning (ICML)_ , 2025.

- [47] Samuel Williams, Andrew Waterman, and David Patterson. Roofline: An Insightful Visual Performance Model for Multicore Architectures. _Communications of the ACM_ , 52(4):65–76, 2009.

- [48] Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, Pierric Cistac, Tim Rault, Rémi Louf, Morgan Funtowicz, Joe Davison, Sam Shleifer, Patrick von Platen, Clara Ma, Yacine Jernite, Julien Plu, Canwen Xu, Teven Le Scao, Sylvain Gugger, Mariama Drame, Quentin Lhoest, and Alexander M. Rush. Transformers: State-of-the-Art Natural Language Processing. In _Conference on Empirical Methods in Natural Language Processing: System Demonstrations (EMNLP)_ , 2020.

- [49] Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis. Efficient Streaming Language Models with Attention Sinks. In _International Conference on Learning Representations (ICLR)_ , 2024.

- [50] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. Qwen3 Technical Report. _arXiv preprint arXiv:2505.09388_ , 2025.

- [51] Penghui Yang, Cunxiao Du, Fengzhuo Zhang, Haonan Wang, Tianyu Pang, Chao Du, and Bo An. LongSpec: Long-Context Lossless Speculative Decoding with Efficient Drafting and Verification. In _Annual Meeting of the Association for Computational Linguistics (ACL)_ , 2026.

- [52] Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, and Luis Ceze. FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving. In _Conference on Machine Learning and Systems (MLSys)_ , 2025.

- [53] Yikang Yue, Yuqi Xue, and Jian Huang. Vegas: Self-Speculative Decoding with Verification-Guided Sparse Attention. In _International Conference on Machine Learning (ICML)_ , 2026.

- [54] Jun Zhang, Jue Wang, Huan Li, Lidan Shou, Ke Chen, Gang Chen, and Sharad Mehrotra. Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding. In _Annual Meeting of the Association for Computational Linguistics (ACL)_ , 2024.

- [55] Libo Zhang, Zhaoning Zhang, Baizhou Xu, Rui Li, Zhiliang Tian, Songzhu Mei, and Dongsheng Li. Dovetail: A CPU/GPU Heterogeneous Speculative Decoding for LLM inference. In _Conference on Empirical Methods in Natural Language Processing (EMNLP)_ , 2025.

- [56] Qiuyang Zhang, Kai Zhou, Ding Tang, Kai Lu, Cheng Li, Zhenyu Yang, Peng Xu, and Jiguang Wan. ScoutAttention: Efficient KV Cache Offloading via Layer-Ahead CPU Pre-computation for LLM Inference. In _ACM/IEEE Design Automation Conference (DAC)_ , 2026.

- [57] Yilong Zhao, Jiaming Tang, Kan Zhu, Zihao Ye, Chi-Chih Chang, Chaofan Lin, Jongseok Park, Guangxuan Xiao, Mohamed S. Abdelfattah, Mingyu Gao, Baris Kasikci, Song Han, and Ion Stoica. Accelerating Large-Scale Reasoning Model Inference with Sparse Self-Speculative Decoding. In _Conference on Machine Learning and Systems (MLSys)_ , 2026.

- [58] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. SGLang: Efficient Execution of Structured Language Model Programs. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2024.
