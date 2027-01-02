# Practical activation sparsity for quantized LLMs on personal devices

> **Paper metadata**
>
> - **Authors:** Rongxiang Wang, Kangyuan Shu, Felix Xiaozhu Lin
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2025-11-06; revision 2026-11-20
> - **Identifier:** arXiv:2511.04477v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2511.04477v2)
> - **Ingest source:** `README/Papers/pdfs/practical-activation-sparsity-for-quantized-llms-on-personal-devices.pdf` ([PDF](https://arxiv.org/pdf/2511.04477))
> - **Source SHA-256:** `a62a26fce2f0cfc996d27307e7ad31ba7797d252bc0e495b0b4866f4e36adc25`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — E · Which operations keep useful traffic below the streaming rate?
- [AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration](./awq-activation-aware-weight-quantization-for-on-device-llm-compression.md) — Relate packed weight layout to measured small-matrix execution cost.

---

# Practical activation sparsity for quantized LLMs on personal devices

Rongxiang Wang<sup>∗</sup>
University of Virginia
Charlottesville, Virginia, USA
waq9hw@virginia.edu

Kangyuan Shu
Shopify
Bellevue, Washington, USA
kangyuan.shu@shopify.com

Felix Xiaozhu Lin
University of Virginia
Charlottesville, Virginia, USA
felixlin@virginia.edu

> ∗This work was started during an internship at Zoom.

## ABSTRACT

Large language models (LLMs) increasingly run on personal devices, where generating text is slow: producing each token requires reading all of the model’s weights from memory. Two techniques reduce this memory traffic. Quantization stores the weights in 4 to 8 bits. Activation sparsity treats near-zero activations as zero and skips the weights they multiply; prior work shows that it skips 40–50% of the weights of modern LLMs without retraining, at little loss in accuracy, also on quantized models. Yet the two do not combine in execution: a quantization format packs the weights that multiply many consecutive activations into one block, and a block can be skipped only if all of these activations are near zero, which rarely happens. Moreover, the near-zero activations change with every token, so balancing the GPU’s load and finding them add run-time overhead. We present SpQt, which makes activation sparsity practical for quantized LLMs. SpQt (1) stores each activation’s quantized weights contiguously, in a _zigzag layout_ that keeps the quantization formats unchanged; (2) divides the nonzero activations evenly among groups of GPU threads, so the load stays balanced; and (3) finds the nonzero activations inside kernels that each decode step already runs before its matrix products, such as normalization, so that finding them adds no kernel launch. Built into llama.cpp and tested on five devices from a phone to a desktop, with Apple and NVIDIA GPUs and four quantization formats, SpQt generates tokens 1.45–2.15× faster than llama.cpp at 50% sparsity, with up to 2.6× less energy per token. With SpQt, a device can choose a sparsity level in addition to a quantization format, trading a small loss in accuracy for speed and energy.

## 1 INTRODUCTION

Large language models (LLMs) increasingly run on personal devices such as phones, laptops, small desktops and embedded boards, for privacy, availability and cost [19, 23, 46]. On these devices generating text is bound by memory: each decode step multiplies every weight matrix by a single vector, so every token reads every weight once, while the arithmetic is cheap. Quantization is therefore the norm: engines such as llama.cpp [15] store weights in 4- to 8-bit formats that cut the bytes per token by 2–4× against 16-bit weights [12, 21]. **Activation sparsity** Activation sparsity promises a second, independent saving. A projection multiplies its weight matrix by an input vector, whose entries are the _activations_ : activation _𝑥 𝑗_ multiplies column _𝑗_ of the weights. In a modern LLM, many activations are close to zero, and zeroing those below a per-projection magnitude threshold leaves the output nearly unchanged [24, 27]. This works on models with non-ReLU activation functions as they are, with no retraining or learned predictor, which the neuron sparsity of earlier systems requires [28, 38]. TEAL reaches 40–50% sparsity on Llama-2, Llama-3 and Mistral models with little loss in accuracy, also on quantized weights [27]. A decode step then needs only the columns of the nonzero activations, the _active columns_ , and could read half the weights at 50% sparsity. TEAL, however, left the kernels that would skip the other columns in quantized weights to future work.

**Figure 1: In a group-wise quantized layout, skipping the zeroed activations saves almost no memory traffic (a); the zigzag layout stores each column’s quantized weights contiguously, so skipping a zeroed activation skips its whole column (b). Green: nonzero activations and their active columns; gray: read but not needed.**

**Challenges** Yet the two techniques do not combine in execution, for three reasons. First, group-wise formats pack the weights that multiply many consecutive activations into one block (Figure 1a), and a block can be skipped only when all of these activations are zeroed: at 50% sparsity, such blocks hold 0.2–2% of the weight bytes. Skipping the zeroed activations one by one inside a block still reads the whole block and adds branches, which slows a GPU kernel down (§2.3). Second, the active columns fall unevenly: a GPU kernel that gives each threadgroup a fixed range of columns, as PowerInfer’s does [38], suffers load imbalance among its threadgroups, more so when the active columns cluster. Third, the nonzero activations depend on the token being decoded, so they are known only at run time and each decode step must find them. Finding them in separate GPU kernels would add kernel launches to a decode step that already runs many small kernels, such as normalizations and residual additions.

**Our approach** We present SpQt, a system that makes activation sparsity practical for quantized LLMs on personal devices. Our key insight is that each challenge can be removed by redesigning one part of the decode step: the quantized layout can store each activation’s weights contiguously, keeping its quantization format, so that skipping a zeroed activation skips a chunk of memory and its compute; the GPU kernel can be co-designed with the new layout to divide the active columns evenly among threadgroups; and the decode step’s compute graph can be rearranged so that kernels it already runs, such as normalization, also find the nonzero activations, with no kernel launches of their own. SpQt realizes this insight with three techniques.

_(1) The zigzag layout._ Within a band of rows, SpQt quantizes each block as 256 rows of _one column_ and stores a column’s blocks contiguously (Figure 1b). The weights of a zeroed activation are then contiguous in memory, so they can be skipped as whole blocks, while the formats stay llama.cpp’s Q4_K, Q5_K, Q6_K and Q8_0.

_(2) The zigzag sparse GEMV kernel._ Every GPU threadgroup takes an equal slice of an _active-column list_ , the sorted indices of a projection’s active columns, and adds its sums into an output zeroed in advance, so no threadgroup waits for another.

_(3) Fused sparsity detection._ For every input vector of a layer, one kernel launch writes the active-column list of each projection that reads it, without atomics. SpQt builds the lists inside the normalization, SiLU and residual kernels, so finding the active columns adds no kernel launch.

**Results** We implement SpQt in llama.cpp for Apple GPUs (Metal) and NVIDIA GPUs (CUDA), and test it on five devices: an iPhone Air, a MacBook Pro (M4 Pro), a Mac Studio (M2 Max), a Jetson Orin Nano and a Jetson AGX Xavier, with Llama-2 7B/13B/70B, Llama-3-8B and Mistral-7B in four formats. At 50% sparsity, SpQt decodes tokens 1.45–2.15× faster than llama.cpp, with 1.8–2.6× less energy per token on the Macs and the Jetsons. The cost of sparsity in accuracy is nearly the same in every format, as TEAL found for other quantization methods [27], so format and sparsity can be traded against each other. For instance, Llama-3-8B in Q5_K at 25% sparsity is as accurate as the popular Q4_K_M preset and decodes faster on every device.

**Contributions** This paper makes three contributions.

- We identify why activation sparsity, accurate on quantized models, fails to speed them up on GPUs, and measure the causes on real activations.

- We present SpQt, which co-designs the quantized layout, the GPU kernel and the decode step’s compute graph: the zigzag layout, which keeps llama.cpp’s formats while making a zeroed activation’s weights skippable; the zigzag sparse GEMV kernel; and fused sparsity detection.

- We implement SpQt in llama.cpp for Metal and CUDA and evaluate its speed, accuracy and energy on five devices.

## 2 MOTIVATIONS

### 2.1 Decoding on personal devices

**A decode step** A decoder layer of a Llama-family model has seven _linear projections_ , each of which multiplies an input vector by a weight matrix: the query, key, value and output projections of attention ( _𝑊𝑞,𝑊𝑘,𝑊𝑣,𝑊𝑜_ ) and the gate, up and down projections of the feed-forward network ( _𝑊𝑔,𝑊𝑢,𝑊𝑑_ ). When the model generates text, each decode step processes one token, so each projection is a matrix-vector product (GEMV) that reads every weight once and performs two operations per weight. The GPUs of personal devices offer 68–400 GB/s of memory bandwidth, so the step is bound by reading the weights. In our measurements on the M4 Pro, these weight products take 87–92% of a decode step.

**A primer on GPU execution** The CPU records the kernels of a decode step in a command buffer (a CUDA stream or graph on NVIDIA GPUs), and the GPU runs them in order. Each kernel _launch_ runs as a grid of _threadgroups_ (thread blocks in CUDA). Each threadgroup runs on one GPU core, where its threads share a fast _threadgroup memory_ , and its threads execute in _SIMD groups_ of 32 _lanes_ (warps in CUDA) that run in lockstep and can exchange values by shuffles. Threadgroups run independently and combine results only through device memory, for instance with atomic additions. A dense GEMV therefore gives each threadgroup its own output rows, whose dot products it computes alone. A decode step is a sequence of launches: per layer, the seven GEMVs and thirteen small kernels, such as normalizations, attention and residual additions. Each launch that depends on the previous one waits for it to finish and then refills the GPU, so even a launch with little work costs time.

**Quantization formats** Quantization reduces the bytes that the GEMVs read. The K-quants of llama.cpp [21], widely used on personal devices, divide each row of a weight matrix into _superblocks_ of 256 consecutive weights, each stored with its own scales: 4.5 bits per weight in Q4_K, 5.5 in Q5_K and 6.6 in Q6_K; Q8_0 stores blocks of 32 8-bit values and a scale. GPTQ, AWQ and other group-wise schemes likewise quantize each row in groups of consecutive weights, for example 128 [12, 25]. The blocks follow the GEMV: each output is the dot product of one row with the input vector, so a kernel walks each row block by block, dequantizes a block, and multiplies it with the activations of its columns.

### 2.2 Activation sparsity

For a projection $y = Wx$, activation sparsity zeroes the activations $x_j$ whose magnitude is below a threshold $t$: $y \approx \sum_{j : |x_j| > t} x_j W_{:,j}$, so only the active columns of $W$, those of the nonzero activations, are needed. TEAL showed that this works without the ReLU function [27]. In modern LLMs, whose feed-forward networks use the SiLU function, few activations are exactly zero, but the activations at every projection are concentrated around zero, and a threshold per projection, calibrated once on about 20,000 tokens of text, reaches 40–50% sparsity with little loss in accuracy. TEAL’s greedy search allocates sparsity across the projections for a model-level target, the _effective sparsity_ : the share of a layer’s weights that a decode step skips. The allocation differs by projection. In Llama-3-8B at a 50% target, _𝑊𝑣_ skips 36% of its columns on average and _𝑊𝑜_ 62%; _𝑊𝑞_ , _𝑊𝑘_ and _𝑊𝑣_ share one input vector but skip at three different rates.

A related kind, neuron sparsity, skips the feed-forward neurons that a learned predictor expects a token to leave inactive, as in DejaVu and PowerInfer [28, 38]. It skips the most on models with the ReLU function, which modern models regain only through retraining [31, 37]. Activation sparsity needs neither predictors nor retraining.

The ideal speedup of activation sparsity is simple: at sparsity _𝑠_ a GEMV reads a fraction 1 − _𝑠_ of the weights, so 50% sparsity could halve the time of the weight products. Its accuracy also carries over to quantized weights: TEAL found that its errors and those of 8-bit RTN, 4-bit AWQ and 2–3-bit QuIP# quantization compound roughly independently, but left the kernels that would combine the two to future work [27]. The rest of this section shows why such kernels are hard to build.

### 2.3 Activation sparsity conflicts with quantization

The two techniques group the weights along different axes. Sparsity selects columns of _𝑊_ ; quantization groups weights along rows. A Q4_K superblock covers 256 columns, so a zeroed activation accounts for 1/256 of each block that contains its column, and a block can be skipped only when all 256 of its activations are zeroed. To see how often this happens, we decoded WikiText-2 with TEAL’s thresholds and counted at every step the blocks of _𝐵_ consecutive columns whose activations are all zeroed (Table 1). In six of the seven projections the active columns are spread as if at random: their runs of consecutive active columns are as long as random ones, to within 0.1%. Only the input of _𝑊𝑜_ , where the outputs of the attention heads lie side by side, clusters: at 50%, 14–22% of its 32-column blocks are empty, against 0.9–1.4% at random. Over a whole layer, row blocks of 256 columns could skip 0.2–0.3% of the weight bytes at the 50% target and even blocks of 4 under 10%, while the zeroed activations leave out 49%. Almost every block is read at every sparsity a model can tolerate (Figure 1a).

**Table 1: The share of a layer’s weight bytes that a decode step could skip at the 50% target, measured on WikiText-2: in row blocks of** _𝐵_ **columns, and in the zigzag layout.**

| | **Llama-2-7B** | **Llama-3-8B** | **Mistral-7B** |
|---|---|---|---|
| Row blocks of *B* columns: | | | |
| 256 (K-quants) | 0.28% | 0.18% | 0.20% |
| 128 (GPTQ, AWQ) | 0.97% | 0.32% | 0.36% |
| 32 (Q8_0) | 1.95% | 1.40% | 1.13% |
| 4 | 9.8% | 8.7% | 8.8% |
| Zigzag layout | 49.1% | 48.8% | 48.8% |

Skipping inside a block saves at most the multiply-adds of the zeroed activations, while the loads remain, and each skip adds a branch to the kernel’s inner loop. We built this baseline, _Stock-Skip_ , by adding the skip to llama.cpp’s own GEMV kernels. At 50% sparsity it runs at 0.17–0.72× the speed of the original kernel on three Apple GPUs. On two NVIDIA GPUs it runs at 0.96–0.98×: there llama.cpp’s kernel converts the activations to 8-bit integers and multiplies four of them by four weights in one instruction, so it can skip only groups of four zeroed activations, which hold under 10% of the weights (Table 1). On the standard layout, skipping slows the GEMV down on every GPU we test; §6.3 will compare Stock-Skip with SpQt.

**How about other layouts and formats?** First, _unquantized weights stored by column_ , as in TEAL’s kernels, let a zeroed activation skip its column but give up quantization: at 50% sparsity, 16-bit weights move more bytes than a 4.5-bit format read densely. Second, _fewer bits_ save bytes too, but cost more accuracy than sparsity does for the same time; §6.4 will compare the two.

**Design implications** Quantizing the weights along the columns, so that each block holds consecutive rows of one column, keeps both the skip and the format; PowerInfer’s transposed down projection is one instance [38]. Such a layout still leaves three problems. First, it calls for a new split of the GEMV’s work: a dense GEMV gives each threadgroup its own output rows, and with blocks along the columns the work must be divided over both the rows and the active columns. Second, the active columns change every token, and their number in a fixed range of columns varies from range to range, more so at the input of _𝑊𝑜_ , where they cluster; a fixed split of the columns thus causes load imbalance among the threadgroups. Third, the active columns depend on the token being decoded and are known only at run time, so each decode step must find them for every projection; separate kernels for this would add launches to a step that already runs many small ones, such as normalizations and residual additions. These problems motivate three goals for the layout and the GPU kernels: (i) the layout stores a zeroed activation’s weights contiguously, so that they can be skipped as a whole, and keeps the quantization formats, and hence their accuracy, unchanged; (ii) the GPU’s load stays balanced as the active columns change; and (iii) the nonzero activations are found every step without extra kernel launches.

**Figure 2: The architecture and workflow of SpQt: the offline steps (top) and the per-layer compute graph of a decode step (bottom).**

## 3 OVERVIEW

**System model** We target personal devices with a GPU (phones, laptops, desktops and embedded boards) that run an LLM in a group-wise quantized format and decode one user’s requests one token at a time. SpQt is training-free and runs entirely on the device. It adds three parts to the on-device inference stack: a quantizer that converts a 16-bit model into the zigzag layout; Metal and CUDA kernels behind two new operators, one that computes a sparse GEMV on weights in the zigzag layout and one that builds the active-column lists; and a compute graph that uses the operators. As in TEAL, sparsity applies only to the seven projections in every layer, which multiply weights by activations.

**The operation** Figure 2 shows how SpQt runs. Offline, once per model, a quantizer converts the 16-bit weights into a quantized model of the chosen format in the zigzag layout ( 1 ; §4.1), and a calibration run over about 20,000 tokens of text sets each projection’s threshold for each target sparsity, with TEAL’s allocation across the projections ( 2 ; §5). At load time, SpQt reads the quantized model and the thresholds of the chosen sparsity. A prompt is processed densely, as one batch, as in TEAL, and the first token of a sequence is never sparsified. Every later decode step takes the sparse path. In each layer, before each projection, a fused operator performs one of the step’s small operations, such as the RMS normalization, and in the same kernel builds the projection’s active-column list and initializes its output ( 3 ; §4.3). The projection’s sparse GEMV then splits that list evenly over the GPU’s threadgroups and reads and computes only the active columns ( 4 ; §4.2).

**Applicability** The layout applies to group-wise formats in general, because it keeps each format’s block encoding and changes only which weights a block holds. The lists and the GEMV serve any projection with many near-zero activations, the experts of mixture-of-experts models included. They run on both Apple and NVIDIA GPUs, because they use only primitives that both GPU families offer (§4.4).

**Limitations** First, SpQt targets decoding one token at a time. A batch of tokens needs the union of their active columns, which approaches all columns as the batch grows, so batches, such as those of speculative decoding, are future work. Second, prompts are computed densely, so requests dominated by a long prompt and a short answer gain little (§6.4). Third, SpQt runs on GPUs only: the NPUs of phones and laptops execute dense, statically scheduled tensor programs, which do not readily support skipping a different set of columns every token.

## 4 DESIGN

### 4.1 The zigzag layout

The layout must store a zeroed activation’s weights contiguously without changing the format. Consider a K-quant, which quantizes 256 consecutive weights as one superblock with its scales. SpQt sets the _unit_ to 256 consecutive weights of one column and quantizes each unit as one superblock. It then cuts the rows of each weight matrix into _bands_ of _𝐻_ = 256 _𝑛_ rows ( _𝑛_ = 1 _,_ 2 _,_ 4), so that each column of a band holds _𝑛_ units. A band stores each column’s _𝑛_ units next to each other, in column order, and the bands follow each other in row order (Figure 1b).

Skipping a zeroed activation now skips its column’s units, which are contiguous in every band, so at sparsity _𝑠_ a sparse GEMV reads a fraction 1 − _𝑠_ of the weight bytes. The quantization format keeps its bits per weight, block structure and dequantization, so a model file in the zigzag layout is as large as one in the original layout. Its quantization error differs slightly: in our measurements its perplexity is at most 0.3% above the original layout’s (§6.2). The bands split the work by rows: a band’s partial sums fit in one threadgroup (§4.2), and storing a band’s units together keeps a threadgroup’s reads within one region of memory.

**Figure 3: The zigzag sparse GEMV kernel on one band of a weight matrix. c1 u0: unit 0 of column 1.**

**Figure 4: Building a sorted active-column list from flags, counts and prefix sums, without atomics.**

**Choosing the band** The band height trades off three costs. (1) For each active column, every band first reads the column’s index and its activation, then decodes the column’s _𝑛_ units, so a taller band spreads these extra reads over more weight bytes. (2) A taller band leaves fewer bands to divide among the GPU’s threadgroups. (3) A taller band needs more threadgroup memory to combine its sums. The best band thus depends on the GPU, and we use the fastest band of each device (§5).

### 4.2 The zigzag sparse GEMV kernel

The zigzag layout and activation sparsity call for a new GEMV kernel. Stock llama.cpp’s kernels give each SIMD group one or a few rows of the weight matrix, and the SIMD group reads all of their blocks. On the zigzag layout, the kernel computes only the active columns of each band. These columns differ from token to token and are unevenly distributed across the band. The kernel must therefore distribute them evenly among threadgroups, regardless of where the active columns lie. To this end, the kernel takes the projection’s active-column list as input, built before the kernel runs (§4.3). It splits the work two ways (Figure 3): the bands split the rows, and the list of _𝑁_ active columns is cut into _𝑆_ equal slices. It runs a grid of (bands × splits) threadgroups, and threadgroup ( _𝑏,𝑘_ ) computes the slice [⌊ _𝑘𝑁_ / _𝑆_ ⌋ _,_ ⌊( _𝑘_ + 1) _𝑁_ / _𝑆_ ⌋) of the list in band _𝑏_ . In Figure 3, band 3 has eight active columns and two threadgroups, so each threadgroup computes four active columns, although six of the eight lie in the first half of the band. Every threadgroup thus gets the same amount of work. By contrast, giving each threadgroup a fixed range of columns, as _Zigzag-Fixed_ does, causes load imbalance: the ranges hold different numbers of active columns, some full and others empty when activity clusters (§6.3).

**Mapping a slice to lanes** Within a threadgroup, the SIMD groups interleave through the slice; in Figure 3, threadgroup 0’s two SIMD groups take two of its four columns each. As in llama.cpp’s Metal kernels for Q4_K and Q5_K [15], a SIMD group of 32 lanes forms four 8-lane groups, each of which decodes one 256-weight block, 32 weights per lane; SpQt uses this mapping for every format. Here the block is a unit, so a lane’s 32 weights lie in 32 rows of one column: the lane dequantizes them, multiplies them by the column’s activation, and keeps 32 running sums, one per row, in registers. With _𝑛_ units per column, the _𝑛_ units of a column go to _𝑛_ neighboring lane groups, so a SIMD group takes 4/ _𝑛_ columns per step and every lane always works on an active column. In Figure 3, _𝑛_ = 2: unit u0 of a column holds the band’s upper 256 rows and u1 the lower 256, and each unit’s sums go to those rows of the output _𝑦_ . To hide memory latency, each lane group keeps _𝑈_ units _in flight_ : it reads the next _𝑈_ entries of its slice and starts loading all _𝑈_ units before it decodes the first, so that the loads overlap. Only the dequantization depends on the format: each format has its own unit decoder, which follows the format’s dequantization in llama.cpp, and the rest of the kernel is shared.

**Combining the sums** At the end, lane groups that hold the same rows combine their sums by SIMD shuffles, and the SIMD groups combine theirs through threadgroup memory. Each threadgroup then adds its band’s sums into the output with float atomics; the output is zeroed, or initialized with the residual, when the lists are built (§4.3).

### 4.3 Fused sparsity detection

Every decode step must give the GEMV each projection’s active-column list and an initialized output, without adding kernel launches to the step. A layer has four distinct input vectors for its projections: the normalized input of _𝑊𝑞_ , _𝑊𝑘_ and _𝑊𝑣_ ; the attention output, input of _𝑊𝑜_ ; the normalized input of _𝑊𝑔_ and _𝑊𝑢_ ; and SiLU( _𝑊𝑔𝑥_ ) ⊙ _𝑊𝑢𝑥_ , input of _𝑊𝑑_ . Each projection has its own threshold, so one input vector yields up to three lists, one per projection that reads it (§2).

**Building a list** Building a list is stream compaction, a standard GPU primitive [3, 35]. To build the lists, one threadgroup of up to 1,024 threads scans the input vector (Figure 4). Each thread takes a few consecutive entries, sets one bit of a flag word for each entry above each list’s threshold, and counts its flagged entries per list. Prefix sums of these counts, computed within each SIMD group by shuffles and then across SIMD groups through threadgroup memory, give each thread the position of its first flagged entry in each list, where it writes the indices of its flagged entries. The lists come out sorted, as [count, j1, j2, . . . ]. With sorted lists, the GEMV reads a band’s units in increasing address order.

**Fusing list building into existing kernels** We build the lists in the kernels that already compute the input vectors they index. Each of these kernels first computes its input vector and then builds the lists from it (Figure 2). For the inputs of _𝑊𝑞,𝑘,𝑣_ and _𝑊𝑔,𝑢_ , the input vector is the RMS normalization multiplied by its learned weights; for the input of _𝑊𝑑_ , it is SiLU( _𝑔_ ) ⊙ _𝑢_ . Meanwhile the kernel’s other threadgroups initialize the output array of the projection’s sparse GEMV (§4.2): they zero it, or, for _𝑊𝑜_ and _𝑊𝑑_ , copy the residual stream into it. Because the GEMV accumulates its results into this array, it also produces the residual sum _𝑥_ + _𝑊𝑎_ . The lists, the output array and the computed input vector share one buffer, which the GEMV reads and accumulates into. We also stack _𝑊𝑞_ , _𝑊𝑘_ , _𝑊𝑣_ and _𝑊𝑔_ , _𝑊𝑢_ into one matrix each, computed by one GEMV whose bands read the list of their own projection, and apply the rotary position embedding (RoPE) to the queries and keys in a single kernel launch.

In a decode step of Llama-3-8B (Q4_K) on the M4 Pro at 50%, with each kernel launch timed on its own, a layer’s eight small kernel launches for the normalizations and their weights, SiLU and residual additions become four kernel launches that also build the lists. The four take less GPU time than the eight did (28.3 against 31.8 _𝜇_ s, medians of 3 runs). Finding the active columns thus adds no kernel launch.

### 4.4 Portability across GPUs

The design maps onto the GPUs of both vendors. SIMD groups and threadgroups on Apple GPUs (Metal) correspond to warps and thread blocks on NVIDIA GPUs (CUDA), and both GPU families provide the SIMD shuffles, threadgroup memory and floating-point atomic operations that our kernels use.

**Launch rules** Three launch parameters of the zigzag sparse GEMV kernel (§4.2) depend on the format, the weight matrix and the GPU: (1) the number of SIMD groups per threadgroup, (2) the number of units each lane group keeps in flight, and (3) the number of splits per band. One rule per GPU family sets them (Table 2). The number of splits is the power of two that brings a kernel launch closest to a target number of SIMD groups; the other parameters are fitted by sweeping the kernel over the matrix shapes of our models at several sparsity levels. The rules differ across families: on the M2 Max and the M4 Pro, the other Apple family’s rule slows the Q4_K GEMV by 13–16%. On Apple9/10 GPUs, the larger units of Q6_K and Q8_0 need more SIMD groups per kernel launch, and the Xavier’s Volta GPU prefers smaller thread blocks than the Orin Nano’s Ampere GPU.

**Table 2: Launch rules per GPU family. (Groups = SIMD groups per threadgroup; Units = units in flight per lane group; Target = SIMD groups per kernel launch, Q4_K / Q5_K / Q6_K / Q8_0.)**

| **GPU family** | **Groups** | **Units** | **Target** |
|---|---|---|---|
| Apple8 (M2 Max) | 4 | 1–2 | 512/512/384/384 |
| Apple9/10 (M4 Pro, A19 Pro) | 2 | 1 | 384/384/768/768 |
| Ampere (Orin Nano) | 8–16 | 1–2 | 384/256/384/384 |
| Volta (AGX Xavier) | 4–8 | 1–2 | 1024/1024/384/1024 |

**CUDA graphs** On the Orin Nano, the decode step runs as a CUDA graph, as in llama.cpp, and is captured again when the thresholds change after the dense first token.

## 5 IMPLEMENTATION

We implement SpQt in 8.8K SLoC of C++, Metal and CUDA atop llama.cpp [15] (release b5711): the Metal kernels (3.6K), the CUDA kernels (1.4K), two new operators in ggml, llama.cpp’s tensor library (0.8K), the compute graph and the quantizer (1.6K), and tools (1.4K). Tests and benchmarks take another 5K.

**Operators and kernels** The design’s GPU kernels sit behind the two operators. One computes a projection on weights in the zigzag layout: the zigzag sparse GEMV kernel (§4.2) for one token, and a dense product for a prompt. The other builds the active-column lists and initializes the GEMV’s output (§4.3); it can first compute the input vector itself, by a normalization or the SiLU function. Each kernel is written once in Metal, for macOS and iOS, and once in CUDA. A compute graph for Llama-architecture models uses the two operators in place of llama.cpp’s projections; attention and the output layer remain llama.cpp’s.

**Quantizer** Our quantizer is built on llama.cpp’s. It converts a model’s 16-bit GGUF file into a given format and band: it stacks _𝑊𝑞,𝑘,𝑣_ and _𝑊𝑔,𝑢_ , reorders the weights of each matrix into the zigzag layout (§4.1), and encodes them with llama.cpp’s own routines, unchanged. As in llama.cpp, it works from the trained weights alone, with no retraining, and quantizes every weight matrix of the decoder layers to the chosen format. Conversion is a one-time step per model and device, in the device’s fastest band: 1,024 rows on the iPhone Air, 512 on the Macs and 256 on the Jetsons.

**Calibration** We adopt TEAL’s calibration method [27] and reimplement it in llama.cpp, so that the activations are measured on the quantized model that a device runs. A calibration tool runs the model over TEAL’s calibration text, ten sequences of 2,048 tokens from its Alpaca samples [41], and records, per layer, histograms of the activation magnitudes in the four input vectors. A script then takes the per-projection sparsity allocation of TEAL’s greedy search and reads each projection’s threshold from the histograms; it writes one threshold file per model file and target sparsity. The same tool measures the sparsity that a threshold file reaches in decoding, with TEAL’s measure, which weights each projection by its size.

**The dense path** At load time, SpQt reads the threshold file of the chosen sparsity. Decode steps take the sparse path. Prompts and the first token of a sequence are computed densely (§3), on the same weights in the zigzag layout. On Apple GPUs, the dense path is llama.cpp’s simdgroup-matrix kernel, adapted to read units in the zigzag layout. On NVIDIA GPUs, it dequantizes whole bands to half precision in chunks and multiplies them with cuBLAS.

**Evaluation mode** Perplexity and multiple-choice tasks score a given text in one forward pass and decode no token, so SpQt would compute them densely, as a prompt. To measure sparse decoding on them, we follow TEAL [27]: the first half of each sequence is computed densely and the second half sparsely, as if it were decoded. An evaluation mode computes the sparse half in batches: it zeroes the activations below each projection’s threshold, which equals skipping their columns. A generation task runs as deployed: a dense prompt, then sparse decode steps.

## 6 EVALUATION

We answer the following questions:

- How much faster does SpQt decode, at what cost in accuracy and with how much energy (§6.2)?

- How much does each key design contribute (§6.3)?

- How do the benefits change with the request, the context and the calibration text (§6.4)?

### 6.1 Methodology

**Test platforms** We test on five devices (Table 3): a phone (iPhone Air, A19 Pro), a laptop (MacBook Pro, M4 Pro), a desktop (Mac Studio, M2 Max) and two embedded boards (NVIDIA’s Jetson Orin Nano and Jetson AGX Xavier, held at their 15 W and 30 W power modes). Their GPUs come from two vendors and offer 68–400 GB/s of memory bandwidth.

**Table 3: The five devices. GPU: architecture and compute units (Apple GPU cores, NVIDIA SMs).**

| **Device** | **GPU** | **Mem.** | **GB/s** |
|---|---|---|---|
| MacBook Pro M4 Pro | Apple9, 20 cores | 48 GB | 273 |
| Mac Studio M2 Max | Apple8, 30 cores | 64 GB | 400 |
| Jetson AGX Xavier | Volta, 8 SMs | 32 GB | 102 |
| Jetson Orin Nano | Ampere, 8 SMs | 8 GB | 68 |
| iPhone Air (A19 Pro) | Apple10, 5 cores | 12 GB | ∼76 |

**Models and formats** We run Llama-2-7B and 13B [42], Llama-3-8B [16], Mistral-7B [20] and Llama-2-70B in llama.cpp’s Q4_K, Q5_K, Q6_K and Q8_0 formats [15, 21], each on every device whose memory holds it.

**Sparsity** We evaluate target effective sparsities of 25, 40, 50 and 65%, with thresholds calibrated as in §5. We also run SpQt at 0%, without thresholds, to measure what it costs without sparsity.

**Metrics** We follow the common practice.

Speed. We report the time of a decode step, end to end with the output layer, over 128 decoded tokens after a 128-token prompt: the mean of 3 rounds of 8 sequences, or on the iPhone the median of 8 runs, each started 60 s after iOS reports its coolest thermal state (nominal).

Accuracy. We follow TEAL’s protocol and measure on the quantized models, in SpQt’s evaluation mode (§5). We report (1) WikiText-2 perplexity [30] over 128 windows of 2,560 tokens; and (2) the accuracy on TEAL’s six tasks, scored by the evaluation harness [14] on a fixed subset of each (300 to 1,140 questions): 5-shot MMLU [18], 25-shot ARC-Challenge [6], 10-shot HellaSwag [52], 5-shot GSM8K [7], and zero-shot PIQA [4] and WinoGrande [34].

Energy. We report the energy per decoded token, measured over the decode steps from the CPU, GPU and Neural Engine power on the Macs (powermetrics) and from the power rails on the Jetsons, as the median over runs.

**Baselines** We compare the following designs.

- _Stock_ : llama.cpp at the version our fork builds on, with the same model, format and settings. It is our main baseline.

- _Stock-Skip_ : a kernel baseline (§6.3). It adds a skip of the zeroed activations to stock’s GEMV kernels (§2.3).

- _Zigzag-Fixed_ : a kernel baseline (§6.3). It runs on the zigzag layout but gives each threadgroup a fixed range of columns and tests every activation, as PowerInfer’s down projection does [38].

- _PowerInfer_ [38]: a system built on llama.cpp that skips the feed-forward neurons its learned predictors expect to be inactive. We compare end to end, on its own ReLU model.

**Figure 5: SpQt decodes 1.45–2.15× faster than stock llama.cpp at 50% sparsity, on every device: decode-step speedup for (a) every model that fits a device, in Q4_K, and (b) Llama-2-7B in four formats.**

### 6.2 End-to-end results

**Speed** SpQt speeds up the decode step on every device, model and format, and more so as sparsity grows (Figure 5). At 50% sparsity it decodes 1.45–2.15× faster than stock across all models and formats; the gain grows from 1.12–1.56× at 25% to 1.76–2.80× at 65%. For Llama-3-8B in Q4_K at 50%, a decode step shrinks from 71.8 to 43.3 ms on the iPhone Air and from 122.1 to 65.0 ms on the Orin Nano. The phone thus generates 23 tokens per second, up from 14.

At 50%, the gain is the largest on the Orin Nano (1.72–2.15×) and the smallest on the M2 Max and the Xavier (1.45–1.84×). Across models, the 70B gains the most (1.66× on the M2 Max in Q4_K at 50%) and Llama-3-8B the least on every device. This is because the weight products take a larger share of a larger model’s step (§6.3), while Llama-3-8B’s output layer, over a vocabulary of 128k tokens, is fixed work. The gain holds in all four formats (Figure 5b): on every device, the speedups of Llama-2-7B in the four formats lie within 0.3× of each other at 50%. The power mode changes the gain little: on the Xavier, Llama-3-8B in Q4_K at 50% gains 1.50–1.53× in the 15 W, 30 W and MAXN modes.

**Accuracy** The accuracy cost is small up to 25% sparsity and grows beyond it (Figure 6). Up to 25%, perplexity is at most 1.5% above stock’s, and the six-task mean stays within 0.8 points of stock’s. At 50%, perplexity rises by 5.1–13.9%, the least for Llama-2-13B and the most for Llama-3-8B, and the six-task mean is 0.9–5.5 points lower. Math suffers the most: GSM8K falls from 42.3 to 35.0 for Llama-3-8B in Q4_K at 50%. At 65% the cost is large (perplexity +21–53%). The cost is nearly the same in every format: Llama-3-8B’s perplexity at 50% rises by 12.6% in Q4_K and by 13.9% in Q8_0. The errors of sparsity and quantization thus add up roughly independently in llama.cpp’s formats too, as TEAL observed for other quantization methods [27], which lets a device trade one for the other (§6.4).

**Cost without sparsity** Without sparsity, SpQt changes speed and accuracy little. At 0% sparsity, SpQt runs at 0.88–1.11× of stock’s speed on the Apple GPUs and the Xavier. On the Orin Nano it runs at 1.03–1.23×, because stock’s CUDA kernel is slower there than ours even without sparsity. SpQt’s perplexity at 0% is at most 0.3% above stock’s on the 7–13B models (not shown), because the two layouts group the weights into blocks in different ways.

**Energy** SpQt reduces the energy per token (Figure 7): at 50%, Llama-3-8B in Q4_K takes 1.8–2.6× less energy per token on the Macs and the Jetsons. The energy drops because a decode step takes less time and draws less power: at 50%, the power drops from 18.1 to 10.6 W on the M4 Pro and from 31.4 to 21.8 W on the M2 Max. SpQt draws less power than stock already at 0% sparsity (24.3 W on the M2 Max), and less still as it skips weights. The exception is the Orin Nano, whose board draws about 11.5 W either way, so its energy follows its time.

**Figure 6: Sparsity costs nearly the same accuracy in every format: WikiText-2 perplexity (top) and the mean accuracy of six tasks (bottom) against effective sparsity.**

**Figure 7: SpQt takes 1.8–2.6× less energy per token at 50%, as both the time and the power drop: (a) energy per decoded token relative to stock; (b) average power while decoding, stock against 50%.**

**Comparison with PowerInfer** SpQt decodes faster than PowerInfer [38] at every perplexity that PowerInfer reaches (Figure 8). PowerInfer’s public code runs only ReLU models with trained predictors, so we compare them on one of its models, ReluLLaMA-7B (Llama-2-7B fine-tuned to the ReLU function), on the two Jetsons, which hold the whole model in GPU memory. PowerInfer runs its released model, quantized with its own tool to Q4_0, the only quantized format its sparse kernels support (4.5 bits per weight, same as Q4_K), with every neuron on the GPU, at predictor thresholds from −2 to 2 (default: 0). We run it as released. PowerInfer was built for desktop GPUs, so we also tune its down-projection kernel for each Jetson and run the _tuned_ version. SpQt runs the model in Q4_K from 25 to 65% sparsity. Its thresholds follow TEAL’s greedy allocation. We also run it with uniform thresholds, which target the same sparsity in every projection and need no search. PowerInfer builds on a llama.cpp version of December 2023, without flash attention; SpQt runs with flash attention on the Orin Nano and without it on the Xavier. Both systems run the workload and the perplexity protocol of §6.1, each in its own code (medians of at least three rounds).

**Figure 8: SpQt reaches each of PowerInfer’s accuracies in less time: WikiText-2 perplexity against time per decode step for ReluLLaMA-7B on the two Jetsons. SpQt runs at 25, 40, 50, 55, 60 and 65% sparsity and PowerInfer at predictor thresholds (thr.) from −2 to 2 (default: 0, ∼54% sparsity).**

**Figure 9: The layout makes skipping pay; the list keeps it balanced. Speedup of a Llama-3-8B layer’s weight products (Q4_K) over stock’s GEMVs: (a) three designs at 50% (dotted: 2×, half the bytes); (b) as the active columns cluster, on the M2 Max.**

At PowerInfer’s default threshold (perplexity 6.98), SpQt at 50% is more accurate (6.86) and 1.68× faster than tuned PowerInfer on the Orin Nano (53.5 against 89.8 ms per step) and 1.14× faster on the Xavier (52.4 against 59.6 ms). Against PowerInfer as released, it is 1.98 and 1.30× faster. The same holds at all of PowerInfer’s thresholds. SpQt with uniform thresholds also outperforms PowerInfer.

PowerInfer gains less from the weights it skips. At its default threshold it skips 54% of a layer’s weight bytes, as many as SpQt at 55%, yet SpQt at 55% runs 1.80 and 1.22× faster than tuned PowerInfer. This is because PowerInfer’s predictors add overhead, and its down projection splits the neurons into fixed ranges without balancing, as _Zigzag-Fixed_ does (§6.3); the tuned version decodes 14–18% faster but keeps this scheme. PowerInfer also skips only in the feed-forward network. To skip 54% of a layer, it must skip 80% of the weights there. This requires the model to use the ReLU function as its activation function. It also needs trained predictors. SpQt spreads the sparsity over all seven projections and runs models with the SiLU function as they are.

### 6.3 Significance of key designs

To isolate the layout and the kernel, we time the weight products of a Llama-3-8B layer alone, in Q4_K at 50% sparsity, each device in its own band and the iPhone’s GPU held at its medium performance state (Figure 9a). SpQt’s kernel is given its active-column lists.

**The zigzag layout** Skipping pays only on the zigzag layout. On the original layout, _Stock-Skip_ is slower than stock on every device: it runs at 0.17–0.72× of stock’s speed on the Apple GPUs and at 0.96–0.98× on the NVIDIA GPUs. This is because almost every block still holds nonzero activations, so almost every byte is read (Table 1), and the branch per activation adds work even where nothing is skipped (§2.3). On the zigzag layout, _Zigzag-Fixed_ runs at 1.01–1.86× of stock’s speed and SpQt at 1.61–2.07×.

**Figure 10: Sparsity shrinks only the weight products, and the decode step keeps the time they save: stock against 50% in Q4_K for (a) four models on the M4 Pro and (b) Llama-3-8B on three devices.**

**The zigzag sparse GEMV kernel** With the same band setting, dividing the active-column list evenly gains 2–39% over _Zigzag-Fixed_ on the Apple GPUs and 74–99% on the NVIDIA GPUs. This is because _Zigzag-Fixed_ tests every activation, and the lanes of a zeroed activation idle; with the list, every lane works on an active column.

We evaluate load balancing on the active columns in a controlled test (Figure 9b). We keep the number of active columns fixed, move them into clusters of 4 to 256 neighboring columns, and time the layer with SpQt and with _Zigzag-Fixed_ on the M2 Max. As the clusters grow, the fixed ranges of _Zigzag-Fixed_ fill unevenly, and its speedup falls from 1.41 to 1.16× at 50% and from 1.95 to 1.37× at 75%. SpQt stays at 1.6× at 50% and 2.6× at 75% for every cluster size, since each threadgroup still takes an equal slice of the list. Real activations cluster less than this: they are spread almost at random, except in the input of _𝑊𝑜_ (§2.3).

**Fused sparsity detection** Building the active-column lists adds little time to the decode step. Figure 10 splits a step into the weight products, the rest of the GPU work and the CPU side. At 50%, the time that the whole step saves is 98–102% of the time that the weight products save, on the M4 Pro, the Orin Nano and the iPhone Air. For example, on the M4 Pro the weight products shrink from 17.7 to 10.1 ms and the step from 20.4 to 12.8 ms. The rest of the GPU work, which now includes building the lists, stays within 1 ms of stock’s. This is because the lists are built inside the normalization, SiLU and residual kernels that stock also runs. The work outside the weight products caps the gain: attention, the output layer and the normalizations take 1.4–2.4 ms per step on the M4 Pro, 5.9 ms on the iPhone Air and 13 ms on the Orin Nano.

### 6.4 Sensitivity analysis

**Prompt and output length** A whole request gains less than its decode steps, because SpQt processes a prompt densely. On the iPhone Air (Figure 11a), a request with a 128-token prompt and 64 output tokens runs 1.47× faster at 50%, while one with a 4,096-token prompt gains only 1.06×. The same two requests gain 1.44 and 1.00× on the M4 Pro and 1.35 and 1.05× on the M2 Max. On the phone, requests with long outputs gain more than a decode step measured alone (up to 2.08× against 1.66×), because the phone throttles during a long output and SpQt, doing less work per token, throttles later than stock.

**Context length** The decode speedup declines slowly as the context grows (Figure 11b), because attention grows with the context and sparsity does not reduce it. From a 128-token prompt to a 4,096-token one, the speedup at 50% falls by 7–11% on the four devices that run both, for example from 1.57 to 1.46× on the M4 Pro.

**Figure 11: A request gains less when its prompt is long, and a decode step gains slightly less as the context grows. Llama-3-8B (Q4_K) at 50%: (a) speedup of whole requests on the iPhone Air; (b) speedup of a decode step after prompts of 128 to 4,096 tokens.**

**Calibration text** Thresholds are calibrated once, offline, so we test whether they transfer across domains (Figure 12). We calibrate Llama-2-7B and Llama-3-8B in Q4_K on four texts (Alpaca, WikiText-2, code from MBPP [2] and math from GSM8K) and test each set of thresholds on all four. Thresholds calibrated for 50% sparsity on one text reach 47.6–51.2% sparsity on every test text, for both models. At the same target, calibrating on the test domain brings no gain: Alpaca’s thresholds, TEAL’s default, reach slightly less sparsity (47.6–49.7%) and cost the least perplexity on every test text. For the same test text, the cost differs across the four calibration texts by at most 1.1 points for Llama-2-7B and by at most 3.1 points for Llama-3-8B, so one calibration set serves every domain.

**Format and sparsity** Sparsity gives a better trade-off between accuracy and speed than a lower-precision format (Figure 13). The figure plots Llama-3-8B’s perplexity against its time per decode step: stock in formats of decreasing precision, from Q5_K to Q3_K_M, and SpQt in Q4_K and Q5_K at 0–50% sparsity. Q4_K_M and Q3_K_M are presets of llama.cpp’s quantizer that mix formats within a model. For this comparison, stock’s files are quantized with llama.cpp’s importance matrix, which shifts precision within a block toward the columns with large activations and lowers stock’s perplexity by 0.3–2.1%. It has no effect on the zigzag layout, where a block holds one column. Q5_K at 25% sparsity is as accurate as the popular Q4_K_M and takes 8–22% less time per token across the five devices. It is also more accurate than stock’s Q4_K and at least as fast. Q4_K at 25% sparsity is more accurate than the lowest-precision format, Q3_K_M, and takes 10–56% less time.

**Figure 12: Thresholds calibrated on one text hold on the others. Each cell is the perplexity increase (%) over 0% sparsity when thresholds calibrated for 50% sparsity on one text (rows) run on another (columns), in Q4_K. Bold: the same text.**

**Figure 13: Sparsity gives a better trade-off between accuracy and speed than a lower-precision format: Llama-3-8B’s perplexity against time per decode step, for stock in formats from Q5_K to Q3_K_M, quantized with an importance matrix, and for SpQt in Q4_K and Q5_K at 0–50% sparsity.**

## 7 RELATED WORK

**Activation and neuron sparsity** For each token, a layer needs only the part of its weights that the token’s nonzero activations use. _Predictor-based_ systems learn which feed-forward neurons a token will use. DejaVu skips the other neurons, and predicts attention heads as well [28], which Polar Sparsity extends to batched serving [36]; PowerInfer keeps the frequently used neurons on the GPU and the rest on the CPU [38], and PowerInfer-2 brings the idea to smartphones [50]; LLM in a flash loads only the predicted neurons from flash storage [1], and Neuralink places neurons that fire together next to each other there [44]. These systems are sparsest on ReLU models, to which modern models are converted by fine-tuning [31, 37, 39]; Q-Sparse trains models to be sparsely activated [43]. _Training-free_ methods threshold the activations of SiLU models by magnitude: CATS in the feed-forward network [24], TEAL in every projection [27], and R-Sparse with a low-rank correction [53]. Both groups decide _which_ activations a projection may skip. The kernels of the training-free methods compute on 16-bit weights; PowerInfer runs a 4-bit format with a fixed range of neurons per thread block, and §6.2 compares it with SpQt. Similar to TEAL, SpQt thresholds the input of every projection and needs no training. Unlike these works, it makes activation sparsity practical on quantized weights: it stores every projection in the zigzag layout, in the existing formats, and keeps the GPU’s load balanced.

**Quantization** Weight quantization made on-device LLMs practical. LLM.int8() [8], GPTQ [12], AWQ [25], SmoothQuant [48] and llama.cpp’s K-quants [21] choose the low-bit values; dense kernels such as Marlin [13] and serving systems such as QServe [26] run them fast; SpQR stores the weights that are hard to quantize as sparse outliers [9]. SharQ also quantizes the activations, to 4-bit floating point: it computes the largest in a sparse product and the rest in a dense one [29]. Group-wise formats such as GPTQ’s, AWQ’s and the K-quants share a scale among consecutive weights of one row, which a dot product with the input vector reads together. SpQt keeps llama.cpp’s formats. Unlike these works, its zigzag layout quantizes the weights along the columns and stores each column’s blocks together, so that a sparse GEMV reads only the active columns.

**Weight sparsity and sparse kernels** Weight sparsity is _static_ : pruning removes weights from a model offline, either unstructured (SparseGPT [11], Wanda [40]) or in N:M patterns that sparse tensor cores accelerate [32]. GPU kernels for unstructured weight sparsity [10, 47] and sparse tensor compilers and formats [22, 51] handle sparsity that is known before the computation. Unlike these works, SpQt handles _dynamic_ sparsity: its weight matrices stay dense, and the active columns change with every token.

**On-device LLM systems** Inference engines such as llama.cpp [15], MLC LLM [33] and MNN-LLM [45] run quantized models densely on the CPUs and GPUs of personal devices. A measurement study on phones and Jetson boards finds that token generation is bound by memory bandwidth and that sustained use is limited by energy and heat [23]. Recent systems use a device’s other processors: llm.npu offloads prompt processing to the NPU [49], and HeteroInfer runs the GPU and the NPU together [5]. STI pipelines the loading of a model with its execution under a memory budget [17]. These systems choose where and when a model’s weights are computed. SpQt is built into llama.cpp and runs on the GPU alone, where it reduces the weights that a decode step reads.

## 8 CONCLUSIONS

We present SpQt, a novel system that makes activation sparsity practical for quantized LLMs on personal devices. SpQt contributes three techniques. The zigzag layout cuts each weight matrix into bands of rows; within each band, it quantizes the weights along the columns and stores each column’s blocks together, in the existing formats. The zigzag sparse GEMV kernel computes on this layout and keeps the GPU’s load balanced. Fused sparsity detection finds the nonzero activations inside kernels that each decode step already runs. With them, SpQt decodes 1.45–2.15× faster than llama.cpp at 50% sparsity on five Apple and NVIDIA devices, with up to 2.6× less energy per token. A device can thus choose a sparsity level in addition to a quantization format, trading a small loss in accuracy for speed and energy.

## ACKNOWLEDGMENTS

In accordance with arXiv’s policy on generative AI language tools, we disclose the use of an LLM in writing this paper. The LLM drafted and revised text in all sections, working from our outlines, notes and measurement results. We directed the writing, reviewed and edited the text line by line, and take full responsibility for the content.

## REFERENCES

- [1] Keivan Alizadeh, Iman Mirzadeh, Dmitry Belenko, Karen Khatamifard, Minsik Cho, Carlo C. Del Mundo, Mohammad Rastegari, and Mehrdad Farajtabar. LLM in a flash: Efficient large language model inference with limited memory. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL)_ , 2024.

- [2] Jacob Austin, Augustus Odena, Maxwell Nye, et al. Program synthesis with large language models. _arXiv preprint arXiv:2108.07732_ , 2021.

- [3] Markus Billeter, Ola Olsson, and Ulf Assarsson. Efficient stream compaction on wide SIMD many-core architectures. In _Proceedings of the Conference on High Performance Graphics (HPG)_ , pages 159–166, 2009.

- [4] Yonatan Bisk, Rowan Zellers, Ronan Le Bras, Jianfeng Gao, and Yejin Choi. PIQA: Reasoning about physical commonsense in natural language. In _Proceedings of the AAAI Conference on Artificial Intelligence_ , 2020.

- [5] Le Chen, Dahu Feng, Erhu Feng, Yingrui Wang, Rong Zhao, Yubin Xia, Pinjie Xu, and Haibo Chen. Characterizing mobile SoC for accelerating heterogeneous LLM inference. In _Proceedings of the ACM SIGOPS 31st Symposium on Operating Systems Principles (SOSP)_ , pages 359–374, 2025.

- [6] Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? Try ARC, the AI2 reasoning challenge. _arXiv preprint arXiv:1803.05457_ , 2018.

- [7] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, et al. Training verifiers to solve math word problems. _arXiv preprint arXiv:2110.14168_ , 2021.

- [8] Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. LLM.int8(): 8-bit matrix multiplication for transformers at scale. In _Proceedings of the 36th International Conference on Neural Information Processing Systems_ , NIPS ’22, Red Hook, NY, USA, 2022. Curran Associates Inc.

- [9] Tim Dettmers, Ruslan Svirschevski, Vage Egiazarian, Denis Kuznedelev, Elias Frantar, Saleh Ashkboos, Alexander Borzunov, Torsten Hoefler, and Dan Alistarh. SpQR: A sparse-quantized representation for near-lossless LLM weight compression. In _International Conference on Learning Representations (ICLR)_ , 2024.

- [10] Ruibo Fan, Xiangrui Yu, Peijie Dong, Zeyu Li, Gu Gong, Qiang Wang, Wei Wang, and Xiaowen Chu. SpInfer: Leveraging low-level sparsity for efficient large language model inference on GPUs. In _Proceedings of the Twentieth European Conference on Computer Systems_ , EuroSys ’25, pages 243–260, New York, NY, USA, 2025. Association for Computing Machinery.

- [11] Elias Frantar and Dan Alistarh. SparseGPT: Massive language models can be accurately pruned in one-shot. In _International Conference on Machine Learning (ICML)_ , 2023.

- [12] Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. GPTQ: Accurate post-training quantization for generative pre-trained transformers. In _International Conference on Learning Representations (ICLR)_ , 2023.

- [13] Elias Frantar, Roberto L. Castro, Jiale Chen, Torsten Hoefler, and Dan Alistarh. MARLIN: Mixed-precision auto-regressive parallel inference on large language models. In _Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming (PPoPP)_ , 2025.

- [14] Leo Gao, Jonathan Tow, Baber Abbasi, et al. A framework for few-shot language model evaluation. Zenodo, https://github.com/EleutherAI/lm-evaluation-harness, 2023.

- [15] Georgi Gerganov. ggerganov/llama.cpp, 2022. Accessed: 2024-10-30.

- [16] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al. The Llama 3 herd of models. _arXiv preprint arXiv:2407.21783_ , 2024.

- [17] Liwei Guo, Wonkyo Choe, and Felix Xiaozhu Lin. STI: Turbocharge NLP inference at the edge via elastic pipelining. In _Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS)_ , pages 791–803, 2023.

- [18] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In _International Conference on Learning Representations (ICLR)_ , 2021.

- [19] Apple Inc. Apple Intelligence, July 2025.

- [20] Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, et al. Mistral 7B. _arXiv preprint arXiv:2310.06825_ , 2023.

- [21] Kawrakow. ggerganov/llama.cpp k-quants #1684, 2023. Accessed: 2024-10-30.

- [22] Fredrik Kjolstad, Shoaib Kamil, Stephen Chou, David Lugato, and Saman Amarasinghe. The tensor algebra compiler. _Proceedings of the ACM on Programming Languages_ , 1(OOPSLA), 2017.

- [23] Stefanos Laskaridis, Kleomenis Katevas, Lorenzo Minto, and Hamed Haddadi. MELTing point: Mobile evaluation of language transformers. In _Proceedings of the 30th Annual International Conference on Mobile Computing and Networking (MobiCom)_ , pages 890–907, 2024.

- [24] Je-Yong Lee, Donghyun Lee, Genghan Zhang, Mo Tiwari, and Azalia Mirhoseini. CATS: Contextually-aware thresholding for sparsity in large language models. In _Conference on Language Modeling (COLM)_ , 2024.

- [25] Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. AWQ: Activation-aware weight quantization for on-device LLM compression and acceleration. In _Proceedings of Machine Learning and Systems (MLSys)_ , 2024.

- [26] Yujun Lin, Haotian Tang, Shang Yang, Zhekai Zhang, Guangxuan Xiao, Chuang Gan, and Song Han. QServe: W4A8KV4 quantization and system co-design for efficient LLM serving. In _Proceedings of Machine Learning and Systems (MLSys)_ , 2025.

- [27] James Liu, Pragaash Ponnusamy, Tianle Cai, Han Guo, Yoon Kim, and Ben Athiwaratkun. Training-free activation sparsity in large language models. In _International Conference on Learning Representations (ICLR)_ , 2025.

- [28] Zichang Liu, Jue Wang, Tri Dao, Tianyi Zhou, Binhang Yuan, Zhao Song, Anshumali Shrivastava, Ce Zhang, Yuandong Tian, Christopher Ré, and Beidi Chen. Deja Vu: Contextual sparsity for efficient LLMs at inference time. In _Proceedings of the 40th International Conference on Machine Learning_ , ICML’23. JMLR.org, 2023.

- [29] Haoqian Meng, Yilun Luo, Yafei Zhao, Wenyuan Liu, Huaqing Zheng, Xindian Ma, and Peng Zhang. SharQ: Bridging activation sparsity and FP4 quantization for LLM inference. _arXiv preprint arXiv:2606.26587_ , 2026.

- [30] Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. Pointer sentinel mixture models. In _International Conference on Learning Representations (ICLR)_ , 2017.

- [31] Seyed Iman Mirzadeh, Keivan Alizadeh-Vahid, Sachin Mehta, Carlo C del Mundo, Oncel Tuzel, Golnoosh Samei, Mohammad Rastegari, and Mehrdad Farajtabar. ReLU strikes back: Exploiting activation sparsity in large language models. In _International Conference on Learning Representations (ICLR)_ , 2024.

- [32] Asit Mishra, Jorge Albericio Latorre, Jeff Pool, Darko Stosic, Dusan Stosic, Ganesh Venkatesh, Chong Yu, and Paulius Micikevicius. Accelerating sparse deep neural networks. _arXiv preprint arXiv:2104.08378_ , 2021.

- [33] MLC team. MLC-LLM. https://github.com/mlc-ai/mlc-llm, 2023.

- [34] Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. WinoGrande: An adversarial Winograd schema challenge at scale. In _Proceedings of the AAAI Conference on Artificial Intelligence_ , 2020.

- [35] Shubhabrata Sengupta, Mark Harris, Yao Zhang, and John D. Owens. Scan primitives for GPU computing. In _Proceedings of the 22nd ACM SIGGRAPH/EUROGRAPHICS Symposium on Graphics Hardware (GH)_ , pages 97–106, 2007.

- [36] Susav Shrestha, Brad Settlemyer, Nikoli Dryden, and Narasimha Reddy. Polar sparsity: High throughput batched LLM inferencing with scalable contextual sparsity. In _Advances in Neural Information Processing Systems 38 (NeurIPS)_ , pages 94529–94557, 2025.

- [37] Chenyang Song, Xu Han, Zhengyan Zhang, Shengding Hu, Xiyu Shi, Kuai Li, Chen Chen, Zhiyuan Liu, Guangli Li, Tao Yang, and Maosong Sun. ProSparse: Introducing and enhancing intrinsic activation sparsity within large language models. In _Proceedings of the 31st International Conference on Computational Linguistics (COLING)_ , pages 2626–2644, 2025.

- [38] Yixin Song, Zeyu Mi, Haotong Xie, and Haibo Chen. PowerInfer: Fast large language model serving with a consumer-grade GPU. In _Proceedings of the ACM SIGOPS 30th Symposium on Operating Systems Principles_ , SOSP ’24, pages 590–606, New York, NY, USA, 2024. Association for Computing Machinery.

- [39] Yixin Song, Haotong Xie, Zhengyan Zhang, Bo Wen, Li Ma, Zeyu Mi, and Haibo Chen. Turbo Sparse: Achieving LLM SOTA performance with minimal activated parameters. _arXiv preprint arXiv:2406.05955_ , 2024.

- [40] Mingjie Sun, Zhuang Liu, Anna Bair, and J. Zico Kolter. A simple and effective pruning approach for large language models. In _International Conference on Learning Representations (ICLR)_ , 2024.

- [41] Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li, Carlos Guestrin, Percy Liang, and Tatsunori B. Hashimoto. Stanford Alpaca: An instruction-following LLaMA model. https://github.com/tatsu-lab/stanford_alpaca, 2023.

- [42] Hugo Touvron, Louis Martin, Kevin Stone, et al. Llama 2: Open foundation and fine-tuned chat models. _arXiv preprint arXiv:2307.09288_ , 2023.

- [43] Hongyu Wang, Shuming Ma, Ruiping Wang, and Furu Wei. Q-Sparse: All large language models can be fully sparsely-activated. _arXiv preprint arXiv:2407.10969_ , 2024.

- [44] Tuowei Wang, Ruwen Fan, Minxing Huang, Zixu Hao, Kun Li, Ting Cao, Youyou Lu, Yaoxue Zhang, and Ju Ren. Neuralink: Fast on-device LLM inference with neuron co-activation linking. In _Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3 (ASPLOS)_ , pages 147–162, 2025.

- [45] Zhaode Wang, Jingbang Yang, Xinyu Qian, Shiwen Xing, Xiaotang Jiang, Chengfei Lv, and Shengyu Zhang. MNN-LLM: A generic inference engine for fast large language model deployment on mobile devices. In _Proceedings of the 6th ACM International Conference on Multimedia in Asia Workshops (MMAsia Workshops)_ , 2024.

- [46] Hao Wen, Yuanchun Li, Guohong Liu, Shanhui Zhao, Tao Yu, Toby Jia-Jun Li, Shiqi Jiang, Yunhao Liu, Yaqin Zhang, and Yunxin Liu. AutoDroid: LLM-powered task automation in Android. In _Proceedings of the 30th Annual International Conference on Mobile Computing and Networking_ , ACM MobiCom ’24, pages 543–557, New York, NY, USA, 2024. Association for Computing Machinery.

- [47] Haojun Xia, Zhen Zheng, Yuchao Li, Donglin Zhuang, Zhongzhu Zhou, Xiafei Qiu, Yong Li, Wei Lin, and Shuaiwen Leon Song. FlashLLM: Enabling cost-effective and highly-efficient large generative model inference with unstructured sparsity. _Proceedings of the VLDB Endowment_ , 17(2), 2023.

- [48] Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, and Song Han. SmoothQuant: Accurate and efficient post-training quantization for large language models. In _International Conference on Machine Learning (ICML)_ , 2023.

- [49] Daliang Xu, Hao Zhang, Liming Yang, Ruiqi Liu, Gang Huang, Mengwei Xu, and Xuanzhe Liu. Fast on-device LLM inference with NPUs. In _Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1 (ASPLOS)_ , pages 445–462, 2025.

- [50] Zhenliang Xue, Yixin Song, Zeyu Mi, Xinrui Zheng, Yubin Xia, and Haibo Chen. PowerInfer-2: Fast large language model inference on a smartphone. _arXiv preprint arXiv:2406.06282_ , 2024.

- [51] Zihao Ye, Ruihang Lai, Junru Shao, Tianqi Chen, and Luis Ceze. SparseTIR: Composable abstractions for sparse compilation in deep learning. In _Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)_ , 2023.

- [52] Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. HellaSwag: Can a machine really finish your sentence? In _Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (ACL)_ , 2019.

- [53] Zhenyu Zhang, Zechun Liu, Yuandong Tian, Harshit Khaitan, Zhangyang Wang, and Steven Li. R-Sparse: Rank-aware activation sparsity for efficient LLM inference. In _International Conference on Learning Representations (ICLR)_ , 2025.
