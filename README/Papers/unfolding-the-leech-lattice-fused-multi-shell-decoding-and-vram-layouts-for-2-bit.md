# Unfolding the Leech Lattice: Fused Multi-Shell Decoding and VRAM Layouts for 2-Bit LLM Weights

> **Paper metadata**
>
> - **Authors:** Pier-Jean Malandrino
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-09-02; revision 2026-12-17
> - **Identifier:** arXiv:2609.02652v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2609.02652v2)
> - **Ingest source:** `README/Papers/pdfs/unfolding-the-leech-lattice-fused-multi-shell-decoding-and-vram-layouts-for-2-bit.pdf` ([PDF](https://arxiv.org/pdf/2609.02652))
> - **Source SHA-256:** `543e72143409df2707ca8edfca97cff53a4be91608bf03b2b8efe6d52a02e384`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — E · Which operations keep useful traffic below the streaming rate?
- [XOR-Trellis: Ultra-Low-Complexity Dequantization and Curvature-Aware Hadamard-Free LLM Quantization](./xor-trellis-ultra-low-complexity-dequantization-and-curvature-aware-hadamard-free.md) — Compare reconstruction work per consumed compressed weight.
- [PRQ: Vector Quantization with Pseudo-Random Implicit Codebooks](./prq-vector-quantization-with-pseudo-random-implicit-codebooks.md) — Compare reconstruction work per consumed compressed weight.
- [From Memory Savings to Decoding Speedups: Lossless Compression of LLM Weights and KV Cache](./from-memory-savings-to-decoding-speedups-lossless-compression-of-llm-weights-and-kv.md) — Compare arithmetic required per compressed byte with measured reconstruction rates.
- **Papers:** [Extreme Compression of Large Language Models via Additive Quantization](./extreme-compression-of-large-language-models-via-additive-quantization.md) — cited in references (arXiv:2401.06118)
- **Papers:** [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](./gptq-accurate-post-training-quantization-for-generative-pre-trained-transformers.md) — cited in references (arXiv:2210.17323)
- **Papers:** [MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models](./marlin-mixed-precision-auto-regressive-parallel-inference-on-large-language-models.md) — cited in references (arXiv:2408.11743)
- **Papers:** [Fast Matrix Multiplications for Lookup Table-Quantized LLMs](./fast-matrix-multiplications-for-lookup-table-quantized-llms.md) — cited in references (arXiv:2407.10960)
- **Papers:** [SqueezeLLM: Dense-and-Sparse Quantization](./squeezellm-dense-and-sparse-quantization.md) — cited in references (arXiv:2306.07629)
- **Papers:** [AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration](./awq-activation-aware-weight-quantization-for-on-device-llm-compression.md) — cited in references (arXiv:2306.00978)
- **Papers:** [VPTQ: Extreme Low-bit Vector Post-Training Quantization for Large Language Models](./vptq-extreme-low-bit-vector-post-training-quantization-for-large-language-models.md) — cited in references (arXiv:2409.17066)
- **Papers:** [LUT-GEMM: Quantized Matrix Multiplication based on LUTs for Efficient Inference in Large-Scale Generative Language Models](./lut-gemm-quantized-matrix-multiplication-based-on-luts-for-efficient-inference.md) — cited in references (arXiv:2206.09557)
- **Papers:** [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](./quip-even-better-llm-quantization-with-hadamard-incoherence-and-lattice-codebooks.md) — cited in references (arXiv:2402.04396)
- **Papers:** [QTIP: Quantization with Trellises and Incoherence Processing](./qtip-quantization-with-trellises-and-incoherence-processing.md) — cited in references (arXiv:2406.11235)

---

# Unfolding the Leech Lattice: Fused Multi-Shell Decoding and VRAM Layouts for 2-Bit LLM Weights

**Pier-Jean Malandrino** Scub, Bordeaux, France pierjean.malandrino@scub.net

## Abstract

Leech-lattice vector quantization gives the best reported quality at 2 bits per weight under its own evaluation protocol. Its kernel decodes one shell, and we found no implementation of the multi-shell decoder that rate needs. We write one and measure what it costs to serve, for decode-phase GEMV at batch 1. First, we serve the full 301-class codebook: an offline step expands it into GPU layouts, and a fused dequantize-plus-matvec kernel reads them without warp divergence, checked against f64. Second, the rate a kernel reads in VRAM is a design axis of its own, apart from the rate on disk. Four bit-exact layouts timed in one process show that binary bit planes beat one-hot masks on size and on speed at the same bandwidth (4.80 bits per weight, 2.15× FP16). Below 4.3 bits a second, irregular stream enters, and at 3.6 the decode is no longer shifts and masks. Third, we run deployed four-bit (AWQ) and two-bit (QTIP) GEMV kernels in the same process. The trellis kernel reads 2.40× fewer bytes than our served layout and runs 2.27× faster, with both kernels at about the same fraction of their byte bounds. The time gap follows the traffic gap, which is what unfolding a codebook too large for a lookup table costs. Fourth, we measure where the results hold. The trellis kernel runs faster than our no-weights control, so our launch geometry sets that floor, and on a second memory hierarchy every lattice arm is slower than FP16. With the same output head in both arms, the kernel and format gain 1.11×, 1.29× and 1.41× end to end at 4B, 8B and 14B. With an int8 output head the served 4B reaches 87.0 tok/s in 2.60 GB. The quality cost at 4B, ×1.38 perplexity and 14.7 MMLU points, shrinks across the three sizes measured.

Code, measurement logs and preregistrations https://github.com/pjmalandrino/llvq-tetra

## 1 Introduction

Of the rates a quantized model has, the number of bits per weight is the only one that changes the class of model a given machine can load. At 16 bits a 70B-parameter model needs 140 GB of weights. At 2 bits the same model takes about 20 GB on disk and fits in the memory of a workstation. That figure is the rate on disk. The rate read from VRAM is higher, because the kernel reads a format it can decode inside a matvec, and §3 is about that rate. Where the constraint is sovereignty, meaning capable models on hardware one owns, the 2-bit operating point decides whether the model loads at all.

Leech-lattice vector quantization (LLVQ) [30] reports the best 2-bit quality, under its own evaluation protocol. It groups weights in blocks of 24, normalizes each block, and snaps it to the nearest point of the Leech lattice Λ24. The systems half of that paper stops short. Its CUDA kernel decodes a single lattice shell (𝑚 = 3, “for simplicity”), it is reported slower than the kernel of QTIP [27], and low-level optimization is deferred as “largely orthogonal” to the contribution. The 2-bit rate needs a decoder for a union of shells: 301 coordinate-permutation classes for the ball Λ24(12), whose 47-bit index names one of 1.1 × 10<sup>14</sup> lattice points. A branch per class would diverge across every warp. We found no earlier implementation of that decoder, the original work included.

This paper supplies that decoder and measures what a combinatorial lattice index costs to serve, for decode-phase GEMV at batch 1. It makes four contributions.

- **C1** A fused multi-shell decoder (§2). To our knowledge it is the first publicly documented serving implementation of the full multi-shell Λ24(12) codebook (301 classes). An offline step expands the codes into GPU layouts free of divergence, and a fused dequantize-plus-matvec kernel reads them with shifts, masks and a predicated table lookup. Every lane runs the same instruction sequence whatever its class, and the combinatorial index itself is never decoded inside the matvec. Every output row is checked against an f64 reference before any timing. On an L40S the kernel reaches 65% of its byte bound, measured against the bandwidth of the FP16 control (§3).
- **C2** The in-VRAM rate as a design axis (§3), distinct from the rate on disk (2.07 effective, §5). Four bit-exact layouts timed in one process span 5.51, 4.80, 4.34 and 3.59 bits per weight. Binary bit planes beat one-hot masks on size and on speed at the same bandwidth. Planes14, the served layout, reads 4.80 bits per weight and runs at 2.15× an FP16 matvec. The curve bends between 4.8 and 4.3 bits per weight, where a second, irregular stream (the exception side channel) enters, and it collapses at 3.6, where the decode is no longer shifts and masks.
- **C3** Where the cost of a combinatorial index lies (§3.3). We time deployed 4-bit (AWQ w4g128) and 2-bit (QTIP) GEMV kernels in the same process as ours. The trellis kernel reads 2.40× fewer bytes than Planes14 (0.91 against 2.18 GB) and runs 2.27× faster. The two kernels are about equally efficient (61% against 65% of bound), so in this comparison the time gap follows the byte ratio. Launch geometry is not equalized between the two kernels as shipped. Section 3.4 recovers 11.7% of the Planes14 time by fusion, so the part of the gap due to bytes is somewhat under 2.27×. E8P- and IQ2-style codebooks hold at most 2<sup>16</sup> entries and fit in a lookup table. A codebook of 1.1 × 10<sup>14</sup> points does not, so we unfold it at load time into a 4.80-bit stream.
- **C4** The validity envelope, measured (§3.4, §3.5, §4). A no-weights control runs the same launches over the same shapes and reads no weight bytes. The trellis kernel runs faster than this control, so our launch geometry sets that time, not the card. Split term by term, the gap to the DRAM floor has 39% in launch geometry. Fusing q/k/v and gate/up (144 launches instead of 252) recovers 11.7% of the Planes14 kernel time and 1.061× end to end on the served path. On a second memory hierarchy (A100) every lattice arm is slower than FP16. We measure end-to-end serving at three model sizes.

With the same output head in both arms, the kernel and format gain 1.11×, 1.29× and 1.41× end to end at 4B, 8B and 14B. With an int8 output head the served 4B configuration reaches 87.0 tok/s in 2.60 GB of VRAM (§4). At 4B, two bits cost ×1.384 perplexity and 14.7 MMLU points, while a 4-bit baseline keeps full quality. The deficit shrinks at 8B and 14B, but three points support no scaling law (§5, Appendix A). Every figure is regenerated from CSV files committed with the source, and the build checks the tables against those files.

## 2 The fused multi-shell decoder

### 2.1 What a Λ24 index is

LLVQ quantizes weights in blocks of 24. Each block is normalized, and its direction is snapped to the nearest point of the Leech lattice Λ24 inside the ball Λ24(12) (squared norm ≤ 2 · 12 in the standard scaling). The ball holds 𝑁 = 111 043 117 458 000 points, so a direction index costs ⌈log2 𝑁⌉ = 47 bits. One gain bit selects one of two per-tensor magnitude centroids. A block costs 48 bits, a code rate of 2.000 b/weight.

Three conditions tied to the binary Golay code G24 [5] define a lattice point in $\sqrt{8}\,\Lambda_{24} \subset \mathbb{Z}^{24}$. Its coordinates are all even or all odd, the coordinates in a fixed residue class mod 4 support a codeword, and a sum condition holds mod 8. Every point of the ball falls in one of 301 classes. A class is an orbit under coordinate permutation and admissible sign changes, fixed by a codeword weight, a magnitude multiset and a coset. Format v1 enumerates the classes in a fixed order, then the arrangements and signs within each class. The index is a bijection, and a test pins a fingerprint of the whole map, down to its mixed-radix composition orders. By full multi-shell we mean all 301 classes of the Λ24(12) ball. We do not enumerate its 1.1 × 10<sup>14</sup> points as a lookup table.

### 2.2 Unfolding at load time

The encoder, a nearest-neighbor search over 1.1 × 10<sup>14</sup> points, runs offline once per model and may take hours. The decoder runs inside every matvec. At the 2-bit rate the codebook spans eleven shells and 301 classes, and a branch per class would diverge across every warp. The kernel of the original paper decodes a single shell (𝑚 = 3).

We never decode the 47-bit index in the matvec. At load time an offline transcoder expands each block once into a record of decoded fields: the class identifier, the gain bit, the sign mask, and the magnitude level of each coordinate, stored as one-hot masks (SLOT32) or as binary bit planes (PLANES14). Figure 1 draws the four records of §3 to bit scale. The kernel reads a record with shifts and masks, and every lane runs the same instruction sequence whatever its class. The decode is therefore free of divergence. The price is the in-VRAM rate of §3, since the unfolded PLANES14 record is 112 bits wide where the index it replaces is 48.

### 2.3 The kernel

The left panel of Figure 2 follows one warp through the PLANES14 kernel. Each warp computes one output row, so a 256-thread CTA holds 8 rows and the grid holds 𝑑out/8 CTAs. A separate kernel first rotates the activation with a Walsh–Hadamard transform in the shared memory of a single block, which sets the bound of §6. The matvec stages 𝑥 in shared memory in tiles of 128 blocks (12 288 bytes), with two barriers per tile. Within a tile, lane 𝑗 owns block 𝑗lo + 𝑗 and steps by 32.

A lane reads its record through a window of four words. The record starts at byte 14𝑏, which is ≡ 0 or 2 (mod 4), so the shift within a word is 0 or 16 bits and the 16 + 106 payload bits fit in 128 (SLOT32 needs five words). The level of coordinate 𝑖 is 𝑝0[𝑖] | 𝑝1[𝑖]≪1 | 𝑝2[𝑖]≪2. It selects one of the class’s values, at most five, through a predicated tree instead of an array indexed at run time, so the kernel uses no local memory. A sign flip and a fused multiply-add on 𝑥[𝑖] follow, into one of four independent accumulator chains. After the last tile a shuffle butterfly sums the warp. Lane 0 then writes 𝑦 = acc · 𝑟 + tail · 𝑥, where 𝑟 is the row scale and the tail is the columns past the last full block, kept in f32 (KeepExact).

The class table holds 512 records of 24 bytes (five f32 levels and a count), 12 KB in all. It has more entries than the 301 classes so that a 9-bit identifier cannot index out of bounds, and the kernel reads it through L1 as a const-qualified global pointer. Constant memory would serialize the 32 distinct addresses a warp issues. The gather costs 0.041 ms per token (§3.4). Every point of a shell has the same norm, so the normalization to a unit direction is a constant per class, folded into the stored levels. The multi-shell rescaling of Appendix G of the original paper is then one multiply per block. The compiler reports 40 registers and no local memory for the kernel, and the controls and competitors use 31 to 56 (Table 12).

The right panel of Figure 2 shows how the 2-bit competitor decodes. A 16-bit state slides over the bitstream by 4 bits per step, so consecutive states share 12 bits. One hash and one lookup in a 512-entry table give two weights. Nothing is unfolded, and on the same 252 matrices this kernel reads 0.91 GB where PLANES14 reads 2.18 (§3.3).

### 2.4 Verification

Lattice decoders fail silently. A wrong sign convention or a swapped enumeration order gives plausible weights and a ruined model, so we use three defenses.

- The transcoder from format v1 to the four byte formats of §3 is checked bit-exact on all 150 681 600 blocks of the artifact. Mutation testing hardened its tests (∼25 mutants killed).
- Every output row is checked against f64 before any timing. Each benchmark compares every output row of every arm (1 105 920 rows) with an independent f64 reference, at a tolerance of $10^{-5} \cdot \sum |w \cdot x|$. Our arms measure 2.2 to 3.4 × 10<sup>−8</sup>. The two arms that store a binary16 output (the 4-bit competitor and cuBLAS) are held to 10<sup>−3</sup> and measure 5.8 × 10<sup>−5</sup> and 5.7 × 10<sup>−5</sup>.
- Exact combinatorial invariants pin the lattice code upstream: the kissing number 196 560, the coefficients of the theta series, and the sum of class cardinalities 𝑁(13) = 280 974 212 784 720, which no incorrect enumeration constraint reproduces.

**Figure 1:** The four decoded-field records to bit scale, with field widths, stride, and read window in 32-bit words. SLOT32: 106 bits at 𝐿 = 4 to 130 at 𝐿 = 5, five-word window, a per-group base table as side channel. PLANES14: 112 bits at a uniform 14-byte stride, four-word window, no side channel. PLANES12X: 96 bits in three aligned words, plus a per-matrix exception table holding the exact PLANES14 record of every five-level block (3.38% of blocks), applied in the same launch. GOLAY70: 72 bits, a 16 KiB codeword table (4 096 × 24 bits), and an exception table for the blocks its in-class 2-bit code cannot hold (7.44%). Right: kernel b/weight and speed against FP16; the GOLAY70 speed is the hoisted decoder’s (Table 1). Data: echelle-formats.csv.

**Figure 2:** Two decodes of a 2-bit weight stream on the same matvec shapes. Left: one warp of the PLANES14 kernel, activation to output row; shaded boxes are objects held in memory. Right: the QTIP kernel as ported, a 16-bit state sliding over the stored bits and a lookup in place of an unfolded record. Byte counts are one token over the 252 projections of Qwen3-4B; register counts are the compiler’s. Data: echelle-formats.csv.

## 3 VRAM layouts: the in-VRAM rate as a design axis

Which models fit on a GPU depends on the rate of the format the kernel reads. That rate differs from the rate on disk (2.07 b/weight effective, §5). This section maps it on one card with ten arms: four byte formats of ours read by five decoders, a deployed 4-bit kernel, a deployed 2-bit kernel, FP16 and cuBLAS controls, and a control kernel that reads no weights. All ten run in one process, and their bytes are counted the same way.

### 3.1 Protocol

All arms run in one process on one NVIDIA L40S and push one token through the 252 projections of Qwen3-4B (decode-phase GEMV, batch 1). The ten arms are interleaved in a fixed dispatch order over 7 rounds, and the first 2 rounds are discarded. Every speedup is the median of the per-round ratios against the FP16 control, given with its min-max range. Every output row of every arm is checked against f64 before any timing (§2). Bytes are counted as the kernel streams them per matrix: payload, exception side channels, f32 tail columns and per-row scales. The 4-bit competitor bills no tail, which understates our arms. We do not separate effects smaller than a range, and a second decimal reads as dispersion. The acceptance criteria for each layout were fixed and timestamped before measuring. Appendix B lists them and the two phases of the run, and Table 12 shows per arm what is held equal and what is not (payload provenance, grid, output type, billing, verification threshold).

### 3.2 The layout scale

Table 1 lists the ten arms, and Figure 3 plots them against the byte bound, the speedup 16/𝑏 that an arm at rate 𝑏 would reach at the bandwidth of the control. The of bound column gives the achieved bandwidth as a fraction of the control’s, and it is the quantity that compares across rates.

**Table 1:** The layout scale: one token through the 252 projections of Qwen3-4B, one L40S, ten arms in one process, median of per-round ratios with min-max ranges. *Of bound* is the achieved bandwidth as a fraction of the control’s 661 GB/s; a ratio against FP16 is mechanically higher for the arm that reads least. The control is our own FP16 matvec; cuBLAS on the same weights runs at 1.02× its speed. The no-weights control runs the same 252 launches and reads no weight bytes; its 0.07 GB are the f32 tail columns and row scales that the accounting bills on every arm of ours. Bytes are counted as the kernel reads them; the whole-model bits per parameter of §5 use a different denominator. Data: echelle-formats.csv.

| Kernel | b/weight | GB | med. ms | GB/s | of bound | vs FP16 | status |
|---|---|---|---|---|---|---|---|
| FP16 (control) | 16.000 | 7.27 | 10.994 | 661 | — | 1.00× | |
| FP16 via cuBLAS | 16.000 | 7.27 | 10.830 | 672 | 102% | 1.02× [1.02–1.02] | checks the control |
| SLOT32 | 5.510 | 2.50 | 5.820 | 431 | 65% | 1.89× [1.89–1.89] | baseline layout |
| PLANES14 | 4.804 | 2.18 | 5.103 | 428 | 65% | **2.15×** [2.15–2.16] | **served** |
| PLANES12X | 4.342 | 1.97 | 5.492 | 359 | 54% | 2.00× [2.00–2.00] | best exact rate |
| GOLAY70 | 3.589 | 1.63 | 8.187 | 199 | 30% | 1.34× [1.34–1.34] | below criterion |
| GOLAY70, hoisted | 3.589 | 1.63 | 6.182 | 264 | 40% | 1.78× [1.77–1.78] | below criterion |
| AWQ w4g128 | 4.179 | 1.90 | 3.252 | 584 | 88% | 3.38× [3.37–3.38] | 4-bit competitor |
| QTIP 2-bit | 2.000 | 0.91 | **2.246** | 405 | 61% | 4.89× [4.89–4.90] | **2-bit competitor** |
| No-weights control | 0.159 | 0.07 | 2.306 | 31 | 5% | 4.77× [4.76–4.77] | our launch geometry |

**Figure 3:** Speedup over FP16 against in-VRAM rate. The min-max ranges over kept rounds are smaller than the markers (Table 1). The dashed hyperbola is the byte bound, the speedup an arm at that rate would reach at the bandwidth of the FP16 control on the same shapes. An arm’s fraction of its byte bound is its height as a proportion of that curve, which is why the axis is logarithmic. The horizontal rule is the no-weights control, our launch geometry over the same 252 launches. The arrow goes to the hoisted GOLAY70 decoder, at unchanged stored bytes. Data: echelle-formats.csv.

**SLOT32.** This layout stores the decoded fields at fixed offsets in a byte-aligned record of 9 + 1 + 24𝐿 bits: the class identifier, the gain bit, a 24-bit sign mask and one 24-bit one-hot mask for each non-zero magnitude level. The kernel reads a fixed window of five words (20 B) per block, an alignment the format guarantees. It is the simplest format free of divergence and runs at 1.89× FP16. At 5.510 b/weight it takes more memory than a 4-bit format.

**PLANES14.** This layout replaces the one-hot level masks with three binary bit planes. A block carries three to five magnitude levels, so three bits name the level of each coordinate, where one-hot coding spent up to four 24-bit masks. The record is 112 bits at a uniform 14-byte stride and is read through a four-word window, with no cap on levels and no base pointers. The rate drops to 4.804 b/weight. With bit-identical decoded content, PLANES14 runs 1.14× faster than SLOT32 [1.13–1.15 across jobs] and 2.15× faster than FP16. Bandwidth is unchanged, 431 to 428 GB/s, so time falls with bytes and the record is not what limits the kernel (§3.4).

**PLANES12X.** This layout adds a sparse overlay. Blocks with at most four levels take a 12-byte record of two planes. The 3.38% of blocks with five levels keep their exact 14-byte PLANES14 record in an exception table per matrix, and extra CTAs in the same launch add the correction $\text{(exact} - \text{approx)} \cdot x$. Reconstruction is bit-exact. Capping the level count at four instead, a plain 12-byte format at about 4.1 b/weight, costs +4.75% perplexity, enough to fall behind QTIP. The overlay reaches 4.342 b/weight at 2.00× with no change in quality. Its fraction of the byte bound falls from 65% to 54%, although the record is still read with shifts and masks. The cost comes from the second, irregular stream, which is the exception table and the correction CTAs that apply it.

**GOLAY70.** This layout removes the sign mask. The signs on the codeword support are fixed up to the Golay coset, so a 12-bit codeword rank replaces the 24 sign bits. The record is 72 bits at a 9-byte stride, 3.589 b/weight. Reconstruction is exact on all 150,681,600 blocks of the artifact, with an exception table for the 7.44% of blocks that the in-class two-bit code cannot hold. To recover the signs the kernel must determine the coset of each slot, and it is then no longer bandwidth-bound. It reaches 199 GB/s, 30% of its byte bound and 1.34×, below the 1.6× criterion of Appendix B. A second decoder hoists the coset logic into a prologue per block of about a dozen integer operations, which leaves three mask tests and a negation per slot, at unchanged stored bytes. It reaches 264 GB/s, 40% of bound and 1.78×, below the 2.0× criterion of Appendix B (the speed of PLANES12X). Neither decoder is served, and both stay as points on the curve.

**The scale is not linear.** A bit saved is time saved while the kernel is bandwidth-bound on this card (§3.5) and the decode that saves it stays shifts and masks over one stream. For the lattice codes here the curve bends between 4.8 and 4.3 b/weight, where a second, irregular stream (the exception side channel) enters. It collapses at 3.6, where the decode is no longer shifts and masks.

These four layouts are what remained of a wider sweep, and we measured the floor of the shifts-and-masks regime instead of assuming it. A variable-width layout reaches 2.40 b/weight and reads 1.09 GB on the same matrices, half the 2.18 of Planes14. Its output is bit-exact against the f64 reference on all 1,105,920 rows. In a separate run at a pinned commit its decode runs at 25 GB/s, 0.25× FP16, a factor 6.4 below the 1.6× floor. That decode needs two binomial walks, a Golay word, a parity repair and three sign rules, arithmetic the served layouts avoid. Two other routes below Planes14 are closed by their decode, not by their bytes. Transposing the planes into a byte-sliced record removes the byte rounding, but the record grows once it is aligned to the warp. Decoding the on-disk index in the kernel (3.04 b/weight) brings back the serial, data-dependent decode that the load-time transcoder removes. The four served layouts sit at the rates where a byte saved is still time saved.

### 3.3 Where deployed 4-bit and 2-bit kernels sit

**The 4-bit arm.** It is the AWQ w4g128 GEMV kernel [16], ported unchanged into the harness with its own grid and its own binary16 output, and timed in the same rounds as ours. Its payload is our weights requantized to w4g128. That is sound for timing, since the kernel has no data-dependent branch, and it says nothing about quality. The kernel reads 4.179 b/weight, less than three of our four formats, so its 3.38× against FP16 is not the quantity to compare, and the fraction of the byte bound is. It is 88% for the 4-bit kernel against 65% for our best layout. w4g128 quantizes every column and bills no tail. Billing PLANES14 without its tail and row scales gives 63% instead of 65%, which widens the gap. We keep 65%, what the served format streams.

**The 2-bit arm.** It is the published QTIP inference kernel [27], fetched at a pinned commit (GPL v3, measured and not redistributed). It runs in its own launch geometry as shipped, with nothing tuned in either direction. Its payload is pseudorandom. That is sound for a fixed-rate code read by a kernel without data-dependent branches, and the arm claims nothing about quality. All 1 105 920 output rows pass the f64 check at our tolerance of 10<sup>−5</sup>, with a worst error of 5.4 × 10<sup>−8</sup>. In the same phase, process and shapes, the QTIP kernel runs **2.27×** [2.27–2.28] faster than PLANES14. It is the only ratio between two arms in the paper. The bench prints ratios against FP16, so we form this one from the two medians and widen its range outward by the min-max of both arms.

**Bytes explain the gap.** Both formats store 2.000 bits of code per weight on disk, and their quality is comparable at matched code rate, each in its own harness (Table 7, §5). On the same matrices the trellis kernel reads 0.91 GB where PLANES14 reads 2.18. The byte ratio is 2.40× for a time ratio of 2.27×, with the two kernels converting 61% and 65% of their byte bounds. At about equal efficiency the time gap follows the traffic gap, and the load-time unfolding of §2 sets the traffic. A 16-bit trellis state fits in a lookup table (a 2 KiB LUT), and table codebooks such as the E8P of QuIP# hold 2<sup>16</sup> entries. A codebook of 1.1 × 10<sup>14</sup> points does not fit. The lattice index is therefore unfolded into a stream of bit planes at 4.80 b/weight, and the kernel pays for those bytes at memory speed.

**The no-weights control.** The last row of Table 1 runs the same 252 launches over the same shapes, reads no weight bytes, and takes 2.306 ms. The QTIP kernel does the same 252 projections, reading 0.91 GB, in 2.246 ms. That is 2.6% less, against a resolution of 0.36%. The control is therefore a bound on our launch geometry (one warp per output row across 252 launches), and a kernel shaped differently can run under it.

The fraction of the byte bound compares an arm with 16/𝑏 times the control. It can be read only while 16/𝑏 stays below the no-weights control, which means 𝑏 > 16/4.77 = 3.35 b/weight. At 2.000 b/weight the QTIP byte bound is 8.00×, against a control at 4.77×, so the metric saturates. At 2 bits, time is the quantity to compare.

### 3.4 Attribution to the DRAM floor

The instrumented job carries its own FP16 control, 7.27 GB at 662 GB/s (a rounding step from the 661 of Table 1; floor and time come from one process). At that bandwidth the 2.50 GB that SLOT32 reads put its DRAM floor at 3.78 ms, and the instrumented arm takes 5.82 ms. The gap of **2.04 ms** belongs to the kernel. Three control kernels, each adding one stage, and one occupancy experiment split it into terms (Figure 4). Unmasked latency and occupancy take 0.803 ms (39%), and streaming the payload through the five-word window takes 0.681 ms (33%). The residual decode, the 24 shared-memory reads of 𝑥 and the gather from the class table take 0.396, 0.118 and 0.041 ms. The occupancy experiment shows the mechanism shape by shape. The L40S holds about 852 resident CTAs (142 SMs × 6). The 𝑘 and 𝑣 projections (𝑑out = 1024) launch 128 of them, a 15% fill, and reach 157 GB/s against 469 for the best-filled shape (𝑑out = 9728), 1.06× FP16 on those two shapes.

**Figure 4:** Attribution of the 2.04 ms between SLOT32 (5.82 ms) and its DRAM floor (3.78 ms at the control’s 662 GB/s). The terms come from subtracting control kernels, not from a hardware profile, and the residual-decode term is what remains. CUDA events bound the host share at 0.1–0.2% of wall time on every arm, so the latency term is gaps on the stream and not host submission. The marked segment is the term recovered by fusing 𝑞/𝑘/𝑣 and gate/up. Data: attribution-slot32.csv.

Launch geometry alone recovers the largest term. Fusing 𝑞/𝑘/𝑣 and gate/up into launches with concatenated rows takes the model from 252 kernels to 144. In the process of Table 1 it returns 0.796 ms (13.7%) on SLOT32 and 0.594 ms [0.586–0.596] (11.7%) on PLANES14. The output is bit-identical on the 921 600 rows the fusion touches (𝑜 and down are unchanged), and the bytes read are identical. We form no ratio against FP16 from it, because the FP16 arm has no fused counterpart.

The fused geometry is on the served path, where it is worth 1.061× [1.050–1.069] end to end on the 4B. Both arms run in one process from one NVRTC translation unit and differ only in the launch count. The rotation hoist is on in both, and a fused group counts as one site. The gate is token identity, not a tolerance. The two arms emit the same 128 greedy tokens and part from the dense engine at the same token, 89. The table that names the gain centroids of each row costs four bytes per fused row, 0.008 b/weight. Table 2 keeps one configuration across the three sizes and reports the unfused path; only the 4B was timed again fused.

The 2.15× of Table 1 is therefore not a bound set by the format. Its largest term is launch geometry, which does not depend on the record format, and 11.7% of the PLANES14 time is already recovered. Section 3.3 reaches the same reading from the two competitors.

### 3.5 A second memory hierarchy

A byte saved becomes time saved only while the kernel is bandwidth-bound, so the scale of §3.2 describes a pair, a format and a memory hierarchy. We ran nine of the arms again from the same binary and artifact on an NVIDIA A100 (HBM2e, sm_80), against the L40S of Table 1 (GDDR6, sm_89). The 2-bit competitor has no A100 point. Kernels are compiled for the target at startup, their text is unchanged, and the f64 check returns the same worst errors on both cards. Figure 5 joins the achieved bandwidth of each arm on the two cards.

**Figure 5:** Achieved GB/s per arm on the L40S (filled) and the A100 (hollow), joined; vertical rules mark FP16 and cuBLAS on each card. Ratios against FP16 are formed on each card against its own control. Data: echelle-formats.csv, echelle-formats-a100.csv.

Every lattice arm is slower than FP16 on the A100. PLANES14 runs at 0.79× where it ran at 2.15×, and absolute bandwidths show why. All lattice arms slow down on the card with more bandwidth, PLANES14 from 428 to 250 GB/s, while FP16 makes use of the HBM (661 to 1052 GB/s) and so does cuBLAS (672 to 1204). The no-weights control goes from 4.77× to 1.68× FP16, and its absolute time grows by ×1.78 (2.306 to 4.107 ms). SM clocks, sampled once a second through the bench, explain it. Both cards run pinned at their maximum boost, 2 520 MHz on the L40S and 1 410 on the A100, with no throttling; the only active clock-event reason is the idle gap between kernels. These clocks equal the datasheet boost clocks [21, 22]. The ×1.78 slowdown is the clock ratio of 1.79. A geometry of one warp per row is bound by instruction issue and not by DRAM, so its decode throughput per SM stays the same while the memory ceiling rises. This evidence comes from clocks; the counters that would give an occupancy profile are disabled on this platform. The 4-bit competitor stays above FP16, at 1.82× down from 3.38×.

The ordering carries over. PLANES14 leads, the two GOLAY70 decoders trail, and the hoisted decoder beats the first one on both cards. The headline result holds only in the bandwidth-bound regime. On an HBM-class card, expect the ordering of Table 1 and none of its ratios.

## 4 End-to-end integration

**Setup.** The served path is a decode-phase GEMV at batch size 1. A prompt of ℓ tokens is processed as ℓ matrix–vector products (no prefill GEMM), the activation rotation runs on CUDA only, and VRAM figures count weights only (§6). Decoding is greedy on a single L40S, on Qwen3-4B unless another size is named. The fused PLANES14 kernel replaces the 252 linear projections of candle 0.9.2 [13], a Rust inference engine. The stored weights are incoherence-rotated, so a rotation kernel, checked bit-exact on device, runs before each projection. The embedding table (9.7% of the model, outside the 2-bit format) is int8 with per-group scales, and it is measured free on both quality metrics (§5). On top of the row-level f64 check of §2, the correctness gate is token agreement. The two engines emit identical greedy tokens for 88 positions, then part at token 89 on a tie-break. The divergence comes back at the same position in every invocation, both continuations stay fluent after it, and a 32-token run shows none.

**Table 2:** End-to-end decode on one L40S, 128 greedy tokens, three model sizes. The bold same-head series is the kernel-and-format measurement; the served series includes the output-head replacement that both arms could adopt. Medians of five timed generations with min-max ranges; ratios are quotients of medians (arms never coexist). The dense arm is timed again in each invocation (medians within 0.1 tok/s), and ratios are formed within one invocation. The 4B (2.60 GB) and 8B (5.45 GB) VRAM cells are the nvidia-smi card reading from the quality-campaign invocations; the 14B cell (9.39 GB) is a runner host byte count of weights only, from the serving run. The byte-exact host figures are 2.595 GB for the 4B (the 5.162 b/param of §5) and 5.41 GB for the 8B. Data: campagne-finale.csv, tableau-8b.csv, and the journal of the serving runs for the 14B row.

| Size | same f16 head: dense tok/s | same f16 head: fused tok/s | same f16 head: gain | served (int8 head): fused tok/s | served (int8 head): gain | VRAM (GB): dense | VRAM (GB): served |
|---|---|---|---|---|---|---|---|
| 4B | 43.5 [43.4–43.6] | 48.3 [48.1–48.3] | **1.11×** | 87.0 [86.8–87.0] | 2.00× | 8.04 | 2.60 |
| 8B | 26.5 [26.4–26.5] | 34.1 [34.0–34.1] | **1.29×** | 68.2 [68.2–68.3] | 2.57× | 16.38 | 5.45 |
| 14B | 17.0 [17.0–17.0] | 23.9 [23.8–24.0] | **1.41×** | 43.3 [43.2–43.4] | 2.55× | 29.54 | 9.39 |

**The output head.** The dense arm spends 26.7 ms per token in the output head, twice the cost of its 36 transformer blocks (Table 3). A tensor primitive causes it. The head computes $hW^{\top}$ through the broadcast matmul of the engine, and the rank-2 right-hand-side path of that matmul copies the vocabulary table, transposed, on every token, roughly 0.8 GB at this vocabulary. The source of the primitive marks this path as provisional. An int8 head kernel that reads its 413 MB in place brings the phase from 25.9 to 0.6 ms. The copy grows with the vocabulary projection. It is 1.24 GB per token on the 8B (hidden size 4096, untied head), where the same replacement doubles throughput (34.1 to 68.2 tok/s). The Linear layer of the engine folds leading dimensions into the row dimension and never takes this path, so the engine’s stock models do not pay for the copy. Our dense baseline does, because it calls the primitive directly. The kernel comparison below therefore keeps the head identical in both arms.

**Table 3:** Per-token phase attribution, sync-bounded medians in ms per token. Phases attribute time, but their sum is not a throughput. Data: phases.csv.

| Phase (ms/token, median) | dense f16 | fused f16 head | fused q8 head |
|---|---|---|---|
| embedding | 0.026 | 0.025 | 0.017 |
| transformer blocks | 13.291 | 10.439 | 10.432 |
| lm_head | 26.672 | 25.886 | **0.598** |
| argmax + misc | 0.101 | 0.097 | 0.078 |

**Two formulations.** Table 2 reports each size twice. End to end, the served 4B engine reaches 87.0 tok/s against 43.5 for the dense engine, a 2.00× gain. Most of that gain is the head replacement, which the dense arm could adopt too. The fenced phases of Table 3 cannot isolate its share, because synchronization serializes work that the real decode overlaps. The second formulation keeps the f16 head identical in both arms and measures the kernel and format alone: 1.11× at 4B (48.3 against 43.5 tok/s), 1.29× at 8B and 1.41× at 14B. This series grows monotonically with model size. The served series (2.00, 2.57, 2.55) does not, because its denominator includes a head path whose cost changes with the vocabulary projection. The 14B can be served only after the shared-memory bound of the rotation kernel is raised by opt-in (§6). Its 128 greedy tokens match those of the dense arm, as do the 8B’s. Its memory ratio is direct, 3.14× less (9.39 against 29.54 GB, two host-side byte counts by the same runner), and the same reading lands 0.38% from the byte-exact whole-model rate of §5.

**What quantization buys inside its own stack.** We also timed the official 4-bit checkpoint in its own engine (vLLM 0.26.0, same L40S, same prompt token ids and 128-token protocol), with the f16 model as the control inside that engine. Quantization buys 2.413× there, [2.412, 2.414], against 1.11× here. The two f16 controls differ (83.09 against our 43.5 tok/s), so we report the two within-stack ratios side by side and never divide one by the other.

## 5 Evaluation

**Protocol.** All quality numbers come from one harness on one machine (NVIDIA L40S), in f16 on both sides, and token-level fingerprints must match across arms. Perplexity is scored on the WikiText-2 test split [20] at context 4096 over its first 12 non-overlapping windows, 49 140 scored tokens. The 12 windows are a prefix of the test split. MMLU [12] uses 2 280 questions, 40 per subject drawn with a fixed seed, micro-averaged as in the source paper. Appendix B gives the two fingerprints. The FP16 arm validates the harness, with 70.32 ± 1.28 on Qwen3-4B [24] against the 70.2 that the source paper reports [30]. The quantized weights are the sealed artifact. It holds 47-bit indices plus one gain bit, produced by the error-propagating GPTQ loop with shape–gain coding and input rotation and calibrated on 131k tokens of C4 [25]. The source paper calibrates on 6 100 sequences of DCLM-edu, roughly two orders of magnitude more tokens. Every score is taken on the written file. Table 5 lists the five rates this paper uses, with their denominators, and we never subtract or divide one by another.

**Table 5:** The five rates of this paper and their denominators. A comparison is valid only within one row. Values are those of the published 4B.

| Rate | Denominator | Value (4B) | Includes |
|---|---|---|---|
| Code | quantized weights | 2.000 | 47-bit index + 1 gain bit |
| Effective | quantized weights | 2.07 | + f32 tail columns, row scales |
| File | quantized weights | 2.17 | as written: headers, f64 centroids |
| Kernel (served) | streamed projection weights | 4.804 | unfolded payload + tail + scales (§3) |
| Whole-model | all parameters | 5.162 | embedding and head included |

Columns 3 and 4 of Table 4 serve the same quantized linears. The transcoding is a proven bijection of decoded content on all 150 681 600 blocks, every output row is checked against f64 before any timing (§2), and both engines emit identical greedy tokens up to a tie-break. The only lossy change on the served path is the int8 embedding, and the table shows that it moves perplexity and MMLU within sampling noise. On the whole-model row of Table 5, the served 4B takes 5.162 b/param against 5.302 for the official AWQ checkpoint. On the kernel row the same competitor reads less than we do (4.18 against 4.80).

**Table 4:** The 4B campaign: one harness, matching token fingerprints across arms.<sup>†</sup> AWQ runs in its own engine (speed incomparable, §4); its VRAM figure is that engine’s accounting.<sup>‡</sup> Quality scored on the 1.41 GB file with the int8 embedding pre-baked; speed and VRAM measured from the 1.77 GB sealed file with the same quantization applied at load, verified bit-identical against those bytes.<sup>§</sup> VRAM provenance as in Table 2; the byte-exact host figure is 2.595 GB (the 5.162 b/param above). Data: campagne-finale.csv.

| | FP16 | AWQ 4-bit | LLVQ (no kernel) | LLVQ fused (ours) |
|---|---|---|---|---|
| disk | 8.04 GB | 2.67 GB | 1.77 GB | 1.41 GB<sup>‡</sup> |
| VRAM | 8.04 GB | 5.30 b/param<sup>†</sup> | 8.04 GB | 2.60 GB / 5.162 b/param<sup>§</sup> |
| throughput | 43.5 [43.4–43.6] | —<sup>†</sup> | 43.5 [43.4–43.6] | 87.0 [86.8–87.0] |
| ppl (WikiText-2) | 12.2369 | 13.5207 (×1.105) | 16.9422 (×1.384) | 16.9358 (×1.384) |
| MMLU micro (%) | 70.32 ± 1.28 | 70.04 ± 1.25 | 55.59 ± 1.35 | 55.70 ± 1.35 |

**What 2 bits cost on this artifact.** Against FP16 the 4B pays ×1.384 in perplexity and −14.6 MMLU points on the served int8 arm, and −14.73 on the sealed artifact. The two differ by less than either sampling error. Every paired statistic below uses the sealed artifact, because its per-question dumps are the ones committed. Paired intervals are oriented as FP16 minus the quantized arm, so a positive value is a loss. They come from subject-stratified paired bootstraps over the same 2 280 questions. The 4-bit arm loses +0.27 [−1.63, +2.13], an interval that contains zero, against +14.73 [+11.98, +17.47] for the 2-bit arm. The loss is concentrated in subjects that need reasoning. Abstract algebra and professional accounting fall to 25%, chance level, while European history, international law and high-school psychology stay at or above 80%. On a 4B model, 4 bits wins on every axis except disk and served footprint.

**Three model sizes.** Table 6 covers the second model. A third, Qwen3-14B, was quantized under the same configuration and scored in the same harness. Figure 6 shows the three side by side, and Table 10 (Appendix A) gives the cells. The direction holds on both axes, with sealed-artifact arms throughout. The perplexity ratio falls ×1.3845 → ×1.2201 → ×1.1894. The paired MMLU loss against FP16 falls 14.73, 10.57, 6.85 points, and the paired gap to the 4-bit baseline falls 14.45, 7.49, 6.09 points. Read as excess over FP16, perplexity falls by 42.8% [−51.8, −33.5] on the first step and 13.9% [−22.8, −4.9] on the second, with intervals from pairing the 12 windows across sizes. The intervals give different answers, metric by metric, to whether the second step is smaller than the first, and the answer depends on the calibration draw (Appendix A). We publish no scaling law from three models.

**Table 6:** The 8B campaign: same harness, fingerprints, codebook and calibration as the 4B, so that model size is the only variable. Column 3 is the sealed artifact with f16 heads, the arm behind every paired statistic; column 4 is the served configuration. Qwen3-8B unties its embedding from its output head, so the served path stores both tables as int8, measured free: perplexity identical to four decimals.<sup>†</sup> As in Table 4; no vLLM timing exists for this checkpoint, which pins no revision. Data: tableau-8b.csv.

| | FP16 | AWQ 4-bit | LLVQ fused, f16 heads | LLVQ fused, int8 heads (ours) |
|---|---|---|---|---|
| disk | 16.38 GB | 6.10 GB | 4.32 GB | **3.16 GB** |
| VRAM | 16.38 GB | 6.10 GB / 5.96 b/param<sup>†</sup> | 6.62 GB / 6.46 b/param | **5.45 GB / 5.32 b/param** |
| throughput | 26.5 [26.4–26.5] | —<sup>†</sup> | 34.1 [34.0–34.1] | **68.2 [68.2–68.3]** |
| ppl (WikiText-2) | 8.9899 | 9.4211 (×1.048) | 10.9682 (×1.220) | 10.9682 (×1.220) |
| MMLU micro (%) | 76.08 ± 1.21 | 73.01 ± 1.26 | 65.52 ± 1.31 | 65.63 ± 1.31 |

**Figure 6:** Three models, one configuration, one harness, matching token fingerprints on all nine arms. Left: perplexity excess over the reference with paired 95% intervals over the 12 windows. Middle: MMLU gaps in points, subject-stratified paired bootstraps over the same 2 280 questions. Right: whole-model b/param, embedding included, for the served configuration and the official AWQ checkpoint, with the embedding share annotated. Cells in Table 10. Data: ppl-appariee.csv, mmlu-appariee.csv, echelle-4b-8b.csv.

**What one calibration draw is worth.** Three requantizations of the 4B that differ only in the calibration draw (same corpus, configuration and evaluation fingerprint) give perplexities of 16.74, 15.88 and 15.10, a range of 10.3% of the median. Window by window, every pairwise difference is separated from zero (𝑡 = 4.5, 10.9, 7.7). The published artifact (16.94) lies above all three. It is not a fourth draw from the same distribution, since it was calibrated on a contiguous prefix read from a different C4 shard. Absolute degradation figures at this calibration budget carry that variance, and comparisons on a fixed artifact do not.

**The loss of the 4-bit baseline.** In the same orientation the 4-bit loss against FP16 is +3.07 points at 8B, [+1.61, +4.69], an interval that excludes zero. At 4B (+0.27, above) and at 14B (+0.76, [−0.65, +2.17]) the intervals contain zero. The finding is specific to the 8B and implies no monotone trend.

**Memory at three sizes.** Whole-model b/param, embedding included, is below the official AWQ checkpoint at every size: 5.162, 5.322 and 5.106 against 5.302, 5.956 and 5.404, margins of 2.6%, 10.6% and 5.5% (Figure 6, right). The margin is not monotone and shows no trend. It follows the embedding share (9.7%, 15.2%, 10.5%), a table that AWQ leaves in FP16 and we store as int8. At 8B the trade is 7.49 MMLU points against 10.6% of VRAM and half the disk.

The served default is Planes14. Planes12x, the layout with the sparse overlay, is wired into the same runner and serves the 4B at 85.0 tok/s [84.7–85.1] in 2.36 GB. That is ×1.96 the dense arm with 3.41× less card memory, and its greedy tokens match the dense arm’s up to the same tie-break. It gives up about 2% of the throughput of Planes14 for a smaller footprint, the most compact served configuration we measured.

**Published 2-bit results, each under its own protocol.** Table 7 sets the sealed arms beside the results of the source paper at matched code rate, 48 bits per 24-weight block on every 2-bit row. At 4B our ×1.38 is level with QTIP and with the LLVQ line at 0 gain bits (×1.37), and behind the line at 2 gain bits (×1.25). At 8B (×1.22) we trail both LLVQ lines and lead QTIP (×1.24). The 4B MMLU shortfall (55.59 against 60.7, on a baseline our harness reproduces to 0.12 points) is wider than the perplexity suggests. No difference carries an error bar, because the source paper publishes none and question samples differ across papers.

**Table 7:** Sealed-artifact arms beside the 2-bit results of the source paper on the same models (WikiText-2, context 4096, no fine-tuning). Rows 1 and 3–6 are transcribed from its Table 6; rows 2 and 7 come from Tables 4 and 6. Payload is the 2.000 code rate, 48 bits per 24-weight block; our effective rate is 2.07 (2.17 as written in the file), see Protocol. × is against the FP16 baseline of each harness. The source paper publishes no 8B MMLU and no error bars.

| Method, no fine-tuning | payload b/weight | Qwen3-4B ppl | Qwen3-4B × | Qwen3-4B MMLU | Qwen3-8B ppl | Qwen3-8B × |
|---|---|---|---|---|---|---|
| FP16 baseline, source paper | 16 | 12.41 | — | 70.2 | 8.99 | — |
| FP16 baseline, our harness | 16 | 12.2369 | — | 70.32 | 8.9899 | — |
| QuIP#/E8P12 | 2.000 | 21.15 | 1.70 | 48.6 | — | — |
| QTIP (3INST) | 2.000 | 17.04 | 1.37 | 57.4 | 11.17 | 1.24 |
| LLVQ shape–gain, 0 gain bits | 2.000 | 17.05 | 1.37 | 60.7 | 10.19 | 1.13 |
| LLVQ shape–gain, 2 gain bits | 2.000 | 15.54 | 1.25 | 59.3 | 10.82 | 1.20 |
| Ours: Λ24(12), 1 gain bit | 2.000 | 16.9422 | 1.38 | 55.59 | 10.9682 | 1.22 |

## 6 Limitations and validity envelope

**The validity envelope.** Table 8 states where the measurements hold and where they stop. Two rows need a comment. Quality is scored through the dense path, and the equivalence of the served path rests on the bit-exact transcoding and the row-level f64 checks of §2. Load-time unfolding fits inside a load that is still shorter than the dense arm’s, 122–131 s for the fused 4B with unfolding included against 186–188 s to read 8 GB of f16.

**Table 8:** The validity envelope: the domain each result was measured in, and the boundary past which it is not claimed.

| Dimension | Measured domain | Boundary |
|---|---|---|
| Phase, batch | decode-phase GEMV at batch 1; a prompt of ℓ tokens costs ℓ passes (five-token prompt end to end) | no prefill GEMM on the served path; time-to-first-token at long prompts unmeasured |
| Hardware | L40S: bandwidth-bound, byte savings convert to time | A100: every lattice arm below FP16 (§3.5) |
| Models | Qwen3 4B, 8B, 14B served end to end | 32B: rotation exceeds the shared-memory bound (Table 9) |
| Load | unfolding at load: 84 s (Planes14) and 404 s (Planes12x) on the 4B, 16 threads | unfolded stream not persisted; the cost recurs per process |
| Memory, platform | VRAM figures count weights only; rotation kernel is CUDA-only | KV cache excluded; served path NVIDIA-only |

**The MMLU deficit is unexplained.** The deficit of §5 appears at all three sizes. Three suspects are bounded. Output-side rotation has a near-zero marginal effect in the ablation of the original paper. A free-magnitude variant with a closed-form scale solve costs ×1.99 perplexity on a 0.6B proxy. Calibration volume (131k tokens, about 100× fewer than the original paper) is bounded on perplexity only: a contamination oracle recovers 1.6%, and a ×13 volume curve 1.2%. The leading untested suspect is the composition of the calibration set, not its volume. The source paper calibrates on DCLM-edu, a corpus curated for education and reasoning, where we use C4. Our perplexity excess reproduces the source (×1.38 against its ×1.37) but our MMLU shortfall does not. A calibration set curated for reasoning would leave that signature, since the loss is concentrated in subjects that need reasoning (§5). These data cannot tell a faithful reproduction of a method that loses reasoning quality at 2 bits from a bias introduced by C4 calibration. A requantization that matches the source calibration would settle it. Learned per-column scales and low-rank compensation remain untested.

**The trellis kernel is faster.** The kernel of the 2-bit competitor runs 2.27× faster than Planes14 in one process (§3.3). A tuning pass on either side could move that number, and we attempted none. The same gap stands against the batched 4-bit GEMM of Marlin and the 2-bit vector-quantized systems of §7, though we did not measure it here. Tetra [19], later work by the same author, removes the unfolding step. Its codebook on the same lattice is read by the GPU as stored, at 2.150 kernel bits per weight against 4.804 for Planes14.

**Batching.** The kernel is bandwidth-bound at batch 1 because each weight byte serves a single activation. A batched GEMM spreads each byte across rows, the regime in which the deployed 4-bit kernels already operate. Larger models change the embedding share and the tail-column overhead, and both enter the whole-model rate.

**Three points, no law.** The direction holds on three sizes and supports no scaling law (§5, Appendix A). The 70B class, the regime the memory argument targets, can be measured with this method and is not measured here.

**The rotated basis and the shared-memory limit.** Weights are stored in the incoherence-rotated basis, so every consumer applies the activation rotation, a Walsh–Hadamard transform whose ladder of barriers synchronizes one thread block. That block must hold the whole activation in shared memory, one f32 per coordinate, and the width that binds is the down_proj input (Table 9). The 14B needed the opt-in bound of 101 376 bytes, measured on the serving card. The 32B needs 102 400 bytes and misses that bound by 1 024 bytes, which no trimming on the host side can recover. Every layout of §3 calls the same rotation. Half-precision shared activations would halve the footprint, at an accumulation depth of order $\log_2 n \approx 14.6$ stages at 𝑛 = 25 600 whose cost we have not measured.

**Table 9:** Shared memory required by the Walsh–Hadamard rotation of the down_proj input (one f32 per coordinate), against the default and opt-in per-block bounds measured on the serving card.

| Model | intermediate size | shared bytes | vs. default 49 152 | vs. opt-in 101 376 |
|---|---|---|---|---|
| Qwen3-4B | 9 728 | 38 912 | fits | fits |
| Qwen3-8B | 12 288 | 49 152 | fits exactly | fits |
| Qwen3-14B | 17 408 | 69 632 | does not fit | fits |
| Qwen3-32B | 25 600 | 102 400 | does not fit | short by 1 024 bytes |

## 7 Related work

**Extreme low-bit weight quantization.** GPTQ [8] set up the error-propagating framework that most post-training methods refine. At 2 bits, vector and trellis codes replaced scalar grids. QuIP [3] introduced incoherence processing, QuIP# [26] added E8-lattice codebooks, and QTIP [27] reached the previous state of the art with trellis codes. LLVQ [30] improved on the quality of QTIP with a spherical GPTQ variant on the Leech lattice. We implement its quantizer independently and supply the decoder it leaves open, since its kernel decodes one shell. We time the kernel of QTIP in our harness (§3.3). The counterpart of our codebook is a lattice codebook small enough for a lookup table. The E8P codebook of QuIP# holds 2<sup>16</sup> points. The IQ2_XXS, IQ2_XS and IQ2_S formats of llama.cpp [10], software without a publication, use E8-derived grids of 256 to 1 024 points with fused kernels. Those codebooks decode by lookup, while Λ24(12) holds 1.1 × 10<sup>14</sup> points and must be unfolded (§2). The lattice and its Golay construction are classical [4, 5], and Leech nearest-neighbor search goes back to Adoul and Barth [1].

SpQR [6] and SqueezeLLM [14] keep a scalar grid and move outlier weights into a sparse side channel. Our sparse overlay (§3) does the same and pays the same price, a second, irregular memory stream. AQLM [7] and VPTQ [17] run at our rate with released kernels, and GPTVQ [29], from the group behind LLVQ, came before them. Among the released implementations of these systems we found none that serves the multi-shell Λ24 codebook. We measure none of them (§6). AQLM and VPTQ both decode by lookup, so they sit on the lookup-table side of the line that the entry counts of E8P and IQ2 already mark. With 1.1 × 10<sup>14</sup> points, Λ24(12) is the only codebook here that must be unfolded, and timing AQLM or VPTQ would confirm the lookup side without testing the cost of unfolding.

**Rotations.** QuaRot [2] and SpinQuant [18] made incoherence rotations practical at 4 bits. Each applies a Hadamard transform at serving time and meets the shared-memory constraint of §6 at some width, and neither removes it.

**Kernels for quantized inference.** Below 8 bits the *decode* sets the cost of a GEMV, which is the premise of §3. LUT-GEMM [23] and FLUTE [11] use lookup tables sized for fast memory, as our class table does. A Leech class is a permutation pattern and not a value, so our table is read once per block instead of once per weight. AWQ [16] is the deployed 4-bit reference that we port unchanged into our harness. Marlin [9] shows what a mature mixed-precision kernel achieves at 4 bits, including batched regimes outside our scope. ExLlamaV2 [28] ships comparable formats without a publication, and we cite it as software. Our question is how far below 4 bits the *in-VRAM* rate can go before the cost of the decode outweighs the bytes it saves (§3.2).

**Performance models.** Section 3 is organized around the fraction of its byte bound that each layout converts into time. That is a roofline argument [31] with two changes. First, the byte bound is the measured bandwidth of the FP16 control, and a no-weights control measures the cost of the launch geometry. Second, the same layouts run on two memory hierarchies (§3.5). On an L40S byte savings turn into time, and on an A100 the ordering survives but the ratios do not. The roofline of one machine does not describe the other.

**Serving engines.** Our integration builds on candle [13]. The 4-bit throughput reference of §4 was measured in vLLM [15], a different engine. The copy of the output head described in §4 comes from the broadcast matmul primitive of candle. The models that candle ships reach their heads through Linear and avoid it.

## 8 Conclusion

We wrote a fused dequantize-plus-matvec kernel for the full 301-class Λ24(12) codebook, to our knowledge the first. It is free of divergence, checked against f64, and reaches 65% of its byte bound on an L40S. The rate the kernel reads in VRAM is a design axis of its own. Four bit-exact layouts span 5.51 to 3.59 b/weight, and bit planes beat one-hot masks on size and on speed at the same bandwidth. The curve bends between 4.8 and 4.3 b/weight, where a second, irregular stream (the exception side channel) enters, and it collapses at 3.6, where the decode is no longer shifts and masks. In one process with deployed 4-bit and 2-bit GEMV kernels, the trellis kernel reads 2.40× fewer bytes and runs 2.27× faster at about the same efficiency. Unfolding a codebook that no lookup table can hold is paid for in bytes. We also measured where these results hold. The trellis kernel runs faster than our no-weights control, launch geometry accounts for 39% of the gap to the DRAM floor, and fusing projections recovers 11.7% of the PLANES14 kernel time and 1.061× end to end. On an A100 every lattice arm is slower than FP16. With the same output head, serving gains 1.11×, 1.29× and 1.41×.

Two questions stay open. We do not know whether the quality curve, whose direction holds on three sizes without a scaling law, extends to the 70B class. Nor do we know which untested change (calibration composition, learned column scales, low-rank compensation) would close the MMLU deficit, which is concentrated in reasoning. Further work should target launch geometry and the cost of unfolding, not the factor against FP16.

Tetra [19] has since removed the unfolding step, with a codebook that the GPU reads as stored.

## 9 Availability

Code, the CSVs behind every table and figure, and the paper source are at https://github.com/pjmalandrino/llvq-tetra (MIT or Apache-2.0). Running make in paper/ fails on a table that no longer matches its CSV. The measurement campaign cost under $100 of rented GPU time in total, and the repository holds the amount, date and log of each job. The kernel of the 2-bit competitor is under GPL v3, so the benchmark fetches it at a pinned commit and does not redistribute it.

The quantized Qwen3-4B artifact is at https://huggingface.co/Pier-Jean/Qwen3-4B-LLVQ-2bit, both sealed (1.77 GB) and with the int8 embedding pre-baked (1.41 GB; Table 4). The 8B and 14B artifacts are not published. Quantizing them again would give a new calibration draw (§5), not the same object. The MMLU dumps and per-window log-likelihoods behind every paired statistic are committed raw. Serving needs the CUDA-only rotation kernel of §6.

Each artifact carries its tokenizer and configuration, so on an NVIDIA GPU the served configuration and both evaluations replay from the file alone:

```
LLVQ_FUSED_LAYOUT=planes14 LLVQ_EMBED=q8 \
cargo run --release -p llvq-llm \
--features cuda --bin fusedrun -- <artifact>

LLVQ_DTYPE=f16 cargo run --release \
-p llvq-llm --features cuda \
--bin ppl -- 4096 12 cuda <artifact>

cargo run --release -p llvq-llm \
--features cuda --bin mmlu -- <artifact> cuda 40
```

LLVQ_FUSED_LAYOUT selects the layout of §3 (planes14 by default; any value it does not recognise is an error). LLVQ_EMBED selects the embedding precision and LLVQ_DTYPE the evaluation dtype. Each binary prints a fingerprint of the scored tokens, and two numbers compare only when their fingerprints match.

## Use of generative AI

Anthropic’s Claude, used through the Claude Code CLI in 2026, drafted and revised the text of this manuscript and wrote the scripts that generate the figures and check the tables. It also wrote parts of the CUDA kernels, the Rust host code and the tests, and recomputed statistics from the committed measurement journals. The author designed the study, authorized every measurement, checked each number against its source, and is responsible for the entire content.

## References

- [1] Jean-Pierre Adoul and Michel Barth. Nearest neighbor algorithm for spherical codes from the Leech lattice. *IEEE Transactions on Information Theory*, 34(5):1188–1202, 1988.
- [2] Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron, Martin Jaggi, Dan Alistarh, Torsten Hoefler, and James Hensman. QuaRot: Outlier-free 4-bit inference in rotated LLMs. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024. arXiv:2404.00456.
- [3] Jerry Chee, Yaohui Cai, Volodymyr Kuleshov, and Christopher De Sa. QuIP: 2-bit quantization of large language models with guarantees. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2023. arXiv:2307.13304.
- [4] Henry Cohn, Abhinav Kumar, Stephen D. Miller, Danylo Radchenko, and Maryna Viazovska. The sphere packing problem in dimension 24. *Annals of Mathematics*, 185(3):1017–1033, 2017.
- [5] John H. Conway and Neil J. A. Sloane. *Sphere Packings, Lattices and Groups*. Springer, 3rd edition, 1999.
- [6] Tim Dettmers, Ruslan Svirschevski, Vage Egiazarian, Denis Kuznedelev, Elias Frantar, Saleh Ashkboos, Alexander Borzunov, Torsten Hoefler, and Dan Alistarh. SpQR: A sparse-quantized representation for near-lossless LLM weight compression. In *International Conference on Learning Representations (ICLR)*, 2024. arXiv:2306.03078.
- [7] Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Elias Frantar, Artem Babenko, and Dan Alistarh. Extreme compression of large language models via additive quantization. In *Proceedings of the 41st International Conference on Machine Learning (ICML)*, pages 12284–12303, 2024. arXiv:2401.06118.
- [8] Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. GPTQ: Accurate post-training quantization for generative pre-trained transformers. In *International Conference on Learning Representations (ICLR)*, 2023. arXiv:2210.17323.
- [9] Elias Frantar, Roberto L. Castro, Jiale Chen, Torsten Hoefler, and Dan Alistarh. MARLIN: Mixed-precision auto-regressive parallel inference on large language models. In *Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming (PPoPP)*, pages 239–251, 2025. arXiv:2408.11743.
- [10] ggml-org. llama.cpp: LLM inference in C/C++. https://github.com/ggml-org/llama.cpp, 2023. Release v0.2.0, accessed 2026-08-22.
- [11] Han Guo, William Brandon, Radostin Cholakov, Jonathan Ragan-Kelley, Eric P. Xing, and Yoon Kim. Fast matrix multiplications for lookup table-quantized LLMs. In *Findings of the Association for Computational Linguistics: EMNLP 2024*, pages 12419–12433, 2024. arXiv:2407.10960.
- [12] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In *International Conference on Learning Representations (ICLR)*, 2021. arXiv:2009.03300.
- [13] Hugging Face. candle: Minimalist ML framework for Rust. https://github.com/huggingface/candle, 2023. Version 0.9.2.
- [14] Sehoon Kim, Coleman Richard Charles Hooper, Amir Gholami, Zhen Dong, Xiuyu Li, Sheng Shen, Michael W. Mahoney, and Kurt Keutzer. SqueezeLLM: Dense-and-sparse quantization. In *Proceedings of the 41st International Conference on Machine Learning (ICML)*, pages 23901–23923, 2024. arXiv:2306.07629.
- [15] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*, pages 611–626, 2023. arXiv:2309.06180.
- [16] Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. AWQ: Activation-aware weight quantization for on-device LLM compression and acceleration. In *Proceedings of Machine Learning and Systems (MLSys)*, volume 6, pages 87–100, 2024. arXiv:2306.00978.
- [17] Yifei Liu, Jicheng Wen, Yang Wang, Shengyu Ye, Li Lyna Zhang, Ting Cao, Cheng Li, and Mao Yang. VPTQ: Extreme low-bit vector post-training quantization for large language models. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pages 8181–8196, 2024. arXiv:2409.17066.
- [18] Zechun Liu, Changsheng Zhao, Igor Fedorov, Bilge Soran, Dhruv Choudhary, Raghuraman Krishnamoorthi, Vikas Chandra, Yuandong Tian, and Tijmen Blankevoort. SpinQuant: LLM quantization with learned rotations. In *International Conference on Learning Representations (ICLR)*, 2025. arXiv:2405.16406.
- [19] Pier-Jean Malandrino. Tetra: Serving Leech-lattice quantized LLMs at 2.7 bits per parameter. *arXiv preprint arXiv:2609.35465*, 2026.
- [20] Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. Pointer sentinel mixture models. In *International Conference on Learning Representations (ICLR)*, 2017. arXiv:1609.07843.
- [21] NVIDIA Corporation. NVIDIA A100 Tensor Core GPU datasheet. NVIDIA Corporation, 2020. Accessed 2026-08-22.
- [22] NVIDIA Corporation. NVIDIA L40S datasheet. NVIDIA Corporation, 2023. Accessed 2026-08-22.
- [23] Gunho Park, Baeseong Park, Minsub Kim, Sungjae Lee, Jeonghoon Kim, Beomseok Kwon, Se Jung Kwon, Byeongwook Kim, Youngjoo Lee, and Dongsoo Lee. LUT-GEMM: Quantized matrix multiplication based on LUTs for efficient inference in large-scale generative language models. In *International Conference on Learning Representations (ICLR)*, 2024. arXiv:2206.09557.
- [24] Qwen Team. Qwen3 technical report. *arXiv preprint arXiv:2505.09388*, 2025.
- [25] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J. Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. *Journal of Machine Learning Research*, 21(140):1–67, 2020. arXiv:1910.10683.
- [26] Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, and Christopher De Sa. QuIP#: Even better LLM quantization with Hadamard incoherence and lattice codebooks. In *Proceedings of the 41st International Conference on Machine Learning (ICML)*, 2024. arXiv:2402.04396.
- [27] Albert Tseng, Qingyao Sun, David Hou, and Christopher De Sa. QTIP: Quantization with trellises and incoherence processing. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024. arXiv:2406.11235.
- [28] turboderp-org. ExLlamaV2: A fast inference library for running LLMs locally on modern consumer-class GPUs. https://github.com/turboderp-org/exllamav2, 2023. Version 0.3.2, accessed 2026-08-19.
- [29] Mart van Baalen, Andrey Kuzmin, Ivan Koryakovskiy, Cedric Bastoul, Peter Couperus, Eric Mahurin, Tijmen Blankevoort, Markus Nagel, and Paul Whatmough. GPTVQ: The blessing of dimensionality for LLM quantization. *arXiv preprint arXiv:2402.15319*, 2024.
- [30] Tycho F. A. van der Ouderaa, Mart van Baalen, Paul Whatmough, and Markus Nagel. Leech lattice vector quantization for efficient LLM compression. *arXiv preprint arXiv:2603.11021*, 2026.
- [31] Samuel Williams, Andrew Waterman, and David A. Patterson. Roofline: An insightful visual performance model for multicore architectures. *Communications of the ACM*, 52(4):65–76, 2009.

## A Statistical tests on the scale curve

This appendix gives the tests behind §5. Perplexity intervals are paired Student 𝑡 intervals on the mean per-window NLL difference (12 windows, 11 d.f.), exponentiated. The shared fingerprint makes window 𝑖 the same text at every size, so the steps and the knee are formed window by window on the log ratio. MMLU deltas come from subject-stratified paired bootstraps (10 000 draws) with exact McNemar tests over the same 2 280 questions. Steps between sizes combine two standard errors in quadrature, with no pairing across sizes. All intervals cover the evaluation corpus and not the calibration draw, whose effect Table 11 measures.

The nine paired perplexity intervals and MMLU deltas behind the error bars of Figure 6 are in ppl-appariee.csv and mmlu-appariee.csv. No perplexity interval contains zero, and all 108 window-level comparisons agree in sign. Two MMLU intervals contain zero, FP16 − 4-bit at 4B and at 14B.

On perplexity the knee of Table 11 excludes zero for the artifacts as built. On the MMLU gap to 4 bits the steps are 6.96 points (SE 1.82, 𝑝 = 0.0001) and 1.40 (SE 1.68, 𝑝 = 0.40), and the second supports neither a flattening nor a constant pace. Three differences drive this divergence between the metrics: power (49 140 paired tokens against 2 280 unpaired questions), the skill measured (2 bits damages reasoning more than recall, §5), and the reference arm. Against AWQ the knee is −0.0576 [−0.1011, −0.0140], 𝑡 = −2.91, and the 8B→14B step is −1.58% [−3.14, −0.004], at the edge of its interval and not a closing. Neither result supports extrapolation beyond three sizes.

**Table 10:** Three models, one configuration and harness, nine matching fingerprints. *Excess* is the perplexity ratio minus one; *fall* its relative drop from the row above (paired 95% CI); *b/param* is whole-model, embedding included; gap cells: paired bootstraps. Data: echelle-4b-8b.csv, mmlu-appariee.csv, ppl-genou.csv.

| Model | WikiText-2 FP16 | 2-bit × | excess | fall, % | b/param 2-bit | b/param 4-bit | MMLU, 4-bit − 2-bit gap, points |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | 12.2369 | 1.3845 | 0.3845 | — | 5.162 | 5.302 | 14.45 [11.60, 17.27] |
| Qwen3-8B | 8.9899 | 1.2201 | 0.2201 | −42.8 [−51.8, −33.5] | 5.322 | 5.956 | 7.49 [5.28, 9.70] |
| Qwen3-14B | 7.9820 | 1.1894 | 0.1894 | −13.9 [−22.8, −4.9] | 5.106 | 5.404 | 6.09 [3.62, 8.52] |

**Table 11:** The knee (first step minus second step, per window, in the log perplexity ratio against FP16) replayed with each 4B calibration re-draw in place of the published artifact. Conditional on the artifacts as built it excludes zero; one re-draw moves it from −0.10 to +0.01, and the third leaves the first step itself no longer separated from zero. Data: knee-seeds.csv.

| 4B arm | 4B ppl | step 4B→8B (𝑡) | step 8B→14B (𝑡) | knee [95% CI] (𝑡) | excludes zero |
|---|---|---|---|---|---|
| published | 16.9422 | −0.1265 (−9.62) | −0.0255 (−3.38) | −0.1010 [−0.1377, −0.0643] (−6.06) | yes |
| seed 1 | 16.7425 | −0.1146 (−9.22) | −0.0255 (−3.38) | −0.0891 [−0.1274, −0.0509] (−5.13) | yes |
| seed 2 | 15.8836 | −0.0619 (−5.47) | −0.0255 (−3.38) | −0.0365 [−0.0744, +0.0014] (−2.12) | no |
| seed 3 | 15.1027 | −0.0115 (−0.93) | −0.0255 (−3.38) | +0.0139 [−0.0268, +0.0547] (+0.75) | no |

## B Protocol, pre-registered criteria and provenance

**Layout benchmark protocol.** The ten arms of Table 1 run in one process on one L40S, interleaved in a fixed dispatch order each round, over seven rounds of which two are discarded. Speedups are medians of per-round ratios against the FP16 control, with ranges. The run has two phases (nine arms, then the same nine plus the 2-bit competitor), and the nine common ratios move by at most 0.36% between them. The arms measured in earlier jobs reproduce (Planes14 2.15× twice, hoisted Golay70 1.77× and 1.78×). Bytes are counted as the kernel streams them (payload, exception side channels, f32 tail columns, row scales), and class tables are excluded as resident constants. Three uncorrected asymmetries understate our arms: the FP16 control bills its tail at f16, and the competitors bill none. GB/s is taken from the fastest kept round of each arm, and medians would leave every percentage unchanged. CUDA events bound the host share of wall time at 0.1–0.2%. Preregistration fixes each criterion before its measurement. It disciplines the reading and does not replace the replications across jobs above. Runtime: candle 0.9.2, CUDA 12.4.1 images, kernels compiled by NVRTC for the target SM, drivers 580.178.04 (L40S) and 580.159.03 (A100 clock runs), and the 2-bit competitor at its pinned upstream commit.

**Table 12:** What the ten-arm comparison holds equal (matrices, shapes, process, rounds, f64 verification) and what it does not. Differences are as shipped and uncorrected; the billing asymmetries understate our arms.

| | Ours (4 layouts) | FP16 / cuBLAS | AWQ w4g128 | QTIP 2-bit | No-weights |
|---|---|---|---|---|---|
| Payload | sealed 4B artifact, transcoded bit-exact | same weights, decoded f16 | our weights requantized (timing only) | pseudo-random valid stream (timing only) | none |
| Grid | one warp per row, 252 launches | ours / library’s | own, as shipped | own, as shipped (1 024 threads, 64 KiB smem) | ours |
| Output, accum. | f32, f32 FMA | f32 / binary16 | binary16 | f32 | f32 |
| f64 check | 10<sup>−5</sup> (worst 3.4 × 10<sup>−8</sup>) | 10<sup>−5</sup> / 10<sup>−3</sup> (worst 5.7 × 10<sup>−5</sup>) | 10<sup>−3</sup> (worst 5.8 × 10<sup>−5</sup>) | 10<sup>−5</sup> (worst 5.4 × 10<sup>−8</sup>) | 10<sup>−5</sup> (exact) |
| Tail, scales billed | f32 tail + f32 row scales | f16 tail in 16.000 | none (all columns quantized) | none (shapes divide) | tail + scales only (0.159 b/w) |
| Registers, local | 40, 0 B | 42, 0 B / n/a | 32, 0 B | 48–56, 0 B | 31, 0 B |
| Quality claim | the artifact’s (§5) | reference | none | none | none |

**Table 13:** Decision criteria and predictions fixed before the measurement that tested them. Dates are those of the committed pre-registration files, several with OpenTimestamps proofs; the first row predates that practice. Outcomes are read from the journals of Table 14.

| Criterion | Fixed before | Outcome |
|---|---|---|
| Golay70: kept only if ≥ 1.6× FP16 | 2026-08-07 | 1.31× [1.29–1.32]; 1.34× in the ten-arm run. Discarded. |
| Golay70 hoisted: adopted for the served path only if ≥ 2.0× FP16 and ≥ 20% whole-model memory margin over the deployed 4-bit checkpoint | 2026-08-11 | Memory margin 23.3% by arithmetic; speed 1.77× [1.76–1.78]. Not adopted. |
| QTIP arm: 𝑟 = 𝑡(Planes14)/𝑡(QTIP) per round; verdict fixed for a range above 1 (inherited claim confirmed), below 1 (refuted), covering 1 (undecided) | 2026-08-20 | 2.27× [2.27–2.28], entirely above 1. |
| QTIP fraction of its byte bound ≤ 59.6% (the no-weights control’s bound, 4.77×) | 2026-08-20 | 61.1%, 1.5 points above at a fixed 0.2 resolution: the control is a property of our launch geometry. |
| A100: order of the lattice arms (Planes14 > Planes12x > Slot32 > Golay70) preserved beyond range overlap, else published as a property of the format–card pair | 2026-08-18 | Planes14 leads (0.79×), the Golay70 arms trail; Planes12x and Slot32 tie at 0.73×, so the ordering is published as a property of the format–card pair (§3.5). |
| 14B served VRAM reproduces the byte-level 5.106 b/param within ± 0.5% | 2026-08-17 | 5.0866 b/param, −0.38%. |
| Fused served path: the two LLVQ_FUSE arms emit the same 128 tokens and diverge from the dense engine at the same position; launch counts 144 against 252; memory grows by exactly 4 bytes a fused row; end-to-end ratio in [1.00, 1.12] | 2026-08-24 | All met: same tokens, both diverging at token 89, 144/252, +3 686 400 bytes exactly, 1.061× [1.050–1.069]. |
| End-to-end ranges, anomalies A1–A4: divergence at or before token 5; tokens differing between rounds of one arm; median outside ± 10% of the earlier point; range above 10% of the median | 2026-08-18 | None triggered: 4B divergence at token 89 (the tie-break of the earlier run), worst shift −1.6%, worst range 0.6%. |

**Table 14:** Where each figure and table comes from. Every CSV is committed; the build regenerates the figures and fails the checked tables on drift. Token fingerprints matched across quality arms (§5): 3f1baca9033bf251 (perplexity), 65dcd53655e8bfa5 (MMLU). Rented GPU time cost under $100; per-job amounts are in jobs.csv. The layout scale is read from a frozen copy in paper/data/, because later runs rewrote echelle-formats.csv in docs/data/.

| Figure / Table | CSV (docs/data/) | Journal (docs/mesures/) |
|---|---|---|
| Fig. 1, Fig. 3, Table 1 | echelle-formats.csv; field widths from the kernel headers (llvq-cuda/kernels/*.cuh) | f2-p3-qtip-banc-2026-08-21.txt |
| Fig. 2 | — (kernel source, llvq-cuda/kernels/planes.cu, llvq_planes.cuh, qtip_prelude.cuh) | f2-p3-qtip-banc-2026-08-21.txt (registers, spill) |
| Fig. 4 | attribution-slot32.csv | attribution-cuda-2026-08-05.txt, fusion-qkv-cuda-2026-08-05.txt, f2-p3-qtip-banc-2026-08-21.txt (l. 260–295) |
| Fig. 5, §3.5 clocks | echelle-formats.csv, echelle-formats-a100.csv | f4-a100-2026-08-18.txt, g-horloges-planes12x-2026-08-23.txt |
| Planes12x served (§5) | — | g-horloges-planes12x-2026-08-23.txt |
| Fused served path (§3.4) | — | d1-fusion-servie-2026-08-24.txt |
| Fig. 6 | ppl-appariee.csv, mmlu-appariee.csv (interval cells), echelle-4b-8b.csv | ppl-appariee-4b-2026-08-17.txt, ppl-appariee-8b-14b-2026-08-17.txt, mmlupair-4b-8b-2026-08-13.txt, mmlupair-14b-2026-08-17.txt |
| Table3 | phases.csv | phases-2026-08-07.txt |
| Table2 | campagne-finale.csv, tableau-8b.csv; the 14B row from the journal | b2-fusedrun-plages-2026-08-18.txt |
| Tables4, 6 | campagne-finale.csv, tableau-8b.csv | a4-campagne-2026-08-06.txt, campagne-finale-bras4-2026-08-07.txt, campagne-8b-qualite-2026-08-08.txt, campagne-8b-q8-2026-08-08.txt, b2-fusedrun-plages-2026-08-18.txt |
| Table7 | — | transcription of the original paper’s tables (docs/llvq-paper-notes.md) |
| Table9 | — | fusedrun-14b-2026-08-17.txt |
| Table10 | echelle-4b-8b.csv, mmlu-appariee.csv, ppl-genou.csv | rtbits-planes-8b-2026-08-09.txt, rtbits-14b-2026-08-17.txt, campagne-14b-qualite-2026-08-10.txt |
| Table11 | knee-seeds.csv | f5-graines-4b-2026-08-19.txt, a4-campagne-4b-ppl-BRUT-2026-08-06.txt |
| Table13 | — | proofs/preregistration-*.md |
