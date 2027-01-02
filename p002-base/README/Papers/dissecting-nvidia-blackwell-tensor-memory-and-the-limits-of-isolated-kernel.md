# Dissecting NVIDIA Blackwell: Tensor Memory And The Limits Of Isolated Kernel Benchmarks

> **Paper metadata**
>
> - **Authors:** Y. Li, Z. Zhou, Z. Li
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-09
> - **Identifier:** arXiv:2612.19167v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.19167v1)
> - **Ingest source:** `README/Papers/pdfs/dissecting-nvidia-blackwell-tensor-memory-and-the-limits-of-isolated-kernel-benchmarks.pdf` ([PDF](https://arxiv.org/pdf/2612.19167v1))
> - **Source SHA-256:** `c8b6329732fa4ff9ff0b95c24cad93417ab6b4de3b231107bf658d6b6477ac90`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2612.19167v1) — byte counts, Tensor Core rate normalization, replay discrepancy, glue adjustment and same-bytes bound; HTML SHA-256 `04e5bc683210f4eaff78ab7d58646d7166cd750c550abc843679b7cbaf04d239`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — E · Which operations keep useful traffic below the streaming rate?
- [Benchmarking LLM Inference on Desktop-Scale NVIDIA Grace Blackwell Clusters](./benchmarking-llm-inference-on-desktop-scale-nvidia-grace-blackwell-clusters.md) — Distinguish useful-byte models, runtime effects and actual traffic measurements.
- [Decomposing Runtime, Kernel, and Quantization Speedups via a Matched FP16 Intermediate: A Hardware-Conditioned Case Study on Four NVIDIA RTX A5000 GPUs](./decomposing-runtime-kernel-and-quantization-speedups-via-a-matched-fp16-intermediate.md) — Distinguish useful-byte models, runtime effects and actual traffic measurements.

---

# DISSECTING NVIDIA BLACKWELL: TENSOR MEMORY AND THE LIMITS OF ISOLATED KERNEL BENCHMARKS

Yunwei Li<sup>1</sup> Zhongzhu Zhou<sup>2</sup> Zhaofu Li<sup>3</sup>

## ABSTRACT

Blackwell GPUs keep tensor-core accumulators in a new Tensor Memory (TMEM), and every result passes through registers before it can be written to global memory. We ask both when this path limits a complete ML kernel and when a kernel measured in isolation predicts its speed during inference. We studied the B200, GB200, B300 and GB300 with instruction-level probes, in addition to controlling kernel experiments and replays with the GEMM kernels of the serving engine. On all four parts the measurements fit one TMEM transfer rate of 256 B/cycle per SM sub-partition. In B200 FP8 GEMMs with a long reduction dimension _K_ , a 1-SM tile and direct stores, a widening of the loads from epilogue width _N_ =32 to 128 changes run time by less than 0.2%. With short _K_ , a wider load helps on two tested nodes, but a TMEM-based selector that is fixed before testing does not consistently beat three baselines. Staging the output through shared memory cuts prefill time by 8–12% on a controlled 1-SM tile and by 0.3–2.4% on the 2-SM tile that matches the library’s speed. The execution context also changes how much low precision helps. For example, on the B200, replaying the projection GEMMs of a Llama-3.1-8B decode step lowers the NVFP4-over-BF16 speedup from 3.19 _×_ to 2.30 _×_ , and GEMMs timed inside the profiled serving engine give 2.21 _×_ . Subtracting flush-only time from call-plus-flush time does not reproduce GEMM timings with weights cycled through a deployment-sized working set. However, lowering the locked SM clock also reduces B200’s L2 bandwidth proportionally. Low-precision benchmarks should therefore reproduce the working set and the clock that a kernel will see in deployment. 

## 1 INTRODUCTION

This paper examines how instruction-level behavior on Blackwell translates into kernel performance and, ultimately, inference workloads. Faster TMEM loads do not always make a GEMM faster. Similarly, the speedups seen in isolated low-precision GEMMs can become much smaller during inference, where weights are often streamed from HBM rather than repeatedly accessed from L2. 

On Hopper, warpgroup MMA instructions accumulate results in registers (Luo et al., 2024). Blackwell’s tcgen05 instructions instead use Tensor Memory (TMEM), which also stores MX (Rouhani et al., 2023) and NVFP4 (NVIDIA, 2026b) block scales. Since results cannot be written directly from TMEM to global memory, the output stage, known as the _epilogue_ , must first load them into registers using tcgen05.ld, then convert and store them (Figure 1). The PTX ISA (NVIDIA, 2026b) and CUTLASS (NVIDIA, 2026a) describe how these operations work, but neither establishes how much they cost within a complete kernel. 

1University of Washington 2University of Sydney 3Together AI. Correspondence to: Yunwei Li _<_ yunweili@uw.edu _>_ , Zhongzhu Zhou _<_ zhongzhu.zhou@sydney.edu.au _>_ , Zhaofu Li _<_ johnson@together.ai _>_ . 



_Figure 1._ **The two Blackwell epilogue store paths.** A tcgen05.mma result is held in TMEM. Because there is no direct TMEM-to-global store, tcgen05.ld first loads the accumulator into registers for conversion. The epilogue then writes it directly to global memory or stages it through shared memory (SMEM) for a Tensor Memory Accelerator (TMA) store. Section 3 measures the common load path; Section 4 compares the two store paths. 

We focus on two questions. First, _which TMEM costs actually matter for complete-kernel performance?_ To answer this, we use controlled GEMMs that vary load width and the output-store path. Second, _how much of the speedup measured in an isolated GEMM carries over to inference?_ 


Previous FP4 work found a substantial difference between layer-wise and end-to-end performance on B200, reporting speedups of up to 3.6 _×_ and 2.2 _×_ over FP16, respectively (Egiazarian et al., 2025). We investigate the GEMM portion of this difference by running identical engine kernels both in isolation and as part of a decode sequence. 

Our measurements cover four Blackwell systems: B200 (x86) and GB200 (Grace), both using sm 100, and B300 and GB300, which use Blackwell Ultra sm 103. We find similar TMEM transfer limits across all four GPUs. On B200, changing the load width from _N_ =32 to _N_ =128 changes long- _K_ FP8 1-SM direct-store GEMM time by less than 0.2%. Staging provides a larger benefit at prefill, reducing time by 8–12% for the 1-SM tile. For the 2-SM tile used by the library, however, the improvement is only 0.3–2.4%. We also observe a benefit from the store path in an attention kernel. 

Weight reuse makes a noticeable difference. Repeatedly running a single GEMM can keep its weights in L2, whereas running several projections in sequence causes weights to stream from HBM. On B200, replaying Llama-3.1-8B decode GEMMs reduces the NVFP4-over-BF16 speedup from 3.19 _×_ to 2.30 _×_ . This is close to the 2.21 _×_ speedup observed in profiled vLLM. All three comparisons measure _GEMM-only_ time. We also find that reducing the SM clock lowers B200’s L2 bandwidth almost proportionally, while the effect is smaller on the other GPUs. L2 hit latency remains constant in SM cycles, meaning that the same access takes longer in nanoseconds at lower clock frequencies. 

**Contributions. (C1)** We characterize TMEM transfers on four Blackwell GPUs and develop a model that distinguishes dependent-load latency, single-warp throughput, and aggregate SM bandwidth. We also measure tensor-core throughput, including Blackwell Ultra’s _K_ =96 FP4 shape (Section 3). 

**(C2)** We evaluate how load width and output-store design affect GEMM and attention performance, while tracking register use and pipeline stages. Short- _K_ experiments on two nodes show when wider loads help. We also test a TMEM-based selector, fixed before evaluation, and find that it does not consistently outperform three baselines on previously unseen _K_ values (Section 4). 

**(C3)** Using fixed kernels, we examine how L2 eviction affects low-precision GEMM speedup. Eviction begins at roughly 0.5–1 _×_ nominal L2 capacity on both chips (Section 6). We also measure how B200’s L2 bandwidth changes with SM clock frequency (Section 5). 

**(C4)** We provide a reusable collection of Blackwell benchmarks covering instructions, memory, kernels, libraries, and platform behavior, along with selected inference workloads 

_Table 1._ The four measured Blackwell parts and the Hopper baselines, grouped by chip. Within a chip the Grace part is the fuller bin. GPUs reserved for the measurement (rounds disturbed by a co-tenant discarded); microbenchmarks at platform-default clocks, sampled per run, with the nominal clock listed (peak tensor-core probes run at the highest lockable clock, Section 3); the L2 ladders (Section 5) and the epilogue experiment (Section 4) lock the clock. H100 values are our own measurements and H800 values come from Luo et al. <u>(2025).</u> 

| | Hopper | Hopper | sm 100 | sm 100 | sm 103 (Ultra) | sm 103 (Ultra) |
|---|---|---|---|---|---|---|
||H800|H100|B200|GB200|B300|GB300|
|Compute capability|9.0|9.0|10.0|10.0|10.3|10.3|
|SMs|114|132|148|152|148|152|
|SM clock, nominal (MHz)|1755|1980|1965|2062|2032|2070|
|L2 (MiB)|50|50|**126.5**|**129.25**|**126.5**|**129.25**|
|HBM|2e|3|3e|3e|3e|3e|
|Capacity (GiB)|80|80|178|184|268|277|
|Bus (bit)|5120|5120|7680|7936|7680|7936|
|Host|x86|x86|x86|Grace|x86|Grace|
|Driver|–|575.57|590.48|580.126|580.126|580.126|
|CUDA|–|12.9|13.1|13.0|13.1|13.0|



(Appendices A–K). We plan to release the source code, test cases, raw measurements, and analysis scripts, with documentation of which GPUs were used for each test. 

**Related work.** Chen & Patel (2026) examine Blackwell PTX/SASS instructions, 1-SM and 2-SM tensor-core shapes, and shared-memory operand limits. Our work builds on these findings by measuring TMEM transfers at the warp and sub-partition levels, testing epilogue choices in complete kernels, and examining how weight reuse affects fixed-kernel performance. 

GPU microbenchmarking has a long history, from early studies of NVIDIA architectures (Wong et al., 2010) and memory hierarchies (Mei & Chu, 2017) to work on Volta through Hopper (Jia et al., 2018; 2019; Abdelkhalik et al., 2022; Luo et al., 2024; 2025) and tensor cores (Markidis et al., 2018; Raihan et al., 2019; Sun et al., 2023). We extend the Hopper benchmark suite from Luo et al. (2025) to obtain comparable measurements of CUDA-core and memory behavior. 

For Blackwell, Jarmusch et al. (2025) 

## 2 PLATFORMS AND METHOD

**Four parts, two chips, two hosts.** We evaluate four Blackwell GPUs: B200 (x86) and GB200 (Grace), which use sm 100, and B300 and GB300, which use Blackwell Ultra sm 103 (Table 1). Each package contains two _dies_ connected by NV-HBI. We use _chip_ to refer to the underlying sm 100 or sm 103 design. The Grace versions have more active SMs (152 versus 148), higher clock speeds, and wider memory buses. As a result, even after normalizing for SM count and clock speed, performance differences cannot be attributed solely to the chip or host. ISA support, however, can be compared directly. For Hopper comparisons, we use our H100 probes and an extended version of the benchmark suite from Luo et al. (2025). 

Blackwell makes several architectural changes from Hopper. It replaces the register-accumulating wgmma instructions with tcgen05 (tcgen05.alloc/ld/st/mma), introduces two-SM (cta group::2) MMA, and divides L2 across the two dies. 

**How we measure.** We measure instruction latency using %clock and a dependent instruction chain running on one warp of a single SM. For TMEM, this chain executes tcgen05.ld, followed by tcgen05.wait::ld, and then computes an address from the loaded result. The measured latency therefore includes the address computation. 

For throughput, we time long instruction sequences with CUDA events and normalize the results per SM per cycle using nominal or sampled clock frequencies. We report the highest throughput found in each parameter sweep and the mean latency from at least ten repetitions. We also report measurement variation following the recommendations of Hoefler & Belli (2015) (Appendix A). 

GPUs are reserved during measurements, and we discard runs affected by other tenants (Appendices D and E). We record clock speeds and power consumption for each run. Clocks are locked for the L2 frequency sweeps (Section 5) and epilogue experiments (Section 4). We check tensor-core descriptors against CUTLASS (NVIDIA, 2026a), validate them using known inputs, including _K_ =96 (Section K), and inspect the generated SASS instructions (Appendix A). 

**Repeatability.** Tensor-core peak measurements on GB200, B300, and GB300 have 95% confidence intervals within _±_ 0.01% of the mean throughput ( _N_ =30). On B200, throughput varies by at most _±_ 0.02% across repeated measurements, while HBM bandwidth varies by at most _±_ 0.5% (Appendix A). Figures report point estimates. 

We also check variation across devices. Tensor-core peaks differ by approximately 0.5% across eight B200 GPUs and 0.3% across two GB300 nodes. We limit each claim to the GPUs on which it was measured. 

**Coverage.** Our probes cover dense 16-bit and 8-bit MMA operations, the common block-scaled _K_ =64 FP4 format, and PTX 8.8’s sm 103a _K_ =96 FP4 operations. We test both 1-SM and 2-SM forms on GB300 and B300 (Appendices J and K). Sparse MMA is outside the scope of these measurements. 

## 3 THE PATH OUT OF THE TENSOR CORE

Before tensor-core results can be converted or stored, the epilogue must load them from TMEM into registers (Figure 1). We examine this process at three levels: the latency of a dependent load, the throughput of one warp issuing independent transfers, and the bandwidth available when multiple warps share an SM. All three measurements use the same family of probes, with one CTA per SM and tcgen05.ld/st.sync.aligned.32x32b.xN for _N ∈{_ 1 _,_ 4 _,_ 16 _,_ 32 _}_ . We vary the number of independent operations per wait from 1 to 8 and the number of warps from 1 to 16. The latency and warp-count experiments are repeated on all four GPUs. Appendix B describes the probes and provides results for every configuration. 

**One dependent load.** For dependent tcgen05.ld chains, we measure 33.18 + _⌈_ bytes _/_ 256 _⌉_ **cycles** per load, where bytes refers to the amount transferred by each warp instruction. This gives 34.18, 35.18, 41.18, and 49.18 cycles for .x1, .x4, .x16, and .x32, respectively, covering transfers from 128 B to 4 KB. The model fits within 0.005 cycle, and the means across all four GPUs differ by less than 0.001 cycle. A separate .x1 probe measures 34.10 cycles (Table 3). 

For .x64 and .x128, binaries compiled with nvcc 13.4 on GB300 also follow the model, taking 65.17 and 97.17 cycles. On the other GPUs, binaries compiled with nvcc 13.0 or 13.1 take an additional 10.8 cycles because of an extra register move (Section K). The transfer portion corresponds to 256 B/cycle, or 8 B per lane. The fixed term also includes the LOP3, VIADD, and R2UR instructions needed to create the address dependency. This explains why it is larger than the roughly 11-cycle overhead estimated from the throughput measurements below. 

**One warp.** For a single warp, the measured throughput closely follows bytes _/_ (11 + bytes _/_ 256), where bytes is the total amount transferred before each wait (Figure 2(a)). The model is within 2.4% for single-operation loads and 3% for stores of .x4 or larger. 

Issuing multiple loads before waiting adds about 0.9 issue cycles per instruction, increasing to roughly 2 cycles for .x1. With the 16 KB register limit, one warp reaches 212–217 B/cycle. A 4 KB operation therefore takes about 19 cycles, including 16 cycles of data transfer. Smaller transfers remain limited by instruction-issue overhead. For example, eight .x1 operations reach only 35 B/cycle, well below the 256 B/cycle transfer rate. 

**Many warps.** Adding more warps helps hide the time spent waiting for transfers, but throughput eventually reaches a shared hardware limit. Warp _w_ can address only the 32-lane TMEM quadrant given by _w_ mod 4. The CTA’s warps are also assigned to the SM’s four sub-partitions in this order. 

With one warp per quadrant, aggregate throughput scales to within 0.5% of ideal. On one B200, we measure **845 / 868 B/cycle/SM** for loads and stores, respectively (Figure 2(b)). The median across two GPUs is 849 / 868 B/cycle/SM (Appendix B). 

For .x16 and .x32, adding a second warp per quadrant improves throughput by another 1.14–1.31 _×_ , bringing the total to _∼_ 950 **–** 1000 **B/cycle/SM** . At .x32 _×_ 4, we measure 989 / 999 B/cycle/SM, while the 16-warp configuration reaches 960 / 967 B/cycle/SM. 

**Placement controls.** Our placement experiments show that the bandwidth limit belongs to each SM sub-partition, rather than to a particular group of addressed TMEM lanes. Two .x32 warps accessing quadrant 0 reach 247 / 250 B/cycle while the other quadrants remain idle. Four .x16 warps reach 240 / 244 B/cycle. 

We also record %warpid on all four GPUs. Two singlewarp CTAs accessing the same lanes 0–31, but executing on different sub-partitions, achieve the throughput of two warps ( _≈_ 425 / 435 B/cycle). Two four-warp CTAs similarly reproduce the eight-warp plateau (Appendices J and K). 

Together, these results place the limit of each sub-partition at 240–251 B/cycle, or 94–98% of the fitted 256 B/cycle transfer rate. The results are consistent with a second warp hiding the fixed overhead incurred by the first warp at each wait. The four sub-partitions together determine the SM bandwidth ceiling. Experiments using disjoint column tiles and a store-then-load aliasing check support the same conclusion (Appendix B). 

The results are also consistent across GPUs. For all 90 configurations using 1–4 warps, throughput differs by less than 0.8% across the four parts. The 8- and 16-warp configurations agree within 0.3%, with identical register counts (Appendices B and K). At four warps, aggregate bandwidth is approximately 246–267 TB/s, with the differences following SM count and clock speed. 

**With the tensor core busy.** In a complete GEMM, the epilogue may run while the tensor core computes the next tile. To measure the effect of this overlap, we repeat the transfer probes with one additional warp per SM issuing FP8 tcgen05.mma instructions. The MMA uses a 128 _×_ 256 _×_ 32 shape with shared-memory operands and writes to separate TMEM columns (Appendix B). These experiments use two GPUs, five rounds, and a locked 1200 MHz clock. All compared memory ranges are disjoint. 

With MMA running concurrently, load bandwidth drops by 

1.5–2.4% for one probe warp and 5.5–7.2% for four. At eight warps, the reduction reaches 8% for .x16 and 15% for .x32, with the latter falling from 975 to 832 B/cycle/SM. The .x32 configuration is also the only register-capped binary and spills 44 bytes. Dependent-load latency increases by 0.67 cycles. 

Store bandwidth is less affected, falling by only 1–3%. However, the effect on MMA throughput is much larger. MMA alone reaches 2180 TOPS, but this falls to 180 TOPS alongside eight .x32 store warps. With load warps instead, MMA retains 1917–1988 TOPS. 

These results show that concurrent MMA reduces load throughput, while stores can substantially reduce MMA throughput. The cause may be arbitration or instructionissue contention, particularly since three of the nine warps share a sub-partition. 

**Native tensor-core rates.** We next measure the tensor-core operations that produce the accumulator. On B200, dense FP16 _→_ FP32 reaches 2234 TFLOPS, while FP8 reaches 4466 TOPS. Both are within approximately 1% of the vendor’s advertised dense peak. MXFP8 reaches 4459 TOPS, and MXFP4/NVFP4 reaches about 8930 TOPS. In these instruction-level probes, block scaling therefore has no measurable effect on throughput. 

The two-SM (cta group::2) form provides no additional throughput, reaching 2231 TFLOPS compared with 2234 TFLOPS for the single-SM form. Legacy mma.sync reaches 596 TFLOPS. 

An in-kernel timer confirms that every peak-throughput probe runs at the highest lockable clock of its GPU, even though NVML reports the nominal frequency (Section K). At the measured clock, all four GPUs come within 0.8% of 8192, 16384, and 32768 operations per SM per cycle for FP16, FP8, and FP4, respectively. The higher peaks on GB300, at 2428 / 4855 / 9709, result from its greater SM count and higher clock frequency. 

**The Ultra chip’s wider FP4 shape.** Blackwell Ultra increases FP4 throughput by performing more work with each instruction. On sm 103a, bit 31 of the block-scaled descriptor selects _K_ =96 (PTX 8.8), which CUTLASS sets at run time. 

For _M_ =128 and _N_ =256, the _K_ =96 instruction takes 73.7 ns, compared with 65.5 ns for _K_ =64. It performs 1.5 _×_ as much work in only 1.125 _×_ the time. On GB300, dense NVFP4 throughput reaches **12,971 TOPS** , compared with 9732 TOPS for _K_ =64. 

This represents a 1.33 _×_ improvement per SM per clock. Relative to the _K_ =64 peaks of GB200 and B200, the gains are 1.34 _×_ and 1.45 _×_ , respectively, both below the advertised 1.5 _×_ (NVIDIA, 2025a). The improvement also depends on tile width: it is 1.40 _×_ at _N_ =64 but only 1.08 _×_ at _N_ =128. Known-input tests produce bit-exact results on both B300 and GB300, and the two-SM form achieves the full 1.50 _×_ gain (Section K). 

_Figure 2._ **The TMEM execution hierarchy** (B200; tcgen05.ld solid, tcgen05.st dashed; one CTA per SM on all 148 SMs; medians of three (1–4 warps) or five (8–16 warps) process restarts; bytes per cycle at the nominal clock; a timer audit on two B200 nodes finds the runs within 0.12% of it, Appendix K). **(a)** One warp follows bytes _/_ (11 + bytes _/_ 256) (grey): an effective fixed overhead of _∼_ 11 cycles per wait stays exposed below the 256 B/cycle transfer rate (dashed); op widths .x1–.x32 move 128 B–4 KB per warp-op. **(b)** One warp per lane quadrant (one per SM sub-partition) scales linearly along the dotted ideal; a second warp per sub-partition meets its _∼_ 250 B/cycle ceiling, four of which cap the SM near 1 KB/cycle, and the narrow .x4 _×_ 8 op stays issue-bound below it. Grey rings: GB200, B300 and GB300, every cell within 0.8% of B200 at 1–8 warps. Sixteen-warp points are shown for B200; replication across all four parts is reported in Appendix K. Probe specification and every configuration: Appendix B; placement controls: Appendix J. 

The measured instruction times can be explained by the shared-memory read limit of 128 B/cycle per SM (Table 3). Chen & Patel (2026) identify this limit for narrow MMAs with both operands in shared memory. 

At _N_ =256 and _K_ =96, the instruction reads 18,432 B, requiring 144 cycles at this bandwidth. At 1957.5 MHz, this corresponds to 73.7 ns, matching our measurement. The _K_ =64 form reads 12,288 B and is instead limited by MMA execution at 128 cycles. The same bandwidth limit predicts the results for _N_ =128 and _N_ =64 to within about one cycle. In the two-SM form, operand _B_ is split between the two SMs, avoiding this bottleneck. 

Complete FP4 GEMMs do not reach either instruction-level peak. On GB300, cuBLASLt, QuACK (Dao-AILab, 2025b), and the CUTLASS sm 103 example achieve 8.4–8.7 PFLOP/s (Appendices B and J). 

description (NVIDIA, 2025c). Third, the assembler rejects tcgen05.mma.kind::i8, confirming the prediction from Chen (2026). Finally, sm 103 adds max-reducing tcgen05.ld.red instructions. 

Other measured tcgen05 operations show similar throughput per SM per clock on both chips, including the TMEM transfer limits reported above. 

### What the model implies for a GEMM epilogue

Loading a 128 _×_ 256 FP32 accumulator (128 KiB) with four warps takes approximately 155 cycles at 850 B/cycle/SM. If each .x32 load waits separately, the transfer takes 213 cycles at 615 B/cycle/SM. By comparison, the FP8 _K_ =4096 mainloop takes about 17,500 cycles. Accumulator loads therefore account for roughly 1% of execution time before overlap. Increasing load width saves only about 60 cycles, or 0.3% of the mainloop time. The model suggests that wider loads should provide little benefit during prefill. We test this prediction in the next section, along with different output-store paths. 



**Other ISA differences.** Comparisons made on the same host reveal four additional changes in sm 103 (Appendix F). First, CUDA-core FP64 throughput falls by approximately 32 _×_ , from 127.0 to 4.00 flop/cycle/SM. Second, ex2, which is used in attention softmax, doubles from 16 to 32 operations per cycle per SM, consistent with the vendor’s 

## 4 DRAINING THE ACCUMULATOR IN A COMPLETE GEMM

For the long- _K_ GEMMs we tested, the way results are stored has a greater effect on overall kernel time than the width of the TMEM loads. Isolated B200 benchmarks do not fully explain this difference. Store-only tests and GEMMs with operands already in shared memory produce different results for staging, and neither accounts for fetching operands from global memory (Appendix B). We therefore test different epilogues in a complete tcgen05 GEMM, including TMA operand fetch and output stores, while leaving the mainloop unchanged (Appendix E). 

**Design.** We use a CUTLASS 4.8.0-dev sm 100a kernel with FP8 e4m3 inputs (Micikevicius et al., 2022), FP32 accumulation, and BF16 output. The kernel uses a 128 _×_ 256 _×_ 128 MMA tile, one CTA per SM, a 1 _×_ 1 _×_ 1 cluster, and a warp-specialized TMA mainloop. We compile two versions of its epilogue. The _direct_ version loads the accumulator from TMEM into registers and writes the results using st.global. The _staged_ version first writes the registers to shared memory, then uses TMA to store the output. In our configuration, CUTLASS’s automatic epilogue selection chooses the staged version at _N_ =32. Our experiments therefore compare these two designs directly rather than measuring improvements over the library default. 

We also vary the epilogue tile width, using _N ∈ {_ 32 _,_ 64 _,_ 128 _,_ 256 _}_ columns. This determines which tcgen05.ld.32x32b.x _{_ 32,64,128 _}_ instruction the compiler generates. At _N_ =256, the compiler emits two .x128 loads. We verify the generated instructions in SASS for every binary. 

Our workloads are the Llama-3.1-8B gate–up projection, with a 28672 _×_ 4096 weight matrix, and o proj, with a 4096 _×_ 4096 matrix. We test decode at _M_ =32 and prefill at _M_ =8192. For each workload, the destination is either reused or made fresh by cycling through buffers larger than twice the L2 capacity. We do not cycle the input operands, so decode weights may remain in L2. All binaries are checked against an FP32 reference. 

**Measurement control.** Every combination of configuration, epilogue variant, width, and round runs in a fresh process. We alternate the order of the two variants, shuffle the width order, and sample the clock for each launch group. 

At 1400 MHz, prefill workloads reach the 1000 W power limit. The faster variant then loses more clock speed, which distorts the comparison. We therefore use 1200 MHz for the main experiments. This is the highest locked frequency maintained by all but one prefill configuration (Table 2); we repeat that case at lower clocks. The chosen frequency provides a controlled comparison, although it may differ from the clock speed used in deployment. 

We collect six rounds, discard runs that fail to maintain the clock lock, and report the median of the round medians. We describe a performance difference as _observed_ only when 

the round ranges of the two variants do not overlap. 

**Resource changes with tile width.** Changing the epilogue width also changes register usage, which ranges from 78 to 228 registers per thread without spilling. For the 1-SM FP8 tile, the staged epilogue needs an additional shared-memory buffer. At _N≥_ 128, this reduces the number of mainloop stages from four to three. The direct version retains four stages and uses the same amount of shared memory at every width. 

The 2-SM and NVFP4 tiles already lose one stage with staging at _N_ =32, dropping from seven to six and six to five stages, respectively. At decode, the 128-row tile is 75% padding. The grid contains only 16 CTAs for o proj or 112 for gate–up, compared with 148 SMs. As a result, no SM processes a second tile whose mainloop could overlap the epilogue. Appendix E lists the resource usage of every binary. 

**Results.** Table 2 reports results for eight configurations at 1200 MHz. Appendix E includes additional gate–up prefill measurements at 1100 and 1000 MHz, as well as at the nominal power-capped clock. The same trends hold whenever the clock remains locked. Staging improves prefill performance but slightly slows decode. At _N_ =32, the staged epilogue takes 0.880–0.887 _×_ as long as the direct version for gate–up prefill, measured across four GPUs at 1100 MHz with both destination modes. At 1000 MHz, the ratio is 0.878–0.885 _×_ . For o proj prefill, staging takes 0.917–0.918 _×_ as long. These results correspond to an 8–12% reduction in whole-kernel time. The improvement is much smaller, at 0.3–2.4%, for the 2-SM tile matching the library. In all cases, the round ranges are disjoint. 

At decode, staging is 0.1–0.6% slower across all four configurations, again with non-overlapping ranges. However, these decode grids contain only a single wave of CTAs, so the results do not necessarily apply to decode epilogues more broadly. 

Changing the load width has almost no effect on the direct epilogue. Between _N_ =32 and _N_ =128, kernel time varies by at most 0.2% in every configuration. Adjacent widths either have overlapping round ranges or differ by less than 0.1%. This remains true even though the compiler changes from eight .x32 loads to two .x128 loads per tile, while register usage increases from 78 to 174. 

At _N_ =256, performance begins to decline. Gate–up prefill takes 3–4% longer, and o proj prefill takes about 1% longer. This configuration uses 228 registers and two .x128 loads per tile. 

For the staged epilogue, much of the slowdown at larger widths comes from losing a mainloop stage. 

_Table 2._ FP8 _→_ BF16 GEMM time (B200, 1200 MHz; median of six fresh-process rounds). _D_ : fresh or reused destination;<sup>_∗_</sup> : nonoverlapping round ranges;<sup>†</sup> : only one staged round survives the clock filter (38/132 runs excluded), so the text uses 1100 MHz repeats. CUTLASS default uses EpilogueTileAuto for each schedule and may select different widths. Width span: max/min over _N_ =32–128, with _N_ =256 separate. cuBLASLt: its chosen FP8 kernel relative to automatic CUTLASS (staged _N_ =32), for reference. 

| site | M / D | direct (µs) | staged (µs) | staged/direct | direct N=64 | staged N=32 | direct width span N=32–128 / 256 | cuBLASLt vs auto |
|---|---|---|---|---|---|---|---|---|
|gate–up|32 / fresh|30.8|31.0|1.006<sup>_∗_</sup>|30.8|31.0|1.000 / 1.001|0.782|
|gate–up|32 / reused|30.8|30.9 |1.002<sup>_∗_</sup> |30.8|30.9 |1.000 / 1.000|0.760|
|gate–up|8192 / fresh|882.8|806.9<sup>†</sup>|0.914<sup>†</sup>|882.8|806.9<sup>†</sup>|1.001 / 1.034|0.924|
|gate–up|8192 / reused|876.6|779.3|**0.889**<sup>_∗_</sup>|876.1|779.3|1.001 / 1.042|0.919|
|o proj|32 / fresh|22.6|22.7|1.002<sup>_∗_</sup>|22.6|22.7|1.001 / 1.001|0.296|
|o proj|32 / reused|22.7|22.7|1.001<sup>_∗_</sup>|22.7|22.7|1.001 / 1.000|0.315|
|o proj|8192 / fresh|135.3|124.0|**0.917**<sup>_∗_</sup>|135.4|124.0|1.002 / 1.012|0.837|
|o proj|8192 / reused|135.4|124.2|**0.918**<sup>_∗_</sup>|135.4|124.2|1.002 / 1.011|0.845|



At _N_ =128 and 256, the extra shared-memory buffer reduces the stage count, making these configurations 14–20% slower than _N_ =32 during prefill. At _N_ =64, the slowdown is only 0.8–1.4%. 

When we hold the number of stages at three, successive increases in width add only 0.1–1.4% to execution time. The advantage of _N_ =32 also falls to 1–3.5% (Section K). Both destination modes retain the prefill benefit in the lowerclock experiments. At the nominal clock, staging remains faster at 0.93 _×_ the direct time, although 98 of 110 runs hit the power cap. 

**Input precision and the library-parity tile.** The benefit of staging extends beyond FP8. With BF16 inputs, staging reduces prefill time by 4–6%. With NVFP4, it saves 6–9% using a 128 _×_ 128 _×_ 256 tile with scales loaded from TMEM (Appendix E). 

The 256 _×_ 256 _×_ 128 2-SM tile performs similarly to cuBLASLt’s FP8 implementation, reaching 0.95–1.02 _×_ its speed. On this tile, however, staging improves performance by only 0.3–2.4%, with non-overlapping round ranges, and requires one fewer mainloop stage. 

During decode, staging is 1–6% slower for BF16 and remains within 4% of the direct version for NVFP4. Across all tested variants, changing the direct epilogue’s width up to _N_ =128 affects performance by no more than 0.5%. 

**Relation to the TMEM model.** The main result is that staging improves long- _K_ GEMM performance, while wider TMEM loads provide little benefit. This matches the accumulator-load estimate from Section 3. Our original protocol expected wider loads to help, but also listed the alternative we observe here as outcome (ii) (Appendix E). 

At _N_ =32, the two 1-SM FP8 variants use the same number 

of mainloop stages and the same accumulator loads: eight LDTM.x32 instructions per tile. Their register counts are also nearly identical, at 78 for direct and 77 for staged. 

The main difference is how they store results. The staged version adds a 17 KB shared-memory buffer and replaces 34 static STG instructions with TMA bulk stores. This points to the output-store path as the source of the improvement. 

To check this, we predicate off the global stores while leaving the rest of each kernel unchanged. The two variants then perform within 0.6% of each other on two B200 nodes and one GB300. Prefetching the TMEM load also has no measurable effect (Section K). 

The direct version spends 15–20% of its execution time on stores, with each instruction writing 16 B into each of 32 rows. For the staged version, stores account for only 7–10% because TMA writes complete lines. 

We see a similar pattern in CUTLASS’s FMHA kernel, where direct output stores are 4–7% slower than staging. Wider loads, however, make performance worse. In the kernel’s register-capped warps, a 32-column correction load is 3–5% slower than a 16-column load (Section K). For the long- _K_ GEMMs studied here, wider TMEM loads do not produce a measurable speedup. 

**Short** _K_ **.** We also test whether load width matters more when the mainloop is shorter. A synthetic FP8 1-SM benchmark on two B200 nodes fixes the mainloop at three stages and varies _K_ . 

At _K_ =384, staged/128 completes about 14% faster than staged/32, which is the matched CUTLASS default. As _K_ increases, the fastest width becomes smaller. 

We evaluate a TMEM-based selector whose choices were fixed before testing. It selects the fastest configuration at _K_ =384, but fails to win at the required two of three test sizes. At _K_ =1536, its choice is 3.4–3.7% slower than the fastest configuration. 

Because changing width also affects register usage and shared memory, these results compare complete kernel configurations rather than isolating the cost of TMEM transfers (Appendix E). We next examine how memory reuse and SM clock frequency affect performance. 

## 5 THE MEMORY SYSTEM AND THE CLOCK

Blackwell’s larger L2 cache allows more GEMMs to reuse cached data, but the relationship between memory performance and clock speed differs across the four GPUs. We begin by comparing Blackwell’s memory hierarchy with Hopper’s, then examine how L2 bandwidth and latency change as the SM clock is reduced. These results provide context for the GEMM experiments in Section 6. 

**Changes from Hopper.** Blackwell’s largest memory bandwidth improvements come from L2 and HBM (Table 3). Shared-memory latency, L1 and shared-memory bandwidth per SM ( _∼_ 127–128 B/cycle/SM), and the 32-bank conflict penalty (1 _/k_ for a _k_ -way conflict) remain close to Hopper levels on all four GPUs. L1 latency, however, increases by 12–14%. 

L2 bandwidth reaches approximately 23 TB/s in the 32-bit probe, a 2.3–2.6 _×_ improvement over H100. HBM3e streaming reaches 6.7–7.0 TB/s for both reads and stores, about 2.2 _×_ Hopper’s bandwidth. For comparison, our H200 control, which uses a Hopper chip with HBM3e, reaches 4.2 TB/s with a DRAM latency of 472 cycles. The B200 reaches 6.7 TB/s with a latency of 416 cycles. 

This comparison does not isolate the effects of the memory controller, interface width, or other architectural differences. Both latency measurements use the sequential pointer walk from the Hopper benchmark suite, which keeps DRAM pages open. A randomized pointer chase takes roughly twice as long (Appendix C). 

Blackwell also has 2.5 _×_ as much L2 capacity. As a result, a global-memory latency test or GEMM sized for Hopper’s 50 MiB L2 may run entirely from L2 on Blackwell. We examine this effect in Section 6. 

**The L2 and the SM clock.** On B200, L2 bandwidth decreases almost proportionally with SM clock speed. The other three GPUs behave differently, retaining more bandwidth as the clock falls. 

We measure this by locking each GPU’s clock and running the same L2 bandwidth probe from its highest sustained frequency down to 1005 MHz (Table 4). Every clock setting is verified, and no throttling is reported during the measurements. For each sweep, we calculate the log-log slope _k_ between measured SM frequency and delivered L2 bandwidth. A value of _k_ =1 indicates proportional scaling. 

This distinction matters because production kernels often operate below their nominal clock frequency when power-limited. On two B200 GPUs, we measure slopes of _k_ = 1.00 and 1.01. At 1005 MHz, L2 bandwidth is 49% lower than at the nominal clock, while throughput per actual cycle remains nearly constant at 73–79 B/cycle/SM. 

The other three GPUs have slopes between _k_ = 0.44 and 0.58. Halving their clock speed reduces bandwidth by only 1.4–1.5 _×_ , meaning that the number of bytes transferred per actual cycle increases as frequency falls. 

The difference cannot be explained by chip or host type alone. GB300 behaves similarly to B300, which shares its chip but uses a different host, and to GB200, which shares its host type but uses a different chip. The B200 result also remains consistent across three driver versions, with _k_ = 0.99–1.01 (Appendix K). 

We also measure dependent L2-hit latency using both SM cycles (%clock64) and nanoseconds (%globaltimer). On B200, the latency remains constant in SM cycles across clock settings, varying by no more than one cycle on each of three GPUs. Consequently, the same access takes longer in nanoseconds as the SM clock decreases. 

On GB300 and GB200, latency follows a different pattern. The measurements fit 178 cycles + 56 ns and 160 cycles + 66 ns, respectively (Section K). At the highest clock frequencies, the fixed-nanosecond component accounts for roughly one-third to one-half of total latency. 

At nominal clocks, L2 bandwidth is similar across all four GPUs, ranging from 21.5 to 24.1 TB/s. For this reason, Table 3 reports bandwidth in TB/s. Overall, the measurements show that B200’s L2 bandwidth scales almost directly with SM frequency, while the other GPUs are less sensitive. Applying B200’s scaling behavior to those GPUs would therefore overestimate the performance loss from lowering the clock. 

**Two L2 partitions.** Blackwell has one L2 partition per die, although Hopper’s single-die L2 is also divided into partitions. Fan et al. (2026) identify the physical relationship between SMs and L2 partitions on B200. They find that remote L2 hits take nearly twice as long as local hits, approximately 725 versus 364 cycles. 

Their coherence experiments also show that copies of remote cache lines reduce effective L2 capacity to 64.7% of physical capacity on B200 and 65.8% on H200. Since H200 uses a single-die package, this effect is not unique to multi-die GPUs. 


_Table 3._ Memory hierarchy: latency in SM cycles (normalize by clock before comparing: GB300 2070, GB200 2062, B300 2032, B200 1965, H200 and H100 1980 MHz) and bandwidth. Blue: the level Blackwell adds (TMEM) and the shared levels it widens. H200 is the memory-generation control (Hopper chip, HBM3e). L2 bandwidth is the like-for-like 32-bit probe, in TB/s only because under a locked clock the parts bind differently (Table 4); at nominal clocks the devices overlap within a _±_ 4% GPU-to-GPU band. DRAM latency is the sequential-walk (open-page) convention on every <u>part; a randomized 128 B chase reads</u> _∼_ 2 _×_ higher. —: not measured. 

| | | Hopper | Hopper | Blackwell sm 100 | Blackwell sm 100 | Blackwell Ultra sm 103 | Blackwell Ultra sm 103 |
|---|---|---|---|---|---|---|---|
|Level|Metric|H100|H200|B200|GB200|B300|GB300|
|L1|latency (cycles)|41.1|41.3|46.2|46.9|46.5|46.9|
|Shared|latency (cycles)|29.0|29.0|28.6|28.6|28.6|28.6|
|L2|latency (cycles)|272|279.4|291.7|300.5|293.1|304.3|
|DRAM|latency (cycles)|_∼_481|472.0_±_0.0|416.5_±_0.5|441.3|433.6|445.6_±_0.5|
|TMEM|load-use incl. address (cycles)|—|—|**34.1**|**34.1**|**34.1**|**34.1**|
|L1|BW (B/cycle/SM)|126.0|126.3|127.3|127.3|—|126.2|
|Shared|BW (B/cycle/SM)|127.9|127.6|128.1|128.0|128.0|128.0|
|L2|BW (TB/s, 32-bit probe)|_∼_9_._4|9.4|**23.0**|**21.5**|**23.0**|**24.1**|
|HBM|BW (TB/s)|3.0|4.22|**6.72**|**6.93**|**6.66**|**7.02**|



_Table 4._ L2 bandwidth under a locked SM clock: only B200 tracks the clock ( _k≈_ 1, blue). _k_ is the log-log slope of bytes per nominal cycle against the measured SM clock (32-bit probe, two blocks per SM); _k_ =1 is bandwidth proportional to the clock, _k_ =0 clock-invariant. Rungs run in _∼_ 200 MHz steps from the top locked rung (B200 1845, GB200 1950, B300 1905, GB300 1957 MHz) to 1005 MHz; TB/s at the top and bottom rung. _k ≥_ 1600: the same slope over the rungs whose measured clock is at least 1600 MHz. 

|part (host, chip, SMs)|node/GPU|TB/s top_→_bottom|_k_full|_k ≥_1600|
|---|---|---|---|---|
|B200 (x86, sm 100, 148)|08/0|21_._7_→_11_._8|**1.00**|**1.05**|
||08/4|19_._9_→_10_._8|**1.01**|**0.94**|
|GB200 (Grace, sm 100, 152)|04/0|22_._8_→_15_._8|0_._52|0_._13|
||03/0|21_._8_→_15_._9|0_._44|0_._22|
||03/1|22_._5_→_16_._0|0_._49|_−_0_._03|
|B300 (x86, sm 103, 148)|04/0|21_._1_→_15_._5|0_._44|0_._58|
||04/5|22_._9_→_15_._4|0_._58|0_._63|
|GB300 (Grace, sm 103, 152)|11/0|23_._2_→_15_._9|0_._53|0_._41|
||11/1|22_._5_→_15_._9|0_._47|0_._50|



Our logical-address pointer chase does not identify the physical mapping between SMs and L2 partitions. We therefore do not use it to make claims about local or remote L2 latency (Appendix C). 

Instead, our pure-read experiments examine the effect on cache capacity. We find that data loses L2 residency sooner when the same cache lines are read by SMs in both %smid halves (Section 6). This behavior is consistent with copies of cache lines being maintained across partitions. 

## 6 GEMMS IN A SERVING WORKLOAD

We examine how GEMM performance changes between isolated benchmarks, a replayed decode sequence, and a profiled inference engine. Blackwell’s 126.5 MiB L2 is nominally large enough to hold individual Llama-3.18B (Grattafiori et al., 2024) projection weights in NVFP4 or FP8, as well as several in BF16. Repeatedly running the same projection can therefore keep its weights in L2. During a decode sequence, however, the model accesses many different weights, which must largely be streamed from HBM. We use the same kernels as vLLM 0.28.0: cuBLASLt for BF16, CUTLASS for FP8, and FlashInfer’s block-scaled CUTLASS (Ye et al., 2025) for NVFP4. We verify the kernel identities in the experiments below. 

**The isolated speedup.** At decode _M_ =32, we benchmark each Llama-3.1-8B projection by repeatedly calling the GEMM APIs used by vLLM (Kwon et al., 2023) with the same weight tensor. We refer to this as the _hot_ baseline, since repeated calls can reuse weights from L2 when they fit. 

On B200, this setup gives speedups over BF16 of 1.86 _×_ for FP8 and 3.19 _×_ for NVFP4. The NVFP4 gate–up weight occupies 56 MiB, or 63 MiB including block scales. In the hot benchmark, its measured payload bandwidth reaches 8.3 TB/s, increasing to 9.3 TB/s when scales are included. Both values exceed peak HBM bandwidth, indicating that the data is being served from L2. 

**When weights stop fitting in L2.** The transition from cached weights to HBM streaming occurs over roughly 0.5–1 _×_ nominal L2 capacity. To measure this boundary, we cycle through _n_ independent copies of a projection’s weights within a single CUDA graph. We time the graph without a profiler and keep the rest of the workload unchanged (Figure 3). The experiment includes seven series spanning three projections and three precisions. 

Five series cover both sides of the transition, and all five show a similar pattern. At working-set sizes of 54–64 MiB, execution time remains within 2% of the hot baseline. By 72–128 MiB, it is more than 5% slower. At 96–126 MiB, it comes within 3% of the steady HBM-streaming time. 





_Figure 3._ **Where the hot-cache bias of an isolated GEMM lives** (B200, vLLM’s GEMM kernels, _M_ =32; shaded: 0.5–1 _×_ the 126.5 MiB L2; medians of five measurements, min–max range _≤_ 0.6%, a second GPU within 5.3%). **(a)** CUDA-graph time per call, normalized to one weight copy (hot), as more distinct copies are cycled; the FP8 and BF16 gate–up copies start at 0.89 _×_ and 1.8 _×_ L2. **(b)** Differential cold-cache estimates (call plus flush minus flush only, Appendix D; one copy, 512 MiB write or read-only flush) against the 19 plateau conditions at _≥_ 1.2 _×_ L2: both lie above every plateau except the read flush of the over-L2 BF16 gate–up. **(c)** Speedup over BF16 at matched site and weight-reuse working set. BF16 time is interpolated only within its measured footprint range; ratios outside that range are omitted. Methods and controls: Appendix D. 

Beyond this point, time remains nearly constant up to the largest working sets tested, between 3.5 and 8 _×_ L2. The increase is monotonic, and the L2 performance counters show the same transition. 

With a single weight copy, the L2 hit rate is 1.000 and no DRAM reads occur. Starting at approximately 0.9 _×_ L2 capacity, the hit rate falls to 0.12–0.16, and each call reads one copy of the weights from DRAM. 

Two additional experiments show that reuse distance, the amount of data accessed between consecutive uses of a weight, is the relevant factor. This quantity also appears in tile-level cache models (Mo et al., 2026). When each weight copy is used twice consecutively, execution time agrees with the average of the hot and cycling times within 4%. We also test a single weight copy with unrelated read traffic equivalent to ( _n−_ 1) additional copies between calls. This takes 0.97–1.07 _×_ as long as cycling through _n_ copies. 

We repeat the experiment on GB300, which uses sm 103 and has a 129.25 MiB L2. Results from two GPUs agree within 0.3%. The transition occurs at nearly the same fractions of L2 capacity and produces similar slowdowns. For o proj NVFP4, the hot regime ends at 0.56 _×_ L2 and the streaming plateau begins at 0.84 _×_ , compared with 0.57 and 0.85 _×_ on B200. 

**Why caching can fail below nominal L2 capacity.** The weight-cycling experiment establishes where cache residency is lost, but it does not identify the mechanism. In particular, it cannot distinguish between copies of cache lines being maintained in both L2 partitions and the GEMM access pattern simply having less usable cache capacity. 

We investigate the first possibility with a pure-read experiment (Appendices D and J). One persistent CTA runs on each SM and reads a slice of the working set. In the _fixed_ mapping, CTA _b_ always reads slice _b_ . In the _rotating_ mapping, it reads slice ( _b_ + _i_ ) mod _n_ SM at step _i_ . Both mappings transfer the same amount of data. We use 20 steps per launch at 1200 MHz and test two GPUs per part. 

Both mappings begin losing residency at 0.8–1.0 _×_ L2. However, when every SM eventually reads every line, the rotating mapping loses bandwidth earlier. At working-set sizes of 0.6–0.8 _×_ L2, it achieves only 0.67–0.77 _×_ the fixed mapping’s bandwidth on GB200 and GB300, and 0.80–0.91 _×_ on B200. The fixed mapping still fits in cache over this range, while the rotating mapping does not. 

This behavior is consistent with cross-partition copies reducing effective L2 capacity, as reported by Fan et al. (2026). We also test exactly two readers per cache line. Between approximately 0.5 and 0.9 _×_ L2, placing those readers in different %smid halves gives 0.82–0.97 _×_ the bandwidth obtained when both are in the same half. Outside this range, their performance is nearly identical (Section K). 

In a decode GEMM, each weight line is read by one CTA per call, but that CTA may run on a different SM during the next call. We have not established whether this pattern reduces usable capacity in the same way as the two-reader experiment. The exact cause of the cache-residency transition in the engine kernels therefore remains unresolved. 


**Cold-cache baselines.** Cycling through different weights instead of repeatedly using one copy increases GEMM time, especially for low-precision formats. NVFP4 slows by 1.23–1.78 _×_ . FP8 slows by 1.31 _×_ for o proj but shows no slowdown for the 112 MiB gate–up weight. BF16 slows by only 1.01–1.06 _×_ . 

For o proj, the NVFP4-over-BF16 speedup falls from 2.41 _×_ with one weight per precision to 2.01 _×_ on the streaming plateau. The FP8-over-BF16 speedup similarly drops from 1.86 _×_ to 1.50 _×_ . These isolated comparisons use different weight sizes. Figure 3(c) therefore reports footprintmatched ratios only where the measured working-set ranges overlap. 

Library benchmarks commonly use rotating buffers or cache flushing. The rotating-buffer method (AMD, 2026) corresponds to our _n_ -copy experiment. Our differential flush baseline (Appendix D) differs from Triton’s do_bench (Triton developers, 2026), which times the call immediately after flushing. 

With a 512 MiB write flush between calls, the differential estimate exceeds the measured streaming plateau by 18–53% in all 19 conditions at working-set sizes of at least 1.2 _×_ L2. The read-flush estimate ranges from 1.5% below to 29% above the plateau. 

At o proj, both estimators also give the wrong ordering of precision-dependent slowdowns. The write-flush estimate suggests that NVFP4 slows more than FP8, by 1.94 _×_ versus 1.55 _×_ . Our weight-cycling measurements instead show slowdowns of 1.27 _×_ and 1.31 _×_ , respectively. 

There are at least two possible explanations, neither of which we have verified. Flushing may evict activations, scales, and outputs that would otherwise remain cached during an actual decode step. Also, the time required to flush and execute a GEMM together may differ from the sum of their separately measured times. 

We could not validate the direct post-flush control because its reused- and cycled-weight timings did not meet the required agreement of _±_ 5% with CUDA-graph measurements (Appendix D). The discrepancies reported here therefore apply specifically to our differential flush estimator. 

**From isolated GEMMs to a GEMM-sequence replay.** To better represent inference, we replay all 128 projection GEMMs from a decode step in their original execution order. The complete sequence runs as one CUDA graph and is timed without a profiler. Its weights total approximately 14.0 GB for BF16, 7.0 GB for FP8, and 3.9 GB for NVFP4. 

At concurrency _B_ =32, the NVFP4-over-BF16 speedup falls from 3.19 _×_ in isolation to 2.30 _×_ in the replay. At _B_ =128, it falls from 3.04 _×_ to 2.48 _×_ . FP8 speedup decreases from 1.86 _×_ to 1.63 _×_ at _B_ =32. 

Three fresh-process rounds reproduce the hot-to-replay speedup ratios within 0.02. We also run an independent paired experiment to confirm that the same kernels are being compared. CUDA graph nodes show that the hot and replay kernels match in name and every launch attribute. The engine’s traced kernels likewise match in name, grid dimensions, block dimensions, register usage, and shared memory (Appendices D and K). This paired experiment reproduces the speedup ratios as well. 

**Comparison with profiled engine GEMMs.** The profiled inference engine shows similar results to the replay. NVFP4 speedups are 2.21 _×_ at _B_ =32 and 2.26 _×_ at _B_ =128, while FP8 reaches 1.70 _×_ at _B_ =32. 

Profiling itself reduces request throughput by 28–54%, however, and matching kernel identities does not guarantee that their measured durations are unbiased. For this reason, our main comparison uses profiler-free hot and replay timings. We use unprofiled servers for request-level measurements. 

At _B_ =32, NVFP4 improves request-level time per output token (TPOT) by 1.29 _×_ (Appendix D). The later stages in Figure 4(b) include operations outside GEMM and use different timing scopes. We therefore do not attribute the remaining differences to any single cause. 

The profiled GEMMs show the greatest slowdowns for weights that fit comfortably within L2 during isolated execution. Every NVFP4 projection slows by 1.3–2.0 _×_ , and the 48 MiB BF16 qkv projection slows by 1.58 _×_ . In contrast, the 224 MiB BF16 gate–up weight, which never fits in L2, slows by only 1.01 _×_ . 

Six profiled configurations on GB200 reproduce the per-projection NVFP4 engine-to-isolated ratios within _±_ 0.05. Projections that lose L2 residency do not become faster at GB200’s higher clock, consistent with execution being limited by HBM bandwidth (Appendix D). 

The GEMM shapes remain unchanged, but NVFP4 loses the weight reuse available in isolated benchmarks. This explains why those projections experience the largest slowdowns. Each NVFP4 layer accesses approximately 117 MiB of weights, and the full decode sequence accesses 3.9 GB, well beyond the measured L2 transition. An isolated projection, by contrast, may fit entirely within L2 or sit near the transition boundary. 

**A larger model.** We perform an additional check using a Llama-3.1-70B TP4 shard, comparing isolated GEMM timings with profiled per-projection times from a GEMM-sequence replay (Appendix D). 

The slowdown again depends strongly on whether a projection’s weights fit in L2 during isolated execution. 

_Figure 4._ **GEMM-only speedup and serving context** (B200, Llama-3.1-8B, fixed concurrency; absolute times and estimator definitions in Appendix D). **(a)** _B_ =32: each projection’s time relative to its isolated GEMM time with one weight reused (=1); filled markers show profiled in-engine GEMMs, and hollow markers show leave-one-site-out marginals of the GEMM-sequence replay. The two estimators differ by a median of 3.9% over 24 comparisons. **(b)** Speedup over BF16. The first three stages compare isolated GEMMs, a replay of the 128-GEMM sequence, and profiled in-engine GEMMs; 2.21 _×_ is a GEMM-only ratio. The three context stages show GEMM plus incremental producer/quantization work, the profiled step’s summed kernel time, and unprofiled request-level time per output token (TPOT). These later stages use different timing scopes; their gaps are not attributed here. 

Projections whose weights fit comfortably within L2 slow by 1.3–2.0 _×_ in the replay. Those with weights occupying approximately 0.89 _×_ L2 show ratios of 0.97–1.10. The BF16 gate–up projection, whose weights never fit, slows by 1.06 _×_ , slightly outside our predicted range of 1.0 _±_ 3%. 

Summing the profiled projection times, the per-layer NVFP4 speedup falls from 3.28 _×_ in isolation to 2.44 _×_ in the replay. FP8 changes only slightly, from 1.68 _×_ to 1.71 _×_ , because BF16 also loses cache residency for the smaller projections. 

### Recommendation: match weight reuse and SM clock

For the tested 8B workloads, repeatedly benchmarking a single cached weight overstates the speedup from low-precision GEMMs. Our differential flush estimators also fail to reproduce the streaming plateau and, for o proj, incorrectly rank the precision-dependent slowdowns. A more representative measurement cycles weights through a working set larger than L2 or replays the full decode step, using the clock frequency expected during execution. Our experiments cover GEMMs only. Whether kernels for low-bit weights (Frantar et al., 2024; Xia et al., 2024; Lin et al., 2024) and 4- or 2-bit KV caches (Jia et al., 2026; Xia et al., 2025; Zhou et al., 2026) show similar benchmarking bias remains untested. 

## 7 LIMITATIONS AND CONCLUSION

**Limitations.** Our reported intervals come from repeated measurements on individual GPUs, while comparisons across devices require separate replication (Section 2, Appendices J and K). The Grace variants also differ in SM count, clock speed, and memory bus width, making it difficult to isolate the effects of the chip and host. We examine how TMEM behavior affects complete kernels using one GEMM family and one attention kernel, so the results may not extend to every kernel design. The observed L2 transition at 0.5–1 _×_ nominal capacity applies to the workloads we tested. We have not established whether the same behavior holds for larger model shards or different execution schedules, nor have we identified its exact cause in engine GEMMs. Profiling may also affect the measured in-engine GEMM times (Section 6). 

**Conclusion.** Although the four GPUs show similar TMEM bandwidth, this does not mean they deliver the same kernel performance. The choice of output-store path, the amount of weight reuse, and the SM clock all affect the speedups observed in practice (Table 5). Our benchmark collection and appendix measurements provide a starting point for further work on Blackwell performance. 






_Table 5._ Practical findings from this study and their limitations. 

|Decision|Evidence and limit|
|---|---|
|Store path|Staging FP8 output reduces prefill time by 8–12% on the 1-SM tile, but only 0.3–2.4% on the 2-SM tile.|
|Load width|Changing width affects long-_K_ direct-store GEMM time by less than 0.2%. At synthetic _K_=384, staged/128 is about 14% faster than staged/32, although the TMEM-based selector does not consistently outperform three baselines.|
|Precision gain|With fixed kernels, the 8B NVFP4/BF16 GEMM speedup falls from 3.19× with cached weights to 2.30× in a replayed decode step.|
|Clock|Reducing the SM clock lowers B200’s L2 bandwidth almost proportionally, while the other GPUs retain more bandwidth.|




## REFERENCES

- Abdelkhalik, H., Arafa, Y., Santhi, N., and Badawy, A.-H. A. Demystifying the Nvidia Ampere architecture through microbenchmarking and instruction-level analysis. In _2022 IEEE High Performance Extreme Computing Conference (HPEC)_ , pp. 1–8, 2022. doi: 10.1109/HPEC55821.2022.9926299. 

- AMD. hipBLASLt clients: hipblaslt-bench. https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/conceptual/hipblaslt-clients.html, 2026. Option --rotating: rotating memory blocks for each iteration. Accessed 2026-10. 

- Chen, K. and Patel, D. Dissecting Nvidia Blackwell - tensor cores, PTX instructions, SASS, floorsweep, yield. SemiAnalysis newsletter. https://newsletter.semianalysis.com/p/dissecting-nvidia-blackwelltensor; code: https://github.com/SemiAnalysisAI/microbench-blackwell, March 2026. March 31, 2026. Accessed 2026-10-28. 

- Chen, T.-R. Spec sheets are not kernels: An ISA- and source-level audit of INT8 availability on NVIDIA Blackwell Ultra. _arXiv preprint arXiv:2608.11693_ , 2026. 

- Dao-AILab. FlashAttention-4. https://github.com/Dao-AILab/flash-attention, 2025a. 

- Dao-AILab. QuACK: A quirky assortment of CuTe kernels. https://github.com/Dao-AILab/quack, 2025b. 

- Egiazarian, V., Castro, R. L., Kuznedelev, D., Panferov, A., Kurtic, E., Pandit, S., Marques, A., Kurtz, M., Ashkboos, S., Hoefler, T., and Alistarh, D. Bridging the gap between promise and performance for microscaling FP4 quantization. _arXiv preprint arXiv:2509.23202_ , 2025. 

- Fan, X., Wang, J., Cui, W., Zhao, H., Huang, Z., Zhou, Y., Qiu, Y., Sun, S., He, B., Chen, Q., and Guo, M. Dissecting how die scaling breaks GPU fine-grained scheduling. _arXiv preprint arXiv:2609.24270_ , 2026. 

- Frantar, E., Castro, R. L., Chen, J., Hoefler, T., and Alistarh, D. MARLIN: Mixed-precision auto-regressive parallel inference on large language models. _arXiv preprint arXiv:2408.11743_ , 2024. 

- Grattafiori, A., Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., Letman, A., Mathur, A., Schelten, A., Vaughan, A., Yang, A., Fan, A., Goyal, A., Hartshorn, A., Yang, A., Mitra, A., Sravankumar, A., Korenev, A., Hinsvark, A., Rao, A., Zhang, A., Rodriguez, A., Gregerson, A., Spataru, A., Roziere, B., Biron, B., Tang, B., Chern, B., Caucheteux, C., Nayak, C., Bi, C., Marra, C., McConnell, C., Keller, C., Touret, C., Wu, C., Wong, C., Ferrer, C. C., Nikolaidis, C., Allonsius, D., Song, D., Pintz, D., Livshits, D., Wyatt, D., Esiobu, D., Choudhary, D., Mahajan, D., Garcia-Olano, D., Perino, D., Hupkes, D., Lakomkin, E., AlBadawy, E., Lobanova, E., Dinan, E., Smith, E. M., Radenovic, F., Guzman, F., Zhang, F.,´ Synnaeve, G., Lee, G., Anderson, G. L., Thattai, G., Nail, G., Mialon, G., Pang, G., Cucurell, G., Nguyen, H., Korevaar, H., Xu, H., Touvron, H., Zarov, I., Ibarra, I. A., Kloumann, I., Misra, I., Evtimov, I., Zhang, J., Copet, J., Lee, J., Geffert, J., Vranes, J., Park, J., Mahadeokar, J., Shah, J., van der Linde, J., Billock, J., Hong, J., Lee, J., Fu, J., Chi, J., Huang, J., Liu, J., Wang, J., Yu, J., Bitton, J., Spisak, J., Park, J., Rocca, J., Johnstun, J., Saxe, J., Jia, J., Alwala, K. V., Prasad, K., Upasani, K., Plawiak, K., Li, K., Heafield, K., Stone, K., El-Arini, K., Iyer, K., Malik, K., Chiu, K., Bhalla, K., Lakhotia, K., Rantala-Yeary, L., van der Maaten, L., Chen, L., Tan, L., Jenkins, L., Martin, L., Madaan, L., Malo, L., Blecher, L., Landzaat, L., de Oliveira, L., Muzzi, M., Pasupuleti, M., Singh, M., Paluri, M., Kardas, M., Tsimpoukelli, M., Oldham, M., Rita, M., Pavlova, M., Kambadur, M., Lewis, M., Si, M., Singh, M. K., Hassan, M., Goyal, N., Torabi, N., Bashlykov, N., Bogoychev, N., Chatterji, N., Zhang, N., Duchenne, O., C¸ elebi, O., Alrassy, P., Zhang, P., Li, P., Vasic, P., Weng, P., Bhargava, P., Dubal, P., Krishnan, P., Koura, P. S., Xu, P., He, Q., Dong, Q., Srinivasan, R., Ganapathy, R., Calderer, R., Cabral, R. S., Stojnic, R., Raileanu, R., Maheswari, R., Girdhar, R., Patel, R., Sauvestre, R., Polidoro, R., Sumbaly, R., Taylor, R., Silva, R., Hou, R., Wang, R., Hosseini, S., Chennabasappa, S., Singh, S., Bell, S., Kim, S. S., Edunov, S., Nie, S., Narang, S., Raparthy, S., Shen, S., Wan, S., Bhosale, S., Zhang, S., Vandenhende, S., Batra, S., Whitman, S., Sootla, S., Collot, S., Gururangan, S., Borodinsky, S., Herman, T., Fowler, T., Sheasha, T., Georgiou, T., Scialom, T., Speckbacher, T., Mihaylov, T., Xiao, T., Karn, U., Goswami, V., Gupta, V., Ramanathan, V., Kerkez, V., Gonguet, V., Do, V., Vogeti, V., Albiero, V., Petrovic, V., Chu, W., Xiong, W., Fu, W., Meers, W., Martinet, X., Wang, X., Wang, X., Tan, X. E., Xia, X., Xie, X., Jia, X., Wang, X., Goldschlag, Y., Gaur, Y., Babaei, Y., Wen, Y., Song, Y., Zhang, Y., Li, Y., Mao, Y., Coudert, Z. D., Yan, Z., Chen, Z., Papakipos, Z., Singh, A., Srivastava, A., Jain, A., Kelsey, A., Shajnfeld, A., Gangidi, A., Victoria, A., Goldstand, A., Menon, A., Sharma, A., Boesenberg, A., Baevski, A., Feinstein, A., Kallet, A., Sangani, A., Teo, A., Yunus, A., Lupu, A., Alvarado, A., Caples, A., Gu, A., Ho, A., Poulton, A., Ryan, A., Ramchandani, A., Dong, A., Franco, A., Goyal, A., Saraf, A., Chowdhury, A., Gabriel, A., Bharambe, A., Eisenman, A., Yazdan, A., James, B., Maurer, B., Leonhardi, B., Huang, B., Loyd, B., Paola, B. D., Paranjape, B., Liu, B., Wu, B., Ni, B., Hancock, B., Wasti, B., Spence, B., Stojkovic, B., Gamido, B., Montalvo, B., Parker, C., Burton, C., Mejia, C., Liu, C., Wang, C., Kim, C., Zhou, C., Hu, C., Chu, C.H., Cai, C., Tindal, C., Feichtenhofer, C., Gao, C., Civin, D., Beaty, D., Kreymer, D., Li, D., Adkins, D., Xu, D., Testuggine, D., David, D., Parikh, D., Liskovich, D., Foss, D., Wang, D., Le, D., Holland, D., Dowling, E., Jamil, E., Montgomery, E., Presani, E., Hahn, E., Wood, E., Le, E.-T., Brinkman, E., Arcaute, E., Dunbar, E., Smothers, E., Sun, F., Kreuk, F., Tian, F., Kokkinos, F., Ozgenel, F., Caggioni, F., Kanayet, F., Seide, F., Florez, G. M., Schwarz, G., Badeer, G., Swee, G., Halpern, G., Herman, G., Sizov, G., Zhang, G. J., Lakshminarayanan, G., Inan, H., Shojanazeri, H., Zou, H., Wang, H., Zha, H., Habeeb, H., Rudolph, H., Suk, H., Aspegren, H., Goldman, H., Zhan, H., Damlaj, I., Molybog, I., Tufanov, I., Leontiadis, I., Veliche, I.-E., Gat, I., Weissman, J., Geboski, J., Kohli, J., Lam, J., Asher, J., Gaya, J.-B., Marcus, J., Tang, J., Chan, J., Zhen, J., Reizenstein, J., Teboul, J., Zhong, J., Jin, J., Yang, J., Cummings, J., Carvill, J., Shepard, J., McPhie, J., Torres, J., Ginsburg, J., Wang, J., Wu, K., U, K. H., Saxena, K., Khandelwal, K., Zand, K., Matosich, K., Veeraraghavan, K., Michelena, K., Li, K., Jagadeesh, K., Huang, K., Chawla, K., Huang, K., Chen, L., Garg, L., A, L., Silva, L., Bell, L., Zhang, L., Guo, L., Yu, L., Moshkovich, L., Wehrstedt, L., Khabsa, M., Avalani, M., Bhatt, M., Mankus, M., Hasson, M., Lennie, M., Reso, M., Groshev, M., Naumov, M., Lathi, M., Keneally, M., Liu, M., Seltzer, M. L., Valko, M., Restrepo, M., Patel, M., Vyatskov, M., Samvelyan, M., Clark, M., Macey, M., Wang, M., Hermoso, M. J., Metanat, M., Rastegari, M., Bansal, M., Santhanam, N., Parks, N., White, N., Bawa, N., Singhal, N., Egebo, N., Usunier, N., Mehta, N., Laptev, N. P., Dong, N., Cheng, N., Chernoguz, O., Hart, O., Salpekar, O., Kalinli, O., Kent, P., Parekh, P., Saab, P., Balaji, P., Rittner, P., Bontrager, P., Roux, P., Dollar, P., Zvyagina, P., Ratanchandani, P., Yuvraj, P., Liang, Q., Alao, R., Rodriguez, R., Ayub, R., Murthy, R., Nayani, R., Mitra, R., Parthasarathy, R., Li, R., Hogan, R., Battey, R., Wang, R., Howes, R., Rinott, R., Mehta, S., Siby, S., Bondu, S. J., Datta, S., Chugh, S., Hunt, S., Dhillon, S., Sidorov, S., Pan, S., Mahajan, S., Verma, S., Yamamoto, S., Ramaswamy, S., Lindsay, S., Lindsay, S., Feng, S., Lin, S., Zha, S. C., Patil, S., Shankar, S., Zhang, S., Zhang, S., Wang, S., Agarwal, S., Sajuyigbe, S., Chintala, S., Max, S., Chen, S., Kehoe, S., Satterfield, S., Govindaprasad, S., Gupta, S., Deng, S., Cho, S., Virk, S., Subramanian, S., Choudhury, S., Goldman, S., Remez, T., Glaser, T., Best, T., Koehler, T., Robinson, T., Li, T., Zhang, T., Matthews, T., Chou, T., Shaked, T., Vontimitta, V., Ajayi, V., Montanez, V., Mohan, V., Kumar, V. S., Mangla, V., Ionescu, V., Poenaru, V., Mihailescu, V. T., Ivanov, V., Li, W., Wang, W., Jiang, W., Bouaziz, W., Constable, W., Tang, X., Wu, X., Wang, X., Wu, X., Gao, X., Kleinman, Y., Chen, Y., Hu, Y., Jia, Y., Qi, Y., Li, Y., Zhang, Y., Zhang, Y., Adi, Y., Nam, Y., Wang, Y. S., Zhao, Y., Hao, Y., Qian, Y., Li, Y., He, Y., Rait, Z., DeVito, Z., Rosnbrick, Z., Wen, Z., Yang, Z., Zhao, Z., and Ma, Z. The Llama 3 herd of models. _arXiv preprint arXiv:2407.21783_ , 2024. 

- Hoefler, T. and Belli, R. Scientific benchmarking of parallel computing systems: Twelve ways to tell the masses when reporting performance results. In _Proc. ACM/IEEE SC_ , 2015. 

- Jarmusch, A., Graddon, N., and Chandrasekaran, S. Dissecting the NVIDIA Blackwell architecture with microbenchmarks. _arXiv preprint arXiv:2507.10789_ , 2025. 

- Jia, J., Li, J., Zhou, Z., Heo, J. H., Wang, J., Dao, T., Song, S. L., Athiwaratkun, B., Xu, C., Zhang, T., and Wu, X. SAW-INT4: System-aware 4-bit KV-cache quantization for real-world LLM serving. _arXiv preprint arXiv:2604.19157_ , 2026. 

- Jia, Z., Maggioni, M., Staiger, B., and Scarpazza, D. P. Dissecting the NVIDIA Volta GPU architecture via microbenchmarking. _arXiv preprint arXiv:1804.06826_ , 2018. 

- Jia, Z., Maggioni, M., Smith, J., and Scarpazza, D. P. Dissecting the NVidia Turing T4 GPU via microbenchmarking. _arXiv preprint arXiv:1903.07486_ , 2019. 

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP)_ , 2023. 

- Lin, Y., Tang, H., Yang, S., Zhang, Z., Xiao, G., Gan, C., and Han, S. QServe: W4A8KV4 quantization and system co-design for efficient LLM serving. _arXiv preprint arXiv:2405.04532_ , 2024. 

- Luo, W., Fan, R., Li, Z., Du, D., Wang, Q., and Chu, X. Benchmarking and dissecting the NVIDIA Hopper GPU architecture. In _2024 IEEE International Parallel and Distributed Processing Symposium (IPDPS)_ , pp. 656–667. IEEE, 2024. 

- Luo, W., Fan, R., Li, Z., Du, D., Liu, H., Wang, Q., and Chu, X. Dissecting the NVIDIA Hopper architecture through microbenchmarking and multiple level analysis. _arXiv preprint arXiv:2501.12084_ , 2025. 

- Markidis, S., Chien, S. W. D., Laure, E., Peng, I. B., and Vetter, J. S. NVIDIA tensor core programmability, performance & precision. In _Proc. IEEE IPDPSW_ , 2018. 


- Mei, X. and Chu, X. Dissecting GPU memory hierarchy through microbenchmarking. _IEEE Transactions on Parallel and Distributed Systems_ , 28(1):72–86, 2017. doi: 10.1109/TPDS.2016.2549523. 

- Micikevicius, P., Stosic, D., Burgess, N., Cornea, M., Dubey, P., Grisenthwaite, R., Ha, S., Heinecke, A., Judd, P., Kamalu, J., Mellempudi, N., Oberman, S., Shoeybi, M., Siu, M., and Wu, H. FP8 formats for deep learning. _arXiv preprint arXiv:2209.05433_ , 2022. 

- Mo, Z., Cheng, Y., Wang, L., Tang, Z., Xu, L., Li, G., Dong, Y., Ma, L., Xia, Y., Xue, J., Yang, F., Mai, L., Yang, Z., Luk, W., and Fan, H. TileSight: A first-principles tile-centric analytical GPU performance model from cores to clusters. _arXiv preprint arXiv:2607.22432_ , 2026. 

- NVIDIA. NVIDIA Blackwell architecture technical brief. https://www.nvidia.com/en-us/datacenter/technologies/blackwellarchitecture/, 2024. 

- NVIDIA. NVIDIA GB300 NVL72. https://www.nvidia.com/en-us/data-center/gb300nvl72/, 2025a. 

- NVIDIA. NVIDIA unveils Rubin CPX: A new class of GPU designed for massive-context inference. https://nvidianews.nvidia.com/news/nvidia-unveils-rubin-cpx-a-new-class-of-gpu-designed-for-massive-context-inference, 2025b. 

- NVIDIA. Inside NVIDIA Blackwell Ultra: The chip powering the AI factory era. https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/, 2025c. 

- NVIDIA. CUTLASS: CUDA templates for linear algebra subroutines. https://github.com/NVIDIA/cutlass, 2026a. Version 4.6.0, commit e8ecfad7 (descriptor cross-check); 4.8.0-dev, commit d907cad0 (X2 harness). 

- NVIDIA. Parallel thread execution ISA (ptx), version 9.3. https://docs.nvidia.com/cuda/parallel-thread-execution/, 2026b. Accessed 2026-07. 

- NVIDIA. Parallel thread execution ISA version 9.4 (CUDA 13.4 developer preview). https://docs.nvidia.com/cuda/developer-preview/13.4/parallel-thread-execution/, 2026c. 

- NVIDIA. Inside NVIDIA Rubin GPU architecture: Powering the era of agentic AI. https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/, 2026d. 

- Raihan, M. A., Goli, N., and Aamodt, T. M. Modeling deep learning accelerator enabled GPUs. In _Proc. IEEE ISPASS_ , 2019. 

- Rouhani, B. D., Zhao, R., More, A., Hall, M., Khodamoradi, A., Deng, S., Choudhary, D., Cornea, M., Dellinger, E., Denolf, K., Stosic, D., Elango, V., Golub, M., Heinecke, A., James-Roxby, P., Jani, D., Kolhe, G., Langhammer, M., Li, A., Melnick, L., Mesmakhosroshahi, M., Rodriguez, A., Schulte, M., Shafipour, R., Shao, L., Siu, M., Dubey, P., Micikevicius, P., Naumov, M., Verrilli, C., Wittig, R., Burger, D., and Chung, E. Microscaling data formats for deep learning. _arXiv preprint arXiv:2310.10537_ , 2023. 

- Sun, W., Li, A., Geng, T., Stuijk, S., and Corporaal, H. Dissecting tensor cores via microbenchmarks: Latency, throughput and numeric behaviors. _IEEE Transactions on Parallel and Distributed Systems_ , 34(1):246–261, 2023. 

- Triton developers. Triton benchmarking utility triton.testing.do_bench. https://github.com/triton-lang/triton/blob/main/python/triton/testing.py, 2026. Clears a cache buffer before every timed run. Accessed 2026-10. 

- Wong, H., Papadopoulou, M.-M., Sadooghi-Alvandi, M., and Moshovos, A. Demystifying GPU microarchitecture through microbenchmarking. In _Proc. IEEE ISPASS_ , 2010. 

- Xia, H., Zheng, Z., Wu, X., Chen, S., Yao, Z., Youn, S., Bakhtiari, A., Wyatt, M., Zhuang, D., Zhou, Z., Ruwase, O., He, Y., and Song, S. L. FP6-LLM: Efficiently serving large language models through FP6-centric algorithm-system co-design. _arXiv preprint arXiv:2401.14112_ , 2024. 

- Xia, H., Wu, X., Li, J., Wu, R., Wang, J., Wang, J., Li, C., Singhal, A., Shah, A. D., Ariyak, A., Zhuang, D., Zhou, Z., Athiwaratkun, B., Zheng, Z., and Song, S. L. Kitty: Accurate and efficient 2-bit KV cache quantization with dynamic channel-wise precision boost. _arXiv preprint arXiv:2511.18643_ , 2025. 

- Ye, Z., Chen, L., Lai, R., Lin, W., Zhang, Y., Wang, S., Chen, T., Kasikci, B., Grover, V., Krishnamurthy, A., and Ceze, L. FlashInfer: Efficient and customizable attention engine for LLM inference serving. _arXiv preprint arXiv:2501.01005_ , 2025. 

- Zhou, Z., Zhuang, D., Li, J., Chen, Z., Song, S. L., Athiwaratkun, B., and Wu, X. OSCAR: Offline spectral covariance-aware rotation for 2-bit KV cache quantization. _arXiv preprint arXiv:2605.17757_ , 2026. 

## AI USAGE DISCLOSURE

Claude, GPT and Gemini (via Claude Code, Codex and Cursor) assisted with writing, figures/tables, reference checks, some benchmark/analysis code and author-directed control experiments (Appendices J–K). The authors take full responsibility for the paper. 


## APPENDIX: SCOPE AND ORGANIZATION

The main text presents the core results; this appendix supplies the protocols, controls, and detailed measurements needed to audit them. The following guide points to the final evidence for each contribution. 

**TMEM model and instruction rates (Section 3).** Section A gives the coverage, repeatability, measurement discipline, and provenance. Section B specifies the TMEM probes and reports the bandwidth sweep, accumulator-drain measurements, tensor-core rates, library baselines, and concurrent-MMA experiment. Placement controls are in Section J; their four-part replication and the wider-load checks are in Section K (Tables 73 to 75). The latter also contains the known-input _K_ =96 check and the in-kernel clock verification. 

**Complete GEMM and attention kernels (Section 4).** Section E records the GEMM harness, correctness checks, resources, and complete results. The store-removal and prefetch controls, fixed-stage comparisons, smaller decode tile, and streaming-weight checks are in Section K (Tables 70 to 72). That section also gives the attention extension (Table 78). These controls distinguish an output-store benefit from effects caused by register pressure or mainloop depth. 

**Memory, clock, and working set (Sections 5 and 6).** Section C provides the memory-system detail. Section D defines the GEMM-replay and engine estimators, reports the reuse-distance and cache-flush experiments, and includes the 70B-shard check. Section J adds the full-rotation read control. Section K gives the dual-timer clock measurements, two-reader controls, and the paired hot/replay experiment with full kernel signatures (Tables 76 and 77). The latter is an independent verification of the main comparison; the historical records and their limitations remain documented in Section D. 

**Additional architectural coverage.** Sections F to I retain the Ultra ISA probes, Hopper-era units, platform integration (Grace-C2C, NVLink, and GPUDirect), and an imported training case study. These provide broader context for the measurement campaign. 

Tables and figures continue the main text’s numbering. For correspondence with the artifact, X2 denotes the epilogue experiment, X3 the 70B shard, X4 the pure-read control, and X5 the TMEM-under-MMA experiment; E6 and E8 denote the GEMM-replay comparison and reuse-boundary sweep. In imported architectural descriptions, sm 100 and sm 103 refer to chip designs; a physical _die_ is one half of the two-die package. 

_Table 6._ Measurement coverage by tier and part (✓ covered, _◦_ partial, — not run; n/a where the part lacks the unit). The reporting convention of Section 2 rests on this matrix: family-wide claims draw only on tiers that a part covers, and partial cells are scoped where they are used. 

|Tier|**B200**|**GB200**|**B300**|**GB300**|
|---|---|---|---|---|
|Microbench (memory/compute/TMEM)|✓|✓|✓|✓|
|tcgen05precision ladder+two-SM|✓|✓|✓|✓|
|Legacymma.synccontrast|✓|✓|—|✓|
|TMA descriptor variants+decompression|✓|✓|—<sup>_a_</sup>|✓|
|GEMM baselines (cuBLASLt/QuACK)|✓|✓|✓|✓|
|TE library GEMM|✓|✓|✓|✓|
|Attention sweep (cuDNN / FA4)|✓|✓|✓|_◦_<sup>_b_</sup>|
|vLLM serving (8B+70B)|✓|✓|✓|✓|
|TRT-LLM serving (8B+70B)|✓|✓ |✓ |_◦_<sup>_c_</sup>|
|Accuracy tasks|✓|_◦_<sup>_d_</sup>|_◦_<sup>_d_</sup>|✓|
|Quantization ablation|✓|✓|✓|✓|
|Power / energy|✓|✓|_◦_<sup>_e_</sup>|✓|
|Library_→_app erosion ladder|✓|✓|_◦_<sup>_f_</sup>|✓|
|Grace-C2C platform tier|n/a|✓|n/a|✓|



> _a_ driver-API quirk on the x86 host under both CUDA 13.0 and 13.1 (Table 53);<sup>_b_</sup> cuDNN only (FA4 not installed there);<sup>_c_</sup> 8B FP8 checkpoint not staged (BF16/NVFP4 ran);<sup>_d_</sup> MMLU/ARC-C reproduction subset;<sup>_e_</sup> serving J/token only (kernel perf/W not run);<sup>_f_</sup> ran outside the matched NGC container; anomalous and not tabulated (see the companion serving study). 

## A PROBES, REPEATABILITY AND COVERAGE

Table 6 records which measurement tiers ran on which parts of the family. It is the auditable basis for the scope of every family-wide claim in the paper. 

The serving, accuracy and quantization tiers of the coverage matrix are reported in the companion serving study. We list them here only so that the coverage of the shared campaign can be audited in one place. The headline figures are point estimates. Table 7 collects their repeatability in one place, so the main-text figures can omit error bars; the intervals are far narrower than any plot mark. Tensor-core peaks come from _N_ =30 repetition bundles on GB300, B300 and GB200 (raw/peak c i/), where the 95% confidence interval is _≤±_ 0.01% of the mean for every precision. The B200 peaks, HBM bandwidth and offline serving throughput carry the run-to-run stability quoted in Section 2, and the kernel power figures are a 3-run repeat (range _≤_ 0.5%). 

We also repeat the measurements on multiple physical GPUs to check variation between devices. On the 8-GPU B200 node, the native tensor peaks ( _N_ =3 per GPU) span a max–min of _≈_ 0.5% across all eight devices at every precision (FP16 2221.9–2232.8 TFLOPS; NVFP4 8881–8928 TOPS; one device consistently lowest). The aggregate TMEMload bandwidth spans the same _≈_ 0.5%. On GB300, two physically distinct 4-GPU nodes replicate the peaks with a spread of 0.15–0.16% within a node and _≈_ 0.3% across both nodes and all eight devices (FP16 2427.2–2433.8 TFLOPS; NVFP4 9703.8–9734.0 TOPS; TMEM load _≈_ 57–60 TB/s). 


_Table 7._ Measurement repeatability of the headline quantities. Because the intervals are far smaller than any plot mark, we report point estimates in the figures and tables and collect the repeatability here. Tensor-core peaks use _N_ =30 repetition bundles on GB200, B300 and GB300 (raw/peak c i/) and _N≥_ 20 on B200; the other rows use the run-to-run stability reported in Section 2. 

|Quantity (part)|_N_|95% CI / range|
|---|---|---|
|tcgen05peaks, all precisions (GB300)|30|_≤±_0_._01%|
|tcgen05peaks, all precisions (B300)|30|_≤±_0_._01%|
|tcgen05peaks, all precisions (GB200)|30|_≤±_0_._01%|
|tcgen05peaks, all precisions (B200)|_≥_20|_≤±_0_._02%|
|NVFP4 peak, 3 campaigns/2 devices (B200)|3|0_._5% range|
|HBM streaming bandwidth (B200)|_≥_20|_±_0_._5%|
|DRAM latency, plateau (B200)|10/size|_±_0_._5 cyc|
|Offline serving throughput, 8B (B200)|10|_±_0_._2%|
|Kernel board power, per prec. (B200)|3|_≤_0_._5%|



_Table 8._ Measurement discipline: what we control and report. 

|Category|What we control / report|
|---|---|
|Hardware|GPU SKU, SM count, HBM, clocks, host (Table1)|
|Software|driver, CUDA, compiler, CUTLASS, TE, vLLM, FlashInfer (Table1)|
|Clock / power|platform-default clocks; SM clock and power sampled per run; no thermal/abnormal throttling (power-limit clock-down of large GEMMs reported, the companion serving study)|
|Repetition|throughput: peak over the config sweep; latency: mean,_N≥_10 (std where swept)|
|Kernel validation|nvdisasm/SASS inspection; tcgen05descriptors vs CUTLASS; MX/NVFP4 vs a CPU reference|
|Artifact|Git commit; per-node reproduction bundles (env, raw logs); build/run scripts|



The single-device headline figures therefore represent their device populations to within a few tenths of a percent (raw: raw/device replication/ in the B200 node-06 and GB300 node-07/node-08 bundles). 

Table 8 lists the measurement controls and recorded settings. For each headline result, Table 9 lists its data source, the controls used for cross-chip comparison and the confounding factors that remain. 

## B TENSOR MEMORY SWEEP AND TENSOR-CORE TABLES

### B.1 TMEM probe specification

The latency probe is a single-warp kernel with one CTA per SM, and the bandwidth sweep runs one CTA per SM with 1–16 warps. Both are compiled for sm 100a and sm 103a (units tmem latency, tmem bandwidth and tmem ld red under tensor cores/ tcgen05/). _Latency:_ each iteration issues tcgen05. ld.sync.aligned.32x32b.x1.b32 (one b32 per lane, 128 B per warp-op), immediately followed by tcgen05. wait::ld.sync.aligned. The next address is base + (r & mask) with a runtime mask=0, so load _N_ +1 carries a true register _→_ address dependency on load _N_ while the address stays warp-uniform. One warp in one CTA, with 32 allocated columns, runs 4096 iterations timed with %clock. Cycles are (stop _−_ start) _/_ 4096 and include the loop’s and/add/branch overhead ( _N_ =30 repeats: 34.10 cyc on every part; compiled iteration in Section J.1). _Bandwidth (sweep,_ tensor cores/tcgen05/tmem sweep _):_ the kernel issues tcgen05.ld/st.sync.aligned.32x32b.x N.b32 with _N ∈{_ 1 _,_ 4 _,_ 16 _,_ 32 _}_ (128/512/2048/4096 B per warp-op). Each wait covers 1 _/_ 2 _/_ 4 _/_ 8 independent ops to disjoint column tiles. Configurations with more than 128 data registers are excluded, so nothing spills. A CTA has 1 _/_ 2 _/_ 4 warps, and warp _w_ addresses TMEM lane quadrant _w_ mod 4 (32 lanes each; op _o_ at column tile [ _oW,_ ( _o_ +1) _W_ ) of 256 allocated columns). One CTA runs per SM on all SMs. Iterations are scaled so each timed run lasts _∼_ 0.5 s, and each configuration gets three process restarts. _8- and 16warp points:_ the same binaries are launched with 32 _·_ warps threads. Warp _w_ stays on quadrant _w_ mod 4, so warps _w_ and _w_ +4 share a quadrant. In the default mapping they also address the same column tiles (read–read overlap for ld, write–write for st). A _disjoint-column_ variant offsets group _⌊w/_ 4 _⌋_ by ops _· W_ columns (256 columns for 8 warps, 512 for 16), so no two warps touch one TMEM cell. Register counts are unchanged (59–200 per thread). We run 16 warps only where 32 _·_ 16 _·_ regs fits the register file, i.e. not for .x32 _×_ 4 or st .x16 _×_ 8. Each configuration gets five process restarts, and each 8-/16-warp run is paired with its 4-warp counterpart from the same binary set. Bytes are

$$32\cdot W\cdot 4\cdot\mathrm{ops}\cdot\mathrm{warps}\cdot\mathrm{iters}\cdot\mathrm{SMs},$$

and time comes from cudaEvent. B/cyc/SM uses the nominal SM clock, and a 50-ms clock trace confirms that the runs held it. The data registers are initialized to pairwise-distinct values through a one-time volatile move. With overlapping values, ptxas shared registers across the tcgen05.st operand groups and re-copied them every iteration. This made a first version of the store sweep issue-bound on register moves (107 instead of 189 B/cycle at .x16 _×_ 4). The released kernels reproduce the original one-warp probe to within 0.5%. The plain-load figure quoted in the family comparison below (49.1 cyc) is the same chain at .32x32b.x32 (4096 B per warp-op). A minimal plain-.x32 program compiles for sm 100a and measures 49.10 cyc on B200 and 49.10 on GB300 (tensor cores/tcgen05/tmem x32 min). The 15-cycle difference is therefore transfer width on both dies; only the .red variant is sm 103-only. Table 10 lists every cell of the bandwidth sweep on the four parts, and Table 11 gives the dependent-chain interval per width. 


_Table 9._ Provenance and confound ledger. Each headline quantity is classed by source: measured in this work, vendor specification (labeled as such), imported baseline, or derived. The other columns give the control that keeps the cross-chip comparison valid and the confound that remains. Point estimates carry the repeatability of Table 7. 

|Quantity / claim|Source|Cross-chip comparability control|Residual confound|
|---|---|---|---|
|tcgen05 tensor-core peaks (full precision ladder)|measured (hand-written PTX)|single-source build; arch via configs/|bin/clock and toolchain skew (per-SM-per-clock normalization does not remove them; Section 2)|
|Dense peak; advertised1_._5_×_NVFP4,2_×_ attention|vendor spec (labeled)|—|claim scoped to the parts we measure|
|Memory latency/bandwidth, TMEM, TMA/DSM/DPX|measured (per-SM; TMEM _∼_54 TB/s is the single-warp probe’s aggregate = per-SM rate × SMs × clock; the 4-/8-warp sweep of Section B reaches 246–252 / _∼_290 TB/s)|same binaries across parts|—|
|Blackwell-Ultra die traits (FP64 cut, INT8tcgen05drop)| measured|2_×_2 die_×_host: B300/GB300 (sm 103) vs B200/GB200 (sm 100), each with/without Grace|attributed to the sm 103 die (host-independent)|
|H800 column|imported (Luo et al.,2025)|clock-normalized cycles|different node/driver (published figures)|
|B200 64-node IB scaling (Ring/NVLS/SHARP to 512 GPUs)|imported (operational sweeps, same cluster’s earlier deployment)|our two-node runs reproduce the 2-node points within_∼_1–2%|summary tables only (raw sweep logs not retained); NCCL 2.28 vs our 2.30|
|Training at scale, Table 59 (8_→_592 GPUs)|imported (operational acceptance runs; single-node 8B block has retained raw logs)|%peak uses our measured tcgen05 peaks; steady-state medians, one NeMo/Megatron stack family|production clusters (co-tenancy, node churn per source reports); FP8 recipes differ across blocks; not our one-job-per-GPU methodology|
|GB200 NVL72 six-rack parity (NVLS+ training) H100 baseline|imported (acceptance suite, 2–3 runs/rack) measured (validated bundle)|same NVLS sweep protocol as our measured rack (72 vs our 68 ranks; busbw factor differs 0_._08%) same suite|two racks differ in OS/kernel (a uniform _∼_5_._5% on one MoE workload) prior generation; reference only|
|Library GEMM (Transformer Engine)|measured (TE 2.16.1 / 2.16.0)|TE 2.16.1 built from source on GB300; ∆ within noise|—|
|vLLM / TensorRT-LLM serving throughput|measured|Llama campaigns, profiles, quality: vllm==0.24.0 pinned; native-2026 models, fusion A/B, held-out and GEMM-gap cells: vllm==0.28.0(one pinned Llama-8B cell re-measured across engines: _−_1_._2%); matched workload + checkpoints; 8B NVFP4 KV asymmetry bounded at_∼_2% by a B200 offline KV-matched control (the companion serving study)|driver/CUDA differ by platform (Table1)|
|70B BF16 serving baseline|measured| GB300 (277 GiB) gives a capacity-clean saturation baseline (offline stays KV-pool-bound)|B200 (178 GiB) capacity-inflates its 70B ratios|
|Low-precision accuracy / quant. ablation|measured (LLAMA-3.1-8B and -70B serving checkpoints; PTQ ablation 8B only)|same lm-eval protocol at both sizes|scoped to evaluated checkpoints/tasks|
|Energy (J/token, kernel perf/W)| measured (board power)|kernel perf/W: 3-run mean; serving J/token: single run|GPU-board-only, idle not subtracted; directional|
|Grace–C2C beyond-HBM serving|measured (GB300, GB200)|same-model TP=2 HBM-resident deployment control (batch 1)|a TP=1 HBM-resident control is impossible for a model that exceeds one GPU|
|Dual-die L2 non-uniformity|measured (exploratory)|both parts|null at this access class/granularity|



### B.2 Draining the accumulator (epilogue)

Blackwell exposes no direct TMEM _→_ global instruction. An MMA result leaves TMEM only through tcgen05.ld into registers, where it is cast and written out. This composite drain is the epilogue of every GEMM and FlashAttention output, and its cost is asymmetric with the read side (Table 12). Draining registers directly with st.global sustains _∼_ 3.4 TB/s for both f32 and bf16 output; bf16 halves the bytes and approximately doubles the tile rate. This is about half the raw st.global streaming rate and well below the single-warp tcgen05.ld rate ( _∼_ 54 TB/sequivalent per warp per SM; Figure 2). For FP32 output, the staged configuration we measured reaches _∼_ 7.9 TB/s, 2.3 _×_ the effective global-store throughput of the direct FP32 drain. The staged kernel reuses destination addresses in a 4 GiB window, so this is not a demonstrated HBM write bandwidth. The direct and staged configurations also differ in pipeline and launch geometry. Production cuBLASLt and CUTLASS paths likewise use staged epilogues, but this isolated rate ratio does not predict a whole-kernel gain. 

A separate, bitwise-verified A/B runs inside a complete-tile tcgen05 FP8 GEMM at the Llama-3.1 projection shapes on B200 (tensor cores/tcgen05/llama epilogue ab). Both paths use FP32 accumulation and BF16 output, with operands preloaded in shared memory (global operand fetch elided). The direct epilogue adds 4.5–33.1% over the compute-only time, ( _td − tc_ ) _/tc_ . Equivalently, it accounts for 4.3–24.9% of direct whole-kernel time, ( _td − tc_ ) _/td_ , and is worst for the wide gate–up projection at prefill _M_ . Whole-kernel time with the staged epilogue differs from the direct one by only _−_ 1.2... +1.6% across the five shapes. At the two gate–up prefill shapes, dividing BF16 output bytes by the direct-minus-compute time gives _∼_ 3.1 TB/s. This estimate comes from a difference of kernel times; no epilogue stage was timed directly. Both implementations execute tcgen05.ld+cvt, but the A/B does not establish that this shared work is limiting. Output dtype, tile/launch geometry and address reuse differ from the isolated FP32 experiment. Without a matched-output comparison, the contrast between the two experiments does not isolate an effect of GEMM context. The measurement shows that this BF16 output probe gains little from changing the store implementation. Rubin’s documented tensor-memory additions concern the load leg (sparse-selecting and LUT-decompressing tcgen05.ld forms (NVIDIA, 2026c); Section I). Whether that leg is a bottleneck remains unproven here. In the isolated direct drain, FP4 writes are 8 _×_ smaller, so the drain becomes TMEM-read-bound ( _∼_ 35 TB/s read) and the on-the-fly cvt is cheap per element. This is the microarchitectural basis of the serving-time NVFP4 conversion tax (the companion serving study). The FlashAttention inner loop pays a related cost. Rescaling the O accumulator each KV block (tcgen05.ld _→_ FMA _→_ tcgen05.st, a RAW chain through TMEM) takes _∼_ 56 cycles per round trip, versus _∼_ 34 for a bare load.


_Table 10._ Every cell of the TMEM bandwidth sweep, in B/cycle/SM at the nominal clock (held throughout, per the bundles’ 50-ms clock traces). Each value is the median of three restarts on each of two GPUs per part, with one CTA per SM. The B200 columns give 1, 2 and 4 warps, and the other parts are shown at 4 warps. The last column is the largest deviation of GB200, B300 or GB300 from B200 over the three warp counts of the row (0.74% at most over all 90 configurations). Configurations with more than 128 data registers per thread are not built (.x32 _×_ 8). The 8- and 16-warp points of Figure 2(b) come from the separate probes described above (16 warps on B200 only in this sweep; Section K adds the other three parts). 

| op | width | ops/wait | B in flight per warp | B200 1 warp | B200 2 warps | B200 4 warps | GB200 4 warps | B300 4 warps | GB300 4 warps | max dev. (%) |
|---|---|---|---|---|---|---|---|---|---|---|
|ld|.x1|1|128|11.1|22.2|44.5|44.5|44.7|44.6|0.68|
|ld|.x1|2|256|19.1|38.2|76.7|76.5|76.8|76.7|0.65|
|ld|.x1|4|512|25.5|51.0|102.0|101.5|102.3|102.0|0.49|
|ld|.x1|8|1,024|34.8|69.2|138.9|138.2|139.1|138.8|0.72|
|ld|.x4|1|512|39.8|79.6|159.6|158.8|160.1|159.8|0.57|
|ld|.x4|2|1,024|66.3|132.6|265.6|263.9|265.8|265.4|0.68|
|ld|.x4|4|2,048|95.9|192.0|383.5|381.3|384.4|383.5|0.68|
|ld|.x4|8|4,096|124.8|249.1|498.9|497.6|500.2|499.1|0.40|
|ld|.x16|1|2,048|110.2|221.1|441.7|439.8|442.7|441.7|0.70|
|ld|.x16|2|4,096|148.6|297.1|593.2|592.5|595.8|594.3|0.61|
|ld|.x16|4|8,192|181.5|364.0|727.0|724.8|729.0|727.1|0.74|
|ld|.x16|8|16,384|202.0|405.8|809.4|808.2|812.5|810.8|0.71|
|ld|.x32|1|4,096|153.6|307.4|614.8|613.2|617.5|616.2|0.52|
|ld|.x32|2|8,192|187.7|375.5|750.8|747.6|752.5|750.8|0.61|
|ld|.x32|4|16,384|212.1|424.2|849.3|845.1|850.6|848.5|0.59|
|st|.x1|1|128|10.0|20.0|40.1|40.0|40.2|40.0|0.50|
|st|.x1|2|256|18.6|37.1|74.3|74.2|74.5|74.3|0.40|
|st|.x1|4|512|30.3|60.8|121.8|121.4|122.0|121.8|0.66|
|st|.x1|8|1,024|45.2|90.0|180.0|179.6|181.1|180.6|0.58|
|st|.x4|1|512|39.0|77.6|155.1|154.9|156.0|155.7|0.64|
|st|.x4|2|1,024|67.1|134.2|268.1|267.3|269.5|269.0|0.54|
|st|.x4|4|2,048|105.6|212.2|423.6|422.4|424.9|423.8|0.66|
|st|.x4|8|4,096|148.3|296.5|594.1|591.6|594.7|593.4|0.56|
|st|.x16|1|2,048|107.1|213.8|428.4|425.4|428.8|427.8|0.70|
|st|.x16|2|4,096|150.5|301.0|601.9|598.5|604.0|602.7|0.60|
|st|.x16|4|8,192|188.6|376.9|755.0|751.5|757.3|755.5|0.48|
|st|.x16|8|16,384|216.0|431.5|862.9|860.6|866.2|864.4|0.53|
|st|.x32|1|4,096|151.1|301.5|603.0|600.8|604.6|603.3|0.73|
|st|.x32|2|8,192|189.3|379.0|756.8|754.9|758.8|757.1|0.71|
|st|.x32|4|16,384|216.9|433.9|867.7|864.8|870.2|867.8|0.55|



_Table 11._ Dependent-chain TMEM load-use interval per width (cycles per load, one warp, median of five restarts). The interval is identical on the four parts to within 0.001 cycle and equals 33.18 + _<u>⌈</u>_ bytes _<u>/</u>_ 256 _<u>⌉</u>_ <u>(last column) to within 0.005</u> cycle. 

| width | B/op | B200 | GB200 | B300 | GB300 | law |
|---|---|---|---|---|---|---|
|.x1|128|34.179|34.179|34.179|34.178|34.18|
|.x4|512|35.178|35.178|35.178|35.178|35.18|
|.x16|2,048|41.177|41.177|41.177|41.177|41.18|
|.x32|4,096|49.175|49.175|49.175|49.175|49.18|



### Finding (Family-wide)

Blackwell has no direct TMEM _→_ global path; on B200, staging raises the isolated FP32 drain’s effective store throughput 2.3 _×_ . In the BF16-output GEMM probe, staging changes whole-kernel time by only _−_ 1.2... +1.6%, a contrast confounded by differences in output type and implementation. 


_Table 12._ Draining an MMA accumulator from TMEM to global on B200 (f32 output). Blackwell has no direct TMEM _→_ global path, so the drain is a composite pipeline. The direct register _→_ global drain sustains _∼_ 3.4 TB/s, about half the raw st.global streaming rate. The tested shared-memory/TMA staged configuration reaches an effective global-store throughput of _∼_ 7.9 TB/s (2.3 _×_ the direct rate; requested bytes over elapsed time). The staged kernel writes into a 4 GiB window with modulo addressing, so destinations repeat across CTAs. The figure is therefore not a demonstrated HBM write bandwidth. Launch/pipeline geometry also differs between the configurations. This FP32 comparison is separate from the BF16-output model-shape probe. The reference rates were measured separately. 

|Drain path|Global-write|
|---|---|
|Direct tcgen05.ld_→_st.global|3.4 TB/s|
|Staged ld_→_shared_→_TMA bulk store|**7.9 TB/s**|
|_ref:_ rawst.globalstreaming|6.7 TB/s|
|_ref:_ TMA bulk store (shared_→_global)|8.0 TB/s|
|_ref:_ tcgen05.ld(TMEM read, 1 warp/SM)|54 TB/s|






_Figure 5._ Native tcgen05 tensor-core peak across the family (M=128, N=256), grouped by die: sm 100 parts (B200/GB200, blue) and sm 103 parts (B300/GB300, orange). Throughput doubles per precision halving (FP16 _→_ FP8 _→_ FP4). In our throughput probe, block-scaled MXFP8 matches dense FP8 and MXFP4/NVFP4 match dense FP4. The audited B200 FP16/FP8/FP4 bars are within _∼_ 1% of the published dense peak (Table 14). The four bars in each group differ only by SM count _×_ clock (GB300 leads B200 by _∼_ 8.7%). The per-SM-per-clock rate is unchanged on the tested paths and configurations, so the 152-SM parts (GB200/GB300) rank above the 148-SM parts (B200/B300) at every precision. Exact values are in Table 13. 

### B.3 Tensor core: precision ladder, two-SM, legacy path, family scaling, baselines

The tensor core is the largest change in Blackwell and the focus of this section. We implement the native tcgen05 path from scratch in inline PTX and validate the operand and instruction descriptor encodings against CUTLASS. We measure peak throughput for the full precision ladder, the two-SM mode and, for contrast, the legacy warp-level mma.sync path. Table 13 collects the results for all four parts. The ladder and its rates are family-wide, and the section closes with what the sm 103 die changes in the tcgen05 ISA (matched same-host contrasts). Figure 6 sketches the programmer model (shared memory _→_ tcgen05.mma _→_ TMEM accumulator _→_ tcgen05.ld _→_ store). 

_Figure 6._ The native Blackwell tensor-core path: operands stage in shared memory (A may alternatively be sourced from TMEM; B is always shared-memory resident) and are consumed by tcgen05.mma into a TMEM-resident accumulator, which the epilogue reads back to registers with tcgen05.ld before storing. This differs from Hopper’s wgmma, which accumulates in the register file—so kernels must budget for TMEM allocation and tcgen05.ld/st movement. 

### B.3.1 Methodology

Each kernel stages A and B tiles in shared memory and allocates a TMEM accumulator with tcgen05.alloc. One warp per SM then issues a long dependent chain of tcgen05.mma into that accumulator, which completes through tcgen05.commit and an mbarrier wait. We report

$$2MNK\cdot\text{iters}\cdot\text{SMs}/t.$$

The dependent chain saturates the tensor core. We take the peak over tile shapes (M _∈{_ 128 _,_ 256 _}_ , N _∈{_ 128 _,_ 256 _}_ ). 

### B.3.2 Precision ladder

The dense path reaches 2234 TFLOPS at FP16 _→_ FP32 and 4466 TOPS at FP8 (e4m3), each within _∼_ 1% of the published dense vendor peak (Table 14). The block-scaled formats add a per-block scale factor read from TMEM. In our throughput probe they sustain the same issue rate as the corresponding dense width: MXFP8 matches dense FP8 (4459 TOPS), and MXFP4 and NVFP4 both reach _∼_ 8930 TOPS. The ladder steps 2 _×_ per precision halving (FP16 _→_ FP8 _→_ FP4 = 2234 _→_ 4466 _→_ 8930). 


_Table 13._ Blackwell tcgen05 tensor-core peak throughput, one dependent MMA chain per SM. The audited values are within _∼_ 1% of the vendor dense peak (B200 FP16/FP8/FP4, Table 14). The _K_ =96 rows are the original 1-SM measurements of Ultra’s added FP4 shape (descriptor bit 31; n/a: undefined on sm 100a; —: not measured in that campaign; Section J.2); the starred B300 value and the later 1-SM and 2-SM verification are in Section K (Table 67). For the shared shapes on the tested tcgen05 paths and configurations, the per-SM-per-clock rate is approximately invariant across the four parts (FP16 7.68/7.71/7.67/7.72 TFLOPS/SM/GHz at the NVMLreported clock, a 0.6% spread above the within-run CI; 8.15–8.18 at the in-kernel clocks of Section K). The columns therefore follow SMs _×_ clock scaling (148@1965 / 152@2062 / 148@2032 / 152@2070 MHz; CIs _≤±_ 0.02%, per-part _N_ in Table 7). The ladder steps 2 _×_ per precision halving, FP6 runs at FP8’s rate (shared f8f6f4 datapath), and the listed two-SM rows (FP4 at _K_ =64) match their one-SM counterparts. Die-specific: kind::i8 (INT8) is rejected by ptxas on both sm 103a parts and valid on both sm 100a parts, the mirror of sm 103a’s added tcgen05.ld.red <u>(Section B). Legacy warp mma.sync is shown for contrast.</u> 

|Precision|Instruction|**B200**|**GB200**|**B300**|**GB300**|vs FP16|
|---|---|---|---|---|---|---|
|FP16_→_FP32|kind::f16|2234 TFLOPS|2415 TFLOPS|2306 TFLOPS|2428 TFLOPS|1_×_|
|FP8 (e4m3)|kind::f8f6f4|4466 TOPS|4829 TOPS|4611 TOPS|4855 TOPS|2_×_|
|MXFP8|mxf8f6f4.block scale|4459 TOPS|4828 TOPS|4611 TOPS|4855 TOPS|2_×_|
|MXFP4|mxf4.block scale.block32|8931 TOPS|9656 TOPS|9223 TOPS|9710 TOPS|4_×_|
|NVFP4|mxf4nvf4.block scale.block16|8930 TOPS|9658 TOPS|9223 TOPS|9709 TOPS|4_×_|
|MXFP4 (_K_=96)|mxf4,k size=1|n/a|n/a|—|12972 TOPS|5_._3_×_|
|NVFP4 (_K_=96)|mxf4nvf4,k size=1|n/a|n/a|12290 TOPS<sup>_∗_</sup>|12971 TOPS|5_._3_×_|
|MXFP6 (e2m3/e3m2)|mxf8f6f4.block scale|4457 TOPS|4829 TOPS|4611 TOPS|4855 TOPS|2_×_|
|TF32_→_FP32|kind::tf32|1115 TFLOPS|1208 TFLOPS|1153 TFLOPS|1214 TFLOPS|0_._5_×_|
|INT8_→_INT32|kind::i8|4576 TOPS|5012 TOPS|_unsup._|_unsup._|2_×_|
|FP16 (2-SM)|cta group::2.kind::f16|2231 TFLOPS|2414 TFLOPS|2306 TFLOPS|2428 TFLOPS|1_×_|
|FP8 (2-SM)|cta group::2.kind::f8f6f4|4457 TOPS|4827 TOPS|4611 TOPS|4855 TOPS|2_×_|
|NVFP4 (2-SM)|cta group::2.kind::mxf4nvf4|8910 TOPS|9654 TOPS|9221 TOPS|9710 TOPS|4_×_|
|FP16 (legacy)|mma.sync m16n8k16|596 TFLOPS|604 TFLOPS|—|640 TFLOPS|—|



_Table 14._ Native tcgen05 throughput vs the published B200 dense tensor peak ((NVIDIA, 2024); the quoted sparsity figures are 2 _×_ these). The B200 values are within _∼_ 1% of its dense peak at every precision shown. The B200 column is the original campaign’s record (bundle B200/node-01/RESULTS.md: 2233.7 / 4465.6 / 8930.0). The bundled raw probe log is a later same-device re-run that prints 2233.1 / 4465.6 / 8919.0, within 0.13% (Section 2). The B300/GB300 columns are the same probe on Blackwell Ultra (sm 103; 95% CI over _N_ =30; _±_ 0.01%), shown for scaling and not audited against a vendor peak here. Ultra’s _K_ =96 FP4 shape (12,971 TOPS on GB300) is in Section J.2. On the shared shapes, both scale with SMs _×_ clock at an approximately invariant per-SM-per-clock rate (0.6% spread) on the tested tcgen05 issue paths. 

| Precision | Dense peak | B200 | % of peak | B300 | GB300 |
|---|---|---|---|---|---|
|FP16_→_FP32|2250 TFLOPS|2234|99.3%|2306|2428|
|FP8 (e4m3)|4500 TOPS|4466|99.2%|4611|4855|
|MXFP4/NVFP4|9000 TOPS|8930|99.2%|9223|9710|



### B.3.3 Legacy mma.sync is no longer the peak

The warp-level mma.sync path provided peak tensor-core throughput through Ampere and was already superseded by wgmma on Hopper. On B200 it reaches only 596 TFLOPS FP16, below H100, because Blackwell delivers its throughput through the tcgen05/TMEM path. The native path is _∼_ 3.75 _×_ faster than mma.sync, and its FP16 result is 2.29 _×_ H100’s wgmma. 

### B.3.4 Two-SM (CTA-pair) mode

The CTA-pair form (tcgen05.mma.cta group::2) pairs two SMs on one MMA. Its aggregate FP16 throughput (2231 TFLOPS over 74 pairs) matches the single-SM aggregate (2234). The tensor cores are already saturated in this probe, so pairing SMs does not increase measured throughput. Its value lies in operand reuse (a single B feeds both SMs), larger effective tiles and fewer instruction issues. 

### B.3.5 Across the family: scaling is SMs×clock, plus Ultra’s K=96 FP4 shape

GB300’s native tcgen05 peaks exceed B200’s (FP16 2428 TFLOPS, FP8 4855 TOPS, NVFP4 9709 TOPS; Table 13), but the per-SM-per-clock rate is approximately invariant. For FP16, GB300 gives

$$2428/(152\cdot 2.070)=7.72$$

and B200

$$2234/(148\cdot 1.965)=7.68$$

TFLOPS/SM/GHz. Across the four parts the rate is 7.68/7.71/7.67/7.72. These divide by the clock NVML reports; at the clocks the inkernel counter measures (1845 MHz on B200, 1957.5 MHz on GB300; Section K) the four parts give 8.15–8.18, within 0.6% of 8192 FLOP per SM per cycle. The _∼_ 8.7% uplift comes entirely from more SMs (152 vs 148) at a higher clock (2070 vs 1965 MHz). The per-instruction rate is unchanged at every shape common to both dies; Ultra’s _K_ =96 FP4 shape is treated below. TMEM load-use latency (34.1 cyc), the single-warp TMEM ld/st rate (57.8/59.7 TB/s, _∼_ 184 B/cyc/SM as on B200), the 2 _×_ precision ladder and the compute-bound two-SM result all match B200. The multi-warp sweep above replicates on GB200, GB300 and B300 within 0.8% per configuration in B/cycle/SM, with latencies equal to within 0.01 cyc at every width. 

NVIDIA advertises a 1.5 _×_ dense-NVFP4 step for Blackwell Ultra over GB200 (1 _,_ 080 dense NVFP4 PFLOP/s per NVL72 rack, i.e. 15 PFLOP/s per GPU (NVIDIA, 2025a)) and describes it as a tensor-core enhancement (NVIDIA, 2025c). This step comes from a new instruction shape and not from a faster _K_ =64 instruction. CUTLASS’s Ultra atom (SM103 MXF4 ULTRA SS VS) carries the same static instruction descriptor as the sm 100 atom. Our first probe and its field-by-field comparison against InstrDescriptor BlockScaled used this descriptor (9709 TOPS on GB300, two-SM form 9710). The atom’s mma unpack, however, sets descriptor bit 31 (k_size) at run time, and PTX 8.8 defines that bit for sm 103a as the dense _K_ =96 FP4 shape (CUTLASS 4.6, mma_traits_sm100.hpp, mma_sm100_desc.hpp). Issued with that bit and counted at _K_ =96, the same probe sustains 12 _,_ 971 TOPS on GB300. This is 1.33 _×_ the _K_ =64 rate per SM per clock and 1.34 _×_ / 1.45 _×_ the _K_ =64 peaks of GB200 / B200, against the advertised 1.5 _×_ (Section J.2, Table 61). The _K_ =96 instruction takes 1.125 _×_ the _K_ =64 time at _N_ =256 for 1.5 _×_ the work, and gains only 1.08 _×_ at _N_ =128. Full pipelined GEMMs have not caught up. A 2-SM NVFP4 dense GEMM tops out at _∼_ 8.7 PFLOP/s on this part (QuACK CuTe-DSL and cuBLASLt agree), and CUTLASS’s own sm 103 example at 8.37 (Table 62). These reach 65–67% of the _K_ =96 rate at this part’s platform-default power envelope, where large-shape FP4 GEMMs are already power/clocklimited (the companion serving study). Conversely, one tcgen05 precision is absent on Ultra. ptxas rejects tcgen05. mma.kind::i8 (INT8) for sm 103a, while the instruction compiles and runs on B200’s sm 100a. This is a second Blackwell-Ultra feature cut, alongside the FP64 reduction (Table 13). 

The tcgen05 ISA divergence runs in both directions. The same sm 103a target that rejects kind::i8 also adds an op the sm 100 parts lack, tcgen05.ld.red. This Tensor-Memory load computes a per-lane max/min reduction across the loaded 32 _×_ 32b tile in its datapath and returns the result in one extra register. ptxas accepts it for the sm 103a target (both Ultra parts) and rejects it for sm 100a (“ _not supported on .target sm_ _1 00a_ ”). Measured on both sm 103 parts, it is identical to _<_ 0.01 cyc and _<_ 0.1 B/cyc/SM, so it is a die trait that does not depend on the host. Its natural use is the online-softmax row-max, where it folds the reduction into the score load in place of a separate warp shuffle. It is the tensor-memory sibling of the doubled ex2 (Section F), a second Ultra addition aimed at attention. On the latency-critical path the op is nearly free, adding +2.0 cyc ( _∼_ 4%) of load-use latency over the same-width plain tcgen05.ld (51.1 vs 49.1 cyc). The comparison uses the same dependent chain as the 34.1-cycle probe above, at the .x32 width. The plain .x32 form measures the same 49.1 cyc on B200, so only the .red step is Ultra-specific. Streaming bandwidth is _∼_ 9% lower because of the extra reduced-value register traffic (Table 53). Each Blackwell die thus drops one tcgen05 op the other keeps and adds one the other lacks. 

### Finding (Family-wide; Ultra adds a K=96 FP4 shape)

At every dense shape common to both dies, Blackwell Ultra (GB300) matches B200’s per-SM-per-clock tensor-core throughput, so the generational uplift there is approximately SM count _×_ clock. The 1-SM _K_ =96 probe reaches 12.97 PFLOP/s on GB300 (1.34 _×_ GB200); the later 2-SM probe reaches the full 1.50 _×_ step over _K_ =64 (Section K). Full GEMMs reach 8.4–8.7 PFLOP/s. 

### B.3.6 Vendor and DSL kernel baselines

Our headline peaks come from hand-written tcgen05 PTX. We therefore ask whether independently written full GEMMs can reach them, or whether they are an idiosyncrasy of our microbenchmark. We cross-check against three independent full-GEMM implementations at realistic square shapes: NVIDIA’s vendor library cuBLASLt, QuACK (Dao-AILab, 2025b) (an open CuTe-DSL Python kernel library), and the CUTLASS (NVIDIA, 2026a) 4.6 profiler (NVIDIA’s open-source C++ template library). These run complete GEMMs, with memory movement, tiling and epilogue overheads that our atom-level probe excludes, so we expect them to sit below the atom-peak. The questions are by how much, and whether unrelated implementations agree. Table 15 shows that for every precision at least one implementation reaches 68–80% of our measured peak (FP16 QuACK 1535 _/_ 2234 = 68.7%). cuBLASLt and QuACK track each other closely on FP16, MXFP8 and NVFP4 (within a few percent). We ran the CUTLASS 4.6 profiler over a deliberately narrowed kernel-instantiation set to bound on-node compile time. It reproduces the same ordering at a lower absolute level (64–74%) and serves as a conservative open-source cross-check. Two unrelated implementations reach 68–80% and a third reproduces the ordering. These independent kernels sustain a substantial fraction of the measured instruction-level peak on the tested configurations. The cross-check bounds what shipped software achieves. It does not show that no faster hardware path exists, and on Ultra the _K_ =96 FP4 shape above is one. MXFP4 is the exception to the close agreement. QuACK and CUTLASS reach _∼_ 74–75%, while cuBLASLt reaches only _∼_ 57% (6715/6619 vs 5104 TOPS at 8192<sup>3</sup> ). The newest block-scaled format still depends strongly on the implementation, and kernel selection matters more for it than for the other formats. Taking the best implementation per precision, the realized fraction of peak rises as the format narrows, from _∼_ 70% for FP16 to _∼_ 80% for NVFP4. A well-written GEMM can thus convert more of the larger arithmetic advantage of a narrower format. This is consistent with these GEMMs becoming more tensor-core-bound and less memory-bound at these shapes. 



_Table 15._ GEMM baselines vs our hand-written tcgen05 atom-peak on B200. Each library column gives the best full-GEMM throughput over square shapes _M_ = _N_ = _K ∈{_ 2048 _,_ 4096 _,_ 8192 _,_ 16384 _}_ (dense FP16 autotuned; block-scaled MXFP8/MXFP4/NVFP4) and its own %peak. The libraries are cuBLASLt, QuACK (CuTe-DSL (Dao-AILab, 2025b)) and the CUTLASS 4.6 profiler (NVIDIA, 2026a). The CUTLASS profiler uses a deliberately narrowed instantiation set; it serves as a conservative cross-check and does not rank the libraries. Its MXFP8 record here (3135) predates the shape-table capture of the same sweep (3140), and the raw log of the former is not in the bundle. The GB200/B300/GB300 columns are best-of-QuACK/cuBLASLt against that part’s own atom-peak (67–81% / 71–87% / 75–90%). Every part reaches 67–90% of its own atom-peak on the tested paths, and the fraction rises with format narrowness. GB200’s FP16 rolls off to _∼_ 61% at 16384<sup>3</sup> <u>, an efficiency effect and not a power cap.</u> Per-shape numbers: Table 16. 

| Precision | tcgen05 peak (Table 13) | cuBLASLt | %peak | QuACK | %peak | CUTLASS 4.6 | %peak | best %peak GB200 | B300 | GB300 |
|---|---|---|---|---|---|---|---|---|---|---|
|FP16 (TFLOPS)|2234|1510|68%|1535|69%|1425|64%|67%|71%|75%|
|MXFP8 (TOPS)|4459|3233|73%|3183|71%|3135|70%|68%|75%|76%|
|MXFP4 (TOPS)|8931|5104|57%|**6715**|75%|6619|74%|71%|80%|87%|
|NVFP4 (TOPS)|8930|7181|80%|7168|80%|6407|72%|81%|87%|90%|



### Finding (Family-wide)

At every precision, at least one independent full-GEMM implementation reaches 68–80% of our hand-written tcgen05 atom-peak, showing that independent kernels sustain a substantial fraction of the measured instruction throughput. MXFP4 is the most implementation-sensitive format, and the best implementation’s share of peak rises with format narrowness. 

### B.4 Full shape-by-shape GEMM throughput

Table 15 reports, per precision, the best full-GEMM throughput each library reaches over the square shapes _M_ = _N_ = _K ∈ {_ 2048 _,_ 4096 _,_ 8192 _,_ 16384 _}_ . Table 16 gives the underlying per-shape numbers, which show where each library peaks and how the narrowed CUTLASS kernel set degrades at the largest shape. 

### B.5 X5: TMEM ld/st under a concurrent tcgen05.mma stream

The harness is the TMEM sweep probe plus one extra warp per CTA. This warp issues tcgen05.mma.cta group: :1.kind::f8f6f4 128 _×_ 256 _×_ 32 from smem-resident operands into TMEM columns [256 _,_ 512), while the probe uses [0 _,_ 256). It commits every eight MMAs to an mbarrier, waits on it, and continues until the probe warps finish. MMA count and elapsed time give the sustained rate (unit tensor cores/tcgen05/tmem under mma/, protocol planning/X5-PROTOCOL.md). We run one CTA per SM on all 148 SMs with the SM clock locked at 1200 MHz. Each binary runs five fresh-process rounds on 

_Table 16._ Shape-by-shape GEMM throughput (TFLOPS for FP16, TOPS for block-scaled) on B200 for the three independent libraries summarized in Table 15: cuBLASLt, QuACK (CuTe-DSL, fixed-tile) and CUTLASS 4.6 (narrowed kernel-instantiation set). QuACK’s FP16 autotuner best, 1535 at 8192<sup>3</sup> , feeds Table 15. FP16 rows are from the 2026-07-22 provenance rerun (captured environment; the earlier FP16 per-shape file had mislabeled rows). Each precision’s atom-peak (Table 13) is given for reference, and the %peak in Table 15 takes the best row per column. The best shape depends on the library. cuBLASLt/QuACK mostly peak at 8192<sup>3</sup> –16384<sup>3</sup> (cuBLASLt FP16 at 4096<sup>3</sup> ), while the narrowed CUTLASS set peaks at 4096<sup>3</sup> –8192<sup>3</sup> and falls off at 16384<sup>3</sup> . The summary is therefore a best-over-shape envelope, not a single operating <u>point.</u> 

|Precision (peak)|_M_=_N_=_K_|cuBLASLt|QuACK|CUTLASS|
|---|---|---|---|---|
||2048|846|817|838|
|FP16 (2234)|4096|1510|1444|1425|
||8192|1477|1319|1261|
||16384|1403|1139|1219|
||2048|1156|1086|1392|
|MXFP8 (4459)|4096|2669|2658|2779|
||8192|3233|3183|3140|
||16384|3073|3112|2073|
||2048|1291|1352|1785|
|MXFP4 (8931)|4096|3598|4328|4785|
||8192|5104|6715|6619|
||16384|4140|6573|4059|
||2048|1415|1356|1679|
|NVFP4 (8930)|4096|4196|4128|4502|
||8192|6768|6838|6407|
||16384|7181|7168|3953|



two GPUs, with three kernel repetitions per process. Rates are in B/cycle/SM at the locked clock. Nine warps per CTA (eight probe warps and the MMA warp) place three warps on one SM sub-partition, whose register file holds 16K registers. The .x32 _×_ 4 loader with eight probe warps is therefore built with -maxrregcount=168 and carries 44 bytes of spill. It is the only capped cell; all other cells fit without a cap. 

**GB300 (sm** **1 03) repeat.** We rebuilt the 29 binaries for sm 103a, with the same register cap on the .x32 _×_ 4 eightwarp loader, and ran them on two GB300 GPUs (bundle reproduction/GB300/node-13/). Each ran on all 152 SMs for five fresh-process rounds with three repetitions. The SM clock was locked at 1400 MHz instead of the 1200 MHz used on B200, because the X2 lock was inherited from the same session; this deviated from the run order. Rates are converted to B/cycle/SM at that clock (Table 18). Per cycle, the pattern is the same as on B200. Every idle-tensor-core rate is within 1%, and every on/off ratio is within 0.7 points. Loads lose 1.7–2.6% with one probe warp, 5.4–7.4% with four, and 8.0% (.x16) / 14.3% (.x32) with eight. The dependent-chain latency rises by 0.67/0.68 cycles from the same 41.19/49.19 cycles. TMEM store bandwidth falls 1–3%, while MMA throughput falls to 1.24 (.x16) and 0.23 PFLOPS (.x32) with eight store warps. The MMA warp alone sustains 2.61 PFLOPS at 1400 MHz, which is B200’s 2.18 PFLOPS scaled by clock and SM count ( _×_ 1400 _/_ 1200 _×_ 152 _/_ 148 = 2.61). The part’s per-SM, per-cycle MMA rate is therefore the same. The sm 103-only tcgen05.ld.red variant is not part of this harness and was not measured. 

## C MEMORY SYSTEM DETAIL

We characterize the Blackwell memory hierarchy with pointer-chase latency probes (L1-bypassing ld.global. cg where appropriate) and vectorized-load and streaming bandwidth kernels, retuned for the larger L2. Table 3 reports all four parts against the Hopper baselines; L1 bandwidth was not probed separately on B300. The behaviors below hold across the family unless a chip or host difference is noted. The L2 row uses the 32-bit probe on every part. The 64-bit-accumulate variant reads _∼_ 7% higher on sm 100 but is FP64-latency-bound on both sm 103 parts (Table 47), so it is not comparable across chips. DRAM latencies follow the sequential-walk (open-page) convention on every part. A randomized 128 B-line chase reads _∼_ 2 _×_ higher (812 vs. 413 cycles on B200). 




_Figure 7._ Aggregate L2 and HBM bandwidth across the family (H100 baseline), grouped by chip: sm 100 (B200/GB200, blue) and sm 103 (B300/GB300, orange). Blackwell widens the memory levels that all SMs share: L2 bandwidth rises _∼_ 2.3–2.6 _×_ over H100 and HBM3e _∼_ 2.2–2.3 _×_ , while per-SM L1/shared bandwidth (different units, not shown) is flat across generations. HBM bandwidth follows each part’s memory configuration (Table 1). L2 bandwidth is stated in TB/s only. On the matched 32-bit probe, locked-clock ladders show B200’s L2 delivery scaling with the SM clock and the other three parts scaling sub-proportionally (exponents 0.44–0.58), so bytes per nominal SM clock are not comparable between them. At nominal clocks the device bands overlap (GB200 22.5–22.9, B200 21.3–23.1 TB/s across devices), and we attribute no chip or host effect (Table 4, Table 3). 

### C.1 Latency

Shared-memory latency is essentially unchanged from Hopper (28.6 vs 29.0 cycles). L1 latency rises from 41.1 to 46.2 cycles on B200, about 12%. L2 latency rises modestly to 291.7 cycles. Because Blackwell’s L2 grew to 126.5 MiB, 2.5 _×_ Hopper’s, we verified that this is a true L2 hit (hundreds of cycles) and not an L1 artifact. The larger L2 also means that the stock global-latency array now fits entirely in L2, so measuring the true DRAM latency requires an array larger than L2. An array-size sweep shows the latency plateauing at 416.5 _±_ 0.5 cycles across 256 MiB to 2048 MiB (mean _±_ SD over the plateau, _N_ = 10 per size); we report this plateau as the asymptotic DRAM latency. A single 1 GiB probe gives a noisier 436.8 cycles. In absolute time on B200 (1965 MHz) these are _∼_ 14.6 ns (shared), _∼_ 23.5 ns (L1), _∼_ 148 ns (L2), and _∼_ 212 ns (DRAM). Crosschip latency comparisons must normalize cycles by clock (Table 1). An H200 comparison provides a Hopper baseline with HBM3e (Table 3). Relative to H100, DRAM bandwidth rises 3.0 _→_ 4.22 TB/s while DRAM latency remains at the Hopper level (472.0 _±_ 0.0 cyc, flat across the same 256 MiB to 2048 MiB sweep, vs _∼_ 481; both at 1980 MHz). B200’s lower DRAM latency (416.5 cyc) and its 6.72 TB/s differ from this Hopper control. This comparison does not isolate controller, interface-width, and other architectural effects. 

### C.2 Bandwidth

L1 and shared-memory per-SM bandwidth match Hopper ( _∼_ 127–128 B/clk/SM). The generational gains are in the levels that all SMs share (Figure 7). L2 bandwidth reaches _∼_ 23.0TBs<sup>_−_1</sup> on the 32-bit probe (25.6TBs<sup>_−_1</sup> with 64-bit accumulate; 2.3–2.7 _×_ H100). HBM3e streaming bandwidth reaches _∼_ 6.72TBs<sup>_−_1</sup> ( _∼_ 2.2 _×_ H100, _∼_ 84% of the _∼_ 8TBs<sup>_−_1</sup> peak). That peak assumes coalesced access. Sweeping the intra-warp stride (L1-bypassing loads, useful volume held fixed) gives the familiar sector-limited decoalescing curve. Effective bandwidth, counted as useful requested bytes per second (the wasted sector bytes are not credited), falls to _∼_ 64%, 35%, 18%, and 9% of the coalesced rate at strides of 4, 8, 16, and 32 floats. The drop is consistent with sector overfetch, and Blackwell’s 32 B sector granularity, like Hopper’s, still rewards vectorized contiguous access. 


_Table 17._ X5: TMEM ld/st rate (B/cycle/SM at 1200 MHz) and load-use latency with the tensor core idle (MMA off) and with a concurrent tcgen05.mma stream on the same SM (MMA on). Values are the median of the two GPUs’ round medians. The last column gives the number of GPUs measured and, in parentheses, the number on which the five-round ranges are disjoint. MMA-only rate with idle probe warps: 2.18 PFLOPS. 

|op|width|probe warps|MMA off|MMA on|on/off|MMA TFLOPS alongside|GPUs (disjoint)|
|---|---|---|---|---|---|---|---|
|ld|.x16_×_4|1|179|175|0.976|1959|2 (2)|
|ld|.x16_×_4|4|716|665|0.928|1922|2 (2)|
|ld|.x16_×_4|8|945|868|0.919|1917|2 (2)|
|ld|.x32_×_4|1|209|205|0.985|1960|2 (2)|
|ld|.x32_×_4|4|834|789|0.945|1982|2 (2)|
|ld|.x32_×_4|8|975|832|0.854|1988|2 (2)|
|st|.x16_×_4|1|171|169|0.987|1960|2 (2)|
|st|.x16_×_4|4|685|665|0.971|1854|2 (2)|
|st|.x16_×_4|8|869|845|0.973|1034|2 (2)|
|st|.x32_×_4|1|214|213|0.992|1960|2 (2)|
|st|.x32_×_4|4|858|840|0.979|1573|2 (2)|
|st|.x32_×_4|8|980|970|0.989|180|2 (2)|
|latency|.x16|1|41.19 cyc|41.86 cyc|1.016|–|2 (2)|
|latency|.x32|1|49.19 cyc|49.87 cyc|1.014|–|2 (2)|



_Table 18._ X5 on GB300 (sm 103a, node-13, 152 SMs, 1400 MHz): columns as in Table 17; B/cycle/SM at 1400 MHz. MMA-only rate with idle probe warps: 2.61 PFLOPS. 

|op|width|probe warps|MMA off|MMA on|on/off|MMA TFLOPS alongside|GPUs (disjoint)|
|---|---|---|---|---|---|---|---|
|ld|.x16_×_4|1|180|175|0.974|2353|2 (2)|
|ld|.x16_×_4|4|719|666|0.926|2321|2 (2)|
|ld|.x16_×_4|8|948|872|0.920|2302|2 (2)|
|ld|.x32_×_4|1|210|206|0.983|2355|2 (2)|
|ld|.x32_×_4|4|838|793|0.946|2378|2 (2)|
|ld|.x32_×_4|8|979|839|0.857|2400|2 (2)|
|st|.x16_×_4|1|172|169|0.983|2630|2 (2)|
|st|.x16_×_4|4|687|672|0.978|2266|2 (2)|
|st|.x16_×_4|8|872|848|0.972|1244|2 (2)|
|st|.x32_×_4|1|216|213|0.988|2632|2 (2)|
|st|.x32_×_4|4|862|843|0.979|1895|2 (2)|
|st|.x32_×_4|8|985|973|0.988|233|2 (2)|
|latency|.x16|1|41.19 cyc|41.86 cyc|1.016|–|2 (2)|
|latency|.x32|1|49.19 cyc|49.87 cyc|1.014|–|2 (2)|



Writes reach the same ceiling. A pure register _→_ global store (working set _≫_ L2) sustains _∼_ 6.7TBs<sup>_−_1</sup> on B200 and _∼_ 7.3TBs<sup>_−_1</sup> on GB300. These rates are at (B200) or above (GB300) each part’s streaming-read peak, so HBM writes are not a bottleneck relative to reads. The elementwise read-modify-write shape that dominates activation, normalization, residual-add and cast kernels is HBM-bound at the same rate: copy and STREAM-triad sustain _∼_ 6.5–7.0TBs<sup>_−_1</sup> of useful read+write traffic across the family. The on-the-fly f32 _→_ bf16 _quantize-store_ behind the NVFP4 

conversion tax (the companion serving study) is the elementwise floor at _∼_ 6.4–6.6TBs<sup>_−_1</sup> . This measured store rate is a reference for the epilogue results above: the _∼_ 3.4TBs<sup>_−_1</sup> direct drain is about half of it, whereas the staged FP32 drain reports a higher effective rate under a different destination-reuse pattern. 

We also measure the register file. An ILP-swept FP32 FFMA microbenchmark keeps every operand in registers: each fused multiply-add reads three 32-bit operands and writes one, and independent recurrences are seeded so that the compiler can neither fold nor common-subexpression them. It sustains _∼_ 124 FMA/clk/SM (96.8% of the 128 FMA/SM/clk architectural peak) once enough independent chains (ILP _≈_ 16) hide the FFMA latency. Below that the loop is FFMA-latency-bound ( _∼_ 94 FMA/clk/SM at ILP=1), and above it register pressure lowers occupancy. At the peak this is _∼_ 1980 B/clk/SM of operand traffic, or _∼_ 576TBs<sup>_−_1</sup> 


aggregate over 148 SMs. That is roughly 15 _×_ the _∼_ 128 B/clk/SM L1/shared per-SM rate, _∼_ 11 _×_ the single-warp TMEM probe ( _∼_ 2 _×_ the aggregate TMEM ceiling), and _∼_ 86 _×_ HBM3e. The register file therefore tops the datapath’s bandwidth hierarchy on Blackwell, as on prior generations. The probe measures sustained operand-delivery bandwidth to the FP32 pipes. It does not isolate register bank conflicts, which would require SASS-level control of physical register numbers. 

**L2 delivery under a locked SM clock** Locked-clock ladders on all four parts explain why Table 3 states L2 bandwidth in TB/s only (Table 4). Every rung was verified locked, no throttle reason appeared in any measurement window, and clocks were restored afterwards. One estimator is applied to every part’s raw ladder: the log-log slope _k_ of bytes per nominal cycle against the _measured_ SM clock over the locked rungs, at two blocks per SM. Because the probe counts nominal cycles, bytes per nominal cycle is proportional to TB/s. On B200 delivered bandwidth falls in proportion to the clock ( _k_ = 1.00/1.01 on two GPUs; _−_ 49% at 1005 MHz, a constant 79/73 B per actual cycle per SM). The other three parts cluster well below that: GB200 0.44–0.52 (three GPUs, two trays), B300 0.44/0.58, GB300 0.53/0.47. On these parts a 1.9–2 _×_ clock range costs 1.4–1.5 _×_ of bandwidth, and bytes per actual cycle rise as the clock falls (GB300: 11.9k at 1957 MHz to 15.8k at 1005). Proportional coupling is therefore B200-specific. Neither the chip nor the host explains the B200-versus-GB200 contrast: GB300 agrees with B300 (same chip, other host) and with GB200 (other chip, same host). GB200 is not clock-invariant; it stands out only within a clock window. Above _∼_ 1600 MHz it is the flattest part ( _k_ = 0.13/0.22/ _−_ 0.03; _−_ 2.3% for a _−_ 22% clock). In the same window GB300, on the same host, reads 0.41/0.50 and B300 0.58/0.63, so the flatness is not a Grace-host property either. At nominal clocks the devices overlap. Three GB200 GPUs read 22.5–22.9 TB/s and two B200 GPUs of one chassis 21.3 and 23.1, a _±_ 4% GPU-to-GPU band that the tabulated node-01 pair spans; B300 reads 21.1–22.9 and GB300 22.5–23.5. We do not attribute a mechanism to the sub-proportional coupling on three of the four parts. 

### C.3 Shared-memory bank conflicts

Blackwell retains Hopper’s shared-memory bank geometry (32 banks of 4 bytes) and its serialization penalty. Sweeping a _k_ -way conflicting access (lane _i_ reads word _i·k_ ) degrades throughput exactly linearly: we measure 1 _/_ 2 _/_ 4 _/_ 8 _/_ 16 _/_ 32 _×_ slowdown for _k_ = 1 _,_ 2 _,_ 4 _,_ 8 _,_ 16 _,_ 32 (a full 32-way conflict serializes to 1 _/_ 32 of the conflict-free _∼_ 128 B/clk/SM). A full-warp broadcast (all lanes read one address) runs at the conflict-free rate. The Blackwell dissection work we surveyed does not report this curve. The layout discipline 

established on prior generations therefore still holds. It applies directly to ex2-heavy softmax staging and to swizzled tensor-core operand tiles, which both depend on conflict-free shared-memory layout. 

### Finding (Family-wide)

Blackwell keeps shared-memory latency, L1/shared-memory bandwidth per SM and the 32-bank conflict penalty at Hopper levels; L1 latency is 12–14% higher. It raises L2 bandwidth 2.3–2.6 _×_ (matched 32-bit probe) and HBM bandwidth _∼_ 2.2 _×_ , and its 2.5 _×_ larger L2 changes how global-latency benchmarks must be sized. 

### C.4 Dual-die L2 non-uniformity (exploratory)

Because the B200 is two dies over NV-HBI, we probe per-SM L2 latency. One warp per SM pointer-chases an L2-resident buffer and records %smid with its cycle cost. Across all 148 SMs the distribution is tight (mean 354.8, spread 5 cycles), so this footprint and stride show no strong near/far-die signal. The mean sits above the isolated single-chaser L2 latency of 291.7 cycles because all 148 chasers run concurrently and queue at the L2 slices. To test for different latency across dies, we examine variation across SMs, which remains small in this probe. A refined probe, the _SM×address-window matrix_ , tests combinations of SM and address window. It keeps one resident block per SM and sweeps address windows and strides at footprints up to 124 MiB, which fills the full 126.5 MiB L2. We test whether the latency difference between address halves changes with the SM half. The interaction stays _≤_ 0.09 cycles at every footprint, including the full-L2 point, against a _∼_ 33-cycle spread that stays with the SM (not the address half). Even with the entire dual-die L2 stressed, no die-homing appears. We read this narrowly. The physical address hash alternates the two L2 partitions every 4 KB, so each address half holds lines of both partitions and this probe cannot expose a near/far gap; Fan et al. (2026), who recover the partition of every page, measure remote hits on B200 at nearly twice the local latency. The same refined probe on the second dual-die part, GB300 (152 SMs, footprints to 112 MiB), also finds no stable interaction between SM half and address half. The SM-half _×_ address-half interaction stays _≤_ 0.09 cyc in latency and _≤_ 0.005 B/clk/SM in bandwidth. The remaining visible pattern is per-SM latency variation ( _∼_ 27–32 cyc spread) that stays with the SM and does not invert across address windows. Across two independent dual-die parts we thus observe no stable address-homed near/far signal. Exposing such an effect, if present, requires partition-aware page or address mapping that this probe does not identify. 

A capacity probe adds one constraint. When copies of a GEMM weight that every SM reads are cycled, the engine 


kernels keep their L2-resident time up to 54–64 MiB and reach their DRAM-streaming plateau by 96–126 MiB (Figure 3). The effective reuse capacity for an all-SM working set is thus about half the nominal 126.5 MiB (132 _,_ 644 _,_ 864 bytes). This is consistent with replication of the set in both dies’ L2 partitions, or with a smaller effective capacity under that access pattern. The latency probe above and this capacity curve measure different properties, and neither identifies line placement. A pure-read control narrows the choice. A set that every SM reads loses residency above half the L2, while the same set read by 20 SMs per launch does not (Section J.3). Replication of shared lines would produce this pattern, but placement itself is still not observed. 

### C.5 Energy efficiency across precisions

The precision ladder pays off in energy as much as in throughput (Table 19). Kernel perf/W roughly doubles per precision step, from FP16 3.5 TFLOPS/W to NVFP4 14.9 TOPS/W on B200 (4.2–4.35 _×_ on the three parts measured). The FP4 formats draw lower board power than FP16, and FP8/MXFP8 slightly higher. End-to-end LLAMA-3.1-8B serving spends _∼_ 2.2–2.6 _×_ less energy per output token at NVFP4 than at BF16 on every part: _∼_ 2.2 _×_ on B200 (0.0059 vs 0.0133 J/token) and _∼_ 2.6 _×_ on GB300, which draws less board power and runs faster at NVFP4. Kernel figures are three-run means (range _≤_ 0.5%). The serving J/token figures are single-run, GPU-board-only and not idle-subtracted, and they are limited to the evaluated workload and checkpoint. We therefore read them as directional; they are not a datacenter energy model. 

### Finding (Family-wide)

For workloads with acceptable accuracy trade-offs, low precision improves energy efficiency as well as throughput. Tensor-core perf/W roughly doubles per precision step (FP16 to NVFP4 _∼_ 4.2 _×_ ; 3-run mean), and NVFP4 serving spends _∼_ 2.2–2.6 _×_ less energy per token than BF16. 

## D WORKING-SET EXPERIMENTS: METHODS AND TABLES

### D.1 GEMM-gap localization (E6): timing and estimator definitions

This subsection defines the timing, share and replication estimators behind Figure 4. Tables 21 and 25 hold the per-site values and the six-rung ladder. 

_Timing._ Isolated kernels run under CUDA-graph replay and are timed with CUDA events over _≥_ 20 ms per timing; we report the median of five repetitions. The whole-step working set is the 128 projection weights of a step in engine order (approximately 14.0/7.0/3.9 GB for BF16/FP8/NVFP4, excluding embeddings and the output head), timed as one graph. The leave-one-site-out marginal is _T_ (all 128) _− T_ (all but that site’s 32) over 32 layers. It is a timing difference and not a directly timed kernel; the marginals sum to 0.99–1.03 _×_ the direct time. The per-site discrepancy quoted in the companion serving study is

$$d=T_{\mathrm{marginal}}/T_{\mathrm{engine}}-1$$

over the 12 sites at each of _B_ =32 and 128. Over these 24 values the median _|d|_ is 3.9% and the maximum 17.7%; the unrounded values are in the released summaries. In-engine times come from one Kineto-profiled rep per cell. Each rep opens two windows at _B_ =32 and one at 128 after observing running concurrency _≥⌊_ 0.9 _B⌋_ , and we take medians over decode steps at padded _M_ = _B_ . The profiled reps’ throughput is never used for the request-speedup rung. Kernel identity is checked per site on the retained record as kernel-name prefix plus grid; the engine-side summaries keep the first 90 characters of a name, and the replay CSV the first 120. Full names exist only in the engine traces, and the replay harness exported and then removed its temporary profile, so the historical record does not establish full replay identity. The separate replication below retains full replay and engine identities within its stated coverage; it does not recover the historical Hot identity. _Shares._ The six stages _S_ 0 _,...,S_ 5 are the isolated single-weight GEMM; the direct full-step replay; the in-engine GEMM; the GEMM plus incremental producer/quantization glue relative to BF16; the profiled step’s summed kernel time; and the unprofiled request-level TPOT. The summed kernel time is the sum of kernel durations over the selected complete decode steps, not an interval union. On the same steps and events the union is 0–0.7% smaller (FP8 0, NVFP4 0.4–0.5, BF16 0.7%) and moves the rung-5 speedup by _−_ 0.7% (FP8) / _−_ 0.2% (NVFP4). Each rung’s share is ln( _S j−_ 1 _/S j_ ) _/_ ln( _S_ 0 _/S_ 5); a different stage order would redistribute the shares. The last difference combines profiled and unprofiled measurements, so we do not interpret it as time spent on a particular operation. _Cross-part point._ The same six profiled cells on a GB200 (129.25 MiB L2, driver 580.126.20, 2062 MHz in every window) reproduce the NVFP4 engine/single ratios within _±_ 0.05 at _B_ =32; across all arms the spread reaches 0.11. On the 152-SM part, cuBLASLt selects different BF16 tiles, with durations within 3%. 

**Fresh-process replication of the six-stage ladder (Table 22)** The separate three-round campaign uses the frozen protocol described in the companion serving study. It takes fresh CUDA-event Hot and full-step replay measurements and runs paired profiled/unprofiled serving processes. Table 22 reports each round separately and does not pool steps from different processes. Hot exceeds Replay in all twelve precision/batch/round comparisons. The excess _H/R −_ 1 is 14.6–14.8% (FP8) and 37.1–38.0% (NVFP4) at _B_ =32, and 4.9–6.5% and 21.3–22.2% at _B_ =128. 


_Table 19._ Energy efficiency (Table 13 peaks). _Left:_ tensor-core kernel perf/W; _right:_ end-to-end serving energy per token (LLAMA-3.1-8B offline). The GB200/B300/GB300 columns report the ratio to their own BF16, which is the quantity comparable across chips. Absolute J/token values come from separate runs on a different power basis and compare only within a column. Board power is the in-load mean of NVML readings at 10 Hz, not idle-subtracted. Kernel power is a 3-run mean (range _≤_ 0.5%); serving J/token is a single GPU-board-only run (directional). Appendix C gives the method and the family reproduction (all four parts). 

| Kernel Prec | Power W | Kernel perf/W B200 | GB200 | GB300 | Serving Prec | J/tok (B200) | B200 | GB200 | B300 | GB300 |
|---|---|---|---|---|---|---|---|---|---|---|
|FP16|633|3.53|3.80|3.75|BF16|0.0133|1.00_×_|1.00_×_|1.00_×_|1.00_×_|
|FP8|663|6.74|7.20|7.21|FP8|0.0109|0.82_×_|0.67_×_|0.71_×_|0.70_×_|
|MXFP8|662|6.73|7.23|7.26|||||||
|MXFP4|602|14.82|16.16|16.35|NVFP4|0.0059|0.44_×_|0.41_×_|0.39_×_|0.39_×_|
|NVFP4|602|14.85|16.16|16.30|||||||



_Table 20._ Why a Hopper-era characterization is insufficient for Blackwell, and the consequence this paper measures. 

|Hopper assumption|Blackwell reality|Consequence|
|---|---|---|
|wgmmais the tensor-core peak path|tcgen05/TMEM is the peak path|legacy kernels underuse the hardware|
|FP8 is the main narrow format memory hierarchy roughly comparable one logical, physically simpler die|FP8 plus block-scaled MXFP/NVFP4 much larger/wider L2 and HBM3e two reticle dies behind one GPU|block scaling becomes a throughput leveratency-benchmark sizing must change on-die L2 locality is a question|
|CPU–GPU over a PCIe/NVLink host path|coherent Grace-C2C on GB300|data placement becomes a NUMA axis|



_Table 21._ The six rungs of Figure 4(b) (arm-vs-BF16 speedup). _S_ 1 is the direct full-step replay; the leave-one-site-out marginalsum estimator is given in parentheses for reference only. _S_ 5 is the request-level TPOT ratio; the output-throughput ratio is listed separately because the two differ. 

|_B_ arm|_S_0|_S_1 (m.s.)|_S_2|_S_3|_S_4|_S_5|thr.|
|---|---|---|---|---|---|---|---|
||bridge|replay|engine|+glue|Σkernel|TPOT|ratio|
|32 FP8|1.86|1.63 (1.61)|1.70|1.38|1.23|1.14|1.144|
|32 NVFP4|3.19|2.30 (2.21)|2.21|1.76|1.48|1.29|1.305|
|128 FP8|1.83|1.71 (1.67)|1.77|1.48|1.24|1.10|1.171|
|128 NVFP4|3.04|2.48 (2.43)|2.26|1.87|1.58|1.37|1.295|



The profiled NVFP4 job at _B_ =128 in round 1 opened no window. Its engine, glue, summed-time and profilerperturbation entries are unavailable; its unprofiled twin and the separately timed Hot/replay records remain valid. Because no window opened, the intended profiled job’s positive throughput difference is not counted as a profiler benefit. Valid perturbation pairs at _B_ =128 span _−_ 54.1 to _−_ 41.2% across all three precisions, and the lower table block shows the per-arm differences, including BF16. Request TPOT speedup and throughput speedup use different metrics: for NVFP4 at _B_ =128, they span 1.35–1.47 _×_ and 1.32–1.39 _×_ , respectively. The separate identity map covers all 72 single-weight/full-step replay comparisons at complete name/grid/block resolution and all 68 available replay/engine comparisons at complete name/grid resolution. The four missing engine cases are the same round-1 _B_ =128 NVFP4 job. The historical 24 cases agree only at retained prefix/grid resolution, and prefixes are not univer- 

sally unique. The new Hot CSVs did not export names, grids or blocks, and the engine summaries did not export blocks. We therefore claim neither complete Hot-to-engine identity nor retrospective recovery from these records; the paired re-run in Section K verifies complete identity independently (Table 76). The e6-identity map stores case keys, source hashes and coverage levels. Replay-event and engine-summary witnesses support the small anonymous package, and full replay traces and engine launch CSVs support the repository audit. The three rounds describe repeatability; they do not give a population confidence interval. The retained per-round records (SUMMARY e6 round. json, the Hot/replay CSVs and the extracted engine/request records) are under raw/p1 replication/ in the B200 node-06 reproduction tree. 

### D.2 Reuse-boundary sweep (E8): harness, baselines and gate

This subsection documents the harness, baselines and predeclared gate behind Figure 3. Table 23 lists every series. 

_Harness._ A condition is a site, a precision, _M_ =32, a copy count _n_ and a call order. We allocate _n_ independent weight tensors (different seeds; weights, block scales and the NVFP4 global scale as the engine stores them), and one CUDA graph calls the engine’s kernel once per copy in the stated order. The period is repeated so that every graph holds _≥_ 96 calls, because a one-call graph charges the per-replay launch overhead to the per-call time (6.1 vs 3.8 µs at _n_ =1); that first run is kept and marked as superseded. Time per call is the CUDA-event graph time over _≥_ 20 ms divided by the number of calls. We take five measurements and report the median and min–max, and the headline conditions were repeated in a fresh process on a second GPU. The kernel name and grid of every condition equal those of the E6 replay record, and the SM clock is 1965 MHz throughout. L2 is 132 _,_ 644 _,_ 864 bytes (126.5 MiB, 132.6 MB; cuda DeviceProp.l2CacheSize), and every L2 fraction in this sweep uses that value. The _x_ -axis is the summed bytes of the _n_ copies’ weights and scales. Activations ( _M×K_ ), outputs and scales are the same tensors for every _n_ . _Copy counts._ o proj NVFP4 (9.0 MiB per copy): _n_ =1–54 in 13 steps; o proj FP8 (16.0): 1–30; o proj BF16 (32.0): 1–15; gate–up NVFP4 (63.0): 1 _,_ 2 _,_ 3 _,_ 4 _,_ 8; gate–up FP8 (112.0): 1 _,_ 2 _,_ 4; gate–up BF16 (224.0): 1 _,_ 2; down NVFP4 (31.5): 1–16 plus 32. _Cold baselines (differential estimator)._ The cold baseline runs _n_ =1 with a 512 MiB scratch tensor written (predeclared, fill) or read (added, disclosed) between consecutive calls. The reported cold time is the difference of two graph timings, _T_ (call + flush) _− T_ (flush only), so it inherits the noise of both and can sit below the plateau. _Direct post-flush timing control._ We also tried to time the post-flush _M_ =32 GEMM directly, with checks against a numerical reference and on launch identity. A gate declared beforehand required the bracketed hot and cycled calls to agree within _±_ 5% with the pipelined aggregate timings. Graph brackets made of CUDA events failed this gate in all seven cases, and two pilots failed as well: eager CUDA events, and timer stamps with PDL disabled (Table 24). An event pair cost 3.6–3.9 µs and a stamp pair about 1.9 µs. The flush/cycled ratios measured with the same instrument are descriptive only. Their denominator is a bracketed cycled call, not the uninstrumented pipelined plateau, so they cannot validate a direct post-flush/plateau comparison. The installed Triton do_bench (3.7.1) was launch-bound at about 84 µs on this stack at this size. The cold-baseline numbers here and in Section 6 therefore remain specific to the differential graph estimator. These failed timing controls do not affect the separate hot-to-replay comparison, which uses the same kernels and no profiler. 

_Table 22._ Fresh-process replication preserves the Hot-to-Replay speedup reduction on B200, while profiling perturbs the serving arms differently. Llama-3.1-8B, TP1; three frozen rounds (the companion serving study); stage estimators in Section D.1. (a) Arm-vs-BF16 speedups within each round and batch. Hot is the BF16/arm ratio of summed times for four independently measured Hot-bridge projections; Replay directly times the full step. Both use CUDA events. The 72 identity matches cover single-weight versus full-step replay, excluding the Hot bridge. Engine/+Glue/Σkernel use the first extracted rank-0 Kineto window with complete steps, and TPOT and throughput use paired unprofiled fresh servers. Time ratios divide BF16 by the arm; throughput divides the arm by BF16. $+\mathrm{Glue}=G_{\mathrm{BF16}}/(G_{a}+Q_{a}-Q_{\mathrm{BF16}})$, with _G_ the median step GEMM time and _Q_ the median producer/quantization time. Σkernel sums kernel durations per complete step; 100( _H/R −_ 1) is Hot’s excess over Replay. (b) Per-arm output-token-throughput change 100( _q_ profiled _/q_ unprofiled _−_ 1) for paired fresh servers with the same workload and flags. Here _q_ is output tokens/s: total output tokens divided by the vLLM-reported main 300-request ShareGPT benchmark duration, which includes ramp-up and drain and is not a Kineto window. Dashes mark round-1 _B_ =128 NVFP4’s failed profiled job (no window, not rerun); its unprofiled results remain available. These three-round observations are descriptive and are not confidence intervals. Request-level perturbations do not correct individual kernel times. 

| _B_ | arm | round | Hot | Replay | Engine | +Glue | Σkernel | TPOT | throughput | _H/R−_1 (%) |
|---|---|---|---|---|---|---|---|---|---|---|
|32|FP8|1|1.866|1.626|1.701|1.365|1.209|1.137|1.142|14.8|
|32|FP8|2|1.866|1.627|1.703|1.374|1.235|1.183|1.170|14.6|
|32|FP8|3|1.866|1.627|1.724|1.397|1.242|1.159|1.166|14.7|
|32|NVFP4|1|3.174|2.301|2.216|1.776|1.503|1.313|1.307|38.0|
|32|NVFP4|2|3.174|2.315|2.216|1.778|1.487|1.322|1.318|37.1|
|32|NVFP4|3|3.174|2.314|2.220|1.781|1.525|1.328|1.319|37.2|
|128|FP8|1|1.831|1.719|1.784|1.493|1.178|1.243|1.225|6.5|
|128|FP8|2|1.826|1.732|1.771|1.482|1.240|1.184|1.170|5.4|
|128|FP8|3|1.825|1.739|1.787|1.501|1.254|1.224|1.214|4.9|
|128|NVFP4|1|3.038|2.485|—|—|—|1.398|1.316|22.2|
|128|NVFP4|2|3.032|2.490|2.276|1.874|1.572|1.472|1.353|21.8|
|128|NVFP4|3|3.029|2.498|2.286|1.891|1.595|1.350|1.395|21.3|

(b) Profiling changes output-token throughput (%)

| _B_ | arm | round 1 | round 2 | round 3 |
|---|---|---|---|---|
|32|BF16|-28.7|-27.6|-28.0|
|32|FP8|-27.8|-31.7|-33.0|
|32|NVFP4|-36.9|-36.2|-34.5|
|128|BF16|-42.1|-43.1|-41.2|
|128|FP8|-46.0|-43.5|-44.2|
|128|NVFP4|—|-54.1|-53.2|




The estimator serves two comparisons. In this sweep the cold baseline is compared with the replay plateau (the gate below). The companion serving study compares the same estimator, as its read- and write-flush cold baselines, with engine kernel time in a frozen validation. 

_Table 23._ Reuse-boundary sweep per series (Figure 3; _M_ =32). The upper block is B200 (GPU 3, L2 126.5 MiB), and the lower block is the registered sm 103 repeat on GB300 (GPU 1, L2 129.25 MiB, 2070 MHz). Hot = one copy; “leave” = first working set with time _>_ 5% above hot; “reach” = first within 3% of the plateau (-- = no hot plateau in the series); plateau = median over _≥_ 1.2 _×_ L2. Cold columns are the two _n_ =1 flush baselines divided by hot. Last column: largest second-GPU deviation over the series (GPU 5 on B200, GPU 2 on GB300). Kernel families are identical on both parts. On the 152-SM part cuBLASLt picks a different BF16 gate–up tile (150 vs 112 CTAs), and the NVFP4 persistent grid is <u>152 vs 148 CTAs.</u> 

|site|arm|MiB/copy|hot µs|leave|reach|plateau µs|plat./hot|fill/hot|read/hot|dev. %|
|---|---|---|---|---|---|---|---|---|---|---|
|o proj|NVFP4|9.0|3.77|72|108|4.78|1.27|1.94|1.63|4.9|
|o proj|FP8|16.0|4.88|96|112|6.41|1.31|1.55|1.40|2.3|
|o proj|BF16|32.0|9.10|128|96|9.64|1.06|1.25|1.14|5.3|
|gate up|NVFP4|63.0|7.09|126|126|12.64|1.78|2.53|2.03|2.0|
|gate up|FP8|112.0|20.89|–|112|20.99|1.00|1.29|1.03|0.1|
|gate up|BF16|224.0|36.28|–|224|36.73|1.01|1.40|1.01|1.0|
|down|NVFP4|31.5|8.80|95|126|10.81|1.23|1.64|1.38|3.8|
|GB300 node-11 (sm 103 repeat; leave/reach in MiB against its own 129.25 MiB L2) ||||||||||
|o proj|NVFP4|9.0|3.55|72|108|4.50|1.27|1.86|1.62|0.3|
|o proj|FP8|16.0|4.51|96|112|6.18|1.37|1.60|1.57|0.2|
|o proj|BF16|32.0|8.36|–|64|8.65|1.04|1.30|1.15|0.3|
|gate up|NVFP4|63.0|6.47|126|126|12.20|1.89|2.63|2.10|0.3|
|gate up|FP8|112.0|21.24|–|112|21.31|1.00|1.25|1.03|0.1|
|gate up|BF16|224.0|38.32|–|224|38.29|1.00|1.28|1.00|0.1|
|down|NVFP4|31.5|8.34|95|126|10.29|1.23|1.64|1.40|0.2|



_Order-vscapacity._ At _≈_ 0.8 _×_ and _≈_ 2 _×_ L2 (gate–up: 1.0 _×_ /2.0 _×_ , since 0.8 _×_ is not an integer copy count) we run cycle order, paired order (each copy used twice consecutively, prediction (hot + cycle) _/_ 2), and one copy with ( _n−_ 1) _W_ bytes of unrelated read traffic between calls. The last control is compared by profiler kernel duration, because the interleaved graph charges an extra inter-kernel gap to the direct time (both timing measurements are retained). _Counters._ We run ncu 2025.4.1.0 on the projection kernel only, with application replay, --cache-control none and graph-node profiling. It collects L2 read sectors, texture-path lookup hits and misses, and DRAM bytes read. Kernel durations under ncu are 2–3 _×_ the direct ones and are not compared. _Gate (declared before the run)._ Stop if, at every working set _≥_ 1.2 _×_ L2, the profiler-free cycled-graph time per call is within _±_ 5% of the cold baseline and the cold baseline orders the precisions as measured. The outcome was 0 of 19 conditions within _±_ 5% of the write flush and 4 of 19 of the read flush, with the ordering wrong for both. _Deviations_ (four, all disclosed when they occurred): graph length _≥_ 96 calls; gate–up control at 1.0 _×_ /2.0 _×_ L2; the read-flush baseline added; counters collected on a third GPU after a failed first attempt. _sm_ _1 03 repeat._ The same unit ran unchanged on GB300 node-11 (GPU 1, repeat on GPU 2; SM clock 2070 MHz). Its L2 of 135 _,_ 528 _,_ 448 bytes = 129.25 MiB was read from the device before the run and used for every L2 

fraction on that part. The repeat covers the main sweep, both flush baselines and the order controls; counters were not collected on this part. Its analysis uses the same script with the part’s path, L2 and GPU labels as overrides. Raw data are in raw/e8 reuse boundary/ under the B200 node06 and GB300 node-11 reproduction trees, with a README holding the predeclared table, the aggregated summary in Markdown and JSON, and the figure data CSV. 

### D.3 X4: shared vs. per-SM working set (pure-read control)

One persistent CTA of 512 threads per SM (unit microarch/l2 w s s weep/, protocol planning/X4-PR OTOCOL.md v1.1) reads a working set of _W_ bytes split into 148 equal slices, for 20 iterations per launch. Each thread keeps eight independent 16-byte ld.global.cg loads in flight. The resident case is L2-bandwidth-bound ( _∼_ 10 TB/s at the 1200 MHz lock). In the _fixed_ mapping CTA _b_ reads slice _b_ every iteration; in the _rotating_ mapping it reads slice ( _b_ + iter) mod 148. Bytes per iteration are identical, and only the SM _→_ line mapping differs. The working set _W_ spans 0.125–4 _×_ the nominal 126.5 MiB L2 at 13 points. Both modes are interleaved ABBA at each point, over five fresh-process rounds on two GPUs, with the best of five launches per process and the SM clock locked at 1200 MHz. Table 26 gives the medians. The onset rule takes the first footprint above 0.5 _×_ whose median is more than 5% below the 0.5 _×_ value. 

**GB300 (sm** **1 03) repeat.** The same unit was rebuilt for sm 103a and run on two GB300 GPUs (bundle reproduction/GB300/node-13/). The run used 152 slices, one per SM, and fractions of that part’s own 129.25 MiB L2 (L2=135528448). Protocol, lock (1200 MHz) and rounds were unchanged (Table 27). The curve has the shape seen on B200. Fixed and rotating agree within 3–7% while the set is resident and peak at 0.6 _×_ ( _∼_ 14.7 TB/s, against _∼_ 10.5 on B200 at the same lock). The rotating mapping pulls ahead across the boundary (1.12/1.34/1.09 _×_ at 0.9/1.0/1.2 _×_ ; B200 1.07/1.30/1.04), and the two agree within 1% from 1.5 _×_ on. By the onset rule the fixed mapping leaves residency at 0.9 _×_ on both GPUs and the rotating mapping at 1.0 _×_ (GPU 0) and 0.8 _×_ (GPU 1). With 20 steps per launch, neither mapping shows an onset at 0.5 _×_ on either part. With one step per SM, so that every SM reads every line, the rotating mapping loses 23–33% of its bandwidth at 0.6–0.8 _×_ L2 (Section J.3). 

### D.4 X3: 70B TP4-shard per-site residency contrast

The E6 GEMM-replay script (bench working set.py --family 70b-tp4 under apps/features/e6 gemm gap/) runs the per-GPU shard shapes that vLLM launches for Llama-3.1-70B at TP4: qkv 2560 _×_ 8192, o proj 


_Table 24._ Direct post-flush timing attempts on B200 at a requested 1200 MHz lock: graph method on node-10, eager pilots on node-09. Every method fails the predeclared _±_ 5% bracket/aggregate gate. The fill and read columns divide equally bracketed post-flush and cycled calls and are descriptive only; they are not direct/plateau ratios. Eager-event cells are quotients of separately folded ratios; timer-stamp matched cells are left blank. 

|method|hot: bracket/aggr.|cycle: bracket/aggr.|fill/cycled bracket|read/cycled bracket|gate_±_5%|
|---|---|---|---|---|---|
|graph, CUDA events (7 cases, 3 runs)|1.12–2.25|1.13–2.14|1.06–1.23|0.99–1.04|fails|
|eager, CUDA events (1-case pilot)|2.22|1.96|1.12|0.98|fails|
|eager, timer stamp, PDL off (1-case pilot)|1.24|1.21|–|–|fails|



_Table 25._ Per-site GEMM kernel time (µs per layer, medians) behind Figure 4: LLAMA-3.1-8B TP1 on B200, decode steps at padded _M_ = _B_ . _single_ = one weight reused (the bridge condition), _cycle32_ = that site’s 32 layer weights in turn, _marginal_ = leave-one-site-out timing difference of the isolated step-order replay (all 128 projections; a marginal estimate, not a directly timed kernel), _engine_ = the kernel inside the serving engine (Kineto). The _full step (direct)_ rows give the directly timed whole-step replay per layer, which is the estimator behind Figure 4(b); the marginals sum to 0.99–1.03 _×_ it. W = the site’s weight tensor in MB (payload; NVFP4 includes block scales) against a 126.5 MiB L2. GB200 = the engine/single ratio measured on a GB200 (129.25 MiB L2). Retained kernel-name prefixes and grids agree across the historical engine/replay records. Complete Hot bridge identity was not exported in this record; Section K verifies it in a paired re-run (Table 76). On the 152-SM GB200, cuBLASLt picks different BF16 tiles (durations within 3%). Five replay repetitions per number and one profiled rep <u>per cell.</u> The bridge re-run on the serving stack agrees with its record within 1–5%. 

||||||_B_|=32||||_B_=128||
|---|---|---|---|---|---|---|---|---|---|---|---|
|Arm|Site|W (MB)|single|cycle32|marginal|engine|eng./single|GB200|single|marginal|engine|
|BF16|qkv|50|6.8|10.2|10.2|10.8|1.58|1.52|8.1|12.1|11.9|
||o proj|34|9.2|9.7|9.5|10.5|1.14|1.11|6.7|9.3|9.8|
||gate up|235|38.8|38.9|38.3|39.2|1.01|0.99|49.6|49.6|45.4|
||down|117|21.4|21.5|21.5|23.4|1.09|1.11|27.1|27.9|28.6|
|FP8|qkv|25|5.2|7.3|7.2|7.3|1.40|1.51|5.8|8.6|8.1|
||o proj|17|5.0|6.5|6.5|6.5|1.31|1.38|5.7|7.5|7.2|
||gate up|117|21.1|21.2|21.3|20.8|0.98|0.99|25.5|26.7|22.7|
||down|59|9.4|14.2|14.3|14.3|1.52|1.56|11.8|16.4|16.1|
|NVFP4|qkv|14|3.9|5.3|5.6|6.1|1.57|1.54|4.7|5.8|6.6|
||o proj|9|3.9|4.8|4.9|5.8|1.49|1.48|4.4|5.6|6.3|
||gate up|66|7.1|12.8|14.0|14.0|1.95|1.96|10.9|16.7|16.2|
||down|33|8.9|10.9|11.5|11.8|1.32|1.35|10.0|12.6|13.2|
|BF16|full step (direct)||||80.3|||||98.3||
|FP8|full step (direct)||||49.4|||||57.5||
|NVFP4|full step (direct)||||34.9|||||39.6||



_Table 26._ X4: effective read bandwidth (GB/s, median of the two GPUs’ round medians) of the fixed and rotating SM _→_ slice mappings vs. working set, 20 steps per launch. Both mappings leave L2 residency at 0.8–0.9 _×_ the nominal L2, not at 0.5 _×_ ; the onset order differs between the two GPUs. With one step <u>per SM the rotating mapping leaves at 0.7</u> _×_ <u>(Section J.3).</u> 

|working set / L2|fixed (GB/s)|rotating (GB/s)|rotating/fixed|GPUs (disjoint)|
|---|---|---|---|---|
|0.125|5064|4886|0.965|2 (2)|
|0.250|8135|7734|0.951|2 (2)|
|0.375|9843|9530|0.968|2 (2)|
|0.500|9087|8845|0.973|2 (2)|
|0.600|10523|10143|0.964|2 (2)|
|0.700|10170|9195|0.904|2 (2)|
|0.800|8867|8441|0.952|2 (2)|
|0.900|7747|8305|1.072|2 (2)|
|1.000|5542|7210|1.301|2 (2)|
|1.200|5906|6123|1.037|2 (2)|
|1.500|5862|5810|0.991|2 (0)|
|2.000|6031|6016|0.997|2 (0)|
|4.000|6073|6061|0.998|2 (0)|




_Table 27._ X4 on GB300 (sm 103a, node-13, 152 slices, fractions of the 129.25 MiB L2, 1200 MHz): columns as Table 26. 

|working set / L2|fixed (GB/s)|rotating (GB/s)|rotating/fixed|GPUs (disjoint)|
|---|---|---|---|---|
|0.125|6105|5702|0.934|2 (2)|
|0.250|10186|9696|0.952|2 (2)|
|0.375|13766|13049|0.948|2 (2)|
|0.500|11973|11598|0.969|2 (2)|
|0.600|14678|14239|0.970|2 (2)|
|0.700|14000|13050|0.932|2 (2)|
|0.800|12024|11173|0.929|2 (1)|
|0.900|9621|10807|1.123|2 (2)|
|1.000|6674|8942|1.340|2 (2)|
|1.200|6998|7599|1.086|2 (2)|
|1.500|7034|7023|0.998|2 (0)|
|2.000|7151|7175|1.003|2 (0)|
|4.000|7211|7260|1.007|2 (2)|



8192 _×_ 2048, gate–up 14336 _×_ 8192 and down 8192 _×_ 7168, over 80 layers. It uses _M_ =32 and BF16 / FP8 / NVFP4 with the engine’s kernels (cuBLASLt nvjet, vLLM CUTLASS scaled m m, FlashInfer mm f p4), and records names and grids per condition. The conditions are _single_ (one weight reused), _cycle_ (the 80 layers of that site) and _step_ (80 layers _×_ 4 sites in engine order, with per-site time from the profiler capture). We ran five fresh-process rounds on one B200 at the platform-default clock and use rounds 3–5. A concurrent job shared the GPU during the second half of round 1 and the start of round 2 and left it clock-locked (COTENANT N OTE.md in the bundle). Table 28 gives medians; the step/single time ratio _d_ step varies by at most 0.5% between rounds. The registered prediction (protocol X3PROTOCOL.md) was NVFP4 qkv/o proj/down _d_ step _>_ 1.15 and BF16 gate–up _≈_ 1.0. The first was met (1.32/1.67/1.67); the second came out at 1.058, just outside the _±_ 3% band. 

## E THE EPILOGUE EXPERIMENT (X2): CORRECTNESS, RESOURCES AND FULL RESULTS

The experiment of Section 4 follows a protocol fixed before the runs (planning/X2-PROTOCOL.md v1.2 in the artifact). This section records what the protocol required us to record. The protocol named five possible outcomes: (i) staged and direct differ and a wider TMEM load shortens kernel time in both arms, as the TMEM model would predict; (ii) staged and direct differ and the load width has no observable effect; (iii) no clear difference in any factor; (iv) results complete but no mechanism resolved; (v) the experiment not completed in time. Outcome (ii) occurred. Changing the store design changes time, while wider loads give no observed benefit in these configurations. The experiment does not isolate a TMEM bandwidth limit, because changing the tile also changes registers, shared memory and pipeline stages. The list records the outcomes the protocol anticipated, and the outcome it expected was a benefit from 

wider loads. The long- _K_ null we observed is one of the listed outcomes but was not the predicted one, and the list is separate from the later frozen short- _K_ test below. 

**Harness.** Every binary is one CUTLASS 4.8 sm 100a GemmUniversal kernel with a fixed mainloop and one of three epilogue collectives, compiled once per (epilogue schedule, epilogue tile) pair: 

- mainloop 

- KernelTmaWarpSpecialized1SmSm100; MMA tile 128 _×_ 256 _×_ 128, cluster 1 _×_ 1 _×_ 1; FP8 e4m3 A/B, FP32 accumulate, BF16 row-major D, no C source; 

- epilogue schedule: direct store NoSmemWarpSpecialized1Sm; staged store TmaWarpSpecialized1Sm; CUTLASS default EpilogueScheduleAuto with EpilogueTileAuto, which resolves to the staged collective at _N_ =32 with identical resources; 

- epilogue tile: explicit EpilogueTile=Shape< 1 28, N > for _N ∈{_ 32 _,_ 64 _,_ 128 _,_ 256 _}_ . 

Table 29 lists what each binary consumes. The tcgen05.ld variant is read from cuobjdump -sass: LDTM.x32/.x64/.x128 at _N_ =32 _/_ 64 _/_ 128 (8/4/2 per kernel) and two .x128 at _N_ =256 (CUTLASS’s repeater caps the variant at .x128). The direct arm stores with 34 STG per kernel and the staged arm with 4–8 UTMASTG. 

**Correctness.** Every binary is verified on every (shape, _M_ ) cell against a naive FP32 device reference. With random FP8 inputs in [ _−_ 2 _,_ 2], the tolerance is 2 bf16 ulp of the reference plus 10<sup>_−_2</sup> absolute. With exactly representable inputs (values in _{−_ 1.5 _,...,_ 1.5 _}_ step 0.5, so every partial sum is exact in FP32), the maximum error is 0.5 bf16 ulp, i.e. pure output rounding of the reference. Verification runs in round 1 of every cell, and no cell failed. 


_Table 28._ X3: Llama-3.1-70B TP4 shard, _M_ =32, B200: per-site time (µs) under single-weight, per-site cycle and whole-step working sets, and the slowdowns _d_ = _t/t_ single. Layer rows give the four-site sum and the speedup vs BF16 under the hot and step conditions. 

|prec.|site|weight (MB,_×_L2)|single (µs)|cycle|step|_d_cycle|_d_step|
|---|---|---|---|---|---|---|---|
|bf16|qkv|42 (0.32)|7.58|10.50|14.50|1.385|1.913|
|bf16|o proj|34 (0.25)|4.19|6.88|8.38|1.641|2.001|
|bf16|gate–up|235 (1.77)|39.09|38.74|41.34|0.991|1.058|
|bf16|down|117 (0.89)|19.08|19.11|21.06|1.002|1.103|
|fp8|qkv|21 (0.16)|6.66|8.84|9.18|1.327|1.378|
|fp8|o proj|17 (0.13)|4.71|6.26|6.50|1.328|1.378|
|fp8|gate–up|117 (0.89)|22.61|21.88|21.86|0.968|0.967|
|fp8|down|59 (0.44)|7.58|11.63|12.29|1.536|1.622|
|nvfp4|qkv|10 (0.08)|5.94|6.85|7.84|1.154|1.320|
|nvfp4|o proj|8 (0.06)|2.97|3.98|4.96|1.341|1.671|
|nvfp4|gate–up|59 (0.44)|7.00|11.75|13.15|1.678|1.879|
|nvfp4|down|29 (0.22)|5.43|7.92|9.06|1.459|1.668|
|fp8|layer (4 sites)|–|41.6|48.6|49.8|speedup vs BF16: 1.683_×_hot_→_1.712_×_|step|
|nvfp4|layer (4 sites)|–|21.3|30.5|35.0|speedup vs BF16: 3.278_×_hot_→_2.436_×_|step|



**Clock discipline.** The repository standard is a 1400 MHz lock. At 1400, 1350 and 1300 MHz, the FP8 gate–up prefill GEMM raised the software power-cap event (NVML reason 0x4), and the sampled SM clock fell to 1150–1290 MHz, more on the faster (staged) arm. The matrix therefore runs at 1200 MHz. Each JSON records the SM clock, power and event reasons, sampled once per timed group. A run whose minimum sampled clock is below 99 % of its median is excluded; a run whose reason flag rose while the clock held is kept and counted. At 1200 MHz, the gate–up prefill cell with a fresh destination on GPU 0 still sagged on the staged _N≤_ 64 arms (38 runs excluded). We therefore repeated that cell at 1100 and 1000 MHz (Tables 33 and 34). The main-paper table retains the under-replicated 1200 MHz cell with a dagger; the text uses the 1100 MHz repeats for this contrast. 

**Full results.** Table 30 lists every cell _×_ arm _×_ width of the 1200 MHz matrix (six fresh-process rounds, ABBA/BAAB arm order, seeded width shuffle, 10 groups _×_ 50 launches per run). Raw JSON, dmon traces and the runner snapshot are in the artifact (raw/x2 epilogue full gemm/ in the B200 node-06 bundle). 

**Clock follow-ups and the CUTLASS-default arm.** Tables 33 and 34 give the gate–up prefill cells at 1100 MHz (two GPUs per destination) and 1000 MHz (one each), where no run failed the clock rule. Table 35 gives the nominal-clock repeat, in which the power cap engaged during most runs; its rows show the retained rounds. Table 36 is the true EpilogueScheduleAuto binary on all eight cells. It reproduces the staged _N_ =32 configuration within 0.1–0.3%, so the reference arm and the staged _N_ =32 arm are the same kernel. 

**Input-precision and 2-SM arms.** Every binary in these arms passes the same correctness gate (264/264 over FP8+BF16+2-SM binaries _×_ 4 cells _×_ 2 input modes). The same harness is rebuilt with two switches: 

- BF16 inputs (-DX2 I N=1): MMA tile 128 _×_ 256 _×_ 64, everything else unchanged; 

- 2-SM schedule (-DX2 T WO S M=1): mainloop KernelTmaWarpSpecialized2SmSm100, epilogues NoSmemWarpSpecialized2Sm / TmaWarpSpecialized2Sm, cluster 2 _×_ 1 _×_ 1, MMA tile 256 _×_ 256 _×_ 128, epilogue tile 128 _×N_ per CTA. 

With BF16 inputs, all eight cells ran at 1200 MHz (Table 37). The gate–up prefill cells were power-capped there (85/60 runs excluded) and were repeated at 1000 MHz (Table 39). With the 2-SM schedule, the four prefill cells ran at 1200 MHz (Table 40). The 2-SM gate–up cells were powercapped (46/77 excluded) and were repeated at 1000 MHz, with no exclusions and staged/direct 0.996–0.997 (Table 41). 

**NVFP4 arm.** The third input mode (-DX2 I N=2) uses block-scaled inputs: 

- A/B nvfloat4_t <e2m1> with ue4m3 scale factors, held at 1.0 so that the FP32 device reference needs no scale-factor layout; the scale-factor path (TMA loads and TMEM scale reads) is exercised regardless; 

- mainloop KernelTmaWarpSpecialized1SmNvf4Sm100; MMA tile 128 _×_ 128 _×_ 256, because a 128 _×_ 256 tile faults: two accumulator stages fill TMEM and leave no columns for the scale factors. The width factor therefore has _N ∈{_ 32 _,_ 64 _,_ 128 _}_ . 


_Table 29._ X2 binaries (all arms: FP8 1-SM, bf16, 2sm, nvfp4): registers per thread, spills, mainloop stages, shared memory, store instructions and the emitted LDTM variants. In the FP8 1-SM arm, the staged epilogue at _N≥_ 128 loses one mainloop stage to the epilogue smem carveout, while the direct arm’s stages and smem stay flat across _N_ . The NVFP4 arm’s 128 _×_ 128 tile emits half as many LDTM per tile. 

|binary|arm|epi. tile|regs|spills|mainloop stages|smem (B)|STG|LDTMvariants|
|---|---|---|---|---|---|---|---|---|
|x2 auto n0|auto|128x32|77|0|4|214016|2|LDTM.x32:8|
|x2 auto n0 2sm|auto|128x32|76|0|6|214016|2|LDTM.x32:8|
|x2 auto n0 bf16|auto|128x32|77|0|4|214016|2|LDTM.x32:8|
|x2 auto n0 nvfp4|auto |128x32 |77 |0 |5 |201728 |2 |LDTM.x32:4|
|x2 direct n0|direct|128x64|113|0|4|196992|34|LDTM.x64:4|
|x2 direct n0 2sm|direct|128x64|111|0|7|229888|34|LDTM.x64:4|
|x2 direct n0 bf16|direct|128x64|113|0|4|196992|34|LDTM.x64:4|
|x2 direct n0 nvfp4|direct|128x64|121|0|6|221696|18|LDTM.x64:2|
|x2 direct n32|direct|128x32|78|0|4|196992|34|LDTM.x32:8|
|x2 direct n32 2sm|direct|128x32|76|0|7|229888|34|LDTM.x32:8|
|x2 direct n32 bf16|direct|128x32|78|0|4|196992|34|LDTM.x32:8|
|x2 direct n32 nvfp4|direct|128x32|82|0|6|221696|18|LDTM.x32:4|
|x2 direct n64|direct|128x64|113|0|4|196992|34|LDTM.x64:4|
|x2 direct n64 2sm|direct|128x64|111|0|7|229888|34|LDTM.x64:4|
|x2 direct n64 bf16|direct|128x64|113|0|4|196992|34|LDTM.x64:4|
|x2 direct n64 nvfp4|direct|128x64|121|0|6|221696|18|LDTM.x64:2|
|x2 direct n128|direct|128x128|174|0|4|196992|34|LDTM.x128:2|
|x2 direct n128 2sm|direct|128x128|172|0|7|229888|34|LDTM.x128:2|
|x2 direct n128 bf16|direct|128x128|174|0|4|196992|34|LDTM.x128:2|
|x2 direct n128 nvfp4|direct|128x128|176|0|6|221696|18|LDTM.x128:1|
|x2 direct n256|direct|128x256|228|0|4|196992|34|LDTM.x128:2|
|x2 direct n256 2sm|direct|128x256|228|0|7|229888|34|LDTM.x128:2|
|x2 direct n256 bf16|direct|128x256|228|0|4|196992|34|LDTM.x128:2|
|x2 staged n0|staged|128x32|77|0|4|214016|2|LDTM.x32:8|
|x2 staged n0 2sm|staged|128x32|76|0|6|214016|2|LDTM.x32:8|
|x2 staged n0 bf16|staged|128x32|77|0|4|214016|2|LDTM.x32:8|
|x2 staged n0 nvfp4|staged|128x32|77|0|5|201728|2|LDTM.x32:4|
|x2 staged n32|staged|128x32|77|0|4|214016|2|LDTM.x32:8|
|x2 staged n32 2sm|staged|128x32|76|0|6|214016|2|LDTM.x32:8|
|x2 staged n32 bf16|staged|128x32|77|0|4|214016|2|LDTM.x32:8|
|x2 staged n32 nvfp4|staged|128x32|77|0|5|201728|2|LDTM.x32:4|
|x2 staged n64|staged|128x64|125|0|4|231424|2|LDTM.x64:4|
|x2 staged n64 2sm|staged|128x64|123|0|6|231424|2|LDTM.x64:4|
|x2 staged n64 bf16|staged|128x64|125|0|4|231424|2|LDTM.x64:4|
|x2 staged n64 nvfp4|staged|128x64|121|0|5|219136|2|LDTM.x64:2|
|x2 staged n128|staged|128x128|194|0|3|215040|2|LDTM.x128:2|
|x2 staged n128 2sm|staged|128x128|194|0|5|231424|2|LDTM.x128:2|
|x2 staged n128 bf16|staged|128x128|194|0|3|215040|2|LDTM.x128:2|
|x2 staged n128 nvfp4|staged|128x128|191|0|5|219136|2|LDTM.x128:1|
|x2 staged n256|staged|128x256|228|0|3|215040|2|LDTM.x128:2|
|x2 staged n256 2sm|staged|128x256|225|0|5|231424|2|LDTM.x128:2|
|x2 staged n256 bf16|staged|128x256|228|0|3|215040|2|LDTM.x128:2|



All nine binaries pass the gate (72/72). Table 42 gives all eight cells at 1200 MHz, with no clock exclusions. The “cuBLASLt” column of this table is the library’s FP8 kernel on the same shapes, because the harness’s maturity reference is FP8 for every arm. For this arm the column therefore reads above 1. 

**GB300 (sm 103) repeat.** The FP8 1-SM and NVFP4 arms were repeated on one GB300 tray (bundle reproduction/GB300/node-13/, four GPUs, 1400 W power limit). The same sources were rebuilt for sm 103a 

(CUTLASS d907cad0, nvcc 13.0.88). The 20 binaries match their sm 100a counterparts in mainloop stages, shared memory, LDTM variants and spills. The FP8 binaries carry two more STG each, and three staged binaries use 1–2 fewer registers. All pass the correctness gate (160/160: 20 binaries _×_ 4 cells _×_ 2 input modes). A clock probe on the gate–up prefill cell (staged and direct _N_ =32, every GPU) found that the 1400 MHz lock held (sampled minimum 1402 MHz, no NVML event reason). This matrix therefore runs at 1400 MHz instead of 1200. Both arms ran all eight cells, one cell per GPU per wave (FP8: six rounds; NVFP4: five), 


_Table 30._ X2 full results at 1200 MHz, gate–up cells. Each group row names the cell (shape, _M_ , destination reuse) and the GPU it ran on. Rows give the median and min–max of round medians (µs), the rounds retained after the clock rule and the verification status; cuBLASLt rows are the FP8 library reference and are not verified against ours. Rows whose filename slot was the CUTLASS-default reference ran the identical staged- _N_ =32 build (raw bundle README). 

|arm / N|rounds|median (µs)|min–max|verify|
|---|---|---|---|---|
|_gateup M_=32_D-fresh (2)_|||||
|cublaslt / auto|6|24.26|24.24–24.27|n/a|
|direct / auto|6|30.83|30.83–30.84|PASS|
|direct / 32|6|30.84|30.83–30.86|PASS|
|direct / 64|6|30.83|30.82–30.85|PASS|
|direct / 128|6|30.84|30.83–30.85|PASS|
|direct / 256|6|30.85|30.83–30.85|PASS|
|staged / auto|6|31.02|31.00–31.05|PASS|
|staged / 32|6|31.02|31.00–31.04|PASS|
|staged / 64|6|30.85|30.85–30.87|PASS|
|staged / 128|6|33.21|33.18–33.23|PASS|
|staged / 256|6|33.59|33.53–33.68|PASS|
|_gateup M_=32_D-reused (3)_|||||
|cublaslt / auto|6|23.49|23.44–23.55|n/a|
|direct / auto|6|30.83|30.82–30.84|PASS|
|direct / 32|6|30.84|30.82–30.84|PASS|
|direct / 64|6|30.84|30.82–30.85|PASS|
|direct / 128|6|30.83|30.83–30.84|PASS|
|direct / 256|6|30.84|30.83–30.86|PASS|
|staged / auto|6|30.90|30.88–30.93|PASS|
|staged / 32|6|30.91|30.89–30.92|PASS|
|staged / 64|6|30.84|30.83–30.86|PASS|
|staged / 128|6|33.23|33.22–33.27|PASS|
|staged / 256|6|33.64|33.54–33.71|PASS|
|_gateup M_=8192_D-fresh (0)_|||||
|cublaslt / auto|6|745.25|741.57–749.19|n/a|
|direct / auto|6|882.80|882.35–883.03|PASS|
|direct / 32|6|882.78|882.03–882.99|PASS|
|direct / 64|6|882.68|882.56–882.88|PASS|
|direct / 128|6|883.36|882.98–883.51|PASS|
|direct / 256|6|912.70|912.17–913.40|PASS|
|staged / 32|1|806.87|806.87–806.87|PASS|
|staged / 128|6|935.08|934.00–935.54|PASS|
|staged / 256|6|936.46|936.10–936.86|PASS|
|_gateup M_=8192_D-reused (1)_|||||
|cublaslt / auto|6|716.04|708.81–716.99|n/a|
|direct / auto|6|876.10|875.88–876.77|PASS|
|direct / 32|6|876.55|876.24–876.96|PASS|
|direct / 64|6|876.18|875.52–876.33|PASS|
|direct / 128|6|876.03|875.55–876.90|PASS|
|direct / 256|6|912.55|912.36–912.96|PASS|
|staged / auto|6|778.62|778.23–780.02|PASS|
|staged / 32|6|779.25|778.23–780.80|PASS|
|staged / 64|6|789.99|789.86–790.30|PASS|
|staged / 128|6|928.85|927.98–929.63|PASS|
|staged / 256|6|930.34|930.27–930.44|PASS|

_Table 31._ X2 full results at 1200 MHz, o proj cells (as Table 30). 

|arm / N|rounds|median (µs)|min–max|verify|
|---|---|---|---|---|
|_oproj M_=32_D-fresh (6)_|||||
|cublaslt / auto|6|6.71|6.50–6.95|n/a|
|direct / auto|6|22.64|22.62–22.64|PASS|
|direct / 32|6|22.64|22.63–22.65|PASS|
|direct / 64|6|22.63|22.62–22.64|PASS|
|direct / 128|6|22.64|22.63–22.65|PASS|
|direct / 256|6|22.65|22.64–22.65|PASS|
|staged / auto|6|22.68|22.66–22.68|PASS|
|staged / 32|6|22.67|22.67–22.70|PASS|
|staged / 64|6|22.66|22.66–22.67|PASS|
|staged / 128|6|22.66|22.66–22.67|PASS|
|staged / 256|6|22.67|22.66–22.68|PASS|
|_oproj M_=32_D-reused (7)_|||||
|cublaslt / auto|6|7.15|6.97–7.32|n/a|
|direct / auto|6|22.66|22.65–22.66|PASS|
|direct / 32|6|22.66|22.66–22.67|PASS|
|direct / 64|6|22.66|22.65–22.66|PASS|
|direct / 128|6|22.67|22.66–22.69|PASS|
|direct / 256|6|22.66|22.66–22.68|PASS|
|staged / auto|6|22.69|22.68–22.70|PASS|
|staged / 32|6|22.69|22.68–22.70|PASS|
|staged / 64|6|22.67|22.66–22.69|PASS|
|staged / 128|6|22.67|22.66–22.68|PASS|
|staged / 256|6|22.68|22.67–22.70|PASS|
|_oproj M_=8192_D-fresh (4)_|||||
|cublaslt / auto|6|103.87|103.85–103.92|n/a|
|direct / auto|6|135.43|135.33–135.52|PASS|
|direct / 32|6|135.31|135.22–135.39|PASS|
|direct / 64|6|135.41|135.36–135.48|PASS|
|direct / 128|6|135.51|135.44–135.59|PASS|
|direct / 256|6|137.00|136.97–137.21|PASS|
|staged / auto|6|124.05|123.93–124.17|PASS|
|staged / 32|6|124.03|123.87–124.10|PASS|
|staged / 64|6|124.97|124.81–125.05|PASS|
|staged / 128|6|141.80|141.61–141.89|PASS|
|staged / 256|6|142.51|142.12–142.61|PASS|
|_oproj M_=8192_D-reused (5)_|||||
|cublaslt / auto|6|104.89|104.89–104.97|n/a|
|direct / auto|6|135.43|135.38–135.49|PASS|
|direct / 32|6|135.36|135.28–135.50|PASS|
|direct / 64|6|135.41|135.35–135.49|PASS|
|direct / 128|6|135.60|135.58–135.66|PASS|
|direct / 256|6|136.89|136.83–137.00|PASS|
|staged / auto|6|124.18|124.17–124.31|PASS|
|staged / 32|6|124.20|124.15–124.30|PASS|
|staged / 64|6|125.32|125.28–125.39|PASS|
|staged / 128|6|141.79|141.72–141.88|PASS|
|staged / 256|6|142.42|142.23–142.53|PASS|



The exception is the FP8 o proj _M_ =32 fresh-destination cell, where the staged arm is 3.9% slower with disjoint ranges (1.002 on B200). The reused-destination cell on the next GPU reads 1.001. An earlier GB300 attempt (bundle node12) measured only the FP8 prefill wave before a co-tenant took the tray. It is kept in the artifact as a partial replicate and is not tabulated. 

and no run was excluded by the clock rule. The cuBLASLt reference binary was not built on this tray, so its column reads “–”. Tables 44 and 45 use the format of Table 2. The prefill contrast replicates. FP8 staged/direct at _N_ =32 is 0.885–0.894 on gate–up and 0.907–0.909 on o proj, and NVFP4 is 0.875–0.884 and 0.934–0.942. Each of these ranges is disjoint, and the NVFP4 gate–up advantage is 3–4 points larger than on B200. From _N_ =32 to 128, the direct arm’s width is flat within 0.4% in every prefill cell ( _≤_ 0.9% at decode), and FP8 _N_ =256 costs 1.6–2.1% at prefill. At decode the arms are within 0.1–1.5% in seven of the eight cells. 

**Short-** _K_ **boundary and a later frozen prediction test.** The X2 protocol above and its width null concern the original long- _K_ experiments. A later, separate study looks for the boundary by shortening _K_ at _M_ =8192, _N_ =4096. It uses the FP8 1-SM 128 _×_ 256 tile, holds both designs at three mainloop stages, and cycles the output buffers over more than 2 _×_ L2. Each of two B200 nodes runs every _K_ on one GPU, in a seeded order, for five fresh-process rounds at a 


_Table 32._ Gate–up prefill ( _M_ =8192) across SM-clock conditions. Columns give staged/direct at _N_ =32 with the sampled clock, the number of runs excluded by the clock rule (minimum sampled clock below 99 % of the run’s median), and the rounds retained. The 1200 MHz cell on GPU 0 reaches the power cap on the staged arm; 1100 and 1000 MHz hold on every GPU. 

|lock|_D_|GPU|sampled clock (median)|direct_N_=32|staged_N_=32|staged/direct|rounds (s/d)|runs|excluded|
|---|---|---|---|---|---|---|---|---|---|
|1200|fresh|0|1200|882.8|806.9|0.914<sup>_∗_</sup>|1/6|132|38|
|1200|reused|1|1200|876.6|779.3|0.889<sup>_∗_</sup>|6/6|132|2|
|1100|fresh|0|1102|958.7|843.3|0.880<sup>_∗_</sup>|5/5|110|0|
|1100|fresh|2|1102|948.2|841.0|0.887<sup>_∗_</sup>|5/5|110|0|
|1100|reused|1|1102|951.6|839.5|0.882<sup>_∗_</sup>|5/5|110|0|
|1100|reused|3|1102|952.4|843.3|0.885<sup>_∗_</sup>|5/5|110|0|
|1000|fresh|4|1005|1034.9|915.6|0.885<sup>_∗_</sup>|5/5|110|0|
|1000|reused|5|1005|1049.0|920.9|0.878<sup>_∗_</sup>|5/5|110|0|
|nominal (power-capped)|fresh|6|1469|804.8|748.7|0.930<sup>_∗_</sup>|1/2|110|98|



_Table 33._ X2 gate–up prefill at 1100 MHz (5 rounds). 

|arm /_N_|rounds|median (µs)|min–max|verify|
|---|---|---|---|---|
|_gateup M_=8192|_D-fresh (0)_||||
| auto / auto| 5|843.35|843.14–844.20|PASS|
|cublaslt / auto|5|760.23|756.20–766.06|n/a|
|direct / auto|5|958.54|958.21–958.73|PASS|
|direct / 32|5|958.74|958.23–958.86|PASS|
|direct / 64|5|958.60|958.11–959.02|PASS|
|direct / 128|5|958.96|958.41–959.45|PASS|
|direct / 256|5|981.69|980.86–982.23|PASS|
|staged / auto|5|843.10|842.95–843.32|PASS|
| staged / 32|5|843.25|843.07–843.51|PASS|
| staged / 64|5|854.54|854.07–854.60|PASS|
|staged / 128|5|1009.99|1009.65–1010.70|PASS|
| staged / 256|5|1012.53|1011.47–1012.88|PASS|
|_gateup M_=8192|_D-fresh (2)_||||
| auto / auto| 5|841.10|840.72–841.52|PASS|
|cublaslt / auto|5|735.68|735.62–735.81|n/a|
|direct / auto|5|947.97|946.98–948.53|PASS|
|direct / 32|5|948.17|946.70–949.14|PASS|
|direct / 64|5|948.04|947.52–948.95|PASS|
|direct / 128|5|949.16|947.61–949.50|PASS|
|direct / 256|5|968.36|968.00–969.14|PASS|
|staged / auto|5|841.04|840.68–841.23|PASS|
|staged / 32|5|841.02|840.68–841.31|PASS|
| staged / 64|5|851.81|851.42–851.86|PASS|
| staged / 128|5|1004.78|1004.65–1006.04|PASS|
| staged / 256|5|1006.48|1005.43–1007.69|PASS|
|_gateup M_=8192|_D-reused (1)_||||
|auto / auto|5|839.55|839.44–839.85|PASS|
|cublaslt / auto|5|736.19|736.16–736.22|n/a|
|direct / auto|5|951.80|951.62–952.32|PASS|
|direct / 32|5|951.55|951.36–951.77|PASS|
|direct / 64|5|952.06|951.62–952.19|PASS|
|direct / 128|5|951.37|951.10–951.65|PASS|
|direct / 256|5|976.97|976.64–977.62|PASS|
|staged / auto|5|83945|83941–83955|PASS|
| staged / 32|5|. 839.51|.. 839.21–839.62|PASS|
|staged / 64|5|850.92|850.73–851.03|PASS|
|staged / 128|5|1005.10|1004.92–1006.16|PASS|
| staged / 256|5|1006.92|1006.43–1007.76|PASS|
|_gateup M_=8192|_D-reused (3)_||||
|auto / auto|5|843.25|843.10–843.45|PASS|
|cublaslt / auto|5|746.13|738.24–747.83|n/a|
|direct / auto|5|952.68|951.75–953.02|PASS|
|direct / 32|5|952.45|951.83–952.75|PASS|
|direct / 64|5|952.08|951.62–952.80|PASS|
| direct / 128|5|953.41|952.95–953.69|PASS|
|direct / 256|5|973.91|973.28–974.64|PASS|
|staged / auto|5|843.26|843.13–843.32|PASS|
| staged / 32|5|843.26|843.23–843.35|PASS|
|staged / 64|5|855.29|854.99–855.36|PASS|
|staged / 128|5|1009.46|1008.32–1009.65|PASS|
|staged / 256|5|1010.41|1009.45–1011.13|PASS|

_Table 34._ X2 gate–up prefill at 1000 MHz (5 rounds). 

|arm /_N_|rounds|median (µs)|min–max|verify|
|---|---|---|---|---|
|_gateup M_=8192|_D-fresh (4)_||||
|auto / auto|5|915.43|915.37–915.76|PASS|
|cublaslt / auto|5|811.67|811.03–811.80|n/a|
|direct / auto|5|1034.46|1034.02–1035.47|PASS|
|direct / 32|5|1034.92|1034.39–1035.01|PASS|
|direct / 64|5|1034.80|1033.95–1035.36|PASS|
|direct / 128|5|1035.53|1035.06–1035.94|PASS|
|direct / 256|5|1052.86|1051.35–1053.28|PASS|
|staged / auto|5|915.59|915.22–915.84|PASS|
|staged / 32|5|915.57|915.40–915.91|PASS|
| staged / 64|5|926.29|926.12–926.65|PASS|
|staged / 128|5|1087.88|1086.60–1088.65|PASS|
| staged / 256|5|1088.61|1088.21–1088.88|PASS|
|_gateup M_=8192|_D-reused (5)_||||
|auto / auto|5|920.93|920.48–921.30|PASS|
|cublaslt / auto|5|810.85|810.48–811.60|n/a|
|direct / auto|5|1048.85|1046.80–1051.66|PASS|
|direct / 32|5|1049.03|1047.26–1049.57|PASS|
|direct / 64|5|1048.74|1046.40–1051.00|PASS|
|direct / 128|5|1048.78|1047.24–1050.07|PASS|
|direct / 256|5|1062.97|1062.53–1063.36|PASS|
|staged / auto|5|920.91|919.65–921.20|PASS|
| staged / 32|5|920.92|920.62–921.06|PASS|
| staged / 64|5|930.47|930.10–930.64|PASS|
| staged / 128|5|1095.01|1094.09–1095.39|PASS|
| staged / 256|5|1095.99|1094.97–1096.81|PASS|



_Table 35._ X2 gate–up prefill at the nominal clock (power-capped; rounds retained after the clock rule). 

|arm /_N_|rounds|median (µs)|min–max|verify|
|---|---|---|---|---|
|_gateup M_=8192_D-fresh (6)_|||||
|cublaslt / auto|5|690.71|689.85–691.18|n/a|
|direct / 32|2|804.79|799.77–809.82|PASS|
|staged / 32|1|748.66|748.66–748.66|PASS|
|staged / 256|2|807.47|802.16–812.77|PASS|
|_gateup M_=8192|_D-reused (7)_||||
|auto / auto|1|746.95|746.95–746.95|PASS|
|cublaslt / auto|5|697.70|692.89–698.51|n/a|
|direct / 32|1|802.19|802.19–802.19|PASS|
|staged / 128|1|800.34|800.34–800.34|PASS|



1200 MHz lock, with exact and random known-input checks for every binary and _K_ . Width also changes registers and shared memory, so the study compares complete configurations. It does not isolate a TMEM cause, and it does not measure a production 2-SM or library speedup. The 


_Table 38._ X2 with BF16 inputs, 1200 MHz, o proj cells. 

_Table 36._ X2 CUTLASS-default (EpilogueScheduleAuto) arm on all eight cells, 6 rounds at 1200 MHz. 

|arm /_N_ rounds med|ian (µs)|min–max|verify|
|---|---|---|---|
|_gateup M_=32_D-fresh (2)_ auto / auto 6|31.02|31.00–31.04|PASS|
|_gateup M_=32_D-reused (3)_ auto / auto 6|30.90|30.89–30.92|PASS|
|_gateup M_=8192_D-reused (1)_ auto / auto 6|778.47|778.35–779.48|PASS|
|_oproj M_=32_D-fresh (6)_ auto / auto 6|22.67|22.66–22.69|PASS|
|_oproj M_=32_D-reused (7)_ auto / auto 6|22.69|22.69–22.70|PASS|
|_oproj M_=8192_D-fresh (4)_ auto / auto 6|123.98|123.89–124.08|PASS|
|_oproj M_=8192_D-reused (5)_ auto / auto 6|124.22|124.19–124.25|PASS|



_Table 37._ X2 with BF16 inputs, 1200 MHz, gate–up cells (prefill rows are power-capped: see Table 39). 

|arm /_N_|rounds|median (µs)|min–max|verify|
|---|---|---|---|---|
|_gateup M_=32_D-_|_fresh (4)_||||
|auto / auto |5 |52.38 |52.32–52.46 |PASS |
|cublaslt / auto|5|24.41|24.39–24.42|n/a|
|direct / auto|5|51.34|51.33–51.35|PASS|
|direct / 32 |5 |51.38 |51.34–51.38 |PASS |
|direct / 64|5|51.33|51.33–51.37|PASS|
|direct / 128|5|51.40|51.39–51.44|PASS|
|direct / 256 |5 |51.63 |51.58–51.68 |PASS |
|staged / auto|5|52.36|52.32–52.41|PASS|
|staged / 32|5|52.40|52.34–52.43|PASS|
|staged / 64|5|51.63|51.59–51.66|PASS|
|staged / 128|5|57.65|57.59–57.67|PASS|
|staged / 256|5|57.84|57.80–57.86|PASS|
|_gateup M_=32_D-_|_reused (5)_||||
|auto / auto|5|51.99|51.95–52.05|PASS|
|cublaslt / auto|5|24.50|24.48–24.52|n/a|
|direct / auto|5|51.32|51.31–51.33|PASS|
|direct / 32|5|51.32|51.31–51.33|PASS|
|direct / 64|5|51.31|51.29–51.32|PASS|
|direct / 128|5|51.34|51.32–51.35|PASS|
|direct / 256|5|51.44|51.40–51.44|PASS|
|staged / auto|5|51.97|51.92–52.03|PASS|
|staged / 32|5|51.96|51.93–52.01|PASS|
| staged / 64|5|51.45|51.42–51.46|PASS|
|staged / 128 |5 |57.50 |57.49–57.51 |PASS|
|staged / 256|5|57.58|57.55–57.62|PASS|
|_gateup M_=8192|_D-fresh (0)_||||
|cublaslt / auto|5|744.47|740.57–750.52|n/a|
|staged / 128 |5 |2016.81 |2016.33–2017.09 |PASS |
|staged / 256|5|2026.77|2026.27–2026.81|PASS|
|_gateup M_=8192|_D-reused (1)_||||
|cublaslt / auto|5|712.41|707.68–715.39|n/a|
|direct / auto|3|1656.83|1656.18–1657.49|PASS|
|direct / 32|3|1656.80|1656.44–1658.15|PASS|
|direct / 64|3|1658.21|1655.47–1660.23|PASS|
|direct / 128|2|1655.79|1655.50–1656.09|PASS|
|direct / 256|5|1703.34|1702.24–1703.85|PASS|
|staged / 128|5|2009.87|2009.45–2010.40|PASS|
|staged / 256|5|2019.72|2019.29–2020.06|PASS|



|arm /_N_|rounds|median (µs)|min–max|verify|
|---|---|---|---|
|_oproj M_=32_D-fresh (7)_||||
| auto / auto|5|37.00|36.99–37.01|PASS|
|cublaslt / auto|5|6.91|6.77–7.07|n/a|
|direct / auto|5|35.91|35.89–35.93|PASS|
|direct / 32|5|36.03|36.01–36.05|PASS|
|direct / 64|5|35.90|35.86–35.96|PASS|
|direct / 128|5|36.07|36.06–36.13|PASS|
|direct / 256|5|36.85|36.80–36.86|PASS|
|staged / auto|5|37.01|37.00–37.02|PASS|
|staged / 32|5|37.03|36.99–37.06|PASS|
| staged / 64|5|36.99|36.97–37.00|PASS|
|staged / 128|5|36.90|36.84–36.92|PASS|
|staged / 256|5|37.00|36.99–37.01|PASS|
|_oproj M_=32_D-reused (6)_||||
|auto / auto|5|37.01|37.00–37.02|PASS|
|cublaslt / auto|5|7.16|7.00–7.33|n/a|
|direct / auto|5|34.97|34.96–35.00|PASS|
|direct / 32|5|34.98|34.97–34.99|PASS|
|direct / 64|5|34.98|34.96–34.99|PASS|
|direct / 128|5|34.99|34.98–34.99|PASS|
|direct / 256|5|35.30|35.28–35.31|PASS|
|staged / auto|5|37.00|36.99–37.02|PASS|
|staged / 32|5|36.99|36.99–37.01|PASS|
| staged / 64|5|36.51|36.48–36.54|PASS|
|staged / 128|5|35.63|35.62–35.66|PASS|
| staged / 256|5|36.99|36.98–37.01|PASS|
|_oproj M_=8192_D-fresh (2)_||||
|auto / auto|5|239.21|239.13–239.37|PASS|
|cublaslt / auto|5|103.66 |103.61–103.76 |n/a |
|direct / auto|5|249.14|248.88–249.24|PASS|
|direct / 32|5|248.87|248.75–249.01|PASS|
|direct / 64|5|249.07|249.03–249.16|PASS|
|direct / 128|5|249.43|249.30–249.47|PASS|
|direct / 256|5|250.87|250.67–250.90|PASS|
|staged / auto|5|239.18|239.07–239.23|PASS|
|staged / 32|5|239.26|239.04–239.34|PASS|
|staged / 64|5|240.54|240.25–240.56|PASS|
|staged / 128|5|267.81|267.77–267.91|PASS|
|staged / 256|5|268.23|268.03–268.28|PASS|
|_oproj M_=8192_D-reused (3)_ ||||
|auto / auto|5|240.43|240.27–240.57|PASS|
|cublaslt / auto|5|103.46|103.31–103.52|n/a|
|direct / auto|5|250.69|250.57–250.73|PASS|
|direct / 32|5|250.45|250.38–250.49|PASS|
|direct / 64|5|250.60|250.55–250.66|PASS|
|  direct / 128|5|251.00|250.83–251.04|PASS|
|direct / 256|5|252.41|252.26–252.48|PASS|
|staged / auto|5|240.48|240.45–240.59|PASS|
| staged / 32|5|240.47|240.30–240.54|PASS|
|staged / 64|5|241.76 |241.65–241.89 |PASS |
|staged / 128|5|267.63|267.60–267.71|PASS|
| staged / 256|5|268.17|268.06–268.25|PASS|



records are under raw/review-2026-10-28/ (runs M03 and M04) in the B200 node-10 and node-09 bundles. 

The fastest configuration moves from staged/128 at _K_ =384 to staged/64 at 768 and staged/32 at 1536 (Table 46). At _K_ =384, staged/128 takes about 14% less time than staged/32, so the matched fixed-stage 1-SM default has a regret of 16.7–16.9%. The large benefit of width 128 sits in the staged design, although direct/64 also takes 2.18–2.45% less time than direct/32 at _K_ =768. At the calibration point _K_ =4096, all six configurations lie within the 2% practical tie band declared in advance. Across all configurations, the two nodes’ medians differ by at most 1.4%, paired width 


_Table 39._ X2 with BF16 inputs, gate–up prefill at 1000 MHz (no clock exclusions). 

|arm /_N_|rounds|median (µs)|min–max|verify|
|---|---|---|---|---|
|_gateup M_=8192|_D-fresh (0)_||||
|auto / auto|5|1797.11|1796.85–1797.56|PASS|
|cublaslt / auto|5|811.17|811.07–811.30|n/a|
|direct / auto|5|1917.93|1917.76–1918.34|PASS|
|direct / 32|5|1917.76|1917.49–1918.32|PASS|
|direct / 64|5|1918.21|1917.60–1918.77|PASS|
|direct / 128|5|1917.28|1916.92–1917.52|PASS|
|direct / 256|5|1952.29|1951.99–1952.52|PASS|
|staged / auto|5|1797.16|1796.93–1797.42|PASS|
|staged / 32|5|1797.03|1796.76–1797.36|PASS|
| staged / 64|5|1821.57|1821.19–1821.62|PASS|
|staged / 128|5|2301.26|2300.92–2301.50|PASS|
| staged / 256|5|2312.36|2312.21–2312.74|PASS|
|_gateup M_=8192|_D-reused (1)_||||
|auto / auto|5|1798.89|1798.14–1798.95|PASS|
|cublaslt / auto|5|809.79|809.60–810.26|n/a|
|direct / auto|5|1913.60|1912.35–1915.57|PASS|
|direct / 32|5|1913.16|1912.39–1916.01|PASS|
|direct / 64|5|1914.68|1912.04–1915.54|PASS|
|direct / 128|5|1912.90|1911.55–1914.31|PASS|
|direct / 256|5|1936.63|1935.98–1938.33|PASS|
|staged / auto|5|1798.46|1797.70–1798.68|PASS|
| staged / 32|5|1798.63|1797.87–1799.31|PASS|
|staged / 64|5|1821.50|1821.24–1821.97|PASS|
| staged / 128|5|2308.26|2308.14–2308.68|PASS|
| staged / 256|5|2318.70|2317.99–2319.20|PASS|



ratios by at most 0.004, and full five-round ranges span at most 0.4% of the median. 

Calibration had already contradicted the law’s width sign at _K_ =1024: node-10’s calibration runs measured w128/w32 of 1.050 (direct) and 1.081 (staged) against the law’s 0.99, and the frozen protocol records this before any held-out run. We calibrated at _K ∈{_ 1024 _,_ 4096 _}_ and then froze two selectors that use the TMEM law before timing the held-out _K ∈{_ 384 _,_ 768 _,_ 1536 _}_ : a zero-parameter RULE and a fourparameter MODEL that predicts time. Both make the same choices on the three test sizes and fail the success criterion fixed before testing. To pass, a selector had to beat all three baselines (the matched default, the long- _K_ choice and a twopoint _aK_ + _b_ fit) on at least two of the three held-out _K_ , by at least two percentage points of tie-adjusted regret and with disjoint round ranges. A configuration is in the measured tie set if its round range overlaps that of the fastest configuration or its median is within 2% of the fastest time, and choosing any configuration in this set counts as zero regret. The selectors win at 384, lose at 1536, and differ from the baselines by less than two percentage points at 768. RULE classifies the width effect correctly in one of six held-out cells per node. MODEL’s held-out mean and maximum relative time errors are 5.73 _/_ 14.72% and 5.83 _/_ 15.00% on node-10 and node-09, against 6.83 _/_ 17.29% and 6.90 _/_ 17.43% for the _aK_ + _b_ fit. At the calibration point _K_ =4096, RULE abstains on width and MODEL picks staged/128, whose raw regret of 1.4–1.6% lies within the tie band. Under the declared criterion, the measured TMEM transfer model alone 

_Table 40._ X2 with the 2-SM schedule (FP8), prefill cells at 1200 MHz; <u>gate–up rows partly power-capped.</u> 

|arm /_N_|rounds|median (µs)|min–max|verify|
|---|---|---|---|
|_gateup M_=8192_D-fresh (5)_||||
|auto / auto|5|683.91|683.88–683.95|PASS|
|cublaslt / auto|5|685.23|685.18–685.28|n/a|
|direct / 32|1|692.54|692.54–692.54|PASS|
|direct / 128|1|694.71|694.71–694.71|PASS|
|direct / 256|2|702.85|701.93–703.78|PASS|
|staged / auto|5|683.91|683.91–683.95|PASS|
|staged / 32|5|683.90|683.84–683.95|PASS|
|staged / 64|5|697.83|697.66–697.91|PASS|
|staged / 128|5|739.28|739.08–739.36|PASS|
|staged / 256|5|742.62|742.56–742.86|PASS|
|_gateup M_=8192_D-reused (6)_||||
|cublaslt / auto|5|706.78|702.88–707.38|n/a|
|direct / 64|1|718.79|718.79–718.79|PASS|
|direct / 128|1|716.71|716.71–716.71|PASS|
|staged / auto|1|695.49|695.49–695.49|PASS|
|staged / 32|3|693.88|691.97–695.41|PASS|
|staged / 64|1|709.94|709.94–709.94|PASS|
|staged / 128|5|739.85|739.61–740.01|PASS|
|staged / 256|5|743.46|743.08–743.56|PASS|
|_oproj M_=8192_D-fresh (2)_||||
|auto / auto|5|108.81|108.77–108.84|PASS|
|cublaslt / auto|5|103.70|103.67–103.75|n/a|
|direct / auto|5|111.26|111.07–111.63|PASS|
|direct / 32|5|111.61|111.15–111.80|PASS|
|direct / 64|5|111.57|111.25–111.83|PASS|
|direct / 128|5|111.83|111.67–112.21|PASS|
|direct / 256|5|112.89|112.83–112.93|PASS|
|staged / auto|5|108.79|108.78–109.02|PASS|
|staged / 32|5|108.91|108.76–109.01|PASS|
|staged / 64|5|111.62|110.86–111.92|PASS|
| staged / 128|5|117.94|117.11–118.07|PASS|
| staged / 256|5|119.71|119.09–119.74|PASS|
|_oproj M_=8192_D-reused (3)_||||
|auto / auto|5|108.83|108.77–108.86|PASS|
|cublaslt / auto|5|103.38|103.36–103.49|n/a|
|direct / auto|5|111.07|110.94–111.09|PASS|
|direct / 32|5|111.08|111.00–111.12|PASS|
|direct / 64|5|111.02|110.95–111.06|PASS|
|direct / 128|5|111.06|110.94–111.14|PASS|
|direct / 256|5|112.84|112.79–112.86|PASS|
|staged / auto|5|108.87|108.85–108.89|PASS|
| staged / 32|5|108.86|108.84–108.90|PASS|
|staged / 64|5|112.23|111.81–112.57|PASS|
|staged / 128|5|118.66|118.40–118.74|PASS|
|staged / 256|5|119.98|119.94–120.31|PASS|



therefore does not reliably select the fastest complete-kernel configuration. 

## F BLACKWELL ULTRA: CUDA-CORE AND ISA PROBES

Away from the tensor core, two CUDA-core behaviors stand out (Table 47), and SASS from identical B200/GB300 kernel sources confirms both. First, FP16 CUDA-core throughput on both Blackwell parts is _≈_ FP32, against 2 _×_ on H100. The FP16 kernel already emits packed HFMA2, which issues at _∼_ 0.51 _×_ the FFMA rate, so the halved issue rate cancels the doubled work per instruction. The compiler does not scalarize the code; the limit is in the hardware. Second, GB300 cuts CUDA-core FP64 throughput _∼_ 32 _×_ (127.0 _→_ 4.00 flop/clk/SM). Its FP64 kernel emits the same loop as 


_Table 41._ X2 with the 2-SM schedule (FP8), gate–up prefill at 1000 MHz (no clock exclusions). 

|arm /_N_|rounds|median (µs)|min–max|verify|
|---|---|---|---|---|
|_gateup M_=8192|_D-fresh (0)_||||
|auto / auto|5|817.09|817.08–817.15|PASS|
|cublaslt / auto|5|811.17|811.13–811.28|n/a|
|direct / auto|5|819.45|819.44–819.74|PASS|
|direct / 32|5|819.49|819.43–819.58|PASS|
|direct / 64|5|819.50|819.47–819.56|PASS|
|direct / 128|5|819.65|819.59–819.72|PASS|
|direct / 256|5|823.35|823.20–823.55|PASS|
|staged / auto|5|817.13|817.05–817.21|PASS|
|staged / 32|5|817.15|817.10–817.19|PASS|
|staged / 64|5|832.81|832.68–833.00|PASS|
|staged / 128|5|884.85|884.66–885.22|PASS|
| staged / 256|5|889.28|888.70–889.78|PASS|
|_gateup M_=8192|_D-reused (1)_||||
|auto / auto|5|816.27|816.10–816.93|PASS|
|cublaslt / auto|5|809.98|809.85–810.01|n/a|
|direct / auto|5|819.62|819.42–819.81|PASS|
|direct / 32|5|819.66|819.61–819.71|PASS|
|direct / 64|5|819.63|819.55–819.85|PASS|
|direct / 128|5|820.10|819.90–820.21|PASS|
|direct / 256|5|825.38|824.98–825.51|PASS|
|staged / auto|5|816.36|816.35–816.86|PASS|
| staged / 32|5|816.49|816.25–816.70|PASS|
| staged / 64|5|832.16|831.97–832.33|PASS|
| staged / 128|5|885.74|885.47–885.83|PASS|
| staged / 256|5|890.43|890.38–890.56|PASS|



the FP32 kernel, with DFMA in place of FFMA, yet sustains only _∼_ 2 DFMA/SM/clk. That places FP64 in the consumerstyle 1:64 FP64:FP32 architectural class (measured _∼_ 1:60 against this part’s FP32 rate), while B200 keeps the datacenter 1:2 ( _∼_ 64/SM/clk). Since code generation is the same, the reduction lies in the FP64 execution units. FP64 latency also lengthens _∼_ 6.5 _×_ (10.2 _→_ 67.0 cyc), consistent with a narrow, deeply pipelined path. B200 retains near-H100 full-rate FP64. The standalone B300 (sm 103, no Grace) shows the same cut: 4.00 flop/clk/SM at 66.4-cyc latency, matching GB300 to _<_ 1%. The FP64 cut therefore belongs to the sm 103 die and does not depend on the Grace pairing. This is the largest microarchitectural difference between the two parts. It is consistent with a rebalancing away from datacenter FP64, in which the tensor rate scales with SM count and clock while CUDA-core FP64 is heavily reduced. 

The special-function unit shows a second rebalancing, in the opposite direction. GB300 doubles ex2.approx.f32 throughput to 32.0 op/clk/SM, against 16.0 on B200. The standalone B300 (sm 103, no Grace) reproduces the doubling at 32.0 (31.97 measured), which ties it to the sm 103 die regardless of host. Every other transcendental (lg2, rsqrt, sin, cos) is unchanged at 16, and rcp stays at _∼_ 14.7 on every part (Tables 47 and 52). Because the softmax exponential in attention lowers to ex2, this doubledexp path is a measured hardware change that bears directly on Blackwell Ultra’s advertised 2 _×_ attention throughput. The reducing TMEM load (Section B) is a second such change. How much the two contribute to complete attention kernels depends on the kernel and the workload. The uplift 

_Table 42._ X2 with NVFP4 inputs (tile 128 _×_ 128 _×_ 256), 1200 MHz, gate–up cells; the cuBLASLt rows are the FP8 library kernel. 

|arm /_N_|rounds|median (µs)|min–max|verify|
|---|---|---|---|
|_gateup M_=32_D-fresh (2)_||||
|auto / auto|5|34.99|34.98–35.02|PASS|
|cublaslt / auto|5|24.26|24.26–24.27|n/a|
|direct / auto|5|33.61|33.55–33.65|PASS|
|direct / 32|5|33.62|33.59–33.72|PASS|
|direct / 64|5|33.63|33.55–33.63|PASS|
|direct / 128|5|33.78|33.74–33.84|PASS|
|staged / auto|5|34.99|34.98–35.00|PASS|
|staged / 32|5|35.01|35.00–35.02|PASS|
|staged / 64|5|34.97|34.97–34.99|PASS|
|staged / 128|5|34.98|34.97–34.99|PASS|
|_gateup M_=32_D-reused (3)_||||
|auto / auto|5|31.93|31.90–31.95|PASS|
|cublaslt / auto|5|23.49|23.43–23.51|n/a|
|direct / auto|5|31.91|31.90–31.91|PASS|
|direct / 32|5|31.92|31.90–31.92|PASS|
|direct / 64|5|31.91|31.89–31.92|PASS|
|direct / 128|5|31.90|31.89–31.91|PASS|
|staged / auto|5|31.92|31.92–31.94|PASS|
|staged / 32|5|31.91|31.91–31.92|PASS|
|staged / 64|5|31.80|31.75–31.84|PASS|
|staged / 128|5|31.89|31.88–31.91|PASS|
|_gateup M_=8192_D-fresh (0)_||||
|auto / auto|5|604.92|604.85–605.21|PASS|
|cublaslt / auto|5|747.94|745.17–753.83|n/a|
|direct / auto|5|660.88|660.84–661.17|PASS|
|direct / 32|5|663.02|662.81–663.24|PASS|
|direct / 64|5|661.28|660.65–661.34|PASS|
|direct / 128|5|660.36|660.25–660.38|PASS|
|staged / auto|5|604.88|604.82–604.95|PASS|
| staged / 32|5|604.95|604.74–605.00|PASS|
|staged / 64|5|603.08|603.06–603.12|PASS|
|staged / 128|5|608.16|608.11–608.18|PASS|
|_gateup M_=8192_D-reused (1)_||||
|auto / auto|5|604.40|604.25–604.48|PASS|
|cublaslt / auto|5|713.61|711.43–717.21|n/a|
|direct / auto|5|658.46|658.15–658.78|PASS|
|direct / 32|5|660.48|659.99–660.73|PASS|
|direct / 64|5|658.52|658.46–659.05|PASS|
|direct / 128|5|657.04|657.00–657.32|PASS|
|staged / auto|5|604.39|604.36–604.61|PASS|
| staged / 32|5|604.41|604.26–604.47|PASS|
|staged / 64|5|602.55|602.40–602.59|PASS|
|staged / 128|5|607.39|607.28–607.47|PASS|



is confined to one SFU op and does not extend to the tensor core or to the SFU as a whole. NVIDIA’s Rubin material quotes exponential throughput doubled again (2 _×_ FP32, 4 _×_ BF16/FP16 over Blackwell) (NVIDIA, 2026d). Rubin is thus the second consecutive generation to invest in the attention-softmax path, consistent with the product-balance reading (Section I). 

### Finding (Die-specific)

GB300 (Blackwell Ultra) changes several instruction rates relative to B200. Its measured per-SM tensor-core throughput matches B200 at every shared shape. The added _K_ =96 dense-FP4 shape gives 1.33 _×_ per SM per clock in the 1-SM probe (Section J.2) and 1.50 _×_ in the later 2-SM check (Section K). It drops the INT8 tcgen05 path and full-rate FP64, so FP64-dependent code that runs on B200 is sharply slower on GB300. 

_Table 43._ X2 with NVFP4 inputs, 1200 MHz, o proj cells. 

|arm /_N_|rounds|median (µs)|min–max|verify|
|---|---|---|---|
|_oproj M_=32_D-fresh (6)_||||
|auto / auto|5|12.44|12.42–12.45|PASS|
|cublaslt / auto|5|6.71|6.54–6.90|n/a|
|direct / auto|5|12.43|12.41–12.44|PASS|
|direct / 32|5|12.43|12.41–12.43|PASS|
|direct / 64|5|12.42|12.40–12.43|PASS|
|direct / 128|5|12.42|12.41–12.43|PASS|
|staged / auto|5|12.44|12.42–12.44|PASS|
|staged / 32|5|12.46|12.44–12.46|PASS|
|staged / 64|5|12.44|12.42–12.44|PASS|
|staged / 128|5|12.43|12.42–12.44|PASS|
|_oproj M_=32_D-reused (7)_||||
|auto / auto|5|12.45|12.44–12.46|PASS|
|cublaslt / auto|5|7.11|7.03–7.53|n/a|
|direct / auto|5|12.43|12.43–12.43|PASS|
|direct / 32|5|12.43|12.43–12.44|PASS|
|direct / 64|5|12.43|12.43–12.44|PASS|
|direct / 128|5|12.44|12.43–12.45|PASS|
|staged / auto|5|12.45|12.44–12.46|PASS|
|staged / 32|5|12.44|12.44–12.45|PASS|
|staged / 64|5|12.44|12.43–12.46|PASS|
|staged / 128|5|12.45|12.44–12.45|PASS|
|_oproj M_=8192_D-fresh (4)_||||
|auto / auto|5|95.85|95.79–95.89|PASS|
|cublaslt / auto|5|103.92|103.89–104.73|n/a|
|direct / auto|5|102.78|102.69–102.82|PASS|
|direct / 32|5|102.69|102.56–102.76|PASS|
|direct / 64|5|102.67|102.65–102.78|PASS|
|direct / 128|5|102.87|102.81–102.92|PASS|
|staged / auto|5|95.86|95.80–95.91|PASS|
|staged / 32|5|95.81|95.78–95.85|PASS|
|staged / 64|5|97.78|97.70–97.81|PASS|
|staged / 128|5|98.85|98.80–98.92|PASS|
|_oproj M_=8192_D-reused (5)_||||
|auto / auto|5|95.23|95.17–95.27|PASS|
|cublaslt / auto|5|104.84|104.81–104.97|n/a|
|direct / auto|5|101.06|101.02–101.09|PASS|
|direct / 32|5|101.01|100.99–101.05|PASS|
|direct / 64|5|101.03|101.02–101.13|PASS|
|direct / 128|5|101.25|101.17–101.32|PASS|
|staged / auto|5|95.23|95.22–95.30|PASS|
| staged / 32|5|95.27|95.16–95.37|PASS|
|staged / 64|5|97.16|96.95–97.21|PASS|
|staged / 128|5|98.41|98.37–98.42|PASS|



It adds two attention accelerators: doubled ex2 throughput and tcgen05.ld.red, a fused max-reducing Tensor-Memory load whose per-lane max is the online-softmax row-max. All four traits appear on both sm 103 parts, with or without Grace, and on neither sm 100 part (B200 on x86, GB200 on Grace). The 2 _×_ 2 die _×_ host design therefore ties them to the sm 103a die (Tables 13, 47 and 53). 

## G HOPPER-ERA UNITS ON BLACKWELL: TMA, DSM, DPX

Blackwell retains the Hopper-era asynchronous-copy (TMA), thread-block-cluster (DSM), and dynamicprogramming (DPX) units. We re-evaluate them across the family to check continuity and flag tuning-relevant differences. Their behavior is family-wide, and Tables 49 to 51 give the per-part values. None of the three is the focus of this paper, but each still matters for kernel tuning. 

### G.1 Tensor Memory Accelerator (TMA)

The Tensor Memory Accelerator, introduced in Hopper for asynchronous bulk tensor copies, persists in Blackwell. We re-evaluate it on sm 100 with a uniform-access latency probe and throughput kernels over 1D/2D/3D copies (Table 49). Two observations carry over from Hopper. First, copy dimensionality dominates achieved throughput. The 2D path peaks at _∼_ 6.73TBs<sup>_−_1</sup> , the 3D path at _∼_ 2.32TBs<sup>_−_1</sup> , and the 1D path at only _∼_ 0.81TBs<sup>_−_1</sup> , so tile-shape selection remains a first-order tuning knob. Second, the uniform-access latency ( _∼_ 461 cycles) sits above the L2 hit latency. This is consistent with TMA operating as an independent asynchronous engine rather than as a low-latency load path. 

### G.2 Distributed Shared Memory (DSM)

Blackwell retains thread-block clusters and distributed shared memory, which lets an SM directly access peer SMs’ shared memory within a cluster. We measure SM-to-SM latency (one-to-all) and throughput (pair, ring, broadcast) on sm 100 (Table 50). Accessing an SM’s own shared memory costs _∼_ 38 cycles, and reaching a peer SM in the same cluster costs _∼_ 207–236 cycles. That is roughly a 6 _×_ increase, but it is still far below a global round trip through L2/DRAM, which is the purpose of DSM. Throughput reaches _∼_ 4.67TBs<sup>_−_1</sup> for pair and ring patterns at cluster size 2 and falls as the cluster grows. Broadcast is lower ( _∼_ 3.2TBs<sup>_−_1</sup> ) due to contention at the source. This matches the Hopper observation that DSM performance depends on the access pattern and the cluster size. 

### G.3 DPX Instructions

DPX instructions accelerate dynamic-programming primitives on 16- and 32-bit integers: fused add–max/min and three-way max, with optional ReLU (Table 51). Latency falls into two tiers by operation complexity. Two-operand compares (vibmax, vimax.relu) complete in _∼_ 2 cycles, while fused add–max/min and three-way operations (viaddmax, viaddmin, vimax3) take _∼_ 4 cycles. On B200 we observe no latency difference between the 16bit (s16x2) and 32-bit (s32) forms, and no extra cost for the ReLU variants. Aggregate throughput (right columns of Table 51; all SMs, global-memory operands, 2 _×_ SM blocks) mirrors the latency tiers. Two-operand compares sustain _∼_ 10.1k inst/cycle, and fused or three-way ops _∼_ 9.0–9.2k. GB300 keeps the same ordering at higher absolute rates ( _∼_ 10.5k vs _∼_ 9.5k), in line with its larger SM count. (These probes are driven at 2 _×_ the SM count so that they scale with 


_Table 44._ X2 FP8 1-SM on GB300 (sm 103a, node-13), 1400 MHz, six rounds per cell, no clock exclusions; columns as Table 2. cuBLASLt not measured on this tray. 

| site | M / D | N=32 direct (µs) | N=32 staged (µs) | staged/direct at N=32 | CUTLASS default direct N=64 | CUTLASS default staged N=32 | direct width span N=32..128 / 256 | cuBLASLt vs default |
|---|---|---|---|---|---|---|---|---|
|gate–up|32 / fresh|26.7|26.9|1.007<sup>_∗_</sup>|26.7|26.9|1.000 / 1.002|–|
|gate–up|32 / reused|26.7|26.9|1.007<sup>_∗_</sup>|26.7|26.9|1.000 / 1.003|–|
|gate–up|8192 / fresh|716.6|640.3|0.894<sup>_∗_</sup>|716.5|640.0|1.001 / 1.019|–|
|gate–up|8192 / reused|724.8|641.3|0.885<sup>_∗_</sup>|724.7|641.4|1.001 / 1.021|–|
|o proj|32 / fresh|18.5|19.3|1.039<sup>_∗_</sup>|18.5|19.3|1.002 / 1.001|–|
|o proj|32 / reused|18.5|18.6|1.001<sup>_∗_</sup>|18.5|18.6|1.000 / 1.000|–|
|o proj|8192 / fresh|113.0|102.7|0.909<sup>_∗_</sup>|113.2|102.9|1.001 / 1.016|–|
|o proj|8192 / reused|113.2|102.7|0.907<sup>_∗_</sup>|113.4|102.7|1.004 / 1.016|–|



_Table 45._ X2 NVFP4 on GB300 (sm 103a, node-13), 1400 MHz, five rounds per cell, no clock exclusions; the NVFP4 arm has no _N_ =256 build. <u>Columns as Table 2.</u> 

| site | M / D | N=32 direct (µs) | N=32 staged (µs) | staged/direct at N=32 | CUTLASS default direct N=64 | CUTLASS default staged N=32 | direct width span N=32..128 / 256 | cuBLASLt vs default |
|---|---|---|---|---|---|---|---|---|
|gate–up|32 / fresh|23.6|23.7|1.001<sup>_∗_</sup>|23.6|23.7|1.000 / –|–|
|gate–up|32 / reused|23.3|23.7|1.015<sup>_∗_</sup>|23.2|23.7|1.009 / –|–|
|gate–up|8192 / fresh|537.0|474.5|0.884<sup>_∗_</sup>|536.6|474.5|1.001 / –|–|
|gate–up|8192 / reused|544.9|477.0|0.875<sup>_∗_</sup>|544.0|477.0|1.003 / –|–|
|o proj|32 / fresh|10.3|10.4|1.002 |10.3|10.4|1.000 / –|–|
|o proj|32 / reused|10.3|10.4|1.004<sup>_∗_</sup>|10.3|10.3|1.001 / –|–|
|o proj|8192 / fresh|86.1|80.4|0.934<sup>_∗_</sup>|86.1|80.4|1.000 / –|–|
|o proj|8192 / reused|85.3|80.3|0.942<sup>_∗_</sup>|85.3|80.4|1.003 / –|–|



_Table 46._ Replicated synthetic short- _K_ boundary and frozen held-out decisions, node-10 / node-09. “Best” is the minimum median before practical-tie adjustment; both nodes choose the listed configuration. Width ratios are medians of paired per-round ratios relative to staged/32; full round ranges are _≤_ 0.4% of the median. Regret is 100[ _T_ (choice) _/T_ (best) _−_ 1] before tie adjustment, with _T_ the median of the five round values. RULE and MODEL share the three held-out choices.<sup>_c_</sup> marks calibration: its timing ratios are shown but excluded from held-out regret columns. The long- _K_ baseline matches the default here. 

|_K_|best (both nodes)|staged w64/w32|staged w128/w32|RULE/MODELregret %|default %|_aK_+_b_%|
|---|---|---|---|---|---|---|
|384|staged/128|0.901 / 0.901|0.856 / 0.857|0.0 / 0.0|16.9 / 16.7|16.9 / 16.7|
|768|staged/64|0.971 / 0.968|1.003 / 1.002|3.3 / 3.5|2.9 / 3.3|2.9 / 3.3|
|1024<sup>_c_</sup>|staged/32|1.031 / 1.032|1.080 / 1.079|–|–|–|
|1536|staged/32|1.015 / 1.017|1.034 / 1.037|3.4 / 3.7|0.0 / 0.0|0.0 / 0.0|
|4096<sup>_c_</sup>|staged/32|1.011 / 1.009|1.016 / 1.014|–|–|–|



_Table 47._ CUDA-core (non-tensor) throughput (flop/clk/SM) and instruction latency (cycles) across the family. FP16 _≈_ FP32 on both Blackwell parts (packed HFMA2, SASS-verified). GB300 (Blackwell Ultra) cuts CUDA-core FP64 by _∼_ 32 _×_ , while B200 keeps near-H100 FP64. GB200 (also sm 100) shows that the cut is Ultra-specific: it retains the 1:2 FP64 rate (127.0 flop/clk/SM) and the 16 op/clk/SM ex2. The FP64 cut and the doubled ex2.approx.f32 (attention-softmax path) are therefore GB300/sm 103 traits. The standalone B300 (sm 103, no Grace) reproduces the FP64 cut (4.00 flop/clk/SM, 66.4-cyc latency), the doubled ex2 (32.0 op/clk/SM), and FP16 _≈_ FP32, so all three are die traits, independent of the Grace host. FP16 row: the B200 cell uses the hardened four-independent-chain probe; the earlier single-dependent-chain variant was latency-bound and read _∼_ 6% low. All four Blackwell parts have been re-measured with the hardened probe (251–252 on sm 100, 249–251 on sm 103). The _italicized_ H100 cell is the pre-fix probe value, and no re-measurement window is planned. 

|Metric|H100|**B200 **|**GB200**|**B300 **|**GB300**|
|---|---|---|---|---|---|
|FP32 throughput (flop/clk/SM)|248.3|**246.6**|**246.1 **|**246.6**|**238.5**|
|FP16 throughput (flop/clk/SM)|_417.3_|**252.0**|**251.6 **|**251.0**|**248.9**|
|FP64 throughput (flop/clk/SM)|126.2|**127.0**|**127.0**|**4.00**|**4.00**|
|SFUex2throughput (op/clk/SM)|—|**16.0**|**16.0**|**32.0**|**32.0**|
|FP32 latency (cyc)|4.07|**8.49**|**8.78**|—|**8.99**|
|FP64 latency (cyc)|8.04|**10.22**|**10.45**|**66.4**|**66.96**|




_Table 48._ Attention forward throughput on the B200 reference (BF16, causal, 32 query heads, batch 4), in TFLOPS across sequence length _×_ head dim, for cuDNN (PyTorch SDPA) and FlashAttention-4 (Dao-AILab, 2025a) (CuTeDSL). Per-part grids are in the artifact. Family-wide, the two kernels track each other at _d≤_ 128 for sequences of 2k and longer, but not at 1,024 tokens ( _d_ =64: 396 vs 299). MHA/GQA/MQA agree to _∼_ 5%, and cuDNN collapses at _d_ =256. FA4 lifts that ceiling at long sequences wherever it ran (B200 _∼_ 3.3 _×_ , GB200 _∼_ 3.6 _×_ , B300 _∼_ 1.7 _×_ ; not installed on GB300). At 1,024 tokens and _d_ =256, however, FA4 is the slower kernel (174 vs 293). The cuDNN peak as a fraction of each part’s own GEMM peak varies by part (65 _/_ 72 _/_ 66 _/_ 82% on B200/GB200/B300/GB300). The companion serving study finds this spread library-confounded and not a die effect. FA4 installs natively on x86 and aarch64. 

||head|dim (cuDNN /|FA4)|
|---|---|---|---|
|Seq len|64|128|256|
|1,024|396 / 299|672 / 600|293 / 174|
|4,096|779 / 719|1225 / 1215|375 /**600**|
|16,384|922 / 896|1357 /**1435**|399 /**1092**|
|65,536|874 / 843|1306 / 1301|405 /**1315**|



the chip. An earlier fixed block count under-drove them by _∼_ 11–15%.) 

### Finding (Family-wide)

The Hopper-era units keep their tuning-relevant behavior on Blackwell. Copy shape still dominates TMA throughput, peer-SM access over DSM stays far cheaper than a global round trip, and DPX latency depends on operation complexity but not on operand width. 

### G.4 Additional microarchitectural coverage

For completeness, we characterize several further Blackwell features that lie outside the paper’s tensor-core and memory focus (Table 53). The _special-function unit_ (MUFU) issues the transcendental approximations at a measured _∼_ 16 op/clk/SM (issue throughput from a long independent-issue chain; one per bank, matching the FMA-quarter SFU width). Its dependent-chain latency, measured separately for each opcode family, is _∼_ 39–41 cycles for ex2/lg2/rcp/rsqrt and _∼_ 23 for sin/cos. This path is on the critical loop of LLM kernels: ex2 backs FlashAttention softmax ( _e_<sup>_x_</sup> =ex2( _x_ log2 _e_ )), and sin/cos back RoPE. 

We measure all six approx.f32 ops across the family (Table 52). On every part, rcp is the one op below the 16-lane peak ( _∼_ 14.7 op/clk/SM). On the Blackwell-Ultra (sm 103) parts B300/GB300, the ex2 rate doubles to 32 op/clk/SM while lg2/rsqrt/sin/cos hold at 16. This ex2-specific uplift on the attention-softmax path is the effect seen in Table 47 and analyzed in Section F. 

_Atomics_ show the expected contention structure. Scattered global atomicAdd peaks at _∼_ 1077 G-atomics/s, but a single contended address serializes to 49 G/s (int). Contended float collapses much further, to 0.65 G/s under the same all-lanes-one-address pattern, consistent with a serialized floating-point retry path. Shared-memory int atomics show no contention penalty (hardware aggregation). These results are a concrete warning for reduction and histogram kernels. The hardware _warp reduction_ redux.sync (add/min/max measured separately) costs 18 (min/max) to 44 (add) cycles, against 145 for the standard five-step shfl-xor tree over a warp that it replaces. The 3–8 _×_ gain is worth taking in block-reduction epilogues. _Persisting L2_ : Blackwell can set aside up to 79 of the 126.5 MB L2 (cudaAccess PolicyWindow). In a controlled hot/cold-reuse benchmark (hardened full-256-MiB cold-stream variant, _N_ =8), marking a reused 64 MB region as persisting keeps it resident against a competing 256 MB stream. The resulting throughput gain is 1.09 _×_ , identical on all four parts. The gain is specific to this benchmark; an earlier 1.26 figure predated the probe hardening. Persisting L2 therefore modestly improves cache retention in this benchmark. 

On the _TMA_ egress and cluster paths, tile stores reach 8.0 TB/s (against 6.73 TB/s for 2D tile loads), and async reduction-stores reach 6.4 TB/s, on par with the plain-load rate. The convolution-oriented im2col load runs at 3.89 TB/s, a _∼_ 40% gather penalty relative to tiled loads. GB200 reproduces the penalty (4.06 vs 6.92 TB/s, _∼_ 41%); an earlier 8.9 figure predated the cold-walk probe fix and was inflated by L2 row reuse. Multicast delivers one global tile to a whole CTA cluster and cuts HBM-read traffic by the cluster size (8 _×_ at cluster 8) for the same shared-memory fill. It acts as a bandwidth multiplier for cluster-broadcast operands and complements the DSM results (Section G). 

At the system level, fifth-generation _NVLink_ sustains _∼_ 779 GB/s per direction (1.55 TB/s bidirectional) GPU-to-GPU. The rate is uniform across pairs (a flat NVSwitch fabric) and is _∼_ 3.7 _×_ the Grace–C2C link (Section H). The host link on the x86 parts is _PCIe_ Gen5. Pinned transfers reach _∼_ 52/53 (B200) and _∼_ 56/57 GB/s (B300) H2D/D2H, _∼_ 2–5 _×_ the pageable rate, which is the standard staging penalty. On the Grace parts (GB200/GB300), the same cudaMemcpy host path traverses coherent NVLink-C2C instead of a discrete PCIe link. The pinned _≈_ pageable rates show this, since pinning barely helps a coherent link. The on-package Grace–C2C path (Section H) replaces PCIe entirely and runs at roughly 2–4 _×_ the x86 parts’ Gen5 host-link rates (Table 54). 

Two multi-GPU communication layers round out the interconnect picture, one per programming model. _NCCL_ collectives, which carry tensor-parallel traffic, reach an all-reduce bus bandwidth of _∼_ 718 GB/s at 1 GiB across all eight GPUs. That is _∼_ 92% of the point-to-point NVLink bandwidth, so 


_Table 49._ Tensor Memory Accelerator (TMA) across the family. All cells are measured with the current hardened probes (2026-07: a wider block sweep, which raised the 1D/2D peaks). Throughput is the peak across the transfer-size sweep, and copy dimensionality dominates efficiency. GB200/GB300 track B200. The standalone B300 node’s dimensioned-copy probes abort in cuTensorMapEncodeTiled (invalid argument, marked —) under both CUDA 13.0 and 13.1. The same probes pass on Grace-hosted sm 103 under 13.0 (the Table 53 caption details the support matrix), so GB300 covers the sm 103 die. Uniform-access latency: all cells come from the icache-clean probe (unroll 1); fully unrolling the timed chase added _∼_ 20 cycles of instruction-fetch contamination on B200. The probe’s cross-node/GPU spread is _∼±_ 2%, so single-digit-cycle cross-part deltas are noise. 

|Metric|**B200**|**GB200**|**B300**|**GB300**|
|---|---|---|---|---|
|Uniform-access latency (cyc)|461.1|482.9|489.5|484.0|
|1D copy throughput (TB/s)|**0.81**|**0.85**|—|**0.85**|
|2D copy throughput (TB/s)|**6.73**|**6.92**|—|**6.82**|
|3D copy throughput (TB/s)|**2.32**|**2.49**|—|**2.50**|



_Table 50._ Distributed shared memory (DSM) across the family. Latency is SM _→_ SM within a cluster (remote range over a size-4 cluster). Throughput is the peak at cluster size 2 and falls as the cluster grows. Own-SM latency and peak DSM bandwidth are stable across the generation, and bandwidth tracks SM count _×_ clock. 

|Metric|**B200**|**GB200**|**B300**|**GB300**|
|---|---|---|---|---|
|Latency, own SM (cyc)|38|32|38|32|
|Latency, remote SM in cluster (cyc)|207–236|207–226|227–235|213–226|
|Throughput, pair (TB/s)|4.67|5.01|4.81|5.05|
|Throughput, ring (TB/s)|4.67|5.02|4.81|5.05|
|Throughput, broadcast (TB/s)|3.20|3.32|3.21|3.41|



_Table 51._ DPX latency and aggregate throughput across the family (representative 32-bit ops; 16-bit s16x2 forms are within a few percent). Latency splits into two tiers by operation complexity, independent of width and of chip: two-operand compares take _∼_ 2 cyc, and fused add–max/min and three-way ops take _∼_ 4 cyc. Aggregate throughput (global-memory operands, 2 _×_ SM blocks) mirrors those tiers. Throughput tracks SM count _×_ clock: GB200 and both sm 103 parts lead B200 at an unchanged per-SM rate. 

||Latency|Th|roughput|(inst/cy|c)|
|---|---|---|---|---|---|
|Instruction (representative)|(cyc)|**B200**|**GB200**|**B300**|**GB300**|
|vibmax s32|2.0|10120|10462|10271|10473|
|vimax s32.relu|2.0|10104|10417|10287|10479|
|viaddmax s32|4.0|8983|9440|9355|9525|
|viaddmin s32|4.0|9158|9533|9369|9539|
|vimax3 s32|4.0|9128|9538|9364|9539|



this collective uses most of the measured point-to-point NVLink bandwidth. The largest messages climb further, to _∼_ 812 GB/s at the 8–32 GiB knee. All-gather and reduce-scatter sustain _∼_ 619/643 GB/s at the same 1 GiB point (671/694 at 32 GiB), and small messages are latency-bound. NCCL’s default tuner picks NVLS only where it wins. Forcing NCCL ALGO=NVLS on B200 matches the default on allreduce (814 vs 812) but degrades all-gather/reduce-scatter (461/582 vs 671/694). On the 8-GPU B300, NVLS wins all-reduce outright (843 vs Ring 691, +22%), and on the 4-GPU Grace parts it wins nothing. This pattern is consistent with the in-switch reduction’s advantage growing with ring length. _NVSHMEM_ exposes the complementary GPUinitiated, one-sided model on which MoE expert-parallel dispatch (e.g. DeepEP) and transfer libraries such as NIXL build. A ring put saturates a single NVLink at _∼_ 760 GB/s, and an eight-way all-to-all dispatch sustains _∼_ 441 GB/s 

per-PE egress. A GPU-issued small put+quiet completes in _∼_ 1.9 _µ_ s. This fine-grained, kernel-issued latency suits latency-sensitive expert routing, where a host-launched collective would stall the SM. 

Underneath both sits the NVLink-SHARP _NVLS multicast_ primitive. With a multicast object (cuMulticast) bound across all eight GPUs, multimem.ld r educe (in-switch all-reduce) and multimem.st (broadcast) sustain _∼_ 725 and _∼_ 718 GB/s aggregate. These rates match the NCCL all-reduce bus bandwidth above, which is built on this same hardware in-network reduction. The primitive also works at rack scale. On the GB200 NVL72 rack, a single multicast object bound across nodes asymptotes at _∼_ 746 GB/s aggregate by 68 GPUs, within 3% of its 8-rank value (Figure 13). Forcing NCCL’s algorithm choice shows the NVLS advantage over software Ring growing from +21% at 8 GPUs to +33% at 68 (Figure 14). The same rack also shows 


_Table 52._ Special-function unit (MUFU) approx.f32 throughput and latency across the family. Most ops issue at 16 op/clk/SM (a quarter-warp per clock), and rcp is the only op below peak ( _∼_ 14.7) on every part. On the Ultra (sm 103) parts B300/GB300, the ex2 rate doubles to 32 while lg2/rsqrt/sin/cos stay at 16. This ex2-specific uplift backs the attention-softmax path (exp=ex2( _x_ log2 _e_ )) and matches the SFU row of Table 47. On sm 103 the rcp/rsqrt latencies are _∼_ 1 cyc higher and the ex2/lg2 chain _∼_ 1 cyc lower (39.1 _→_ 38.1). (By construction, ex2 and lg2 share one combined dependent-chain latency.) 

|approx.f32op|**B200**|**GB200**|**B300**|**GB300**|
|---|---|---|---|---|
|_Throughput (op/cl_|_k/SM)_||||
|ex2|16.0|16.0|**32.0**|**32.0**|
|lg2|16.0|16.0|16.0|16.0|
|rcp|14.7|14.6|14.8|14.8|
|rsqrt|16.0|16.0|16.0|16.0|
|sin|16.0|16.0|16.0|16.0|
|cos|16.0|16.0|16.0|16.0|
|_Latency (clk/op)_|||||
|ex2/lg2|39.1|39.1|38.1|38.1|
|rcp|41.1|41.2|42.2|42.2|
|rsqrt|39.1|39.2|40.2|40.2|
|sin|23.0|23.0|24.0|24.0|
|cos|23.0|23.0|24.0|24.0|



what the NVLink domain is worth against the node-crossing alternative. With the ComputeDomain removed, the identical 8-GPU/2-node collectives ride InfiniBand at its own 4-rail line rate and lose 2.5–8 _×_ per op (Figure 10, Figure 9). Figure 12 shows the residual AG/A2A rank-count plateaus. 

On the standalone B200’s InfiniBand fabric (Section H, Figure 11), SHARP in-network reduction is real but bounded, and it is easy to mismeasure. Under NCCL’s default tuner, our two-node probe allocates a SHARP tree (genuine sharp j ob i d/quota grants) yet leaves traffic on Ring (378.9 vs. 377–384 GB/s). The offload engages only when CollNet is explicitly selected, as in the imported 64-node sweeps of Figure 11 (546–606 GB/s on 32 GiB all-reduce). Even when engaged, it does not help all-gather ( _∼_ 330 vs. Ring’s _∼_ 380), which has no reduction step to offload. The same cluster’s operational logs record a 9–13% regression on an FSDP-heavy 70B training run under the SHARP environment (SHARP-on 1412 vs ring-only 1557–1614 TFLOP/s/GPU across the series’ two controls). Training emits small fp32 and gather/scatter-shaped messages, which the tuner never routes to CollNet. NVSHMEM’s GPUinitiated IBGDA transport likewise performs on par with the default proxy-thread IBRC path for the expert-parallel dispatch pattern (196.3 vs. 192.8 GB/s put bandwidth; allto-all identical). 

At the library tier, _DeepEP_ , the standard MoE expert-parallel dispatch/combine library, is itself built on NVSHMEM. Its legacy path runs on B200 at _∼_ 490/383 GB/s 

dispatch/combine for the DeepSeek-V3 MoE shape (4096 tokens, hidden 7168, top-8, 256 experts; all correctness cases pass). This tracks the raw all-to-all primitive it rides on. Its optimized V2 (“elastic”) backend uses counted-write dispatch/combine kernels. These require the fabric PTX gated on CUDA _≥_ 13.3 together with NVIDIA’s NCCL-EP source release (ncclCommProperties/GIN device APIs). Both are absent in our pinned CUDA-13.1 environment. On a CUDA-13.3 B200 node, V2 raises dispatch/combine to _∼_ 740/725 GB/s ( _∼_ 1.5 _×_ /1.9 _×_ over legacy, _∼_ 2.1 _×_ on format-matched FP8 dispatch), which matches DeepEP’s published SM100 peak. The full 144-mode sweep ran without error. V2 thus roughly doubles per-format dispatch and lifts the library tier to the NVLS/NCCL ceiling of Table 58. We report V2 on B200 only, because its CUDA13.3 and NVLink-fabric (IMEX) prerequisites leave cross-chip V2 as future work. Table 58 summarizes the full transport _→_ runtime _→_ library layering. 

The hardware _Decompression Engine_ (exposed via cuMemBatchDecompressAsync) supports DEFLATE, Snappy, and LZ4. It decompresses DEFLATE at _∼_ 101 GB/s of decompressed output, fully offloaded from the SMs. The test decompresses a 256 MiB batch of a semi-repetitive, _∼_ 3–4 _×_ -compressible corpus into a device-resident, HWdecompress-capable memory pool (cudaMemPoolCreate UsageHwDecompress). 

We also benchmarked _Cluster Launch Control_ (clusterlaunchcontrol.try cancel) against fixedgrid and manual grid-stride baselines under uniform and skewed (heavy-tail) work. The grid is oversubscribed to 3 _×_ the resident-block capacity so that cancellations actually occur. The probe prints its steal count (4 _,_ 736 of 7 _,_ 104 logical blocks stolen per run on B200). It rejects a run with zero steals, because a grid that fits into residency silently reduces the CLC schedule to the fixed grid. An earlier revision of this probe had that defect. With real cancellations, the hardware steal path has a cost on compute-bound blocks. Stolen work executes in the canceling CTA instead of where the scheduler would place a fresh block. CLC runs _∼_ 1.3 _×_ slower than the plain grid on uniform work and 1.5–1.9 _×_ slower under heavy skew, while manual gridstride stealing pays a global-atomic contention cost (4.1 _×_ on uniform). All three other parts reproduce both ratios (1.3 _×_ uniform, 1.8–1.9 _×_ skewed) with the same two-thirds steal fraction (4 _,_ 864 of 7 _,_ 296 on the 152-SM Grace parts). The behavior is therefore family-wide, across both dies and both hosts. For compute-bound blocks, the plain-grid hardware scheduler is already the best placement engine. These compute-bound tests favor the plain grid; possible benefits for other workloads or launch-limited waves require separate measurement. These are scope-limited coverage points; scripts and raw data are in the artifact. 


_Table 53._ Additional microarchitectural coverage across the family: SFU, atomics, register-file operand bandwidth, TMA egress and cluster/convolution modes, interconnect, and the decompression engine; analysis in Appendix G. Columns are grouped by die (sm 100: B200/GB200; sm 103: B300/GB300). The sm 103 ex2 doubling and tcgen05.ld.red addition mirror its INT8 drop (Table 13, Section F). **—** = probe did not run there. The B300 TMA-variant and decompression dashes come from an x86-host driver-API quirk. The cuTensorMapEncodeTiled / cuMemBatchDecompressAsync calls fail on x86 sm 103 under CUDA 13.0 and 13.1 but pass on Grace sm 103 under 13.0 and on sm 100 under both. GB300 therefore covers the die. NVSHMEM was not built on GB300.<sup>§</sup> The Grace parts’ cudaMemcpy host path is coherent NVLink-C2C instead of PCIe (pinned _≈_ pageable; Table 54); the x86 parts show the true PCIe Gen5 signature.<sup>†</sup> 8 GPUs (B200/B300) vs 4 (GB200/GB300); busbw is not directly comparable.<sup>‡</sup> Extended collectives at 32 GiB, default algorithm (same GPU-count caveat). 

|Feature|Metric|B200|GB200|B300|GB300|
|---|---|---|---|---|---|
|SFUex2|throughput (op/clk/SM)|16|16|**32**|**32**|
|SFU (ex2;sin)|latency (cyc)|39/23|39/23|38/24|38/24|
|Atomics (globalint)|scatter/same (G/s)|1077/49|1175/47|1106/49|1246/50|
|Atomics (globalf32)|scatter/same (G/s)|1077/0.65|1179/0.64|1108/0.66|1247/0.67|
|Warp reduce|redux/shfl (cyc)|18–44/145|18–44/145|18–44/145|18–44/145|
|Persisting L2|hot-reuse (_×_)|**1.09**|**1.09**|**1.09**|**1.09**|
|Register file (FFMA)|operand BW (B/clk/SM)|1982|1988|1990|1988|
|TMEM copy (cp)|smem_→_TMEM (TB/s)|17.7|19.1|18.3|19.2|
|TMEMld.red(max)|lat; BW vs plainld|_unsup._|_unsup._|+2_._0**c;**_−_9%|+2_._0**c;**_−_9%|
|TMA load (2D tile)|BW (TB/s)|**6.73**|**6.92**|—|**6.82**|
|TMA store (2D tile)|BW (TB/s)|8.0|8.3|—|8.5|
|TMA reduce-store (add)|BW (TB/s)|6.4|6.6|—|6.8|
|TMA im2col load|BW (TB/s)|**3.89**|**4.06**|—|**4.16**|
|TMA multicast|read amp. (clstr 8)|8_×_|8_×_|—|8_×_|
|NVLink-5 P2P|uni/bidir (GB/s)|779/1551 |780/1551 |779/1550 |780/1552 |
|PCIe host (pinned)|H2D/D2H;bidir (GB/s)|**55/57;98**|211/193;342<sup>§</sup> |56/57;98|126/124;223<sup>§</sup> |
|PCIe host (pageable) |H2D/D2H (GB/s)|**13/17**|**191/192**<sup>§</sup>|**12/9**|**136/138**<sup>§</sup>|
|NCCL all-reduce<sup>†</sup> |busbw @1 GiB (GB/s)|718|638|735|654|
|NCCL AG/RS/A2A<sup>‡</sup> |busbw @32 GiB (GB/s)|671/694/664|648/664/616|675/696/651|652/678/622|
|NCCL bcast/reduce<sup>‡</sup>|busbw @32 GiB (GB/s)|687/705|654/686|679/697|685/699|
|NVSHMEM|put BW; lat (_µ_s)|760; 1.9|761; 2.1|759; 2.2|—|
|NVLS<sup>†</sup>|ld reduce/bcast (GB/s)|725/718|702/717|586/601|699/718|
|Decompression Engine|DEFLATE (GB/s)|101|100|—|104|



## H PLATFORM INTEGRATION: GRACE-C2C, NVLINK, GPUDIRECT

Half of the Blackwell family is Grace-hosted: GB200 and GB300 replace the x86 host and its PCIe link with a Grace CPU over coherent NVLink-C2C. This section asks what that host integration changes. The evidence throughout is the matched same-die contrast: B200 vs. GB200 on the sm 100 die and B300 vs. GB300 on sm 103. We call a pattern host-related when it appears on both Grace systems and neither x86 system; the configurations are not otherwise identical. The section covers three host-side behaviors: the coherent C2C path itself, what that path is worth end-to-end in beyond-HBM serving, and the host’s I/O topology. On the C2C path, the GPU dereferences Grace LPDDR5X directly with a per-socket NUMA gradient. The cudaMemcpy host path shows pinned _≈_ pageable, unlike the PCIe signature on the x86 parts (Table 53). The I/O topology covers GPUDirect RDMA and storage and, on the GB200 NVL72 platform, the rack-scale NVLink domain. Die-attributed behaviors are covered with their subsystems (Sections B and F); Section 5 consolidates the attribution. 



_Figure 8._ Grace _↔_ Blackwell coherent C2C copy bandwidth on GB300 by NUMA distance (cudaMemcpy; kernel-streaming agrees at 211/194 vs 126/122 GB/s read/write). The GPU’s local Grace socket sustains _∼_ 1.7 _×_ the far socket’s bandwidth. GPU _→_ Grace load latency shows the same gradient. The randomized cold-line probe puts it at 2.2 _×_ (local) / 3.0 _×_ (remote) relative to its own same-probe HBM reference on GB300 (2.4 _×_ /3.5 _×_ on GB200; Table 54). Local C2C read ( _∼_ 211 GB/s) is _∼_ 4 _×_ a PCIe-Gen5 host link but only _∼_ 3% of local HBM (7.0 TB/s). 


_Table 54._ Grace _↔_ Blackwell coherent NVLink-C2C on both Grace-hosted parts: the GPU dereferences Grace LPDDR5X directly via ATS; _local_ = the GPU’s own Grace socket, _remote_ = the far socket. Latency ratios use the randomized cold-line probe (the cold-line rows). Every row of that probe pays DRAM plus address translation identically. Its on-package HBM reference (372/369 ns) therefore sits above Table 3’s warmed asymptote by the per-hop translation cost, and the C2C/HBM ratios are like-for-like. The managed Grace-resident row is measured under rapid back-to-back cudaMallocManaged; Section H analyzes it, including the sm 103-only 211 _→_ 91 collapse. 

| Probe | GB200 local | GB200 remote | GB300 local | GB300 remote |
|---|---|---|---|---|
|cudaMemcpyH2D / D2H (GB/s)|**211 / 194**|125 / 124|**211 / 194**|126 / 124|
|cudaMemcpybidirectional (GB/s)|**342**|222|**342**|221|
|Kernel stream read / write (GB/s)|**211 / 194**|126 / 122|**211 / 194**|126 / 122|
|Load latency, seq. probe (ns)|**666**|1029|**516**|879|
|Load latency, seq. probe (cycles)|**1374**|2123|**1068**|1820|
|Load latency, cold-line probe (ns)|**903**|1286|**809**|1110|
|same-probe HBM ref. (ns / ratio)|372 (2.4× / 3.5×)|—|369 (2.2× / 3.0×)|—|
|Managed cold migrate CPU_→_GPU (GB/s)|**7.4**|—|**8.3**|—|
|Managed Grace-resident read (GB/s)|**211**|—|**91**|—|



### H.1 Grace ↔ Blackwell NVLink-C2C

GB300 joins a Grace CPU (Neoverse-V2, dual LPDDR5X NUMA nodes) to Blackwell over coherent NVLink-C2C; the GPU dereferences pageable Grace memory directly via ATS. Table 54 characterizes this path and Figure 8 plots the bandwidth by NUMA distance. Local-socket copy bandwidth reaches 211/194 GB/s H2D/D2H ( _∼_ 4 _×_ a PCIe-Gen5 host link) with a 342 GB/s bidirectional peak. GPU _→_ Grace load latency is 516 ns local / 879 ns remote (sequential probe). An on-package HBM reference, measured by the same randomized cold-line pointer-chase, takes 372 ns on GB200. That probe pays address translation on every hop, so all rows compare like-for-like. Against this reference, C2C costs 2.4 _×_ (local) / 3.5 _×_ (remote) the HBM latency. Unlike our L2 probe (Section 5), C2C shows a clear near/far NUMA signal: the local socket has _∼_ 1.7 _×_ the remote’s bandwidth and _∼_ 0.6 _×_ its latency. A second Grace-Blackwell node, GB200 (sm 100), reproduces the gradient (local 666 / remote 1029 ns, identical 211 _/_ 194 GB/s copy BW; Table 54). The C2C behavior therefore holds on both the sm 100 and the sm 103 Grace part. The one divergence is the managed (cudaMallocManaged) Grace-resident read. Under rapid back-to-back allocation, GB300 drops from 211 to 91 GB/s, whereas GB200 holds the full 211 GB/s under the identical protocol. This slowdown is therefore not shared by both Grace systems under the tested protocol. However, no x86 platform exposes the same coherent host-memory path, and driver and firmware differ by platform. We therefore report a slowdown specific to the tested GB300 platform, with unresolved hardware or software causes (Section 5). 

### Finding (Host-specific)

On Grace-Blackwell parts, coherent NVLink-C2C gives the GPU direct access to Grace LPDDR5X at 

_∼_ 211 GB/s ( _∼_ 4 _×_ PCIe-Gen5) with a clean per-socket NUMA gradient. NUMA placement therefore needs to be measured when the working set exceeds HBM capacity. 

We also probed whether LLM serving exercises this link. At 8B we could not put it on the path: LLAMA-3.1-8B batch-1 decode was flat across socket and nominal offload budget ( _∼_ 3.53 ms/tok, _±_ 0.3%; --cpu-offload-gb 0–15). The model fitting in HBM does not explain this flatness. vLLM 0.24.0’s UVA offloader is budget-driven and pins the first _N_ GiB of decoder-layer parameters in host memory regardless of HBM headroom. A 15 GiB budget actually streamed over C2C would cost _≥_ 66 ms/tok at 211 GB/s. Those runs were logged at WARNING level and record neither offloaded bytes nor GPU-resident weight memory. Weight residency is therefore unverified, and we treat the 8B result as an inconclusive null. The beyond-HBM analysis rests instead on the MoE runs, where the engine log confirms the spill ( _Total CPU offloaded parameters: 200.24 GiB_ ; _Model loading took 213.17 GiB_ GPU-resident against a _∼_ 413 GiB model). 

We force the beyond-HBM regime with a _∼_ 413 GiB MXFP8 MoE (Minimax-M3) on one GB300. The offload budget (--cpu-offload-gb) must then place _∼_ 200 GiB on Grace (verified: 213 GiB GPU-resident _≪_ model size), which puts C2C on the critical path. Batch-1 decode runs at _∼_ 161 ms/tok, _∼_ 45 _×_ the HBM-resident 8B rate. This cross-model comparison does not isolate the C2C cost; the same-model control is described below. Table 55 sweeps this regime over batch size and Grace-socket placement. The near/far gradient appears end-to-end, and its size depends on concurrency. At batch 1, decode is latency-bound and the remote hop barely registers (1.10 _×_ ). As concurrency rises, decode becomes bandwidth-bound on the C2C stream. 


The _∼_ 200 GiB spill is a pool, and a decode step reads only part of it. vLLM 0.24.0’s offloader pins decoder layers in index order until the budget is met, so roughly the first 28 of the 57 MoE layers live on Grace. Only the experts routed in those layers cross the link in each step. We have not measured that traffic. An expected-value estimate rests on stated assumptions: uniform, independent top-4 routing over 128 experts, layer-ordered offload, no routing correlation or expert caching, and _∼_ 60 MB per MXFP8 expert (pool _/_ (28 _·_ 128)). It gives 128 [1 _−_ (1 _−_ 4 _/_ 128)<sup>_B_</sup> ] _≈_ 4 _/_ 15 _/_ 29 distinct experts per layer at batch _B_ =1 _/_ 4 _/_ 8, i.e. _∼_ 7 _/_ 26 _/_ 48 GB per decode step ( _∼_ 30 _/_ 120 _/_ 230 ms at 211 GB/s). The architecture comes from the public MiniMax-M3 config (60 layers, 128 routed experts, top-4, one shared expert); the served checkpoint is a private MXFP8 snapshot of the same architecture. 

The measurement is consistent with routed C2C traffic growing with batch. Pinning the pool to the remote Grace socket costs 1.10 _×_ at batch 1 but 1.84 _×_ and 1.82 _×_ at batch 4 and 8. At batch 8 it cuts total-token (in+out) throughput from 71.7 to 39.5 tok/s. The agreement is only qualitative. Under a same-bytes model,

$$T_{\mathrm{far}}/T_{\mathrm{near}}=(T_{0}+D/126)/(T_{0}+D/211)\leq 1.675$$

for any socket-independent _T_ 0 _≥_ 0, yet the measured ratio exceeds that bound. The per-step increment from batch 1 to 4 is also 5.8 _×_ larger on the far socket (+178 vs +31 ms/step; 2.7 _×_ on GB200), where the same model bounds it by the link ratio. The far socket therefore costs more than its streaming or load-latency constant predicts. Candidate mechanisms include latency-bound expert gathers, address-translation misses, and the host process (scheduler, eager launches) being pinned to the far socket by --cpunodebind; we do not separate them here. GB200 (sm 100) reproduces the same shape (1.19 _× /_ 1.71 _× /_ 1.73 _×_ at batch 1 _/_ 4 _/_ 8) despite forcing a larger 269 GiB spill (budget 265) onto its smaller 184 GiB HBM part. This is consistent with a Grace-C2C placement effect shared across the family rather than an sm 103 quirk. GB200’s 1.71–1.73 _×_ also sits at or above its 211 _/_ 125 = 1.69 streaming bound. 

The same-model HBM-resident (zero-C2C) control gives a counterintuitive result. Serving the full 413 GiB model HBM-resident across two GPUs (TP=2, 207 GiB each, nothing on Grace) yields a batch-1 whole-generation-call time of 10.96 s for the in128/out64 workload. That is _∼_ 13% slower than the single-GPU local-Grace-spill case (9.72 s) and on par with remote spill (11.14 s). At low batch, spill-on-one-GPU is no slower than shard-on-two. Under the routing assumptions above, MoE sparsity bounds the expected per-token bytes streamed from Grace to _∼_ 7 GB ( _∼_ 30 ms at 211 GB/s). The link can hide this behind the _∼_ 32 GB/token HBM weight read and attention, while TP=2 pays an unamortized per-layer sync. This is a deployment-configuration comparison. As it removes C2C, it swaps in 

TP=2 communication and different per-GPU kernel shapes, so it bounds the deployment trade-off but does not isolate the spill cost. Both tested batch-1 deployments take about 150–170 ms/token, but they differ in GPU count as well as weight placement. The internally controlled C2C signal is the near/far gradient above, and we do not report an absolute “spill tax.” 

Three scoping notes apply. First, a pure TP=1 HBM control cannot exist, because the model exceeds one 277 GiB GPU. The control therefore compares the two ways a beyond-HBM model can actually be served, spill-on-one-GPU and shard-on-two. Higher batch, where TP amortizes, may shift the balance. Second, the async vllm serve path crashes on this VL-MoE under 0.24.0, so these are offline bench latency points: one wall time per full in128/out64 generate call, with no TTFT/TPOT. Third, periodic engine statistics isolate pure-decode step times only where a logging window contains no prefill. On GB200, the decode-only near/far ratio is 1.71 _×_ /1.73 _×_ at batch 4/8, matching the whole-run ratio. Prefill, which touches essentially every offloaded expert, plus per-iteration overhead accounts for _∼_ 3–8 s of each 17–51 s iteration. GB300’s near-socket logs contain no prefill-free window, so its split cannot be recovered from the existing logs. 

### Finding (Host-specific)

Once a model exceeds HBM capacity, placing it on the cross-socket Grace costs _∼_ 1.1–1.2 _×_ at batch 1 and _∼_ 1.7–1.8 _×_ under concurrent requests, on both GB300 and GB200. The concurrent penalty exceeds the purestreaming bound 211 _/_ 126, and its mechanism is open (CPU and memory affinity were not separated). At batch 1, local-Grace spill on one GPU takes 0.89 _×_ the wall time of TP=2 HBM residency. This compares two deployment configurations and does not isolate the cost of C2C. 

### H.2 Rack-scale NVLink: one flat domain to 68 GPUs

Beyond one node, GB200’s NVL72 rack couples up to 72 GPUs into a single NVLink domain through NVSwitch. On a 17-node rack (68 GPUs; one host faulted) we sweep NCCL collectives from 4 to 68 GPUs at 32 GiB (Figure 9). All-reduce bus bandwidth climbs 681 _→_ 933 GB/s and holds through 68 GPUs, matching the rack-acceptance baseline. The same runs’ algorithm bandwidth, however, is flat (454–488 GB/s, _<_ 7% ripple), so the climb is the 2( _n−_ 1) _/n_ accounting factor. The NVSwitch in-switch (NVLS) reduction is scale-invariant across the rack, and node boundaries are invisible in the curve: the rack behaves as one flat domain. The in-switch primitive itself is rack-scale. A single multimem multicast object sustains _∼_ 746 GB/s aggregate at 68 GPUs, essentially flat from its 8-rank, two-tray value of 727 GB/s (Figure 13). NVLS’s advantage over software Ring also grows with scale, from +21% at 8 GPUs to +33% at 68 (Figure 14). 


_Table 55._ Grace-C2C beyond-HBM serving: a _∼_ 413 GiB MXFP8 MoE (Minimax-M3) on a single GPU, with _∼_ 200 GiB of expert weights (the first _∼_ 28 of 57 MoE layers) resident on Grace LPDDR5X. Each decode step streams only the experts routed in those layers over C2C (expected _∼_ 7 _/_ 26 _/_ 48 GB at batch 1/4/8 under uniform independent top-4 routing; an unmeasured estimate). Pinning the spill to the remote vs local Grace socket isolates the near/far C2C cost. Only the penalty ratio is comparable across parts (GB300 offloads 200 GiB of a 277 GiB part; GB200 269 GiB, budget 265, of 184 GiB). tok/s is whole-run total-token (input+output) throughput = bs _·_ (128+64) _/_ latency, where latency is one full offline generate call including the 128-token prefill. It is neither output-token throughput nor a pure-decode rate, and the penalty column is a whole-run latency ratio. Runs use vLLM 0.24.0 offline, in128/out64, TP= 1, enforce-eager. GB200 uses soft (--preferred) socket affinity (89–94% on-target), so its penalty is a mild lower bound. The TP= 2 HBM-resident control and its scoping are analyzed in Section H. 

| | GB300 (sm 103, offload 200 GiB) | | | GB200 (sm 100, offload 269 GiB) | | |
|---|---|---|---|---|---|---|
| Batch | Local total tok/s | Remote total tok/s | Penalty | Local total tok/s | Remote total tok/s | Penalty |
|1|18.7|17.0|1_._10_×_|16.8|14.1|1_._19_×_|
|4|62.9|34.1|1_._84_×_|43.8|25.6|1_._71_×_|
|8|**71.7**|**39.5**|**1**_._**82**_×_|**51.8**|**29.9**|**1**_._**73**_×_|






_Figure 9._ NVL72 rack-scale all-reduce on GB200 (17-node rack, 32 GiB messages). _Top:_ bus bandwidth climbs 681 _→_ 933 GB/s and holds to 68 GPUs, matching the rack-acceptance baseline (dashed). Gather/scatter/all-to-all stay ring-bound ( _∼_ 620–707 GB/s, shown to 64 ranks); Figure 12 covers the 68-rank AG/A2A droop. _Bottom:_ the same runs’ algorithm bandwidth is flat (454–488, _<_ 7% ripple). Since busbw = algbw _×_ 2( _n−_ 1) _/n_ , the climb is the accounting factor, and the NVSwitch in-switch reduction is scale-invariant across the rack. 68 GPUs = 17 of 18 nodes (one host fault); per-op ladder in Table 58. 

A controlled ablation isolates what the fabric is worth. We rerun the identical 8-GPU/2-node job with the ComputeDomain removed, so cross-node traffic rides the 4-rail InfiniBand instead of NVLink. This costs 2.5 _×_ (all-reduce) to 8.0 _×_ (all-to-all), with the IB side at its own line rate (Figure 10). The gap is the fabric together with the algorithms it enables; the all-gather/reduce-scatter differences mix fabric and software effects. The standalone x86 B200 is the natural-experiment complement to this same-rack ablation. The part has no multi-node NVLink hardware, so on a plain two-node 16-GPU cluster InfiniBand is the only cross-node transport. All-reduce degrades gracefully (617–703 GB/s bus bandwidth against 812+ intra-node); hierarchical rings keep most traffic on NVSwitch. All-to-all, in contrast, collapses to a flat _∼_ 87 GB/s ceiling from the first cross-node hop. Imported operational sweeps from the same cluster’s earlier 64-node deployment extend these measurements to 512 GPUs (Figure 11; provenance in Table 9). Software Ring is flat at _∼_ 389 GB/s from 2 through 64 nodes, and the NVLink-side NVLS/NVLSTree algorithms collapse to Ring level beyond 2 nodes. With the fabric’s SHARP daemon enabled, in-network SHARP reduction (CollNet) lifts all-reduce to 546–606 GB/s (+40–56% over Ring at _≥_ 4 nodes). That is still a third below the single-node in-switch figure. The NVL72 flat domain is thus a GB-part capability. 



_Figure 10._ NVLink vs InfiniBand, controlled (GB200, 8 GPUs across 2 nodes, 32 GiB). The nodes and binary are the same and only the ComputeDomain is removed, so cross-node traffic rides the IB fabric. The NVLink advantage is 2.5 _×_ (all-reduce) to 8.0 _×_ (all-to-all). The IB side is properly configured: all-reduce and all-to-all run at the 4-rail line rate (algbw _≈_ 193 of 200 GB/s; allto-all _∼_ 97% of wire), and SHARP/QP tuning shows no all-reduce headroom. The headline gaps are therefore the fabric difference. The all-gather/reduce-scatter legs run a hierarchical schedule below wire, so their 3.5–3.6 _×_ is part fabric, part software. 





_Figure 11._ The family counter-example to Figure 9: all-reduce scale-out on a standalone x86 B200 cluster (32 GiB messages, 8 GPUs/node, NDR-400 InfiniBand), where no multi-node NVLink domain exists. NVLink-side algorithms (NVLS/NVLSTree) collapse to Ring level beyond 2 nodes, and software Ring is flat at _∼_ 389 GB/s from 2 through 64 nodes. In-network SHARP reduction (CollNet, best of Direct/Chain per point) lifts the ceiling to 546–606 GB/s (+40–56% over Ring at _≥_ 4 nodes). It still sits 28–35% below the single-node in-switch figure and 1.5–1.7 _×_ below the NVL72 rack (dashed). Data are imported from the same cluster’s May-2026 64-node operational sweeps (NCCL 2.28.9, 12 IB rails; Table 9). Our own two-node runs reproduce the 2-node points (Ring 384 vs 388; default 703 vs NVLSTree 720, on 8 of the original 12 rails). 

None of the tested InfiniBand configurations recovers that rack-wide bandwidth, including in-network reduction. 

One caveat remains. At 11–14- and 17-node counts, the gather/scatter-family ops (all-gather, all-to-all) drop onto discrete lower-bandwidth plateaus, while all-reduce is immune. Channel-layout comparisons do not support ring topology as the cause; protocol or chunk tuning at specific rank counts remains a possible explanation. We leave this question open and report the data in Figure 12. Imported acceptance sweeps across six racks of the same deployment (2–3 runs each; Table 9) bound rack-to-rack variance. The 72GPU NVLS all-reduce spans 918.7–927.6 GB/s at 32 GiB (a 1.0% spread, _<_ 0.2% run-to-run), and 64-GPU Qwen-2.572B training throughput spans 708.7–735.0 TFLOP/s/GPU (3.7%). The flat domain of Figure 9 therefore holds across racks of the product. 

### Finding (Platform-specific (NVL72))

NVL72 behaves as one NVLink domain from 4 to 68 GPUs: in-switch all-reduce holds 926–933 GB/s bus bandwidth at rack scale, and removing the NVLink domain costs 2.5–8 _×_ per collective. For tensor/expert-parallel placement inside a rack, node boundaries cause no bandwidth cliff; gather/scatter collectives, however, show a rank-count-sensitive tuning droop worth checking at deployment sizes. 

_Table 56._ GPUDirect RDMA placement matrix: two B200 nodes over one 400 Gb/s NDR InfiniBand rail (RDMA write, single QP, 8 MiB, perftest). GPU memory is registered via dma-buf because the Blackwell driver no longer ships nvidia peermem. An H100 control shows the retirement is free (peermem _≈_ dma-buf within 0.06%). Requester-side placement, aggregate scaling, and the Grace-host contrast are analyzed in Section H. 

|RDMA write (src_→_dst)|Gb/s|% of 400G|
|---|---|---|
|host_→_host|371.9|93.0|
|**GPU**_→_**GPU**(dma-buf)|**390.8**|**97.7**|
|GPU_→_host|390.8|97.7|
|host_→_GPU|372.0|93.0|
|GPU_↔_GPU bidirectional|769.0|96.1 of 2_×_|
|GPU_→_GPU, cross-socket rail|239.5|59.9|
|8 rails concurrent (per rail / sum)|390.8 / 3126|97.7|



_Table 57._ GPUDirect Storage vs. the host-bounce path (Storage _→_ CPU _→_ GPU), node-local 4 _×_ PCIe Gen5 NVMe RAID-0 _→_ B200 HBM, 16 threads. GDS wins on small-block random reads, the KV-cache-tiering region, by a fixed _∼_ 6 µs/op saving (QD1: 124 vs 130 µs), while bulk streaming favors staging through host DRAM. Every GDS row is kernel-verified against nvidia-fs IO counters. On this deployment, cuFile silently degrades to the bounce path at five independent layers, including a missing udev daemon, missing per-member RAID udev properties, and an ext4 journal-mode mount-table check that a default mount can never pass. The benchmark tool still labels the run GPUD, so GDS numbers taken without kernel-level verification may measure the bounce path. 

|Access (GiB/s)|GDS|bounce|∆GDS|
|---|---|---|---|
|rand read 64 KiB|**9.72**|8.54|+13_._9%|
|rand read 256 KiB|**23.97**|22.10|+8_._4%|
|rand read 1 MiB|**37.03**|35.81|+3_._4%|
|rand read 4 MiB|39.21|**43.60**|_−_10_._1%|
|seq read 16 MiB|37.83|**45.31**|_−_16_._5%|
|seq write 16 MiB|20.26|**21.74**|_−_6_._8%|
|rand read 1 MiB, far-socket GPU|29.98|—|_−_19% vs. loc.|



### H.3 Feeding HBM directly: GPUDirect RDMA and storage

Every collective above rides NIC _→_ HBM DMA implicitly, and serving systems increasingly also tier KV-cache state to NVMe. We attribute both data paths explicitly at the verbs and cuFile level on the two-node B200 system (Tables 56 and 57). Two platform facts frame the results. First, the Blackwell driver builds we measured (580.x, the open-kernel-module line Blackwell mandates) do not provide nvidia peermem. The legacy peer-direct registration path is absent, and dma-buf registration (ibv r eg d mabuf mr) is the only path. The absence is a matter of driver packaging: an open-kernel-module H100 driver (575.x) still ships nvidia-peermem.ko. That platform provides the control the claim needs. A peermem-vs-dma-buf A/B 


on the same H100 node, with both paths coexisting, is performance-identical: RDMA-write D2D _−_ 0.06%, bidirectional _−_ 0.05%, 8-rail aggregate _−_ 0.01%. In the measured driver packages, retiring peermem costs nothing measurable. dma-buf is also sufficient in absolute terms. A single default-tuned QP moves 390.8 Gb/s of GPU memory over a 400G NDR rail (97.7% of line rate), above the same test on host memory (372 Gb/s). All eight rails sustain that rate concurrently (3.13 Tb/s, _∼_ 391 GB/s NIC _→_ HBM into one node) with zero cross-rail contention. This is the verbs-level ceiling under the NCCL bus bandwidths of the previous subsection. The requester-side memory sets the rate (both GPU-source placements win). Small messages pay +1.1 µs to target GPU memory, and from 64 KiB up GPU memory is faster than host memory. Rail affinity is the one thing the deployment must get right: pairing a GPU with the far socket’s rail costs 39%. 

The same probe on the Grace-hosted GB300 attributes all of these behaviors to the host. There, GPUDirect tops out at _∼_ 402 Gb/s, half the node’s 800 Gb/s XDR rail. The NIC hangs off a PCIe Gen5 _×_ 16 host link under the Grace root complex, and that link is the limiter. Every NIC sits at SYS distance from every GPU (no GPU-local rail exists). The requester-side GPU-memory advantage therefore vanishes (GPU-source 402.6 _≈_ host-source 401.9 Gb/s), and the cross-socket rail penalty collapses to _−_ 2.8% (vs _−_ 39% on B200) because every path already crosses the root complex. Four rails aggregate 1.64 Tb/s. The x86 platform’s rail-affinity rules and GPU-source asymmetry are thus properties of its PCIe topology; on Grace the binding constraint moves to the NIC’s host link width. 

Second, on the storage side, GPUDirect Storage benefits the small-block random-read regime relevant to KV-cache tiering. This finding is scoped to the evaluated storage stack (RAID, filesystem, queue depth, and nvidia-fs versions per Table 57). Small-block random reads gain 8–14% bandwidth and 8–12% latency from a fixed _∼_ 6 µs/op saving, with zero host-DRAM staging. Bulk streaming instead favors the bounce path by up to 20%. Staging pipelines NVMe DMA and PCIe H2D independently, whereas direct P2P serializes through the root complex. KV-tiering engines should therefore pick the path per block size and shard KV files NUMA-locally; cross-socket GDS costs 19%, the storage counterpart of the rail-affinity result. The storage probe also exposed a methodological hazard. cuFile degrades to the bounce path silently at five independent deployment layers, while the tool still reports a GPUDirect transfer type. We therefore gate every GDS number on kernel-side nvidia-fs IO counters. Published GDS results without such verification may measure the bounce path. 




_Figure 12._ The all-gather/all-to-all droop is quantized. Across 11–17 nodes both ops occupy three discrete plateaus (healthy/mild/deep, shaded), and adjacent pairs match (11 _≈_ 12, 13 _≈_ 14), which rules out a number-theoretic (prime-rank) explanation. Channel-layout diagnosis exonerates the topology: the deep and healthy points build identical 32-channel minimal-hop rings. That leaves NCCL’s per-rank-count protocol/chunk tuning as the open question. All-reduce (NVLS) is immune at every point (936 GB/s even at 12 nodes). 



_Figure 13._ Raw multimem.ld r educe on a single multicast object bound across the whole communicator, GB200 NVL72 rack. Aggregate in-switch reduction bandwidth saturates at _∼_ 746 GB/s and is near-flat from 8 ranks (727 GB/s, already two trays at 4 GPUs/node) onward. Crossing trays costs nothing, and the level matches the single-node B200 NVLS-primitive figure (725 GB/s, Table 58). NCCL-NVLS exceeds this single-object rate (926 GB/s at 68 ranks, Figure 9) through channel parallelism over multiple multicast objects. 

### Finding (Host-specific)

On the measured Blackwell 580.x driver packages, dma-buf is the only GPUDirect registration path, and an H100 control shows that it matches the legacy nvidia peermem path within 0.06%. GPUDirect Storage helps in the small-block random-read regime of KV-cache tiering and loses on bulk streaming. The GPU-source advantage and the cross-socket penalty are host properties: on the Grace-hosted part, the NIC’s PCIe Gen5 _×_ 16 host link caps GPUDirect at half the 800G rail, and both effects are much smaller. 




_Figure 14._ NCCL algorithm comparison on the GB200 NVL72 rack (all-reduce busbw at 32 GiB, forced NCCL ALGO). Ring is scale-invariant at its wire bound (696 _≈_ 695 GB/s at both scales), and Tree never wins inside an NVLink domain. NVLS, the default’s choice, widens its lead over Ring from +21% (8 GPUs) to +33% (68 GPUs, annotated) as the in-switch reduction advantage grows with scale. NVLSTree is unforceable on all-reduce/all-gather/reduce-scatter in NCCL 2.29.2 (ncclInvalidUsage) and is skipped by design. 

_Table 58._ Multi-GPU communication ladder on B200 (8 GPUs, measured in this work), with one representative operation per layer. DeepEP has two: its legacy NVSHMEM-only path and the optimized V2 counted-dispatch backend (CUDA _≥_ 13.3). The layers stack bottom-up. The NCCL and NVSHMEM runtimes ride the NVLink transport, NVLS is the in-switch reduce/broadcast beneath one-shot collectives, and DeepEP is the MoE library on top. Full per-primitive figures are in Table 53, and the rack-scale <u>(4</u> _→_ 68 GPU) behavior of the NCCL/NVLS layers is in Figure 9. 

|Layer (primitive)|Representative op|B200|
|---|---|---|
|NVLink-5 P2P (transport)|bidir copy|1551 GB/s|
|NVLS (in-switch)|multimemall-reduce|725 GB/s|
|NCCL (collective)|all-reduce busbw, 1 GiB|718 GB/s|
|NVSHMEM (one-sided)|all-to-all dispatch|441 GB/s|
|DeepEP (MoE library)|dispatch (legacy)|490 GB/s|
|DeepEP V2 (counted)|dispatch (CUDA 13.3)|740 GB/s|



## I OUTLOOK AND AN IMPORTED TRAINING-AT-SCALE CASE STUDY

### I.1 Documented Rubin features and measured Blackwell limits

As this study was being finalized, NVIDIA published Blackwell’s successor, Rubin (NVIDIA, 2026d), with a Rubin-generation PTX revision (ISA 9.4 (NVIDIA, 2026c); Rubin = sm 110). We have no Rubin hardware and include no Rubin measurements. We compare documented Rubin features (source class _vendor-spec_ ) with the Blackwell measurements above. (i) Documented attention-related instructions extend the changes observed on sm 103 (Section 3). Exponential throughput doubles again (2 _×_ FP32, 4 _×_ BF16/FP16), and the reducing TMEM load becomes 2:4 sparse-selecting (tcgen05.ld _{_ .red _}_ .spcompress). (ii) The _conversion tax_ is 15–17% of 8B NVFP4 kernel time, and cvt is an element-wise cost that is not negligible against decode-shaped GEMMs. Rubin documents packed FP8/FP6/FP4 CUDA-core arithmetic and new scaled-conversion forms. (iii) Both model-shape epilogue implementations execute tcgen05.ld+cvt. The new tensor-memory features (sparse-selecting loads, LUT decompression) concern this leg, although our A/B does not establish it as the bottleneck. (iv) Tile-granularity dependent-kernel triggering targets the _kernel-launch and idle time_ , which takes 6–34% of the profiled 8B wall window and less without profiling. (v) For decode that streams weights from HBM (57% of 70B BF16 reads in our counters), the vendor specifies a _∼_ 2.75 _×_ HBM4 bandwidth increase versus a _∼_ 2.3 _×_ dense-FP4 compute increase. The larger bandwidth increase is consistent with the importance of weight streaming in the companion serving study. (vi) Rubin CPX is documented as a prefill-specialized part (NVIDIA, 2025b), corresponding to the different prefill and decode workloads discussed here. One documented capability can be probed today. Rubin’s “counted writes” rest on the fabric.* family, which PTX 9.3 defines as “requires sm 100 or higher”. ptxas 13.3 accepts every form for every Blackwell target, while Hopper sm 90a rejects all of them. At the ISA level the mechanism is therefore latent in Blackwell and not gated on Rubin. Runtime fabric-handle support is untested and is a separate layer (platform/fabric isa probe/). We have not tested the remaining ISA-9.4 additions. This documentation comparison does not experimentally validate Rubin performance. The documented successor mechanisms target bottlenecks that our Blackwell measurements identified independently. 

### I.2 Imported operational case study: training at scale

The evidence in this subsection is imported and externally generated, and we do not use it for the primary architectural attributions. Serving is one application regime and multi-node pretraining is the other, which our single-node methodology cannot reach. We therefore import operational benchmark data from two B200 production deployments of 74 and 64 nodes (NeMo/Megatron-Bridge stack, steadystate medians). The 64-node deployment is the one whose fabric Figure 11 characterizes. Table 9 classes the data as _imported_ , and Table 59 summarizes them. Three observations extend this section’s account. 

First, end-to-end training realizes only part of the low-precision arithmetic speedup. On a single node, Llama-3.18B pretraining realizes 53% of our measured FP16 atom peak at BF16, 37% of the FP8 peak at FP8, and 22% of the NVFP4 peak at NVFP4. The end-to-end speedups are 1.38 _×_ and 1.69 _×_ , against arithmetic ratios of 2 _×_ and 4 _×_ . Training is more GEMM-dominated than decode, so more of the speedup survives than in serving (1.69 _×_ vs the 8B offline 1.60 _×_ ). Two factors matter: time spent on work unaffected by GEMM precision, and the fraction of peak throughput reached by the tested 4-bit GEMMs. 

_Table 59._ Training at scale on B200 ( _imported_ operational data, Table 9; NeMo/Megatron-Bridge, steady-state medians/means per source reports); analysis in Section I.2. Blocks come from different deployments and FP8 recipes (current-scaling vs MXFP8), so compare values only within a block.<sup>_a_</sup> Most communication-bound entry (only DP crosses nodes at 2 _×_ scale); its _−_ 47% deficit vs a SHARP-active sibling deployment is the workload-level image of Figure 11’s Ring-vs-CollNet gap.<sup>_b_</sup> MoE with EP= 8: expert groups keep their size as DP doubles, so added GPUs do near-pure data-parallel work (superlinear vs the 256-GPU config). 

| Workload (parallelism) | Precision | GPUs | TFLOP/s/GPU | Scaling / vs BF16 | %peak |
|---|---|---|---|---|---|
|_Single node (8×_B200_, NeMo 26.0_ |_2; raw logs in_ |_source repo)_ ||||
|Llama-3.1 8B (TP1 PP1)|BF16|8|1,183.5|1_._00_×_|53%|
||FP8|8|1,637.0|1_._38_×_|37%|
||NVFP4|8|2,001.6|1_._69_×_|22%|
|_Weak scaling (Llama-3 70B FP8 c_|_urrent-scaling_|_, Megatron-FS_|_DP, GBS_=|2_/GPU; 74-node depl_|_oyment)_|
|Llama-3 70B (FSDP)|FP8|64|1,589.7|baseline|36%|
||FP8|128|1,591.5|100.1%|36%|
||FP8|256|1,498.8|94.3%|34%|
||FP8|512|1,366.6|86.0%|31%|
||FP8|592|1,318.5|82.9%|30%|
|_512-GPU sweep (64-node deploy_|_ment of Figure _|_11, SHARP ina_|_ctive at swe_|_ep time; eff._=256_→_|512_)_|
|Llama-3 70B (FSDP)|FP8 (MX)|512|1,614.1|88.2%|36%|
|Llama-3 70B (FSDP)|NVFP4|512|1,946.5|94.3%|22%|
|Nemotron-4 340B|BF16|512|789.4|92.5%|35%|
|Nemotron-4 340B|FP8|512|1,056.4|77% |24%|
|Qwen3-235B (MoE, EP8)|BF16|512|490.6|102.4%<sup>_b_</sup>|22%|
|Llama-3.1 405B (TP4 PP8 CP2)|FP8|512|931.4|91.1%<sup>_a_</sup>|21%|



Second, NVFP4’s throughput advantage persists at 512 GPUs. At 512 GPUs, NVFP4 outruns FP8 in absolute terms (1 _,_ 946 vs 1 _,_ 614 TFLOP/s/GPU on 70B) and also scales better (94.3% vs 88.2% going 256 _→_ 512 GPUs). We do not attribute the better scaling to reduced communication. The imported summaries record the GEMM precision but not the dtype of the FSDP all-gather/reduce-scatter. MegatronFSDP keeps BF16/FP32 master parameters and reduces gradients in FP32 or BF16 regardless of GEMM format. No traffic was measured, so the mechanism is left open. On the sibling deployment, weak scaling erodes 100 _→_ 82.9% from 64 to 592 GPUs on the same FSDP recipe. 

Third, the fabric findings of Section H show up directly in training. The most communication-bound workload in the sweep (405B, with only DP crossing nodes) lands 47% below a SHARP-active sibling deployment. This difference is consistent with the Ring-versus-CollNet communication gap in Figure 11. The MoE entry, in contrast, scales superlinearly (102.4%) because expert-parallel groups keep their size as data parallelism doubles. These are operational acceptance runs outside our controlled methodology (coscheduled clusters, node churn documented in the source reports). These values illustrate the tested operating conditions; they are not controlled measurements of individual architectural effects. 

## J CONTROLS ON THE GRACE PARTS: SUB-PARTITION PLACEMENT, ULTRA’S K=96 SHAPE, FULL-ROTATION PURE READ

The controls below ran on one GB300 node (four GPUs, driver 580.126.20, platform-default 2070 MHz) and one GB200 node (four GPUs, driver 580.126.20, SM clock capped at 1200 MHz by the node). On the GB200 node, CUDA reports 1200 MHz as its clock rate, so per-cycle values are normalized to the clock the SMs ran at. The sm 103a/sm 100a code was built in the container with nvcc 13.0.88. Every GPU was idle before and after each run. The second placement run on GB300 held two GPUs of a node whose other two belonged to another tenant, which SM-local probes do not see. Section K repeats the placement control on B200 and B300, the _K_ =96 measurements on B300, and the full rotation on B200. 

### J.1 Is TMEM bandwidth limited per lane quadrant or per SM sub-partition?

The probe of Section B (one dependent tcgen05.ld or .st stream per warp, four ops per wait, 100k iterations) is rebuilt with three additions: an ACTIVE MASK that leaves selected warps idle, CTAS PER SM co-resident CTAs, and a record of every warp’s %warpid. Two CTAs allocate columns 0–255 and 256–511, and the recorded %smid confirms two CTAs on every SM. An untimed pass first stores a pattern unique to (CTA, thread, column) and reads it back 


after every co-resident CTA has written. No configuration on either part showed a mismatch. The generator of the one-CTA sweep formed the lane offset as (base + 32q) << 16, which is correct only for an allocation at column 0. That condition holds for the sweep of Section B (recorded base 0x0 in every CTA); for the two-CTA cases we correct the offset here. 

Within one CTA, warp _w_ ran on sub-partition _w_ mod 4 for _≥_ 99% of warps; the exceptions are whole CTAs rotated by one sub-partition. In the one-CTA sweep, “one warp per lane quadrant” and “one warp per sub-partition” therefore coincide. A second CTA on the same SM is rotated relative to the first. With two single-warp CTAs, or two four-warp CTAs with only warp 0 active, the two active warps ran on different sub-partitions on every SM that held both CTAs. They did so although both address lanes 0–31 of their own allocation. The pair moves exactly twice one warp’s bytes (Table 60). Two warps of one CTA on the same sub-partition instead share 235–251 B/cycle, and four share 239–245. The _∼_ 1 KB/cycle plateau of eight or sixteen warps is therefore four sub-partitions at _∼_ 250 B/cycle each ( _≈_ 8 B per lane per cycle), and it is the same with one or two CTAs per SM. These controls agree within 0.5% between GB200 and GB300 and with the B200 sweep (989 / 999 at eight .x32 warps). 

**Load-use chain.** A rebuilt copy of the 34.1-cycle chain reproduces 34.10 cycles per iteration on both nodes (ten runs each, identical to 0.001 cycle). Its compiled iteration is LDTM followed by LOP3, VIADD and R2UR, which turn the loaded value into the uniform-register address of the next load. The interval therefore includes that path and is an upper bound on the raw load-to-use latency. A variant that replaces the load by a register move compiles to a different instruction sequence. It does not isolate the address path, so we do not use it. 

### J.2 Dense FP4 on the Ultra chip: the K=96 shape

PTX 8.8 defines bit 31 of the block-scaled instruction descriptor (k_size) for sm 103a. A value of 0 selects the dense _K_ =64 FP4 shape common to both chips, and 1 selects _K_ =96. The probe of Section B (one dependent block-scaled MMA chain per SM, operands in shared memory, scale factors in TMEM with arbitrary values, _M_ =128) is rebuilt with the bit set. Its operand tiles are three core matrices deep along _K_ (48 B rows), and it counts 2 _MN ·_ 96 operations per instruction. The descriptor is a run-time operand, so ptxas cannot reject it. The numerical correctness of the shape is covered by CUTLASS’s sm 103 example below, which passes its host-reference check at 1024<sup>3</sup> . All runs used GB300 GPU 2 at an NVML-reported 2070 MHz, with five rounds (three for the _N_ sweep) and ranges _≤_ 0.1%. 

At _N_ =256 the _K_ =96 shape runs at 1.333 _×_ the _K_ =64 rate on the same device. That is 1.34 _×_ GB200 (9658) and 1.45 _×_ B200 (8930) at their _K_ =64 peaks (Table 13). Narrower tiles gain less or are issue-bound. At _N_ =128 the instruction takes 1.39 _×_ as long for 1.5 _×_ the work, and at _N_ =64 both shapes sit near a _∼_ 71–76-cycle issue floor. Cycling two or four independent accumulators does not raise either shape (at _N_ =128, _K_ =96 stays at 9723; _K_ =64 falls to 8183). These runs did not probe the two-SM form at _K_ =96; Section K measures it at 1.50 _×_ . The advertised generational step is 1.5 _×_ (15 vs. 10 dense PFLOP/s per GPU (NVIDIA, 2025a)). Our GB300 reaches 12.97 (86% of 15), while GB200 reaches 9.66 (97% of 10). 

Full GEMMs do not yet show the instruction-level step. CUTLASS’s sm 103 example reaches 8.37 PFLOP/s at 8192<sup>3</sup> , comparable to the _∼_ 8.7 that cuBLASLt and QuACK reach on this part (Table 15). That library figure is 90% of the _K_ =64 rate and 67% of the _K_ =96 rate; we did not determine which shape those libraries issue. All four examples are slower at 16384<sup>3</sup> than at 8192<sup>3</sup> , which we did not analyze. 

### J.3 Full-rotation pure read

We reran the X4 unit of Section D.3 on two GPUs of each node with two step counts per launch: 20 steps as before, and 152 steps, one per SM. With 152 steps, every SM in the rotating mapping reads every slice once per launch. The runs used a 1200 MHz lock, three rounds and the best of five launches per process, with both modes interleaved and the step-count order reversed on alternate rounds. Each run used 152 slices, with working sets given as fractions of each part’s 129.25 MiB L2. Table 63 gives the rotating/fixed bandwidth ratio per GPU. 

With 20 steps the rerun reproduces Tables 26 and 27. The mappings agree while resident (one GB200 GPU reads 0.86–0.87 at 0.7–0.8 _×_ ), and both leave residency at 0.8–1.0 _×_ L2 by the onset rule of Section D.3. With 152 steps, the rotating mapping leaves residency at 0.7 _×_ on both parts and both GPUs, and the fixed one at 0.9 _×_ . From 0.6 to 0.8 _×_ , the rotating mapping delivers only 0.67–0.77 _×_ the fixed one’s bandwidth. Above 0.9 _×_ the rotating mapping is the faster one (1.14–1.45 _×_ ), because each SM rereads slices that its neighbor fetched one step earlier. The fixed mapping cannot have this temporal reuse once its set exceeds the L2. The capacity loss appears with full rotation but not in the 20-reader configuration. The latency probe does not identify partition placement (Section C). The capacity loss measured here is consistent with shared lines being copied into both L2 partitions. Placement is not observed, however, and other mechanisms with the same capacity signature are not excluded, for example a set-mapping effect that depends on the number of requesting SMs. 


_Table 60._ Placement controls (B/cycle/SM, ld / st; median of three rounds on each of two GPUs, every range _≤_ 0.3% except one GB200 store round of the last row at _−_ 5.5%). “Sub-partitions” counts the distinct %warpid mod 4 among active warps on an SM. Two warps on one sub-partition share _∼_ 250 B/cycle whether or not they name the same lane quadrant. Two warps that name quadrant 0 from different CTAs land on different sub-partitions on every SM and move twice one warp’s bytes. 

|width|configuration (per SM)|active warps / CTAs|sub-partitions|GB200|GB300|
|---|---|---|---|---|---|
|.x32_×_4|one warp, quadrant 0|1 / 1|1|212.8 / 217.7|211.9 / 216.8|
|| one warp per quadrant|4 / 1|4|851.2 / 870.3|848.1 / 867.0|
|| warps 0 and 4 (both quadrant 0), others idle|2 / 1|1|247.8 / 251.2|246.9 / 250.3|
|| two warps per quadrant|8 / 1|4|989.5 / 1002.3|986.0 / 998.7|
|| two 1-warp CTAs, both quadrant 0|2 / 2|2|425.5 / 435.3|423.9 / 433.5|
|| two 4-warp CTAs, warp 0 of each active|2 / 2|2|424.5 / 435.3|422.8 / 433.6|
|| two 4-warp CTAs|8 / 2|4|988.9 / 1003.5|985.3 / 999.9|
|.x16_×_4|one warp, quadrant 0|1 / 1|1|181.9 / 189.3|181.2 / 188.6|
|| warps 0 and 4, others idle|2 / 1|1|236.4 / 246.0|235.4 / 245.0|
|| warps 0, 4, 8, 12, others idle|4 / 1|1|240.3 / 244.5|239.3 / 243.6|
|| two warps per quadrant|8 / 1|4|955.0 / 981.6|951.5 / 977.8|
|| two 1-warp CTAs, both quadrant 0|2 / 2|2|363.8 / 378.7|362.2 / 377.1|
|| two 8-warp CTAs|16 / 2|4|959.5 / 982.9|956.0 / 979.5|



_Table 61._ Dense block-scaled FP4 on GB300 with _K_ =64 and _K_ =96 ( _M_ =128, 152 SMs, 2070 MHz): TOPS and time per instruction per SM; cycles use the nominal 2070 MHz divisor (the later in-kernel clock audit is in Section K). At _N_ =256 the _K_ =96 instruction does 1 _<u>.</u>_ <u>5</u> _<u>×</u>_ <u>the work in 1</u> _<u>.</u>_ <u>125</u> _<u>×</u>_ <u>the time.</u> 

|kind,_N_|_K_=64|_K_=96|ratio|ns/instr.|cycles|
|---|---|---|---|---|---|
|NVFP4, 256|9,732|12,971|1.333|65.5 / 73.7|136 / 153|
|MXFP4, 256|9,732|12,972|1.333|65.5 / 73.7|136 / 153|
|NVFP4, 128|9,016|9,722|1.078|35.4 / 49.2|73 / 102|
|NVFP4, 64|4,642|6,481|1.396|34.3 / 36.9|71 / 76|



_Table 62._ CUTLASS 4.6 (commit e8ecfad7) narrow-precision examples on GB300, PFLOP/s (median of three rounds on each of two GPUs at 8192<sup>3</sup> , ranges _≤_ 0.9%; one round per GPU at 16384<sup>3</sup> ). Example 89 uses the sm 103 atoms, which set the _K_ =96 bit at run time. Examples 72a/72b use the sm 100 path with different tiles, clusters and epilogues, so the rows are not an A/B of the instruction. All pass verification at 1024<sup>3</sup> . 

|example (output)|MMA tile|8192<sup>3</sup>|16384<sup>3</sup>|
|---|---|---|---|
|89 sm 103 (BF16)|1-SM 128_×_256_×_768|6.52|5.08|
||2-SM 256_×_256_×_768|8.37|6.25|
|72a (BF16)|2-SM 256_×_256_×_256|4.73|3.51|
|72b (NVFP4)|2-SM 256_×_256_×_256|5.42|3.22|



## K MECHANISM, VERIFICATION AND COVERAGE EXPERIMENTS

This appendix reports ten mechanism, verification and coverage experiments and a later two-node B200 TMEM clock audit. The original ten test the mechanisms behind the body’s results, verify its probes and extend them to all four parts; each had its expected outcome declared before it ran. The first set ran on one B200 node. The part-dependent experiments were repeated on a second B200 with another driver, 

_Table 63._ X4 rotating/fixed bandwidth ratio (two GPUs, lower–upper; medians of three rounds) with 20 and 152 steps per launch. With 152 steps every SM reads every line. The rotating mapping then loses 23–33% at 0.6–0.8 _×_ L2, where the fixed mapping is still resident (fixed at 0.6 _×_ : 16.4 / 16.2 TB/s on GB200 / GB300). 

| W/L2 | GB200 20 steps | GB200 152 steps | GB300 20 steps | GB300 152 steps |
|---|---|---|---|---|
|0.125|0.94–0.95|0.94–0.94|0.94–0.95|0.94–0.94|
|0.25|0.95–0.95|0.95–0.95|0.95–0.95|0.95–0.95|
|0.375|0.95–0.96|0.96–0.96|0.94–0.95|0.96–0.96|
|0.5|0.96–0.97|0.95–0.95|0.97–0.97|0.95–0.96|
|0.6|0.97–0.98|**0.74–0.76**|0.96–0.97|**0.77–0.77**|
|0.7|0.86–0.98|**0.67–0.72**|0.97–0.97|**0.72–0.73**|
|0.8|0.87–1.03|**0.68–0.70**|0.97–0.98|**0.72–0.74**|
|0.9|1.09–1.19|1.00–1.05|1.17–1.18|1.00–1.03|
|1.0|1.32–1.34|1.38–1.39|1.35–1.37|1.40–1.40|
|1.2|1.01–1.02|1.43–1.43|1.06–1.09|1.44–1.45|
|1.5|1.00–1.00|1.32–1.34|1.00–1.00|1.33–1.33|
|2.0|1.01–1.01|1.27–1.28|1.00–1.00|1.26–1.26|
|4.0|1.01–1.01|1.14–1.16|1.00–1.01|1.14–1.15|



a GB300, a B300 and a GB200. Each ran under the protocol of the section it serves (dedicated GPUs, locked and sampled clocks, fresh processes, ABBA order, the clock rule). The bundles are reproduction/<part>/<node>/raw/ revision-2026-10 and revision-2026-10b. The later TMEM clock-audit records are under raw/review2026-10-28/ in the B200 node-10 and node-09 bundles (runs M01 and M05). 

**L2 bandwidth–clock coupling across drivers, and the clock domain of an L2 hit.** The B200 ladder of Table 4 ran on driver 610.57. Two further B200 nodes, on drivers 580.159 and 595.91, give _k_ = 0.995 _/_ 0.986 and 1.012 (Table 64). Driver 580.159 is one minor version from the Grace 


parts’ 580.126. Proportional coupling persists on B200 across three tested driver versions, so it is not specific to one version. A dependent L2 pointer chase (4 MB, 128B stride, ld.global.cg), timed in both %clock64 and %globaltimer at every locked rung, separates the parts. On B200 the hit is constant in SM cycles: 283–285 at every rung from 1965 to 1005 MHz, and a fit of cycles = _a_ + _b f_ gives _b_ = 1.2–1.6 ns. Its hit duration therefore scales approximately as the inverse of SM frequency. On GB300 and GB200, neither cycles nor nanoseconds are constant. The same fit gives 178.5 SM cycles + 56.3 ns and 160.1 cycles + 66.3 ns (residuals _≤_ 3.8 and 0.9 cycles over five rungs). The clock-invariant component is a third to a half of the hit at the top rung. At the free clock all four parts take 142–145 ns per hop. The sub-proportional bandwidth exponent of the Grace parts and the clock-invariant share of their hit latency both indicate that part of their L2 path does not scale with the SM clock. Whether this reflects the fabric between dies or a separate L2 clock is not observed. 

**The half-capacity boundary on B200, and two readers per line.** On B200, the full rotation (every SM reads every line) loses 10–20 % between 0.5 and 0.8 _×_ L2, as on the Grace parts (Table 65). A sharper mapping gives every line exactly two readers, on different or on the same %smid half (Table 66). On all three parts measured, the cross-half mapping is slower than the same-half one while the working set lies between about half the L2 and the full L2 (B200 0.85–0.92 from 0.5 _×_ ; GB300 0.82–0.94 and GB200 0.84–0.94 from 0.6–0.7 _×_ ). Below and above that band, the two mappings coincide. This is consistent with a line read from both halves occupying capacity in both partitions. The onset on the Grace parts is one step later than on B200. Above 0.9 _×_ , the fixed-mapping reference itself is not a control. On every part, and already in the full-rotation runs of Section J, its bandwidth collapses at exactly 1.0 _×_ L2 (B200 5.5, GB300 6.6, GB200 6.8 TB/s against 7.8–9.6 at 0.9 _×_ ) as the disjoint slices thrash at the capacity edge. The text therefore compares the two tworeader mappings with each other. That the %smid halves are the two dies remains an assumption. The blockIdx _→_ SM mapping is scattered on every part, so the mappings index slices by %smid. 

**The** _K_ =96 **shape: a known-input check, the two-SM form, two accumulators, B300.** A hand-written unit multiplies seeded e2m1 operands with per-block UE4M3 scales through tcgen05.mma.kind::mxf4nvf4. It compares every one of the 128 _×N_ outputs with a host reference, reading the accumulator per lane quadrant and placing the scale factors as CUTLASS’s tmem sffrg does. At _K_ =64 the check passes bit-exactly on B200, GB300 and B300 for NVFP4 and MXFP4 at _N_ = 64–256. At _K_ =96 an NVFP4 row needs six scale bytes and so two scale words. There 

the CUTLASS placement passes only at _N_ = 128 and 256, and it fails at _N_ = 64 and 192 on both sm 103 parts with identical bad counts. Placing the second word’s bank at a stride padded to 128 rows ( _⌈N/_ 128 _⌉·_ 4 words) passes every line (Table 67: 52/52 on each part, max error 0). The hardware therefore pads the _B_ -operand scale bank to 128 rows. Neither the three-byte MXFP4 case nor any _K_ =64 case can reveal this padding. With the layout verified, the 1-SM _K_ =96 form sustains 1.334 _×_ the _K_ =64 rate at _N_ =256 on both parts, and two alternating accumulators ( _N_ =192) keep that rate. The cta group::2 form reaches 1.500 _×_ its _K_ =64 rate (14 582 TOPS on GB300, 13 822 on B300, at the clocks of Table 68). The two-SM shape delivers the full 1.5 _×_ of the instruction, and the one-SM shape delivers 1.33 _×_ . The shortfall of Section 3 therefore belongs to the 1-SM issue pattern and not to the instruction. CUTLASS’s sm 103 example 89 on B300 passes its own check and gives 89 2-SM / 72b = 1.516 at 8192<sup>3</sup> (GB300: 1.539). This is a ratio between kernels that differ in tile, cluster and epilogue as well as in the instruction (Table 62). 

**The SM clock during the tensor-core peaks.** We sampled the SM clock with NVML every 5 ms during a 1.4-s peak launch and read an in-kernel %globaltimer/%clock64 pair. Every peak probe on every part executes at the part’s top lockable rung, while the driver reports the nominal clock with no clock-event reason (Table 68: 1844–1845 / 1965 on two B200 nodes, 1905 / 2032 on B300, 1950 / 2062 on GB200, 1957.5 / 2070 on GB300). At explicit locks the counter follows the setting approximately (1178–1200 MHz at a 1200 MHz setting in Table 68). At the measured clock, the rates are the dense issue rates of 8192 / 16384 / 32768 operations per SM per cycle for FP16 / FP8 / FP4, within 0.1–0.8 % on all four parts. We record two small effects without explaining them. On GB300 the 1200 MHz lock delivers 1.0–1.3 % less per cycle than the top rung, and on GB200 the 1950 MHz lock delivers 0.7 % more per cycle than the unlocked run at the same measured clock. 

**The clock divisor of the TMEM rates.** Section 3 converts the TMEM rates to B/cycle with the nominal clock, and a two-method audit on two B200 nodes supports this divisor (Table 69). It covers eight representative cells (load and store, .x16 and .x32, one and four warps), each with four operations per wait, 148 workload CTAs per launch and four fresh-process pairs, both unlocked and at a requested 1200 MHz lock. For stores, %clock64/%globaltimer brackets around the loop leave its SASS byte-identical and move the paired event time by at most 0.5%. Timers inside the load loop change its register rotation and slow it by 15–27%, so we exclude them. Instead, sleeping probe warps on the same SMs sample both timers about every 100 µs while the unmodified load kernel runs; the kernel SASS 


_Table 64._ Ladder exponent and dual-timed L2 hit per node (locked rungs; “top rung” = the lock the part holds, 1845 / 1957 / 1950 MHz). Fit: hit cycles = _a_ + _b ·_ _<u>f</u>_ <u>GHz</u> over the locked rungs; _a_ is the share in the SM clock domain, _b_ the clock-invariant time. 

|part|node/GPU|driver|_k_|_k≥_1600|top rung cyc / ns|1005 rung cyc / ns|fit: SM cycles + fixed|max resid.|
|---|---|---|---|---|---|---|---|---|
|B200|node-06/0|580.159|0.995|0.991|285 / 155|284 / 285|283 + 1.3 ns|0.6|
||node-06/4||0.986|0.979|297 / 161|296 / 295|294 + 1.6 ns|0.7|
|B200|node-09/0|595.91|1.012|1.001|285 / 155|285 / 284|283 + 1.2 ns|0.7|
|GB300|node-16/0|615.71|0.491|0.530|286 / 146|233 / 233|179 + 56.3 ns|3.8|
|GB200|node-06/0|580.126|0.407|0.199|289 / 148|226 / 225|160 + 66.3 ns|0.9|



_Table 65._ Rotating/fixed with every SM reading every line (B200 node-06; GB300 node-14 and GB200 node-05 from the runs of Section J) and the two-reader mappings on B200 (1200 MHz, three rounds, two GPUs). 

|WS / L2|rot/fixed B200|GB300|GB200|cross/fixed|same/fixed|cross/same|
|---|---|---|---|---|---|---|
|0.25|0.96|0.95|0.95|0.93–0.94|0.92|1.02–1.03|
|0.5|0.90|0.95|0.95|0.86–0.88|0.96|0.90–0.91|
|0.6|0.89|0.77|0.74–0.76|0.90|0.95|0.95|
|0.7|0.80–0.81|0.72|0.67–0.72|0.80–0.81|0.95–0.96|0.85|
|0.8|0.90–0.91|0.72–0.74|0.68–0.70|0.86–0.87|0.96–0.97|0.90|
|0.9|1.05–1.06|1.00–1.03|1.00–1.05|0.96|1.04–1.04|0.92|
|1|1.33|1.40|1.38–1.39|1.26|1.31|0.96|
|1.5|1.28–1.30|1.33–1.33|1.32–1.34|1.00|0.99|1.01|



_Table 66._ Two readers per line on different vs the same %smid half (cross/same, range over two GPUs where they differ by _≥_ 0.005) on three parts, and the fixed-mapping reference in TB/s, 1200 MHz, three rounds. 

|_W_/L2|B200|GB300|GB200|B200|GB300|GB200|
|---|---|---|---|---|---|---|
|0.375|1.04|1.03–1.04|1.02–1.04|9.7|13.4|13.7|
|0.5|0.90–0.91|1.02–1.02|1.02–1.03|9.0|11.8|11.9|
|0.6|0.95|0.82|0.84–0.97|10.4|14.4|14.7|
|0.7|0.85|0.84–0.86|0.87–0.87|10.0|13.8|14.0|
|0.8|0.90|0.88|0.87–0.88|8.1|11.7|12.0|
|0.9|0.92|0.93–0.94|0.92–0.94|7.8|9.4|9.6|
|1|0.96|0.97|0.98|5.5|6.6|6.8|
|1.2|0.97–0.99|0.89–0.91|1.02–1.03|5.9|7.0|7.1|
|1.5|1.01|1.00|1.01|5.8|7.0|7.2|



_Table 67._ Known-input verify counts (pass/total; L3 = CUTLASS’s scale placement, L4 = the same with the _B_ scale bank padded to 128 rows, L0 = row-major control) and NVFP4 throughput in TOPS at _N_ =256 (1-SM) and 256 _×_ 256 (2-SM), medians of five rounds. 

|part|node|K64 L3|L4|L0|K96 L3|L4|L0|1-SM K64|K96|ratio|2-SM K64|K96|ratio|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|GB300|node-16|20/20|20/20|0/16|14/20|20/20|0/16|9722|12966|1.334|9722|14582|1.500|
|B300|node-05|20/20|20/20|0/16|14/20|20/20|0/16|9216|12290|1.334|9215|13822|1.500|



stays byte-identical and the event time moves by about 1% at most. These probes give the mean SM frequency over the marked workload window, with records from all 148 SMs. They do not see the clock inside each load iteration, and the load CTAs’ placement is inferred, not recorded. In these unlocked B200 configurations the observed clock matches the nominal 1965 MHz within 0.12%. This supports the divisor within the tested scope; it is not a four-platform audit and makes no claim about a physical port. At the requested 1200 MHz lock the two nodes run at about 1187 and 1196 MHz, an offset that differs by node. 

**Where the direct epilogue’s time goes.** We profiled the two matched- _N_ =32 binaries with Nsight Compute (gate–up prefill, six rounds, 1200 MHz). The direct arm’s tensor pipe is active 79 % of the elapsed time against 88 % for the staged arm. Its warps are stalled on long scoreboards 20.8 

against 15.6 per issue-active cycle, and 17 % of all its PC samples sit on LDTM instructions (1 % on the staged arm). It also issues 917k global-store instructions against none and moves 12 % more L2 traffic at equal DRAM traffic. A register-buffered direct epilogue that frees the accumulator before any store (CUTLASS’s whole-tile Sm100NoSmem collective, 184 registers, on a 128 _×_ 128 tile) is 1.6–1.7 _×_ slower than both arms, because it also drops the sub-tile interleave. CUTLASS’s sub-tiled direct collective already releases the accumulator right after its last tcgen05.ld, so release timing cannot separate the arms. Two interventions test whether TMEM load latency or output stores explain the runtime difference (Table 70). The first issues the next subtile’s tcgen05.ld before the current sub-tile is converted and stored (a second register buffer, 78 _→_ 107 registers). It changes nothing (+0.1 to +0.4 %): although many PC samples fall on loads, prefetching those loads does not reduce 


_Table 68._ The clock the peaks run at (NVML’s reading vs the in-kernel counter, unlocked) and operations per SM per measured cycle (medians of five rounds); last column: the counter at the explicit locks. 

|part|node|NVML MHz|measured MHz|FP16|FP8|NVFP4|2-SM NVFP4|at locks (top / 1200)|
|---|---|---|---|---|---|---|---|---|
|B200|node-06|1965|1845.0|8157|16333|32643|32662|1845 / 1178|
|B200|node-09|1965|1843.9|8166|16332|32659|32663|1844 / 1194|
|B300|node-05|2032|1905.0|8185|16371|32742|32741|1905 / 1200|
|GB200|node-06|2062|1950.0|8123|16246|32492|32491|1950 / 1200|
|GB300|node-16|2070|1957.5|8186|16373|32745|32746|1956 / 1195|



_Table 69._ Two-method B200 TMEM clock audit: direct store-loop brackets and co-resident load-probe means; ranges cover four cells per operation. The store-clock ratio always divides by nominal 1965 MHz, including locked rows. “Audit/orig.” and “probe/alone” are paired event-time ratios. 

|node|state|store-loop MHz|/1965 MHz|audit/orig.|mean SM MHz (load probe)|probe/alone|
|---|---|---|---|---|---|---|
|node-10|unlocked|1964.4–1964.5|0.9997–0.9998|0.997–1.004|1964.5–1964.5|0.993–1.008|
|node-10|1200 lock|1187.0–1187.7|0.6041–0.6044|0.996–1.005|1187.0–1187.6|0.991–1.010|
|node-09|unlocked|1962.9–1963.1|0.9989–0.9990|1.000–1.001|1962.9–1963.1|0.993–1.004|
|node-09|1200 lock|1195.7–1196.4|0.6085–0.6089|1.000–1.001|1195.8–1196.6|0.990–1.010|



runtime. The second predicates each arm’s global stores off at run time (the direct arm’s STG.E.128 instructions, the staged arm’s TMA store) and keeps every load, convert, shared-memory write, fence, barrier and the accumulator release. The two arms then coincide within 0.6 % on two B200 nodes and on GB300, so the whole contrast is the store path. The store path costs the direct arm 15–20 % of its time and the staged arm 7–10 %, about the time the output’s bytes take at the memory bandwidth. The direct arm stores straight from the lane-per-row TMEM layout, so each STG.E.128 writes 16 B into each of 32 rows. The TMA store instead writes whole lines from shared memory. This store pattern explains the extra L2 traffic of the profile. At _M_ =32 the stores cost no arm more than 3 %, and the differences are not consistent between nodes, so the staged arm’s small decode penalty stays unattributed. 

**Resources held, a decode-sized tile, streaming weights (B200).** With the mainloop depth fixed at three stages on every width, the staged arm’s successive width increments are +1.4 _/_ + 1.2 _/_ + 0.1 % (gate–up) and +1.2 _/_ + 0.4 _/_ + 0.6 % (o proj). The 14–20 % at _N≥_ 128 in Table 2 was therefore the lost stage, and the remainder tracks registers (77 _→_ 228). With both arms at three stages, the staged/direct contrast at _N_ =32 is 0.965 / 0.988 (Table 71), so the saving depends on the mainloop depth. A 64-row tile (50 % padding at _M_ =32) and weights cycled over twice the L2 between calls do not reverse the staged/direct timing order at decode (Table 72). A rebuild of the _N_ =32 arms reproduces Table 2. 

**The TMEM sweep at** .x64 **and** .x128 **.** On all four parts, stores follow the one-warp model within 0.5 % at both widths, and loads fall 5–17 % short in builds that spill 16–64 B. The four parts agree within 0.5 % per cycle (Table 73). The dependent-chain interval is 65.17 and 97.17 cycles on GB300, exactly the 33.18 + _⌈_ bytes _/_ 256 _⌉_ law of Section 3. On B200, B300 and GB200 it is 76.0 and 108.0 cycles. The transfer term is the same everywhere (∆ = 32.00 = 8192 _/_ 256), and the extra 10.8 cycles follow the compiler and not the part. The three parts at 76.0 were built with nvcc 13.0 or 13.1 and GB300 with 13.4, and B300 is the same chip as GB300. In the 13.1 binary, a vector-to-uniform register move (R2UR) sits in the dependent chain before every LDTM at these widths, which adds one more round trip. The transfer term therefore holds to .x128; the additional 10.8-cycle intercept in those builds is a code-generation artifact. 

**Placement on all four parts; sixteen warps.** The subpartition placement control reproduces on B200 and B300 within 0.55 % of GB300 and GB200, with no aliasing mismatch (Table 74). The 8- and 16-warp sweep points measured on all four parts agree within 0.3 % (Table 75). 

**The same kernel, and a paired hot** _→_ **replay estimate (B200).** In one process per round, we capture the hot (one weight), cycle32 and step-order graphs of Section 6 and time the three interleaved. Their kernel nodes are read through the CUDA graph API without a profiler (function name, registers, static and dynamic shared memory, binary and PTX version, cluster shape, grid, block). In five rounds, every hot kernel signature is present in the step graph for all three precisions and four sites. The engine’s step kernels in the serving traces also match the hot kernels in name, grid, block, registers and shared memory. The paired speedups (Table 76) reproduce the body’s 3.19 _→_ 2.30 and 1.86 _→_ 1.63 within 0.02, with a round-to-round range of _±_ 0.001. Table 77 gives the per-site times. 

**The same protocol on an attention kernel (two B200 nodes).** We apply the protocol of Section 4 to CUTLASS’s 


_Table 70._ The store-path arms at _N_ =32, prefill (gate–up / o proj), 1200 MHz, five rounds, one ABBA pair per GPU, medians of round medians. The pipe arm prefetches the next sub-tile’s TMEM load, and nostore / stagednostore run the direct / staged arm with its global stores predicated off. Every ratio but <u>pipe has disjoint round ranges.</u> 

| part | node | nostore / direct | stagednostore / staged | stagednostore / nostore | pipe / direct |
|---|---|---|---|---|---|
|B200|node-06|0.803 / 0.836|0.899 / 0.932|1.001 / 1.003|1.003 / 1.004|
|B200|node-09|0.804 / 0.848|0.905 / 0.923|1.001 / 1.005|1.002 / 1.003|
|GB300|node-16|0.814 / 0.815|0.907 / 0.908|1.002 / 1.006|1.001 / 1.001|



_Table 71._ The staged arm at _N_ = 32 _..._ 256 with StageCount<3> on every width and the direct arm at three stages (prefill, fresh destination, five rounds, median of round medians). 

|cell|direct_µ_s|staged N=32_µ_s|staged/direct|N=64 / N=32|N=128 /|N=32|N=256|/ N=32|
|---|---|---|---|---|---|---|---|---|
|gate–up 8192 (1100 MHz)|1009.9|974.6|0.965|1.014||1.027||1.028|
|o proj 8192 (1200 MHz)|141.3|139.6|0.988|1.012||1.016||1.022|



_Table 72._ Decode cells ( _M_ =32) on the 64-row tile, with the weight operand cycled over _>_ 2 _×_ L2, and the rebuilt binaries without cycling (control), 1200 MHz, five rounds. 

|control|decode cell|direct_µ_s|staged_µ_s|staged/direct|
|---|---|---|---|---|
|64-row tile|gate–up 32 / fresh|28.80|29.36|1.020|
|64-row tile|gate–up 32 / reused|28.81|29.14|1.011|
|64-row tile|o proj 32 / fresh|21.83|22.67|1.038|
|64-row tile|o proj 32 / reused|21.64|22.68|1.048|
|cycled weights|gate–up 32 / fresh|30.74|30.88|1.005|
|cycled weights|gate–up 32 / reused|30.67|30.89|1.007|
|cycled weights|o proj 32 / fresh|24.68|24.73|1.002|
|cycled weights|o proj 32 / reused|24.55|24.73|1.008|
|rebuild control|gate–up 32 / fresh|30.68|30.87|1.006|
|rebuild control|o proj 32 / fresh|22.64|22.68|1.002|



_Table 73._ One-warp TMEM rates at .x64 _×_ 1, .x64 _×_ 2 and .x128 _×_ 1 (B/cycle per warp) and the dependent load-use interval at the two widths on four parts, with the nvcc version each binary was built with. The “vs law” column is the interval minus 33.18 + _⌈_ bytes _/_ 256 _⌉_ . 

| part | node | nvcc | st B/cycle/warp (.x64, .x64×2, .x128) | ld B/cycle/warp (.x64, .x64×2, .x128) | lat .x64 | lat .x128 | vs law |
|---|---|---|---|---|---|---|---|
|B200|node-06|13.1|190 / 217 / 218|171 / 181 / 208|76.01|108.01|+10.8 / +10.8|
|B300|node-05|13.1|190 / 218 / 218|172 / 181 / 208|76.02|108.02|+10.8 / +10.8|
|GB200|node-06|13.0|189 / 217 / 217|171 / 181 / 207|76.00|108.00|+10.8 / +10.8|
|GB300|node-16|13.4|190 / 218 / 218|172 / 181 / 208|65.17|97.17|-0.0 / -0.0|



sm100 FMHA forward kernel (example 77 at the commit of Section 4). The runs use Llama-3.1-8B head geometry (32 heads, 8 KV heads, _d_ =128) at prefill ( _S_ =8192) and at a decode-like shape ( _Sq_ =32, _Skv_ =8192), with FP8 and FP16 inputs. Two of its collectives are patched. In the first, the correction warps either write _O_ to shared memory for the epilogue warp’s TMA store (as the example does) or store it directly with st.global, with barriers and warp roles unchanged. In the second, the correction pass’s tcgen05.ld covers 16 or 32 columns per instruction. In Table 78, the direct store costs 5.8–6.9 % at prefill and 3.9–5.0 % at decode, the same sign as the GEMM’s staged-versus-direct result. The wider load costs 3.1–5.1 %, which the GEMM did not show once its stage count was held (Table 71). Register allocation in the correction warps is capped by setmaxnreg, and the wider fragment doubles the live slice per iteration. The width cost here is consistent with increased register pressure in the capped warp; the instruction itself is not slower (Table 73). The attention kernel is another departure 

from the long- _K_ GEMM width null. For all eight comparisons on both nodes, the variants’ five-round timing ranges do not overlap, and their percentage differences agree between nodes within 0.7 points. An earlier build compiled the unmodified kernel into all eight binaries (a quoted include took precedence over the -I path), and we keep that run as an A/A control: identical binaries give B/A ratios of 0.999–1.001 with no five-round separation, which bounds the protocol’s resolution at about _±_ 0.1 %. 


_Table 74._ Placement control v2, B/cycle/SM per configuration on the four parts (nominal clock; the x86 parts with 300 timed launches so the clock ramps). Every part shows 0 store _→_ load aliasing mismatches. 

|configuration|mode|B200|GB300|GB200|B300|
|---|---|---|---|---|---|
|w32 1warp q0|ld|212|212|213|213|
|w32 2cta 1warp q0|ld|424|424|426|425|
|w32 2cta 4warps 1perq|ld|986|985|989|988|
|w32 2cta 4warps w0only|ld|423|423|424|424|
|w32 2warps on q0|ld|247|247|248|247|
|w32 4warps 1perq|ld|848|848|851|851|
|w32 8warps 2perq|ld|986|986|989|988|
|w32 1warp q0|st|217|217|218|218|
|w32 2cta 1warp q0|st|434|434|435|435|
|w32 2cta 4warps 1perq|st|1002|1000|1003|1003|
|w32 2cta 4warps w0only|st|434|434|435|435|
|w32 2warps on q0|st|250|250|251|251|
|w32 4warps 1perq|st|866|867|870|870|
|w32 8warps 2perq|st|999|999|1002|1002|
|w16 1warp q0|ld|182|181|182|182|
|w16 2cta 1warp q0|ld|362|362|364|363|
|w16 2cta 4warps 1perq|ld|951|951|960|955|
|w16 2cta 4warps w0only|ld|359|359|360|360|
|w16 2cta 8warps 2perq|ld|956|956|960|959|
|w16 2warps on q0|ld|236|235|236|236|
|w16 4warps 1perq|ld|727|726|729|728|
|w16 4warps on q0|ld|240|239|240|240|
|w16 8warps 2perq|ld|951|951|955|954|
|w16 1warp q0|st|189|189|189|189|
|w16 2cta 1warp q0|st|378|377|379|378|
|w16 2cta 4warps 1perq|st|985|982|988|986|
|w16 2cta 4warps w0only|st|378|377|379|378|
|w16 2cta 8warps 2perq|st|979|979|983|982|
|w16 2warps on q0|st|245|245|246|246|
|w16 4warps 1perq|st|756|754|757|757|
|w16 4warps on q0|st|244|244|244|244|
|w16 8warps 2perq|st|978|978|982|981|



_Table 75._ The 8- and 16-warp sweep points on the four parts (B/cycle/SM at the nominal clock, medians over restarts; —: not run in this campaign, GB300’s eight-warp points are in Figure 2). 

|mode|W|OPS|warps|B200|GB200|B300|GB300|
|---|---|---|---|---|---|---|---|
|ld|.x4|8|8|652|649|653|—|
|ld|.x16|4|8|952|952|954|—|
|ld|.x16|8|8|953|951|955|—|
|ld|.x32|4|8|989|986|991|—|
|ld|.x4|8|16|808|808|810|809|
|ld|.x16|4|16|960|960|962|961|
|ld|.x16|8|16|960|960|963|961|
|st|.x4|8|8|850|851|851|—|
|st|.x16|4|8|979|980|984|—|
|st|.x16|8|8|980|980|983|—|
|st|.x32|4|8|999|998|1000|—|
|st|.x4|8|16|878|879|880|878|
|st|.x16|4|16|967|967|969|968|



_Table 76._ Speedup over BF16 at the hot and step-replay rungs, paired per fresh-process round (median and range over five rounds). 

|precision|hot (bridge) over BF16|step replay over BF16|
|---|---|---|
|FP8|1.884 (1.883–1.884)|1.626 (1.626–1.627)|
|NVFP4|3.205 (3.205–3.206)|2.303 (2.302–2.303)|

_Table 77._ Per-site time per GEMM call, hot and cycle32, medians over five rounds ( _M_ =32). 

|precision|site|hot µs|cycle32 µs|cycle/hot|
|---|---|---|---|---|
|bf16|qkv|6.84|10.15|1.484|
|bf16|o proj|9.21|9.69|1.052|
|bf16|gate up|38.83|38.84|1.000|
|bf16|down|21.39|21.47|1.004|
|fp8|qkv|5.14|7.27|1.416|
|fp8|o proj|4.93|6.46|1.311|
|fp8|gate up|21.00|21.03|1.002|
|fp8|down|9.42|14.19|1.506|
|nvfp4|qkv|3.89|5.31|1.364|
|nvfp4|o proj|3.89|4.80|1.234|
|nvfp4|gate up|7.10|12.78|1.800|
|nvfp4|down|8.91|10.82|1.215|


_Table 78._ The attention epilogue contrasts on two B200 nodes (eight GPUs each, 1200 MHz, five rounds; B/A of the per-iteration time, median of round medians). 

|cell|contrast (A vs B)|B/A node-06|B/A node-09|disjoint on both|
|---|---|---|---|---|
|decode FP16|TMA vs direct O|1.0495|1.0436|yes|
|decode FP16|.x16vs.x32|1.0477|1.0326|yes|
|decode FP8|TMA vs direct O|1.0385|1.0435|yes|
|decode FP8|.x16vs.x32|1.0310|1.0371|yes|
|prefill FP16|TMA vs direct O|1.0651|1.0583|yes|
|prefill FP16|.x16vs.x32|1.0364|1.0357|yes|
|prefill FP8|TMA vs direct O|1.0680|1.0690|yes|
|prefill FP8|.x16vs.x32|1.0497|1.0510|yes|
