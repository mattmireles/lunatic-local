# Measuring GPU Memory Traffic on the NVIDIA GB10 Without C2C Telemetry

> **Paper metadata**
>
> - **Authors:** Deepak Panigrahy, Sirisha Kota, Aakash Tyagi, David Kebo, Rabi Mahapatra
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-11-23
> - **Identifier:** arXiv:2611.29915v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2611.29915v1)
> - **Ingest source:** `README/Papers/pdfs/measuring-gpu-memory-traffic-on-the-nvidia-gb10-without-c2c-telemetry.pdf` ([PDF](https://arxiv.org/pdf/2611.29915))
> - **Source SHA-256:** `a9e3a9fc12466480176b753f6d1717d1ebc756304f066d1d9cfb778f66699869`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — E · Which operations keep useful traffic below the streaming rate?
- [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md) — Compare measured GB10 traffic with byte estimates.
- [Memory-Bound but Not Bandwidth-Limited: The Physical AI Inference Gap in Batch-1 LLM Decode](./memory-bound-but-not-bandwidth-limited-the-physical-ai-inference-gap-in-batch-1.md) — Distinguish useful-byte models, runtime effects and actual traffic measurements.
- [GGUF-Metadata Prediction of Single-Sequence llama.cpp Throughput Across Three Systems](./gguf-metadata-prediction-of-single-sequence-llama-cpp-throughput-across-three.md) — Distinguish useful-byte models, runtime effects and actual traffic measurements.

---

# Measuring GPU Memory Traffic on the NVIDIA GB10 Without C2C Telemetry

Deepak Panigrahy<sup>_∗_</sup> , Sirisha Kota<sup>_∗_</sup> , Aakash Tyagi, David Kebo, and Rabi Mahapatra

> _∗_ D. Panigrahy and S. Kota contributed equally to this work.

D. Panigrahy, A. Tyagi, D. Kebo and R. Mahapatra are with the Department of Computer Science and Engineering, Texas A&M University, College Station, TX 77843 USA (e-mail: deepakp@tamu.edu; tyagi@cse.tamu.edu; davidkebo@tamu.edu; rabi@tamu.edu).

S. Kota is with The Himalayan Foundation Research Division, Bentonville, AR 72712 USA (e-mail: skota@thehimalayanfoundation.in).

**_Abstract_ —The NVIDIA GB10, used in the DGX Spark and in desktop AI systems from several vendors, joins an Arm CPU die and a Blackwell GPU die with NVLink C2C. The GPU has no local memory, so every GPU access that misses in its L2 cache crosses C2C to the LPDDR5X attached to the CPU die. Yet the software on the systems we tested exposes no counter for this traffic. We show that five L2 sector counters of the GPU, sampled every 10 ms through NVIDIA’s CUPTI sampling interface by a process that does not attach to the workload, measure GPU memory traffic live and separate copy engine traffic from the read misses and writes of GPU kernels. For large streaming transfers of known size, the counters agree within 0.28% on an Acer GN100 and within 0.005% on a DGX Spark, track the volume moved regardless of how it is split into copies, and exclude data reused in L2. The GPU’s SMMU counter, a natural alternative, counts address translations rather than bytes. Applied to an unmodified server, the method shows Mistral 7B decode reading 13.47 GiB per token, the weights it uses plus its key value (KV) cache, at 83% of the memory bandwidth NVIDIA specifies. We release the method as an open source tool.**

**_Index Terms_ —Performance counters, unified memory, NVLink C2C, L2 cache, GPU memory traffic, NVIDIA GB10.**

## I. INTRODUCTION

**Unified memory on the GB10.** The NVIDIA GB10 is used in the DGX Spark, and in the desktop AI systems from several vendors like Acer, ASUS, Dell, GIGABYTE, HP, Lenovo and MSI. It joins an Arm CPU die and a Blackwell GPU die with NVLink chip to chip (C2C), and both use 128 GB of LPDDR5X attached to the CPU die [8]. The GPU has no memory of its own, so GPU accesses that reach memory, rather than being served by the GPU’s L2 cache, cross C2C (Fig. 1). How many bytes a workload moves decides whether it is limited by bandwidth, how much energy moving data costs, and how much it competes with the CPU for the same memory. On a discrete GPU these questions split cleanly: device memory traffic stays on the board, and only explicit transfers cross PCIe. On the GB10 there is one memory and one path to it, so every kernel load that misses in the GPU’s L2 is also C2C traffic.

**Interconnect telemetry.** The GB10 systems we tested expose no counter for this traffic. Grace servers have Linux counters for the bytes crossing C2C [9], and data center GPUs report interconnect traffic through the Data Center GPU Manager (DCGM), but neither is available on the GB10: DCGM fails to load on both systems we tested (Table I).

**Why existing tools fall short.** Existing tools answer neighboring questions. Nsight Compute reports the memory traffic of individual kernels, but it replays each kernel several times to collect its counters [2]. Replay serializes the program, slows it by a large factor, and runs each kernel alone rather than alongside the work it normally overlaps with, so a running server cannot be observed in its normal state. Nsight Compute also does not see copies or memsets that the driver performs without a kernel. Nsight Systems records when kernels and copies run, and the size of each explicit copy, which the program states in the call. A kernel, in contrast, announces no size: how many bytes it reads and writes while it runs (purple and green paths in Fig. 1) is known only to hardware counters, and in LLM inference these kernel reads and writes are nearly all of the traffic, so for a running model Nsight Systems shows when kernels run but almost none of the bytes they move. On the GB10, its sampled GPU metrics report clocks and how busy the streaming multiprocessors (SMs), tensor cores and copy engines are, but no memory or link traffic. The memory utilization reported by nvidia-smi is the fraction of time memory was busy, not a volume. What is missing is a byte count for the whole GPU, sampled during normal execution, without kernel replay.

**Approach and contributions.** We find that the gap can be narrowed from the GPU side. Every GPU request to memory passes the GPU’s L2 cache, and the L2 counts the 32 B sectors it handles, by the unit that made the request. This letter makes three contributions. First, we identify five L2 counters that give the GPU’s memory traffic, split into copies and kernel reads and writes, and show that they can be sampled live from a separate process. Second, we validate them against known volumes on two GB10 systems, and show why the GPU’s SMMU counter, a natural first candidate, does not measure bytes. Third, we show what the counters reveal about a real workload: prefill and decode of an LLM server observed without rebuilding or instrumenting it. Throughout, we call the quantity we measure _GPU memory traffic observed at L2_ ; under the GB10’s topology it estimates the payload carried over C2C, not the bytes on the wire (Sec. V).

## II. COUNTER AVAILABILITY AND SELECTION

**Direct telemetry.** Table I lists the interfaces we checked on both systems. DCGM profiling fails to load, the NVIDIA Management Library (NVML) lists the C2C links but has no query for their traffic, Nsight Compute’s C2C section collects no metrics, and the Linux driver for C2C counters finds none, because the firmware lacks the Arm Performance Monitoring Table (APMT) that would locate them. On Grace, the same driver exposes the C2C and memory counters as perf units that count bytes per link direction [9]; on the GB10, perf list shows none of them. Both systems, from two vendors, ran NVIDIA driver 580.159.03 and gave the same result. We therefore claim that the tested software exposes no C2C traffic counter, not that the chip lacks one.

Fig. 1. GB10: GPU accesses that miss in L2 cross NVLink C2C, for which no counter is exposed. Every request passes the GPU’s L2 cache, whose counters (blue tags) count the sectors of kernel read misses, kernel writes and copy engine traffic. Our software, a separate process on the Arm cores (dashed band), samples them every 10 ms; everything above it is hardware. Die layout after [8].

TABLE I

INTERFACES CHECKED FOR GPU MEMORY TRAFFIC ON BOTH SYSTEMS.

| **Interface** | **Result** |
|---|---|
| DCGM profiling | fails to load |
| NVML | C2C links listed; no traffic query |
| Nsight Compute C2C, NVLink | no metrics; 0 links |
| Nsight Systems GPU metrics | activity % only; no traffic |
| Linux nvidia_cspmu, APMT | no C2C counter units; table absent |
| GPU SMMU PMCG (perf) | counts translations, not bytes |
| L2 counters, CUPTI PM sampling | **sectors, live (used)** |

**SMMU counters.** The System Memory Management Unit (SMMU) translates the addresses the GPU uses into physical memory addresses, and reports its activity through Performance Monitor Counter Groups (PMCGs), which Linux exposes to perf [1]. The GB10 has 17 PMCGs; 7 belong to the GPU’s SMMU, and the rest to the SMMUs of other devices on the chip. An Arm SMMU consists of translation buffer units (TBUs), which sit beside the devices and cache recent translations, and one translation control unit (TCU), which serves the translations the TBUs miss [1]. The PMCG that responds to copies is the GPU’s TCU, and its transaction event equals pcie_ats_trans_rq: it counts address translation requests, issued only for host pages. The bytes per request are not a property of the copy: 2,055 for pinned and 3,690 for registered buffers, 10 × fewer requests with 2 MiB pages, and up to 2,969 as one buffer is reused. GPU to GPU copies, which cross C2C twice, produce none. A byte calibration obtained with one buffer allocation therefore does not transfer to another, because the count depends on page size and on the state of the translation caches. The counter remains useful for studying translation, not traffic.

TABLE II

CANDIDATE COUNTERS FOR GPU MEMORY TRAFFIC AND THE TEST THAT DECIDED EACH.

| **Candidate** | **Verdict** | **Deciding test** |
|---|---|---|
| SMMU PMCG transactions | rejected | counts translations; 2,055 to 3,690 B each, varies by buffer |
| L2 reads, no lookup_miss | rejected | includes hits; a reread 16 MiB buffer counts again |
| L2 aperture variants | rejected | refused by PM sampling |
| Nsight Compute DRAM, sysmem | rejected | kernel replay only; misses driver copies |
| Five L2 counters (Sec. III) | **kept** | known volumes within 0.28% on both systems |

**L2 counters.** The GPU’s L2 cache, built from slices that NVIDIA calls LTS, has hundreds of hardware counters, and NVIDIA provides three software interfaces to them. Nsight Compute reads them per kernel by replay and documents their names [2]; Nsight Systems samples a fixed set over time, which on the GB10 excludes memory traffic; and the CUDA Profiling Tools Interface (CUPTI) offers performance monitor (PM) sampling, which reads a chosen subset at fixed intervals while programs run normally, without replay [3]. We use the third. Because the GPU has no memory of its own, the bytes it moves are the read misses its L2 fetches and the writes it sends towards memory. We therefore need L2 counters that count sectors, not requests; that count only reads that missed, since hits never leave the GPU; that count writes; that separate the copy engines from kernels; and that PM sampling accepts in one pass. Unlike replay, which collects different counters on repeated runs of a kernel, PM sampling configures the counters once and reads them continuously, so it accepts only counters the hardware can collect in a single pass; NVIDIA marks such variants of the L2 counters with the suffix _realtime, and CUPTI rejects the others when the sampler is configured. Table II lists the candidates we tested and why each was kept or rejected. Two choices that look right are wrong (Table II, rows 2 and 3). The counter of all L2 reads, lts__t_sectors_op_read, includes hits, which are served by the L2 and never reach memory, so it overstates traffic whenever data is reused; lts__t_sectors_op_read_lookup_miss counts only the reads that leave the GPU. The aperture counters, such as lts__t_sectors_aperture_device and lts__t_sectors_aperture_sysmem, would split traffic into GPU buffers and CPU buffers; Nsight Compute can read them by replay, but PM sampling rejects them, so they cannot be sampled live.

## III. MEASUREMENT METHOD

**The five counters.** Three counters measure traffic by source, and two give totals over all sources, so the totals already include the first three and must not be added to them. Copies are counted by lts__t_sectors_srcunit_ce. Kernel reads are counted by lts__t_sectors_srcunit_tex_op_read_lookup_miss_realtime, and kernel writes by lts__t_sectors_srcunit_tex_op_write_realtime. The total is the sum of lts__t_sectors_op_read_lookup_miss_realtime and lts__t_sectors_op_write_realtime. Each is summed over all L2 slices.

**Conversion.** With $S_x$ the sectors counted by counter $x$ in an interval,

$$B_{\mathrm{kread}} = 32\,S_{\mathrm{tex,rd\ miss}}, \qquad B_{\mathrm{kwrite}} = 32\,S_{\mathrm{tex,wr}}, \tag{1}$$

$$B_{\mathrm{copy}} = 32\,S_{\mathrm{ce}}/2, \qquad B_{\mathrm{L2}} = 32\,(S_{\mathrm{rd\ miss}} + S_{\mathrm{wr}}). \tag{2}$$

$B_{\mathrm{L2}}$ is the total GPU memory traffic observed at L2, our estimate of the payload carried over C2C. The copy engines sit on the GPU die, while both the source and the destination of a copy sit in LPDDR5X, so a copy engine reads each byte across C2C and writes it back across C2C. The copy counter sees both passes, which is why $B_{\mathrm{copy}}$ divides by two. Copying 2 GiB from host to GPU memory therefore reports 2 GiB as copies and about 4 GiB of memory traffic, which is the traffic the copy really causes. The total also includes traffic from units other than the copy engines and the SMs, for example the display engine scanning out the desktop.

**Sampling from outside.** A small reader process configures CUPTI PM sampling on the device once, then streams one sample every 10 ms with its interval and five values. It runs no GPU work and does not attach to the measured program, so a program can be observed without rebuilding or instrumenting it. It records the GPU sample clock together with the host clock every second; on the GB10 they agree within 528 ns (spread 648 ns), so samples join with host side power and energy logs. When the GPU is mostly idle, samples last longer than requested (median 22 ms); every sample covers its own interval, so totals are unaffected. To total a phase between two host timestamps, a sample that straddles a boundary is split in proportion to the time it spends on each side. This assumes the traffic within that sample was uniform, so the fraction of each total that came from split samples is reported with it; for a short phase measured from few samples this fraction shows how much of the result rests on the assumption. The counters are device wide: they include every process on the GPU. To remove background traffic, such as the desktop’s, we measure the idle GPU’s traffic rate just before the work and subtract that rate over the work’s duration, as is done for idle power in energy measurement [6]:

$$B_{\mathrm{net}} = B_{\mathrm{run}} - (B_{\mathrm{idle}}/t_{\mathrm{idle}})\,t_{\mathrm{run}}. \tag{3}$$

This assumes the background stays at its idle rate, so $B_{\mathrm{net}}$ is an estimate, and raw values are always kept.

**Systems.** We used an Acer Veriton GN100 (Linux 6.17.0-1021-nvidia) and an NVIDIA DGX Spark (Linux 6.17.0-1026-nvidia), both with driver 580.159.03, CUDA 13.0 and Nsight Compute 2025.3.1.0. The GN100 was dedicated to the measurements, with a desktop running; the DGX Spark is a shared machine without a desktop.

**Validation design.** A test program moves an exact volume with CUDA’s own operations: cudaMemcpy from host to GPU and back (copy engines), cudaMemset (kernel writes), and a GPU to GPU copy, which the driver performs with a kernel that reads and writes. For each, the reader measures the window in which the work ran, subtracts the background, and compares with the known volume; each check runs three times and reports the middle value.

Fig. 2. (a) Error of the measured against the known volume on both systems: copies into (Cp in) and out of (Cp out) GPU memory, 2 GiB each; kernel writes (K wr) and reads (K rd), 4 GiB each. (b) One request to a vLLM server (Mistral 7B, 1,510 prompt tokens, 200 generated): prefill reads the weights about 2.9 times in 0.40 s; decode reads 13.47 GiB per token, while its writes and copies stay near zero.

## IV. RESULTS

**Known volumes.** Measured and known volumes agree within 0.28% on the GN100 and within 0.005% on the DGX Spark, the rounding limit of our ratios (Fig. 2a). The DGX Spark runs no desktop, so during a check nothing but the test program moves memory; the GN100’s larger error comes from its desktop, as the read check shows. Copies in both directions and kernel writes measure 1.0000, 1.0000 and 1.0000 of the known volume on the GN100 and 1.0000, 1.0000 and 1.0000 on the DGX Spark; kernel reads measure 0.9972 and 1.0000. Because the desktop’s screen updates read memory, the read check is the hardest on the GN100, and its error of 0.28% is the largest of all checks; without background subtraction its error would be larger, and the small negative error that remains shows that the desktop’s bursty background is subtracted only approximately. Three further properties support reading the counts as traffic. First, they track the volume moved, not the number of copies: 2 GiB copied as 8 × 256, 4 × 512 or 16 × 128 MiB gives 2.0141 to 2.0158 GiB, the excess being the program’s 15 MiB of CUDA start up copies. Second, they exclude reuse: rereading a 16 MiB buffer, which fits in L2, gives read misses of 0.0012 of the bytes read. Third, the total follows the path: on the GN100, a whole run that copies 4 GiB from one GPU buffer to another gives 8.8 GiB of memory traffic, 4 GiB read and 4 GiB written by the copy, 0.5 GiB written by the program clearing its buffers, and the rest from the desktop and CUDA start up; on a discrete GPU, none of it would cross the host link. Copies issued by PyTorch, observed from outside, measure 3.9999 GiB for 4 GiB.

Two properties of the L2 counts, found with Nsight Compute, also bear on their use. They count distinct 32 B sectors, not requested bytes: in all tested access patterns the count stayed within 0.19% of the sectors touched. Writes to pageable memory produced 15.2% more write sectors than expected, with about 110 MB of extra read sectors per 256 MiB pass, on both systems; we have not established whether this is extra traffic or a counting effect, so traffic should be compared only between workloads that use the same allocation type. The separate reader does not measurably slow the program: timed 20 times with and without the reader, a GPU job moving 8 GiB changed its median time by at most 0.53% on the two systems, within the spread between repeated runs (at least 2%). The released tool passed all 19 of its tests on both systems, covering installation, sampling, known volumes, phases, LLM observation and clean removal; each is listed with its command and result in the artifact’s test matrix [5].

TABLE III

DECODE TRAFFIC PER TOKEN: EXPECTED FROM MODEL SIZES AND MEASURED FROM OUTSIDE THE SERVER.

| **Case** | **Expected** | **Measured** |
|---|---|---|
| Qwen3 4B, short prompt | all weights: 7.49 | 7.52 |
| Mistral 7B, short prompt | all weights except the unused rows of the embedding table: 13.25 | 13.26 |
| Mistral 7B, 1,510 prompt tokens | row above plus the KV cache of 1,510 tokens at 128 KiB each: 13.45 | 13.47 |

All values in GiB per generated token. Expected values ignore activations and small tensors.

**An LLM server observed from outside.** Fig. 2b shows one request to a vLLM server running Mistral 7B (13.50 GiB of weights), measured without changing the server. During decode the GPU reads 13.47 GiB per token, moves 226 GB/s of reads plus writes, and generates 15.5 tokens/s: each token reads all weights except the unused rows of the embedding table, plus the KV cache of the 1,510 earlier tokens, 128 KiB each (Table III). Prefill reads 38.2 GiB in 0.40 s, about 2.9 passes over the weights for a prompt of 1,510 tokens, consistent with processing the prompt in chunks, and writes 7.9 GiB. Copies are zero throughout: after loading, inference moves its data through kernels only. The decode rate is about 83% of the 273 GB/s that NVIDIA specifies for the GB10’s memory [4], consistent with decode being constrained by memory bandwidth on this system. Table III also adds a second model, Qwen3 4B, and sets each measurement against what the model sizes predict. The expectation ignores activations and small tensors, so we read the agreement as evidence that decode streams the weights and the KV cache, not as an exact test. Prefill behaves differently: its reads and writes together run at 125 GB/s, about half the rate of decode, yet it reads the weights several times, because each chunk of the prompt reuses them across many tokens and spends more of its time computing. Its 7.9 GiB of writes are mostly the KV cache and activations of the prompt; decode writes little. Between requests the server is not silent; its idle traffic, measured before the request, is removed by the baseline.

## V. DISCUSSION, LIMITATIONS, AND CONCLUSION

**Summary of findings.** On the GB10, GPU memory traffic is visible only from the GPU side, at its L2. Without these counters, the bytes that kernels move, which are nearly all of the traffic of LLM inference, cannot be measured live; with them, an unmodified server shows decode streaming its weights and KV cache once per token, near the memory’s specified limit. Studies of unified CPU and GPU memory on Grace Hopper [7] and MI300A [10] rely on counters the GB10 does not expose, and GB10 studies measure traffic per kernel with Nsight Compute [11]. CUPTI PM sampling was designed to run inside the profiled program [3], and SMMU counters monitor translation [1]; our contribution is to establish which counters track traffic and to sample them from a separate process.

**Limitations.** The counters measure traffic observed at L2, not bytes on the C2C wire, which would include protocol overhead and translation traffic; reading them as C2C payload relies on where NVIDIA places the memory controllers [8], with which our known volume checks agree. The L2 is a write back cache, so data written repeatedly before eviction may be counted more often than it reaches memory, a case our checks do not test. The counts are device wide, exclude CPU memory traffic, and allow one reader at a time; and we validated two systems with one driver.

**Conclusion.** The GB10 exposes no C2C traffic counter, yet five L2 counters, sampled from a separate process, measure its GPU memory traffic live, split into copies and kernel reads and writes. Joined with power samples on the same host clock, they open the energy per byte of GPU memory traffic to measurement [6], and the study of how inference slows CPU work in the shared memory. The tool and data are released as open source [5].

## REFERENCES

- [1] Arm Limited. Arm system memory management unit architecture specification, SMMU architecture version 3 (IHI 0070). https://developer.arm.com/documentation/ihi0070/latest. Accessed 2026-11-04.

- [2] NVIDIA. Nsight compute: Kernel profiling guide. https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html. Accessed 2026-11-04.

- [3] NVIDIA. CUPTI: PM sampling. CUDA Toolkit Documentation, CUPTI User’s Guide, 2025.

- [4] NVIDIA. DGX Spark user guide: Hardware overview, 2025.

- [5] Deepak Panigrahy and Sirisha Kota. pravaha-mem: live GPU memory traffic over NVLink C2C on the NVIDIA GB10, 2026.

- [6] Deepak Panigrahy, Aakash Tyagi, Stephen Abkin, David Kebo Houngninou, and Rabi Mahapatra. Energy per successful goal: Goal-level energy accounting for agentic AI systems. arXiv:2605.22883, 2026.

- [7] Gabin Schieffer, Jacob Wahlgren, Jie Ren, Jennifer Faj, and Ivy Peng. Harnessing integrated CPU-GPU system memory for HPC: a first look into Grace Hopper. In _Proc. 53rd International Conference on Parallel Processing (ICPP)_ , pages 199–209. ACM, 2024.

- [8] Andi Skende. NVIDIA’s GB10 SoC: AI supercomputer on your desk. In _2025 IEEE Hot Chips 37 Symposium (HCS)_ , Stanford, CA, USA, 2025. Slides: https://www.hc2025.hotchips.org/assets/program/conference/day2/21_nvidia_skende_final.pdf.

- [9] The Linux Kernel documentation. NVIDIA Tegra SoC uncore performance monitoring unit (PMU). https://www.kernel.org/doc/html/latest/admin-guide/perf/nvidia-pmu.html. Accessed 2026-11-04.

- [10] Jacob Wahlgren, Gabin Schieffer, Ruimin Shi, Edgar A. León, Roger Pearce, Maya Gokhale, and Ivy Peng. Dissecting CPU-GPU unified physical memory on AMD MI300A APUs. arXiv:2508.12743, 2025.

- [11] Yifan Zhu, Yekai Pan, and Chen Ding. Sawtooth wavefront reordering: Enhanced CuTile FlashAttention on NVIDIA GB10. arXiv:2601.16032, 2026.
