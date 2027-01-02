# StreamDQ: Near-Memory Weight DeQuantization in Custom HBM for Scalable AI Inference Acceleration

> **Paper metadata**
>
> - **Authors:** Minki Jeong, Daegun Yoon, Soohong Ahn, Seungyong Lee, Nameun Kang, Hyeonseok Ju, Ieryung Park, Joonseop Sim, Youngpyo Joo, Hoshik Kim
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-07-09
> - **Identifier:** arXiv:2607.08993v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2607.08993v1)
> - **Ingest source:** `README/Papers/pdfs/streamdq-near-memory-weight-dequantization-in-custom-hbm-for-scalable-ai-inference-acceleration.pdf` ([PDF](https://arxiv.org/pdf/2607.08993))
> - **Source SHA-256:** `60e848f5e218f7dad9ec552b1ad3b11650788cbfc888f98864a7a04cf9560aa8`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Expand a figure to see its extracted plot labels. These preserve the PDF text layer, not the spatial association of tick marks and curves. Use the original plots to read a value. Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — E · Which operations keep useful traffic below the streaming rate?
- [MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models](./marlin-mixed-precision-auto-regressive-parallel-inference-on-large-language-models.md) — Compare load costs with unpack, scale and occupancy limits.

---

# StreamDQ: Near-Memory Weight DeQuantization in Custom HBM for Scalable AI Inference Acceleration

Minki Jeong

SK Hynix Icheon, South Korea minki.jeong@sk.com

Daegun Yoon

SK Hynix Icheon, South Korea daegun.yoon@sk.com

Soohong Ahn

SK Hynix Icheon, South Korea soohong.ahn@sk.com

Seungyong Lee

SK Hynix Icheon, South Korea seungyong.lee@sk.com

Nameun Kang

SK Hynix Icheon, South Korea nameun.kang@sk.com

Hyeonseok Ju

SK Hynix Icheon, South Korea hyeonseok.ju@sk.com

Ieryung Park

SK Hynix Icheon, South Korea ieryung.park@sk.com

Joonseop Sim

SK Hynix Icheon, South Korea joonseop.sim@sk.com

Youngpyo Joo

SK Hynix Icheon, South Korea youngpyo.joo@sk.com

Hoshik Kim

SK Hynix Icheon, South Korea hoshik.kim@sk.com

Permission to make digital or hard copies of all or part of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for components of this work owned by others than the author(s) must be honored. Abstracting with credit is permitted. To copy otherwise, or republish, to post on servers or to redistribute to lists, requires prior specific permission and/or a fee. Request permissions from permissions@acm.org.

© 2018 Copyright held by the owner/author(s). Publication rights licensed to ACM.

## Abstract

As large language models (LLMs) scale, their memory and computation demands have grown substantially, making weight-only quantization a widely adopted technique for reducing model size with minimal accuracy loss. However, on current GPUs, CUDA-core-based dequantization introduces substantial instruction overhead, on-chip traffic, and pipeline stalls, making it a major bottleneck for high-throughput, cloud-scale LLM serving. To address these limitations, we propose StreamDQ, a lightweight architectural enhancement that enables on-the-fly dequantization in the memory subsystem for high-throughput, large-batch LLM inference. StreamDQ integrates compact DeQuantization Blocks (DQBs) into the base die of high-bandwidth memory (HBM) and performs inline dequantization on standard memory loads. A lightweight sideband tag on each memory read request selects the dequantization mode while preserving conventional load semantics. By relocating dequantization to the memory side, StreamDQ eliminates GPU-side CUDA-core-based dequantization, thereby reducing on-chip traffic on the GPU and avoiding extra HBM write-back and reload of dequantized weights at large batch sizes. Our evaluation shows that StreamDQ achieves up to 7.08× speedup and 90.23% lower energy for mixed-precision GEMM, with only 0.127 mm<sup>2</sup> area and 0.355 W power overhead per DQB in a 12 nm CMOS process. For end-to-end LLM inference, StreamDQ reduces latency by up to 54.68% and improves decode throughput by up to 2.20×.

**_Keywords:_** LLM, Quantization, Dequantization, Inference, Custom HBM

**ACM Reference Format:**

Minki Jeong, Daegun Yoon, Soohong Ahn, Seungyong Lee, Nameun Kang, Hyeonseok Ju, Ieryung Park, Joonseop Sim, Youngpyo Joo, and Hoshik Kim. 2018. StreamDQ: Near-Memory Weight DeQuantization in Custom HBM for Scalable AI Inference Acceleration. In _Proceedings of Make sure to enter the correct conference title from your rights confirmation email (Conference acronym ’XX)._ ACM, New York, NY, USA, 15 pages. https://doi.org/XXXXXXX.XXXXXXX

## 1 Introduction

Large Language Models (LLMs) have achieved remarkable success across a wide range of natural language processing tasks [45, 57, 67], driven largely by empirical scaling laws that correlate model size with performance [11, 31]. However, this rapid growth substantially increases computation and memory demands during inference, where billions of parameters must be fetched and processed in real time. As a result, data movement becomes a major source of latency, energy consumption, and deployment cost, making efficient LLM serving increasingly challenging [40].

**Figure 1.** DeQuantization (DQ) overhead in LLaMA-3.1-8B-Instruct inference (W4A16) and tensor-core utilization: (a) DQ overhead as a fraction of inference time ("len = x" denotes both the input and output sequence lengths). (b) Absolute DQ elapsed time. (c) Tensor-core utilization of FP16 fpGEMM and W4A16 mpGEMM with a 4096×4096 weight matrix.

<details>
<summary>Figure 1 labels (PDF page 2, text layer)</summary>

```text
Batch size
(a)
Batch size
(b)
0 20 40 60 80 100
1 32 512
FP16 W4A16
TC util. (%)
Overhead (%)
Elapsed time (s)
Batch size
(c)
25 35 45 55 65 75 85
1 2 4 8 16 32 64 128 256 512
len=1024 len=128 len=32
05 10 15 20 25 30 35 40
1 2 4 8 16 32 64 128 256 512
len=1024 len=128 len=32
```

</details>

Quantization [13, 17, 22, 23, 43, 54, 63] is a widely adopted technique for mitigating these costs by representing model weights and activations in reduced precision. It maps high-precision floating-point data (e.g., FP32) into compact integer or lower-precision floating-point formats (e.g., INT4 or FP8), and the corresponding quantization and dequantization can be expressed as

$$\mathit{Quant}(x) = \mathrm{round}\left(\frac{x}{s}\right) + z, \qquad \mathit{Dequant}(x) = (x - z) \cdot s \tag{1}$$

where _𝑠_ and _𝑧_ denote the scaling factor ( _𝑆_ ) and zero-point offset ( _𝑍_ ), respectively [24]. By reducing memory footprint and improving bandwidth utilization, quantization is beneficial for transformer-based LLMs [58], where linear layers dominate both computation and memory traffic due to extensive general matrix multiplication (GEMM) operations [15, 26, 58, 71]. Thus, improving GEMM efficiency is critical for reducing inference latency and energy.

Existing quantization techniques can be broadly categorized into weight-activation quantization and weight-only quantization. Weight-activation quantization [18, 44, 61, 64, 66, 69] jointly reduces the precision of both weights and activations (e.g., W8A8 using INT8 weights and activations), enabling fully low-precision GEMM execution on tensor cores. However, activation quantization is highly sensitive to outlier values, often causing notable accuracy degradation. LLM.int8 [18] addresses this by preserving activation outliers in FP16, while SmoothQuant [64] shifts the burden of outliers from activations to weights to enable more stable quantization. Although effective, these methods introduce non-trivial system complexity and compile-time overhead, limiting their scalability and practicality for cloud-scale LLM serving.

In contrast, weight-only quantization [19, 20, 26, 27, 37, 41, 43, 50] retains high-precision activations while quantizing only static weights offline (e.g., W4A16), and remains highly effective in practice because model weights dominate both the memory footprint and bandwidth demand of LLM inference. This approach provides substantial memory and bandwidth savings with minimal accuracy loss, but it exposes a fundamental architectural inefficiency: current GPUs generally lack native support for weight-only mixed-precision GEMM (mpGEMM), such as INT4×FP16. Consequently, dequantization is typically executed on CUDA cores prior to GEMM, introducing significant instruction overhead, on-chip data movement, and pipeline stalls that become more pronounced under high-throughput workloads. As illustrated in Fig. 1-(a), dequantization accounts for up to 40–80% of total inference latency across batch sizes in LLaMA-3.1-8B-Instruct (W4A16). Although its absolute execution time remains relatively stable, as shown in Fig. 1-(b), its latency contribution remains substantial, making dequantization a major performance bottleneck.

To mitigate redundant off-chip memory accesses, frameworks such as vLLM [40] fuse dequantization and GEMM into a single kernel using shared memory. While this fusion reduces HBM traffic, it introduces a compute imbalance: tensor-core GEMM must wait for CUDA-core dequantization to complete, lowering overall tensor-core utilization relative to FP16 full-precision GEMM (fpGEMM), as illustrated in Fig. 1-(c). Consequently, fused kernels are effective mainly in memory-bound or small-batch regimes, but become less efficient under compute-bound conditions. In large-batch settings, limited on-chip storage capacity (e.g., shared memory) and the compute imbalance often motivate frameworks to split dequantization and GEMM into separate kernels. However, this reintroduces costly HBM write-back and reload operations for intermediate dequantized weights, as shown in Fig. 2-(a).

**Figure 2.** Overview of mpGEMM under weight-only quantization, comparing (a) the conventional GPU-based workflow and (b) the proposed StreamDQ-based workflow.

<details>
<summary>Figure 2 labels (PDF page 2, text layer)</summary>

```text
Quantized
Weights
Input Activations
Output Activations
Output Activations Quantized
Weights
Dequantized
Weights
Dequantized
Weights
Input Activations
(1) Load (ld)
Write-back
for small batch
(5) Load (ldmatrix) (7) Write
(1) Load (ld)
(5) Load (ldmatrix)
Quantized Weights
Input Activations
Output Activations
Output Activations Dequantized
Weights
Input Activations
Tensor
Cores
(1) Load (ld) dequantized weights
(2) Load (ldmatrix) (4) Write
(1) Load (ld)
(2) Load (ldmatrix)
(a) Conventional mixed-precision GEMM
SM in GPU
(b) StreamDQ mixed-precision GEMM
Registers
HBM
DeQuantization Blocks
Dequantized
Weights
Input Activations Shared Memory
CUDA Core Bypass
(4) Load (ld) dequantized weights
(3) Write
Tensor
Cores
CUDA Cores
Dequantized
Weights
Input Activations
CUDA Cores
Shared Memory
(2) Dequantize (6) GEMM (mma) (3) GEMM (mma)
Weight dequantization path for large-batch inference Weight dequantization path for small-batch inference Weight dequantization path for inference SM in GPU
```

</details>

Prior studies have sought to reduce dequantization overhead through both hardware [19, 26] and software [20, 27, 37, 41, 43, 50] optimizations. Hardware approaches such as AnDa [19] and FIGNA [26] introduce dedicated FP-INT GEMM units or specialized processing elements to avoid explicit dequantization. Although effective, these designs require intrusive GPU modifications, including new instruction formats and processing-element (PE) designs, limiting scalability and backward compatibility.

In contrast, software approaches preserve hardware transparency, but often rely on specialized kernels. For example, GPTQ [20] uses customized FP-INT GEMM kernels, while LUT-GEMM [50] replaces arithmetic operations with lookup-table-based computations. Depending on the method, they may still require non-trivial quantization-dependent kernel tuning or activation-specific LUT generation, which continue to limit their benefits in high-throughput or large-batch cloud inference.

To address these limitations, we propose StreamDQ, a lightweight architectural enhancement for weight-only quantized LLM inference in large-batch, cloud-scale scenarios. As illustrated in Fig. 2-(b), StreamDQ performs on-the-fly dequantization in the memory subsystem by integrating DeQuantization Blocks (DQBs) into the HBM base die. Each DQB performs dequantization on the memory-read path for standard loads using a lightweight sideband tag while preserving conventional load semantics. Although StreamDQ follows the general idea of near-memory processing (NMP) [10, 25, 33, 55, 70], it avoids key integration overheads of prior GPU-based NMP designs by operating only on weight data and the corresponding _𝑆_ / _𝑍_ metadata placed within the same pseudo-channel after the GPU’s existing address translation. This avoids runtime data relocation and near-memory VA-to-PA (virtual address-to-physical address) translation overhead. Such integration is becoming increasingly practical because the HBM base die, traditionally fabricated using DRAM process technologies in early generations (e.g., HBM1 and HBM2), has begun adopting more advanced logic technologies in newer designs (e.g., custom HBM for HBM4) [29, 36, 56], making it increasingly feasible to integrate lightweight compute logic into the HBM base die within practical power, area, and thermal constraints [12, 21]. In this design, the DQB supports multiple quantized-to-dequantized format conversions (e.g., INT4→FP16 and INT8→BF16) through configurable datapaths. It returns dequantized weights through the standard load-response path, allowing tensor-core GEMM to proceed without CUDA-core-based dequantization and improving tensor-core utilization. By offloading dequantization and type conversion to the HBM base die, StreamDQ reduces GPU-side instruction overhead and on-chip traffic. In large-batch regimes with separate dequantization and GEMM kernels, it also avoids extra HBM write-back and reload of intermediate dequantized weights.

StreamDQ can be integrated into existing GPU inference frameworks with modest runtime and GPU-side support, without requiring intrusive changes to the GPU compute datapath. By relocating dequantization to the memory subsystem, StreamDQ tightly couples dequantization with memory access, enabling high-throughput and energy-efficient LLM inference.

This work makes the following contributions:

- We propose StreamDQ, a lightweight architecture for weight-only quantized LLM inference that performs on-the-fly dequantization in the memory subsystem. It reduces GPU-side dequantization overhead and avoids extra HBM write-back and reload of dequantized weights in large-batch execution with separate dequantization and GEMM kernels.

- StreamDQ uses a lightweight sideband tag on standard memory read requests and integrates a DQB on each HBM pseudo-channel read path while preserving conventional load semantics, requiring minimal GPU-side changes.

- StreamDQ supports multiple quantized-to-dequantized format conversions (e.g., INT4→FP16 and INT8→BF16) with high area and power efficiency, enabling flexible deployment across diverse LLM configurations.

- Unlike conventional NMP designs, StreamDQ performs dequantization using only weights and their corresponding _𝑆_ / _𝑍_ metadata within the same pseudo-channel, avoiding cross-pseudo-channel communication and near-memory VA-to-PA translation overhead while operating within practical HBM base-die power, area, and thermal constraints.

**Figure 3.** Quantization granularity for weight-only quantization (per-tensor, per-channel, and per-group).

<details>
<summary>Figure 3 labels (PDF page 3, text layer)</summary>

```text
Each tensor (T) has its own
S/Z pair
(a) Per-tensor quantization
Each channel (c) has its own
S/Z pair
(b) Per-channel quantization
Each group (G) has its own
S/Z pair
(c) Per-group quantization
Group size
T0 C0 C1 C2 ... ... ... ...
G0
G1
G2
G3
...
...
...
...
G4
G5
G6
G7
...
...
...
...
...
...
...
...
...
...
...
...
...
...
...
...
```

</details>

## 2 Background

### 2.1 Quantization Granularity

Low-bit weight quantization differs not only in bit-width but also in the granularity at which the scaling factor ( _𝑆_ ) and zero-point ( _𝑍_ ) are defined. This granularity affects both quantization accuracy and how _𝑆_ / _𝑍_ metadata are accessed during dequantization. Common schemes include per-tensor, per-channel, and per-group quantization, as shown in Fig. 3.

1. **Per-Tensor Quantization.** A single _𝑆_ / _𝑍_ pair is shared by the entire weight tensor (T). This minimizes metadata, but can reduce accuracy at low precision because a single quantization range must represent the entire tensor.

2. **Per-Channel Quantization.** One _𝑆_ / _𝑍_ pair is assigned per output channel (C), improving accuracy at the cost of higher metadata and channel indexing during dequantization.

3. **Per-Group Quantization.** Each output channel is partitioned into fixed-size groups of _𝐺_ elements, and each group shares one _𝑆_ / _𝑍_ pair. This better captures local weight-distribution variations and typically improves accuracy at low bit-widths, but requires more _𝑆_ / _𝑍_ metadata and efficient group-level metadata access.

**Figure 4.** Comparison of dequantization workflows in (a) conventional GPU-based systems and (b) StreamDQ.

<details>
<summary>Figure 4 labels (PDF page 4, text layer)</summary>

```text
S Z
FP16
Iter N-1
Quantized
Weight
(WQ)
INT8
to FP32
S
Activation
(A)
Quantized
Weight
(WQ)
(WQ-z)*s
FP32
to FP16
Weight
(WDQ)
Output
(O) FP32 FP16
FP16
CUDA core
OF
FP32 S Z
FP16
Iter 0 Dequantization
WQ
INT8
to FP32
S Z
A
WQ (WQ-z)*s
FP32
to FP16 WDQ OI FP32 FP16
FP16
CUDA core Tensor core
Intermediate Outputs (OI)
Final Outputs (OF)
Dequantized Weights (WDQ) Quantized Weights (WQ)
Quantized Weights (WQ)
Activations
(A)
WQ S Z
FP16
Iter N-1
S
Activation
(A)
Quantized
Weight
(WQ)
(WQ-z)*s
FP32
to FP16
Weight
(WDQ)
Output
(O) FP32 FP16
FP16
OF
FP32 S Z
FP16
A
WDQ OI FP16
FP16
Tensor core
Intermediate Outputs (OI)
Final Outputs (OF)
Dequantized Weights (WDQ) Quantized Weights (WQ)
Activations
(A)
WQ
Dequantization
HBM
Iter 0
(a) Conventional GPU-based systems (INT8 weights FP16 activations)
(b) StreamDQ systems (INT8 weights FP16 activations)
CUDA core bypass
Additional HBM accesses at this point for larger batch sizes
```

</details>

In low-bit LLM weight-only quantization, per-group quantization is commonly used because it provides a favorable trade-off between accuracy and metadata overhead [20, 43]. Accordingly, the remainder of this paper focuses on fixed-size per-group quantization and handles _𝑆_ / _𝑍_ at group granularity.

### 2.2 Weight-Only Quantized GEMM in Current GPU-based Systems

In current GPU-based systems, weight-only quantized GEMM requires runtime dequantization of weights before tensor-core GEMM [9, 44]. As illustrated in Fig. 4-(a), quantized weights are first converted from the stored low-precision format to a higher-precision format, typically FP32 to preserve numerical accuracy, then dequantized using scaling factors and zero-points (Eq. 1), and finally converted to the target compute format (e.g., FP16) before being consumed by tensor cores. Both type-conversion steps, along with the dequantization step, are executed on CUDA cores.

This software-based flow is inefficient because CUDA cores provide much lower throughput and energy efficiency than tensor cores. On NVIDIA A100 GPUs, for example, a CUDA core operation can be up to 50× more costly than a tensor core operation [44], leading to pipeline stalls and reduced overall throughput. In large-batch regimes, frameworks may further separate dequantization and GEMM into different kernels to improve tensor-core utilization, but this introduces additional HBM write-back and reload traffic for intermediate dequantized weights, as shown in Fig. 4-(a).

As shown in Fig. 4-(b), StreamDQ instead performs on-the-fly dequantization in the memory subsystem. By dequantizing weights inline with memory loads, it bypasses CUDA cores, reduces GPU-side dequantization overhead and on-chip traffic, and eliminates redundant off-chip traffic from intermediate dequantized-weight write-back and reload in large-batch regimes.

**Figure 5.** Overall architecture of StreamDQ.

<details>
<summary>Figure 5 labels (PDF page 4, text layer)</summary>

```text
(a) GPU/SoC – HBM System Floorplan (b) Vertical Stack Cross-section
Customer
SoC
GPU/SoC Die C-HBM Base-Die
D2D PHY
DQB
...
DQB DQB
MC MC MC
...
TSV
DA
D2D PHY
Adapter/NoC
HBM Basedie GPU/SoC Die
Silicon Interposer
Package Substrate
PCB Board
D2D D2D TSV MC DQB
HBM Core Die
```

</details>

**Table 1.** Region-lookup-table size (16 B per entry), assuming one table entry per quantized linear layer. QL and DB denote quantized linear layers and decoder blocks, respectively.

| Model | QLs per DB | DBs | Entries | Lookup-table size |
|---|---|---|---|---|
| Llama-3.1-8B [57] | 7 | 32 | 224 | 3.5 KB |
| Qwen3-8B [65] | 7 | 36 | 252 | 3.9 KB |
| Mistral-7B [28] | 7 | 32 | 224 | 3.5 KB |

## 3 StreamDQ Architecture

### 3.1 StreamDQ Architecture Overview

Fig. 5 illustrates the overall architecture of StreamDQ. StreamDQ is designed as a practical extension to custom HBM (C-HBM) systems [12, 56], with the DeQuantization Block (DQB) integrated into the HBM base die rather than in the GPU compute datapath. As shown in Fig. 5-(b), each DQB resides within the vertical HBM stack and interfaces with the GPU/SoC die through the standard D2D PHY link, while accesses to the stacked DRAM dies proceed through the memory controller (MC) and TSVs. This organization preserves the conventional HBM access path and remains compatible with established HBM packaging schemes, without disruptive changes to the packaging hierarchy.

To minimize GPU-side modifications, StreamDQ uses a lightweight sideband tag on each memory read request to steer DQB operation without modifying the effective address. This mechanism enables on-the-fly dequantization for standard memory loads, after which the dequantized data is returned through the normal memory response path for tensor-core GEMM execution. Thus, StreamDQ eliminates GPU-side CUDA-core-based dequantization for tagged weight loads while preserving conventional load semantics.

Overall, StreamDQ is designed to operate within the area, power, and thermal constraints of the HBM base die. A DQB is integrated on the read path of each pseudo-channel MC, enabling local on-the-fly dequantization using pseudo-channel-local weights and their corresponding _𝑆_ / _𝑍_ metadata. Each DQB supports multiple quantized weight formats through configurable conversion logic, providing flexible precision support with modest hardware cost.

**Figure 6.** GPU-side support for sideband tag generation using a region-lookup table.

<details>
<summary>Figure 6 labels (PDF page 5, text layer)</summary>

```text
(3)Sideband tag
GPU/SoC side support
Load Request Path (MMU, L2 cache ...)
SM
(4) Request
Formation
LSU
Tag Generation Logic (Region metadata lookup)
Region Lookup Table
VA
(1) Virtual address (VA)
AGU
DQB
HBM
(5) Memory load request
Tag Metadata field Virtual address
Tag is inserted here if unused
metadata bits are available
(2)
Tag bits (ex, 3bit) Region size VAS (8B)
3'b100 (INT4 -> FP16) 28 (MB) 0x8000 ... 0000
... ... ...
```

</details>

### 3.2 Sideband Tagging for Dequantization Control

StreamDQ enables near-memory dequantization by attaching a compact sideband tag to read requests targeting registered quantized-weight regions. The DQB decodes this few-bit tag to select either bypass or a specific conversion mode (e.g., INT4→FP16). The tag is carried via spare metadata bits in the existing protocol or through a minimal extension to the internal request path. Because the tag is independent of the address, StreamDQ preserves the effective address and requires no ISA-visible changes.

**Tag Generation and GPU-Side Support.** As shown in Fig. 6, StreamDQ uses a region-lookup table initialized by a privileged runtime layer during model deployment. Each 16 B entry stores a region start address ( _𝑉𝐴𝑠_ ), region size, and tag bits. When an SM issues a load, tag-generation logic checks the virtual address from the address generation unit (AGU) against this table and, upon a match, attaches the corresponding sideband tag to the load request. The tag indicates either bypass or a specific conversion mode, while store operations are always issued without tags. Because this mechanism adds region lookup and propagation of a few tag bits on the request control path, it requires modest GPU-side support and does not alter the standard load path, GPU compute datapath, or conventional load/store semantics.

**Region Lookup Table Overhead Analysis.** The region-lookup table requires only 3.5–3.9 KB for the evaluated models (Table 1), assuming one registered quantized-weight region per quantized linear layer. This overhead can be further reduced by arranging quantized-weight regions with identical dequantization modes into larger contiguous virtual-address regions at model deployment, thereby reducing the number of table entries. If the number of entries still exceeds hardware capacity, the table can be reprogrammed at layer-group boundaries, potentially using overlap mechanisms (e.g., double-buffering) to reduce reprogramming overhead. Because such updates are infrequent relative to the large number of memory requests issued between them, their overhead can be amortized over end-to-end inference. Even without these optimizations, the required table remains modest relative to on-chip storage resources in modern GPUs.

**Figure 7.** Example of a pseudo-channel-aware layout in StreamDQ, where quantized weight groups and their per-group _𝑆_ / _𝑍_ metadata are reorganized to reside within the same pseudo-channel for local dequantization.

<details>
<summary>Figure 7 labels (PDF page 5, text layer)</summary>

```text
WBA
(c) G/S/Z layout example across pseudo-channels in StreamDQ (INT4 quantization, group size = 128, interleaving granularity = 128B, # of PCs = 4)
(a) G/S/Z memory layout of existing frameworks in VA Space
(b) G/S/Z memory layout example of
StreamDQ in VA Space
G0 G1 G8 G9
GN-8 GN-7
...
Z0 Z1 Z8 Z9 ... Z505 ...
PC #0
...
G6 G7 G14 G15
GN-2 GN-1
...
Z6 Z7 Z14 Z15 ... Z511 ...
PC #3
S0 S1 S8 S9 ... S121 S6 S7 S14 S15 ... Z127
...
...
Contiguous
Non-Contiguous
G0 G1 G2 G3 G4 G5 ...
Z0 Z1 Z2 Z3 Z4 Z5 ...
S0 S1 S2 S3 S4 S5 ...
Non-Contiguous
G0 G1 G2 G3 G4 G5 ...
Z0 Z1 Z8 Z9 Z16 Z17 ...
S0 S1 S8 S9 S16 S17 ...
Contiguous
ZBA
Example of G/S/Z width
= 64B (INT4 * 128)
= 0.5B (INT4)
= 2B (FP16)
GN
ZN
SN
SBA
Interleaving granularity
```

</details>

**Table 2.** _𝑆_ / _𝑍_ replication overhead (%) relative to the total storage footprint of weights and their corresponding _𝑆_ / _𝑍_ metadata, across interleaving granularity ( _𝐼𝐺_ ), group size, and quantization bit width, assuming _𝑍_ matches the weight precision and _𝑆_ is 16-bit.

| Quantization | 4-bit |  |  | 8-bit |  |  |
|---|---|---|---|---|---|---|
| IG | 64 | 128 | 256 | 64 | 128 | 256 |
| Group size = 64 | 0 | 0 | 0 | 0 | 0 | 0 |
| Group size = 128 | 0 | 0 | 0 | 2.29% | 0 | 0 |
| Group size = 256 | 1.92% | 0 | 0 | 3.47% | 1.16% | 0 |

### 3.3 Pseudo-Channel-Aware Layout

StreamDQ employs a pseudo-channel-aware layout for quantized weights and their _𝑆_ / _𝑍_ metadata. The goal is to ensure that each weight group ( _𝐺_ ) and its corresponding metadata are co-located within the same pseudo-channel (PC), allowing the DQB to perform near-memory dequantization without cross-PC communication.

**Motivation and Transformation.** Standard quantized layouts typically store weight groups and _𝑆_ / _𝑍_ metadata in separate contiguous arrays (Fig. 7-(a)). However, modern GPUs commonly interleave memory accesses across HBM pseudo-channels to improve memory-level parallelism. Consequently, a weight group and its _𝑆_ / _𝑍_ values may map to different PCs, requiring cross-PC accesses for dequantization.

To eliminate this overhead, StreamDQ reorganizes the weight and _𝑆_ / _𝑍_ layout at model deployment time so that each PC contains both its interleaved weight groups and the corresponding metadata required for local dequantization. For example, if _𝐺_ 0, _𝐺_ 1, _𝐺_ 8, and _𝐺_ 9 are mapped to PC #0, the corresponding ( _𝑆,𝑍_ )0, ( _𝑆,𝑍_ )1, ( _𝑆,𝑍_ )8, and ( _𝑆,𝑍_ )9 are also placed in the same PC, as shown in Fig. 7-(b) and (c). This offline transformation is performed once at deployment and introduces no runtime inference overhead.

**S/Z Replication Overhead.** If a group spans multiple PCs (e.g., due to larger _𝐺_ or smaller _𝐼𝐺_ ), StreamDQ replicates the corresponding _𝑆_ / _𝑍_ metadata across the involved PCs to preserve local dequantization. Replication overhead is modest because the metadata footprint is much smaller than that of quantized weights. Table 2 summarizes the replication overhead across quantization bit widths, interleaving granularities ( _𝐼𝐺_ ), and group sizes, relative to the total storage footprint of weights and their corresponding _𝑆_ / _𝑍_ metadata. Overall, the overhead remains small across practical configurations.

In practice, the design space for _𝐺_ and _𝐼𝐺_ is constrained by accuracy and hardware efficiency. Extremely large group sizes (e.g., _𝐺 >_ 256) are rarely used in low-bit quantization because they degrade accuracy by forcing one _𝑆_ / _𝑍_ pair to cover an excessively wide dynamic range. Similarly, _𝐼𝐺_ is typically at least 64 B in modern GPUs to align with cache-line-sized transfers and maintain burst efficiency; finer granularities increase scheduling complexity and memory stalls. Consequently, for practical LLM deployment scenarios, the overhead of _𝑆_ / _𝑍_ replication remains negligible.

**Table 3.** Fraction of _𝑆_ / _𝑍_ metadata read requests among total read requests under different group sizes and quantization bit widths, assuming _𝑍_ matches the weight precision and _𝑆_ is 16-bit.

| Group size | 4-bit (%) | 8-bit (%) |
|---|---|---|
| 64 | 7.25 | 4.48 |
| 128 | 3.76 | 2.29 |
| 256 | 1.92 | 1.16 |

### 3.4 DQB Microarchitecture

Fig. 8 illustrates the DeQuantization Block (DQB), which consists of three main components: (1) a tag parser for decoding the sideband tag, (2) an _𝑆_ / _𝑍_ request generator with an on-DQB _𝑆_ / _𝑍_ buffer, and (3) a data processing block for on-the-fly dequantization. The operation flow of StreamDQ is described in Section 3.5.

**Figure 8.** Microarchitecture of a DQB performing on-the-fly dequantization.

<details>
<summary>Figure 8 labels (PDF page 6, text layer)</summary>

```text
(6) Read response
M
C #0
(1) W read request
Weight address
(If tagged for dequantization)
S request
W request
(4) W or S or Z request Tag information
S S
W (4) W or S or Z data
Mux control
DeMux control
W
(3) S/Z Request Generator
S/Z Buffer
FSM
(2) Tag Parser
(5) Data Processing Block
(Dequantization or
Bypass)
Read Data
Buffer
Mux
DeMux
S/Z index
check
Z request
Z Z
DeQuantization block (DQB) #0
DeQuantization block (DQB) #N-1
Pseudo-Channel #0
MC #N-1
Pseudo-Channel #N-1
HBM Base-Die
...
Tag History
Buffer
Tag History
Buffer
S/Z request generate done
S/Z buffer control
HBM Core
Die
D 2 D
P H Y
```

</details>

**Tag Parser and Tag History Buffer.** For each memory read, the parser decodes the few-bit sideband tag to determine the conversion mode (e.g., INT4→BF16) or bypass. The effective address is forwarded unchanged to the memory controller. The decoded mode is stored in the tag history buffer, which steers the downstream datapath when the corresponding data returns from HBM.

**_𝑆_ / _𝑍_ Request Generator with _𝑆_ / _𝑍_ Buffer.** To supply per-group quantization parameters, each DQB includes an _𝑆_ / _𝑍_ request generator (Fig. 9) tightly coupled with a small on-DQB _𝑆_ / _𝑍_ buffer. For weight read requests tagged for dequantization, the generator computes the corresponding _𝑆_ / _𝑍_ addresses using a small per-quantized-linear-layer _𝑆_ / _𝑍_ request table. Each entry encodes the layer parameters needed to derive the corresponding metadata addresses for a given weight address within the same pseudo-channel, including the weight base address (WBA), scaling-factor base address (SBA), zero-point base address (ZBA), and other group configuration parameters. Given a weight address (WA), the generator first identifies the corresponding layer entry via range matching performed by the table index calculator. The group index is then computed as

$$group\_index = \frac{WA - WBA}{group\_width}$$

where group_width is the byte stride of one quantization group in the weight array. The _𝑆_ / _𝑍_ buffer lookup then uses the derived group index within the selected layer entry. On a buffer hit, the cached _𝑆_ / _𝑍_ metadata are reused. On a miss, the generator derives the metadata addresses using SBA, ZBA, group_index, and the per-group _𝑆_ / _𝑍_ widths, and issues standard read requests to the pseudo-channel memory controller to fill the buffer.

**Figure 9.** _𝑆_ / _𝑍_ request generator and an example _𝑆_ / _𝑍_ request table.

<details>
<summary>Figure 9 labels (PDF page 6, text layer)</summary>

```text
(1) Weight address (WA)
WBA,
#of group
Group size, Quant type
Group width
Table index
Request Generator enable signal from S/Z buffer
Group width
Calculator
(2) Table Index
Calculator
(3) Group Index
Calculator
Group index
Group index to
S/Z buffer
WBA
ZBA, SBA, # of
groups, S/Z
width, ...
Z request
S request
S/Z Request Generator
S/Z Request Table
S/Z request generate done
to FSM
(4) Zero-point Request Generator
(4) Scaling Factor Request Generator
Linear layer index
(1B)
Group size
(2B)
S/Z width per group
(1B)
Etc. (1B) Quant type
(1B)
S/Z Request Table Example
Q projection 128 FP16 (S), INT4 (Z) S/Z tag, reserved, ... INT4
... ... ... ... ...
WBA (8B)
ZBA (8B)
SBA (8B)
0x0000 ... 0000 0x0000 ... A000
0x0000 ... F000
... ... ...
# of groups
(2B)
256
...
```

</details>

Because per-group _𝑆_ / _𝑍_ metadata is small, each metadata fetch can bring in a contiguous chunk covering many nearby groups; thus, the _𝑆_ / _𝑍_ buffer can remain small while still achieving a high hit rate. As a result, _𝑆_ / _𝑍_ reads occur much less frequently than weight reads, as summarized in Table 3. In the large-batch, compute-bound regimes targeted by StreamDQ, this relatively infrequent metadata-fetch overhead is typically amortized and is less likely to become a dominant bottleneck.

A privileged runtime layer initializes the per-layer _𝑆_ / _𝑍_ request table during model deployment using layout and quantization metadata, including _𝑊_ / _𝑆_ / _𝑍_ base addresses and group configuration parameters. Because this setup is performed only once at deployment, it incurs no overhead during runtime inference. Assuming approximately 32 B per layer entry as shown in Fig. 9, the evaluated models (Table 1) require only about 7–8 KB of storage per DQB. This modest footprint leaves room for moderate capacity scaling while keeping the per-DQB overhead low. If the provisioned capacity is still insufficient, the table can be reloaded at coarse-grained layer-group boundaries, potentially with overlap mechanisms (e.g., double buffering), and the associated overhead can be amortized over many subsequent weight accesses.

**Data Processing Block.** Fig. 10 shows the structure of the data processing block and an example FP8→FP16 dequantization data flow. Based on the stored tag, the block either forwards data through a bypass path or performs type conversion and dequantization using buffered _𝑆_ / _𝑍_ values. The dequantization arithmetic reuses shared FP32 ALUs across the supported input formats, while lightweight type-conversion paths handle format-specific conversion. To handle bit-width expansion (e.g., 4-bit to 16-bit), it employs a lightweight data-splitting stage and an internal datapath wider than the external interface. Simple mux/demux logic, controlled by the tag information, routes data through the appropriate bypass or dequantization path.

**Figure 10.** DQB data processing block for on-the-fly type conversion and dequantization, with a bypass path and an example FP8-to-FP16 data flow.

<details>
<summary>Figure 10 labels (PDF page 7, text layer)</summary>

```text
FP32 ALUs for Dequantization
(X-z)*s
INT4 to
INT8
Data Split
Data Split
Data Split
INT8 to
FP32
LUT
FP8 to
FP32
FP32
FP32 to
BF16
FP32 to
FP16
FP32
Read response
INT4
INT8
FP8
Bypass
BF16
FP16
Bypass
W
S/Z Type Casting
Tag information Tag information
Type casting block Type casting block
N-bit > N-bit
S/Z from S/Z buffer
Ex) Data Flows for Dequantization from FP8 to FP16
L = Lower precision H = Hower precision
Data Split (X-z)*s
#0 #1 #0 #1
L to H Type Casting
(ex, FP8 to
FP32)
#0 #1
H to L Type Casting
(ex, FP32 to
FP16)
Dequantized
Weight
Quantized Weight (W)
N/2-bit
FP 32
FP 32
FP 32
FP 32
FP 32
FP 32
FP 32
FP 32
0 0 0 0
0 0 0 0 0 0 0
0
FP8 FP8 FP8
FP8
0 0 0 0
FP8 FP8
0 0 0 0 0 0 0
FP8
0
FP8
FP 16
FP 16
FP 16
FP 16
Data Processing Block
N-bit 2N-bit
FP8 FP8 FP8 FP8
FP8 FP8
FP8 FP8 FP8 FP8
FP8
FP8
N-bit
```

</details>

### 3.5 StreamDQ Operation Flow

The operation flow of a StreamDQ-enabled read transaction is illustrated in Fig. 8 and proceeds as follows:

1. **Read Request.** The GPU issues a standard load. If the address matches a registered quantized-weight region, the GPU attaches a few-bit sideband tag to the read request, which is delivered to the DQB via the D2D PHY.

2. **Tag Parsing.** Upon receiving a tagged read request, the parser decodes the sideband tag to determine the conversion mode or bypass. The decoded tag information is stored in the tag history buffer to steer the datapath when the read data returns from memory.

3. **_𝑆_ / _𝑍_ Request Generation.** For per-group dequantization, the DQB derives the group index from the weight address and checks the local _𝑆_ / _𝑍_ buffer. On a miss, the _𝑆_ / _𝑍_ request generator issues additional HBM read requests to fetch the required _𝑆_ / _𝑍_ values.

4. **Memory Access and Data Arrival.** The DQB forwards the weight request and any required _𝑆_ / _𝑍_ requests to the memory controller. A lightweight FSM arbitrates these requests to ensure that the required _𝑆_ / _𝑍_ metadata is available before the associated weight data is processed.

5. **On-the-fly Dequantization.** On the read path, the DQB either performs dequantization using buffered _𝑆_ / _𝑍_ values or forwards the data through the bypass path, depending on the stored tag.

6. **Read Response.** The processed data returns to the GPU via the D2D PHY through the standard load response path, preserving conventional load semantics.

By offloading dequantization to the memory subsystem while preserving standard load semantics, StreamDQ reduces GPU-side instruction overhead and register pressure, improving tensor-core utilization during quantized LLM inference.

### 3.6 Efficient Support for Diverse Formats

StreamDQ supports multiple quantized-to-dequantized format pairs while staying within the tight area and power budgets of the HBM base die. Rather than instantiating separate dequantization datapaths for each format pair, the DQB reuses shared FP32 dequantization ALUs across input formats (Fig. 10). Type conversion is implemented using lightweight hardware mechanisms, enabling efficient on-the-fly dequantization with low logic overhead.

**FP-to-FP Type Conversion.** For floating-point format conversion (e.g., FP8→BF16), StreamDQ uses a wire-mapping datapath for normalized values and zero, avoiding ALUs or shifters for exponent bias adjustment [47, 53]. As shown in Fig. 11, for L→H conversion, it maps the sign bit and the most significant exponent bit (E[MSB]) of _𝐹𝑃𝐿_ to the corresponding positions in _𝐹𝑃𝐻_ , places the remaining exponent bits of _𝐹𝑃𝐿_ in the lower exponent positions of _𝐹𝑃𝐻_ from the least significant bit, and places the mantissa bits of _𝐹𝑃𝐿_ in the most significant mantissa positions of _𝐹𝑃𝐻_ . Lightweight 2:1 multiplexers controlled by CTRL fill the unmatched higher exponent bits of _𝐹𝑃𝐻_ with either ‘0’ or ‘1’, while the remaining lower mantissa bits are zero-filled. CTRL is ‘0’ when the input is zero or when the most significant exponent bit of _𝐹𝑃𝐿_ is 1, and ‘1’ otherwise.

For H→L conversion, StreamDQ uses the reverse wire-mapping flow. The sign bit and E[MSB] are directly mapped to their corresponding positions in _𝐹𝑃𝐿_ , while the remaining mapped bits pass through a small set of 2:1 multiplexers controlled by CTRL, which select either the corresponding wire-mapped bit or zero. With round-toward-zero and flush-to-zero for denormalized results, CTRL forwards the wire-mapped bit only when the type-conversion result is a normalized value, and selects zero otherwise.

**Figure 11.** Wire-mapping-based FP-to-FP type-conversion mechanism for normalized values and zero.

<details>
<summary>Figure 11 labels (PDF page 7, text layer)</summary>

```text
Ex) FP8 to FP32 type conversion
L : Lower precision H : Higher precision
Exponent
(EL) Mantissa
(ML) Sign
(SL)
FP8L (E4,M3)
1
0
EL[3] EL[2] EL[1] EL[0] ML[2] ML[1] ML[0]
SL
EH[3] EH[2] EH[1] EH[0] MH[22] MH[21]
EH[6]
MH[19] MH[18]
MH[3] MH[2] MH[1] MH[0]
MH[20]
EH[7]
SH
2:1 Mux
FP32H
2:1 Mux CTRL
(a) L to H wire mapping and
its CTRL generator
CTRL
EL[MSBL-1]
ML[0]
EL[MSBL]
2:1 Mux
2:1 Mux
Ex) FP32 to FP16 type conversion
FP16L
EH[6] EH[7]
SH FP32H
EH[5]
EH[4] EH[3] EH[2] EH[1] EH[0]
EL[2] EL[1] EL[0]
EL[3]
MH[22] ML[9]
MH[13] ML[0]
0
2:1 Mux
2:1 Mux
CTRL
SL EL[4]
2:1 Mux
(b) H to L wire mapping and
its CTRL generator
MSBH/MSBL : bit positions of the most significant exponent bits in the high-/low-precision formats.
EH[MSBH]
EH[MSBH-1]
EH[MSBL]
2:1 Mux
2:1 Mux
CTRL
EH[MSBL-1]
EH[0]
```

</details>

By replacing ALU- or shifter-based conversion with wire mapping and lightweight multiplexers, StreamDQ provides an area- and power-efficient FP-to-FP conversion mechanism suitable for the tight integration constraints of the HBM base die.

**INT-to-FP Type Conversion.** For integer inputs, StreamDQ uses a shared LUT-based INT→FP conversion structure with zero-padding optimization. Instead of maintaining separate LUTs for each supported integer bit-width, it builds a single LUT for the largest supported signed format (e.g., INT8) and reuses it for smaller signed formats (e.g., INT4) via sign-bit extension into the added upper bits, as illustrated in Fig. 12.

To reduce LUT cost further, StreamDQ exploits the fact that INT8-to-FP32 conversion has no fractional part. The lower 16 bits of the FP32 output are hardwired to zero, so the LUT stores only the upper 16 bits. Thus, the 8-bit-to-32-bit lookup is effectively reduced to an 8-bit-to-16-bit LUT. This preserves exact numerical accuracy while reducing LUT storage and energy.

**Figure 12.** INT-to-FP type conversion using a shared LUT and zero-padding optimization.

<details>
<summary>Figure 12 labels (PDF page 8, text layer)</summary>

```text
INT4
INT8 Sign extension for INT4 to INT8
INT8 to FP32 LUT INT4[3] INT4[2] INT4[1] INT4[0]
INT4[3] INT4[2] INT4[1] INT4[0]
INT4[3] INT4[3] INT4[3] INT4[3]
32'h4000_0000 32'h3F80_0000 32'h0000_0000
32'h42FE_0000 32'h42FC_0000 32'h42FA_0000 32'h42F8_0000
32'hC040_0000 32'hC000_0000 32'hBF80_0000
32'hC300_0000 32'hC2FE_0000 32'hC2FC_0000 32'hC2FA_0000
8'h02 8'h01 8'h00
8'h7F 8'h7E 8'h7D 8'h7C
8'h83 8'h82 8'h81 8'h80
8'hFF 8'hFE 8'hFD
2 1 0
127 126 125 124
-125 -126 -127 -128
-1 -2 -3
INT8 to FP32 LUT Decimal INT8 FP32
FP32[3] FP32[2] FP32[1] FP32[0]
FP32[15] FP32[14] FP32[13]
FP32[19] FP32[18] FP32[17] FP32[16]
FP32[31] FP32[30] FP32[29]
FP32
INT8
INT4[3] INT4[2] INT4[1] INT4[0]
INT4[7] INT4[6] INT4[5] INT4[4]
0
```

</details>

### 3.7 Interleaving-Aware DQB Deployment and Scalability

**Interleaving-Aware Deployment.** To align with pseudo-channel-level interleaving commonly used in modern GPU-HBM systems, StreamDQ deploys one DQB on the read path of each pseudo-channel memory controller (MC), as illustrated in Fig. 13. Although the exact interleaving policies of modern GPUs are proprietary, pseudo-channel interleaving is widely used to distribute memory traffic and improve memory-level parallelism. This organization enables parallel dequantization along the memory access path while keeping each DQB local to its assigned pseudo-channel.

**Figure 13.** Interleaving-aware deployment of DQBs across HBM pseudo-channels (PCs), with one DQB on the read path of each pseudo-channel memory controller (MC).

<details>
<summary>Figure 13 labels (PDF page 9, text layer)</summary>

```text
C-HBM core die C-HBM core die C-HBM core die
C-HBM #M-1
(2) DQB scales with the number of HBM pseudo- channels
C-HBM base-die C-HBM base-die C-HBM base-die
...
SM #0 SM #1 SM #K-1
... L1 Cache Shared Memory
Registers
L1 Cache Shared Memory
Registers
L1 Cache Shared Memory
Registers GPU
On-Chip Network
L2 Cache L2 Cache L2 Cache
D2D PHY
Memory Management Unit (MMU)
(1) (Pseudo) Channel interleaving
C-HBM #1 C-HBM #0
(3) Distributed HBM external bandwidth relaxes DQB clock constraints ... ... ... ...
D2D PHY
Adapter/NoC
D2D PHY
Adapter/NoC
D2D PHY
Adapter/NoC
MC
DQB DQB
MC MC MC MC MC MC MC
DQB DQB DQB DQB DQB DQB
MC
DQB
PC PC PC PC PC PC PC PC PC
```

</details>

**Scalability.** As HBM generations evolve, both bandwidth and the number of pseudo-channels vary across designs. Because each DQB operates independently within its local pseudo-channel, the aggregate dequantization throughput scales with the number of pseudo-channels. Moreover, since HBM traffic is distributed across pseudo-channels, each DQB needs to sustain only the bandwidth of its local pseudo-channel and can therefore operate at a relatively low clock frequency. This relaxes timing constraints and allows StreamDQ to scale with future HBM bandwidth through modest local scaling rather than major architectural changes.

Supporting future low-precision formats may require format-specific hardware logic. However, some existing components, such as the shared FP32-ALU-based dequantization arithmetic, can still be reused, with only lightweight extensions to the few-bit tag encoding and format-specific control, or even without increasing tag width if unused encodings remain. Therefore, the overhead of extending StreamDQ to additional low-precision formats is expected to remain modest.

## 4 Overcoming NMP Challenges in StreamDQ

In GPU systems, enabling near-memory dequantization requires addressing two fundamental NMP challenges: address translation [32, 52] and data placement [35, 42].

**Address Translation Challenge.** Conventional NMP is difficult to integrate into GPU systems because near-memory logic operates in the physical-address (PA) domain, whereas GPU requests originate in the virtual-address (VA) space. As shown in Fig. 14-(a), the command-set address ( _𝑉𝐴𝑎_ ) is translated by the GPU MMU, but an embedded operand address ( _𝑉𝐴𝑏_ ) bypasses the MMU because it is carried as data, requiring translation support in the near-memory unit. Exposing the GPU MMU to near-memory logic would require substantial MMU-interface and control-path integration, while local translation support would incur substantial area and power cost.

**Data Placement Challenge.** GPUs interleave data across channels and stacks to maximize throughput, whereas each NMP unit is local to a specific memory region. As shown in Fig. 14-(b), the operands required for a computation may therefore span multiple regions, preventing a single NMP unit from accessing the full operand set locally. This mismatch would require additional cross-region communication support, including interconnect and memory-controller mechanisms to fetch operands from multiple channels or stacks.

**StreamDQ’s Approach.** As shown in Fig. 14-(c), StreamDQ addresses both challenges by leveraging the GPU’s standard MMU path and confining dequantization to pseudo-channel-local weights and metadata. Each DQB is tightly coupled to a pseudo-channel, uses physical addresses after MMU translation, and accesses only local data. This eliminates additional near-memory address translation and avoids cross-channel communication, yielding lower integration complexity than conventional GPU-based NMP.

**Figure 14.** Address translation and data placement challenges in GPU-based NMP, and StreamDQ’s approach.

<details>
<summary>Figure 14 labels (PDF page 9, text layer)</summary>

```text
HOST(GPU...) HOST(GPU...) HOST(GPU...)
Memory Management Unit (MMU)
(2) VAa->PAa
translation
(4) VAb->PAb
translation
Memory (5) Memory
access
NMP (3) Command set
parsing (6) Computation
and data store This path does not physically exist in the GPU
Application
Address (VAa)
(1) VAa + Command set transfer
Command set (Data) Operation type (A + B) Operannd (A) Vector start address (B) - VAb Length Result address
VA
PA
(a) Address translation
challenge in NMP
Application
Command set (Coarse-grained)
NMP NMP NMP
Memory Memory Memory
...
...
VA
PA
(b) Data placement
challenge in NMP
Memory Management Unit (MMU)
Application
Read Instruction
(Fine-grained)
DQB DQB DQB
Memory Memory Memory
...
...
Memory Management Unit (MMU)
VA
PA
(c) StreamDQ resolving both
NMP challenges
NMP cannot access data
in other memory regions
HOST(GPU...) HOST(GPU...)
```

</details>

## 5 Evaluation Setup

We evaluate StreamDQ from two perspectives against state-of-the-art software-based dequantization approaches: (1) mixed-precision GEMM (mpGEMM) performance and energy consumption, including both dequantization and GEMM costs, and (2) end-to-end LLM inference performance. For performance and power analysis, we use StreamDQ-Sim, an in-house simulator for StreamDQ.

### 5.1 Benchmarks

All runtime evaluations (Sections 6.3 and 6.4) were conducted on an NVIDIA A100 PCIe 40 GB GPU with five HBM2 stacks. The software stack consists of vLLM 0.11.0 (v1 engine) [3], PyTorch 2.8.0, and CUDA 12.8. We evaluate three representative LLMs (LLaMA-3.1-8B-Instruct [57], Qwen3-8B [65], and Mistral-7B-Instruct-v0.3 [28]) and their quantized variants (W4A16 and W8A16).

For mpGEMM evaluation, we compare StreamDQ against GPTQ, AWQ-v1, AWQ-v2, and TorchAO. GPTQ and AWQ-v1 are integrated into vLLM [3], AWQ-v2 is the latest fused kernel released by the AWQ authors [1], and TorchAO is evaluated using its public implementation [48]. We evaluate four quantized-to-dequantized format pairs: INT4→FP16, INT4→BF16, INT8→FP16, and INT8→BF16.

For end-to-end evaluation, we compare StreamDQ with AWQ [43] and GPTQ [20] across a range of batch sizes using inference latency and decode throughput.

### 5.2 Simulation Methodology

We developed StreamDQ-Sim, an in-house simulator for evaluating StreamDQ performance and energy when integrated into the HBM base die. StreamDQ-Sim consists of three components: (1) trace extraction and conversion, (2) a modified Accel-Sim [34] incorporating StreamDQ’s near-memory dequantization behavior (StreamDQ-enabled Accel-Sim), and (3) an analysis module calibrated to real GPU measurements.

Execution traces are collected using the NVBit-based AccelSim tracer [59] from full-precision GEMM (fpGEMM) kernels (e.g., FP16), then converted into mpGEMM workloads (e.g., W4A16) and simulated with StreamDQ-enabled Accel-Sim.

Performance and power are modeled with Accel-Sim and AccelWattch [30], respectively. To estimate real-GPU behavior, StreamDQ-Sim calibrates simulated mpGEMM results using the relationship between simulated fpGEMM results from Accel-Sim and measured fpGEMM performance and power on an NVIDIA A100 collected with Nsight Compute [6] and NVML [5]. As demonstrated in prior work [30, 34], the strong correlation between simulated and measured fpGEMM results serves as a scaling factor for projecting StreamDQ’s real-GPU performance and power.

Because AccelWattch supported power modeling only up to V100, we extended it with A100-specific architectural and power parameters. The resulting model shows strong agreement with real-silicon measurements: for FP16 and BF16 GEMM, the Pearson Correlation Coefficients (PCCs) are 0.833 and 0.866, and the Mean Absolute Percentage Errors (MAPEs) are 28.67% and 27.26%, respectively. For larger GEMM configurations ( _𝑀_ ≤ 64, _𝐾_ = _𝑁_ = 4096), the MAPEs decrease to 13.35% and 7.67%, respectively.

Beyond kernel-level evaluation, StreamDQ-Sim also estimates end-to-end inference gains. Using Nsight Systems [7], we profile the mpGEMM fraction in representative LLM traces and apply the simulated mpGEMM speedups to estimate system-level improvements from StreamDQ.

**Table 4.** Public HBM3 stack parameters [2, 51] used as a reference point for the area/power feasibility of integrating DQBs into the HBM base die.

| Parameter | Value |
|---|---|
| HBM base-die dimension | 11 mm×11 mm = 121 mm<sup>2</sup> |
| Effective HBM frequency | 2619 MHz |
| Number of pins | 1024 |
| Number of channels | 16 |
| Pseudo-channels per channel | 2 |

## 6 Evaluation Results

### 6.1 Area and Power Overhead of the DQB IP

To evaluate the feasibility of integrating StreamDQ into modern HBM systems, we performed pre-CTS (clock-tree synthesis) RTL synthesis of the DQB using a 12 nm CMOS logic process and Synopsys Design Compiler [8]. Because detailed public HBM4 stack specifications are not yet fully available, we use publicly available HBM3 parameters (Table 4) as a reference for stack-level area and power overhead estimation. Table 5 summarizes the key DQB design parameters.

The DQB uses a 3-bit sideband tag for dequantization control. Each DQB provides a 512-bit external interface per pseudo-channel and a 1024-bit internal datapath, operating at 328 MHz to sustain high-throughput interleaved HBM accesses.

A single DQB occupies 0.127 mm<sup>2</sup> . Under the 32-pseudochannel-per-stack configuration of the reference HBM3 stack, the total DQB area corresponds to approximately 3.36% of the base-die area. Power analysis at a 20% input toggle rate reports 0.355 W per DQB, corresponding to 11.36 W for an entire stack. The relative area and power overheads of StreamDQ are expected to decrease further as HBM base-die implementations adopt more advanced logic processes, and to decrease further still if the _𝑆_ / _𝑍_ tables and buffers are implemented in SRAM rather than logic-based buffers.

**Table 5.** Design parameters of a DQB

| Parameter | Value |
|---|---|
| Technology | 12 nm CMOS logic process |
| Supported conversion | {INT4, INT8, FP8}→{FP16, BF16} |
| Tag bit width | 3 bits |
| Tag bit information | 3’b000 = Bypass |
|  | 3’b001 = INT4→BF16 |
|  | 3’b010 = INT8→BF16 |
|  | 3’b011 = FP8→BF16 |
|  | 3’b100 = INT4→FP16 |
|  | 3’b101 = INT8→FP16 |
|  | 3’b110 = FP8→FP16 |
|  | 3’b111 = Reserved for future use |
| DQB interface width | 512 bits |
| Internal datapath width | 1024 bits |
| Operating clock frequency | 328 MHz |
| S/Z request table size | 8 KB |
| S/Z buffer size | 4 KB |
| Area | 0.127 mm<sup>2</sup> |
| Power | 0.355 W (at 20% input toggle rate) |

### 6.2 Thermal Feasibility of StreamDQ in the HBM Base Die

Thermal characterization of the HBM base die is important because excessive thermal coupling to the DRAM layers can cause data-retention failures (e.g., bit flips) [16, 62]. Therefore, only low-power IP blocks with limited thermal impact are suitable for base-die integration. We evaluated the thermal feasibility of StreamDQ using FloTHERM [4]. While the DQB power values are derived from our 12 nm RTL synthesis (Table 5), the thermal analysis uses a representative custom-HBM-like logic-base-die model. To reflect the more advanced logic technology expected for such base dies, DQB power density is scaled under a proportional power-scaling assumption. The model includes power maps for the D2D PHY, memory controllers (MCs), NoC, and DQBs (Fig. 5).

Fig. 15 compares three scenarios:

1. **GPU-FP16 (no dequantization).** FP16 weights are fetched and processed on the GPU. The resulting base-die temperature profile remains within the thermal budget of the custom HBM stack, leaving sufficient DRAM retention margin.

2. **GPU-W4 (CUDA dequantization).** INT4 weights are dequantized on CUDA cores. Because less data is transferred from HBM to the GPU than in Fig. 15-(a), the resulting thermal profile is slightly lower.

3. **HBM-W4 (StreamDQ).** Dequantization is performed in the base die. The FP16 “upper” path exhibits a thermal profile similar to Fig. 15-(a), while the INT4 “lower” path follows Fig. 15-(b). Although the DQB region shows a small localized temperature rise, it remains well below the base-die thermal limit.

**Figure 15.** HBM base-die thermal distributions for (a) FP16 fpGEMM without dequantization, (b) INT4-FP16 mpGEMM with CUDA-core dequantization, and (c) INT4-FP16 mpGEMM with StreamDQ dequantization.

<details>
<summary>Figure 15 labels (PDF page 11, text layer)</summary>

```text
Thermal
budget
Hotter
FP16
(a) FP16 fpGEMM
(No dequant)
INT4
(b) INT4 FP16 mpGEMM
(CUDA core dequant)
INT4
FP16
(c) INT4 FP16 mpGEMM
(StreamDQ dequant)
D2D PHY
NOC DQBs
MCs
```

</details>

Overall, StreamDQ introduces only minor localized heating and remains within the thermal constraints of the HBM base die. These results indicate that StreamDQ can be integrated into the HBM base die without significantly reducing the DRAM reliability margin.

### 6.3 Mixed-Precision GEMM Performance and Energy

This section evaluates the performance and energy consumption of mpGEMM for StreamDQ and existing software-based approaches. Each experiment was repeated 16 times, and average values are reported. FP16 and BF16 baselines (PyTorch) represent full-precision GEMM (fpGEMM). All mpGEMM kernels use fused DQ-GEMM kernels, except TorchAO’s INT8→BF16 implementation, which remains split because no fused version is available.

**Performance.** As shown in Figs. 16-(a)–(d), StreamDQ consistently outperforms software-based approaches across batch sizes, achieving up to 7.08× speedup over fused-kernel approaches. For small batches (e.g., ≤ 4), AWQ-v2 slightly outperforms StreamDQ because fused DQ-GEMM kernels leverage shared memory to avoid extra HBM accesses in the memory-bound regime. As batch size increases (e.g., ≥ 8), GEMM execution becomes compute-bound, and StreamDQ outperforms all fused-kernel approaches, including AWQ-v2, because limited CUDA-core-based dequantization throughput restricts tensor-core utilization and degrades overall GEMM performance.

For INT8→FP16 workloads, StreamDQ achieves larger gains over GPTQ than in the INT4→FP16 case because GPTQ incurs substantially higher memory traffic when loading the larger INT8 weight matrix.

Finally, Fig. 16-(d) shows the lower performance of TorchAO’s split DQ-GEMM kernel. Likewise, split kernels from other approaches, such as AWQ and GPTQ for the data types they support, also exhibit extremely low performance at small batch sizes and are therefore omitted from our evaluation. These kernels become beneficial only when GEMM is strongly compute-bound. We further discuss kernel selection as a function of batch size in Section 6.4.

**Energy Consumption.** Fig. 16-(e)–(h) reports energy consumption based on power data obtained from StreamDQ-Sim. The additional power introduced by the DQB is negligible, and its average power remains nearly constant across batch sizes. In contrast, software-based fused kernels incur increasing on-chip traffic and longer execution times as batch size grows, increasing both power draw and total energy consumption. As a result, StreamDQ reduces total energy consumption by up to 90.23% relative to fused-kernel approaches across the evaluated configurations.

**Figure 16.** Runtime (a)–(d) and energy consumption (e)–(h) of mpGEMM (lower is better), comparing StreamDQ with software-based approaches. Each experiment uses _𝐾_ = _𝑁_ = 4096 and varies _𝑀_ in the GEMM size (_𝑀_ × _𝐾_ × _𝑁_). Subfigure labels denote the quantized weight format and GEMM compute format.

<details>
<summary>Figure 16 labels (PDF page 12, text layer)</summary>

```text
0 20 40 60 80 100 120
1 2 4 8 16 32 64
Elapsed time (us)
Batch size
FP16 (PyTorch) INT4-FP16 (AWQ-v1) INT4-FP16 (AWQ-v2) INT4-FP16 (GPTQ) INT4-FP16 (StreamDQ)
195.51
(a) INT4-FP16
0
25
50
75
100
125
1 2 4 8 16 32 64
Elapsed time (us)
Batch size
BF16 (PyTorch) INT4-BF16 (AWQv2) INT4-BF16 (TorchAO) INT4-BF16 (StreamDQ)
231.07
(b) INT4-BF16
0
50
100
150
200
1 2 4 8 16 32 64
Elapsed time (us)
Batch size
FP16 (PyTorch) INT8-FP16 (GPTQ) INT8-FP16 (StreamDQ)
338.65
(c) INT8-FP16
0 10 20 30 40 50
1 2 4 8 16 32 64
Elapsed time (us)
Batch size
BF16 (PyTorch) INT8-BF16 (TorchAO) INT8-BF16 (StreamDQ)
413.79 413.79 413.58 413.06 413.14 413.37 420.43
(d) INT8-BF16
0 5 10 15 20 25 30
1 2 4 8 16 32 64
Energy (mJ)
Batch size
FP16 (PyTorch) INT4-FP16 (AWQ-v1) INT4-FP16 (AWQ-v2) INT4-FP16 (GPTQ) INT4-FP16 (StreamDQ)
49.35
(e) INT4-FP16
0
5
10
15
1 2 4 8 16 32 64
Energy (mJ)
Batch size
BF16 (PyTorch) INT4-BF16 (AWQv2) INT4-BF16 (TorchAO) INT4-BF16 (StreamDQ)
22.6 17.4
(f) INT4-BF16
0
5
10
15
20
1 2 4 8 16 32 64
Energy (mJ)
Batch size
FP16 (PyTorch) INT8-FP16 (GPTQ) INT8-FP16 (StreamDQ)
26.40 46.62 84.54
(g) INT8-FP16
0
2
4
6
8
1 2 4 8 16 32 64
Energy (mJ)
Batch size
BF16 (PyTorch) INT8-BF16 (TorchAO) INT8-BF16 (StreamDQ)
102.85 103.40 102.83 104.10 103.02 102.12 105.16
(h) INT8-BF16
```

</details>

### 6.4 End-to-End LLM Inference Performance

**Kernel Selection.** As discussed earlier, the performance of mpGEMM depends heavily on whether the workload is memory-bound or compute-bound. Selecting between fused and split DQ-GEMM kernels is therefore essential for maximizing performance. For fairness, we report the best GPTQ and AWQ performance at each batch size. We performed a heuristic search to identify when GPTQ and AWQ should transition between fused and split kernels. For GPTQ, the fused kernel is optimal for batch sizes ≤ 32, whereas the split kernel becomes more efficient for batches ≥ 64. Accordingly, we set the switching threshold to 64 in vLLM. AWQ transitions at batch sizes ≥ 256; since our evaluation covers up to batch size 128, AWQ operates entirely in fused mode (AWQ-v1).

**Performance.** Figs. 17-(a)–(l) show the end-to-end inference latency and decode throughput results, while Fig. 18 shows the corresponding speedups of StreamDQ over software-based approaches. StreamDQ consistently outperforms all baselines, achieving up to 54.68% lower latency and 2.20× higher decode throughput. These gains primarily arise from eliminating software-level dequantization, while the small per-access latency added by the DQB is effectively amortized within the GEMM execution pipeline.

For small batch sizes (e.g., ≤ 4) in the INT4→FP16 setting, GPTQ slightly outperforms StreamDQ because its fused kernel is advantageous in memory-bound regimes. As batch size increases and the workload becomes compute-bound, StreamDQ surpasses GPTQ. Beyond batch size 32, GPTQ switches to a split kernel to restore tensor-core utilization, but this introduces additional HBM write-back and reload overhead. In contrast, StreamDQ performs inline dequantization during memory loads, eliminating redundant data movement and maintaining high efficiency even under compute-bound conditions.

StreamDQ also consistently outperforms AWQ across most batch sizes, with the largest gap appearing at batch size 128. The gap is expected to narrow beyond batch size 256 when AWQ transitions to split-kernel execution, but within our evaluation range AWQ remains fused and increasingly constrained by CUDA-core dequantization overhead.

For INT8→FP16 workloads, StreamDQ outperforms GPTQ from batch size 4 onward, with larger relative gains than in the INT4→FP16 case because GPTQ incurs higher memory traffic when loading INT8 weights. The relative performance benefit of eliminating dequantization overhead naturally decreases at larger batch sizes, as the dequantization portion of total runtime decreases (see Fig. 1). While GPTQ and AWQ degrade noticeably in compute-bound regimes, StreamDQ maintains stable performance, demonstrating its strong suitability for high-throughput LLM inference.

**Figure 17.** End-to-end inference latency (lower is better) in (a)–(f) and decode throughput (higher is better) in (g)–(l), comparing StreamDQ with software-based approaches. All experiments use input and output sequence lengths of 1024. The notation in each subplot denotes the model name and the data type of the quantized weight matrix.

<details>
<summary>Figure 17 labels (PDF page 12, text layer)</summary>

```text
0
20
40
60
80
1 2 4 8 16 32 64 128
Latency (s)
Batch size
FP16 (PyTorch) INT4-FP16 (GPTQ) INT4-FP16 (AWQ) INT4-FP16 (StreamDQ)
(a) Llama-3.1-8B-Instruct (INT4)
0
20
40
60
80
1 2 4 8 16 32 64 128
Latency (s)
Batch size
FP16 (PyTorch) INT4-FP16 (GPTQ) INT4-FP16 (AWQ) INT4-FP16 (StreamDQ)
(b) Qwen3-8B (INT4)
0
20
40
60
80
1 2 4 8 16 32 64 128
Latency (s)
Batch size
FP16 (PyTorch) INT4-FP16 (GPTQ) INT4-FP16 (AWQ) INT4-FP16 (StreamDQ)
(c) Mistral-7B-Instruct-v0.3 (INT4)
0 10 20 30 40 50 60 70
1 2 4 8 16 32 64 128
Latency (s)
Batch size
FP16 (PyTorch) INT8-FP16 (GPTQ) INT8-FP16 (StreamDQ)
(d) Llama-3.1-8B-Instruct (INT8)
0 10 20 30 40 50 60 70
1 2 4 8 16 32 64 128
Latency (s)
Batch size
FP16 (PyTorch) INT8-FP16 (GPTQ) INT8-FP16 (StreamDQ)
(e) Qwen3-8B (INT8)
0 10 20 30 40 50 60
1 2 4 8 16 32 64 128
Latency (s)
Batch size
FP16 (PyTorch) INT8-FP16 (GPTQ) INT8-FP16 (StreamDQ)
(f) Mistral-7B-Instruct-v0.3 (INT8)
0
1000
2000
3000
4000
1 2 4 8 16 32 64 128
Tokens/s
Batch size
FP16 (PyTorch) INT4-FP16 (GPTQ) INT4-FP16 (AWQ) INT4-FP16 (StreamDQ)
(g) Llama-3.1-8B-Instruct (INT4)
0
1000
2000
3000
4000
1 2 4 8 16 32 64 128
Tokens/s
Batch size
FP16 (PyTorch) INT4-FP16 (GPTQ) INT4-FP16 (AWQ) INT4-FP16 (StreamDQ)
(h) Qwen3-8B (INT4)
0 1000 2000 3000 4000 5000
1 2 4 8 16 32 64 128
Tokens/s
Batch size
FP16 (PyTorch) INT4-FP16 (GPTQ) INT4-FP16 (AWQ) INT4-FP16 (StreamDQ)
(i) Mistral-7B-Instruct-v0.3 (INT4)
0
1000
2000
3000
4000
1 2 4 8 16 32 64 128
Tokens/s
Batch size
FP16 (PyTorch) INT8-FP16 (GPTQ) INT8-FP16 (StreamDQ)
(j) Llama-3.1-8B-Instruct (INT8)
0 500 1000 1500 2000 2500 3000 3500
1 2 4 8 16 32 64 128
Tokens/s
Batch size
FP16 (PyTorch) INT8-FP16 (GPTQ) INT8-FP16 (StreamDQ)
(k) Qwen3-8B (INT8)
0 1000 2000 3000 4000 5000
1 2 4 8 16 32 64 128
Tokens/s
Batch size
FP16 (PyTorch) INT8-FP16 (GPTQ) INT8-FP16 (StreamDQ)
(l) Mistral-7B-Instruct-v0.3 (INT8)
```

</details>

## 7 Related Works

Efforts to accelerate mixed-precision GEMM (mpGEMM) for weight-only quantized models on conventional GPUs can be broadly divided into two categories: direct mpGEMM, which multiplies quantized weights and full-precision activations without explicit dequantization, and indirect mpGEMM, which first dequantizes weights to match the activation precision before computation.

**Direct mpGEMM.** These approaches operate on quantized weights in their native formats. Integer-weight-based designs align floating-point activations for integer arithmetic [19, 26, 39]; for example, iFPU [39] and FIGNA [26] prealign activations for integer multiply-accumulate operations, while AnDa [19] introduces a compact activation format. Other designs replace multipliers with approximate or LUT-based operators: BitMod [14] and MixPE [68] decompose low-bit weights into binary components, AxCore [72] uses addition-based approximations, and LUT-based mpGEMM [46, 49, 50, 60] precomputes partial products for activation-weight combinations. Although direct mpGEMM can improve computational efficiency and reduce storage demands, it generally requires precision-specific hardware and often disruptive changes to existing hardware, limiting flexibility and scalability across data formats.

**Indirect mpGEMM.** These methods reuse existing GPU GEMM units by dequantizing low-precision weights to match the activation precision before computation [20, 38, 43]. This avoids custom hardware and supports arbitrary precision pairs, but the dequantization step incurs significant compute and memory traffic overhead. Although recent work mitigates shared-memory bank conflicts [38], dequantized weights can still spill to HBM in large-batch LLM inference because of limited on-chip storage, leading to substantial performance degradation.

**StreamDQ.** StreamDQ addresses these limitations by performing on-the-fly dequantization in the HBM base die. It preserves compatibility with existing GPU GEMM pipelines while avoiding CUDA-core-based dequantization overhead and redundant HBM write-back and reload of dequantized weights. It also provides efficient support for multiple quantized-to-dequantized format pairs in high-throughput LLM inference.

**Figure 18.** Speedup of StreamDQ over software-based approaches based on decode throughput, with input and output sequence lengths of 1024.

<details>
<summary>Figure 18 labels (PDF page 13, text layer)</summary>

```text
0
0.5
1
1.5
2
2.5
1 2 4 8 16 32 64 128
Speedup (ⅹ)
Batch size
FP16 (PyTorch) INT4-FP16 (GPTQ) INT4-FP16 (AWQ) INT8-FP16 (GPTQ)
(a) Llama-3.1-8B-Instruct
0
0.5
1
1.5
2
2.5
1 2 4 8 16 32 64 128
Speedup (ⅹ)
Batch size
FP16 (PyTorch) INT4-FP16 (GPTQ) INT4-FP16 (AWQ) INT8-FP16 (GPTQ)
(b) Qwen3-8B
0
0.5
1
1.5
2
2.5
1 2 4 8 16 32 64 128
Speedup (ⅹ)
Batch size
FP16 (PyTorch) INT4-FP16 (GPTQ) INT4-FP16 (AWQ) INT8-FP16 (GPTQ)
(c) Mistral-7B-Instruct-v0.3
```

</details>

## 8 Conclusion

We present StreamDQ, a near-memory dequantization architecture for high-throughput LLM inference that performs on-the-fly dequantization in the HBM base die while preserving conventional GPU load semantics. By offloading dequantization from CUDA cores and using lightweight sideband tagging for control, StreamDQ reduces GPU-side instruction overhead, on-chip traffic, and redundant off-chip traffic in compute-bound regimes, while supporting multiple quantized-to-dequantized format pairs within the power, area, and thermal constraints of the HBM base die. Our evaluation shows substantial improvements in inference latency and throughput with low area and power overhead.

## References

- [1] 2024. AWQ GitHub repository. https://github.com/mit-han-lab/llmawq/.

- [2] 2024. NVIDIA H100 NVL GPU. https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/h100/PB-11773-001_v01.pdf.

- [3] 2024. vLLM GitHub repository. https://github.com/vllm-project/vllm/.

- [4] 2025. FloTHERM. https://plm.sw.siemens.com/.

- [5] 2025. NVIDIA Management Library (NVML). https://developer.nvidia.com/management-library-nvml/.

- [6] 2025. NVIDIA NSight Compute. https://developer.nvidia.com/nsightcompute/.

- [7] 2025. NVIDIA NSight Systems. https://developer.nvidia.com/nsightsystems/.

- [8] 2025. Synopsys Design Compiler. https://www.synopsys.com/.

- [9] 2025. TensorRT-Weight-only-quantization. https://developer.nvidia.com/blog/nvidia-tensorrt-10-0-upgrades-usability-performanceand-ai-model-support/.

- [10] Mohammad Alian, Seung Won Min, Hadi Asgharimoghaddam, Ashutosh Dhar, Dong Kai Wang, Thomas Roewer, Adam McPadden, Oliver O’Halloran, Deming Chen, Jinjun Xiong, et al. 2018. Application-transparent near-memory processing architecture with memory channel network. In _2018 51st Annual IEEE/ACM International Symposium on Microarchitecture (MICRO)_ . IEEE, 802–814.

- [11] Yasaman Bahri, Ethan Dyer, Jared Kaplan, Jaehoon Lee, and Utkarsh Sharma. 2024. Explaining neural scaling laws. _Proceedings of the National Academy of Sciences_ 121, 27 (2024), e2311878121.

- [12] Kamalika Chatterjee, Yan Li, Hochan Chang, Mohsen Damadam, Pouya Asrar, Jaechoon Kim, Glen Jeong, and WooPoung Kim. 2024. Thermal and mechanical simulations of 3D packages with custom high bandwidth memory (HBM). In _2024 IEEE 74th Electronic Components and Technology Conference (ECTC)_ . IEEE, 1054–1059.

- [13] Jerry Chee, Yaohui Cai, Volodymyr Kuleshov, and Christopher M De Sa. 2023. Quip: 2-bit quantization of large language models with guarantees. _Advances in Neural Information Processing Systems_ 36 (2023), 4396–4429.

- [14] Yuzong Chen, Ahmed F AbouElhamayed, Xilai Dai, Yang Wang, Marta Andronic, George A Constantinides, and Mohamed S Abdelfattah. 2025. Bitmod: Bit-serial mixture-of-datatype llm acceleration. In _2025 IEEE International Symposium on High Performance Computer Architecture (HPCA)_ . IEEE, 1082–1097.

- [15] Benjamin Y Cho, Jeageun Jung, and Mattan Erez. 2021. Accelerating bandwidth-bound deep learning inference with main-memory accelerators. In _Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis_ . 1–14.

- [16] MH Cho, YI Kim, DS Woo, SW Kim, MS Shim, YJ Park, WS Lee, and BI Ryu. 2006. Analysis of thermal variation of DRAM retention time. In _2006 IEEE International Reliability Physics Symposium Proceedings_ . IEEE, 433–436.

- [17] Steve Dai, Rangha Venkatesan, Mark Ren, Brian Zimmer, William Dally, and Brucek Khailany. 2021. Vs-quant: Per-vector scaled quantization for accurate low-precision neural network inference. _Proceedings of Machine Learning and Systems_ 3 (2021), 873–884.

- [18] Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. 2022. Gpt3. int8 (): 8-bit matrix multiplication for transformers at scale. _Advances in neural information processing systems_ 35 (2022), 30318–30332.

- [19] Chao Fang, Man Shi, Robin Geens, Arne Symons, Zhongfeng Wang, and Marian Verhelst. 2025. Anda: Unlocking Efficient LLM Inference with a Variable-Length Grouped Activation Data Format. In _2025 IEEE International Symposium on High Performance Computer Architecture (HPCA)_ . IEEE, 1467–1481.

- [20] Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. 2022. Gptq: Accurate post-training quantization for generative pre-trained transformers. _arXiv preprint arXiv:2210.17323_ (2022).

- [21] Tom Glint, Manu Awasthi, and Joycee Mekie. 2024. Hardware-Software Co-Design of a Collaborative DNN Accelerator for 3D Stacked Memories with Multi-Channel Data. In _2024 29th Asia and South Pacific Design Automation Conference (ASP-DAC)_ . IEEE, 454–459.

- [22] Cong Guo, Jiaming Tang, Weiming Hu, Jingwen Leng, Chen Zhang, Fan Yang, Yunxin Liu, Minyi Guo, and Yuhao Zhu. 2023. Olive: Accelerating large language models via hardware-friendly outlier-victim pair quantization. In _Proceedings of the 50th Annual International Symposium on Computer Architecture_ . 1–15.

- [23] Cong Guo, Chen Zhang, Jingwen Leng, Zihan Liu, Fan Yang, Yunxin Liu, Minyi Guo, and Yuhao Zhu. 2022. Ant: Exploiting adaptive numerical data type for low-bit deep neural network quantization. In _2022 55th IEEE/ACM International Symposium on Microarchitecture (MICRO)_ . IEEE, 1414–1433.

- [24] Benoit Jacob, Skirmantas Kligys, Bo Chen, Menglong Zhu, Matthew Tang, Andrew Howard, Hartwig Adam, and Dmitry Kalenichenko. 2018. Quantization and training of neural networks for efficient integer-arithmetic-only inference. In _Proceedings of the IEEE conference on computer vision and pattern recognition_ . 2704–2713.

- [25] Jaeyoung Jang, Jun Heo, Yejin Lee, Jaeyeon Won, Seonghak Kim, Sung Jun Jung, Hakbeom Jang, Tae Jun Ham, and Jae W Lee. 2019. Charon: Specialized near-memory processing architecture for clearing dead objects in memory. In _Proceedings of the 52nd Annual IEEE/ACM International Symposium on Microarchitecture_ . 726–739.

- [26] Jaeyong Jang, Yulhwa Kim, Juheun Lee, and Jae-Joon Kim. 2024. Figna: Integer unit-based accelerator design for fp-int gemm preserving numerical accuracy. In _2024 IEEE International Symposium on High-Performance Computer Architecture (HPCA)_ . IEEE, 760–773.

- [27] Yongkweon Jeon, Chungman Lee, Eulrang Cho, and Yeonju Ro. 2022. Mr. biq: Post-training non-uniform quantization based on minimizing the reconstruction error. In _Proceedings of the IEEE/CVF conference on computer vision and pattern recognition_ . 12329–12338.

- [28] Albert Q Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, et al. 2023. Mistral 7B. _arXiv preprint arXiv:2310.06825_ (2023).

- [29] Hongshin Jun, Jinhee Cho, Kangseol Lee, Ho-Young Son, Kwiwook Kim, Hanho Jin, and Keith Kim. 2017. Hbm (high bandwidth memory) dram technology and architecture. In _2017 IEEE International Memory Workshop (IMW)_ . IEEE, 1–4.

- [30] Vijay Kandiah, Scott Peverelle, Mahmoud Khairy, Junrui Pan, Amogh Manjunath, Timothy G Rogers, Tor M Aamodt, and Nikos Hardavellas. 2021. AccelWattch: A power modeling framework for modern GPUs. In _MICRO-54: 54th Annual IEEE/ACM International Symposium on Microarchitecture_ . 738–753.

- [31] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. 2020. Scaling laws for neural language models. _arXiv preprint arXiv:2001.08361_ (2020).

- [32] Liu Ke, Udit Gupta, Benjamin Youngjae Cho, David Brooks, Vikas Chandra, Utku Diril, Amin Firoozshahian, Kim Hazelwood, Bill Jia, Hsien-Hsin S Lee, et al. 2020. Recnmp: Accelerating personalized recommendation with near-memory processing. In _2020 ACM/IEEE 47th Annual International Symposium on Computer Architecture (ISCA)_ . IEEE, 790–803.

- [33] Liu Ke, Xuan Zhang, Jinin So, Jong-Geon Lee, Shin-Haeng Kang, Sukhan Lee, Songyi Han, YeonGon Cho, Jin Hyun Kim, Yongsuk Kwon, et al. 2021. Near-memory processing in action: Accelerating personalized recommendation with axdimm. _IEEE Micro_ 42, 1 (2021), 116–127.

- [34] Mahmoud Khairy, Zhesheng Shen, Tor M Aamodt, and Timothy G Rogers. 2020. Accel-sim: An extensible simulation framework for validated gpu modeling. In _2020 ACM/IEEE 47th Annual International Symposium on Computer Architecture (ISCA)_ . IEEE, 473–486.

- [35] Gwangsun Kim, Niladrish Chatterjee, Mike O’Connor, and Kevin Hsieh. 2017. Toward standardized near-data processing with unrestricted data placement for GPUs. In _Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis_ . 1–12.

- [36] Jongmin Kim, Sungmin Yun, Hyesung Ji, Wonseok Choi, Sangpyo Kim, and Jung Ho Ahn. 2025. Anaheim: Architecture and Algorithms for Processing Fully Homomorphic Encryption in Memory. In _2025 IEEE International Symposium on High Performance Computer Architecture (HPCA)_ . IEEE, 1158–1173.

- [37] Sehoon Kim, Coleman Hooper, Amir Gholami, Zhen Dong, Xiuyu Li, Sheng Shen, Michael W Mahoney, and Kurt Keutzer. 2023. Squeezellm: Dense-and-sparse quantization. _arXiv preprint arXiv:2306.07629_ (2023).

- [38] Taesu Kim, Jongho Lee, Daehyun Ahn, Sarang Kim, Jiwoong Choi, Minkyu Kim, and Hyungjun Kim. 2024. QUICK: Quantization-aware Interleaving and Conflict-free Kernel for efficient LLM inference. _arXiv preprint arXiv:2402.10076_ (2024).

- [39] Yulhwa Kim, Jaeyong Jang, Jehun Lee, Jihoon Park, Jeonghoon Kim, Byeongwook Kim, Se Jung Kwon, Dongsoo Lee, et al. 2023. Winning both the accuracy of floating point activation and the simplicity of integer arithmetic. In _The Eleventh International Conference on Learning Representations_ .

- [40] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient memory management for large language model serving with pagedattention. In _Proceedings of the 29th symposium on operating systems principles_ . 611–626.

- [41] Changhun Lee, Jungyu Jin, Taesu Kim, Hyungjun Kim, and Eunhyeok Park. 2024. Owq: Outlier-aware weight quantization for efficient finetuning and inference of large language models. In _Proceedings of the AAAI Conference on Artificial Intelligence_ , Vol. 38. 13355–13364.

- [42] Yiwei Li, Boyu Tian, Yi Ren, and Mingyu Gao. 2024. Stream-Based Data Placement for Near-Data Processing with Extended Memory. In _2024 57th IEEE/ACM International Symposium on Microarchitecture (MICRO)_ . IEEE, 1648–1662.

- [43] Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, WeiChen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. 2024. Awq: Activation-aware weight quantization for on-device llm compression and acceleration. _Proceedings of machine learning and systems_ 6 (2024), 87–100.

- [44] Yujun Lin, Haotian Tang, Shang Yang, Zhekai Zhang, Guangxuan Xiao, Chuang Gan, and Song Han. 2024. Qserve: W4a8kv4 quantization and system co-design for efficient llm serving. _arXiv preprint arXiv:2405.04532_ (2024).

- [45] Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. 2024. DeepSeek-V3 Technical Report. _CoRR_ (2024).

- [46] Zhiwen Mo, Lei Wang, Jianyu Wei, Zhichen Zeng, Shijie Cao, Lingxiao Ma, Naifeng Jing, Ting Cao, Jilong Xue, Fan Yang, et al. 2025. LUT Tensor Core: A Software-Hardware Co-Design for LUT-Based Low-Bit LLM Inference. In _Proceedings of the 52nd Annual International Symposium on Computer Architecture_ . 514–528.

- [47] Hiroyuki Ootomo and Akira Naruse. 2023. Custom 8-bit floating point value format for reducing shared memory bank conflict in approximate nearest neighbor search. _arXiv preprint arXiv:2301.06672_ (2023).

- [48] Andrew Or, Apurva Jain, Daniel Vega-Myhre, Jesse Cai, Charles David Hernandez, Zhenrui Zheng, Driss Guessous, Vasiliy Kuznetsov, Christian Puhrsch, Mark Saroufim, et al. 2025. TorchAO: PyTorch-Native Training-to-Serving Model Optimization. _arXiv preprint arXiv:2507.16099_ (2025).

- [49] Gunho Park, Hyeokjun Kwon, Jiwoo Kim, Jeongin Bae, Baeseong Park, Dongsoo Lee, and Youngjoo Lee. 2025. FIGLUT: An Energy-Efficient Accelerator Design for FP-INT GEMM Using Look-Up Tables. In _2025 IEEE International Symposium on High Performance Computer Architecture (HPCA)_ . IEEE, 1098–1111.

- [50] Gunho Park, Baeseong Park, Minsub Kim, Sungjae Lee, Jeonghoon Kim, Beomseok Kwon, Se Jung Kwon, Byeongwook Kim, Youngjoo Lee, and Dongsoo Lee. 2022. Lut-gemm: Quantized matrix multiplication based on luts for efficient inference in large-scale generative language models. _arXiv preprint arXiv:2206.09557_ (2022).

- [51] Myeong-Jae Park, Jinhyung Lee, Kyungjun Cho, Jihwan Park, Junil Moon, Sung-Hak Lee, Tae-Kyun Kim, Sanghoon Oh, Seokwoo Choi, Yongsuk Choi, et al. 2022. A 192-Gb 12-high 896-GB/s HBM3 DRAM with a TSV auto-calibration scheme and machine-learning-based layout optimization. _IEEE Journal of Solid-State Circuits_ 58, 1 (2022), 256–269.

- [52] Javier Picorel, Djordje Jevdjic, and Babak Falsafi. 2017. Near-memory address translation. In _2017 26th International Conference on Parallel Architectures and Compilation Techniques (PACT)_ . Ieee, 303–317.

- [53] Lance Saldanha and Roman Lysecky. 2009. Float-to-fixed and fixed-to-float hardware converters for rapid hardware/software partitioning of floating point software applications to static and dynamic fixed point coprocessors. _Design automation for embedded systems_ 13, 3 (2009), 139–157.

- [54] Wenqi Shao, Mengzhao Chen, Zhaoyang Zhang, Peng Xu, Lirui Zhao, Zhiqian Li, Kaipeng Zhang, Peng Gao, Yu Qiao, and Ping Luo. 2023. Omniquant: Omnidirectionally calibrated quantization for large language models. _arXiv preprint arXiv:2308.13137_ (2023).

- [55] Gian Singh and Sarma Vrudhula. 2024. A DRAM-based near-memory architecture for accelerated and energy-efficient execution of transformers. In _Proceedings of the Great Lakes Symposium on VLSI 2024_ . 57–62.

- [56] Jaihyuk Song. 2025. AI Revolution Driven by Memory Technology Innovation. In _2025 IEEE International Solid-State Circuits Conference (ISSCC)_ , Vol. 68. IEEE, 26–36.

- [57] Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al. 2023. Llama: Open and efficient foundation language models. _arXiv preprint arXiv:2302.13971_ (2023).

- [58] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. _Advances in neural information processing systems_ 30 (2017).

- [59] Oreste Villa, Mark Stephenson, David Nellans, and Stephen W Keckler. 2019. Nvbit: A dynamic binary instrumentation framework for nvidia gpus. In _Proceedings of the 52nd Annual IEEE/ACM International Symposium on Microarchitecture_ . 372–383.

- [60] Jianyu Wei, Shijie Cao, Ting Cao, Lingxiao Ma, Lei Wang, Yanyong Zhang, and Mao Yang. 2025. T-mac: Cpu renaissance via table lookup for low-bit llm deployment on edge. In _Proceedings of the Twentieth European Conference on Computer Systems_ . 278–292.

- [61] Xiuying Wei, Yunchen Zhang, Xiangguo Zhang, Ruihao Gong, Shanghang Zhang, Qi Zhang, Fengwei Yu, and Xianglong Liu. 2022. Outlier suppression: Pushing the limit of low-bit transformer language models. _Advances in Neural Information Processing Systems_ 35 (2022), 17402–17414.

- [62] Christian Weis, Matthias Jung, Peter Ehses, Cristiano Santos, Pascal Vivet, Sven Goossens, Martijn Koedam, and Norbert Wehn. 2015. Retention time measurements and modelling of bit error rates of WIDE I/O DRAM in MPSoCs. In _2015 Design, Automation & Test in Europe Conference & Exhibition (DATE)_ . IEEE, 495–500.

- [63] Haojun Xia, Zhen Zheng, Xiaoxia Wu, Shiyang Chen, Zhewei Yao, Stephen Youn, Arash Bakhtiari, Michael Wyatt, Donglin Zhuang, Zhongzhu Zhou, et al. 2024. Quant-LLM: accelerating the serving of large language models via FP6-centric algorithm-system co-design on modern GPUs. In _Proceedings of the 2024 USENIX Conference on Usenix Annual Technical Conference_ . 699–713.

- [64] Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, and Song Han. 2023. Smoothquant: Accurate and efficient post-training quantization for large language models. In _International conference on machine learning_ . PMLR, 38087–38099.

- [65] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. 2025. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_ (2025).

- [66] Zhewei Yao, Reza Yazdani Aminabadi, Minjia Zhang, Xiaoxia Wu, Conglong Li, and Yuxiong He. 2022. Zeroquant: Efficient and affordable post-training quantization for large-scale transformers. _Advances in neural information processing systems_ 35 (2022), 27168–27183.

- [67] Susan Zhang, Stephen Roller, Naman Goyal, Mikel Artetxe, Moya Chen, Shuohui Chen, Christopher Dewan, Mona Diab, Xian Li, Xi Victoria Lin, et al. 2022. Opt: Open pre-trained transformer language models. _arXiv preprint arXiv:2205.01068_ (2022).

- [68] Yu Zhang, Mingzi Wang, Lancheng Zou, Wulong Liu, Hui-Ling Zhen, Mingxuan Yuan, and Bei Yu. 2024. Mixpe: Quantization and hardware co-design for efficient llm inference. _arXiv preprint arXiv:2411.16158_ (2024).

- [69] Yilong Zhao, Chien-Yu Lin, Kan Zhu, Zihao Ye, Lequn Chen, Size Zheng, Luis Ceze, Arvind Krishnamurthy, Tianqi Chen, and Baris Kasikci. 2024. Atom: Low-bit quantization for efficient and accurate llm serving. _Proceedings of Machine Learning and Systems_ 6 (2024), 196–209.

- [70] Zhe Zhou, Cong Li, Fan Yang, and Guangyu Sun. 2023. Dimm-link: Enabling efficient inter-dimm communication for near-memory processing. In _2023 IEEE International Symposium on High-Performance Computer Architecture (HPCA)_ . IEEE, 302–316.

- [71] Kan Zhu, Yufei Gao, Yilong Zhao, Liangyu Zhao, Gefei Zuo, Yile Gu, Dedong Xie, Zihao Ye, Keisuke Kamahori, Chien-Yu Lin, et al. 2025. {NanoFlow}: Towards optimal large language model serving throughput. In _19th USENIX Symposium on Operating Systems Design and Implementation (OSDI 25)_ . 749–765.

- [72] Jiaxiang Zou, Yonghao Chen, Xingyu Chen, Chenxi Xu, and Xinyu Chen. 2025. AxCore: A Quantization-Aware Approximate GEMM Unit for LLM Inference. In _Proceedings of the 58th IEEE/ACM International Symposium on Microarchitecture®_ . 839–853.
