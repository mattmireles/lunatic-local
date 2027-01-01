# From Throughput to Deployment Decisions: Roofline-Based Diagnosis for On-Device LLM Inference

> **Paper metadata**
>
> - **Authors:** Zhen Bi, Xueshu Chen, Luoyang Sun, Yuhang Yao, Yan Wang, Qing Shen, Jungang Lou, Cheng Deng
> - **Venue/status:** Accepted at DAI 2026
> - **Published:** arXiv 2026-02-12; revision 2026-12-06
> - **Identifier:** arXiv:2602.11506v5
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2602.11506v5)
> - **Ingest source:** `README/Papers/pdfs/from-throughput-to-deployment-decisions-roofline-based-diagnosis-for-on-device-llm-inference.pdf` ([PDF](https://arxiv.org/pdf/2602.11506))
> - **Source SHA-256:** `362c2107c7b713f989584d69e139025c7b0de45f11c35afcade75a138cbbe2ef`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Expand a figure to see its extracted plot labels. These preserve the PDF text layer, not the spatial association of tick marks and curves. Use the original plots to read a value. Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — E · Which operations keep useful traffic below the streaming rate?
- [GGUF-Metadata Prediction of Single-Sequence llama.cpp Throughput Across Three Systems](./gguf-metadata-prediction-of-single-sequence-llama-cpp-throughput-across-three.md) — Distinguish useful-byte models, runtime effects and actual traffic measurements.
- [Benchmarking LLM Inference on Desktop-Scale NVIDIA Grace Blackwell Clusters](./benchmarking-llm-inference-on-desktop-scale-nvidia-grace-blackwell-clusters.md) — Distinguish useful-byte models, runtime effects and actual traffic measurements.
- [MELTing Point: Mobile Evaluation of Language Transformers](./melting-point-mobile-evaluation-of-language-transformers.md) — Relate device traces to a model of the limiting resource.
- **Papers:** [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](./gptq-accurate-post-training-quantization-for-generative-pre-trained-transformers.md) — cited in references (arXiv:2210.17323)
- **Papers:** [MLPerf Inference Benchmark](./2020-reddi-mlperf-inference-benchmark.md) — cited in references (arXiv:1911.02549)

---

# From Throughput to Deployment Decisions: Roofline-Based Diagnosis for On-Device LLM Inference

Zhen Bi∗, Xueshu Chen∗, Luoyang Sun, Yuhang Yao, Yan Wang, Qing Shen, Jungang Lou✉, Cheng Deng✉

Zhen Bi, Xueshu Chen, Qing Shen, Jungang Lou — Huzhou Normal University, Huzhou, China  
Luoyang Sun — Institution of Automation, Chinese Academy of Sciences, Beijing, China  
Yuhang Yao — Carnegie Mellon University, Pittsburgh, Pennsylvania, USA  
Yan Wang — Alibaba Group, Hangzhou, China  
Cheng Deng — University of Edinburgh, Edinburgh, United Kingdom

bizhen@zjhu.edu.cn, cdeng@ed.ac.uk

∗These authors contributed equally to this work.

## Abstract

On-device large language model inference is increasingly used in industrial NLP systems, but deployment decisions remain difficult to make from latency or throughput alone. These metrics show how fast a model runs, yet they hide the physical reason for that performance. Therefore, we present RooflineDiag, a Roofline-based framework that diagnoses on-device LLM inference by relating measured performance to the memory and compute limits of the target hardware. The framework estimates operational intensity for each deployment and uses it to identify whether the model is constrained by bandwidth, compute or poor hardware fit. It also summarizes memory pressure and optimization headroom through model–hardware diagnostic measures. Experiments across representative on-device settings show that workload shape often determines the bottleneck regime. They further explain why quantization is most useful for memory-bound generation, why deeper models can encounter an early memory wall and why KV-efficient attention improves hardware utilization. Our RooflineDiag turns raw deployment measurements into practical guidance for on-device model selection and optimization.

## Keywords

On-Device LLM, LLM Inference, Deployment Decision

### ACM Reference Format:

Zhen Bi, Xueshu Chen, Luoyang Sun, Yuhang Yao, Yan Wang, Qing Shen, Jungang Lou, and Cheng Deng. 2026. From Throughput to Deployment Decisions: Roofline-Based Diagnosis for On-Device LLM Inference. In _The Eighth International Conference on Distributed Artificial Intelligence (DAI ’26), November 29–December 2, 2026, Hong Kong, China._ ACM, New York, NY, USA, 30 pages.

## 1 Introduction

On-device large language model (LLM) inference is becoming a practical choice for industrial NLP systems, supported by recent progress in edge LLM deployment and compact model design [23, 46, 47]. Running models locally can reduce interaction latency, keep sensitive data on the device, and support use cases where network access is limited or costly, but it also imposes constraints that are much tighter than those in cloud serving. A deployment engineer must therefore reason about whether a candidate model can make effective use of the target device, rather than only whether it achieves high throughput in isolation.

Although common evaluation metrics such as latency, token throughput and memory usage reflect the observed performance of deployed models, they fail to identify the physical constraints behind these measurements and provide limited support for deployment diagnosis. For example, a low generation rate may result from insufficient memory bandwidth, limited compute utilization, excessive KV-cache traffic or an unfavorable match between the model and the device [25, 26]. Without such diagnosis, optimization choices become difficult to generalize: a quantized model, a faster accelerator, or a different attention layout may improve one deployment while bringing little benefit to another [3, 8, 21].

To address these challenges, we present RooflineDiag, a Roofline-based diagnostic framework for on-device LLM inference, building on the Roofline performance model [35]. The framework places each measured deployment on a Roofline plane by estimating its operational intensity and comparing it with the memory-bandwidth and compute ceilings of the target hardware. It further summarizes model–device fit through a compatibility map that captures whether the model fits within the memory budget and whether its computation can approach the device ridge point, complementing recent Roofline-based studies of on-device LLM hardware trends [31]. We apply RooflineDiag to a range of on-device deployment settings and show that workload shape often determines the bottleneck regime. The analysis also explains why quantization mainly helps memory-bound generation, why deeper models can encounter an early memory wall, why KV-efficient attention improves hardware utilization, and why the same model may require different optimization priorities across devices and workload shapes. Our contributions are as follows:

**Figure 1:** Overview of our proposed RooflineDiag. Left: Roofline Diagnostics. Roofline analysis visualizes the remaining inference potential by comparing measured performance with hardware limits. Right: Model-Hardware Compatibility Map. The green region denotes the best model–hardware match; the other regions indicate bandwidth-bound, memory-limited and offload-required deployments.

<details>
<summary>Figure 1: plot labels (PDF text layer)</summary>

```text
Ridge Point Peak compute performance
Offload-required Memory-limited
Bandwidth-bound Good Match
The ideal LLM
Operational Intensity  Compute-fit Ratio
Peak memory bandwidth
Performance
Memor Pressurey
```

</details>

- We introduce RooflineDiag, an interpretable Roofline-based framework that turns on-device LLM measurements into deployment-oriented bottleneck diagnosis.
- We develop model–hardware diagnostic measures, including a Model–Hardware Compatibility Map and Relative Inference Potential, to characterize compute fit, memory pressure, and optimization headroom.
- We conduct a systematic empirical study of representative on-device LLM deployments and derive practical guidelines for model selection, compression, and hardware matching.

## 2 RooflineDiag: A Deployment Diagnosis Pipeline

RooflineDiag translates measured inference performance into deployment-oriented diagnosis through three steps. First, it estimates the computation and data movement of each inference phase from the model architecture and workload configuration. Second, it combines these estimates with measured latency to place the deployment on the Roofline plane and identify its dominant hardware constraint. Finally, it summarizes optimization headroom and model–hardware compatibility to recommend whether deployment improvements should prioritize memory traffic, compute utilization, model compression, or a different hardware target (shown in Figure 1).

### 2.1 Roofline Diagnostics and Inference Potential

_Phase-aware diagnosis._ Autoregressive LLM serving consists of two phases with different deployment behavior. The _prefill_ phase processes the prompt in parallel and is more compute intensive, while the _decode_ phase generates one token at a time and repeatedly accesses model weights and the growing KV cache. Many NLP applications are judged by sustained generation rate and responsiveness, so our method view reports both phases when logs are available and emphasizes decode as the dominant steady-state deployment regime.

For each phase, we instantiate the Roofline coordinates from three quantities: analytical work, estimated data movement and measured latency. Let _𝑊𝜙_ denote the estimated FLOPs for phase _𝜙_ ∈{prefill _,_ decode}, _𝑄𝜙_ denote the corresponding byte traffic, and _𝑇𝜙_ denote the measured phase latency. The achieved performance and operational intensity are

$$P_\phi = \frac{W_\phi}{T_\phi}, \qquad OI_\phi = \frac{W_\phi}{Q_\phi} \tag{1}$$

We estimate _𝑊𝜙_ using the analytical formulas (Appendix D.3), which account for linear projections, attention, FFN layers and heterogeneous attention layouts such as MHA and GQA. We estimate _𝑄𝜙_ as the data that must be moved to execute the phase: weight reads dominate repeated decoding, while the KV cache term grows with context length and depends directly on the number of key-value heads.

In the implementation, phase latencies can be recovered from throughput logs as

$$T_{\text{prefill}} \approx \frac{N_{\text{prompt}}}{TPS_{\text{prompt}}}, \qquad T_{\text{decode}} \approx \frac{N_{\text{gen}}}{TPS_{\text{gen}}} \tag{2}$$

This also yields a simple workload decomposition: _𝑇_ e2e ≈ _𝑇_ prefill + _𝑇_ decode and share _𝜙_ = _𝑇𝜙_ / _𝑇_ e2e. These phase shares are not intended to replace full system tracing; rather, they make the deployment measurements directly interpretable for developers who need to decide whether a deployment should prioritize faster prompt ingestion, higher sustained generation rate, KV-cache reduction, quantization or a different hardware target.

Finally, we characterize each hardware substrate by its measured or vendor reported peak compute _𝑃𝑝𝑒𝑎𝑘_ and memory bandwidth _𝐵𝑊𝑝𝑒𝑎𝑘_ , giving the ridge point _𝑅_ = _𝑃𝑝𝑒𝑎𝑘_ / _𝐵𝑊𝑝𝑒𝑎𝑘_ . A phase with _𝑂𝐼𝜙 < 𝑅_ is interpreted as bandwidth sensitive, while a phase with _𝑂𝐼𝜙_ ≥ _𝑅_ has enough arithmetic intensity to approach the compute ceiling if kernels and runtime scheduling are efficient. **Relative inference potential.** We define _Relative Inference Potential_ as normalized deployment headroom rather than an unnormalized geometric distance. For a measured point ( _𝑂𝐼, 𝑃𝑎𝑡𝑡_ ) on a device with peak compute _𝑃𝑝𝑒𝑎𝑘_ , peak memory bandwidth _𝐵𝑊𝑝𝑒𝑎𝑘_ , and ridge point _𝑅_ = _𝑃𝑝𝑒𝑎𝑘_ / _𝐵𝑊𝑝𝑒𝑎𝑘_ , we report:

$$H_{\text{mem}} = \max(0, R - OI)/R \tag{3}$$

$$H_{\text{comp}} = \max(0, P_{\text{peak}} - P_{\text{att}})/P_{\text{peak}} \tag{4}$$

_𝐻𝑚𝑒𝑚_ measures the relative gap to the ridge along the operational-intensity axis and _𝐻𝑐𝑜𝑚𝑝_ measures the remaining compute headroom relative to the empirical compute ceiling.

We do not directly rank points across different regimes with a single scalar and RooflineDiag reports ( _𝐻𝑚𝑒𝑚, 𝐻𝑐𝑜𝑚𝑝_ ) together with the point location instead. This keeps the diagnostic interpretable and dimensionless while still indicating the likely direction of deployment optimization.

**Figure 2:** Comparison of roofline models across different input-output sequence length scenarios on Apple M1 Pro. Performance is evaluated in FP16 precision for Qwen2.5-Instruct (GQA), Llama-3.2-Instruct (GQA), PLM-Instruct (MLA), and SmolLM2-Instruct (MHA). The markers represent four deployment-oriented inference scenarios: SISO, SILO, LISO, and LILO. Detailed analysis of the sensitivity to attention mechanisms is provided in subsequent sections. The comprehensive and detailed results across a wider range of hardware devices are in Appendix D.5.

<details>
<summary>Figure 2: plot labels (PDF text layer)</summary>

```text
Model: Qwen2.5-Instruct Model: Llama-3.2-Instruct Model: PLM-Instruct Model: SmolLM2-Instruct
10 13 10 13 10 13 10 13
10 12 10 12 10 12 10 12
10 11 10 11 10 11 10 11
10 10 10 10 10 10 10 10
10 9 Theo Memory Access Bound 10 9 Theo Memory Access Bound 10 9 Theo Memory Access Bound 10 9 Theo Memory Access Bound
Theo Computation Bound Theo Computation Bound Theo Computation Bound Theo Computation Bound
10 8 Real Memory Access Bound Real Computation Bound 10 8 Real Memory Access Bound Real Computation Bound 10 8 Real Memory Access Bound Real Computation Bound 10 8 Real Memory Access Bound Real Computation Bound
Real Ridge: 35.83 Real Ridge: 35.83 Real Ridge: 35.83 Real Ridge: 35.83
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out)
LISO (Long In, Short Out) LISO (Long In, Short Out) LISO (Long In, Short Out) LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
```

</details>

**Figure 3:** The figure shows the inference performance of Qwen2.5-Instruct FP16, Q8_0, and Q4_K_M with 2 to 64 layers (Experimental platform: Apple M1 Pro). Comprehensive deployment measurements are in Appendix D.5.

<details>
<summary>Figure 3: plot labels (PDF text layer)</summary>

```text
1e9 FP16 | LILO 1e10 FP16 | LISO 1e7 FP16 | SILO 1e9 FP16 | SISO
5 87 5 1.751.50 Layers: 2Layers: 4Layers: 6
4 6 4 1.25 Layers: 8
3 54 3 1.00 Layers: 10Layers: 12
2 3 2 0.750.50 Layers: 14Layers: 16
1 21 1 0.25 Layers: 18Layers: 20
0.5 1.0 1.5 2.0 2.5 3.0 3.5 10 20 30 40 50 60 0.005 0.010 0.015 0.020 0.025 0.030 0.035 0.2 0.4 0.6 0.8 1.0 Layers: 22
1e9 Q8_0 | LILO 1e10 Q8_0 | LISO 7 1e7 Q8_0 | SILO 1e9 Q8_0 | SISO Layers: 24
6 87 6 2.0 Layers: 26Layers: 28
5 6 5 Layers: 30
4 5 4 1.5 Layers: 32Layers: 34
3 4 3 1.0 Layers: 36
2 3 2 Layers: 38
2 0.5 Layers: 40
1 1 1 Layers: 42
1 2 3 4 5 6 7 20 40 60 80 100 120 0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.50 0.75 1.00 1.25 1.50 1.75 2.00 2.25 2.50 Layers: 44
1e9 Q4_K_M | LILO 1e10 Q4_K_M | LISO 1e7 Q4_K_M | SILO 1e9 Q4_K_M | SISO Layers: 46
87 87 987 3.02.5 Layers: 48Layers: 50Layers: 52
6 6 6 2.0 Layers: 54
5 5 5 Layers: 56
4 4 4 1.5 Layers: 58
3 3 3 1.0 Layers: 60
2 2 2 Layers: 62
1 1 1 0.5 Layers: 64
2 4 6 8 10 12 14 25 50 75 100 125 150 175 200 0.02 0.04 0.06 0.08 0.10 0.12 0.14 1.0 1.5 2.0 2.5 3.0 3.5 4.0 4.5 5.0
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance(FLOPs/sec)
Performance(FLOPs/sec)
Performance(FLOPs/sec)
```

</details>

### 2.2 From Model–Hardware Compatibility to Deployment Actions

RooflineDiag builds a compatibility map for representative on-device and small language models with publicly available architecture configurations. The map is not intended to exhaustively cover all edge models and it provides a reusable placement rule for developers who need to estimate whether a candidate LLM is likely to match a target device before conducting full deployment profiling.

The horizontal axis in the map is _model-side normalized operational intensity_ :

$$COI = \frac{OI_{\text{model}}}{R_{\text{hw}}}, \qquad R_{\text{hw}} = \frac{P_{\text{peak}}}{BW_{\text{peak}}} \tag{5}$$

_𝑂𝐼𝑚𝑜𝑑𝑒𝑙_ = _𝑊_ / _𝑄_ is estimated from the model architecture and workload, while _𝑅ℎ𝑤_ is the hardware ridge point. The vertical axis measures memory pressure. We use weight memory pressure for overall deployability and KV-cache pressure for long-context generation:

$$M_{\text{weight}} = \frac{B_{\text{weight}}}{B_{\text{device}}}, \quad B_{\text{weight}} \approx n_{\text{params}} \cdot b_{\text{param}}, \qquad M_{KV} = \frac{B_{KV}}{B_{\text{device}}} \tag{6}$$

Here _𝐵𝑑𝑒𝑣𝑖𝑐𝑒_ is the available device memory, _𝑛𝑝𝑎𝑟𝑎𝑚𝑠_ is the number of model parameters and _𝑏𝑝𝑎𝑟𝑎𝑚_ is bytes per parameter under the target precision. When a deployed artifact is available, we use its GGUF file size or the measured loaded footprint as _𝐵𝑤𝑒𝑖𝑔ℎ𝑡_ to capture quantization metadata, tensor padding, and runtime-specific storage overhead. For the MHA and GQA models evaluated in this work, the KV cache can be approximated directly from the configuration:

$$B^{layer}_{KV/token} = 2 \cdot n_{kv} \cdot d_{head} \cdot b_{elem} \tag{7}$$

$$B_{KV} = B^{layer}_{KV/token} \cdot L \cdot N \tag{8}$$

where _𝑛𝑘𝑣_ is the number of key-value heads, _𝑑ℎ𝑒𝑎𝑑_ is the per-head dimension, _𝑏𝑒𝑙𝑒𝑚_ is bytes per KV element, _𝐿_ is the number of layers and _𝑁_ is the active context length (the detailed explanation is in Appendix Table 4).

The Compatibility Map converts the two coordinates into four industrial deployment-oriented regions (the visualization result is shown on the right side of Figure 1):

- **Good match** (high _𝐶𝑂𝐼_ , low memory pressure). The model has relatively high compute fit and low memory pressure. It is therefore a plausible match for the target device, and practitioners can proceed to application-level validation of quality, latency, and energy consumption.
- **Bandwidth-bound** (low _𝐶𝑂𝐼_ , low memory pressure). The model fits within the available memory budget but has relatively low compute fit. Its inference performance is likely to be constrained by data movement, particularly during autoregressive decoding. Quantization, weight-layout optimization, and KV-cache reduction should therefore be prioritized.
- **Memory-limited** (high _𝐶𝑂𝐼_ , high memory pressure). The model has relatively high compute fit but places substantial pressure on device memory. Although its computation can potentially use the hardware effectively, deployment may encounter out-of-memory failures or unstable offloading behavior. Lower precision, a shorter context window, or a device with a larger memory budget may be required.
- **Offload-required or poor fit** (low _𝐶𝑂𝐼_ , high memory pressure). The model combines low compute fit with high memory pressure. Such a deployment is likely to require CPU or system-memory offloading while still remaining bandwidth sensitive. It should be avoided when possible or treated as a fallback configuration with an expected latency penalty.

**Table 1: Representative industrial workload archetypes for the four input–output shapes. (SISO: Short-Input-Short-Output, SILO: Short-Input-Long-Output, LISO: Long-Input-Short-Output, LILO: Long-Input-Long-Output)**

| Shape | Industrial workload | Primary serving concern |
|---|---|---|
| SISO | Intent routing; short-form assistance | Interactive latency |
| SILO | Drafting; code or long-form generation | Decode throughput |
| LISO | RAG/QA; document extraction | Prompt processing Time to first token (TTFT) |
| LILO | Summarization; translation; reporting | End-to-end latency and memory |

In summary, RooflineDiag produces three complementary outputs for each model–workload–device configuration. The Roofline location identifies the dominant hardware regime, _Relative Inference Potential_ characterizes the remaining optimization headroom and the Compatibility Map summarizes model–hardware fit and the corresponding deployment action. In the following section, we use these diagnostics to explain how workload shape, model depth, attention architecture, quantization, and hardware choice affect on-device LLM inference.

## 3 From Roofline Diagnosis to Deployment Decisions

We apply RooflineDiag to typical on-device platforms, such as laptop GPUs, unified-memory SoCs, edge AI modules, and low-power CPUs. Detailed settings are in Appendix D.3.

### 3.1 Workload-Aware Optimization Priorities

**Observation.** Figure 2 shows that input-output shape alone can move the same model across the Roofline plane. We evaluate four input–output workload shapes, with representative industrial applications listed in Table 1. SILO-like workloads stay far from the ridge, whereas LISO-like workloads move closer to it.

**Diagnosis.** The bottleneck depends on useful computation per byte moved. SILO streams weights with limited attention work per token, keeping decoding bandwidth-sensitive; LISO raises OI through long-context attention.

**Deployment implication.** Generation-heavy products can reduce weight and KV-cache traffic rather than move to a higher-FLOP accelerator. Long-context applications should instead check kernel efficiency, batching and device ridge-point fit.

**Figure 4:** Cross-device TPS for Qwen2.5-1.5B-Instruct in Q8_0 across SISO, LISO, SILO and LILO workloads. Each cell reports prefill/decode TPS, revealing device-specific throughput differences across workload shapes.

**Figure 5:** Cross-device Roofline comparison and measured LISO performance. The left panel compares hardware ridge points across representative devices, while the right panel shows how MLA, MHA, and GQA deployments shift across Apple M1 Pro and RTX 3070 Ti Laptop platforms.

**Figure 6:** Theoretical and measured Roofline gaps across on-device hardware. The bandwidth and computation gaps show how device-specific ceilings reshape the optimization headroom available to the same deployment strategy.

<details>
<summary>Figure 6: plot labels (PDF text layer)</summary>

```text
10 14 Theoretical Roofline Comparison Measured Performance - LISO Scenario
10 12
10 13
10 12
10 11
10 11
[M1 Pro] GQA: Qwen2.5-Instruct FP16
Apple M1 Pro (Ridge: 25.39) [M1 Pro] MLA: PLM-Instruct FP16
10 10 RTX 3090 (Ridge: 38.00) [M1 Pro] MHA: SmolLM2-Instruct FP16
RTX 3070Ti Laptop (Ridge: 37.05) [3070Ti Laptop] GQA: Qwen2.5-Instruct FP16
Jetson Orin Nano Super 8G (Ridge: 20.48) [3070Ti Laptop] MLA: PLM-Instruct FP16
Raspberry Pi 5 (Ridge: 8.98) [3070Ti Laptop] MHA: SmolLM2-Instruct FP16
10 9 10 −2 10 −1 10 0 10 1 10 2 10 3 2 × 10 1 3 × 10 1 4 × 10 1 6 × 10 1
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Figure 5: Cross-device Roofline comparison and measured LISO performance. The left panel compares hardware ridge points
across representative devices, while the right panel shows how MLA, MHA, and GQA deployments shift across Apple M1 Pro
and RTX 3070 Ti Laptop platforms.
Apple M1 Pro RTX 3070Ti Laptop Jetson Orin Nano Super 8G Raspberry Pi 5
10 13 10 11
10 12
10 12
Theoretical 10 12 Theoretical 10 11 Theoretical 10 10 Theoretical
Measured Measured Measured Measured
10 11 Theo Ridge: 25.39 Theo Ridge: 37.05 Theo Ridge: 20.48 Theo Ridge: 9.00
Real Ridge: 35.83 10 11 Real Ridge: 43.18 Real Ridge: 22.56 Real Ridge: 20.13
Bandwidth Gap Bandwidth Gap Bandwidth Gap 10 9 Bandwidth Gap
Computation Gap Computation Gap 10 10 Computation Gap Computation Gap
10 −1 10 0 10 1 10 2 10 −1 10 0 10 1 10 2 10 −1 10 0 10 1 10 2 10 −1 10 0 10 1 10 2
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance (FLOPs/sec) Performance (FLOPs/sec)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
```

</details>

### 3.2 Memory-Aware Model Sizing under Device Constraints

**Observation.** Figure 3 shows a non-monotonic depth effect. Adding a few layers improves performance, but deeper configurations can stop moving right and regress in operational intensity. **Diagnosis.** Early gains amortize fixed runtime overheads. After the shallow high-utilization region, each added layer increases repeated weight traffic, which outpaces useful compute reuse and pushes decoding back toward the bandwidth-sensitive region. **Deployment implication.** A loadable larger model is not always a better deployment. When operational intensity flattens or regresses, choose a smaller model, stronger compression, KV-cache reduction, or a larger-memory device instead of adding layers.

### 3.3 Architecture-Aware Model Selection for KV-Intensive Workloads

**Observation.** Figure 7 compares MHA, GQA, and MLA at a similar model scale. The points separate by attention design: lower KV-cache traffic corresponds to higher operational intensity and achieved performance, with MLA showing the strongest placement. **Diagnosis.** Attention layout changes KV traffic per generated token. MHA has the largest KV traffic, GQA reduces it through shared key-value heads, and MLA-style latent compression reduces it further, shifting deployments away from bandwidth sensitivity. **Deployment implication.** Attention type is a deployment decision, not only a modeling detail. For long-context or long-output applications, KV-efficient attention can be more useful than higher peak FLOPs because it attacks the traffic source below the ridge.

**Figure 7:** Impact of MHA, GQA and MLA architectures on inference efficiency. Models are layer-adjusted to approximately 1.5B parameters, as indicated in each label, and tested in FP16 on an Apple M1 Pro. The distribution across the Roofline plane illustrates the efficiency gains of latent-based attention variations.

<details>
<summary>Figure 7: plot labels (PDF text layer)</summary>

```text
10 13 Roofline Analysis of Attention Variants (~1.5B)
10 12
10 11
10 10
10 9
Theoretical Memory Access Bound
Theoretical Computation Bound
10 8 Measured Memory Access Bound
Measured Computation Bound
Measured Ridge: 35.83 FLOPs/Byte
10 7 GQA: Qwen2.5-1.5B-Instruct-28-layers FP16
MLA: PLM-1.8B-Instruct-26-layers FP16
MHA: SmolLM2-1.7B-Instruct-21-layers FP16
10 6
10 −3 10 −2 10 −1 10 0 10 1 10 2 10 3 10 4
Operational Intensity (FLOPs/Byte)
Performance (FLOPs/sec)
```

</details>

### 3.4 When Quantization Pays Off in Deployment

**Observation.** Appendix Figures 16–18 compare FP16, Q8_0, and Q4_K_M. Lower precision improves many decoding-heavy points, especially SILO-like workloads. LISO-like points are already closer to the ridge, so the marginal gain is smaller.

**Diagnosis.** Quantization helps most when memory traffic is limiting. In generation-heavy decoding, each token rereads model weights, so fewer bytes per parameter reduce bandwidth pressure. Near the ridge, kernel efficiency and compute utilization become more visible.

**Deployment implication.** Prioritize quantization for points deep in the bandwidth-sensitive region, especially long-output generation. Near-ridge workloads benefit more from kernel optimization, batching or better-matched compute resources.

### 3.5 Compatibility-Guided Hardware Selection

Sections 3.1–3.4 use Roofline location and inference potential to explain bottlenecks caused by workload, scale, attention and precision. We next aggregate these signals with the Compatibility Map, which translates compute fit and memory pressure into good-match, bandwidth-bound, memory-limited or offload-required deployment actions.

Figure 4 shows that raw TPS varies across devices and workload shapes. Figures 5 and 6 connect this variation to ridge points and ceiling gaps. The Compatibility Map in Figure 1 then turns the same evidence into hardware-selection guidance: prefer high compute fit with tolerable memory pressure, otherwise use quantization, KV-cache reduction, offloading, or another device.

### 3.6 Industrial Case Study: On-Device Elevator Fault Diagnosis

We preliminarily applied ROOFLINEDIAG to the on-device deployment of an LLM-based elevator fault diagnosis system. The system processes elevator alarm information, maintenance records, and fault descriptions, and generates structured diagnostic reports for frontline maintenance experts. This workload typically involves relatively long inputs and detailed outputs, making end-to-end latency, memory consumption, and sustained decoding performance critical deployment concerns. ROOFLINEDIAG was used to identify the dominant hardware bottlenecks and guide the selection of model size, quantization precision, context length, and target edge hardware. In particular, the diagnosis revealed deployment configurations in which memory traffic and model footprint, rather than peak compute capability, were the primary constraints, motivating the use of lower-precision models and more memory-efficient configurations. The resulting deployment achieved substantially better model–device compatibility and inference efficiency, while retaining the ability to generate practically useful diagnostic reports. This preliminary application demonstrates that ROOFLINEDIAG can serve not only as an analytical tool, but also as a practical decision layer for deploying LLM-based industrial maintenance systems.

## 4 Conclusion

We presented RooflineDiag, an interpretable framework that turns on-device LLM measurements into deployment-oriented bottleneck diagnosis. It combines Roofline location, _Relative Inference Potential_ and a Model–Hardware Compatibility Map to characterize hardware regime, headroom, compute fit and memory pressure. Across representative deployments, we showed how workload shape, model depth, attention, quantization and hardware choice affect inference efficiency. These results guide model selection, compression and hardware matching for on-device LLM deployment. Rather than treating throughput as an isolated metric, the framework connects measured performance to actionable deployment choices under device constraints. The industrial case study further illustrates how this diagnosis supports practical configuration decisions in maintenance settings.

## Limitations and Responsible Deployment

RooflineDiag is an interpretable framework, not a complete performance or safety assessment. It identifies bandwidth, compute, and memory bottlenecks but does not capture all runtime effects or application-specific risks. Results may vary with proprietary accelerators, hidden optimizations, batching, and prompt patterns. For deployments involving sensitive or proprietary data, practitioners should verify model and data licenses, privacy and security safeguards, applicable consent and compliance, and human oversight. These efficiency recommendations alone do not establish fairness, safety, legal compliance, or suitability for high-impact decisions. Teams should validate recommendations locally before deployment.

## Acknowledgments

This work was supported by the Zhejiang Provincial Market Supervision Administration (2026) Science and Technology Program Project (Peak Project) under Grant JF2026004, the National Natural Science Foundation of China under Grant 62506128, the Zhejiang Provincial Natural Science Foundation of China under Grants LQN25F020023 and LRG25F030003, and the Huzhou Key Research and Development Program under Grant 2025YZ23.

## References

- [1] Marah I Abdin, Sam Ade Jacobs, Ammar Ahmad Awan, Jyoti Aneja, Ahmed Awadallah, Hany Awadalla, Nguyen Bach, Amit Bahree, Arash Bakhtiari, Harkirat S. Behl, Alon Benhaim, Misha Bilenko, Johan Bjorck, Sébastien Bubeck, Martin Cai, Caio César Teodoro Mendes, Weizhu Chen, Vishrav Chaudhary, Parul Chopra, Allie Del Giorno, Gustavo de Rosa, Matthew Dixon, Ronen Eldan, Dan Iter, Amit Garg, Abhishek Goswami, Suriya Gunasekar, Emman Haider, Junheng Hao, Russell J. Hewett, Jamie Huynh, Mojan Javaheripi, Xin Jin, Piero Kauffmann, Nikos Karampatziakis, Dongwoo Kim, Mahoud Khademi, Lev Kurilenko, James R. Lee, Yin Tat Lee, Yuanzhi Li, Chen Liang, Weishung Liu, Eric Lin, Zeqi Lin, Piyush Madan, Arindam Mitra, Hardik Modi, Anh Nguyen, Brandon Norick, Barun Patra, Daniel Perez-Becker, Thomas Portet, Reid Pryzant, Heyang Qin, Marko Radmilac, Corby Rosset, Sambudha Roy, Olatunji Ruwase, Olli Saarikivi, Amin Saied, Adil Salim, Michael Santacroce, Shital Shah, Ning Shang, Hiteshi Sharma, Xia Song, Masahiro Tanaka, Xin Wang, Rachel Ward, Guanhua Wang, Philipp A. Witte, Michael Wyatt, Can Xu, Jiahang Xu, Sonali Yadav, Fan Yang, Ziyi Yang, Donghan Yu, Chengruidong Zhang, Cyril Zhang, Jianwen Zhang, Li Lyna Zhang, Yi Zhang, Yue Zhang, Yunan Zhang, and Xiren Zhou. 2024. Phi-3 Technical Report: A Highly Capable Language Model Locally on Your Phone. _CoRR_ abs/2404.14219 (2024). arXiv:2404.14219 doi:10.48550/ARXIV.2404.14219

- [2] Megha Agarwal, Asfandyar Qureshi, Nikhil Sardana, Linden Li, Julian Quevedo, and Daya Khudia. 2023. LLM Inference Performance Engineering: Best Practices. Databricks Blog, October 12, 2023. https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices

- [3] Keivan Alizadeh, Iman Mirzadeh, Dmitry Belenko, S. Khatamifard, Minsik Cho, Carlo C. del Mundo, Mohammad Rastegari, and Mehrdad Farajtabar. 2024. LLM in a flash: Efficient Large Language Model Inference with Limited Memory. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), ACL 2024, Bangkok, Thailand, August 11-16, 2024_ , Lun-Wei Ku, Andre Martins, and Vivek Srikumar (Eds.). Association for Computational Linguistics, 12562–12584. doi:10.18653/V1/2024.ACL-LONG.678

- [4] Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron, Martin Jaggi, Dan Alistarh, Torsten Hoefler, and James Hensman. 2024. QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs. In _Advances in Neural Information Processing Systems 37: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024, Vancouver, BC, Canada, December 10 - 15, 2024_ , Amir Globersons, Lester Mackey, Danielle Belgrave, Angela Fan, Ulrich Paquet, Jakub M. Tomczak, and Cheng Zhang (Eds.). http://papers.nips.cc/paper_files/paper/2024/hash/b5b939436789f76f08b9d0da5e81af7c-Abstract-Conference.html

- [5] Zhen Bi, Zhenlin Hu, Xueshu Chen, Mingyang Chen, Cheng Deng, Yida Xue, Zhen Wang, Qing Shen, Ningyu Zhang, and Jungang Lou. 2026. Logical Structure as Knowledge: Enhancing LLM Reasoning via Structured Logical Knowledge Density Estimation. In _Findings of the Association for Computational Linguistics, ACL 2026, San Diego, California, United States, July 2-7, 2026_ , Maria Liakata, Viviane P. Moreira, Jiajun Zhang, and David Jurgens (Eds.). Association for Computational Linguistics, 8978–8999. doi:10.18653/V1/2026.FINDINGS-ACL.436

- [6] Lingjiao Chen, Matei Zaharia, and James Zou. 2024. FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. _Trans. Mach. Learn. Res._ 2024 (2024). https://openreview.net/forum?id=cSimKw5p6R

- [7] Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, Parker Schuh, Kensen Shi, Sasha Tsvyashchenko, Joshua Maynez, Abhishek Rao, Parker Barnes, Yi Tay, Noam Shazeer, Vinodkumar Prabhakaran, Emily Reif, Nan Du, Ben Hutchinson, Reiner Pope, James Bradbury, Jacob Austin, Michael Isard, Guy Gur-Ari, Pengcheng Yin, Toju Duke, Anselm Levskaya, Sanjay Ghemawat, Sunipa Dev, Henryk Michalewski, Xavier Garcia, Vedant Misra, Kevin Robinson, Liam Fedus, Denny Zhou, Daphne Ippolito, David Luan, Hyeontaek Lim, Barret Zoph, Alexander Spiridonov, Ryan Sepassi, David Dohan, Shivani Agrawal, Mark Omernick, Andrew M. Dai, Thanumalayan Sankaranarayana Pillai, Marie Pellat, Aitor Lewkowycz, Erica Moreira, Rewon Child, Oleksandr Polozov, Katherine Lee, Zongwei Zhou, Xuezhi Wang, Brennan Saeta, Mark Diaz, Orhan Firat, Michele Catasta, Jason Wei, Kathy Meier-Hellstern, Douglas Eck, Jeff Dean, Slav Petrov, and Noah Fiedel. 2023. PaLM: Scaling Language Modeling with Pathways. _J. Mach. Learn. Res._ 24 (2023), 240:1–240:113.

- [8] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. In _Advances in Neural Information Processing Systems 35: Annual Conference on Neural Information Processing Systems 2022, NeurIPS 2022, New Orleans, LA, USA, November 28 - December 9, 2022_ , Sanmi Koyejo, S. Mohamed, A. Agarwal, Danielle Belgrave, K. Cho, and A. Oh (Eds.). http://papers.nips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html

- [9] DeepSeek-AI. 2024. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. _CoRR_ abs/2405.04434 (2024). arXiv:2405.04434 doi:10.48550/ARXIV.2405.04434

- [10] Cheng Deng, Luoyang Sun, Jiwen Jiang, Yongcheng Zeng, Xinjian Wu, Wenxin Zhao, Qingfa Xiao, Jiachuan Wang, Haoyang Li, Lei Chen, Lionel M. Ni, Haifeng Zhang, and Jun Wang. 2025. PLM: Efficient Peripheral Language Models Hardware-Co-Designed for Ubiquitous Computing. _CoRR_ abs/2503.12167 (2025). arXiv:2503.12167 doi:10.48550/ARXIV.2503.12167

- [11] Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. 2022. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. _CoRR_ abs/2210.17323 (2022). arXiv:2210.17323 doi:10.48550/ARXIV.2210.17323

- [12] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. 2021. Measuring Massive Multitask Language Understanding. In _9th International Conference on Learning Representations, ICLR 2021, Virtual Event, Austria, May 3-7, 2021_ . OpenReview.net. https://openreview.net/forum?id=d7KBjmI3GmQ

- [13] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals, and Laurent Sifre. 2022. Training Compute-Optimal Large Language Models. _CoRR_ abs/2203.15556 (2022). arXiv:2203.15556 doi:10.48550/ARXIV.2203.15556

- [14] Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer, and Amir Gholami. 2024. KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization. In _Advances in Neural Information Processing Systems 37: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024, Vancouver, BC, Canada, December 10 - 15, 2024_ , Amir Globersons, Lester Mackey, Danielle Belgrave, Angela Fan, Ulrich Paquet, Jakub M. Tomczak, and Cheng Zhang (Eds.). http://papers.nips.cc/paper_files/paper/2024/hash/028fcbcf85435d39a40c4d61b42c99a4-Abstract-Conference.html

- [15] Shengding Hu, Yuge Tu, Xu Han, Chaoqun He, Ganqu Cui, Xiang Long, Zhi Zheng, Yewei Fang, Yuxiang Huang, Weilin Zhao, Xinrong Zhang, Zhen Leng Thai, Kai Zhang, Chongyi Wang, Yuan Yao, Chenyang Zhao, Jie Zhou, Jie Cai, Zhongwu Zhai, Ning Ding, Chao Jia, Guoyang Zeng, Dahai Li, Zhiyuan Liu, and Maosong Sun. 2024. MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies. _CoRR_ abs/2404.06395 (2024). arXiv:2404.06395 doi:10.48550/ARXIV.2404.06395

- [16] Saki Imai, Rina Nakazawa, Marcelo Amaral, Sunyanan Choochotkaew, and Tatsuhiro Chiba. 2024. Predicting LLM Inference Latency: A Roofline-Driven ML Method. In _Machine Learning for Systems Workshop at NeurIPS 2024_ . https://neurips.cc/virtual/2024/103606

- [17] Yinsicheng Jiang, Yao Fu, Yeqi Huang, Ping Nie, Zhan Lu, Leyang Xue, Congjie He, Man-Kit Sit, Jilong Xue, Li Dong, Ziming Miao, Dayou Du, Tairan Xu, Kai Zou, Edoardo Maria Ponti, and Luo Mai. 2025. MoE-CAP: Benchmarking Cost, Accuracy and Performance of Sparse Mixture-of-Experts Systems. In _Advances in Neural Information Processing Systems 38: Annual Conference on Neural Information Processing Systems 2025, NeurIPS 2025, San Diego, CA, USA, December 2-7, 2025 / Mexico City, Mexico, November 30 - December 5, 2025_ , Danielle Belgrave, Cheng Zhang, Laura N. Montoya, Hsuan-Tien Lin, Razvan Pascanu, Piotr Koniusz, Marzyeh Ghassemi, Nancy Chen, Iván Vladimir Meza Ruíz, and Arturo Loaiza-Bonilla (Eds.). http://papers.nips.cc/paper_files/paper/2025/hash/74bd547997917a20331d6df5e6049d6a-Abstract-Datasets_and_Benchmarks_Track.html

- [18] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. 2020. Scaling Laws for Neural Language Models. _CoRR_ abs/2001.08361 (2020). arXiv:2001.08361 https://arxiv.org/abs/2001.08361

- [19] Chunyuan Li, Cliff Wong, Sheng Zhang, Naoto Usuyama, Haotian Liu, Jianwei Yang, Tristan Naumann, Hoifung Poon, and Jianfeng Gao. 2023. LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day. In _Advances in Neural Information Processing Systems 36: Annual Conference on Neural Information Processing Systems 2023, NeurIPS 2023, New Orleans, LA, USA, December 10 - 16, 2023_ , Alice Oh, Tristan Naumann, Amir Globerson, Kate Saenko, Moritz Hardt, and Sergey Levine (Eds.). http://papers.nips.cc/paper_files/paper/2023/hash/5abcdf8ecdcacba028c6662789194572-Abstract-Datasets_and_Benchmarks.html

- [20] Percy Liang, Rishi Bommasani, Tony Lee, Dimitris Tsipras, Dilara Soylu, Michihiro Yasunaga, Yian Zhang, Deepak Narayanan, Yuhuai Wu, Ananya Kumar, Benjamin Newman, Binhang Yuan, Bobby Yan, Ce Zhang, Christian Cosgrove, Christopher D. Manning, Christopher Ré, Diana Acosta-Navas, Drew A. Hudson, Eric Zelikman, Esin Durmus, Faisal Ladhak, Frieda Rong, Hongyu Ren, Huaxiu Yao, Jue Wang, Keshav Santhanam, Laurel J. Orr, Lucia Zheng, Mert Yüksekgönül, Mirac Suzgun, Nathan Kim, Neel Guha, Niladri S. Chatterji, Omar Khattab, Peter Henderson, Qian Huang, Ryan Chi, Sang Michael Xie, Shibani Santurkar, Surya Ganguli, Tatsunori Hashimoto, Thomas Icard, Tianyi Zhang, Vishrav Chaudhary, William Wang, Xuechen Li, Yifan Mai, Yuhui Zhang, and Yuta Koreeda. 2023. Holistic Evaluation of Language Models. _Trans. Mach. Learn. Res._ 2023 (2023). https://openreview.net/forum?id=iO4LZibEqW

- [21] Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. 2024. AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration. In _Proceedings of the Seventh Annual Conference on Machine Learning and Systems, MLSys 2024, Santa Clara, CA, USA, May 13-16, 2024_ , Phillip B. Gibbons, Gennady Pekhimenko, and Christopher De Sa (Eds.). mlsys.org. https://proceedings.mlsys.org/paper_files/paper/2024/hash/42a452cbafa9dd64e9ba4aa95cc1ef21-Abstract-Conference.html

- [22] Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen (Henry) Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, and Xia Hu. 2024. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. In _Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21-27, 2024 (Proceedings of Machine Learning Research, Vol. 235)_ , Ruslan Salakhutdinov, Zico Kolter, Katherine A. Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and Felix Berkenkamp (Eds.). PMLR / OpenReview.net, 32332–32344. https://proceedings.mlr.press/v235/liu24bz.html

- [23] Zechun Liu, Changsheng Zhao, Forrest N. Iandola, Chen Lai, Yuandong Tian, Igor Fedorov, Yunyang Xiong, Ernie Chang, Yangyang Shi, Raghuraman Krishnamoorthi, Liangzhen Lai, and Vikas Chandra. 2024. MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases. In _Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21-27, 2024 (Proceedings of Machine Learning Research, Vol. 235)_ , Ruslan Salakhutdinov, Zico Kolter, Katherine A. Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and Felix Berkenkamp (Eds.). PMLR / OpenReview.net, 32431–32454. https://proceedings.mlr.press/v235/liu24ce.html

- [24] Zhenyan Lu, Xiang Li, Dongqi Cai, Rongjie Yi, Fangming Liu, Wei Liu, Jian Luan, Xiwen Zhang, Nicholas D. Lane, and Mengwei Xu. 2025. Demystifying Small Language Models for Edge Deployment. In _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), ACL 2025, Vienna, Austria, July 27 - August 1, 2025_ , Wanxiang Che, Joyce Nabende, Ekaterina Shutova, and Mohammad Taher Pilehvar (Eds.). Association for Computational Linguistics, 14747–14764. doi:10.18653/V1/2025.ACL-LONG.718

- [25] Xiaoyu Ma and David A. Patterson. 2026. Challenges and Research Directions for Large Language Model Inference Hardware. _Computer_ 59, 5 (2026), 55–64. doi:10.1109/MC.2026.3652916

- [26] Reiner Pope, Sholto Douglas, Aakanksha Chowdhery, Jacob Devlin, James Bradbury, Jonathan Heek, Kefan Xiao, Shivani Agrawal, and Jeff Dean. 2023. Efficiently Scaling Transformer Inference. In _Proceedings of the Sixth Conference on Machine Learning and Systems, MLSys 2023, Miami, FL, USA, June 4-8, 2023_ , Dawn Song, Michael Carbin, and Tianqi Chen (Eds.). mlsys.org. https://proceedings.mlsys.org/paper_files/paper/2023/hash/c4be71ab8d24cdfb45e3d06dbfca2780-Abstract-mlsys2023.html

- [27] Pablo Prieto and Pablo Abad. 2025. Edge Deployment of Small Language Models, a comprehensive comparison of CPU, GPU and NPU backends. _CoRR_ abs/2511.22334 (2025). arXiv:2511.22334 doi:10.48550/ARXIV.2511.22334

- [28] Varun Rajesh, Om Jodhpurkar, Pooja Anbuselvan, Mantinder Singh, Ashok Jallepali, Shantanu Godbole, Pradeep Kumar Sharma, and Hritvik Shrivastava. 2025. Production-Grade Local LLM Inference on Apple Silicon: A Comparative Study of MLX, MLC-LLM, Ollama, llama.cpp, and PyTorch MPS. _CoRR_ abs/2511.05502 (2025). arXiv:2511.05502 doi:10.48550/ARXIV.2511.05502

- [29] Vijay Janapa Reddi, Christine Cheng, David Kanter, Peter Mattson, Guenther Schmuelling, Carole-Jean Wu, Brian Anderson, Maximilien Breughe, Mark Charlebois, William Chou, Ramesh Chukka, Cody Coleman, Sam Davis, Pan Deng, Greg Diamos, Jared Duke, Dave Fick, J. Scott Gardner, Itay Hubara, Sachin Idgunji, Thomas B. Jablin, Jeff Jiao, Tom St. John, Pankaj Kanwar, David Lee, Jeffery Liao, Anton Lokhmotov, Francisco Massa, Peng Meng, Paulius Micikevicius, Colin Osborne, Gennady Pekhimenko, Arun Tejusve Raghunath Rajan, Dilip Sequeira, Ashish Sirasao, Fei Sun, Hanlin Tang, Michael Thomson, Frank Wei, Ephrem Wu, Lingjie Xu, Koichi Yamada, Bing Yu, George Yuan, Aaron Zhong, Peizhao Zhang, and Yuchen Zhou. 2019. MLPerf Inference Benchmark. _CoRR_ abs/1911.02549 (2019). arXiv:1911.02549 http://arxiv.org/abs/1911.02549

- [30] Luoyang Sun, Jiwen Jiang, Cheng Deng, Xinjian Wu, Haifeng Zhang, Lei Chen, Lionel M. Ni, and Jun Wang. 2025. GTA: Grouped-head latenT Attention. _CoRR_ abs/2506.17286 (2025). arXiv:2506.17286 doi:10.48550/ARXIV.2506.17286

- [31] Luoyang Sun, Jiwen Jiang, Yifeng Ding, Fengfa Li, Yan Song, Haifeng Zhang, Jian Ying, Lei Ren, Kun Zhan, Wei Chen, Yan Xie, and Cheng Deng. 2026. Hardware Co-Design Scaling Laws via Roofline Modelling for On-Device LLMs. _CoRR_ abs/2602.10377 (2026). arXiv:2602.10377 doi:10.48550/ARXIV.2602.10377

- [32] Gemma Team. 2024. Gemma: Open Models Based on Gemini Research and Technology. _CoRR_ abs/2403.08295 (2024). arXiv:2403.08295 doi:10.48550/ARXIV.2403.08295

- [33] Llama Team. 2024. The Llama 3 Herd of Models. _CoRR_ abs/2407.21783 (2024). arXiv:2407.21783 doi:10.48550/ARXIV.2407.21783

- [34] Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, Dan Bikel, Lukas Blecher, Cristian Canton-Ferrer, Moya Chen, Guillem Cucurull, David Esiobu, Jude Fernandes, Jeremy Fu, Wenyin Fu, Brian Fuller, Cynthia Gao, Vedanuj Goswami, Naman Goyal, Anthony Hartshorn, Saghar Hosseini, Rui Hou, Hakan Inan, Marcin Kardas, Viktor Kerkez, Madian Khabsa, Isabel Kloumann, Artem Korenev, Punit Singh Koura, Marie-Anne Lachaux, Thibaut Lavril, Jenya Lee, Diana Liskovich, Yinghai Lu, Yuning Mao, Xavier Martinet, Todor Mihaylov, Pushkar Mishra, Igor Molybog, Yixin Nie, Andrew Poulton, Jeremy Reizenstein, Rashi Rungta, Kalyan Saladi, Alan Schelten, Ruan Silva, Eric Michael Smith, Ranjan Subramanian, Xiaoqing Ellen Tan, Binh Tang, Ross Taylor, Adina Williams, Jian Xiang Kuan, Puxin Xu, Zheng Yan, Iliyan Zarov, Yuchen Zhang, Angela Fan, Melanie Kambadur, Sharan Narang, Aurélien Rodriguez, Robert Stojnic, Sergey Edunov, and Thomas Scialom. 2023. Llama 2: Open Foundation and Fine-Tuned Chat Models. _CoRR_ abs/2307.09288 (2023). arXiv:2307.09288 doi:10.48550/ARXIV.2307.09288

- [35] Samuel Williams, Andrew Waterman, and David A. Patterson. 2009. Roofline: an insightful visual performance model for multicore architectures. _Commun. ACM_ 52, 4 (2009), 65–76. doi:10.1145/1498765.1498785

- [36] Chaojun Xiao, Jie Cai, Weilin Zhao, Guoyang Zeng, Biyuan Lin, Jie Zhou, Zhi Zheng, Xu Han, Zhiyuan Liu, and Maosong Sun. 2024. Densing Law of LLMs. _CoRR_ abs/2412.04315 (2024). arXiv:2412.04315 doi:10.48550/ARXIV.2412.04315

- [37] Daliang Xu, Hao Zhang, Liming Yang, Ruiqi Liu, Gang Huang, Mengwei Xu, and Xuanzhe Liu. 2025. Fast On-device LLM Inference with NPUs. In _Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1, ASPLOS 2025, Rotterdam, The Netherlands, 30 March 2025 - 3 April 2025_ , Lieven Eeckhout, Georgios Smaragdakis, Kaitai Liang, Adrian Sampson, Martha A. Kim, and Christopher J. Rossbach (Eds.). ACM, 445–462. doi:10.1145/3669940.3707239

- [38] Zhenliang Xue, Yixin Song, Zeyu Mi, Le Chen, Yubin Xia, and Haibo Chen. 2024. PowerInfer-2: Fast Large Language Model Inference on a Smartphone. _CoRR_ abs/2406.06282 (2024). arXiv:2406.06282 doi:10.48550/ARXIV.2406.06282

- [39] Zihao Xue, Yan Wang, Zhen Bi, Long Ma, Zhonglong Zheng, Zeyu Yang, Bingyu Zhu, Longtao Huang, Jie Xiao, and Jungang Lou. 2026. Robust and Generalizable Safety Steering for Text-to-Image Diffusion Transformers. _CoRR_ abs/2605.30049 (2026). arXiv:2605.30049 doi:10.48550/ARXIV.2605.30049

- [40] An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, Huan Lin, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jingren Zhou, Junyang Lin, Kai Dang, Keming Lu, Keqin Bao, Kexin Yang, Le Yu, Mei Li, Mingfeng Xue, Pei Zhang, Qin Zhu, Rui Men, Runji Lin, Tianhao Li, Tingyu Xia, Xingzhang Ren, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yu Wan, Yuqiong Liu, Zeyu Cui, Zhenru Zhang, and Zihan Qiu. 2024. Qwen2.5 Technical Report. _CoRR_ abs/2412.15115 (2024). arXiv:2412.15115 doi:10.48550/ARXIV.2412.15115

- [41] Jinnan Yang, Yan Wang, Zhen Bi, Kehao Wu, Xiaojie Li, Jungang Lou, Zechao Li, and Jing Liu. 2026. WaveFilter: Enhancing the Long-Context Capability of Diffusion LLMs via Wavelet-Guided KV Cache Filtering. _CoRR_ abs/2606.00724 (2026). arXiv:2606.00724 doi:10.48550/ARXIV.2606.00724

- [42] Yuan Yao, Tianyu Yu, Ao Zhang, Chongyi Wang, Junbo Cui, Hongji Zhu, Tianchi Cai, Haoyu Li, Weilin Zhao, Zhihui He, Qianyu Chen, Huarong Zhou, Zhensheng Zou, Haoye Zhang, Shengding Hu, Zhi Zheng, Jie Zhou, Jie Cai, Xu Han, Guoyang Zeng, Dahai Li, Zhiyuan Liu, and Maosong Sun. 2024. MiniCPM-V: A GPT-4V Level MLLM on Your Phone. _CoRR_ abs/2408.01800 (2024). arXiv:2408.01800 doi:10.48550/ARXIV.2408.01800

- [43] Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, and Luis Ceze. 2025. FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving. In _Proceedings of the Eighth Conference on Machine Learning and Systems, MLSys 2025, Santa Clara, CA, USA, May 12-15, 2025_ , Matei Zaharia, Gauri Joshi, and Yingyan (Celine) Lin (Eds.). OpenReview.net/mlsys.org. https://openreview.net/forum?id=RXPofAsL8F

- [44] Tianyu Yu, Zefan Wang, Chongyi Wang, Fuwei Huang, Wenshuo Ma, Zhihui He, Tianchi Cai, Weize Chen, Yuxiang Huang, Yuanqian Zhao, Bokai Xu, Junbo Cui, Yingjing Xu, Liqing Ruan, Luoyuan Zhang, Hanyu Liu, Jingkun Tang, Hongyuan Liu, Qining Guo, Wenhao Hu, Bingxiang He, Jie Zhou, Jie Cai, Ji Qi, Zonghao Guo, Chi Chen, Guoyang Zeng, Yuxuan Li, Ganqu Cui, Ning Ding, Xu Han, Yuan Yao, Zhiyuan Liu, and Maosong Sun. 2025. MiniCPM-V 4.5: Cooking Efficient MLLMs via Architecture, Data, and Training Recipe. arXiv:2509.18154 [cs.LG] https://arxiv.org/abs/2509.18154

- [45] Zhihang Yuan, Yuzhang Shang, Yang Zhou, Zhen Dong, Zhe Zhou, Chenhao Xue, Bingzhe Wu, Zhikai Li, Qingyi Gu, Yong Jae Lee, Yan Yan, Beidi Chen, Guangyu Sun, and Kurt Keutzer. 2024. LLM Inference Unveiled: Survey and Roofline Model Insights. _CoRR_ abs/2402.16363 (2024). arXiv:2402.16363 doi:10.48550/ARXIV.2402.16363

- [46] Peiyuan Zhang, Guangtao Zeng, Tianduo Wang, and Wei Lu. 2024. TinyLlama: An Open-Source Small Language Model. _CoRR_ abs/2401.02385 (2024). arXiv:2401.02385 doi:10.48550/ARXIV.2401.02385

- [47] Yue Zheng, Yuhao Chen, Bin Qian, Xiufang Shi, Yuanchao Shu, and Jiming Chen. 2025. A Review on Edge Large Language Models: Design, Execution, and Applications. _ACM Comput. Surv._ 57, 8 (2025), 209:1–209:35. doi:10.1145/3719664

## A Background

### A.1 Standard Roofline Formulation

We adopt the standard Roofline model to establish the theoretical performance upper bound. For a given hardware platform, attainable performance _𝑃_ (GFLOPS) is bounded by either compute capacity or memory bandwidth:

$$P = \min(P_{peak}, OI \times BW_{peak})$$

where _𝑃𝑝𝑒𝑎𝑘_ is the theoretical peak compute performance (GFLOPS), _𝐵𝑊𝑝𝑒𝑎𝑘_ is the achievable peak memory bandwidth (GB/s), and _𝑂𝐼_ is the operational intensity, defined as the ratio of floating-point operations to bytes of memory traffic (FLOPs/Byte). Given the autoregressive nature of LLM decoding, token-by-token generation is often memory-sensitive. Therefore, our analysis pays particular attention to the sloped region of the Roofline graph, where performance is limited by _𝑂𝐼_ × _𝐵𝑊𝑝𝑒𝑎𝑘_ .

### A.2 On-Device Decoding Bottlenecks

_The Physics of On-Device Decoding._ Following the analytical framework of _Pope et al._ [26], we deconstruct Transformer inference into two phases: prefill and decoding. While the prefill phase processes input tokens in parallel and is typically compute-bound, the decoding phase generates tokens autoregressively, where each step sequentially depends on previously generated tokens. This sequential nature inherently shifts the execution bottleneck toward memory bandwidth.

_Mathematical Derivation of the Bandwidth Bottleneck._ For a decoder-only model with _𝑛𝑝𝑎𝑟𝑎𝑚𝑠_ parameters, it has been shown that the forward pass requires approximately 2 · _𝑛𝑝𝑎𝑟𝑎𝑚𝑠_ floating-point operations (FLOPs) per token . Let _𝑃𝑝𝑒𝑎𝑘_ be the peak performance of the hardware and _𝐵𝑊_ be the memory bandwidth. During decoding, the model weights and the attention key-value (KV) cache must be transferred from memory to compute cores for every single token.

We define the _compute time_ ( _𝑇𝑐𝑜𝑚𝑝_ ) and _memory time_ ( _𝑇𝑚𝑒𝑚_ ) as:

$$T_{\text{comp}} = \frac{2 \cdot n_{\text{params}}}{P_{\text{peak}}} \tag{9}$$

$$T_{\text{mem}} \approx \frac{n_{\text{params}} \cdot b_{\text{prec}}}{BW} \tag{10}$$

where _𝑏𝑝𝑟𝑒𝑐_ is the bytes per parameter. The system is memory-bandwidth bound when _𝑇𝑚𝑒𝑚 > 𝑇𝑐𝑜𝑚𝑝_ . This constraint is captured by the _Operational Intensity_ (OI):

$$OI_{\text{dec}} \approx \frac{2 \cdot n_{\text{params}}}{n_{\text{params}} \cdot b_{\text{prec}}} = \frac{2}{b_{\text{prec}}} \tag{11}$$

For 16-bit precision ( _𝑏𝑝𝑟𝑒𝑐_ = 2), _𝑂𝐼𝑑𝑒𝑐𝑜𝑑𝑒_ ≈ 1 FLOP/Byte. Since modern edge accelerators often have _𝑃𝑝𝑒𝑎𝑘_ / _𝐵𝑊_ ratios far exceeding 1, the computational cores remain essentially idle while waiting for tensors to be loaded, leading to low model FLOPs utilization (MFU).

_Edge Heterogeneity and KV Cache Scaling._ On resource-constrained edge devices, the additional memory traffic from the KV cache further reduces the system’s Operational Intensity (OI), shifting the execution point to the _left_ on the Roofline model [35]. Simultaneously, the limited memory bandwidth ( _𝐵𝑊_ ) of mobile SoCs causes the hardware’s “knee point" ( _𝑃𝑝𝑒𝑎𝑘_ / _𝐵𝑊_ ) to shift to the _right_ . This dual effect forces the decoding phase deep into the severe memory-bandwidth bound region, where the computational cores remain underutilized while waiting for tensor loading. Consequently, architectural optimizations such as multiquery attention (MQA) are essential to reduce the KV cache footprint and alleviate this bandwidth pressure.

## B Related Work

_Trends in Efficient LLMs._ With the rapid proliferation of open-source foundation models such as the Llama series [34] [33], scaling laws [18] have revealed a positive correlation between model capability and parameter scale, driving the trend toward increasingly massive models. Compute-optimal scaling work further characterizes the trade-off between model size and training data [13]. However, driven by concerns regarding data privacy, latency sensitivity, and operational costs, deploying LLMs on on-device hardware has become an imperative, catalyzing a fundamental paradigm shift from cloud-based inference to edge computing [47]. To accommodate constrained on-device resources, compact architectures optimized for mobile scenarios have emerged, such as TinyLlama [46], MiniCPM [15], and MobileLLM [23]. Compact open model families such as Gemma and Phi-3 further demonstrate the practical capability attainable at small scales [1, 32]. Broader open model families such as Qwen2.5 offer additional deployment targets across a range of model scales [40]. Beyond parameter count, the Densing Law motivates capacity density as a complementary lens for characterizing effective model capability under constrained parameter budgets [36]. Adjacent research extends efficient model design to multimodal systems, including MiniCPM-V, MiniCPM-V 4.5, and LLaVA-Med [19, 42, 44]; although RooflineDiag focuses on text-only LLM inference, these systems face related efficiency considerations. Recent work also continues to expand the demand for long-context, reasoning, and safety-sensitive generative workloads [5, 39, 41]. Concurrently, mature post-training quantization techniques like GPTQ [11] and AWQ [21] have significantly reduced memory footprints and computational loads. Despite these advancements in model compression, as noted by Alizadeh et al. [3], the performance bottleneck for generative LLMs on edge devices is typically strictly governed by memory bandwidth rather than compute capacity (the "Memory Wall"). The limitations of these hardware characteristics necessitate a more profound, hardware-aware analysis of inference performance, moving beyond a mere evaluation of inference metrics.

_General Capabilities Benchmarking._ Existing evaluation frameworks for Large Language Models (LLMs) predominantly focus on their cognitive and linguistic capabilities. Among these, MMLU [12] serves as a foundational benchmark, covering 57 tasks across diverse domains such as mathematics, history, and law to assess multitask problem-solving abilities. Furthermore, HELM [20] implements a holistic, multi-metric approach to evaluate dozens of mainstream LLMs, offering a comprehensive view of their semantic performance across various core scenarios.

While these benchmarks are essential for measuring "model intelligence," they typically treat the inference process as a system-agnostic black box. Consequently, they prioritize task-specific accuracy while disregarding the underlying computational overhead, such as system efficiency, real-time resource consumption, and hardware utilization. For resource-constrained edge devices, relying solely on these capability-centric metrics is insufficient to guarantee deployment viability, underscoring the urgent need for a more granular, system-level evaluation perspective.

_System Efficiency and On-Device Benchmarking._ To bridge the gap between algorithmic capability and physical deployment, recent research has shifted toward system-level efficiency. Industry standards like MLPerf [29] establish rigorous protocols for evaluating inference systems across heterogeneous backends, while FrugalGPT [6] introduces a cost-centric perspective, analyzing the trade-offs between API expenditures and model performance. At the metric level, Model FLOPs Utilization (MFU) and Model Bandwidth Utilization (MBU) normalize execution against compute and memory-bandwidth ceilings, respectively [2, 7].

Specifically for on-device environments, several recent studies have provided in-depth empirical analyses. Edge Deployment of SLMs [27] conducts a comprehensive evaluation across mobile CPUs, GPUs, and NPUs, highlighting the superior energy efficiency of NPUs and the necessity of bandwidth normalization for cross-architecture fairness. Within specific hardware ecosystems, Local LLM Inference on Apple Silicon [28] systematically compares runtimes such as MLX and MLC-LLM, characterizing their throughput and latency within unified memory architectures. Furthermore, for sparse models, MoE-CAP [17] identifies the inherent tradeoffs between Cost, Accuracy, and Performance (CAP), proposing sparsity-aware utilization metrics. PLM further explores hardware co-design for peripheral language models in ubiquitous computing [10]. At the architecture level, DeepSeek-V2 introduces Multi-head Latent Attention (MLA) to reduce KV-cache memory use, further motivating attention-aware deployment diagnosis [9].

Recent hardware-oriented studies further motivate explicit model–hardware diagnosis for LLM inference. Ma and Patterson [25] summarize the hardware challenges of LLM inference, emphasizing memory movement, accelerator utilization, and the need for architecture-aware serving systems. Complementary work uses Roofline-based analysis and prediction to understand LLM inference efficiency [16, 45], and recent on-device studies examine NPU, smartphone, and edge SLM deployment [24, 37, 38]. Closest to our analytical perspective, Sun et al. [31] use Roofline modeling to study hardware co-design scaling laws for on-device LLMs. Their work highlights the value of Roofline analysis for reasoning about hardware trends, whereas RooflineDiag turns the same principle into a deployment-facing diagnostic pipeline that maps concrete model–workload–device measurements to compatibility regions, Relative Inference Potential, and actionable optimization guidance.

Orthogonal system optimizations reduce the same bottlenecks that RooflineDiag diagnoses, including KV-cache quantization, low-bit weight rotation, and efficient attention kernels [4, 14, 22, 43].

Overall, prior work establishes the importance of efficient models, system-level benchmarking, and hardware-aware analysis, but it leaves open how practitioners should translate throughput observations into concrete deployment decisions for a target model and device. RooflineDiag addresses this deployment gap by combining the Roofline Model [35] with model–hardware compatibility mapping and Relative Inference Potential. Instead of treating throughput as the final outcome, our framework interprets observed performance against memory-bandwidth and compute ceilings, identifying whether a deployment is better served by quantization, KV-cache reduction, attention redesign, kernel optimization, or a different hardware target.

## C Future Work

Future work will extend RooflineDiag from the deployment settings studied here to a wider set of architecture and runtime choices. First, we plan to refine the diagnostic rules for emerging attention and memory-reduction designs beyond MHA, GQA, and MLA. New hybrid attention layouts can change both KV-cache traffic and compute reuse, so deployment guidance should account for how these structures move a model across the Roofline plane rather than treating them only as modeling variants.

A second direction is sparse and routed inference. Mixture-of-Experts (MoE) models make deployment diagnosis harder because the active parameters, expert placement, communication traffic, and token routing pattern can vary across requests. Extending the FLOPs and byte-traffic estimates to sparse activation regimes would allow RooflineDiag to distinguish whether a local MoE deployment is limited by expert computation, memory movement, routing overhead, or offloading.

Finally, we will connect the analysis more tightly to end-to-end deployment workflows. Different devices and inference engines, such as TensorRT LLM, vLLM, ONNX Runtime, MLX, and llama.cpp, may expose different kernel efficiencies, scheduling behavior, memory layouts, and batching policies. Studying these effects would help turn Roofline diagnosis into a practical decision layer for choosing the model, precision, runtime, and hardware target together.

## D Experimental Details

The code for this work is available at https://github.com/HuzhouNLP/RooflineDiag.

### D.1 Evaluated Model Architectures

To investigate the scaling laws and efficiency of intelligence on-device, we select a diverse set of models that represent current trends in localized AI. These models are evaluated across two categories based on the computational tiers of the hardware substrates:

- **Edge-Scale Models** : For the most resource-limited tier represented by the Raspberry Pi 5, we evaluate ultra-compact models including the Pythia (160M, 410M), Qwen2.5-0.5B, and SmolLM2 (135M, 360M) families. These models primarily utilize Q8_0 quantization to fit within the constraints of general-purpose CPUs.
- **Mobile-Class Models** : For performance-oriented platforms such as the Apple M1 Pro, RTX 3070 Ti Laptop, and Jetson Orin Nano Super, we employ models ranging from 0.6B to 1.8B parameters. This group features diverse types of attention to observe their impact on the potential for inference, including Grouped-Query Attention (GQA) for Qwen2.5-1.5B, Llama-3.2-1B, Qwen3-0.6B, and Fox-1-1.6B; Multi-Head Attention (MHA) for SmolLM2-1.7B; and Multi-Head Latent Attention (MLA) for PLM-1.8B.

All architectures are tested under four distinct scenarios—SISO, LISO, SILO, and LILO—to capture performance dynamics across varying sequence lengths. This selection provides a rigorous basis for the co-design of models and hardware by identifying how structural primitives like attention mechanisms interact with physical memory boundaries.

### D.2 Evaluated Hardware Substrates

To ensure a rigorous evaluation across various tiers of computation, we conduct our analysis on four distinct hardware platforms. These substrates represent a broad spectrum of architectural designs and power envelopes, reflecting the diverse physical constraints encountered in on-device intelligence. The selection includes the Apple M1 Pro (a unified system on a chip), the RTX 3070 Ti Laptop (a discrete GPU for mobile workstations), the Jetson Orin Nano Super (a dedicated module for AI at the edge), and the Raspberry Pi 5 (a ubiquitous platform based on a general CPU).

Table 2 summarizes the specifications for heterogeneous platforms, ranging from Discrete GPUs to General CPUs. By incorporating theoretical and measured values for peak performance (𝜋) and memory bandwidth (𝛽), these metrics establish the boundaries for calculating Relative Inference Potential (Φ). Such characterization is essential to identify requirements for effective hardware-software co-design in intelligence on-device.

**Table 2: Hardware Specifications and Performance Metrics across Heterogeneous Platforms. Theo denotes the theoretical peak value provided by the manufacturer, while Meas denotes the measured peak performance under characterization workloads. Measured FP16 peaks are obtained from synthetic PyTorch matrix tests and may use Tensor Core mixed-precision paths on CUDA devices; they are hardware ceilings for Roofline calibration rather than measured llama.cpp kernel throughput. Values marked with † are in GFLOPS, while all other compute metrics are in TFLOPS.**

| Chip | Architecture | Bandwidth (GB/s) Theo / Meas | FP16 Peak (TFLOPS) Theo / Meas | FP32 Peak (TFLOPS) Theo / Meas |
|---|---|---|---|---|
| NVIDIA RTX 3090 | Discrete GPU | 936.20 / 560.02 | 35.58 / 66.20 | 35.58 / 24.28 |
| NVIDIA RTX 3070 Ti Laptop | Discrete GPU | 448.00 / 217.00 | 16.60 / 31.76 | 16.60 / 9.51 |
| Apple M1 Pro | Unified SoC | 204.80 / 120.03 | — / 4.61 | 5.20 / 4.31 |
| Jetson Orin Nano Super 8G | Edge AI Module | 102.00 / 59.40 | 4.178 / 9.56 | 2.089 / 1.34 |
| Raspberry Pi 5 | General CPU | 17.10 / 3.98 | — / 1.48† | 153.60† / 78.56† |

### D.3 Experimental Setting

_Experiment coverage._ Table 3 summarizes the deployment measurements used in our empirical characterization, with the corresponding results visualized in Figure 8 below. For Apple M1 Pro, RTX 3070 Ti Laptop, and Jetson Orin Nano Super 8G, we evaluate six model families under FP16, Q8_0, and Q4_K_M precision, while sweeping model depth from 2 to 64 Transformer layers. On the Raspberry Pi 5 16G, we evaluate five lightweight models in Q8_0 precision without layer modification. All settings are measured under the four deployment-oriented workload shapes used in the main text: SISO, LISO, SILO, and LILO.

**Table 3: Coverage of deployment measurements across devices, models, precisions, layer sweeps, and workload shapes.**

| Device | Models | FP16 | Q8_0 | Q4_K_M | SISO | LISO | SILO | LILO | Layers |
|---|---|---|---|---|---|---|---|---|---|
| Apple M1 Pro | Qwen2.5-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Apple M1 Pro | Llama-3.2-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Apple M1 Pro | PLM-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Apple M1 Pro | Qwen3 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Apple M1 Pro | Fox-1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Apple M1 Pro | SmolLM2-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| RTX 3070 Ti Laptop | Qwen2.5-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| RTX 3070 Ti Laptop | Llama-3.2-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| RTX 3070 Ti Laptop | PLM-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| RTX 3070 Ti Laptop | Qwen3 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| RTX 3070 Ti Laptop | Fox-1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| RTX 3070 Ti Laptop | SmolLM2-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Jetson Orin Nano Super 8G | Qwen2.5-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Jetson Orin Nano Super 8G | Llama-3.2-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Jetson Orin Nano Super 8G | PLM-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Jetson Orin Nano Super 8G | Qwen3 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Jetson Orin Nano Super 8G | Fox-1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Jetson Orin Nano Super 8G | SmolLM2-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Raspberry Pi 5 16G | Qwen2.5-0.5B-Instruct | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ |
| Raspberry Pi 5 16G | SmolLM2-135M-Instruct | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ |
| Raspberry Pi 5 16G | pythia-160m | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ |
| Raspberry Pi 5 16G | SmolLM2-360M-Instruct | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ |
| Raspberry Pi 5 16G | pythia-410m | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ |

_Hardware Characterization and Roofline Calibration._ To establish the empirical bounds for the Roofline model, we evaluate the peak throughput and memory bandwidth across a heterogeneous suite of devices, including macOS, Windows, NVIDIA Jetson Orin Nano, and Raspberry Pi platforms. We conduct synthetic tests involving large-scale square matrix addition and multiplication using the PyTorch framework. The FP16 compute test uses FP16 input tensors; on CUDA devices, PyTorch/cuBLAS is allowed to dispatch Tensor Core mixed-precision GEMM kernels when available. Matrix sizes are selected to be large enough to saturate the target device during the synthetic calibration. These measurements are used only to calibrate the Roofline ceilings and should not be confused with the measured throughput of the llama.cpp inference kernels used in our deployment experiments. To ensure optimal performance across architectures, we utilize the CUDA backend for NVIDIA hardware and the Metal Performance Shaders (MPS) backend for Apple Silicon devices. These measurements provide the hardware-specific constants required for our performance analysis.

_FLOPs Calculation Methodology._ To evaluate operational intensity ( _𝑂𝐼_ ) and performance within the Roofline model, we estimate the floating point operations ( _𝐹𝐿𝑂𝑃𝑠_ ) associated with each inference configuration. This estimation framework accounts for linear projections, attention mechanisms, and KV cache management by leveraging key architectural parameters including the hidden dimension ( _ℎ_ ), the number of query heads ( _𝑛ℎ_ ), and the number of key-value heads ( _𝑛𝑘𝑣_ ). The specific estimation logic follows Sun et al. [30], with detailed formulas provided in Table 4. The resulting _𝐹𝐿𝑂𝑃𝑠_ values serve as an approximated baseline for deriving _𝑂𝐼_ and throughput metrics.

_Inference Memory Monitoring._ We employ platform-specific strategies to monitor memory utilization during llama-bench execution. For devices with Unified Memory Architectures (UMA)—including macOS and NVIDIA Jetson—as well as CPU-based platforms like the Raspberry Pi 5, we track physical memory usage by mapping the target process name to its Process ID (PID) and sampling its resident set size (RSS) during inference. On Windows systems equipped with consumer-grade discrete GPUs, monitoring process-specific VRAM presents a technical challenge. Due to the Windows Display Driver Model (WDDM) constraints on consumer hardware—which lack support for the Tesla Compute Cluster (TCC) mode required for granular per-process accounting—standard utilities such as nvidia-smi and pynvml often return null values for individual process memory. To circumvent this, we implement an exclusive-access monitoring strategy: by parsing nvidia-smi XML outputs, we ensure the discrete GPU is dedicated solely to the target PID during measurement. Under these isolated conditions, the total VRAM utilization of the device serves as a precise proxy for the inference memory footprint.

_Inference Workflow and Data Acquisition._ For each experimental trial, we execute llama-bench with parameterized input/output sequence lengths and thread counts. To ensure temporal synchronization across data streams, each session is assigned a unique timestamp. During execution, our framework concurrently monitors the memory footprint and records the runtime metrics. The resulting inference logs, formatted in JSON as per llama-bench specifications, capture comprehensive metadata including device architecture, backend configurations, model types, and specific command-line arguments. Upon completion of each inference cycle, our framework performs automated post-hoc analysis and computational evaluation based on these synchronized logs and memory traces.

_Memory Management and Offloading Strategy._ While the inference framework allows for explicit control over offloading, we incorporate this strategy to handle scenarios where model depth exceeds the 8 GB VRAM capacity of the RTX 3070Ti Laptop. The observed linear performance degradation in specific experimental trials is primarily attributed to the automated offloading mechanism in llama.cpp. When the GPU-resident buffers are insufficient to accommodate weight tensors, the framework dynamically reallocates storage to system memory. This allocation follows a tiered priority hierarchy: ACCEL (accelerated CPU regions) → GPU Host (pinned memory for optimized DMA transfer) → CPU Extra → Standard CPU (general-purpose system memory).

**Table 4: Comparison of computational complexity and memory requirements for different attention mechanisms.** _𝐻_ **is the hidden dimension,** _𝑁_ **is the sequence length,** _𝑛𝑞,𝑛𝑘,𝑛𝑣,𝑛𝑐_ **are the number of query, key, value, and latent value heads, respectively;** _𝑑ℎ_ **is the per-head dimension,** _𝑑𝑙_ **is the latent dimension. For MLA-based structures,** _𝑑𝑐_ **denotes the KV compression dimension, while** _𝑑𝑟𝑜𝑝𝑒_ **and** _𝑑𝑛𝑜𝑝𝑒_ **represent the rotary and non-rotary components of the embedding dimension, respectively.**

| Attention | KV Cache per Layer | Attention (Computation per Layer) | Linear (Computation per Layer) | Expressivity |
|---|---|---|---|---|
| **MHA** | $2 n_h d_h N$ | $2 n_h d_h N^2$ | $4 N H^2$ | Strong |
| **GQA** | $2 n_k d_h N$ | $2 n_h d_h N^2$ | $2 N H^2 + 2 n_k d_h N H$ | Moderate |
| **MLA** | $(d_c + d_{rope}) N$ | $n_h (d_{rope} + 2 d_{nope}) N^2$ | $\bigl((d_c + d_{rope}) H + n_h (d_{rope} + d_{nope}) H + 2 n_h d_l d_{nope} + H^2\bigr) N$ | Strong |
| **GVA** | $(H + n_k d_h) N$ | $(n_q d_h + n_h d_h) N^2$ | $2 N H^2 + 2 n_k d_h N H$ | Moderate |
| **GHA** | $(n_k d_h + n_v d_h) N$ | $(n_q d_h + n_h d_h) N^2$ | $N H^2 + n_q d_h N H + n_k d_h N H + n_v d_h N H$ | Weak |
| **GTA** | $(n_k d_h + n_c d_l) N$ | $n_q (d_k + d_l) N^2$ | $2 N H^2 + (n_q d_h + n_k d_h + n_c d_l + d_l) N H$ | Strong |

### D.4 Extended Deployment Measurements: Prefilling and Decoding TPS

### D.5 Extended Empirical Characterization: Comprehensive Roofline Profiles

**Table 5: Detailed inference throughput (TPS) on Raspberry Pi 5 across various scenarios. Data are presented as Prefilling TPS / Decoding TPS.**

| Model | Precision | SISO | LISO | SILO | LILO |
|---|---|---|---|---|---|
| pythia-160m | Q8_0 | 149 / 70 | 63 / 71 | 150 / 25 | 64 / 27 |
| pythia-410m | Q8_0 | 43 / 26 | 20 / 26 | 43 / 9 | 21 / 9 |
| Qwen2.5-0.5B-Instruct | Q8_0 | 38 / 20 | 22 / 20 | 38 / 14 | 22 / 14 |
| SmolLM2-135M-Instruct | Q8_0 | 115 / 65 | 42 / 65 | 115 / 29 | 42 / 29 |
| SmolLM2-360M-Instruct | Q8_0 | 41 / 26 | 20 / 26 | 42 / 14 | 20 / 14 |

**Table 6: Detailed inference throughput (TPS) on Apple M1 Pro across various scenarios. Data are presented as Prefilling TPS / Decoding TPS.**

| Model | Precision | SISO | LISO | SILO | LILO |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | FP16 | 1424 / 50 | 1273 / 50 | 1423 / 43 | 1273 / 43 |
| | Q8_0 | 1349 / 63 | 1204 / 62 | 1349 / 52 | 1204 / 52 |
| | Q4_K_M | 1199 / 90 | 1078 / 90 | 1200 / 69 | 1078 / 69 |
| Qwen3-0.6B | FP16 | 3168 / 102 | 2140 / 102 | 3164 / 69 | 2143 / 71 |
| | Q8_0 | 2984 / 105 | 2072 / 105 | 3018 / 72 | 2070 / 72 |
| | Q4_K_M | 2765 / 100 | 1939 / 160 | 2770 / 94 | 1942 / 94 |
| Llama-3.2-1B-Instruct | FP16 | 2002 / 65 | 1594 / 65 | 2000 / 51 | 1594 / 51 |
| | Q8_0 | 1894 / 92 | 1509 / 92 | 1894 / 67 | 1509 / 67 |
| | Q4_K_M | 1691 / 133 | 1369 / 133 | 1691 / 86 | 1370 / 85 |
| PLM-1.8B-Instruct | FP16 | 1114 / 40 | 939 / 40 | 1113 / 30 | 939 / 30 |
| | Q8_0 | 1053 / 55 | 891 / 55 | 1053 / 38 | 890 / 38 |
| | Q4_K_M | 942 / 75 | 812 / 75 | 942 / 46 | 812 / 46 |
| Fox-1-1.6B | FP16 | 1522 / 47 | 1239 / 47 | 1521 / 38 | 1239 / 38 |
| | Q8_0 | 1438 / 63 | 1174 / 63 | 1438 / 49 | 1174 / 49 |
| | Q4_K_M | 1295 / 87 | 1070 / 88 | 1295 / 62 | 1071 / 62 |
| SmolLM2-1.7B-Instruct | FP16 | 1212 / 46 | 970 / 46 | 1212 / 35 | 971 / 35 |
| | Q8_0 | 1139 / 64 | 918 / 64 | 1138 / 46 | 916 / 46 |
| | Q4_K_M | 1002 / 90 | 827 / 90 | 1002 / 58 | 827 / 58 |

**Figure 8:** Cross-device Roofline diagnosis for on-device LLM deployments. Each subplot places measured model–precision configurations on the Roofline plane of a target device, including Apple M1 Pro, RTX 3070Ti Laptop, Jetson Orin Nano Super 8G, and Raspberry Pi 5. Theoretical and empirical memory/compute bounds are shown together with the measured ridge point. The distribution of points illustrates how deployment bottlenecks and optimization headroom vary across hardware, motivating device-specific choices for quantization, model selection, and kernel optimization.

<details>
<summary>Figure 8: plot labels (PDF text layer)</summary>

```text
10 13 Apple M1 Pro RTX 3070Ti Laptop
10 13
10 12
10 12
10 11 Theo Memory Access BoundTheo Computation Bound Theo Memory Access BoundTheo Computation Bound
Real Memory Access Bound 10 11 Real Memory Access Bound
Real Computation Bound Real Computation Bound
Real Ridge: 35.83 Real Ridge: 43.18
10 10 Qwen2.5-Instruct FP16 Qwen2.5-Instruct FP16
Qwen2.5-Instruct Q8_0 10 10 Qwen2.5-Instruct Q8_0
Qwen2.5-Instruct Q4_K_M Qwen2.5-Instruct Q4_K_M
Llama-3.2-Instruct FP16 Llama-3.2-Instruct FP16
10 9 Llama-3.2-Instruct Q8_0Llama-3.2-Instruct Q4_K_MPLM-Instruct FP16 10 9 Llama-3.2-Instruct Q8_0Llama-3.2-Instruct PLM-Instruct FP16 Q4_K_M
PLM-Instruct Q8_0 PLM-Instruct Q8_0
PLM-Instruct Q4_K_M PLM-Instruct Q4_K_M
10 8 Qwen3 FP16 Qwen3 Q8_0 10 8 Qwen3 FP16Qwen3 Q8_0
Qwen3 Q4_K_M Qwen3 Q4_K_M
Fox-1 FP16 Fox-1 FP16
10 7 Fox-1 Q8Fox-1 Q4_K_M_0 10 7 Fox-1 Q8_0 Fox-1 Q4 _ K _ M
SmolLM2-Instruct FP16 SmolLM2-Instruct FP16
SmolLM2-Instruct Q8_0 SmolLM2-Instruct Q8_0
SmolLM2-Instruct Q4_K_M SmolLM2-Instruct Q4_K_M
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Jetson Orin Nano Super 8G Raspberry Pi 5
10 12 10 11
10 11
Theo Memory Access Bound 10 10
Theo Computation Bound
Real Memory Access Bound
Real Computation Bound
10 10 Real Ridge: 22.56
Qwen2.5-Instruct FP16
Qwen2.5-Instruct Q8_0 10 9
Qwen2.5-Instruct Q4_K_M
Llama-3.2-Instruct FP16
10 9 Llama-3.2-Instruct Q8 _ 0
Llama-3.2-Instruct Q4_K_M
PLM-Instruct FP16PLM-Instruct Q8_0 10 8
10 8 PLM-Instruct Q4Qwen3 FP16 _K_M Theo Memory Access BoundTheo Computation Bound
Qwen3 Q8_0 Real Memory Access Bound
Qwen3 Q4_K_M Real Computation Bound
Fox-1 FP16 10 7 Real Ridge: 20.13
10 7 Fox-1 Q8_0 Qwen2.5-0.5B-Instruct Q8_0
Fox-1 Q4_K_M SmolLM2-135M-Instruct Q8_0
SmolLM2-Instruct FP16 pythia-160m Q8_0
SmolLM2-Instruct Q8_0 SmolLM2-360M-Instruct Q8_0
SmolLM2-Instruct Q4_K_M pythia-410m Q8_0
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance (FLOPs/sec) Performance (FLOPs/sec)
Performance (FLOPs/sec) Performance (FLOPs/sec)
```

</details>

**Figure 9:** Layer-wise operational intensity trends for PLM-Instruct on Apple M1 Pro. This evaluation monitors the progression of computational intensity throughout the layer stack under diverse inference workloads. The profiles reveal that while most layers maintain a stable intensity, certain points exhibit a steep drop in metrics. Such abrupt decreases indicate that the model has reached a performance bottleneck, where the throughput is increasingly restricted by the underlying hardware architecture, leading to a noticeable reduction in layer-wise efficiency.

<details>
<summary>Figure 9: plot labels (PDF text layer)</summary>

```text
Apple M1 Pro - Model: PLM-Instruct
Layers: 2
1e10 FP16 | LILO 1e11 FP16 | LISO 1e8 FP16 | SILO 1e9 FP16 | SISO Layers: 4
1.0 1.6 1.6 6 Layers: 6
0.8 1.4 1.4 5 Layers: 8
1.2 1.2 Layers: 10
0.6 1.0 1.0 4 Layers: 12
0.8 0.8 3 Layers: 14
0.4 0.6 0.6 2 Layers: 16Layers: 18
0.4 0.4
0.2 1 Layers: 20
0.2 0.2 Layers: 22
1 2 3 4 5 20 40 60 80 100 0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.5 1.0 1.5 2.0 2.5 3.0 Layers: 24
1e10 Q8_0 | LILO 1e11 Q8_0 | LISO 1e8 Q8_0 | SILO 1e9 Q8_0 | SISO Layers: 26
1.2 2.00 8
1.6 Layers: 28
1.0 1.4 1.75 7 Layers: 30
1.2 1.50 6 Layers: 32
0.8
1.0 1.25 5 Layers: 34
0.60.4 0.80.60.4 1.000.750.50 432 Layers: 36Layers: 38Layers: 40
0.2 0.2 0.25 1 Layers: 42Layers: 44
2 4 6 8 10 25 50 75 100 125 150 175 0.02 0.04 0.06 0.08 0.10 0.12 0.14 0.16 1 2 3 4 5 6 7 Layers: 46
1e10 Q4_K_M | LILO 1e11 Q4_K_M | LISO 1e8 Q4_K_M | SILO 1e10 Q4_K_M | SISO
2.5 Layers: 48
1.4 1.6 1.0 Layers: 50
1.2 1.4 2.0 Layers: 52
1.0 1.2 0.8 Layers: 54
0.8 1.00.8 1.5 0.6 Layers: 56Layers: 58
0.6 0.6 1.0 0.4 Layers: 60
0.4 Layers: 62
0.2 0.4 0.5 0.2 Layers: 64
0.2
2 4 6 8 10 12 14 16 50 100 150 200 250 0.05 0.10 0.15 0.20 0.25 2 4 6 8 10 12 14
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance(FLOPs/sec)
Performance(FLOPs/sec)
Performance(FLOPs/sec)
```

</details>

**Figure 10:** Layer-wise operational intensity trends for Fox-1 on Apple M1 Pro. This figure analyzes the stability of computational intensity across successive Transformer layers under FP16, Q8_0, and Q4_K_M precisions. Across the diverse inference scenarios (SISO, SILO, LISO, and LILO), the operational intensity remains remarkably constant as the layer index increases. This horizontal trend suggests that the ratio of arithmetic operations to memory traffic is intrinsically determined by the model architecture and scenario type rather than the specific depth of the layer.

<details>
<summary>Figure 10: plot labels (PDF text layer)</summary>

```text
Apple M1 Pro - Model: Fox-1
Layers: 2
9 1e9 FP16 | LILO 1e11 FP16 | LISO 1e8 FP16 | SILO 1e9 FP16 | SISO Layers: 4
87 1.2 1.0 3.53.0 Layers: 6Layers: 8
1.0 0.8 Layers: 10
65 0.8 0.6 2.52.0 Layers: 12Layers: 14
43 0.6 0.4 1.5 Layers: 16
0.4 1.0 Layers: 18
2
1 0.2 0.2 0.5 Layers: 20Layers: 22
1.0 1.5 2.0 2.5 3.0 10 20 30 40 50 60 0.010 0.015 0.020 0.025 0.030 0.035 0.2 0.4 0.6 0.8 1.0 1.2 1.4 Layers: 24
1e10 Q8_0 | LILO 1e11 Q8_0 | LISO 1.4 1e8 Q8_0 | SILO 5 1e9 Q8_0 | SISO Layers: 26
1.0 1.4 Layers: 28
1.2
1.2 4 Layers: 30
0.8 1.0 1.0 Layers: 32
0.6 0.8 0.8 3 Layers: 34Layers: 36
0.4 0.6 0.6 2 Layers: 38
0.4 0.4 Layers: 40
0.2 0.2 0.2 1 Layers: 42
Layers: 44
2 3 4 5 6 7 20 40 60 80 100 120 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.5 1.0 1.5 2.0 2.5 3.0 Layers: 46
1e10 Q4_K_M | LILO 1e11 Q4_K_M | LISO 1e8 Q4_K_M | SILO 1e9 Q4_K_M | SISO
Layers: 48
1.4
1.2 1.6 6 Layers: 50
1.2 1.4 Layers: 52
1.0 5
1.0 1.2 Layers: 54
0.8 0.8 1.0 4 Layers: 56
0.6 0.8 3 Layers: 58
0.6 0.6 Layers: 60
0.4 0.4 0.4 2 Layers: 62
0.2 0.2 0.2 1 Layers: 64
4 6 8 10 12 40 60 80 100 120 140 160 180 0.04 0.06 0.08 0.10 0.12 0.14 0.16 1 2 3 4 5 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance(FLOPs/sec)
Performance(FLOPs/sec)
Performance(FLOPs/sec)
```

</details>

**Figure 11:** Layer-wise operational intensity trends for Llama-3.2-Instruct on Apple M1 Pro. The subplots illustrate the distribution of FLOPs/Byte across Transformer layers for FP16, Q8_0, and Q4_K_M precisions. While the operational intensity is generally consistent across the model depth, a sharp decline is observed in specific scenarios, signifying that the execution has encountered a critical hardware bottleneck. This transition highlights the segments where the computational efficiency is significantly hampered by data movement constraints or other resource limitations.

<details>
<summary>Figure 11: plot labels (PDF text layer)</summary>

```text
Apple M1 Pro - Model: Llama-3.2-Instruct
Layers: 2
1e9 FP16 | LILO 1e10 FP16 | LISO 1e7 FP16 | SILO 1e9 FP16 | SISO Layers: 4
6 9
7 2.5 Layers: 6
8
5 7 6 2.0 Layers: 8Layers: 10
4 6 5 1.5 Layers: 12
3 5 4 Layers: 14
4 3 1.0 Layers: 16
2 3 2 Layers: 18
1 2 1 0.5 Layers: 20
1 Layers: 22
0.5 1.0 1.5 2.0 2.5 3.0 3.5 10 20 30 40 50 60 70 0.005 0.010 0.015 0.020 0.025 0.030 0.035 0.040 0.2 0.4 0.6 0.8 1.0 1.2 1.4 Layers: 24
1e9 Q8_0 | LILO 1e10 Q8_0 | LISO 1e7 Q8_0 | SILO 1e9 Q8_0 | SISO Layers: 26
7 3.5 Layers: 28
6 8 8 3.0 Layers: 30
5 6 6 2.5 Layers: 32Layers: 34
4 2.0 Layers: 36
3 4 4 1.5 Layers: 38
2 1.0 Layers: 40
1 2 2 0.5 Layers: 42Layers: 44
1 2 3 4 5 6 7 20 40 60 80 100 120 0.02 0.04 0.06 0.08 0.5 1.0 1.5 2.0 2.5 3.0 3.5 Layers: 46
1e9 Q4_K_M | LILO 1e10 Q4_K_M | LISO 1e8 Q4_K_M | SILO 1e9 Q4_K_M | SISO
1.2 5 Layers: 48Layers: 50
8 8 1.0 4 Layers: 52
6 6 0.8 3 Layers: 54Layers: 56
0.6 Layers: 58
4 4 0.4 2 Layers: 60
Layers: 62
2 2 0.2 1 Layers: 64
2 4 6 8 10 12 25 50 75 100 125 150 175 200 0.02 0.04 0.06 0.08 0.10 0.12 0.14 0.16 1 2 3 4 5 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance(FLOPs/sec)
Performance(FLOPs/sec)
Performance(FLOPs/sec)
```

</details>

**Figure 12:** Layer-wise operational intensity trends for Qwen2.5-Instruct on Apple M1 Pro. These profiles characterize the layer-wise behavior of arithmetic intensity across multiple inference scenarios. The horizontal alignment of data points across the layer index confirms that the computational intensity is invariant to layer depth. This stability is maintained across all tested precisions, demonstrating that quantization shifts the absolute intensity but does not alter the uniform trend across the model’s structural hierarchy.

<details>
<summary>Figure 12: plot labels (PDF text layer)</summary>

```text
Apple M1 Pro - Model: Qwen2.5-Instruct
Layers: 2
1e9 FP16 | LILO 1e10 FP16 | LISO 1e7 FP16 | SILO 1e9 FP16 | SISO Layers: 4
8 1.75 Layers: 6
5 7 5 1.50 Layers: 8
4 6 4 1.25 Layers: 10
5 Layers: 12
3 4 3 1.00 Layers: 14
2 3 2 0.750.50 Layers: 16Layers: 18
1 21 1 0.25 Layers: 20Layers: 22
0.5 1.0 1.5 2.0 2.5 3.0 3.5 10 20 30 40 50 60 0.005 0.010 0.015 0.020 0.025 0.030 0.035 0.2 0.4 0.6 0.8 1.0 Layers: 24
1e9 Q8_0 | LILO 1e10 Q8_0 | LISO 7 1e7 Q8_0 | SILO 1e9 Q8_0 | SISO Layers: 26
6 8 6 2.0 Layers: 28
7 Layers: 30
5 6 5 Layers: 32
1.5
4 5 4 Layers: 34
3 4 3 1.0 Layers: 36Layers: 38
3
2 2 Layers: 40
1 2 1 0.5 Layers: 42
1 Layers: 44
1 2 3 4 5 6 7 20 40 60 80 100 120 0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.50 0.75 1.00 1.25 1.50 1.75 2.00 2.25 2.50 Layers: 46
1e9 Q4_K_M | LILO 1e10 Q4_K_M | LISO 1e7 Q4_K_M | SILO 1e9 Q4_K_M | SISO
9 Layers: 48
8 8 8 3.0 Layers: 50
7 7 7 2.5 Layers: 52
6 6 6 Layers: 54
2.0
5 5 5 Layers: 56
4 4 4 1.5 Layers: 58
32 32 32 1.0 Layers: 60Layers: 62
1 1 1 0.5 Layers: 64
2 4 6 8 10 12 14 25 50 75 100 125 150 175 200 0.02 0.04 0.06 0.08 0.10 0.12 0.14 1.0 1.5 2.0 2.5 3.0 3.5 4.0 4.5 5.0
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance(FLOPs/sec)
Performance(FLOPs/sec)
Performance(FLOPs/sec)
```

</details>

**Figure 13:** Layer-wise operational intensity trends for Qwen3 on Apple M1 Pro. The subplots map the operational intensity against the Transformer layer index for various precisions. Regardless of the inference workload (SISO, SILO, LISO, or LILO), the metrics exhibit a flat progression from the initial to the final layers. This trend indicates that the bottleneck characteristics, whether memory-bound or compute-bound, are shared equally by all layers within the model architecture.

<details>
<summary>Figure 13: plot labels (PDF text layer)</summary>

```text
Apple M1 Pro - Model: Qwen3
Layers: 2
1e9 FP16 | LILO 1e10 FP16 | LISO 5 1e7 FP16 | SILO 1e9 FP16 | SISO Layers: 4
2.00 Layers: 6
5 8 4 1.75 Layers: 8
4 1.50 Layers: 10
6
3 1.25 Layers: 12
3 1.00 Layers: 14
21 42 21 0.750.50 Layers: 16Layers: 18Layers: 20
0.25 Layers: 22
1 2 3 4 5 20 40 60 80 100 0.010 0.015 0.020 0.025 0.030 0.035 0.040 0.045 0.50 0.75 1.00 1.25 1.50 1.75 2.00 Layers: 24
6 1e9 Q8_0 | LILO 1e10 Q8_0 | LISO 5 1e7 Q8_0 | SILO 2.00 1e9 Q8_0 | SISO Layers: 26Layers: 28
5 8 4 1.75 Layers: 30
4 6 1.50 Layers: 32
3 1.25 Layers: 34
321 42 21 1.000.750.500.25 Layers: 36Layers: 38Layers: 40Layers: 42
Layers: 44
1 2 3 4 5 6 7 8 20 40 60 80 100 120 140 0.01 0.02 0.03 0.04 0.05 0.06 0.07 1.0 1.5 2.0 2.5 3.0 3.5 Layers: 46
1e9 Q4_K_M | LILO 1e10 Q4_K_M | LISO 1e7 Q4_K_M | SILO 1e9 Q4_K_M | SISO
Layers: 48
7 6 3.0 Layers: 50
6 8 5 2.5 Layers: 52
5 Layers: 54
4 6 4 2.0 Layers: 56
3 1.5 Layers: 58
3 4 2 1.0 Layers: 60
2 Layers: 62
1 2 1 0.5 Layers: 64
2 4 6 8 10 12 14 25 50 75 100 125 150 175 200 0.02 0.04 0.06 0.08 0.10 0.12 1 2 3 4 5 6 7
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance(FLOPs/sec)
Performance(FLOPs/sec)
Performance(FLOPs/sec)
```

</details>

**Figure 14:** Layer-wise operational intensity trends for PLM-Instruct on NVIDIA RTX 3070 Ti Laptop. The subplots map the operational intensity (FLOPs/Byte) against the Transformer layer index across diverse inference workloads. Although the computational intensity is generally uniform throughout the layer stack, certain data points exhibit a significant downward trend. Such abrupt decreases mark the onset of hardware-specific bottlenecks, where the data movement or processing constraints lead to a noticeable reduction in layer-wise efficiency compared to the stable segments of the model.

<details>
<summary>Figure 14: plot labels (PDF text layer)</summary>

```text
RTX 3070 Ti Laptop - Model: PLM-Instruct
Layers: 2
2.25 1e10 FP16 | LILO 4.0 1e11 FP16 | LISO 1e8 FP16 | SILO 1.0 1e10 FP16 | SISO Layers: 4
3.5 Layers: 6
2.00 3.5
1.751.50 3.0 3.02.5 0.8 Layers: 8Layers: 10
2.5 0.6 Layers: 12
1.25 2.0
2.0 Layers: 14
1.00 1.5 1.5 0.4 Layers: 16
0.750.500.25 1.00.5 1.00.5 0.2 Layers: 18Layers: 20Layers: 22
1 2 3 4 5 6 7 20 40 60 80 100 120 0.02 0.04 0.06 0.08 0.10 0.12 1.0 1.5 2.0 2.5 3.0 3.5 Layers: 24
3.0 1e10 Q8_0 | LILO 5 1e11 Q8_0 | LISO 5 1e8 Q8_0 | SILO 1.4 1e10 Q8_0 | SISO Layers: 26Layers: 28
2.5 4 4 1.2 Layers: 30
1.0 Layers: 32
2.0
3 3 0.8 Layers: 34
1.5 Layers: 36
2 2 0.6 Layers: 38
1.0 0.4 Layers: 40
1 1
0.5 0.2 Layers: 42
Layers: 44
2 4 6 8 10 12 14 50 75 100 125 150 175 200 225 0.05 0.10 0.15 0.20 0.25 2 3 4 5 6 7 8 Layers: 46
1e10 Q4_K_M | LILO 1e11 Q4_K_M | LISO 1e8 Q4_K_M | SILO 1e10 Q4_K_M | SISO
3.5 5 6 1.75 Layers: 48Layers: 50
3.0 5 1.50 Layers: 52
2.5 4 4 1.25 Layers: 54
2.0 3 1.00 Layers: 56
3 Layers: 58
1.5 0.75
2 2 Layers: 60
1.0 0.50 Layers: 62
0.5 1 1 0.25 Layers: 64
4 6 8 10 12 14 16 18 50 100 150 200 250 0.05 0.10 0.15 0.20 0.25 0.30 2 4 6 8 10 12
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance(FLOPs/sec)
Performance(FLOPs/sec)
Performance(FLOPs/sec)
```

</details>

**Figure 15:** Layer-wise operational intensity trends for PLM-Instruct on Jetson Orin Nano Super 8G. This figure evaluates the distribution of computational intensity across Transformer layers for FP16, Q8_0, and Q4_K_M precisions. While the operational intensity typically maintains a steady profile throughout the model depth, the sharp declines observed in specific scenarios signify that the execution has encountered critical hardware bottlenecks. These straight-line drops indicate regions where the performance is heavily constrained by system resource limits, preventing the layers from sustaining their peak arithmetic intensity.

<details>
<summary>Figure 15: plot labels (PDF text layer)</summary>

```text
Jetson Orin Nano Super 8G - Model: PLM-Instruct
4.5 1e9 FP16 | LILO 1e10 FP16 | LISO 1e7 FP16 | SILO 1e9 FP16 | SISO
8 7 2.00
4.0
3.5 7 6 1.75
3.0 6 5 1.50
2.5 5 4 1.25
2.0 4 3 1.00
1.5 3 2 0.75 Layers: 2
1.0 2 0.50 Layers: 4
0.5 1 1 0.25 Layers: 6
0.50 0.75 1.00 1.25 1.50 1.75 2.00 2.25 10 15 20 25 30 35 40 45 50 0.010 0.015 0.020 0.025 0.030 0.035 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 Layers: 8
1e9 Q8_0 | LILO 1e11 Q8_0 | LISO 1e8 Q8_0 | SILO 1e9 Q8_0 | SISO Layers: 10
3.5
6 1.0 1.0 Layers: 12
3.0 Layers: 14
5 0.8 0.8 2.5 Layers: 16
43 0.60.4 0.60.4 2.01.5 Layers: 18Layers: 20Layers: 22
2 1.0 Layers: 24
1 0.2 0.2 0.5 Layers: 26
Layers: 28
2 3 4 5 20 30 40 50 60 70 80 90 100 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.09 0.5 1.0 1.5 2.0 2.5 Layers: 30
1e9 Q4_K_M | LILO 1.2 1e11 Q4_K_M | LISO 1.4 1e8 Q4_K_M | SILO 1e9 Q4_K_M | SISO Layers: 32
8
7 1.0 1.2 4
6 1.0
0.8
5 0.8 3
4 0.6
0.6 2
3 0.4
0.4
2 1
1 0.2 0.2
2 3 4 5 6 7 8 9 40 60 80 100 120 140 160 0.04 0.06 0.08 0.10 0.12 0.14 0.16 1.0 1.5 2.0 2.5 3.0 3.5 4.0 4.5 5.0
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance(FLOPs/sec)
Performance(FLOPs/sec)
Performance(FLOPs/sec)
```

</details>

**Figure 16:** Performance profiles of diverse inference scenarios on Apple M1 Pro (FP16). This figure evaluates various models across four distinct operational scenarios: SISO (Short In, Short Out), SILO (Short In, Long Out), LISO (Long In, Short Out), and LILO (Long In, Long Out). The results illustrate how operational intensity (FLOPs/Byte) shifts performance (FLOPs/sec). LISO scenarios typically reach the real computation bound, while decoding-heavy SILO/LILO scenarios remain memory-bound. The hardware exhibits a real ridge point of 35.83.

<details>
<summary>Figure 16: plot labels (PDF text layer)</summary>

```text
Apple M1 Pro - Precision: FP16
Model: Qwen2.5-Instruct Model: Llama-3.2-Instruct Model: PLM-Instruct
10 13 10 13 10 13
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
10 9 Theo MemorTheo Computation Boundy Access Bound 10 9 Theo MemorTheo Computation Boundy Access Bound 10 9 Theo MemorTheo Computation Boundy Access Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation BoundReal Ridge: 35.83 10 8 Real Computation BoundReal Ridge: 35.83 10 8 Real Computation BoundReal Ridge: 35.83
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out)
LISO (Long In, Short Out) LISO (Long In, Short Out) LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Model: Qwen3 Model: Fox-1 Model: SmolLM2-Instruct
10 13 10 13 10 13
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
10 9 Theo MemorTheo Computation Boundy Access Bound 10 9 Theo MemorTheo Computation Boundy Access Bound 10 9 Theo MemorTheo Computation Boundy Access Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation BoundReal Ridge: 35.83 10 8 Real Computation BoundReal Ridge: 35.83 10 8 Real Computation BoundReal Ridge: 35.83
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out)
LISO (Long In, Short Out) LISO (Long In, Short Out) LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
```

</details>

**Figure 17:** Performance profiles of diverse inference scenarios on Apple M1 Pro (Q8_0). This set of roofline models highlights the performance of 8-bit quantized LLMs under four characteristic workloads: SISO, SILO, LISO, and LILO. The plots demonstrate that as output length increases (SILO/LILO), the operational intensity drops significantly, trapping the performance within the memory-bandwidth-limited regime. In contrast, LISO tasks with long input sequences move toward the compute-bound ceiling. The real ridge point remains constant at 35.83.

<details>
<summary>Figure 17: plot labels (PDF text layer)</summary>

```text
Apple M1 Pro - Precision: Q8_0
Model: Qwen2.5-Instruct Model: Llama-3.2-Instruct Model: PLM-Instruct
10 13 10 13 10 13
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
10 9 Theo MemorTheo Computation Boundy Access Bound 10 9 Theo MemorTheo Computation Boundy Access Bound 10 9 Theo MemorTheo Computation Boundy Access Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation BoundReal Ridge: 35.83 10 8 Real Computation BoundReal Ridge: 35.83 10 8 Real Computation BoundReal Ridge: 35.83
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out)
LISO (Long In, Short Out) LISO (Long In, Short Out) LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Model: Qwen3 Model: Fox-1 Model: SmolLM2-Instruct
10 13 10 13 10 13
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
10 9 Theo MemorTheo Computation Boundy Access Bound 10 9 Theo MemorTheo Computation Boundy Access Bound 10 9 Theo MemorTheo Computation Boundy Access Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation BoundReal Ridge: 35.83 10 8 Real Computation BoundReal Ridge: 35.83 10 8 Real Computation BoundReal Ridge: 35.83
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out)
LISO (Long In, Short Out) LISO (Long In, Short Out) LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
```

</details>

**Figure 18:** Performance profiles of diverse inference scenarios on Apple M1 Pro (Q4_K_M). This figure depicts the performance of 4-bit quantized models across varied input and output context lengths. By categorizing tasks into SISO, SILO, LISO, and LILO clusters, the profiles reveal the impact of quantization on arithmetic intensity and throughput. Quantization allows models to achieve higher throughput relative to the real computation bound in prefill-dominant scenarios (e.g., LISO). The dashed vertical line marks the system’s empirical ridge point at 35.83.

<details>
<summary>Figure 18: plot labels (PDF text layer)</summary>

```text
Apple M1 Pro - Precision: Q4_K_M
Model: Qwen2.5-Instruct Model: Llama-3.2-Instruct Model: PLM-Instruct
10 13 10 13 10 13
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
10 9 Theo MemorTheo Computation Boundy Access Bound 10 9 Theo MemorTheo Computation Boundy Access Bound 10 9 Theo MemorTheo Computation Boundy Access Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation BoundReal Ridge: 35.83 10 8 Real Computation BoundReal Ridge: 35.83 10 8 Real Computation BoundReal Ridge: 35.83
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out)
LISO (Long In, Short Out) LISO (Long In, Short Out) LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Model: Qwen3 Model: Fox-1 Model: SmolLM2-Instruct
10 13 10 13 10 13
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
10 9 Theo MemorTheo Computation Boundy Access Bound 10 9 Theo MemorTheo Computation Boundy Access Bound 10 9 Theo MemorTheo Computation Boundy Access Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation BoundReal Ridge: 35.83 10 8 Real Computation BoundReal Ridge: 35.83 10 8 Real Computation BoundReal Ridge: 35.83
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out)
LISO (Long In, Short Out) LISO (Long In, Short Out) LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
```

</details>

**Figure 19:** Performance profiles of diverse inference scenarios on RTX 3070 Ti Laptop (FP16). This figure evaluates the throughput (** _𝐹𝐿𝑂𝑃𝑠_ / _𝑠𝑒𝑐_ **) across various models (e.g., Qwen2.5-Instruct, Llama-3.2-Instruct, and PLM-Instruct) under four distinct operational scenarios: SISO (Short In, Short Out), SILO (Short In, Long Out), LISO (Long In, Short Out), and LILO (Long In, Long Out). As operational intensity increases, tasks transition from the memory-bound region (e.g., SILO and LILO) toward the empirical computation bound, with prefill-heavy LISO scenarios exhibiting the highest arithmetic intensity. The hardware configuration exhibits a real ridge point of 43.18.

<details>
<summary>Figure 19: plot labels (PDF text layer)</summary>

```text
Model: Qwen2.5-Instruct Model: Llama-3.2-Instruct Model: PLM-Instruct
10 13 10 13 10 13
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
Theo Memory Access Bound Theo Memory Access Bound Theo Memory Access Bound
10 9 Theo Computation Bound 10 9 Theo Computation Bound 10 9 Theo Computation Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation BoundReal Ridge: 43.18 10 8 Real Computation BoundReal Ridge: 43.18 10 8 Real Computation BoundReal Ridge: 43.18
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out)LISO (Long In, Short Out) 10 7 SILO (Short In, Long Out)LISO (Long In, Short Out) 10 7 SILO (Short In, Long Out)LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Model: Qwen3 Model: Fox-1 Model: SmolLM2-Instruct
10 13 10 13 10 13
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
Theo Memory Access Bound Theo Memory Access Bound Theo Memory Access Bound
10 9 Theo Computation Bound 10 9 Theo Computation Bound 10 9 Theo Computation Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation BoundReal Ridge: 43.18 10 8 Real Computation BoundReal Ridge: 43.18 10 8 Real Computation BoundReal Ridge: 43.18
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out)LISO (Long In, Short Out) 10 7 SILO (Short In, Long Out)LISO (Long In, Short Out) 10 7 SILO (Short In, Long Out)LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
```

</details>

**Figure 20:** Performance profiles of diverse inference scenarios on RTX 3070 Ti Laptop (Q8_0). These roofline models characterize the performance of 8-bit quantized LLMs (Q8_0) under four characteristic workloads: SISO, SILO, LISO, and LILO. The results demonstrate that as output length increases (SILO/LILO), the operational intensity drops significantly, trapping performance within the memory-bandwidth-limited regime. In contrast, LISO tasks with long input sequences move toward the hardware’s empirical computation ceiling. The real ridge point is consistently identified at 43.18.

<details>
<summary>Figure 20: plot labels (PDF text layer)</summary>

```text
RTX 3070 Ti Laptop - Precision: Q8_0
Model: Qwen2.5-Instruct Model: Llama-3.2-Instruct Model: PLM-Instruct
10 13 10 13 10 13
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
Theo Memory Access Bound Theo Memory Access Bound Theo Memory Access Bound
10 9 Theo Computation Bound 10 9 Theo Computation Bound 10 9 Theo Computation Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation BoundReal Ridge: 43.18 10 8 Real Computation BoundReal Ridge: 43.18 10 8 Real Computation BoundReal Ridge: 43.18
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out)LISO (Long In, Short Out) 10 7 SILO (Short In, Long Out)LISO (Long In, Short Out) 10 7 SILO (Short In, Long Out)LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Model: Qwen3 Model: Fox-1 Model: SmolLM2-Instruct
10 13 10 13 10 13
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
Theo Memory Access Bound Theo Memory Access Bound Theo Memory Access Bound
10 9 Theo Computation Bound 10 9 Theo Computation Bound 10 9 Theo Computation Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation BoundReal Ridge: 43.18 10 8 Real Computation BoundReal Ridge: 43.18 10 8 Real Computation BoundReal Ridge: 43.18
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out)LISO (Long In, Short Out) 10 7 SILO (Short In, Long Out)LISO (Long In, Short Out) 10 7 SILO (Short In, Long Out)LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
```

</details>

**Figure 21:** Performance profiles of diverse inference scenarios on RTX 3070 Ti Laptop (Q4_K_M). This set of profiles evaluates 4-bit quantized LLMs categorized into SISO, SILO, LISO, and LILO clusters to illustrate the impact of quantization on throughput across varied input/output lengths. Quantization shifts the compute-to-memory balance, allowing models to achieve higher throughput relative to the real computation bound in prefill-dominant scenarios (LISO). The dashed vertical line marks the system’s empirical ridge point at 43.18.

<details>
<summary>Figure 21: plot labels (PDF text layer)</summary>

```text
RTX 3070 Ti Laptop - Precision: Q4_K_M
Model: Qwen2.5-Instruct Model: Llama-3.2-Instruct Model: PLM-Instruct
10 13 10 13 10 13
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
Theo Memory Access Bound Theo Memory Access Bound Theo Memory Access Bound
10 9 Theo Computation Bound 10 9 Theo Computation Bound 10 9 Theo Computation Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation BoundReal Ridge: 43.18 10 8 Real Computation BoundReal Ridge: 43.18 10 8 Real Computation BoundReal Ridge: 43.18
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out)LISO (Long In, Short Out) 10 7 SILO (Short In, Long Out)LISO (Long In, Short Out) 10 7 SILO (Short In, Long Out)LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Model: Qwen3 Model: Fox-1 Model: SmolLM2-Instruct
10 13 10 13 10 13
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
Theo Memory Access Bound Theo Memory Access Bound Theo Memory Access Bound
10 9 Theo Computation Bound 10 9 Theo Computation Bound 10 9 Theo Computation Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation BoundReal Ridge: 43.18 10 8 Real Computation BoundReal Ridge: 43.18 10 8 Real Computation BoundReal Ridge: 43.18
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out)LISO (Long In, Short Out) 10 7 SILO (Short In, Long Out)LISO (Long In, Short Out) 10 7 SILO (Short In, Long Out)LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
```

</details>

**Figure 22:** Performance profiles of diverse inference scenarios on Jetson Orin Nano Super 8G (FP16). This figure evaluates various models—including Qwen2.5-Instruct, PLM-Instruct, Qwen3, Fox-1, and SmolLM2-Instruct—across four distinct operational scenarios: SISO (Short In, Short Out), SILO (Short In, Long Out), LISO (Long In, Short Out), and LILO (Long In, Long Out). The subplots illustrate how operational intensity determines the achieved throughput (** _𝐹𝐿𝑂𝑃𝑠_ / _𝑠𝑒𝑐_ **). While decoding-heavy scenarios (SILO/LILO) remain memory-bound, prefill-dominant LISO tasks approach the real computation bound. The platform is characterized by a real ridge point of 22.56.

<details>
<summary>Figure 22: plot labels (PDF text layer)</summary>

```text
Jetson Orin Nano Super 8G - Precision: FP16
Model: Qwen2.5-Instruct Model: Llama-3.2-Instruct Model: PLM-Instruct
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
10 9 Theo Memory Access Bound 10 9 Theo Memory Access Bound 10 9 Theo Memory Access Bound
Theo Computation Bound Theo Computation Bound Theo Computation Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation Bound 10 8 Real Computation Bound 10 8 Real Computation Bound
Real Ridge: 22.56 Real Ridge: 22.56 Real Ridge: 22.56
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out)
LISO (Long In, Short Out) LISO (Long In, Short Out) LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Model: Qwen3 Model: Fox-1 Model: SmolLM2-Instruct
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
10 9 Theo Memory Access Bound 10 9 Theo Memory Access Bound 10 9 Theo Memory Access Bound
Theo Computation Bound Theo Computation Bound Theo Computation Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation Bound 10 8 Real Computation Bound 10 8 Real Computation Bound
Real Ridge: 22.56 Real Ridge: 22.56 Real Ridge: 22.56
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out)
LISO (Long In, Short Out) LISO (Long In, Short Out) LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
```

</details>

**Figure 23:** Performance profiles of diverse inference scenarios on Jetson Orin Nano Super 8G (Q8_0). These roofline models highlight the performance of 8-bit quantized LLMs—including Qwen2.5-Instruct, Llama-3.2-Instruct, Qwen3, Fox-1, PLM-Instruct, and SmolLM2-Instruct—under four characteristic workloads: SISO, SILO, LISO, and LILO. The plots demonstrate that as output length increases (SILO/LILO), the operational intensity drops significantly, trapping the performance within the memory-bandwidth-limited regime. In contrast, LISO tasks with long input sequences move toward the hardware’s empirical computation ceiling. Consistent with the platform profile, the real ridge point is consistently identified at 22.56.

<details>
<summary>Figure 23: plot labels (PDF text layer)</summary>

```text
Jetson Orin Nano Super 8G - Precision: Q8_0
Model: Qwen2.5-Instruct Model: Llama-3.2-Instruct Model: PLM-Instruct
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
10 9 Theo Memory Access Bound 10 9 Theo Memory Access Bound 10 9 Theo Memory Access Bound
Theo Computation Bound Theo Computation Bound Theo Computation Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation Bound 10 8 Real Computation Bound 10 8 Real Computation Bound
Real Ridge: 22.56 Real Ridge: 22.56 Real Ridge: 22.56
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out)
LISO (Long In, Short Out) LISO (Long In, Short Out) LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Model: Qwen3 Model: Fox-1 Model: SmolLM2-Instruct
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
10 9 Theo Memory Access Bound 10 9 Theo Memory Access Bound 10 9 Theo Memory Access Bound
Theo Computation Bound Theo Computation Bound Theo Computation Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation Bound 10 8 Real Computation Bound 10 8 Real Computation Bound
Real Ridge: 22.56 Real Ridge: 22.56 Real Ridge: 22.56
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out)
LISO (Long In, Short Out) LISO (Long In, Short Out) LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
```

</details>

**Figure 24:** Performance profiles of diverse inference scenarios on Jetson Orin Nano Super 8G (Q4_K_M). This figure depicts the performance distribution of 4-bit quantized models—including Qwen2.5-Instruct, Llama-3.2-Instruct, PLM-Instruct, Qwen3, Fox-1, and SmolLM2-Instruct—across varied input and output context lengths. By categorizing tasks into SISO, SILO, LISO, and LILO clusters, the profiles reveal the impact of quantization on arithmetic intensity and throughput. Quantization allows models to achieve higher efficiency relative to the real computation bound, especially in LISO scenarios. The vertical dashed line indicates the system’s empirical ridge point at 22.56.

<details>
<summary>Figure 24: plot labels (PDF text layer)</summary>

```text
Jetson Orin Nano Super 8G - Precision: Q4_K_M
Model: Qwen2.5-Instruct Model: Llama-3.2-Instruct Model: PLM-Instruct
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
10 9 Theo Memory Access Bound 10 9 Theo Memory Access Bound 10 9 Theo Memory Access Bound
Theo Computation Bound Theo Computation Bound Theo Computation Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation Bound 10 8 Real Computation Bound 10 8 Real Computation Bound
Real Ridge: 22.56 Real Ridge: 22.56 Real Ridge: 22.56
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out)
LISO (Long In, Short Out) LISO (Long In, Short Out) LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Model: Qwen3 Model: Fox-1 Model: SmolLM2-Instruct
10 12 10 12 10 12
10 11 10 11 10 11
10 10 10 10 10 10
10 9 Theo Memory Access Bound 10 9 Theo Memory Access Bound 10 9 Theo Memory Access Bound
Theo Computation Bound Theo Computation Bound Theo Computation Bound
Real Memory Access Bound Real Memory Access Bound Real Memory Access Bound
10 8 Real Computation Bound 10 8 Real Computation Bound 10 8 Real Computation Bound
Real Ridge: 22.56 Real Ridge: 22.56 Real Ridge: 22.56
SISO (Short In, Short Out) SISO (Short In, Short Out) SISO (Short In, Short Out)
10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out) 10 7 SILO (Short In, Long Out)
LISO (Long In, Short Out) LISO (Long In, Short Out) LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
```

</details>

**Figure 25:** Performance profiles of diverse inference scenarios on Raspberry Pi 5 (Q8_0). This figure characterizes the performance of 8-bit quantized lightweight LLMs—including SmolLM2-360M-Instruct and Pythia-410m—across four distinct operational workloads: SISO (Short In, Short Out), SILO (Short In, Long Out), LISO (Long In, Short Out), and LILO (Long In, Long Out). The subplots illustrate that in this resource-constrained environment, most scenarios are trapped within the memory-bandwidth-limited regime, particularly when output length increases (SILO/LILO). In contrast, LISO tasks with long input sequences exhibit significantly higher operational intensity, moving closer to the hardware’s empirical computation ceiling. Theoretical and real bounds are plotted with a consistent real ridge point identified at 20.13.

<details>
<summary>Figure 25: plot labels (PDF text layer)</summary>

```text
Raspberry Pi 5 - Precision: Q8_0
Model: Qwen2.5-0.5B-Instruct Model: SmolLM2-135M-Instruct Model: pythia-160m
10 11 10 11 10 11
10 10 10 10 10 10
10 9 10 9 10 9
Theo Memory Access Bound Theo Memory Access Bound Theo Memory Access Bound
10 8 Theo Computation BoundReal Memory Access Bound 10 8 Theo Computation BoundReal Memory Access Bound 10 8 Theo Computation BoundReal Memory Access Bound
Real Computation Bound Real Computation Bound Real Computation Bound
Real Ridge: 20.13 Real Ridge: 20.13 Real Ridge: 20.13
10 7 SISO (Short In, Short Out)SILO (Short In, Long Out) 10 7 SISO (Short In, Short Out)SILO (Short In, Long Out) 10 7 SISO (Short In, Short Out)SILO (Short In, Long Out)
LISO (Long In, Short Out) LISO (Long In, Short Out) LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Model: SmolLM2-360M-Instruct Model: pythia-410m
10 11 10 11
10 10 10 10
10 9 10 9
Theo Memory Access Bound Theo Memory Access Bound
10 8 Theo Computation BoundReal Memory Access Bound 10 8 Theo Computation BoundReal Memory Access Bound
Real Computation Bound Real Computation Bound
Real Ridge: 20.13 Real Ridge: 20.13
10 7 SISO (Short In, Short Out)SILO (Short In, Long Out) 10 7 SISO (Short In, Short Out)SILO (Short In, Long Out)
LISO (Long In, Short Out) LISO (Long In, Short Out)
LILO (Long In, Long Out) LILO (Long In, Long Out)
10 6 10 2 10 0 10 2 10 4 10 6 10 6 10 2 10 0 10 2 10 4 10 6
Operational Intensity (FLOPs/Byte) Operational Intensity (FLOPs/Byte)
Performance (FLOPs/sec) Performance (FLOPs/sec) Performance (FLOPs/sec)
Performance (FLOPs/sec) Performance (FLOPs/sec)
```

</details>
