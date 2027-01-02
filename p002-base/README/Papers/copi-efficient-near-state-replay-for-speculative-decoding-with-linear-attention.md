# CoPI: Efficient Near-State Replay for Speculative Decoding with Linear Attention

> **Paper metadata**
>
> - **Authors:** Wenfeng Wang, Xiaofeng Hou, Cheng Xu, Jia Chen, Xinfeng Xia, Jiacheng Liu, Minyi Guo, Chao Li
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-15; revision 2026-12-16
> - **Identifier:** arXiv:2612.23679v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.23679v2)
> - **Ingest source:** `README/Papers/pdfs/copi-efficient-near-state-replay-for-speculative-decoding-with-linear-attention.pdf` ([PDF](https://arxiv.org/pdf/2612.23679))
> - **Source SHA-256:** `19c3cbf856af52ff36495918647b39ad559a388b3374da0210bbebfac8186450`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — C · How does verification cost change with the row count and commit path?
- [The Mamba in the Llama: Distilling and Accelerating Hybrid Models](./the-mamba-in-the-llama-distilling-and-accelerating-hybrid-models.md) — Compare accepted-input replay with snapshot restore and deferred state writes.
- [SpecLA: Efficient Speculative Decoding for Linear-Attention Models](./specla-efficient-speculative-decoding-for-linear-attention-models.md) — Compare accepted-input replay with snapshot restore and deferred state writes.

---

# CoPI: Efficient Near-State Replay for Speculative Decoding with Linear Attention

Wenfeng Wang<sup>1</sup> Xiaofeng Hou<sup>1,∗</sup> Cheng Xu<sup>1</sup> Jia Chen<sup>2</sup> Xinfeng Xia<sup>1</sup> Jiacheng Liu<sup>1</sup> Minyi Guo<sup>1,3</sup> Chao Li<sup>1,∗</sup>

1Shanghai Jiao Tong University 2Huazhong University of Science and Technology 3Guizhou University

∗Corresponding authors: hou-xf@cs.sjtu.edu.cn and lichao@cs.sjtu.edu.cn

**Abstract**—Speculative decoding with linear attention must recover the recurrent state of the accepted prefix. Saving a state for each candidate consumes substantial memory, while replaying compact updates consumes GPU resources needed for verification. We present CoPI, a processing-in-memory architecture that replays accepted updates beside recurrent states in high-bandwidth memory. CoPI prefetches update factors while processing state tiles and releases each layer independently so replay can overlap GPU work. Across three model families, trace-based simulations with memory contention and synchronization predict speedups over GPU replay of up to 14.0% for linear blocks and 22.6% for verification. Both timings include state commit.

## I. INTRODUCTION

Linear attention summarizes history in fixed-size recurrent states, keeping storage independent of context length. This efficiency has encouraged its adoption alongside softmax attention in Kimi Linear, selected Qwen3/4 models, and Olmo Hybrid [1], [2], [3], [4], [5]. Unlike a token-wise cache, however, each recurrent state combines the preceding history into a single matrix. Updating it in place overwrites the previous version, so returning to an earlier position requires recovering that version.

Speculative decoding makes state recovery routine [6], [7], [8]. A drafter proposes tokens, sometimes in parallel as in DFlash [9], and the target verifies them in one pass. The target must retain only the accepted prefix. Softmax attention can discard rejected KV entries directly. In linear attention, in-place verification has already incorporated rejected tokens into the recurrent state. Saving a snapshot at every candidate position enables recovery, but these copies multiply across requests and layers. They can force offloading even when the persistent states fit in device memory.

Recent systems address this storage problem by recording compact update factors and replaying the accepted prefix from the original state (Fig. 1). Twig reconstructs that state using tensor cores [10], while SpecLA delays updates and fuses them with the next verification [11]. These software strategies replace candidate-state snapshots with GPU computation. Although this trade substantially reduces storage, replay still occupies GPU resources: standalone replay consumes compute and state-memory bandwidth, even when scheduled on a second stream to overlap independent work [12], while fusion retains the update computation within the next verification kernel.

Fig. 1. Linear-attention states and accepted-prefix replay. Linear layers retain _dv_ × _dk_ states; softmax layers retain token-indexed KV entries. Verification records update factors; replay applies the accepted prefix to base state $S_0$.

An external CPU or GPU could replay the updates, but sending factors and returning the full state can cost more than the GPU time saved. Executing replay beside the persistent states in GPU memory avoids this round trip.

We present CoPI, a near-state replay architecture for high-bandwidth memory with processing-in-memory support (HBM-PIM). CoPI stores compact factors and one persistent state per sequence, layer, and head. It distributes replay across engines that prefetch factors while updating resident state tiles. As soon as a layer’s writes are visible, the GPU can read its state while the engines continue replaying other layers.

We evaluate resident linear-attention blocks from Qwen3.5-9B, Kimi-Linear-48B-A3B, and Olmo Hybrid-7B using GPU measurements and trace-based simulation. At 64 requests and 16 processed positions, including contention and synchronization, CoPI accelerates linear blocks by up to 14.0% and verification kernels by up to 22.6% over GPU replay, with commit included in both scopes. Against the fastest measured baseline for each model and scope, the corresponding gains reach 13.0% and 19.5%. RTL and memory models quantify CoPI’s hardware costs.

## II. BACKGROUND AND MOTIVATION

### A. Linear Attention and Recurrent States

Compared with the high cost of softmax attention over long contexts, linear attention reduces the computational complexity of processing the history [13], [14], [15]. The two also differ in storage: softmax attention retains a growing token-wise KV cache, whereas linear attention updates a fixed-size recurrent state maintained separately for each request, head, and layer. Figure 1 shows how hybrid models interleave these attention layers with feed-forward networks (FFNs) [1], [2], [3], [5]. Gated DeltaNet (GDN) and Kimi Delta Attention (KDA) implement linear attention through gated-delta updates [16], [1]; Qwen3-Next and Qwen3.5 use GDN for their linear-attention layers [2], [3].

### B. Speculative Verification and State Commit

Speculative decoding divides generation into rounds. In each round, a low-cost drafter proposes candidate tokens, and the target model verifies them in one forward pass to determine the accepted prefix [17], [18], [9]. In a softmax-attention model, verification writes candidate KV entries; once the first rejection is known, commit simply discards the rejected suffix without recomputing the retained entries. In-place linear-attention updates instead leave the recurrent state incorporating the entire processed sequence, including rejected candidates. Recovering the accepted state therefore requires either saved snapshots or additional replay.

Factor-based verification avoids those snapshots by recording a compact factor record $F_t = (g_t, k_t, u_t)$ for each processed position $t$, containing the gate, key, and update vector [10], [11]. After acceptance, replay starts from the original committed state and applies the retained factors in order, stopping at the accepted position. For example, if verification processes seed $x$ and candidates $a, b, c$ but accepts only $a$, replay applies $F_x$ and $F_a$ and discards the remaining records (Fig. 1). This reconstructs the required state using one persistent state and compact factors rather than a full state for every candidate. We call this reconstruction _replay_; _state commit_ also makes the updated state available for subsequent execution.

### C. Motivation for Near-State Replay

For Qwen3.5-9B, 128 requests and 16 processed positions require 102 GiB for 32-bit floating-point (FP32) persistent states and snapshots, versus 16.7 GiB for bfloat16 (BF16) weights (Fig. 2a). Compact factors reduce storage, but replay still occupies 26.5–37.0% of verification-plus-commit time across the three models at this configuration (Fig. 2b), or 13.6–17.6% of linear-block-plus-commit time. The batch sweep holds the retained-length distribution fixed.

Acceptance determines which factors to replay. An independent drafter can then begin the next round because it does not read the target’s recurrent state. Even the next verification can prepare its inputs before it needs the updated state of a particular layer. Running replay beside the persistent state leaves the GPU free for this work and avoids returning the state from another device. The two still share HBM resources, and verification waits if replay has yet to finish for the layer it needs.

Fig. 2. Storage and replay costs for 16 processed positions per round. (a) Calculated Qwen3.5-9B capacity: BF16 weights, FP32 persistent states, and 16 candidate snapshots. (b) Measured factor-based GPU replay share of verification-plus-commit time on A100 40GB.

### D. PIM-Based Inference Acceleration

Prior work uses PIM to accelerate attention, recurrent layers, and speculative inference. AttAcc offloads attention to PIM [19], while NeuPIMs coordinates accelerator/PIM execution for batched inference [20]. Pimba extends memory-side acceleration to recurrent updates and readout [21], and SpecPIM explores architecture and dataflow choices for speculative inference on PIM-enabled systems [22]. CoPI retains candidate verification and query readout on the GPU, targeting accepted-prefix reconstruction and its readiness dependencies between speculative rounds.

## III. COPI DESIGN

### A. Architecture and Execution Workflow

CoPI replays states in HBM alongside independent GPU work (Fig. 3). Each bank has a state-tile register file (S RF) and factor SRAM (F buf.); four banks share one replay engine. Buffers stage ordinary HBM data; the runtime uses the controller’s address map and commit queue.

**(1) Verify:** the GPU reads $S_0$ and records factors. **(2) Submit:** acceptance triggers a descriptor identifying the data, retained length, and base version. **(3) Replay:** engines apply accepted updates after prior reads and factor writes finish. **(4) Resume:** completed writes release each layer for its next GPU read.

Fig. 3. CoPI workflow and bank-local storage. Four banks share one replay engine. Dark solid paths carry data; orange dashed arrows carry control. Layer readiness gates the next state read.

Fig. 4. HBM placement and accepted-prefix replay. Dark solid arrows carry data; orange dashed arrows select banks. A–C match engine grant, operand staging, and arithmetic in Algorithm 1. Interface bandwidths are per four-bank group; external HBM bandwidth spans five stacks.

### B. Mapping State Replay to Hardware

**From the recurrence to the datapath.** Replay reconstructs the accepted state using the gated-delta recurrence

$$
\bar{S}_t = S_{t-1}\operatorname{diag}(g_t), \quad u_t = \beta_t(v_t - \bar{S}_t k_t), \quad S_t = \bar{S}_t + u_t k_t^{\top}. \tag{1}
$$

Here $S \in \mathbb{R}^{d_v \times d_k}$ is the state at position $t$; $k_t, v_t$ are key/value vectors, $g_t$ a scalar or per-column gate, and $\beta_t$ the update strength.

Verification computes the update vector $u_t$ using a matrix-vector multiply (MVM) or a chunkwise solve and stores it with $g_t$ and $k_t$. During replay, each lane scales a state element by its gate, then adds the product of the corresponding update and key elements. This takes one FP32 multiply (MUL) followed by one fused multiply-add (FMA) per element (Fig. 4). Replay starts from $S_0$ and proceeds through position $a$, counting the seed when processed.

**Placement and reuse.** To avoid idle engines, the allocator distributes heads across channels and engines and spreads requests using an XOR of bank-slot bits. Algorithm 1 retains each _r_ × _dk_ tile across accepted positions for one read/write pass. Gates and keys are reused across rows; update-vector elements are shared across columns. Factors that fit in SRAM are loaded once per head. The arbiter routes one bank to the engine through separate state and factor multiplexers.

**Operand prefetch and pipelining.** Two operand-register sets overlap factor preparation with computation: one supplies current factors while the other prefetches the next set. The 16 lanes process adjacent columns _J_ of row _i_ through a 512-bit state interface; factors arrive in 256-bit beats. Vectors latch operands at issue and wait for preceding writes to the same state vector.

**Algorithm 1** Tile-resident replay of an accepted prefix

```
Require: Admitted request/layer (j, ℓ), base version e, retained length a
1: if a > 0 then
2:   for each participating bank in parallel do
3:     for each assigned head h do
4:       Load F_h[1:a] into bank-local factor SRAM
5:       for each row tile I of S_h do
6:         T ← S_h[I, :] in the bank’s state registers
7:         Acquire the shared engine by round-robin grant ▷ A
8:         Stage operands for position 1 in register set 0 ▷ B
9:         for t = 1, ..., a do
10:          p ← (t − 1) mod 2; await operand set p
11:          if t < a then
12:            Prefetch position t + 1 operands into set 1 − p
13:          for each vector (i, J) of tile T do
14:            Await the preceding write to T[i, J]
15:            d ← mul32(T[i, J], g_t[J]) ▷ C
16:            T[i, J] ← fma32(u_t[i], k_t[J], d)
17:          Drain the tile pipeline; release the grant
18:          Write T back to S_h[I, :] at its original address
19: After all layer writes are visible, publish e+1 and reclaim factors
```

In Fig. 5, an 8 × 128 tile occupies 4 KiB and requires 64 vector issues per position. Loading 128 + 128 + 8 FP32 operands takes 33 PIM cycles, fitting within the preceding position’s computation. Four MUL and four FMA stages finish two positions at cycle 168; Kimi’s 16-position, 24 KiB prefix fits the 32 KiB factor SRAM.

Fig. 5. Replay of one tile for two accepted positions with channel-wise gates. PIM cycles start after tile load and engine grant. Operand prefetch overlaps vector issue; the inset expands three vectors through MUL and FMA.

Idle arithmetic and tile registers are clock-gated; word-level write gating limits control overhead.

### C. Memory Coordination and Layer Readiness

**Access ordering and contention.** Verification reads version _e_ and tags its factors accordingly. Before replay, the controller checks the request generation and base version, waits for preceding state reads and factor writes, and clears readiness. Each request/layer permits one outstanding commit. Release/acquire fences enforce visibility, with writeback/invalidation for noncoherent caches.

The controller alternates GPU/PIM priority and rotates banks per pseudochannel. Same-bank accesses serialize; RF-resident arithmetic overlaps unrelated DRAM transfers. Round-robin engine grants let other banks finish writeback and load their next tile.

**Layer readiness and overlap.** Publishing each layer’s version _e_+1 and ready bit after visible writes lets GPU reads proceed without waiting for other layers. Convolution history and KV advance to the same prefix; factors are reclaimed after their producers and readers finish.

Scheduling follows GPU layer order, preserving output and state dependencies while overlapping replay with independent drafting or earlier-layer verification. For fixed serial GPU timings without memory interference, let $D_l, R_l$ be unstalled state-read and replay-completion times relative to acceptance. The wait $W = \max_l \max\{R_l - D_l, 0\}$ captures replay finishing after its state is needed.

**Communication cost.** For $P$ bytes of state, CoPI transfers 2$P$ bytes locally for commit, followed by $P$ GPU reads. Fusion saves a separate state-access pass by updating and consuming the same tile. External replay instead returns $P$ bytes over bandwidth $B_{\text{link}}$, costing at least $P/B_{\text{link}}$, plus an outbound copy unless the base state resides there.

**TABLE I** BASELINES AND REPRESENTATIVE REPLAY STRATEGIES.

| Method | ID | Related work | Commit operation |
|---|---|---|---|
| GPU replay | GR | Twig [10] | Replay on GPU |
| Dual stream | DS | WHIRL [12] | Replay on second stream |
| Fused kernel | GF | SpecLA [11] | Replay in next verify kernel |
| CPU offload | CO | — | Send factors; return state |
| GPU offload | GO | — | Send factors; return state |
| Snapshot offload | SO | — | Offload/select snapshots |

**TABLE II** MEMORY AND REPLAY-ENGINE SIMULATION CONFIGURATION.

| Component | Configuration |
|---|---|
| HBM2 organization | 5 stacks; 40 channels; 1,280 banks |
| Per channel | 2 pseudochannels; 32 banks total |
| Memory cycle / external peak | 0.823 ns / 1.555 TB/s |
| Engine allocation | 1 per 4 banks; 320 engines |
| PIM cycle / frequency | 4 memory cycles / 304 MHz |
| Datapath | 16 FP32 lanes; MUL then FMA |
| MUL / FMA latency | 4 / 4 PIM cycles; 1 vector/cycle |
| Per-bank state RF / factor SRAM | 4 KiB / 32 KiB |
| Per-engine operand registers | 2 sets; 2,112 B total |
| State / factor interface | 512 / 256 bits |
| Factor / group local bandwidth | 32 / 64 B per PIM cycle |
| Local transfer | 32 B per 3 memory cycles |
| Transfer completion | 10 memory cycles |

## IV. EVALUATION

### A. Experimental Setup

**Models and workloads.** We evaluate resident linear-attention blocks from Qwen3.5-9B, Kimi-Linear-48B-A3B, and Olmo Hybrid-7B [3], [1], [5]. Qwen uses scalar-gated GDN and Kimi uses channel-wise-gated KDA, both with 128 × 128 states. Olmo uses GDN with 192 × 96 value-by-key states and a sigmoid update weight scaled by two.

The default is a batch of 64 requests and 16 processed positions per window (B64/D16), with balanced retained lengths 1–16. Methods share inputs and checkpoint weights; weights/outputs use BF16 and states/factors FP32. We report five-window median latency after warmup, including transfers, waits, and final commit.

**Measured scopes.** _Linear block + commit_ includes projections, convolution, factor preparation, and recurrent verification. _Verify + commit_ times factor preparation and recurrent verification from precomputed block inputs. Both include commit and final drain, with replay overlapping independent operations.

**Platform and baselines.** The main device is an A100 PCIe 40GB using eager execution. We implement the six strategies in Table I in a common block harness; GPU replay (GR) is the normalization reference throughout. CPU offload uses 12 threads. GPU offload uses a second A100 solely for replay, with transfers across PCIe and the NUMA interconnect. CoPI replaces GPU replay with simulated memory-side execution.

**Simulation configuration.** We extend Pimba’s Ramulator 2 branch [23], [21] with accepted-prefix replay, local transfers, and layer-ready events. Table II specifies memory organization, interfaces, and timing. DRAM transfers obey activation, precharge, refresh, and bank constraints; the local cap includes factor ingress.

**Trace replacement.** Simulated PIM completion replaces measured GR commit intervals at matched dimensions and retained prefixes. Replay starts after factor writes complete; the timed region includes factor generation and local buffer loading. For scope _s_, source time $T_{\text{src},s}$, removed commit time $T_{\text{replay}}$, state waits $W$, and final drain $Q$:

$$
T_{\text{CoPI},s} = T_{\text{src},s} - T_{\text{replay}} + W + Q. \tag{2}
$$

Qwen/Kimi use GR traces. Olmo uses measured padded-stride/key-write traces, charging 128 key columns while preserving outputs bitwise.

Main results use isolated PIM traffic for one block with fixed GPU intervals; Section IV-C evaluates contention, synchronization, and multiple layers.

**Correctness and precision.** The six baselines match outputs/states bitwise at B64/D16. Sweep outputs match; Kimi CPU state error is at most 5.9 × 10<sup>−11</sup>. Double-precision checks over prefixes 0–16, both gates, and rectangular states give error below 7.1 × 10<sup>−7</sup>. HardFloat-based RTL [24] passes 272 four-bank cases with backpressure and clock-gate reopening; 6,144 datapath outputs match FP32 replay bitwise.

### B. Performance Across Models and Workloads

**Default comparison.** At B64/D16, simulation with isolated replay traffic predicts speedups over GR of up to 1.153× for linear blocks and 1.249× for verification, both including commit (Fig. 6). Accounting for HBM contention and synchronization gives peak speedups of 14.0% and 22.6%, respectively (Fig. 8c). Kimi’s longer preparation hides more replay, whereas Olmo’s padded state and shorter preparation leave more waiting time. CPU/GPU offloading pays the full-state return cost; dual streams and fusion avoid that link but retain GPU work.

Fig. 6. Speedups over GPU replay on A100 40GB (B64/D16). The dashed line marks GPU replay (1.00×). Each window includes final commit; baseline bars are measured and CoPI uses trace-based simulation.

Fig. 7. Speedups over matched GPU replay (1.00×). Depth varies at B64 and batch size at D16. Gray cells fall below 1.00×; yellow intensity encodes speedups above it.

**Depth and batch.** Figure 7 tests workload sensitivity, varying _D_ = 2, 4, 8 at B64 and _B_ = 16, 32, 64, 128 at D16. Five Kimi/DFlash acceptance profiles per depth on GSM8K [9], [25] are shared across targets. The batch sweep balances retained lengths 1–16 and reuses B64/D16. These shared profiles isolate target-geometry effects; they are not model-specific acceptance measurements. Each configuration uses its matched GR median.

For two- and four-position windows, CoPI achieves up to 1.337× speedup for linear blocks and 1.536× for verification plus commit. Shorter windows reduce the verification work over which a persistent-state pass is amortized; replay therefore occupies a larger fraction of GR latency. Acceptance profiles also change with depth. At D16, Olmo’s verification-plus-commit result shifts from a slowdown at B16 to a speedup at B128.

**Resident snapshots and CUDA Graphs.** At B64/D2,D4, CUDA Graphs recapture GR, dual streams, fusion, and resident snapshots after sustained warmup. Snapshots are saved during verification and directly selected next round without copying; outputs/states match bitwise. They achieve 1.034–1.081× over GR at D2 but 0.749–0.872× at D4 because candidate-state writes remain. Fusion is fastest among these measured methods. Replacing the Graph traces with matched isolated-PIM completions and adding handoff cost predicts speedups over fusion of up to 1.219× for blocks and 1.324× for verification plus commit.

### C. Design Ablation and Sensitivity

**Naive PIM and mechanism ablation.** Figure 8(a) disables mechanisms individually and jointly. Naive PIM combines bank-first mapping and one operand set, retaining CoPI’s hardware budget, clocks, ports, tile/factor reuse, overlap, and DRAM traffic. Placement and prefetch reduce replay latency by 36.5–57.1% versus naive PIM. With more work to overlap in the full block, naive PIM speedup over GPU replay rises from 0.930× to 1.116× on Qwen and from 0.705× to 1.036× on Olmo. Relative to CoPI, bank-first mapping increases Olmo’s verification-plus-commit latency by 30.7%; one operand set exposes factor loads. Waiting at acceptance serializes GPU/replay work, adding 10.7–19.8% latency.

Fig. 8. Mechanism analysis at B64/D16. (a) Ablation speedups over GPU replay. (b) Eight-layer latency reduction: per-layer versus global readiness, including commit. (c) Speedups including HBM contention and synchronization.

**Multilayer readiness.** Figure 8(b) repeats measured layer stages eight times with distinct states and ordered dependencies. Both schedules use the same engines, HBM, and handoff cost. Per-layer versus global readiness reduces block latency by 5.1–11.0% and verification-plus-commit latency by 16.2–30.9%.

**Hardware sensitivity.** We sweep lanes and factor/local bandwidth at fixed clocks, buffers, prefixes, and DRAM traffic (Fig. 9) [26], [27], [28]. Four lanes underperform GR; 32 lanes achieve up to 1.418× verification-plus-commit speedup. Cutting the factor port from 32 to 8 B/PIM cycle doubles Kimi replay time; raising local bandwidth from 64 to 256 B/PIM cycle reduces replay latency by at most 0.3%.

**Compute–operand balance.** Kimi’s 8 × 128 tile uses 264 FP32 operands per accepted position: 128 gates, 128 keys, and eight update values. Loading takes 33 cycles at 32 B/cycle, overlapping 64 vector issues on 16 lanes. At 8 B/cycle, 132 load cycles expose stalls. Doubling to 32 lanes reduces issue time to 32 cycles, approaching the operand-load time; further widening therefore requires faster factor delivery.

**Contention and handoff.** Paired GPU-only and GPU/PIM simulations model uniformly striped per-kernel traffic during independent work, including GPU delays and replay waits. Each of four commits adds a 19.6 µs handoff proxy, the median incremental CUDA-event round trip over 24 paired trials. Combined speedups reach up to 1.140× for blocks and 1.226× for verification plus commit (Fig. 8c). Against the fastest measured default baseline, speedups reach 1.130× and 1.195×, respectively; plots retain GR normalization.

### D. Hardware Cost

**Area and power.** Yosys/Nangate45 and OpenSTA [29], [30] give 0.19 ns slack at 3.292 ns with ideal clocks and 0.206 ns uncertainty. CACTI [31] models eight 4 KiB SRAM banks per factor buffer. DeepScaleTool [32] projects area and transition energy to 10 nm, with Pimba’s 10× memory-process area penalty. Table III compares gating implementations at fixed lanes and storage; projected area is 11.7% of the thermal model’s 64 mm² die.

Power combines 304 MHz checkpoint activity with 45 nm logic and 22 nm SRAM reference leakage (26.79 W despite clock gating). Power, energy, and temperature retain reference leakage; area is projected to 10 nm. Costs exclude global control, routed wires, GPU power, and baseline DRAM energy.

Fig. 9. Hardware sensitivity at B64/D16: verification-plus-commit speedups over GPU replay, varying engine width and factor/local bandwidth independently. Shading and filled markers denote defaults; bandwidth is per PIM cycle.

**TABLE III** PROJECTED AREA AND FIVE-STACK COSTS UNDER REFERENCE LEAKAGE.

| Area (mm²/die) | Parent-gated | CoPI | Saved (%) |
|---|---|---|---|
| Logic and registers | 6.12 | 5.17 | 15.5 |
| Clock and timing buffers | 3.26 | 1.16 | 64.3 |
| Factor SRAM | 1.18 | 1.18 | 0.0 |
| **Total area** | **10.55** | **7.51** | **28.9** |

| Reference-leakage scenario | Qwen | Kimi-Linear-48B-A3B | Olmo |
|---|---|---|---|
| Engine busy time (%) | 13.6 | 11.7 | 12.0 |
| Logic leakage, reference (W) | 19.83 | 19.83 | 19.83 |
| Factor SRAM leakage, ref. (W) | 6.96 | 6.96 | 6.96 |
| Idle dynamic power (mW) | 2.45 | 2.45 | 2.45 |
| Replay compute (W) | 3.25 | 3.19 | 2.73 |
| Tile I/O + factor SRAM (W) | 0.14 | 0.13 | 0.11 |
| **Scenario power (W)** | **30.18** | **30.11** | **29.64** |
| Energy (mJ/block invocation) | 42.7 | 50.6 | 66.6 |
| Steady ∆T (K) | 12.0 | 11.9 | 11.7 |
| Block-output mismatches | 0 | 0 | 0 |

**Logic power gating.** An extension power-gates replay logic after writeback, retaining factor SRAM and wake-up control and adding switches and isolation. For the same periodic block windows, zero off-state leakage and transition cost give a 12.49–14.10 W ideal policy floor. With 5% always-on logic, 5% residual leakage, 1 µs on-demand wake-up, and 100 nJ/group transition, modeled power is 14.18–15.70 W: energy falls 47.9–52.1%, and block windows lengthen 0.044–0.071%. Area and temperature refer to clock gating.

**Temperature.** HotSpot [33] models five equally loaded stacks with eight 8 × 8 mm dies each, 50 µm silicon, 20 µm bonds, and 70% placement utilization. Reference-leakage power gives 11.7–12.0 K steady temperature rise at 0.5 K/W cooling and 4 W/(m K) bond conductivity; sweeping both gives 9.8–21.1 K [34].

## V. CONCLUSION

CoPI replays accepted updates beside linear-attention states, combining tile/factor reuse and layer readiness. At the default workload, simulation with contention and synchronization predicts up to 14.0% faster linear blocks and 22.6% faster verification than GPU replay, including commit.

## CONTENT GENERATED BY AI

OpenAI’s gpt-6-astra via Codex assisted with drafting and revising Sections I–V, figure code, and simulator, baseline, and validation code for Section IV. GPT-6 via Codex also edited the abstract and Sections I and IV for this preprint. The authors take responsibility for all content.

## REFERENCES

- [1] Kimi Team _et al._ , “Kimi Linear: An Expressive, Efficient Attention Architecture,” _arXiv preprint arXiv:2510.26692_ , 2025.
- [2] Qwen Team, “Qwen3-Next-80B-A3B-Instruct model card,” https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct, accessed: Nov. 17, 2026.
- [3] Qwen Team, “Qwen3.5-9B model card,” https://huggingface.co/Qwen/Qwen3.5-9B, accessed: Nov. 17, 2026.
- [4] Qwen Team, “Qwen4-max: Your new teammate has arrived,” Nov 2026.
- [5] W. Merrill _et al._ , “Olmo Hybrid: From Theory to Practice and Back,” _arXiv preprint arXiv:2604.03444_ , 2026.
- [6] Y. Leviathan, M. Kalman, and Y. Matias, “Fast Inference from Transformers via Speculative Decoding,” in _Proc. ICML_ , vol. 202, 2023, pp. 19 274–19 286.
- [7] C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, and J. Jumper, “Accelerating Large Language Model Decoding with Speculative Sampling,” _arXiv preprint arXiv:2302.01318_ , 2023.
- [8] W. Wang _et al._ , “Moe-speq: Speculative quantized decoding with proactive expert prefetching and offloading for mixture-of-experts,” _arXiv preprint arXiv:2511.14102_ , 2025.
- [9] J. Chen, Y. Liang, and Z. Liu, “DFlash: Block Diffusion for Flash Speculative Decoding,” _arXiv preprint arXiv:2602.06036_ , 2026.
- [10] L. Wang _et al._ , “Twig: Parallel and Memory-Efficient Tree Speculative Decoding for Hybrid-Attention LLMs,” _arXiv preprint arXiv:2608.01651_ , 2026, version 2.
- [11] Z. Wang _et al._ , “SpecLA: Efficient Speculative Decoding for Linear-Attention Models,” _arXiv preprint arXiv:2607.16673_ , 2026.
- [12] WHIRL Contributors, “WHIRL: Speculative decoding: MTP and n-gram co-drafting,” https://github.com/tsaipifong/whirl-llm/blob/main/docs/guide/en/speculative-decoding.md, 2026, project documentation, Sec. 4. Accessed: Nov. 17, 2026.
- [13] A. Katharopoulos, A. Vyas, N. Pappas, and F. Fleuret, “Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention,” in _Proc. ICML_ , vol. 119, 2020, pp. 5156–5165.
- [14] S. Yang, B. Wang, Y. Shen, R. Panda, and Y. Kim, “Gated Linear Attention Transformers with Hardware-Efficient Training,” in _Proc. ICML_ , vol. 235, 2024, pp. 56 501–56 523.
- [15] S. Yang, B. Wang, Y. Zhang, Y. Shen, and Y. Kim, “Parallelizing Linear Transformers with the Delta Rule over Sequence Length,” in _Adv. Neural Inf. Process. Syst._ , vol. 37, 2024, pp. 115 491–115 522.
- [16] S. Yang, J. Kautz, and A. Hatamizadeh, “Gated delta networks: Improving Mamba2 with delta rule,” in _Proc. ICLR_ , 2025.
- [17] T. Cai _et al._ , “Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads,” in _Proc. ICML_ , vol. 235, 2024, pp. 5209–5235.
- [18] Y. Li, F. Wei, C. Zhang, and H. Zhang, “EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty,” in _Proc. ICML_ , vol. 235, 2024, pp. 28 935–28 948.
- [19] J. Park _et al._ , “AttAcc! Unleashing the Power of PIM for Batched Transformer-based Generative Model Inference,” in _Proc. ASPLOS, vol. 2_ , 2024, pp. 103–119.
- [20] G. Heo _et al._ , “NeuPIMs: NPU-PIM Heterogeneous Acceleration for Batched LLM Inferencing,” in _Proc. ASPLOS, vol. 3_ , 2024, pp. 722–737.
- [21] W. Kim _et al._ , “Pimba: A Processing-in-Memory Acceleration for Post-Transformer Large Language Model Serving,” in _Proc. MICRO_ , 2025, pp. 292–307.
- [22] C. Li, Z. Zhou, S. Zheng, J. Zhang, Y. Liang, and G. Sun, “SpecPIM: Accelerating Speculative Inference on PIM-Enabled System via Architecture-Dataflow Co-Exploration,” in _Proc. ASPLOS, vol. 3_ , 2024, pp. 950–965.
- [23] H. Luo, Y. C. Tu˘grul, F. N. Bostancı, A. Olgun, A. G. Ya˘glıkçı, and O. Mutlu, “Ramulator 2.0: A Modern, Modular, and Extensible DRAM Simulator,” _IEEE Computer Architecture Letters_ , vol. 23, no. 1, pp. 112–116, 2024.
- [24] J. R. Hauser, “Berkeley HardFloat, Release 1,” https://www.jhauser.us/arithmetic/HardFloat.html, 2019, accessed: Nov. 17, 2026.
- [25] K. Cobbe _et al._ , “Training Verifiers to Solve Math Word Problems,” _arXiv preprint arXiv:2110.14168_ , 2021.
- [26] Q. Zheng, S. Li, Y. Wang, Z. Li, Y. Chen, and H. H. Li, “Accelerating Sparse Attention with a Reconfigurable Non-volatile Processing-In-Memory Architecture,” in _Proc. DAC_ , 2023, pp. 1–6.
- [27] J. Wang, M. Ge, B. Ding, Q. Xu, S. Chen, and Y. Kang, “NicePIM: Design Space Exploration for Processing-In-Memory DNN Accelerators With 3-D Stacked-DRAM,” _IEEE Trans. Comput.-Aided Design Integr. Circuits Syst._ , vol. 43, no. 5, pp. 1456–1469, 2024.
- [28] Y. Zhu _et al._ , “PIM-HLS: An Automatic Hardware Generation Tool for Heterogeneous Processing-In-Memory-based Neural Network Accelerators,” in _Proc. DAC_ , 2023, pp. 1–6.
- [29] YosysHQ, “Yosys Open SYnthesis Suite,” https://github.com/YosysHQ/yosys, accessed: Nov. 17, 2026.
- [30] Parallax Software, “OpenSTA: Static timing analysis,” https://github.com/The-OpenROAD-Project/OpenSTA, accessed: Nov. 17, 2026.
- [31] Hewlett Packard, “CACTI: An integrated cache and memory access time, cycle time, area, leakage, and dynamic power model,” https://github.com/HewlettPackard/cacti, accessed: Nov. 17, 2026.
- [32] S. Sarangi and B. Baas, “DeepScaleTool: A Tool for the Accurate Estimation of Technology Scaling in the Deep-Submicron Era,” in _Proc. ISCAS_ , 2021, pp. 1–5.
- [33] University of Virginia, “HotSpot: A temperature modeling tool for microprocessors,” https://github.com/uvahotspot/HotSpot, accessed: Nov. 17, 2026.
- [34] Y. Eckert, N. Jayasena, and G. H. Loh, “Thermal feasibility of die-stacked processing in memory,” in _Proc. Workshop on Near-Data Processing (WoNDP)_ , 2014.
