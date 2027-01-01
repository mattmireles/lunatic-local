# SketchSSM: Write to the Full State, Read from a Compact Sketch

> **Paper metadata**
>
> - **Authors:** Omin Kwon, JoongWon Shin, Minseo Kim, Kurt Keutzer, Sehoon Kim, Jae W. Lee
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-09-27; revision 2026-10-06
> - **Identifier:** arXiv:2609.33051v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2609.33051v2)
> - **Ingest source:** `README/Papers/pdfs/sketchssm-write-to-the-full-state-read-from-a-compact-sketch.pdf` ([PDF](https://arxiv.org/pdf/2609.33051))
> - **Source SHA-256:** `9a819c68817827c51e40c262519fb929743e8ee6cdbc0400e2514d3258d1ce9c`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2609.33051v2) — weight-sum constraint, approximate Gram metric, flush cost and cross-head score terms; HTML SHA-256 `463961a49e3b631e6a09276b355ee00dd43ed44a8bacd41fa767e9067b308d83`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models](./hybridspec-throughput-aware-speculative-decoding-for-hybrid-gdn-moe-models.md) — Include recurrent updates and repair rows in verification cost.
- [Fast Weight Attention for Continual Learning](./fast-weight-attention-for-continual-learning.md) — compare the state transition in Appendix E with the transposed transition applied to queries in SketchSSM Appendix C.
- [Tree Speculative Decoding with In-Call KV Repair on a Commercial Static-Graph NPU](./tree-speculative-decoding-with-in-call-kv-repair-on-a-commercial-static-graph-npu.md) — Include recurrent updates and repair rows in verification cost.
- **Papers:** [SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving](./sinkstate-on-the-fly-svd-of-recurrent-states-for-efficient-hybrid-llm-serving.md) — cites this paper (arXiv:2609.33051)
- **Papers:** [KVBuffer: IO-aware Serving for Linear Attention](./kvbuffer-io-aware-serving-for-linear-attention.md) — cited in references (arXiv:2605.19049)

---

# SKETCHSSM: WRITE TO THE FULL STATE, READ FROM A COMPACT SKETCH

**Omin Kwon**<sup>1</sup> **JoongWon Shin**<sup>1</sup> **Minseo Kim**<sup>2</sup> **Kurt Keutzer**<sup>2</sup> **Sehoon Kim**<sup>3,†</sup> **Jae W. Lee**<sup>1,†</sup>

1Seoul National University 2UC Berkeley 3KAIST

om0127@snu.ac.kr leodal@snu.ac.kr minseo.kim@berkeley.edu keutzer@berkeley.edu sehoonkim@kaist.ac.kr jaewlee@snu.ac.kr

_†_ Co-corresponding authors: Sehoon Kim and Jae W. Lee.

## ABSTRACT

Hybrid-attention models replace most softmax attention layers with linear attention, reducing KV-cache growth and enabling larger decode batches where recurrent-state access becomes a major bottleneck. ReplaySSM amortizes state updates by buffering keys and values, but each new query still requires a full-state read even though the state remains unchanged between state updates. We observe that low-rank state-weighted query approximation accurately preserves state-read outputs. Although future queries are unknown, the basis vectors used to approximate them can be fixed offline. Based on this observation, we introduce SketchSSM, which preserves full-state updates while approximating reads. At each state update, SketchSSM reads the full state once to precompute outputs for these basis vectors, storing them in a compact sketch. Each subsequent decode step combines the sketch vectors with query-dependent coefficients to reconstruct the output without a full-state read. Across four Mamba-2-, GDN-, and KDA-based models, SketchSSM at a mean sketch rank of 8 reduces state-access traffic by approximately 10 _×_ while matching the average accuracy of the FP32 full-state baseline across four decode benchmarks, and preserves recall on four RULER retrieval tasks. At this rank on one NVIDIA B300, linear-attention kernel speedups over the Standard vLLM baseline reach 7.30 _×_ , 5.02 _×_ , and 5.24 _×_ for Mamba-2, GDN, and KDA, respectively, with up to 2.77 _×_ higher decode throughput on Nemotron 3 Super.

**Project Page** omin-kwon.github.io/project/SketchSSM **Code** github.com/SNU-ARC/SketchSSM **Calibration Data** huggingface.co/SketchSSM **PyPI** pypi.org/project/sketchssm/

## 1 INTRODUCTION

Recent hybrid-attention models replace most softmax attention layers with linear attention while retaining high accuracy (Team, 2026; Qwen Team, 2026b; GLM-5-Team, 2026). Replacing KV caches with fixed-size recurrent states reduces cache memory, enabling larger decode batches with higher throughput. However, in this large-batch regime, reading and updating the entire recurrent state every decode step becomes a major decode bottleneck as shown in Fig. 1. A common approach to reducing this traffic is to reduce the recurrent state size. Quantization lowers state precision (Tianqi et al., 2025; Chiang et al., 2025; Zhang et al., 2026), while pruning removes state entries (Menezes & Kyrillidis, 2026; Nazari & Rusch, 2026). However, reducing the state size introduces state approximation errors that propagate and accumulate through subsequent decode steps, resulting in substantial accuracy degradation, as we show in Section 5.1.

To reduce _state-write_ traffic associated with state updates, ReplaySSM (Liou & Dao, 2026) and KVBuffer (Zou & Zhong, 2026) buffer the much smaller keys and values and apply their accumulated updates to the full state once every several decode steps, thereby amortizing state writes. However, _state-read_ traffic remains unchanged: computing each output vector requires multiplying the new query by the full state. Therefore, a full-state read occurs at every decode step even though the state remains fixed until the buffered updates are applied. As shown in Fig. 1, linear attention remains a major bottleneck even after applying ReplaySSM due to this repeated state-read overhead.

Fig. 1: Decode latency breakdown and decode throughput at batch sizes 256, 512, and _B_ max for 2K and 8K contexts. At _B_ max, linear attention accounts for 42–75% of decode latency with Standard, and 31–53% with ReplaySSM. _B_ max denotes the largest tested batch size that fits within GPU memory for each model and context length. Throughput generally increases as batch size grows toward _B_ max. GLM uses only Standard because KDA lacks an official ReplaySSM implementation.

We identify a key opportunity to avoid repeated full-state reads while accurately reconstructing state-read outputs. Although the query changes at every decode step, the state-read output can be approximated using fixed query basis vectors with reconstruction adapted to the current state and query. We observe that even a small number of query basis vectors is sufficient to reconstruct outputs with low error, as shown in Fig. 2.

SketchSSM exploits this opportunity by using a single full-state read at each update step to multiply the state by all fixed query basis vectors and precompute their outputs. We store these output vectors in a compact matrix called a _sketch_ . At each decode step between updates, SketchSSM approximates the new query’s output as a linear combination of sketch vectors with query-dependent coefficients, without reading the full state. With _G_ fixed query basis vectors and a _K_ -dimensional query, the sketch is only _G/K_ the size of the full state, where _G ≪ K_ (Equation 7). Reading this compact sketch instead of the full state substantially reduces state-read traffic, as shown in Fig. 3. By approximating only reads while preserving exact full-state updates, SketchSSM avoids propagating state-compression errors through updates.

Across four Mamba-2-, GDN-, and KDA-based models, SketchSSM at a mean sketch rank of _G_<sup>¯</sup> = 8 reduces state-access traffic by approximately 10 _×_ while matching the average accuracy of the FP32 full-state baseline across four benchmarks. At this rank in vLLM on one NVIDIA B300 GPU, SketchSSM achieves linear-attention kernel speedups of up to 7.30 _×_ , 5.02 _×_ , and 5.24 _×_ over the Standard full-state baseline for Mamba-2, GDN, and KDA, respectively (3.24 _×_ , 3.43 _×_ , and 3.69 _×_ over ReplaySSM), and up to 2.77 _×_ higher decode throughput on Nemotron 3 Super 120B-A12B (Section 5.2). Our primary contributions can be summarized as follows:

- We propose a training-free design that preserves the full state for updates while approximating only state-read outputs, reducing read traffic without propagating state-compression errors (Section 3.3).

- We design a sketch of precomputed output vectors that can be constructed with a single full-state read. We improve accuracy by allocating sketch ranks differently across state heads (Section 4).

- We demonstrate substantially better accuracy–traffic tradeoffs than state pruning and quantization, and accelerate linear attention across Mamba-2, GDN, and KDA with optimized kernels (Section 5).

## 2 RELATED WORK

**Recurrent Linear Attention and Hybrid Models.** Linear attention computes recurrent updates and reads over a fixed-size matrix state, keeping storage independent of context length (Katharopoulos et al., 2020; Yang et al., 2024a). Mamba-2 connects structured SSMs and linear attention through state-space duality, while GDN and KDA extend this recurrence with delta-rule erasure and more expressive gating (Dao & Gu, 2024; Yang et al., 2025; Zhang et al., 2025; Schlag et al., 2021). Recent hybrid-attention models interleave these recurrent layers with fewer softmax or sparse-attention layers, limiting context-growing KV caches while retaining token-level retrieval (Lieber et al., 2024; Team, 2026; Qwen Team, 2026a; GLM-5-Team, 2026).

**Efficient Recurrent-State Inference.** The performance bottleneck of linear attention is state access: reading and updating the state at every decode step. State quantization (Chiang et al., 2025; Tianqi et al., 2025; Zhang et al., 2026) and pruning (Menezes & Kyrillidis, 2026; Nazari & Rusch, 2026) reduce traffic by shrinking the state, but limit information capacity and propagate compression errors through updates (Arora et al., 2024; Qin et al., 2024; Pan et al., 2026). Recently, ReplaySSM (Liou & Dao, 2026) and KVBuffer (Zou & Zhong, 2026) reduce write traffic by buffering keys and values and applying accumulated updates at each flush, leaving read traffic unchanged. SketchSSM complements buffered updates by reducing the remaining read traffic with a sketch.

**Matrix Sketching.** Matrix sketching constructs compact representations for approximate matrix computations (Halko et al., 2011; Woodruff, 2014), including randomized projections, streaming sketches, and learned sketches (Liberty, 2013; Indyk et al., 2019). In LLM inference, low-rank methods use activation statistics to approximate weights (Yuan et al., 2025; Wang et al., 2025), or perform low-rank attention to reduce KV-cache storage (Saxena et al., 2024). SketchSSM builds on the range-finding framework of Halko et al. (2011), as detailed in Appendix A.2.1. It sketches the state with an offline-calibrated query basis and reconstructs outputs with coefficients minimizing output error for the current state and query.

## 3 MOTIVATION

### 3.1 STATE-ACCESS BOTTLENECK IN HYBRID-ATTENTION DECODING

Recent hybrid-attention models substantially reduce decode latency while retaining high accuracy (Team, 2026; Qwen Team, 2026b; GLM-5-Team, 2026). Most layers replace context-growing KV caches with fixed-size recurrent states, allowing larger decode batches. Fig. 1 profiles this large-batch regime at 2K- and 8K-token inputs on Nemotron 3 Super (Mamba-2, one B300), Qwen3.8 Flash-Next (GDN, two B300s), and GLM 5.3 Flash (KDA, two B300s), all using NVFP4 weights. It separates each decode step into model-weight GEMMs, linear attention, softmax attention, and other costs. Softmax attention takes only a small fraction of decode latency because these models replace most softmax attention layers with linear attention and optimize the remaining ones. Nemotron 3 Super uses an 8-bit KV cache, Qwen3.8 Flash-Next uses Qwen Sparse Attention (QSA), and GLM 5.3 Flash combines Multi-head Latent Attention (MLA) with DeepSeek Sparse Attention (DSA); QSA and DSA bound per-step KV reads during long-context serving.

Linear attention emerges as the dominant decode bottleneck, as each layer reads and updates an independent recurrent state for every request at each decode step. With Standard execution, which updates the full recurrent state at every decode step, linear attention accounts for 42–75% of decode latency at _B_ max across the three models. ReplaySSM buffers keys and values over a window of decode steps to amortize state-write traffic and lower linear-attention latency, but leaves state-read traffic unchanged. Further reducing this bottleneck therefore requires reducing state-read traffic.

### 3.2 WHY EVERY DECODE STEP READS THE FULL STATE

**Reformulation: Decomposing the State Read.** To examine this state-read traffic, consider a _W_ -step buffering window starting from state _S_ 0 _∈_ R<sup>_K×V_</sup> , with _K_ key channels and _V_ value channels. Let _Dt_ denote the decay matrix and _Da_ : _b_ := _Db · · · Da_ its accumulated product. The state recurrence and output decomposition used by ReplaySSM (Liou & Dao, 2026) and KVBuffer (Zou & Zhong, 2026) can be written as

$$
S_t = D_t S_{t-1} + k_t w_t^\top = D_{1:t} S_0 + \sum_{s=1}^t D_{s+1:t} k_s w_s^\top \quad \text{(update)}
\tag{1}
$$

$$
o_t = S_t^\top q_t = o_t^{\prime\mathrm{state}} + o_t^{\prime\mathrm{buffer}}, \quad
o_t^{\prime\mathrm{state}} := S_0^\top D_{1:t}^\top q_t, \quad
o_t^{\prime\mathrm{buffer}} := \sum_{s=1}^t \langle D_{s+1:t} k_s, q_t \rangle w_s \quad \text{(read)}
\tag{2}
$$

Here, _qt, kt ∈_ R<sup>_K_</sup> are the query and key, _vt, wt ∈_ R<sup>_V_</sup> are the value and write vectors, and _βt_ is the write gate. The state term _o_<sup>_′_state</sup> _t_ is computed directly from _S_ 0. While _o_<sup>_′_buffer</sup> _t_ is computed from the buffer, its write vectors _wt_ = _βt_ ( _vt − St_<sup>_⊤_</sup> _−_ 1<sup>_D_</sup> _t_<sup>_⊤kt_) require reading</sup><sup>_S_0in delta-rule models.To</sup> isolate the effect of reading _S_ 0, we collect all state dependence into a single output term. To this end, we absorb the delta-rule erase into the transition: _Mt_ = ( _I − βtktkt_<sup>_⊤_)</sup><sup>_Dt_for GDN and KDA,</sup> and _Mt_ = _Dt_ for Mamba-2. We define _Ma_ : _b_ := _Mb · · · Ma_ and the effective query _q_ ˜ _t_ := _M_ 1:<sup>_⊤_</sup> _t_<sup>_qt_.</sup> An adapted WY representation (Yang et al., 2024b) evaluates _q_ ˜ _t_ through parallel accumulation over buffered tokens (Appendix C.1). The update and read can then be written as

$$
S_t = M_t S_{t-1} + \beta_t k_t v_t^\top = M_{1:t} S_0 + \sum_{s=1}^t \beta_s M_{s+1:t} k_s v_s^\top \quad \text{(update)}
\tag{3}
$$

$$
o_t = S_t^\top q_t = o_t^{\mathrm{state}} + o_t^{\mathrm{buffer}}, \quad
o_t^{\mathrm{state}} := S_0^\top \tilde{q}_t, \quad
o_t^{\mathrm{buffer}} := \sum_{s=1}^t \beta_s \langle M_{s+1:t} k_s, q_t \rangle v_s \quad \text{(read)}
\tag{4}
$$

All dependence on _S_ 0 is now confined to _o_<sup>state</sup> _t_ , while _o_<sup>buffer</sup> _t_ is computed exactly from raw buffered inputs. Thus, computing _o_<sup>state</sup> _t_ = _S_ 0<sup>_⊤q_˜</sup><sup>_t_is the source of full-state read traffic at each decode step.</sup>

**Source of State Read: Changing Queries over the Same State.** Although _S_ 0 remains fixed throughout the window, the effective query _q_ ˜ _t_ = _M_ 1:<sup>_⊤_</sup> _t_<sup>_qt_changes at each decode step as both the</sup> query _qt_ and the accumulated transition _M_ 1: _t_ change. Directly evaluating _o_<sup>state</sup> _t_ = _S_ 0<sup>_⊤q_˜</sup><sup>_t_thus requires</sup> reading all _K × V_ state entries for each query. The challenge is to answer these changing queries without repeatedly reading the same full state.

### 3.3 REPLACING FULL-STATE READS WITH A COMPACT SKETCH

**Observation: A Small, Fixed Query Basis for Accurate State Reads.** We observe that a small, fixed query basis can accurately reconstruct state-read outputs for changing queries, using state- and query-dependent coefficients. Specifically, an effective query _q_ ˜ _t ∈_ R<sup>_K_</sup> can be approximated as Ω _ct_ in a _G_ -dimensional subspace, where Ω _∈_ R<sup>_K×G_</sup> contains _G_ query basis vectors and _ct ∈_ R<sup>_G_</sup> gives the coefficients. Here, the goal is to preserve the state-read output _o_<sup>state</sup> _t_ , rather than the effective query itself. We therefore measure the approximation quality through the output reconstruction _o_ ˆ<sup>state</sup> _t_ = _S_ 0<sup>_⊤_Ω</sup><sup>_ct_and define its error as</sup>

$$
E_t^{\mathrm{state}} := \left\| o_t^{\mathrm{state}} - \hat{o}_t^{\mathrm{state}} \right\|_2^2 = \left\| S_0^\top \tilde{q}_t - S_0^\top \Omega c_t \right\|_2^2, \quad S_0^\top \tilde{q}_t \in \mathbb{R}^V.
\tag{5}
$$

Expanding the squared norm, we can rewrite the output error as a query approximation error weighted by the state Gram matrix _S_ 0 _S_ 0<sup>_⊤_:</sup>

$$
E_t^{\mathrm{state}} = (\tilde{q}_t - \Omega c_t)^\top S_0 S_0^\top (\tilde{q}_t - \Omega c_t) = \left\| (S_0 S_0^\top)^{1/2} \tilde{q}_t - (S_0 S_0^\top)^{1/2} \Omega c_t \right\|_2^2, \quad (S_0 S_0^\top)^{1/2} \tilde{q}_t \in \mathbb{R}^K.
\tag{6}
$$

Thus, minimizing output reconstruction error is equivalent to minimizing the state-weighted query approximation error. This means that larger query errors can be tolerated along directions that the state amplifies less. Our key observation is that the state-weighted query ( _S_ 0 _S_ 0<sup>_⊤_)1</sup><sup>_/_2</sup><sup>_q_˜</sup><sup>_t_can be</sup> well approximated within the low-dimensional subspace spanned by ( _S_ 0 _S_ 0<sup>_⊤_)1</sup><sup>_/_2Ω, using state- and</sup> query-dependent coefficients _ct_ . Section 4 details how we select the fixed query basis Ω and compute coefficients _ct_ to minimize output reconstruction error. Fig. 2 supports this observation using the retained output fraction _ρG_ := 1 _−_ E _D_ [ _Et_<sup>state</sup> ] _/_ E _D_ [ _∥o_<sup>state</sup> _t ∥_<sup>2</sup> 2<sup>], computed per head and summarized</sup> by the mean across heads. Using just _G_ = 4 basis vectors in the _K_ = 128-dimensional query space retains 88.4–97.5% of output energy on held-out samples, averaged across heads for each of the three model families.

**Key Idea: Precomputing Output Vectors as a Sketch.** This observation allows us to compute _o_<sup>state</sup> _t_ accurately while avoiding repeated reads of the full state for each new query. With the query approximation _q_ ˜ _t ≈_ Ω _ct_ , we can express the output as

$$
o_t^{\mathrm{state}} = S_0^\top \tilde{q}_t \approx S_0^\top \Omega c_t = (S_0^\top \Omega) c_t = U c_t, \quad U := S_0^\top \Omega \in \mathbb{R}^{V \times G}.
\tag{7}
$$

The approximated state-read output is then _o_ ˆ<sup>state</sup> _t_ = _Uct_ . With fixed Ω, a single read of the full state _S_ 0 at the flush step suffices to precompute the outputs for all _G_ query basis vectors in Ω before the actual queries arrive. Each column _ug_ = _S_ 0<sup>_⊤ωg∈_R</sup><sup>_V_storestheoutputforonequerybasis</sup> vector. We call this matrix of _G_ precomputed output vectors the _sketch_ . Using the sketch _U_ , each decode step between state updates no longer needs to read the full state. Instead, it reconstructs the output as a linear combination of output vectors in the sketch using the query-dependent coefficients _ct_ = _Cq_ ˜ _t_ , where _C ∈_ R<sup>_G×K_</sup> is a coefficient map precomputed from the current state _S_ 0 per window. Thus, as illustrated in Fig. 3, repeated reads of the full state _S_ 0 are replaced by reads of the much smaller sketch _U_ and coefficient map _C_ , reducing state-read traffic. This design decouples read approximation from updates: the sketch serves only reads, while the full state is updated exactly from the buffered inputs. Section 4 next describes how we compute Ω, _U_ , and _ct_ .

Fig. 2: Retained state-read output fraction _ρG_ versus rank _G_ on Nemotron 3 Super (Mamba-2), Qwen3.8 Flash-Next (GDN), and GLM 5.3 Flash (KDA), using a query basis fixed offline and state-dependent coefficients. Lines show the mean across heads; shaded regions denote the interquartile range. At _G_ = 4, the mean retained output fraction is 88.4–97.5% across the three models.

Fig. 3: (a) ReplaySSM reads the full state to compute _o_<sup>state</sup> _t_ , incurring _KV_ elements of state-read traffic. (b) SketchSSM reconstructs ˆ _o_<sup>state</sup> _t_ from rank- _G_ factors, reducing traffic to _G_ ( _K_ + _V_ ) elements.

## 4 SKETCHSSM

SketchSSM provides an accurate, inference-efficient solution to Equation 6, as illustrated in Fig. 4. To avoid the computational overhead of repeatedly computing the query basis, we calibrate the sketching matrix Ω offline and fix it throughout inference. In contrast, we refresh the sketch _U_ at each window boundary to reflect the current state, precomputing the outputs for these fixed query basis vectors. Finally, at each decode step between state updates, we compute query-dependent coefficients _ct_ that linearly combine the sketch vectors to accurately approximate the current query’s output. We first detail these three computations, then describe how we allocate sketch ranks across heads for better accuracy. Algorithm 1 (Appendix B) summarizes the complete procedure.

### 4.1 CONSTRUCTING THE SKETCH

**Offline: Sketching Matrix (** Ω **).** The columns of ( _S_ 0 _S_ 0<sup>_⊤_)1</sup><sup>_/_2Ωspan the low-dimensional subspace</sup> used to approximate the state-weighted query ( _S_ 0 _S_ 0<sup>_⊤_)1</sup><sup>_/_2</sup><sup>_q_˜</sup><sup>_t_.The optimal Ωtherefore depends on</sup><sup>_S_0,</sup> which varies across requests and decode steps. However, optimizing Ω for each _S_ 0 is computationally expensive. We therefore fix Ω throughout inference and calibrate it offline for each state head using the average state geometry over the calibration distribution _D_ , _E_ 0 := E _D_ [ _S_ 0 _S_ 0<sup>_⊤_].This means that, at</sup> runtime, we still approximate ( _S_ 0 _S_ 0<sup>_⊤_)1</sup><sup>_/_2</sup><sup>_q_˜</sup><sup>_t_with (</sup><sup>_S_0</sup><sup>_S_</sup> 0<sup>_⊤_)1</sup><sup>_/_2Ω</sup><sup>_ct_, but use a shared Ωselected from</sup> calibration samples using _E_ 0. The corresponding offline loss is

$$
L_G(\Omega) := \mathbb{E}_{\mathcal{D}} \left[ \min_{c_t} \left\| E_0^{1/2} \tilde{q}_t - E_0^{1/2} \Omega c_t \right\|_2^2 \right].
\tag{8}
$$

It is solved by uncentered PCA of the state-weighted query _zt_ := _E_ 0<sup>1</sup><sup>_/_2</sup> _q_ ˜ _t_ . With _Cz_ := E _D_ [ _ztzt_<sup>_⊤_],</sup> the solution is Ω<sup>_⋆_</sup> = _E_ 0<sup>_−_1</sup><sup>_/_2</sup> _PG ∈_ R<sup>_K×G_</sup> , where _PG_ contains the leading _G_ eigenvectors of _Cz_ . Appendix A.1 gives the full derivation, and Appendix F.1 describes the detailed calibration procedure.

Fig. 4: SketchSSM over a window. At a flush step, SketchSSM updates the full state _S_ 0 and refreshes the sketch _U_ and coefficient map _C_ . At non-flush steps, it combines _U_ and _C_ with the query to reconstruct the output. Note that _S_ 0 is not accessed between state updates. Algorithm 1 summarizes the procedure.

**Per-window: Sketch (** _U_ **).** At the flush step of each window, the buffered updates are applied to the full state, producing _S_ 0 for the next window. As described in Section 3.3, we precompute the output vectors that _S_ 0 produces for the query basis vectors in Ω, forming the sketch _U_ = _S_ 0<sup>_⊤_Ω.Constructing</sup> the sketch requires a single full-state read, so we fuse this computation into the flush kernel that updates _S_ 0. The kernel constructs _U_ before writing the updated state back to memory, eliminating additional full-state traffic.

**Per-step: Coefficient Vector (** _ct_ **).** At each decode step between flushes, SketchSSM combines the precomputed output vectors in _U_ to approximate _o_<sup>state</sup> _t_ as ˆ _o_<sup>state</sup> _t_ = _Uct_ . We choose the coefficients to minimize output error for the current state and query:

$$
c_t^\star := \arg\min_{c \in \mathbb{R}^G} \left\| S_0^\top \tilde{q}_t - U c \right\|_2^2 = C \tilde{q}_t, \quad C := (U^\top U)^\dagger U^\top S_0^\top.
\tag{9}
$$

Appendix A.2.1 gives the derivation. The coefficient map _C_ depends on the current state, which remains fixed within a window. We therefore compute _C_ once at each flush and obtain _ct_ = _Cq_ ˜ _t_ for each subsequent query.

A cheaper alternative is to precompute a fixed map using the average state metric _E_ 0:

$$
c_t^{\mathrm{offline}} := \arg\min_{c \in \mathbb{R}^G} \left\| E_0^{1/2} \tilde{q}_t - E_0^{1/2} \Omega c \right\|_2^2 = C_{\mathrm{offline}} \tilde{q}_t, \quad C_{\mathrm{offline}} := (\Omega^\top E_0 \Omega)^\dagger \Omega^\top E_0.
\tag{10}
$$

This avoids recomputing the map at each flush, but does not adapt to the current state and substantially reduces accuracy in our ablation (Table 2). We therefore retain the state-dependent map and reduce its computation cost using a low-rank-plus-diagonal approximation detailed in Appendix A.2.2. Table 3 shows that this approximation accelerates the complete flush step by 4.51 _×_ relative to exact coefficient-map computation on Nemotron 3 Super at _G_<sup>¯</sup> = 8 and batch size 256. With this optimization, Fig. 6(b) shows that constructing the sketch and coefficient map adds 20.3–27.1% to flush-step latency on Nemotron 3 Super relative to the same CUDA flush implementation without these operations.

### 4.2 ALLOCATING SKETCH RANKS ACROSS LAYERS AND HEADS

SketchSSM uses offline calibration to allocate a sketch-rank budget, which determines sketch size, non-uniformly across state heads. It assigns larger ranks to heads whose low-rank sketches leave larger _o_<sup>state</sup> _t_ reconstruction errors and whose _o_<sup>state</sup> _t_ has a stronger influence on the loss. For each head and candidate rank _G_ , let _δt,l,h_<sup>_o_(</sup><sup>_G_)</sup><sup>_∈_R</sup><sup>_V_be the output reconstruction error from using a rank-</sup><sup>_G_</sup> sketch instead of the full state, and let _gt,l,h_ := _∇o_ state _t,l,h_<sup>_ℓ∈_R</sup><sup>_V_be the loss gradient, which measures</sup> how sensitive the model loss is to changes in _o_<sup>state</sup> _t,l,h_<sup>.We define</sup>

Fig. 5: Accuracy and verbosity versus state-access traffic reduction relative to Standard as detailed in Appendix D. ReplaySSM and SketchSSM use _W_ = 16. DSQ uses _{_ 8 _,_ 6 _,_ 4 _}_ -bit states; GHOST (Nano/Super/GLM) and DRRQR (Qwen) prune _{_ 50 _,_ 62.5 _,_ 75 _}_ % of the state. SketchSSM uses _G_ ¯ _∈{_ 8 _,_ 4 _,_ 2 _}_ for all four models. At _G_ ¯ = 8, which reduces state-access traffic by 9.4–10.7 _×_ , SketchSSM preserves average accuracy across the four benchmarks for all four models, whereas pruning and quantization degrade accuracy at smaller reductions. Verbosity is the mean generation length normalized to Standard. Raw accuracy results are provided in Appendix F.2.

$$
J_{l,h}(G) := \mathbb{E}_t \left[ \left( g_{t,l,h}^\top \delta_{t,l,h}^o(G) \right)^2 \right].
\tag{11}
$$

Our goal is to minimize the sum of these scores across state heads under a fixed mean sketch-rank budget, _G_<sup>¯</sup> . We solve this problem as a multiple-choice knapsack problem using a Lagrangian relaxation, as detailed in Appendix E. An offline calibration run computes all per-head candidate scores, which we reuse to generate allocations for different mean sketch-rank budgets _G_<sup>¯</sup> . Table 2 shows that our allocation improves accuracy over uniform allocation by 10.04 percentage points on average.

## 5 EVALUATION

**Evaluation Setup.** We evaluate four models spanning three linear-attention methods: Nemotron Nano 9B v2 and Nemotron 3 Super (Mamba-2), Qwen3.8 Flash-Next (GDN), and GLM 5.3 Flash (KDA), all with NVFP4 weights. We evaluate accuracy on MATH-500 (Lightman et al., 2023), AIME25 (Zhang & Math-AI, 2025), GPQA Diamond (Rein et al., 2024), and LiveCodeBench (Jain et al., 2024) against state quantization, state pruning, and full-state baselines with Standard execution and ReplaySSM (Liou & Dao, 2026). For Standard, ReplaySSM, and SketchSSM, we report pass@1 averaged over eight seeds for AIME25 and three seeds for the other benchmarks. SketchSSM is calibrated only on general-domain text from WikiText-2 (Merity et al., 2016), which is out of domain for every evaluated benchmark; no data from the evaluated benchmarks is used to calibrate the sketching matrices or to allocate sketch ranks. ReplaySSM represents buffered-update baselines such as KVBuffer (Zou & Zhong, 2026). For state quantization, we use Decoupled Scale Quantization (DSQ) from Q-Mamba (Tianqi et al., 2025), which dynamically computes separate scales along the two dimensions of the state. For state pruning, we use GHOST (Menezes & Kyrillidis, 2026) for Mamba-2- and KDA-based models and DRRQR (Nazari & Rusch, 2026) for GDN-based models. We integrate our optimized SketchSSM kernels into vLLM 0.30.0 (Kwon et al., 2023) and conduct all evaluations on vLLM. For speed evaluation, we measure linear-attention kernel latency on Mamba-2, GDN, and KDA, and measure end-to-end decode throughput on Nemotron 3 Super using a single NVIDIA B300 GPU. Detailed evaluation settings are provided in Appendix F.1.

### 5.1 ACCURACY

**Decode Benchmark Accuracy.** As shown in Fig. 5, at _G_<sup>¯</sup> = 8, which reduces state-access traffic by 9.4–10.7 _×_ , SketchSSM preserves the average accuracy of the FP32 full-state baseline (Standard) across four decode benchmarks for all four models. At _G_<sup>¯</sup> = 4 (11.8–12.8 _×_ ), average accuracy decreases by at most 2.4 percentage points relative to Standard, while _G_<sup>¯</sup> = 2 (13.6–14.2 _×_ ) reduces it by 2.8–7.5 points, illustrating the tradeoff between accuracy and state-access traffic. In contrast, at approximately 4 _×_ reductions, 8-bit state quantization and 75% state pruning reduce average accuracy by 1.6–30.6 and 74.1–87.6 points, respectively, relative to the full-state baseline. Appendix D defines the state-access traffic metric, including both reads and writes, and Appendix F.2 provides detailed results of accuracy evaluation.

**Recall Accuracy.** Table 1 reports recall on four RULER retrieval tasks at 16K context. At _G_<sup>¯</sup> _∈{_ 8 _,_ 4 _}_ , SketchSSM stays within 0.4 percentage points of Standard’s average recall on every model (97.92– 100%), whereas 75% state pruning reduces it to 43.05–76.70%. Because SketchSSM updates the full state exactly and approximates only its reads, read errors can propagate through activations but do not accumulate in the state through updates, so the state retains the information written from the long context; pruning, in contrast, removes state coordinates and the facts they hold. Appendix F.3 details the setup and per-task results.

Table 1: Average recall (%) on four RULER retrieval tasks at 16K context. Traffic is the state-access traffic reduction relative to Standard. State pruning uses GHOST, except DRRQR for Qwen3.8 Flash-Next. Per-task results are in Appendix F.3.

| Method | Setting | Traffic | Nemotron Nano | Nemotron Super | Qwen3.8 Flash-Next | GLM 5.3 Flash |
|---|---|---|---|---|---|---|
| **Standard** | **full-state** | **1.00×** | **98.29** | **100.00** | **100.00** | **99.40** |
| ReplaySSM | full-state | 1.88× | 98.25 | 100.00 | 100.00 | 99.46 |
| **SketchSSM** | **$\bar{G}$ = 8** | **9.4–10.7×** | **98.03** | **100.00** | **100.00** | **99.74** |
| SketchSSM | $\bar{G}$ = 4 | 11.8–12.8× | 97.92 | 100.00 | 100.00 | 99.70 |
| State pruning | 50% | 2.00× | 93.65 | 97.36 | 99.89 | 95.23 |
| State pruning | 62.5% | 2.67× | 82.40 | 83.26 | 98.59 | 91.14 |
| State pruning | 75% | 4.00× | 76.70 | 53.03 | 43.05 | 46.78 |

**Accuracy Ablation.** Table 2 shows the effects of basis calibration, state-dependent coefficients, and head-level rank allocation at the same mean sketch rank. First, calibrating Ω for state-weighted queries improves accuracy by 2.0–17.1 percentage points over a random orthogonal basis. Second, state-dependent coefficient maps improve accuracy by 5.1–34.6 points over an offline map. Finally, allocating ranks using both output error and loss sensitivity improves accuracy by 3.0–22.1 points over uniform allocation and yields higher average accuracy than using either criterion alone. Fig. 8 in Appendix E illustrates their variation across heads, motivating head-level allocation. Appendix G shows that preserving full-state updates while approximating reads substantially improves accuracy by preventing propagation of state-compression errors, with sketches further improving the accuracy–traffic tradeoff over other read representations.

Table 2: Ablation of internal design choices on Nemotron Nano 9B v2, covering sketch-basis calibration, state-dependent coefficients, and sketch-rank allocation, at _G_<sup>¯</sup> = 4. Pass@1 is averaged over eight seeds for AIME25 and three seeds for the other benchmarks.

| Ablation | Method | MATH-500 | AIME25 | GPQA-D | LCB | Average |
|---|---|---|---|---|---|---|
| Full method | SketchSSM | 96.73 | 70.42 | 58.25 | 62.33 | 71.93 |
| Sketch basis Ω | Random orthogonal | 94.73 (−2.00) | 53.33 (−17.08) | 53.54 (−4.71) | 53.23 (−9.10) | 63.71 (−8.22) |
| Coefficient vector $c_t$ | Offline coefficient map | 90.87 (−5.87) | 42.08 (−28.33) | 53.20 (−5.05) | 27.72 (−34.60) | 53.47 (−18.46) |
| Sketch-rank allocation | Uniform allocation | 93.13 (−3.60) | 48.33 (−22.08) | 55.22 (−3.03) | 50.90 (−11.43) | 61.90 (−10.04) |
|  | Error-only score | 94.13 (−2.60) | 59.17 (−11.25) | 57.58 (−0.67) | 54.39 (−7.94) | 66.32 (−5.61) |
|  | Gradient-only score | 90.53 (−6.20) | 35.83 (−34.58) | 51.68 (−6.57) | 44.76 (−17.57) | 55.70 (−16.23) |

Fig. 6: Linear-attention latency on one NVIDIA B300 with _W_ = 16 and batch sizes 128, 256, and 512. Rows show Nemotron 3 Super, Qwen3.8 Flash-Next, and GLM 5.3 Flash, with SketchSSM at _G_<sup>¯</sup> _∈{_ 8 _,_ 4 _}_ . (a) Non-flush-step latency, incurred at each of the _W −_ 1 steps between flush steps. (b) Flush-step latency, incurred once per window. Hatching indicates sketch and coefficient-map construction overhead at the flush step. (c) Total linear-attention speedup over Standard across the _W_ steps of a window.

### 5.2 SPEEDUPS

**Kernel Speedups.** We evaluate Mamba-2, GDN, and KDA kernels on one NVIDIA B300 with _W_ = 16 and batch sizes 128, 256, and 512 (Fig. 6). SketchSSM reduces non-flush latency by replacing full-state reads with sketch reads. Its fused flush kernel constructs the sketch and coefficient map while applying state updates, limiting the additional construction overhead. On Nemotron 3 Super at _G_<sup>¯</sup> _∈{_ 8 _,_ 4 _}_ , this construction adds 20.3–27.1% latency over the same flush kernel without it. Including all steps in the window, total linear-attention speedups over Standard reach 7.30 _×_ , 5.02 _×_ , and 5.24 _×_ at _G_<sup>¯</sup> = 8 (8.99 _×_ , 5.50 _×_ , and 5.90 _×_ at _G_<sup>¯</sup> = 4) for Nemotron 3 Super, Qwen3.8 Flash-Next, and GLM 5.3 Flash, respectively. ReplaySSM amortizes state updates but still reads the full state at every step, so at batch size 512 SketchSSM is 3.24 _×_ , 3.43 _×_ , and 3.69 _×_ faster than ReplaySSM at _G_<sup>¯</sup> = 8 (3.98 _×_ , 3.75 _×_ , and 4.16 _×_ at _G_<sup>¯</sup> = 4).

**End-to-End Decode Speedups.** With _G_<sup>¯</sup> = 8, SketchSSM improves maximum decode throughput by 2.77 _×_ at 2K and 2.33 _×_ at 8K (2.96 _×_ and 2.48 _×_ at _G_<sup>¯</sup> = 4) over the Standard full-state baseline. Fig. 7(a) shows throughput across batch sizes, up to each method’s capacity limit. These gains come from reducing recurrent computation, which accounts for much of the baseline’s decode time. At batch size 512 with _G_<sup>¯</sup> = 8, linear attention’s share of decode time falls from 68.5% to 22.3% at 2K and from 67.1% to 21.1% at 8K (Fig. 7(b)), so linear attention no longer dominates decode time.

Fig. 7: Decoding performance for Nemotron 3 Super on one NVIDIA B300, comparing Standard, ReplaySSM, and SketchSSM at _G_<sup>¯</sup> _∈{_ 8 _,_ 4 _}_ . (a) Decode throughput at 2K and 8K up to each method’s maximum batch, averaged over two 128-step runs; labels give the speedup over Standard at batch 512 and at each method’s maximum batch. (b) Decode latency breakdown at batch size 512.

## 6 CONCLUSION

We present SketchSSM, which preserves exact full-state updates while using compact sketches for output reconstruction. We construct the sketch at runtime from the current state using an offline-calibrated sketching matrix. Sketch ranks are also allocated offline based on each state head’s output error and its impact on model loss. Across four hybrid-attention models, SketchSSM at a mean sketch rank of 8 reduces state-access traffic by approximately 10 _×_ while matching the average accuracy of the FP32 full-state baseline. At this rank on one NVIDIA B300, it achieves 5.02–7.30 _×_ linear-attention speedups across Mamba-2, GDN, and KDA, yielding up to 2.77 _×_ higher maximum throughput over the full-state baseline.

## REFERENCES

- Simran Arora, Sabri Eyuboglu, Michael Zhang, Aman Timalsina, Silas Alberti, James Zou, Atri Rudra, and Christopher Re. Simple linear attention language models balance the recall-throughput tradeoff. In Ruslan Salakhutdinov, Zico Kolter, Katherine Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and Felix Berkenkamp (eds.), _Proceedings of the 41st International Conference on Machine Learning_ , volume 235 of _Proceedings of Machine Learning Research_ , pp. 1763–1840. PMLR, 21–27 Jul 2024. URL https://proceedings.mlr.press/v235/arora24a.html.

- Hung-Yueh Chiang, Chi-Chih Chang, Natalia Frumkin, Kai-Chiang Wu, Mohamed S. Abdelfattah, and Diana Marculescu. Quamba2: A robust and scalable post-training quantization framework for selective state space models. In Aarti Singh, Maryam Fazel, Daniel Hsu, Simon Lacoste-Julien, Felix Berkenkamp, Tegan Maharaj, Kiri Wagstaff, and Jerry Zhu (eds.), _Proceedings of the 42nd International Conference on Machine Learning_ , volume 267 of _Proceedings of Machine Learning Research_ , pp. 10411–10427. PMLR, 13–19 Jul 2025. URL https://proceedings.mlr.press/v267/chiang25a.html.

- Tri Dao and Albert Gu. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In Ruslan Salakhutdinov, Zico Kolter, Katherine Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and Felix Berkenkamp (eds.), _Proceedings of the 41st International Conference on Machine Learning_ , volume 235 of _Proceedings of Machine Learning Research_ , pp. 10041–10071. PMLR, 21–27 Jul 2024. URL https://proceedings.mlr.press/v235/dao24a.html.

- Carl Eckart and Gale Young. The approximation of one matrix by another of lower rank. _Psychometrika_ , 1(3):211–218, 1936. doi: 10.1007/BF02288367.

- GLM-5-Team. Glm-5: from vibe coding to agentic engineering, 2026. URL https://arxiv.org/abs/2602.15763.

- N. Halko, P. G. Martinsson, and J. A. Tropp. Finding structure with randomness: Probabilistic algorithms for constructing approximate matrix decompositions. _SIAM Review_ , 53(2):217–288, 2011. doi: 10.1137/090771806. URL https://doi.org/10.1137/090771806.

- Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Ginsburg. Ruler: What’s the real context size of your long-context language models?, 2024. URL https://arxiv.org/abs/2404.06654.

- Piotr Indyk, Ali Vakilian, and Yang Yuan. Learning-based low-rank approximations. In H. Wallach, H. Larochelle, A. Beygelzimer, F. d'Alché-Buc, E. Fox, and R. Garnett (eds.), _Advances in Neural Information Processing Systems_ , volume 32. Curran Associates, Inc., 2019. URL https://proceedings.neurips.cc/paper_files/paper/2019/file/1625abb8e458a79765c62009235e9d5b-Paper.pdf.

- Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. Livecodebench: Holistic and contamination free evaluation of large language models for code. _arXiv preprint arXiv:2403.07974_ , 2024.

- Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. Transformers are RNNs: Fast autoregressive transformers with linear attention. In Hal Daumé III and Aarti Singh (eds.), _Proceedings of the 37th International Conference on Machine Learning_ , volume 119 of _Proceedings of Machine Learning Research_ , pp. 5156–5165. PMLR, 13–18 Jul 2020. URL https://proceedings.mlr.press/v119/katharopoulos20a.html.

- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention. In _Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles_ , 2023.

- Edo Liberty. Simple and deterministic matrix sketching. In _Proceedings of the 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining_ , KDD ’13, pp. 581–588, New York, NY, USA, 2013. Association for Computing Machinery. ISBN 9781450321747. doi: 10.1145/2487575.2487623. URL https://doi.org/10.1145/2487575.2487623.

- Opher Lieber, Barak Lenz, Hofit Bata, Gal Cohen, Jhonathan Osin, Itay Dalmedigos, Erez Safahi, Shaked Meirom, Yonatan Belinkov, Shai Shalev-Shwartz, Omri Abend, Raz Alon, Tomer Asida, Amir Bergman, Roman Glozman, Michael Gokhman, Avashalom Manevich, Nir Ratner, Noam Rozen, Erez Shwartz, Mor Zusman, and Yoav Shoham. Jamba: A hybrid transformer-mamba language model, 2024. URL https://arxiv.org/abs/2403.19887.

- Hunter Lightman, Vineet Kosaraju, Yura Burda, Harri Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. Let’s verify step by step. _arXiv preprint arXiv:2305.20050_ , 2023.

- Ze-Wei Liou and Tri Dao. ReplaySSM: Cache SSM inputs, not state. Dao AI Lab Blog, June 2026. URL https://dao-lab.ai/blog/2026/replayssm/. Accessed: 2026-09-07.

- Michael Menezes and Anastasios Kyrillidis. GHOST: Grouped hidden-state output-aware selection and truncation. In _Proceedings of the International Conference on Machine Learning (ICML)_ , 2026.

- Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. Pointer sentinel mixture models, 2016.

- Philipp Nazari and T. Konstantin Rusch. The key to state reduction in linear attention: A rank-based perspective, 2026. URL https://arxiv.org/abs/2602.04852.

- Yuqi Pan, Yongqi An, Zheng Li, Yuhong Chou, Rui-Jie Zhu, Xiaohui Wang, Mingxuan Wang, Jinqiao Wang, and Guoqi Li. Scaling linear attention capacity with sparse state expansion. In _The Fourteenth International Conference on Learning Representations_ , 2026. URL https://openreview.net/forum?id=R6DrJ4tnGV.

- Zhen Qin, Songlin Yang, Weixuan Sun, Xuyang Shen, Dong Li, Weigao Sun, and Yiran Zhong. HGRN2: Gated linear RNNs with state expansion. In _First Conference on Language Modeling_ , 2024. URL https://openreview.net/forum?id=y6SqbJfCSk.

- Qwen Team. On the design of Qwen3.8-Next architecture: Evaluation, efficiency, and training stability. Technical report, Alibaba Group, August 2026a.

- Qwen Team. Qwen3.8-Flash-Next: A new architecture, towards ultimate cost-efficiency, August 2026b. URL https://qwen.ai/blog?id=qwen3.8-flash-next.

- David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. GPQA: A graduate-level google-proof q&a benchmark. In _First Conference on Language Modeling_ , 2024. URL https://openreview.net/forum?id=Ti67584b98.

- Utkarsh Saxena, Gobinda Saha, Sakshi Choudhary, and Kaushik Roy. Eigen attention: Attention in low-rank space for KV cache compression. In Yaser Al-Onaizan, Mohit Bansal, and YunNung Chen (eds.), _Findings of the Association for Computational Linguistics: EMNLP 2024_ , pp. 15332–15344, Miami, Florida, USA, November 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.findings-emnlp.899. URL https://aclanthology.org/2024.findings-emnlp.899/.

- Imanol Schlag, Kazuki Irie, and Jürgen Schmidhuber. Linear transformers are secretly fast weight programmers. In _Proc. Int. Conf. on Machine Learning (ICML)_ , Virtual only, July 2021.

- NVIDIA Team. Nemotron 3 super: Open, efficient mixture-of-experts hybrid mamba-transformer model for agentic reasoning, 2026. URL https://arxiv.org/abs/2604.12374.

- Chen Tianqi, Yuanteng Chen, Peisong Wang, Weixiang Xu, Zeyu Zhu, and Jian Cheng. Q-mamba: Towards more efficient mamba models via post-training quantization. In Wanxiang Che, Joyce Nabende, Ekaterina Shutova, and Mohammad Taher Pilehvar (eds.), _Findings of the Association for Computational Linguistics: ACL 2025_ , pp. 10594–10610, Vienna, Austria, July 2025. Association for Computational Linguistics. ISBN 979-8-89176-256-5. doi: 10.18653/v1/2025.findings-acl.551. URL https://aclanthology.org/2025.findings-acl.551/.

- Xin Wang, Yu Zheng, Zhongwei Wan, and Mi Zhang. SVD-LLM: Truncation-aware singular value decomposition for large language model compression. In _International Conference on Learning Representations (ICLR)_ , 2025. URL https://openreview.net/forum?id=LNYIUouhdt.

- David P. Woodruff. Sketching as a tool for numerical linear algebra. _Foundations and Trends in Theoretical Computer Science_ , 10(1-2):1–157, 10 2014. ISSN 1551-305X. doi: 10.1561/0400000060. URL https://doi.org/10.1561/0400000060.

- Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim. Gated linear attention transformers with hardware-efficient training. In Ruslan Salakhutdinov, Zico Kolter, Katherine Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and Felix Berkenkamp (eds.), _Proceedings of the 41st International Conference on Machine Learning_ , volume 235 of _Proceedings of Machine Learning Research_ , pp. 56501–56523. PMLR, 21–27 Jul 2024a. URL https://proceedings.mlr.press/v235/yang24ab.html.

- Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. Parallelizing linear transformers with the delta rule over sequence length. In A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang (eds.), _Advances in Neural Information Processing Systems_ , volume 37, pp. 115491–115522. Curran Associates, Inc., 2024b. doi: 10.52202/079017-3668. URL https://proceedings.neurips.cc/paper_files/paper/2024/file/d13a3eae72366e61dfdc7eea82eeb685-Paper-Conference.pdf.

- Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated delta networks: Improving mamba2 with delta rule. In _The Thirteenth International Conference on Learning Representations_ , 2025. URL https://openreview.net/forum?id=r8H7xhYPwz.

- Zhihang Yuan, Yuzhang Shang, Yue Song, Dawei Yang, Qiang Wu, Yan Yan, and Guangyu Sun. Asvd: Activation-aware singular value decomposition for compressing large language models, 2025. URL https://arxiv.org/abs/2312.05821.

- Tao Zhang, Jianchao Tan, Pingwei Sun, Yanqi Yu, Zixu Jiang, Yuchen Xie, Xunliang Cai, and Ziqian Zeng. Damp: Decay-aware mixed-precision recurrent-state quantization, 2026. URL https://arxiv.org/abs/2608.27513.

- Yifan Zhang and Team Math-AI. American invitational mathematics examination (aime) 2025, 2025.

- Yu Zhang, Zongyu Lin, Xingcheng Yao, Jiaxi Hu, Fanqing Meng, Chengyin Liu, Xin Men, Songlin Yang, Zhiyuan Li, Wentao Li, Enzhe Lu, Weizhou Liu, Yanru Chen, Weixin Xu, Longhui Yu, Yejie Wang, Yu Fan, Longguang Zhong, Enming Yuan, Dehao Zhang, Yizhi Zhang, Y. T. Liu, Haiming Wang, Shengjun Fang, Weiran He, Shaowei Liu, Yiwei Li, Jianlin Su, Jiezhong Qiu, Bo Pang, Junjie Yan, Zhejun Jiang, Weixiao Huang, Bohong Yin, Jiacheng You, Chu Wei, Zhengtao Wang, Chao Hong, Yutian Chen, Guanduo Chen, Yucheng Wang, Huabin Zheng, Feng Wang, Yibo Liu, Mengnan Dong, Zheng Zhang, Siyuan Pan, Wenhao Wu, Yuhao Wu, Longyu Guan, Jiawen Tao, Guohong Fu, Xinran Xu, Yuzhi Wang, Guokun Lai, Yuxin Wu, Xinyu Zhou, Zhilin Yang, and Yulun Du. Kimi linear: An expressive, efficient attention architecture, 2025.

- Longwei Zou and Lin Zhong. Kvbuffer: Io-aware serving for linear attention, 2026. URL https://arxiv.org/abs/2605.19049.

## A DERIVATION OF SKETCHSSM

SketchSSM solves two related approximation problems. First, it calibrates the shared sketching matrix Ω from many state–query samples. Second, for the current state and query, it computes the coefficient vector _ct_ used to combine the columns of the state sketch. We derive these two steps separately and then explain their efficient runtime implementation.

### A.1 DERIVATION OF THE OPTIMAL OFFLINE SKETCHING MATRIX (Ω)

We derive the PCA solution used in Equation 8. Recall that _E_ 0 _∈_ R<sup>_K×K_</sup> is the calibration-averaged state geometry, _q_ ˜ _t ∈_ R<sup>_K_</sup> , and Ω _∈_ R<sup>_K×G_</sup> . The goal is to choose the _G_ -dimensional column space of Ω that minimizes the offline reconstruction loss in Equation 8.

**Step 1: Convert the weighted error to an ordinary Euclidean error.** Define

$$
z_t := E_0^{1/2} \tilde{q}_t \in \mathbb{R}^K, \quad B := E_0^{1/2} \Omega \in \mathbb{R}^{K \times G}.
\tag{12}
$$

These are only changes of variables. In particular,

$$
\left\| E_0^{1/2} (\tilde{q}_t - \Omega c_t) \right\|_2^2 = \| z_t - B c_t \|_2^2.
\tag{13}
$$

Thus, for a fixed _B_ , the inner problem asks for the linear combination of its _G_ columns that is closest to _zt_ .

**Step 2: Solve for the best coefficient at one sample.** Expanding the squared distance gives

$$
\| z_t - B c \|_2^2 = (z_t - B c)^\top (z_t - B c) = z_t^\top z_t - 2 c^\top B^\top z_t + c^\top B^\top B c.
\tag{14}
$$

Differentiating with respect to _c_ and setting the derivative to zero produces the normal equation

$$
B^\top B c = B^\top z_t.
\tag{15}
$$

If _B_ has full column rank, _B_<sup>_⊤_</sup> _B_ is invertible, and hence

$$
c_{t,\mathrm{off}}^\star(B) = (B^\top B)^{-1} B^\top z_t.
\tag{16}
$$

The reconstructed vector is _Bc_<sup>_⋆_</sup> _t,_ off<sup>= Π</sup><sup>_Bzt_, where</sup>

$$
\Pi_B := B(B^\top B)^{-1} B^\top
\tag{17}
$$

is the orthogonal projector onto the column space of _B_ . Therefore, the minimum sample error is _∥_ ( _I −_ Π _B_ ) _zt∥_ 2<sup>2, the energy left outside that column space.If</sup><sup>_B_is rank deficient, the same statements</sup> hold with the Moore–Penrose pseudoinverse.

**Step 3: Average the projection error over calibration samples.** Let _Cz_ := E _D_ [ _ztzt_<sup>_⊤_]</sup><sup>_∈_R</sup><sup>_K×K_.</sup> Because Π _B_ is symmetric and idempotent, ( _I −_ Π _B_ )<sup>_⊤_</sup> ( _I −_ Π _B_ ) = _I −_ Π _B_ . We also use the scalar identity _x_<sup>_⊤_</sup> _Ax_ = tr( _Axx_<sup>_⊤_</sup> ). Applying these two facts one line at a time gives

$$
\begin{aligned}
L_G(\Omega) &= \mathbb{E}_{\mathcal{D}}\left[\|(I-\Pi_B) z_t\|_2^2\right] = \mathbb{E}_{\mathcal{D}}\left[z_t^\top (I-\Pi_B) z_t\right] \\
&= \mathbb{E}_{\mathcal{D}}\left[\mathrm{tr}((I-\Pi_B) z_t z_t^\top)\right] = \mathrm{tr}((I-\Pi_B) C_z) = \mathrm{tr}(C_z) - \mathrm{tr}(\Pi_B C_z).
\end{aligned}
\tag{18}
$$

**Step 4: Choose the best** _G_ **-dimensional subspace.** The total energy tr( _Cz_ ) does not depend on _B_ . Minimizing Equation 18 is therefore equivalent to maximizing the captured energy tr(Π _BCz_ ). Write the eigendecomposition as

$$
C_z = P \mathrm{Diag}(\lambda_1, \ldots, \lambda_K) P^\top, \quad \lambda_1 \ge \cdots \ge \lambda_K \ge 0.
\tag{19}
$$

The PCA variational principle states that a rank- _G_ projector captures the most energy by selecting the eigenvectors with the _G_ largest eigenvalues. To see this directly, let _Q_ = [ _q_ 1 _, . . . , qG_ ] be any orthonormal basis for the chosen subspace, so Π _B_ = _QQ_<sup>_⊤_</sup> . Then

$$
\mathrm{tr}(\Pi_B C_z) = \sum_{g=1}^G q_g^\top C_z q_g = \sum_{i=1}^K \lambda_i \underbrace{\sum_{g=1}^G (p_i^\top q_g)^2}_{w_i}.
\tag{20}
$$

The weights satisfy $0\leq w_{i}\leq 1$ and $\sum_{i}w_{i}=G$. Because the eigenvalues are sorted from largest to smallest, the weighted sum is maximized by assigning unit weight to the first $G$ eigenvectors. Let $P_{G}=[p_{1},\ldots,p_{G}]$ contain those eigenvectors. We can therefore choose $B^{\star}=P_{G}$, for which $\Pi_{B^{\star}}=P_{G}P_{G}^{\top}$.

**Step 5: Map the PCA basis back to** Ω **.** From the definition _B_ = _E_ 0<sup>1</sup><sup>_/_2</sup> Ω, the choice _B_<sup>_⋆_</sup> = _PG_ gives

$$
\Omega^\star = E_0^{-1/2} P_G, \quad c_{t,\mathrm{off}}^\star = P_G^\top z_t, \quad \min_\Omega L_G(\Omega) = \sum_{i=G+1}^K \lambda_i.
\tag{21}
$$

The final equality has a direct interpretation: PCA retains the first _G_ eigen-directions, so the minimum residual is the energy in the remaining _K − G_ directions. No centering is performed, which is why the main text calls this procedure uncentered PCA. The coefficient _c_<sup>_⋆_</sup> _t,_ off<sup>isusedonlyinsidethis</sup> offline calibration objective; inference uses the current-state coefficient derived in Appendix A.2.1. If _E_ 0 is singular, _E_ 0<sup>_−_1</sup><sup>_/_2</sup> denotes the Moore–Penrose pseudoinverse on the support of _E_ 0; directions in its null space do not contribute to the output error.

### A.2 DERIVATION OF THE COEFFICIENT VECTOR ( _ct_ )

### A.2.1 DERIVATION OF THE OPTIMAL COEFFICIENT VECTOR

We next derive the per-step coefficient used with the current state sketch. Within one window, _S_ 0 _∈_ R<sup>_K×V_</sup> and _U ∈_ R<sup>_V ×G_</sup> are fixed, whereas _q_ ˜ _t ∈_ R<sup>_K_</sup> changes at every step. The exact output _o_<sup>state</sup> _t_ = _S_ 0<sup>_⊤q_˜</sup><sup>_t∈_R</sup><sup>_V_is approximated by</sup><sup>_Uc_, a linear combination of the</sup><sup>_G_columns of</sup><sup>_U_.</sup>

**Step 1: Write and expand the least-squares problem.** For the current query, we solve

$$
c_t^\star := \arg\min_{c \in \mathbb{R}^G} \left\| o_t^{\mathrm{state}} - U c \right\|_2^2, \quad \| o_t^{\mathrm{state}} - U c \|_2^2 = {o_t^{\mathrm{state}}}^\top o_t^{\mathrm{state}} - 2 c^\top U^\top o_t^{\mathrm{state}} + c^\top U^\top U c.
\tag{22}
$$

**Step 2: Solve the normal equation.** Differentiating the second line with respect to _c_ gives

$$
2 U^\top (U c - o_t^{\mathrm{state}}) = 0 \implies U^\top U c = U^\top o_t^{\mathrm{state}}.
\tag{23}
$$

Substituting _o_<sup>state</sup> _t_ = _S_ 0<sup>_⊤q_˜</sup><sup>_t_and choosing the minimum-norm solution yields</sup>

$$
c_t^\star = (U^\top U)^\dagger U^\top S_0^\top \tilde{q}_t = C \tilde{q}_t, \quad C := (U^\top U)^\dagger U^\top S_0^\top \in \mathbb{R}^{G \times K}.
\tag{24}
$$

Here, _†_ denotes the Moore–Penrose pseudoinverse. The first factor ( _U_<sup>_⊤_</sup> _U_ )<sup>_†_</sup> _∈_ R<sup>_G×G_</sup> corrects for correlations among the sketch basis vectors, and _U_<sup>_⊤_</sup> _S_ 0<sup>_⊤∈_R</sup><sup>_G×K_measures how the full state maps a</sup> query into those basis vectors.

With the exact least-squares coefficient map, the reconstructed output is

$$
U c_t^\star = U (U^\top U)^\dagger U^\top S_0^\top \tilde{q}_t = \Pi_U o_t^{\mathrm{state}},
\tag{25}
$$

where Π _U_ is the orthogonal projector onto range( _U_ ) = range( _S_ 0<sup>_⊤_Ω).This has the range-projection</sup> form of Halko et al. (2011), with the calibrated Ω serving as the test matrix.

**Step 3: Reuse the query-independent factors.** Both _S_ 0 and _U_ remain fixed within a window, so _C_ is also fixed. SketchSSM constructs _C_ once at the flush step. Each non-flush step then needs only the matrix–vector product _c_<sup>_⋆_</sup> _t_<sup>=</sup><sup>_Cq_˜</sup><sup>_t_.The remaining question is how to evaluate this product without</sup> serially forming the effective query; Appendix C.2 describes that separate execution optimization.

### A.2.2 LOW-RANK-PLUS-DIAGONAL APPROXIMATION FOR THE COEFFICIENT MAP

Constructing the exact coefficient map _C_ = ( _U_<sup>_⊤_</sup> _U_ )<sup>_†_</sup> _U_<sup>_⊤_</sup> _S_ 0<sup>_⊤_ateveryflushrequiresformingand</sup> factoring _U_<sup>_⊤_</sup> _U_ and forming _U_<sup>_⊤_</sup> _S_ 0<sup>_⊤_, which costs</sup><sup>_O_(</sup><sup>_KV G_+</sup><sup>_V G_2 +</sup><sup>_G_3) arithmetic per head.This</sup> section derives the approximation used to reduce that flush-step cost.

**Step 1: Express the solve in basis-aligned coordinates.** For the derivation, we express the coefficient solve in coordinates aligned with the calibrated query subspace. This change of coordinates does not require storing or updating the recurrent state in the rotated basis. We use an orthonormal basis Ω for this subspace and complete it to an orthogonal matrix _R_<sup>_⊤_</sup> , where _R_<sup>_⊤_</sup> _R_ = _IK_ . Define

$$
S_0' := R S_0 \in \mathbb{R}^{K \times V}, \quad x_t := R \tilde{q}_t \in \mathbb{R}^K, \quad J := [e_1 \cdots e_G] \in \mathbb{R}^{K \times G}.
\tag{26}
$$

Here, _J_ selects the first _G_ basis-aligned coordinates, so Ω= _R_<sup>_⊤_</sup> _J_ and _U_ = _S_ 0<sup>_⊤R⊤J_=</sup><sup>_S_</sup> 0<sup>_′_</sup> _⊤J_ . This coordinate change preserves the output reconstruction error exactly. Define the normalized state metric

$$
\mu := \| S_0' \|_F^2 / K, \quad H := S_0' {S_0'}^\top / \mu \in \mathbb{R}^{K \times K},
\tag{27}
$$

where we set _µ_ = 1 for a zero state. The normalized output error is

$$
\left\| {S_0'}^\top (x_t - J c) \right\|_2^2 / \mu = (x_t - J c)^\top H (x_t - J c).
\tag{28}
$$

We add ridge regularization _λ∥c∥_ 2<sup>2with</sup><sup>_λ_= 0</sup><sup>_._003, defined for coefficients in this orthonormal basis.</sup> Expanding Equation 28, differentiating the regularized objective with respect to _c_ , and setting the result to zero gives

$$
0 = 2 J^\top H (J c - x_t) + 2 \lambda c, \quad (J^\top H J + \lambda I_G) c = J^\top H x_t, \quad c_{t,\lambda} = (J^\top H J + \lambda I_G)^{-1} J^\top H x_t.
\tag{29}
$$

The exact regularized solve therefore depends on the dense state metric _H_ . Constructing the required blocks of _H_ at every flush is the expensive operation that we approximate below.

**Step 2: Approximate the state metric.** Choose a small configurable pivot count _P_ and set _p_ := min( _G, P_ ). Let _Q ∈_ R<sup>_V ×p_</sup> be an orthonormal basis for the first _p_ columns of the current sketch _U_ = _S_ 0<sup>_′_</sup> _⊤J_ . The projector _QQ⊤_ keeps the part of the value space spanned by these pivot sketch vectors. Define

$$
L := S_0' Q / \sqrt{\mu} \in \mathbb{R}^{K \times p}.
\tag{30}
$$

Its product is

$$
L L^\top = S_0' Q Q^\top {S_0'}^\top / \mu,
\tag{31}
$$

so _LL_<sup>_⊤_</sup> retains the correlations in _H_ that pass through the selected _p_ -dimensional output subspace. A low-rank matrix alone can underestimate the energy of individual state coordinates. We preserve the remaining diagonal energy with

$$
d_i := \max\{H_{ii} - \|L_{i,:}\|_2^2, 0\}, \quad \hat{H} := L L^\top + \mathrm{Diag}(d).
\tag{32}
$$

Since $(LL^{\top})_{ii}=\|L_{i,:}\|_{2}^{2}$, this choice makes $\widehat{H}_{ii}=H_{ii}$ whenever the residual is nonnegative; the maximum with zero protects against numerical roundoff. Thus, $\widehat{H}$ keeps a small set of important cross-coordinate correlations and the per-coordinate energy left outside that set.

**Step 3: Substitute the approximation into the solve.** Let

$$
L_G := J^\top L \in \mathbb{R}^{G \times p}, \quad D_0 := \mathrm{Diag}(J^\top d), \quad D_G := D_0 + \lambda I_G.
\tag{33}
$$

Substituting $\widehat{H}$ for $H$ in the two sides of the normal equation gives

$$
J^\top \hat{H} J + \lambda I_G = L_G L_G^\top + D_G,
\tag{34}
$$

$$
J^\top \hat{H} x_t = L_G (L^\top x_t) + J^\top \mathrm{Diag}(d) x_t.
\tag{35}
$$

These equalities follow by distributing $J^{\top}$ and $J$ over $\widehat{H}=LL^{\top}+\operatorname{Diag}(d)$. They show explicitly that the approximation is applied to both the Gram matrix and the query-dependent right-hand side.

**Step 4: Replace the** _G × G_ **inverse with a** _p × p_ **inverse.** The approximate Gram matrix has the diagonal-plus-low-rank form _DG_ + _LGL_<sup>_⊤_</sup> _G_<sup>.The Woodbury identity gives</sup>

$$
(D_G + L_G L_G^\top)^{-1} = D_G^{-1} - D_G^{-1} L_G \left( I_p + L_G^\top D_G^{-1} L_G \right)^{-1} L_G^\top D_G^{-1}.
\tag{36}
$$

Only

$$
T_P := I_p + L_G^\top D_G^{-1} L_G \in \mathbb{R}^{p \times p}
\tag{37}
$$

requires a dense factorization. Because _p ≤ P_ is small, this replaces a dense _G × G_ solve with diagonal operations in _G_ and a dense _p × p_ solve.

**Step 5: Identify what is and is not approximated.** The flush prepares the factors above in $O(KVp+Vp^{2}+Gp^{2}+p^{3})$ arithmetic, without forming the exact $K\times G$ cross-product or factoring its $G\times G$ Gram matrix. The recurrent state and the sketch remain exact; only the state metric used to compute the coefficient vector is replaced by $\widehat{H}$.

**Flush-step latency.** Table 3 compares the exact regularized coefficient map with the _P_ = 4 approximation, using the same sketch bases and rank allocations. Both paths fuse coefficient construction into the state update, without an additional full-state read. By reducing the cross-product and Gram-system computation described above, _P_ = 4 reduces complete flush-step latency by 3.92–4.51 _×_ across Mamba-2, GDN, and KDA.

Table 3: Complete flush-step latency on one NVIDIA B300 at batch size 256 and _W_ = 16, with FP32 states and BF16 sketch/coefficient map. Kernel measurements use synthetic activations; one CUDA graph holds the flush step of all recurrent layers, and we report the median of five captures divided by the layer count. Exact solves the full regularized Gram system with the same _λ_ = 0.003 as _P_ = 4; speedup is Exact latency divided by _P_ = 4 latency.

| Model | $\bar{G}$ | Exact (µs) | _P_ = 4 (µs) | Speedup |
|---|---|---|---|---|
| Nemotron 3 Super | 8 | 2,076.21 | 460.31 | 4.51× |
| Qwen3.8 Flash-Next | 8 | 1,705.90 | 414.02 | 4.12× |
| GLM 5.3 Flash | 8 | 2,650.73 | 675.79 | 3.92× |

## B SKETCHSSM ALGORITHM

Algorithm 1 summarizes SketchSSM in Section 4 for one state head. The sketching matrix Ω is calibrated offline and fixed throughout inference. After initialization, each window contains _W −_ 1 non-flush steps that read _U_ and _C_ , followed by one flush step that reads _S_ 0 and applies the buffered updates from _B_ exactly. The flush step computes the output from the updated full state and constructs _U, C_ before writing the state back to HBM.

**Algorithm 1** SketchSSM calibration and inference.

- **Require:** Calibration distribution _D_ , mean rank budget _G_<sup>¯</sup> , window size _W_

- **Offline**

- 1: Calibrate Ω<sup>_⋆_</sup> using Equation 8

- 2: Allocate _Gl,h_ to each state head under _G_<sup>¯</sup> using Equation 49

- 3: Fix Ω to the first _Gl,h_ columns of Ω<sup>_⋆_</sup> for each head

- **Inference**

- 4: Initialize the full state _S_ 0 from prefill

- 5: Construct the initial _U, C_ from _S_ 0; initialize buffer _B ←_ ∅

- 6: **while** decoding continues **do**

  - **Non-flush steps:** _W −_ 1 **times per window**

  - 7: **for** _t_ = 1 _, . . . , W −_ 1 **do**

  - 8: Append the current update inputs to _B_

  - 9: Compute _q_ ˜ _t_ and _o_<sup>buffer</sup> _t_ exactly from _B_ using Equation 4

  - 10: Read _U, C_ from HBM

  - 11: _ot ← UCq_ ˜ _t_ + _o_<sup>buffer</sup> _t_

  - 12: Emit _ot_ ; terminate if decoding is complete

  - 13: **end for**

  - **Flush step: once per window,** _t_ = _W_

  - 14: Append the current update inputs to _B_

  - 15: Read the full state _S_ 0 from HBM

  - 16: Update _S_ 0 exactly using all buffered inputs from _B_

  - 17: _ot ← S_ 0<sup>_⊤qt_</sup>

  - 18: Construct the sketch _U ← S_ 0<sup>_⊤_Ω</sup>

  - 19: Construct the coefficient map _C_ from _S_ 0 via Equation 9 and Appendix A.2.2

  - 20: Write _S_ 0 _, U, C_ to HBM

  - 21: Clear _B_ ; emit _ot_

- 22: **end while**

## C WY-BASED EFFECTIVE-QUERY AND COEFFICIENT COMPUTATION

We adapt the WY representation used in chunkwise delta-rule computation (Yang et al., 2024b) to the decay-and-erase transitions in Equation 3. We first derive an exact effective-query evaluation without a sketch or coefficient map, then describe its implementation in coefficient space.

### C.1 PARALLEL EFFECTIVE-QUERY EVALUATION

Within a window indexed by _t_ = 1 _, . . . , W_ , the effective query is

$$
\tilde{q}_t = M_{1:t}^\top q_t, \quad M_{1:t} = M_t \cdots M_1.
\tag{38}
$$

Applying each transposed transition to the query separately creates a serial dependency chain. A WY-style factorization replaces this chain with a sum of contributions from buffered tokens.

**Factor the transition product.** For GDN and KDA,

$$
M_s = (I - \beta_s k_s k_s^\top) D_s = D_s - \beta_s k_s (k_s^\top D_s),
\tag{39}
$$

where _Ds_ is diagonal, including scalar decay as a special case. Let _d_ [ _t_ ] = diag( _Dt · · · D_ 1) and

$$
\ell_s(t) := (D_t \cdots D_{s+1}) k_s,
\tag{40}
$$

with an empty matrix product equal to the identity. The ordered product has the exact form

$$
M_{1:t} = \mathrm{Diag}(d[t]) - \sum_{s=1}^t \ell_s(t) \pi_s^\top,
\tag{41}
$$

where the erase factors satisfy

$$
\pi_s = \beta_s \left( d[s] \odot k_s - \sum_{j=1}^{s-1} \langle \ell_j(s), k_s \rangle \pi_j \right) \in \mathbb{R}^K.
\tag{42}
$$

To verify this form, the base case is _π_ 1 = _β_ 1( _d_ [1] _⊙ k_ 1). At step _s_ , multiplication by _Ds_ updates each existing left factor to _ℓj_ ( _s_ ). Multiplication by _I − βsksks_<sup>_⊤_then adds</sup><sup>_−ksπ_</sup> _s_<sup>_⊤_, with</sup><sup>_πs_given above.</sup> Thus the recurrence retains all cross terms between erase operations.

**Apply the product to the query.** Transposing Equation 41 gives

$$
\tilde{q}_t = d[t] \odot q_t - \sum_{s=1}^t \pi_s \langle \ell_s(t), q_t \rangle.
\tag{43}
$$

Once the factors have been maintained as tokens arrive, their contributions to the current query can be accumulated in parallel over buffer slots. This evaluation is exact and requires no read of _S_ 0; it does not remove the causal dependence between arriving tokens. For Mamba-2, the erase terms are absent and the effective query reduces to _d_ [ _t_ ] _⊙ qt_ .

### C.2 COEFFICIENT COMPUTATION WITH PROJECTED FACTORS

We need _Cq_ ˜ _t_ , not _q_ ˜ _t_ itself. Applying _C_ to Equation 43 and defining _fs_ := _Cπs ∈_ R<sup>_G_</sup> gives

$$
c_t^\star = C (d[t] \odot q_t) - \sum_{s=1}^t f_s \langle \ell_s(t), q_t \rangle.
\tag{44}
$$

Applying _C_ to the recurrence for _πs_ likewise gives

$$
f_s = \beta_s \left[ C(d[s] \odot k_s) - \sum_{j=1}^{s-1} f_j \langle \ell_j(s), k_s \rangle \right].
\tag{45}
$$

For a fixed coefficient map, these identities compute _Cq_ ˜ _t_ exactly; projecting the factors introduces no additional approximation. Thus, once slot _s_ is appended, later steps need only its _G_ -dimensional _fs_ , rather than its _K_ -dimensional _πs_ .

**Reusing buffered keys.** Because the _Ds_ matrices are diagonal, _ℓs_ ( _t_ ) = ( _d_ [ _t_ ] _⊘ d_ [ _s_ ]) _⊙ ks_ . Hence, for any _y ∈_ R<sup>_K_</sup> ,

$$
\langle \ell_s(t), y \rangle = \langle k_s \oslash d[s], d[t] \odot y \rangle.
\tag{46}
$$

The kernel can compute the required scalar from the stored ring key and the cumulative diagonal, so no additional _K_ -vector is needed per slot. Both sums in Equations 44 and 45 are parallel reductions over ring slots. In addition to the buffered inputs, this calculation uses the coefficient map _C ∈_ R<sup>_G×K_</sup> plus one _fs ∈_ R<sup>_G_</sup> per slot for erasing transitions. Mamba-2 has no erase, so the _fs_ vectors and the two sums disappear. None of these transformations changes the raw ring transitions used for the exact full-state update at a flush.

## D STATE MEMORY TRAFFIC REDUCTION

Table 4 compares amortized state-memory traffic, including state-read and state-write accesses, in bytes per state head per decode step. Standard reads and writes the full FP32 _K × V_ state at every step, giving a reference cost of 8 _KV_ bytes. Let _D_ := 4 _KV_ denote the full-state size, and let _C_ rate be the effective state compression ratio, including auxiliary metadata such as quantization scales.

**State Write.** Standard writes _D_ bytes per step. Quantization and pruning reduce this cost to _D/C_ rate, as they update the compressed state at every step. ReplaySSM and SketchSSM instead buffer updates and write the full FP32 state once every _W_ steps. Their state-write traffic is zero at non-flush steps and _D_ bytes at flush steps, averaging _D/W_ bytes per step.

**State Read.** Standard and ReplaySSM read _D_ bytes per step, while quantization and pruning read _D/C_ rate bytes. SketchSSM stores the sketch _U_ and coefficient map _C_ in BF16, so reading both at a non-flush step costs 2 _G_ ( _V_ + _K_ ) bytes. For GDN and KDA, the BF16 projected erase vectors (Appendix C.2) add 2 _GW_ bytes. The total non-flush read cost is therefore _TG_ := 2 _G_ ( _V_ + _K_ + _eW_ ), with _e_ = 0 for Mamba-2 and _e_ = 1 for GDN and KDA. Each flush reads the full FP32 state to apply the buffered updates and refresh these representations. Thus, SketchSSM’s average read cost is _BG_ := (( _W −_ 1) _TG_ + _D_ ) _/W_ .

Table 4: Average state-memory traffic per state head per decode step, including reads and writes, and reduction relative to Standard. _D_ = 4 _KV_ , _BG_ = (( _W −_ 1) _TG_ + _D_ ) _/W_ , and _TG_ = 2 _G_ ( _V_ + _K_ + _eW_ ). Full states use FP32; sketches, coefficient maps, projected erase vectors, and the state copies that dense-fallback heads read at non-flush steps use BF16.

| Method | Read | Write | Total | Reduction |
|---|---|---|---|---|
| Standard | $D$ | $D$ | $2D$ | $1$ |
| ReplaySSM | $D$ | $D/W$ | $D + D/W$ | $\frac{2W}{W+1}$ |
| Quant./Pruning | $D/C_{\mathrm{rate}}$ | $D/C_{\mathrm{rate}}$ | $2D/C_{\mathrm{rate}}$ | $C_{\mathrm{rate}}$ |
| SketchSSM | $B_G$ | $D/W$ | $B_G + D/W$ | $\frac{2D}{B_G + D/W}$ |

For a sketched head, the state-memory traffic reduction is

$$
R_G = \frac{8KV}{(W-1)T_G/W + 8KV/W}.
\tag{47}
$$

For head-dependent ranks, we sum the byte costs across heads before taking the ratio. A dense-fallback head keeps a BF16 copy of its state, refreshed at each flush, and reads this copy ( _D/_ 2 bytes) at non-flush steps instead of a sketch; its average read cost is (( _W −_ 1) _D/_ 2 + _D_ ) _/W_ , and it writes _D/W_ bytes on average like other heads. At _W_ = 16, ReplaySSM reduces this traffic by 32 _/_ 17 _≈_ 1.88 _×_ . Quantization and pruning retain their compression ratios because both reads and writes shrink proportionally. This metric excludes the much smaller ring-buffer traffic and the writes of the sketch and coefficient map; these costs are reflected in the measured speedups.

## E OFFLINE SKETCH-RANK ALLOCATION

For each state head, we use the first _G_ columns of the offline basis from Section 4.1 to form a rank- _G_ sketch. We keep the basis fixed and compare candidate ranks by their state-read reconstruction errors and the loss sensitivity of those errors.

**Head-level calibration.** For head _j_ = ( _l, h_ ), let _G_ max be the largest candidate rank and _Uj,G_ max _∈_ R<sup>_V ×G_max</sup> its state sketch in one calibration window. A thin QR factorization _Uj,G_ max = _QjRj_ evaluates all prefix residuals without solving a separate least-squares problem for every rank:

$$
\left\| \delta_{t,j}^o(G) \right\|_2^2 = \left\| o_{t,j}^{\mathrm{state}} \right\|_2^2 - \left\| Q_{j,1:G}^\top o_{t,j}^{\mathrm{state}} \right\|_2^2.
\tag{48}
$$

On the same token, we record _gt,j_ = _∇o_ state _t,j_<sup>_ℓ_andaccumulatethepairedscore</sup><sup>_Jj_(</sup><sup>_G_)from</sup> Equation 11. This measures whether the discarded output is aligned with a loss-sensitive direction, rather than multiplying independently averaged error and gradient statistics. We also retain _εj_ ( _G_ ) = E _t_ [ _∥δt,j_<sup>_o_(</sup><sup>_G_)</sup><sup>_∥_</sup> 2<sup>2]forthegradient-freeablation.Basisfittingandallocationusedisjoint</sup> calibration examples.

The score is a separable first-order surrogate: it preserves the sample-wise gradient–residual interaction within each head but omits cross-head terms in $(\sum_{j}g_{t,j}^{\top}\delta^{o}_{t,j})^{2}$. Its advantage is that the resulting per-head curves can be optimized offline under an exact traffic budget.

**Budgeted optimization.** Let _τ_ sk := 2( _V_ + _K_ + _eW_ ) be the read traffic in bytes contributed by one unit of sketch rank with BF16 storage. A dense-fallback head instead reads the BF16 copy of its state at non-flush steps, which costs 2 _KV_ bytes. The largest admissible rank that is no more expensive than this dense read is

$$
G^\star := \min\left\{ K, \frac{2KV}{\tau_{\mathrm{sk}}} \right\}.
$$

Each head chooses either a prefix rank in _{_ 1 _, . . . , G_<sup>_⋆_</sup> _}_ or the dense fallback:

$$
\begin{aligned}
\mathcal{A} &:= \{1, \ldots, G^\star, \mathrm{full}\}, \quad \tau(G) := G \tau_{\mathrm{sk}}, \quad \tau(\mathrm{full}) := 2KV, \quad J_j(\mathrm{full}) := 0, \\
\min_{\{a_j \in \mathcal{A}\}} & \sum_j J_j(a_j) \quad \text{s.t.} \quad \sum_j \tau(a_j) \le B, \quad B := N \bar{G} \tau_{\mathrm{sk}},
\end{aligned}
\tag{49}
$$

where _N_ is the number of state heads and _G_<sup>¯</sup> is the mean sketch-rank budget. The flush read cost is identical for every action and therefore does not affect this optimization.

The measured rank curves need not have diminishing returns, so a sequential greedy rule is not guaranteed to minimize Equation 49. We instead introduce a traffic price _µ ≥_ 0. For any price,

$$
D(\mu) := \sum_j \min_{a \in \mathcal{A}} \{J_j(a) + \mu \tau(a)\} - \mu B
\tag{50}
$$

is a lower bound on the budgeted optimum. The price makes the choices independent across heads: each head selects its lowest penalized score, and bisection adjusts _µ_ until their total traffic reaches the budget. We retain the best feasible table encountered and spend any remaining discrete slack through improving single-head substitutions.

If the returned feasible table has objective _P_ , then ( _P − D_ ( _µ_ )) _/P_ certifies its relative gap from the optimum of the measured separable objective. This optimization runs only during offline calibration; inference stores and applies the resulting fixed rank table.

**Allocated ranks.** Figs. 8 and 9 show the head-level allocation for all four models at _G_<sup>¯</sup> = 8 and _G_ ¯ = 4. Loss sensitivity and state-read error vary widely across layers and heads, and the allocation assigns larger ranks to heads where both are high.

Fig. 8: Head-level rank allocation at _G_<sup>¯</sup> = 8 for each model (rows). (a) Loss sensitivity _sl,h_ = E _t_ [ _∥gt,_ ( _l,h_ ) _∥_ 2<sup>2] of head</sup><sup>_h_in layer</sup><sup>_l_.(b) Rank-8 state-read error</sup><sup>_εl,h_(8).(c) Allocated rank</sup><sup>_Gl,h_; heads</sup> that retain the dense state are shown at the maximum color intensity. Nemotron Nano: ranks 1–41, 108 dense heads of 3,456 (9.94 _×_ traffic reduction); Nemotron Super: 1–41, 159 of 5,120 (9.39 _×_ ); Qwen3.8 Flash-Next: 1–47, 1 of 1,728 (10.68 _×_ ); GLM 5.3 Flash: 1–44, 3 of 2,176 (10.68 _×_ ). Sensitivity and error are normalized by their mean over heads.

Fig. 9: Head-level rank allocation at _G_<sup>¯</sup> = 4, as in Fig. 8. (b) shows the rank-4 state-read error _εl,h_ (4). Nemotron Nano: ranks 1–39, 12 dense heads of 3,456 (12.26 _×_ traffic reduction); Nemotron Super: 1–38, 5 of 5,120 (11.84 _×_ ); Qwen3.8 Flash-Next: 1–46, no dense heads (12.81 _×_ ); GLM 5.3 Flash: 1–44, no dense heads (12.81 _×_ ).

## F EVALUATION DETAILS

### F.1 DETAILED EVALUATION SETUP

**Offline calibration.** All calibration uses only general-domain text from WikiText-2 (wikitext-2-raw-v1) (Merity et al., 2016), tokenized with each model’s tokenizer. This corpus is out of domain for all evaluated tasks (competition mathematics, graduate-level science questions, code generation, and the RULER retrieval tasks), and the same calibration is used for every benchmark without any benchmark data. For basis calibration, we feed 520 prompts of 512 tokens from the training split and let each model greedily generate 256 further tokens. Over the generated tokens (excluding the first window), we collect window-boundary states and effective queries with _W_ = 16 and estimate the state-weighted query statistics described in Appendix A.1 to construct the sketching matrix. For rank allocation, we use 64 sequences of 256 tokens from the validation split and score the 8,192 token positions that follow a 128-token warmup. We compute gradients of the mean next-token cross-entropy loss and pair each head’s output gradient with its reconstruction residual to score candidate ranks (Appendix E). These scores use ideal least-squares reconstruction, while inference uses the coefficient approximation in Appendix A.2.2. Calibration leaves model weights unchanged, and the resulting sketching matrices and rank allocations remain fixed during inference. We release the calibrated sketching matrices and the rank-allocation scores of all four models on Hugging Face<sup>1</sup> ; the rank table for a given mean budget _G_<sup>¯</sup> is computed from these scores when the model is loaded.

**Accuracy evaluation setup.** SketchSSM settings are mean sketch-rank budgets _G_<sup>¯</sup> . The coefficient approximation uses _P_ = 4 pivots for all four models. SketchSSM maintains the full recurrent state in FP32 and stores both the sketch _U_ and the coefficient map _C_ in BF16. The coefficient solve uses a ridge of _λ_ = 0.003. ReplaySSM and SketchSSM use a window size of _W_ = 16. Standard, ReplaySSM, and SketchSSM are all evaluated on vLLM 0.30.0 with our SketchSSM integration, on one NVIDIA B300 GPU. For the ReplaySSM baseline, we use the official implementation integrated into vLLM for Mamba-2-based models, and for GDN-based models we port the authors’ ReplaySSM implementation<sup>2</sup> to vLLM 0.30.0. As no official implementation is available for KDA, we implement the same window replay for the KDA-based model. We report full-state results for both Standard execution (without ReplaySSM) and ReplaySSM. For Standard, ReplaySSM, and SketchSSM, we sample with each model’s recommended settings (temperature 0.6 and top- _p_ 0.95 for Nemotron Nano; temperature 1.0 and top- _p_ 0.95 for the other models), using a fixed sampling seed per request, and report pass@1 averaged over eight seeds (0–7) for AIME25 and three seeds (0–2) for the other benchmarks. The state-quantization and state-pruning baselines were evaluated earlier on vLLM 0.27.0 (Mamba-2 models) and vLLM 0.28.1 (GDN and KDA models). We evaluate MATH-500 (500 problems), AIME25 (30), GPQA Diamond (198), and LiveCodeBench (315, split v5_2407_2412). Generation caps are 32 _,_ 768 tokens for Nemotron Nano and 65 _,_ 536 for Nemotron 3 Super, Qwen3.8 Flash-Next, and GLM 5.3 Flash.

**Speed evaluation setup.** We measure kernel latency on one NVIDIA B300 with _W_ = 16 and batch sizes 128, 256, and 512 (Fig. 6). The sketch-rank budgets are _G_<sup>¯</sup> _∈{_ 8 _,_ 4 _}_ for all three models. The measurement runs the recurrent kernels only, with every recurrent layer (40, 36, and 34 for Super, Qwen, and GLM) holding its own state, buffers, and calibrated sketch. One CUDA graph holds one decode step of all layers; we report the median of five captures divided by the layer count. A non-flush step launches no flush kernel. The Standard Mamba-2 baseline uses a launch configuration of vLLM’s selective_state_update tuned for B300, as vLLM ships none for this GPU. ReplaySSM uses vLLM’s implementation for Mamba-2 and the authors’ implementation ported to vLLM 0.30.0 for GDN. Because no official ReplaySSM implementation is available for KDA, we implement the KDA ReplaySSM baseline ourselves, running its window bookkeeping once per step for all layers. Flush overhead is measured against the same SketchSSM flush kernel with sketch and coefficient-map construction disabled. For Nemotron Super, we also measure decode throughput at 2K and 8K input lengths, up to each method’s maximum batch size (Fig. 7). Each run releases a cohort of _B_ prompts of _C_ tokens into decode together and runs 128 decode steps; we report the mean model-forward GPU time over steps 16–111, averaged over two runs, with every method on vLLM’s Model Runner V2 and one shared FlashInfer autotuning result. The latency breakdown comes from one profiled cohort at batch size 512.

> 1https://huggingface.co/SketchSSM

> 2https://github.com/Johnny-Liou/ReplaySSM

### F.2 ACCURACY RESULTS ON DECODE BENCHMARKS

Tables 5–8 report the data plotted in Fig. 5. Accuracy is in percent, and verbosity is the mean number of generated tokens normalized by each model’s baseline. The traffic column includes flush traffic and DSQ’s dynamic scale-factor loads.

**Verbosity.** We measure normalized verbosity as the mean generated-token count relative to Standard for each benchmark, averaged across the four benchmarks. At _G_<sup>¯</sup> = 8 (9.4–10.7 _×_ traffic reduction), normalized verbosity is 1.04, 0.95, 1.00, and 0.86 for Nemotron Nano, Nemotron Super, Qwen3.8 Flash-Next, and GLM 5.3 Flash, respectively. It is 1.11, 0.98, 1.15, and 0.87 at _G_<sup>¯</sup> = 4 (11.8–12.8 _×_ ), and rises to 1.21, 1.03, 1.58, and 1.06 at _G_<sup>¯</sup> = 2 (13.6–14.2 _×_ ). These results illustrate a tradeoff between state-access traffic reduction and generated response length.

Table 5: Nemotron Nano 9B v2: numerical results underlying Fig. 5. ReplaySSM is additionally reported. Accuracies are in percent; token counts are mean generated tokens. Standard, ReplaySSM, and SketchSSM report pass@1 averaged over eight seeds for AIME25 and three seeds for the other benchmarks; subscripts are the standard deviation across seeds (for Average, the per-benchmark deviations combined as $\sqrt{\sum_b \sigma_b^2 / 4}$). GHOST and DSQ are single runs. Traffic is state-read plus state-write traffic reduction relative to Standard. Average is the unweighted mean accuracy across the four benchmarks.

| Method | Setting | Traffic | MATH-500 Acc. | MATH-500 Tokens | AIME25 Acc. | AIME25 Tokens | GPQA-D Acc. | GPQA-D Tokens | LiveCodeBench Acc. | LiveCodeBench Tokens | Average Acc. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Standard** | **full-state** | **1.00×** | 97.33±0.42 | 5,257 | 71.67±3.56 | 18,868 | 59.43±1.17 | 13,499 | 68.99±1.20 | 14,073 | **74.36±0.99** |
| ReplaySSM | full-state | 1.88× | 97.33±0.61 | 5,142 | 73.75±5.18 | 18,344 | 60.10±1.01 | 13,288 | 69.42±2.40 | 14,174 | 75.15±1.46 |
| **SketchSSM** | **$\bar{G}$ = 8** | **9.94×** | 97.07±0.58 | 5,548 | 71.67±3.09 | 19,341 | 60.77±0.77 | 13,969 | 68.15±1.63 | 14,915 | **74.41±0.91** |
| SketchSSM | $\bar{G}$ = 4 | 12.26× | 96.73±0.31 | 5,801 | 70.42±5.18 | 20,336 | 58.25±0.58 | 14,257 | 62.33±1.50 | 16,705 | 71.93±1.36 |
| SketchSSM | $\bar{G}$ = 2 | 13.88× | 94.87±0.64 | 6,510 | 60.83±4.27 | 21,692 | 59.60±1.01 | 14,673 | 57.67±1.81 | 18,963 | 68.24±1.20 |
| **GHOST** | **50%** | **2.00×** | 66.00 | 11,156 | 12.50 | 26,059 | 22.70 | 18,283 | 23.50 | 24,053 | **31.18** |
| GHOST | 62.5% | 2.67× | 51.00 | 14,995 | 2.50 | 30,924 | 13.60 | 22,710 | 14.60 | 26,609 | 20.43 |
| GHOST | 75% | 4.00× | 1.00 | 27,447 | 0.00 | 28,530 | 0.00 | 25,613 | 0.00 | 31,098 | 0.25 |
| **DSQ** | **8-bit** | **3.84×** | 85.40 | 9,585 | 17.50 | 30,167 | 40.90 | 21,377 | 31.40 | 24,748 | **43.80** |
| DSQ | 6-bit | 5.06× | 70.60 | 15,208 | 8.30 | 31,599 | 27.80 | 24,186 | 12.70 | 28,807 | 29.85 |
| DSQ | 4-bit | 7.40× | 9.40 | 29,462 | 0.00 | 32,102 | 0.00 | 32,185 | 5.40 | 30,798 | 3.70 |

Table 6: Nemotron 3 Super 120B-A12B: numerical results underlying Fig. 5. ReplaySSM is additionally reported. Accuracies are in percent; token counts are mean generated tokens. Standard, ReplaySSM, and SketchSSM report pass@1 averaged over eight seeds for AIME25 and three seeds for the other benchmarks; subscripts are the standard deviation across seeds (for Average, the per-benchmark deviations combined as $\sqrt{\sum_b \sigma_b^2 / 4}$). GHOST and DSQ are single runs. Traffic is state-read plus state-write traffic reduction relative to Standard. Average is the unweighted mean accuracy across the four benchmarks.

| Method | Setting | Traffic | MATH-500 Acc. | MATH-500 Tokens | AIME25 Acc. | AIME25 Tokens | GPQA-D Acc. | GPQA-D Tokens | LiveCodeBench Acc. | LiveCodeBench Tokens | Average Acc. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Standard** | **full-state** | **1.00×** | 98.27±0.46 | 3,439 | 82.50±2.95 | 22,635 | 77.27±0.87 | 18,868 | 80.21±0.80 | 19,445 | **84.56±0.80** |
| ReplaySSM | full-state | 1.88× | 98.27±0.23 | 3,309 | 84.17±4.96 | 23,683 | 76.09±1.05 | 18,650 | 79.47±2.11 | 19,572 | 84.50±1.37 |
| **SketchSSM** | **$\bar{G}$ = 8** | **9.39×** | 98.40±0.35 | 3,148 | 82.08±3.96 | 23,456 | 77.44±2.49 | 17,142 | 80.74±0.80 | 18,249 | **84.67±1.19** |
| SketchSSM | $\bar{G}$ = 4 | 11.84× | 98.20±0.53 | 3,512 | 85.00±2.52 | 23,134 | 78.45±0.29 | 17,578 | 76.08±2.25 | 18,634 | 84.43±0.86 |
| SketchSSM | $\bar{G}$ = 2 | 13.61× | 97.87±0.42 | 4,111 | 80.83±2.36 | 25,879 | 75.42±0.77 | 15,677 | 72.91±1.75 | 18,807 | 81.76±0.77 |
| **GHOST** | **50%** | **2.00×** | 93.80 | 7,904 | 49.60 | 43,232 | 60.10 | 17,834 | 54.30 | 23,895 | **64.45** |
| GHOST | 62.5% | 2.67× | 72.20 | 21,121 | 11.70 | 60,528 | 48.00 | 26,047 | 26.30 | 31,228 | 39.55 |
| GHOST | 75% | 4.00× | 26.40 | 45,937 | 0.00 | 63,443 | 5.60 | 56,059 | 3.20 | 59,983 | 8.80 |
| **DSQ** | **8-bit** | **3.82×** | 96.60 | 5,075 | 62.50 | 33,506 | 67.20 | 22,668 | 69.80 | 24,807 | **74.03** |
| DSQ | 6-bit | 5.02× | 93.40 | 7,431 | 52.50 | 39,523 | 62.60 | 25,577 | 57.10 | 32,716 | 66.40 |
| DSQ | 4-bit | 7.31× | 68.80 | 21,032 | 5.80 | 60,756 | 33.30 | 42,752 | 17.80 | 51,194 | 31.42 |

Table 7: Qwen3.8 Flash-Next: numerical results underlying Fig. 5. ReplaySSM is additionally reported. Accuracies are in percent; token counts are mean generated tokens. Standard, ReplaySSM, and SketchSSM report pass@1 averaged over eight seeds for AIME25 and three seeds for the other benchmarks; subscripts are the standard deviation across seeds (for Average, the per-benchmark deviations combined as $\sqrt{\sum_b \sigma_b^2 / 4}$). DRRQR and DSQ are single runs. Traffic is state-read plus state-write traffic reduction relative to Standard. Average is the unweighted mean accuracy across the four benchmarks.

| Method | Setting | Traffic | MATH-500 Acc. | MATH-500 Tokens | AIME25 Acc. | AIME25 Tokens | GPQA-D Acc. | GPQA-D Tokens | LiveCodeBench Acc. | LiveCodeBench Tokens | Average Acc. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Standard** | **full-state** | **1.00×** | 99.07±0.23 | 1,434 | 94.17±1.54 | 19,455 | 87.88±1.82 | 14,736 | 81.48±0.92 | 22,039 | **90.65±0.64** |
| ReplaySSM | full-state | 1.88× | 99.07±0.12 | 1,456 | 94.17±2.36 | 19,714 | 91.25±0.77 | 14,921 | 79.58±2.16 | 21,819 | 91.01±0.82 |
| **SketchSSM** | **$\bar{G}$ = 8** | **10.68×** | 99.00±0.20 | 1,474 | 94.58±2.48 | 19,560 | 89.90±0.87 | 14,232 | 79.05±1.38 | 21,665 | **90.63±0.74** |
| SketchSSM | $\bar{G}$ = 4 | 12.81× | 99.07±0.31 | 1,786 | 89.17±2.95 | 22,457 | 88.89±1.52 | 15,947 | 77.25±0.18 | 25,061 | 88.59±0.83 |
| SketchSSM | $\bar{G}$ = 2 | 14.23× | 98.47±0.58 | 2,819 | 85.00±5.63 | 29,609 | 82.66±1.05 | 21,334 | 66.46±0.97 | 30,263 | 83.15±1.46 |
| **DRRQR** | **50%** | **2.00×** | 95.00 | 2,008 | 89.58 | 20,705 | 79.29 | 11,735 | 66.98 | 24,840 | **82.72** |
| DRRQR | 62.5% | 2.67× | 92.20 | 3,276 | 78.75 | 22,805 | 74.24 | 10,918 | 51.11 | 28,072 | 74.08 |
| DRRQR | 75% | 4.00× | 9.40 | 1,548 | 0.42 | 5,926 | 2.53 | 1,879 | 0.00 | 1,969 | 3.09 |
| **DSQ** | **8-bit** | **3.88×** | 98.20 | 1,900 | 71.25 | 29,344 | 75.25 | 21,650 | 68.25 | 26,888 | **78.24** |
| DSQ | 6-bit | 5.12× | 94.80 | 2,952 | 38.33 | 24,680 | 48.99 | 17,251 | 37.78 | 19,475 | 54.98 |
| DSQ | 4-bit | 7.53× | 57.40 | 2,162 | 0.42 | 4,872 | 9.09 | 3,928 | 13.97 | 3,756 | 20.22 |

Table 8: GLM 5.3 Flash: numerical results underlying Fig. 5. ReplaySSM is additionally reported. Accuracies are in percent; token counts are mean generated tokens. Standard, ReplaySSM, and SketchSSM report pass@1 averaged over eight seeds for AIME25 and three seeds for the other benchmarks; subscripts are the standard deviation across seeds (for Average, the per-benchmark deviations combined as $\sqrt{\sum_b \sigma_b^2 / 4}$). GHOST and DSQ are single runs. Traffic is state-read plus state-write traffic reduction relative to Standard. Average is the unweighted mean accuracy across the four benchmarks.

| Method | Setting | Traffic | MATH-500 Acc. | MATH-500 Tokens | AIME25 Acc. | AIME25 Tokens | GPQA-D Acc. | GPQA-D Tokens | LiveCodeBench Acc. | LiveCodeBench Tokens | Average Acc. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Standard** | **full-state** | **1.00×** | 97.73±0.61 | 1,239 | 81.67±4.36 | 22,038 | 90.24±0.77 | 10,790 | 74.50±2.64 | 24,524 | **86.03±1.30** |
| ReplaySSM | full-state | 1.88× | 97.40±0.40 | 1,165 | 86.25±5.47 | 18,556 | 89.56±0.58 | 10,797 | 74.18±0.73 | 25,005 | 86.85±1.39 |
| **SketchSSM** | **$\bar{G}$ = 8** | **10.68×** | 97.60±0.20 | 1,119 | 85.42±4.34 | 18,984 | 88.89±1.52 | 10,014 | 82.01±1.28 | 18,647 | **88.48±1.19** |
| SketchSSM | $\bar{G}$ = 4 | 12.81× | 97.53±0.64 | 1,170 | 86.67±4.71 | 17,298 | 85.69±1.05 | 10,720 | 79.58±1.94 | 18,153 | 87.37±1.31 |
| SketchSSM | $\bar{G}$ = 2 | 14.23× | 95.40±0.69 | 1,717 | 80.00±6.90 | 19,880 | 81.14±2.96 | 12,944 | 67.09±1.63 | 18,740 | 80.91±1.93 |
| **GHOST** | **50%** | **2.00×** | 66.60 | 16,894 | 4.58 | 58,929 | 25.25 | 40,181 | 9.52 | 59,656 | **26.49** |
| GHOST | 62.5% | 2.67× | 37.20 | 35,219 | 0.83 | 63,749 | 7.07 | 54,124 | 2.54 | 62,403 | 11.91 |
| GHOST | 75% | 4.00× | 3.20 | 62,161 | 0.00 | 64,948 | 3.03 | 61,297 | 0.00 | 64,747 | 1.56 |
| **DSQ** | **8-bit** | **3.88×** | 96.20 | 998 | 82.50 | 20,791 | 88.38 | 10,625 | 70.79 | 24,455 | **84.47** |
| DSQ | 6-bit | 5.12× | 93.60 | 2,744 | 37.50 | 29,547 | 55.05 | 21,322 | 36.51 | 30,678 | 55.66 |
| DSQ | 4-bit | 7.53× | 57.80 | 15,839 | 0.00 | 36,383 | 7.07 | 45,971 | 0.32 | 48,541 | 16.30 |

### F.3 RECALL EVALUATION

**Evaluation setup.** We evaluate long-context recall on four retrieval tasks from RULER (Hsieh et al., 2024): Single UUID (niah_single_3), Multi-key (niah_multikey_2), Multi-value (niah_multivalue), and Multi-query (niah_multiquery). These tasks cover retrieving a UUID, identifying a value among distractor key–value pairs, retrieving four values for one key, and answering four queries, respectively. We use 500 examples per task at a 16K context budget, counted with each model’s tokenizer, and reuse identical inputs across methods within each model. Generation is greedy with a cap of 128 tokens. We follow RULER’s answer-coverage metric: the fraction of reference answers found in the generated text by case-insensitive substring matching, averaged over examples and reported as a percentage. Average is the unweighted mean of the four task scores. We wrap the task in each model’s chat template and configure direct-answer generation. We retain RULER’s default answer prefix, except for Qwen3.8 Flash-Next, for which we observed premature termination with this prefix. We therefore omit it consistently across all evaluated methods for this model, while retaining its native non-thinking template. For GLM 5.3 Flash, we use a custom direct-answer template that removes the reasoning-effort instruction and closes the initial thinking block. We compare Standard execution, ReplaySSM with _W_ = 16, SketchSSM with _W_ = 16 and _P_ = 4, and state pruning at 50%, 62.5%, and 75% sparsity. SketchSSM uses fixed offline-calibrated bases and rank allocations, without calibration on the recall examples; its full state is FP32 and its sketch and coefficient map are stored in BF16.

**Results.** On Nemotron Nano, SketchSSM achieves average recall scores of 97.92–98.03% at _G_ ¯ _∈{_ 8 _,_ 4 _}_ , compared with 98.29% for Standard execution and 98.25% for ReplaySSM. The largest task-level decrease occurs on Multi-value at _G_<sup>¯</sup> = 4, from 97.45% for Standard execution to 94.90%. On Nemotron Super, SketchSSM matches both full-state methods at 100% on all four tasks for each reported rank. Qwen3.8 Flash-Next also scores 100% on all four tasks for Standard execution, ReplaySSM, and SketchSSM at both reported ranks. On GLM 5.3 Flash, SketchSSM achieves average scores of 99.70–99.74%, compared with 99.40% for Standard execution and 99.46% for ReplaySSM. State pruning causes larger losses: at 75% sparsity, average scores are 76.70% for Nemotron Nano, 53.03% for Nemotron Super, 43.05% for Qwen3.8 Flash-Next, and 46.78% for GLM 5.3 Flash. The task-level results below expose differences that an average alone would obscure.

Table 9: Recall scores (%) on four RULER retrieval tasks at 16K context for Nemotron Nano. Traffic is the state-read plus state-write traffic reduction relative to Standard, using the same accounting as the accuracy tables. Average is the unweighted mean of the four task scores.

| Method | Setting | Traffic | Single UUID | Multi-key | Multi-value | Multi-query | Average |
|---|---|---|---|---|---|---|---|
| Standard | full-state | 1.00× | 100.00 | 99.80 | 97.45 | 95.90 | 98.29 |
| ReplaySSM | full-state | 1.88× | 100.00 | 99.80 | 97.20 | 96.00 | 98.25 |
| SketchSSM | $\bar{G}$ = 8 | 9.94× | 100.00 | 99.80 | 96.75 | 95.55 | 98.03 |
| SketchSSM | $\bar{G}$ = 4 | 12.26× | 100.00 | 99.80 | 94.90 | 97.00 | 97.92 |
| GHOST | 50% | 2.00× | 100.00 | 85.60 | 93.45 | 95.55 | 93.65 |
| GHOST | 62.5% | 2.67× | 99.80 | 39.40 | 96.10 | 94.30 | 82.40 |
| GHOST | 75% | 4.00× | 99.40 | 22.60 | 89.95 | 94.85 | 76.70 |

Table 10: Recall scores (%) on four RULER retrieval tasks at 16K context for Nemotron Super. Traffic is the state-read plus state-write traffic reduction relative to Standard, using the same accounting as the accuracy tables. Average is the unweighted mean of the four task scores.

| Method | Setting | Traffic | Single UUID | Multi-key | Multi-value | Multi-query | Average |
|---|---|---|---|---|---|---|---|
| Standard | full-state | 1.00× | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| ReplaySSM | full-state | 1.88× | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| SketchSSM | $\bar{G}$ = 8 | 9.39× | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| SketchSSM | $\bar{G}$ = 4 | 11.84× | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| GHOST | 50% | 2.00× | 100.00 | 90.20 | 99.60 | 99.65 | 97.36 |
| GHOST | 62.5% | 2.67× | 99.40 | 44.80 | 93.65 | 95.20 | 83.26 |
| GHOST | 75% | 4.00× | 96.60 | 1.20 | 57.90 | 56.40 | 53.03 |

Table 11: Recall scores (%) on four RULER retrieval tasks at 16K context for Qwen3.8 Flash-Next. Traffic is the state-read plus state-write traffic reduction relative to Standard, using the same accounting as the accuracy tables. Average is the unweighted mean of the four task scores.

| Method | Setting | Traffic | Single UUID | Multi-key | Multi-value | Multi-query | Average |
|---|---|---|---|---|---|---|---|
| Standard | full-state | 1.00× | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| ReplaySSM | full-state | 1.88× | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| SketchSSM | $\bar{G}$ = 8 | 10.68× | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| SketchSSM | $\bar{G}$ = 4 | 12.81× | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| DRRQR | 50% | 2.00× | 99.80 | 100.00 | 99.75 | 100.00 | 99.89 |
| DRRQR | 62.5% | 2.67× | 99.40 | 98.60 | 97.10 | 99.25 | 98.59 |
| DRRQR | 75% | 4.00× | 65.20 | 21.60 | 33.90 | 51.50 | 43.05 |

Table 12: Recall scores (%) on four RULER retrieval tasks at 16K context for GLM 5.3 Flash. Traffic is the state-read plus state-write traffic reduction relative to Standard, using the same accounting as the accuracy tables. Average is the unweighted mean of the four task scores.

| Method | Setting | Traffic | Single UUID | Multi-key | Multi-value | Multi-query | Average |
|---|---|---|---|---|---|---|---|
| Standard | full-state | 1.00× | 99.80 | 100.00 | 97.80 | 100.00 | 99.40 |
| ReplaySSM | full-state | 1.88× | 99.80 | 100.00 | 98.05 | 100.00 | 99.46 |
| SketchSSM | $\bar{G}$ = 8 | 10.68× | 100.00 | 100.00 | 98.95 | 100.00 | 99.74 |
| SketchSSM | $\bar{G}$ = 4 | 12.81× | 100.00 | 100.00 | 98.80 | 100.00 | 99.70 |
| GHOST | 50% | 2.00× | 100.00 | 98.80 | 82.10 | 100.00 | 95.23 |
| GHOST | 62.5% | 2.67× | 99.80 | 95.00 | 73.20 | 96.55 | 91.14 |
| GHOST | 75% | 4.00× | 61.20 | 47.20 | 47.30 | 31.40 | 46.78 |

## G ABLATION OF PRESERVING FULL-STATE UPDATES WITH APPROXIMATE READS

We evaluate the effect of preserving the full recurrent state for updates while using a compact representation only for reads. To this end, we construct ablation variants within our proposed design that differ in their read representation: a quantized state copy, a low-rank state approximation, or a sketch. The low-rank baseline builds on classical truncated SVD (Eckart & Young, 1936), using a fixed basis obtained offline from the leading eigenvectors of the average state Gram matrix, with direct query projection for coefficients. Unlike the sketch, this variant uses fixed rather than state-dependent coefficients.

As discussed in Section 2, compressing the recurrent state itself introduces errors that propagate through subsequent state updates. Our design instead retains the full state for these updates and applies approximation only to the read path. Because updates occur only at flush steps, their full-state traffic is amortized over multiple decode steps.

Each variant constructs its compact read representation from the updated state at a flush step and reads it between flushes. All variants retain the full state for subsequent updates; they are ablations of the read representation within our design.

Table 13 reports results for quantized read-only copies, low-rank state representations, and sketches, with state quantization included as a reference. Retaining the full state for updates substantially improves accuracy over quantizing the recurrent state itself. Within this design, using a sketch further improves average accuracy over reading a quantized state copy at comparable state-access traffic reductions.

Table 13: Accuracy ablation for maintaining full states and approximating reads on Nemotron Nano 9B v2 ( _W_ = 16). Ours decouples full-state updates from approximate reads and varies only the read representation. Traffic is the state-read plus state-write traffic reduction relative to Standard; sketch reads store the sketch rows and coefficient map in BF16. Low-rank traffic includes BF16 reads of both the compressed state and fixed projection map, using the same per-head ranks as the sketch.

| Method | Update | Read | Traffic | MATH-500 | AIME25 | GPQA-D | LCB | Average |
|---|---|---|---|---|---|---|---|---|
| Baseline | full state | full state | 1.00× | 97.33 | 71.67 | 59.43 | 68.99 | 74.36 |
| Baseline | 6-bit state | 6-bit state | 5.06× | 70.60 | 8.30 | 27.80 | 12.70 | 29.85 |
| Ours | full state | 4-bit state copy | 7.95× | 97.40 | 68.33 | 55.05 | 63.49 | 71.07 |
| Ours | full state | low-rank state, $\bar{G}$ = 8 | 9.94× | 94.93 | 57.92 | 49.83 | 45.61 | 62.07 |
| Ours (SketchSSM) | full state | sketch, $\bar{G}$ = 8 | 9.94× | 97.07 | 71.67 | 60.77 | 68.15 | 74.41 |
| Baseline | 4-bit state | 4-bit state | 7.40× | 9.40 | 0.00 | 0.00 | 5.40 | 3.70 |
| Ours | full state | 2-bit state copy | 10.36× | 88.20 | 30.00 | 39.39 | 26.98 | 46.14 |
| Ours | full state | low-rank state, $\bar{G}$ = 4 | 12.26× | 88.13 | 34.58 | 45.96 | 22.65 | 47.83 |
| Ours (SketchSSM) | full state | sketch, $\bar{G}$ = 4 | 12.26× | 96.73 | 70.42 | 58.25 | 62.33 | 71.93 |
