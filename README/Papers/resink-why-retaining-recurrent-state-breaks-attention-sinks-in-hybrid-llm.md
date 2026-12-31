# ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLM

> **Paper metadata**
>
> - **Authors:** Mingfei Lu, Xixuan Hao, Zinuo Li, Xichong Zhang, Zhuo Cai
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-19
> - **Identifier:** arXiv:2612.32186v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.32186v1)
> - **Ingest source:** `README/Papers/pdfs/resink-why-retaining-recurrent-state-breaks-attention-sinks-in-hybrid-llm.pdf` ([PDF](https://arxiv.org/pdf/2612.32186))
> - **Source SHA-256:** `8f4524aec79a3a5e25deb68904de5ee342beba554efb0f7cdd33b852012ebcc3`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [Spool: Low-Latency Streaming Inference for Hybrid Vision-Language Models](./spool-low-latency-streaming-inference-for-hybrid-vision-language-models.md) — Compare recovery requirements after eviction across different attention windows.

---

# ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLMs

**Mingfei Lu**<sup>1</sup>, **Xixuan Hao**<sup>2</sup>, **Zinuo Li**<sup>3</sup>, **Xichong Zhang**<sup>4</sup>, **Zhuo Cai**<sup>1</sup>

<sup>1</sup>University of Technology Sydney <sup>2</sup>The Hong Kong University of Science and Technology (Guangzhou) <sup>3</sup>The University of Western Australia <sup>4</sup>The Hong Kong University of Science and Technology

Hybrid language models interleave fixed-size linear recurrence with softmax attention to bound long-context KV-cache memory during serving. Yet evicting historical KV entries while retaining valid recurrent states drives hybrid models into severe repetition loops, whereas pure-attention controls remain stable. Across nine hybrid families, we find that a zero initial linear state maps any boundary word to a shared sink key and a non-zero sink value. Carrying either short-convolution or recurrent state across an eviction seam erases this trigger and strips the boundary sink across layers. Because downstream recurrent layers also depend on that non-zero sink value, zero-value virtual sinks that work on pure Transformers still induce state drift in hybrid models. This diagnosis leads directly to RESINK, a training-free rule that evaluates only the boundary token from a zero linear state while passing prefix states to all subsequent tokens. RESINK uses no extra KV slots or special tokens, avoids RoPE drift on pinned sinks, and adds under 0.7% latency overhead. Across seven KV eviction policies, three sparse routers, long-video QA, and mid-CoT reasoning, RESINK consistently outperforms prior sink remedies without extra KV slots. It maintains stable perplexity and loop-free generation up to 1M tokens, and integrates directly into unmodified vLLM and SGLang to substantially improve valid goodput.

**Date:** December 22, 2026

**Correspondence:** Mingfei Lu (mingfei.lu@student.uts.edu.au)

## 1. Introduction

Modern long-context architectures increasingly pair state-space or linear-attention layers, such as Mamba-2 (Dao & Gu, 2024), Gated DeltaNet (GDN) (Yang et al., 2024), and Kimi Delta Attention (KDA) (Team et al., 2025), with full softmax attention at roughly a 3:1 ratio (Lieber et al., 2024; Glorioso et al., 2024a; Blakeman et al., 2025; Zuo et al., 2025; Yang et al., 2025). While the 75% recurrent layers compress history into a constant-size state, the remaining 25% attention layers still grow linearly with context length and account for over 90% of long-context cache memory. Keeping serving memory bounded at long horizons or high concurrency therefore relies on memory decoupling: evicting or windowing historical KV entries while retaining the compact recurrent state (Pan et al., 2024; Ning et al., 2026).

In Figure 1, decoupling the KV cache from the recurrent state breaks generation across hybrid models. Evicting prefix KV entries while keeping valid recurrent states drives hybrid models into repetition loops and broken structured outputs, whereas pure-attention controls under the same zero-KV cut stay stable. Prior KV-compression methods do not fix this problem because they treat attention sinks as static KV entries independent of recurrent state. Policies that drop early tokens, such as zero-KV offloading, sliding windows, value-norm pruning (Park et al., 2026), and dynamic sparse routers (Lu et al., 2025; Yuan et al., 2025; DeepSeek-AI, 2025), do not protect the initial sink, while carried linear states prevent a new one from forming. Pinning token 0 with StreamingLLM (Xiao et al., 2023) or SinkTrack (Liu et al., 2026a) reserves permanent KV slots and still loses accuracy to long-range RoPE decay, even after positional re-indexing (Zhu et al., 2026). Attention-only merging and virtual-sink patches (Miller, 2023; Zhang et al., 2024; Tang et al., 2025) leave downstream recurrent states uncalibrated, so serving engines (Kwon et al., 2023; Zheng et al., 2023; Pan et al., 2024) must either keep full prefix KV alongside recurrent state or recompute evicted prefixes.

Analyzing 18 hybrid checkpoints across nine model families reveals why this happens (Figures 2 and 3). When a hybrid model starts from a zero linear state, upstream layers map the first token, regardless of what word it is, to a nearly identical representation with a shared sink key and a non-zero value. When historical KV entries are evicted while non-zero convolution and recurrent states are carried over, however, the new segment’s first token looks like an interior token and no longer forms this sink. Moreover, because subsequent recurrent layers rely on that non-zero sink value, simply adding a zero-value virtual sink to the attention denominator also fails on hybrid models.

This diagnosis points to a simple fix, RESINK, which decouples boundary anchoring from state propagation. At an eviction seam, RESINK runs only the first token from a zero linear state to rebuild a fresh sink at the boundary, while passing prefix states to subsequent tokens. Fused in-place into a single linear-attention pass, it requires no training, extra KV slots, or special tokens, with negligible latency overhead. By forming a fresh local sink with a non-zero value at each seam, RESINK avoids both long-range RoPE decay on pinned tokens and downstream recurrent-state drift. Our main contributions are twofold.

_Figure 1._ **Boundary-Sink Collapse Under Hybrid KV Eviction and Recovery with RESINK. (a–c)** Mean active-window causal attention maps on Kimi-Linear-48B: evicting prefix KV while retaining recurrent states erases the first-token sink column, and RESINK restores it. **(d)** Layer-wise boundary-sink share across Qwen3.8-27B collapses under window KV eviction and recovers at every layer with RESINK. **(e)** Continuous 4K → 1M PG-19 streaming perplexity under a rolling 4K KV window, where prior sink baselines diverge past 64K while zero-slot RESINK stays stable to 1M. **(f)** LongBench QA F1 versus valid goodput speedup under SnapKV@10% in vLLM and SGLang: StreamingLLM drops below unpatched SnapKV, whereas RESINK matches or exceeds Full-KV accuracy at 4×–5× goodput.

**Mechanistic Diagnosis.** We show across 18 hybrid models from nine families how retaining linear states erases boundary sinks and breaks zero-value virtual sinks.

**Training-Free Decoupling.** We propose RESINK, a zero-slot rule with exact layer-wise sink recovery in Proposition 2, realized in a fused kernel that restores stability across KV eviction, sparse routing, multimodal reasoning, 1M-token streaming, and unmodified vLLM and SGLang serving.

## 2. Related Work

**Hybrid Sequence Architectures.** Modern foundation models combine linear recurrence, such as Mamba-2/3 (Dao & Gu, 2024; Lahoti et al., 2026), GDN (Yang et al., 2024), and KDA (Team et al., 2025), with softmax attention to balance $O(1)$ memory and exact recall. These layers are interleaved either sequentially (Lieber et al., 2024; Glorioso et al., 2024b;a; Ren et al., 2024; Blakeman et al., 2025; Yang et al., 2025) or in parallel (Dong et al., 2024; Zuo et al., 2025). Although recurrent layers compress history into tens of megabytes, the remaining 25% attention layers still incur $O(L)$ KV growth. Prior architectural work largely treats the two pathways as independent, leaving unexamined how upstream recurrent state alters downstream attention boundaries when KV history is truncated.

**Attention Sinks, Calibration, and Virtual Sinks.** In pure Transformers, causal masking breaks token-0 symmetry and concentrates excess probability on the initial token, closely linked to massive activations (Xiao et al., 2023; Sun et al., 2024; Gu et al., 2024; Barbero et al., 2025); Dong et al. (2024) absorb this mass with pretrained metatokens. At inference time, ACT (Yu et al., 2024) damps mid-sequence sink attention, while SinkTrack (Liu et al., 2026a) enriches a pinned token-0 entry via prefix cross-attention. Although QK-Norm (Dehghani et al., 2023) and gated attention (Qiu et al., 2025; 2026) suppress activation spikes by framing sinks as outlier-driven rescaling and were reported to be attention-sink-free, subsequent analyses (Sun et al., 2026; Park et al., 2026) and our measurements show that low-norm directional boundary sinks still persist. Because pure-Transformer sinks act mainly as passive denominator normalizers, sparse attention designs often inject scalar zero-value virtual sinks ($v_0 = 0$) akin to Softmax-1 (Miller, 2023). SinkState (Jiang et al., 2026) identified low-rank “linear attention sinks” inside recurrent states to compress state memory via online SVD. In contrast, we show that downstream softmax sinks in hybrids originate upstream from zero-state linear truncation and supply a non-zero residual bias ($\pi_0 W_O(g_t \odot v_*) \neq 0$), explaining why prefix carry-over strips them and why zero-value sinks fail on hybrids.

**KV Eviction, Sparse Routing, and Hybrid Serving.** Training-free KV evictors, including H2O (Zhang et al., 2023), TOVA (Oren et al., 2024), SnapKV (Li et al., 2024), PyramidKV (Cai et al., 2024), DuoAttention (Xiao et al., 2025), CriticalKV (Feng et al., 2025), ValueDiff (Park et al., 2026), R-KV (Cai et al., 2025), and ThinKV (Ramachandran et al., 2025), assume pure-Transformer geometry. Cache merging (CaM (Zhang et al., 2024)), compensation tokens (RazorAttention (Tang et al., 2025)), and sparse routers (MoBA (Lu et al., 2025), NSA (Yuan et al., 2025), DSA (DeepSeek-AI, 2025), RiRoPE (Zhu et al., 2026)) share this assumption. On hybrid models, low-norm early anchors are mis-evicted by ValueDiff, diluted $1/|E|$ by RazorAttention and MoBA, and left unrecovered by CaM, whereas learned predictors such as GateSight (Li et al., 2026) train auxiliary MLPs rather than fixing boundary desynchronization.

Engines such as vLLM (Kwon et al., 2023), SGLang (Zheng et al., 2023), Marconi (Pan et al., 2024), AVMP (Nguyen, 2026), and Tail-Replay (Liu et al., 2026c) optimize state paging or couple recurrent states to full KV caches. Spool (Ning et al., 2026) expires old recurrent blocks yet relies on +1-slot sink pinning (StreamingLLM), which suffers post-RoPE drift and uncleaned seam convolutions. Modular KV reuse methods (Gim et al., 2023; Yao et al., 2024; Hu et al., 2024; Liu et al., 2026d;b) handle > 1-sink competition under full KV; RESINK resolves the 0-sink failure under KV eviction.

## 3. Mechanistic Diagnosis and RESINK

### 3.1. Problem Setup

Consider an $L$-layer hybrid language model that interleaves linear recurrence layers $L_{\mathrm{lin}}$ with full-attention layers $L_{\mathrm{attn}}$. Let $h_t^{(l)} \in \mathbb{R}^D$ denote the residual hidden state of token $t$ entering layer $l$. At each linear layer $l \in L_{\mathrm{lin}}$, the projected input $z_t = W_{\mathrm{in}}\,\mathrm{Norm}(h_t^{(l)})$ first passes through an unbiased depthwise short convolution of width $W$ and a SiLU activation to produce $(q_t, k_t, v_t)$:

$$
u_{t,c} = \sum_{m=0}^{W-1} w_{c,m} z_{t-m,c}, \qquad \tilde{z}_t = \mathrm{SiLU}(u_t) \mapsto (q_t, k_t, v_t). \tag{1}
$$

Given $(q_t, k_t, v_t)$, the layer updates its recurrent state ($\alpha_t \in (0, 1)$, diagonal in KDA; $\beta_t > 0$) and reads out $o_t$:

$$
S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top, \qquad o_t = S_t q_t. \tag{2}
$$

Finally, a gated projection writes $o_t$ back into the Pre-Norm residual stream before the FFN:

$$
h_{\mathrm{mid},t}^{(l)} = h_t^{(l)} + W_{\mathrm{out}}\,\mathrm{GateNorm}(o_t), \qquad h_t^{(l+1)} = h_{\mathrm{mid},t}^{(l)} + \mathrm{FFN}\!\left(\mathrm{Norm}(h_{\mathrm{mid},t}^{(l)})\right). \tag{3}
$$

At each downstream full-attention layer $l \in L_{\mathrm{attn}}$, $h_t^{(l)}$ passes through an entry RMSNorm and key–value projections ($W_K, W_V$) to append $(k_t^{(l)}, v_t^{(l)})$ to the KV cache.

**KV-Eviction Serving Setting.** After processing a prefix, a serving engine bounds memory by truncating, evicting, or sparsely routing each attention layer’s historical KV cache down to $M \ge 0$ retained entries $(K_{\mathrm{mem}}^{(l)}, V_{\mathrm{mem}}^{(l)})$, while preserving each linear layer’s compact cross-segment state: the short-convolution buffer $C_{\mathrm{pre}}^{(l)} = [z_{-1}, \ldots, z_{-(W-1)}]$ and the recurrent state matrix $S_{\mathrm{pre}}^{(l)} \in \mathbb{R}^{d_v \times d_k}$. The model then processes a new token segment $X = (x_0, x_1, \ldots, x_{T-1})$.

In the remainder of this section, we trace how a zero initial linear state generates a shared boundary sink in downstream attention (§3.2), why carrying non-zero $(C_{\mathrm{pre}}, S_{\mathrm{pre}})$ across an eviction seam strips this sink via a dual-channel AND-gate (§3.3), why zero-value virtual sinks fail to repair hybrid models (§3.4), and how decoupling boundary formation from state propagation yields RESINK (§3.5); Figure 2 maps each stage onto the hybrid operator graph.

### 3.2. State-Triggered Boundary Anchoring

We first analyze a clean boundary starting from zero linear state $(C_{\mathrm{pre}}, S_{\mathrm{pre}}) = (\mathbf{0}, \mathbf{0})$. How do diverse ordinary words at $t = 0$ acquire a shared directional anchor even in positionless (NoPE) and base models with no special tokens or convolution biases (Figure 3(a), Appendix Figure 5)?

**Proposition 1** (Zero-Bias Variance Truncation Shift). *Let token projections $\{z_{t,c}\}$ across ordinary words satisfy $\mathbb{E}[z_{t,c}] = 0$, $\mathbb{E}[z_{t,c}^2] = \sigma_c^2 > 0$, and $\mathbb{E}[z_{p,c} z_{r,c}] = 0$ for $p \neq r$. Comparing a clean boundary ($C_{\mathrm{pre}} = \mathbf{0}$) against a dirty boundary ($C_{\mathrm{pre}} \neq \mathbf{0}$), the pre-activation $u_{0,c}$ preserves $\mathbb{E}[u_{0,c}] = 0$ but drops in second moment:*

$$
u_{0,c}^{\mathrm{clean}} = w_{c,0} z_{0,c} \;\Rightarrow\; \mathbb{E}\!\left[(u_{0,c}^{\mathrm{clean}})^2\right] = w_{c,0}^2 \sigma_c^2, \qquad u_{0,c}^{\mathrm{dirty}} = w_{c,0} z_{0,c} + \sum_{m=1}^{W-1} w_{c,m} z_{-m,c} \;\Rightarrow\; \mathbb{E}\!\left[(u_{0,c}^{\mathrm{dirty}})^2\right] = \left(w_{c,0}^2 + \sum_{m=1}^{W-1} w_{c,m}^2\right)\sigma_c^2. \tag{4}
$$

*Applying the Taylor expansion around $u = 0$, $\mathrm{SiLU}(u) = u\sigma(u) = \frac{1}{2}u + \frac{1}{4}u^2 + O(u^4)$, the odd linear term cancels in expectation while the quadratic term converts this variance drop into a deterministic, word-independent shift:*

$$
\Delta\mu_c = \mathbb{E}\!\left[\tilde{z}_{0,c}^{\mathrm{clean}} - \tilde{z}_{0,c}^{\mathrm{dirty}}\right] = -\frac{\sigma_c^2}{4}\sum_{m=1}^{W-1} w_{c,m}^2 + O(\sigma_c^4) < 0. \tag{5}
$$

Passing the shifted $(q_0, k_0, v_0)$ into Eq. (2) under zero recurrent state ($S_{\mathrm{pre}} = \mathbf{0}$) collapses $S_0$ to a rank-1 matrix and yields a clean readout free of historical interference:

$$
S_0^{\mathrm{clean}} = \beta_0 v_0 k_0^\top \;\Rightarrow\; o_0^{\mathrm{clean}} = \beta_0 (k_0^\top q_0) v_0. \tag{6}
$$

Because $(q_0, k_0, v_0)$ share the deterministic shift $\Delta\mu$, $o_0^{\mathrm{clean}}$ injects a word-independent offset into the residual stream (Eq. (3)), activating sparse boundary-detector neurons in downstream FFNs (Appendix B; Table 6).

Across ordinary words at $t = 0$, these FFN neurons write a shared boundary vector along unit direction $\mathbf{u}_1 \in \mathbb{R}^D$ ($\|\mathbf{u}_1\|_2 = 1$) with amplitude $\lambda_l > 0$, so the hidden state entering downstream attention layer $l \in L_{\mathrm{attn}}$ decomposes as $h_0^{(l),\mathrm{clean}} = \lambda_l \mathbf{u}_1 + \varepsilon_0$, where the token-dependent residual $\varepsilon_0 \in \mathbb{R}^D$ satisfies $\|\varepsilon_0\|_2 \ll \lambda_l$. Applying entry $\mathrm{RMSNorm}(x) = \sqrt{D}\,\gamma \odot (x/\|x\|_2)$ with learnable scale $\gamma \in \mathbb{R}^D$ and elementwise product $\odot$, factoring out $\lambda_l > 0$ cancels the amplitude and suppresses $\varepsilon_0$ into a token-independent vector $\bar{h}_*$:

$$
\mathrm{RMSNorm}\!\left(h_{0}^{(l),\mathrm{clean}}\right) = \sqrt{D}\,\gamma \odot \frac{u_1 + \lambda_l^{-1}\varepsilon_0}{\|u_1 + \lambda_l^{-1}\varepsilon_0\|_2} \approx \sqrt{D}(\gamma \odot u_1) \triangleq \bar{h}_*. \tag{7}
$$

Projecting $\bar{h}_*$ through $(W_K, W_V)$ maps any initial word to nearly the same sink key $k_* = W_K \bar{h}_*$ (up to optional QK-Norm) and a non-zero sink value $v_* = W_V \bar{h}_* \neq \mathbf{0}$. Because Eq. (7) only requires relative dominance ($\lambda_l \gg \|\varepsilon_0\|_2$) rather than extreme activation spikes, directional sinks persist in QK-Norm and gated hybrids (Figure 3(a)), while their modest early-layer value norms explain why ValueDiff (Park et al., 2026) prunes token 0 (Table 1).

_Figure 2._ **Boundary-sink formation, carried-state erasure, and RESINK recovery in an $N$:1 hybrid architecture. (a)** Forward pass from lower linear and FFN blocks through full attention to upper linear layers across stages **1–4** and channels **1a–1b**. **(b)** At segment start $x_0$, a zero state triggers FFN boundary neurons to form a shared non-zero sink $(k_*, v_*)$, whereas carried prefix states mask this trigger and cause upper-state drift. RESINK (**Rules 1–3**) isolates only $x_0$ to restore the sink while passing prefix memory to $t \ge 1$.

### 3.3. How Carried States Erase the Boundary Sink

When historical KV is evicted while non-zero prefix states $(C_{\mathrm{pre}}, S_{\mathrm{pre}}) \neq (\mathbf{0}, \mathbf{0})$ are retained, evaluating Eqs. (1)–(2) at segment start $t = 0$ exposes two coupled carry-over pathways. **Channel A** ($C_{\mathrm{pre}} \neq \mathbf{0}$) restores the prefix convolution taps $\sum_{m=1}^{W-1} w_{c,m} z_{-m,c}$ in Eq. (1), eliminating the variance-truncation shift $\Delta\mu_c$ of Proposition 1. **Channel B** ($S_{\mathrm{pre}} \neq \mathbf{0}$) perturbs the clean readout $o_0^{\mathrm{clean}}$ in Eq. (6) with a non-zero carry-over term:

$$
o_0 = \underbrace{\beta_0 (k_0^\top q_0) v_0}_{\text{zero-state intrinsic term}} + \underbrace{\alpha_0 S_{\mathrm{pre}}(I - \beta_0 k_0 k_0^\top) q_0}_{\text{cross-segment state carry-over}}. \tag{8}
$$

Either non-zero pathway breaks the zero-state trigger of §3.2, silencing FFN boundary neurons ($\lambda_l \to 0$), preventing downstream RMSNorm from suppressing the token-dependent residual $\varepsilon_0$, and erasing $(k_*, v_*)$ across layers.

Once stripped at shallow layers, this missing sink cascades through intermediate linear recurrences: while content-token attention distribution at shallow L3 remains initially unwarped (0.00 KL), residual shifts compound across depth into severe mid-to-deep attention distortion (0.86 KL at L15–L19), which RESINK cuts by 2.2× (Figure 3(b)). Moreover, the 2 × 2 channel ablation in Table 2 confirms a strict logical AND-gate: isolating only Channel A or only Channel B leaves boundary erasure unresolved, whereas isolating both channels restores generation.

_Figure 3._ **Mechanistic verification of boundary anchoring, distortion cascade, and virtual-sink drift. (a)** Across 80 ordinary words without special tokens, zero states align $H_0$ onto a rank-1 anchor across seven hybrids; carried states collapse this alignment, and RESINK restores it exactly. **(b)** On Qwen3.5-9B, content-attention KL compounds from L3 to L15–L19 under carried states, and RESINK cuts it by 2.2×. **(c)** A zero-value virtual sink drives persistent drift in downstream states $S_t$, whereas RESINK keeps drift at zero.

### 3.4. Why Zero-Value Virtual Sinks Fail on Hybrids

Before modifying upstream linear layers, a natural shortcut is to patch attention directly by adding a zero-value virtual sink ($v_0 = \mathbf{0}$, akin to Softmax-1 (Miller, 2023)) to the softmax denominator, which incurs zero KV slots and zero RoPE drift. We show why this shortcut rescues pure Transformers yet fails on hybrids, establishing that both $k_*$ and the non-zero $v_*$ must be reconstructed (Appendix B).

Inside a downstream full-attention layer $l \in L_{\mathrm{attn}}$, consider any subsequent token $t \ge 1$ whose query $q_t$ attends to the boundary entry $(k_0, v_0)$ from §3.2–3.3 and active tokens $j \in \{1, \ldots, t\}$ (for $M = 0$; any retained $M > 0$ entries enter $B$ identically). Writing attention logits as $s_{t,j} = q_t^\top k_j/\sqrt{d_k}$, we define the boundary and content partition terms and boundary attention share:

$$
A = e^{s_{t,0}}, \qquad B = \sum_{j=1}^{t} e^{s_{t,j}}, \qquad \pi_0 = \frac{A}{A + B}. \tag{9}
$$

Splitting out $j = 0$ from standard softmax attention yields the exact output decomposition:

$$
y_t = \sum_{j=0}^{t} \frac{e^{s_{t,j}}}{A + B} v_j = \pi_0 v_0 + (1 - \pi_0)\sum_{j=1}^{t} \tilde{\alpha}_{t,j} v_j, \qquad \tilde{\alpha}_{t,j} = \frac{e^{s_{t,j}}}{B}. \tag{10}
$$

Writing $W_O(g_t \odot y_t)$ (with output projection $W_O$ and optional output gate $g_t$) back into the residual stream gives:

$$
h_{\mathrm{mid},t}^{(l)} = h_t^{(l)} + \underbrace{\pi_0 W_O(g_t \odot v_0)}_{\text{boundary residual bias}} + (1 - \pi_0) W_O\!\left(g_t \odot \sum_{j=1}^{t} \tilde{\alpha}_{t,j} v_j\right), \tag{11}
$$

which enters subsequent linear layers after the FFN. Equations (10)–(11) separate two failure regimes.

**Vanilla carried-state eviction.** Erasing $k_*$ lowers the boundary logit by $\Delta s = s_{t,0}^{\mathrm{clean}} - s_{t,0}^{\mathrm{dirty}} > 0$, driving the boundary share down exponentially:

$$
\pi_0^{\mathrm{dirty}} = \frac{\pi_0^{\mathrm{clean}} e^{-\Delta s}}{\pi_0^{\mathrm{clean}} e^{-\Delta s} + (1 - \pi_0^{\mathrm{clean}})} \to 0. \tag{12}
$$

As $\pi_0^{\mathrm{dirty}} \to 0$, both the content scaling $(1 - \pi_0)$ and the boundary residual bias $\pi_0 W_O(g_t \odot v_*)$ disappear.

**Zero-value virtual sinks ($v_0 = \mathbf{0}$).** Adding a virtual logit $e^{s_{\mathrm{sink}}}$ to the softmax denominator restores the content scaling $(1 - \pi_{\mathrm{sink}})$ in Eq. (10), which suffices to recover generation on pure-attention Transformers despite omitting $v_0$. Across hybrid families, however, deleting the non-zero boundary bias $\pi_0 W_O(g_t \odot v_*)$ in Eq. (11) perturbs the residual stream entering subsequent linear layers, shifting their $(q_t, k_t, v_t)$ projections and write gates $\beta_t$ and compounding into persistent recurrent-state divergence in $S_t$ (Figure 3(c), Table 1, and Appendix Table 7).

### 3.5. Exact Boundary–State Decoupling (RESINK)

**Decoupling Primitive and Zero-Error Guarantee.** Equations (8) and (11) motivate a simple remedy: decouple boundary anchoring at $t = 0$ from state propagation at $t \ge 1$. Using only the serving engine’s chunk-start index $\mathrm{pos}_0$, RESINK requires no special-token matching, weight updates, or KV-layout changes. At $\mathrm{pos}_0$ in every layer $l$, it applies three training-free rules:

**Rule 1 (Channel A isolation).** Apply native zero left-padding ($C_{\mathrm{pre}} \mapsto \mathbf{0}$) at $\mathrm{pos}_0$.

**Rule 2 (Channel B isolation).** Compute the linear readout at $\mathrm{pos}_0$ from zero state ($S_{\mathrm{pre}} \mapsto \mathbf{0}$),

$$
o_0^{\mathrm{resink}} = \beta_0 (k_0^\top q_0) v_0. \tag{13}
$$

while forwarding $S_{\mathrm{pre}}$ verbatim to $t \ge 1$ so prefix memory is preserved without injecting boundary-shifted writes.

**Rule 3 (Attention row-0 mask).** When $M > 0$ sparse KV entries are retained, set $\mathrm{mask}[0, :M] = \mathrm{False}$ so $\mathrm{pos}_0$ attends strictly to itself. All $t \ge 1$ tokens still attend to 100% of $[K_{\mathrm{mem}}, K_{0..t}]$.

**Proposition 2** (Exact Zero-Error Boundary Recovery). *For any hybrid sequence model with arbitrary prefix states $(C_{\mathrm{pre}}, S_{\mathrm{pre}})$ and retained KV cache of length $M \ge 0$, RESINK satisfies $\|h_0^{(l)}(\mathrm{resink}) - h_0^{(l)}(\mathrm{clean})\|_\infty = 0$ for every layer $l = 0, \ldots, L - 1$, and recovers exact pre-RoPE boundary keys and values $(k_0^{(l),\mathrm{resink}}, v_0^{(l),\mathrm{resink}}) = (k_0^{(l),\mathrm{clean}}, v_0^{(l),\mathrm{clean}})$ at every attention layer $l \in L_{\mathrm{attn}}$.*

*Proof sketch.* We proceed by induction on $l$ (full proof in Appendix A). Rules 1–2 remove all dependence on $(C_{\mathrm{pre}}, S_{\mathrm{pre}})$ at $t = 0$ in Eq. (8). Rule 3 restricts row 0 to pure self-attention, whose softmax weight is identically 1, so the attention output equals $v_0^{(l)}$ regardless of position offset under either RoPE or NoPE. Measurements across all tested hybrid families confirm exact boundary recovery.

**Comparison Against Existing Sink Remedies.** Among training-free remedies, zero-value virtual sinks omit the non-zero boundary residual bias in Eq. (11) (§3.4). Merging and calibration heuristics (Yu et al., 2024; Tang et al., 2025) dilute or only rescale attention weights without restoring $(k_*, v_*)$. Sink pinning (Xiao et al., 2023; Ning et al., 2026) is the strongest training-free alternative, retaining the initial token’s KV entry across eviction seams. In-place reconstruction via RESINK improves on sink pinning in three ways. First, it incurs zero KV-slot tax, enabling pure $O(1)$ zero-KV offloading. Second, it eliminates the RoPE gap by placing $\mathrm{pos}_0$ adjacent to active tokens, avoiding 8K–16K post-RoPE drift in serving caches (Figures 1(e–f) and 4(a)). Third, it clears evicted prefix tails from $C_{\mathrm{pre}}$ across stacked linear layers, preventing seam contamination on NoPE hybrids (Tables 1 and 2).

**Efficient Implementation.** Rather than splitting $t = 0$ and $t \ge 1$ into two linear-attention calls, we launch the standard Flash-Linear-Attention kernel once over $[1..T - 1]$ and compute $O[\mathrm{pos}_0]$ with a lightweight Triton kernel, keeping operator latency overhead under 0.7% (Appendix C).

## 4. Experiments

### 4.1. Experimental Setup

**Models and Benchmarks.** We test five hybrid models: Qwen3.8-27B, Qwen3.6-35B-A3B (Yang et al., 2024; 2025), Kimi-Linear-48B (Team et al., 2025), Nemotron-3.5-30B (Dao & Gu, 2024; Blakeman et al., 2025), and GLM-5.3-Flash (GLM-5 Team et al., 2026), alongside pure-attention Qwen3-4B as a control. Text evaluations use LongBench (Bai et al., 2024) for QA and code, while 1M-token scaling uses PG-19 (Rae et al., 2020) and RULER (Hsieh et al., 2024). Long-video tests run on Video-MME (Fu et al., 2025) and MLVU (Zhou et al., 2025); mid-CoT reasoning runs on GSM8K (Cobbe et al., 2021), MATH-500 (Hendrycks et al., 2021), and HumanEval (Chen et al., 2021). Each benchmark pairs its official score with the 4-gram loop rate. Serving experiments on vLLM (Kwon et al., 2023) and SGLang (Zheng et al., 2023) record peak KV memory, latency, and valid goodput (Appendix D.4).

**Eviction Regimes and Baselines.** Text KV eviction covers seven policies: 0-KV offloading, sliding windows, ValueDiff (Park et al., 2026), SnapKV (Li et al., 2024), TOVA (Oren et al., 2024), R-KV (Cai et al., 2025), and H2O (Zhang et al., 2023). Dynamic sparse routing tests MoBA (Lu et al., 2025), NSA (Yuan et al., 2025), and Top-K DSA (DeepSeek-AI, 2025), while video KV pruning tests VisCache (Wang et al., 2026) and InfiniPot-V (Kim et al., 2025). Zero-slot sink baselines are CaM (Zhang et al., 2024), Zero-Val Sink (Miller, 2023), and ACT (Yu et al., 2024); single-slot baselines are Comp-Token (Tang et al., 2025), StreamingLLM (Xiao et al., 2023), SinkTrack (Liu et al., 2026a), and RiRoPE-Infer (Zhu et al., 2026). Multimodal comparisons add VAR (Kang et al., 2025), LSG (Choi et al., 2026), and StreamingVLM (Xu et al., 2026). Full setup details are in Appendix C.

_Table 1._ **Official LongBench QA and Code KV Eviction (1,650 Samples / Model).** Cells report **QA F1 / Code EditSim (%)** across four eviction backbones and eight training-free sink methods: QA averages all six English QA tasks (NarrativeQA, Qasper, MultiFieldQA-en, HotpotQA, 2WikiMQA, MuSiQue; $n$=1,150), and Code evaluates RepoBench-P ($n$=500).

| Model | Method (Extra KV) | 0-KV | Window@5% | ValueDiff@5% | SnapKV@5% |
|---|---|---|---|---|---|
| Qwen3.8-27B | Vanilla (0) | 3.13 / 43.71 | 11.43 / 47.93 | 26.85 / 56.02 | 22.20 / 56.59 |
| (GDN, RoPE) | CaM (0) | — | 11.77 / 47.62 | 28.31 / 56.33 | 22.38 / 56.57 |
| | Comp-Token (+1) | 3.18 / 43.81 | 11.54 / 47.82 | 26.49 / 55.84 | 21.73 / 56.67 |
| | Zero-Val Sink (0) | 7.48 / 47.51 | 15.19 / 50.61 | 25.44 / 55.42 | 20.79 / 55.00 |
| | ACT (0) | 15.21 / 51.14 | 19.08 / 53.16 | 24.69 / 55.28 | 21.10 / 56.48 |
| | SinkTrack (+1) | 15.77 / 54.12 | 20.65 / 56.22 | 28.04 / 57.03 | 21.90 / 56.73 |
| | StreamingLLM (+1) | 16.02 / 54.04 | 20.57 / 56.09 | 28.14 / 56.82 | 21.93 / 56.93 |
| | RESINK (0, Ours) | 18.43 / 54.72 | 19.95 / 56.01 | 27.86 / 55.86 | 23.66 / 56.59 |
| Qwen3.6-35B-A3B | Vanilla (0) | 7.73 / 40.68 | 12.31 / 44.44 | 19.70 / 51.93 | 17.67 / 52.60 |
| (GDN, RoPE, MoE) | CaM (0) | — | 12.15 / 44.82 | 19.67 / 52.16 | 17.67 / 51.57 |
| | Comp-Token (+1) | 7.08 / 40.53 | 12.14 / 45.30 | 18.96 / 52.06 | 18.01 / 52.32 |
| | Zero-Val Sink (0) | 9.23 / 45.53 | 13.78 / 49.12 | 19.68 / 51.02 | 17.88 / 50.16 |
| | ACT (0) | 15.27 / 46.96 | 15.93 / 48.97 | 20.19 / 49.41 | 18.54 / 50.90 |
| | SinkTrack (+1) | 11.30 / 52.28 | 14.59 / 53.89 | 20.12 / 51.29 | 17.73 / 52.60 |
| | StreamingLLM (+1) | 11.44 / 51.95 | 14.71 / 53.52 | 19.88 / 51.86 | 17.70 / 52.47 |
| | RESINK (0, Ours) | 18.87 / 53.97 | 20.05 / 54.98 | 22.17 / 53.50 | 20.23 / 53.74 |
| Kimi-Linear-48B | Vanilla (0) | 13.58 / 42.40 | 16.14 / 42.93 | 19.36 / 42.83 | 22.17 / 44.52 |
| (KDA, NoPE) | CaM (0) | — | 15.80 / 42.98 | 19.37 / 43.27 | 21.34 / 44.15 |
| | Comp-Token (+1) | 13.40 / 42.46 | 16.12 / 43.44 | 19.29 / 42.97 | 22.30 / 44.53 |
| | Zero-Val Sink (0) | 19.50 / 43.95 | 21.22 / 44.04 | 25.30 / 43.59 | 22.15 / 44.50 |
| | ACT (0) | 13.67 / 42.23 | 15.64 / 42.48 | 18.31 / 43.68 | 18.73 / 43.75 |
| | SinkTrack (+1) | 20.51 / 44.93 | 21.19 / 44.94 | 25.75 / 44.08 | 22.72 / 44.81 |
| | StreamingLLM (+1) | 19.99 / 45.00 | 20.88 / 45.01 | 25.27 / 44.50 | 22.17 / 44.52 |
| | RESINK (0, Ours) | 20.58 / 45.03 | 22.35 / 45.10 | 25.37 / 44.54 | 22.50 / 45.70 |
| Nemotron-3.5-30B | Vanilla (0) | 16.37 / 43.77 | 19.08 / 44.47 | 18.54 / 45.08 | 23.25 / 45.18 |
| (Mamba-2, NoPE) | CaM (0) | — | 19.13 / 44.71 | 19.07 / 44.41 | 22.87 / 45.24 |
| | Comp-Token (+1) | 16.46 / 43.84 | 19.47 / 44.87 | 18.70 / 44.66 | 22.95 / 45.39 |
| | Zero-Val Sink (0) | 15.95 / 44.60 | 19.19 / 44.35 | 18.76 / 44.97 | 23.13 / 45.41 |
| | ACT (0) | 16.37 / 43.78 | 19.08 / 44.46 | 18.54 / 45.09 | 23.25 / 45.18 |
| | SinkTrack (+1) | 16.33 / 44.60 | 19.24 / 44.91 | 18.67 / 44.98 | 23.18 / 45.43 |
| | StreamingLLM (+1) | 16.20 / 45.07 | 19.38 / 44.78 | 18.70 / 45.44 | 23.22 / 45.20 |
| | RESINK (0, Ours) | 20.43 / 45.34 | 21.42 / 45.25 | 21.12 / 45.62 | 23.99 / 45.68 |

### 4.2. KV Eviction and Zero-KV Offloading

_Table 2._ **Dual-Channel Ablation on LongBench-QA (F1%, $n$=400).** Isolating only ShortConv (Ch. A) or recurrent state (Ch. B) fails; clearing both (RESINK) restores accuracy.

| Model | Unrep. | Ch. A | Ch. B | RESINK |
|---|---|---|---|---|
| (a) Pure 0-KV Prefix Offloading | | | | |
| Qwen3.8-27B | 1.53 | 2.47 | 2.20 | 31.33 |
| Qwen3.6-35B | 9.87 | 8.19 | 9.82 | 30.40 |
| Kimi-48B | 14.46 | 16.44 | 15.55 | 25.13 |
| Nemotron-30B | 23.79 | 22.02 | 24.92 | 33.37 |
| (b) Window@5% KV Eviction | | | | |
| Qwen3.8-27B | 12.81 | 14.58 | 12.39 | 29.32 |
| Qwen3.6-35B | 13.00 | 14.26 | 14.77 | 28.63 |
| Kimi-48B | 15.01 | 17.02 | 16.27 | 26.65 |
| Nemotron-30B | 27.32 | 27.24 | 28.03 | 32.91 |

Table 1 reports six-task LongBench (Bai et al., 2024) QA and RepoBench-P under 0-KV and three 5% eviction policies. Zero-slot patches (CaM, Zero-Val Sink, and ACT) act only inside softmax attention, leaving the carried recurrent state intact. That carried state suppresses sequence-start activations, so the boundary token never produces the high-norm sink key that softmax heads expect. StreamingLLM and SinkTrack supply an external sink by pinning the first prefix token, but RoPE rotation over a long evicted prefix weakens its score against late queries. RESINK instead isolates the recurrent state at the boundary, forming a fresh sink at the query start with zero extra KV slots. On Qwen models, RESINK ranks first on most columns.

The gap is widest on Nemotron, where Mamba-2 layers outnumber softmax layers. Patching sparse KV slots leaves the Mamba-2 boundary state untouched, so every softmax-only patch stalls near Vanilla. Isolating the Mamba-2 boundary in RESINK beats all baselines on every QA and code column. On Kimi, NoPE avoids positional decay on the pinned token: SinkTrack scores slightly higher on ValueDiff@5% and SnapKV@5% QA, while RESINK leads 0-KV, Window@5%, and all code columns. Appendix Table 8 extends this protocol to TOVA, R-KV, and H2O at 5%, alongside Tail-Replay comparisons in Appendix Table 9. Those $O(L^2)$ score evictors run 1.9× slower at 32K and naturally keep token 0, yet RESINK still leads QA on 9/12 cells.

Sink formation requires the boundary token to reach softmax layers with a clean sequence-start state. If either the short convolution (Channel A) or the recurrent matrix (Channel B) leaks prefix state into the residual stream, the token still behaves like an interior step. In Table 2, isolating Channel A alone under 0-KV gives 2.47% on Qwen3.8 and Channel B alone gives 2.20%; clearing both together restores 31.33%. Qwen3.6, Kimi and Nemotron follow the same pattern under both 0-KV and Window@5%.

### 4.3. Dynamic Sparse-Attention Routing

Dynamic sparse-attention routers lose the boundary sink even when the full KV cache remains in memory. Whenever top-$k$ routing skips the initial block, softmax heads lose their sequence-start sink while carried recurrent state prevents surviving blocks from forming a new one. Under MoBA, Block-0 miss rates climb from 45%–50% at 1K to 84.8%–88.8% at 16K (Figure 4(c)), so dynamic routers drop the initial sink block on nearly nine in ten long queries. Table 3 applies training-free MoBA (Lu et al., 2025), NSA (Yuan et al., 2025), and Top-K DSA (DeepSeek-AI, 2025) routing across four hybrid models on LongBench-QA. At the same routing budget, zero-slot RESINK improves all 12 model-router pairs over Vanilla, led by +6.03 on Nemotron under NSA, +5.81 on Qwen3.6 under Top-K DSA, and +4.02 on GLM-5.3 under NSA.

_Table 3._ **Dynamic Sparse-Attention Routing on LongBench-QA ($n$=400, F1%).** Boundary repair across MoBA, NSA, and Top-K DSA on four hybrid models with zero extra KV slots.

| Model | Method | MoBA ($B$=16) | NSA (Val-Idx) | Top-K DSA |
|---|---|---|---|---|
| Qwen3.8-27B | Vanilla | 26.51 | 30.79 | 31.76 |
| | +RESINK | 30.29 (↑3.78) | 35.27 (↑4.48) | 34.74 (↑2.98) |
| Qwen3.6-35B-A3B | Vanilla | 20.80 | 20.37 | 23.57 |
| | +RESINK | 24.80 (↑4.00) | 22.75 (↑2.38) | 29.38 (↑5.81) |
| Nemotron-3.5-30B | Vanilla | 34.43 | 27.34 | 34.47 |
| | +RESINK | 35.42 (↑0.99) | 33.37 (↑6.03) | 36.00 (↑1.53) |
| GLM-5.3-Flash | Vanilla | 37.05 | 33.51 | 38.58 |
| | +RESINK | 37.07 (↑0.02) | 37.53 (↑4.02) | 39.36 (↑0.78) |

_Table 4._ **Ultra-Long Context Scaling (4K → 1M Tokens) on Qwen3.8-27B. (a)** Continuous PG-19 cumulative perplexity under a rolling 4K window (↓); green arrows show reduction vs. the best baseline. **(b)** RULER 0-KV gold NLL / loop rate (↓), alongside $O(1)$ state compression and wakeup speedup vs. Full-KV.

| (a) Continuous PG-19 Cumulative Perplexity (Rolling 4K Window, ↓) | | | | | | |
|---|---|---|---|---|---|---|
| Method | 4K | 32K | 128K | 256K | 512K | 1M |
| Vanilla | 11.24 | 10.87 | 15.51 | 17.49 | 20.35 | 18.66 |
| CaM | 11.24 | 10.87 | 15.49 | 17.49 | 20.35 | 18.67 |
| Comp-Token | 11.24 | 10.88 | 15.51 | 17.52 | 20.37 | 18.67 |
| Zero-Val Sink | 11.24 | 10.85 | 15.22 | 17.20 | 19.75 | 17.44 |
| StreamingLLM | 11.24 | 10.21 | 12.75 | 15.02 | 17.09 | 15.30 |
| SinkTrack | 11.24 | 10.21 | 12.75 | 15.00 | 17.08 | 15.29 |
| RiRoPE-Infer | 11.24 | 10.19 | 11.66 | 13.67 | 15.98 | 14.05 |
| RESINK | 11.24 | 10.19 | 10.81 (↓0.85) | 11.75 (↓1.92) | 13.10 (↓2.88) | 11.40 (↓2.65) |

| (b) Official 13-Task RULER 32K → 1M ($n$=3,380): 0-KV Gold NLL (↓) / Loop% (↓) and $O(1)$ System Scaling | | | | |
|---|---|---|---|---|
| Method | 32K | 128K | 512K | 1M |
| Vanilla | 10.80 / 28.9% | 8.72 / 55.9% | 7.15 / 81.5% | 7.02 / 80.3% |
| Comp-Token | 10.76 / 29.7% | 8.70 / 57.4% | 7.15 / 81.9% | 7.00 / 81.7% |
| Zero-Val Sink | 6.49 / 25.8% | 6.42 / 24.2% | 6.09 / 40.8% | 6.08 / 65.4% |
| SinkTrack | 4.70 / 2.2% | 4.89 / 6.2% | 4.81 / 11.5% | 4.79 / 11.5% |
| StreamingLLM | 4.70 / 2.6% | 4.88 / 5.8% | 4.81 / 11.5% | 4.80 / 14.4% |
| RESINK | 3.48 / 0.1% | 3.54 / 0.1% | 3.49 / 0.0% | 3.48 / 0.0% |
| State Comp. / Wakeup | 29.4× / 28.9× | 114.8× / 115.6× | 456.1× / 480.6× | 911.2× / 964.9× |

_Figure 4._ **Scaling Across Prefix Length, Dialogue Turns, and Routing Horizon. (a)** KL recovery vs. cold start across evicted prefix lengths on Qwen3.6-35B. **(b)** Multi-turn repetition loop rate over 24 dialogue turns on Qwen3.6-35B. **(c)** Block-0 miss rate vs. context length under training-free MoBA ($B$=16).

### 4.4. Long-Context Scaling up to 1M Tokens

Figure 4(a–b) shows how boundary errors compound with prefix length and dialogue depth. As evicted prefixes grow from 1K to 16K on Qwen3.6, RoPE decay pushes StreamingLLM KL recovery below a cold start past 4K, whereas RESINK stays positive (+5.2%). Across 24 dialogue turns, unrepaired carried state drives repetition loops to 50.0%; RESINK holds 0.0% on every turn.

Table 4(a) extends this test to 1M tokens on PG-19 (Rae et al., 2020) using Qwen3.8 with a rolling 4K KV window. Without boundary repair, Vanilla, CaM, Comp-Token, and Zero-Val Sink climb from 11.24 at 4K to 17.44–18.67 perplexity at 1M. StreamingLLM and SinkTrack hold drift down at 32K, but RoPE decay on the pinned initial token pushes their 1M perplexity to 15.30 and 15.29. RiRoPE-Infer re-indexes the pinned token’s RoPE phase yet still drifts to 14.05, because carried GDN state continues to distort the local window boundary. RESINK rebuilds a fresh sink at each window step with zero extra KV slots and holds 1M perplexity at 11.40, close to its 4K value of 11.24.

Table 4(b) evaluates all 13 RULER (Hsieh et al., 2024) tasks from 32K to 1M tokens under 0-KV offloading. While a fixed 72 MB state cannot replace sparse KV for random needle lookup, it lifts 0-KV RULER-QA accuracy from 0.7% under Vanilla and 7.3% under StreamingLLM to 21.3% with RESINK. Across all 13 tasks, Vanilla, Comp-Token, and Zero-Val Sink reach 65.4%–81.7% loops by 1M, and RoPE decay drives StreamingLLM and SinkTrack from 2.2%–2.6% at 32K to 14.4% and 11.5% at 1M. RESINK records the lowest gold NLL at every scale and holds 0.0% loops at 512K and 1M, while shrinking saved cache by 911.2× and speeding up wakeup by 964.9×; Appendix Table 10 adds the full 6-tier SWA-2K results.

### 4.5. Multimodal Long-Video and Mid-CoT Eviction

In long-video inputs, visual tokens dominate over 90% of the prefill KV cache while 3D M-RoPE amplifies positional decay on pinned initial tokens. Table 5(a) tests Video-MME and MLVU on Qwen3.8 and Qwen3.6 under 0-Vis-KV offloading and three 10% visual KV policies. Dropping all visual KV under 0-Vis-KV leaves visual history inside the fixed-size GDN state, yet carried-state sink loss pushes Qwen3.8 down to 33.78% on Video-MME and 32.07% on MLVU, near four-way chance. Pure-attention VLM patches such as VAR and LSG give zero gain under 0-Vis-KV because they leave that carried GDN state untouched. Isolating the visual-to-text boundary in RESINK restores 52.59% and 58.77% with zero visual KV slots and retains over 84% of Full-KV accuracy. On Qwen3.6, RESINK beats +1-slot StreamingVLM by +2.3 points on both 0-Vis-KV benchmarks and also leads both Win@10% columns. Under VisCache and InfiniPot-V, which already keep early visual tokens, RESINK edges ahead on Video-MME VisCache while trailing slightly on InfiniPot-V and MLVU.

Table 5(b) tests sliding-window eviction during decoding, where early reasoning tokens are dropped mid-chain inside native `<think>` traces on Qwen3.8. Across GSM8K, MATH-500, and HumanEval, unrepaired eviction drops mean accuracy to 67.34% with a 17.2% average loop rate. Because mid-chain truncation removes the initial token while GDN state stays active, Zero-Val Sink reaches only 68.04% and +1-slot StreamingLLM reaches 70.70%. RESINK ranks first on all three benchmarks at 72.21% mean accuracy with zero extra KV slots and cuts Vanilla’s loop rate nearly in half to 9.2%.

_Table 5._ **Multimodal Long-Video and Mid-CoT KV Eviction. (a)** Video-MME ($n$=2,700) and MLVU ($n$=2,173) accuracy (%) across four visual KV budgets (10% retention for Win, VisCache, and InfiniPot-V). **(b)** Mid-CoT sliding-window eviction inside native `<think>` traces on Qwen3.8-27B, reporting score (%) / loop rate (%, ↓).

| Model | Method | Video-MME (n=2,700) 0-Vis-KV | Win@10% | VisCache | InfiniPot-V | MLVU (n=2,173) 0-Vis-KV | Win@10% | VisCache | InfiniPot-V |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | Full-KV Oracle | 62.45% | | | | 67.10% | | | |
| | Vanilla | 33.78 | 50.41 | 55.78 | 57.85 | 32.07 | 56.24 | 61.90 | 62.40 |
| | Zero-Val Sink | 45.81 | 52.19 | 55.78 | 57.74 | 53.75 | 58.68 | 61.90 | 62.45 |
| | VAR | 33.78 | 51.00 | 56.11 | 58.18 | 32.07 | 56.19 | 61.39 | 61.62 |
| | LSG | 33.78 | 50.63 | 55.96 | 56.85 | 32.07 | 55.73 | 61.34 | 62.04 |
| | StreamingVLM | 51.96 | 54.33 | 55.78 | 57.71 | 58.95 | 60.42 | 61.90 | 62.59 |
| | RESINK | 52.59 | 55.30 | 56.67 | 57.33 | 58.77 | 59.18 | 59.18 | 58.90 |
| Qwen3.6-35B | Full-KV Oracle | 67.41% | | | | 71.06% | | | |
| | Vanilla | 46.92 | 55.81 | 60.19 | 62.19 | 54.95 | 61.02 | 65.44 | 66.59 |
| | Zero-Val Sink | 49.33 | 55.45 | 60.19 | 62.41 | 57.34 | 60.88 | 65.44 | 66.04 |
| | VAR | 46.92 | 55.89 | 60.48 | 62.55 | 54.95 | 60.88 | 65.90 | 66.68 |
| | LSG | 46.92 | 55.52 | 59.52 | 61.89 | 54.95 | 60.74 | 64.24 | 65.30 |
| | StreamingVLM | 53.48 | 57.19 | 60.19 | 62.41 | 59.00 | 62.77 | 65.44 | 66.64 |
| | RESINK | 55.85 | 59.52 | 60.63 | 61.67 | 61.30 | 63.92 | 64.57 | 64.98 |

| Method | GSM8K (Acc, n=200) | MATH-500 (Acc, n=452) | HumanEval (pass@1, n=164) | 3-Bench Mean (↑) | Avg Loop (↓) |
|---|---|---|---|---|---|
| Vanilla | 86.00 / 4.5% | 54.43 / 28.1% | 61.58 / 18.9% | 67.34 | 17.2% |
| Zero-Val Sink | 85.50 / 1.0% | 53.98 / 17.7% | 64.64 / 8.5% | 68.04 | 9.1% |
| StreamingLLM | 86.00 / 0.5% | 55.97 / 13.3% | 70.12 / 8.5% | 70.70 | 7.4% |
| RESINK | 87.50 / 1.5% | 58.41 / 12.8% | 70.73 / 13.4% | 72.21 | 9.2% |

## 5. Conclusion

We analyzed why retaining valid recurrent states breaks attention sinks in hybrid language models. Upstream zero-state variance truncation creates a shared sink key and non-zero value bias that prefix carry-over strips across layers, while zero-value virtual sinks fail to restore the missing value coupling. Decoupling $t = 0$ boundary formation from $t \ge 1$ state propagation yields RESINK, a training-free primitive with zero-error layer-wise recovery and under 0.7% latency overhead. We hope RESINK will serve as a simple building block for decoupling recurrent and attention memory in future hybrid serving systems.

## References

- Bai, Y., Lv, X., Zhang, J., Lyu, H., Tang, J., Huang, Z., Du, Z., Liu, X., Zeng, A., Hou, L., Dong, Y., Tang, J., and Li, J. LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding. In _Proceedings of the Association for Computational Linguistics (ACL)_, 2024.
- Barbero, F., Álvaro Arroyo, Gu, X., Perivolaropoulos, C., Bronstein, M., Veličković, P., and Pascanu, R. Why do LLMs attend to the first token? _arXiv preprint arXiv:2504.02732_, 2025.
- Blakeman, A., Basant, A., Khattar, A., Renduchintala, A., Bercovich, A., Ficek, A., Bjorlin, A., Taghibakhshi, A., Deshmukh, A. S., Mahabaleshwarkar, A. S., et al. Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models. _arXiv preprint arXiv:2504.03624_, 2025.
- Cai, Z., Zhang, Y., Gao, B., Liu, Y., Liu, T., Lu, K., Xiong, W., Dong, Y., Chang, B., Hu, J., and Xiao, W. PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling. _arXiv preprint arXiv:2406.02069_, 2024.
- Cai, Z., Xiao, W., Sun, H., Luo, C., Zhang, Y., Wan, K., Li, Y., Zhou, Y., Chang, L.-W., Gu, J., Dong, Z., Anandkumar, A., et al. R-KV: Redundancy-aware KV Cache Compression for Reasoning Models. _arXiv preprint arXiv:2505.24133_, 2025.
- Chen, M., Tworek, J., Jun, H., Yuan, Q., Pinto, H. P. d. O., Kaplan, J., Edwards, H., Burda, Y., Joseph, N., Brockman, G., et al. Evaluating Large Language Models Trained on Code. _arXiv preprint arXiv:2107.03374_, 2021.
- Choi, J., Kim, J., Kim, S., Hong, S., and Park, J.-H. When sinks help or hurt: Unified framework for attention sink in large vision-language models. In _ECCV_, 2026.
- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., and Schulman, J. Training verifiers to solve math word problems. _arXiv preprint arXiv:2110.14168_, 2021.
- Dao, T. and Gu, A. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. _arXiv preprint arXiv:2405.21060_, 2024.
- DeepSeek-AI. Deepseek-v3.2: Pushing the frontier of open large language models. _arXiv preprint arXiv:2512.02556_, 2025.
- Dehghani, M., Djolonga, J., Mustafa, B., Padlewski, P., Heek, J., Gilmer, J., Steiner, A., Caron, M., Geirhos, R., Alabdulmohsin, I., Jenatton, R., Beyer, L., et al. Scaling Vision Transformers to 22 Billion Parameters. _arXiv preprint arXiv:2302.05442_, 2023.
- Dong, X., Fu, Y., Diao, S., Byeon, W., Chen, Z., Mahabaleshwarkar, A. S., Liu, S.-Y., Keirsbilck, M. V., Chen, M.-H., Suhara, Y., Lin, Y., Kautz, J., et al. Hymba: A Hybrid-head Architecture for Small Language Models. _arXiv preprint arXiv:2411.13676_, 2024.
- Feng, Y., Lv, J., Guo, H., Cao, Y., Zhou, S. K., and Xie, X. Criticalkv: Optimizing kv cache eviction from an output perturbation perspective. _arXiv preprint arXiv:2502.03805_, 2025.
- Fu, C., Dai, Y., Luo, Y., Li, L., Ren, S., Zhang, R., Wang, Z., Zhou, C., Shen, Y., Zhang, M., et al. Video-MME: The first-ever comprehensive evaluation benchmark of multi-modal LLMs in video analysis. In _CVPR_, 2025.
- Gim, I., Chen, G., seob Lee, S., Sarda, N., Khandelwal, A., and Zhong, L. Prompt Cache: Modular Attention Reuse for Low-Latency Inference. _arXiv preprint arXiv:2311.04934_, 2023.
- GLM-5 Team, Zeng, A., Lv, X., Hou, Z., Du, Z., Zheng, Q., et al. GLM-5: from vibe coding to agentic engineering. _arXiv preprint arXiv:2602.15763_, 2026.
- Glorioso, P., Anthony, Q., Tokpanov, Y., Golubeva, A., Shyam, V., Whittington, J., Pilault, J., and Millidge, B. The Zamba2 Suite: Technical Report. _arXiv preprint arXiv:2411.15242_, 2024a.
- Glorioso, P., Anthony, Q., Tokpanov, Y., Whittington, J., Pilault, J., Ibrahim, A., and Millidge, B. Zamba: A Compact 7B SSM Hybrid Model. _arXiv preprint arXiv:2405.16712_, 2024b.
- Gu, X., Pang, T., Du, C., Liu, Q., Zhang, F., Du, C., Wang, Y., and Lin, M. When Attention Sink Emerges in Language Models: An Empirical View. _arXiv preprint arXiv:2410.10781_, 2024.
- Hendrycks, D., Burns, C., Kadavath, S., Arora, A., Basart, S., Tang, E., Song, D., and Steinhardt, J. Measuring Mathematical Problem Solving With the MATH Dataset. In _Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks_, 2021.
- Hsieh, C.-P., Sun, S., Kriman, S., Acharya, S., Rekesh, D., Jia, F., Zhang, Y., and Ginsburg, B. RULER: What’s the Real Context Size of Your Long-Context Language Models? In _Conference on Language Modeling (COLM)_, 2024.
- Hu, J., Huang, W., Wang, W., Wang, H., Hu, T., Zhang, Q., Feng, H., Chen, X., Shan, Y., and Xie, T. EPIC: Efficient Position-Independent Caching for Serving Large Language Models. _arXiv preprint arXiv:2410.15332_, 2024.
- Jiang, H., Li, W., Zhou, Z., Pan, J., Pandey, S., and Liu, H. Sinkstate: On-the-fly svd of recurrent states for efficient hybrid llm serving. _arXiv preprint arXiv:2611.14246_, 2026.
- Kang, S., Kim, J., Kim, J., and Hwang, S. J. See what you are told: Visual attention sink in large multimodal models. In _ICLR_, 2025.
- Kim, M., Shim, K., Choi, J., and Chang, S. InfiniPot-V: Memory-constrained KV cache compression for streaming video understanding. In _NeurIPS_, 2025.
- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., and Stoica, I. Efficient Memory Management for Large Language Model Serving with PagedAttention. _arXiv preprint arXiv:2309.06180_, 2023.
- Lahoti, A., Li, K. Y., Chen, B., Wang, C., Bick, A., Kolter, J. Z., Dao, T., and Gu, A. Mamba-3: Improved sequence modeling using state space principles. In _International Conference on Learning Representations (ICLR)_, 2026.
- Li, J., Lou, J., and Li, J. GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs. _arXiv preprint arXiv:2610.14754_, 2026.
- Li, Y., Huang, Y., Yang, B., Venkitesh, B., Locatelli, A., Ye, H., Cai, T., Lewis, P., and Chen, D. SnapKV: LLM Knows What You are Looking for Before Generation. _arXiv preprint arXiv:2404.14469_, 2024.
- Lieber, O., Lenz, B., Bata, H., Cohen, G., Osin, J., Dalmedigos, I., Safahi, E., Meirom, S., Belinkov, Y., ShalevShwartz, S., Abend, O., Alon, R., et al. Jamba: A Hybrid Transformer-Mamba Language Model. _arXiv preprint arXiv:2403.19887_, 2024.
- Liu, X., Chen, G., and Wang, W. SinkTrack: Attention Sink based Context Anchoring for Large Language Models. In _International Conference on Learning Representations (ICLR)_, 2026a.
- Liu, Y., Qi, R., Wang, L., Wu, X., Chen, J., Jin, Y., Shao, J., and Li, X. LinearKV: One Cached State Suffices for Position-Independent Caching in Hybrid LLMs. _arXiv preprint arXiv:2608.11231_, 2026b.
- Liu, Y., Qi, R., Wu, X., Liu, P., and Chen, J. Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs. _arXiv preprint arXiv:2608.30310_, 2026c.
- Liu, Y., Wu, J., Liu, Y., Hu, J., Li, M., Chen, X., and Chen, W. HYPIC: Position-Independent Caching for Hybrid-Attention LLM Serving. _arXiv preprint arXiv:2607.01299_, 2026d.
- Lu, E., Jiang, Z., Liu, J., Du, Y., Jiang, T., Hong, C., Liu, S., He, W., Yuan, E., Wang, Y., Huang, Z., Yuan, H., et al. MoBA: Mixture of Block Attention for Long-Context LLMs. _arXiv preprint arXiv:2502.13189_, 2025.
- Miller, E. Attention is off by one. https://www.evanmiller.org/attention-is-off-by-one.html, 2023.
- Nguyen, A. X. Asymmetric virtual memory paging for hybrid mamba-transformer inference. _arXiv preprint arXiv:2605.22416_, 2026.
- Ning, R., Chabra, O., and Balakrishnan, H. Spool: Low-Latency Streaming Inference for Hybrid Vision-Language Models. _arXiv preprint arXiv:2611.23228_, 2026.
- Oren, M., Hassid, M., Yarden, N., Adi, Y., and Schwartz, R. Transformers are Multi-State RNNs. _arXiv preprint arXiv:2401.06104_, 2024.
- Pan, R., Wang, Z., Jia, Z., Karakus, C., Zancato, L., Dao, T., Wang, Y., and Netravali, R. Marconi: Prefix Caching for the Era of Hybrid LLMs. _arXiv preprint arXiv:2411.19379_, 2024.
- Park, J., Choi, J., and Lee, M. ValueDiff: Value-Geometric KV Cache Eviction for Sink-Suppressed LLMs. _arXiv preprint arXiv:2609.23314_, 2026.
- Qiu, Z., Wang, Z., Zheng, B., Huang, Z., Wen, K., Yang, S., Men, R., Yu, L., Huang, F., Huang, S., Liu, D., Zhou, J., et al. Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free. _arXiv preprint arXiv:2505.06708_, 2025.
- Qiu, Z., Huang, Z., Wen, K., Jin, P., Zheng, B., Zhou, Y., Huang, H., Wang, Z., Li, X., Zhang, H., Xu, Y., Lian, H., Zhang, S., Men, R., Zhang, J., Titov, I., Liu, D., Zhou, J., and Lin, J. A unified view of attention and residual sinks: Outlier-driven rescaling is essential for large language model training. In _Conference on Language Modeling (COLM)_, 2026.
- Rae, J. W., Potapenko, A., Jayakumar, S. M., and Lillicrap, T. P. Compressive Transformers for Long-Range Sequence Modelling. In _International Conference on Learning Representations (ICLR)_, 2020.
- Ramachandran, A., Neseem, M., Sakr, C., Venkatesan, R., Khailany, B., and Krishna, T. ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models. _arXiv preprint arXiv:2510.01290_, 2025.
- Ren, L., Liu, Y., Lu, Y., Shen, Y., Liang, C., and Chen, W. Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling. _arXiv preprint arXiv:2406.07522_, 2024.
- Sun, M., Chen, X., Kolter, J. Z., and Liu, Z. Massive activations in large language models. In _Conference on Language Modeling (COLM)_, 2024.
- Sun, S., Canziani, A., LeCun, Y., and Zhu, J. The Spike, the Sparse and the Sink: Anatomy of Massive Activations and Attention Sinks. _arXiv preprint arXiv:2603.05498_, 2026.
- Tang, H., Lin, Y., Lin, J., Han, Q., Ke, D., Hong, S., Yao, Y., and Wang, G. RazorAttention: Efficient KV Cache Compression Through Retrieval Heads. In _International Conference on Learning Representations (ICLR)_, 2025.
- Team, K., Zhang, Y., Lin, Z., Yao, X., Hu, J., Meng, F., Liu, C., Men, X., Yang, S., Li, Z., Li, W., Lu, E., et al. Kimi Linear: An Expressive, Efficient Attention Architecture. _arXiv preprint arXiv:2510.26692_, 2025.
- Wang, L., Li, Z., and Zhu, G. VisCache: Visual KV cache pruning for efficient vision large language model inference. _arXiv preprint arXiv:2608.24063_, 2026.
- Xiao, G., Tian, Y., Chen, B., Han, S., and Lewis, M. Efficient Streaming Language Models with Attention Sinks. _arXiv preprint arXiv:2309.17453_, 2023.
- Xiao, G., Tang, J., Zuo, J., Guo, J., Yang, S., Tang, H., Fu, Y., and Han, S. Duoattention: Efficient long-context llm inference with retrieval and streaming heads. In _International Conference on Learning Representations (ICLR)_, 2025.
- Xu, R., Xiao, G., Chen, Y., He, L., Lu, Y., and Han, S. StreamingVLM: Real-time understanding for infinite video streams. _arXiv preprint arXiv:2510.09608_, 2026.
- Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Gao, C., Huang, C., Lv, C., Zheng, C., Liu, D., et al. Qwen3 Technical Report. _arXiv preprint arXiv:2505.09388_, 2025.
- Yang, S., Kautz, J., and Hatamizadeh, A. Gated Delta Networks: Improving Mamba2 with Delta Rule. _arXiv preprint arXiv:2412.06464_, 2024.
- Yao, J., Li, H., Liu, Y., Ray, S., Cheng, Y., Zhang, Q., Du, K., Lu, S., and Jiang, J. CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion. _arXiv preprint arXiv:2405.16444_, 2024.
- Yu, Z., Wang, Z., Fu, Y., Shi, H., Shaikh, K., and Lin, Y. C. Unveiling and Harnessing Hidden Attention Sinks: Enhancing Large Language Models without Training through Attention Calibration. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_, 2024.
- Yuan, J., Gao, H., Dai, D., Luo, J., Zhao, L., Zhang, Z., Xie, Z., Wei, Y. X., Wang, L., Xiao, Z., Wang, Y., Ruan, C., et al. Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention. _arXiv preprint arXiv:2502.11089_, 2025.
- Zhang, Y., Du, Y., Luo, G., Zhong, Y., Zhang, Z., Liu, S., and Ji, R. CaM: Cache Merging for Memory-efficient LLMs Inference. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_, 2024.
- Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian, Y., Ré, C., Barrett, C., Wang, Z., and Chen, B. H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. _arXiv preprint arXiv:2306.14048_, 2023.
- Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., and Sheng, Y. SGLang: Efficient Execution of Structured Language Model Programs. _arXiv preprint arXiv:2312.07104_, 2023.
- Zhou, J., Shu, Y., Zhao, B., Wu, B., Liang, Z., Xiao, S., Qin, M., Yang, X., Xiong, Y., Zhang, B., Huang, T., and Liu, Z. MLVU: Benchmarking multi-task long video understanding. In _CVPR_, 2025.
- Zhu, L., Qiu, Z., Li, Z., Wan, Z., Che, T., Li, H., Liang, T., Gu, H., Guo, Z., King, I., and Liang, L. Native Position Reindexing for Sparse Attention. _arXiv preprint arXiv:2611.37952_, 2026.
- Zuo, J., Velikanov, M., Chahed, I., Belkada, Y., Rhayem, D. E., Kunsch, G., Hacid, H., Yous, H., Farhat, B., Khadraoui, I., et al. Falcon-H1: A Family of Hybrid-Head Language Models Redefining Efficiency and Performance. _arXiv preprint arXiv:2507.22448_, 2025.

## Technical Appendix

- **A** Mathematical Proofs
- **A.1** Proof of Proposition 1 (Second-Order Variance-Truncation Shift)
- **A.2** Induction Proof of Proposition 2 (Exact Zero-Error Boundary Recovery)
- **B** Cross-Vendor Mechanistic Audits and Layer Probes
- **C** Experimental Setup and Evaluation Details
- **D** Extended Experimental Results
- **D.1** Extended Eviction Backbones and Tail-Replay Comparisons
- **D.2** Complete 4K → 1M Long-Context Breakdown (PG-19 and RULER)
- **D.3** Extended Multimodal, Mid-CoT, and Structural Stability Evaluation
- **D.4** Continuous Batching and Production Engine Serving
- **E** Verbatim Qualitative Case Studies

## A. Mathematical Proofs

### A.1. Proof of Proposition 1 (Second-Order Variance-Truncation Shift)

Consider channel $c$ of an unbiased causal depthwise short convolution of width $W$. Comparing a clean zero-state boundary ($C_{\mathrm{pre}} = \mathbf{0}$) against a carried-state boundary ($C_{\mathrm{pre}} \neq \mathbf{0}$), the pre-activation at $t = 0$ is

$$
u_{0,c}^{\mathrm{clean}} = w_{c,0} z_{0,c}, \qquad u_{0,c}^{\mathrm{dirty}} = \sum_{m=0}^{W-1} w_{c,m} z_{-m,c}. \tag{14}
$$

Given $\mathbb{E}[z_{t,c}] = 0$, $\mathbb{E}[z_{t,c}^2] = \sigma_c^2$, and $\mathbb{E}[z_{p,c} z_{r,c}] = 0$ for $p \neq r$, linearity of expectation gives $\mathbb{E}[u_{0,c}^{\mathrm{clean}}] = \mathbb{E}[u_{0,c}^{\mathrm{dirty}}] = 0$, while cross-terms vanish in the second moment:

$$
\mathbb{E}\!\left[(u_{0,c}^{\mathrm{clean}})^2\right] = w_{c,0}^2 \sigma_c^2, \qquad \mathbb{E}\!\left[(u_{0,c}^{\mathrm{dirty}})^2\right] = \left(w_{c,0}^2 + \sum_{m=1}^{W-1} w_{c,m}^2\right)\sigma_c^2. \tag{15}
$$

For $\mathrm{SiLU}(u) = u(1 + e^{-u})^{-1}$, evaluating derivatives at $u = 0$ yields $\mathrm{SiLU}(0) = 0$, $\mathrm{SiLU}'(0) = \frac{1}{2}$, $\mathrm{SiLU}''(0) = \frac{1}{2}$, and $\mathrm{SiLU}'''(0) = 0$, giving the Taylor expansion

$$
\mathrm{SiLU}(u) = \frac{1}{2}u + \frac{1}{4}u^2 + O(u^4). \tag{16}
$$

Substituting Eqs. (14)–(15) into Eq. (16) and taking expectations cancels the linear term $\frac{1}{2}\mathbb{E}[u] = 0$:

$$
\mathbb{E}\!\left[\mathrm{SiLU}(u_{0,c}^{\mathrm{clean}}) - \mathrm{SiLU}(u_{0,c}^{\mathrm{dirty}})\right] = -\frac{\sigma_c^2}{4}\sum_{m=1}^{W-1} w_{c,m}^2 + O(\sigma_c^4) < 0, \tag{17}
$$

whenever $\sum_{m=1}^{W-1} w_{c,m}^2 > 0$, establishing Eq. (5). □

### A.2. Induction Proof of Proposition 2 (Exact Zero-Error Boundary Recovery)

Let $h_0^{(l)}(\mathrm{clean})$ denote the residual stream at $\mathrm{pos} = 0$ entering layer $l$ when processing $X$ from a cold start ($(C_{\mathrm{pre}}, S_{\mathrm{pre}}) = (\mathbf{0}, \mathbf{0})$, $M = 0$), and let $h_0^{(l)}(\mathrm{resink})$ denote the corresponding vector under RESINK with arbitrary $(C_{\mathrm{pre}}, S_{\mathrm{pre}})$ and $M \ge 0$.

**Base case ($l = 0$).** Token embeddings depend strictly on $x_0$, so $h_0^{(0)}(\mathrm{resink}) = h_0^{(0)}(\mathrm{clean})$.

**Inductive step ($l \to l + 1$).** Assume $h_0^{(l)}(\mathrm{resink}) = h_0^{(l)}(\mathrm{clean})$.

**Case 1 (Linear / SSM / ShortConv layer $l$).** By Rule 1 (Channel A), zero left-padding ($C_{\mathrm{pre}}^{(l)} \mapsto \mathbf{0}$) ensures that $(q_0^{(l)}, k_0^{(l)}, v_0^{(l)}, \beta_0^{(l)})$ depend only on $h_0^{(l)}$. By Rule 2 (Channel B), the boundary readout

$$
o_0^{(l)} = \beta_0^{(l)} \left((k_0^{(l)})^\top q_0^{(l)}\right) v_0^{(l)} \tag{18}
$$

(or the analogous zero-state readout in SSM and ShortConv layers) removes all dependence on $S_{\mathrm{pre}}^{(l)}$. Since normalization, output projection, residual addition, and MLP are token-wise, $h_0^{(l+1)}(\mathrm{resink}) = h_0^{(l+1)}(\mathrm{clean})$.

**Case 2 (Full-Attention layer $l$).** Since $h_0^{(l)}(\mathrm{resink}) = h_0^{(l)}(\mathrm{clean})$, the entry RMSNorm and linear projections recover identical pre-RoPE boundary keys and values:

$$
\left(k_0^{(l),\mathrm{resink}}, v_0^{(l),\mathrm{resink}}\right) = \left(k_0^{(l),\mathrm{clean}}, v_0^{(l),\mathrm{clean}}\right). \tag{19}
$$

By Rule 3, $\mathrm{mask}[0, :M] = \mathrm{False}$, restricting $\mathrm{pos} = 0$ to self-attention over $(q_0^{(l)}, k_0^{(l)}, v_0^{(l)})$. Under RoPE, the self-attention inner product is strictly invariant to absolute position offset $p$:

$$
\left\langle R_{\theta,p} q_0^{(l)}, R_{\theta,p} k_0^{(l)}\right\rangle = \left\langle q_0^{(l)}, k_0^{(l)}\right\rangle, \tag{20}
$$

while under NoPE, position offsets do not enter attention. Thus the self-attention output equals $v_0^{(l)}$ identically, yielding $h_0^{(l+1)}(\mathrm{resink}) = h_0^{(l+1)}(\mathrm{clean})$.

By induction over all layers $l \in \{0, \ldots, L - 1\}$,

$$
\left\|h_0^{(l)}(\mathrm{resink}) - h_0^{(l)}(\mathrm{clean})\right\|_\infty = 0, \tag{21}
$$

and pre-RoPE $(k_0^{(l)}, v_0^{(l)})$ match exactly at every attention layer. □

## B. Cross-Vendor Mechanistic Audits and Layer Probes

Across 8 vendors and 13 models evaluated on $N = 64$–80 raw ordinary English word cuts (zero special tokens), Figure 3(a) plots seven primary hybrids and Figure 5 reports the layer-by-layer trajectories for the six remaining models:

- **Kimi-Linear-48B-A3B** (Moonshot) (Team et al., 2025): 27-layer hybrid combining 3-convolution KDA with NoPE MLA and 256-expert MoE (Figure 3(a)).
- **Nemotron-H-4B-Base** (NVIDIA) (Blakeman et al., 2025): 52-layer Base hybrid combining Mamba-2 (Dao & Gu, 2024) with NoPE GQA (Figure 3(a)).
- **Falcon-H1-1.5B** (TII) (Zuo et al., 2025): 36-layer parallel Mamba-2 and RoPE attention hybrid (Figure 3(a)).
- **Granite-4.0-H-350M / 1B** (IBM): 32-layer and 40-layer Mamba-2 (Dao & Gu, 2024) plus NoPE GQA hybrids (Figure 3(a) and Figure 5).
- **Zamba2-1.2B** (Zyphra) (Glorioso et al., 2024a): Mamba-2 backbone interleaved with shared RoPE attention blocks and LoRA adapters (Figure 3(a)).
- **Qwen3.5-4B / 9B / 9B-Base, Qwen3.6-35B-A3B, and Qwen3.8-27B** (Alibaba) (Yang et al., 2025; 2024; Qiu et al., 2025): 32-layer (Qwen3.5), 40-layer 256-expert MoE (Qwen3.6), and 64-layer (Qwen3.8) Gated DeltaNet plus Gated RoPE attention hybrids (Figure 3(a) and Figure 5).
- **Jamba-Reasoning-3B** (AI21) (Lieber et al., 2024): Mamba-1 (S6) plus QK-Norm attention and MoE control (Figure 5).
- **LFM2-1.2B** (LiquidAI): 16-layer pure 3-tap ShortConv control with zero recurrent state ($S \equiv 0$; Figure 5).

Table 6 dissects the FFN boundary-detector neurons behind this anchor. To test whether a zero-value virtual sink can replace the missing boundary value, Table 7 runs a controlled probe on eight HotpotQA slices, each with a 256-token evicted prefix and a $T = 64$ continuation. At every full-attention layer, we zero only $v_0$ while holding $k_*$ and $\pi_0$ fixed, and compare against the identical forward pass with non-zero $v_0$. We report relative $L_2$ error for attention outputs $\Delta\mathrm{Attn}$, post-attention residuals $\Delta h_{\mathrm{mid}}$, and next-layer linear projections $(q_t, k_t, v_t)$; mean absolute difference for the write and decay gates $|\Delta\beta_t|$ and $|\Delta\alpha_t|$; and relative Frobenius norm for the recurrent state $S_t$ at $t \in \{1, 16, 63\}$. On pure-attention Qwen3-4B, single-layer shifts are large, yet no downstream linear layer accumulates them. This explains why a scalar zero-value virtual sink works on sparse pure-attention models such as DeepSeek-V4-Flash. On hybrids such as Kimi-Linear-48B-A3B and Qwen3.5, carried states strip the endogenous anchor, dropping Kimi-Linear’s sink probability from 96.6% to 3.7% before RESINK restores 99.5% at 0.0 boundary error, and zeroing $v_0$ drives persistent drift in $S_t$.

_Figure 5._ **Layer-Wise Pure-Word Boundary Geometry for the Six Remaining Cross-Vendor Models.** Complementing the seven architectures in Figure 3(a), each panel tracks first-token hidden-state Rank-1 consistency ($H_0$ Rank-1, %) across network layers under Clean zero state, Polluted carried prefix state, and RESINK (exact 0.0 numerical error at $t$=0). Second-generation hybrids (Qwen3.5 GDN and Granite-1B Mamba-2) recover +45% to +63% Rank-1 consistency, whereas Mamba-1 (Jamba-3B) and pure short-convolution (LFM2-1.2B) controls stay below 28% Rank-1 while still recovering boundary sink attention probability (annotated in each panel).

_Table 6._ **Layer-Interior FFN Boundary-Neuron Dissection ($N$ = 64 Distinct Ordinary English Words, Zero Special Tokens).** A single specialized FFN neuron accounts for up to 97.8% of the entire layer’s boundary shift under clean zero state yet turns off under prefix state carry-over and on interior tokens.

| Model & Layer | Top Neuron | Clean ($t$ = 0) | Polluted ($t$ = 0) | Interior ($t$ = 24) | Share of ΔFFN | cos(sign($a$)$d_{j*}$, $\mathbf{u}_1$) |
|---|---|---|---|---|---|---|
| Qwen3.5-4B L6 ($M$ = 9,728) | Neuron #188 | −66.64 ± 1.96 | −0.086 | −0.078 | 97.8% (22.90/23.41) | 0.9942 |
| Falcon-H1-1.5B L3 | Neuron #4452 | +6323.0 | +0.621 | +254.2 | Dominant spike ($L_2$: 90 → 2742) | 0.9903 |

_Table 7._ **Layer-Wise Zero-Value Virtual Sink ($v_0 = 0$) Coupling Probe (HotpotQA, $n$=8, 0-KV, $T$=64).** Zeroing only $v_0$ shifts attention outputs and residuals in both model families relative to the identical forward pass with non-zero $v_0$. In hybrids, these residual shifts enter the next linear layer and accumulate into persistent drift in $S_t$ through $t = 63$.

| Model (Type) | ΔAttn (Mean/Max) | Δ$h$mid (Mean/Max) | Next Δ($q, k, v$) | \|Δ$\beta_t$\| (Mean/Max) | \|Δ$\alpha_t$\| (Mean/Max) | $S_t$ ($t$=1) | $S_t$ ($t$=16) | $S_t$ ($t$=63) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B (Pure Attn) | 77.31 / 95.92% | 64.51 / 101.39% | — | — | — | — | — | — |
| Qwen3.5-4B (Hybrid) | 39.84 / 59.55% | 19.98 / 25.41% | 15.5 / 16.0 / 15.8% | 0.0309 / 0.0478 | 0.0088 / 0.0144 | 6.85% | 14.62% | 13.80% |
| Qwen3.5-9B (Hybrid) | 36.14 / 55.57% | 15.04 / 20.81% | 13.5 / 14.7 / 15.3% | 0.0305 / 0.0549 | 0.0088 / 0.0163 | 7.03% | 14.95% | 13.74% |

## C. Experimental Setup and Evaluation Details

**Model Specifications.** Our main benchmarks cover five flagship hybrids from four vendors: Qwen3.8-27B (64L Gated DeltaNet + Gated RoPE Attention) and Qwen3.6-35B-A3B (40L GDN + 256-expert MoE + Gated RoPE Attention) (Yang et al., 2025; 2024), Kimi-Linear-48B-A3B (27L 3-Conv KDA + NoPE MLA, 256-expert MoE) (Team et al., 2025), Nemotron-3.5-30B (52L Mamba-2 + NoPE GQA) (Blakeman et al., 2025), and GLM-5.3-Flash (47L DSA/Linear + NoPE MLA) (GLM-5 Team et al., 2026). Smaller-scale, edge, and pure-attention controls include Qwen3.5-2B/4B/9B/27B, Qwen3-4B/30B, DeepSeek-V4-Flash, and the 13 cross-vendor architectures listed in Appendix B.

**Benchmarks and Decoding Protocol.** All evaluations use deterministic greedy decoding at temperature = 0. Main-body Table 1 evaluates all six official English LongBench (Bai et al., 2024) QA tasks (NarrativeQA, Qasper, HotpotQA, 2WikiMQA, and MuSiQue at $n$=200 each, plus MultiFieldQA-en at $n$=150, totaling 1,150 QA items) alongside RepoBench-P ($n$=500, official Edit Similarity), for 1,650 samples per model. Ultra-long scaling uses continuous clean-prose PG-19 (Rae et al., 2020) from 4K to 1M with a rolling 4K window, and all 13 official RULER (Hsieh et al., 2024) tasks from 32K to 1M (56 samples/task at 32K–256K, 20 at 512K, and 16 at 1M, totaling 3,380 samples) under both 0-KV and SWA-2K. Multimodal video benchmarks use official Video-MME (Fu et al., 2025) ($n$=2,700, 900 per Short/Medium/Long tier) and MLVU (Zhou et al., 2025) ($n$=2,173). Mid-CoT eviction evaluates GSM8K (Cobbe et al., 2021) ($n$=200), MATH-500 (Hendrycks et al., 2021) ($n$=452), and full executable HumanEval (Chen et al., 2021) ($n$=164, sandboxed pass@1).

**Degenerate Repetition Loop Rate.** For any generated sequence of at least 16 tokens, let $r_4 = |\mathrm{set}(4\text{-grams})|/|4\text{-grams}|$ denote its unique 4-gram ratio. We flag a generation as a degenerate repetition loop if $r_4 < 0.55$, or if generation stops without an end-of-sequence token (stop reason != eos) and $r_4 < 0.72$.

**KL Recovery %.** For the additional LoCoMo+DocQA+Needle comparison in Table 9, we report

$$
\mathrm{KL\ Recovery} = 100 \times \left(1 - \frac{D_{\mathrm{KL}}(p_{\mathrm{full}} \| p_{\mathrm{evict}})}{D_{\mathrm{KL}}(p_{\mathrm{full}} \| p_{\mathrm{no\text{-}ctx}})}\right), \tag{22}
$$

where $p_{\mathrm{full}}$ and $p_{\mathrm{no\text{-}ctx}}$ are the full-KV and context-free next-token distributions. Higher values are better, and negative values indicate larger divergence than dropping the prefix altogether.

**Serving Environment and Kernel Implementation.** Splitting $t = 0$ and $t \ge 1$ into two Flash-Linear-Attention (FLA) calls incurs 17.0%–28.7% operator latency overhead. Instead, our runtime hook launches the standard FLA chunk kernel once over $[1..T - 1]$ from $S_{\mathrm{pre}}$ and computes the single-token rank-1 readout $O[\mathrm{pos}_0]$ via a lightweight $(B, H)$-grid Triton kernel, keeping latency overhead under 0.7% (and running up to 3.09% faster at $B = 64$ by avoiding prefix-buffer concatenation). Production serving experiments run on unmodified vLLM 0.29.0 (Kwon et al., 2023) and SGLang 0.5.16 (Zheng et al., 2023) without modifying model weights or paged-cache layouts.

## D. Extended Experimental Results

### D.1. Extended Eviction Backbones and Tail-Replay Comparisons

Complementing main-body Table 1, Table 8 extends the same 1,650-sample official LongBench protocol to the three remaining 5% attention-score evictors, TOVA, R-KV, and H2O, completing the seven-backbone sweep. Because these score-based evictors accumulate explicit $O(L^2)$ attention scores, their 32K prefill-and-evict latency exceeds 7.2 s on 2×H800, making them costly to deploy. Pairing RESINK with simpler, FlashAttention-friendly policies in Table 1 matches or outperforms them: on Qwen3.6-35B, RESINK with pure 0-KV or Window@5% already beats Vanilla TOVA and R-KV, and on Qwen3.8-27B, RESINK with SnapKV@5% exceeds both without quadratic score tracking. Even on these score-based evictors themselves, zero-slot RESINK still ranks first on 9 of 12 QA columns in Table 8.

Table 9 adds a Window@5% comparison on LoCoMo+DocQA+Needle against hybrid Tail-Replay (Liu et al., 2026c) and 4-sink in-cache RoPE-reindexed StreamingLLM (Xiao et al., 2023). Tail-Replay replays the prefix tail to approximate $S_{\mathrm{pre}}$ for prefix caching, but under KV eviction it discards early prefix memory while still passing a non-zero boundary state.

_Table 8._ **Extended Official LongBench Four-Model Sweep on Attention-Score Evictors (1,650 Samples/Model).**

| Model | Method | TOVA@5% (7.28 s / 249 MB) | R-KV@5% (7.49 s / 249 MB) | H2O@5% (7.21 s / 249 MB) |
|---|---|---|---|---|
| Qwen3.8-27B | Vanilla | 21.13 / 56.17 | 20.30 / 56.87 | 30.03 / 56.92 |
| (GDN, RoPE) | CaM | 21.56 / 56.22 | 20.57 / 56.67 | 30.23 / 56.67 |
| | Comp-Token | 20.97 / 55.80 | 19.84 / 56.86 | 29.93 / 56.89 |
| | Zero-Val Sink | 19.36 / 55.93 | 19.63 / 54.10 | 29.11 / 57.01 |
| | ACT | 19.97 / 55.37 | 19.41 / 56.43 | 27.56 / 56.11 |
| | SinkTrack | 21.09 / 56.20 | 21.18 / 56.43 | 29.74 / 56.71 |
| | StreamingLLM | 21.31 / 55.95 | 20.48 / 56.93 | 30.02 / 56.87 |
| | RESINK | 21.92 / 56.63 | 21.55 / 56.72 | 30.77 / 56.71 |
| Qwen3.6-35B-A3B | Vanilla | 17.18 / 52.55 | 16.83 / 52.15 | 27.38 / 52.21 |
| (GDN, RoPE, MoE) | CaM | 17.17 / 51.80 | 17.01 / 52.03 | 27.64 / 51.71 |
| | Comp-Token | 16.85 / 52.29 | 17.18 / 51.80 | 27.18 / 52.00 |
| | Zero-Val Sink | 16.84 / 51.78 | 17.21 / 49.46 | 27.15 / 51.78 |
| | ACT | 18.63 / 51.09 | 18.01 / 51.17 | 26.51 / 51.20 |
| | SinkTrack | 17.31 / 53.35 | 16.89 / 52.40 | 27.42 / 53.12 |
| | StreamingLLM | 17.34 / 52.50 | 16.89 / 52.10 | 27.38 / 52.22 |
| | RESINK | 19.59 / 53.02 | 18.08 / 54.32 | 27.44 / 52.52 |
| Kimi-Linear-48B | Vanilla | 22.17 / 45.03 | 25.28 / 45.99 | 28.57 / 44.45 |
| (KDA, NoPE) | CaM | 20.99 / 44.43 | 24.49 / 44.48 | 28.30 / 43.78 |
| | Comp-Token | 22.25 / 45.45 | 25.42 / 45.50 | 28.35 / 44.55 |
| | Zero-Val Sink | 21.50 / 43.91 | 24.38 / 44.13 | 28.56 / 43.23 |
| | ACT | 19.45 / 44.19 | 22.66 / 43.45 | 25.25 / 42.84 |
| | SinkTrack | 23.02 / 45.72 | 25.84 / 45.95 | 28.85 / 44.56 |
| | StreamingLLM | 22.17 / 45.03 | 25.28 / 45.99 | 28.57 / 44.45 |
| | RESINK | 21.97 / 45.66 | 25.25 / 45.76 | 29.04 / 44.07 |
| Nemotron-3.5-30B | Vanilla | 22.71 / 45.92 | 21.80 / 46.19 | 26.89 / 46.45 |
| (Mamba-2, NoPE) | CaM | 22.47 / 46.41 | 21.58 / 45.55 | 26.78 / 45.79 |
| | Comp-Token | 23.15 / 46.10 | 21.84 / 46.07 | 26.37 / 46.52 |
| | Zero-Val Sink | 22.65 / 45.94 | 21.26 / 45.89 | 26.64 / 46.05 |
| | ACT | 22.75 / 45.56 | 22.05 / 45.68 | 26.71 / 45.61 |
| | SinkTrack | 23.20 / 46.40 | 21.70 / 45.71 | 26.71 / 46.40 |
| | StreamingLLM | 23.04 / 46.11 | 21.80 / 46.03 | 26.60 / 46.45 |
| | RESINK | 23.37 / 45.86 | 22.52 / 46.86 | 27.19 / 46.04 |

_Table 9._ **Direct Comparison Against Hybrid Tail-Replay and In-Cache RoPE-Reindexed Baselines (Window@5%, KL Recovery % / QA F1 %).** Evaluated across five flagship hybrid models on LoCoMo+DocQA+Needle.

| Method | Qwen3.6-35B | Qwen3.8-27B | Kimi-Linear-48B | Nemotron-3.5-30B | GLM-5.3-Flash |
|---|---|---|---|---|---|
| Vanilla | −37.1/12.8 | −47.9/8.7 | −13.4/11.7 | +11.2/15.6 | −32.8/10.2 |
| Tail-Replay (5%) | +1.4/9.4 | +3.1/9.0 | −12.4/10.2 | −5.8/13.7 | −11.5/11.4 |
| Tail-Replay (10%) | −3.7/9.1 | −2.6/9.7 | −13.1/11.1 | −2.7/13.3 | −16.2/10.6 |
| RoPE-Reidx SL4 | +24.6/8.5 | +19.7/10.2 | NoPE | NoPE | NoPE |
| +RESINK | +6.4/9.2 | +19.1/10.9 | +5.0/12.4 | +12.1/17.4 | +14.2/13.9 |

### D.2. Complete 4K → 1M Long-Context Breakdown (PG-19 and RULER)

Table 10 expands main-body Table 4 on Qwen3.8-27B to all eight PG-19 checkpoints from 4K to 1M and all six tiers of the 13-task RULER suite ($n$=3,380) under both 0-KV offloading and a 2K sliding window (SWA-2K).

_Table 10._ **Complete 4K → 1M PG-19 Streaming Perplexity and Full 6-Tier Official 13-Task RULER Breakdown on Qwen3.8-27B.**

| (a) Continuous PG-19 Streaming Perplexity on Qwen3.8-27B (Rolling 4K Window, ↓) | | | | | | | | |
|---|---|---|---|---|---|---|---|---|
| Method | 4K | 16K | 32K | 64K | 128K | 256K | 512K | 1M |
| Vanilla | 11.24 | 10.26 | 10.87 | 13.49 | 15.51 | 17.49 | 20.35 | 18.66 |
| Conv-Reset | 11.24 | 10.29 | 10.90 | 13.60 | 15.59 | 17.53 | 20.00 | 18.06 |
| Comp-Token | 11.24 | 10.27 | 10.88 | 13.50 | 15.51 | 17.52 | 20.37 | 18.67 |
| Zero-Val Sink | 11.24 | 10.25 | 10.85 | 13.39 | 15.22 | 17.20 | 19.75 | 17.44 |
| CaM | 11.24 | 10.26 | 10.87 | 13.48 | 15.49 | 17.49 | 20.35 | 18.67 |
| StreamingLLM | 11.24 | 10.15 | 10.21 | 11.20 | 12.75 | 15.02 | 17.09 | 15.30 |
| SinkTrack | 11.24 | 10.15 | 10.21 | 11.20 | 12.75 | 15.00 | 17.08 | 15.29 |
| RiRoPE-Infer (+1) | 11.24 | 10.15 | 10.19 | 10.71 | 11.66 | 13.67 | 15.98 | 14.05 |
| RiRoPE-Infer (+4) | 11.24 | 10.14 | 10.19 | 10.61 | 11.17 | 12.68 | 14.56 | 12.78 |
| RESINK | 11.24 | 10.17 | 10.19 | 10.53 | 10.81 | 11.75 | 13.10 | 11.40 |

| (b) Official 13-Task RULER 32K → 1M Under 0-KV Offloading ($n$=3,380, Gold NLL / Loop%, ↓) | | | | | | |
|---|---|---|---|---|---|---|
| Method | 32K | 64K | 128K | 256K | 512K | 1M |
| Vanilla | 10.80 / 28.9% | 11.50 / 31.9% | 8.72 / 55.9% | 7.07 / 82.4% | 7.15 / 81.5% | 7.02 / 80.3% |
| Conv-Reset | 9.64 / 32.3% | 10.35 / 34.6% | 8.23 / 53.9% | 6.87 / 76.2% | 7.00 / 75.4% | 6.78 / 72.1% |
| Comp-Token | 10.76 / 29.7% | 11.47 / 32.4% | 8.70 / 57.4% | 7.05 / 80.5% | 7.15 / 81.9% | 7.00 / 81.7% |
| Zero-Val Sink | 6.49 / 25.8% | 7.03 / 22.1% | 6.42 / 24.2% | 5.74 / 23.9% | 6.09 / 40.8% | 6.08 / 65.4% |
| ACT | 4.04 / 3.7% | 4.12 / 2.9% | 4.18 / 3.6% | 4.28 / 5.6% | 4.24 / 12.3% | 4.18 / 5.8% |
| SinkTrack | 4.70 / 2.2% | 4.56 / 2.8% | 4.89 / 6.2% | 4.85 / 7.4% | 4.81 / 11.5% | 4.79 / 11.5% |
| StreamingLLM | 4.70 / 2.6% | 4.56 / 3.9% | 4.88 / 5.8% | 4.85 / 6.9% | 4.81 / 11.5% | 4.80 / 14.4% |
| RESINK | 3.48 / 0.1% | 3.50 / 0.3% | 3.54 / 0.1% | 3.60 / 0.1% | 3.49 / 0.0% | 3.48 / 0.0% |

| (c) Official 13-Task RULER 32K → 1M Under SWA-2K ($n$=3,380, Gold NLL / Loop%, ↓) | | | | | | |
|---|---|---|---|---|---|---|
| Method | 32K | 64K | 128K | 256K | 512K | 1M |
| Vanilla | 4.66 / 12.2% | 4.62 / 9.6% | 4.68 / 9.6% | 4.73 / 3.9% | 4.80 / 3.5% | 4.85 / 3.4% |
| Conv-Reset | 4.62 / 11.0% | 4.57 / 12.1% | 4.61 / 9.8% | 4.67 / 3.0% | 4.73 / 3.1% | 4.76 / 1.9% |
| Comp-Token | 4.66 / 11.8% | 4.62 / 10.3% | 4.68 / 10.4% | 4.73 / 4.3% | 4.80 / 4.2% | 4.86 / 3.4% |
| Zero-Val Sink | 4.31 / 1.6% | 4.34 / 1.4% | 4.57 / 4.8% | 4.56 / 6.5% | 4.70 / 7.3% | 4.67 / 7.2% |
| ACT | 3.80 / 2.2% | 3.89 / 1.0% | 3.93 / 3.0% | 4.06 / 2.6% | 3.90 / 3.9% | 3.95 / 3.9% |
| SinkTrack | 4.25 / 0.3% | 4.12 / 0.7% | 4.24 / 1.2% | 4.35 / 1.5% | 4.03 / 1.9% | 3.98 / 3.9% |
| StreamingLLM | 4.24 / 0.3% | 4.12 / 0.8% | 4.23 / 1.2% | 4.35 / 1.4% | 4.03 / 1.5% | 3.97 / 4.3% |
| RESINK | 3.56 / 0.3% | 3.58 / 0.3% | 3.62 / 0.1% | 3.71 / 0.3% | 3.58 / 1.1% | 3.62 / 0.0% |

### D.3. Extended Multimodal, Mid-CoT, and Structural Stability Evaluation

Table 11 breaks down the official Video-MME results in main-body Table 5(a) by Short, Medium, and Long video duration, and reports full Mid-CoT eviction metrics including `</think>` closure rates on GSM8K, MATH-500, and HumanEval. Table 12 reports structural generation stability across SWE command synthesis, unconstrained 4-key raw JSON generation, and long-chain `<think>` reasoning under KV truncation.

_Table 11._ **Extended Video-MME Duration Breakdown and Full-Scale Mid-CoT Eviction Metrics.**

| (a) Full Video-MME Duration Breakdown (Short / Medium / Long Accuracy %, n=900 per tier) | | | | | | | |
|---|---|---|---|---|---|---|---|
| Model | Method | 0-Vis-KV Short | 0-Vis-KV Medium | 0-Vis-KV Long | Window@10% Short | Window@10% Medium | Window@10% Long |
| Qwen3.8-27B | Full-KV Oracle | 72.67% | 61.44% | 53.22% | | | |
| | Vanilla | 37.33 | 32.56 | 31.44 | 54.22 | 50.56 | 46.44 |
| | StreamingVLM | 53.00 | 52.89 | 50.00 | 56.67 | 53.89 | 52.44 |
| | RESINK | 53.67 | 53.78 | 50.33 | 57.89 | 55.11 | 52.89 |
| Qwen3.6-35B | Full-KV Oracle | 77.34% | 67.56% | 57.33% | | | |
| | Vanilla | 49.11 | 47.67 | 44.00 | 60.11 | 56.11 | 51.22 |
| | StreamingVLM | 55.44 | 54.44 | 50.56 | 61.11 | 58.11 | 52.33 |
| | RESINK | 56.89 | 56.67 | 54.00 | 62.44 | 60.22 | 55.89 |

| (b) Qwen3.8-27B Full-Scale Mid-CoT Eviction Metrics (Score% / </think> Closure% / Loop%) | | | |
|---|---|---|---|
| Regime / Method | GSM8K (n=200) | MATH-500 (n=452) | HumanEval (n=164) |
| Full-KV Oracle | 97.50 / 99.5 / 1.5 | 78.10 / 88.9 / 17.5 | 93.90 / 95.7 / 7.3 |
| Win Vanilla | 86.00 / 99.5 / 4.5 | 54.43 / 80.5 / 28.1 | 61.58 / 85.4 / 18.9 |
| Win Zero-Val Sink | 85.50 / 99.5 / 1.0 | 53.98 / 85.6 / 17.7 | 64.64 / 94.5 / 8.5 |
| Win StreamingLLM | 86.00 / 99.5 / 0.5 | 55.97 / 86.1 / 13.3 | 70.12 / 93.9 / 8.5 |
| Win RESINK | 87.50 / 99.0 / 1.5 | 58.41 / 87.8 / 12.8 | 70.73 / 93.9 / 13.4 |

_Table 12._ **Structural Generation Stability and Deep Reasoning Under KV Truncation.** Valid SWE command rate, raw 4-key JSON validity, and `<think>` loop rate across pure-attention controls and five hybrid models.

| Model | SWE Valid Cmd (Vanilla 0-KV) | SWE Valid Cmd (+RESINK) | Raw JSON OK (Vanilla 0-KV) | Raw JSON OK (+RESINK) | `<think>` Loop (Van. / SL) | `<think>` Loop (+RESINK) |
|---|---|---|---|---|---|---|
| Qwen3-4B / 30B (Pure Attn) | 100.0% | — | 100.0% | — | 0.0% | — |
| Qwen3.8-27B | 0.0% | 100.0% | 70.0% | 97.5% (F1 3.4×) | 28.1% (SL: 0% close) | 3.1% (37.5% close) |
| Qwen3.5-27B | 0.0% | 97.5% | 2.5% | 100.0% | 78.1% | 0.0% |
| Qwen3.6-35B-A3B | 85.0% | 100.0% | 25.0% | 100.0% (F1 5.1×) | 56.3% | 0.0% |
| Qwen3.5-2B | 8.3% | 100.0% | 64.6% | 93.8% | 39.6% | 0.0% |
| Granite-4.0-H-350M | 0.0% | 100.0% | 2.1% | 43.8% | — | 0.0% |

### D.4. Continuous Batching and Production Engine Serving

Figure 6(a–b) and Table 13(a) evaluate continuous batching in a fixed 4 GB paged KV pool at 96 concurrency across Qwen3.5-4B, Qwen3.5-9B, and Qwen3.6-35B. Full hybrid caching saturates at 33–44 slots, whereas Window@5% and 0-KV eviction expand concurrency to 118–170 slots but lose up to 43.0% of decoded tokens to repetition loops. RESINK cuts loop-wasted tokens by 13.5×–19.6×, lifting 0-KV valid goodput, defined as non-looping completed requests per second, by up to 3.39× on Qwen3.5-9B while lowering $P_{99}$ latency from 66.65 s to 19.48 s.

We deploy RESINK as a runtime hook inside unmodified vLLM 0.29.0 and SGLang 0.5.16. On mixed serving traffic in Figure 6(c), the hook raises valid decode share from 54.8% to 92.4% in vLLM and from 57.2% to 94.4% in SGLang. On 16K–24K LongBench requests under SnapKV@10% in Table 13(b), RESINK cuts peak KV memory by 9.49× and wall time by 4.11×–4.80× while matching or exceeding Full-KV QA F1 in both engines; under SGLang Win@10%, loop rates stay elevated across all methods because dropping 90% of early tokens removes code context rather than boundary sinks.

_Figure 6._ **System-Level Concurrency Scaling and Production Engine Serving. (a)** F1-weighted goodput across batch concurrencies (8 → 96) in a 4 GB paged pool on Qwen3.5-9B. **(b)** Share of decoded tokens wasted on repetition loops at 96 concurrency. **(c)** Valid versus loop-wasted decode token share in unmodified vLLM 0.29 and SGLang 0.5.

_Table 13._ **Continuous-Batching Throughput and Production vLLM / SGLang Serving.**

| (a) Continuous Batching Under a 4 GB Paged Pool (96 Concurrency, max tok = 512) | | | | | | |
|---|---|---|---|---|---|---|
| Model | Serving Policy | Max Slots | Loop % (↓) | Wasted Tok. % (↓) | Valid Goodput (req/s, ↑) | P99 (s, ↓) |
| Qwen3.5-4B | Full Hybrid Cache | 33 | 4.17 | 6.81 | 1.589 | 57.91 |
| | Window@5% Vanilla | 136 | 11.46 | 19.48 | 4.296 | 19.78 |
| | Window@5% + StreamingLLM | 136 | 5.21 | 7.91 | 4.593 | 19.81 |
| | Window@5% + RESINK | 141 | 1.04 | 1.52 | 4.792 | 19.82 |
| | 0-KV Vanilla | 163 | 25.00 | 41.09 | 3.658 | 19.68 |
| | 0-KV + RESINK | 170 | 2.08 | 3.04 | 4.779 | 19.67 |
| Qwen3.5-9B | Full Hybrid Cache | 33 | 0.00 | 0.00 | 1.440 | 66.65 |
| | Window@5% Vanilla | 136 | 9.38 | 15.98 | 4.451 | 19.54 |
| | Window@5% + StreamingLLM | 136 | 4.17 | 6.43 | 4.709 | 19.54 |
| | Window@5% + RESINK | 141 | 3.12 | 4.67 | 4.761 | 19.54 |
| | 0-KV Vanilla | 163 | 14.58 | 24.90 | 4.207 | 19.49 |
| | 0-KV + RESINK | 170 | 1.04 | 1.55 | 4.878 | 19.48 |
| Qwen3.6-35B | Full Hybrid Cache | 44 | 1.56 | 2.59 | 1.218 | 51.72 |
| | Window@5% Vanilla | 118 | 25.00 | 42.81 | 1.250 | 38.39 |
| | Window@5% + StreamingLLM | 118 | 15.62 | 25.03 | 1.407 | 38.38 |
| | Window@5% + RESINK | 123 | 4.69 | 6.84 | 1.589 | 38.38 |
| | 0-KV Vanilla | 130 | 25.00 | 42.96 | 1.252 | 38.33 |
| | 0-KV + RESINK | 136 | 1.56 | 2.19 | 1.643 | 38.34 |

| (b) Production Engines on 16K–24K LongBench (Qwen3.5-9B, 64 Requests, max tok = 256) | | | | | | | |
|---|---|---|---|---|---|---|---|
| Engine | Serving Policy | Wall (s, ↓) | TTFT (ms, ↓) | Peak KV (GB, ↓) | Loop % (↓) | Goodput (req/s, ↑) | QA F1 % (↑) | Code % (↑) |
| vLLM 0.29.0 | Cold Re-prefill (Full-KV) | 49.27 | 535.9 | 42.03 | 15.62 | 1.10 | 59.94 | 55.86 |
| | Win@10% Vanilla | 11.28 | 92.4 | 4.49 | 20.31 | 4.52 | 20.21 | 21.17 |
| | Win@10% + StreamingLLM | 10.76 | 82.7 | 4.49 | 17.19 | 4.92 | 18.13 | 20.08 |
| | Win@10% + RESINK Hook | 10.40 | 73.3 | 4.49 | 7.81 | 5.67 | 29.18 | 27.65 |
| | SnapKV@10% Vanilla | 11.73 | 94.4 | 4.43 | 15.62 | 4.61 | 59.22 | 18.05 |
| | SnapKV@10% + StreamingLLM | 10.79 | 83.5 | 4.43 | 15.62 | 5.00 | 57.68 | 18.39 |
| | SnapKV@10% + RESINK Hook | 10.26 | 72.6 | 4.43 | 12.50 | 5.46 | 59.94 | 31.00 |
| SGLang 0.5.16 | Cold Re-prefill (Full-KV) | 41.35 | 463.3 | 42.03 | 17.19 | 1.28 | 59.94 | 56.09 |
| | Win@10% Vanilla | 10.20 | 75.7 | 4.49 | 20.31 | 5.00 | 17.60 | 42.58 |
| | Win@10% + StreamingLLM | 9.97 | 80.2 | 4.49 | 21.88 | 5.02 | 17.45 | 41.68 |
| | Win@10% + RESINK Hook | 10.12 | 80.4 | 4.49 | 23.44 | 4.84 | 28.29 | 48.67 |
| | SnapKV@10% Vanilla | 10.01 | 76.5 | 4.43 | 18.75 | 5.20 | 57.30 | 49.15 |
| | SnapKV@10% + StreamingLLM | 9.85 | 76.6 | 4.43 | 17.19 | 5.38 | 54.80 | 43.68 |
| | SnapKV@10% + RESINK Hook | 10.06 | 81.7 | 4.43 | 18.75 | 5.17 | 61.54 | 51.19 |

## E. Verbatim Qualitative Case Studies

We present three verbatim generation examples from our structural-stability and reasoning benchmarks (Table 12), illustrating how desynchronized recurrent states trigger distinct failure modes under Vanilla eviction and StreamingLLM, and how zero-slot RESINK restores valid generation.

### Case 1: SWE Agent Compaction (Qwen3.8-27B, 0-KV)

*Setting:* Five turns of pytest/git diff tool logs (~2.8K tokens) are compacted to zero KV slots; the model must emit a single executable verification command.

**Vanilla 0-KV** (0.0% valid rate, infinite symbol loop): pytest -m < < < < < < < < < < < < < < < < < < < < < < < < < < < < < < ... **+ RESINK** (100.0% valid rate, exact executable command): CMD: pytest test file.py --port 8080 --k target function

### Case 2: Native <think> Reasoning under Sliding-Window Eviction (Qwen3.8-27B, Window@5%)

*Setting:* Native enable thinking=True reasoning after 95% KV eviction. Post-RoPE StreamingLLM pins token 0 but leaves the window-seam short-convolution buffer polluted, inducing telegraphic syntax degradation and preventing `</think>` closure.

**+ StreamingLLM** (0.0% `</think>` closure, 28.1% loops, telegraphic syntax): "We need answer user’s request. Need think in English? User English. Need analyze session history. They ask: Based on session history, answer both parts concisely after thinking..." **+ RESINK** (37.5% `</think>` closure, 3.1% loops, fluent reasoning): "The user is asking me two questions based on ‘‘session history.’’ Let me look at what’s provided in the conversation. Looking at the conversation, there is no prior session history provided..."

### Case 3: Strict 4-Key JSON on a NoPE Hybrid (Granite-4.0-H-350M)

*Setting:* Strict 4-key JSON extraction on a positionless (NoPE) Mamba-2 hybrid, showing that uncleaned convolution state corrupts output under both Vanilla and StreamingLLM.

**Vanilla 0-KV** (degenerates into colon-free Python set syntax): {"answer", "topic", "verified", "source"} **Window@5% + StreamingLLM** (nested quote corruption and truncation): {"answer": "{’answer’: ’4-4-4-4’, ’topic’: ’archive loaded’, ’verified’: true, ’source’: ’archive loaded’}" **+ RESINK** (clean, valid 4-key JSON): {"answer": "1-2 years", "topic": "Art", "verified": true, "source": "Art blog"}
