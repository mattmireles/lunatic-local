# Blaze: Portable ML Compilation From Plain Loops for Humans and Agents

> **Paper metadata**
>
> - **Authors:** Manjeet Singh
> - **Published:** 2026-12-08
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.13627v1`
> - **Source URL:** https://arxiv.org/abs/2612.13627v1
> - **Edition:** arxiv:2612.13627v1
> - **Ingest source:** `README/Papers/pdfs/2026-singh-blaze-portable-ml-compilation-plain-loops.pdf`
> - **PDF SHA-256:** `d139aafa6068549387f068d59cd3caceb98e085d3bb051ca8c4ee90e4b0097a4`
> - **HTML SHA-256:** `761935d53f66addb78554e385b9213c7f68724de00eabd28e90bd8776443c22d`
> - **Evidence Digest:** `92c4cb597eaa9c3c08df5a2212eea0891eca67698df5ae4831b5970b5abc38e3`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Machine learning operators are simple mathematical loops, yet fast execution depends on hardware-specific memory hierarchies, matrix instructions, and thread synchronization. Existing kernel languages mix these hardware details directly into operator source code: changing a tile size forces coordinated edits across pointer math, shared-memory swizzles, and barriers, leaving memory safety and backward passes unverified and locked to a single vendor.

We present **Blaze**, a typed loop language (`.blz`), declarative schedule language (**Lum**, `.lum`), and MLIR compiler targeting six native backends: NVIDIA CUDA/PTX, AMD ROCm/HSACO, Apple Metal, Arm SME, x86-64/NEON CPUs, and the Apple Neural Engine (ANE). Blaze lowers plain scalar loops over typed views and a 23-format quantization registry into one hardware-neutral tile program (`blaze_tile.program`), differentiating loops ahead of fusion (`--autodiff`) and scheduling execution pipelines (`blaze_tile.pipeline`) from probed hardware tables. Four verification stages guard compilation and execution (checkpoint header checks via `verify-spec`, 22 hash-anchored Lean 4 compiler theorems, per-compile Z3 and IR checks via `--verify`, and dual-emitted `float64` shadow runs), producing standalone C-ABI shared libraries with `@graph` capture and replay.

Across NVIDIA Blackwell and Ada GPUs, AMD Instinct MI350X, Apple Silicon, and x86-64 CPUs with zero vendor math libraries linked, Blaze matches or outperforms specialized inference engines, `torch.compile` (TorchInductor), and on-device training frameworks, while enabling live C++17 online speculative draft training and compact, safe schedule search for coding agents.

## 1 System Overview

Running machine learning models efficiently across different chips forces engineers and coding agents to wrestle with four problems that traditional kernel libraries and GPU tile DSLs [25, 24, 26, 20] tie together:

- •

**Operator fusion vs. hardware portability.** Calling separate vendor library ops writes intermediate tensors out to off-chip DRAM [5], while hand-fused kernels hardcode one chip’s warp size, shared-memory layout, and matrix instructions into the math.

- •

**Silent memory and precision bugs.** Sub-byte block overruns, 32-bit byte-offset wraparound past $4\,\text{GiB}$, mismatched checkpoint headers, and wrong warp-width reductions return finite numbers with degraded accuracy instead of crashing loudly.

- •

**Separate forward and backward codebases.** Hand-tuned inference kernels lack automatic derivatives, preventing shared fusion or live weight updates inside deployed C++ servers.

- •

**Runtime lock-in vs. launch overhead.** Launching hundreds of small kernels adds microsecond driver gaps, whereas monolithic graph runtimes [3, 4] take over memory allocation, streams, and KV-cache layout from the host application.

Figure 1: (a) Single-trunk Blaze compilation pipeline: `.blz` loops lower through pre-fusion `--autodiff`, loop normalization, target-independent fusion planning, and `blaze_tile.program` synthesis before `.lum` and probed hardware tables schedule `blaze_tile.pipeline` for six native backends under four verification stages. (b) Normalized Qwen3.5-9B decode latency across fusion granularities: register-bounded fusion paired with `@graph` replay avoids both unfused DRAM traffic and whole-step megakernel register spills.

Building on algorithm–schedule separation [23, 3, 10] and MLIR [12], Blaze factors compilation around one hardware-neutral tile program into four subsystems (Figure 1a):

1. 1.

**Plain Loops, Tile Synthesis, and Lum (Section 2).** Operators are written once as scalar loops over `view()` tensors and 23 declarative `quant<F>` formats, lowering to a shared `blaze_tile.program` before any backend runs; `.lum` schedules control tiling, staging, and thread mapping (`blaze_tile.pipeline`) with byte-identical round-trip emission. 2. 2.

**Four-Stage Verification (Section 3).** Correctness is checked at checkpoint headers (`verify-spec`), compiler bit-manipulation and rewrite rules (22 Lean 4 theorems hash-anchored to C++ code), scheduled tile IR (Z3 and structural checks via `--verify`), and live runtime inputs (`float64` Golden Shadow). 3. 3.

**Pre-Fusion Loop Autodiff (Section 4).** Passing `--autodiff` differentiates `@differentiable` loop nests _before_ fusion and scheduling [18, 22], so backward kernels inherit online fusion, verification, and C-ABI emission across all six backends. 4. 4.

**Zero-Dependency ABI and `@graph` Replay (Section 5).** Modules compile to standalone `.so`/`.dylib` libraries behind a ${\sim}50$-line C header (`blaze/host.h`) with validated CUDA Graph, HIP Graph, and Metal command-buffer capture and replay.

Section 6 evaluates Blaze across datacenter and edge hardware; Section 7 covers current limitations and related systems; Section 8 summarizes key conclusions and next steps for opening sub-wave kernel geometry in `.lum`.

## 2 Plain Loops, Neutral Tile IR, and Lum

Blaze separates _what_ an operator computes from _how_ each chip runs it. Every workload, including composite operators outside fixed vendor libraries such as adaptive normalizations, Sinkhorn optimal transport, sparse CSR message passing, and state-space recurrences [27], lowers through one shared pipeline:

$$
\to\text{{blaze.loop\_nest}}\to\text{{FusionGraph}}
$$

$$
\to\text{{blaze\_tile.program}}\to\text{{blaze\_tile.pipeline}}\to\text{ISA.}
$$

No compiler pass before `blaze-tile-schedule` queries the target backend, so one `.blz` file produces the exact same `blaze_tile.program` on all six hardware targets.

### 2.1 Loops Over Views and Declarative Quantization

A `.blz` kernel writes plain scalar arithmetic over multidimensional `view()` slices of flat memory arrays. Thread IDs, warp shuffles, shared-memory pointers, and hardware intrinsics never appear in `.blz` source (Listing 2).

⬇

**const**`N``=``4096;`

**const**`K``=``4096;`

**fn**`kernel_main``(``bf16``[]``lhs``,``bf16``[]``rhs``,``f32``[]``out``,``i64``tokens``)``{`

**var**`A``=``view``(``lhs``,``[``tokens``,``K``]);`

**var**`B``=``view``(``rhs``,``[``K``,``N``]);`

**var**`C``=``view``(``out``,``[``tokens``,``N``]);`

**for**`row`**in**`0..``tokens``,``col`**in**`0..``N``{``C``[``row``,``col``]``=``0.0;``}`

**for**`row`**in**`0..``tokens``,``col`**in**`0..``N``,``k`**in**`0..``K``{`

`C``[``row``,``col``]``+=``(``A``[``row``,``k``]`**as**`f32``)``*``(``B``[``k``,``col``]`**as**`f32``);`

`}`

`}`

Listing 0: BF16 matrix multiplication in `.blz` with runtime batch size `tokens` and explicit `f32` accumulation.

##### Loop normalization (`blaze.loop_nest`).

The frontend lowers each range loop over views into a `blaze.loop_nest` recording its loop bounds $\mathbf{N}=(N_{0},\dots,N_{d-1})$ (constants or runtime SSA parameters like `tokens`), affine array access maps, and a hash-consed scalar expression tree (`RegionTerm`). A loop axis is marked _parallel_ when each iteration writes to a distinct output element, and as a _reduction_ axis (with associative operator $+$, $\max$, or $\min$) when iterations accumulate into a shared output location. Before fusion, `blaze-normalize-nests` rewrites common surface variations (folding zero/identity initialization loops into consumers, simplifying bounded `div`/`rem` index math, splitting range-guarded loops, and hoisting safe conditional reads) into one canonical loop form.

##### 23-format quantization registry and `blaze_tile.codec`.

Quantized buffers use typed declarations such as `quant<gguf.q4k>[]` backed by a single constexpr 23-format table (Table 17, Appendix F). Each table row specifies block element count, byte size, memory layout (e.g., splitting odd 17-byte `MXFP4` blocks into aligned scale and data planes via `PlaneSplit`), scale encoding, and bit-packing format. From that row alone, `buildCodecOp` generates an inline `blaze_tile.codec` op with two target-neutral regions: (1) a per-block _setup_ region that unpacks block scales and offsets (such as packed 6-bit `K6Bit` headers or `E8M0`/`UE4M3` exponents), and (2) a word-level _step_ region (`buildCodecWordStep`) that unpacks sub-byte values four lanes at a time using 32-bit SWAR bit math or verified 16-entry lookup tables (`CodecWordLut16`). Every backend renders `blaze_tile.codec` using its own integer/SIMD instructions without per-format backend code paths.

### 2.2 Fusion Planning and `blaze_tile.program`

Within each function, Blaze builds a dataflow `FusionGraph` connecting producer writes to consumer reads across normalized loop nests, marking non-escaping `@scratch` arrays as temporary intermediates that can be kept on chip.

**(a) Four-stage mathematical attention in `.blz`:**

⬇

**const**`S``=``512;`**const**`D``=``128;`

**fn**`kernel_main``(``bf16``[]``q``,``bf16``[]``k``,``bf16``[]``v``,`

`@scratch``f32``[]``scores``,``@scratch``f32``[]``row_max``,`

`@scratch``f32``[]``row_sum``,``f32``[]``out``,``f32``scale``)``{`

**var**`Q``=``view``(``q``,``[``S``,``D``]);`**var**`K``=``view``(``k``,``[``S``,``D``]);`

**var**`V``=``view``(``v``,``[``S``,``D``]);`**var**`P``=``view``(``scores``,``[``S``,``S``]);`

**var**`O``=``view``(``out``,``[``S``,``D``]);`

**for**`i`**in**`0..``S``,``j`**in**`0..``S``{`

`P``[``i``,``j``]``=`**sum**`(``d`**in**`0..``D``)``(``Q``[``i``,``d``]`**as**`f32``)``*``(``K``[``j``,``d``]`**as**`f32``);`

`}`

**for**`i`**in**`0..``S``,``j`**in**`0..``S``{``P``[``i``,``j``]``=``P``[``i``,``j``]``*``scale``;``}`

**for**`i`**in**`0..``S``{``row_max``[``i``]``=``-3.4028235``e38``;``}`

**for**`i`**in**`0..``S``,``j`**in**`0..``S``{``row_max``[``i``]``=``max``(``row_max``[``i``],``P``[``i``,``j``]);``}`

**for**`i`**in**`0..``S``{``row_sum``[``i``]``=``0.0;``}`

**for**`i`**in**`0..``S``,``j`**in**`0..``S``{``P``[``i``,``j``]``=``exp``(``P``[``i``,``j``]``-``row_max``[``i``]);``}`

**for**`i`**in**`0..``S``,``j`**in**`0..``S``{``row_sum``[``i``]``+=``P``[``i``,``j``];``}`

**for**`i`**in**`0..``S``,``d`**in**`0..``D``{`

`O``[``i``,``d``]``=`**sum**`(``j`**in**`0..``S``)``P``[``i``,``j``]``*``(``V``[``j``,``d``]`**as**`f32``);`

`}`

**for**`i`**in**`0..``S``,``d`**in**`0..``D``{``O``[``i``,``d``]``=``O``[``i``,``d``]``/``row_sum``[``i``];``}`

`}`

**(b) Synthesized hardware-neutral `blaze_tile.program`:**

⬇

`blaze_tile``.``program``scalars``(%``scale``:``f32``)`

`accumulators``=``[``row_max``(``law``=``max``),``row_sum``(``law``=`**sum**`),`

`output``(``law``=``weighted_sum``,``rescale``=``exp_diff``,``trigger``="``row_max``")]``{`

`blaze_tile``.``load``Q``->``%``tileQ`

`blaze_tile``.``accum_init`

`blaze_tile``.``repeat``{`

`blaze_tile``.``load``K``->``%``tileK`

`blaze_tile``.``mma``%``tileQ``,``%``tileK``^``T``->``%``accQK`

`blaze_tile``.``acc_to_tile``%``accQK``->``%``tileScore`

`blaze_tile``.``apply``%``tileScore``{``yield``self``*``%``scale``}`

`blaze_tile``.``online_update``%``tileScore``->``%``tileProb`

`blaze_tile``.``rescale``%``rescale``,``%``tileOut`

`blaze_tile``.``load``V``->``%``tileV`

`blaze_tile``.``mma``%``tileProb``,``%``tileV``->``%``accPV`

`blaze_tile``.``acc_add``%``accPV``->``%``tileOut`

`}`

`blaze_tile``.``store_normalized``%``tileOut``->``out`

`}`

Listing 0: Seven sequential attention loops over an $O(S^{2})$ `@scratch` score matrix fold into one single-pass `blaze_tile.program`.

##### Role-typed tiles and single-pass online reductions.

Instead of baking hardware tile sizes or warp widths into IR types, `blaze_tile.program` labels tile dimensions only by their _axis role_ (`Parallel`, `Repeat`, `Depth`) across a 21-op tile vocabulary (`load`, `mma`, `apply`, `reduce`, `scan`, `stencil`, `fork`/`join`, `online_update`, `rescale`, `store_normalized`). When several loops sweep over a shared reduction axis $j$ through a temporary `@scratch` matrix $P[i,j]$ (as in Listing 3a), the stage composer checks whether the downstream sums can be rescaled on the fly in a single pass [5, 28]. Whenever a new tile advances the running row maximum $m_{i}^{(t)}=\max(m_{i}^{(t-1)},\tilde{m}_{i})$, Blaze rescales the running denominator and output accumulators by $\alpha_{i}=\exp(m_{i}^{(t-1)}-m_{i}^{(t)})\in(0,1]$:

$$
\ell_{i}^{(t)}=\alpha_{i}\ell_{i}^{(t-1)}+\textstyle\sum_{j}e^{P_{i,j}-m_{i}^{(t)}},\quad O_{i}^{(t)}=\alpha_{i}O_{i}^{(t-1)}+\tilde{P}_{i}V^{(t)},
$$

folding all seven loops into one `blaze_tile.repeat` body (Listing 3b) with zero DRAM allocation for $P$.

##### Register-bounded fusion vs. megakernels.

Fusion saves DRAM bandwidth only while the combined kernel fits in on-chip registers and shared memory. For each candidate fused group $G^{\prime}$, `FusionCostModel` estimates shared-memory usage $B_{\text{smem}}(G^{\prime})$ and peak register count $R_{\text{regs}}(G^{\prime})$ against probed device limits (Table 16). Fusing an entire multi-layer Qwen3.5-9B decode step into one persistent megakernel [4] overflows per-thread registers on mixed quantized blocks, causing local-memory spills and grid-wide barriers that slow Qwen3.5-9B decode by ${\sim}15\%$ (Figure 1b). Blaze stops fusing when register or occupancy limits are reached, using `@graph` replay (Section 5) to remove launch overhead between kernels.

### 2.3 Lum Schedules and `blaze_tile.pipeline`

`blaze-tile-schedule` is the single pass that maps a `blaze_tile.program` onto target hardware, emitting a `blaze_tile.pipeline` that specifies block and register tile sizes, runtime `tile_ladder` thresholds (picking different tiles for decode vs. batched prefill at launch), $S$-stage ring buffers, typed synchronization waits (`cp.async.wait_group`, full barriers, async-compute waits, or producer/consumer channels), and shared-memory bank swizzles.

Every schedule knob is declared once in an X-macro table (`ScheduleMirror.h`) that generates the C++ struct, the `.lum` parser, and the `blaze --emit schedule` printer together (Listing 4); adding an unmirrored C++ tuning field fails a compile-time `static_assert`. Compiling with default heuristics, dumping the schedule with `--emit schedule`, and recompiling with `--schedule` therefore produces a _byte-identical_ binary, while illegal user overrides fail cleanly with error `E0509`. Thin backend renderers then print the scheduled pipeline as Ada warp `mma.sync` or Blackwell `tcgen05.mma`+TMEM (PTX), 64-lane CDNA4 MFMA (HSACO), simdgroup MMA (Metal), ZA outer products (Arm SME), AVX-512/NEON instructions, or ANE HWX programs.

⬇

**schedule**`kernel_main_C_loop_nest_from_A_s0``(``blaze``.``loop_nest``)`

**for**`"``kernel_main``"`**where\****bounds**`=``[*,``4096,``4096]``{`

`gpu_target``"``m4``"`

`backend``"``metal``"`

`tile``[64,``64,``16]``// candidates: [32,64,32]..[128,128,64]`

`register_tile``[32,``32]``// candidates: [8,8] [8,32] [32,8] [32,32]`

`leaf``"``dense_tiled``"``// candidates: "program" "dense_tiled"`

`}`

Listing 0: External `.lum` schedule emitted by `blaze --emit schedule` alongside legal hardware candidates.

Figure 5: Clean-room coding-agent evaluation across hardware backends (per-kernel data in Tables 10–12, Appendix C). (a) Non-comment lines of code normalized to Blaze ($1.0\times$). (b) Normalized throughput across three profiling rounds on full MI350X decode layers ($1.00\times=$ iteration-1 ROCm Triton).

### 2.4 Schedule Search for Coding Agents

When coding agents write raw CUDA, HIP, or Triton [21], changing a tile size requires matching edits across loop bounds, pointer strides, shared-memory padding, and lane masks, which frequently introduces silent boundary bugs while locking code to one GPU vendor. Because `.lum` is separate from `.blz`, a tuning agent can modify `.lum` freely without any risk of altering the operator’s math: (1) `--emit report` flags memory- vs. compute-bound stages and register pressure; (2) `--emit schedule` lists legal `.lum` candidates; (3) `--verify` blocks out-of-bounds or barrier bugs at compile time; and (4) `blaze tune` / `--verify-golden` benchmarks candidates under `float64` reference checks.

Across six hardware platforms (Figure 5, Appendix C), agents write $1.6\times$–$4.9\times$ less code in Blaze and achieve strong Iteration-1 speed with zero register spills. Multi-round tuning on MI350X (Figure 5b) also highlights an important current ceiling: because `.lum` controls outer tiles and pipeline depth while intra-tile lane layouts and irregular prefetching stay fixed inside backend emitters, raw HIP and Triton agents overtake Blaze by Iteration 3 on irregular gather and scan kernels (Sections 7 and 8).

## 3 Four-Stage Verification

Funneling all six backends through `blaze_tile.program` and `blaze_tile.pipeline` lets Blaze catch silent ML systems bugs across four progressive stages, checking each failure mode as early as possible (Table 1).

Table 1: Four-stage verification pipeline and the seven per-compile `--verify` / `--verify-cert` checks run on scheduled tile and pipeline IR.

| **Stage / Check ID**            | **Method**            | **Boundary**                                   | **Property Checked**                                                                                                                                                                                         |
| ------------------------------- | --------------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Stage 1: `blaze verify-spec`    | Static header check   | Pre-compile (`.blz` $\leftrightarrow$ `.gguf`) | Tensor shapes, per-tensor `quant<F>` formats, rotary pairing (adjacent vs. NeoX split-half), norm $\epsilon$ bounds, and `static_assert(offsetof)` loader struct layouts                                     |
| Stage 2: `BlazeProofs` (Lean 4) | 22 offline theorems   | Compiler C++ trunk (57 anchors)                | Bit-exact `bv_decide` sub-byte/SWAR codec unpacking (10), tile/wave/ring/XOR-swizzle bijections (7), loop-normalization rewrites (3), and `safeMax`/`splitK` algebra (2)                                     |
| Stage 3a: `TV-BOUNDS`           | `z3_smt (PROVED)`     | Per-compile `blaze_tile` IR                    | $\mathcal{D}(\mathbf{i})\land P_{\text{host}}\land\neg(0\leq e(\mathbf{i})<\text{len}(B))=\text{UNSAT}$ for every array read/write under loop bounds $\mathcal{D}$ and host size contracts $P_{\text{host}}$ |
| Stage 3b: `TV-ADDR-WIDTH`       | `z3_smt (PROVED)`     | Per-compile `blaze_tile` IR                    | `BitVec 64` byte-offset evaluation proves zero 32-bit signed integer wraparound when activations or KV caches exceed $4\,\text{GiB}$ ($2^{32}$ bytes)                                                        |
| Stage 3c: `TV-CODEC`            | `z3_smt (PROVED)`     | Per-compile `blaze_tile.codec`                 | Packed block walk and SWAR word-step visit every block element once with aligned vector loads (floating-point ops modeled uninterpreted)                                                                     |
| Stage 3d: `TV-PIPELINE`         | `structural_check`    | Per-compile `blaze_tile.pipeline`              | $S$-stage ring-buffer slot non-aliasing, valid `wait_group(S-2)` drain counts, and deadlock-free producer/consumer channel pairs                                                                             |
| Stage 3e: `TV-SCRATCH`          | `structural_check`    | Per-compile `@scratch` arena                   | Concurrently live temporary buffers occupy non-overlapping byte intervals $[o_{u},o_{u}+b_{u})$ inside the packed scratch arena                                                                              |
| Stage 3f: `TV-PREPACK`          | `structural_check`    | Per-compile prepack launches                   | Hoisted `int8` activation prepack kernels match consumer tile shapes, strides, and barrier placement                                                                                                         |
| Stage 3g: `TV-FINITE`           | `structural_check`    | Per-compile online reductions                  | Every `exp_diff` online-softmax update guards running maxima with `safe_max` so all-masked $-\infty$ tiles cannot produce $(-\infty)-(-\infty)=\text{{NaN}}$                                                 |
| Stage 4: `--verify-golden`      | Live `float64` shadow | Compiled binary (`BLAZE_GOLDEN=1`)             | Dual-emitted scalar `f64` reference runs on live inputs alongside the target kernel, checking relative-$L_{2}$ and ULP error on final machine code                                                           |

### 3.1 Stage 1: Checkpoint Header Checks (`verify-spec`)

Mismatches between model code and checkpoint metadata (such as declaring `Q4_K` weights when a `.gguf` file stores 21 tensors in `Q6_K`, or pairing adjacent rotary dimensions $(2p,2p+1)$ when the checkpoint expects split-half NeoX pairs $(p,p+d_{\text{rot}}/2)$) compile without error and silently corrupt outputs. `blaze verify-spec` memory-maps only the `.gguf` header directory (finishing in $20$–$47\,\text{ms}$ without loading weights) and checks tensor dimensions, per-tensor `quant<F>` tags, rotary layout, normalization $\epsilon$ constants, pre-negated state-space decay tensors, and decode/prefill signature agreement against the `.blz` source.

Figure 6: Per-compile verification census on Qwen3.5-9B decode and prefill (`--verify-cert`, Z3 4.15.4; Table 18, Appendix G). (a) Split of 1,534 CUDA checks between symbolic Z3 SMT proofs (`z3_smt`: 814) and direct IR checks (`structural_check`: 720). (b) Verified totals across the five backends admitting `Q4_K_M` projections ($7{,}097$ checks, $0$ failures).

### 3.2 Stages 2 & 3: Lean 4 Compiler Proofs and Per-Compile `--verify`

Because neither humans nor coding agents write raw pointer math, SWAR bit masks, or shared-memory bank swizzles in `.blz` or `.lum`, verifying the compiler’s shared lowering rules protects every kernel built through the trunk. Blaze pairs offline mechanized theorems for general compiler rules [14] with per-compile checks on each scheduled kernel [16]:

##### Hash-anchored Lean 4 theorems.

`lean/BlazeProofs/` proves 22 compiler rules in Lean 4.36.0 [19] with zero external packages, zero `sorry` placeholders, and zero custom axioms (Table 18, Appendix G). Sub-byte bit-unpacking codecs are proved bit-exact over 32/64-bit machine words via `bv_decide` (including unconstrained neighbor words to prove tail reads cannot leak out-of-bounds bits), while tile-geometry bijections, loop-normalization rewrites, and `safeMax` rescaling rules are proved for arbitrary grid sizes and $2^{p}$-lane wave widths. To keep C++ code synchronized with these proofs, 57 formula blocks in the C++ compiler are marked with `// @lean-proved(<RULE_ID>)`; CI hashes each block’s normalized tokens against `proof_anchors.json` and blocks any C++ change that drifts from its Lean theorem. Writing and auditing these 57 anchors caught seven real C++ compiler bugs (Table 19, Appendix G).

##### Splitting Z3 proofs from structural IR checks.

Passing `--verify` runs `TileProgramVerifier` after scheduling and activation prepacking, while `--verify-cert` writes an auditable JSON verification record. Rather than wrapping every check in trivial SMT queries, Blaze separates genuine symbolic obligations from direct IR graph checks (Table 1, Figure 6): Z3 [6] proves array bounds, 64-bit pointer arithmetic, and packed codec coverage (`z3_smt`, caching content-hashed `TV-CODEC` proofs across kernels), while deterministic ring-buffer, scratch-interval, prepack, and `safe_max` invariants are checked directly on the scheduled IR (`structural_check`). Any failure stops compilation with a concrete counterexample.

### 3.3 Stage 4: Live `float64` Golden Shadow

Stages 2 and 3 check pre-emission IR and treat floating-point rounding as uninterpreted, leaving final ISA instruction emission and IEEE-754 rounding to runtime testing. Passing `--verify-golden` compiles a second unoptimized scalar version of each function (`<fn>_golden`) with `float64` accumulators into the same `.so`/`.dylib`. Setting `BLAZE_GOLDEN=1` at runtime makes the C-ABI wrapper snapshot writable buffers, run both the target kernel and `<fn>_golden` on live inputs, and check relative-$L_{2}$ ($\|y-y_{\text{ref}}\|_{2}/\|y_{\text{ref}}\|_{2}\leq\tau$) and max-ULP error (logging cosine similarity for diagnostics only), with zero overhead when unset.

## 4 Pre-Fusion Loop Automatic Differentiation

Passing `--autodiff` differentiates `@differentiable` functions in MLIR _before_ fusion planning and Lum scheduling [18, 22]. Because reverse-mode differentiation emits ordinary `blaze.loop_nest` ops rather than external autograd callbacks, generated backward passes run through the exact same loop normalization, online/epilogue fusion, `--verify` checks, and standalone C-ABI codegen across all six backends.

### 4.1 How Loop-Nest Differentiation Works

##### Certifying parallel vs. reduction axes.

For each forward loop nest $Y[\beta(\mathbf{i})]\mathrel{\oplus}=f(X[\alpha(\mathbf{i})],\dots)$ and each active (non-`@frozen`) input $X$, the AD pass differentiates the scalar `RegionTerm` body and reverses how $\alpha(\mathbf{i})$ indexes $X$:

1. 1.

**One-to-one reads stay parallel:** Any loop axis where distinct iterations read distinct elements of $X$ writes to disjoint locations in $\text{d}X$, and is marked parallel-safe in `blaze.ad_safe_parallel_dims`. 2. 2.

**Broadcast reads become explicit reductions:** Any forward parallel axis omitted from $\alpha$ (where all iterations along that axis read the same element of $X$, such as `weight[col]` shared across `row` in Listing 7) becomes an explicit sum axis in $\text{d}X$’s backward loop nest, avoiding racy GPU atomic adds by construction.

⬇

`@differentiable`

**fn**`kernel_main``(``@frozen``f32``[]``ctx``,``f32``[]``input``,``f32``[]``weight``,`

`f32``[]``row_sum_sq``,``f32``[]``output``)``{`

**var**`X``=``view``(``input``,``[32,``128]);`

**var**`Y``=``view``(``output``,``[32,``128]);`

**for**`row`**in**`0..32``{``row_sum_sq``[``row``]``=``0.0;``}`

**for**`row`**in**`0..32,``col`**in**`0..128``{`

`row_sum_sq``[``row``]``+=``X``[``row``,``col``]``*``X``[``row``,``col``];`

`}`

**for**`row`**in**`0..32,``col`**in**`0..128``{`

`Y``[``row``,``col``]``=``X``[``row``,``col``]`

`/``sqrt``(``row_sum_sq``[``row``]``/``128.0``+``1``e``-5)``*``weight``[``col``];`

`}`

`}`

Listing 0: Row-wise RMSNorm marked `@differentiable`; `--autodiff` emits backward loop nests with on-the-fly reduction replay and certified parallel axes.

##### Reduction replay, `@frozen` inputs, and quantized LoRA.

Instead of saving large 2D intermediate activation tensors to DRAM, Blaze recomputes compact per-row summaries (such as the 32-float `row_sum_sq` vector in Listing 7) on the fly during the backward pass (_segment replay_) and drops identity gradient copies statically. Inputs marked `@frozen` skip unused forward and gradient work completely, shrinking the activation tape to `0 B` when training small adapter or draft heads on top of frozen features. Because quantized weights decode through target-neutral `blaze_tile.codec` ops, backward passes also propagate input gradients directly through packed `Q4_K` dequantization loops for quantized LoRA without unpacking base weights to dense `bf16` or `f32` memory.

##### Two-step gradient verification.

To separate differentiation bugs from low-precision hardware rounding (`TF32`, `BF16`, `FP16`), CI first checks CPU backward kernels against `float64` central finite differences across an 86-test suite (error rules, per-op gradients, composite layers, and fuzzed programs), then checks CUDA, Metal, and hybrid Metal+ANE backward kernels against those verified CPU gradients. Full fine-tuning, LoRA, hybrid ANE offload, and split CPU/GPU training results are listed in Table 14 (Appendix D).

Figure 8: Live in-process speculative drafter training via `--autodiff` during Qwen3.5-9B (`Q4_K_M`) serving on RTX 4090 (3-session table in Appendix G). (a) Decode throughput across standard decoding, cold 5-token drafting ($0\%$ acceptance), and live `--autodiff` adaptation. (b) Per-turn acceptance rate, throughput, and drafter loss.

### 4.2 Live Speculative Draft Training in Pure C++17

Packaging forward verification, backward gradient kernels, and fused AdamW updates inside one C-callable library lets a pure-C++17 server update model weights live in GPU memory with zero Python dependencies. In online speculative decoding [15], a small EAGLE-style draft head [13] speeds up decoding only when its proposals match the target model’s output distribution on the live workload.

Linking a `@graph` Qwen3.5-9B (`Q4_K_M`) verifier with `--autodiff` drafter backward kernels (`0 B` activation cache via `@frozen` target hidden states) trains a 5-token drafter between HTTP requests using accepted target tokens. Target-model rejection sampling guarantees bit-identical greedy outputs while taking a cold untrained drafter from initial slowdown to high-acceptance speculative speedup over a 22-turn coding session (Figure 8, Table 20).

## 5 Zero-Dependency Host ABI and `@graph` Replay

Monolithic compiler runtimes hide kernel launch latency by taking control of GPU memory allocation, streams, and KV-cache layout, making them difficult to embed inside existing C++, Rust, or PyTorch servers. Blaze instead compiles each module into a standalone `.so` or `.dylib` behind a flat C ABI (`_simple`) and a lightweight ${\sim}50$-line C header (`blaze/host.h`; Listing 5).

⬇

`blaze_gpu_set_stream``(``app_stream``);`

`blaze_gpu_set_async``(1);`

`// Call 1 checks buffer aliasing & captures graph; Call 2+ replays`

`qwen_decode_step_simple``(&`**in**`,``&``weights``,``&``kv``,``&``logits``,``pos``);`

`blaze_boundary_wait``(``TAG_LOGITS``);`

Listing 0: Binding a caller stream and replaying a `@graph` decode step from C/C++.

##### The `_simple` C ABI and boundary events.

For each exported function `foo`, Blaze generates a C symbol `foo_simple` passing all array arguments ahead of scalar arguments. Every array crosses the boundary as a plain two-word struct `blaze_memref { void *data; int64_t size; }` with no framework headers required. Host applications bind their own `cudaStream_t` or `hipStream_t` (`blaze_gpu_set_stream`), manage paged KV caches directly [11], and wait only on specific device-to-host outputs using ring-buffered event tags (`blaze_boundary_wait`). Symbol checks (`nm -u`) enforce zero external links to `cuBLAS`, `cuDNN`, `hipBLASLt`, `MPSGraph`, `CoreML`, `MKL`, or `ATen`.

Figure 9: Amortized per-kernel launch cost under `@graph` replay vs. individual stream launches (probed values in Table 16, Appendix F).

##### How `@graph` capture and replay works.

Marking a multi-kernel step function (such as a $100+$-launch transformer or diffusion step) with `@graph` wraps the compiled body in three automatic steps:

1. 1.

**Static scratch packing:** Compile-time liveness analysis packs all internal `@scratch` arrays into one persistent device arena whose non-overlapping offsets are verified by `TV-SCRATCH` (Table 1). 2. 2.

**Safe first-call capture:** On Call 1, the prolog checks that writable output byte ranges $[p_{i},p_{i}+b_{i})$ do not overlap read-only inputs $[p_{j},p_{j}+b_{j})$, then captures all launches into a CUDA Graph, HIP Graph, or single Metal command buffer (`blaze_gpu_graph_enter_v2` / `exit_v2`). 3. 3.

**Tuple-keyed replay:** Captured graphs are keyed by the exact 64-bit tuple $\mathcal{K}=(p_{1},\dots,p_{m},n_{1},\dots,n_{m},s_{1},\dots,s_{k})$ of buffer pointers, lengths, and runtime scalar sizes, re-capturing or running eagerly if dynamic shapes or pointers change. Graph replay cuts per-kernel launch cost by $2.3\times$–$5.5\times$ on NVIDIA GPUs while matching stream launch latency on MI350X HIP (Figure 9, Table 16), and plugs directly into `torch.compile(backend=BlazeBackend())` by compiling an unbroken PyTorch FX graph into one `CUDAGraph`-replayed `.so`.

## 6 Experimental Evaluation

We evaluate Blaze across dense, MoE, and hybrid Gated-DeltaNet language models, text-to-image diffusion, vision CNNs, sparse graph and optimal-transport kernels, and on-device training across six hardware families. All measurements report warm-iteration medians on isolated machines with zero concurrent GPU workloads and zero vendor math libraries linked. Table 2 pins the evaluated hardware stacks and peer framework versions; Table 3 consolidates headline quantitative results across all evaluation dimensions, while complete per-model and per-kernel breakdowns appear in Appendices A–G.

Table 2: Pinned peer framework versions, compiler toolchains, and hardware drivers across evaluated platforms.

| **Platform**  | **Hardware & System Stack**                                                             | **Evaluated Peer Baselines (Pinned Version / Commit)**                                                                       | **Verification & Timing Gate**                                             |
| ------------- | --------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Blackwell DC  | HGX B200 (`sm_100a`, 180 GB) & B300 (`sm_103a`, 270 GB); Driver `595.112.07`, CUDA 13.2 | `llama.cpp` (`3e23348` B200, `aa631e0` B300; v1.0 series), `vLLM 0.34.0`, `SGLang 0.5.23` (`a987a5`), `PyTorch 2.15.0+cu132` | Layer/first-token golden, 128K passkey ($13/13$), PSNR vs. BFL ref         |
| Blackwell WS  | RTX PRO 6000 (`sm_120`), RTX 5090 (`sm_120`); CUDA 13.0                                 | `PyTorch 2.11.0+cu130`, `Triton 3.6.0`, NVIDIA `cuTile` (CUDA 13.0)                                                          | `float64` NumPy ref, 0 B register spills                                   |
| Ada / Hopper  | RTX 4090 (`sm_89`, 24 GB), H100 (`sm_90a`, 80 GB)                                       | `TorchInductor` (`torch.compile`), `Triton 3.8.0`, `llama.cpp` (`USE_GRAPHS=1`)                                              | 31-iter interleaved `CUDAGraph` median                                     |
| AMD CDNA4     | Instinct MI350X (`gfx950`, 256 CUs, 288 GB); ROCm `7.2.26015`                           | `PyTorch 2.11.0+rocm7.2` (`hipBLASLt`), `Triton 3.7.0+rocm7.2`, `Modular MAX 26.7.0`, `SGLang ROCm 0.5.23`, `llama.cpp` ROCm | `rocprofv3` 2-pass GPU counters, bit-exact token parity vs. RTX 4090       |
| Apple Silicon | M4 Mac mini (10c `apple9` GPU, 512b SME, 16c ANE); LLVM 21.1.8                          | `Mojo 1.2` (Metal), `Apple MLX 0.32.0` (`mlx-lm 0.31.3`), `JAX/XLA ARM 0.12`, `CoreML 9` (ANE dynamic)                       | `ci.sh --perf metal\|sme\|ane\|train`, `narrow=0`, `f32`/`f64` grad parity |
| x86-64 CPUs   | Ryzen 7 7800X3D (Zen 4), EPYC 9B45 (Zen 5), Xeon 6342                                   | `JAX/XLA CPU 0.12`, hand-intrinsics AVX-512; LLVM 21.1.7                                                                     | `Z3 4.15.4`, `Lean 4.36.0` (22 rules, `0 sorry`)                           |

Table 3: Consolidated cross-platform quantitative summary across end-to-end model inference, standalone kernels, `blaze_torch`, FLUX.3 onboarding, and `--autodiff` training (per-workload rows in Appendices A–G).

| **Category**        | **Hardware**         | **Workload Scope**     | **Blaze Rate / Lat.**                       | **Relative to Same-Hardware Peers**                                             | **Accuracy Gate**            |
| ------------------- | -------------------- | ---------------------- | ------------------------------------------- | ------------------------------------------------------------------------------- | ---------------------------- |
| E2E LLM Decode      | HGX B200/B300        | 9B–27B `Q4_K_M` (3)    | $113$–$355\,\text{tok/s}$                   | **1.14x–1.42x** `llama.cpp`; **1.20x–1.32x** `vLLM`/`SGLang`                    | `bad=0`, 128K $13/13$        |
| E2E LLM Prefill     | HGX B200/B300        | Qwen3-4B `BF16`        | $48.1$–$49.0\text{K}\,\text{tok/s}$         | **1.18x–1.45x** pf vs. `vLLM`/`SGLang`; 0.97x B200 dec                          | Exact argmax                 |
| E2E LLM Decode      | AMD MI350X           | BF16 (2) & `Q4_K` (3)  | $105$–$932\,\text{tok/s}$                   | **1.18x–1.61x** `llama.cpp` (0.98x Gemma); **1.02x–1.05x** MAX                  | 100% == 4090                 |
| Single-Source       | M4 / Zen 4 / 5090    | Unmodified `.blz`      | $10.9$–$248.9\,\text{tok/s}$                | Identical `.blz` on Metal, Arm SME, AVX-512, H100, 5090                         | Golden / token               |
| Standalone Ops      | HGX B200/B300        | `tcgen05` BF16/FP8     | $4{,}999\,\text{GB/s}$; $2.30\,\text{PF}$   | **1.44x–2.49x** mv, **1.12x–1.18x** rect. GEMM, 0.85x $4096^{3}$ `cuBLASLt`     | `f64` ref, 0 B spill         |
| Standalone Ops      | AMD MI350X           | 17-op CDNA4 suite      | $6{,}345\,\text{GB/s}$; $2.04\,\text{PF}$   | **1.23x** geomean vs. PyTorch ROCm 7.2 (11 ops) + 6 sub-byte ops                | $17/17$ $rel\text{-}L_{2}=0$ |
| Agentic Suites      | `sm_120`, MI350X, M4 | 8–13 clean-room ops    | $1.6\times$–$4.9\times$ less LOC            | **1.175x** Mojo 1.2 (M4 $8/8$); 0.972x cuTile; **1.58x** MI350X Iter-1          | Gate-2 `f64` PASS            |
| `blaze_torch` FX    | RTX 4090             | 22 HF & Vision runs    | $0.69$–$19.9\,\text{ms}$                    | **1.00x–1.85x** speed & **1.18x–3.71x** lower `f64` $L_{2}$ vs. `torch.compile` | **22/22** (TC 19/22)         |
| FLUX.3 Bring-Up     | B200, MI350X, 4090   | 5.55B DiT ($1024^{2}$) | $0.926\,\text{s}$ B200 (16 st)              | **1.63x** (B200 FP8R), **1.58x** (MI350X), **1.02x** `torch.compile` (4090)     | $34.5$–$47.5\,\text{dB}$     |
| `--autodiff` & Live | M4 / RTX 4090        | FT & C++17 drafter     | $550\,\text{ms}$; $363$–$429\,\text{tok/s}$ | **1.44x** vs. Apple MLX [9] FT; **2.62x–2.92x** live speculative AD             | Lossless tokens              |

Figure 10: Datacenter GPU end-to-end inference speedup relative to same-hardware peer baselines ($1.00\times=$ dashed vertical line; Tables 5–6, Appendix A) across (a) NVIDIA HGX B200 (`sm_100a`), (b) NVIDIA HGX B300 (`sm_103a`), and (c) AMD Instinct MI350X (`gfx950`).

Figure 11: Single-source cross-device throughput (log scale) across six unmodified `.blz` model families compiled to native datacenter GPUs, workstation GPUs, Apple Metal, Arm SME, and x86 Zen 4 CPUs. Dark diamond markers indicate the best same-chip peer baseline where supported (Appendix A).

### 6.1 End-to-End Model Inference

Figures 10–11 and Table 3 evaluate unmodified `.blz` model definitions compiled across datacenter GPUs, Apple Silicon, and x86-64 CPUs (Tables 5–7). Three compiler mechanisms explain the observed performance profile across architectures:

1. 1.

**Fused sub-byte decode without separate dequantize passes.** On Blackwell and MI350X, autoregressive `Q4_K_M` decode is memory-bandwidth bound and launch-latency sensitive. Synthesizing inline `blaze_tile.codec` SWAR unpacking inside fused RMSNorm, QKV/gate-up projection, and Gated-DeltaNet recurrence stages [27] (replayed as one `@graph` step) eliminates both intermediate activation writes and per-op dispatch gaps, outperforming hand-tuned `llama.cpp` [8], `vLLM` [11], and `SGLang` [29] across 9B–27B checkpoints (while `SGLang`’s Triton linear-attention kernel fails at launch on `sm_103a`). 2. 2.

**Table-driven matrix-ISA retargeting on prefill.** During batched prefill, `blaze-tile-schedule` routes the same `blaze_tile.program` to 5th-generation `tcgen05.mma` with Tensor Memory (TMEM) on B200/B300 and 64-lane MFMA on MI350X, outperforming `vLLM`, `SGLang`, and `Modular MAX` [17] without vendor BLAS calls. 3. 3.

**Deterministic cross-vendor numerical agreement.** Because explicit `.blz` casts fix `f32` accumulation and `blaze-tile-schedule` parameterizes reduction trees by probed wave width (32-lane NVIDIA warps vs. 64-lane CDNA4 wavefronts), MI350X, B200, B300, and RTX 4090 generate bit-identical greedy token sequences and pass 32K–128K passkey retrieval gates.

### 6.2 Standalone Kernel Throughput and Envelope Boundaries

Figure 12: Schedule-free MI350X kernel speedup relative to PyTorch ROCm 7.2 across the 11 natively expressible suite ops (Tables 8–9, Appendix B). Six additional sub-byte quantized ops have no native PyTorch counterpart.

Schedule-free standalone kernel benchmarks (Figure 12, Table 3, Appendix B) isolate where neutral tile synthesis matches or trails hand-written vendor assembly:

- •

**Bandwidth- and online-reduction-bound regimes:** On tall-skinny matrix-vector products, rotary embeddings, and online FlashAttention, Blaze exceeds `cuBLASLt`, PyTorch ROCm 7.2, and Metal Mojo 1.2 by streaming tiles near probed HBM3e peak read bandwidth and keeping running softmax statistics in registers or TMEM with zero spills.

- •

**Compute-saturated square GEMM boundary:** While Blaze outperforms `cuBLASLt` on rectangular LLM projection shapes and matches `hipBLASLt` on-GPU duration on MI350X $4096^{3}$ BF16 GEMM, `cuBLASLt` retains a $15\%$–$18\%$ advantage on square $4096^{3}$ B200/B300 BF16 GEMM via persistent 2-CTA cluster multicast schedules whose sub-wave geometry is not yet exposed in `.lum` (Section 7).

Figure 13: Evaluation of 22 unmodified HuggingFace and TorchVision configurations through `torch.compile(backend=BlazeBackend(), fullgraph=True)` on RTX 4090 (full table in Appendix E). (a) Speedup over default `torch.compile` (TorchInductor). (b) Output $L_{2}$ error reduction vs. `float64` eager reference; highlighted rows mark the 3 configurations where TorchInductor flipped the `float64` greedy argmax while `blaze_torch` matched $22/22$.

Figure 14: (a) Schedule-free 55-minute bring-up of 5.55B FLUX.3-Image-Klein ($1024\times 1024$, 16 steps) vs. PyTorch across HGX B200, MI350X, and RTX 4090. (b) MI350X long-context prefill scaling from 4K to 32K tokens with $16/16$ passkey retrieval hits (Appendix B).

### 6.3 Unmodified PyTorch Models via `torch.compile`

Lowering PyTorch FX graphs directly into `.blz` modules via `BlazeBackend` captures all 22 evaluated HuggingFace and TorchVision configurations ($455$–$5{,}004$ ATen ops across dense Transformers, Gated-DeltaNet hybrids, GQA, and Inception-v3) as unbroken single-graph shared libraries with zero ATen fallbacks (Figure 13, Table 15). Beyond outperforming default TorchInductor [1] across all 22 configurations under identical `CUDAGraph` replay, `blaze_torch` consistently lowers output $L_{2}$ drift relative to `float64`: strict `f32` Tensor Core accumulation and two-phase `blaze_tile.codec` INT4 dequantization avoid the reduced-precision accumulation shortcuts that cause TorchInductor to flip the greedy argmax token on three configurations.

### 6.4 Zero-Schedule Model Bring-Up: FLUX.3-Image-Klein

To test whether the shared trunk generalizes to a newly released non-LLM architecture without per-model backend engineering, we onboarded Black Forest Labs’ 5.55B-parameter FLUX.3-Image-Klein flow-map diffusion transformer ($1024\times 1024$, 16 steps in `BF16` and row-scaled `FP8`) across CUDA, ROCm, and Metal in 55 minutes from checkpoint release using one `.blz` source file, one C++ host runner, and zero `.lum` schedules (Figure 14a, Table 3). Initial profiling exposed one missed FP8 epilogue fusion inside `@graph` loops; fixing that rule once in the target-independent fusion planner simultaneously accelerated both Blackwell `tcgen05` and CDNA4 MFMA backends.

## 7 Limitations and Related Work

### 7.1 Limitations

Reported measurements apply strictly to the pinned hardware and software configurations in Table 2. Three architectural limitations remain open:

1. 1.

**Emitter-owned sub-wave geometry and irregular prefetching.** In `ScheduleMirror.h`, `.lum` controls outer macro-geometry (block and register tiles `tile` and `register_tile`, staging depth `pipeline_stages` and `split_k`, wave/lane factors `waves_per_block`, `lane_run`, and `row_lanes`, multi-role `gpu_pipeline` channels, and a closed seven-mode contraction `leaf` selector), whereas intra-tile kernel geometry remains fixed inside backend emitters. Specifically, MMA atom choice, sub-wave $(\text{wave},\text{lane},\text{reg})\leftrightarrow(\text{row},\text{col})$ fragment and shared-memory layouts, register traversal order, and warp-specialized irregular gather/scan prefetching cannot yet be modified through `.lum`. This boundary explains why Iteration-3 raw HIP and Triton agents overtake Blaze on 2D bilinear grid sampling (`K07`), multi-pass Mamba-2 SSD scans (`K10`), sparse CSR SpMM (`K14`), and MI350X decode layers (Appendix C), and why `cuBLASLt`’s 2-CTA cluster kernels lead on square $4096^{3}$ B200 GEMM. 2. 2.

**Pre-emission formal verification TCB.** Because Lean 4 and Z3 verify algebraic/bit-vector rules and scheduled `blaze_tile` IR prior to target instruction emission (Table 1), final PTX/HSACO/MSL/LLVM code generation and IEEE-754 rounding behavior remain inside the trusted computing base and rely on Stage 4 `float64` Golden Shadow and silicon test suites. 3. 3.

**Hybrid ANE `lora_A` reduction dynamic range.** During hybrid Metal+ANE LoRA training (Table 14), `lora_B` backward projections match `f32` references on the ANE, whereas `lora_A` gradient reductions require `f32` accumulation on Metal or CPU to avoid `f16` underflow.

### 7.2 Related Systems

Table 4: Architectural comparison between Blaze and representative ML compilers, kernel DSLs, and inference runtimes.

| **System Family**                                | **Math / Schedule**           | **Native Targets**                   | **Sub-Byte Quants**    | **Formal Proofs**     | **Pre-Fusion AD & Host ABI**              |
| ------------------------------------------------ | ----------------------------- | ------------------------------------ | ---------------------- | --------------------- | ----------------------------------------- |
| Halide [23], Exo 2 [10]                          | Explicit external schedule    | CPU, GPU, custom ISA                 | Manual bit math        | Coq rewrites [14]     | Halide reverse AD; C ABI                  |
| Triton [25], TileLang [26], TK [24], cuTile [20] | Coupled in kernel source      | CUDA, ROCm (GPU only)                | Manual shift/mask      | None                  | Manual backward kernels                   |
| TVM [3], MPK [4]                                 | Schedule / megakernel         | CUDA, ROCm, CPU, NPU                 | Fixed formats          | Probabilistic eq.     | Graph-level AD; runtime VM                |
| TorchInductor [1], XLA, IREE                     | Opaque compiler heuristic     | CUDA, ROCm, CPU, Metal               | ATen / vendor libs     | None                  | Framework autograd coupled                |
| `llama.cpp` [8], vLLM [11], SGLang [29]          | Hand-written per-ISA trees    | Per-backend kernel trees             | Hand-coded GGUF / INT4 | None                  | Inference only                            |
| **Blaze (this work)**                            | **.blz math + .lum schedule** | **CUDA, ROCm, Metal, SME, CPU, ANE** | **23-format registry** | **22 Lean 4 + Z3/IR** | **MLIR `--autodiff` + zero-dep `@graph`** |

Table 4 compares Blaze with five categories of prior systems:

##### Algorithm–schedule decoupling and verified rewrites.

Halide [23] separated functional algorithm definitions from scheduling directives, later adding Coq-verified scheduling proofs [14], while Exo 2 [10] externalizes hardware intrinsics via extensible scheduling procedures. Blaze extends strict math–schedule separation to 23 sub-byte/block-scaled quantized formats, single-pass online reductions [5, 28], and six heterogeneous CPU/GPU/NPU targets, combining hash-anchored Lean 4 [19] compiler proofs with per-compile Z3 [6] and structural IR checks inspired by translation validation [16].

##### Tile-level GPU DSLs, layout algebras, and coding agents.

Triton [25], ThunderKittens [24], TileLang [26], and NVIDIA `cuTile` [20] raise SIMT programming to tile abstractions, while CuTe [2] and Triton Linear Layouts [30] formalize hierarchical and $\mathbb{F}_{2}$-linear thread-value mappings inside GPU code generators. In existing tile DSLs, however, tile sizes, pointer masking, shared-memory swizzles, or pipeline stages remain interleaved in GPU-only kernel source, precluding CPU/SME/ANE retargeting, requiring separate hand-written backward kernels [28], and complicating LLM kernel synthesis [21]. Blaze isolates loop math in `.blz` while keeping sub-wave layouts inside backend renderers, a boundary Section 8 proposes opening declaratively in `.lum`.

##### Whole-graph ML compilers and persistent megakernels.

TVM [3], TorchInductor [1], and MPK [4] optimize operator graphs via learned schedule search, FX lowering, or SM-level persistent megakernels. Blaze builds on MLIR [12] and probed hardware-table scheduling, bounding fusion by register pressure and compiling to zero-dependency `_simple` shared libraries with tuple-validated `@graph` replay rather than imposing a monolithic host VM.

##### Quantized inference engines and online speculative serving.

`llama.cpp` [8], MARLIN [7], vLLM [11], SGLang [29], Modular MAX [17], and Apple MLX [9] rely on hand-tuned per-ISA CUDA, HIP, Metal, or SIMD kernel trees, whereas Online Speculative Decoding [15] and EAGLE-3 [13] depend on Python autograd frameworks to update draft weights. Blaze synthesizes multi-vendor quantized kernels from one declarative codec registry and embeds zero-tape pre-fusion `--autodiff` [18, 22] directly inside standalone C++17 servers.

## 8 Conclusion and Future Directions

##### Conclusions on Blaze’s architecture.

Blaze shows that compiling plain scalar loops (`.blz`) and external schedules (`.lum`) through one shared, role-typed tile program (`blaze_tile.program`) delivers four practical benefits across heterogeneous hardware (Table 3):

- •

**Single-source portability without vendor math libraries.** Writing operators over typed views and one 23-format `blaze_tile.codec` table lets unmodified model code target 5th-generation Blackwell Tensor Cores, 64-lane CDNA4 matrix cores, Apple Metal, Arm SME, x86 AVX-512, and the Apple ANE, turning new-model bring-up from per-ISA kernel rewrites into shared fusion rules.

- •

**Fast, layered compile-time and runtime verification.** Passing all six backends through one narrow tile IR makes verification practical on every build: `verify-spec` catches checkpoint mismatches before codegen, hash-anchored Lean 4 proofs keep C++ bit codecs and rewrites honest, per-compile Z3 and IR checks catch 32-bit pointer wraparound and ring-buffer bugs, and Golden Shadow checks final machine code against `float64` on live inputs.

- •

**Unified inference and live in-process training.** Running `--autodiff` on loop nests _before_ fusion and scheduling bridges inference compilers and training frameworks, letting standalone C++ binaries fuse, verify, replay (`@graph`), and update weights in place without Python.

- •

**Reliable first-shot leverage for coding agents.** Keeping thread IDs, pointer strides, and barriers out of `.blz` gives coding agents a small, verified schedule search space (`--emit report`, `--emit schedule`, `--verify`) where schedule edits cannot corrupt operator math.

##### Opening sub-wave kernel geometry in `.lum`.

Our multi-round agent benchmarks also pinpoint the main limitation to lift next: while `.lum` controls outer tile sizes, pipeline depth, and wave counts, _sub-wave kernel geometry_ remains hardcoded inside C++ backend emitters behind a fixed seven-mode contraction `leaf` menu. Whenever squeezing out the last $15\%$–$30\%$ requires custom thread-to-element mappings, 2-CTA cluster multicast, or irregular gather/scan prefetching, agents using Blaze hit an emitter ceiling that raw HIP or Triton agents bypass by editing thread-level code directly.

Giving humans and agents that freedom does not require putting SIMT pointer math back into `.blz`. Because `blaze_tile.program` captures hardware-independent tile math while `blaze_tile.pipeline` and `.lum` capture hardware mapping, sub-wave geometry can move out of C++ emitters into `.lum` across three clean steps:

1. 1.

**Table-driven hardware atoms.** Expose target MMA, async-copy, and shuffle instructions (shape, precision, alignment, and register footprint) as composable `.lum` primitives instead of a fixed seven-entry `leaf` enum [10]. 2. 2.

**Declarative sub-wave layout maps.** Add explicit thread-to-value and shared-memory layout descriptors in `.lum` and `blaze_tile.pipeline` (building on CuTe [2] and $\mathbb{F}_{2}$ linear layouts [30]) so agents can directly reshape $(\text{wave},\text{lane},\text{reg})\leftrightarrow(\text{row},\text{col})$ assignments, register traversal orders, and irregular prefetch stages while leaving `.blz` and `--autodiff` unchanged. 3. 3.

**Z3-checked layout safety.** Verify every authored sub-wave layout and atom binding in `--verify` via Z3 for bijectivity (no dropped or aliased elements across lanes), bank-conflict bounds, and vector alignment before thin backend renderers emit instructions, pairing low-level geometric control with compile-time safety.

## References

[1] J. Ansel, E. Yang, H. He, N. Gimelshein, A. Jain, M. Voznesensky, B. Bao, P. Bell, D. Berard, E. Burovski, et al. (2024) PyTorch 2: faster machine learning through dynamic Python bytecode transformation and graph compilation. In Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS),
[2] C. Cecka (2026) CuTe layout representation and algebra. arXiv preprint arXiv:2603.02298.
[3] T. Chen, T. Moreau, Z. Jiang, L. Zheng, E. Yan, H. Shen, M. Cowan, L. Wang, Y. Hu, L. Ceze, C. Guestrin, and A. Krishnamurthy (2018) TVM: an automated end-to-end optimizing compiler for deep learning. In 13th USENIX Symposium on Operating Systems Design and Implementation (OSDI), pp. 578–594.
[4] X. Cheng, Z. Zhang, Y. Zhou, J. Ji, J. Jiang, Z. Zhao, Z. Xiao, Z. Ye, Y. Huang, R. Lai, H. Jin, B. Hou, M. Wu, Y. Dong, A. Yip, S. Wang, W. Yang, X. Miao, T. Chen, and Z. Jia (2026) MPK: a compiler and runtime for mega-kernelizing tensor programs. In 20th USENIX Symposium on Operating Systems Design and Implementation (OSDI),
[5] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Ré (2022) FlashAttention: fast and memory-efficient exact attention with IO-awareness. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 35, pp. 16344–16359.
[6] L. De Moura and N. Bjørner (2008) Z3: an efficient SMT solver. In International Conference on Tools and Algorithms for the Construction and Analysis of Systems (TACAS), pp. 337–340.
[7] E. Frantar, R. L. Castro, J. Chen, T. Hoefler, and D. Alistarh (2025) MARLIN: mixed-precision auto-regressive parallel inference on large language models. In Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming (PPoPP),
[8] G. Gerganov and contributors (2023) `llama.cpp`: LLM inference in C/C++. Note: `https://github.com/ggml-org/llama.cpp`
[9] A. Hannun, J. Digani, A. Katharopoulos, and R. Collobert (2023) MLX: efficient and flexible machine learning on Apple silicon. Note: `https://github.com/ml-explore/mlx`
[10] Y. Ikarashi, K. Qian, S. Droubi, A. Reinking, G. Bernstein, and J. Ragan-Kelley (2025) Exo 2: growing a scheduling language. In Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS),
[11] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. Gonzalez, H. Zhang, and I. Stoica (2023) Efficient memory management for large language model serving with PagedAttention. In Proceedings of the 29th Symposium on Operating Systems Principles (SOSP), pp. 611–626.
[12] C. Lattner, M. Amini, U. Bondhugula, A. Cohen, A. Davis, J. Pienaar, R. Riddle, T. Shpeisman, N. Vasilache, and O. Zinenko (2021) MLIR: scaling compiler infrastructure for domain specific computation. In IEEE/ACM International Symposium on Code Generation and Optimization (CGO), pp. 2–14.
[13] Y. Li, F. Wei, C. Zhang, and H. Zhang (2025) EAGLE-3: scaling up inference acceleration of large language models via training-time test. In Advances in Neural Information Processing Systems (NeurIPS),
[14] A. Liu, G. L. Bernstein, A. Chlipala, and J. Ragan-Kelley (2022) Verified tensor-program optimization via high-level scheduling rewrites. Proceedings of the ACM on Programming Languages (POPL) 6, pp. 1–28.
[15] X. Liu, L. Hu, P. Bailis, A. Cheung, Z. Deng, I. Stoica, and H. Zhang (2024) Online speculative decoding. In Proceedings of the 41st International Conference on Machine Learning (ICML), Vol. 235, pp. 31131–31146.
[16] N. P. Lopes, J. Lee, C. Hur, Z. Liu, and J. Regehr (2021) Alive2: bounded translation validation for LLVM. In Proceedings of the 42nd ACM SIGPLAN International Conference on Programming Language Design and Implementation (PLDI), pp. 65–79.
[17] Modular Inc. (2024) MAX and Mojo: unified heterogeneous compute platform. Note: `https://docs.modular.com`
[18] W. Moses and V. Churavy (2020) Instead of rewriting foreign code for machine learning, automatically synthesize fast gradients. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 33, pp. 12472–12485.
[19] L. d. Moura and S. Ullrich (2021) The Lean 4 theorem prover and programming language. In International Conference on Automated Deduction (CADE), pp. 625–635.
[20] NVIDIA Corporation (2025) CUDA Tile programming guide and Tile IR specification (CUDA 13.1). Note: `https://docs.nvidia.com/cuda/cutile-python`
[21] A. Ouyang, S. Guo, S. Arora, A. L. Zhang, W. Hu, C. Ré, and A. Mirhoseini (2025) KernelBench: can LLMs write efficient GPU kernels?. In Proceedings of the 42nd International Conference on Machine Learning (ICML),
[22] A. Paszke, D. D. Johnson, D. Duvenaud, D. Vytiniotis, A. Radul, M. J. Johnson, J. Ragan-Kelley, and D. Maclaurin (2021) Getting to the point: index sets and parallelism-preserving autodiff for pointful array programming. Proceedings of the ACM on Programming Languages (ICFP) 5, pp. 1–29.
[23] J. Ragan-Kelley, C. Barnes, A. Adams, S. Paris, F. Durand, and S. Amarasinghe (2013) Halide: a language and compiler for optimizing parallelism, locality, and recomputation in image processing pipelines. In Proceedings of the 34th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI), pp. 519–530.
[24] B. F. Spector, S. Arora, A. Singhal, D. Y. Fu, and C. Ré (2025) ThunderKittens: simple, fast, and adorable AI kernels. In International Conference on Learning Representations (ICLR),
[25] P. Tillet, H. T. Kung, and D. Cox (2019) Triton: an intermediate language and compiler for tiled neural network computations. In Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL), pp. 10–19.
[26] L. Wang, Y. Cheng, Y. Shi, Z. Mo, Z. Tang, W. Xie, T. Wu, L. Ma, Y. Xia, J. Xue, F. Yang, and Z. Yang (2026) TileLang: bridge programmability and performance in modern neural kernels. In International Conference on Learning Representations (ICLR),
[27] S. Yang, J. Kautz, and A. Hatamizadeh (2025) Gated delta networks: improving Mamba2 with delta rule. In International Conference on Learning Representations (ICLR),
[28] T. Zadouri, M. Hoehnerbach, J. Shah, T. Liu, V. Thakkar, and T. Dao (2026) FlashAttention-4: algorithm and kernel pipelining co-design for asymmetric hardware scaling. arXiv preprint arXiv:2603.05451.
[29] L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng (2024) SGLang: efficient execution of structured language model programs. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 37.
[30] K. Zhou, M. Lezcano, A. Goucher, A. Rakhmati, J. Niu, J. Lebar, P. Szczerbuk, P. Bell, P. Tillet, T. Raoux, and Z. Moudallal (2026) Linear layouts: robust code generation of efficient tensor computation using $\mathbb{F}_{2}$. In Proceedings of the 31st ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS),

## Appendix A Multi-Backend End-to-End Model Matrix

CI model suites gate throughput within $10\%$ of pinned hardware floors after discarding cold warmup iterations. Tables 5–7 report warm medians across datacenter GPUs, workstation GPUs, Apple Silicon, and x86-64 CPUs.

Table 5: End-to-end model and standalone `tcgen05` kernel throughput on NVIDIA HGX B200 (`sm_100a`) and HGX B300 (`sm_103a`).

| **Device**  | **Workload / Model**              | **Prefill / Lat.** | **Decode / Rate**  | **Same-Pod Peer Baselines**                                                         | **Gate**       |
| ----------- | --------------------------------- | ------------------ | ------------------ | ----------------------------------------------------------------------------------- | -------------- |
| HGX B200    | Qwen3.5-9B `Q4_K_M`               | 3,939 tok/s        | **355.1 tok/s**    | llama.cpp 250.0 (**1.42x**), vLLM 269.9 (**1.32x**), SGLang 276.5 (**1.28x**)       | `bad=0`        |
| (`sm_100a`) | Qwen3.6-27B `Q4_K_M`              | 1,180.7 tok/s      | **113.4 tok/s**    | llama.cpp 89.2 (**1.27x**; 116.3 / 1.30x eval)                                      | `bad=0`        |
|             | Gemma-4 26B `Q4_K_M`              | 124.9 ms TTFT      | **271.5 tok/s**    | llama.cpp 223.2 (**1.22x**)                                                         | parity PASS    |
|             | Qwen3-4B `BF16`                   | **48,140 pp2048**  | 347.1 tok/s        | vLLM 40,729 (**1.18x**), pp256 17,531 vs. 12,054 (**1.45x**), dec 356.4 (0.97x)     | argmax OK      |
|             | Inkling-2-Mini `IQ4_XS`           | 5,500 tok/s        | **132.8 tok/s**    | llama.cpp unsupported (schedule-free)                                               | 16/16 exact    |
|             | SmolLM-135M `BF16`                | —                  | 933.1 tok/s        | llama.cpp F16 1,030.6 tok/s                                                         | tok0 == 7042   |
|             | FLUX.3-Klein ($1024^{2}$)         | 0.926 / 1.01 s     | **57.9 / 62.8 ms** | PyTorch eager 94.4 / 65.5 ms (**1.63x** / **1.04x**); TC 33.5 / 39.2 ms             | 34.5 / 47.5 dB |
|             | `bf16_mv $14336\times 4096$`      | 23.51 $\mu$s       | **4,998.9 GB/s**   | cuBLASLt 3,469.9 GB/s (**1.44x**); $9728\times 2560$: **3,766.7 GB/s** (**2.49x**)  | 73.2% HBM3e    |
|             | `bf16_gemm $2048\times 4096^{2}$` | 52.47 $\mu$s       | **1,309.8 TF**     | cuBLASLt 1,173.5 TF (**1.12x**); $4096^{3}$: 1,261.6 vs. 1,484.6 TF (0.85x)         | 0 B spills     |
|             | `fp8_gemm $4096^{3}$ & 128K`      | 59.67 $\mu$s       | **2,303.3 TF**     | cuBLASLt 2,347.0 TF (0.98–1.04x); 128K: 27B 84.3, 9B 214.3 dec tok/s                | **13/13 HIT**  |
| HGX B300    | Qwen3.5-9B `Q4_K_M`               | 4,132 tok/s        | **346.0 tok/s**    | llama.cpp 259.8 (**1.33x**), vLLM 288.1 (**1.20x**), SGLang fail                    | `bad=0`        |
| (`sm_103a`) | Qwen3.6-27B `Q4_K_M`              | 1,189.3 tok/s      | **121.2 tok/s**    | llama.cpp 93.1 (**1.30x**)                                                          | `bad=0`        |
|             | Gemma-4 26B `Q4_K_M`              | 98.6 ms TTFT       | **266.9 tok/s**    | llama.cpp 234.3 (**1.14x**)                                                         | parity PASS    |
|             | Qwen3-4B `BF16`                   | **48,961 pp2048**  | 277.8 tok/s        | vLLM 39,926 pp2048 (**1.23x**); SGLang 13,413 vs. 17,580 pp256 (**1.31x**)          | 17/17 exact    |
|             | Inkling-2-Mini `IQ4_XS`           | 5,665.7 tok/s      | **135.1 tok/s**    | 107.4 tok/s MTP-3; llama.cpp unsupported                                            | 74/74 exact    |
|             | `bf16_gemm / mv & 128K`           | 49.9 / 14.7 $\mu$s | **1,377 TF**       | cuBLASLt 1,218.8 TF (**1.13x**); `mv` **3,403 GB/s** (**1.70x**); 128K 9B 222.1 dec | **13/13 HIT**  |

Table 6: End-to-end model matrix on AMD Instinct MI350X (`gfx950`), NVIDIA RTX 4090 (`sm_89`), Apple M4 (Metal, SME, ANE), and AMD Zen 4.

| **Backend / Device** | **Model**                    | **Precision** | **Prefill**     | **Decode / Step**  | **Peer Baseline & Accuracy Gate**                                    |
| -------------------- | ---------------------------- | ------------- | --------------- | ------------------ | -------------------------------------------------------------------- |
| AMD MI350X           | SmolLM-135M                  | `BF16`        | 938.5 tok/s     | **932.1 tok/s**    | MAX 916.1, SGLang 900.2, llama.cpp 654.6; 32/32 == 4090              |
| (`gfx950`)           | Qwen3-4B                     | `BF16`        | 14,351 tok/s    | **328.6 tok/s**    | SGLang 315.5, MAX 311.9, llama.cpp 203.5; 33/33 == 4090              |
|                      | Qwen3.5-9B / 3.6-27B         | `Q4_K_M`      | 3,340 / 1,221   | **275.5 / 105.1**  | llama.cpp 227.0 (**1.21x**) / 89.1 (**1.18x**); 64/64 == 4090        |
|                      | Gemma-4 26B-A4B              | `Q4_K_M`      | 978 tok/s       | 173.3 tok/s        | llama.cpp 176.5 (0.98x); 33/33 == 4090, 4/4 passkey HIT              |
|                      | FLUX.3-Klein ($1024^{2}$)    | `FP8R/BF16`   | 1.07 / 1.12 s   | **66.9 / 69.9 ms** | PyTorch ROCm 105.9 / 88.2 ms (**1.58x** / **1.26x**); PSNR 40.2/45.7 |
| NVIDIA RTX 4090      | Qwen3.5-9B / 3.6-27B         | `Q4_K_M`      | 8,026 / 2,312   | 157.3 / 46.2       | golden PASS, `bad=0`; 27B MTP-4: **99.4 tok/s** (64/64 exact)        |
| (`sm_89`)            | Qwen3-4B / Gemma-4 26B       | `BF16/Q4_K`   | 16,338 / 251 ms | 104.2 / 160.5      | 64/64 exact, 3/3 HF argmax; Gemma layer $\cos\geq 0.999$             |
|                      | Inkling-2 / SmolLM-135M      | `IQ4_XS/BF16` | 4,562 / —       | 113.8 / 921.0      | 16-tok prefix MATCH (`narrow=0`); argmax == 7042                     |
|                      | FLUX.3-Klein ($1024^{2}$)    | `FP8R/BF16`   | —               | 202.5 / 311.8 ms   | PSNR 40.75 / 40.58 dB; **1.02x** `torch.compile` (FP8R)              |
| Metal (`apple9`)     | Gemma-4 26B / Qwen3.5-9B     | `Q4_K_M`      | 267.0 / 186.4   | 25.04 / 18.3       | coherent, +113.7% / +9.7% pf vs. floor, `narrow=0`                   |
| M4 Mac mini          | Qwen3.6-27B / Inkling-2      | `Q4_K/IQ4_XS` | 35.5 / 196.8    | 5.8 / 15.54        | coherent / 16-tok golden MATCH, `narrow=0`                           |
|                      | SmolLM / FLUX.3 ($1024^{2}$) | `BF16`        | 232.5 / —       | 261.0 / 13.7 s     | argmax == 7042; FLUX.3 $\cos=1.0000$ vs. RTX 4090                    |
| Arm SME (M4)         | Qwen3.5-9B / SmolLM          | `Q4_K/BF16`   | 41.1 / 100.2    | 13.2 / 133.8       | `leaves=0`, OMP 1T==8T exact; argmax == 7042                         |
| Zen 4 AVX-512        | Qwen3.5-9B / SmolLM          | `Q4_K/F32`    | 99.0 / 263.2    | 10.9 / 251.0       | Stories110M 138.8 tok/s; deterministic warm == run hash              |
| Apple ANE (M4)       | K01 BF16 GEMM / LoRA         | `F16 HWX`     | —               | 2,582.5 $\mu$s     | **1.42x** CoreML 9 (3,659 $\mu$s), 448 LoRA disp./step, 133/133 PASS |

Table 7: Prebuilt `v0.4.0-alpha` wheel multi-architecture verification across 8 cloud/server targets (zero `hipcc` or host SDK build).

| **Device**              | **Target**   | **Kernel Throughput (Default $\to$ Tuned)**                       | **Models (Prefill / Decode)** | **Gate**                              |
| ----------------------- | ------------ | ----------------------------------------------------------------- | ----------------------------- | ------------------------------------- |
| NVIDIA H100 80GB        | `sm_90a`     | `vec_add` 1,945 GB/s; BF16 $4096^{3}$ 311.3 $\to$ **499.5 TF**    | Qwen3.5-9B **4,841 / 298.2**  | $rel\text{-}L_{2}=4.45\times 10^{-6}$ |
| NVIDIA A100 80GB        | `sm_80`      | `vec_add` 1,313 GB/s; BF16 $4096^{3}$ 161.6 $\to$ **227.4 TF**    | Qwen3.5-9B **2,400 / 168.1**  | PyTorch `cu132` $rel\text{-}L_{2}=0$  |
| NVIDIA RTX 5090         | `sm_120`     | `vec_add` 1,560 GB/s; BF16 $4096^{3}$ 148.3 $\to$ **166.7 TF**    | Qwen3.5-9B **7,068 / 248.9**  | 79.6% FP32-accum peak                 |
| NVIDIA A40              | `sm_80/86`   | `vec_add` 526 GB/s; BF16 $4096^{3}$ **94.0 TF**                   | SmolLM 556 / 682 tok/s        | 63% peak, ref PASS                    |
| AMD EPYC 9B45 (Zen 5)   | `cpu`        | `vec_add` 130.4 GB/s; F32 $1024^{3}$ **603.5 GF**                 | Qwen3.5-9B **82.3 / 16.1**    | `tok0=248046, AD PASS`                |
| Intel Xeon Gold 6342    | `avx512`     | F32 $1024^{3}$ **465.4 GF**; Q4_K 38.1, Q8_0 82.5 GB/s            | SmolLM **217.4 / 197.0**      | 91–96% VNNI, 0 `SIGILL`               |
| Xeon Broadwell (AVX2)   | `cpu`        | `vec_add` 21.9 GB/s; F32 $1024^{3}$ 47.0 GF; Q4_K 3.22 GB/s       | SmolLM 13.1 / 15.4 tok/s      | 0 `%zmm`, 0 `SIGILL`                  |
| Linux ARM64 (`aarch64`) | `neon/cross` | NEON `matmul_128` $2.02\times 10^{-7}$; offline `gfx950`/`sm_90a` | 28/28 unit & 6/6 sec PASS     | max `GLIBC_2.34`                      |

## Appendix B AMD Instinct MI350X Kernels, `rocprofv3` Counters, and Long Context

Tables 8 and 9 report the 17-kernel MI350X suite ($rel\text{-}L_{2}=0.00$) against PyTorch ROCm 7.2 and two-pass `rocprofv3` hardware counters; long-context 4K–32K passkey scaling ($16/16$ HIT across four models) is plotted in Figure 14b.

Table 8: MI350X (`gfx950`, 256 CUs, 6,468 GB/s probed read BW) 17-kernel suite vs. PyTorch ROCm 7.2 (`N/E` = not natively expressible in PyTorch). GPU durations in parentheses come from two-pass `rocprofv3` counters.

| **Kernel**                   | **Blaze ($\mu$s)** | **Blaze Rate**       | **PyTorch ROCm 7.2 ($\mu$s)** | **PyTorch Rate** | **Speedup vs. PyTorch**                 |
| ---------------------------- | ------------------ | -------------------- | ----------------------------- | ---------------- | --------------------------------------- |
| `gemm_fp8_4096`              | 67.4 (65.0 GPU)    | 2,037.9 TF           | 58.5                          | 2,348.8 TF       | 0.87x                                   |
| `gemm_mxfp4_4096`            | 103.8 (98.1 GPU)   | 1,324.1 TF           | N/E                           | N/E              | Blaze only                              |
| `gemm_bf16_4096`             | 155.6 (117.5 GPU)  | 883.1 TF (1,170 GPU) | 119.8                         | 1,147.5 TF       | 0.77x (**1.02x GPU**)                   |
| `gemm_bf16_mlp`              | 87.5 (80.7 GPU)    | 527.8 TF             | 67.6                          | 682.5 TF         | 0.77x                                   |
| `gemm_bf16_small`            | 20.5               | 265.4 TF             | 14.3                          | 380.4 TF         | 0.70x                                   |
| `matvec_bf16_4096x14336`     | 18.5               | **6,344.5 GB/s**     | 25.3                          | 4,649.8 GB/s     | **1.37x (98% HBM BW)**                  |
| `matvec_bf16_4096`           | 7.0                | 4,769.7 GB/s         | 12.8                          | 2,617.5 GB/s     | **1.83x**                               |
| `matvec_q4k_4096x14336`      | 14.8               | 2,231.0 GB/s         | N/E                           | N/E              | Blaze only                              |
| `matvec_q8_0_4096`           | 12.5               | 1,431.3 GB/s         | N/E                           | N/E              | Blaze only                              |
| `matvec_q6k_4096`            | 12.2               | 1,127.4 GB/s         | N/E                           | N/E              | Blaze only                              |
| `matvec_mxfp4_4096`          | 9.3                | 964.4 GB/s           | N/E                           | N/E              | Blaze only                              |
| `matvec_q4k_4096`            | 10.0               | 943.6 GB/s           | N/E                           | N/E              | Blaze only                              |
| `fa_prefill_d128`            | 28.8               | 74.7 TF              | 36.6                          | 58.7 TF          | **1.27x**                               |
| `fa_decode_d128`             | 13.8               | 1.21 TF              | 37.5                          | 0.45 TF          | **2.71x**                               |
| `rope_d128`                  | 7.6                | 2,219.2 GB/s         | 36.0                          | 465.5 GB/s       | **4.74x**                               |
| `rmsnorm_4096`               | 6.8                | 1,227.6 GB/s         | 5.8                           | 1,453.5 GB/s     | 0.85x                                   |
| `softmax_4096`               | 7.2                | 2,317.3 GB/s         | 5.8                           | 2,902.9 GB/s     | 0.80x                                   |
| **11-Kernel Geometric Mean** | —                  | —                    | —                             | —                | **1.23x (17/17 $rel\text{-}L\_{2}=0$)** |

Table 9: Two-pass `rocprofv3` hardware counters for matrix-core GEMM kernels on AMD Instinct MI350X.

| **Suite Kernel**  | **Dispatched Symbol**  | **WG** | **LDS (B)** | **VGPR** | **Dur ($\mu$s)** | **MFMA** | **LDS** | **Conf.** | **WAIT** | **R/W (MB)** |
| ----------------- | ---------------------- | ------ | ----------- | -------- | ---------------- | -------- | ------- | --------- | -------- | ------------ |
| `gemm_bf16_4096`  | `dense_0_256x256x64`   | 512    | 131,072     | 104      | 117.5            | 4.19M    | 4.33M   | 0.12      | 4.35M    | 96.1 / 64.2  |
| `gemm_bf16_mlp`   | `dense_0_64x128x128`   | 512    | 98,304      | 88       | 80.7             | 1.41M    | 4.24M   | 0.02      | 0.58M    | 86.0 / 8.0   |
| `gemm_fp8_4096`   | `dense_2_256x256x128`  | 512    | 131,072     | 104      | 65.0             | 1.05M    | 1.70M   | 0.31      | 1.90M    | 48.0 / 64.2  |
| `gemm_mxfp4_4096` | `bs_mxfp4_256x256x128` | 512    | 102,400     | 112      | 83.2             | 1.05M    | 1.75M   | 0.30      | 2.76M    | 33.6 / 64.3  |

## Appendix C Clean-Room Coding-Agent Evaluation Across Six Backends

Tables 10–13 report the clean-room coding-agent evaluations across NVIDIA Blackwell (`sm_120`, B200, B300), AMD MI350X (`gfx950`), Apple M4 (Metal, Arm SME, ANE), and AMD Zen 4 x86-64 CPUs.

Table 10: Clean-room coding-agent results on NVIDIA Blackwell `sm_120` (RTX PRO 6000 Server Edition, CUDA 13.0, 0 B spills across all 10 kernels; `L` = non-comment lines of code).

| **ID**  | **Workload**          | **Blaze ($\mu$s/L)** | $rel\text{-}L_{2}$ | **Regs**      | **cuTile ($\mu$s/L)** | **Triton ($\mu$s/L)** | **CUDA ($\mu$s/L)** | **vs. cuTile** | **vs. Tr.** |
| ------- | --------------------- | -------------------- | ------------------ | ------------- | --------------------- | --------------------- | ------------------- | -------------- | ----------- |
| K01     | BF16 GEMM+Bias        | 36.97 / 28           | $2.05\text{e-}6$   | 128           | 36.91 / 72            | 39.00 / 74            | 40.99 / 204         | 1.00x          | **1.06x**   |
| K02     | GroupNorm+SiLU        | 37.12 / 52           | $8.61\text{e-}8$   | 36            | 32.17 / 77            | 24.35 / 109           | 23.20 / 157         | 0.87x          | 0.66x       |
| K05     | AdaLN-Zero            | 11.44 / 22           | $2.28\text{e-}8$   | 40            | 16.49 / 78            | 13.97 / 55            | 12.34 / 93          | **1.44x**      | **1.22x**   |
| K07     | Bilinear GridSample   | 37.78 / 34           | $4.61\text{e-}6$   | 38            | 12.35 / 81            | 11.71 / 85            | 12.33 / 85          | 0.33x          | 0.31x       |
| K08     | Q4_K MM+Res+RMS       | 15.90 / 26           | $6.84\text{e-}3$   | 79            | 22.59 / 110           | 20.53 / 126           | 20.51 / 251         | **1.42x**      | **1.29x**   |
| K10     | Mamba-2 SSD scan      | 23.40 / 90           | $1.99\text{e-}7$   | 128           | 18.41 / 146           | 16.98 / 120           | 18.48 / 207         | 0.79x          | 0.73x       |
| K12     | Softcap CE+dLogits    | 252.17 / 50          | $5.97\text{e-}8$   | 40            | 183.05 / 88           | 182.96 / 74           | 182.14 / 138        | 0.73x          | 0.73x       |
| K14     | CSR Graph Attention   | 12.13 / 24           | $1.03\text{e-}7$   | 32            | 28.73 / 75            | 14.41 / 73            | 14.37 / 131         | **2.37x**      | **1.19x**   |
| K15     | Log Sinkhorn OT       | 100.11 / 51          | $2.05\text{e-}7$   | 48            | 131.25 / 127          | 53.03 / 94            | 40.98 / 149         | **1.31x**      | 0.53x       |
| K18     | Blockwise FP8 GEMM    | 58.98 / 56           | $3.84\text{e-}5$   | 208           | 43.01 / 124           | 37.24 / 132           | 34.86 / 269         | 0.73x          | 0.63x       |
| **All** | **10/10 Gate-2 PASS** | **433 L**            | —                  | **0 B spill** | 978 L (2.26x)         | 942 L (2.18x)         | 1,684 L (3.89x)     | **0.972x**     | 0.767x      |

Table 11: Clean-room coding-agent results on AMD Instinct MI350X `gfx950` (10 standalone kernels + 3 full 27B/MoE decode layers, converged iteration 3; `L` = non-comment lines of code).

| **ID**     | **Workload**               | **Blaze ($\mu$s/L)** | **ROCm Triton ($\mu$s/L)** | **Raw HIP ($\mu$s/L)** | **vs. Triton**      | **vs. Raw HIP** |
| ---------- | -------------------------- | -------------------- | -------------------------- | ---------------------- | ------------------- | --------------- |
| K01        | BF16 GEMM                  | 22.20 / 9            | 19.89 / 112                | 49.60 / 132            | 0.90x               | **2.23x**       |
| K02        | GroupNorm+SiLU             | 48.40 / 35           | 30.30 / 157                | 19.36 / 158            | 0.63x               | 0.40x           |
| K05        | AdaLN-Zero                 | 13.51 / 23           | 19.24 / 88                 | 14.21 / 90             | **1.42x**           | **1.05x**       |
| K07        | Bilinear GridSample        | 18.56 / 28           | 15.39 / 93                 | 11.89 / 97             | 0.83x               | 0.64x           |
| K08        | Q4_K+Res+RMSNorm           | 19.46 / 12           | 33.50 / 153                | 26.40 / 215            | **1.72x**           | **1.36x**       |
| K10        | Mamba-2 SSD scan           | 126.30 / 76          | 47.10 / 160                | 40.80 / 188            | 0.37x               | 0.32x           |
| K12        | Softcap CE+dLogits         | 117.10 / 33          | 82.70 / 87                 | 64.10 / 131            | 0.71x               | 0.55x           |
| K14        | CSR Graph SpMM             | 93.00 / 35           | 19.34 / 72                 | 21.70 / 99             | 0.21x               | 0.23x           |
| K15        | Sinkhorn OT                | 173.50 / 46          | 350.20 / 84                | 95.20 / 152            | **2.02x**           | 0.55x           |
| K18        | Blockwise FP8 GEMM         | 47.90 / 30           | 45.60 / 171                | 29.30 / 236            | 0.95x               | 0.61x           |
| M1         | Qwen3.6-27B DeltaNet layer | 179.70 / 106         | 162.10 / 360               | 139.30 / 410           | 0.90x               | 0.78x           |
| M2         | Qwen3.6-27B GQA layer      | 231.10 / 134         | 180.40 / 432               | 145.30 / 468           | 0.78x               | 0.63x           |
| M3         | Inkling-2 MoE layer        | 167.70 / 188         | 182.00 / 577               | 137.00 / 644           | **1.09x**           | 0.82x           |
| **Median** | **13/13 Accepted**         | **35 L (1.0x)**      | 153 L (4.37x)              | 158 L (4.51x)          | **1.58x at Iter 1** | —               |

Table 12: Schedule-free Blaze Metal vs. Mojo 1.2 (M4 Mac mini, 8/8 faster) and Blackwell B200/B300 3-step clean-room hill climbs.

| **Metal M4 Mac mini (Schedule-Free vs. Mojo 1.2)** |                    |                   |           |          | **Blackwell B200 / B300 3-Step Hill Climb** |                     |                          |                     |             |
| -------------------------------------------------- | ------------------ | ----------------- | --------- | -------- | ------------------------------------------- | ------------------- | ------------------------ | ------------------- | ----------- |
| **Kernel**                                         | **Blaze $\mu$s/L** | **Mojo $\mu$s/L** | **Spd.**  | **LOC**  | **GPU**                                     | **Kernel**          | **Blaze $0\!\to\!$Best** | **Triton $\mu$s/L** | **vs. Tr.** |
| K01 BF16 GEMM                                      | 2,597 / 19         | 2,680 / 228       | **1.03x** | 12.0x    | B200                                        | K01 BF16 $4096^{3}$ | 109.3$\to$**107.8**/14   | 112.9 / 30          | **1.05x**   |
| K02 GroupNorm                                      | 1,045 / 45         | 1,090 / 199       | **1.04x** | 4.4x     | B200                                        | K02 BF16 mv         | 30.0$\to$**29.1**/11     | 29.8 / 18           | **1.02x**   |
| K03 DW+PW Conv                                     | 355 / 40           | 387 / 251         | **1.09x** | 6.3x     | B200                                        | K03 Q4_K mv         | 13.1$\to$**12.7**/12     | N/E (2.23 TB/s)     | PASS        |
| K05 AdaLN-Zero                                     | 785 / 24           | 845 / 170         | **1.08x** | 7.1x     | B300                                        | K01 BF16 $4096^{3}$ | 106.4$\to$**103.8**/14   | 114.1 / 30          | **1.10x**   |
| K07 GridSample                                     | 467 / 58           | 468 / 156         | **1.00x** | 2.7x     | B300                                        | K02 BF16 mv         | 29.7$\to$**28.9**/11     | 30.4 / 18           | **1.05x**   |
| K08 Q4_K+RMS                                       | 563 / 29           | 664 / 277         | **1.18x** | 9.6x     | B300                                        | K03 Q4_K mv         | 12.5$\to$**12.1**/12     | N/E (2.35 TB/s)     | PASS        |
| K11 DeformAttn                                     | 118 / 82           | 215 / 160         | **1.83x** | 2.0x     |                                             |                     |                          |                     |             |
| K15 Sinkhorn                                       | 148 / 41           | 197 / 202         | **1.33x** | 4.9x     |                                             |                     |                          |                     |             |
| **All (8/8 faster)**                               | **338 L**          | 1,643 L           | **1.18x** | **4.9x** |                                             |                     |                          |                     |             |

Table 13: Clean-room coding-agent kernel results on AMD Zen 4 AVX-512 CPU (vs. JAX/XLA CPU 0.12) and Apple M4 Arm SME / ANE (vs. JAX/XLA ARM 0.12 and CoreML 9; $7/8$ kernels faster on M4).

| **Platform**  | **Peer Baseline** | **Workload ID & Operation**                     | **Speedup vs. Peer**      | **Code Volume / Lowering Note**                             |
| ------------- | ----------------- | ----------------------------------------------- | ------------------------- | ----------------------------------------------------------- |
| AMD Zen 4 CPU | JAX/XLA CPU 0.12  | `K02 GroupNorm+SiLU / K05 AdaLN-Zero`           | **1.28x / 1.39x**         | Single fused AVX-512 loop nest                              |
| AMD Zen 4 CPU | JAX/XLA CPU 0.12  | `K04 Fused AdamW / K14 CSR Attention`           | **1.03x / 2.22x**         | $3.0\times$ fewer LOC on `K04`; zero vendor MKL             |
| Apple M4 ANE  | CoreML 9 (`f16`)  | `K01 BF16/F16 Matrix Multiplication`            | **1.42x**                 | Direct HWX program ($2{,}582.5$ vs. $3{,}659\,\mu\text{s}$) |
| Apple M4 SME  | JAX/XLA ARM 0.12  | `K08 Q4_K+RMSNorm / K04 AdamW / K12 Softcap CE` | **1.76x / 1.61x / 1.51x** | Native 512-bit outer-product SME & NEON ($7/8$ wins)        |

## Appendix D Compile-Time Autodiff (`--autodiff`) and On-Device Training

Table 14 summarizes end-to-end training and gradient verification across Metal, ANE, CUDA, and Zen 4 CPU ($86/86$ AD bench tests passing across tiers T0–T3).

Table 14: Compile-time `--autodiff` training and gradient verification summary across backends.

| **Training Regime**                  | **Device**          | **Measured Result**                                    | **Verification Gate / Breakdown**                                                        |
| ------------------------------------ | ------------------- | ------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| `f32 full-param FT vs. Apple MLX`    | M4 Mac mini (Metal) | **550.0 ms vs. 791.3 ms (1.44x)**                      | MLX: 145.8 ms fwd+bwd + 645.5 ms unfused Adam; Blaze: fused `adam_step.blz`              |
| Qwen3-0.6B rank-16 LoRA (500 steps)  | M4 Mac mini (Metal) | **602.4 tok/s, 0.426 s/step**                          | Eval loss within $6\times 10^{-4}$, train loss within $3\times 10^{-3}$ of PyTorch `f32` |
| Hybrid Metal fwd + ANE bwd LoRA      | M4 Metal + 16c ANE  | 269.1 tok/s, 0.981 s/step                              | 448 ANE dispatches/step; `lora_B` parity vs. `f32` at $T\in\{64,128,256\}$               |
| Qwen3-0.6B 28-layer full FT ($T=64$) | RTX 4090 (`sm_89`)  | $5.1\text{ s}\to 1.09\text{ s}\to\textbf{0.24 s/step}$ | 44/44 buffers vs. CPU oracle, $\cos=1.000000$, $rel\text{-}L_{2}\leq 2.2\times 10^{-3}$  |
| Split x86 CPU fwd + CUDA GPU bwd     | Zen 4 + RTX 4090    | Loss $4.70\to 3.0\times 10^{-5}$ (25 st)               | Seamless cross-device pairing over identical `_simple` C ABI                             |
| Quantized `Q4_K` LoRA (`q4k_lora`)   | CPU, CUDA, Metal    | CPU loss $5.35\to 0.069$                               | CUDA eval CE $5.05\to 4.74$; AD directly through packed `Q4_K` dequant loops             |

## Appendix E The 22-Configuration `blaze_torch` (`torch.compile`) Benchmark

Table 15 reports all 22 `blaze_torch` configurations on RTX 4090 (batch 1, sequence 16 for LMs, $1\times 3\times 299\times 299$ for `inception_v3`, 31 interleaved `CUDAGraph` iterations, zero ATen fallbacks, audited via `nm -u`).

Table 15: Complete 22-configuration `blaze_torch` vs. default `torch.compile` (TorchInductor) benchmark on RTX 4090 ($0$ ATen fallbacks across all 22 runs).

| **Model**                  | **Dtype**  | **Eager (ms)** | **Inductor (ms)** | **blaze_torch (ms)** | **Speedup** | **f64 $L\_{2}$ Gain** | **Argmax (Blaze/TC)** |
| -------------------------- | ---------- | -------------- | ----------------- | -------------------- | ----------- | --------------------- | --------------------- |
| `LiquidAI/LFM2.5-350M`     | `bfloat16` | 6.55           | 1.65              | **1.47**             | **1.12x**   | 1.65x                 | Pass / Pass           |
| `LiquidAI/LFM2.5-350M`     | `float16`  | 6.64           | 1.70              | **1.50**             | **1.13x**   | 1.33x                 | Pass / Pass           |
| `LiquidAI/LFM2.5-350M`     | `int4`     | 17.79          | 2.33              | **1.96**             | **1.19x**   | 1.20x                 | **Pass / Fail**       |
| `Qwen/Qwen3-0.6B`          | `bfloat16` | 16.01          | 3.31              | **2.51**             | **1.32x**   | 1.68x                 | Pass / Pass           |
| `Qwen/Qwen3-0.6B`          | `float16`  | 15.56          | 3.04              | **2.56**             | **1.19x**   | 1.29x                 | Pass / Pass           |
| `Qwen/Qwen3-0.6B`          | `int4`     | 40.41          | 4.51              | **3.42**             | **1.32x**   | 1.47x                 | Pass / Pass           |
| `Qwen/Qwen3.5-0.8B`        | `bfloat16` | 60.64          | 8.38              | **7.24**             | **1.16x**   | 1.62x                 | Pass / Pass           |
| `Qwen/Qwen3.5-0.8B`        | `float16`  | 60.67          | 8.42              | **7.28**             | **1.16x**   | 1.54x                 | Pass / Pass           |
| `Qwen/Qwen3.5-0.8B`        | `int4`     | 88.66          | 10.14             | **7.98**             | **1.27x**   | 1.41x                 | Pass / Pass           |
| `Llama-3.2-3B-Instruct`    | `bfloat16` | 13.56          | 8.89              | **8.36**             | **1.06x**   | 1.36x                 | Pass / Pass           |
| `Llama-3.2-3B-Instruct`    | `float16`  | 13.35          | 8.61              | **8.41**             | **1.02x**   | 1.41x                 | Pass / Pass           |
| `Llama-3.2-3B-Instruct`    | `int4`     | 110.12         | 11.57             | **9.18**             | **1.26x**   | 1.18x                 | Pass / Pass           |
| `Qwen/Qwen3-4B`            | `bfloat16` | 21.07          | 11.41             | **10.74**            | **1.06x**   | 1.37x                 | Pass / Pass           |
| `Qwen/Qwen3-4B`            | `float16`  | 20.58          | 10.83             | **10.80**            | **1.00x**   | 1.34x                 | Pass / Pass           |
| `Qwen/Qwen3-4B`            | `int4`     | 138.17         | 14.43             | **11.33**            | **1.27x**   | 1.24x                 | Pass / Pass           |
| `Qwen/Qwen3-8B`            | `int4`     | 285.48         | 36.77             | **19.90**            | **1.85x**   | 1.46x                 | Pass / Pass           |
| `openai-community/gpt2`    | `bfloat16` | 6.32           | 1.27              | **0.69**             | **1.83x**   | 2.11x                 | **Pass / Fail**       |
| `openai-community/gpt2`    | `float16`  | 6.21           | 1.18              | **0.70**             | **1.69x**   | **3.71x**             | Pass / Pass           |
| `Llama-3.2-1B-Instruct`    | `bfloat16` | 10.30          | 3.79              | **3.41**             | **1.11x**   | 1.28x                 | **Pass / Fail**       |
| `Llama-3.2-1B-Instruct`    | `float16`  | 10.27          | 3.64              | **3.42**             | **1.06x**   | 1.44x                 | Pass / Pass           |
| `torchvision/inception_v3` | `bfloat16` | 4.56           | 2.22              | **1.45**             | **1.53x**   | 1.33x                 | Pass / Pass           |
| `torchvision/inception_v3` | `float16`  | 4.53           | 2.17              | **1.45**             | **1.49x**   | 1.50x                 | Pass / Pass           |

## Appendix F Probed Hardware Tables and 23-Format Quantization Registry

Tables 16 and 17 document the probed device-table rows consumed by `blaze-tile-schedule` and the 23-format declarative quantization registry (`quant_format_registry.h`) driving `blaze_tile.codec` synthesis.

Table 16: Probed hardware specification rows driving neutral cost modeling and `blaze-tile-schedule`.

| **Device**      | **Row ID**  | **Units / Wave** | **Read BW** | **F32**  | **16-bit MMA** | **Low-Bit Matrix**        | **Stream / Graph** |
| --------------- | ----------- | ---------------- | ----------- | -------- | -------------- | ------------------------- | ------------------ |
| NVIDIA HGX B200 | `sm_100a`   | 148 SMs, w32     | 6,832 GB/s  | 71.5 TF  | 2,194.5 TF     | 4,390.9 FP8 / 8,795.4 FP4 | 2,236 / 628 ns     |
| NVIDIA HGX B300 | `sm_103a`   | 148 SMs, w32     | 6,658 GB/s  | 73.8 TF  | 2,276.8 TF     | 4,553.4 FP8 / 9,115.2 FP4 | 2,795 / 506 ns     |
| RTX PRO 6000 BW | `sm_120`    | 188 SMs, w32     | 1,538 GB/s  | 125.0 TF | 381.3 TF       | FP8 & block-scaled MMA    | 1,500 / 600 ns     |
| NVIDIA RTX 4090 | `sm_89`     | 128 SMs, w32     | 958 GB/s    | 84.3 TF  | 176.0 TF       | 352 TOPS INT8 / 293.1 FP8 | 1,170 / 511 ns     |
| AMD MI350X      | `gfx950`    | 256 CUs, w64     | 6,468 GB/s  | 117.8 TF | 2,171.9 TF     | 4,567.4 FP8 / 8,852.3 FP4 | 1,660 / 1,664 ns   |
| M4 Mac mini GPU | `apple9`    | 10c, SIMD 32     | 112 GB/s    | 3.98 TF  | 3.59 TF f16    | 3.98 TF int8 proxy        | 390 ns encoder     |
| M4 Mac mini SME | `m4.yaml`   | 4P+6E, 512b      | 102 GB/s    | 2.33 TF  | 2.29 TF        | 4.67 TOPS INT8            | 1,600 ns OMP       |
| M4 Mac mini ANE | `apple-m4`  | 16c, 2MB SRAM    | 57 GB/s     | —        | 10.46 TF sq    | 1.61 TF proj / 20.3 TOPS  | 85,000 ns floor    |
| Ryzen 7 7800X3D | `zen4.yaml` | 8c, AVX-512      | 62 GB/s     | 1.12 TF  | 2.27 TF        | 4.48 TOPS VNNI            | 1,050 ns OMP       |

Table 17: The 23-format declarative quantization registry (`QuantFormatRow`) grouped by scale and data codec mechanisms (`bpw` = effective bits per weight).

| **Codec Family**    | **QuantScaleCodec**       | **QuantDataCodec**     | **Layout**   | **bpw**   | **Registered `quant<F>` Formats (23 Total)**                                                                                                 |
| ------------------- | ------------------------- | ---------------------- | ------------ | --------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| Binary level        | `F16PosNeg`               | `U1Seq`                | Interleaved  | 1.25      | `gemlite.b1`                                                                                                                                 |
| Codebook / grid     | `K4DualNibble / SignWord` | `Grid8Signed / Grid4`  | Interleaved  | 2.31–3.06 | `gguf.iq2_xs` (2.3125), `gguf.iq3_xxs` (3.0625)                                                                                              |
| GGUF K-quants       | `K4Affine, K6Bit, K8Bit`  | `U2, U4, U4H1, U6`     | Interleaved  | 2.63–6.56 | `gguf.q2k` (2.625), `gguf.q4k` (4.5), `gguf.q5k` (5.5), `gguf.q6k` (6.5625)                                                                  |
| Non-linear LUT      | `K6Iq4xs, F16`            | `Iq4nlPair`            | Interleaved  | 4.25–4.50 | `gguf.iq4_xs` (4.25), `gguf.iq4_nl` (4.5)                                                                                                    |
| Block-scaled FP4/8  | `E8M0, UE8M0, UE4M3*`     | `E2M1*, F8E4M3`        | Inter./Split | 4.25–8.25 | `gguf.mxfp4` (4.25, `PlaneSplit`), `gguf.nvfp4` (4.5), `fp.nvfp4` (4.5), `fp.mxfp8` (8.25)                                                   |
| Single-level affine | `F16*, BF16Affine`        | `U4, U4Seq, U4H1, I8`  | Interleaved  | 4.50–8.50 | `gguf.q4_0`, `hqq.hqq4`, `mlx.affine4`, `mlx.affine4_bf16` (4.5); `gguf.q4_1` (5.0); `gguf.q5_0` (5.5); `gguf.q5_1` (6.0); `gguf.q8_0` (8.5) |
| Dense KV-cache      | `F32Group`                | `Lowbit4Dense, 6Dense` | Plane tail   | 5.00–7.00 | `kvc.tq4` (5.0), `kvc.tq6` (7.0)                                                                                                             |

## Appendix G Verification Receipts, Soundness Bugs Caught, and Live Online Draft Training

Tables 18–20 list the 22-theorem Lean 4.36.0 rule catalog (paired with the Qwen3.5-9B verification record summary across backends), the 7 C++ compiler soundness bugs caught and fixed during Lean 4 formalization and 57-anchor correspondence auditing, and the 3-run online `--autodiff` speculative decoding summary.

Table 18: Lean 4.36.0 machine-checked rule catalog (22 rules, zero `sorry`, zero user-declared axioms, $4.1\,\text{s}$ clean `lake build`, $<0.5\,\text{s}$ cached, anchored to 57 hashed C++ blocks) and baseline Qwen3.5-9B `--verify-cert` counts (CUDA: 1,304 dec / 230 pf = 814 `z3_smt` + 720 `structural_check`; ROCm: 1,303 / 230; Metal: 1,271 / 159; SME: 1,129 / 171; x86: 1,129 / 171; 0 failures).

| **Catalog ID**                | **Lean 4 Theorem(s)**                    | **Machine-Checked Property**                                                                                 |
| ----------------------------- | ---------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `LEAN-CODEC-Q4_0`             | `q4_0_walk_eq_elem, u16_reassembly`      | 32-elem split-half nibble walk in $[-8,7]$ and 2-byte `u16` word reassembly                                  |
| `LEAN-CODEC-Q4_1`             | `q4_1_walk_eq_elem`                      | 32-elem unsigned split-half nibble walk matches element-wise decode                                          |
| `LEAN-CODEC-Q8_0`             | `q8_0_walk_eq_elem, u16_reassembly`      | 32-elem signed byte walk with `signExtend 32` and 2-byte `u16` word reassembly                               |
| `LEAN-CODEC-Q4K`              | `q4k_pair_words_eq_elem_spec, pair_walk` | 12-byte 6-bit scale/min SWAR unpack, $(pos,pos+32)$ pair walk, and `0x0f0f0f0f` mask                         |
| `LEAN-CODEC-Q5K`              | `q4k_pair_words_eq_elem_spec, u4h1_walk` | 12-byte 6-bit scale/min SWAR unpack and U4H1 4-bit `qs` + 5th-bit `qh` pair walk                             |
| `LEAN-CODEC-Q6K`              | `q6k_pair_walk, q6k_swar_walk_signed`    | $(pos,pos+64)$ bytewise `ql`/`qh` pair walk and SWAR quadrant pack in $[-32,31]$                             |
| `LEAN-CODEC-MXFP4`            | `mxfp4_e2m1_packed, split_walk, e8m0`    | `0xC8643210` doubled-E2M1 LUT, 32-elem split-half walk, and non-NaN E8M0 half-scale                          |
| `LEAN-CODEC-TQ4`              | `tq4_dense_walk_eq_elem`                 | 32-elem (4-word) TQ4 dense 4-bit KV-cache walk matches byte-nibble decode in $[-7,8]$                        |
| `LEAN-CODEC-TQ6`              | `tq6_dense_carry_walk_eq_elem`           | 32-elem (6-word) TQ6 cross-word carry walk with OOB non-interference in $[-31,32]$                           |
| `CODEC-WORD-STEP-SWAR`        | `codec_word_step_swar_sound`             | Zero-borrow SWAR lane subtraction, 4-lane nibble pack, PTX `prmt.b32`+`lop3.b32` LUT16                       |
| `GEO-CTA-SWIZZLE-2D`          | `cta_swizzle_2d_bijection`               | Parametric 2D strip CTA swizzle bijection on $[0,\text{gridM})\times[0,\text{gridN})$ including tails        |
| `GEO-ASYNC-COL-CLAMP`         | `async_col_clamp_safe`                   | Dynamic `cp.async` 16B `srcSize` clamp in $[0,16]$, zero OOB, and 16 on interior fast path                   |
| `GEO-SPLIT-K-PARTITION`       | `split_k_partition_complete`             | `splitK` chunk partition covers $[0,K)$ pairwise disjointly                                                  |
| `GEO-WAVE-REDUCE-TREE`        | `wave_reduce_xor_tree_complete`          | Parametric $2^{p}$-lane XOR butterfly completeness (32 & 64 lanes) + 5-round wave64 drop witness             |
| `GEO-RING-BUFFER-STAGE`       | `ring_buffer_stage_disjoint`             | $S$-stage ($S\geq 2$) ring-buffer slot disjointness and `wait_group` $(S-2)$ non-aliasing                    |
| `GEO-SMEM-XOR-SWIZZLE`        | `smem_xor_swizzle_clamped_sound`         | Shared-memory/LDS XOR bank-swizzle involution, $16/32\,\text{B}$ alignment, clamped $32/64\,\text{B}$ safety |
| `GEO-MMA-FRAG-MAP`            | `mma_frag_map_bijection`                 | `m16n8k16` / TF32 `m16n8k8` C-fragment bijection $[0,32)\times[0,4)\leftrightarrow[0,16)\times[0,8)$         |
| `NORM-FOLD-BOUNDED-DIV-REM`   | `norm_fold_bounded_div_rem_sound`        | Bounded $(aB+b)/B$ & mod cancellation, `Nat`/`Int` unit-divisor fold, 2D `view([M,N])` bijection             |
| `NORM-SPLIT-RANGE-GUARD`      | `norm_split_range_guard_sound`           | Range-guard $i<T$ loop-split reduction preservation, static guard polarities, disjoint writes                |
| `NORM-SPECULATE-COVERED-READ` | `norm_speculate_covered_read_sound`      | Single- and two-arm covered `scf.if` read speculation to `arith.select` + OOB/neg-idx witnesses              |
| `RT-SPLIT-K`                  | `rt_split_k_sound`                       | Multi-chunk exact associative sum over `splitK` partitions                                                   |
| `RT-SAFE-ONLINE-MAX`          | `rt_safe_online_max_sound`               | Extended-integer `safeMax` rescaling eliminates $(-\infty)-(-\infty)$ `NaN` and bounds exponents $\leq 0$    |

Table 19: Seven C++ compiler soundness bugs uncovered and fixed during Lean 4 formalization and 57-anchor correspondence auditing.

| **Rule / Anchor**             | **Compiler Module**       | **Soundness Defect Uncovered**                                                                                 | **How Caught & Fix Applied**                                                                                  |
| ----------------------------- | ------------------------- | -------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `LEAN-CODEC-TQ6`              | `QuantCodecProgram.cpp`   | Byte-192 / word-6 OOB read into `f32 scales[0]` at $g=7,t=31$ ($24\,\text{B}$ boundary)                        | Unconstrained `oobByte`/`oobWord` non-interference exposed tail read; added `hasNext` guards                  |
| `RT-SAFE-ONLINE-MAX`          | `TermGraph.cpp`           | `mayBeNegInf` stripped `safe_max` on loaded/parameter floats, permitting $(-\infty)-(-\infty)$ `NaN`           | Precondition audit against Lean theorem; kept `mayBeNegInf` conservative for general floats                   |
| `CODEC-WORD-STEP-SWAR`        | `QuantCodecProgram.cpp`   | `packByteLanes` confused bitmask bounds with max values and lacked shift/sub-tree lane isolation               | Proof audit added exact inclusive max tracking (`maxToMask`), `shiftRange` slack, root-only bias sub          |
| `NORM-SPECULATE-COVERED-READ` | `PredicatedStoreToSelect` | `readEarlierOnEveryPath` omitted $\text{elem}\geq 0$ (`arr[-1]`) and `runsOnEveryTrip` omitted $\text{step}>0$ | Covered-read proof exposed negative-index and non-positive-step gaps; enforced both guards                    |
| `NORM-SPLIT-RANGE-GUARD`      | `NormalizeNestsHelpers`   | `splitRangeGuards` stripped narrowing `IndexCastOp` without width checks and skipped `else` root check         | Split equivalence proof required bitwidth bound check and `else` passthrough array-root identity              |
| `NORM-FOLD-BOUNDED-DIV-REM`   | `FusionGraphUtils.cpp`    | `signedRangeOf`/`intRangeOfOp` ignored narrow integer widths (`i8`–`i32`) and assumed `remsi` $\geq 0$         | Signed `div`/`rem` audit propagated narrow bitwidths into `intRangeOfOp` and removed `remsi` shortcut         |
| `GEO-SMEM-XOR-SWIZZLE`        | `PTXComposable.cpp`       | Unconditional `& 7` mask and non-power-of-2 strides corrupted row bits on $32/64\,\text{B}$ tiles              | Clamped $\text{maxK}=\min(7,2^{p-4}-1)$, skipped $\text{strideBytes}\leq 16$, required power-of-2 row strides |

Table 20: Three replicated 22-turn sessions of live in-process `--autodiff` speculative drafter training on Qwen3.5-9B (`Q4_K_M`, RTX 4090, pure-C++17 HTTP server, 100% lossless greedy token parity).

| **Session**     | **Standard (T1–3)** | **Cold Draft (T4–6)** | **Online AD (T18–22)**  | **Peak Turn**     | **Accept (Tail / Peak)** | **AD Steps** | **Final Loss** |
| --------------- | ------------------- | --------------------- | ----------------------- | ----------------- | ------------------------ | ------------ | -------------- |
| Run 1 (Fig. 8b) | 136.4 tok/s (1.00x) | 88.8 tok/s (0.65x)    | **363.2 tok/s (2.66x)** | 424.1 (**3.11x**) | 83.0% / 95.0%            | 4,040        | 0.778          |
| Run 2           | 147.3 tok/s (1.00x) | 95.1 tok/s (0.65x)    | **429.4 tok/s (2.92x)** | 461.9 (**3.14x**) | 95.0% / 100.0%           | 3,956        | 0.494          |
| Run 3           | 145.7 tok/s (1.00x) | 94.9 tok/s (0.65x)    | **382.4 tok/s (2.62x)** | 430.1 (**2.95x**) | 83.0% / 96.0%            | 4,004        | 0.795          |
