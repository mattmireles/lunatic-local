# OpenAssembler: Customized Machine Learning Compilation and Whole-Model Execution

> **Paper metadata**
>
> - **Authors:** Qingyang Lucas Fang
> - **Published:** 2026-12-11
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.18701v1`
> - **Source URL:** https://arxiv.org/abs/2612.18701v1
> - **Edition:** arxiv:2612.18701v1
> - **Ingest source:** `README/Papers/pdfs/2026-fang-openassembler-customized-machine-learning-compilation-whole.pdf`
> - **PDF SHA-256:** `c9723264a87eea55f1abea228b1fe0ed1c0b945cbf96bb9d7c69a1a5acf7bf44`
> - **HTML SHA-256:** `b5e22b8410c40e155d34d255dcd1e3c9237df998b574d3fd6b514bc2fe05010a`
> - **Evidence Digest:** `21d03d154bf165b8b89e609f9926da769ea1975b7fef3e626d5636f73f9c0384`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Modern GPU deep-learning compilers such as TorchInductor and Triton emit PTX intermediate code and delegate final register allocation, instruction scheduling, and machine-code generation to NVIDIA’s closed-source `ptxas` assembler. **OpenAssembler** is an open-source native compiler (currently support SM80 (NVIDIA A100)) and runtime that eliminates `ptxas`, Triton, TorchInductor, and cuBLAS fallbacks from GPU code execution: every instruction executed on the GPU is generated, scheduled, and encoded as 128-bit SM80 SASS by OpenAssembler, spliced into a donor ELF cubin container, and verified by an ownership audit. In brief, OpenAssembler is designed to compile and run your customized ML repository with at least $20\%$ speed-up comparing to Triton and Inductor.

To construct a sound SM80 backend without vendor ISA documentation, we perform systematic black-box recovery across 13,800 observed instruction records (627 templates) and 136 bit-flip fuzzing seeds (17,408 binary mutations). Controlled A100 microbenchmarks measure scalar fixed-pipe latencies (4, 5, and 13 cycles across 42 instruction pairs), clocked `HMMA` throughput, six hardware-only concurrency and numeric hazards invisible to functional emulators, and a bit-exact 1,024/1,024-lane tensor-core nominal-exponent accumulation model. On top of this substrate, OpenAssembler applies Z3-proved 32-bit constant integer division, pressure-aware aligned register allocation and spilling, shape-general FP32 model kernels, a stage-pair FP16/BF16 tensor GEMM pipeline with 42 audited (34 nonbaseline, 8 retained) exact shape policies yielding $1.033\text{--}2.460\times$ speedups over its own reference, and per-phase/whole-step CUDA-graph replay (cutting `causal decoder small` forward host enqueue from $429\,\mu\text{s}$ to $52\,\mu\text{s}$).

Across five whole-model repositories on A100-40GB; compared against `Inductor/Triton optimizer` in the same worker, OpenAssembler achieves $1.32\text{--}4.99\times$ training and $2.14\text{--}4.52\times$ inference speedups in 19 of 20 passing measurements, trailing only on `causal decoder` inference ($0.95\times$). At the single-kernel level, however, we document where OpenAssembler still trails: same-source Nvidia native `ptxas` remains faster on all 42 forward ($1.040\text{--}1.288\times$, geometric mean $1.148\times$) and 34 backward ($1.009\text{--}1.539\times$, geometric mean $1.299\times$) tensor GEMM contracts due to $1.83\text{--}2.06\times$ non-tensor address/control overhead.

**Frontend: Kernel Route**

**PTX (`ptx/`)**

**Typed Python: static AST, `SourceGraph` and `barrier check`**

**CUDA C/C++: compiled through `nvcc --ptx`**

**Frontend 2: Model Route**

**Capture Model Graph**

**Autodiff & Planner: `differentiate and optimize ML workflow (shape specific)`**

**Kernel Emitters**

**Admitted SM80 PTX (`ptx.parse.Kernel`)** _needs tensor(kernel)?_

**SM80 Scalar Backend**

$\bullet$ Spill $\bullet$ Compile $\bullet$ Encode

**SM80 Tensor Backend**

$\bullet$ `TensorSelector`: `LDGSTS.128`, `LDSM.x4/x2`, `HMMA.16816`, `IADD3.X $\bullet$` `SB0` async group, `SB1..5` + WAR $\bullet$ `HMMA8` + `NOP` `drain15` + reuse bits $\bullet$ `TensorEncoder` (53 seeds + fields)

**Container & Ownership**

**container**: Reuse `ptxas` ELF skeleton; patch `EXIT_INSTR_OFFSETS`

**native Ownership**: SHA-256 audit of cubin, `.text`, regs, ABI; **zero fallback**

**Dual Verification**

**Kernel `--verify`: `ptx/interp.py` vs. `emu/machine.py` (poison, `fp.py`, `emu/tensor.py`)**

**Model `--verify`: CPU ref vs. GPU outputs, grads, optimizer**

**Runtime Audits: Kineto `audit_trace`, 16 B `0xA5` canaries**

**Execution Runtime**

**Runtime: `validate_bundle()`, CUDA driver `ctypes`, param block cache**

**Graphs & Fast Path: Per-phase CUDA graphs, scalar patching, `_fast_forward`, `TrainingReplay`**

**Safety & Serving: `STATUS_OPS` UVA, `memset_async`, `DecodeSession`**

**NVIDIA A100 (SM80)** 100% OA-Owned SASS

**OpenAssembler**

## 1 Introduction

Modern GPU deep learning stacks sit atop an opaque compilation boundary. High-level tensor compilers such as PyTorch 2/TorchInductor [1] and Triton [16] perform sophisticated graph fusion, tiling, and memory planning above Parallel Thread Execution (PTX) [13], yet hand every generated kernel to NVIDIA’s proprietary `ptxas` assembler to select native instructions, allocate registers, schedule dependencies, and emit Streaming Assembler (SASS) machine code inside ELF (Executable and Linkable Format) `cubin` containers. Below PTX, `ptxas` exposes neither its cost models nor its scheduling invariants, and public ISA documentation omits critical microarchitectural behaviors (because `ptxas` and `SASS` are closed source be Nvidia. Undocumented instruction-word bits that silently alter execution, asymmetric pipeline and guard-predicate latencies, asynchronous source-collection hazards, and the exact accumulation rounding order inside Tensor Core matrix units are among some notable ones that I can list here.

For ML compiler/kernel researchers and engineers, this split creates two structural blind spots. First, optimizing solely at the graph or PTX level cannot isolate whether a speed-up or numerical discrepancy originates from algorithmic tiling, host launch overhead, or `ptxas`’s hidden code generation. Second, building a clean-room backend against functional PTX or SASS emulators alone is insufficient for real silicon: an interpreter or functional machine simulator checks arithmetic bit-for-bit yet executes warps with implicit lock-step re-convergence and zero memory or scoreboard latency, leaving hardware-only concurrency and timing hazards invisible until they corrupt outputs on a physical GPU, which violate data integrity.

### 1.1 Problem Statement.

Thus, can an open, end-to-end compiler and runtime own the entire GPU execution stack that involves customized ML kernels writtened in Python/CUDA C/C++ from these languages and PyTorch model graphs down to encoded SM80 SASS/CUDA Binary words on an NVIDIA hardware (in this case, A100) with zero vendor compute fallback (`ptxas`, Triton, TorchInductor, or cuBLAS).

Aside form compilation, can it empirically recovering undocumented hardware semantics, validating bit-exactness against independent references (often times, also in our case, using CUDA toolset), and achieving competitive whole-model throughput candidly?

We present **OpenAssembler**, an open-source compiler and CUDA runtime targeting NVIDIA hardware (here in A100 SM80). OpenAssembler unifies a standalone kernel pipeline (including PTX, static Python `@kernel`, and CUDA C/C++) and a CPU PyTorch model bridge onto a single clean-room backend, template-and-field-map 128-bit encoder, cubin splicer, and `ctypes`-based CUDA driver runtime. NVIDIA’s toolkit is strictly quarantined to non-executing frontend/container roles: `nvcc` lowers C++ syntax to PTX, `ptxas` supplies the initial ELF skeleton into which OpenAssembler splices its own `kernel` machine code (and produces reference binaries for differential testing), and `nvdisasm` disassembles the emitted `cubin` for verification. Every executed GPU compute instruction in production is generated and encoded by OpenAssembler.

### 1.2 Performances

Owning the complete stack exposes a sharp contrast between whole-model execution and single-kernel efficiency. OpenAssembler trains and runs inference faster than TorchInductor/Triton in 19 of 20 passing model-scale configurations ($1.32$–$4.99\times$ in training; $2.14$–$4.52\times$ in inference), with only `causal_decoder-standard` inference trailing at $0.95\times$ ($357\,\mu\text{s}$ vs. $339\,\mu\text{s}$). Crucially, our measurements show that these end-to-end gains stem primarily from **architectural choices** above individual instructions: shape-general FP32 kernels that eliminate per-shape admission holes, per-phase CUDA graphs with scalar argument patching and a guarded forward path, device-side index validation to ensure integrity and parallelism, and the fact that TorchInductor wraps forward/backward while leaving PyTorch’s optimizer host-dispatched. Conversely, at the single-kernel level, OpenAssembler remains slower than same-source `ptxas` on all 42 audited forward FP16/BF16 Tensor GEMM contracts (geometric mean $1.148\times$, range $1.040$–$1.288\times$) and all 34 backward GEMM contracts (geometric mean $1.299\times$, range $1.009$–$1.539\times$), even though it executes the exact same number of `HMMA` instructions and outperforms a matched default `cuBLAS GemmEx` call on six forward and three backward contracts. Nsight Compute [12] profiling traces this residual gap to $1.83$–$2.06\times$ more non-tensor address/control instructions and conservative `HMMA8`/`drain15` issue spacing dictated by pre-scheduling register allocation and a six-slot scoreboard budget.

### 1.3 Contributions.

This paper makes five core contributions:

1. 1.

**Dual-Front-End, Zero-Fallback SM80 Architecture (§2).** We design a unified architecture connecting standalone kernel languages (direct/inlined PTX, static AST-parsed Python `@kernel` with a 64-file/8 MiB `SourceGraph`, and CUDA C/C++ isolated via 14 PyTorch stub headers) and a CPU model capture/autodiff pipeline to shared scalar and tensor SM80 backends, ELF/`.nv.info` cubin splicing, dual SASS/PTX verification, Kineto `audit_trace`, and 16-byte `0xA5` allocation canaries. 2. 2.

**Empirical SM80 Reverse Engineering and Hazard Discovery (§3).** Through corpus mining ($13{,}800$ pairs yielding $627$ encoder templates), $136$-seed $\times$ $128$-bit mutation sweeps, and clocked hardware probes on A100, we uncover undocumented non-printed `ISETP` bits, a 4/5/13-cycle scalar and guard-predicate latency hierarchy, clocked `HMMA`/`LDSM` throughput bounds, six hardware-only bugs invisible to functional emulators (including loop-before-`BAR` split-warp corruption repaired by `BSSY`/`BSYNC` and a 6-issue shared-memory gap, `F2I` WAR hazards, and `FCHK` $<2^{-102}$ underflow), and a bit-exact ($1{,}024/1{,}024$ lanes) A100 `HMMA` nominal-exponent accumulation model. 3. 3.

**Formally Proved and Hardware-Aware Optimizations (§4).** We integrate Z3-proved constant integer division/remainder lowering ($66/66$ sequences over $2^{32}$ inputs, reducing $12$–$17$ `ptxas` instructions to $1$–$6$), 4$\times$ counted-loop unrolling, register-pressure scheduling, CFG-aware coalescing linear-scan allocation with bounded local spilling ($\leq 256$ slots, $\leq 65{,}536$ B), critical-path list scheduling, shape-general FP32 kernels, a two-stage SM80 Tensor GEMM pipeline with 7/7 XOR swizzle and a fail-closed 44-entry SHA-256-gated dispatch table, dual FP16 layout packing, exact-size liveness storage reuse, per-phase CUDA graphs with scalar node patching, and 97-scheme `fastmm` bilinear factorization. 4. 4.

**Five-Protocol Empirical Evaluation (§5).** We evaluate OpenAssembler across five unpooled A100 measurement protocols: whole-stack parity against eager PyTorch and TorchInductor/Triton, a 116-stage handwritten resident CUDA-graph audit (candidly reporting a $0/6$ strict FP16 whole-task gate failure alongside $368/368$ passing local checks), 42 forward and 34 backward GEMM contracts against same-source `ptxas` and `GemmEx`, 58 rowwise and 264 broad operators with a completion-fence ablation, and Nsight Compute root-cause attribution plus negative results. 5. 5.

**Auditable Artifact and Complete Gap Register (§6.2, Appendices A–F).** We release the compiler, 5,461 passing local tests, raw hardware evidence, and an explicit 51-item gap register (`G01`–`G51`: 3 resolved, 33 partial, 15 open) documenting every current microarchitectural, language, and runtime limitation.

##### Paper Roadmap.

Section 2 details OpenAssembler’s dual front ends, SM80 backends, cubin splicing, and verification infrastructure. Section 3 presents the empirical SM80 encoding, latency, hazard, and Tensor Core numeric discoveries. Section 4 covers compiler, kernel, and model-runtime optimizations. Section 5 reports our five-protocol A100 evaluation and Nsight Compute root-cause analysis. Section 6.2 examines threats to validity and the 51-item gap register, Section 6.3 situates OpenAssembler against prior work, and Section 6.5 concludes. Appendices A–F provide complete bitfield, probe, Z3 proof, contract, stage-timing, and gap tables.

## 2 System Architecture

OpenAssembler is structured around a clean separation between its two front halves: standalone GPU kernels and CPU-captured PyTorch models, as well as a single native SM80 backend, container splicer, verification engine, and CUDA driver runtime. NVIDIA toolkit tools appear strictly at non-executing boundaries: `nvcc --ptx` lowers CUDA C/C++ device syntax into PTX, `ptxas` (which is just the thing we reverse engineered) produces a matching ELF skeleton (and an offline reference binary for differential testing), and `nvdisasm` prints SASS (which is lowest human readable lanaguage, and it will and should be encoded into CUDA Binary files in the compilation process) listings. Every executed compute instruction on the Nvidia hardware is selected, scheduled, and encoded by OpenAssembler.

Figure 1: OpenAssembler standalone kernel compilation pipeline: PTX, CUDA C/C++, and statically AST-parsed Python `@kernel` sources converge on PTX parsing/linking. Enter OpenAssembler’s SM80 selection, allocation, scheduling, and encoding backend, and replace the executable text and metadata inside a `ptxas`-built ELF container for execution via the CUDA driver.

Figure 1 summarizes the standalone kernel flow, while Figure 2 details the full dual-front-end architecture, showing how both kernel inputs and PyTorch module graphs converge onto SM80 based SASS emission, CUDA Binary (later refer to cubin) splicing, dual functional/hardware verification, and zero-fallback driver execution.

**Frontend: Kernel Route**

**PTX (`ptx/`)**

**Typed Python: static AST, `SourceGraph` and `barrier check`**

**CUDA C/C++: compiled through `nvcc --ptx`**

**Frontend 2: Model Route**

**Capture Model Graph**

**Autodiff & Planner: `differentiate and optimize ML workflow (shape specific)`**

**Kernel Emitters**

**Admitted SM80 PTX (`ptx.parse.Kernel`)** _needs tensor(kernel)?_

**SM80 Scalar Backend**

$\bullet$ Spill $\bullet$ Compile $\bullet$ Encode

**SM80 Tensor Backend**

$\bullet$ `TensorSelector`: `LDGSTS.128`, `LDSM.x4/x2`, `HMMA.16816`, `IADD3.X $\bullet$` `SB0` async group, `SB1..5` + WAR $\bullet$ `HMMA8` + `NOP` `drain15` + reuse bits $\bullet$ `TensorEncoder` (53 seeds + fields)

**Container & Ownership**

**container**: Reuse `ptxas` ELF skeleton; patch `EXIT_INSTR_OFFSETS`

**native Ownership**: SHA-256 audit of cubin, `.text`, regs, ABI; **zero fallback**

**Dual Verification**

**Kernel `--verify`: `ptx/interp.py` vs. `emu/machine.py` (poison, `fp.py`, `emu/tensor.py`)**

**Model `--verify`: CPU ref vs. GPU outputs, grads, optimizer**

**Runtime Audits: Kineto `audit_trace`, 16 B `0xA5` canaries**

**Execution Runtime**

**Runtime: `validate_bundle()`, CUDA driver `ctypes`, param block cache**

**Graphs & Fast Path: Per-phase CUDA graphs, scalar patching, `_fast_forward`, `TrainingReplay`**

**Safety & Serving: `STATUS_OPS` UVA, `memset_async`, `DecodeSession`**

**NVIDIA A100 (SM80)** 100% OA-Owned SASS

**OpenAssembler**

Figure 2: End-to-end OpenAssembler architecture showing both front halves (Standalone Kernel Route and Pytorch Model/Module Route) converging onto admitted SM80 PTX, dispatching between the Scalar and Tensor backends, splicing SASS into ELF containers under zero-fallback ownership auditing, validating against dual functional/CPU/Kineto checks, and executing on A100 via per-phase CUDA graphs.

### 2.1 Frontend: Standalone Kernel Route

The kernel frontend entry-point normalizes every supported kernel language into a single PTX module before passing it to the backend, so all kernels in one source file share one compiled `cubin`.

##### Direct PTX, Linking, and Device Inlining

The parse stage of the front end parses PTX modules into `Kernel` objects containing typed `.param` signatures, launch directives (`.maxntid`, `.reqntid`, `.maxnreg`, `.minnctapersm`, `.maxnctapersm`), and storage declarations (`.shared`, `.local`, `.const`, `.global`, and `.extern .shared`). Parameter slots obey natural byte alignment (for example, `parameter_layout`, `parameter_load`), and decimal floating-point literals are parsed through IEEE binary64 [8] (`_decimal_float`) before narrowing at use (`_literal_f32`) to prevent premature single-precision rounding errors. Constant arithmetic expressions are evaluated by a pure Pratt parser over `s64`/`u64`/`f64` data types without host the default `eval` parser.

For multi-file device code, the OpenAssembler frontend linker deterministically resolves one root PTX unit and up to 64 unique device libraries (either `.ptx` or CUDA C/C++ sources). It validates `.target sm_80` and `.address_size 64`, caps signatures at 32 scalar inputs and at most one scalar return, forbids pointer annotations on device-library slots, enforces linkage rules (`visible`/`weak`/`private`/`extern`), remaps module-local indices, and emits a SHA-256 `scalar-ptx-source-link` provenance contract. Subsequently, the OpenAssembler frontend inline module specializes all direct invocations into the entry body by creating explicit `Slot` parameter copies, renaming lexical register scopes and branch labels, bounding expansion at call depth $\leq 32$ and $\leq 100{,}000$ statements, and running forward dataflow analysis to prove definite initialization of every return slot and parameter slot before any read.

##### Typed Python Frontend

The python frontend compiles `@kernel`-decorated functions (usually in customized Machine Learning kernels) purely by static AST traversal never importing or executing user Python modules. Its type system distinguishes compute scalars (`i32`, `u32`, `i64`, `u64`, `f32`) from storage-only element types (`f16`, `bf16`, `i8`, `u8`, `i16`, `u16`, and `bool` mapped to `pred`) inside global Array or layout-checked `Buffer` parameters, alongside 1D/2D `shared_array` declarations bounded by the shared memory limit $48$ KiB. Built-in primitives provide these of the following:

1. 1.

Thread/CTA indices to indicate thread/warp/lane index (including `tid_*`, `ctaid_*`, `ntid_*`, `nctaid_*`, `laneid`), 2. 2.

Full-warp shuffles (`shfl_down/up/xor/idx`), 3. 3.

Correctly rounded `sqrt`, 4. 4.

Approximate transcendental fast-paths (`exp`, `log`, `tanh`, `rsqrt`, `exp2`, `log2`, `log10`), 5. 5.

Polynomial `sin`/`cos`/`tan`/`erf`, 6. 6.

32-bit GPU-scope relaxed global atomics (`atomic_add` including `f32`, `atomic_max`, `atomic_min`, `atomic_exchange`, `atomic_compare_exchange`).

Cross-module `@device` helpers are resolved statically by `SourceGraph`. To keep compilation deterministic and hermetic, `SourceGraph` enforces strict bounds: paths must remain inside `source_root` without symlinks, module-level attribute mutations and wildcard imports are rejected, the transitive source graph may contain **at most 64 files/modules and at most 8 MiB** of source text, re-export chains cannot exceed depth 32, and byte-level SHA-256 digests of every participating file are re-checked upon completion and embedded in the PTX. Finally, the OpenAssembler Barrier Check computes a monotonic fixpoint of `varying` (thread-dependent) variables across assignments, branches, loops, early returns, and array loads at varying indices, rejecting any `syncthreads()` reachable under divergent control flow at compile time.

##### CUDA C/C++ Frontend

OpenAssembler delegates C++ parsing and NVVM optimization and compiles the resulting PTX natively instead for better customized kernel compilation performances. Because real ML extensions frequently mix `__global__` kernels with PyTorch/pybind11 host wrappers in the same CUDA file, the OpenAssembler CUDA Isolation function checks for extension headers or host markers (namely, `torch::`, `at::`, `c10::`, `py::`, `pybind11::`, `AT_DISPATCH_*`, `TORCH_CHECK`, `<<<`). When triggered, the CUDA frontend materializes **14 stub headers**. Namely, `PYTORCH_STUB_HEADERS` covering

- •

`torch/{extension,torch,types,script}.h`,

- •

`ATen/{ATen,Dispatch,cuda/CUDAContext}.h`,

- •

`c10/{cuda/CUDAStream,cuda/CUDAGuard,util/Exception,util/Half,util/BFloat16}.h`

- •

`pybind11/{pybind11,stl}.h`

### 2.2 Frontend: PyTorch Model Route

The model frontend compiles a CPU `Pytorch Module` at fixed example shapes into a JSON program of OA-owned forward, backward, loss, and optimizer kernels.

##### CPU `Torch Model` Capture and Autodiff

The OpenAssembler Model Capturer validates that inputs and model parameters/buffers are contiguous, positive-shape, finite CPU tensors with non-overlapping storage (`f32`, `i64`, or `bool`) and traces the forward stage using `OAFxTracer`. Inside `OAFxTracer`, `_OAMetaProxy` propagates tensor shapes and dtypes via a `"meta"`-device copy of the model without touching the GPU, while tensors synthesized inside `forward()` (e.g., `torch.arange` or static attention masks, up to $2^{20}$ elements) are serialized as `constant:` buffers. Any unsupported PyTorch operation fails immediately at capture via `_node_error()`, reporting the offending FX node and user source line rather than falling back to PyTorch or Triton.

Reverse-mode differentiation is performed directly on the lowered JSON program by `_differentiate(plan, trainable)`, which walks forward steps in reverse, emits explicit backward kernels (which include solving partial differentiate equation like`linear_dx`/`linear_dw`, `conv2d_dx`/split-K `conv2d_dw`, `softmax_backward`, `layernorm_backward`, `embedding_grad`, etc.),. It accumulates gradients at fan-out branches and aliased parameters via `add` nodes, preserves `view=True` tags across contiguous reshape backward steps, and checks for unregistered `torch.autograd.Function` subclasses (rejected unless `autograd_functions="differentiate"` or registered as a custom op).

##### Custom Kernels inside Models

Users can bind custom Python `@kernel`, CUDA C/C++, or PTX kernels inside PyTorch models. During tracing, `CustomOp` runs its CPU PyTorch reference to infer output shapes/dtypes and emits a `"custom"` graph node (zeroing outputs first if `zero_outputs=True`). Training supports three explicit backward contracts: `backward="derive"` (default), which captures and differentiates the CPU reference into a `custom_regions` sub-plan of native OA kernels and recomputes only needed forward sub-steps during backward; `backward=<CustomOp>`, which launches a user-supplied backward kernel receiving `(grad_output, *inputs[, *outputs])`; and `backward=None` for inference-only custom ops.

##### Optimizers and Bounded KV-Cache Decoding.

The OpenAssembler Optimizer validates finite, non-negative FP32 optimizer policies (`Stochastic Gradient Descent` with optional momentum, dampening, weight decay, Nesterov, and maximize; `adam` and `adamw` with $\beta_{1},\beta_{2},\epsilon$, weight decay, optional `amsgrad`, and `maximize`) and manages explicit moment buffers (`momentum` or `m`/`v`/`max_v`). For autoregressive inference, the OpenAssembler `KV Cache DecodeSession` orchestrates a 3-output `prefill` runtime returning `(prediction, past_k, past_v)` alongside exact past-length `buckets`. `DecodeSession` shares one canonical parameter dictionary across all bucket runtimes and appends one token per step along axis $-2$, leaving paged KV caches and continuous batching as future work.

### 2.3 SM80 Backends, Container Splicing, and Zero-Fallback Verification

This routes each PTX `Kernel` via `tensor.needs_tensor(kernel)` (`mma`, `wgmma`, `ldmatrix`, or `cp.async`):

- •

**Scalar Backend:** Translates scalar PTX to virtual `V`/`PV` Intermediate Register, substituting constant integer division/remainder with Z3-proved multiply-high sequences and exceptional FP32/conversion/math ops with 65 mined `ptxas` instruction fragments across 11 families. It applies 4$\times$ counted-loop unrolling, DCE, wide-copy coalescing, pressure scheduling, linear-scan RA with bounded spilling ($\leq 256$ spill slots, $\leq 65{,}536$ B frame), critical-path `BSSY`/`BSYNC` convergence insertion, 13-cycle guard-predicate enforcement, and 128-bit encoding via `Encoder("sm_80")` (627 templates).

- •

**Tensor Backend:** Uses `TensorSelector` for single-latch loop-carried register homes, carry-linked 64-bit pointer advances (`IADD3`/`IADD3.X`), 16-byte `LDGSTS.E.BYPASS.128`, `LDGDEPBAR`/`DEPBAR.LE SB0`, paired `LDSM.16.{M88,MT88}` loads, and `HMMA.16816.F32{.BF16}`. `tensor_schedule()` reserves scoreboard `SB0` exclusively for `cp.async` commit groups and `SB1..5` for memory/LDSM (reusing `LDSM`’s write scoreboard to protect address WAR), mandates `issue_gap=8` between `HMMA`s plus a `NOP` `epoch_drain=15` before any non-`HMMA` observer, sets 2-bit operand reuse flags, and encodes words via the standalone 53-seed `TensorEncoder`. These efforts are made in order to maximize tensor occupation rate and avoiding bank conflct & warp divergence.

##### Dual Verification, Profiler Auditing, and Memory Canaries.

During compilation, `the OpenAssembler Verifier`runs OpenAssembler’s PTX reference interpreter (which tracks lowest-PC lock-step warps, cooperative barriers, and spec-undefined lanes) against the functional SASS emulator. Model verification adds these three runtime safeguards:

1. 1.

CPU reference trajectory comparison via `OpenAssembler Modelfront Reference`; 2. 2.

Kineto Chrome-trace verification proving observed GPU compute activity names and counts match `OpenAssembler runtime’s launch_ledger` with zero vendor kernels; 3. 3.

16-byte `0xA5` allocation canaries flanking both ends of every private workspace allocation via `memset_async(..., 0xA5, 16)`, checked via `dtoh` alongside `0xFF` NaN workspace poisoning between replayed steps.

Figure 3: Reverse Engineering Flowchart

## 3 Black-Box SM80 Microarchitectural Recovery

Constructing a clean-room SM80 backend without vendor machine-code documentation requires recovering three layers of undocumented hardware behaviour:

1. 1.

The bit-level semantics of 128-bit SASS instruction words and ELF container invariants 2. 2.

Pipeline RAW latencies, scoreboard rules, and issue constraints 3. 3.

Tensor Core throughput and finite-precision accumulation numerics.

Throughout, OpenAssembler treats NVIDIA’s `ptxas` and `nvdisasm` tools and physical A100 silicon as black-box oracles. Every recovered rule passes a five-stage acceptance gate as shown in Figure 3.

### 3.1 128-Bit Instruction Format, Bit-Flip Field Discovery, and Hidden Word Bits

##### Corpus Mining and Template Union.

To avoid hand-coding fragile opcode bitmasks, OpenAssembler learns instruction encodings from compiled PTX probes. Compiling standalone SM80 probes yields **13,800** observed instruction records in OA Instruction Records spanning 448 unique `(opcode, modifiers, operand_kinds)` template keys across 81 base opcodes. The `Encoder("sm_80")`) merges this base corpus with three verified extension tables: the first one is 33 entries, 32 unique keys across 6 opcodes discovered by synthesizing; the second one is 143 entries across 23 opcodes mined from `ptxas`; and the third one is 4 narrow-store `STS.{U8,S8,U16,S16}` entries.

Together, the union comprises **627 unique templates across 86 base opcodes** with 13,980 total entries, backed by **176** cached per-word operand bitmaps in OpenAssembler ISA Bitmap (Appendix A, Table 8). Separately, `TensorEncoder` bundles **53** verified probe templates across 19 base opcodes plus parametric encoders for `LDGSTS.E.BYPASS.128` and `DEPBAR.LE SB0, k` ($k\in\{0,1,2\}$), so tensor compilation executes offline without toolkit subprocesses.

##### 136-Seed Bit-Flip Fuzzing Campaign.

For every distinct `(opcode[0..8], form[9..11])` pair in `pairs.jsonl`, the bit flip mechanism flips each of the 128 word bits individually and disassembles the resulting $136\times 128=\mathbf{17{,}408}$ single-bit mutations in batch via `nvdisasm` as documented here. Diffing normalized disassembly strings partitions all 17,408 bits into **2,632 contiguous runs** across six functional classes (Table 9): `none` (685 runs / 9,271 bits), `invalid` (596 / 1,400 bits rejected by `nvdisasm`), `opcode` (257 / 469), `mod` (212 / 659), `guard` (136 / 544 at bits `12..15`), and operand slots `op0`–`op6` (746 runs / 4,767 bits, resolving disambiguated multi-field bindings such as `LOP3` 8-bit LUTs at `72..79`, `PLOP3` split LUTs at `64..66` and `72..76`, `LEA` shifts at `75..79`, signed 24-bit memory offsets at `40..63`, 2-bit `LDS/STS/ATOMS/LDSM` scales at `78..79`, `S2R` special-register codes at `72..79`, and 4-byte PC-relative branch offsets at `34..81` for `BRA/CALL` vs. `34..63` for `BSSY`; Table 5). In the scheduling control region (bits `105..127`), all 165 text-affecting runs consist exclusively of 119 `invalid` rejections and 46 `.reuse` operand flags.

##### Three Recovered Word and Container Invariants.

Black-box mutation and hardware execution exposed three invariants omitted from public documentation:

1. 1.

**Non-printed `ISETP` guard/operand bits.** Re-encoding SASS solely from disassembly text is unsound. A synthesized `ISETP` immediate template retained leftover bits (`0xad`) in bits `32..39` that `nvdisasm` did not print, causing every loop on A100 to execute one extra iteration. Conversely, zeroing all disassembly-silent bits corrupts bits `68..70` of `ISETP`, which hold a hidden `PT = 7` predicate source. `Encoder` therefore retains full 128-bit template words, range-checks every packed field via `_require_unsigned()` (closing silent truncation bugs), and applies `minimize()` (`encode.py`) to canonicalize silent bits `9..104` to the peer majority within matching `(opcode, form)` corpus entries when `nvdisasm` invariance holds. 2. 2.

**Control-word stall/yield validity.** Sweeping `stall` (`0..15`, bits `105..108`) against the active-low warp-switch flag `yield_` (bit `109`: `0 = yield`, `1 = no-yield`, verified against Mesa NAK [5] and SM120 `nvdisasm` annotations in `tests/test_word.py`) across 8 opcode seeds establishes that `nvdisasm` rejects `no-yield` whenever $\texttt{stall}=0$ or $\texttt{stall}\in[12,15]$:

$$
\texttt{control\_valid}(c)\;\Longleftrightarrow\;c.\texttt{yield\_}\;\lor\;(1\leq c.\texttt{stall}\leq 11). \tag{1}
$$

Every instruction among the 13,800 corpus records satisfies Equation (1), and any 13-cycle guard stall (§3.2) must set `yield_ = True` (e.g., `S13 Y`). 3. 3.

**ELF/`.nv.info` register-count floor and ABI layout.** Sweeping declared register counts across 77 A100 cubin variants (`corpus/sm_80/gpu_a100_40gb_bisect5.json`) demonstrates that writing GPR `Rd` triggers `CUDA_ERROR_ILLEGAL_INSTRUCTION` unless the declared register count satisfies $\texttt{nregs}\geq\max(16,\texttt{hi}+3)$, reserving two hardware slots above the highest touched register `hi` (accounting for 2-register `.64`/`WIDE` and 4-register `.128`/`HMMA`/`LDSM` operands). `container/cubin.py` writes `required_regcount()` into both `.text.<k>` `sh_info[24..31]` and `.nv.info` `EIATTR_REGCOUNT` (`0x2F`), updates `EIATTR_EXIT_INSTR_OFFSETS` (`0x1C`), and binds SM80 `c[0x0]` launch constants (`0x0..0x14` grid/block dimensions, `0x28` stack pointer `R1`, `0x118` global descriptor `UR4`, `0x160` `PARAM_BASE`; Appendix A, Tables 6–7).

### 3.2 Fixed-Pipe Scalar Latencies, Guard Predicates, and Scoreboard Policies

Figure 4: A100 (SM80) black-box latency and throughput recovery. **(A)** Minimum safe issue distances across all 42 fixed-pipe RAW dependency pairs (`latency-summary.json`), separating 1–2 cycle move/store paths, 4-cycle same-pipe ALU/FMA and `SETP$\to$SEL.p` paths, 5-cycle cross-pipe paths, and 13-cycle predicate-to-guard (`.g`) paths. **(B)** Clocked `%clock64` throughput showing `HMMA.16816.F32` scaling across 1/2/3 accumulator chains ($\approx 24/12/8$ cycles/op, `clocked-loop-probes`) alongside exact-SASS 28-row scaling (`clocked-exact.json`: 8.0 cycles/step for `HMMA` vs. 41.0 cycles/step for `LDSM+ALU`).

##### Corrected 42-Pair Hardware Latency Sweep.

An initial A100 latency sweep was invalidated because its probe bodies inadvertently included generic fragment-copy instructions. The corrected sweep (`tools/lat_sweep.py`, `docs/evidence/a100-latency/latency-summary.json`; 399 A100-SXM4-40GB jobs, 2 trials per point, 1.3 GPU-s) isolates single producer$\to$consumer.slot RAW pairs by sweeping the producer’s encoded stall field across $1..8$ (or $1..15$ for `.g` guard predicates) and comparing hardware outputs on every lane against the untimed functional emulator. Figure 4A and Appendix B (Table 10) report all 42 pairs, revealing a sharp four-tier hierarchy:

- •

**1–2 cycles (special move/store paths; 4 pairs):** `MOV$\to$IADD3.a`, `IMAD$\to$STG.d`, and `FFMA$\to$STG.d` match at 1 cycle (3 pairs); `IADD3$\to$STG.d` requires 2 cycles (1 pair).

- •

**4 cycles (same-pipe and `SEL.p`; 20 pairs):** Within-pipe FMA (`FFMA/FADD/FMUL/IMAD`) and ALU (`IADD3/LOP3/SHF/IMNMX/SEL/ISETP`) pairs require 4 cycles, as does predicate consumption as a data operand in `SEL.p` (`ISETP/FSETP$\to$SEL.p`).

- •

**5 cycles (cross-pipe ALU $\leftrightarrow$ FMA; 15 pairs):** Crossing between the ALU and FMA pipes (`IMAD$\to$LOP3.{a,b}`, `IMAD/IMAD.HI/IMAD.WIDE$\to$IADD3.a`, `IADD3/LOP3/SHF$\to$IMAD.{a,c}`, `FMNMX$\to$FADD.a`, `FFMA$\to$LOP3.a`, `IADD3$\to$FFMA.a`, `LOP3$\to$FADD.a`, `IMAD$\to$ISETP.a`) requires 5 cycles. Notably, `ptxas`’s mined minimum distance for `IMAD$\to$LOP3` was 4 cycles, which produced silent corruption on A100 until raised to 5 (`lat_sweep.py`).

- •

**13 cycles (predicate-to-guard `.g`; 3 pairs):** When a predicate written by `ISETP` or `FSETP` guards execution via `@Px` (`ISETP$\to$IADD3.g`, `FSETP$\to$FADD.g`, `ISETP$\to$IMAD.g`), stalls $1..12$ fail on hardware (consuming the stale predicate, causing loops to iterate once extra or guarded instructions to retain old values), and only stalls $13..15$ match bit-for-bit.

##### Corpus Stall Model and Scoreboard Policy.

Using mined pipeline occupancies (`alu=2`, `fma=1`, `LDG/STG=4`, `NOP=0`), OpenAssembler’s analytical stall model matches `ptxas`’s exact stall encoding on **5,565 of 6,151 (90.47%)** corpus instructions across 111 opcode classes (`stall_model_eval.json`, Table 14). Across 1,548 audited variable-latency waits (`sb_policy.json`), `ptxas` emits 1,468 exact waits (94.83%), 70 cross-block waits (4.52%), 8 false waits (0.52%), and 2 merged waits (0.13%), allocating 1,587 write scoreboards predominantly to `SB0` (698, 43.98%) and `SB2` (606, 38.19%) over `SB3` (214), `SB1` (44), `SB5` (23), and `SB4` (2). Crucially, however, fitting probe-mined control fields cannot substitute for true dependency analysis: a scheduler configured to mimic mined control fields on microbenchmarks generated invalid SASS on general kernels (`docs/SM80_NOTES.md`).

### 3.3 Clocked Tensor-Core (`HMMA`) Throughput and `LDSM` Bounds

To bound Tensor Core instruction spacing without vendor pipeline documentation, we executed two complementary `%clock64` microbenchmark suites on A100-SXM4-40GB (Figure 4B). First, the accumulator-chain loop probe (`exp/tensor_scheduler/clocked_loop_probes.py`, 128 iterations across 108 SMs, subtracting a 2.0-cycle empty-loop control) measures **3,075.0 net cycles** across all three configurations: **24.02 cycles/`HMMA`** ($\approx 24$) for 1 dependent accumulator chain, **12.01 cycles/`HMMA`** ($\approx 12$) for 2 independent chains, and **8.01 cycles/`HMMA`** ($\approx 8$) for 3 independent chains (`clocked-loop-probes_20261109T064627.431181Z.json`). This establishes an accumulator read-after-write latency of $\approx 24$ cycles alongside a sustained issue throughput of one `HMMA.16816.F32` every 8 cycles when $\geq 3$ independent chains overlap.

Second, a 28-row single-warp exact-SASS sweep (`docs/evidence/a100-mma/phase2/clocked-exact.json`, 16 zero-variance clock trials per point, 0 OOB bytes; Table 11) varies unrolled step counts $N\in\{16,64,128,256\}$ across encoded gaps $g\in\{2,4,8\}$. All six `HMMA` series (`dependent` and `independent`) exhibit an asymptotic slope of exactly **8.0 cycles/step** (e.g., 143, 527, 1,039, and 2,063 cycles for $g=2$, shifting solely by fixed $+15,+17,+21$ drain/clock offsets across $g=2,4,8$). By contrast, `exact_ldsm_g4_n{16,64,128,256}` (pairing `LDSM.16.M88.4` with two dependent `LOP3` and `IADD3` address ops) measures 682, 2,650, 5,274, and 10,522 cycles—an asymptotic slope of **41.0 cycles/step** ($\approx 41$ cycles per `LDSM` iteration).

Despite the 8-cycle sustained `HMMA` issue rate, synchronization sweeps (`phase2/summary.json`) show that tensor-chain interlocks do not protect non-`HMMA` observers (`STG`, scalar ALU, or barriers) and that relaxing `DEPBAR.LE SB0, k` thresholds ($k\in\{1,2,3\}$ in `p2_sync_depbar1..3`) corrupts full GEMM outputs (relative $L_{2}$ errors of $0.0018$, $0.00021$, and $0.1903$). Consequently, production `TensorConfig` (`backend/tensor.py`) enforces `issue_gap=8` (`HMMA8`) and `NOP` `epoch_drain=15` (`drain15`) before any non-`HMMA` observer, while all 45 audited GEMM regions remain fail-closed in the experimental four-edge dependency scheduler.

### 3.4 Six Hardware-Only Concurrency and Numeric Hazards

Table 1: Six hardware-only A100 concurrency and numeric hazards invisible to the functional SASS emulator (`emu/machine.py`), with observed failure evidence and OpenAssembler’s compiler mitigations.

| Hazard Class                                       | Why Emulator Misses It                                                                  | Observed A100 Failure                                                                                                                 | Compiler / Emulator Mitigation                                                                                            |
| -------------------------------------------------- | --------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| 1. Split-warp divergence before `BAR.SYNC`         | `Machine.run` joins warps at lowest PC implicitly; `BSSY`/`BSYNC` are no-ops.           | Conditional shared writers failed **64/768** launches (passed 864 emu checks); loop-before-`BAR` softmax read stale GEMM shared data. | `_converge_cta_phases()` + `_loop_phase()` wrap forward and loop barrier phases in `BSSY B0`/`BSYNC B0` (`compile.py`).   |
| 2. Shared-access-to-`BAR.SYNC` issue gap           | Zero shared-store latency; barrier checks only thread arrival.                          | 1–2 cycle gap after `LDS`/`STS`/`ATOMS` corrupted 64-bit exchanges and cold-launch block reductions.                                  | `_shared_access_barrier_gap()` enforces $\geq 6$ issue cycles before `BAR.SYNC` (`S6` on `BAR`, `S4` on `LDSM`/`DEPBAR`). |
| 3. 13-cycle guard-predicate read latency           | Untimed `prd()` reads newly written predicate on very next step.                        | Stalls $1..12$ after `ISETP`/`FSETP` read stale `@Px`, causing extra loop trips and wrong guarded results.                            | `_branch_pred_latency()` + `_cfg_pred_latency()` enforce $\geq 13$ cycles with `yield_=True` (`S13 Y`).                   |
| 4. Async `F2I` source-collection WAR               | Emulator reads source operands synchronously before writing dest.                       | Overwriting `R5` right after `F2I R7,R5` failed **28/42** (`safe`), **26/42** (`mined`), **30/42** (`sched/opt`).                     | Added `F2I` (and 64-bit `I2F`) to `MEM_ASYNC` for `rbar` WAR protection (**0/42** failures across 432 checks).            |
| 5. Tensor `LDSM`/`LDGSTS` WAR & `HMMA` drain       | `ldgsts`/`ldsm` execute synchronously; `DEPBAR`/`LDGDEPBAR` are no-ops.                 | Weakening `DEPBAR` (`depbar1..3`) gave rel. $L_{2}$ up to $0.1903$; early address overwrite or missing drain corrupts tiles.          | Reserve `SB0` for `cp.async`, reuse `LDSM` `wbar` for address WAR, enforce `HMMA8` + `NOP drain15` (`tensor.py`).         |
| 6. `FCHK` $<2^{-102}$ underflow & literal rounding | Initial `[-125,126]` range missed residual underflow; `f32` literal parse rounds early. | Fast FP32 div residual underflows for dividends $<2^{-102}$, corrupting normal quotients; decimal literals diverge.                   | `FCHK` triggers slow path for $e_{a}<-102$ (`ops.py`); parse PTX literals as `f64` before narrowing (`parse.py`).         |

A central finding of this work is that passing a functional SASS emulator—even one with bit-exact IEEE-754 `Fraction` arithmetic and poisoned uninitialized registers (`poison=0xDEADBEEF`)—is insufficient for real GPU silicon. Because `emu/machine.py` executes warp lanes at the lowest active PC with implicit lock-step reconvergence and zero memory or scoreboard latency, it is blind to hardware timing, warp-convergence, and operand-collection races. Table 1 summarizes the **six hardware-only concurrency and numeric hazards** discovered on A100:

1. 1.

**Split-warp divergence before `BAR.SYNC` (`64/768` launches and divergent loops).** On Volta/Ampere independent thread scheduling, `BAR.SYNC` is aligned and requires converged warps. In our Python wide-shared-array suite (`compiler_exp/gap_closure/python_shared_wide/`), the first candidate passed 864 functional PTX/SASS runs yet failed **64 of 768** A100 launches on mixed layouts; scoreboard-drain and offset-zero ablations still failed the same 64 launches, whereas `BSSY`/`BSYNC` passed. Subsequently, a CUDA C block `softmax_rows` kernel (`testcase 04`) containing a per-thread loop before `__syncthreads()` failed deterministically on A100 only when launched immediately after a GEMM: late warp halves had not yet written shared memory before other warps passed `BAR.SYNC` and read stale GEMM data. `_converge_cta_phases()` and `_loop_phase()` (`backend/compile.py`) now wrap both acyclic conditional phases and single-entry barrier-exit loops in `BSSY B0`/`BSYNC B0`. 2. 2.

**Shared-memory-to-`BAR.SYNC` $\geq 6$-cycle issue gap.** Even under `BSSY`/`BSYNC`, leaving only 1–2 issue cycles between `LDS`/`STS`/`ATOMS` and `BAR.SYNC` corrupted 64-bit shared exchanges and caused cold-launch 32-bit block reductions to read uninitialized neighbor shared slots. `_shared_access_barrier_gap()` (`compile.py`) enforces at least 6 issue cycles (matching `ptxas`’s 4+ cycle `STS` stalls plus `S6` on `BAR`; `tensor.py` enforces `S6` on `BAR` and `S4` on `DEPBAR`/`LDSM`). 3. 3.

**13-cycle guard-predicate read latency.** As shown in §3.2, guarded instructions (`@Px`) read `Px` 13 cycles after `ISETP`/`FSETP`; `_branch_pred_latency()` and `_cfg_pred_latency()` propagate this bound across both linear blocks and CFG backedges, raising stalls and setting `yield_=True` whenever stall exceeds 11. 4. 4.

**Asynchronous `F2I` source-collection WAR hazard.** `F2I` collects its source operand asynchronously, independently of its write scoreboard (`wbar`). In runtime integer division/remainder lowering (`exp/native_indexing/`), `F2I R7, R5` at offset `0x120` followed immediately by `MOV R5, 0` overwrote `R5` before `F2I` sampled it, failing **28/42** (`safe`), **26/42** (`mined`), and **30/42** (`sched`/`opt`) launches on A100 while changing `I2F` alone still failed 27–30/42. Adding `F2I` (and 64-bit `I2F`) to `MEM_ASYNC` assigns a read barrier (`rbar`) so `MOV` waits, eliminating all failures (**0/42** across all four optimization levels and 432 checks covering 156,477,312 values), alongside scoreboard-generation retirement and explicit `WARPSYNC` before `SHFL`. 5. 5.

**Asynchronous tensor-pipeline address-WAR and `HMMA` observer drain.** `LDSM` and `LDGSTS` read their address registers asynchronously, and `LDG.E.128`/`STG.E.128` must read all four vector registers (a 1-word bug exposed by `ldmatrix` probes in `emu/machine.py`). `TensorSelector` reserves `SB0` for `cp.async`/`LDGDEPBAR`, reuses `LDSM`’s write-completion scoreboard to enforce address WAR without burning an extra read barrier, and inserts `NOP` `drain15` after `HMMA` chains. 6. 6.

**FCHK $<2^{-102}$ residual underflow (and literal / 64-bit alias guards).** A100 hardware replays of mined `ptxas` FP32 division (`emu/ops.py`) revealed that `FCHK` routes dividends below $2^{-102}$ (rather than an initial `[-125, 126]` hypothesis) to the slow path because the fast-path FMA residual can underflow and corrupt an otherwise normal quotient. We likewise observed that decimal PTX literals must be parsed as binary64 before narrowing (`ptx/parse.py`) and that 64-bit `mov` aliasing over unwritten symbols reads hardware garbage (`compile.py`).

### 3.5 Bit-Exact Tensor-Core Nominal-Exponent Accumulation Model

Public PTX documentation leaves the internal rounding and alignment order of Tensor Core matrix multiply-accumulate (`mma.sync`) unspecified, and early A100 runs (`corpus/sm_80/gpu_a100_40gb_tensor.raw.json.gz`) showed single-ULP mismatches in 288/512 (`mma.f16`), 361/512 (`mma.bf16`), and 307/512 (`mma.tf32`) lanes against naive IEEE FMA chains. To recover the exact hardware datapath (`tools/fit_mma_nominal.py` vs. `tools/fit_mma.py`, implemented in `openassembler/emu/tensor.py`), we evaluated candidate block sizes $B$, accumulator bit widths $w$, truncation rules (`rz` vs. `floor`), rounding modes (`RZ` vs. `RN`), and alignment regimes across **1,024 finite normal output lanes per precision**.

The A100 Tensor Core does _not_ renormalize intermediate products before alignment. Instead, for each step of $B$ products ($B=8$ for `HMMA.16816.F32{.BF16}`, $B=4$ for `HMMA.1688.F32.TF32`) together with the running FP32 accumulator $c$:

1. 1.

Each nonzero product $t_{k}=a_{k}b_{k}$ is assigned its _nominal_ exponent $e_{k}=\lfloor\log_{2}|a_{k}|\rfloor+\lfloor\log_{2}|b_{k}|\rfloor$ (and $e_{c}=\lfloor\log_{2}|c|\rfloor$ for $c\neq 0$), without pre-renormalizing $a_{k}b_{k}$. 2. 2.

Setting $e_{\max}=\max(\{e_{k}\}\cup\{e_{c}\})$ and $\sigma=2^{w-e_{\max}}$ with $w=24$, every term $t\in\{t_{k}\}\cup\{c\}$ is scaled by $\sigma$, truncated toward zero (`rz`) at $w=24$ bits below $2^{e_{\max}}$, summed exactly in fixed point, and rescaled by $\sigma^{-1}$. 3. 3.

The step sum is rounded to binary32 toward zero (`RZ`) before advancing to the next $B$-product block, with a final `RN` conversion on return.

As detailed in Appendix B (Table 13), this nominal-exponent model matches **1,024 / 1,024 (100.00%)** of hardware output lanes bit-for-bit across all three precisions (`mma.f16`, `mma.bf16`, `mma.tf32`) and agrees with the `phase2` truncation discriminant ($32-2^{-40}\to\texttt{1107296256}$, `summary.json`). By contrast, the best renormalized models achieve only 84.38% (`f16`), 82.81% (`bf16`), and 86.23% (`tf32`), and the next-best nominal parameterizations ($B=16$, $w=25$, or `RN`) drop to 65.92%–71.97%. Only finite normal inputs were fitted; Inf, NaN, and subnormal propagation in `emu/tensor.py` remain an explicit, unmeasured hypothesis.

## 4 Compiler and Kernel Optimizations

On top of the empirically recovered SM80 substrate (§3), OpenAssembler implements a layered suite of compiler passes, shape-general and Tensor Core kernel generators, and low-overhead runtime replay mechanisms. Crucially, every optimization is designed to preserve bit-exactness against its PTX/CPU contract and fail closed.

### 4.1 Scalar Backend Passes: Division Strength Reduction, Unrolling, and Mined Fragments

##### Formally Checked 32-Bit Constant Division (`opt/divconst.py`).

Because SM80 has no native integer divider, `ptxas` lowers general 32-bit `div`/`rem` instructions into 12–17 SASS instructions containing three special-function/conversion (`XU`) operations. For compile-time constant divisors $d$, `openassembler/opt/divconst.py` lowers unsigned division ($1\leq d\leq 2^{32}-1$), truncating signed division ($2\leq d<2^{31}$), and remainder (`rem`) into a 10-operation straight-line IR (`mov`, `mulhi_u`, `mulhi_s`, `shr_u`, `shr_s`, `add`, `sub`, `lea_hi_sign`, `mad`, `geu`) following Granlund–Montgomery [7] and Warren [18]. When $d=2^{k}$ (unsigned), division lowers to a single `SHF.R.U32.HI`; when the unsigned 33-bit magic multiplier exceeds $2^{32}-1$, `udiv()` emits the 5-op overflow-safe `magic+add` form ($q=(((x-t)\ggg 1)+t)\ggg(s-1)$); for signed division, `lea_hi_sign` ($q=t+(t\ggg 31)$) is lowered in `ra.py` and `compile.py` to `SHF.R.U32.HI` + `IADD3`; and remainder appends one `IMAD` computing $r=x+q\cdot(-d\bmod 2^{32})$.

To verify soundness without trusting hand derivations, `divconst.prove()` encodes the straight-line IR as 32-bit Z3 [4] bit-vectors against a division-free 64-bit specification: $Q\cdot D\leq_{\text{u64}}X<_{\text{u64}}(Q+1)\cdot D$ for unsigned division, and $(X\geq 0\implies Q\cdot D\leq X<(Q+1)\cdot D)\wedge(X<0\implies(Q-1)\cdot D<X\leq Q\cdot D)$ for signed division. Because Z3 times out bit-blasting 64-bit multiply-high with non-power-of-two constants, `tools/verify_divconst_exhaustive.py` complements the SMT specification by compiling every sequence to host C (`clang -O3`) and exhaustively checking all $2^{32}$ inputs $x\in[0,2^{32})$. Across 17 representative divisors in `corpus/sm_80/divconst_proofs.json` (Appendix C.1), **66/66 sequences are proved over all $2^{32}$ inputs**, shrinking code from 12–17 `ptxas` instructions (3 `XU`) to **1–6** ALU/FMA instructions and accelerating a division-by-7 microbenchmark loop on A100 from $0.629\,\text{ms}$ to $0.464\,\text{ms}$ ($1.36\times$).

##### 4$\times$ Counted-Loop Unrolling (`backend/unroll.py`).

At `opt_level="opt"`, `unroll_loops(k, factor=4)` operates directly on PTX prior to instruction selection, matching counted `do-while` loops of the form `L: B; add.u32 %c, %c, 1; setp.lt.u32 %p, %c, %n; @%p bra L;` with loop-invariant `%n`, no internal branches or writes to `%c`, and no predicated instructions inside `B`. It rewrites each matched loop into a peeled first iteration, a 4$\times$-unrolled main loop, and a tail loop. Crucially, when `B` does not read the induction variable `%c`, the pass hoists `sub.u32 %ul, %n, 3` into the preheader and issues `add.u32 %c, %c, 4; setp.lt.u32 %q, %c, %ul` at the _top_ of the main-loop body before the four copies of `B`, giving the scheduler four loop bodies of independent work to hide the 13-cycle SM80 guard-predicate latency (`PRED_TO_GUARD`).

##### Mined Arithmetic Fragments (`backend/fragments.py`).

For runtime (non-constant) integer division/remainder, IEEE-754 floating-point division/reciprocal/sqrt across rounding modes (`.rn`, `.rz`, `.rm`, `.rp`, `.ftz`, `.full`, `.approx`), MUFU transcendentals (`ex2`, `lg2`, `sin`, `cos`, `tanh`, `rsqrt`), and 34 `cvt` rounding/saturation variants, exact bit-for-bit behavior depends on NVIDIA’s Newton–Raphson constants, `FCHK` slow-path triggers, and $2^{24}$ denormal scaling wrappers. Rather than guessing, `fragments.py` lowers **65 mined `ptxas` sequences across 11 opcode families** stored in `ptxas_fragments.json` (Appendix C.2). Every fragment instruction is checked against a 24-opcode single-register `_WHITELIST` (forbidding 64-bit result forms) and instantiated via `lower_line()` into private virtual registers/predicates and uniquely prefixed branch labels, with `PLOP3.LUT` predicate conjunction wrapping inner conditional branches whenever the PTX instruction itself carries a guard.

### 4.2 Pressure-Aware Aligned Register Allocation, Bounded Spilling, and Scheduling

OpenAssembler’s production scalar pipeline (`backend/{ra,pressure,spill,sched,compile,storage}.py`) decouples register selection from physical assignment and hardware hazard enforcement:

1. 1.

**Virtual IR, Partial-Def Protection, and Wide Coalescing (`ra.py`).** `Selector` lowers scalar PTX to virtual 32-bit registers (`V`), virtual predicates (`PV`), constant-bank references (`C`), and immediates (`I`). Multiply-assigned PTX registers (such as loop-carried counters) receive persistent `homes`, and `_pure_temporary()` strips guards from non-faulting temporary ALU ops while keeping guards on home writes, memory ops, and branches. Vector operands (`v2`/`v4`) form alignment-constrained tuples via `wide()`, emitting copies only when no single op already defines the exact tuple. `dce()` eliminates dead operations using backward fixpoint `cfg_liveness()` (treating guarded defs as non-killing partial writes), and `coalesce()` deletes single-definition copy chains feeding wide tuples without merging loop-carried homes. 2. 2.

**Aligned Linear Scan and Copy-Affinity Passes (`ra.py`).** `allocate()` computes `[start, end]` live intervals expanded by `cfg_liveness()` across back-edges and reserves `R1` for the ABI stack top. Register groups of width $n\in\{1,2,4\}$ are sorted by start index (widest first at ties) and assigned consecutive registers $b..b+n-1$ satisfying $b\equiv 0\pmod{n}$ up to $\texttt{max\_reg}=\min(250,\texttt{maxnreg}-2)$, allowing a destination to reuse a last-read source’s register at the same instruction index. Up to four re-allocation passes propagate copy-affinity hints from copy destinations back to sources, retaining the assignment with the fewest residual `MOV`s, while `allocate_preds()` colors `PV` onto `P0..P6`. 3. 3.

**Pressure-Aware Reordering and Bounded Spilling (`pressure.py`, `spill.py`, `storage.py`).** When `allocate()` or `allocate_preds()` runs out of registers or predicates, `spill.py:_allocate_kernel()` spills candidates into a 16-byte-aligned static local frame **bounded at $\leq 256$ spill slots and $\leq 65{,}536$ B** (restored into `.nv.info` `0x11`/`0x12` pairs by `storage.set_local_frames()`). It tries spilling longest-span scalar `V`s first, retries with unsplit 2/4-wide groups only if scalar spilling fails, and spills `PV`s via `SEL`/`ISETP` (`0 = true, 1 = false`). Guarded instructions whose destination is spilled unconditionally reload before and store after the op so temporaries never cross loop back-edges. Whenever baseline allocation spills or exceeds the candidate domain, `pressure.schedule()` reorders movable ALU/load regions (tracking dependencies and penalizing premature partial wide-group births by $2|\text{group}|$ while weighting `PV` at 4), committing the reordered IR only if it rescues a failed allocation or strictly reduces `spill_slots` and per-block `LDL`/`STL` counts without increasing `local_bytes`. 4. 4.

**Critical-Path List Scheduling and Hardware Safety (`sched.py`, `compile.py`).** `list_schedule()` reorders basic blocks by critical-path priority using the A100-measured 4/5-cycle fixed-pipe latencies (`hw_latency`), conservative `VAR_LAT` estimates (`LDG`/`LDL`=30, `LDS`=24, `S2R`=20, `MUFU`=14, `LDC`/`I2F`/`F2I`=12), and `ULDC.64 UR4` dominance. `compile.schedule()` then inserts `BSSY`/`BSYNC B0` reconvergence around both acyclic conditional paths and per-thread `_loop_phase` loops preceding `BAR`, allocates 6 cyclic scoreboards (`SB0..5`) with `MEM_ASYNC` read-WAR protection (explicitly covering `F2I` and 64-bit `I2F`), enforces a $\geq 6$-cycle `_shared_access_barrier_gap` before `BAR`, and propagates the 13-cycle `PRED_TO_GUARD` constraint across straight-line and CFG back-edge paths (`_cfg_pred_latency`, setting `yield_` whenever stall exceeds 11).

### 4.3 Shape-General FP32 Model Kernels and Deterministic Reductions

Early iterations of OpenAssembler’s model route relied on per-shape dispatch tables, causing unmeasured shapes to fall back to naive un-tiled kernels (giving only $0.07$–$0.86\times$ of TorchInductor). To eliminate these admission holes, `modelfront/kernels_general.py` and `kernels_conv.py` replace shape tables with shape-general FP32 kernels handling any positive dimensions up to $2^{28}$ elements:

- •

**Unified Register-Tiled FP32 GEMM (`tiled_gemm`).** A single generator covers `linear`, `linear_dx`, `linear_dw`, `bmm`, `bmm_dx`, `bmm_dw`, and implicit-GEMM convolutions (`conv2d`, `conv2d_dx`, and split-K `conv2d_dw`, whose `weight_gradient_splits()` targets $\approx 2$ CTAs/SM). `choose_tile()` selects among three 256-thread CTA tiles against A100’s 108 SMs: `128x128` ($BK=8$, $8\times 8$ thread tile) when CTA count $\geq 108$, `64x64` ($BK=16$, $4\times 4$ thread tile) when $\geq 54$, and `32x32` ($BK=16$, $2\times 2$ thread tile) otherwise. Shared-memory rows are padded by `PAD = 4` floats for conflict-free 16-byte `ld.shared.v4.f32` reads. Row tails clamp indices via `min.u32` (feeding only unstored output accumulators), while $K$ tails predicate global loads and zero-fill out-of-bounds elements. Both global $K$-tile loads (`Strided` with 32-bit offsets when operand span $<4$ GiB, or `Gather` for implicit `im2col`) and shared-memory `kk` fragment loads are software-pipelined one step ahead of the FMA loop, accumulating in strict increasing-$K$ order.

- •

**Deterministic Reductions and Wide-Row Kernels (`kernels_general.py`, `kernels/reductions.py`).** Reductions (`block_sum`, `column_sum`, `warp_sum`, and `sum_to`) fix the partial accumulation order across threads, followed by a 5-step `shfl.sync.bfly.b32` tree (`16,8,4,2,1`) and in-order warp combination. `embedding_grad` assigns one warp per vocabulary row and serializes matching lanes within each 32-token chunk via `shfl.sync.idx.b32` for deterministic FP32 gradient accumulation. Rows wider than $1{,}024$ elements dispatch to `wide_rows` (one 512-thread CTA per row), while standalone `rowwise` softmax/LayerNorm kernels ($1\leq\text{width}\leq 1{,}024$, `reductions.py`) consult a 5-contract measured table (`sm80_rowwise_dispatch.json`, Appendix C.3) selecting 2 or 8 warps/CTA ($1.034$–$1.126\times$ over the 4-warp baseline).

### 4.4 Stage-Pair Tensor GEMM Pipeline and 42-Contract Audited Dispatch

Figure 5: Kernel- and runtime-level optimization gains on A100. **(A)** Speedups across the 42 audited Tensor GEMM contracts from the November 11 campaign (34 nonbaseline policies achieving $1.033\text{--}2.460\times$ over OA’s own reference, plus 8 retained baselines at $1.000\times$; two November 15 promotions extend the installed table to 44 entries). **(B)** Step-by-step reduction of 24-launch forward host enqueue time on `causal_decoder-small` ($429\to 194\to 155\to 52\,\mu\text{s}$, $8.25\times$ total), alongside the Z3-verified `divconst` loop speedup ($0.629\to 0.464\,\text{ms}$).

For full-tile FP16/BF16 matrix products (`C = A @ B.T`, FP32 accumulation/output), `openassembler/kernels/gemm.py` and `_gemm64.py` emit a two-stage software-pipelined PTX kernel paired with the dedicated SM80 tensor backend (`backend/tensor.py`, `tensor_encoding.py`):

##### Stage-Pair Tiling, XOR Swizzle, and Tensor Pipeline.

Each CTA executes 4 warps (128 threads) over either a `128x128x64` tile (64 KiB dynamic shared memory, $64\times 64$ per warp, $4\times 8$ accumulator quads = 128 FP32 registers) or a `64x64x64` tile (32 KiB dynamic shared memory, $32\times 32$ per warp, 32 FP32 registers), with two alternating 32 KiB (or 16 KiB) shared stages. Both global-to-shared copies and `LDSM` loads apply a symmetric **[7, 7] XOR shared-memory swizzle** (`xor.b32` over 8-element half-chunks) to eliminate bank conflicts. Rather than indexing a dynamic stage pointer inside a single loop (`combined`), the default `stagepair` schedule unrolls pairs of $K$-tiles so stage offsets (`0` vs. `32768` / `16384`) become compile-time constants folded into `LDGSTS.E.BYPASS.128` shared displacements.

In `backend/tensor.py`, `TensorSelector` lowers single-latch loop-carried registers into fixed physical homes (`loop_carried_registers()`), translates 64-bit pointer increments into carry-linked `IADD3`/`IADD3.X` pairs, and supports `pointer_mode="direct"` (exposing `LDGSTS`’s true address WAR dependency without pair copies) alongside `pointer_advance="early"` (moving `IADD3`/`IADD3.X` ahead of compute) and `address_init="reuse"` (deriving chunk 1–3 global pointers on `64x64` from chunk 0 via row-stride adds). `tensor_schedule()` assigns scoreboard **SB0** exclusively to `LDGDEPBAR` async-copy commit groups observed by `DEPBAR.LE SB0, 0`, cycles **SB1..5** across ordinary memory/`LDSM` ops (reusing `LDSM`’s write scoreboard to protect address WAR without wasting a read barrier), enforces minimum stalls (`BAR` $\geq 6$, `DEPBAR` $\geq 4$, `LDSM` $\geq 4$), sets **HMMA8** (`issue_gap=8`) between consecutive `HMMA.16816.F32{.BF16}` instructions, inserts a `NOP` **drain15** (`epoch_drain=15, yield_=True`) before any non-`HMMA` observer, sets 2-bit operand **reuse** flags when adjacent `HMMA`s share an unmodified $A$ or $B$ fragment, and encodes via the 53-seed `TensorEncoder`.

##### 42-Contract Audited Dispatch Table (`gemm_dispatch.py`).

Because single micro-optimizations help some shapes while hurting others (e.g., `64x64` increases CTA parallelism on small matrices but sacrifices reuse on large ones), `exp/dispatch_tuning/RESULTS.md` audited **42 exact GEMM contracts** (32 Transformer QKV/output/FFN shapes + 10 legacy/tile64 shapes) across two independent A100 sessions (selection and held-out, 3 rounds $\times$ 8 paired samples of 16-launch resident CUDA graphs, never pooling absolute times). Every promoted policy exceeded $1.02\times$ in all six paired rounds and passed bitwise `ptxas`/native equality, poisoned graph replay, and canary checks. As shown in Figure 5A, the campaign installed **34 nonbaseline policies** and **8 retained baselines**, achieving **1.033–2.460$\times$ speedups over OA’s own reference**: `tile64_reuse_direct_early` and `tile64_*` variants dominate small/skinny shapes ($1.067\text{--}2.460\times$), `pointer_direct_early` wins medium shapes ($1.033\text{--}1.286\times$), `morton8` CTA swizzling wins the two $16384\times 4096\times 4096$ contracts ($1.051\text{--}1.115\times$), and large $K$/$N$ shapes retain the `128x128` `baseline`. Two November 15 promotions (`128x512x1024` and `256x768x1024` FP16 at $2.369\text{--}2.396\times$) extend `sm80_gemm_dispatch.json` to 44 entries (36 promoted, 8 retained; Appendix C.3), gated fail-closed by exact contract and SHA-256 PTX-body hashes. For model graphs in `f16_rne_f32_accum` mode, `tensor_packing="dual"` (`kernels_tensor_dual.py`) pads linear dimensions $\leq 512$ to tile multiples and packs both row-major and transposed FP16 layouts in one `[32,32,33]` shared-memory pass, while `openassembler/fastmm/` integrates 97 exact rational bilinear matrix-multiplication schemes (Strassen [9] plus 96 AlphaTensor [6] factorizations) verified over $\mathbb{Q}$.

### 4.5 Storage Reuse, Per-Phase CUDA Graphs, and Forward Fast-Path Replay

Above individual kernels, whole-model execution overhead is dominated by intermediate allocations and Python/`ctypes` launch dispatch:

1. 1.

**Immutable Storage Views and Liveness Slot Reuse (`modelfront/optimization.py`).** When `storage_views=True`, `optimize_plan()` aliases contiguous reshape copies (`view=True`) onto their source tensor storage (excluding updatable parameters so exposed views remain immutable across updates). When `reuse_storage=True`, `storage_layout()` (`exact-size-liveness-v1`) computes forward+backward live intervals on the bound single CUDA stream and greedily maps disjoint buffers with matching dtype and exact element count to shared physical slots, re-deriving and validating the schedule at load time. 2. 2.

**Per-Phase CUDA Graphs with Scalar Node Patching (`modelfront/runtime.py`).** `Runtime._launching(phase)` batches all launches within a phase (`forward`, `backward`, `update`, or `train_step`), caches `ctypes` parameter pointer blocks (up to 4,096 entries), and issues them via `cuLaunchKernel`. On the second consecutive invocation of the same phase with an identical (`kernel`, `grid`, `block`, `smem`, `pointer_args`) signature, `_flush()` builds a native CUDA graph via `cuGraphCreate`/`cuGraphInstantiate`. Subsequent calls replay the executable graph via `cuGraphLaunch`, patching only changed scalar parameters (such as SGD `lr` or Adam bias-correction factors) in-place via `cuGraphExecKernelNodeSetParams`. 3. 3.

**Guarded `_fast_forward` Path and Whole-Step `TrainingReplay` (`runtime.py`, `replay.py`).** When consecutive `forward()` calls bind identical input and parameter `data_ptr()` addresses (and contain no `dropout_rng` steps), `Runtime.forward()` skips step traversal and signature construction altogether, issuing `launch_graph` directly. Combined with device-side embedding/cross-entropy bounds checks via UVA mapped status flags (`STATUS_OPS`), `causal_decoder-small` forward host enqueue (24 launches) falls from **429 $\mu$s $\to$ 194 $\mu$s** (per-phase graphs) $\to$**155 $\mu$s** (device-side index checks) $\to$**52 $\mu$s** (`_fast_forward`), an $8.25\times$ reduction (Figure 5B). For plain-SGD training with fixed tensor addresses (`execution="cuda_graph"`), `TrainingReplay` captures the entire forward, loss, backward, and optimizer iteration into a single `torch.cuda.CUDAGraph` on a side capture stream while checking pointer, shape, and `_version` invariants before every replay. All graph-replayed training runs matched direct launches bit-for-bit across six graphed steps in every evaluated model (`exp/triton_parity/RESULTS.md`).

## 5 Evaluation

We evaluate OpenAssembler on NVIDIA A100 (SM80) across four empirical pillars, separating system-level graph/runtime orchestration from single-kernel machine-code quality:

1. 1.

**Whole-model parity (§5.1):** December 2, 2026 end-to-end training and inference measurements across six ML repositories against eager PyTorch and `torch.compile` (TorchInductor/Triton) in the same A100-40GB worker (`exp/triton_parity/RESULTS.md`). 2. 2.

**Single-kernel same-source `ptxas` and NCU attribution (§5.2, Appendix D):** Controlled paired replays compiling _identical_ PTX with OpenAssembler and NVIDIA `ptxas` across 42 forward Tensor GEMMs, 34 backward Tensor GEMMs, 58 rowwise kernels, 264 broad scalar/reduction operators, 24 Nsight Compute [12] profiles, and a completion-fence ablation. 3. 3.

**Strict three-task diagnostic audit (§5.3, Appendix E):** A 116-stage handwritten FP16-operand / FP32-accumulation audit comparing zero-fallback OpenAssembler against fixed-tile Triton under resident CUDA-graph replay and a strict `rtol=2e-3, atol=2e-5` reference gate. 4. 4.

**Coverage limits and negative results (§5.4, Appendix F):** Unsupported model operators, language subsets, non-promoted experiments, and the complete 51-item gap register (`G01`–`G51`).

Across all protocols, absolute timings from distinct GPU workers or sessions are never pooled; speed ratios are computed strictly within paired shuffled samples inside the same worker, and failed or unsupported gates are reported explicitly rather than omitted or averaged into speedups.

### 5.1 Whole-Model A100-40GB Parity vs. TorchInductor/Triton

##### Experimental Setup and Fairness Boundary.

We execute the six-repository whole-stack corpus (`exp/model_perf/whole_stack_source/`) at two scales (`small` and `standard`) on Modal NVIDIA A100-SXM4-40GB workers running CUDA 12.8, PyTorch 2.7.1+cu128, and Triton 3.3.1, with TF32 disabled (`allow_tf32=False`, `float32_matmul_precision(’highest’)`) and FP32 storage/compute throughout. Each worker runs three candidates in the same process (`gpu_worker.py`): OpenAssembler’s native model route (`modelfront/`), eager PyTorch, and `torch.compile(..., backend=’inductor’, fullgraph=True, dynamic=False)` [1]. Critically, in this corpus TorchInductor compiles `model.forward` and its backward pass, whereas the PyTorch optimizer (`SGD` or `AdamW` in `cases.py`) executes host-dispatched in eager mode (`foreach=False`, `fused=False`). Timings measure resident-input `synchronized_wall_us` per step (median over 15 randomized paired samples of 3 repetitions after 3 warmups), excluding initial H2D staging, compilation, capture, and CPU checking.

Before any timing sample is admitted, OpenAssembler must pass three changing-input training steps against `CPUReference` (`rtol=2e-4, atol=2e-5`) covering predictions, loss, input gradients, parameter gradients, updated weights, and optimizer step/moment buffers; 16-byte `0xA5` allocation canaries (`check_canaries()`); workspace poisoning between steps (`poison_workspace()`); and a Kineto Chrome-trace ownership audit (`audit_trace()`) confirming zero vendor compute launches. Inference verifies step-3 outputs under the same tolerance and trace audit. Separately, `profile_host.py` checks 8-step CUDA-graph replay against direct launches and confirms exact bitwise identity (`torch.equal`) across all 6 graphed steps in every passing model.

Figure 6: December 2, 2026 A100-40GB whole-model training and inference speedups (`Inductor / OA`) across the five supported repositories (`exp/triton_parity/RESULTS.md`). Prior to shape-general kernels, per-phase CUDA graphs, device-side index checks, and `_fast_forward` (`baseline`), OA trailed Inductor at $0.07\text{--}0.86\times$. In `final2`, OA wins 19 of 20 passing measurements ($1.32\text{--}4.99\times$ training; $2.14\text{--}4.52\times$ inference), trailing only on `causal_decoder-standard` inference ($0.95\times$); `ragged_recommender` was unsupported at the time of the run.

##### Results.

Table 2 and Figure 6 report both the pre-optimization baseline (`baseline-20261202T095635Z`) and the final December 2 run (`final2-20261202T113816Z`). In the baseline, per-shape admission holes and Python/`ctypes` dispatch overhead left OpenAssembler at $0.22\text{--}0.80\times$ of Inductor in training ($1{,}645\text{--}10{,}008\,\mu\text{s}$) and $0.07\text{--}0.86\times$ in inference ($310\text{--}6{,}065\,\mu\text{s}$). After integrating shape-general FP32 kernels (§4.3), per-phase CUDA-graph replay with scalar parameter patching, device-side index checks, and the guarded `_fast_forward` path (§4.5), OpenAssembler outperforms TorchInductor/Triton in **19 of 20 passing measurements**:

- •

**Training:** $1.32\text{--}4.99\times$ speedup over Inductor ($256\text{--}1{,}583\,\mu\text{s}$ vs. $1{,}238\text{--}2{,}091\,\mu\text{s}$ Inductor and $1{,}092\text{--}2{,}354\,\mu\text{s}$ eager). Even on `causal_decoder-standard` (vocabulary $4{,}096$, non-power-of-two sequence $129$, `AdamW`), OA trains in $1{,}583\,\mu\text{s}$ vs. $2{,}091\,\mu\text{s}$ Inductor ($1.32\times$).

- •

**Inference:** $2.14\text{--}4.52\times$ speedup over Inductor across 9 of 10 passing configurations ($70\text{--}131\,\mu\text{s}$ vs. $218\text{--}422\,\mu\text{s}$ Inductor and $152\text{--}511\,\mu\text{s}$ eager).

- •

**Remaining Bottleneck and Unsupported Case:** Only `causal_decoder-standard` inference trails Inductor at $0.95\times$ ($357\,\mu\text{s}$ OA vs. $339\,\mu\text{s}$ Inductor, $420\,\mu\text{s}$ eager). Here, CUDA-graph replay removes host enqueue overhead, exposing GPU-bound compute in the FP32 LM-head GEMM ($[516,192]\times[4096,192]^{\top}$), where OA’s register-tiled FP32 SGEMM runs at roughly half of cuBLAS SGEMM throughput (`docs/STATUS.md`). The sixth repository, `ragged_recommender`, failed at capture on `nn.EmbeddingBag` (`model.py:14`) during the December 2 run; `EmbeddingBag` support was subsequently merged from `main` (with host-side index checks), but has not yet been re-benchmarked in the parity worker.

Crucially, these end-to-end speedups are driven primarily by graph-level and host-runtime architecture rather than superior single-kernel instruction efficiency: eliminating per-shape fallback gaps, replaying whole phases inside CUDA graphs (cutting 24-launch `causal_decoder-small` forward host enqueue from $429\,\mu\text{s}$ to $52\,\mu\text{s}$), validating indices on device, and executing optimizer updates inside the native graph while Inductor’s optimizer remains host-dispatched (`foreach=False, fused=False`).

Table 2: December 2, 2026 A100-40GB whole-model parity (`exp/triton_parity/RESULTS.md`): synchronized wall time in $\mu\text{s}$/step (`OA/Eager/Ind`) and `Ind/OA` ratio ($>1$ means OA is faster).

| Repository (Loss/Opt.) | Scale      | Base OA | Final Train (`OA/Eag/Ind`) | `Ind/OA`         | Base Inf. | Final Infer (`OA/Eag/Ind`) | `Ind/OA`         |
| ---------------------- | ---------- | ------- | -------------------------- | ---------------- | --------- | -------------------------- | ---------------- |
| `residual_regression`  | `small`    | 1,645   | 256 / 1,092 / 1,281        | **4.99$\times$** | 310       | 78 / 185 / 279             | **3.57$\times$** |
| (MSE / SGD)            | `standard` | 1,652   | 379 / 1,094 / 1,319        | **3.48$\times$** | 351       | 127 / 188 / 270            | **2.14$\times$** |
| `cnn_energy`           | `small`    | 2,190   | 352 / 1,323 / 1,444        | **4.10$\times$** | 459       | 85 / 269 / 382             | **4.52$\times$** |
| (MSE / SGD)            | `standard` | 4,610   | 586 / 1,310 / 1,428        | **2.44$\times$** | 1,380     | 131 / 280 / 422            | **3.22$\times$** |
| `gated_forecaster`     | `small`    | 2,675   | 337 / 1,428 / 1,531        | **4.55$\times$** | 338       | 70 / 152 / 219             | **3.13$\times$** |
| (MSE / AdamW)          | `standard` | 2,658   | 369 / 1,456 / 1,595        | **4.33$\times$** | 344       | 77 / 153 / 218             | **2.84$\times$** |
| `causal_decoder`       | `small`    | 5,296   | 738 / 2,273 / 2,033        | **2.76$\times$** | 1,233     | 124 / 511 / 385            | **3.10$\times$** |
| (CE / AdamW)           | `standard` | 10,008  | 1,583 / 2,354 / 2,091      | **1.32$\times$** | 6,065     | 357 / 420 / 339            | **0.95$\times$** |
| `geometric_attention`  | `small`    | 2,295   | 327 / 1,440 / 1,238        | **3.79$\times$** | 567       | 78 / 270 / 265             | **3.40$\times$** |
| (MSE / SGD)            | `standard` | 2,153   | 489 / 1,481 / 1,375        | **2.81$\times$** | 597       | 122 / 275 / 270            | **2.21$\times$** |
| `ragged_recommender`   | `small`    | unsupp. | – / 1,659 / 1,883          | –                | unsupp.   | – / 172 / 272              | –                |
| (MSE / AdamW)          | `standard` | unsupp. | – / 1,687 / 1,925          | –                | unsupp.   | – / 167 / 262              | –                |

### 5.2 Single-Kernel Same-Source `ptxas` and Nsight Compute Analysis

To isolate backend code-generation quality from graph and tiling choices, we compile the _exact same_ OpenAssembler-emitted PTX through both OpenAssembler and NVIDIA `ptxas -arch=sm_80 -O3` (CUDA 12.8.61) on A100-SXM4-40GB, timing 16-launch resident CUDA graphs in paired shuffled rounds (`exp/report/evidence/audit/`).

Figure 7: Single-kernel same-source `ptxas` gap and Nsight Compute attribution (`exp/report/evidence/audit/`). **(A)** Paired `OA / ptxas` latency ratios across all 42 audited forward Tensor GEMMs ($1.040\text{--}1.288\times$, geometric mean $1.148\times$) and all 34 backward Tensor GEMMs ($1.009\text{--}1.539\times$, geometric mean $1.299\times$); `ptxas` leads every contract in every round. **(B)** Dynamic instruction mix across the six NCU-profiled FP16 GEMMs: OpenAssembler executes the exact same count of Tensor Core (`HMMA`) instructions as `ptxas`, but $1.83\text{--}2.06\times$ as many non-tensor address, move, and control instructions.

##### 42 Forward and 34 Backward Tensor GEMM Contracts.

For contiguous unbatched FP16/BF16-input, FP32-output `C = A @ B.T` ($\alpha=1,\beta=0$), we compare OpenAssembler’s selected policy against same-source `ptxas` and a matched default `cuBLAS GemmEx` call (reduced-precision reduction disabled; not an exhaustive `cuBLASLt` search). Across all **42 installed forward contracts** (378/378 complete-output checks, 126/126 poisoned graph checks, $3.211\times 10^{9}$ output elements, 72,576 timed launches, bitwise OA=`ptxas` equality), **ptxas is faster on all 42 contracts and all 126 paired rounds**: `OA / ptxas` spans **1.040–1.288$\times$** with an equal-case geometric mean of **1.148$\times$** (meaning matching `ptxas` would save $3.9\text{--}22.4\%$ kernel time). While OpenAssembler outperforms the untuned default `GemmEx` call on six forward contracts in all three rounds (e.g., $27.936\,\mu\text{s}$ vs. $36.256\,\mu\text{s}$ on $1024\times 2048\times 512$ FP16; $7.744\,\mu\text{s}$ vs. $9.088\,\mu\text{s}$ on $192\times 320\times 384$ FP16), same-source `ptxas` still beats OpenAssembler on every contract.

A training-role coverage audit (`gemm-training-role-contract-coverage.json`) across the 32 Transformer QKV/output/FFN contexts reveals a second gap: forward shapes have $32/32$ exact dispatch entries, whereas transposed backward shapes (`dX=(M,K,N)`, `dW=(N,K,M)`) have exact entries for only $24/32$ `dX` and $6/32$ `dW` contexts, leaving **34 distinct backward contracts** on the un-tuned $128\times 128$ baseline. Replaying all 34 backward contracts (306/306 full checks, 102/102 graph checks, $1.256\times 10^{9}$ elements, 58,752 launches) shows `ptxas` faster on all 34 contracts and all 102 rounds, with `OA / ptxas` spanning **1.009–1.539$\times$** (geometric mean **1.299$\times$**) and OA beating `GemmEx` on only 3 contracts (losing by up to $4.747\times$ on $128\times 512\times 1536$). Running the existing tuner in scratch on three missing FP16 MLP shapes ($512\times 512\times 2048$, $512\times 2048\times 512$, $2048\times 512\times 512$) selects `tile64_reuse_direct_early` for $1.322\text{--}2.434\times$ within-OA kernel speedups ($24.4\text{--}58.9\%$ time saved; Appendix D).

##### Nsight Compute Root-Cause Attribution.

Twelve matched Nsight Compute profiles across six representative FP16 GEMMs (Figure 7B; full metrics in Table 21, Appendix D) establish why OpenAssembler trails `ptxas` on identical PTX:

- •

**Identical Tensor Work, $1.83\text{--}2.06\times$ Non-Tensor Overhead:** On every profiled shape, OpenAssembler and `ptxas` execute the exact same number of tensor instructions (e.g., $2{,}097{,}152$ at $1024\times 4096\times 1024$), yet OpenAssembler executes $4{,}371{,}456$ total dynamic instructions vs. $3{,}230{,}720$ for `ptxas`, i.e., $1.83\text{--}2.06\times$**as many non-tensor instructions** ($2.06\times$ at $1024^{3}$, $1.83\times$ at $16384\times 4096\times 4096$).

- •

**Conservative Source-Order Scheduling:** Because `tensor.py` deliberately bypasses the scalar list scheduler (`safe`/`mined`/`sched`/`opt` emit byte-identical words, verified in `gemm-optimization-level-ablation.json`), it enforces fixed `HMMA8` spacing and `NOP` `drain15` epochs, yielding consistently higher warp `wait` percentages ($31.51\text{--}50.58\%$ vs. $18.03\text{--}38.29\%$ for `ptxas`) and lower Tensor Active utilization ($24.12\text{--}80.07\%$ vs. $31.15\text{--}85.49\%$).

- •

**Refuted Single-Metric Hypotheses:** The counters rule out short-scoreboard stalls, register count, or bank conflicts as universal explanations. On both `tile64` profiles ($1024^{3}$ and $128\times 512\times 512$), OA exhibits _lower_ short-scoreboard stalls than `ptxas` ($17.89\%$ vs. $23.59\%$ and $14.90\%$ vs. $21.40\%$) and zero bank conflicts on $128\times 512\times 512$, yet still runs slower. On `tile128` shapes, OA uses _fewer_ registers ($216$ vs. $231\text{--}236$) and on $16384\times 4096\times 4096$ reads less DRAM ($1.091$ vs. $1.310$ GB) with fewer bank conflicts ($159{,}725$ vs. $362{,}508$), yet trails.

##### Rowwise, Broad Scalar Operators, and Completion-Fence Ablation.

Across all 58 production rowwise contracts (FP32 softmax and non-affine population LayerNorm across 232 tested geometries, 2,784 checks pass), OpenAssembler trails same-source `ptxas` on all 58 shapes with a median `OA / ptxas` ratio of $1.257\times$ (range $1.089\text{--}1.874\times$; e.g., $7.872$ vs. $5.504\,\mu\text{s}$ for $1024\times 1024$ softmax). Across a broader 94-kernel, 26-operator suite (274 shape/launch configs, `operator-report.md`), 264/274 cases pass: the 224 admitted pointwise configs achieve median parity ($1.000\times$ `OA / ptxas`), whereas all 40 admitted experimental rowwise reductions are $>5\%$ slower (median $1.357\times$, peaking at $1.885\times$ on width-513 LayerNorm backward). Ten original `gelu_tanh_backward` configs fail identically under both OA and `ptxas` due to cancellation in $1-\tanh^{2}(u)$ near saturation; an experimental stable formulation passes $26/26$ matched checks. Profiling 12 scalar/reduction kernels reveals two concrete bottlenecks: (i) scalar-4 pointwise kernels suffer without 128-bit vector grouping (explicit `vector4` cuts GELU from $11.264\to 5.504\,\mu\text{s}$ and SiLU backward from $13.504\to 5.824\,\mu\text{s}$), and (ii) assigning separate read-WAR and write-completion scoreboards to `MEM_ASYNC` ops exhausts the 6-slot scoreboard budget prematurely. A scratch ablation consolidating read-WAR onto write-completion fences (54 confirmed + 108 load-vs-shuffle split cases, Appendix D) accelerates backward reductions by $1.151\text{--}1.300\times$ (attributable to load tags), though broad median performance is slightly negative ($0.995\times$) and scalar-4 SiLU backward regresses under load-only consolidation ($0.965\times$).

### 5.3 Strict Three-Task Diagnostic Audit (OpenAssembler vs. Fixed-Tile Triton)

Figure 8: Strict three-task diagnostic audit (`exp/report/evidence/three-tasks/`, session `diagnostic-v4-repeat`). **(A)** Resident CUDA-graph latency for Residual MLP training (31 stages, 32 launches), Two-Block Decoder prefill (68 stages, 128 launches), and Classifier-Head training (17 stages, 18 launches). Triton leads by $1.016\text{--}1.249\times$ (round-2/median); both backends pass $0/6$ strict whole-trajectory gates (`rtol=2e-3, atol=2e-5`) while passing $368/368$ local stage checks. **(B)** Twelve highlighted hot-stage medians from `PART_TIMINGS.md`: OA outperforms fixed $64\times 64\times 32$ Triton on large dense GEMMs (`fc2_gemm`, `fc1_dx`, `weight_dw`) while trailing on strided bias gradients, multi-pass RMSNorm/softmax, and 16-head separate attention GEMMs.

To evaluate complete multi-kernel FP16-operand workloads (`f16_rne_f32_accum` with FP32 activations/master state and momentum SGD) under identical stage boundaries and launch counts, we audit three hand-written workloads totaling **116 named stages** (`exp/report/evidence/three-tasks/`): **Residual MLP training** ($1024\times 512$, hidden $2048$, 2.10M params, 31 stages / 32 launches), **Two-Block Decoder prefill** ($B=4,S=256,D=512,H=4$, FFN $2048$, 6.30M params, 68 stages / 128 launches, non-fused per-head attention), and **Fixed-Feature Classifier training** ($4096\times 1024\to 1024$ classes, 1.05M params, 17 stages / 18 launches). OpenAssembler compiles 36 typed Python / CUDA C++ primitives plus 9 production Tensor GEMM contracts with zero fallback; the comparator uses hand-written `@triton.jit` kernels with a fixed $64\times 64\times 32$ GEMM tile (4 warps, 2 stages, no exhaustive autotuning).

##### Candid Numerical Gate Failure (`0/6`) vs. Local Stage Exactness (`368/368`).

Under the unchanged strict whole-trajectory tolerance (`rtol=2e-3, atol=2e-5`), **neither OpenAssembler nor Triton passes**: $0/6$ initial 3-step checks and $0/2$ post-timing trajectory checks pass per task (Table 3), even when replacing the FP32-matmul CPU reference with precision-matched `cuBLAS GemmEx`. Yet **368/368 supplemental stage-local checks** on each operation’s actual inputs pass ($72/72$ MLP, $256/256$ decoder, $40/40$ classifier, including $170/170$ GEMMs against `GemmEx` and bitwise-exact pack/split/merge checks), and $24/24$ poisoned-scratch CUDA-graph proofs pass.

Tracing intermediate packed boundaries (`reference-diagnostic-report.md`, Table 25) isolates the cause to **FP16 midpoint requantization discontinuity**: tiny upstream FP32 accumulation-tree differences (e.g., $\leq 5.25\times 10^{-6}$ after MLP’s first GEMM) straddle FP16 round-to-nearest-even midpoints. Both backends convert their inputs bit-exactly, yet flip 3,840 of 2,097,152 half bit patterns at the MLP hidden pack (up to $0.001953125$ step difference) and amplify from 10 OA / 17 Triton differing half values at decoder block 0 norm to 515,667 OA / 515,543 Triton values by block 1 activation pack. Separately, a genuine compiler defect surfaced during initial task bring-up: a minimal `out[i] = i % cols` kernel produced 640/3,712 wrong warp-run indices on large grids under OA while `ptxas` passed (`pack_diagnostic/report.md`); the three-task primitives bypassed this via power-of-two specialization, and the underlying `F2I` source-WAR defect was subsequently repaired (`docs/RESEARCH.md`).

Table 3: Strict three-task diagnostic summary (`diagnostic-v4-repeat`, 3 rounds $\times$ 15 paired samples on A100-SXM4-40GB; `PART_TIMINGS.md`). Local stage checks pass $368/368$; whole-trajectory strict gates (`rtol=2e-3, atol=2e-5`) pass $0/6$.

| Task               | Stg/Lnch | Strict Ref. | Local Checks | Host Wall (`OA/Tri`) | Graph (`OA/Tri`) | Graph `OA/Tri`      |
| ------------------ | -------- | ----------- | ------------ | -------------------- | ---------------- | ------------------- |
| Residual MLP train | 31 / 32  | 0/6         | 72/72        | 1.233 / 1.116 ms     | 0.524 / 0.515 ms | 1.013–1.017$\times$ |
| Decoder prefill    | 68 / 128 | 0/6         | 256/256      | 3.349 / 3.375 ms     | 1.011 / 0.809 ms | 1.249–1.255$\times$ |
| Classifier train   | 17 / 18  | 0/6         | 40/40        | 0.786 / 0.738 ms     | 0.694 / 0.589 ms | 1.168–1.178$\times$ |

##### Resident CUDA-Graph Latency and 116-Stage Bottlenecks.

Across both timing sessions (`diagnostic-v4-repeat` and `diagnostic-v3`, Appendix E), fixed-tile Triton leads resident CUDA-graph execution by **1.016–1.249$\times$** (canonical round-2 ratios; full paired-round ranges $1.013\text{--}1.017\times$ MLP, $1.249\text{--}1.255\times$ decoder, $1.168\text{--}1.178\times$ classifier). Figure 8B and the complete 116-stage breakdown in Appendix E show a sharp split by kernel class:

- •

**Where OA Wins:** OpenAssembler’s audited Tensor GEMMs beat fixed $64\times 64\times 32$ Triton substantially on large dense linear products: MLP `fc2_gemm` ($24.512$ vs. $46.208\,\mu\text{s}$, $0.530\times$), MLP `fc1_dx` ($31.616$ vs. $59.136\,\mu\text{s}$, $0.535\times$), decoder `ffn_down` ($31.168$ vs. $59.776\,\mu\text{s}$, $0.521\times$), and classifier `weight_dw` ($82.752$ vs. $158.016\,\mu\text{s}$, $0.524\times$).

- •

**Where OA Loses:** OA trails on strided per-column bias gradients (classifier `db` $51.456$ vs. $12.224\,\mu\text{s}$, $4.209\times$; MLP `fc1_db` $24.000$ vs. $7.360\,\mu\text{s}$, $3.261\times$), multi-pass RMSNorm and softmax (classifier RMSNorm $50.432$ vs. $20.608\,\mu\text{s}$; softmax $54.400$ vs. $20.672\,\mu\text{s}$), and 64 unbatched per-head attention GEMMs (decoder block 0 `QK` $145.152$ vs. $74.816\,\mu\text{s}$ and `AV` $198.080$ vs. $106.944\,\mu\text{s}$). Packing, casting, and transpose stages consume substantial time in both arms ($150.1/147.3\,\mu\text{s}$ MLP, $146.2/163.4\,\mu\text{s}$ decoder, $172.9/173.2\,\mu\text{s}$ classifier).

### 5.4 Whole-Stack Coverage, Negative Results, and Open Gaps

Together, these evaluations bound OpenAssembler’s current capabilities cleanly. While the production test suite passes 5,461 local tests (143 optional skips, Dec 3, 2026) and the December 2 parity corpus demonstrates $1.32\text{--}4.99\times$ whole-model training wins over TorchInductor/Triton, four structural boundaries remain open (detailed in Appendix F):

1. 1.

**Model and Kernel Coverage:** Training-mode `Dropout(p>0)`, running-statistic updates for training `BatchNorm`, general gather/scatter and advanced indexing, `nn.MultiheadAttention`/GQA, BF16/AMP model numerics, dynamic shapes, distributed collectives, and `EmbeddingBag` CUDA-graph replay (host-checked indices) remain unsupported or incomplete. Kernel frontends exclude `double`, initialized device globals, dynamic call stacks/ABI, and architectures beyond SM80. 2. 2.

**Non-Promoted and Negative Controls:** In `exp/pack_training/RESULTS.md`, `tensor_packing="dual"` improved 3-projection Q/K/V training by $1.085\text{--}1.095\times$ ($45\to 32$ launches), yet left MLP training near-neutral or slightly slower ($0.995\times$ on `mlp256`) and failed a gradient gate at width 1,024 ($888/1{,}048{,}576$ elements), keeping it opt-in and capped at width $\leq 512$. In `exp/attention_half/RESULTS.md`, the composed LayerNorm/GELU/FFN block failed the strict `atol=2e-5` trajectory gate ($1.018\times 10^{-4}$ max diff at step 3, requiring explicit `atol=2e-4`). In `docs/RESEARCH.md`, deeper 3/4-stage GEMM pipelines ($1.178/1.180\,\text{ms}$ vs. $1.003\,\text{ms}$ 2-stage), producer/consumer warp specialization ($1.019\text{--}1.943\,\text{ms}$), B-fragment register caching, persisting-L2 policies, and 8-instruction no-op address removal all failed to beat production baselines, while the experimental 4-edge tensor dependency scheduler fails closed on all 45 audited GEMM regions. 3. 3.

**51-Item Gap Register:** The audited 51-item gap register (`G01`–`G51`; `compiler_exp/gap_closure/gap-register.json` and `docs/STATUS.md`) records 3 resolved items, 32 partial items (2 marked “mostly resolved”), and 16 open gaps in the per-ID breakdown as of December 3, 2026 (up from 2 fixed/resolved, 26 partial, and 23 open on November 28, 2026; while the summary header of `docs/STATUS.md` reports 33 partial / 15 open due to grouped rows; Table 29).

## 6 Discussion, Related Work, and Conclusion

Owning the compilation stack from PyTorch graphs and kernel frontends down to 128-bit SM80 SASS words makes it possible to isolate architectural design tradeoffs that are normally obscured behind NVIDIA’s `ptxas` boundary. This section synthesizes our primary architectural lessons, examines limitations and threats to validity alongside the 51-item gap register, situates OpenAssembler within prior GPU compiler and reverse-engineering literature, and outlines future directions.

### 6.1 Architectural Takeaways

##### Whole-Stack Ownership vs. Single-Kernel Micro-Efficiency.

The central empirical finding of this work is the divergence between whole-model throughput and single-kernel instruction efficiency. In our December 2 A100 parity evaluation (§5, `exp/triton_parity/RESULTS.md`), OpenAssembler outperforms `torch.compile` (Inductor/Triton) in 19 of 20 passing model-scale configurations ($1.32\text{--}4.99\times$ in training and $2.14\text{--}4.52\times$ in inference) while simultaneously trailing same-source `ptxas` on every audited Tensor GEMM contract ($1.148\times$ forward and $1.299\times$ backward geometric means). These results are consistent rather than contradictory: for small and medium neural networks, end-to-end step time is dominated by host dispatch latency, per-shape compiler admission holes, non-fused optimizer execution (`foreach=False`, `fused=False` in the benchmark worker), and host-synchronizing index checks. Eliminating those bottlenecks via shape-general FP32 kernels, per-phase and whole-step CUDA-graph replay with scalar argument patching (cutting 24-launch forward host enqueue on `causal_decoder-small` from $429\,\mu\text{s}$ to $52\,\mu\text{s}$), and compiled native optimizer kernels yields larger system-level speedups than instruction-level scheduling alone. Conversely, once a model becomes genuinely GPU-compute-bound—as in `causal_decoder-standard` inference ($0.95\times$) where an FP32 LM-head GEMM runs at roughly half of cuBLAS SGEMM throughput—single-kernel efficiency governs end-to-end latency.

##### Functional Emulation Is Necessary but Insufficient for Real Silicon.

Dual PTX-vs-SASS differential verification (`ptx/interp.py` against `emu/machine.py`) proved indispensable for uncovering arithmetic and encoding bugs before hardware execution, including the `FCHK` $<2^{-102}$ underflow regime, binary64-before-narrowing literal parsing, and silent field-truncation bugs. However, functional interpreters assume implicit lock-step warp reconvergence and zero memory/scoreboard latency, rendering concurrency and timing hazards invisible. Six distinct failure modes appeared only on physical A100 hardware: split-warp loops preceding `BAR.SYNC` (corrupting shared memory in $64/768$ launches without `BSSY`/`BSYNC`), the 6-issue `LDS/STS.64`-to-`BAR` visibility gap, `F2I` and `LDSM` source-register WAR hazards, a 13-cycle guard-predicate stall requirement (`ISETP`/`FSETP`), and the legacy `cuMemsetD8` cross-stream workspace race repaired by stream-ordered `memset_async`. Hardware-in-the-loop regression suites that dirty shared memory between kernels and poison private workspaces between graph replays (`0xA5` canaries and `0xFF` scratch poisoning) are therefore essential complements to functional emulation.

##### Fail-Closed Black-Box Encoding and Honest Negative Evidence.

Re-encoding directly from disassembly text is unsound on SM80 because non-printed instruction bits—notably in immediate `ISETP` variants—alter execution, and control words obey undocumented validity constraints (`yield_ or 1 <= stall <= 11`). Grounding templates in observed corpus words (13,800 records, 627 templates) and 17,408 bit-flip mutations, enforcing strict field range checks at encode time, and gating execution on SHA-256 custody audits (`native_ownership.py`) prevent silent miscompilation. Equally important, retaining negative controls inside the repository ledger (`docs/RESEARCH.md`) avoids overclaiming: deeper 3- and 4-stage async-copy pipelines ($1.178$ and $1.180\,\text{ms}$ vs. $1.003\,\text{ms}$ for two stages at $K=64$), software producer/consumer warp specialization ($1.019\text{--}1.943\,\text{ms}$), bounded B-fragment register caching, and standalone runtime-factor Strassen/AlphaTensor Triton prototypes ($11.611/13.041\,\text{ms}$ vs. $0.511\,\text{ms}$ cuBLAS at $4096^{3}$ FP16) all passed correctness checks yet lost on A100 timing and were explicitly withheld from production dispatch.

### 6.2 Limitations, Threats to Validity, and Gap Register

OpenAssembler’s complete-stack ownership exposes concrete engineering and scientific boundaries, tracked transparently in our 51-item gap register (`G01`–`G51`: 3 resolved, 32 partial, and 16 open per individual item in Appendix F, Table 29; summarized as 33 partial and 15 open in `docs/STATUS.md` due to grouped rows).

##### SM80-Only Target and Donor Container Dependency (`G19`, `G20`).

Every encoding table, constant-bank ABI offset (`c[0x0][0x160]` on SM80 vs. `0x210` on SM90 and `0x380` on SM100), latency distance, and Tensor Core numeric model targets NVIDIA A100 (SM80) exclusively. Hardware features introduced in later architectures—such as Hopper TMA, thread-block clusters, DPX, and FP8 Tensor Cores—are unavailable on SM80. Moreover, although zero vendor instructions execute on the GPU, OpenAssembler still relies on `nvcc --ptx` to parse CUDA C/C++ syntax, on `ptxas` to supply the initial donor ELF container skeleton (and differential reference binaries) plus 65 mined arithmetic fragments (`ptxas_fragments.json`, Appendix C), and optionally on `nvdisasm` when SASS listings are requested. Replacing the donor container with a standalone ELF/`.nv.info` emitter and removing `nvcc` remain open work.

##### Single-Kernel Performance Gap to `ptxas` and cuBLAS/Triton (`G18`, `G45`, `G46`).

Across all 42 audited forward FP16/BF16 Tensor GEMM contracts and 34 backward contracts (§5.2, Appendix D), same-source `ptxas` remains faster ($1.040\text{--}1.288\times$, geometric mean $1.148\times$ forward; $1.009\text{--}1.539\times$, geometric mean $1.299\times$ backward), even though both binaries issue identical `HMMA` counts. Nsight Compute [12] profiling traces this deficit to $1.83\text{--}2.06\times$ higher non-tensor address/control instruction counts (e.g., $4.37\,\text{M}$ vs. $3.23\,\text{M}$ total instructions at $1024\times 4096\times 1024$) and conservative `HMMA8`/`drain15` issue spacing. Our experimental four-edge tensor dependency scheduler still fails closed on all 45 audited GEMM regions (§3.3), preventing aggressive instruction reordering without risking WAR or async-copy hazards. Similarly, all 58 rowwise FP32 softmax/LayerNorm shapes trail same-source `ptxas` (median $1.257\times$, range $1.089\text{--}1.874\times$), and large FP32 model GEMMs reach roughly half of cuBLAS SGEMM throughput.

##### FP16 Midpoint Requantization Drift and Numeric/Indexing Boundaries (`G01`, `G02`, `G23`).

In the strict three-task diagnostic audit (116 stages across MLP, decoder prefill, and classifier tasks; §5.3, Appendix E), all 368 local actual-input stage checks (including 170 `GemmEx` controls) pass, yet $0/6$ whole-trajectory checks satisfy the strict `rtol=2e-3, atol=2e-5` reference gate in either OpenAssembler or fixed-tile Triton (with Triton leading resident CUDA-graph execution by $1.016\text{--}1.249\times$). Small upstream FP32 accumulation differences ($\leq 5.25\times 10^{-6}$ after the first MLP GEMM) cross FP16 round-to-nearest-even midpoints, causing exact RNE requantization to flip adjacent half-precision values that compound downstream; replacing OpenAssembler’s GEMM with matched `GemmEx` does not eliminate this drift. Separately, a runtime integer-remainder defect surfaced during initial task bring-up (`out[i] = i % cols` yielding $640/3{,}712$ mismatches on large grids vs. `ptxas` passing); the three-task primitives bypassed it via power-of-two specialization, and the underlying `F2I` source-collection WAR hazard was subsequently diagnosed and repaired (`0/42` failures across 432 checks, §3.4), while constant divisors are handled by Z3-verified lowering (§4.1). Full BF16 and mixed-precision AMP model training remain unintegrated after earlier BF16 parameter-gate failures on zero-gradient biases under Adam.

##### Unsupported Dynamic/Ragged Shapes and Language Subsets (`G03`–`G17`, `G21`–`G44`).

`modelfront/` specializes every model build to static `input_shapes`; dynamic shapes, data-dependent control flow, training-mode `Dropout` ($p>0$, requiring a device RNG), `nn.MultiheadAttention` / grouped-query attention, general gather/scatter, and fused online-softmax attention (which avoids materializing $O(S^{2})$ score matrices) are not supported. On December 2, `ragged_recommender` was unsupported (`EmbeddingBag` has since been merged with host-side index checks, though not yet benchmarked or CUDA-graphed). Within standalone kernels, `f64` arithmetic, initialized global lookup tables (the precise `sinf`/`cosf` slow path), indirect calls and a general device call ABI, multi-GPU collective execution, and paged KV-cache serving remain unsupported.

##### Threats to Validity (`G47`–`G50`).

Our performance protocols exclude cold compilation time and host-to-device data transfers when reporting steady-state CUDA-graph latency, and Modal A100 workers execute with unlocked GPU clocks; to avoid cross-hardware bias, every reported speedup ratio is strictly paired within a single worker and round rather than pooled across devices. In the December 2 whole-model parity benchmark, TorchInductor wraps forward and backward graphs while PyTorch’s optimizer steps run eager host-dispatched (`foreach=False`, `fused=False`); thus, training speedups reflect whole-step architectural choices (including compiled optimizer kernels and CUDA graphs) rather than superior single-kernel code generation. Finally, our 5,461 passing local tests (143 optional skips) and hardware audits validate bounded contract spaces rather than exhaustive arbitrary PyTorch or CUDA programs.

### 6.3 Related Work

##### Unofficial SASS Assemblers and Open GPU Backends.

Prior work on direct NVIDIA machine-code generation includes **CuAssembler** [2], an unofficial Volta-era (`sm_70`/`sm_75`) assembler that patches control codes and re-encodes textual SASS instructions. OpenAssembler targets Ampere (SM80) with an end-to-end optimizing compiler pipeline—spanning PTX, typed Python, CUDA C/C++, and PyTorch models down to register allocation, latency-aware scheduling, and ELF/`.nv.info` splicing—and demonstrates why text-level SASS re-encoding is unsafe when non-printed bits (`ISETP`) govern hardware semantics. **Mesa NAK** [5] is a clean-room Rust shader compiler inside Mesa for Vulkan/OpenCL workloads on Turing and newer NVIDIA GPUs. Whereas NAK targets graphics and compute pipelines within Mesa’s driver stack without CUDA ABI metadata or Tensor Core GEMM policy autotuning, OpenAssembler targets CUDA driver execution (`EM_CUDA`, `.nv.info`, CUDA graphs) with PTX/PyTorch compatibility and hardware-calibrated SM80 `HMMA`/`LDGSTS` scheduling. **NVBit** [17] provides dynamic binary instrumentation at the SASS level by rewriting existing `ptxas`-compiled binaries at load/runtime for profiling and fault injection; OpenAssembler instead synthesizes all executed compute instructions ahead of time and verifies zero-fallback custody via SHA-256 and Kineto audits. Our microbenchmarking methodology also builds on empirical Tensor Core dissection studies such as Sun et al. [15], extending black-box probing to a bit-exact ($1{,}024/1{,}024$ lanes) SM80 nominal-exponent accumulation model and six hardware-only scalar/tensor concurrency hazards integrated directly into a production compiler and functional emulator.

##### Deep Learning and Tiled GPU Compilers.

**Triton** [16] raises kernel authoring to block-level Python tiles and automates shared-memory layout, coalescing, and software pipelining, yet emits LLVM IR/PTX and delegates final register allocation, dependency barriers, and SASS encoding to `ptxas`. OpenAssembler operates both below PTX (owning SM80 SASS emission) and alongside thread-level Python/`torch.fx` model capture. Our three-task audit directly contrasts both paradigms: fixed-tile Triton leads OpenAssembler by $1.016\text{--}1.249\times$ in resident CUDA graphs thanks to coalesced reductions and fused stages, while OpenAssembler’s exact GEMM policies outperform fixed 64$\times$64$\times$32 Triton tiles on large standalone matrix multiplications. **PyTorch 2 / TorchInductor** [1, 14] captures FX graphs via TorchDynamo/AOTAutograd and lowers operators into Triton templates and cuBLAS/cuDNN calls. OpenAssembler reuses CPU `torch.fx` meta-tracing (`OAFxTracer`) but replaces Inductor, Triton, cuBLAS, and `ptxas` compute kernels with its own forward, backward, loss, and optimizer SASS emitters, trading Inductor’s general fusion and dynamic-shape support for shape-general FP32 kernels and unified CUDA-graph replay.

##### Template Libraries, Tiled Attention, and Superoptimization.

**CUTLASS** [11] and **cuBLAS** [10] represent the state of the art in SM80 Tensor Core GEMM design. OpenAssembler adapts CUTLASS-style mechanisms—two-stage `LDGSTS.128` async pipelines, symmetric 7/7 XOR shared-memory swizzling, paired `LDSM.x4` loads, Morton8/grouped-N8 CTA traversal, and fused bias/residual/ReLU epilogues—into an open Python SASS generator, achieving identical `HMMA` counts and beating a default `cuBLAS GemmEx` call on six forward and three backward contracts while exposing the non-tensor address overhead that still favors `ptxas`. **FlashAttention-2** [3] eliminates HBM score-matrix materialization via tiled online softmax and better warp partitioning; OpenAssembler currently materializes decomposed attention intermediates, explaining its attention bottleneck on decoder prefill. **Mirage** [19] superoptimizes tensor programs across kernel, threadblock, and thread levels via $\mu$Graph equivalence search, still emitting CUDA/PTX for `nvcc`/`ptxas`; its algebraic search is complementary to OpenAssembler’s clean-room SASS backend. **SubCuber** [9] compiles Strassen-like bilinear matrix multiplication algorithms (including **AlphaTensor** [6] schemes) to GPU kernels; OpenAssembler integrates 97 exact bilinear factorizations in `fastmm/` and empirically confirms that un-fused runtime transforms lose to dense `HMMA` GEMMs unless folded into operand staging.

##### Verified Integer Division and SMT-Backed Lowering.

Constant-division strength reduction via multiply-high and shift corrections follows **Granlund and Montgomery** [7] and **Warren** [18]. OpenAssembler operationalizes these identities inside `opt/divconst.py` using **Z3** [4] bit-vector verification paired with exhaustive $2^{32}$-input C verification (`tools/verify_divconst_exhaustive.py`), proving all 66 unsigned/signed division and remainder sequences while eliminating 12–17-instruction `ptxas` variable-divisor sequences in favor of 1–6 ALU/FMA-pipe instructions.

### 6.4 Future Work

Prioritized next steps directly follow the empirical deficits identified in Section 5 and Appendix F:

1. 1.

**Closing the Single-Kernel `ptxas` and SGEMM Gaps:** Eliminate redundant address and loop-invariant scalar instructions in `TensorSelector` ($1.83\text{--}2.06\times$ overhead), couple register allocation with live-range-aware scheduling to replace fixed `HMMA8`/`drain15` gaps once the four-edge hazard model is sound across all 45 audited GEMM regions, improve FP32 SGEMM throughput for large LM heads, and reorganize rowwise/backward reductions around coalesced tile loads. 2. 2.

**Whole-Model Fusion and Online Attention:** Propagate operand layouts across producer/consumer boundaries to eliminate intermediate FP16 pack launches, fuse vertical pointwise/norm/bias epilogues, and implement native FlashAttention-2-style tiled online softmax with an explicitly versioned numerical contract. 3. 3.

**Model Dtype, Dynamic Shape, and Serving Coverage:** Add validated BF16/AMP model numerics, a counter-based device RNG for training `Dropout`, bounded multi-shape/bucketed builds, device-side `EmbeddingBag` bounds checks under CUDA-graph replay, dense depthwise convolution kernels, and paged KV-cache management for `DecodeSession`. 4. 4.

**Full Toolchain Independence and Multi-Architecture Expansion:** Replace the donor `ptxas` ELF skeleton with a standalone cubin linker/emitter, decouple CUDA C/C++ parsing from `nvcc`, and extend black-box ISA and microarchitectural recovery to SM89, SM90 (Hopper), and SM100.

### 6.5 Conclusion

OpenAssembler demonstrates that an open-source, pure-Python compiler and CUDA-driver runtime can own the entire GPU execution stack—from PTX, statically checked Python `@kernel`s, CUDA C/C++, and CPU `torch.fx` PyTorch models down to 128-bit SM80 SASS machine code—with zero `ptxas`, Triton, TorchInductor, or cuBLAS execution fallback. By pairing black-box ISA/microarchitectural recovery (627 templates, 42 latency pairs, clocked Tensor Core throughput, six hardware-only concurrency/numeric hazards, and a 1,024/1,024-lane nominal-exponent MMA model) with Z3-verified constant division, audited Tensor GEMM policies, and per-phase/whole-step CUDA-graph replay, OpenAssembler outperforms TorchInductor/Triton across 19 of 20 whole-model benchmarks on A100 ($1.32\text{--}4.99\times$ training, $2.14\text{--}4.52\times$ inference) while transparently isolating and quantifying the remaining $1.148\times$/$1.299\times$ single-kernel `ptxas` gap, FP16 requantization drift, and 51-item engineering gap register. We release the compiler, 5,461-test suite, hardware evidence corpus, and gap register as an auditable foundation for open GPU systems research.

## References

[1] J. Ansel, E. Yang, H. He, N. Gimelshein, A. Jain, M. Voznesensky, B. Bao, P. Bell, D. Berard, E. Burovski, et al. (2024) PyTorch 2: faster machine learning through dynamic Python bytecode transformation and graph compilation. In Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS ’24), Volume 2, pp. 929–947. External Links:
[2] cloudcores (2022) CuAssembler: An Unofficial CUDA Assembler. Note: GitHub repository External Links:
[3] T. Dao (2024) FlashAttention-2: faster attention with better parallelism and work partitioning. In International Conference on Learning Representations (ICLR), Note: arXiv:2307.08691 External Links:
[4] L. de Moura and N. Bjørner (2008) Z3: an efficient SMT solver. In Tools and Algorithms for the Construction and Analysis of Systems (TACAS 2008), Lecture Notes in Computer Science, Vol. 4963, pp. 337–340. External Links:
[5] F. Ekstrand and Mesa Contributors (2024) NAK: Open-Source NVIDIA Shader Compiler in Mesa. Note: Freedesktop.org GitLab repository External Links:
[6] A. Fawzi, M. Balog, A. Huang, T. Hubert, B. Romera-Paredes, M. Barekatain, A. Novikov, F. J. R. Ruiz, J. Schrittwieser, G. Swirszcz, D. Silver, D. Hassabis, and P. Kohli (2022) Discovering faster matrix multiplication algorithms with reinforcement learning. Nature 610 (7930), pp. 47–53. External Links:
[7] T. Granlund and P. L. Montgomery (1994) Division by invariant integers using multiplication. In Proceedings of the ACM SIGPLAN 1994 Conference on Programming Language Design and Implementation (PLDI ’94), pp. 61–72. External Links:
[8] (2019) IEEE standard for floating-point arithmetic. IEEE. External Links:
[9] A. Jangda and Microsoft Research (2025) SubCuber: compiler for Strassen-like matrix multiplication on GPUs. Note: GitHub repository, commit `c7b6fd8c72db4fc83982b26ea6e80e47567d674f` External Links:
[10] NVIDIA Corporation (2025) cuBLAS Library User Guide. NVIDIA Corporation. Note: CUDA Toolkit 12.8 Documentation External Links:
[11] NVIDIA Corporation (2025) CUTLASS: CUDA Templates for Linear Algebra Subroutines and Solvers. Note: GitHub repository and Efficient GEMM documentationSee also `https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html` External Links:
[12] NVIDIA Corporation (2025) Nsight Compute Profiling Guide. NVIDIA Corporation. External Links:
[13] NVIDIA Corporation (2025) Parallel Thread Execution ISA. NVIDIA Corporation. Note: CUDA Toolkit 12.8 Documentation External Links:
[14] PyTorch Contributors (2025) PyTorch v2.7.1 TorchInductor configuration (`torch/_inductor/config.py`). Note: GitHub repository External Links:
[15] W. Sun, A. Li, T. Geng, S. Stuijk, and H. Corporaal (2023) Dissecting tensor cores via microbenchmarks: latency, throughput and numeric behaviors. IEEE Transactions on Parallel and Distributed Systems. External Links:
[16] P. Tillet, H. T. Kung, and D. Cox (2019) Triton: an intermediate language and compiler for tiled neural network computations. In Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL), pp. 10–19. External Links:
[17] O. Villa, M. Stephenson, D. Nellans, and S. W. Keckler (2019) NVBit: a dynamic binary instrumentation framework for NVIDIA GPUs. In Proceedings of the 52nd Annual IEEE/ACM International Symposium on Microarchitecture (MICRO-52), pp. 372–383. External Links:
[18] H. S. Warren (2012) Hacker’s delight. 2nd edition, Addison-Wesley Professional. External Links:
[19] M. Wu, X. Cheng, S. Liu, C. Shi, J. Ji, M. K. Ao, P. Velliengiri, X. Miao, O. Padon, and Z. Jia (2025) Mirage: a multi-level superoptimizer for tensor programs. In 19th USENIX Symposium on Operating Systems Design and Implementation (OSDI ’25), Note: arXiv:2405.05751 External Links:

## Appendix A SM80 ISA Word Layout, Encoding Tables, and ELF/`.nv.info` Specification

This appendix provides the complete bit-level encoding tables, special-register and constant-bank mappings, ELF/`.nv.info` container metadata specification, and SM80 template corpus statistics extracted from `openassembler/isa/word.py`, `openassembler/isa/encode.py`, `openassembler/backend/tensor_encoding.py`, `openassembler/container/nvinfo.py`, `openassembler/container/cubin.py`, and `specs/sm_80/`.

### A.1 128-Bit SM80 Instruction Word and Control Fields

Every SM80 SASS instruction is a 128-bit little-endian word (`openassembler/isa/word.py`). Architectural constants are `RZ = 255` (scalar zero register), `URZ = 63` (uniform zero register), and `PT = 7` (always-true predicate). Table 4 lists the common instruction and scheduling control bitfields, and Table 5 lists the per-operand encoding slots learned and verified by `openassembler/isa/encode.py` and `openassembler/backend/tensor_encoding.py`.

Table 4: Common SM80 128-bit instruction and scheduling control bitfields (`openassembler/isa/word.py`).

| Field      | Bits       | Width | Semantics / Validity Constraint                                                                           |
| ---------- | ---------- | ----- | --------------------------------------------------------------------------------------------------------- |
| `opcode`   | `0..8`     | 9     | Base operation identifier                                                                                 |
| `form`     | `9..11`    | 3     | Operand form (register / immediate / cbank / uniform reg)                                                 |
| `pred`     | `12..14`   | 3     | Guard predicate index (`0..6`, or `7 = PT` unguarded)                                                     |
| `pred_neg` | `15`       | 1     | Guard negation bit (`@!Px`)                                                                               |
| `rd`       | `16..23`   | 8     | Destination GPR (`R0..R254`, `255 = RZ`)                                                                  |
| `ra`       | `24..31`   | 8     | Source operand $A$ GPR                                                                                    |
| `rb`       | `32..39`   | 8     | Source operand $B$ GPR (register form)                                                                    |
| `imm32`    | `32..63`   | 32    | Immediate payload (integer or binary32 float bits)                                                        |
| `cb_off`   | `38..53`   | 16    | Constant-bank byte offset (in units encoded by word)                                                      |
| `cb_bank`  | `54..58`   | 5     | Constant-bank index (`0..31`)                                                                             |
| `rc`       | `64..71`   | 8     | Source operand $C$ GPR                                                                                    |
| `stall`    | `105..108` | 4     | Issue stall cycles (`0..15`)                                                                              |
| `yield_`   | `109`      | 1     | Active-low warp-switch yield (`0 = yield`, `1 = no-yield`); `control_valid`: `yield_ or 1 <= stall <= 11` |
| `wbar`     | `110..112` | 3     | Write dependency barrier (`0..5`, `7 = none`)                                                             |
| `rbar`     | `113..115` | 3     | Read dependency barrier (`0..5`, `7 = none`)                                                              |
| `wait`     | `116..121` | 6     | 6-bit mask of scoreboards `SB0..SB5` to wait on before issue                                              |
| `reuse`    | `122..125` | 4     | Operand reuse-cache flags for operand slots `a, b, c, d`                                                  |

Table 5: Operand slot tables in `encode.py` and specialized SM80 field layouts in `tensor_encoding.py`.

| Group / Symbol        | Entry                          | Bits (lo, width)                         | Notes                                                                                                                              |
| --------------------- | ------------------------------ | ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `REG_FIELDS`          | `rd, ra, rb, rc`               | `(16,8), (24,8), (32,8), (64,8)`         | Scalar GPR slots                                                                                                                   |
| `UREG_FIELDS`         | `urd, ura, urb`                | `(16,6), (24,6), (32,6)`                 | Uniform register slots (`UR0..UR62`, `63 = URZ`)                                                                                   |
| `PRED_FIELDS`         | `p68, p77, p81, p84, p87`      | `(68,3), (77,3), (81,3), (84,3), (87,3)` | Predicate operand slots                                                                                                            |
| `PRED_NEG`            | `p68, p77, p87`                | bits `71`, `80`, `90` (1 bit each)       | Source predicate negation bits                                                                                                     |
| `_SECONDARY_IMM`      | `LOP3 op 4/5; LEA op 3/4`      | `(72,8); (75,5)`                         | 8-bit LUT / 5-bit shift immediates                                                                                                 |
| `PLOP3`               | op 5 (`plut`); op 6 (`imm2`)   | `(64,3) \| ((72,5) << 3); (16,8)`        | Split 8-bit predicate LUT and predicate dest                                                                                       |
| Memory `[Ra+off]`     | base `Ra`; `off`; scale        | `(24,8); (40,24); (78,2)`                | Signed 24-bit byte offset; `_SCALE={1:0,4:1,8:2,16:3}` for `LDS/STS/ATOMS/LDSM`                                                    |
| Branches              | `BRA/CALL; BSSY`               | `(34,48); (34,30) + (16,4)`              | Signed 4-byte PC-relative $(\text{target}-(\text{addr}+16))/4$; `BSSY` barrier `B0..B15` at `16..19`                               |
| `LDGSTS.E.BYPASS.128` | `Rdst, Rsrc, src_off, dst_off` | `(16,8), (24,8), (32,12), (44,20)`       | Base word `0x0009e4000b901c440000000008107fae`; 16 B-aligned signed offsets (`src` $\in[-2048,2048)$, `dst` $\in[-524288,524288)$) |
| `DEPBAR.LE SB0, k`    | threshold $k\in\{0,1,2\}$      | `(38,6)`                                 | Base word `0x000fc80000000000000080000000791a`                                                                                     |

### A.2 Special Registers (`_SR`) and Constant Bank `c[0x0]` Offsets

Table 6 documents all 14 special register codes in `encode.py:_SR` (encoded at bits `72..79` for `S2R`/`S2UR`/`CS2R`) together with all SM80 `c[0x0]` launch-constant and ABI offsets used across `compile.py`, `ra.py`, `tensor_encoding.py`, and `verify.py`.

Table 6: Complete SM80 `_SR` special-register table (bits `72..79`) and `c[0x0]` offsets.

| `S2R Register (_SR)` | Hex Code | PTX Source              | `c[0x0] Offset` | Width  | Role / PTX Source              |
| -------------------- | -------- | ----------------------- | --------------- | ------ | ------------------------------ |
| `SR_LANEID`          | `0x00`   | `%laneid`               | `c[0x0][0x0]`   | 32-bit | `%ntid.x`                      |
| `SR_VIRTID`          | `0x03`   | Virtual thread ID       | `c[0x0][0x4]`   | 32-bit | `%ntid.y`                      |
| `SR_TID.X`           | `0x21`   | `%tid.x`                | `c[0x0][0x8]`   | 32-bit | `%ntid.z`                      |
| `SR_TID.Y`           | `0x22`   | `%tid.y`                | `c[0x0][0xC]`   | 32-bit | `%nctaid.x`                    |
| `SR_TID.Z`           | `0x23`   | `%tid.z`                | `c[0x0][0x10]`  | 32-bit | `%nctaid.y`                    |
| `SR_CTAID.X`         | `0x25`   | `%ctaid.x`              | `c[0x0][0x14]`  | 32-bit | `%nctaid.z`                    |
| `SR_CTAID.Y`         | `0x26`   | `%ctaid.y`              | `c[0x0][0x28]`  | 32-bit | ABI stack pointer (`R1`)       |
| `SR_CTAID.Z`         | `0x27`   | `%ctaid.z`              | `c[0x0][0x118]` | 64-bit | Global mem descriptor (`UR4`)  |
| `SR_SMEMSZ`          | `0x32`   | Dynamic/shared mem size | `c[0x0][0x160]` | var.   | `PARAM_BASE on SM80 (vs 0x210` |
| `SR_EQMASK`          | `0x38`   | `%lanemask_eq`          |                 |        | on SM90, `0x380` on SM100)     |
| `SR_LTMASK`          | `0x39`   | `%lanemask_lt`          |                 |        |                                |
| `SR_GEMASK`          | `0x3C`   | `%lanemask_ge`          |                 |        |                                |
| `SR_VIRTUALSMID`     | `0x43`   | Virtual SM ID           |                 |        |                                |
| `SR_CLOCKLO`         | `0x50`   | `%clock / CS2R.32`      |                 |        |                                |

### A.3 ELF/`.nv.info` Metadata Format and `EIATTR` Registry

In `openassembler/container/nvinfo.py`, every `.nv.info` and `.nv.info.<kernel>` record begins with a 4-byte header $(\texttt{fmt},\texttt{attr},\texttt{u16\_field})$ using four format encodings: `0x01 EIFMT_NVAL` (no payload; `u16` unused), `0x02 EIFMT_BVAL` (`u16` holds byte value), `0x03 EIFMT_HVAL` (`u16` holds halfword value), and `0x04 EIFMT_SVAL` (`u16` holds payload byte length followed by `size` bytes). Table 7 lists all 14 `EIATTR` attribute tags recognized by `nvinfo.py`.

During cubin splicing (`openassembler/container/cubin.py`), `splice_text` replaces `.text.<kernel>` (recomputing ELF section/program headers via `elf.py` if byte size changes, updating the function symbol’s `st_size`, and optionally retiring replaced helper symbols to `STT_NOTYPE` with empty relocations), writes `nregs = required_regcount(texts) = max(16, hi + 3)` (verified on 77 A100 variants in `gpu_a100_40gb_bisect5.json`) into both `.text.<kernel>` `sh_info` bits `24..31` and `.nv.info` `EIATTR_REGCOUNT`, and rewrites `EIATTR_EXIT_INSTR_OFFSETS` in `.nv.info.<kernel>`.

Table 7: Complete list of 14 `.nv.info` `EIATTR` tags in `openassembler/container/nvinfo.py`.

| Hex Code | Symbol Name          | Container Scope        | Hex Code | Symbol Name              | Container Scope                |
| -------- | -------------------- | ---------------------- | -------- | ------------------------ | ------------------------------ |
| `0x04`   | `CTAIDZ_USED`        | Kernel metadata        | `0x1D`   | `S2RCTAID_INSTR_OFFSETS` | Kernel code offsets            |
| `0x0A`   | `PARAM_CBANK`        | Kernel param cbank     | `0x23`   | `MAX_STACK_SIZE`         | Stack upper bound              |
| `0x12`   | `FRAME_SIZE`         | Local frame bytes      | `0x2F`   | `REGCOUNT`               | `.nv.info (u32 fn, u32 nregs)` |
| `0x17`   | `KPARAM_INFO`        | Per-param offset/size  | `0x36`   | `SW1850030_WAR`          | Hardware workaround flag       |
| `0x19`   | `CBANK_PARAM_SIZE`   | Total param cbank size | `0x37`   | `CUDA_API_VERSION`       | Toolkit API version            |
| `0x1B`   | `MAXREG_COUNT`       | Max register directive | `0x50`   | `SW2861232_WAR`          | Hardware workaround flag       |
| `0x1C`   | `EXIT_INSTR_OFFSETS` | `EXIT PC byte offsets` | `0x5F`   | `MIN_STACK_SIZE`         | Minimum stack bytes            |

### A.4 SM80 Spec Artifact Counts, Template Breakdown, and Bit-Flip Census

Loading `Encoder("sm_80")` ingests 13,800 rows from `corpus/sm_80/pairs.jsonl` (448 unique template keys, 81 base opcodes), plus `specs/sm_80/synth_templates.json` (33 entries, 32 unique keys across 6 opcodes), `specs/sm_80/arithmetic_templates.json` (143 entries across 23 opcodes), and `specs/sm_80/memory_templates.json` (4 entries: `STS.U8`, `STS.S8`, `STS.U16`, `STS.S16`), yielding **627 unique templates across 86 base opcodes**. Separately, `specs/sm_80/synth_fieldmaps.json` caches **176** per-word bit-to-operand maps, and `TensorEncoder` bundles **53** verified seed templates across 19 base opcodes (plus parametric encoders for `LDGSTS` and `DEPBAR`). Table 8 details every artifact’s exact per-opcode counts, and Table 9 summarizes the 136-seed bit-flip campaign (`specs/sm_80/bitflip.json`, $136\times 128=17{,}408$ single-bit mutations across 81 base mnemonics).

Table 8: Exact template counts across `specs/sm_80/*.json`, `pairs.jsonl`, and `TensorEncoder`.

| Artifact                    | Entries | Keys / Opcodes | Exact Per-Opcode Breakdown                                                                                                                                                                                                                                               |
| --------------------------- | ------- | -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `pairs.jsonl`               | 13,800  | 448 / 81       | Base corpus mined from standalone PTX probes                                                                                                                                                                                                                             |
| `arithmetic_templates.json` | 143     | 143 / 23       | `FADD`: 36, `FFMA`: 24, `FMUL`: 24, `FSETP`: 13, `F2I`: 7, `FRND`: 7, `HADD2`: 4, `I2F`: 4, `HFMA2`: 3, `IMAD`: 3, `ATOMG`: 2, `HMUL2`: 2, `RED`: 2, `REDUX`: 2, `UIADD3`: 2, `BREAK`: 1, `FMNMX`: 1, `IADD3`: 1, `ISETP`: 1, `LEA`: 1, `SHFL`: 1, `UFLO`: 1, `VOTEU`: 1 |
| `memory_templates.json`     | 4       | 4 / 1          | `STS`: 4 (`STS.U8`, `STS.S8`, `STS.U16`, `STS.S16`)                                                                                                                                                                                                                      |
| `synth_templates.json`      | 33      | 32 / 6         | `ISETP`: 15, `FSETP`: 13, `WARPSYNC`: 2, `FFMA`: 1, `IMAD`: 1, `LDS`: 1                                                                                                                                                                                                  |
| `Encoder("sm_80") union`    | 13,980  | 627 / 86       | Merged template table; backed by 176 entries in `synth_fieldmaps.json`                                                                                                                                                                                                   |
| `TensorEncoder._TEMPLATES`  | 53      | 53 / 19        | `IADD3`: 14, `IMAD`: 14, `LDSM`: 3, `MOV`: 3, `FMNMX`: 2, `HMMA`: 2, `LOP3`: 2, `STG`: 2, `BAR`: 1, `BRA`: 1, `EXIT`: 1, `FADD`: 1, `ISETP`: 1, `LDG`: 1, `LDGDEPBAR`: 1, `NOP`: 1, `S2R`: 1, `SHF`: 1, `ULDC`: 1 (+ parametric `LDGSTS`, `DEPBAR`)                      |

Table 9: Bit-flip field-discovery census (`specs/sm_80/bitflip.json`: 136 `(opcode, form)` seeds, 81 base mnemonics, 2,632 contiguous runs, 17,408 mutated bits; 165 runs in control bits `105..127` consist of 119 `invalid` + 46 `.reuse` hits).

| Bit Class | Runs | Total Bits | Bit Class | Runs | Total Bits | Bit Class | Runs | Total Bits |
| --------- | ---- | ---------- | --------- | ---- | ---------- | --------- | ---- | ---------- |
| `none`    | 685  | 9,271      | `mod`     | 212  | 659        | `op4`     | 19   | 121        |
| `invalid` | 596  | 1,400      | `op0`     | 154  | 1,408      | `op2+3`   | 11   | 11         |
| `opcode`  | 257  | 469        | `guard`   | 136  | 544        | `op5`     | 5    | 20         |
| `op1`     | 224  | 1,351      | `op3`     | 115  | 715        | `op6`     | 1    | 8          |
| `op2`     | 216  | 1,430      |           |      |            | `op0+1`   | 1    | 1          |

## Appendix B A100 Latency Sweeps, Clocked Tensor Probes, and Accumulation/Stall Models

This appendix records the full 42-pair A100 fixed-pipeline latency sweep, the 28-row clocked HMMA/LDSM microbenchmark table, the sparse-MMA capability checks, the nominal-exponent vs. renormalized MMA numerical accumulation evaluation, and the corpus-level stall/scoreboard policy evaluation on NVIDIA A100-SXM4-40GB (compute capability 8.0, driver 13030, 108 SMs, 1,410 MHz clock, 42,429,251,584 B memory).

### B.1 Complete 42-Pair Fixed-Pipeline Latency Sweep

Table 10 reports all 42 producer$\to$consumer.slot dependency pairs from `docs/evidence/a100-latency/latency-summary.json` (399 hardware jobs, 2 trials per point, 1.3 GPU-s total). Suffixes denote the consumer operand slot (`.a`, `.b`, `.c`), predicate source of `SEL` (`.p`), guard predicate (`.g`), or store data operand (`.d`). Guard pairs (`.g`) were swept over stalls $1..15$ (`GUARD_STALLS`), while all other pairs were swept over stalls $1..8$.

Table 10: Complete 42-pair A100 fixed-pipe RAW latency sweep (`docs/evidence/a100-latency/latency-summary.json`). `D` = `DIFFER` vs. functional emulator; `M` = bit-exact `match`.

| #   | Producer $\to$ Consumer.Slot | Min Safe Stall | Status by Encoded Stall (`1..8`, or `1..15` for `.g`)               |
| --- | ---------------------------- | -------------- | ------------------------------------------------------------------- |
| 1   | `IMAD $\to$ LOP3.a`          | 5              | `1:D 2:D 3:D 4:D 5:M 6:M 7:M 8:M`                                   |
| 2   | `IMAD $\to$ LOP3.b`          | 5              | `1:D 2:D 3:D 4:D 5:M 6:M 7:M 8:M`                                   |
| 3   | `IMAD $\to$ IMAD.a`          | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 4   | `IMAD $\to$ IMAD.b`          | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 5   | `IMAD $\to$ IMAD.c`          | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 6   | `IMAD $\to$ IADD3.a`         | 5              | `1:D 2:D 3:D 4:D 5:M 6:M 7:M 8:M`                                   |
| 7   | `IMAD.HI $\to$ IADD3.a`      | 5              | `1:D 2:D 3:D 4:D 5:M 6:M 7:M 8:M`                                   |
| 8   | `IADD3 $\to$ IADD3.a`        | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 9   | `IADD3 $\to$ IMAD.a`         | 5              | `1:D 2:D 3:D 4:D 5:M 6:M 7:M 8:M`                                   |
| 10  | `IADD3 $\to$ IMAD.c`         | 5              | `1:D 2:D 3:D 4:D 5:M 6:M 7:M 8:M`                                   |
| 11  | `IADD3 $\to$ LOP3.a`         | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 12  | `LOP3 $\to$ IMAD.a`          | 5              | `1:D 2:D 3:D 4:D 5:M 6:M 7:M 8:M`                                   |
| 13  | `LOP3 $\to$ IMAD.c`          | 5              | `1:D 2:D 3:D 4:D 5:M 6:M 7:M 8:M`                                   |
| 14  | `LOP3 $\to$ LOP3.a`          | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 15  | `LOP3 $\to$ IADD3.a`         | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 16  | `SHF $\to$ IADD3.a`          | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 17  | `IMNMX $\to$ IADD3.a`        | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 18  | `FFMA $\to$ FFMA.a`          | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 19  | `FFMA $\to$ FFMA.b`          | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 20  | `FFMA $\to$ FFMA.c`          | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 21  | `FADD $\to$ FFMA.a`          | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 22  | `FMUL $\to$ FADD.a`          | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 23  | `FFMA $\to$ FMUL.a`          | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 24  | `FMNMX $\to$ FADD.a`         | 5              | `1:D 2:D 3:D 4:D 5:M 6:M 7:M 8:M`                                   |
| 25  | `MOV $\to$ IADD3.a`          | 1              | `1:M 2:M 3:M 4:M 5:M 6:M 7:M 8:M`                                   |
| 26  | `SEL $\to$ IADD3.a`          | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 27  | `ISETP $\to$ SEL.p`          | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 28  | `ISETP $\to$ IADD3.g`        | 13             | `1:D 2:D 3:D 4:D 5:D 6:D 7:D 8:D 9:D 10:D 11:D 12:D 13:M 14:M 15:M` |
| 29  | `FSETP $\to$ FADD.g`         | 13             | `1:D 2:D 3:D 4:D 5:D 6:D 7:D 8:D 9:D 10:D 11:D 12:D 13:M 14:M 15:M` |
| 30  | `ISETP $\to$ IMAD.g`         | 13             | `1:D 2:D 3:D 4:D 5:D 6:D 7:D 8:D 9:D 10:D 11:D 12:D 13:M 14:M 15:M` |
| 31  | `FSETP $\to$ SEL.p`          | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 32  | `FFMA $\to$ LOP3.a`          | 5              | `1:D 2:D 3:D 4:D 5:M 6:M 7:M 8:M`                                   |
| 33  | `IADD3 $\to$ FFMA.a`         | 5              | `1:D 2:D 3:D 4:D 5:M 6:M 7:M 8:M`                                   |
| 34  | `LOP3 $\to$ FADD.a`          | 5              | `1:D 2:D 3:D 4:D 5:M 6:M 7:M 8:M`                                   |
| 35  | `IADD3 $\to$ ISETP.a`        | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 36  | `IMAD $\to$ ISETP.a`         | 5              | `1:D 2:D 3:D 4:D 5:M 6:M 7:M 8:M`                                   |
| 37  | `IMAD.WIDE $\to$ IADD3.a`    | 5              | `1:D 2:D 3:D 4:D 5:M 6:M 7:M 8:M`                                   |
| 38  | `IMAD.HI $\to$ IMAD.a`       | 4              | `1:D 2:D 3:D 4:M 5:M 6:M 7:M 8:M`                                   |
| 39  | `SHF $\to$ IMAD.a`           | 5              | `1:D 2:D 3:D 4:D 5:M 6:M 7:M 8:M`                                   |
| 40  | `IADD3 $\to$ STG.d`          | 2              | `1:D 2:M 3:M 4:M 5:M 6:M 7:M 8:M`                                   |
| 41  | `IMAD $\to$ STG.d`           | 1              | `1:M 2:M 3:M 4:M 5:M 6:M 7:M 8:M`                                   |
| 42  | `FFMA $\to$ STG.d`           | 1              | `1:M 2:M 3:M 4:M 5:M 6:M 7:M 8:M`                                   |

### B.2 Complete 28-Row Clocked HMMA and LDSM Probe Table

Table 11 records all 28 exact-SASS single-warp clocked measurements from `docs/evidence/a100-mma/phase2/clocked-exact.json`. Each kernel ran 16 clock trials with zero variance across trials (`oob_bytes = 0` and `checksum_ok = true` on all 28). Across step counts $N\in\{16,64,128,256\}$, all six HMMA series (`dependent` and `independent` at encoded gaps $g\in\{2,4,8\}$) yield an asymptotic slope of exactly **8.0 cycles/step** (differing only by a fixed drain/clock-overhead offset $+15,+17,+21$ cycles for $g=2,4,8$), while the `ldsm` series (which includes two dependent `LOP3` and `IADD3` ALU operations per step) yields an asymptotic slope of **41.0 cycles/step** (`docs/evidence/a100-mma/phase2/summary.json`).

Table 11: Complete 28-row clocked HMMA and LDSM probe measurements (`docs/evidence/a100-mma/phase2/clocked-exact.json`). All 28 entries pass checksums with 0 OOB bytes.

| #   | Probe Kernel                | Family      | Steps | Gap | Median Cyc | Cyc / Step | Cubin SHA-256 (12 hex) |
| --- | --------------------------- | ----------- | ----- | --- | ---------- | ---------- | ---------------------- |
| 1   | `exact_dependent_g2_n16`    | dependent   | 16    | 2   | 143        | 8.94       | `0be899d84e69`         |
| 2   | `exact_dependent_g2_n64`    | dependent   | 64    | 2   | 527        | 8.23       | `7dadcc63ddde`         |
| 3   | `exact_dependent_g2_n128`   | dependent   | 128   | 2   | 1,039      | 8.12       | `83e9077d25ac`         |
| 4   | `exact_dependent_g2_n256`   | dependent   | 256   | 2   | 2,063      | 8.06       | `677eae87470d`         |
| 5   | `exact_dependent_g4_n16`    | dependent   | 16    | 4   | 145        | 9.06       | `837387a93ca0`         |
| 6   | `exact_dependent_g4_n64`    | dependent   | 64    | 4   | 529        | 8.27       | `63322293755b`         |
| 7   | `exact_dependent_g4_n128`   | dependent   | 128   | 4   | 1,041      | 8.13       | `817db01a8022`         |
| 8   | `exact_dependent_g4_n256`   | dependent   | 256   | 4   | 2,065      | 8.07       | `b95731754e75`         |
| 9   | `exact_dependent_g8_n16`    | dependent   | 16    | 8   | 149        | 9.31       | `dae04cd6614e`         |
| 10  | `exact_dependent_g8_n64`    | dependent   | 64    | 8   | 533        | 8.33       | `177d2b15bdb0`         |
| 11  | `exact_dependent_g8_n128`   | dependent   | 128   | 8   | 1,045      | 8.16       | `f2542f4b95f6`         |
| 12  | `exact_dependent_g8_n256`   | dependent   | 256   | 8   | 2,069      | 8.08       | `6181b033e615`         |
| 13  | `exact_independent_g2_n16`  | independent | 16    | 2   | 143        | 8.94       | `902d21c926e0`         |
| 14  | `exact_independent_g2_n64`  | independent | 64    | 2   | 527        | 8.23       | `0da227af513f`         |
| 15  | `exact_independent_g2_n128` | independent | 128   | 2   | 1,039      | 8.12       | `7d28d19de039`         |
| 16  | `exact_independent_g2_n256` | independent | 256   | 2   | 2,063      | 8.06       | `5d5f8dad6fe8`         |
| 17  | `exact_independent_g4_n16`  | independent | 16    | 4   | 145        | 9.06       | `2baa7e56c56b`         |
| 18  | `exact_independent_g4_n64`  | independent | 64    | 4   | 529        | 8.27       | `46b3af5864a5`         |
| 19  | `exact_independent_g4_n128` | independent | 128   | 4   | 1,041      | 8.13       | `893982d8c0a5`         |
| 20  | `exact_independent_g4_n256` | independent | 256   | 4   | 2,065      | 8.07       | `1fa242795ddd`         |
| 21  | `exact_independent_g8_n16`  | independent | 16    | 8   | 149        | 9.31       | `8b7e99bc7555`         |
| 22  | `exact_independent_g8_n64`  | independent | 64    | 8   | 533        | 8.33       | `d19b59dc53de`         |
| 23  | `exact_independent_g8_n128` | independent | 128   | 8   | 1,045      | 8.16       | `c808ea868845`         |
| 24  | `exact_independent_g8_n256` | independent | 256   | 8   | 2,069      | 8.08       | `a06d957ab5df`         |
| 25  | `exact_ldsm_g4_n16`         | ldsm        | 16    | 4   | 682        | 42.62      | `510852a7c6f4`         |
| 26  | `exact_ldsm_g4_n64`         | ldsm        | 64    | 4   | 2,650      | 41.41      | `336aa80a0dab`         |
| 27  | `exact_ldsm_g4_n128`        | ldsm        | 128   | 4   | 5,274      | 41.20      | `7f250f2fc163`         |
| 28  | `exact_ldsm_g4_n256`        | ldsm        | 256   | 4   | 10,522     | 41.10      | `ea24a8cca368`         |

### B.3 Sparse MMA Capability Check Summary

Table 12 summarizes `docs/evidence/a100-mma/phase2/sparse-results.json`. All three probes were compiled solely by the NVIDIA `ptxas` oracle to verify hardware structured-sparse MMA capability on A100; they carry no OpenAssembler native code-generation or speedup claim.

Table 12: Structured-sparse MMA hardware capability probes (`sparse-results.json`; `ptxas` oracle only).

| Probe Name          | Family                     | Steps | Expected Raw (`u32`) | Checksum / OOB | Cubin SHA-256 (12 hex) |
| ------------------- | -------------------------- | ----- | -------------------- | -------------- | ---------------------- |
| `sparse_ones`       | `native-sparse-capability` | 1     | `1098907648`         | `True / 0 B`   | `4d4f824e36f4`         |
| `sparse_negative_b` | `native-sparse-capability` | 1     | `3246391296`         | `True / 0 B`   | `037aef26d248`         |
| `sparse_zero_b`     | `native-sparse-capability` | 1     | `0`                  | `True / 0 B`   | `d309921d8953`         |

### B.4 MMA Nominal-Exponent Numerical Model Evaluation

Running `tools/fit_mma_nominal.py` vs. `tools/fit_mma.py` on `corpus/sm_80/gpu_a100_40gb_tensor.raw.json.gz` (1,024 finite normal output lanes per precision) demonstrates that the A100 tensor core aligns products at their _nominal_ exponent $e_{a}+e_{b}$ before normalization rather than renormalizing products first (Table 13). Under nominal alignment with `blk=8` (`f16`, `bf16`) or `blk=4` (`tf32`), `bits=24`, `RZ` accumulation rounding, and `rz` truncation, the model matches **1,024/1,024 (100.00%)** of hardware output bits across all three precisions, compared with 82.81%–86.23% for the best renormalized model and 65.92%–71.97% for the next-best nominal alternatives.

Table 13: A100 MMA bit-exact lane match rate across 1,024 finite normal lanes per type (`tools/fit_mma_nominal.py` vs. `tools/fit_mma.py`).

| Precision  | Model Family        | Match Rate      | Exact / Total            | Configuration                                                  |
| ---------- | ------------------- | --------------- | ------------------------ | -------------------------------------------------------------- |
| `mma.f16`  | Nominal (best)      | **100.00%**     | 1,024 / 1,024            | `blk=8, bits=24, round=RZ, trunc=rz`                           |
|            | Nominal (2nd / 3rd) | 70.21% / 67.09% | 719 / 1,024; 687 / 1,024 | `blk=16, bits=24, RZ; blk=8, bits=24, RN`                      |
|            | Renormalized (best) | 84.38%          | 864 / 1,024              | `block=8, bits=24, round=RZ, trunc=rz, c=joint`                |
| `mma.bf16` | Nominal (best)      | **100.00%**     | 1,024 / 1,024            | `blk=8, bits=24, round=RZ, trunc=rz`                           |
|            | Nominal (2nd / 3rd) | 65.92% / 65.33% | 675 / 1,024; 669 / 1,024 | `blk=8, bits=25, RZ; blk=16, bits=24, RZ`                      |
|            | Renormalized (best) | 82.81%          | 848 / 1,024              | `block=8, bits=24, round=RZ, trunc=rz, c=joint`                |
| `mma.tf32` | Nominal (best)      | **100.00%**     | 1,024 / 1,024            | `blk=4, bits=24, round=RZ, trunc=rz`                           |
|            | Nominal (2nd / 3rd) | 71.97% / 69.24% | 737 / 1,024; 709 / 1,024 | `blk=4, bits=25, RZ; blk=8, bits=24, RZ`                       |
|            | Renormalized (best) | 86.23%          | 883 / 1,024              | `block=4, bits=24, round=RZ, trunc=rz, c=joint, tf32_in=trunc` |

### B.5 Corpus Stall-Model and Scoreboard-Policy Evaluation

Table 14 summarizes `corpus/sm_80/stall_model_eval.json` and `corpus/sm_80/sb_policy.json`. Using mined pipe occupancies (`alu=2`, `fma=1`, `other:LDG=4`, `other:STG=4`, `other:NOP=0`), the stall predictor matches `ptxas`’s exact stall value on **5,565 of 6,151 (90.47%)** instructions across 111 instruction classes. Across 1,548 scoreboard waits in the corpus, `ptxas` issues 1,468 exact waits (94.83%), 70 cross-block waits (4.52%), 8 false waits (0.52%), and 2 merged waits (0.13%), with write scoreboards heavily skewed toward `SB0` (698) and `SB2` (606) over `SB3` (214), `SB1` (44), `SB5` (23), and `SB4` (2).

Table 14: Corpus stall prediction accuracy (`stall_model_eval.json`: top 15 of 111 classes by count) and scoreboard wait breakdown (`sb_policy.json`).

| Instruction Class | Total | Exact Match | Accuracy | Scoreboard Metric (`sb_policy.json`)   | Count | Share      |
| ----------------- | ----- | ----------- | -------- | -------------------------------------- | ----- | ---------- |
| `IMAD.WIDE.U32`   | 1,081 | 891         | 82.42%   | Total waits audited                    | 1,548 | 100.00%    |
| `MOV`             | 686   | 681         | 99.27%   | `exact_wait`                           | 1,468 | 94.83%     |
| `S2R`             | 554   | 542         | 97.83%   | `wait_cross_block`                     | 70    | 4.52%      |
| `STG.64`          | 543   | 542         | 99.82%   | `false_wait`                           | 8     | 0.52%      |
| `ULDC.64`         | 541   | 541         | 100.00%  | `merged_wait`                          | 2     | 0.13%      |
| `HFMA2.MMA`       | 522   | 522         | 100.00%  | Write-SB assignments (total)           | 1,587 | 100.00%    |
| `LDG`             | 498   | 491         | 98.59%   | `SB0`                                  | 698   | 43.98%     |
| `LDG.128`         | 229   | 135         | 58.95%   | `SB1`                                  | 44    | 2.77%      |
| `IMAD.MOV.U32`    | 203   | 172         | 84.73%   | `SB2`                                  | 606   | 38.19%     |
| `IADD3`           | 113   | 106         | 93.81%   | `SB3`                                  | 214   | 13.48%     |
| `LOP3`            | 109   | 106         | 97.25%   | `SB4`                                  | 2     | 0.13%      |
| `SEL`             | 106   | 106         | 100.00%  | `SB5`                                  | 23    | 1.45%      |
| `ISETP.U32`       | 98    | 92          | 93.88%   |                                        |       |            |
| `FSETP`           | 61    | 60          | 98.36%   | Overall stall prediction ($n=6{,}151$) | 5,565 | **90.47%** |
| `ISETP`           | 60    | 59          | 98.33%   |                                        |       |            |

## Appendix C Z3-Proved Integer Division, Mined Arithmetic Fragments, and GEMM Dispatch Inventory

This appendix documents the complete 66-sequence constant integer division/remainder verification corpus (`openassembler/opt/divconst.py`, `tools/verify_divconst_exhaustive.py`, `corpus/sm_80/divconst_proofs.json`), the 65-entry mined `ptxas` arithmetic fragment catalog (`openassembler/backend/fragments.py`, `ptxas_fragments.json`), and the audited Tensor GEMM and rowwise dispatch policy inventory (`openassembler/kernels/sm80_gemm_dispatch.json`, `sm80_rowwise_dispatch.json`).

### C.1 Constant 32-Bit Integer Division and Remainder Proofs (`divconst.py`)

In `openassembler/opt/divconst.py`, constant 32-bit unsigned ($1\leq d\leq 2^{32}-1$) and truncating signed ($2\leq d<2^{31}$) division and remainder are lowered to a 10-operation straight-line IR (`mov`, `mulhi_u`, `mulhi_s`, `shr_u`, `shr_s`, `add`, `sub`, `lea_hi_sign`, `mad`, `geu`) following Granlund–Montgomery [7] and Warren [18]. In `ra.py` and `compile.py`, `lea_hi_sign` ($q=t+(t\ggg 31)$) is emitted directly as `SHF.R.U32.HI` followed by `IADD3`.

For symbolic verification, `divconst.prove()` translates the IR into 32-bit Z3 [4] bit-vectors and asserts the division-free 64-bit specification:

$$
Q\cdot D\leq_{\text{u64}}X<_{\text{u64}}(Q+1)\cdot D,
$$

$$
(X\geq 0\implies Q\cdot D\leq X<(Q+1)\cdot D)\;\wedge\;(X<0\implies(Q-1)\cdot D<X\leq Q\cdot D),
$$

with remainder $r=x-q\cdot d$ computed by a single `IMAD` with $(-d)\bmod 2^{32}$. Because Z3 times out bit-blasting 64-bit multiply-high with non-power-of-two constants, `tools/verify_divconst_exhaustive.py` compiles every sequence to host C (`clang -O3`) and checks all $2^{32}$ inputs $x\in[0,2^{32})$. Table 15 records all 66 audited cases across 17 divisors (`div.s32` and `rem.s32` omit $d=\texttt{0x7FFFFFFF}$ per $d\leq\texttt{0x7FFFFFFE}$ in the script), achieving 66/66 exhaustive proofs while reducing instruction counts from 12–17 `ptxas` variable-divisor instructions (each containing 3 special-function/conversion `XU` operations) to 1–6 ALU/FMA-pipe instructions.

Table 15: Complete 66-case exhaustive proof table over all $2^{32}$ inputs (`corpus/sm_80/divconst_proofs.json`). `OA` = OpenAssembler non-`mov` instructions; `ptxas` = variable-divisor extra instructions (all with 3 `XU` ops).

| Case                 | Kind        | OA  | `ptxas` | Proof           | Case                 | Kind            | OA  | `ptxas` | Proof           |
| -------------------- | ----------- | --- | ------- | --------------- | -------------------- | --------------- | --- | ------- | --------------- |
| `div.u32.2`          | `pow2`      | 1   | 13      | 100% ($2^{32}$) | `rem.u32.2`          | `pow2+rem`      | 2   | 12      | 100% ($2^{32}$) |
| `div.u32.3`          | `magic`     | 2   | 13      | 100% ($2^{32}$) | `rem.u32.3`          | `magic+rem`     | 3   | 12      | 100% ($2^{32}$) |
| `div.u32.5`          | `magic`     | 2   | 13      | 100% ($2^{32}$) | `rem.u32.5`          | `magic+rem`     | 3   | 12      | 100% ($2^{32}$) |
| `div.u32.6`          | `magic`     | 2   | 13      | 100% ($2^{32}$) | `rem.u32.6`          | `magic+rem`     | 3   | 12      | 100% ($2^{32}$) |
| `div.u32.7`          | `magic+add` | 5   | 13      | 100% ($2^{32}$) | `rem.u32.7`          | `magic+add+rem` | 6   | 12      | 100% ($2^{32}$) |
| `div.u32.10`         | `magic`     | 2   | 13      | 100% ($2^{32}$) | `rem.u32.10`         | `magic+rem`     | 3   | 12      | 100% ($2^{32}$) |
| `div.u32.16`         | `pow2`      | 1   | 13      | 100% ($2^{32}$) | `rem.u32.16`         | `pow2+rem`      | 2   | 12      | 100% ($2^{32}$) |
| `div.u32.25`         | `magic`     | 2   | 13      | 100% ($2^{32}$) | `rem.u32.25`         | `magic+rem`     | 3   | 12      | 100% ($2^{32}$) |
| `div.u32.60`         | `magic`     | 2   | 13      | 100% ($2^{32}$) | `rem.u32.60`         | `magic+rem`     | 3   | 12      | 100% ($2^{32}$) |
| `div.u32.100`        | `magic`     | 2   | 13      | 100% ($2^{32}$) | `rem.u32.100`        | `magic+rem`     | 3   | 12      | 100% ($2^{32}$) |
| `div.u32.255`        | `magic`     | 2   | 13      | 100% ($2^{32}$) | `rem.u32.255`        | `magic+rem`     | 3   | 12      | 100% ($2^{32}$) |
| `div.u32.641`        | `magic`     | 1   | 13      | 100% ($2^{32}$) | `rem.u32.641`        | `magic+rem`     | 2   | 12      | 100% ($2^{32}$) |
| `div.u32.1000`       | `magic`     | 2   | 13      | 100% ($2^{32}$) | `rem.u32.1000`       | `magic+rem`     | 3   | 12      | 100% ($2^{32}$) |
| `div.u32.4660`       | `magic`     | 2   | 13      | 100% ($2^{32}$) | `rem.u32.4660`       | `magic+rem`     | 3   | 12      | 100% ($2^{32}$) |
| `div.u32.65537`      | `magic`     | 2   | 13      | 100% ($2^{32}$) | `rem.u32.65537`      | `magic+rem`     | 3   | 12      | 100% ($2^{32}$) |
| `div.u32.1000000007` | `magic+add` | 5   | 13      | 100% ($2^{32}$) | `rem.u32.1000000007` | `magic+add+rem` | 6   | 12      | 100% ($2^{32}$) |
| `div.u32.2147483647` | `magic+add` | 5   | 13      | 100% ($2^{32}$) | `rem.u32.2147483647` | `magic+add+rem` | 6   | 12      | 100% ($2^{32}$) |
| `div.s32.2`          | `pow2`      | 4   | 17      | 100% ($2^{32}$) | `rem.s32.2`          | `pow2+rem`      | 5   | 15      | 100% ($2^{32}$) |
| `div.s32.3`          | `magic`     | 2   | 17      | 100% ($2^{32}$) | `rem.s32.3`          | `magic+rem`     | 3   | 15      | 100% ($2^{32}$) |
| `div.s32.5`          | `magic`     | 3   | 17      | 100% ($2^{32}$) | `rem.s32.5`          | `magic+rem`     | 4   | 15      | 100% ($2^{32}$) |
| `div.s32.6`          | `magic`     | 2   | 17      | 100% ($2^{32}$) | `rem.s32.6`          | `magic+rem`     | 3   | 15      | 100% ($2^{32}$) |
| `div.s32.7`          | `magic`     | 4   | 17      | 100% ($2^{32}$) | `rem.s32.7`          | `magic+rem`     | 5   | 15      | 100% ($2^{32}$) |
| `div.s32.10`         | `magic`     | 3   | 17      | 100% ($2^{32}$) | `rem.s32.10`         | `magic+rem`     | 4   | 15      | 100% ($2^{32}$) |
| `div.s32.16`         | `pow2`      | 4   | 17      | 100% ($2^{32}$) | `rem.s32.16`         | `pow2+rem`      | 5   | 15      | 100% ($2^{32}$) |
| `div.s32.25`         | `magic`     | 3   | 17      | 100% ($2^{32}$) | `rem.s32.25`         | `magic+rem`     | 4   | 15      | 100% ($2^{32}$) |
| `div.s32.60`         | `magic`     | 4   | 17      | 100% ($2^{32}$) | `rem.s32.60`         | `magic+rem`     | 5   | 15      | 100% ($2^{32}$) |
| `div.s32.100`        | `magic`     | 3   | 17      | 100% ($2^{32}$) | `rem.s32.100`        | `magic+rem`     | 4   | 15      | 100% ($2^{32}$) |
| `div.s32.255`        | `magic`     | 4   | 17      | 100% ($2^{32}$) | `rem.s32.255`        | `magic+rem`     | 5   | 15      | 100% ($2^{32}$) |
| `div.s32.641`        | `magic`     | 2   | 17      | 100% ($2^{32}$) | `rem.s32.641`        | `magic+rem`     | 3   | 15      | 100% ($2^{32}$) |
| `div.s32.1000`       | `magic`     | 3   | 17      | 100% ($2^{32}$) | `rem.s32.1000`       | `magic+rem`     | 4   | 15      | 100% ($2^{32}$) |
| `div.s32.4660`       | `magic`     | 3   | 17      | 100% ($2^{32}$) | `rem.s32.4660`       | `magic+rem`     | 4   | 15      | 100% ($2^{32}$) |
| `div.s32.65537`      | `magic`     | 3   | 17      | 100% ($2^{32}$) | `rem.s32.65537`      | `magic+rem`     | 4   | 15      | 100% ($2^{32}$) |
| `div.s32.1000000007` | `magic`     | 3   | 17      | 100% ($2^{32}$) | `rem.s32.1000000007` | `magic+rem`     | 4   | 15      | 100% ($2^{32}$) |

### C.2 Mined `ptxas_fragments.json` Catalog (65 Ops, 11 Families)

For non-constant division, IEEE rounding modes, transcendental approximations, and rounding conversions whose exact Newton–Raphson steps, `FCHK` slow-path triggers, and $2^{24}$ denormal scaling constants define NVIDIA’s bit-exact PTX contract, `openassembler/backend/fragments.py` lowers 65 PTX operations recorded in `ptxas_fragments.json` into virtual-register `ra.Op` sequences. Only the 24 single-register-result opcodes in `_WHITELIST` (`MUFU`, `FCHK`, `FFMA`, `FADD`, `FMUL`, `IMAD`, `IADD3`, `LOP3`, `SHF`, `ISETP`, `FSETP`, `PLOP3`, `SEL`, `FSEL`, `LEA`, `IABS`, `I2F`, `F2I`, `FRND`, `MOV`, `HFMA2`, `BRA`, `FMNMX`, `IMNMX`) are admitted; 64-bit result modifiers (`F64`, `S64`, `U64`, `WIDE`, `64`, except `SHF.*.U64`) are rejected. Table 16 lists all 65 operations and their SASS line counts.

Table 16: Complete 65-operation inventory in `openassembler/backend/ptxas_fragments.json` across 11 PTX families.

| Family  | Count | PTX Operations (SASS Line Count)                                                                                                                                                                          |
| ------- | ----- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `div`   | 10    | `div.rn.f32` (127), `div.rm.f32` (122), `div.rp.f32` (122), `div.rz.f32` (97), `div.s32` (26), `div.u32` (18), `div.full.f32` (8), `div.approx.f32` (5), `div.full.ftz.f32` (5), `div.approx.ftz.f32` (2) |
| `rem`   | 2     | `rem.s32` (23), `rem.u32` (17)                                                                                                                                                                            |
| `rcp`   | 4     | `rcp.rn.f32` (71), `rcp.rn.ftz.f32` (45), `rcp.approx.f32` (8), `rcp.approx.ftz.f32` (1)                                                                                                                  |
| `sqrt`  | 4     | `sqrt.rn.f32` (39), `sqrt.rn.ftz.f32` (39), `sqrt.approx.f32` (4), `sqrt.approx.ftz.f32` (1)                                                                                                              |
| `rsqrt` | 2     | `rsqrt.approx.f32` (4), `rsqrt.approx.ftz.f32` (1)                                                                                                                                                        |
| `ex2`   | 2     | `ex2.approx.f32` (4), `ex2.approx.ftz.f32` (1)                                                                                                                                                            |
| `lg2`   | 2     | `lg2.approx.f32` (4), `lg2.approx.ftz.f32` (1)                                                                                                                                                            |
| `sin`   | 2     | `sin.approx.f32` (2), `sin.approx.ftz.f32` (2)                                                                                                                                                            |
| `cos`   | 2     | `cos.approx.f32` (2), `cos.approx.ftz.f32` (2)                                                                                                                                                            |
| `tanh`  | 1     | `tanh.approx.f32` (1)                                                                                                                                                                                     |
| `cvt`   | 34    | `cvt.{rn,rz,rm,rp}.f32.{s32,u32}` (8$\times$1), `cvt.{rzi,rni,rmi,rpi}[.ftz].{s32,u32,f32}.f32` (24$\times$1), `cvt[.ftz].sat.f32.f32` (2$\times$1)                                                       |

### C.3 Audited GEMM and Rowwise Dispatch Policies

Table 17 summarizes all 44 entries currently installed in `openassembler/kernels/sm80_gemm_dispatch.json`: the 42 contracts from the November 11, 2026 production campaign (`exp/dispatch_tuning/RESULTS.md`: 34 promoted nonbaseline policies and 8 measured baseline retentions, $1.033\text{--}2.460\times$ over OA’s reference) plus the 2 incrementally promoted FP16 contracts from November 15, 2026 (`128$\times$512$\times$1024` and `256$\times$768$\times$1024`). Table 18 lists the 5 audited rowwise contracts in `sm80_rowwise_dispatch.json`.

Table 17: Summary of all 44 audited Tensor GEMM dispatch policies in `sm80_gemm_dispatch.json` (42 Nov 11 contracts + 2 Nov 15 incremental contracts; speedups are OA reference / selected across six paired rounds).

| Installed Policy            | Count | Speedup Range               | Exact Contract Shapes ($M\times N\times K$, `bf16`/`f16`)                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| --------------------------- | ----- | --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tile64_reuse_direct_early` | 17    | $1.070\text{--}2.460\times$ | `1024$\times$1024$\times$1024` (`bf16`/`f16`), `1024$\times$512$\times$2048` (`bf16`), `1024$\times$512$\times$512` (`bf16`/`f16`), `128$\times$1536$\times$512` (`bf16`/`f16`), `128$\times$2048$\times$512` (`bf16`/`f16`), `128$\times$512$\times$2048` (`bf16`/`f16`), `128$\times$512$\times$512` (`bf16`/`f16`), `192$\times$320$\times$384` (`bf16`/`f16`), plus Nov 15 `128$\times$512$\times$1024` (`f16`, $2.369\text{--}2.386\times$) and `256$\times$768$\times$1024` (`f16`, $2.384\text{--}2.396\times$) |
| `pointer_direct_early`      | 9     | $1.035\text{--}1.286\times$ | `1024$\times$2048$\times$512` (`bf16`), `1024$\times$3072$\times$1024` (`bf16`/`f16`), `1024$\times$4096$\times$1024` (`bf16`/`f16`), `4096$\times$1024$\times$1024` (`bf16`/`f16`), `4096$\times$2048$\times$2048` (`bf16`/`f16`)                                                                                                                                                                                                                                                                                     |
| `baseline (retained)`       | 8     | $1.000\text{--}1.000\times$ | `4096$\times$2048$\times$8192` (`bf16`/`f16`), `4096$\times$4096$\times$4096` (`bf16`/`f16`), `4096$\times$6144$\times$2048` (`bf16`/`f16`), `4096$\times$8192$\times$2048` (`bf16`/`f16`)                                                                                                                                                                                                                                                                                                                             |
| `tile64_reuse_direct`       | 5     | $1.067\text{--}1.455\times$ | `1024$\times$1024$\times$4096` (`bf16`), `1024$\times$1536$\times$512` (`bf16`/`f16`), `64$\times$192$\times$256` (`bf16`/`f16`)                                                                                                                                                                                                                                                                                                                                                                                       |
| `morton8`                   | 2     | $1.051\text{--}1.115\times$ | `16384$\times$4096$\times$4096` (`bf16`/`f16`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `tile64_direct`             | 1     | $1.449\text{--}1.456\times$ | `1024$\times$1024$\times$4096` (`f16`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `tile64_direct_early`       | 1     | $1.962\text{--}1.972\times$ | `1024$\times$512$\times$2048` (`f16`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `pointer_direct`            | 1     | $1.033\text{--}1.041\times$ | `1024$\times$2048$\times$512` (`f16`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |

Table 18: All 5 audited rowwise reduction contracts in `openassembler/kernels/sm80_rowwise_dispatch.json` (4-warp reference / selected `warps_per_cta`).

| Operation   | Rows  | Width | Selected Warps/CTA | Selection Speedup Range     | Held-Out Speedup Range      |
| ----------- | ----- | ----- | ------------------ | --------------------------- | --------------------------- |
| `softmax`   | 129   | 1,023 | 2                  | $1.034\text{--}1.039\times$ | $1.034\text{--}1.039\times$ |
| `softmax`   | 4,096 | 1     | 8                  | $1.114\text{--}1.119\times$ | $1.112\text{--}1.123\times$ |
| `softmax`   | 4,096 | 32    | 8                  | $1.112\text{--}1.112\times$ | $1.111\text{--}1.126\times$ |
| `layernorm` | 4,096 | 1     | 8                  | $1.107\text{--}1.112\times$ | $1.106\text{--}1.116\times$ |
| `layernorm` | 4,096 | 32    | 8                  | $1.111\text{--}1.111\times$ | $1.111\text{--}1.125\times$ |

## Appendix D Complete GEMM Replay Tables, Nsight Compute Counters, and Scalar Ablations

This appendix presents the complete per-contract timing tables, hardware performance counter profiles, and compiler ablations underlying Section 5.2 (`exp/report/evidence/audit/`). All measurements ran on NVIDIA A100-SXM4-40GB (CUDA 12.8, `ptxas` 12.8.61, PyTorch 2.7.1+cu128) using 16-launch resident-input CUDA graphs (or 64-launch graphs for the completion-fence confirmation). Ratios are computed strictly within paired shuffled rounds inside each worker.

### D.1 All 42 Installed Forward Tensor GEMM Contracts

Table 19 reports all 42 installed forward contracts (`gemm-timings.md`, `gemm-summary.json`): 378/378 complete-output checks, 126/126 poisoned-graph checks, $3{,}211{,}149{,}312$ elements, and 72,576 timed launches pass with bitwise OA=`ptxas` equality. Same-source `ptxas` leads all 42 contracts ($1.040\text{--}1.288\times$, geometric mean $1.148\times$), while OA beats untuned default `cuBLAS GemmEx` in all three rounds on six contracts.

Table 19: Complete 42-contract forward Tensor GEMM replay (`gemm-timings.md`). Values are median of three round medians ($\mu\text{s}$); `OA/ptxas` and `OA/GemmEx` give paired-round ranges.

| $M\times N\times K$ / dtype | Installed OA Policy         | OA ($\mu$s) | `ptxas` ($\mu$s) | `GemmEx` ($\mu$s) | `OA/ptxas`          | `OA/GemmEx`         |
| --------------------------- | --------------------------- | ----------- | ---------------- | ----------------- | ------------------- | ------------------- |
| `1024x1024x1024_bf16`       | `tile64_reuse_direct_early` | 25.280      | 23.616           | 22.784            | 1.068–1.072$\times$ | 1.110–1.111$\times$ |
| `1024x1024x1024_f16`        | `tile64_reuse_direct_early` | 25.344      | 23.680           | 24.128            | 1.067–1.070$\times$ | 1.048–1.050$\times$ |
| `1024x1024x4096_bf16`       | `tile64_reuse_direct`       | 82.304      | 79.072           | 69.440            | 1.040–1.042$\times$ | 1.185–1.186$\times$ |
| `1024x1024x4096_f16`        | `tile64_direct`             | 82.432      | 78.720           | 80.256            | 1.046–1.047$\times$ | 1.022–1.029$\times$ |
| `1024x1536x512_bf16`        | `tile64_reuse_direct`       | 20.672      | 19.840           | 16.000            | 1.042–1.045$\times$ | 1.292–1.296$\times$ |
| `1024x1536x512_f16`         | `tile64_reuse_direct`       | 20.704      | 19.840           | 17.344            | 1.042–1.044$\times$ | 1.191–1.194$\times$ |
| `1024x2048x512_bf16`        | `pointer_direct_early`      | 27.776      | 25.088           | 24.960            | 1.103–1.108$\times$ | 1.112–1.113$\times$ |
| `1024x2048x512_f16`         | `pointer_direct`            | 27.936      | 25.280           | 36.256            | 1.091–1.105$\times$ | 0.771–0.800$\times$ |
| `1024x3072x1024_bf16`       | `pointer_direct_early`      | 47.072      | 43.296           | 43.520            | 1.086–1.089$\times$ | 1.081–1.082$\times$ |
| `1024x3072x1024_f16`        | `pointer_direct_early`      | 47.072      | 43.296           | 42.880            | 1.087–1.089$\times$ | 1.098–1.099$\times$ |
| `1024x4096x1024_bf16`       | `pointer_direct_early`      | 77.312      | 62.272           | 81.568            | 1.240–1.242$\times$ | 0.947–0.948$\times$ |
| `1024x4096x1024_f16`        | `pointer_direct_early`      | 77.376      | 62.336           | 61.120            | 1.240–1.243$\times$ | 1.265–1.267$\times$ |
| `1024x512x2048_bf16`        | `tile64_reuse_direct_early` | 30.976      | 29.632           | 22.208            | 1.043–1.045$\times$ | 1.395–1.395$\times$ |
| `1024x512x2048_f16`         | `tile64_direct_early`       | 31.360      | 29.536           | 22.208            | 1.061–1.063$\times$ | 1.410–1.412$\times$ |
| `1024x512x512_bf16`         | `tile64_reuse_direct_early` | 11.520      | 10.368           | 9.728             | 1.111–1.111$\times$ | 1.176–1.184$\times$ |
| `1024x512x512_f16`          | `tile64_reuse_direct_early` | 11.520      | 10.368           | 9.664             | 1.111–1.111$\times$ | 1.192–1.192$\times$ |
| `128x1536x512_bf16`         | `tile64_reuse_direct_early` | 8.960       | 7.360            | 7.808             | 1.217–1.217$\times$ | 1.143–1.148$\times$ |
| `128x1536x512_f16`          | `tile64_reuse_direct_early` | 8.960       | 7.360            | 7.680             | 1.217–1.226$\times$ | 1.157–1.175$\times$ |
| `128x2048x512_bf16`         | `tile64_reuse_direct_early` | 9.056       | 7.488            | 8.256             | 1.191–1.214$\times$ | 1.089–1.105$\times$ |
| `128x2048x512_f16`          | `tile64_reuse_direct_early` | 9.024       | 7.552            | 8.128             | 1.195–1.199$\times$ | 1.110–1.114$\times$ |
| `128x512x2048_bf16`         | `tile64_reuse_direct_early` | 25.312      | 20.352           | 10.880            | 1.241–1.244$\times$ | 2.324–2.329$\times$ |
| `128x512x2048_f16`          | `tile64_reuse_direct_early` | 25.312      | 20.352           | 13.824            | 1.242–1.244$\times$ | 1.829–1.833$\times$ |
| `128x512x512_bf16`          | `tile64_reuse_direct_early` | 8.896       | 7.072            | 7.744             | 1.258–1.259$\times$ | 1.145–1.149$\times$ |
| `128x512x512_f16`           | `tile64_reuse_direct_early` | 8.832       | 7.040            | 6.336             | 1.250–1.255$\times$ | 1.389–1.394$\times$ |
| `16384x4096x4096_bf16`      | `morton8`                   | 2469.920    | 2307.904         | 2175.520          | 1.068–1.070$\times$ | 1.135–1.141$\times$ |
| `16384x4096x4096_f16`       | `morton8`                   | 2562.944    | 2405.120         | 2361.440          | 1.046–1.068$\times$ | 1.083–1.085$\times$ |
| `192x320x384_bf16`          | `tile64_reuse_direct_early` | 7.808       | 6.336            | 7.040             | 1.232–1.245$\times$ | 1.109–1.114$\times$ |
| `192x320x384_f16`           | `tile64_reuse_direct_early` | 7.744       | 6.272            | 9.088             | 1.235–1.237$\times$ | 0.848–0.852$\times$ |
| `4096x1024x1024_bf16`       | `pointer_direct_early`      | 76.992      | 62.080           | 81.344            | 1.239–1.241$\times$ | 0.946–0.946$\times$ |
| `4096x1024x1024_f16`        | `pointer_direct_early`      | 76.992      | 62.112           | 69.344            | 1.239–1.240$\times$ | 1.110–1.116$\times$ |
| `4096x2048x2048_bf16`       | `pointer_direct_early`      | 176.352     | 157.568          | 175.392           | 1.117–1.128$\times$ | 1.002–1.007$\times$ |
| `4096x2048x2048_f16`        | `pointer_direct_early`      | 216.416     | 191.808          | 204.000           | 1.128–1.133$\times$ | 1.039–1.065$\times$ |
| `4096x2048x8192_bf16`       | `baseline`                  | 731.232     | 597.504          | 573.536           | 1.221–1.288$\times$ | 1.270–1.397$\times$ |
| `4096x2048x8192_f16`        | `baseline`                  | 761.632     | 619.104          | 573.760           | 1.229–1.238$\times$ | 1.327–1.339$\times$ |
| `4096x4096x4096_bf16`       | `baseline`                  | 640.768     | 605.632          | 566.240           | 1.053–1.148$\times$ | 1.132–1.140$\times$ |
| `4096x4096x4096_f16`        | `baseline`                  | 665.312     | 627.904          | 601.056           | 1.055–1.060$\times$ | 1.106–1.122$\times$ |
| `4096x6144x2048_bf16`       | `baseline`                  | 513.184     | 461.440          | 468.416           | 1.107–1.113$\times$ | 1.091–1.097$\times$ |
| `4096x6144x2048_f16`        | `baseline`                  | 522.368     | 470.912          | 548.192           | 1.098–1.109$\times$ | 0.901–0.953$\times$ |
| `4096x8192x2048_bf16`       | `baseline`                  | 660.384     | 588.896          | 594.976           | 1.121–1.192$\times$ | 1.110–1.179$\times$ |
| `4096x8192x2048_f16`        | `baseline`                  | 676.608     | 603.296          | 726.976           | 1.119–1.127$\times$ | 0.928–0.935$\times$ |
| `64x192x256_bf16`           | `tile64_reuse_direct`       | 6.080       | 4.736            | 5.344             | 1.284–1.284$\times$ | 1.131–1.145$\times$ |
| `64x192x256_f16`            | `tile64_reuse_direct`       | 6.208       | 4.864            | 4.608             | 1.276–1.276$\times$ | 1.329–1.347$\times$ |

### D.2 All 34 Missing-Table Backward Tensor GEMM Contracts

Table 20 reports all 34 missing-table backward contracts (`gemm-backward-timings.md`, `gemm-backward-summary.json`): 306/306 input checks, 102/102 poisoned-graph checks, $1{,}256{,}325{,}120$ elements, and 58,752 timed launches pass on the automatic $128\times 128$ `baseline`. Same-source `ptxas` leads all 34 contracts ($1.009\text{--}1.539\times$, geometric mean $1.299\times$), while OA beats untuned `GemmEx` in all three rounds on three contracts.

Table 20: Complete 34-contract backward Tensor GEMM replay (`gemm-backward-timings.md`; all execute `baseline`).

| $M\times N\times K$ / dtype | OA ($\mu$s) | `ptxas` ($\mu$s) | `GemmEx` ($\mu$s) | `OA/ptxas`          | `OA/GemmEx`         |
| --------------------------- | ----------- | ---------------- | ----------------- | ------------------- | ------------------- |
| `1024x1024x3072_bf16`       | 91.776      | 67.072           | 53.888            | 1.368–1.370$\times$ | 1.701–1.703$\times$ |
| `1024x1024x3072_f16`        | 91.840      | 67.136           | 58.880            | 1.367–1.369$\times$ | 1.556–1.568$\times$ |
| `1024x512x1536_bf16`        | 48.704      | 35.808           | 18.272            | 1.360–1.363$\times$ | 2.665–2.670$\times$ |
| `1024x512x1536_f16`         | 48.704      | 35.808           | 18.304            | 1.359–1.363$\times$ | 2.661–2.665$\times$ |
| `128x512x1536_bf16`         | 48.576      | 35.616           | 10.240            | 1.364–1.365$\times$ | 4.744–4.747$\times$ |
| `128x512x1536_f16`          | 48.576      | 35.584           | 10.240            | 1.363–1.365$\times$ | 4.729–4.744$\times$ |
| `1536x512x1024_bf16`        | 34.240      | 22.400           | 16.544            | 1.526–1.529$\times$ | 2.066–2.074$\times$ |
| `1536x512x1024_f16`         | 34.240      | 22.400           | 16.000            | 1.529–1.531$\times$ | 2.140–2.140$\times$ |
| `1536x512x128_bf16`         | 9.600       | 7.360            | 7.296             | 1.304–1.304$\times$ | 1.316–1.316$\times$ |
| `1536x512x128_f16`          | 9.600       | 7.360            | 8.192             | 1.304–1.304$\times$ | 1.172–1.172$\times$ |
| `2048x2048x4096_bf16`       | 234.720     | 173.920          | 207.968           | 1.348–1.356$\times$ | 1.127–1.132$\times$ |
| `2048x2048x4096_f16`        | 245.344     | 181.600          | 154.624           | 1.345–1.355$\times$ | 1.580–1.597$\times$ |
| `2048x512x1024_bf16`        | 34.688      | 22.848           | 22.752            | 1.514–1.518$\times$ | 1.522–1.527$\times$ |
| `2048x512x1024_f16`         | 34.688      | 22.912           | 31.200            | 1.514–1.517$\times$ | 1.112–1.118$\times$ |
| `2048x512x128_bf16`         | 10.112      | 7.808            | 9.280             | 1.295–1.295$\times$ | 1.090–1.097$\times$ |
| `2048x512x128_f16`          | 10.112      | 7.872            | 12.672            | 1.285–1.295$\times$ | 0.798–0.800$\times$ |
| `2048x8192x4096_bf16`       | 635.392     | 600.320          | 562.432           | 1.058–1.060$\times$ | 1.130–1.131$\times$ |
| `2048x8192x4096_f16`        | 648.864     | 612.000          | 653.664           | 1.060–1.060$\times$ | 0.992–0.995$\times$ |
| `3072x1024x1024_bf16`       | 50.208      | 43.232           | 43.744            | 1.161–1.161$\times$ | 1.148–1.148$\times$ |
| `3072x1024x1024_f16`        | 50.304      | 43.264           | 43.456            | 1.162–1.163$\times$ | 1.158–1.158$\times$ |
| `4096x2048x6144_bf16`       | 552.384     | 453.760          | 485.024           | 1.212–1.220$\times$ | 1.139–1.199$\times$ |
| `4096x2048x6144_f16`        | 572.416     | 469.472          | 462.848           | 1.216–1.219$\times$ | 1.237–1.239$\times$ |
| `512x2048x1024_bf16`        | 34.816      | 23.040           | 22.816            | 1.508–1.511$\times$ | 1.524–1.526$\times$ |
| `512x2048x1024_f16`         | 34.816      | 23.040           | 31.104            | 1.511–1.513$\times$ | 1.118–1.127$\times$ |
| `512x2048x128_bf16`         | 10.112      | 7.872            | 9.408             | 1.285–1.285$\times$ | 1.075–1.075$\times$ |
| `512x2048x128_f16`          | 10.112      | 7.872            | 10.944            | 1.285–1.285$\times$ | 0.924–0.924$\times$ |
| `512x512x1024_bf16`         | 34.176      | 22.208           | 10.944            | 1.533–1.539$\times$ | 3.120–3.123$\times$ |
| `512x512x1024_f16`          | 34.112      | 22.208           | 10.880            | 1.536–1.536$\times$ | 3.135–3.135$\times$ |
| `512x512x128_bf16`          | 9.408       | 7.232            | 5.952             | 1.301–1.312$\times$ | 1.581–1.591$\times$ |
| `512x512x128_f16`           | 9.472       | 7.232            | 5.184             | 1.305–1.310$\times$ | 1.821–1.827$\times$ |
| `6144x2048x4096_bf16`       | 508.544     | 483.232          | 448.000           | 1.052–1.060$\times$ | 1.135–1.135$\times$ |
| `6144x2048x4096_f16`        | 533.792     | 502.336          | 465.856           | 1.059–1.063$\times$ | 1.141–1.146$\times$ |
| `8192x2048x4096_bf16`       | 658.560     | 652.768          | 579.456           | 1.009–1.046$\times$ | 1.133–1.137$\times$ |
| `8192x2048x4096_f16`        | 691.040     | 673.184          | 618.944           | 1.021–1.053$\times$ | 1.086–1.116$\times$ |

### D.3 Nsight Compute Hardware Counters (12 Tensor + 12 Scalar/Reduction Profiles)

Tables 21 and 22 record all 24 matched Nsight Compute profiles (`gemm-counters-summary.json` and `operator-counters.csv`). Every binary hash matches the timed replay, and every profile passes full-output, guard, and input-immutability proofs.

Table 21: All 12 matched Nsight Compute FP16 Tensor GEMM profiles (`gemm-counters-summary.json`). `Non-Tensor` $=\texttt{Total}-\texttt{Tensor}$; `OA/ptxas` non-tensor ratio is $1.83\text{--}2.06\times$ despite identical `HMMA` counts.

| Shape / Tile      | Arm     | Total Inst. | Tensor Inst. | Non-Tensor  | Regs | Tensor% | ShortSB% | Wait% | DRAM (MB) | ShMem Conf. |
| ----------------- | ------- | ----------- | ------------ | ----------- | ---- | ------- | -------- | ----- | --------- | ----------- |
| `1024x3072x1024`  | OA      | 3,278,592   | 1,572,864    | 1,705,728   | 216  | 63.16   | 10.10    | 43.44 | 18.02     | 34,654      |
| (`tile128`)       | `ptxas` | 2,423,040   | 1,572,864    | 850,176     | 231  | 68.86   | 0.80     | 37.20 | 17.69     | 12,490      |
| `1024x1024x1024`  | OA      | 1,809,408   | 524,288      | 1,285,120   | 88   | 41.88   | 17.89    | 31.51 | 4.21      | 960         |
| (`tile64`)        | `ptxas` | 1,148,928   | 524,288      | 624,640     | 82   | 43.28   | 23.59    | 18.03 | 4.22      | 1,170       |
| `1024x4096x1024`  | OA      | 4,371,456   | 2,097,152    | 2,274,304   | 216  | 61.56   | 9.87     | 42.43 | 24.41     | 38,240      |
| (`tile128`)       | `ptxas` | 3,230,720   | 2,097,152    | 1,133,568   | 231  | 70.71   | 0.79     | 34.85 | 24.57     | 40,043      |
| `128x512x512`     | OA      | 63,168      | 16,384       | 46,784      | 88   | 24.12   | 14.90    | 43.00 | 0.01      | 0           |
| (`tile64`)        | `ptxas` | 39,552      | 16,384       | 23,168      | 82   | 31.15   | 21.40    | 29.48 | 0.01      | 0           |
| `4096x4096x4096`  | OA      | 71,782,400  | 33,554,432   | 38,227,968  | 216  | 77.67   | 10.07    | 50.25 | 279.08    | 76,272      |
| (`tile128`)       | `ptxas` | 54,345,728  | 33,554,432   | 20,791,296  | 234  | 83.94   | 2.13     | 38.29 | 419.64    | 119,573     |
| `16384x4096x4096` | OA      | 287,571,968 | 134,217,728  | 153,354,240 | 216  | 80.07   | 10.07    | 50.58 | 1,090.73  | 159,725     |
| (`morton8`)       | `ptxas` | 217,956,352 | 134,217,728  | 83,738,624  | 236  | 85.49   | 2.12     | 37.71 | 1,309.72  | 362,508     |

Table 22: All 12 matched Nsight Compute scalar/reduction profiles (`operator-counters.csv`).

| Kernel                          | Arm     | Dyn. Inst. | Regs | LongSB% | ShortSB% | Wait% | Elig. Warps/Cyc | Active Warps% |
| ------------------------------- | ------- | ---------- | ---- | ------- | -------- | ----- | --------------- | ------------- |
| `op_gelu_tanh_scalar4`          | OA      | 499,712    | 16   | 42.42   | 2.88     | 3.73  | 0.28            | 65.79         |
|                                 | `ptxas` | 425,984    | 17   | 65.66   | 1.48     | 5.19  | 0.42            | 73.07         |
| `op_silu_backward_scalar4`      | OA      | 614,400    | 16   | 51.97   | 3.55     | 2.61  | 0.26            | 72.88         |
|                                 | `ptxas` | 466,944    | 21   | 52.19   | 1.56     | 4.18  | 0.44            | 72.39         |
| `op_rmsnorm_backward_w513_c4`   | OA      | 61,196     | 61   | 55.21   | 5.68     | 5.57  | 0.06            | 6.11          |
|                                 | `ptxas` | 42,169     | 48   | 22.76   | 5.50     | 16.96 | 0.09            | 6.18          |
| `op_layernorm_backward_w513_c4` | OA      | 92,807     | 66   | 45.94   | 9.36     | 6.41  | 0.08            | 6.11          |
|                                 | `ptxas` | 70,182     | 48   | 19.56   | 10.03    | 18.66 | 0.13            | 6.18          |
| `op_relu_scalar4`               | OA      | 204,800    | 16   | 62.63   | 1.06     | 2.25  | 0.31            | 74.34         |
|                                 | `ptxas` | 196,608    | 16   | 43.23   | 1.59     | 2.42  | 0.22            | 66.43         |
| `op_gelu_tanh_vector4`          | OA      | 450,560    | 16   | 47.30   | 4.26     | 9.01  | 0.87            | 70.67         |
|                                 | `ptxas` | 376,832    | 17   | 50.08   | 1.82     | 6.70  | 0.89            | 69.88         |

### D.4 GEMM Ablations and Scalar Completion-Fence Consolidation

Three targeted ablations isolate the remaining compiler mechanisms:

1. 1.

**Optimization-Level Invariance (`gemm-optimization-level-ablation.json`):** Compiling both `128x512x512` (`tile64_reuse_direct_early`, 600 words, 88 regs, SHA-256 `dd601e60...`) and `1024x4096x1024` (`pointer_direct_early`, 1,472 words, 216 regs, SHA-256 `06bbe855...`) under `safe`, `mined`, `sched`, and `opt` yields _byte-identical_ SM80 words because `tensor.py` bypasses the scalar list scheduler. 2. 2.

**Missing-Table Shape Tuning (`gemm-small-dispatch-summary.json`):** Running the production tuner in scratch on three missing FP16 MLP shapes selects `tile64_reuse_direct_early` on all three: `512x512x2048` ($62.592\to 25.728\,\mu\text{s}$, $2.433\text{--}2.434\times$, $58.9\%$ saved), `512x2048x512` ($20.672\to 15.584\,\mu\text{s}$, $1.322\text{--}1.329\times$, $24.4\text{--}24.8\%$ saved), and `2048x512x512` ($20.736\to 15.616\,\mu\text{s}$, $1.322\text{--}1.332\times$, $24.4\text{--}24.9\%$ saved). 3. 3.

**Scalar Completion-Fence Consolidation (`operator-barrier-confirm-summary.json`, `operator-barrier-split-summary.json`):** Mapping `MEM_ASYNC` source-WAR lifetimes onto their write-completion scoreboard tags across 54 confirmed cases (Table 23) speeds up 257- and 4,096-row backward reductions by $1.151\text{--}1.300\times$ (load-only consolidation accounts for the gain in a 108-case split control, though load-only slightly regresses `silu_backward_scalar4` at $0.965\text{--}0.966\times$ and the broad 264-case median is $0.995\times$).

Table 23: Independent completion-fence confirmation across 9 kernels (3 rounds $\times$ 25 samples $\times$ 64-op graphs = 54 passing cases; `operator-barrier-confirm-summary.json`). Representative round-2 (0-indexed) medians in $\mu\text{s}$.

| Kernel / Shape                                    | Base OA ($\mu$s) | Cand. OA ($\mu$s) | `ptxas ($\mu$s)` | 3-Rd Speedup        | Cand/`ptxas`  |
| ------------------------------------------------- | ---------------- | ----------------- | ---------------- | ------------------- | ------------- |
| `op_gelu_tanh_scalar4 / 1M`                       | 10.944           | 10.144            | 5.312            | 1.077–1.079$\times$ | 1.910$\times$ |
| `op_gelu_tanh_vector4 / 1M`                       | 5.168            | 5.184             | 5.120            | 0.997–1.003$\times$ | 1.013$\times$ |
| `op_layernorm_backward_w513_c4 / 257$\times$513`  | 5.872            | 4.896             | 3.008            | 1.199–1.201$\times$ | 1.628$\times$ |
| `op_layernorm_backward_w513_c4 / 4096$\times$513` | 17.376           | 14.832            | 9.888            | 1.151–1.172$\times$ | 1.500$\times$ |
| `op_rmsnorm_backward_w513_c4 / 257$\times$513`    | 5.040            | 4.064             | 2.704            | 1.240–1.240$\times$ | 1.503$\times$ |
| `op_rmsnorm_backward_w513_c4 / 4096$\times$513`   | 15.536           | 13.216            | 9.488            | 1.170–1.178$\times$ | 1.393$\times$ |
| `op_silu_backward_scalar4 / 1M`                   | 13.104           | 12.944            | 6.656            | 1.009–1.012$\times$ | 1.945$\times$ |
| `op_softmax_backward_w513_c4 / 257$\times$513`    | 4.608            | 3.632             | 2.704            | 1.269–1.300$\times$ | 1.343$\times$ |
| `op_softmax_backward_w513_c4 / 4096$\times$513`   | 14.688           | 12.608            | 9.472            | 1.153–1.189$\times$ | 1.331$\times$ |

## Appendix E Strict Three-Task Diagnostic Audit: Round Timings, Boundary Drift, and All 116 Stages

This appendix provides the complete numerical diagnostics, per-round host/graph latencies, all 116 isolated stage timings, and the standalone runtime-remainder defect measurements for the three-task OA vs. fixed-tile Triton audit (§5.3; `exp/report/evidence/three-tasks/`).

### E.1 Complete Two-Session Whole-Workload Timings and Reference Diagnostics

Table 24 records all 18 paired-round medians across both independent A100-SXM4-40GB sessions (`diagnostic-v4-repeat` canonical, `diagnostic-v3` independent repeat; 15 shuffled samples per round, 5 graph replays per sample). Table 25 records the FP16 midpoint requantization divergence across all six packed boundaries alongside the direct OA-vs-Triton output comparisons and local stage checks (`reference-diagnostic-report.md`).

Table 24: Complete two-session three-task round timings (`OA / Triton` in ms; `PART_TIMINGS.md`). `OA/Triton $>1$` means Triton leads.

| Session                | Task         | Round | Host Event (ms) | Host Wall (ms)  | Graph Event (ms) | Graph Wall (ms) | Graph `OA/Triton` |
| ---------------------- | ------------ | ----- | --------------- | --------------- | ---------------- | --------------- | ----------------- |
| `diagnostic-v4-repeat` | `mlp`        | 1     | 1.1991 / 1.0732 | 1.2327 / 1.1085 | 0.5239 / 0.5155  | 0.5293 / 0.5215 | 1.016$\times$     |
|                        |              | 2     | 1.2022 / 1.0875 | 1.2328 / 1.1181 | 0.4202 / 0.4149  | 0.4253 / 0.4208 | 1.013$\times$     |
|                        |              | 3     | 1.1991 / 1.0844 | 1.2338 / 1.1163 | 0.5241 / 0.5153  | 0.5296 / 0.5212 | 1.017$\times$     |
| `diagnostic-v4-repeat` | `decoder`    | 1     | 3.3178 / 3.2584 | 3.3487 / 3.2895 | 1.2888 / 1.0271  | 1.2944 / 1.0332 | 1.255$\times$     |
|                        |              | 2     | 3.3772 / 3.3454 | 3.4073 / 3.3754 | 1.0113 / 0.8094  | 1.0167 / 0.8151 | 1.249$\times$     |
|                        |              | 3     | 3.2686 / 3.4335 | 3.2979 / 3.4634 | 1.0113 / 0.8092  | 1.0167 / 0.8150 | 1.250$\times$     |
| `diagnostic-v4-repeat` | `classifier` | 1     | 0.7670 / 0.7117 | 0.7973 / 0.7418 | 0.6961 / 0.5911  | 0.7017 / 0.5970 | 1.178$\times$     |
|                        |              | 2     | 0.7567 / 0.7076 | 0.7858 / 0.7376 | 0.6945 / 0.5894  | 0.7003 / 0.5954 | 1.178$\times$     |
|                        |              | 3     | 0.6820 / 0.6584 | 0.7100 / 0.6873 | 0.6232 / 0.5337  | 0.6288 / 0.5392 | 1.168$\times$     |
| `diagnostic-v3`        | `mlp`        | 1     | 0.8960 / 0.8008 | 0.9258 / 0.8296 | 0.5245 / 0.5134  | 0.5301 / 0.5193 | 1.022$\times$     |
|                        |              | 2     | 0.8724 / 0.7967 | 0.9001 / 0.8257 | 0.5071 / 0.4979  | 0.5125 / 0.5034 | 1.019$\times$     |
|                        |              | 3     | 0.8888 / 0.8202 | 0.9186 / 0.8503 | 0.5075 / 0.4979  | 0.5132 / 0.5035 | 1.019$\times$     |
| `diagnostic-v3`        | `decoder`    | 1     | 4.5568 / 4.4452 | 4.6016 / 4.4957 | 1.0189 / 0.8245  | 1.0266 / 0.8327 | 1.236$\times$     |
|                        |              | 2     | 4.3397 / 4.3254 | 4.3793 / 4.3902 | 1.0148 / 0.8223  | 1.0213 / 0.8291 | 1.234$\times$     |
|                        |              | 3     | 4.2619 / 4.5435 | 4.3086 / 4.5848 | 1.0158 / 0.8235  | 1.0226 / 0.8309 | 1.234$\times$     |
| `diagnostic-v3`        | `classifier` | 1     | 0.8233 / 0.7352 | 0.8537 / 0.7665 | 0.7590 / 0.6361  | 0.7647 / 0.6416 | 1.193$\times$     |
|                        |              | 2     | 0.6810 / 0.6584 | 0.7082 / 0.6867 | 0.6138 / 0.5241  | 0.6193 / 0.5296 | 1.171$\times$     |
|                        |              | 3     | 0.6840 / 0.6523 | 0.7132 / 0.6810 | 0.6140 / 0.5243  | 0.6193 / 0.5296 | 1.171$\times$     |

Table 25: FP16 midpoint requantization boundary drift (`reference-diagnostic-report.md`) and standalone runtime-remainder defect (`divide_indices`; `pack_diagnostic/report.md`).

| Packed Boundary        | Elements  | Diff. OA | Diff. Triton | Kernel / Arm               | 2$\times$2 | 18$\times$22 | 256$\times$512 | 1024$\times$512 |
| ---------------------- | --------- | -------- | ------------ | -------------------------- | ---------- | ------------ | -------------- | --------------- |
| MLP hidden pack        | 2,097,152 | 3,840    | 3,840        | `copy_pair (OA/ptxas)`     | pass       | pass         | pass           | pass            |
| Classifier norm pack   | 4,194,304 | 89       | 107          | `pack_normal (OA/ptxas)`   | pass       | pass         | pass           | pass            |
| Decoder blk0 norm pack | 524,288   | 10       | 17           | `divide_indices (ptxas)`   | pass       | pass         | pass           | pass            |
| Decoder blk0 $Q$ pack  | 524,288   | 2,261    | 2,561        | `divide_indices (OA r1)`   | pass       | pass         | 640 err        | 3,712 err       |
| Decoder blk1 norm pack | 524,288   | 159,048  | 159,105      | `divide_indices (OA r2)`   | pass       | pass         | 608 err        | 3,008 err       |
| Decoder blk1 act pack  | 2,097,152 | 515,667  | 515,543      | `divide_indices (OA safe)` | pass       | pass         | pass           | 1,152 err       |

In direct one-update OA-vs-Triton comparisons (`rtol=2e-3, atol=2e-5`), MLP output ($524{,}288$ elements) matches bitwise ($0$ max diff, $0$ mismatches), whereas decoder final output ($524{,}288$ elements) has $0.0016924$ max abs diff ($0.00015480$ rel. L2, $21{,}514$ mismatches) and classifier logits ($4{,}194{,}304$ elements) have $0.00026536$ max abs diff ($0.000003917$ rel. L2, $193$ mismatches). Replacing the FP32 CPU reference with `cuBLAS GemmEx` still leaves 2/18/1 failed tensors per backend on MLP/Decoder/Classifier, whereas all 368/368 local actual-input stage checks (72/72 MLP, 256/256 decoder, 40/40 classifier) pass.

### E.2 All 116 Named Stage Timings (MLP: 31, Decoder: 68, Classifier: 17)

Tables 26, 27, and 28 list all 116 named stages from canonical session `diagnostic-v4-repeat` (median of 9 paired shuffled samples of 16-invocation stage CUDA graphs, divided by 16; `PART_TIMINGS.md`), together with the independent `diagnostic-v3` ratio. Note that `attention_qk` and `attention_av` each issue 16 head GEMM launches, and `loss/mean` issues 2 reduction launches.

Table 26: Residual MLP training: all 31 stages (32 kernel launches; `PART_TIMINGS.md`).

| #   | Stage                            | Launches | OA ($\mu$s) | Triton ($\mu$s) | `OA/Triton`   | $\Delta$ ($\mu$s) | `v3` Ratio    |
| --- | -------------------------------- | -------- | ----------- | --------------- | ------------- | ----------------- | ------------- |
| 1   | `forward/pack_x`                 | 1        | 3.648       | 3.456           | 1.056$\times$ | +0.192            | 1.057$\times$ |
| 2   | `forward/pack_w1`                | 1        | 5.248       | 4.992           | 1.051$\times$ | +0.256            | 1.039$\times$ |
| 3   | `forward/fc1_gemm`               | 1        | 21.952      | 21.632          | 1.015$\times$ | +0.320            | 1.018$\times$ |
| 4   | `forward/fc1_bias_relu`          | 1        | 14.208      | 8.384           | 1.695$\times$ | +5.824            | 1.700$\times$ |
| 5   | `forward/pack_hidden`            | 1        | 8.384       | 8.128           | 1.031$\times$ | +0.256            | 1.040$\times$ |
| 6   | `forward/pack_w2`                | 1        | 5.184       | 4.928           | 1.052$\times$ | +0.256            | 1.052$\times$ |
| 7   | `forward/fc2_gemm`               | 1        | 24.512      | 46.208          | 0.530$\times$ | -21.696           | 0.529$\times$ |
| 8   | `forward/fc2_bias`               | 1        | 5.056       | 3.648           | 1.386$\times$ | +1.408            | 1.393$\times$ |
| 9   | `forward/residual`               | 1        | 5.056       | 3.584           | 1.411$\times$ | +1.472            | 1.436$\times$ |
| 10  | `loss/mse_grad`                  | 1        | 5.312       | 3.968           | 1.339$\times$ | +1.344            | 1.323$\times$ |
| 11  | `loss/mean`                      | 2        | 12.224      | 4.352           | 2.809$\times$ | +7.872            | 2.806$\times$ |
| 12  | `backward/pack_gy`               | 1        | 3.584       | 3.456           | 1.037$\times$ | +0.128            | 1.057$\times$ |
| 13  | `backward/pack_w2_transpose`     | 1        | 13.824      | 13.696          | 1.009$\times$ | +0.128            | 1.081$\times$ |
| 14  | `backward/fc2_dx`                | 1        | 22.080      | 22.016          | 1.003$\times$ | +0.064            | 1.000$\times$ |
| 15  | `backward/pack_gy_transpose`     | 1        | 8.064       | 8.128           | 0.992$\times$ | -0.064            | 0.994$\times$ |
| 16  | `backward/pack_hidden_transpose` | 1        | 32.256      | 31.296          | 1.031$\times$ | +0.960            | 1.025$\times$ |
| 17  | `backward/fc2_dw`                | 1        | 34.944      | 35.136          | 0.995$\times$ | -0.192            | 0.986$\times$ |
| 18  | `backward/fc2_db`                | 1        | 12.288      | 4.288           | 2.866$\times$ | +8.000            | 2.892$\times$ |
| 19  | `backward/relu_dx`               | 1        | 19.200      | 11.200          | 1.714$\times$ | +8.000            | 1.753$\times$ |
| 20  | `backward/pack_dz1`              | 1        | 10.624      | 10.304          | 1.031$\times$ | +0.320            | 1.031$\times$ |
| 21  | `backward/pack_w1_transpose`     | 1        | 17.216      | 17.216          | 1.000$\times$ | +0.000            | 0.985$\times$ |
| 22  | `backward/fc1_dx`                | 1        | 31.616      | 59.136          | 0.535$\times$ | -27.520           | 0.531$\times$ |
| 23  | `backward/residual_dx`           | 1        | 6.464       | 4.480           | 1.443$\times$ | +1.984            | 1.429$\times$ |
| 24  | `backward/pack_dz1_transpose`    | 1        | 31.872      | 31.488          | 1.012$\times$ | +0.384            | 1.044$\times$ |
| 25  | `backward/pack_x_transpose`      | 1        | 10.176      | 10.240          | 0.994$\times$ | -0.064            | 0.987$\times$ |
| 26  | `backward/fc1_dw`                | 1        | 34.880      | 35.136          | 0.993$\times$ | -0.256            | 0.993$\times$ |
| 27  | `backward/fc1_db`                | 1        | 24.000      | 7.360           | 3.261$\times$ | +16.640           | 3.272$\times$ |
| 28  | `update/w1`                      | 1        | 11.072      | 8.384           | 1.321$\times$ | +2.688            | 1.313$\times$ |
| 29  | `update/b1`                      | 1        | 2.496       | 2.176           | 1.147$\times$ | +0.320            | 1.182$\times$ |
| 30  | `update/w2`                      | 1        | 11.072      | 8.448           | 1.311$\times$ | +2.624            | 1.303$\times$ |
| 31  | `update/b2`                      | 1        | 2.432       | 2.176           | 1.118$\times$ | +0.256            | 1.088$\times$ |

Table 27: Two-block decoder prefill: all 68 stages (128 kernel launches; `PART_TIMINGS.md`).

| #   | Stage                       | Launches | OA ($\mu$s) | Triton ($\mu$s) | `OA/Triton`   | $\Delta$ ($\mu$s) | `v3` Ratio    |
| --- | --------------------------- | -------- | ----------- | --------------- | ------------- | ----------------- | ------------- |
| 1   | `block0/norm1`              | 1        | 6.848       | 3.328           | 2.058$\times$ | +3.520            | 2.000$\times$ |
| 2   | `block0/pack_norm1`         | 1        | 3.584       | 3.392           | 1.057$\times$ | +0.192            | 1.056$\times$ |
| 3   | `block0/pack_w_q`           | 1        | 2.752       | 2.560           | 1.075$\times$ | +0.192            | 1.073$\times$ |
| 4   | `block0/q_gemm`             | 1        | 8.960       | 11.840          | 0.757$\times$ | -2.880            | 0.769$\times$ |
| 5   | `block0/q_bias`             | 1        | 4.992       | 3.520           | 1.418$\times$ | +1.472            | 1.429$\times$ |
| 6   | `block0/split_q`            | 1        | 3.968       | 3.392           | 1.170$\times$ | +0.576            | 1.167$\times$ |
| 7   | `block0/pack_w_k`           | 1        | 2.752       | 2.560           | 1.075$\times$ | +0.192            | 1.073$\times$ |
| 8   | `block0/k_gemm`             | 1        | 9.088       | 11.840          | 0.768$\times$ | -2.752            | 0.767$\times$ |
| 9   | `block0/k_bias`             | 1        | 5.056       | 3.520           | 1.436$\times$ | +1.536            | 1.429$\times$ |
| 10  | `block0/split_k`            | 1        | 3.968       | 3.392           | 1.170$\times$ | +0.576            | 1.162$\times$ |
| 11  | `block0/pack_w_v`           | 1        | 2.816       | 2.560           | 1.100$\times$ | +0.256            | 1.098$\times$ |
| 12  | `block0/v_gemm`             | 1        | 9.152       | 11.840          | 0.773$\times$ | -2.688            | 0.779$\times$ |
| 13  | `block0/v_bias`             | 1        | 4.992       | 3.520           | 1.418$\times$ | +1.472            | 1.449$\times$ |
| 14  | `block0/split_v`            | 1        | 7.296       | 18.048          | 0.404$\times$ | -10.752           | 0.366$\times$ |
| 15  | `block0/attention_qk`       | 16       | 145.152     | 74.816          | 1.940$\times$ | +70.336           | 1.936$\times$ |
| 16  | `block0/attention_softmax`  | 1        | 20.992      | 7.936           | 2.645$\times$ | +13.056           | 2.640$\times$ |
| 17  | `block0/pack_probs`         | 1        | 6.592       | 6.272           | 1.051$\times$ | +0.320            | 1.061$\times$ |
| 18  | `block0/attention_av`       | 16       | 198.080     | 106.944         | 1.852$\times$ | +91.136           | 1.850$\times$ |
| 19  | `block0/attention_merge`    | 1        | 6.208       | 4.352           | 1.426$\times$ | +1.856            | 1.414$\times$ |
| 20  | `block0/pack_attention`     | 1        | 4.544       | 4.352           | 1.044$\times$ | +0.192            | 1.044$\times$ |
| 21  | `block0/pack_w_proj`        | 1        | 3.520       | 3.200           | 1.100$\times$ | +0.320            | 1.078$\times$ |
| 22  | `block0/proj_gemm`          | 1        | 11.776      | 14.784          | 0.797$\times$ | -3.008            | 0.785$\times$ |
| 23  | `block0/proj_bias`          | 1        | 6.336       | 4.352           | 1.456$\times$ | +1.984            | 1.429$\times$ |
| 24  | `block0/attention_residual` | 1        | 6.400       | 4.416           | 1.449$\times$ | +1.984            | 1.423$\times$ |
| 25  | `block0/norm2`              | 1        | 8.704       | 4.224           | 2.061$\times$ | +4.480            | 2.060$\times$ |
| 26  | `block0/pack_norm2`         | 1        | 4.480       | 4.288           | 1.045$\times$ | +0.192            | 1.059$\times$ |
| 27  | `block0/pack_w_up`          | 1        | 6.528       | 6.272           | 1.041$\times$ | +0.256            | 1.030$\times$ |
| 28  | `block0/ffn_up`             | 1        | 27.968      | 27.904          | 1.002$\times$ | +0.064            | 1.005$\times$ |
| 29  | `block0/ffn_bias_relu`      | 1        | 18.048      | 10.368          | 1.741$\times$ | +7.680            | 1.730$\times$ |
| 30  | `block0/pack_activation`    | 1        | 10.560      | 10.240          | 1.031$\times$ | +0.320            | 1.031$\times$ |
| 31  | `block0/pack_w_down`        | 1        | 6.528       | 6.208           | 1.052$\times$ | +0.320            | 1.051$\times$ |
| 32  | `block0/ffn_down`           | 1        | 31.168      | 59.776          | 0.521$\times$ | -28.608           | 0.525$\times$ |
| 33  | `block0/ffn_down_bias`      | 1        | 6.336       | 4.352           | 1.456$\times$ | +1.984            | 1.449$\times$ |
| 34  | `block0/ffn_residual`       | 1        | 6.400       | 4.416           | 1.449$\times$ | +1.984            | 1.443$\times$ |
| 35  | `block1/norm1`              | 1        | 8.768       | 4.096           | 2.141$\times$ | +4.672            | 2.045$\times$ |
| 36  | `block1/pack_norm1`         | 1        | 4.544       | 4.288           | 1.060$\times$ | +0.256            | 1.059$\times$ |
| 37  | `block1/pack_w_q`           | 1        | 3.520       | 3.200           | 1.100$\times$ | +0.320            | 1.078$\times$ |
| 38  | `block1/q_gemm`             | 1        | 11.520      | 15.040          | 0.766$\times$ | -3.520            | 0.770$\times$ |
| 39  | `block1/q_bias`             | 1        | 6.336       | 4.416           | 1.435$\times$ | +1.920            | 1.429$\times$ |
| 40  | `block1/split_q`            | 1        | 4.992       | 4.288           | 1.164$\times$ | +0.704            | 1.179$\times$ |
| 41  | `block1/pack_w_k`           | 1        | 3.520       | 3.200           | 1.100$\times$ | +0.320            | 1.078$\times$ |
| 42  | `block1/k_gemm`             | 1        | 11.520      | 15.232          | 0.756$\times$ | -3.712            | 0.764$\times$ |
| 43  | `block1/k_bias`             | 1        | 6.336       | 4.416           | 1.435$\times$ | +1.920            | 1.429$\times$ |
| 44  | `block1/split_k`            | 1        | 4.992       | 4.352           | 1.147$\times$ | +0.640            | 1.162$\times$ |
| 45  | `block1/pack_w_v`           | 1        | 3.520       | 3.264           | 1.078$\times$ | +0.256            | 1.078$\times$ |
| 46  | `block1/v_gemm`             | 1        | 11.712      | 14.848          | 0.789$\times$ | -3.136            | 0.777$\times$ |
| 47  | `block1/v_bias`             | 1        | 6.272       | 4.416           | 1.420$\times$ | +1.856            | 1.408$\times$ |
| 48  | `block1/split_v`            | 1        | 8.448       | 23.232          | 0.364$\times$ | -14.784           | 0.372$\times$ |
| 49  | `block1/attention_qk`       | 16       | 146.112     | 74.752          | 1.955$\times$ | +71.360           | 1.936$\times$ |
| 50  | `block1/attention_softmax`  | 1        | 20.992      | 7.936           | 2.645$\times$ | +13.056           | 2.640$\times$ |
| 51  | `block1/pack_probs`         | 1        | 6.592       | 6.272           | 1.051$\times$ | +0.320            | 1.051$\times$ |
| 52  | `block1/attention_av`       | 16       | 198.976     | 107.008         | 1.859$\times$ | +91.968           | 1.860$\times$ |
| 53  | `block1/attention_merge`    | 1        | 6.208       | 4.416           | 1.406$\times$ | +1.792            | 1.414$\times$ |
| 54  | `block1/pack_attention`     | 1        | 4.544       | 4.288           | 1.060$\times$ | +0.256            | 1.059$\times$ |
| 55  | `block1/pack_w_proj`        | 1        | 3.456       | 3.200           | 1.080$\times$ | +0.256            | 1.100$\times$ |
| 56  | `block1/proj_gemm`          | 1        | 11.584      | 15.104          | 0.767$\times$ | -3.520            | 0.771$\times$ |
| 57  | `block1/proj_bias`          | 1        | 6.400       | 4.480           | 1.429$\times$ | +1.920            | 1.414$\times$ |
| 58  | `block1/attention_residual` | 1        | 6.400       | 4.416           | 1.449$\times$ | +1.984            | 1.429$\times$ |
| 59  | `block1/norm2`              | 1        | 8.704       | 4.160           | 2.092$\times$ | +4.544            | 2.045$\times$ |
| 60  | `block1/pack_norm2`         | 1        | 4.544       | 4.288           | 1.060$\times$ | +0.256            | 1.044$\times$ |
| 61  | `block1/pack_w_up`          | 1        | 6.528       | 6.272           | 1.041$\times$ | +0.256            | 1.051$\times$ |
| 62  | `block1/ffn_up`             | 1        | 28.224      | 27.776          | 1.016$\times$ | +0.448            | 1.016$\times$ |
| 63  | `block1/ffn_bias_relu`      | 1        | 17.984      | 10.368          | 1.735$\times$ | +7.616            | 1.726$\times$ |
| 64  | `block1/pack_activation`    | 1        | 10.560      | 10.240          | 1.031$\times$ | +0.320            | 1.031$\times$ |
| 65  | `block1/pack_w_down`        | 1        | 6.528       | 6.272           | 1.041$\times$ | +0.256            | 1.071$\times$ |
| 66  | `block1/ffn_down`           | 1        | 31.168      | 59.200          | 0.526$\times$ | -28.032           | 0.528$\times$ |
| 67  | `block1/ffn_down_bias`      | 1        | 6.336       | 4.480           | 1.414$\times$ | +1.856            | 1.389$\times$ |
| 68  | `block1/ffn_residual`       | 1        | 6.400       | 4.416           | 1.449$\times$ | +1.984            | 1.443$\times$ |

Table 28: Fixed-feature classifier training: all 17 stages (18 kernel launches; `PART_TIMINGS.md`).

| #   | Stage                              | Launches | OA ($\mu$s) | Triton ($\mu$s) | `OA/Triton`   | $\Delta$ ($\mu$s) | `v3 Ratio`    |
| --- | ---------------------------------- | -------- | ----------- | --------------- | ------------- | ----------------- | ------------- |
| 1   | `features/rmsnorm`                 | 1        | 50.432      | 20.608          | 2.447$\times$ | +29.824           | 2.487$\times$ |
| 2   | `forward/pack_features`            | 1        | 15.040      | 14.656          | 1.026$\times$ | +0.384            | 1.017$\times$ |
| 3   | `forward/pack_w`                   | 1        | 5.184       | 4.992           | 1.038$\times$ | +0.192            | 1.052$\times$ |
| 4   | `forward/logits_gemm`              | 1        | 60.096      | 75.392          | 0.797$\times$ | -15.296           | 0.791$\times$ |
| 5   | `forward/bias`                     | 1        | 26.944      | 24.832          | 1.085$\times$ | +2.112            | 1.096$\times$ |
| 6   | `forward/softmax`                  | 1        | 54.400      | 20.672          | 2.632$\times$ | +33.728           | 2.649$\times$ |
| 7   | `loss/cross_entropy_grad`          | 1        | 37.824      | 20.672          | 1.830$\times$ | +17.152           | 1.815$\times$ |
| 8   | `loss/mean`                        | 2        | 9.600       | 3.136           | 3.061$\times$ | +6.464            | 3.104$\times$ |
| 9   | `backward/pack_grad`               | 1        | 15.040      | 14.784          | 1.017$\times$ | +0.256            | 1.030$\times$ |
| 10  | `backward/pack_w_transpose`        | 1        | 17.024      | 18.048          | 0.943$\times$ | -1.024            | 1.024$\times$ |
| 11  | `backward/features_dx`             | 1        | 77.120      | 93.632          | 0.824$\times$ | -16.512           | 0.795$\times$ |
| 12  | `backward/pack_grad_transpose`     | 1        | 60.736      | 60.224          | 1.009$\times$ | +0.512            | 0.989$\times$ |
| 13  | `backward/pack_features_transpose` | 1        | 59.840      | 60.480          | 0.989$\times$ | -0.640            | 0.995$\times$ |
| 14  | `backward/weight_dw`               | 1        | 82.752      | 158.016         | 0.524$\times$ | -75.264           | 0.525$\times$ |
| 15  | `backward/bias_db`                 | 1        | 51.456      | 12.224          | 4.209$\times$ | +39.232           | 4.178$\times$ |
| 16  | `update/w`                         | 1        | 10.944      | 8.384           | 1.305$\times$ | +2.560            | 1.308$\times$ |
| 17  | `update/b`                         | 1        | 2.368       | 2.176           | 1.088$\times$ | +0.192            | 1.074$\times$ |

## Appendix F Whole-Stack Gap Register, Contract Rejections, and Negative Controls

This appendix documents the honest boundaries of the current OpenAssembler implementation across three dimensions: (i) the 51-item engineering gap register tracked across the compiler, ML runtime, and evaluation stack (§F.1); (ii) explicit operator, dtype, runtime, and GEMM contract rejections (§F.2); and (iii) non-promoted optimizations and negative experimental controls (§F.3).

### F.1 The 51-Item Whole-Stack Gap Register

An independent internal audit established a 51-item gap register (`G01`–`G51`; baseline snapshot on Nov 28, 2026: 2 fixed/resolved, 26 partial, 23 open). By the Dec 3, 2026 repository state, feature landings raised the register to 3 resolved items (`G01`, `G25`, `G51`), 32 partial items (including 2 marked “mostly resolved” with bounded limits: `G26` up to $2^{28}$ tensor elements and `G37` device-side validation outside `EmbeddingBag`), and 16 open items (note that the top-level summary line of the Dec 3 status ledger reports 33 partial and 15 open because grouped rows such as `G27--G28` and `G39--G41` mix statuses). Table 29 reproduces all 51 items and their Dec 3 state. Throughout, “Partial” denotes a bounded, verified subset rather than unrestricted generality.

Table 29: Complete 51-item whole-stack gap register (`G01`–`G51`) as of the Dec 3, 2026 repository state.

| Gap        | Area                                                    | State (Dec 3)   | Current Scope / Bound                                     |
| ---------- | ------------------------------------------------------- | --------------- | --------------------------------------------------------- |
| `G01`      | Exact-division verification counterexample              | Resolved        | Z3-verified affine division lowering                      |
| `G02`      | Full semantic conformance beyond scalar contract ledger | Partial         | Verified per emitted contract                             |
| `G03`      | Python types and numerics                               | Partial         | `f16`/`bf16`/8/16-bit storage; no `f16`/`f64` scalar math |
| `G04`      | Reusable Python functions and library calls             | Partial         | Static pure helpers only                                  |
| `G05`      | Python objects, containers, compile-time programming    | Partial         | `Final` scalars and tuple loops                           |
| `G06`      | Unrestricted Python control flow                        | Partial         | Structured static-bound control flow                      |
| `G07`      | Tensor/view/layout API for kernel arrays                | Partial         | Checked shaped `Buffer` views                             |
| `G08`      | Python GPU primitive vocabulary                         | Partial         | Atomics (`f32` add/max/min), shuffles, barriers, math lib |
| `G09`      | Memory safety and shared-memory init checks             | Partial         | Bounds/align checks on owned buffers                      |
| `G10`      | PTX parameter ABI and module grammar                    | Partial         | Static module parameter subsets                           |
| `G11`      | Scalar arithmetic/types/modifiers of general PTX        | Partial         | Rounding/FTZ/SAT FP32, `f16`/`f16x2`, 16-bit; no `f64`    |
| `G12`      | Memory widths and vector forms                          | Partial         | Supported scalar/vector global and shared forms           |
| `G13`      | Address spaces and module storage                       | Partial         | Static local frames, dynamic smem; no init globals        |
| `G14`      | Atomics, reductions, and memory ordering                | Partial         | 32-bit add/exch/CAS/max/min/and/or/xor, bounded scopes    |
| `G15`      | Warp/block collectives                                  | Partial         | Full-warp shuffles, votes, warp sync                      |
| `G16`      | Device calls and cross-module linking                   | Partial         | Static specialization; no call ABI                        |
| `G17`      | Register/predicate spilling                             | Partial         | Bounded local spill ($\leq 256$ slots, $\leq 65{,}536$ B) |
| `G18`      | Tensor instruction and async-pipeline coverage          | Open            | Fixed `HMMA` / `cp.async` policies only                   |
| `G19`      | Architectures beyond SM80                               | Open            | SM80-specific SASS encoding                               |
| `G20`      | Independence from NVIDIA container/toolchain            | Open            | Uses CUDA driver/headers at deploy time                   |
| `G21`      | Framework operator coverage                             | Partial         | Norms, `Conv1d`, grouped conv, masks added                |
| `G22`      | Dynamic control flow and shapes in models               | Open            | Static shapes per compiled plan                           |
| `G23`      | Model dtypes and AMP                                    | Open            | FP32 plus FP16-operand matrix mode                        |
| `G24`      | Arbitrary strides, aliases, and mutation                | Partial         | Contiguous/checked slice layouts                          |
| `G25`      | Broadcast batched matmul                                | Resolved        | Rank 2–4 `matmul` (`bmm` needs equal batches)             |
| `G26`      | Resource bounds excluding large ML shapes               | Mostly resolved | Up to $2^{28}$ elements per tensor                        |
| `G27--G28` | Attention features; decomposed score materialization    | Open            | Materializes attention score tensors                      |
| `G29`      | General gather/scatter                                  | Partial         | Embeddings and dense ragged bags                          |
| `G30`      | Embedding-gradient and reduction scaling                | Partial         | Deterministic gather/gradient kernels                     |
| `G31`      | Loss functions                                          | Partial         | MSE and mean cross-entropy                                |
| `G32`      | Higher-order / external autograd                        | Open            | First-order captured FX autograd only                     |
| `G33`      | RNG, training dropout, mutable buffers                  | Partial         | Train `BatchNorm` skips running stats; dropout rejected   |
| `G34`      | Optimizer families and options                          | Partial         | SGD variants, Adam, AdamW, LR scheds; no param groups     |
| `G35`      | Complete application checkpoints                        | Partial         | Owned native program state                                |
| `G36`      | Adaptive/indexed training under CUDA-graph replay       | Partial         | Indexed/CE replay; non-default opt & ragged run direct    |
| `G37`      | Synchronizing host index validation                     | Mostly resolved | Device-side for embed/CE; `EmbeddingBag` on host          |
| `G38`      | Distributed / multi-GPU training                        | Open            | Single-GPU SM80 execution only                            |
| `G39`      | KV decode variants                                      | Partial         | Bounded exact-length specialization                       |
| `G40--G41` | Paged KV cache and serving infrastructure               | Open            | Non-paged prefix-copy decode only                         |
| `G42`      | Real build and dependency graphs                        | Partial         | Recorded per-source flags and hashes                      |
| `G43`      | Custom ops inserted into models                         | Partial         | Python/CUDA/PTX + bwd/grad; multi-out inference-only      |
| `G44`      | Host orchestration                                      | Open            | Fixed host launch sequences                               |
| `G45--G46` | General scheduling/cost models; whole-model fusion      | Open            | Hand-authored kernel/graph policies                       |
| `G47--G48` | Compile/per-kernel profiling & steady-state stats       | Partial         | Median timing harness; NCU external                       |
| `G49--G50` | Full-workload comparisons; independent test breadth     | Open            | 5 passing + 1 unsupported repo; custom audit suites       |
| `G51`      | Stale rejection and nondeterministic sampling           | Resolved        | Deterministic suite seeds and fail-closed gates           |

### F.2 Explicitly Rejected Operators, Runtime Modes, and GEMM Contracts

OpenAssembler rejects unsupported graph constructs explicitly at capture or lowering time rather than falling back silently to PyTorch kernels. Table 30 summarizes the operator, autograd, runtime, and GEMM contract boundaries documented in the model guide, parity logs, and tensor-GEMM contract validator.

Table 30: Explicitly unsupported operators, runtime options, and tensor-GEMM contract rejections.

| Category                          | Unsupported / Explicitly Rejected Features                                                                                                                                                                                                                                                                                                                                            |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Layers & Attention                | `nn.Dropout` with $p>0$ (no device PRNG); `nn.MultiheadAttention`; grouped-query attention (GQA); FlashAttention-style tiled softmax backward without score materialization; general tensor gather/scatter and advanced indexing; unflattened arbitrary dense depthwise/grouped conv fusion (one conv launch per group).                                                              |
| Embedding, Loss & Norm            | `Embedding` options `padding_idx`, `max_norm`, `sparse=True`; `CrossEntropyLoss` options `label_smoothing`, `weight`, non-default `ignore_index` beyond native path; training `BatchNorm` running mean/variance momentum updates (train mode uses batch stats only); `EmbeddingBag` excluded from the Dec 2 parity benchmark harness (landed later with host-side offset validation). |
| Autograd, Optimizers & Custom Ops | Second-order gradients / external autograd hooks; per-parameter optimizer `param_groups`; gradient clipping on custom ops returning multiple outputs (multi-output `custom_op` / `[[model.custom_ops]]` is inference-only).                                                                                                                                                           |
| Dtypes, Shapes & Runtime          | Full BF16/AMP model numerics; native FP8 tensor paths; arbitrary dynamic input shapes within one compiled plan; `cuda_graph=True` capture on Adam/AdamW or ragged `EmbeddingBag` plans (falls back to direct launch; plain SGD replays); paged KV caches and multi-GPU execution (`DecodeSession` uses bounded specialization and prefix copy).                                       |
| Tensor-GEMM Validator Rejections  | Audited `gemm-contract-coverage.json` rejects sub-tile/odd dimensions $M\in\{1,8,32\}$ under strict tensor-core MMA contract, `output_dtype="bf16"`, all-`r` layouts (`layout="rrr"`), and `dtype="fp8"`.                                                                                                                                                                             |

### F.3 Non-Promoted Optimizations and Negative Experimental Controls

To guard against overfitting the evaluation to positive results, we record experimental directions that were measured on SM80 hardware and intentionally _rejected_ from the promoted compiler or runtime default path. Across the 82 internal microarchitecture and compiler research items tracked in the project research log, 40 items are implemented, 9 are validated without integration, 22 were tested and rejected from selection, and 11 remain untested or hardware-unavailable (Hopper/SM90). Table 31 summarizes the key non-promoted and negative controls.

Table 31: Representative negative experimental controls and non-promoted compiler transformations.

| Experiment / Transformation                        | Measured Outcome                                                                      | Rejection / Non-Promotion Reason                                                                                                                                     |
| -------------------------------------------------- | ------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 3-stage and 4-stage `cp.async` GEMM pipelines      | $1.178\text{--}1.180$ ms vs $1.003$ ms (2-stage baseline)                             | Deeper pipeline increases register/shared-memory pressure and regresses SM80 occupancy.                                                                              |
| Producer/consumer warp specialization              | $1.019\text{--}1.943$ ms vs $1.003$ ms                                                | Barrier synchronization and unbalanced issue slots slow the steady-state tensor loop.                                                                                |
| $B$-fragment register caching & 8-noop removal     | Slower / neutral across sweeps                                                        | Breaks dual-issue rhythm or increases live register count without hiding latency.                                                                                    |
| Generalized 4-edge tensor scheduler                | Fails closed on 45/45 GEMM regions                                                    | Rejects all audited tensor-GEMM mainloops on legal register/barrier invariants; hand-scheduled policies retained.                                                    |
| Early Triton Strassen / AlphaTensor ($4096^{3}$)   | Strassen $11.611$ ms, AlphaTensor $13.041$ ms vs Triton $1.325$ ms, cuBLAS $0.511$ ms | Addition/epilogue overhead and memory traffic overwhelm algebraic multiply savings.                                                                                  |
| Dual tensor-packing (`tensor_packing="dual"`)      | `qkv128` $+8.5$–$9.5\%$ ($45\to 32$ launches), `mlp256` $0.995\times$                 | Increases workspace by $+18.1\%$ ($723{,}012\to 854{,}052$ B) and fails width-$1024$ gradient gate ($888/1{,}048{,}576$ bad grads); kept opt-in at width $\leq 512$. |
| FP16 `LayerNorm/GELU/FFN` block at tight tolerance | Fails `rtol`=2e-3, `atol`=2e-5 at step 3 ($1.018\times 10^{-4}$ abs err)              | Cross-stage FP16 midpoint rounding drift mirrors §5.3; gate relaxed to `atol`=2e-4 only under explicit FP16-block mode.                                              |
| Volume-only small-BMM selector                     | $511\times 3\times 17$: $175.92\,\mu$s vs $69.94\,\mu$s padded                        | Extreme aspect ratio stalls small-BMM path; replaced by $\max(M,N,K)\leq 64$ predicate.                                                                              |
| BF16 cast preservation                             | Failed unchanged numeric gate                                                         | Eliminating explicit casts perturbed intermediate rounding outside acceptance bounds.                                                                                |
