# Spec Sheets Are Not Kernels: An ISA- and Source-Level Audit of INT8 Availability on NVIDIA Blackwell Ultra

> **Paper metadata**
>
> - **Authors:** Teng-Ruei Chen
> - **Published:** 2026-08-12
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2608.11693v2`
> - **Source URL:** https://arxiv.org/abs/2608.11693v2
> - **Edition:** arxiv:2608.11693v2
> - **Ingest source:** `README/Papers/pdfs/2026-chen-spec-sheets-are-not-kernels-isa.pdf`
> - **PDF SHA-256:** `3be9f38e9337ac0fdf055dfdaf4afbf884f3a73a591db6f7cbee0bae1ebd1f7e`
> - **HTML SHA-256:** `4b5d2c36f7198c26bc1dec08cceda3b360cdb3d4e07c6fa9adf533382db84477`
> - **Evidence Digest:** `b6b694f65a9876c66c54f0d06ada94aee813ee37a41b807e1e20c596fc1b4d06`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [The Integer Alibi: Localizing Cross-Kernel Divergence in INT8-Quantized LLM Inference](./2026-chen-integer-alibi-localizing-cross-kernel-divergence.md) — cites this paper (arXiv:2608.11693)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

NVIDIA’s published specifications give the Blackwell Ultra GPU (B300) a dense-compute ratio of roughly 30:1 between FP8 and INT8 tensor-core throughput; its predecessors, H200 and B200, both provide 1:1. We audit what this deprioritization means in practice by tracing INT8 W8A8 support through four layers of the stack: the published specifications, the PTX ISA, NVIDIA’s CUTLASS kernel library, and the two major open-source LLM serving engines (vLLM and SGLang). We find a consistent, layered withdrawal: (i) the PTX ISA never exposes the fifth-generation tensor-core integer path (`tcgen05.mma` with `.kind::i8`) on `sm_103a`, even though the same PTX revision extends the FP4 kinds to that target, leaving legacy warp-level IMMA as the only architecturally legal integer tensor-core path on B300; (ii) CUTLASS’s kernel generator explicitly skips INT8 UMMA generation for any build targeting `103a`, while generating FP8 unconditionally; (iii) vLLM ships no INT8 GEMM for Blackwell and fails with a hard runtime error at the first forward pass, after the model has loaded; and (iv) SGLang’s ahead-of-time INT8 GEMM stops at `Sm90`, while its FP8 tuning configurations already cover B200. We document an escape hatch (rerouting vLLM’s INT8 path to a JIT-compiled Triton backend via an environment variable), a false-negative trap in the obvious profiler methodology for detecting “native INT8” on `sm_103`, and the practical failure semantics that make naive testing expensive. Together, these findings show that a quantization format’s availability is a property of the whole stack rather than of the model or the spec sheet. Four distinct layers, three of them NVIDIA’s own, withdrew INT8 support in mutually consistent ways, and a format that is nominally present on the datasheet is, by default, undeployable on this hardware.

## I Introduction

Consider a practitioner who serves an LLM quantized to W8A8 INT8 on an H200 node and plans a migration to Blackwell Ultra (B300). Weights and activations are one byte per element in both INT8 and FP8 [1], so memory footprint and memory-bound behavior carry over; the spec sheet lists an INT8 entry for the new GPU; the serving engine’s documentation lists `w8a8_int8` as a supported quantization. Every individual signal suggests the checkpoint will run.

In practice, the checkpoint does not run by default, and no fifth-generation tensor-core path exists for it. This report documents why, by auditing INT8 support layer by layer, from NVIDIA’s published specifications down to the serving engines’ kernel dispatch. The audit is entirely documentary: every claim below traces to an official NVIDIA document, to source code at a pinned commit, or to the contents of a shipped release binary, with URLs, commits, digests, and access dates collected in Appendix VII. We deliberately report _no_ performance measurements here.

Figure 1 summarizes the findings: the silicon rate-limits INT8 to $\sim$1/30 of FP8 (Section II); the PTX ISA never exposes the new tensor-core integer path on B300’s architecture target, while extending FP4 support to it in the same revision (Section III); NVIDIA’s own kernel library skips INT8 kernel generation for B300 builds (Section IV); and the two major open serving engines ship no Blackwell-capable ahead-of-time INT8 GEMM at all; one errors only at the first forward pass, and the other raises a generic not-implemented error above Hopper (Section V). Section VI derives methodological consequences for anyone attempting to measure “native INT8” on this hardware, including a profiler criterion that avoids a false negative we believe is otherwise nearly guaranteed. Section VII discusses implications and states explicitly what this report does _not_ claim.

Silicon

published spec

PTX ISA

v9.3

CUTLASS

kernel generator

Serving

vLLM / SGLang

**INT8**

**FP8**

4.5 PFLOPS dense

`tcgen05 native`

UMMA unconditional

native kernels

rate-limited, not removed

`150 TOPS dense = FP8 / 30`

integer kind never exposed

`.kind::i8 $\notin$ sm_103a`

FP4 kinds: extended in PTX 8.8

generation skipped for `103a` builds

`GenerateSM100_..._int8_UMMA guarded`

no kernel to dispatch

`"Int8 not supported on SM103"`

raised at first forward pass, after load

`VLLM_DISABLED_KERNELS`

**undeployable by default**

hard error / not implemented

Triton JIT

unmeasured

**executes on tensor cores**

fifth-generation path

supported

rate-limited

unavailable

non-default reroute

Fig. 1: The path of a W8A8 checkpoint through the B300 stack. FP8 traverses all four layers natively. INT8 is rate-limited in silicon (Section II); the terminator marks the ISA layer, where the fifth-generation integer path was never exposed (Section III); CUTLASS then generates no INT8 kernels for `103a` builds (Section IV), and the serving engines have no kernel to dispatch (Section V). The dashed reroute is the non-default Triton JIT path of Section V-A, whose attained behavior is deliberately left unmeasured here. Colors follow the Okabe–Ito palette; every state is also encoded redundantly by line style.

##### Why this is worth a report.

A large public inventory of INT8 W8A8 checkpoints and calibration pipelines [2, 3, 4], and a growing family of phase-aware mixed-precision serving policies [5, 6], implicitly assume that the precision formats they assign have execution paths on the deployment target. On Blackwell Ultra that assumption fails for INT8 in a way that is visible in none of the places practitioners usually look (model cards, serving-engine feature tables, spec-sheet presence), and visible in all of the places they usually do not (ISA target lists, kernel-generator gates, dispatch tables). Independently, to our knowledge no third-party measurement of B300 INT8 throughput exists. B300 has been measured for other quantities [7, 8], and the Blackwell microbenchmark studies we are aware of cover B200, H200, and consumer Blackwell without mentioning B300 [9, 10]. The documentary record below is therefore, to our knowledge, the only public evidence base on this specific question, and it has a shelf life, since any of these code paths may change. Pinning the state of the stack, with timestamps, is the contribution.

## II What the published specifications say

Table I collects NVIDIA’s published per-GPU tensor-core peaks, converted to a single basis: _dense, per GPU, HGX (air-cooled) SKU bin_. Basis discipline matters more than usual here, because the INT8 figures differ by SKU bin and are published in sparse form: the Blackwell Ultra datasheet lists `INT8 Tensor Core = 330 TOPS | 307 TOPS` for the GB300 NVL72 and HGX B300 columns respectively, with the footnote _“Specification in sparse. Dense is ½ sparse spec shown.”_ [11] The Blackwell Architecture Technical Brief states the same quantities directly in dense/sparse pairs [12].

TABLE I: Published per-GPU _dense_ tensor-core peaks (HGX SKU bin held throughout). Sources: NVIDIA H200 product page [13]; NVIDIA Blackwell Architecture Technical Brief, Table 3 [12]; Blackwell Ultra Datasheet [11]. All accessed 2026-08-11.

| GPU      | FP8 dense    | INT8 dense           | FP8:INT8       | FP64 (tensor) |
| -------- | ------------ | -------------------- | -------------- | ------------- |
| H200 SXM | 1,979 TFLOPS | 1,979 TOPS^$\dagger$ | **1:1**        | 67 TFLOPS     |
| HGX B200 | 4.5 PFLOPS   | 4.5 POPS             | **1:1**        | 37 TFLOPS     |
| HGX B300 | 4.5 PFLOPS   | 0.15 POPS (150 TOPS) | $\sim$**30:1** | 1.2 TFLOPS    |

^$\dagger$NVIDIA’s H200 page prints the INT8 row’s unit as “TFLOPS” (sic); the conventional unit for integer operations, used here, is TOPS.

0.1

0.3

1

3

10

H200 SXM

HGX B200

HGX B300

$\sim$30$\times$

1:1 (markers coincide)

1:1

150 TOPS

FP8

INT8

published dense per-GPU tensor-core peak (PFLOPS / POPS, log scale)

Fig. 2: Published dense per-GPU tensor-core peaks (HGX SKU bin; values as in Table I). INT8 markers are open squares and FP8 markers are filled circles, so a 1:1 pair renders as a circle inside a square: FP8 and INT8 coincide on H200 and B200 and separate by $\sim$30$\times$ only on B300.

Three observations from Table I matter for the rest of the report.

**The discontinuity is B200$\to$B300, not Hopper$\to$Blackwell (Figure 2).** H200 is 1:1 (the product page lists FP8 3,958 TFLOPS and INT8 3,958 “TFLOPS” (sic; NVIDIA’s own label on the integer row), both footnoted _“With sparsity.”_ [13]); B200 is also 1:1 (Technical Brief Table 3: `FP8/FP6 Tensor Core Dense/Sparse 4.5/9 petaFLOPS`, `INT8 Tensor Core Dense/Sparse 4.5/9 petaOPS` [12]). The $\sim$30$\times$ cut is specific to Blackwell _Ultra_. Any framing of the form “Blackwell reduced INT8” is therefore wrong on its face; we return to this in Section VII, because at least one published preprint propagates this error.

**FP64 was cut by essentially the same factor in the same product.** Technical Brief Table 3 lists FP64 tensor throughput falling from 37 TFLOPS (B200) to 1.2 TFLOPS (B300) [12], and the CUDA Best Practices instruction-throughput table shows the SIMT-level counterpart (`add.f64`: 64 results/clock/SM at compute capability 10.0, 2 at 10.3) [14]. INT8 and FP64 appear to have been deprioritized together, in favor of the FP4/FP8 inference envelope. This continues a longer integer-format retreat (INT4 tensor-core types were deprecated with Hopper), which industry analysis had already observed extending to Blackwell Ultra’s INT8 [15], and it matches NVIDIA’s own push toward NVFP4 as its flagship low-precision format [16]. Nor was the direction inevitable: a dedicated hardware analysis had argued that INT8 is the more silicon-efficient of the two byte-wide inference formats [17].

**INT8 is rate-limited, not removed.** The CUDA Programming Guide’s Table 33 (“Input Data Types Supported by Tensor Core Acceleration per Compute Capability”) still lists INT8 = _Yes_ at compute capability 10.3, while FP64 is blank there [18]. Some tensor-core integer capability exists on the silicon. The question the rest of this report answers is: _through which instructions, and reachable by which software?_

Two caveats we carry through the report. First, an FP8-to-INT8 ratio compares TFLOPS to TOPS, i.e. a rate ratio between two different operation types rather than a like-for-like FLOP count. Second, these are rounded marketing peaks (the datasheet and the brief disagree slightly, 307 vs. 300 TOPS sparse), so we write $\sim$30$\times$, never 30.3$\times$. We also note, without imputing intent, that NVIDIA’s own Blackwell Ultra architecture blog post carries per-format comparison rows for NVFP4 and FP8 only (no INT8 row, no FP64 row), while the datasheet and the technical brief do publish the INT8 figures [19].

## III The ISA layer: `tcgen05.mma` has no integer kind on `sm_103a`

Blackwell introduces a fifth generation of tensor-core instructions, exposed in PTX as the `tcgen05.*` family; the matrix-multiply instruction `tcgen05.mma` selects its input class via a `.kind` qualifier (`.kind::f16`, `.kind::tf32`, `.kind::f8f6f4`, `.kind::mxf4nvf4`, `.kind::i8`, …) [20]. B300 corresponds to compute capability 10.3, PTX target `sm_103a`. (Footnote 1: The cc-10.3$\leftrightarrow$B300 correspondence is corroborated independently: every B300 offer on a public GPU marketplace API reports `compute_cap 1030` (observed 2026-08-11), and CUTLASS’s only SM103-specific kernel generator is named for Blackwell Ultra’s signature format (Section IV).)

The PTX ISA manual (v9.3) states the supported targets for the integer kind verbatim:

> “Qualifier `.kind::i8` is supported on following architectures: `sm_100a` `sm_101a` (Renamed to `sm_110a` from PTX ISA version 9.0) `sm_110a`” [20]

`sm_103a` is absent. The family-specific support statement carves the integer kind out explicitly: the phrase _“except `.kind::i8`”_ appears four times in the `tcgen05.mma` sections, once per variant (`.mma`, `.mma.sp`, `.mma.ws`, `.mma.ws.sp`; in the `.mma.sp` instance as part of the longer exclusion “except `.kind::i8`/`.kind::mxf4nvf4`/`.kind::mxf4`”) [20]. And the manual’s version-history table provides a controlled contrast _within the same instruction family_ (Table II): in PTX ISA 8.8, NVIDIA extended the FP4 kinds (explicitly for the sparse variant `tcgen05.mma.sp`; for dense `tcgen05.mma` the FP4 kinds reach family targets via the family-wide statement above, whose only carve-out is `.kind::i8`), the `tcgen05.shift` instruction, and a new K=96 shape to `sm_103a`, but did not extend `.kind::i8` anywhere.

TABLE II: PTX ISA version history for `tcgen05` features, from the manual’s release-history table [20], with each row attributed to its instruction variant. PTX 8.8 is the revision that added `sm_103a` support; the integer kind was not extended to it under any variant.

| Feature (instruction: entry)                   | Introduced    | Extended (PTX 8.8) | PTX 9.0   |
| ---------------------------------------------- | ------------- | ------------------ | --------- |
| `tcgen05.mma: base variant`                    | 8.6 `sm_100a` | `sm_100f`          | `sm_110f` |
| `tcgen05.mma: Kind .kind::i8`                  | 8.6 `sm_100a` | —                  | `sm_110a` |
| `tcgen05.mma: K shape value 96`                | —             | **sm_103a**        | —         |
| `tcgen05.mma.sp: .kind::mxf4nvf4, .kind::mxf4` | 8.6 `sm_100a` | **sm_103a**        | `sm_110a` |
| `tcgen05.shift: base variant`                  | 8.6 `sm_100a` | **sm_103a**        | `sm_110a` |

The consequence: **on B300, the fifth-generation tensor-core integer path does not exist at the ISA level.** The only architecturally legal integer tensor-core path on `sm_103a` is the legacy warp-level IMMA family (`mma.sync` with `.s8`/`.u8` operands, e.g. `mma.m16n8k32`), which the manual documents as requiring `sm_80` or higher with no carve-out for `sm_103` that we could find [20], consistent with the Programming Guide’s “INT8 = Yes at cc 10.3” [18]. (Bit-exact _emulation_ of INT8 GEMM on FP4 tensor cores has recently been demonstrated [21]; that is a software scheme above the ISA, not an integer MMA path.) This single fact explains, rather than merely describes, everything the software layers below do: there is no B300 instruction for them to target except the legacy path, on silicon that runs it at $\sim$1/30 the FP8 rate.

## IV The kernel-library layer: CUTLASS skips INT8 for `103a` builds

CUTLASS (at commit `dcf215a`, 2026-08-06) does support fifth-generation integer MMA, _on SM100_. Its Blackwell functionality documentation states that “`tcgen05.mma` instructions support all legacy types (`tfloat32_t`, `half_t`, `bfloat16_t`, `int8_t`, `uint8_t`)” and lists dense and sparse `int8_t` GEMM rows with unit tests (`sm100_tensorop_gemm/s8_s8_void_s32.cu`; a sparse IMMA variant likewise) [22]. SM100 and SM103 must therefore be kept distinct: “Blackwell supports it” is true for B200 and false for B300, and conflating the two produces the error discussed in Section VII.

For B300 targets the kernel generator is explicit. In `python/cutlass_library/generator.py`, `GenerateSM100()` guards INT8 UMMA generation behind the _absence_ of the family targets that include `103a`, while FP8 generation is unconditional:

⬇

`arch_family_cc``=``[’100``f``’,``’101``f``’,``’103``a``’]`

`...`

`if``not``bool``(``set``(``manifest``.``compute_capabilities_feature_set``).``intersection``(``arch_family_cc``)):`

`GenerateSM100_TensorOp_int8_UMMA_gemm``(``manifest``,``cuda_version``)`

`GenerateSM100_TensorOp_fp8_UMMA_gemm``(``manifest``,``cuda_version``)`

The sparse INT8 generator carries the same guard. (When building with CUDA $\geq$ 13, the source rewrites `101f` to `110f` in this list; `103a` is a member either way.) Moreover, the only SM103-specific generator in the entire file is

`GenerateSM103_TensorOp_fp4_ultra_UMMA_gemm_with_block_scaled`

and the count of SM103 generators matching `int8|s8|i8` is zero [22]. NVIDIA’s own kernel library, in other words, implements the ISA reality of Section III: any build that targets B300 gets FP4 and FP8 tensor-core GEMMs, and no INT8 UMMA.

## V The serving layer: vLLM and SGLang

### V-A _vLLM: no Blackwell INT8 GEMM, and a hard error only at the first forward pass_

We audited vLLM [23, 24] at commit `6c95a641` (main, 2026-08-11) and cross-checked every finding against the shipped v0.27.1 release image (digest pinned in Appendix VII).

**Build gates.** vLLM’s CUTLASS-based W8A8 GEMMs are arch-gated in `CMakeLists.txt`. The Hopper source list (`9.0a`) includes INT8 kernels (`scaled_mm_sm90_int8.cu`, `scaled_mm_azp_sm90_int8.cu`); the Blackwell SM100 and SM120 source lists contain FP8 sources only; and the legacy CUTLASS-2.x path is gated to `"7.5;8.0;8.7;8.9+PTX"` (Turing through Ada, excluding `sm_100+`). No INT8 GEMM is compiled for any Blackwell target.

**Dispatch.** The SM100 dispatch file passes a null pointer for the integer case, with a comment saying so:

⬇

`dispatch_scaled_mm``(``c``,``a``,``b``,``a_scales``,``b_scales``,``bias``,`

`vllm``::``cutlass_scaled_mm_sm100_fp8``,`

`nullptr``,``//``int8``not``supported``on``SM100`

`vllm``::``cutlass_scaled_mm_blockwise_sm100_fp8``);`

and the shared dispatch helper turns that null pointer into a hard runtime error: _“Int8 not supported on SM`<`N`>`. Use FP8 quantization instead, or run on older arch (SM `<` 100).”_ We verified that this error string, together with entry points for `sm75`–`sm120`, is present in the compiled extension (`_C_stable_libtorch.abi3.so`) inside the official release image; this is shipped behavior rather than a development-branch artifact. Note the comment’s wording (“not supported on SM100”) describes vLLM’s build configuration, not the hardware or CUTLASS: as Section IV shows, SM100 INT8 UMMA exists upstream; vLLM does not instantiate it, and for SM103 there is nothing to instantiate.

**Failure semantics.** The failure arrives late. The INT8 W8A8 quantization scheme’s Python-side gate, `get_min_capability()`, returns 75 (comment: “turing and up”), and the first-priority kernel’s `can_implement()` returns `(True, None)` unconditionally. A B300 (cc 10.3 $\geq$ 7.5) therefore passes every load-time check: the checkpoint downloads, weights load, and the process dies at the _first forward pass_. For a 405B-class model this means paying for the full download and load before learning the deployment is impossible; we quantify the methodological consequence in Section VI.

**The escape hatch.** vLLM selects INT8 linear kernels from a priority list (the Cutlass, then Triton, then Humming variants of `Int8ScaledMMLinearKernel` on CUDA platforms), and its selector honors an environment variable, `VLLM_DISABLED_KERNELS`, that removes named kernels from consideration. Setting

⬇

`VLLM_DISABLED_KERNELS``=``CutlassInt8ScaledMMLinearKernel`

reroutes INT8 W8A8 to the Triton backend, whose kernels are JIT-compiled for the running architecture rather than AOT-gated; no code patch is required. We functionally verified the mechanism on an `sm_89` (Ada) GPU using the release image: the three configurations (default; Cutlass disabled; Cutlass and Triton disabled) select the three respective backends (vLLM logs an audit line, `Selected <Kernel> for <Scheme>`, at INFO level), and all three produce identical greedy-decoded output on a fixed prompt. Whether the Triton path emits actual IMMA instructions _on `sm_103`_, and at what attained throughput, is the open measurement question this report leaves to the companion study.

**A structural confound for anyone comparing formats.** vLLM’s FP8 kernel priority list for per-tensor/per-channel scaling (`Marlin`, `FlashInfer`, `Cutlass`, two Torch fallbacks, `Humming`) contains _no Triton FP8 backend_; a Triton FP8 kernel exists only in the separate _blockwise_-scaling list (`TritonFp8BlockScaledMMKernel`). On B300, therefore, an INT8-vs-FP8 comparison under matched per-tensor/per-channel recipes is _by construction_ also a Triton-vs-native-backend comparison (Marlin, FlashInfer, or CUTLASS, whichever the selector picks for FP8). A fully backend-matched comparison at matched scale granularity may simply be unavailable; measurement studies must either bound the backend effect (e.g., by measuring the Cutlass-vs-Triton INT8 delta on H200, where both exist) or report B300 INT8 results as path-specific bounds rather than format properties.

### V-B _SGLang: AOT INT8 stops at Hopper; FP8 tuning already covers B200_

SGLang [25, 26] (at commit `b20c375`, 2026-08-11) ships no Blackwell-capable ahead-of-time INT8 GEMM. Its CUTLASS-based INT8 kernel (`int8_gemm_kernel.cu`; full path in Appendix VII) stops at Hopper: the file contains `cutlass::arch` tags `Sm75` ($\times$1) and `Sm80` ($\times$6), a single `cutlass::arch::Sm90` tag (plus ten `Sm90`-prefixed epilogue-type names), and none of `Sm100`/`Sm103`/`Sm120`. The newest architecture-specific dispatch entry points are the `sm90` ones (`cutlass_int8_scaled_mm_sm90`, `sm90_dispatch_*`); `sm75`/`sm80`/`sm89` variants cover older architectures, and nothing above `sm90` exists. On any newer architecture the public entry `int8_scaled_mm` falls through to a generic error,

⬇

`TORCH_CHECK_NOT_IMPLEMENTED``(``false``,``"``No``implemented``int8_scaled_mm``for``current``compute``capability``.");`

without the prescriptive use-FP8 guidance vLLM emits. As with vLLM, an architecture-agnostic Triton JIT kernel does exist (a _blockwise_ INT8 GEMM, `w8a8_block_int8_matmul`); what does not exist is any Blackwell tuning configuration for it, which brings us to the natural control below.

The repository also offers a natural control on maintainer investment: the tuning-configuration files for these Triton kernels are named by device and dtype, and their coverage is asymmetric (Table III). Same repository, same directory, same naming convention:

TABLE III: Device coverage of SGLang’s bundled kernel-tuning configurations, by dtype (commit `b20c375`; directory in Appendix VII) [25].

| Tuning configs | Devices covered                                                   |
| -------------- | ----------------------------------------------------------------- |
| `int8_w8a8`    | A100-SXM4-80GB, A800-SXM4-80GB, H20                               |
| `fp8`          | **B200**, H100_80GB_HBM3, H200, H20, L20Y, L40, MI300X, MI325X, … |

FP8 tuning has been carried forward to Blackwell, while INT8 tuning stopped before Hopper’s flagship parts. No one asserts this pattern anywhere; it falls out of routine maintenance, which is what makes it credible evidence of where the ecosystem’s effort is going.

## VI Consequences for measurement studies

Three methodological consequences follow directly from the audit; we state them as guidance because we expect measurement work (ours included) to follow this report.

**(1) The obvious profiler criterion produces a false negative on `sm_103`.** A natural check for “native INT8” on Blackwell would be to profile the workload and grep kernel names or instruction mixes for the fifth-generation path (`tcgen05`, or `sm103`-specific kernels). Section III shows why this must fail: on `sm_103a` there is no `tcgen05` integer kind for any kernel to use, so _a genuinely native INT8 execution will show none_, and would be misclassified as a fallback. The reliable criterion is the IMMA instruction counter: in Nsight Compute, a nonzero `sm__inst_executed_pipe_tensor_op_imma.sum` (equivalently, IMMA-class SASS in the instruction mix), combined with int8 operand dtypes and the absence of dequantize-to-BF16 kernels between quantized layers. Kernel-name string matching is not a valid criterion on this architecture; instruction-level verification follows established tensor-core microbenchmarking practice [27].

**(2) Late failure makes naive testing expensive; use a small fixture first.** Because vLLM’s INT8 path passes all load-time checks and fails at the first forward pass (Section V-A), the cheap and correct smoke test on any Blackwell rental is a $\sim$1B-parameter INT8 W8A8 checkpoint, e.g. the publicly available `RedHatAI/Llama-3.2-1B-Instruct-quantized.w8a8` (channel-wise symmetric weights, dynamic per-token activations, `lm_head` excluded; produced by the same team and W8A8 recipe evaluated in [28]). It exercises the entire failure path (download, load, first forward pass) at $\sim$1B scale, so the failure, where present, surfaces in minutes rather than after a multi-hundred-gigabyte download at node-hour prices.

**(3) Pin container digests; `:latest` drifts fast enough to change the experiment.** During this audit, the `vllm/vllm-openai:latest` tag moved underneath us within hours, from a digest carrying vLLM 0.23.0 (with _two_ INT8 CUDA backends in the priority list) to one carrying 0.27.1 (with three). Any experiment that does not pin `image@sha256:…` may silently change kernel-selection behavior between runs, or between the two nodes of a two-hardware comparison, where the difference would masquerade as a hardware effect. The digests we audited are listed in Appendix VII.

## VII Discussion

**Availability is a stack property.** The spec sheet says B300 “has” INT8; the Programming Guide agrees; the serving engine’s feature table lists `w8a8_int8`. All are true, and yet the default result of deploying an INT8 W8A8 checkpoint on B300 is a runtime error after a complete model load. The gap opens because actors at four distinct layers (silicon architects, ISA designers, and kernel-library maintainers within NVIDIA, and serving-framework maintainers outside it) each made a locally rational decision given a 30:1 rate disadvantage, and the decisions compose into de facto unavailability. None of these decisions is visible at the level where deployment decisions are usually made. The episode is a small, unusually well-documented instance of the broader pattern in which hardware and software support, rather than intrinsic merit, decide which methods remain viable [29]. In ML systems specifically, a monoculture of a few hyper-optimized kernels has likewise been observed to steer what is explorable at all [30]. We suggest treating _kernel coverage per (format, architecture)_ as a first-class property in capacity planning, alongside the memory and peak-rate arithmetic that roofline-style planning models already capture [31, 32, 33]; SGLang’s tuning-config inventory (Section V-B) shows this can be read directly off maintenance artifacts.

**The guardrail: this is a Blackwell-_Ultra_ property.** Because H200 and B200 are both 1:1, nothing in this report supports a “Hopper$\to$Blackwell” generational narrative, and we caution against one explicitly because the error is already in circulation: a recent preprint arguing for FP8-centric HPC [34] correctly reports the B300 cut ($\sim$165 TOPS INT8 vs. 5 PFLOPS FP8, GB300 bin) but tabulates B200 INT8 as $\sim$155 TOPS, low by roughly 29$\times$ against NVIDIA’s published 4,500 TOPS dense [12] and against measured B200 results ($\approx$3,928 TOPS) [9]. The INT8 asymmetry begins, and so far ends, at Blackwell Ultra. (Rubin-generation claims are outside our scope; the Ozaki-scheme literature observes, from NVIDIA’s published specifications, that INT8 performance is reduced on Blackwell Ultra _and Rubin_, making reliance on INT8 alone insufficient [35]. That assessment is consistent with, but not established by, anything we audit here; the newest installment of that literature already emulates INT8 GEMM bit-exactly on FP4 tensor cores [21].)

**What this means for quantization research and practice.** Phase-aware and mixed-precision serving policies assign different reduced-precision formats to different phases or modules [5, 6]; any such policy implicitly assumes its assigned formats execute on tensor cores wherever they are placed. Consider a policy that assigns INT8 W8A8, the format NVIDIA itself standardized for production inference [36], with roots in integer-arithmetic-only inference [37] and descendants ranging from quantization–system co-designs [38] to deployed INT8 attention kernels whose fast path is IMMA [39]. On B300, by default, that format executes nowhere. More broadly: INT8 and FP8 are byte-identical in storage, so _capacity_ planning transfers across the H200$\to$B300 migration while _compute-path_ planning silently does not. That asymmetry is invisible in any single document we audited; it is visible only in their conjunction.

**What we do not claim.** (i) We report no throughput, latency, or accuracy measurements; in particular we do _not_ claim the $\sim$30:1 spec ratio is attained in practice, in either direction. To our knowledge no third-party B300 INT8 measurement exists (B300 has been measured for other quantities, e.g. BF16 matmul and NVLink throughput under confidential computing [7]; INT8 has not [9]), the absence argues for performing the measurement; it proves nothing by itself. (ii) INT8 is not “removed” from B300: the legacy warp-level IMMA path is architecturally present [20, 18]. (iii) NVIDIA publishes the relevant INT8 figures in its datasheet and technical brief [11, 12]; nothing here supports a concealment narrative. (iv) TensorRT-LLM is absent from our source-level claims; we audited CUTLASS, vLLM, and SGLang only. (v) All repository findings are point-in-time, pinned in Appendix VII; the gaps documented here are the kind that a single merged pull request can change; that is part of why this report exists.

**Outlook.** A companion study, in the microbenchmarking tradition of GPU architecture dissection [40, 41, 9], will measure what this report only delimits: attained INT8 throughput on B300 through the two remaining paths (warp-level IMMA microbenchmarks; the Triton reroute of Section V-A), against H200 and against FP8/NVFP4, where promise-versus-attained FP4 gaps are already documented on B200 [42], under matched quantization recipes.

[Reproducibility: sources, pins, and verification commands]

All URLs accessed 2026-08-11 (UTC) unless noted. The verification scripts, the profiler criterion of Section VI, and the pre-registered protocol of the companion measurement study are public at `https://github.com/luka-krixvon/unequal-tensor-cores`. Items marked _author-local_ (the contents of pulled container images, the `sm_89` functional run, and the marketplace snapshot) are corroborated by pinned public sources where applicable but are not independently re-checkable from public records.

### Official documents

- •

PTX ISA v9.3: `https://docs.nvidia.com/cuda/parallel-thread-execution/index.html`. Key strings: “Qualifier .kind::i8 is supported on following architectures:…” (integer-kind target list, `sm_103a` absent); “except .kind::i8” ($\times$4, one instance embedded in a longer exclusion); the `tcgen05` release-history table rows excerpted in Table II.

- •

Blackwell Architecture Technical Brief (PDF via `https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-architecture-technical-brief`), Table 3, rows labeled _Dense/Sparse_: HGX B300 FP8/FP6 4.5/9 petaFLOPS; INT8 0.15/0.30 petaOPS; FP64 1.2 teraFLOPS; HGX B200 4.5/9 petaFLOPS; 4.5/9 petaOPS; 37 teraFLOPS.

- •

Blackwell Ultra Datasheet (via `https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-ultra-datasheet`), p. 4: INT8 330 / 307 TOPS (GB300 / HGX B300), footnote “Specification in sparse. Dense is ½ sparse spec shown.”

- •

H200 product page: `https://www.nvidia.com/en-us/data-center/h200/` (SXM column; footnote “With sparsity.”; the INT8 row’s unit is printed “TFLOPS”, sic).

- •

CUDA Programming Guide, compute-capability appendix (Table 33): `https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html`.

- •

CUDA Best Practices Guide, arithmetic-instruction throughput (Table 5): `https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/`. (SIMT instructions only; carries no tensor-core rows; do not cite it for matrix rates.)

- •

NVIDIA developer blog, “Inside NVIDIA Blackwell Ultra”: `https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/` (comparison table has NVFP4 and FP8 rows; no INT8 or FP64 rows).

### Repositories and binaries (pinned)

- •

CUTLASS `dcf215a` (2026-08-06): `media/docs/cpp/blackwell_functionality.md` (SM100 int8 rows and unit tests); `python/cutlass_library/generator.py`, `GenerateSM100()` (INT8-UMMA guard on `{100f,101f,103a}`, with `101f` rewritten to `110f` when building with CUDA $\geq$ 13 (`103a` is in the set either way); FP8 unconditional; sole SM103 generator is FP4).

- •

vLLM `6c95a641` (2026-08-11; full hash below): `6c95a641e95c0faa6f3aa802d1fd3cce3f3bc3ce` `CMakeLists.txt` (SM90 int8 sources; SM100/SM120 fp8-only; c2x gate `"7.5;8.0;8.7;8.9+PTX"`); `csrc/libtorch_stable/quantization/w8a8/cutlass/scaled_mm_c3x_sm100.cu` (`nullptr` int8 handler); `csrc/.../c3x/scaled_mm_helper.hpp` (error string); `vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_int8.py` (`get_min_capability()=75`); `vllm/model_executor/kernels/linear/__init__.py` (INT8/FP8 priority lists; `VLLM_DISABLED_KERNELS` handling).

- •

vLLM release image (v0.27.1, torch 2.13.0+cu130; digest public, binary contents _author-local_): `vllm/vllm-openai@sha256: 0a51ea5b4ae2dc5d81890e5173f54203 d2a3ae0cfffe51b8fd2afd4391bfd967` `strings _C_stable_libtorch.abi3.so` contains “Int8 not supported on SM”; entry points present for `sm75`/`sm80`/`sm89`/`sm90`/`sm100`/`sm120` (`cutlass_scaled_mm_sm*`). Earlier the same day, `:latest` resolved to `sha256:6d8429e3…` (v0.23.0, torch 2.11.0+cu130, two INT8 backends); this is the drift noted in Section VI.

- •

SGLang `b20c375` (2026-08-11): `python/sglang/kernels/aot/csrc/gemm/int8_gemm_kernel.cu` (arch-tag census); `python/sglang/kernels/ops/quantization/configs/` (device-named tuning files; `int8_w8a8` vs. `fp8` coverage sets as in Section V-B).

- •

Functional reroute check (_author-local_; no performance claims): `sm_89` GPU, release image above, model `RedHatAI/Llama-3.2-1B-Instruct-quantized.w8a8`; three runs (default / Cutlass disabled / Cutlass+Triton disabled) select Cutlass, Triton, Humming INT8 kernels respectively (log line `Selected <Kernel> for CompressedTensorsW8A8Int8`) and produce identical greedy output. The selection mechanism and log line are independently verifiable in source at the pinned commit.

- •

B300 = cc 10.3 corroboration (_author-local_ marketplace snapshot): all B300 offers on the Vast.ai public bundles API reported `compute_cap 1030` and `gpu_ram 275040` MiB ($\approx$268.6 GiB) on 2026-08-11.

## References

[1] P. Micikevicius, D. Stosic, N. Burgess, M. Cornea, P. Dubey, R. Grisenthwaite, S. Ha, A. Heinecke, P. Judd, J. Kamalu, N. Mellempudi, S. Oberman, M. Shoeybi, M. Siu, and H. Wu (2022) FP8 formats for deep learning. arXiv preprint arXiv:2209.05433.
[2] T. Dettmers, M. Lewis, Y. Belkada, and L. Zettlemoyer (2022) LLM.int8(): 8-bit matrix multiplication for transformers at scale. In Advances in Neural Information Processing Systems 35 (NeurIPS), Note: Proceedings title reads “GPT3.int8()”; renamed to LLM.int8() in the arXiv version (arXiv:2208.07339)
[3] G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth, and S. Han (2023) SmoothQuant: accurate and efficient post-training quantization for large language models. In Proc. 40th International Conference on Machine Learning (ICML), PMLR, Vol. 202, pp. 38087–38099.
[4] Z. Yao, R. Yazdani Aminabadi, M. Zhang, X. Wu, C. Li, and Y. He (2022) ZeroQuant: efficient and affordable post-training quantization for large-scale transformers. In Advances in Neural Information Processing Systems 35 (NeurIPS),
[5] H. (. Chen, F. Tan, A. Kouris, R. Lee, H. Fan, and S. Venieris (2025) Progressive mixed-precision decoding for efficient LLM inference. In International Conference on Learning Representations (ICLR),
[6] Z. Wei, Y. Wang, J. Yen, M. Xia, and Z. Qi (2026) HBM is not all you need: efficient disaggregated LLM serving across memory-heterogeneous accelerators. arXiv preprint arXiv:2606.29986.
[7] H. Yin and K. Wang (2026) The serialized bridge: understanding and recovering LLM serving performance under Blackwell GPU confidential computing. arXiv preprint arXiv:2606.23969.
[8] S. H. Kim, U. J. Jeon, S. H. Kim, and M. T. Hwang (2026) Operating multi-node full fine-tuning on NVIDIA B300: a field report on telemetry-based triage, negative results, and operational hardening. arXiv preprint arXiv:2608.05944.
[9] A. Jarmusch and S. Chandrasekaran (2026) Microbenchmarking NVIDIA’s blackwell architecture: an in-depth architectural analysis. In Proc. 2026 IEEE International Parallel and Distributed Processing Symposium (IPDPS), pp. 1026–1036. External Links:
[10] A. Jarmusch, N. Graddon, and S. Chandrasekaran (2025) Dissecting the NVIDIA Blackwell architecture with microbenchmarks. arXiv preprint arXiv:2507.10789. Note: A two-page short version, titled “Dissecting the NVIDIA RTX Blackwell Architecture with Microbenchmarks,” appeared at IEEE HiPCW 2025, doi 10.1109/HiPCW66559.2025.00109
[11] NVIDIA Corporation (2025) NVIDIA Blackwell Ultra datasheet. Note: `https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-ultra-datasheet`Accessed 2026-08-11
[12] NVIDIA Corporation (2025) NVIDIA Blackwell architecture technical brief. Note: `https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-architecture-technical-brief`Accessed 2026-08-11
[13] NVIDIA Corporation (2026) NVIDIA H200 Tensor Core GPU. Note: `https://www.nvidia.com/en-us/data-center/h200/`Accessed 2026-08-11
[14] NVIDIA Corporation (2026) CUDA C++ best practices guide: arithmetic instructions. Note: `https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/`Accessed 2026-08-11
[15] D. Patel and K. Chen (2025) NVIDIA tensor core evolution: from Volta to Blackwell. Note: SemiAnalysis, `https://newsletter.semianalysis.com/p/nvidia-tensor-core-evolution-from-volta-to-blackwell`Published 2025-06-23. Accessed 2026-08-12
[16] NVIDIA (2025) Pretraining large language models with NVFP4. arXiv preprint arXiv:2509.25149.
[17] M. van Baalen, A. Kuzmin, S. S. Nair, Y. Ren, E. Mahurin, C. Patel, S. Subramanian, S. Lee, M. Nagel, J. Soriaga, and T. Blankevoort (2023) FP8 versus INT8 for efficient deep learning inference. arXiv preprint arXiv:2303.17951.
[18] NVIDIA Corporation (2026) CUDA C++ programming guide: compute capabilities. Note: `https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html`Accessed 2026-08-11
[19] NVIDIA Corporation (2025) Inside NVIDIA Blackwell Ultra: the chip powering the AI factory era. Note: `https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/`NVIDIA Developer Blog. Accessed 2026-08-11
[20] NVIDIA Corporation (2026) Parallel thread execution ISA version 9.3. Note: `https://docs.nvidia.com/cuda/parallel-thread-execution/index.html`Accessed 2026-08-11
[21] S. Hayashi, D. Mukunoki, T. Hoshino, and T. Katagiri (2026) DGEMM with Ozaki scheme I/II on FP4 tensor cores: a base-13 E2M1 limb representation. arXiv preprint arXiv:2608.06812.
[22] NVIDIA Corporation (2026) CUTLASS: CUDA templates for linear algebra subroutines. Note: `https://github.com/NVIDIA/cutlass`Commit `dcf215a`, 2026-08-06. Accessed 2026-08-11
[23] vLLM Project (2026) vLLM: a high-throughput and memory-efficient inference engine for LLMs. Note: `https://github.com/vllm-project/vllm`Commit `6c95a641`, 2026-08-11; release image v0.27.1, digest `sha256:0a51ea5b…`. Accessed 2026-08-11
[24] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica (2023) Efficient memory management for large language model serving with PagedAttention. In Proc. 29th ACM Symposium on Operating Systems Principles (SOSP), pp. 611–626. External Links:
[25] SGLang Project (2026) SGLang: a fast serving framework for large language models. Note: `https://github.com/sgl-project/sglang`Commit `b20c375`, 2026-08-11. Accessed 2026-08-11
[26] L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng (2024) SGLang: efficient execution of structured language model programs. In Advances in Neural Information Processing Systems 37 (NeurIPS),
[27] W. Sun, A. Li, T. Geng, S. Stuijk, and H. Corporaal (2023) Dissecting tensor cores via microbenchmarks: latency, throughput and numeric behaviors. IEEE Transactions on Parallel and Distributed Systems 34 (1), pp. 246–261. External Links:
[28] E. Kurtic, A. N. Marques, S. Pandit, M. Kurtz, and D. Alistarh (2025) “Give me BF16 or give me death”? accuracy-performance trade-offs in LLM quantization. In Proc. 63rd Annual Meeting of the Association for Computational Linguistics (ACL), Volume 1: Long Papers, pp. 26872–26886.
[29] S. Hooker (2021) The hardware lottery. Communications of the ACM 64 (12), pp. 58–65. External Links:
[30] P. Barham and M. Isard (2019) Machine learning systems are stuck in a rut. In Proceedings of the Workshop on Hot Topics in Operating Systems (HotOS),
[31] S. Williams, A. Waterman, and D. Patterson (2009) Roofline: an insightful visual performance model for multicore architectures. Communications of the ACM 52 (4), pp. 65–76.
[32] Z. Yuan, Y. Shang, Y. Zhou, Z. Dong, Z. Zhou, C. Xue, B. Wu, Z. Li, Q. Gu, Y. J. Lee, Y. Yan, B. Chen, G. Sun, and K. Keutzer (2024) LLM inference unveiled: survey and roofline model insights. arXiv preprint arXiv:2402.16363.
[33] A. Bambhaniya, R. Raj, G. Jeong, S. Kundu, S. Srinivasan, S. Subramanian, M. Elavazhagan, M. Kumar, and T. Krishna (2024) Demystifying AI platform design for distributed inference of next-generation LLM models. arXiv preprint arXiv:2406.01698.
[34] S. Matsuoka (2026) FP8 is all you need (Part 1): debunking hardware FP64 as the HPC holy grail. arXiv preprint arXiv:2606.06510. Note: Version v3 (whose title appends “(June 13th version)”); the tables discussed in Section 7 are cited from v3
[35] Y. Uchino, K. Ozaki, and T. Imamura (2026) Double-precision matrix multiplication emulation via Ozaki-II scheme with FP8 quantization. arXiv preprint arXiv:2603.10634.
[36] H. Wu, P. Judd, X. Zhang, M. Isaev, and P. Micikevicius (2020) Integer quantization for deep learning inference: principles and empirical evaluation. arXiv preprint arXiv:2004.09602.
[37] B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. G. Howard, H. Adam, and D. Kalenichenko (2018) Quantization and training of neural networks for efficient integer-arithmetic-only inference. In Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 2704–2713. External Links:
[38] Y. Lin, H. Tang, S. Yang, Z. Zhang, G. Xiao, C. Gan, and S. Han (2025) QServe: W4A8KV4 quantization and system co-design for efficient LLM serving. In Proc. Machine Learning and Systems 7 (MLSys),
[39] J. Zhang, J. Wei, P. Zhang, J. Zhu, and J. Chen (2025) SageAttention: accurate 8-bit attention for plug-and-play inference acceleration. In Proc. International Conference on Learning Representations (ICLR),
[40] Z. Jia, M. Maggioni, B. Staiger, and D. P. Scarpazza (2018) Dissecting the NVIDIA Volta GPU architecture via microbenchmarking. arXiv preprint arXiv:1804.06826.
[41] W. Luo, R. Fan, Z. Li, D. Du, Q. Wang, and X. Chu (2024) Benchmarking and dissecting the NVIDIA hopper GPU architecture. In Proc. 2024 IEEE International Parallel and Distributed Processing Symposium (IPDPS), pp. 656–667. External Links:
[42] V. Egiazarian, R. L. Castro, D. Kuznedelev, A. Panferov, E. Kurtic, S. Pandit, A. Marques, M. Kurtz, S. Ashkboos, T. Hoefler, and D. Alistarh (2026) Bridging the gap between promise and performance for microscaling FP4 quantization. In Proc. International Conference on Learning Representations (ICLR),
