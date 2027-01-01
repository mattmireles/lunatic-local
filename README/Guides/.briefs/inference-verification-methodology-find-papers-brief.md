# Inference verification and evaluation methodology — Research Brief

**Kind:** find-papers
**Date:** 2027-01-01
**Status:** Launched
**Destination:** `README/Papers/`
**Brief file:** `README/Guides/.briefs/inference-verification-methodology-find-papers-brief.md`

## Topic

Testing, verification and measurement methodology for GPU LLM inference kernels, serving schedulers, model-file parsers and reproducible release artifacts

## Context

The target repository (`lunatic-local`) is a Rust/CUDA/Metal/Vulkan LLM inference server. Its local paper corpus (`README/Papers/`, 300 full-text transcriptions) is heavily weighted toward inference performance, prefix caching, speculative decoding, low-bit kernels and hybrid attention. The corpus has almost no papers on _how to test and verify_ inference systems: numerical/kernel correctness harnesses, planted negative controls, fake-target conformance testing of schedulers/decoders, reproducible benchmark receipts, parser fuzzing for model containers, atomic checkpoint publication, or offline artifact/resource-limit gates for shipped GPU binaries.

Ground truth from the codebase that external researchers cannot see:

- Inference engines: Metal 4 / Metal 3 on Apple Silicon, native CUDA (`sm_86`/`sm_89`/`sm_120a`/`sm_121a`), Linux Vulkan (AMD RDNA 3/3.5, Intel Arc Xe2/Xe3), AVX2/AVX-512 CPU; speculative decoding (MTP, DFlash-2, Weaver trees, `BurstEdit`/prompt lookup), prefix caches, multi-slot batched decode, GGUF + HF NVFP4 loaders.
- Existing verification practice: ad-hoc cosine/max-abs comparators against CPU references (some NaN-blind), unit/integration tests, Python benchmark harnesses launching `lunatic-local serve`, `cuobjdump` not yet gated in CI, macOS offline MSL compilation in CI, release packaging scripts checking `minos`/`GLIBC` and dynamic linkage.
- Hardware constraints of interest: single-stream/batch-1 memory-bandwidth ceilings, unified memory on Apple Silicon and NVIDIA DGX Spark GB10, 24 GB discrete GPUs, multi-GPU PCIe/RDMA `TP=2`.

These are context facts; request papers that generalize, establish invariants, or counterexample these practices.

### Corpus gaps

- No local paper on kernel-level numerical contract testing (NaN/Inf propagation, fp32 accumulation proofs, tiling edge-shape sweeps, offline register/SMEM/launch-limit verification, planted faulty controls).
- No local paper on host-side conformance/state-machine testing of speculative decoding or serving schedulers via deterministic fake targets or without GPU hardware.
- Very little on benchmark measurement methodology for LLM systems: run-to-run variance, controls/ablations, hardware manifests, reproducible receipts, artifact evaluation.
- No local paper on fuzzing/bounds-checking ML model container formats (GGUF/protobuf/safetensors) or atomic/crash-safe file publication for serving snapshots.
- No local paper on GPU binary resource-limit verification or cross-platform deployment compatibility gates.

### Existing papers

All locally transcribed papers (complete unless marked). Seed discovery with these IDs so new results are not duplicates.

- arXiv:2610.13778
- arXiv:2211.17192
- arXiv:2605.30571
- arXiv:2411.19379
- arXiv:2503.18292
- arXiv:2611.36893
- arXiv:2606.20537
- arXiv:2608.30386
- arXiv:2605.05219
- arXiv:2612.43779
- arXiv:2609.15021
- arXiv:2408.15237
- arXiv:2502.10424
- arXiv:2508.08531
- arXiv:2610.15570
- arXiv:2410.18234
- arXiv:2612.44440
- arXiv:2606.13233
- arXiv:2604.02556
- 10.21203/rs.3.rs-12228872/v1
- arXiv:2608.24411
- arXiv:2512.17970
- arXiv:2605.05699
- arXiv:2611.29915
- arXiv:2610.09212
- arXiv:2611.09722
- arXiv:2610.38210
- arXiv:2611.30027
- arXiv:2609.23900
- arXiv:2311.16442
- arXiv:2610.34440
- arXiv:2612.17776
- arXiv:2611.40264
- arXiv:2611.20565
- arXiv:2610.15755
- arXiv:2511.15898
- arXiv:2612.25280
- arXiv:2607.17283
- arXiv:2608.04974
- arXiv:2610.00432
- arXiv:2612.20134
- arXiv:2608.20961
- arXiv:2310.15141
- arXiv:2509.01229
- arXiv:2408.06003
- arXiv:2611.08133
- arXiv:2612.32186
- arXiv:2609.24197
- arXiv:2604.16368
- arXiv:2612.30710
- arXiv:2612.14411
- arXiv:2610.31479
- arXiv:2612.31275
- arXiv:2608.01651
- arXiv:2502.18779
- arXiv:2508.06753
- arXiv:2604.15039
- arXiv:2605.06046
- arXiv:2609.14864
- arXiv:2610.41508
- arXiv:2612.11575
- arXiv:2609.21858
- arXiv:2402.05099
- arXiv:2206.09557
- arXiv:2611.16714
- arXiv:2609.19169
- arXiv:2610.20503
- arXiv:2608.08730
- arXiv:2402.15220
- arXiv:2405.04532
- arXiv:2411.05289
- arXiv:2612.10955
- arXiv:2402.14808
- arXiv:2607.19438
- arXiv:2506.05632
- arXiv:2602.11506
- arXiv:2308.16369
- arXiv:2401.08671
- arXiv:2611.32269
- arXiv:2610.35309
- arXiv:2408.07978
- arXiv:2611.39994
- arXiv:2609.07883
- arXiv:2607.06763
- arXiv:2403.10444
- arXiv:2607.01299
- arXiv:2611.39543
- arXiv:2512.09277
- arXiv:2611.23835
- arXiv:2605.04543
- arXiv:2602.16961
- arXiv:2610.18143
- arXiv:2312.07104
- arXiv:2609.36222
- arXiv:2611.10469
- arXiv:2604.25925
- arXiv:2611.20289
- arXiv:2404.15778
- arXiv:2607.14647
- arXiv:2603.15854
- arXiv:2612.04377
- arXiv:2510.08055
- arXiv:2610.39761
- arXiv:2608.10362
- Speculative Sampling via Exponential Races (ACL Anthology 2025.findings-acl.936v2)
- arXiv:2602.06072
- arXiv:2607.26627
- arXiv:2608.11231
- arXiv:2505.23219
- arXiv:2612.01605
- arXiv:2609.02652
- arXiv:2601.05724
- arXiv:2606.30265
- arXiv:2503.02236
- arXiv:2610.33719
- arXiv:2603.03251
- arXiv:2610.07822
- arXiv:2612.03651
- arXiv:2411.03786
- arXiv:2609.21827
- arXiv:2611.38968
- arXiv:2401.14112
- arXiv:2604.09557
- arXiv:2609.15504
- arXiv:2608.24004
- arXiv:2606.08761
- arXiv:2607.19510
- arXiv:2612.30793
- arXiv:2401.10774
- arXiv:2406.17565
- arXiv:2612.23679
- arXiv:2404.00242
- arXiv:2408.11743
- arXiv:2310.18813
- arXiv:2612.11878
- arXiv:2609.04244
- arXiv:2610.24993
- arXiv:2512.16273
- arXiv:2602.01518
- arXiv:2401.15077
- arXiv:2612.40521
- arXiv:2403.19708
- arXiv:2403.02310
- arXiv:2407.10960
- arXiv:2609.15030
- arXiv:2607.08993
- arXiv:2612.19167
- arXiv:2601.17768
- arXiv:2612.41668
- arXiv:2406.16858
- arXiv:2609.38386
- arXiv:2401.09670
- arXiv:2402.10076
- arXiv:2606.12765
- arXiv:2607.20475
- arXiv:2607.16673
- arXiv:2608.14376
- arXiv:2305.09781
- arXiv:2503.01840
- arXiv:2611.18392
- arXiv:2311.18677
- arXiv:2306.07629
- 10.1145/3838684.3846866
- arXiv:2506.09501
- arXiv:2611.27554
- arXiv:2511.17826
- arXiv:2402.02057
- arXiv:2402.01528
- arXiv:2412.03594
- arXiv:2402.04396
- arXiv:2610.11750
- arXiv:2605.01106
- arXiv:2611.04042
- arXiv:2311.08252
- arXiv:2607.22785
- arXiv:2501.01005
- arXiv:2502.15197
- arXiv:2406.11235
- arXiv:2505.14969
- arXiv:2611.38572
- arXiv:2611.26153
- arXiv:2609.17475
- arXiv:2505.17694
- arXiv:2412.01447
- arXiv:2401.06118
- arXiv:2512.22420
- arXiv:2611.23228
- arXiv:2610.26660
- arXiv:2407.00023
- arXiv:2402.12374
- arXiv:2612.45276
- arXiv:2612.06332
- arXiv:2409.17066
- arXiv:2611.06084
- arXiv:2602.16994
- arXiv:2502.04677
- arXiv:2612.38234
- arXiv:2608.30310
- arXiv:2511.20340
- arXiv:2611.04055
- arXiv:2609.24698
- arXiv:2401.11181
- arXiv:2609.33477
- arXiv:2611.05611
- arXiv:2612.31105
- arXiv:2607.24653
- arXiv:2410.03804
- arXiv:2609.33051
- arXiv:2611.26020
- arXiv:2612.14885
- arXiv:2302.01318
- arXiv:2402.10517
- arXiv:2612.13790
- arXiv:2611.00117
- arXiv:2607.21535
- arXiv:2610.38981
- arXiv:2607.11368
- arXiv:2605.15051
- arXiv:2612.07603
- arXiv:2403.08845
- arXiv:2511.02237
- arXiv:2402.14160
- arXiv:2611.14246
- arXiv:2611.00486
- arXiv:2505.22179
- arXiv:2510.22876
- arXiv:2612.44947
- arXiv:2607.00501
- arXiv:2511.22333
- arXiv:2612.27979
- arXiv:2611.35587
- arXiv:2604.20503
- arXiv:2509.19873
- arXiv:2403.09919
- arXiv:1903.06059
- arXiv:2612.04869
- arXiv:2604.25080
- arXiv:2505.12398
- arXiv:2505.21594
- arXiv:2411.05894
- arXiv:2210.17323
- arXiv:2304.04487
- arXiv:2411.04975
- arXiv:2612.44169
- arXiv:2612.38485
- arXiv:2403.12844
- arXiv:2406.14066
- arXiv:2310.19102
- arXiv:2608.02989
- arXiv:2408.11049
- arXiv:2610.14754
- arXiv:2406.02532
- Speculative Decoding: Performance or Illusion? (MLSys 2026 proceedings)
- arXiv:2602.07265
- arXiv:2605.11186
- arXiv:2604.26469
- arXiv:2605.00342
- arXiv:2506.02780
- arXiv:2612.22935
- arXiv:2610.40287
- arXiv:2609.22098
- arXiv:2608.15939
- arXiv:2610.36564
- arXiv:2306.00978
- arXiv:2512.06443
- arXiv:2611.04794
- arXiv:2511.04477
- arXiv:2612.32635
- arXiv:2607.12422
- arXiv:2611.14545
- arXiv:2601.16536
- arXiv:2511.11248
- arXiv:2506.20675
- arXiv:2610.33076
- arXiv:2605.24144
- arXiv:2411.16158
- arXiv:2602.16052
- arXiv:2612.05048
- arXiv:2605.19049
- arXiv:2609.35188
- arXiv:2611.28349
- arXiv:2606.01813
- arXiv:2612.46042
- arXiv:2612.25785
- arXiv:2508.01989
- arXiv:2612.26162
- arXiv:2608.15533
- arXiv:2507.06608
- arXiv:2611.26619
- arXiv:2509.24328
- arXiv:2609.04748
- arXiv:2607.28495
- arXiv:2611.02082
- arXiv:2612.10091
- arXiv:2605.12471
- arXiv:2612.05716
- arXiv:2611.18459
- arXiv:2612.43476
- arXiv:2612.42290
- arXiv:2608.27763

## Primary research goal

Return every directly relevant original research paper, without a count cap, in discovery order for full-text ingestion. Include primary methodological papers, empirical studies of correctness/testing/measurement failures in ML systems, and papers that establish or falsify verification invariants for GPU kernels, inference servers, model-file parsers or reproducible benchmarking. For each work provide the exact title, authors, publication date, venue or preprint status, DOI and normalized arXiv ID with source version when applicable, faithful original abstract, canonical landing page, direct full-text PDF and HTML links where available, and a concise relevance statement pointing to the specific method or result. Distinguish unavailable full text from a missing HTML version. Collapse publication and preprint records for the same work.

## Questions

- Which papers define or evaluate correctness contracts/tests for GPU or accelerator kernels, including non-finite propagation, floating-point accumulation precision, tiling/edge-shape sweeps, repeatability/determinism, race detection, or offline resource-limit verification?
- Which papers test inference serving schedulers, speculative decoding, prefix caches or concurrent request state machines with deterministic fake targets, model checking, mutation testing, fault injection or other CPU-only oracles?
- Which papers measure and improve benchmark methodology for ML/LLM inference: controls and ablations, variance/confidence, hardware and software manifests, reproducible receipts, artifact evaluation, or pitfalls in reported speedups?
- Which papers study parsing safety, fuzzing, bounds validation or memory-safety defects in ML model container formats (GGUF, ONNX, safetensors, protobuf) and inference loaders?
- Which papers address crash-consistent/atomic checkpoint or snapshot publication, concurrent writers, or state serialization correctness for long-running model-serving systems?
- Which papers evaluate GPU binary resource usage (registers, shared memory, occupancy, launch limits) statically or at build time, or deployment compatibility/portability gates across GPU generations?

## Source priorities

Prefer peer-reviewed systems, software-engineering, programming-languages and architecture venues (OSDI, SOSP, NSDI, MLSys, ASPLOS, ISCA, ICSE, FSE, ASE, PLDI, OOPSLA, ATC, EuroSys) plus arXiv/artifact-evaluated preprints with accessible full text. Search citations both directions. Treat named leads as unverified starting points, not a whitelist. Include older foundational testing/verification papers where the method is directly applicable.

## Avoid or treat skeptically

Exclude vendor marketing, blog posts, generic LLM capability benchmarks without a verification or measurement-methodology contribution, training-only correctness papers, pure architecture releases without testing/verification content, and surveys with no primary method or evidence. A matching title is not evidence. Never invent a citation, abstract, or unavailable link.

## Launch

- `--brief`: this file
- `--questions-file`: `README/Guides/.briefs/inference-verification-methodology-find-papers-questions.txt`
- `--target-repo`: `lunatic-local`
- `--target-paper-directory`: `README/Papers`

## Do not ask

Do not write a literature review, a roadmap or a decision about what this repository should ship.

## Local appendix

**Run:** `5d7d402c-93da-4b7a-bc75-6dec7e826b70` on `m2-studio`, engine run `d59b55fa-c838-404d-9c0f-69b138071cbb`.
**Outcome:** `complete` (`engineExit: 0`, `exaStatus: ok`, `ttfpS: 48.163`, `totalWallS: 1845.657`). Spend attributable to this run was not reported by the status endpoint.
**Artifact:** streamed live via `papers-since`/`artifact-range`; no separate fetched `paper-candidates.md` was kept. Per-paper ledger: `README/Papers/.stream-ingest-5d7d402c-93da-4b7a-bc75-6dec7e826b70.json`.
**Counts:** `ingested: 277` (253 new full texts plus 24 matches to existing corpus papers), `htmlPassed: 217`, `pdfPassed: 60`, `unresolved: 123`, `tier2: 2180`, `superseded: 3` (late DOI/venue links applied to existing rows without new files), `linksAdded: 2326` reciprocal paper citations.
**Ingested:** [paper index](../../Papers/README.md) (`## Verification and evaluation methodology`) and the 253 new files under `README/Papers/`; every source edition, DOI and arXiv version is recorded in each file's metadata and in the index table. Unresolved candidates (123) are listed with their gate/section errors in [ingest-unresolved.json](../../Papers/ingest-unresolved.json); dominant causes are PDF gate failures (19), PDF decimal cross-check mismatches (15), truncated PDF endings (10), LaTeXML HTML errors (7) and dropped/corrupted display equations (13 combined). PDFs stay local under Git-ignored `README/Papers/pdfs/`.

Representative additions: [Kernel Contracts](../../Papers/2026-veit-kernel-contracts-specification-language-ml-kernel.md), [Revolta multi-ISA kernel verification](../../Papers/2026-costa-revolta-multi-isa-framework-verifying-machine.md), [Testing GPU Numerics](../../Papers/2024-zahid-testing-gpu-numerics-finding-numerical-differences.md), [M2K](../../Papers/2026-he-m2k-making-model-kernel-interface-explicit.md), [pytest-gpu-proof](../../Papers/2026-plancher-pytest-gpu-proof-enabling-cloud-cpu.md), [GPU-Fuzz](../../Papers/2026-li-gpu-fuzz-finding-memory-errors-deep.md), [Meta-Metrics and Best Practices for System-Level Inference Benchmarking](../../Papers/2025-salaria-meta-metrics-best-practices-system-level.md), [Etalon](../../Papers/2024-agrawal-etalon-holistic-performance-evaluation-framework-llm.md), [The Correctness Illusion in LLM-Generated GPU Kernels](../../Papers/2026-sarkar-correctness-illusion-llm-generated-gpu-kernels.md), [KernelArmor](../../Papers/2026-chatterjee-kernelarmor-end-end-agentic-system-establishing.md) and [MAGS](../../Papers/2026-wu-mags-multi-agent-auto-formalization-guarantees.md). Each new paper links back to this brief and to [Plan 002](../../Plans/002-verification-pipeline-and-ergonomics-plan.md).
