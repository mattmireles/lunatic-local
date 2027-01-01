# NVMe/SSD streaming and expert offloading for local LLM inference — Research Brief

**Kind:** create-guide  
**Date:** 2026-12-31  
**Status:** Draft  
**Destination:** `README/Guides/inference/ssd-moe-streaming-guide.md`  
**Brief file:** `README/Guides/.briefs/ssd-moe-streaming-create-guide-brief.md`

## Topic

How local LLM engines stream MoE experts and other weights from NVMe/SSD when RAM or unified memory is smaller than the checkpoint, what limits throughput and latency, and how to measure and debug it on Apple Silicon and unified-memory laptops.

## Context

Lunatic already implements NVMe MoE expert streaming (`--moe-stream auto|on|off`, `--moe-cache-mb`, `--moe-cache-bias`) with `.moe.qsc` bundles, `.moe.prof` routing profiles, `F_NOCACHE`/`pread` or `O_DIRECT`, host-PLE demand paging, and optional speculative decoding. Known local measurements, not independent ground truth: Apple M4 16 GiB (`11.84 GiB` Metal working set) streams Qwen3.6-35B-A3B UD-IQ4_XS (16.51 GiB) at 16.0–27.3 tok/s with ~85% expert hit rate and 0 swapouts; 1× RTX 5060 Ti 16 GB streams Qwen4-35B-A3B UD-IQ4_XS at 101.9 E2E tok/s warm with an 81 ms TTFT and 12.2 GiB pool; Radeon 890M 10 GiB scope streams Qwen4 UD-IQ4_XS at 16.3–22.5 tok/s. The owner asks whether a 16 GiB M1 can stream the exact Qwen4-35B-A3B UD-IQ4_XS + IQ4_NL PLE checkpoint (20.56 GiB trunk + 11.52 GiB PLE) from SSD, and wants a practitioner guide and papers on this mechanism.

External knowledge sought: published measurements and primary documentation for SSD/NVMe or host-memory expert offloading in local LLM engines; bytes per token and active-expert math; sequential vs random read behavior; prefetch, lookahead, cache sizing and routing-profile hit rates; `O_DIRECT`/`F_NOCACHE`/`pread` vs mmap; macOS unified buffer cache, compressor and Metal wiring pitfalls; interaction with speculative decoding/MTP/DFlash and prefix caches; negative controls and cases where SSD streaming is slower than resident or than a smaller quantization.

## Primary research goal

Produce a text-only implementation and debugging field guide with reproducible measurement recipes and worked I/O/latency accounting. Distinguish documented mechanisms and controlled measurements from heuristics. Cite exact sources, versions, devices, checkpoints, shapes and negative results. No charts or generated visualizations.

## Questions

- Which measured systems stream LLM/MoE weights or experts from NVMe/SSD on Apple Silicon, unified-memory laptops or consumer GPUs, and what throughput, TTFT, hit rate and I/O amplification did they report?
- How do prefetch/lookahead, cache policies, routing profiles and speculative decoding interact with expert streaming, and what negative controls show when they hurt?
- What do primary macOS/Metal and storage documentation say about `mmap` vs `pread`/`O_DIRECT`/`F_NOCACHE`, UBC/compressor memory, wired unified memory, and safe demand paging?
- How should a practitioner estimate fit, bytes per output token and break-even threshold for a 16 GiB M1 versus resident/other quantizations, and what tests prove a streaming result is not an OS-cache artifact?

## Source priorities

Primary papers, official platform/storage documentation, and measured engine receipts; prefer Apple Silicon and NVMe measurements; exclude marketing pages, generic blog advice and unmeasured projections. Keep existing Lunatic recipes/notes as local cross-links for ingestion, not as external evidence.
