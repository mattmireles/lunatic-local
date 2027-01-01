# SSD/NVMe streaming and offloading for local LLM and MoE inference — Find Papers Brief

**Kind:** find-papers  
**Date:** 2026-12-31  
**Status:** Draft

## Topic

SSD/NVMe streaming and host-memory offloading for local LLM and MoE inference: measured throughput, latency, prefetch, caching, routing profiles, storage/mmap pitfalls, and negative controls on Apple Silicon and unified-memory laptops.

## Context

Lunatic implements NVMe MoE expert streaming (`.moe.qsc` + `.moe.prof`, `--moe-stream auto|on`, `--moe-cache-mb`, `F_NOCACHE`/`pread` or `O_DIRECT`, host-PLE demand paging, `--moe-cache-bias`). Local measurements on M4 16 GiB stream Qwen3.6-35B-A3B UD-IQ4_XS at ~16–27 tok/s with ~85% hit rate and zero swapouts; RTX 5060 Ti 16 GB streams Qwen4 UD-IQ4_XS at 101.9 E2E tok/s; Radeon 890M streams Qwen4 at 16–22 tok/s. The owner wants external papers and measured mechanisms to guide a 16 GiB M1 test of the exact Qwen4-35B-A3B UD-IQ4_XS + IQ4_NL PLE checkpoint and a field guide.

Request every directly relevant paper with a faithful abstract and a verified open full-text link where available. Focus on SSD/Flash offloading, MoE expert caching/prefetch/lookahead, host-memory offloading, unified-memory Apple Silicon, storage access patterns, speculative decoding with offloading, and failure/negative controls. Exclude pure cloud cluster scheduling and training-only papers unless they directly illuminate local streaming.

## Existing papers

- arXiv:2610.36564v3
- arXiv:2611.04794v2
- arXiv:2612.14885v1
- arXiv:2510.08055v2
- arXiv:2311.16442v4
- arXiv:2609.19169v1
- arXiv:2611.10469v1

## Questions

- Which papers report measured NVMe/SSD streaming or offloading for local MoE/LLM inference, with throughput, latency, hit rate and I/O amplification?
- Which papers establish or falsify prefetch/lookahead, cache sizing, routing-profile or speculative-decoding benefits under real storage bandwidth?
- Which papers cover Apple Silicon unified memory, `mmap`/`pread`/`O_DIRECT`, UBC/compressor effects, or safe demand paging for model weights?
- Which negative controls and break-even models should a practitioner measure before claiming an SSD-streaming win on a 16 GiB M1?

## Source priorities

arXiv/peer-reviewed systems papers with open full text and measured results; prefer Apple Silicon/Metal, consumer laptops, MoE and NVMe; exclude marketing posts and unmeasured projections.
