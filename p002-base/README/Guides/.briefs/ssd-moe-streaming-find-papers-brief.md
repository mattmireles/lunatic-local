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

---

## Local appendix

### 2026-12-31 — run `de638da2-bedc-4aaa-90c6-e822b674fad1` (m2-studio, `lunatic-local-herbs-strawberry`)

- **Result:** `complete`, engine run `ffa0d2d9-cc63-4e14-839c-dc23da7eef9b`, 0 rounds, 0 revisions, `totalWallS` 1167. **Ingested 0** (`tier1_verified` 0, Tier 2 0, unresolved 0, superseded 0), `ttfpS` null, `exaStatus` null.
- **What was found:** the sealed `paper-candidates.md` (SHA-256 `fd9059f86a208c7895bccf8346bca5b0a9413bfb1b806598889ae3d84731f954`, 2.0 MB, fetched with `borg research fetch`) lists 912 candidates with abstracts and arXiv landing and PDF links, HTML marked unavailable for all of them. Its search notes end with Crossref failures: "The registry record could not be read (r1149 … r1191 …): HTTP 429".
- **Why nothing was ingested:** `borg research read <run> papers-since --cursor 0` returned no events (`done: false` with the run complete), so `stream-ingest.py` had nothing to transcribe. The registry lookups were rate-limited.
- **Side effect, reverted:** the consumer's close-out pass appended 1,522 reciprocal citation links to 245 existing files under `README/Papers/`. Those edits were discarded with `git checkout -- README/Papers`; they are not part of this run's result.
- **Not measured:** whether the Crossref limit clears on a retry. `borg research run --resume <run> --detach` followed by `stream-ingest.py` is the skill's resume path.
