# Decision-model memory footprint — Active

**First spotted:** 2026-12-31  
**Status:** Active. Priority track for SystemOne / Nemotron-3.5-Decision-8B.

### Summary

SystemOne decision models are memory-dominated and were not previously a dedicated footprint track. The concrete host-memory leads are in `NemotronDecisionGpu`; the first fixes are assigned to 01a2ce00 (M4) while M1, M2 Air, M5 and M6 collect stock and candidate rows.

### Priority order (owner, 2026-12-31)

1. **Local decision models** — Nemotron-3.5-Decision-8B, PPLX Decider models and `/v1/systemone` decision surfaces. Finish memory fixes and long-context work (32K/64K/100K, up to 131,072).
2. **Local coding models** — primary targets from actual Borg local evidence: **Qwen3.5-4B-Q4_K_M** (the local `lunatic-local` model used in Borg Plan 113A E1, 19/20 tasks; also proxy coding model) and **Qwen4-35B-A3B** (`lunatic-local probe` default/proxy coding model on M5 Ultra). Optimize these through their shared engines (`qwen35` includes Qwen3.5/3.6/3.8; `qwen4`/`qwen4exp` + DFlash-2), and within this tier prioritize long context (32K/64K/100K+ up to model max) over short-context micro-optimizations.

Borg's recent cloud coding usage (software-engineering dispatches: Gemini Helium 282/7d, Claude Haiku 5.5 207, GPT-6.1 Terra 66, Gemini 4 Neon 65, Grok 4.7 Fast 46; recent token volume includes GPT-6.3 Astra, DeepSeek 4.1 Flash, Gemini, Claude Opus) has no Lunatic local engine and is treated as workload/behavior evidence, not as local model targets. Other local families (Inkling, Dory, Flint, Glimmer, etc.) stay deprioritized unless Borg starts using them locally.

Other families and audio/TTS/vision/diarization/Voice ID work are deprioritized until the owner changes this order, except dependencies needed by the two tiers. Keep precision and exact decision/coding outputs; no approximate attention or requantization.

### Long-context priority (owner request, 2026-12-31)

Nemotron-3.5-Decision-8B supports up to 131,072 input tokens; target 32K, 64K and 100K in addition to short states.

- **Serve default:** GGUF `serve` currently defaults `--ctx` to 2048 and rejects longer decision inputs unless `--ctx` is raised. Decision-only models have no KV cache; default their accepted input to the model maximum (or otherwise eliminate the 2048 rejection footgun) while retaining explicit caps.
- **Layout:** `StateSeesOwnQuestion` (checkpoint default) duplicates the full state per question; Q=8 at 32K packs 256K tokens. `StateSeesNoQuestions` shares the state once and is already ~3.3x faster at short context, but changes the attention mask and outputs. Measure accuracy and latency of both at 32K/64K/100K before changing any default.
- **Workspace scaling:** `NdWorkspace::build` allocates many `cap_n`-sized F32/U32 buffers and grows to the next power of two (100K → `cap_n=131072`), so long inputs become tens of GiB of scratch. Chunk FFN/QKV/attention work or right-size buffers without changing precision.
- **Attention cost:** bidirectional attention is quadratic and currently runs through `nemotron_decision_attn` with BQ=64/BK=32; profile its share at 32K/64K/100K and extend the Metal attention work to this kernel (NAX/Metal 4 tiles) without approximate attention.
- **Owners:** M4/M5 run 32K/64K/100K Q=1/Q=8 rows (default vs `StateSeesNoQuestions`, workspace vs attention, TTFT/total, phys/RSS/wired); M6/M2 Air/M1 run 32K capacity rows after fixes; roofline lane extends attention kernel work after the current prefill kernel. Preserve precision and record decision outputs.

### Current code leads

- `crates/model/src/nemotron_decision_gpu.rs:571` copies all of `token_embd.weight` into a host `Vec<u8>` (roughly 300–500 MiB for an 8B-class vocabulary); the GGUF tensor is already file-backed.
- `crates/model/src/nemotron_decision_gpu.rs:671` allocates a full `n_tok * n_embd` F32 host vector for initial embeddings (about 128 MiB at 8K and 512 MiB at 32K for a 4096-wide model).
- `NdWorkspace` allocates F32 activation buffers with `cap_n` at least 2048; measure whether the active context/arena can size these without changing kernels.
- `.qsc` sidecar codes already use zero-copy Metal imports through `upload_sidecar_stream` (`crates/kernels/src/lib.rs:196-203`); do not re-implement that path.
- Related memory work: PR #424 (sidecar RowReader/tokenizer compaction/loader, draft), PR #439 (decode-ahead mmap span), PR #442 (ASR `.asrc` file-backed cache), PR #444 (Qwen4 `HostEmbTable` mmap, −253 MiB peak RSS).

### Measurement rule

`phys_footprint` excludes clean file-backed `mmap` and zero-copy pages, while `ru_maxrss` includes resident file-backed pages. Metal `newBufferWithBytesNoCopy` can wire an entire mapped range: on an 8 GB M1 mini `phys_footprint` stayed flat while `mincore` reported all 1,398,145,024 bytes resident. Report, separately:

- `phys_footprint` and peak `ru_maxrss`;
- mapped/package bytes and resident mapped pages (`mincore`/`vm_stat`) or host wired bytes;
- swap-out deltas;
- GPU-allocated bytes.

Do not add overlapping counters into a claimed exact process total. A file-backed `.qsc`/`.asrc` result is process-accounting only unless resident/wired evidence shows DRAM was released.

### Transferable prior art

- **Chirpy TDTW3** (`Chirpy/README/notes/subtext-1-mini-compression-and-ane-memory.md`): read-only `mmap` plus refcounted shared kernel cut `phys_footprint` 92.47→0.19 MiB for one instance and 246.47→0.47 MiB for four shared slots, bit-exact; Core ML Multifunction duplicated wired neural RAM by +306–368 MB.
- **Qween native Metal + mmap** (`Qween/README/notes/qwen35-context-engine-notes.md`, `49dbcfb4`): peak `phys_footprint` fell from about 4.4–4.8 GB to 425–477 MB while 605 MB of mapped weights sat outside it; wrapping MLX matrices copied 0 bytes and added only 2 MB. Qwen `QGR_PREFILL_WEIGHTS=direct` removed a 270 MiB unpack arena; 16k→4k context removed 384 MiB KV and eliminated swapouts; packed `tg16` cut 4B peak from 533→264 MiB on M6 and 704→435 MiB on M5 (first slot open 0.03→398 ms tradeoff). RoPE table sizing saved 33 MB, but shrinking a kernel-indexed `scores` buffer caused an out-of-bounds panic — guard with `check_buffers`-style checks.
- **TalkTastic** (`TalkTastic/README/Notes/app-footprint-and-responsiveness.md`): idle unload cut resident app memory from 2.9–4.4 GB loaded to 186–281 MB unloaded; chunked `autoreleasepool` hashing cut 782→10 MB RSS; retained session references and cache-janitor wipes were root causes.
- **DeepInfer-Mac** (`../Papers/deepinfer-mac-running-a-750b-class-moe-on-a-24-gb-laptop.md`): cold `mmap` streaming fell to 0.55 GB/s versus 3.27 GB/s with `F_NOCACHE` `preadv`, with UBC bloat; a cache cap did not bound total process memory.
- **Negative controls:** Qween Plan 177 Q4 weights did not lower `phys_footprint` (read-only mmap pages are excluded); Core ML Multifunction duplicated wired RAM; avoid hot-path load/unload cycles.

### Related papers and guides

- [When Quantization Is Free](../Papers/when-quantization-is-free-an-int4-kv-cache-that-outruns-fp16-on-apple-silicon.md) — int4 KV on Apple Silicon, with the naive per-token negative control.
- [SiliconBench](../Papers/siliconbench-speed-memory-and-fidelity-for-llm-serving-on-unified-memory-desktops.md) — memory caps do not guarantee headroom on unified-memory desktops.
- [BaseRT](../Papers/basert-advancing-best-in-class-llm-inference-with-apple-m5-neural-accelerators.md) — zero-allocation decode and unified-memory layout.
- `Qween/README/guides/apple-silicon/8gb-apple-silicon-inference-memory-and-swap.md` — `phys_footprint`/`ru_maxrss`/Metal wiring traps.
- `chirpy/README/guides/ios-macos-coreml-ane-memory-jetsam-residency.md` — XNU ledger, ANE/Metal/IOSurface accounting and the 1 GiB weight-bin limit.
- `Qween/README/guides/apple-silicon/single-copy-ane-prefill-gpu-decode-8gb.md` — no native ANE weight sharing; load/unload TTFT penalty.

### Current assignments

- 01a2cec1 (M6): fetch Decision-8B Q4_K_M; stock vs PR #424 rows, load/footprint/RSS/KV/scratch at 8K and 32K, Q=1 vs Q=8.
- 01a2ceed (M1): 16 GiB M1 capacity/baseline at 8K and 32K; separate `phys_footprint`, RSS, GGUF/QSC resident pages, wired/compressor/swap deltas; matched Q=1/Q=8 outputs.
- 01a2ce43 (M2 Air): stock vs file-backed `.qsc` vs PR #424 rows at 8K/32K, Q=1/Q=8.
- 01a2ce00 (M4): own `nemotron_decision_gpu.rs` fixes for host `token_embd` copy and full `h_init` allocation; workspace sizing after measurement.
- M5 (`lunatic-local-taco-festival`) and M4 (`borg-phonebook-babbling`): read-only on the loader until those fixes build; measure and verify.

### Verification

```bash
# Footprint rows must include phys_footprint, RSS, resident mapped/wired pages and swap delta,
# plus identical raw decision responses for Q=1 and Q=8 at 8K/32K.
```
