# SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads

> **Paper metadata**
>
> - **Authors:** Zhenyu Zhang, Zhichao Cao
> - **Published:** 2026-12-17
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.28884v1`
> - **Source URL:** https://arxiv.org/abs/2612.28884v1
> - **Edition:** arxiv:2612.28884v1
> - **Ingest source:** `README/Papers/pdfs/2026-zhang-sievetok-stateless-exact-gpu-tokenization-batch.pdf`
> - **PDF SHA-256:** `adfe8a1b20fa81ddff8162f0462224a183726e47b9e7eaf71fc1bb2ac0ba017c`
> - **HTML SHA-256:** `390e004627f94a12414511cc05de29547528199a9483566f1ee85c81fa492a82`
> - **Evidence Digest:** `fc10a980a9d336cec6ef797cb1fda25b0606c4f6c55ca223834730c536230256`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [TokTier: Exact Stateful CPU+GPU Tokenization for Agentic LLM Serving](./2026-zhang-toktier-exact-stateful-cpu-gpu-tokenization.md) — cited in references (arXiv:2607.29678)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Tokenization maps UTF-8 text to the token IDs that LLM systems consume, from corpus pipelines to prefix-aware routers, token-indexed KV caches, and long-context prefill. Because routers and KV caches hash these IDs, a tokenizer must be bit-for-bit exact, sustain corpus-scale throughput, and tokenize a megabyte prompt quickly. However, no existing tokenizer meets all three demands. The fastest CPU tokenizers saturate host memory channels, keep unbounded per-worker caches, and take milliseconds on megabyte prompts. Prior GPU tokenizers either alter regex splitting, which changes token IDs, or run slower than CPUs because vocabulary hits and looping misses share lockstep warps.

We present SieveTok, a stateless, bit-for-bit exact GPU tokenizer that serves bulk batches and low-latency requests side by side. SieveTok builds on two observations. First, most regex-split pieces need no merging: over 90% are already single vocabulary tokens, found with one table lookup. Second, skipping merges makes a GPU tokenize text three times faster than PCIe can deliver it, so a third of its SMs keep up with the link and the rest can serve low-latency requests. SieveTok splits text with bit-parallel regex masks, resolves hits in one offline-verified L2 lookup, and deduplicates misses per batch for length-grouped warp merges. On each GPU, it harvests feed-idle SMs into request lanes isolated in SMs, work queues, and copy engines. SieveTok matches plain-text reference IDs bit-for-bit across six production BPE families. Its kernels exceed 100 GB/s on current data-center and workstation GPUs and run 13.5–19.5$\times$ faster than the prior exact GPU kernel across seven GPU models, with sub-millisecond median latency up to 1 MiB prompts. An eight-GPU server delivers 195–326 GB/s (42–71 billion tokens/s) host-to-host from sustained load to short bursts (8.1–13.5$\times$ a 128-core CPU node), covering in principle a large inference cluster’s single-pass tokenization bandwidth. On one GPU, isolated request lanes serve $\sim$40,000 4 KiB requests/s at sub-millisecond p99 beside a full-rate batch stream.

## 1 Introduction

Before any model layer executes, an LLM system maps UTF-8 text into integer token IDs via byte-level byte-pair encoding (BPE) [32, 29], splitting text with a tokenizer family’s regular expression into independent _pieces_ and iteratively merging adjacent pairs by rank. In online LLM serving, prefix-aware routers and token-indexed KV-cache tiers hash token IDs directly [33, 37, 27]. Even when prefix caching skips prefill compute, looking up cached KV blocks still requires the prompt’s token IDs. At the same time, offline curation and retrieval pipelines re-tokenize multi-terabyte corpora on shared GPU infrastructure [13, 26]. A tokenizer must therefore be bit-for-bit exact and deliver both bulk throughput for corpora and low latency for prompts ranging from kilobyte turns to megabyte contexts.

Figure 1: SieveTok on a multi-GPU server. Online and corpus workloads feed a NUMA-aware host data plane (§5). Each GPU resolves vocabulary hits on a fast path through the L2 sieve and merges misses on a slow path (§4). Requests up to 64 KiB run on isolated 8-SM lanes of feed-idle SMs that access mapped host memory directly. Longer prompts, high-rate streams, and queue-full bursts, gathered over a window $W$, run on the 64-SM batch lane, as do corpora.

Today, tokenization runs on host CPUs. Standard libraries such as Hugging Face tokenizers [6] and tiktoken [24] execute backtracking regexes and serial priority merges and struggle to reach a gigabyte per second across a dual-socket host. Fast CPU engines such as Gigatoken [31] replace regex backtracking with SIMD byte-class tables and per-thread word caches, answering short warm calls in tens of microseconds and removing the tokenizer bottleneck from single-node time-to-first-token (TTFT). However, they still hit two limits. At server scale, their worker threads probe megabyte tables across host DRAM and saturate shared host memory channels, while per-worker word caches have no eviction, so worker memory grows with unseen text and totals tens of gigabytes on a 128-core node (Appendix F). On a megabyte prompt, single-thread latency grows linearly to several milliseconds before any cached-KV lookup can start, and chunk-parallel CPU tokenizers [34] shorten it only by using more cores. Host CPUs therefore cannot meet both demands at once, and every tokenizer thread they run takes a host core away from serving [5].

Offloading tokenization to GPUs promises to lift these limits. A GPU keeps table probes in its own L2 cache and device memory, so the host moves only input text and token IDs, about 1.9 bytes of memory traffic per input byte versus 7–10 on cold CPU runs. Each GPU added to a server also brings its own high-bandwidth memory. Its warps can tokenize the independent pieces of a megabyte prompt concurrently, and offloading leaves host cores free for serving. Yet existing GPU tokenizers sacrifice either exactness or throughput. Approximate designs drop regex pre-tokenization [39] or use simplified chunking [9], and the resulting token-ID drift changes block hashes, can cause prefix-router and KV-cache misses, and can degrade model quality. The prior exact GPU kernel [41] keeps IDs exact but runs even slower than a single multi-threaded CPU tokenizer.

Pushing exact tokenization to the hardware limits of a multi-GPU server exposes a cascade of three bottlenecks. First, _exact GPU tokenization is limited by instructions per byte, not by memory bandwidth_: per-character regex state and lockstep merge loops together issue dozens of warp instructions per input byte, and because instant vocabulary hits share warps with looping misses, most warp threads sit idle waiting on the longest merge chain. Second, _fast GPU kernels shift the server ceiling to the host data plane_: even moving roughly two bytes per input byte between host and GPU saturates each GPU’s PCIe link and, across a multi-GPU server, can saturate the host’s memory channels, so PCIe topology, NUMA locality, and stream-launch dependencies govern multi-GPU scaling. Third, _co-locating bulk batches with online requests causes severe intra-GPU tail interference_: short requests wait behind multi-megabyte batches for SMs, work queues, and DMA copy engines.

Two observations make this cascade tractable. One is that natural text lets most pieces skip merging entirely, so hits and misses can take separate paths. Over 90 % of pieces are single-token vocabulary hits, and over three-quarters of the remaining short misses repeat within the same batch, leaving fewer than 1.5 % of pieces needing unique short merges, so merging fits within a stateless pipeline’s single-digit warp-instruction budget per byte. The other is that the second bottleneck supplies the resources to resolve the third. Because PCIe feeds text about three times more slowly than such an engine consumes it, roughly a third of a server GPU’s SMs saturate the link, leaving the rest free for sub-millisecond request lanes once those lanes are isolated from batch work in SMs, work queues, and DMA copy engines.

We present SieveTok, a stateless, bit-for-bit exact tokenizer that serves bulk batches and latency-critical requests side by side on each GPU (Figure 1). Its GPU engine (§4) gives vocabulary hits, which make up most pieces, a fast path and the few misses a slow one. To find pieces, the engine evaluates each family’s regular expression on many bytes at once with bitwise operations, and a parallel scan stitches tile boundaries so that every cut matches a sequential scan. On the fast path, each short piece is packed into a 64- or 128-bit integer and resolved by a single lookup in a vocabulary sieve, a hash table small enough to stay in the GPU’s L2 cache. An offline check keeps this lookup exact even for families that build every token by merging raw bytes. On the slow path, the remaining misses are deduplicated within the batch and grouped by length, so that threads in a warp merge pieces of similar size in parallel. No state survives a batch, so memory stays bounded however much unseen text arrives.

Across the server (§5), SieveTok drives each GPU with NUMA-pinned, dual-pipeline CUDA graphs and returns completion metadata on an isolated stream, so that one pipeline’s relaunch never waits in stream order behind the other’s token-ID copy. On each GPU, it harvests 112 of the 124 feed-idle SMs, those a PCIe-bound batch leaves idle on our 188-SM server GPU, into fourteen 8-SM request lanes isolated from batch work in SMs, work queues, and DMA copy engines. CUDA Green Contexts [22] partition the SMs, a raised queue-connection limit keeps lane launches from queuing behind batch graphs, and direct SM-mapped host I/O lets lanes bypass the copy engines that batch transfers occupy.

Evaluated across six tokenizer families and seven GPU models (§6), SieveTok matches Hugging Face reference IDs bit-for-bit on plain text: all six families on both OpenWebText and the 1.03 TB FineWeb corpus. Its GPU engine exceeds 100 GB/s in kernel throughput on current data-center and workstation GPUs alike and runs 13.5–19.5$\times$ faster than the prior GPU kernel, with sub-millisecond median latency up to 1 MiB prompts and 5–10$\times$ lower latency than a single CPU thread at 1 MiB. Its throughput tracks integer instruction-issue rate rather than DRAM bandwidth: the 17.5 % higher HBM bandwidth of an H200 over an identically clocked GH200 adds only 3.3 % kernel throughput. Across one eight-GPU server, SieveTok scales to 195–326 GB/s (42–71 billion tokens/s) host-to-host from sustained load to short bursts, 8.1–13.5$\times$ a 128-core node running Gigatoken on the same family, with zero cross-batch state. On a single GPU, request lanes serve $\sim$40,000 4 KiB requests/s at sub-millisecond p99 beside a full-rate batch stream. This raw exact server throughput suffices in principle to cover the aggregate single-pass tokenization bandwidth of a large inference cluster (Appendix A).

## 2 Background

### 2.1 Tokenization in LLM pipelines

LLM inference executes a compute-intensive _prefill_ pass over prompt tokens followed by auto-regressive _decode_ steps [11, 42], operating entirely on integer token IDs rather than raw text strings. In modern LLM serving stacks, incoming text traverses up to five token-consuming components before or alongside model execution: (1) _API gateways_ count prompt tokens for rate limits and billing [18, 2]; (2) _prefix-aware routers_ hash fixed-size token blocks to steer requests toward warm KV prefixes [33, 23, 16]; (3) _distributed KV-cache stores_ index DRAM and SSD blocks by token-ID sequences [37, 27, 14]; (4) _disaggregated schedulers_ assemble token-budgeted prefill batches [25, 43]; and (5) _safety guardrails_ run moderation models that often use distinct vocabularies [7].

While some internal hops forward precomputed token IDs [33, 18], any component receiving raw text and needing IDs tokenizes it, and every KV-cache lookup requires prompt token IDs even when a cache hit bypasses prefill. Offline curation and RAG pipelines simultaneously re-tokenize multi-terabyte corpora on the same classes of GPU servers [13, 26], exposing a shared tokenization service to both gigabyte-per-second streams and prompts spanning kilobyte turns to megabyte agent and coding contexts [25, 5].

### 2.2 Byte-level BPE and existing tokenizers

Production LLMs predominantly use byte-level BPE [32, 29] in two stages. First, _pre-tokenization_ applies a family regular expression to split UTF-8 text into disjoint _pieces_, such as letter runs with an optional leading space, bounded digit groups, punctuation, whitespace runs, and English contractions [15, 28]; Qwen3 [28] also specifies Unicode NFC normalization before splitting, and Kimi K3 absorbs trailing combining and numeral marks leftward. Second, _BPE encoding_ maps each piece to token IDs using a vocabulary and ranked merge table under one of two rules. _Hit-terminating_ families (Llama 3, GLM-5.3-Flash, Kimi K3) emit a single token ID immediately whenever an entire piece matches the vocabulary and merge only misses.

By contrast, _merge-all_ families (GPT-2, Qwen3, DeepSeek-V4.1-Flash) start from raw UTF-8 bytes and repeatedly merge the lowest-rank adjacent pair (breaking equal-rank ties left to right), so even when a piece string appears in the vocabulary, intermediate priority merges can split it differently, forbidding blind lookup. Prior CPU engines pair regexes with serial merges [6, 24] or table scanners with persistent per-thread caches [31, 10], while GPU tokenizers either alter regex splitting [39, 9] or mix hits with serial per-thread merges in shared warps as in the prior exact GPU kernel [41].

### 2.3 Piece independence and exactness contract

Two structural properties of byte-level BPE shape any parallel GPU design. First, _once piece boundaries are fixed, BPE merges never cross them_: each regex piece encodes independently, whereas cutting inside a piece can change boundary tokens (Figure 3a). Neighboring text chunks interact only through local character runs that determine piece starts, such as grouping digits in triples from a number run’s start or attaching a whitespace run’s final space to a following word. Second, _downstream serving components require bit-for-bit exactness_: because routers and KV-cache tiers hash token-ID blocks directly, even occasional silent drift can cause lookup misses and alter model inputs.

SieveTok enforces bit-for-bit plain-text equivalence with Hugging Face (HF) tokenizers [6] across all six evaluated families, handling chat-template special tokens and Qwen3’s non-ASCII Unicode NFC spans on the host. When online requests share a gathered GPU batch, SieveTok guarantees _seam isolation_ so no piece or character run crosses a request boundary, and _per-request fault isolation_, routing affected requests with invalid UTF-8 or pathological combining-mark runs exceeding the GPU pre-tokenizer’s bounded look-behind (§4.1) to CPU fallback while leaving co-batched requests exact.

## 3 Motivation

Figure 2: Hardware walls of exact BPE tokenization (Llama-3.1, OpenWebText). (a) Single-call scaling on a 128-core server (two 64-core Zen 3 CPUs, 8 DDR4-3200 ch./socket): Gigatoken packed socket 0$\to$1 (filled) or spread (open); gray: HF tokenizers, tiktoken, and the prior CPU API [41]. (b) Causal memory-channel test on 64 socket-1 cores for Llama-3.1 (circles), GPT-2 (triangles), and two remote channels (open diamonds). (c) Input-byte roofline (profiled 192 MiB GPU batch replay including the prior exact GPU kernel [41], plus 128-thread whole-file CPU call): memory-bandwidth diagonals, warp-issue ceilings, and measured operating points.

We aim to push stateless, exact tokenization to a GPU server’s hardware limits: hundreds of GB/s of bulk throughput with low latency up to megabyte-scale prompts. We profile CPU and GPU roofline walls (§3.1), quantify natural-text piece skew (§3.2), and synthesize two observations into our roadmap (§3.3).

### 3.1 CPU and GPU tokenization walls

##### CPU tokenizers hit a shared-memory channel wall and cache bloat.

Even after replacing regex backtracking with lookup tables and word caches, every CPU worker thread streams raw input bytes, probes megabyte-scale tables that spill past private caches, and writes 32-bit token IDs across one shared host memory system. On our dual-socket 128-core Zen 3 DDR4-3200 server (Figure 2a), Python-bound libraries stall below 0.15 GB/s, while a 128-thread Gigatoken [31] call moves $\sim$10 B of DRAM traffic per input byte and plateaus at 15–19 GB/s across families, losing nearly two-thirds of per-core speed to memory latency, NUMA traffic, and OS page zeroing. Holding 64 cores fixed on one socket while varying reachable DDR4 channels from two to eight (Figure 2b) causes throughput to track reachable channels (3.5 to 10.4 GB/s), confirming a memory-channel ceiling. Running 128 independent per-core processes or a worker pool avoids shared-buffer contention and lifts node rate to 24–42 GB/s, pressing against host DRAM bandwidth while duplicating Gigatoken’s unbounded persistent word cache in every process and consuming tens of gigabytes of total worker memory on a 128-core node.

##### Prior exact GPU BPE stalls on warp instructions and serial merges.

A GPU executes threads on Streaming Multiprocessors (SMs) in 32-thread _warps_ that issue one instruction at a time in lockstep. When threads in a warp run different loop counts, early finishers sit idle until the slowest thread completes. Tested GPUs provide roughly 2–13$\times$ our 128-core CPU node’s memory bandwidth and tens of thousands of concurrent threads, yet porting sequential BPE onto GPU threads fails to unlock that bandwidth. The prior exact GPU kernel [41] materializes per-character regex state in device memory and checks the vocabulary before merging, yet assigns every short piece a thread in a shared warp: hits finish at once while the few misses keep scanning and merging lowest-rank pairs in lockstep. Across RTX 5090, GH200, and H200, it stalls flat at 7.5–7.7 GB/s on OpenWebText despite a 2.6$\times$ spread in device memory bandwidth, running slower than a multi-core CPU. This flat rate reflects two opposing effects canceling out: relative to the RTX 5090, GH200’s higher HBM bandwidth speeds up the streaming UTF-8 and regex passes, while its $1.9\times$ lower warp-issue rate slows the lookup-and-merge and emission passes by about as much. On a profiled RTX 5090 batch, it issues 43.3 warp instructions/B overall while lockstep merge loops leave only 4.5 of a warp’s 32 threads active on average as warps wait on their longest miss.

##### The roofline sets a single-digit instruction budget per byte.

On the input-byte roofline (Figure 2c), the 128-core CPU call reaches about half of its host DRAM diagonal, whereas the prior GPU kernel moves roughly 100 B of device memory and issues over 40 warp instructions per input byte, pulling its bandwidth and warp-issue ceilings down to a few tens of GB/s while merge divergence stalls throughput well below both. Even after eliminating per-character state, GPU BPE remains governed by its warp-issue roof rather than HBM bandwidth. On GH200 (0.80 tera warp instructions/s), exceeding 100 GB/s allows at most $\sim$8 warp instructions/B, so we budget 5–9 warp instructions/B across target GPUs. In the prior GPU kernel, that shared lookup-and-merge stage alone spends about 20 warp instructions/B, more than twice our entire 5–9 instruction/B budget. Natural-text piece skew shows how to break this lockstep coupling.

### 3.2 Natural-text structure and workload skew

Figure 3: Piece independence and natural-text structure (Llama-3.1). (a) Once piece boundaries are fixed (`·` = space), each piece merges independently, while mid-piece cuts can alter boundary IDs. (b–d) 192 MiB FineWeb (lines/bars) and OpenWebText (circles) batches: piece and miss length distributions (each normalized to its own population), merges per miss, and intra-batch duplicate share by miss length.

##### Why tokenization is mostly fixed-width lookup.

Although BPE is defined by iterative pair merges, learned vocabularies (128K–164K entries in recent models) store frequent substrings while family regexes split text at spaces, punctuation, and short digit groups (Figure 3a). Common space-prefixed words (`·text`), punctuation, and short numbers thus match intact tokens; only inflected or compound words (`Tokenizers`), identifiers, or rare byte sequences miss and need merging. Across 192 MiB FineWeb and OpenWebText batches ($\sim$40 M pieces, 5.0 B mean, Figure 3b), $\sim$94 % of pieces hit the vocabulary directly (within 1 percentage point across Llama-3.1, DeepSeek-V4.1-Flash, and Kimi K3), and 84 % are $\leq 8$ B hits fitting in one 64-bit word.

##### Short, local misses and rare SIMT stragglers.

The $\sim$6 % misses show two helpful properties and one tail hazard (Figure 3b–d). Because regexes cut at word and punctuation edges, misses stay short and shallow (median 8 B, p95 13 B; median six merges, p95 10–11). Web documents also repeat domain terms, names, and boilerplate: 76–79 % of misses duplicate an earlier miss in the same batch (Figure 3d), consistent with why CPU word caches help while showing that stateless per-batch deduplication prunes over three-quarters of miss merges in bounded memory. Finally, regexes leave unbroken space runs, repeated punctuation, and unpunctuated CJK spans intact: only tens of pieces per 192 MiB batch exceed 128 B, yet one multi-kilobyte outlier forces a long chain of serial merges on one thread, creating a SIMT straggler.

### 3.3 Core observations and design roadmap

##### Observation 1: Most pieces need only a lookup, so rare misses must not share warps with them.

Unlocking this piece skew on a GPU requires a compact lookup table in L2 that is checked offline for exactness and keeps hits in separate warps from misses: checking hits inside shared merge warps still stalls instant hits behind rare looping misses. Running every piece through a lookup-only stage first, then deduplicating misses on the slow path, leaves fewer than 1.5 % of pieces (plus rare $>128$ B outliers) to be grouped by length and merged within our 5–9 warp-instruction/B budget.

##### Observation 2: Once GPU kernels outrun PCIe, feed-idle SMs can serve low-latency requests.

Once hits and misses are separated within a single-digit instruction budget, a current server GPU can tokenize well over 100 GB/s, whereas moving UTF-8 text in and 32-bit token IDs back over a PCIe 5.0 $\times$16 link caps single-GPU feeding near 45 GB/s, about one-third of that kernel rate. Roughly one-third of a PCIe server GPU’s SMs therefore keep the link full, leaving the other two-thirds idle and available for low-latency request lanes once intra-GPU queuing is isolated. On coherent NVLink-C2C links whose feed outpaces the kernel, no SMs sit idle for free, and lending SMs to requests would trade off batch throughput linearly.

##### Road to SieveTok.

These observations map directly onto SieveTok’s architecture. Observation 1 drives our stateless GPU engine with separate fast and slow paths (§4). Once that engine outruns a single link, the host data plane governs multi-GPU scaling (§5.1). And Observation 2 lets SieveTok harvest feed-idle SMs into isolated request lanes (§5.2).

## 4 System Overview and GPU Engine

Figure 4: SieveTok’s stateless GPU engine and core primitives. Top: one pre-captured CUDA graph executes five stages sharing 13.8 MB of read-only tables (Llama-3.1; L2-resident except on 6 MiB-L2 A40); common vocabulary hits exit directly from Stage 2 to tile-scan emission without per-token atomics. Bottom: (a) bit-parallel 16 KiB-tile pre-tokenization with decoupled look-back across a tile cut and request-seam reset; (b) 64-bit register-keyed L2 sieve and per-batch CAS miss deduplication into length buckets; (c) even-parity parallel merge across 16,384-position windows for $>1$ KiB outlier pieces.

##### Architecture overview.

To meet our 5–9 warp-instruction/B budget without unbounded caches, SieveTok executes a five-stage stateless GPU BPE engine (Figure 4, top) built around a fast path for vocabulary hits and a deduplicated slow path for misses. Both bulk batch pipelines and isolated request lanes (§5) run this engine as one pre-captured CUDA graph [21] per size class over fixed scratch arenas with zero cross-call state and 13.8 MB of read-only tables for Llama-3.1: Stage 1 finds piece starts (§4.1), Stage 2 resolves $\sim$94 % hits on the L2 fast path (§4.2), Stages 3–4 deduplicate and merge misses on the slow path (§4.3), and Stage 5 emits dense token IDs without per-token atomics (§4.4).

### 4.1 Bit-parallel pre-tokenization and seams

Stepping a regex automaton byte by byte or writing per-character state to device memory consumes about 11 warp instructions per byte in the prior GPU kernel before merging begins. Inspired by SIMD JSON lexing [12], SieveTok compiles each family’s regular expression into bitwise operations over 16 KiB tiles (Figure 4a). Each thread loads 32–64 bytes into registers, sets one bit per byte for each character class (using a small table for non-ASCII UTF-8), and evaluates regex transitions across all 32–64 bytes at once with shifts and boolean operations. Chained rules such as DeepSeek-V4.1-Flash’s three sequential split patterns fuse into one bitwise pass, while for Kimi K3’s regex that absorbs trailing marks leftward, SieveTok caps look-behind walks at 1,024 UTF-8 steps and falls back to the CPU if a request exceeds that bound.

Cutting text into independent 16 KiB tiles risks misplacing piece boundaries whenever a digit or whitespace run crosses a tile seam (§2.3). To reconcile boundaries across 16 KiB tiles, each tile summarizes its own boundary runs in a compact descriptor (edge character classes, the digit-run count modulo three, and pending trailing-space cuts). Combining two adjacent summaries yields the exact summary of their concatenation, so a single-pass parallel prefix scan over these summaries (decoupled look-back [17]) stitches every tile boundary identically to a sequential scan. In Figure 4(a), four trailing digits (`2026`, count $\equiv 1\bmod 3$) at the end of tile $k-1$ combine with `1028` starting tile $k$ so tile $k$ places a modulo-three cut after `610`, yielding `202`|`610`|`28`.

##### Multi-request seam and fault isolation.

Concatenating online requests into a gathered batch would otherwise merge characters across request edges. A request-start bitmap directs the pre-tokenizer to close the active piece and reset cross-byte run state at every request boundary (such as before `·ok` in Figure 4a), while a prefix sum of per-request token counts slices the flat output array into individual responses. Malformed UTF-8 or an over-bound look-behind walk flags the affected requests for CPU fallback, so every co-batched request still returns exact IDs. Single-stream corpus shards have no interior seams and run a plain graph without seam-bitmap checks.

### 4.2 Fast path: offline-verified L2 vocabulary sieve

##### Offline fixed-point checks for merge-all families.

SieveTok’s _L2 vocabulary sieve_ is a static fast-path table resolving the $\sim$94 % single-token vocabulary hits in one lookup without per-worker runtime word caches. While hit-terminating families emit a vocabulary match immediately by rule (§2.2), merge-all families define tokens by greedily merging lowest-rank byte pairs: on a piece `ABC` in the vocabulary, if pair `BC` outranks `AB` and `A+BC` is absent, greedy merges split `ABC` instead of producing its single vocabulary token. Crucially, whether a vocabulary entry survives greedy byte merging depends only on the vocabulary and merge table, never on surrounding text. SieveTok therefore runs the byte-level merge loop offline on every vocabulary entry during table construction (verifying sieve metadata at load time), keeping proven fixed points in the sieve and omitting any failing entry so it takes the slow path. Across tested merge-all families, every checked vocabulary entry except GPT-2’s unused end-of-text token is a byte-merge fixed point, unlocking the same static fast-path lookup.

##### Register-keyed lookups in L2.

Conventional string hash tables chase pointers to variable-length byte arrays through dependent memory loads. Because most vocabulary tokens and text pieces are at most 16 B long, SieveTok packs $\leq 8$ B pieces into 64-bit integers (Figure 4b) and 9–16 B pieces into 128-bit integers, then probes flat open-addressed hash tables directly without chasing pointers (using a small third table for $>16$ B entries). Keeping the 5.4 MB sieve and 8.4 MB merge table (13.8 MB total for Llama-3.1) flat avoids pointer chasing, and the tables fit in on-chip L2 on all tested GPUs except the 6 MiB-L2 A40.

### 4.3 Slow path: stateless deduplication and parallel merges

The $\sim$6 % of pieces that miss the L2 sieve repeat heavily within each batch (76–79 %, §3.2). Rather than keeping an unbounded cache across calls, SieveTok clears a fixed-size scratch table on every batch launch: the first thread hashing a distinct $\leq 128$ B miss claims a slot as its _representative_ via atomic CAS (up to 64 linear probes, past which a piece represents itself), while duplicates verify bytes and record the representative’s input start offset. Instead of mixing instant hits with variable-length misses in one warp (leaving only 4.5 of 32 threads active in the prior GPU kernel), unique representatives are grouped by length so threads in a warp merge similarly sized pieces in parallel against the L2 merge table with little divergence.

##### Windowed parity carry for long outliers.

Only tens of pieces per 192 MiB batch exceed 128 B, yet a single multi-kilobyte outlier would stall warp threads if merged serially. Parallelizing merges inside one piece is subtle because adjacent pairs sharing the round’s lowest rank can overlap. However, since merge ranks uniquely identify token pairs, non-overlapping candidates commute and overlapping ones occur only inside runs of identical tokens (`a a a a` in Figure 4c). Inside such a run, leftmost-first BPE simply pairs tokens from left to right: a candidate merges if and only if an _even_ number of consecutive candidates precedes it (merging pairs 0 and 2 while skipping pair 1). For longer outliers, SieveTok merges 129 B–1 KiB pieces with one warp and $>1$ KiB pieces with a thread block on a side stream, running two parallel prefix scans per 16,384-position window and carrying run parity across windows (Appendix D).

### 4.4 Coalesced tile-scan emission

Because each piece produces a variable number of tokens, packing outputs densely is expensive: in the prior GPU kernel, output emission takes 35 % of kernel runtime, most of it in one compaction pass. SieveTok instead uses the fact that BPE emits at most one token per UTF-8 byte, so each piece writes its tokens and count at its input offset in scratch memory. Stage 5 copies outputs for duplicate misses from their representatives, sums per-tile counts in one scan (a separate pass on HBM, or fused via decoupled look-back on plain GDDR batches), and writes packed 32-bit token IDs with coalesced stores without per-token atomics.

## 5 Host Data Plane and Co-Resident Runtime

Once a GPU engine meets §3.1’s single-digit instruction budget and exceeds 100 GB/s per GPU, end-to-end server performance is governed by how fast the host can feed multiple GPUs and how cleanly each GPU shares resources between bulk batches and latency-sensitive requests. We design a NUMA-aware host data plane across GPUs (§5.1) and a co-resident runtime that isolates request lanes from batch work (§5.2).

### 5.1 Multi-GPU host data plane

##### Host I/O byte amplification and scaling model.

If shared host DRAM channels already bottleneck a multi-core CPU tokenizer (§3.1), how can GPU offload avoid hitting the same host memory wall when UTF-8 input still leaves host DRAM and 32-bit token IDs still return to it? Much of the answer is host memory byte amplification. CPU workers probe megabyte tables across shared memory on top of streaming input and output, whereas GPU offload keeps all table probes inside GPU L2 and device memory. Let $b$ denote PCIe DMA bytes transferred per UTF-8 input byte: $b=1.0$ when tokenized IDs remain in GPU memory for downstream embedding or prefill kernels, and $b\approx 1.86$ when 32-bit IDs return to pinned host memory for routers, KV-cache indexers, or storage ($\sim$4.6 input bytes/token on web text adds $\sim$0.86 B/B). Offloading thus generates several times less host memory traffic per input byte ($\sim$1.9 vs. 7–10 B/B on cold CPU runs, Figure 2c), provided the host stages directly in pinned memory rather than copying through unpinned OS buffers (adding read-plus-write host DRAM traffic per copied byte).

Across a shared-memory multi-GPU host, batch throughput $B_{\mathrm{server}}$ is bounded by its independent PCIe uplinks and sustained host DRAM DMA bandwidth $B_{\mathrm{host}}$ divided by $b$:

$$
B_{\mathrm{server}}\leq\min\Big(\sum_{\mathrm{uplinks}\ u}R_{u},\;\frac{B_{\mathrm{host}}}{b}\Big), \tag{1}
$$

where host DRAM sums host-to-device (H2D) reads and device-to-host (D2H) writes ($b\approx 1.86$), while $R_{u}$ denotes each root-complex port or shared PCIe-switch uplink’s concurrent bidirectional DMA ceiling divided by $b$. Equation (1) predicts two structural scaling limits: GPUs behind a shared PCIe switch share one uplink $R_{u}$, and dual-socket hosts with under-populated memory channels can saturate $B_{\mathrm{host}}/b$ before saturating their PCIe links. On coherent NVLink-C2C systems such as Grace Hopper, per-superchip LPDDR5X scales $B_{\mathrm{host}}$ linearly with GPUs, though staging batches into HBM still beats direct zero-copy reads because engine stages re-read input text.

Figure 5: Feed-paced SM harvesting and three-layer intra-GPU isolation on a 188-SM PCIe 5.0 server GPU. (a) CUDA Green Contexts assign 64 SMs to the PCIe-paced batch lane (with dedicated metadata D2H stream) and 112 of the remaining 124 SMs to fourteen 8-SM request lanes (12 ungrouped). (b) Co-resident 4 KiB request timelines beside 192 MiB batch graphs under 8 default queue connections, 32 connections with shared DMA, and 32 connections with direct SM-mapped host I/O.

##### Dual-pipeline CUDA graphs, metadata stream isolation, and NUMA pull workers.

Because a 192 MiB batch executes in roughly one to two milliseconds on a modern GPU, dynamic allocation or per-kernel launches would add avoidable overhead. Each SieveTok GPU worker pre-allocates fixed device scratch arenas ($\sim$33 B per batch byte, or 13 GiB of VRAM across two 192 MiB pipelines), captures one multi-stream CUDA graph per batch-size class, and overlaps H2D input copies, kernel execution, and D2H token-ID copies across two alternating pipelines. In streaming operation, host staging memory is bounded by the in-flight batches (about 2 GiB/GPU in streaming ingestion) with no cross-batch state.

Overlapping two pipelines exposes a hidden stream-ordering stall: Pipeline A cannot seal its output or relaunch its next batch until the host reads Pipeline A’s tiny completion metadata block (output token count). Returning that block on Pipeline A’s own stream makes A’s next graph wait while Pipeline B’s multi-megabyte token copy holds the copy engine. SieveTok returns that metadata on a dedicated stream so the next graph launch no longer waits in stream order behind the other pipeline’s token copy, lifting single-GPU PCIe host-to-host rate by 21 %. Across multi-GPU hosts, SieveTok spawns one worker process per GPU, binds feeder threads and first-touch pinned arenas to the GPU’s local NUMA node (where RDMA NICs or IPC clients can write directly), and pulls batches dynamically from a shared work queue to absorb input skew.

### 5.2 Harvesting feed-idle SMs with isolation

Following Observation 2 (§3.3), a PCIe-attached server GPU’s single-GPU kernel throughput $T$ outstrips its host-feed ceiling $F$ (GB/s of input text) by roughly three times. Because warp-issue-bound throughput scales with active SMs, saturating the link requires only $N_{\mathrm{thr}}$ of the GPU’s $N$ SMs, freeing $n_{\mathrm{req}}$ independent request lanes of $k$ SMs each:

$$
N_{\mathrm{thr}}=\min\Big(N,\ \Big\lceil\frac{NF}{T}\Big\rceil\Big),\quad n_{\mathrm{req}}\leq\Big\lfloor\frac{N-N_{\mathrm{thr}}}{k}\Big\rfloor. \tag{2}
$$

For example, on our 188-SM PCIe 5.0 server GPU (two-pipeline $T\approx 139$ GB/s against $F\approx 45$ GB/s host-to-host), (2) gives $N_{\mathrm{thr}}=61$ SMs. Respecting CUDA Green Context partitioning alignment ($k=8$ SMs) [22], SieveTok allocates a 64-SM _batch lane_ that saturates the PCIe feed and harvests 112 of the remaining 124 SMs (60 % of the GPU, leaving 12 SMs ungrouped) into fourteen stateless 8-SM _request lanes_ (Figure 5a). On high-bandwidth NVLink-C2C links where $F>T$, (2) yields $N_{\mathrm{thr}}=N$, so dedicating SMs to request lanes trades off linearly against batch throughput.

##### Isolating SMs, queues, and host I/O.

Partitioning compute SMs alone fails to protect tail latency beside 192 MiB batch graphs, because short requests still stall at two other shared bottlenecks: work-queue connections and DMA copy engines (Figure 5b). First, without SM partitioning, batch grids occupy every SM and delay request blocks; CUDA Green Contexts isolate _compute SMs_ between the 64-SM batch lane and each 8-SM request lane inside one process (unlike cross-process MPS). Second, under 8 default _work-queue connections_, request launches can still queue behind multi-millisecond batch graphs; raising the per-process limit to the hardware maximum of 32 removes these queuing stalls. Third, asynchronous DMA copies still queue behind multi-megabyte batch transfers on shared copy engines. Each 8-SM request lane therefore uses direct _SM-mapped host I/O_: its own SMs read UTF-8 input from mapped pinned host memory and write token IDs, the token count, and a fault flag back over PCIe inside the CUDA graph. Because UTF-8 byte length after any required normalization upper-bounds the token count, requests up to 64 KiB return their IDs, count, and fault flag in one buffer with a single synchronization, whereas larger requests return the count first to size the copy.

##### Routing short requests and overflow batches.

At runtime, requests up to 64 KiB enter a short-request queue without waiting for a batching window and run on the next free 8-SM lane, returning in a single synchronization (64 KiB is also where a co-resident lane matches a warm CPU thread for hybrid deployments). Prompts above 64 KiB, high-rate streams, and bursts that fill the short-request queue gather over a short window $W$ onto the 64-SM batch lane, where seam masks and fault flags isolate individual requests (§4.1), while corpus shards run the plain batch graph.

## 6 Evaluation

Figure 6: Intra-GPU isolation and link sharing on one S3 RTX PRO 6000 SE (188 SMs, Llama-3.1). (a) 4 KiB host-to-host latency ablating SM partitioning, 8 vs. 32 work-queue connections, and shared DMA vs. direct SM-mapped host I/O. (b) Fourteen-lane 4 KiB request capacity versus shared two-way PCIe traffic.

Figure 7: Co-resident serving by request size on one S3 RTX PRO 6000 SE (Llama-3.1). (a) Host-to-host service latency on an 8-SM lane alone (open) and beside 64 batch SMs (filled) versus whole-GPU requests and one Zen 5 Gigatoken thread. (b) PCIe-fed batch throughput versus batch SMs alone and beside an active request lane, with (2) (dashed).

Our evaluation establishes four main findings in section order. First, SieveTok matches plain-text reference token IDs bit-for-bit across all six evaluated BPE families and every verified corpus, server batch, and online request run (§6.1). Second, isolated request lanes serve short requests in under a millisecond beside a full-rate batch stream on the same GPU, though at 4 KiB a warm CPU thread is faster (27 vs. 73–100 µs solo) and a co-resident lane matches it near 64 KiB (§6.2). Third, one eight-GPU server delivers 195–326 GB/s (42–71 billion tokens/s) host-to-host across sustained load and short bursts, or roughly $8$–$13\times$ a 128-core CPU node (§6.3). Fourth, a single GPU exceeds 100 GB/s in kernel throughput on current data-center and workstation GPUs ($13.5$–$19.5\times$ the prior GPU kernel across seven GPU models), answering prompts up to 1 MiB in sub-millisecond median latency with its largest slowdowns on inputs dominated by long pieces (§6.4–§6.5).

### 6.1 Methodology and exactness verification

##### Hardware platforms.

We evaluate SieveTok across five multi-GPU PCIe 5.0 servers, a Grace Hopper node, and a 128-core CPU server (Appendix B). Our primary eight-GPU server **S1** pairs eight RTX PRO 6000 Workstation (WS) GPUs on dedicated PCIe 5.0 links with all 12 DDR5 channels per socket populated, while **S2**–**S5** probe other configurations: 8/12 memory channels per socket (**S2**), four 188-SM RTX PRO 6000 Server Edition (SE) GPUs (**S3**), eight RTX 5090 GPUs (**S4**), and four shared PCIe 5.0 switches (**S5**). **G1** has four GH200 superchips connected via NVLink-C2C, **C1** is a 128-core dual-EPYC 7763 CPU node (DDR4-3200, with matching dual-EPYC nodes for per-core baselines), and single-GPU hosts (**W1**, H200, RTX 4090, A100, A40) test portability.

##### Baselines, workloads, and protocol.

We compare against Hugging Face tokenizers 0.22.2 [6] (exactness oracle), Gigatoken 0.10.0 [31], tiktoken [24], and the prior exact GPU kernel [41] captured as one CUDA graph per batch size (BlockBPE and GPUTOK alter regex pre-tokenization). Six BPE families cover hit-terminating (Llama-3.1, GLM-5.3-Flash, Kimi K3), merge-all (GPT-2, Qwen3 with host NFC, three-split DeepSeek-V4.1-Flash), and mark-absorbing (Kimi K3) rules across OpenWebText, FineWeb [26], a multilingual/code/CJK mix, and adversarial inputs. _Kernel rate_ (K) divides input bytes by summed graph execution time; end-to-end batch throughput measures wall time returning 32-bit IDs to pinned host memory (_host-to-host_, _pinned$\to$pinned_, by default) or keeping IDs on device (_on-GPU_, _pinned$\to$GPU_). Multi-GPU batch results report short-window whole-file passes unless noted as multi-minute continuous runs. Request latency is always host-to-host, reported as service time (from dispatch to completion) or open-loop arrival-to-completion latency.

##### Bit-for-bit exactness and fault isolation.

SieveTok matches Hugging Face reference digests bit-for-bit for all six families across 1.03 TB of FineWeb and OpenWebText, tens of millions of gathered multi-request encodings, and every verified server batch and request run (Appendix B). Malformed UTF-8 or over-bound look-behind walks trigger CPU fallback for affected requests while keeping co-batched requests exact, with zero false triggers on real corpora.

### 6.2 Co-resident isolation and bimodal serving

Figure 8: Multi-GPU server scaling, topology controls, and efficiency. (a) Whole-server DeepSeek-V4.1-Flash host-to-host throughput across dedicated-PCIe (S1–S4), switched-PCIe (S5), and NVLink-C2C (G1, one GPU) hosts versus 128-core CPU baselines (S1 continuous steady state marked). (b) Within-host Llama-3.1 socket, switch, NUMA, and queuing controls. (c) Llama-3.1 energy (J/GB) and throughput per $1,000.

##### Each isolation mechanism removes a distinct tail.

With SMs, work queues, and host I/O all isolated, one lane serves 4 KiB requests at 0.33 ms service p99 beside a 44.3 GB/s batch on 64 SMs (Figure 7a, Figure 7b). On one 188-SM S3 GPU (Figure 7a, Appendix E), without SM partitioning, PCIe-fed batches delay request blocks and raise 4 KiB p99 $3.4$–$4.1\times$. Even highest-priority CUDA streams leave 4 KiB p99 at 0.99 ms beside PCIe batches and 1.71 ms beside on-GPU batches (vs. 0.21–0.29 ms partitioned), because stream priorities only bias which pending blocks launch next, neither preempting running blocks nor reserving SMs. With SM partitions, 8 default queue connections still stall requests up to $\sim$250 ms behind 192 MiB batch graphs, whereas 32 connections bring arrival p99 to $\sim$0.37 ms at this load. Under 32 connections beside a 180-SM batch, shared DMA engines queue short copies at 10.9 ms service p99, whereas SM-mapped host I/O bypasses copy engines and cuts 4 KiB service p99 to 0.35 ms (0.33 ms beside 64 SMs).

##### Long-context latency crossover and SGLang TTFT.

Comparing prompt sizes against one Zen 5 Gigatoken thread (Figure 7a), a warm host thread avoids GPU launch overhead and finishes faster at 4 KiB (27 µs vs. 73 µs on a whole GPU and 0.10–0.22 ms median on an 8-SM lane), reaching parity with a co-resident lane near 64 KiB (the crossover below which hosts with spare cores can keep short turns on CPU, §8) before parallel GPU warps overtake sequential CPU execution by $5$–$10\times$ at 1 MiB (0.55 ms median on a co-resident 8-SM lane vs. 2.7–5.8 ms warm/cold). Replacing SGLang 1.0.0’s default HF tokenizer in-process on an RTX 5090 with cached 32K prefixes drops unloaded Qwen3-8B median TTFT from 46–48 ms to $\sim$25 ms on both Gigatoken and SieveTok, and at 40 requests/s on Qwen3-1.7B avoids tokenizer-thread saturation (1.63 s on HF vs. 27.9 ms on Gigatoken and 29.8 ms on SieveTok). Both remove the tokenizer bottleneck from single-node TTFT; SieveTok does so without a persistent cache.

##### Multi-lane throughput and why bimodal traffic needs dual paths.

On one S1 GPU under open-loop Poisson arrivals, fourteen 8-SM lanes sustain $\sim$40,000 4 KiB requests/s near 0.5 ms arrival p99 beside a 50 GB/s batch stream. On S3, varying background PCIe traffic without batch kernels shows that the shared link, rather than SM compute, bounds lane capacity (Figure 7b). On a bimodal stream mixing 4 KiB to 1 MiB requests ($\text{p99}\leq 1$ ms short, $\leq 10$ ms long), any single batching window faces a dilemma. A short window ($W=0.5$ ms) pushes short-request p99 past 1 ms above 6 GB/s, whereas a multi-millisecond window misses the 1 ms target outright. SieveTok’s dual path (§5.2, $W=5$ ms) lifts single-GPU capacity $4\times$ to 24 GB/s (matching a 128-core DeepSeek CPU pool on this mixed stream, §6.3) and reaches 165 GB/s across eight independent S1 GPUs ($6.6\times$ that pool’s offered capacity).

### 6.3 Multi-GPU server scaling and efficiency

Table 1: Short-window whole-file throughput (GB/s) with DeepSeek-V4.1-Flash on OpenWebText (dynamic queue, input bytes/wall time), grouped by output contract with DDR5 channels/socket and two-way DMA probe (GB/s; ‘–’ marks unmeasured cells).

|                                                   | GPUs  |       |       |           |
| ------------------------------------------------- | ----- | ----- | ----- | --------- |
| server (ch./sock, 2-way DMA)                      | 1     | 2     | 4     | 8         |
| _pinned$\to$pinned (serving form, $b=1.86$)_      |       |       |       |           |
| S1: 8$\times$PRO 6000 WS (12/12, 659)             | 48.1  | 96.4  | 188.3 | 326.1^_b_ |
| S2: 8$\times$PRO 6000 WS (8/12, 363)              | 45.4  | –     | –     | 221.6     |
| S5: 8$\times$PRO 6000 SE, 4 sw^_a_ (12/12, 402)   | 45.6  | 90.8  | 177.0 | 198.2     |
| S4: 8$\times$RTX 5090 (12/12, 656)                | 43.9  | –     | –     | 336.4     |
| S3: 4$\times$PRO 6000 SE (6/12, 354)              | 48.3  | 95.4  | 169.9 | –         |
| G1: 4$\times$GH200 (NVLink-C2C)                   | 88.8  | –     | –     | –         |
| _pinned$\to$GPU (tokens kept on device, $b=1.0$)_ |       |       |       |           |
| S1: 8$\times$PRO 6000 WS (12/12, 659)             | 56.7  | 113.2 | 226.2 | 449.5^_b_ |
| S5: 8$\times$PRO 6000 SE, 4 sw^_a_ (12/12, 402)   | 57.4  | 114.7 | 229.0 | 229.7     |
| S3: 4$\times$PRO 6000 SE (6/12, 354)              | 57.4  | 114.3 | 227.0 | –         |
| G1: 4$\times$GH200 (NVLink-C2C)                   | 100.9 | 203.1 | 406.8 | –         |

^*a*S5 2/4G: 1 card/sw (2 cards/1 sw: 51.6/57.7 GB/s pin$\to$pin/GPU). ^*b*S1 cont. queue, steady (DeepSeek, Appendix G): 194.8/377.6 GB/s copied back/GPU.

Table 2: Tokenizer families on OpenWebText (newest first). SieveTok: single-GPU kernel rate (K) and closed-loop 1 MiB p50 on S3 RTX PRO 6000 SE (Kimi K3 on W1, ^_b_). CPU: best 1–128T packed C1 1-call ($\sim$1 MiB HF/tiktoken blocks; per-core in §6.3) and Gigatoken’s 144c report (n.r.: not reported).

|                     | SieveTok  |           | Gigatoken, GB/s |         | HF    | tiktok. |
| ------------------- | --------- | --------- | --------------- | ------- | ----- | ------- |
| family              | K, GB/s   | 1 MiB, µs | 144c            | 128c    | GB/s  | GB/s    |
| DeepSeek-V4.1-Flash | 121.9     | 201       | n.r.            | 15.3    | 0.025 | N/A     |
| GLM-5.3-Flash       | 125.4     | 203       | n.r.            | 14.6    | 0.052 | N/A     |
| Kimi K3             | 134.7^_b_ | 257^_b_   | n.r.            | N/A^_c_ | 0.038 | 0.139   |
| Qwen3               | 125.2     | 336^_a_   | 22.16           | 14.9    | 0.027 | N/A     |
| Llama-3.1           | 126.3     | 202       | 22.15           | 16.9    | 0.047 | 0.143   |
| GPT-2               | 120.9     | 209^_a_   | 24.53           | 16.4    | 0.025 | 0.140   |

^*a*2nd S3 card (Llama: 204 µs; Qwen3 w/ host NFC). ^*b*W1 RTX 5090 (Llama: 142.8 GB/s, 256 µs). ^*c*Gigatoken 0.10.0 fails Kimi K3.

##### Host links and memory channels set server throughput.

SieveTok scales dedicated-link servers S1 and S4 to 326.1 and 336.4 GB/s host-to-host (449.5 GB/s on-GPU on S1) and four GH200s on G1 linearly to 406.8 GB/s on-GPU (Table 1, Figure 8a–b). Within-host controls (Figure 8b) illustrate each term of (1): sharing four PCIe switch uplinks across eight GPUs on S5 caps host-to-host rate at 198.2 GB/s (229.7 GB/s on-GPU), 8/12-channel S2 plateaus at 221.6 GB/s, and remote-NUMA placement on S4 loses 70 %.

##### Burst duty cycles vs. continuous multi-minute queue saturation.

Testing S1 under both bursty serving surges and continuous multi-minute feeding separates short-burst capacity from sustained throughput. Across 14 minutes of 0.85 s bursts at 24 % duty (vs. 0.15 s passes in Table 1), eight-GPU S1 averages 337 GB/s per burst without drop; under uninterrupted multi-minute feeding, host-to-host throughput settles after $\sim$75 s at 194.8 GB/s (377.6 GB/s on-GPU). Both output modes settle at 360–380 GB/s of aggregate host$\leftrightarrow$GPU DMA traffic with GPU clocks unchanged, consistent with a host-side limit outside container visibility. Four GPUs already settle at 191–194 GB/s, matching eight, and in per-32 MiB request-service traces kernel times stay unchanged while D2H copies take $\sim$55 % longer, pointing to host transfers rather than GPU compute.

##### Comparison with 128-core CPU servers and cluster-scale implications.

On 128-core C1-type nodes, 128 per-core Gigatoken processes on fresh 1 MiB blocks sustain 24.1 GB/s on DeepSeek-V4.1-Flash and 35.9 GB/s on Llama-3.1. With table probes kept in GPU memory and only $\sim$1.9 B of host traffic per input byte, eight-GPU S1 delivers $13.5\times$ DeepSeek’s 128-core batch rate in bursts and $8.1\times$ in continuous steady state, operating in stateless bounded memory rather than persistent per-worker word caches that grow with unseen text. At 42–71 billion tokens/s (194.8–326.1 GB/s), one eight-GPU server’s raw exact throughput suffices in principle to cover the aggregate single-pass tokenization bandwidth of a large inference cluster.

##### Energy, cost, and end-to-end corpus ingestion.

With tokens on GPU, GPU boards spend about 4–5 J/GB versus 13–25 J/GB on 128-core CPU packages, and throughput per $1,000 reaches 2.0–9.2 GB/s (device-out) versus $\sim$1 GB/s on a 16-DIMM CPU host (Figure 8c). Reading 16 compressed FineWeb shards (51.9 GB text), tokenizing them, and writing token files on S4 finishes in 6.87 s on eight GPUs versus 8.05 s on S4’s 192 host CPU cores while cutting host CPU time by over two-thirds.

### 6.4 Engine breakdown and portability

Figure 9: Engine breakdown and portability (Llama-3.1, OpenWebText). (a) Single-GPU build-up on one S3 RTX PRO 6000 SE over the prior GPU kernel’s earlier-session floor (6.78 GB/s), leave-one-out drops, and two-pipeline rate. (b) Kernel throughput across seven GPUs relative to RTX 5090 alongside integer step rate and DRAM bandwidth ($13.5$–$19.5\times$ the prior GPU kernel).

##### Family generality and stage build-up.

Across all six families (Table 2), batch kernel throughput stays within 6 % of Llama-3.1 per GPU and closed-loop 1 MiB median latency spans 201–336 µs. On Llama-3.1, single-GPU kernel throughput reaches 145.6, 126.3, and 100.9 GB/s on RTX 5090, RTX PRO 6000 SE, and GH200 ($19.5\times$, $18.6\times$, and $13.5\times$ the prior GPU kernel, while PCIe host-to-host is link-bound near 48 GB/s on S3). In Figure 9(a) (§4), bit-parallel splitting, the L2 fast path, and length-grouped warps lift throughput from the prior GPU kernel’s 6.78 GB/s to 84.3 GB/s ($12.4\times$). Adding stateless miss deduplication, parallel 129 B–1 KiB merges, and fused GDDR emission adds another 50 % to reach 126.8 GB/s.

##### Cross-architecture portability.

Compiled from one CUDA source across seven GPU models, SieveTok spans 40.5–145.6 GB/s ($13.5$–$19.5\times$ the prior GPU kernel) and tracks integer instruction-issue rate rather than DRAM bandwidth (Figure 9b). Most directly, H200’s $+17.5$ % HBM bandwidth over an identical-clock GH200 adds only $+3.3$ % kernel throughput (100.9 to 104.2 GB/s), confirming §3.1’s warp-issue roofline. Hardware counters on a 192 MiB batch confirm that SieveTok cuts warp instructions/B $8.0$–$8.3\times$ to 5.2–5.3 (inside our 5–9 budget) and device DRAM traffic $13$–$17\times$ to 6.1–8.2 B/B on an RTX 5090 and a GH200 (Appendix C).

### 6.5 Input-structure boundaries

Figure 10: Input-structure boundaries (Llama-3.1, kernel rate K). (a) Throughput as text structure weakens on RTX 5090 (circles) and GH200 (diamonds), dedup on/off (filled/open); band: web text. (b) Extra kernel time per 32 MiB batch from one injected long piece across three GPUs (slope-1 guide).

Because SieveTok’s fast path exploits natural-text skew (§3.2), Figure 10 removes each text property while maintaining 100 % exactness. Structured non-prose text (digits, mixed CRLF, Latin-1, emoji) still sustains 75–168 GB/s, and injecting a long repeated-pattern outlier into a 32 MiB batch (Figure 10b) adds only $\sim$4–6 µs/KiB. By contrast, inputs dominated by very long pieces (such as unbroken runs or unpunctuated CJK text, whose letter runs span hundreds of bytes under Llama-3.1’s rule) bypass the fast path at 0.4–0.7 GB/s (Figure 10a).

## 7 Related Work

##### CPU, parallel, and stateful tokenizers.

Regex-and-merge CPU libraries [6, 24] serialize regexes and priority merges per thread, while table-driven CPU engines [31, 10] cache repeats per worker (§2.2); SieveTok instead resolves hits via a static L2 sieve and deduplicates misses per batch in bounded memory. GitHub’s linear-time BPE [36] tracks suffix candidates serially, and prior studies formalize BPE semantics and compare inference methods [44, 1, 35]. Chunk-parallel CPU tokenizers reconcile block boundaries [34] or split text on special markers [5], whereas incremental and stateful schemes reuse prefix or turn state [8, 40, 41], complementing SieveTok.

##### GPU tokenizers and intra-GPU sharing.

BlockBPE [39] omits regex pre-tokenization, GPUTOK [9] replaces family regexes with simplified byte-level rules and cuts long inputs into fixed host chunks relative to its own CPU reference, and cuDF runs BERT WordPiece [30]. TokTier’s exact GPU kernel [41] assigns each piece to a thread, warp, or thread block and selects non-overlapping merges within a warp using a 128-bit bitmask. SieveTok generalizes even-parity merges across 16,384-position windows to pieces of any length, and cuts profiled warp instructions per byte by $\sim 8\times$ using bitwise regex matching [12, 19], decoupled look-back [17], an L2 vocabulary sieve checked offline, and per-batch deduplication. Beyond CUDA streams, MPS, or Green Contexts with default queue limits [21, 22], SieveTok pairs a raised queue-connection limit with direct SM-mapped host I/O and a NUMA-aware host data plane for serving [11, 42].

## 8 Discussion and Conclusion

##### Deployment modes.

Operators with spare host cores can route tiny requests to CPUs and keep GPUs for long prompts and batches, yet serving all three in one stateless GPU runtime avoids per-worker CPU word caches and CPU/GPU split-scheduling. A request lane could also run beside a model on a serving node; in SGLang, the whole-GPU engine added under 1 GB of VRAM. Full 192 MiB dual-pipeline workers suit a dedicated multi-GPU tier with multi-NIC ingress and routing.

##### Limitations and operational boundaries.

Five boundaries remain. New regex families need compiled bitmasks and differential oracle checks. Inputs dominated by very long pieces fall below 1 GB/s (§6.5). An over-bound Kimi K3 look-behind walk or invalid UTF-8 routes affected requests to CPU while keeping co-batched requests exact. Multi-node ingress and cross-GPU routing lie outside our single-server scope. Finally, S1’s continuous-load slowdown remains unexplained (§6.3).

##### Conclusion.

Exact GPU tokenization is bound not by HBM bandwidth (SieveTok uses $<25\,\%$ on GH200), but by a cascade of per-byte warp instructions, host byte amplification, and intra-GPU queue and DMA contention. By resolving common hits on an L2 fast path verified offline and harvesting feed-idle SMs into isolated request lanes, SieveTok delivers hundreds of GB/s of stateless, exact batch throughput alongside sub-millisecond median latency up to 1 MiB and low tail latency for short requests.

##### AI agent disclosure.

We used AI agents to assist in running experiments and analyzing results.

## References

[1] Martin Berglund and Brink van der Merwe. Formalizing BPE tokenization. In _Proceedings of the 13th International Workshop on Non-Classical Models of Automata and Applications (NCMA)_, 2023. arXiv:2309.08715.
[2] BerriAI. LiteLLM: Completion token usage and cost (token_counter) and router pre-call checks. `https://docs.litellm.ai/docs/completion/token_usage`, 2026. Router pre-call checks: `https://docs.litellm.ai/docs/routing`; accessed 2026-10-26.
[3] DeepSeek-AI. Day 6: One more thing, DeepSeek-V3/R1 inference system overview. `https://github.com/deepseek-ai/open-infra-index`, 2025. Open Source Week, February 28, 2025.
[4] DeepSeek-AI. DeepSeek V4.1 Flash inference deployment Q&A (DeepInfer repository). `https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/doc/inference_deployment_qa.md`, 2026. October 20, 2026; accessed 2026-10-28.
[5] DeepSeek-AI. DeepSeek V4.1 Flash large-scale inference deployment practice. `https://zhuanlan.zhihu.com/p/2095560295930508953`, 2026. Zhihu article, in Chinese, October 20, 2026; accessed 2026-10-28.
[6] Hugging Face. Tokenizers: Fast state-of-the-art tokenizers optimized for research and production. `https://github.com/huggingface/tokenizers`, 2019. Version 0.22.2 used as the reference implementation.
[7] Hakan Inan, Kartikeya Upasani, Jianfeng Chi, Rashi Rungta, Krithika Iyer, Yuning Mao, Michael Tontchev, Qing Hu, Brian Fuller, Davide Testuggine, and Madian Khabsa. Llama guard: LLM-based input-output safeguard for human-AI conversations. arXiv:2312.06674, 2023.
[8] Shenghu Jiang and Ruihao Gong. Incremental BPE tokenization. In _Proceedings of the 43rd International Conference on Machine Learning (ICML)_, 2026. arXiv:2605.30813.
[9] Venu Gopal Kadamba and Kanishkha Jaisankar. GPUTOK: GPU accelerated byte level BPE tokenization. arXiv:2603.02597, 2026.
[10] Alon Kejzman, Omri Berkovitch, Biswa Ranjan Panda, Itay Neeman, and Omer Landau. Reducing TTFT by CPUMaxxing tokenization. `https://www.crusoe.ai/resources/blog/reducing-ttft-by-cpumaxxing-tokenization`, 2026. Crusoe blog, March 16, 2026; fastokens, `https://github.com/crusoecloud/fastokens`.
[11] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)_, pages 611–626, 2023.
[12] Geoff Langdale and Daniel Lemire. Parsing gigabytes of JSON per second. _The VLDB Journal_, 28(6):941–960, 2019.
[13] Jeffrey Li, Alex Fang, Georgios Smyrnis, Maor Ivgi, Matt Jordan, Samir Gadre, Hritik Bansal, Etash Guha, Sedrick Keh, Kushal Arora, Saurabh Garg, Rui Xin, Niklas Muennighoff, Reinhard Heckel, Jean Mercat, Mayee Chen, Suchin Gururangan, Mitchell Wortsman, Alon Albalak, Yonatan Bitton, Marianna Nezhurina, Amro Abbas, Cheng-Yu Hsieh, Dhruba Ghosh, Josh Gardner, Maciej Kilian, Hanlin Zhang, Rulin Shao, Sarah Pratt, Sunny Sanyal, Gabriel Ilharco, Giannis Daras, Kalyani Marathe, Aaron Gokaslan, Jieyu Zhang, Khyathi Chandu, Thao Nguyen, Igor Vasiljevic, Sham Kakade, Shuran Song, Sujay Sanghavi, Fartash Faghri, Sewoong Oh, Luke Zettlemoyer, Kyle Lo, Alaaeldin El-Nouby, Hadi Pouransari, Alexander Toshev, Stephanie Wang, Dirk Groeneveld, Luca Soldaini, Pang Wei Koh, Jenia Jitsev, Thomas Kollar, Alexandros G. Dimakis, Yair Carmon, Achal Dave, Ludwig Schmidt, and Vaishaal Shankar. DataComp-LM: In search of the next generation of training sets for language models. In _Advances in Neural Information Processing Systems 37 (NeurIPS), Datasets and Benchmarks Track_, pages 14200–14282, 2024.
[14] Yuhan Liu, Yihua Cheng, Jiayi Yao, Yuwei An, Xiaokun Chen, Shaoting Feng, Yuyang Huang, Samuel Shen, Rui Zhang, Kuntai Du, and Junchen Jiang. LMCache: An efficient KV cache layer for enterprise-scale LLM inference. arXiv:2510.09665, 2025.
[15] Llama Team, AI @ Meta. The Llama 3 herd of models. arXiv:2407.21783, 2024.
[16] llm-d Project. llm-d: Precise prefix-cache aware routing (guide and architecture notes). `https://github.com/llm-d/llm-d/tree/d5e53624ca354290b48323a3786b4a9bba836e0b/guides/precise-prefix-cache-routing`, 2026. Accessed 2026-10-26.
[17] Duane Merrill and Michael Garland. Single-pass parallel prefix scan with decoupled look-back. Technical Report NVR-2016-002, NVIDIA, 2016.
[18] Microsoft. Azure API management policy reference: llm-token-limit. `https://learn.microsoft.com/en-us/azure/api-management/llm-token-limit-policy`, 2026. Accessed 2026-10-26.
[19] Tobias Mühlbauer, Wolf Rödiger, Robert Seilbeck, Angelika Reiser, Alfons Kemper, and Thomas Neumann. Instant loading for main memory databases. _Proceedings of the VLDB Endowment_, 6(14):1702–1713, 2013.
[20] Elon Musk. Post on X, September 25, 2026: Colossus 2 is 110k GB200 and 440k GB300. `https://x.com/elonmusk/status/2103329761690865846`, 2026. Reported by J. Morales, Tom’s Hardware, syndicated on Yahoo Tech, September 25, 2026, `https://tech.yahoo.com/ai/articles/elon-musks-spacexai-add-another-154000947.html`; accessed 2026-10-27.
[21] NVIDIA. CUDA C++ programming guide: CUDA graphs. `https://docs.nvidia.com/cuda/cuda-c-programming-guide/`, 2025.
[22] NVIDIA. CUDA driver API reference manual: Green contexts. `https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html`, 2026. CUDA 13.4; accessed 2026-10-26.
[23] NVIDIA. NVIDIA Dynamo documentation: Router design (KV-aware routing). `https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/router/router-design`, 2026. Source commit ee0120922 of `https://github.com/ai-dynamo/dynamo`; accessed 2026-10-26.
[24] OpenAI. tiktoken: A fast BPE tokeniser for use with OpenAI’s models. `https://github.com/openai/tiktoken`, 2023.
[25] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini. Splitwise: Efficient generative LLM inference using phase splitting. In _Proceedings of the 51st ACM/IEEE Annual International Symposium on Computer Architecture (ISCA)_, pages 118–132, 2024.
[26] Guilherme Penedo, Hynek Kydlíček, Loubna Ben Allal, Anton Lozhkov, Margaret Mitchell, Colin Raffel, Leandro Von Werra, and Thomas Wolf. The FineWeb datasets: Decanting the web for the finest text data at scale. In _Advances in Neural Information Processing Systems 37 (NeurIPS), Datasets and Benchmarks Track_, 2024. arXiv:2406.17557. 15 trillion tokens, 96 Common Crawl snapshots, 44 TB on disk.
[27] Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, and Xinran Xu. Mooncake: Trading more storage for less computation — a KVCache-centric architecture for serving LLM chatbot. In _23rd USENIX Conference on File and Storage Technologies (FAST)_, pages 155–170. USENIX Association, 2025.
[28] Qwen Team. Qwen3 technical report. arXiv:2505.09388, 2025.
[29] Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, and Ilya Sutskever. Language models are unsupervised multitask learners. OpenAI technical report, 2019.
[30] RAPIDS AI. Preprocess your training data at lightspeed with our GPU-based tokenizer for BERT language models. RAPIDS AI blog, `https://medium.com/rapids-ai/preprocess-your-training-data-at-lightspeed-with-our-gpu-based-tokenizer-for-bert-language-models-561cf9c46e15`, 2020.
[31] Marcel Rød. Gigatoken: SIMD and cache hierarchies for 1000x faster byte-pair encoding tokenization on modern CPUs. `https://github.com/marcelroed/gigatoken`, 2026. Published throughput table from version 0.9.0, commit 0d9765fa (July 23, 2026): 2$\times$ AMD EPYC 9565 (144 cores), OpenWebText sample 11.9 GB. Our measurements use version 0.10.0.
[32] Rico Sennrich, Barry Haddow, and Alexandra Birch. Neural machine translation of rare words with subword units. In _Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (ACL)_, pages 1715–1725, 2016.
[33] SGLang Project. sgl-router: a KV-aware router for SGLang engines (README and REFERENCE). `https://github.com/sgl-project/sglang/tree/e1c4b273afd94f1a7c4ff7e311b328f441ad9a6b/sgl-router`, 2026. Commit e1c4b273a, accessed 2026-10-26.
[34] Wei Shao, Lingchao Zheng, Pengyu Wang, Peizhen Zheng, Jun Li, and Yuwei Fan. LoPT: Lossless parallel tokenization acceleration for long context inference of large language model. In _Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL)_, 2026. arXiv:2511.04952.
[35] Omri Uzan, Craig W. Schmidt, Chris Tanner, and Yuval Pinter. Greed is all you need: An evaluation of tokenizer inference methods. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL)_, 2024. arXiv:2403.01289.
[36] Hendrik van Antwerpen and Alexander Neubeck. So many tokens, so little time: Introducing a faster, more flexible byte-pair tokenizer. GitHub Engineering Blog, `https://github.blog/ai-and-ml/llms/so-many-tokens-so-little-time-introducing-a-faster-more-flexible-byte-pair-tokenizer/`, 2024.
[37] vLLM Project. Automatic prefix caching (vLLM design documentation). `https://docs.vllm.ai/en/latest/design/prefix_caching.html`, 2026. Accessed 2026-10-26.
[38] xAI. Colossus. `https://x.ai/colossus`, 2024. About 100,000 NVIDIA H100 GPUs, built in 122 days, online in 2024; accessed October 2026.
[39] Amos You. BlockBPE: Parallel BPE tokenization. arXiv:2507.11941, 2025. ES-FoMo Workshop at ICML 2025.
[40] Zhenyu Zhang and Zhichao Cao. Delta tokenizer: Reference-identical tokenization of session deltas and segment-parallelism for long prompts on multicore CPUs. arXiv:2610.19801, 2026.
[41] Zhenyu Zhang and Zhichao Cao. TokTier: Exact stateful CPU+GPU tokenization for agentic LLM serving. arXiv:2607.29678, 2026.
[42] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. SGLang: Efficient execution of structured language model programs. In _Advances in Neural Information Processing Systems 37 (NeurIPS)_, pages 62557–62583, 2024.
[43] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_, pages 193–210. USENIX Association, 2024.
[44] Vilém Zouhar, Clara Meister, Juan Luis Gastaldi, Li Du, Tim Vieira, Mrinmaya Sachan, and Ryan Cotterell. A formal perspective on byte-pair encoding. In _Findings of the Association for Computational Linguistics: ACL 2023_, 2023. arXiv:2306.16837.

## Appendix A Illustrative Cluster Demand Estimates

How much is that for one inference cluster? One DeepSeek serving cluster served 155 trillion tokens a day in October 2026 [4] ($\sim$99 % prompt tokens inferred from 1.5 million prefill vs. 14 thousand decode tokens/s/GPU at similar prefill and decode GPU counts [5]), with prompts of 77 thousand tokens on average, 96 % of them hits in the KV cache [5]. The cache spares the GPUs that work but not the tokenizer, since the cache is looked up by token ids; using total tokens as a prompt proxy at four assumed bytes/token, the cluster’s prompts are about 7.2 GB/s of text to tokenize, and 36 GB/s with each request tokenized up to five times on its way through the serving stack. That 155-trillion-token daily volume is 255 times the 608 billion input tokens/day processed across an average of 1,814 H800 GPUs in DeepSeek’s February 2025 fleet [3], and the intake per GPU grew with it: a prefill GPU of the 2026 cluster processes 1.5 million prompt tokens per second including cache hits, and at four bytes per token with as many decode GPUs as prefill GPUs that is 3.0 MB/s of text per GPU, about 190 times the 15.5 KB/s of 2025. Sites are also far larger than one cluster: one operator ran about 100,000 GPUs at one site in 2024 [38], reported 550,000 in use at a second site in September 2026, and plans 1.2 million [20]. Even at the 2025 intake per GPU, a floor, 100,000 GPUs need 7.8 GB/s of text tokenized, sustained, 400,000 need 31 and 1.2 million 93, and if every GPU prefilled at the 2025 rate, 100,000 GPUs would need 13 to 18 GB/s and 400,000 52 to 74. Google’s traffic over all its products, input and output tokens together, gives 24 GB/s at five tokenizations (Table S1).

Table S1: Tokenization demand of inference clusters against one server, GB/s of text at four bytes per token.

| demand                                        | once                                                | $\times 5$ |
| --------------------------------------------- | --------------------------------------------------- | ---------- |
| DeepSeek, one cluster, Oct. 2026              | 7.2                                                 | 36         |
| DeepSeek, fleet, Feb. 2025                    | 0.028                                               | 0.14       |
| _at the 2025 intake per GPU (floors)_         |                                                     |            |
| 100,000 GPUs (one site, 2024)                 | 1.55                                                | 7.8        |
| every GPU prefilling                          | 2.6–3.7                                             | 13–18      |
| 400,000 GPUs                                  | 6.2                                                 | 31         |
| every GPU prefilling                          | 10.4–14.7                                           | 52–74      |
| 550,000 GPUs (a second site, Sept. 2026)      | 8.5                                                 | 43         |
| 1.2 million GPUs (the same operator, planned) | 18.6                                                | 93         |
| Google, all products, May 2026                | 4.9                                                 | 24         |
| supply, measured                              | GB/s                                                |            |
| C1, Gigatoken whole-file, 128 cores           | 19.3 / 15.3 64T sust. (15.3 DS 1-call)              |            |
| C1-type, 128-proc fresh batch (1 MiB)         | 35.9 (24.1 DS; 32.2 / 22.2 doc feed)                |            |
| C1-type, 127-worker pool (offered cap.)       | 36 sm, 42 mix/lg (25.0 DS [22.5: 3/3 small, mixed]) |            |
| S3, 4$\times$RTX PRO 6000 SE                  | 170.8 (169.9 DS)                                    |            |
| S5, 8$\times$RTX PRO 6000 SE (4 sw)           | 199.3 (198.2 DS)                                    |            |
| S2, 8$\times$RTX PRO 6000 WS (8/12 ch)        | 222.8 (221.6 DS)                                    |            |
| S1, 8$\times$RTX PRO 6000 WS (12/12 ch)       | 327.1 / 326.1 DS burst (194.8 DS cont. queue)       |            |
| S4, 8$\times$RTX 5090 (12/12 ch)              | 339.3 (336.4 DS)                                    |            |

## Appendix B Machines, Exactness Verification, and Protocol

Table S2 lists the machines and their short names. Three GPU architectures carry the evaluation: the RTX 5090 (Blackwell, 170 SMs, 32 GB GDDR7, 1.7 TB/s measured), the RTX PRO 6000 Blackwell Workstation and Server Editions (188 SMs, 96 GB GDDR7, ECC on SE, 1.5 TB/s measured) and the GH200 (Hopper, 132 SMs, 96 GB HBM3, 3.8 TB/s measured). An RTX 4090, an H200 (the GH200’s chip with 17.5 % more bandwidth), an A100-40GB and an A40, one card each, extend the cross-architecture study. Kimi K3 and GLM-5.3-Flash use 164K-entry vocabularies, Qwen3 151K entries with Unicode normalization, and DeepSeek-V4.1-Flash 128K entries with three sequential split patterns.

Table S2: Machines and their short names. Every card has its own PCIe 5.0 $\times$16 link except on S5, whose eight cards sit in pairs behind four Gen5 switches (four $\times$16 uplinks), and on G1, where each Grace CPU reaches its GPU over NVLink-C2C.

| name | GPUs                         | CPUs                         | cores               | host memory                    | layout                          |
| ---- | ---------------------------- | ---------------------------- | ------------------- | ------------------------------ | ------------------------------- |
| W1   | 1$\times$RTX 5090            | Core Ultra 9 285K            | 24                  | DDR5, 2 ch.                    |                                 |
| W2   | 1$\times$RTX 5090            | Ryzen 9 9950X (Zen 5)        | 16                  | DDR5, 2 ch.                    |                                 |
| S1   | 8$\times$RTX PRO 6000 WS^_a_ | 2$\times$EPYC 9554 (Zen 4)   | 2$\times$64, SMT    | DDR5, 1,511 GiB, 12 ch./socket | NPS1, 4 cards per socket        |
| S2   | 8$\times$RTX PRO 6000 WS^_a_ | 2$\times$EPYC 9474F (Zen 4)  | 2$\times$48         | DDR5, 755 GiB, 8/12 ch./socket | NPS1, 4 cards per socket        |
| S3   | 4$\times$RTX PRO 6000 SE^_a_ | 2$\times$EPYC 9115 (Zen 5)   | 2$\times$16, no SMT | DDR5, 755 GiB, 6/12 ch./socket | 2 cards per socket              |
| S4   | 8$\times$RTX 5090            | 2$\times$EPYC 9B14 (Zen 4)   | 2$\times$96, no SMT | DDR5, 755 GiB, 12 ch./socket   | NPS4, 1 card per domain         |
| S5   | 8$\times$RTX PRO 6000 SE^_a_ | 2$\times$EPYC 9575F (Zen 5)  | 2$\times$64, SMT    | DDR5, 1,511 GiB, 12 ch./socket | 4 Gen5 switches, 2 cards/uplink |
| G1   | 4$\times$GH200               | 4$\times$Grace (Neoverse V2) | 4$\times$72         | LPDDR5X per Grace              | NVLink-C2C                      |
| C1   | none                         | 2$\times$EPYC 7763 (Zen 3)   | 2$\times$64, no SMT | DDR4-3200, 8 ch./socket        |                                 |

^*a*RTX PRO 6000 Blackwell Workstation Edition (WS, 500 W cap on S1, 600 W on S2) and Server Edition (SE, ECC on; 450 W on S3, 600 W cap on S5).

##### Exactness ledger.

Table S3: Exactness checks per tokenizer family on batches, against Hugging Face tokenizers with added tokens disabled. Every cell has zero mismatches.

| family              | pre-tokenizer             | windows | corpora | OWT             | FineWeb | tokens              |
| ------------------- | ------------------------- | ------- | ------- | --------------- | ------- | ------------------- |
| DeepSeek-V4.1-Flash | 139,476                   | 10,100  | 1.8 GB  | 11.9 GB         | 1.03 TB | $3.35\times 10^{9}$ |
| GLM-5.3-Flash       | Llama rules               | 10,100  | 1.8 GB  | 11.9 GB         | 1.03 TB | $3.33\times 10^{9}$ |
| Kimi K3             | 105,061                   | 10,100  | 1.8 GB  | 11.9 GB         | 1.03 TB | $3.31\times 10^{9}$ |
| Qwen3               | 137,630                   | 10,100  | 1.8 GB  | 11.9 GB         | 1.03 TB | $3.41\times 10^{9}$ |
| Llama-3.1           | $1.4\times 10^{8}$ pieces | –       | –       | 11.9 GB, 7 GPUs | 1.03 TB | $2.57\times 10^{9}$ |
| GPT-2               | 139,926                   | 10,100  | 1.8 GB  | 11.9 GB         | 1.03 TB | $4.00\times 10^{9}$ |

The OpenWebText pass runs with deduplication on and off ($1.35\times 10^{12}$ unique family-reference tokens verified across the six 1.03 TB FineWeb runs; Table S3 adds $>10^{5}$ pre-tokenizer strings on each of the four non-Llama/non-GLM families, $1.4\times 10^{8}$ pieces on Llama-3.1, and Llama-3.1’s regex shared by GLM-5.3-Flash). Each 1.03 TB pass spans 317 shards (5,389 batches, $1.031\times 10^{12}$ B) with deduplication on and off (10,778 graph runs/family vs. chunked HF 0.22.2, verified 51/51 equal to whole-batch HF on three shards; GPT-2 cuts after `\n` only between printable non-space ASCII bytes). Kimi K3, GLM-5.3-Flash, Qwen3-8B, GPT-2, and a Llama-3.1 control ran on the current engine across four RTX PRO 6000 SE GPUs, while DeepSeek-V4.1-Flash uses the earlier batch freeze. Kimi K3’s walk bound was tested on purpose: absorption chains built past the bound (combining-mark runs, punctuation–mark alternations, contraction and Han-numeral chains) inside random text raised the device flag in 200 of 200 cases, and the flagged input is then tokenized by the reference on the CPU; chains below the bound, and the 14.9 GB of distinct text of these checks, leave the flag clear and match the reference. The instance that gathers requests matches the reference request by request for all six families: $1.67\times 10^{7}$ requests at the pre-tokenizer (directed cases at character-class pairs across a boundary, empty and one-byte requests, boundaries on lane, warp and tile seams, fuzzed groups, and groups in which one request carries invalid UTF-8 and is flagged while the others stay exact), $4.56\times 10^{6}$ through the whole engine, and the 77,064 requests of the first batch of every load run. Partitioning a card changes no output: every request of the request-lane and co-residence runs matches both the reference and the output of the whole card.

##### Batches.

The 11.9 GB OpenWebText file is cut into 60 batches by taking 192 MiB and moving the cut back to the nearest UTF-8 character boundary, so no batch splits a character; the plan has a content hash, and the engine and the reference consume the same batches. The batch capacity of SieveTok is $2^{28}$ bytes less 4 KiB, because piece offsets are packed into 28 bits of the deduplication key.

##### Kernel timing (K).

For each batch the input is read into pinned host memory and copied to the device outside the timed region; the CUDA graph for that batch size is captured once and warmed before timing; each batch is then replayed once between two CUDA events. The whole-file number is the sum of bytes over the sum of per-batch event times, and the per-batch distribution is reported as 10th, 50th and 90th percentiles. Stage times come from Nsight Systems with per-node graph tracing (kernel sums per replay); instruction and DRAM counts come from Nsight Compute on one batch.

##### Queue timing.

One process drives each GPU. The reported number is total bytes over the wall time from the earliest start to the last completion, the median of the timed repetitions after a warm one.

##### Exactness gates.

Before any number of a session counts, the session runs the fixed gate inputs, the synthetic battery and every whole-file batch: each batch’s token count and stream digest must equal the reference’s digests for the same bytes. Any mismatch stops the run.

## Appendix C Characterization Details

##### The published GPU kernel.

The prior exact GPU kernel [41], from its public release and run as one CUDA graph per batch size, is the GPU baseline of this paper. It keeps the regex semantics and matches the reference, and it assigns each short piece to a thread that looks it up and, on a miss, merges it, with warps and blocks for longer ones. On OpenWebText it reaches 7.48 GB/s on an RTX 5090, 7.46 on a GH200 and 7.67 on an H200, although the RTX 5090 issues warp instructions at 1.9 times the rate of the other two and the GH200 has 2.2 times its bandwidth (Table S5); it reaches 6.78 GB/s on an RTX PRO 6000 and falls with the slower cards, to 2.33 GB/s on an A40. On the fast cards its rate follows neither resource. Profiled on the GH200 it executes 42.2 warp instructions and moves 108 DRAM bytes per input byte, the same shape as on the RTX 5090; its two streaming passes do speed up with the bandwidth, but its short-piece stage and its emission, which keep the memory pipeline 21 to 32 % busy, slow down with the lower issue rate, and the batch takes the same 24 ms.

A profile of one 192 MiB batch with the input already on an RTX 5090 shows where its time goes. It executes 43.3 warp instructions and moves 103 bytes of DRAM traffic per input byte, 8.3 times the instructions and 17 times the DRAM traffic of SieveTok on the same card, and it takes 18.4 times as long; an RTX PRO 6000 gives the same instruction and DRAM counts within one percent. The prior GPU kernel also moves 103 DRAM bytes per input byte against 6.1 for SieveTok. Three parts of the kernel account for this. UTF-8 decoding and pre-tokenization take 38 % of the time and move 62.8 DRAM bytes per input byte, because they keep 32-bit code points and offsets per character; these kernels keep the memory pipeline 81 to 83 % busy while they issue in 12 to 14 % of their slots. The merge of pieces of up to 32 bytes, one piece per thread, executes the most instructions, 19.6 per input byte, with 4.5 of the 32 threads of a warp active on average: each thread runs up to $n-1$ rounds of dependent table probes for a piece of $n$ bytes, and its warp waits for the longest. Emission takes 35 %, most of it one compaction kernel of 6.7 ms that spends 45 warp instructions per piece. The kernel is held by per-character state, dependent chains and idle lanes rather than by a hardware roofline, so moving the work to a GPU is not enough; the design has to change what dominates the time.

##### The instruction budget.

If issue is the limit, the instructions a byte may cost follow from the rate one wants. A GH200 sustains 0.80 tera warp instructions per second in our microbenchmark (a warp instruction is issued once for 32 threads), so nine warp instructions per input byte allow about 88 GB/s and 5.3 allow 150. SieveTok sets a budget of nine and divides it among its stages: 3.5 for the pre-tokenizer, 1.5 for the vocabulary sieve, 1.5 for the merges, one for emission and 1.5 for bookkeeping. Table S4 sets the measured counts of the finished engine against the budget. Every stage stays inside its share except the sieve, which spends 2.4 against 1.5 because the deduplication of the misses runs inside it (§4.3); the merges after it spend half of theirs. On the RTX PRO 6000 and the RTX 5090 the same batch costs 5.2 warp instructions per byte in the same proportions, 1.29 in the pre-tokenizer, 2.35 in the sieve, 0.89 in the merges and 0.69 in emission.

Table S4: The instruction budget and what each stage of SieveTok spends, one 192 MiB batch of OpenWebText on a GH200, Llama-3.1. Budget and measured counts in warp instructions per input byte (hardware counters); issue: the stage’s rate as a share of its issue ceiling; DRAM: bytes of DRAM traffic per input byte; ms and share: kernel time per batch from a trace of the graph, and its share of summed kernel times. Bookkeeping is counted inside the stages.

| stage                | budget | measured | issue | DRAM  | ms       | share |
| -------------------- | ------ | -------- | ----- | ----- | -------- | ----- |
| pre-tokenizer        | 3.5    | 1.41     | 67 %  | 1.71  | 0.53     | 23 %  |
| sieve, deduplication | 1.5    | 2.40     | 83 %  | 3.24  | 0.74     | 32 %  |
| merges $\leq$128 B   | 1.5    | 0.76     | 47 %  | 0.44  | 0.41     | 18 %  |
| long pieces $>$128 B |        | 0.004    |       | 0.001 | 0.28     | 12 %  |
| emission             | 1.0    | 0.74     | 59 %  | 2.78  | 0.32     | 14 %  |
| bookkeeping          | 1.5    |          |       |       |          |       |
| whole batch          | 9.0    | 5.31     | 74 %  | 8.17  | 1.81^_a_ |       |

^*a*Graph time; the kernels add up to 2.29 ms because five chains run at once after the sieve.

Instruction and DRAM counts come from Nsight Compute at the boost clock the benchmarks run at, with the caches flushed before each kernel and the kernels serialized; times are graph replays outside any profiler, 27.0 and 24.9 ms for the prior GPU kernel on the RTX PRO 6000 and the RTX 5090 against 1.52 and 1.36 ms for SieveTok.

Table S5: Across GPUs, Llama-3.1 vocabulary, OpenWebText, K in GB/s for the prior exact GPU kernel [41] from its public release, run as one CUDA graph per batch size, and for SieveTok, both measured on the same device. Issue rate (dependent integer chains, G steps/s) and DRAM stream bandwidth (GB/s) come from our microbenchmark on the same device.

| GPU          | issue  | DRAM  | prior GPU | SieveTok |
| ------------ | ------ | ----- | --------- | -------- |
| RTX 5090     | 15,156 | 1,700 | 7.48      | 145.6    |
| RTX PRO 6000 | 14,446 | 1,534 | 6.78      | 126.3    |
| GH200        | 7,983  | 3,806 | 7.46      | 100.9    |
| H200         | 7,970  | 4,472 | 7.67      | 104.2    |
| RTX 4090     | 10,179 | 958   | 5.28      | 90.2     |
| A100-40GB    | 4,508  | 1,465 | 3.34      | 50.0     |
| A40          | 4,320  | 599   | 2.33      | 40.5     |

The cleanest control is the GH200 against the H200: the same chip, clocks and issue rate, with 17.5 % more bandwidth on the H200. SieveTok runs only 3.3 % faster on the H200 (100.9 to 104.2 GB/s), so about a fifth of the added bandwidth turns into throughput. The published GPU kernel follows neither resource on the fast cards (§3.1); across the seven tested GPUs it spans 2.3–7.7 GB/s, so SieveTok is 13.5 to 19.5 times as fast on every card of the matrix.

## Appendix D Design Details

##### Invariants and their tests.

Four invariants make the parallel engine produce the reference’s ids, and each has a test of its own.

_Pieces are independent, and their starts depend only on the bytes._ Merges never cross a piece boundary (§2.3), so once the piece starts are known every piece can be encoded on its own, in any order. The starts are computed from the byte stream and the regex alone, and the pre-tokenizer composes its per-tile results associatively, so any tiling of the input yields the same starts. A bit-level model of the rules equals the reference pre-tokenizer on $10^{5}$ fuzzed strings at six tilings, and the compiled pre-tokenizer matches it on $1.4\times 10^{8}$ pieces of corpus text.

_A vocabulary hit is the answer._ In the Llama 3 family a piece that is a vocabulary entry is its own token by rule. Families whose rules merge every piece get the same property from a check made once per vocabulary: in the GPT-2, Qwen3 and DeepSeek-V4.1-Flash vocabularies every entry, merged from its own bytes, gives back itself, except GPT-2’s end-of-text token, which never occurs inside text. An entry that fails the check goes to the merge path.

_A round of merges is exactly parallel._ In a round, every pair of adjacent tokens whose rank equals the piece’s current minimum is a candidate. Candidates that do not overlap commute, and overlapping candidates arise only in a run of one repeated token, where the sequential loop merges the leftmost pair first. A candidate is therefore merged exactly when the run of consecutive candidates to its left has even length. In a row of four identical tokens the three pairs are candidates; the first and the third merge and the second does not, which is what the leftmost-first loop does. A bit-level model of this parity rule matches the sequential loop in 1.8 million random trials.

_A gathered request keeps its boundaries._ When requests are gathered into one batch, their starts are marked in a bitmap and a second instance of the pre-tokenizer ends one text and starts the next at each mark, so no piece spans two requests. A prefix sum of per-request token counts splits the output, and each request is tokenized exactly as if alone; $1.67\times 10^{7}$ gathered requests at the pre-tokenizer and $4.56\times 10^{6}$ through the whole engine match the reference one by one (§6.1).

##### Long pieces.

On a bitmask of candidate positions, one scan finds each position’s nearest non-candidate to the left, which gives the parity of its run in closed form, and a second scan compacts the survivors. SieveTok applies the rule over windows of 16,384 positions with a small carry between windows, with a block per piece above one kilobyte and a warp per piece from 129 bytes to one kilobyte. The kernel matches the sequential loop on every long piece of our corpora and adversarial sets. The long-piece pass runs on a side stream behind the bucketed merges and leaves the critical path of ordinary batches, and its added time is close to linear in the piece’s length, about 6 µs per KiB on a GH200 and 4 on an RTX 5090, so injecting a 126 KB repetition of OpenWebText’s accented-character pattern into a 32 MiB batch adds 0.71 ms of kernel time on a GH200 (0.57 ms on an RTX PRO 6000 and 0.45 ms on an RTX 5090). Without the parallel merge of pieces from 129 bytes to a kilobyte, throughput drops by 22 to 25 %.

##### On-chip vocabulary tables.

The obvious alternative is to move the table on chip. On a Hopper GPU the L2 tables beat three on-chip homes for them: the lookup itself takes 0.50 ms per batch, against 0.60 for a hot subset in shared memory and 0.74 for a table spread over a thread-block cluster’s distributed shared memory, and tensor-core matching costs two and a half times as much per query. The cost of the design is a dependence on L2 capacity: the A40, with 6 MiB of L2, cannot hold both the vocabulary tables and the 8.4 MB merge table of the next stage, so part of its lookups go to DRAM.

##### Emission.

The tokens of all pieces form one dense stream in input order, and reserving output space with per-token atomics would serialize the writers. SieveTok counts tokens per tile during the sieve and merge passes (implicit 1 for hits, high bits of the first token for short misses, and a first-slot sentinel plus high bits of the next two token slots for longer outputs), runs one exclusive scan over the tile counts, and writes each tile’s tokens from shared memory to their final offset in one coalesced pass, with no barrier between tiles and no per-token atomic. On a GH200 emission takes 0.32 ms per 192 MiB batch at 0.74 warp instructions per input byte, inside its share of one. The form follows the memory: HBM parts run the scan as a pass of its own, while GDDR parts fuse it into the write with a decoupled look-back, a step worth 7 % on an RTX PRO 6000.

## Appendix E Sharing a Card

##### Hardware queues and copy engines.

Green contexts partition SMs across lanes. With the default limit of eight queue connections, work submitted on a request lane can stall behind a 192 MiB batch-lane graph; raising the connection limit to 32 removes these drops and delays, and the lane experiments use 32 (except the eight-connection control below). With four request lanes of 8 SMs next to the 64-SM batch lane, each offered 2,000 requests of 4 KiB per second, eight connections give a completed p99 of 4.1 to 6.3 ms and completed arrival-to-completion maxima of $\sim$250 ms (250.1 and 252.0 ms across two runs, with 2,730–2,743 requests unserved because their starts would have been over 200 ms late), while 32 connections serve every request at a p99 of 360 to 375 µs and at 4,000 per lane, 15,700 in all, 627 to 694 µs (two runs each); at 2,000 offered/lane, the batch lane runs at 44.1 to 44.2 GB/s in both settings (43.9 to 44.4 GB/s at 4,000/lane). The copy engines are not partitioned either: next to a 180-SM batch lane, a half-loaded request lane of 8 SMs that copies with them answers 4 KiB in 4.46 ms at the median and 10.9 ms at p99, and 64 KiB in 4.40 and 8.94 ms, against 220/349 and 246/339 µs when its own SMs move the bytes over mapped host memory; alone both paths take 140 to 158 µs.

##### Without a partition.

In runs of their own, a lane of 8 SMs next to a batch lane on the other 180 SMs answers 4 KiB in 225/287 µs and 1 MiB in 554/729 µs (three runs). In the same runs the engine with grids for the whole card, on ordinary streams next to a batch lane that also spans the whole card, answers 4 KiB in 198 µs at the median and 1.17 ms at p99, and 1 MiB in 375 µs and 1.42 ms; on the highest-priority streams the p99 values are 986 µs and 1.31 ms. Alone it answers in 116/170 and 241/397 µs. The batch lane keeps 44.7 to 44.9 GB/s in all three forms. Without a partition a request is thus 12 to 32 % faster at the median, and its p99 is 3.4 to 4.1 times that of the 8-SM partition at 4 KiB and 1.8 to 1.9 times at 1 MiB; the partition keeps the p99 at about 1.3 times the median. When the batch lane’s input is already on the card, so that it keeps every SM busy, the partition answers 4 KiB in 170/214 µs (0.17/0.21 ms) and 1 MiB in 478/652 µs, while without a partition the medians are 2.52 and 3.10 ms on ordinary streams (2.96 ms 4 KiB p99) and 1.21 and 1.48 ms on the highest-priority streams (1.71 ms 4 KiB p99), 6.5 to 15 and 3.1 to 7.1 times the partition’s (three runs each).

##### Request lanes on S1.

At 42,000 offered req/s, every replication, family, and lane policy stays inside 1 ms arrival-to-completion p99 (serving 37,898–40,390 req/s at 470–591 µs across all three harness policies), while the batch lane retains 49.3–50.8 GB/s (97–100 % of its 50.85–50.86 GB/s solo rate on the same 64 SMs).

##### One request stream across three designs on S1.

Three streams test mixed and single-size regimes: `S-mix` (4, 30, 300 KiB, and 1 MiB at 30 %, 20 %, 30 %, and 20 % of requests), `S-small` (4 KiB only), and `S-large` (300 KiB only), under targets of arrival-to-completion $\text{p99}\leq 1$ ms for 4/30 KiB and $\leq 10$ ms for 300 KiB/1 MiB with zero unserved requests. Design (b) gathers every request into boundary-aware batches on all 188 SMs with a tuned window $W$ ($0.5$ ms on `S-small` and `S-mix`; $5$ ms on `S-large`). Design (b^_′_) uses two size-split gathering queues without request lanes ($\leq 30$ KiB at $0.5$ ms, larger at $1$–$5$ ms).

Table S6: Single-card offered capacity (GB/s inside both targets, DeepSeek-V4.1-Flash / Llama-3.1, passing replications in brackets and next out-of-target grid rate noted) across three request streams and three designs on S1.

| stream              | (b) one window             | (b^_′_) two queues | (c) lanes + batch               | (c)/(b)      |
| ------------------- | -------------------------- | ------------------ | ------------------------------- | ------------ |
| `S-mix`             | 6 / 6 [3/3]; 7.2 out [0/3] | 2 / 2 (serial^_a_) | **24 / 24 [3/3]; 25 out [0/3]** | 4.0$\times$  |
| `S-small (4 KiB)`   | **8 / 8 [3/3]; 10 out**    | 8 / 8 [3/3]        | 0.5 / 0.5 [3/3] (0.3^_b_)       | 0.06$\times$ |
| `S-large (300 KiB)` | **30 / 30 [3/3]; 36 out**  | 22 / 22 [3/3]      | 25 / 25 [3/3]^_c_; 30 out       | 0.83$\times$ |

^*a*Serial single-thread host scheduler on `S-mix` (small batches first, one run/family); in two-thread split mode on S1, host-thread starvation left 0 grid points inside targets on `S-mix` (1.2 ms and 624 ms small-class p99 at the same point; `S-small` and `S-large` rows use two-thread mode). ^*b*With no waiting allowed (overflow as soon as no lane is idle). ^*c*3/3 with no waiting allowed; 1/1 per family with up to 14 waiting requests in the shared short-request queue.

On `S-small` and `S-large`, achieved throughput equals the offered capacity; on `S-mix`, achieved rates at 24, 6, and 2 GB/s offered are 23.60 (23.6), 5.89 (5.9), and 1.96 GB/s ($4.0\times$ under either offered or achieved rate).

##### Eight cards serving independent streams on S1.

In the normal host transfer state, `S-mix` at 21 GB/s offered/card (168 GB/s offered, 165.0 GB/s server achieved, 6.6$\times$ one 128-core DeepSeek server’s 25.0 GB/s offered pool capacity) keeps all 8/8 cards inside both targets in 5 of 6 records (2 of 3 first replications; in the third, 6 of 8 cards were inside with two at 10.27–10.39 ms [card 4: 10.36/10.39 ms, card 7: 10.27/10.29 ms] and pooled p99 inside, and 8/8 when repeated; plus 2/2 later diagnostic points with measured per-chunk transfer times; pooled class p99s across the five full records span 0.28–0.40 / 0.29–0.42 / 9.37–9.69 / 9.40–9.72 ms at 4 KiB / 30 KiB / 300 KiB / 1 MiB, e.g., 0.3 / 0.3 / 9.4 / 9.5 ms on a normal diagnostic point).

Table S7: Single requests, Llama-3.1, from request bytes in host memory to token ids in host memory, p50/p99 in µs at 4 and 64 KiB and in ms at 1 and 16 MiB (HF: p50); 200 fresh plain-text OpenWebText requests per size and run (20 per run for HF at 16 MiB), each timed once and checked against the reference, two or three runs. GPU rows on one RTX PRO 6000 of S3, through the serving harness with Python dispatch included, alone with copies by the copy engines unless marked; own SMs: requests moved by the lane’s own SMs, alone; +batches: the same next to a batch lane on 64 SMs, at half the lane’s load. CPU rows: one thread of S3’s host CPUs (Zen 5), caches warm from previous requests (cold: emptied before each request). At 16 MiB the GPU wall is mostly host-side copies (GPU time on the whole card: 0.24 ms).

| tokenizer         | SMs | 4 KiB   | 64 KiB      | 1 MiB     | 16 MiB    |
| ----------------- | --- | ------- | ----------- | --------- | --------- |
| Gigatoken         | CPU | 27/113  | 219/401     | 2.69/4.60 | 32.8/39.1 |
| cold              | CPU | 68/170  | 514/775     | 5.75/7.21 | 59.9/71.2 |
| tiktoken          | CPU | 143/281 | 2,080/2,550 | 34.8/37.6 | 557/697   |
| HF, p50           | CPU | 789     | 13,380      | 296       | 6,460     |
| Prior kernel [41] | 188 | 124/169 | 187/257     | 0.36/1.11 | 3.46/5.00 |
|                   | 8   | 145/186 | 519/602     | 2.00/2.64 | 33.9/35.5 |
| SieveTok          | 188 | 73/121  | 81/127      | 0.20/0.30 | 1.41/1.63 |
|                   | 16  | 85/133  | 94/140      | 0.26/0.35 | 2.37/2.60 |
|                   | 8   | 100/147 | 115/156     | 0.35/0.45 | 3.48/3.71 |
| own SMs           | 8   | 149/223 | 163/221     | 0.40/0.60 | 3.96/4.40 |
| +batches          | 8   | 223/331 | 228/322     | 0.55/0.77 | 5.06/5.54 |

On a card that runs nothing else, an 8-SM lane answers 1 MiB in 0.35 ms against Gigatoken’s 2.7 ms on one host thread, and it crosses the host thread at 23 KiB, the whole card at 15 KiB, and at 7 and 4 KiB when Gigatoken’s word cache starts empty. Next to a batch lane the request lane moves its bytes with its own SMs, its time is flat at about 0.23 ms up to 64 KiB, and the crossing with the host thread moves to about 64 KiB; above it the lane leads by 4.9 times at 1 MiB and 6.5 times at 16 MiB.

##### In-process serving-stack integration.

To measure single-node time to first token (TTFT), we replace SGLang 1.0.0’s synchronous Hugging Face fast tokenizer in-process on its `/generate` endpoint on one development workstation with one RTX 5090 ($\sim$120 new input tokens after cached prefixes, 8-token output cap, two runs per arm unloaded and one run per arm under open-loop load). SieveTok sized for a 4 MiB request input cap adds 0.8–0.9 GB of model-GPU VRAM (including its CUDA context), and both SieveTok and Gigatoken 0.10.0 pass 894/894 greedy HF output checks per arm (840 warm, 54 cold; 1,788 pairs total) and 42/42 prompt-id gates per arm. Unloaded with warm prefixes (1 request in flight, 2 runs/arm), Qwen3-8B 32K TTFT p50 (where HF spends 43–45 % in tokenization; 20 % at 8K and 28–29 % at 16K) drops from 46.2–48.0 ms to 25.2–25.4 ms with SieveTok (0.70 ms tokenize) and 24.8–25.0 ms with Gigatoken (0.36–0.37 ms). Under open-loop 32K cached-prefix arrivals at 40 req/s on Qwen3-1.7B (1 run/arm), HF saturates its single TokenizerManager thread at 98 % CPU (1,634 / 9,154 ms TTFT p50/p99) versus 27.9 / 54.8 ms on Gigatoken and 29.8 / 60.3 ms on SieveTok.

## Appendix F Whole-File and Per-Core CPU Scaling

##### Per-core batch processes and 127-worker request pool.

To measure per-core batch and request-serving baselines beyond one whole-file call, we run Gigatoken 0.10.0 on 128-core NCSA Delta nodes of the same 2$\times$EPYC 7763 hardware type as C1 (SMT off, eight DDR4-3200 channels/socket, input staged in `/dev/shm` interleaved across all eight NUMA domains, worker allocations bound locally; 0 mismatches against HF tokenizers across 256/256 batch blocks and all compared pool requests, checking every request up to $10^{6}$ requests/point and every 20th above). With 128 single-threaded processes encoding fresh OpenWebText in one 30 s steady window per cell (no arrival process, each worker walking from its own file offset), throughput reaches 24.1 GB/s on DeepSeek-V4.1-Flash (1 MiB blocks, 552 W RAPL packages, 22.9 J/GB, 223.8 GB/s read-plus-write DRAM traffic or 9.29 DRAM B/input B, or 9.3 B/B; 22.2 GB/s on a document feed dropping `<|endoftext|>` while counting input bytes, 552 W, 24.8 J/GB, 181.4 GB/s DRAM or 8.17 B/B) and 35.9 GB/s on Llama-3.1 (1 MiB blocks, 551 W, 15.4 J/GB, 266.8 GB/s DRAM or 7.44 B/B; 32.2 GB/s on a document feed at 551 W, 17.1 J/GB, 217 GB/s DRAM or 6.7 B/B). Compared with the single calls (163.1 GB/s and 10.62 B/B on DeepSeek socket-packed at 15.33 GB/s; 200.4 GB/s and 10.41 B/B on Llama-3.1 input-interleaved at 19.31 GB/s), per-core processes move higher aggregate DRAM bandwidth and reach 1.57$\times$ and 1.86$\times$ higher fresh-block throughput (matched by sample count on one core at 1 MiB, DeepSeek costs 1.58–1.71$\times$ Llama per byte: 4.71 vs. 2.99 ms over 200 requests, 4.38 vs. 2.56 ms over 2,000).

On DeepSeek-V4.1-Flash, majority-rule offered capacity is 25.0 GB/s across all three streams: 3/3 large replications (300 KiB, 81.4k req/s, 1.53–1.72 ms p99, 539–542 W, 21.6–21.7 J/GB), 2/3 small replications (6.10M req/s, passing p99s 190 and 548 µs, 542–547 W, 21.7–21.9 J/GB), and 2/3 mixed replications (24.6 GB/s achieved, small classes 0.20–0.34 ms, 300 KiB 1.63–1.65 ms, 1 MiB 4.9–5.0 ms p99, 538–539 W, 21.9–22.0 J/GB), while 22.5 GB/s passes all 3/3 replications on 4 KiB (5.49M req/s, 36–52 µs p99, 545–546 W, 24.2 J/GB) and mixed streams (22.1 GB/s achieved, small classes $\leq 0.24$ ms, 300 KiB 1.6–1.8 ms, 1 MiB 4.9–5.6 ms p99, 542 W, 24.5 J/GB), saturating at 24.7 (small), 27.7 (mixed), and 27.9–28.1 GB/s (large). On Llama-3.1, offered capacity is 36 GB/s on 4 KiB (3/3 clean replications: 8.79M req/s, 29–43 µs p99, 542–546 W, 15.1–15.2 J/GB, 3.1–3.2 DRAM B/B; an earlier counter-start-disturbed run also passed at 592 µs), 42 GB/s on 300 KiB (3/3 replications: 0.87–0.91 ms p99, 547 W median [546.0–547.7 W], 13.0 J/GB), and 42 GB/s on mixed streams (3/4 replications passing across two runs, $\sim$41.3 GB/s achieved, class p99s 40–122 µs at 4 KiB, 118–189 µs at 30 KiB, 0.86–0.97 ms at 300 KiB, and 2.77–3.04 ms at 1 MiB, 544–548 W, 13.2–13.3 J/GB, 3.9 DRAM B/B, fourth rep failing at 130–133 ms and 549 W; at 36 GB/s subcapacity mixed, two final-warm-up observations both passed at 35.4 GB/s achieved, 539–541 W, 15.2–15.3 J/GB, matching three earlier overlapping-warm-up reps at 35.4 GB/s, 539 W, 15.3 J/GB; a 16+111 size-split pool held 42 GB/s in 3/3 mixed and large reps and 5.0 GB/s on 4 KiB with 16 small-queue cores), saturating at 38.3–38.5, 47.5–48.4, and 49.2–49.3 GB/s.

Repeating 4 GiB warms per-worker caches and lowers traffic to 3.1–6.0 DRAM B/input B at 22.5 GB/s and above across both families: 5.2–6.0 DRAM B/input B at 22.5 GB/s DeepSeek mixed (3.8–5.0 across 25 GB/s and saturation points; 6.2–7.6 at 10 GB/s) and 3.1–5.5 on Llama-3.1 at 25–42 GB/s; in a warm Llama mixed control expanding the region from 4 GiB to 11 GiB, saturation at 50 GB/s offered changed from 47.51 to 46.25 GB/s ($-2.7$ %) and 1 MiB service p50 at 36 GB/s rose from 2.55 to 2.69 ms (+5.7 %, both 36 GB/s runs missing formal arrival p99; 11 GiB target-compliant capacity and DeepSeek region size were not measured), while at mixed saturation (27.7 GB/s) the DeepSeek pool moved 139 GB/s (97 % of the node’s 143–144 GB/s read-only probe, a read-only reference rather than a mixed-traffic ceiling). Post-run private `RssAnon` (interpreter, tokenizer, and word cache) had per-run worker medians of 369–401 MB (46.9–50.9 GB summed, or 47–51 GB) on 4 GiB runs; 410–415 MB (52.2–52.4 GB, or 52 GB) on cold and 422 MB (max 691 MB, 69.4 GB) on the warm 11 GiB Llama run (53–57 GB summed across 128 batch workers); Gigatoken 0.10.0 offers no cache bound or clear call. In a separate single-thread probe (Gigatoken 0.9.0), inputs with $10^{5}$, $10^{6}$, and $10^{7}$ distinct words grew one tokenizer’s memory by 8, 58, and 386 MB (about 40–80 B per distinct word); long-run multi-worker growth over larger corpora is unmeasured.

## Appendix G Host Runtime Details

##### Feeding forms.

SieveTok reads its input three times from device memory (pre-tokenizer, sieve and merge gathers), and device memory absorbs the reads: they are part of the 8.2 DRAM bytes per input byte of Table S4, a quarter of a GH200’s bandwidth. On a GH200, whose Grace memory is coherent with the GPU over a link of more than 400 GB/s, it is tempting to read the input straight from host memory. That loses 23 % (79.8 against 103.3 GB/s per GPU, so copying is 29.5 % faster), because the re-reads add 0.86 ms over the link to each 1.9 ms batch.

The bytes that cross a card’s link also cross the host’s memory, and with a fast tokenizer the host’s memory becomes the next wall, the same kind of shared memory system that limits whole-file multi-threaded CPU calls. We keep a ledger of host DRAM traffic per input byte for every form. With input and tokens both in pinned memory an input byte costs 1.86 bytes, the byte the copy engine reads and the 0.86 bytes of token ids it writes back; reading the input through the page cache adds a CPU copy and brings this to 3.9, writing the tokens through the page cache adds another 1.7, and direct I/O replaces such a copy with one DMA.

##### Splitting one card.

The rule of (2) in full, with the batch lane’s loss next to busy request lanes and the batch rate the card then delivers:

$$
\begin{gathered}N_{\mathrm{thr}}=\min\Big(N,\ \Big\lceil\frac{NF}{T}(1+\delta)\Big\rceil\Big),\\
n_{\mathrm{req}}\leq\Big\lfloor\frac{N-N_{\mathrm{thr}}}{k}\Big\rfloor,\qquad R\leq\min\big(F,\;T\,N_{\mathrm{thr}}/N\big).\end{gathered} \tag{S1}
$$

Here $\delta$ is what the batch lane loses next to busy request lanes and $R$ is the batch rate the card then delivers. The minimum with $N$ marks the feasible region: where the feed exceeds what the whole card’s kernels take, no SM is left over, and every SM lent to requests costs batch throughput in proportion. On one RTX PRO 6000 SE of S3 ($N=188$, and $T=139$ and $F=44.9$ GB/s with the tokens returned, both with two pipelines) the rule gives 61 SMs, a third of the card, and the measured curve reaches 99 % of the feed at 64. Next to one active half-load 8- or 16-SM request lane the batch lane keeps 97.5 % or more of its rate alone (and 96–100 % across fourteen loaded lanes, down to 43.3 GB/s), so $\delta\leq 0.025$ in the single-lane sweep. Green contexts group the SMs of this card by eight and leave 12 outside any group, so 64 SMs of batches leave fourteen request lanes of 8 SMs, one fewer than (S1) gives.

On S3, two cards per socket, two placements matter (Table S8). The per-pipeline metadata block goes back on a stream of its own, because a stream whose last operation was a device-to-host copy, even a finished one, does not start its next kernel while another stream’s copy holds the engine; copied on the pipeline’s stream it holds each graph behind the other pipeline’s tokens, which costs about a sixth of the rate with pinned memory at both ends and nothing measurable in the page-cache forms, which are bound elsewhere.

Table S8: Placement on S3, Llama-3.1, OpenWebText, GB/s (input bytes over whole-machine wall, median of three), one card and four cards added one per socket first, all rows from one session. With one page-cache copy, the single card sits on the other socket.

| form                    | placement                         | 1    | 4     |
| ----------------------- | --------------------------------- | ---- | ----- |
| pinned $\to$ pinned     | metadata on its own stream        | 48.3 | 172.9 |
|                         | metadata on the pipeline’s stream | 39.9 | 147.3 |
| page cache $\to$ pinned | a page-cache copy per socket      | 44.5 | 81.4  |
|                         | one copy on one socket            | 37.9 | 64.6  |
| files $\to$ files       | a page-cache copy per socket      | 23.7 | 47.7  |
|                         | one copy on one socket            | 20.9 | 39.7  |

Table S9: Short-window bursts versus multi-minute continuous load on eight-card S1 (DeepSeek-V4.1-Flash, input GB/s).

| regime                | harness form                                                                                                       | input rate (GB/s)                                                                    |
| --------------------- | ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------ |
| short bursts (14 min) | serving (pinned$\to$pinned, all batches verified), 237$\times$0.85 s bursts at 24 % duty (+2.7 s host check/burst) | 337.4 mean/burst (337.8 med., min 311.3; earlier 3$\times$0.15 s bursts: 326.1 med.) |
| first 46.4 s cont.    | queue, tokens copied to pinned RAM                                                                                 | 349.6 (4$\times$11.6 s win.; $>300$ through 58 s)                                    |
| **continuous steady** | queue, tokens copied to pinned RAM                                                                                 | **194.8** (193.8–196.0 from $\sim$75 s over 9 min, 8 cards)                          |
| tokens on GPUs        | queue, tokens kept on GPUs                                                                                         | 453.1 (449.5 earlier) $\sim$70 s $\to$ 377.6 over 3.4 min                            |
| 4 cards (2/socket)    | queue, tokens copied to pinned RAM                                                                                 | 207.3 ($\leq 3\,\%$ for 78 s) $\to$ 191–194                                          |
| post-idle recovery    | queue, 8 cards copied back, after 3 min idle                                                                       | 349.6 $\sim$92 s (8 win.) $\to$ 300.3 in 9th win.                                    |

##### Short-window bursts and multi-minute continuous load on S1.

Earlier multi-GPU runs on S1–S5 and G1 spanned short whole-file windows of seconds (on S1, 326.1 GB/s is the median of three 0.145–0.147 s bursts of 47.7 GB input each, 323.7 / 326.1 / 328.1 GB/s, and four back-to-back device-output queue passes lasted $\sim$1.7 s). Table S9 characterizes S1 (eight RTX PRO 6000 WS cards, DeepSeek-V4.1-Flash) across 14 min of bursty serving and multi-minute continuous queue feeding. At 24 % GPU duty (237 bursts of 0.85 s over 14 min, each followed by $\sim$2.7 s of host verification, serving form pinned$\to$pinned with every batch verified against the reference), per-burst throughput holds at 337.4 GB/s mean per burst (337.8 median, minimum 311.3) without decay. Four cards (two per socket, tokens copied back) stay within 3 % of 207.3 GB/s for 78 s (including a 204.2 GB/s window) and then settle at 191–194 GB/s, matching eight cards: under continuous load, four cards already saturate what the host carries. Counting returned DeepSeek token bytes (0.87 B per input byte), every continuous form settles at $\sim$360–380 GB/s of aggregate host$\leftrightarrow$GPU traffic versus $\sim$654 GB/s in the first 46.4 s of the eight-card copied-back queue ($\sim$388 GB/s on four cards copied back, $\sim$453 GB/s on eight cards with device output). In the eight-card copied-back continuous batch run, GPUs remain at 100 % utilization and unchanged clocks while eight-card summed board power drops from $\sim$2.05 to $\sim$1.57 kW (256$\to$196 W/card; card 0’s 1 s trace reads $\sim$250$\to$185 W; in the device-output run, eight-card power drops from $\sim$2.39 to $\sim$2.18 kW); in per-32 MiB request-service transfer traces, kernel times stay unchanged or shorter (first chunk 0.89$\to$0.76 ms) while D2H copy time rises from 0.71–0.73 to 1.11–1.14 ms ($\sim$+55 %) and H2D from 0.68 to 0.81 ms (+19 %). Container-visible telemetry (GPU clocks, PCIe Gen5 $\times$16 link width/speed, throttle flags, GPU/CPU temperatures, host load, core frequencies, and a memory-copy probe) does not change at onset, consistent with a host-side limit that is not visible from inside the container.

##### Energy.

With tokens left on the GPUs (host power excluded), active GPU boards spend 4.4–5.7$\times$ less energy per gigabyte than 128-core per-core CPU RAPL packages (DRAM excluded) across the multi-card and explicit-copy GH200 DeepSeek-V4.1-Flash rows (21.6–24.8 J/GB across pool and batch vs. 4.35–4.94 J/GB, using GH200’s 4.78 J/GB explicit-copy row; GH200’s 5.30 J/GB read-in-place row gives a 4.1$\times$ lower endpoint, one-card S3 at 4.29 J/GB reaches 5.8$\times$, and GPU boards are 6.8–7.7$\times$ below C1’s 33.5 J/GB single-call packages) and 2.4–4.0$\times$ less across the plotted Llama-3.1 rows (13.0–17.1 J/GB vs. 4.26–5.32 J/GB; up to 4.1$\times$ including one-card S3 at 4.15 J/GB, 5.0–6.3$\times$ below C1’s 26.9 J/GB single-call packages, and 7.4–9.2$\times$ below C1’s 39.2 J/GB 64-thread sustained server; copied-back Llama-3.1 board energy is 5.16 J/GB on four-card S3, 5.42 on eight-card S4, and 7.66 on eight-card S2, with S1 copied-back unmeasured).

##### Prices.

Purchase prices are new prices read on October 27, 2026, as a band from the lowest to the highest source. S4: USD 49,247 to 104,321, the sum of an eight-GPU dual-socket chassis, the cards at retail and memory. S3: 73,247 to 112,541, the same sum with the cards at list price. G1: 40,000 to 48,000 for a server with one GH200 from turnkey quotes, so four cost 160,000 to 192,000. C1: 13,851 to 37,771 for a dual-socket chassis, its two CPUs and 512 GB (eight 64 GB DIMMs, half-populated, USD 13,851) to 1 TB (sixteen 64 GB DIMMs, all 16 channels populated, USD 37,771) of DDR4 (measured C1 and C1-type Delta nodes populated all 16 channels with 16 GB DIMMs, 256 GB). Figure 8(c) divides the single-call rates by these price scenarios (0.51 GB/s per $1,000 on the 16-channel bill, or 1.38 on the half-populated bill; at 35.88–42.0 GB/s per-core host-output fresh-block batch and pool rates on 16-channel C1-type nodes, a bill with all 16 channels populated gives 0.95–1.11 GB/s per $1,000, whereas the half-populated 8-DIMM low-price bill would give up to 3.03 GB/s per $1,000 only if throughput held, which we did not measure, Figure 8c).

##### Data preparation.

The job produces 11.2 billion tokens. With Gigatoken on all 192 cores it takes 8.05 s, 6.5 GB/s of text; with SieveTok 6.87 s on eight GPUs and 6.74 on one, 7.6 to 7.7 GB/s, as reading the shards from a 6.4 GB/s disk and packing the output set the pace. The job’s CPU time falls from 649 to about 205 core-seconds, and every run yields the same tokens, equal to the reference in all 272 batches.
