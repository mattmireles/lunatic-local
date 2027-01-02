# M2 Air receipts (Plan 001 Phase 4)

Raw output of the measurements in [m2-air-decode-notes.md](../../m2-air-decode-notes.md), taken on 2026-12-31 on one MacBook Air (`Mac14,15`, Apple M2, 10-core GPU, `Apple8`, 24 GiB, macOS 27.2.1). Stock engine LunaRoute `d13bfb7`; decode tool `perf_graph --breakdown` from PR 420 at `c66eab4` with `LUNATIC_SIDECAR=memory LUNATIC_NO_BURST=1 PERF_BREAKDOWN_ROUNDS=5 PERF_BREAKDOWN_TOKENS=4` unless a file says otherwise. Every timed command ran under `lockf /tmp/qween-gpu.lock` inside `heavy.sh --quiet`.

Models: `Qwen3.5-0.8B-Q4_K_M.gguf` (SHA-256 `bd258782e35f7f45…`), `Qwen3.5-4B-Q4_K_M.gguf` (`00fe7986ff5f6b46…`).

**GPU state matters more than anything else on this Mac.** Rows taken between 15:19 and 16:20 PT had Botnet jobs, a cargo build or a screen-sharing session loading the same Mac at other moments, and the GPU under continuous load for minutes; rows marked cool were taken after at least 8 minutes without other GPU work and before 3 minutes of continuous load.

| File | What it holds |
| --- | --- |
| `summary.txt` | Cool-state arms, PR 421 pairs and the kernel experiments in one place |
| `thermal.txt` | Four minutes of back-to-back 4B decode measurements, then 30, 60, 120 and 240 s idle gaps each followed by one measurement, with streaming reads; taken with `LUNATIC_SIDECAR=memory` and `LUNATIC_NO_BURST=1`, which the decode step itself does not depend on |
| `sustained-stream-vs-matvec.txt`, `sustained-summary.txt` | Streaming read interleaved with decode under continuous load; server decode rates per reply |
| `memstream.txt`, `memstream-sweep.txt` | Streaming read by buffer size and grid |
| `metal4-ab.txt` | Metal 4 command queue against `LUNATIC_METAL4=0` |
| `loadahead.txt` | Load-ahead loop in `gemv_kq` against the stock loop |
| `grid-curve.txt`, `kqbench.txt`, `kqbench-engine.txt`, `layoutbench.txt`, `layoutbench-slm.txt`, `occprobe.txt`, `combench.txt` | Kernel microbenchmarks: the engine pipeline's rate against grid size, the real shader from a plain encoder, row-strided against contiguous access, threadgroup memory and concurrency probes |
| `prefill-cool.txt` | Cool-state `--pp 512` / `--pp 4096` and the FP16 `simdgroup_matrix` matmul reference |
| `batch5.txt` | Decode on upstream `717a247c` with the GPU cool, the DFlash drafter against plain decode through the server with the texts compared, and the server's footprint with file-backed and in-memory weights (`run_qsc_modes.sh`) |
| `duty.txt`, `duty_cycle.py` | 64-token replies for 210 s with 0, 1 and 2 s gaps between them |
| `draft-nodraft.json`, `draft-draft.json`, `draft_server_test.py` | The three greedy replies with and without the drafter, text and token counts |
| `dec8b-rows-noq.jsonl`, `decision_rows.py`, `dec8b-stock-8192.vmmap.txt` | Nemotron-3.5-Decision-8B Q4_K_M: memory by region, latency against state length and Q=1/Q=2/Q=8 in the shared layout; the vmmap summary after load in the default layout |
| `benchfmt.txt`, `family-part1.json`, `family-part2.json`, `family-part4.json`, `family_bench.py` | Per-format matvec bandwidth of each family's weights (`lunatic-local bench`) and each family's decode rate through the server, with cool and warm pairs |
| `census.txt` | DFlash verify with every decision row rescored by the single-token step: where it still leaves plain decode and by how much the logits differ |
| `qsc-file.txt`, `pr424.txt`, `info-*.txt` | Earlier server runs that laid the weights out in memory because the launching shell had `LUNATIC_SIDECAR=memory` set; the second is on PR 424 (`bead6bf`) |
| `codelc.txt`, `lc-qwen35-4b-64k.serve.log`, `longctx_probe.py`, `run_coding_longctx.sh` | Qwen3.5-4B long prompts on stock `717a247c`: the 32K and 64K blocks of the first run; the server log holds the `cached=0` second turn of the 38,421-token conversation at context 65536 (`first_ms=439854`) |
| `seq2.txt`, `seq3.txt`, `seq4.txt`, `prefix_probe.py`, `run_seq2.sh`, `run_seq3.sh`, `run_seq4.sh` | The later sequence: cache reuse of 19K, 30K and 38K conversations at context 65536 on stock and on the bank budget branch, decode against position, the Decision-8B workspace and the 64K conversation at context 131072; `prefix_probe.py --tokens N --tag T` sends one cold prompt and two follow-up turns |
| `prefix-ctx65k-19k.json`, `prefix-ctx65k-30k.json`, `prefix-budget-ctx65k-38k.json` | The three conversation probes as JSON (`cold`, `followup`, `third`: prompt tokens and cached tokens) |
| `decode-vs-position-qwen35-4b.json`, `decode_vs_position.py` | Replies of 128 tokens at positions 610 to 10,005 with short replies before and after each, over HTTP |
| `decision_workspace.py` | Decision-8B footprint after requests of 1,072, 1,984 and 3,808 tokens (rows in `seq3.txt`) |
| `seq8n.txt`, `seq8l.txt`, `run_seq8n.sh` | The fused decode attention with staged loads against the plain loop on the branch (`qwen35_decode_position` test, two graphs in one process): logits compared after each of 16 greedy steps, the recorded step at the real position and at position 100, and the step timed whole and with only the weight matvecs; `seq8l.txt` holds the equivalent grouped variant that was not kept |
| `seq12.txt`, `decode_at_position.py`, `run_seq12.sh` | A local build with the bank budget and the staged decode attention: Qwen3.5-4B at a 103,796-token prompt (context 131072: cold 2,197.4 s, second turn 103,792 cached in 6.11 s, a reply at position 103,900, memory) and Qwen3.6-35B-A3B UD-IQ2_M at 32K (context 32768) |
| `seq8o.txt` | Batch 8 against batch 4 for the staged decode attention at 2K and 16K |
| `seq11.txt`, `attn_parity.py`, `run_seq11.sh` | The frozen-prompt parity set through the server: plain and staged, without and with the DFlash drafter, six prompts answered greedy and seeded, SHA-256 of each reply |
| `seq13.txt`, `run_seq13.sh` | The parity set again with `reasoning_content` hashed and 512 tokens for thinking replies: 45 of 48 reply hashes identical between plain and staged; the three that differ are thinking replies without the drafter (prompt 1: the plain build alone differs; prompts 2 and 3: the staged build differs from all others) |
| `seq17.txt`, `run_seq17.sh`, `cold_prompt.py` | The remaining gates in one run: the PR 462 parity control (plain twice, staged once; `parity17.txt`), the PR 465 fit check (stock against `pull/465/head` 2186aedf: footprint by region, latencies, answer digests), and a cross-build pair of a cold 37K-token first token (stock 717a247c against 8a7f231d; two builds that differ by more than PR 464, so inconclusive for that change) |
| `seq18.txt`, `seq19.txt`, `run_seq18.sh`, `run_seq19.sh`, `attn_single.py` | Fresh-server single-request replies for prompts 2, 3 and 4 seeded-thinking: plain and staged builds, twelve servers each |
| `seq20.txt`, `seq21.txt`, `run_seq20.sh`, `run_seq21.sh` | Seeded determinism with the plain attention: fresh single requests with the prompt-lookup drafter on and off, prompts 2 and 4 seeded with thinking (six servers each) and prompts 4 and 5 seeded without thinking at 512 tokens (four servers each) |
| `seq22.txt`, `traces/`, `attn_trace.py`, `trace_diff.py`, `run_seq22.sh` | Eight fresh servers answering prompt 4 seeded with thinking, every streamed delta saved; the first differing delta between replies |
| `seq23.txt`, `run_seq23.sh` | Two plain graphs of one build stepped 600 times each with the logits compared after every step: identical |
| `seq24.txt`, `run_seq24.sh` | The same request with a presence penalty, which keeps the loop on the plain single-token way: identical on eight fresh servers |
| `seq25.txt`, `seq26.txt`, `seq27.txt`, `seq28.txt`, `run_seq25.sh` to `run_seq28.sh`, `sampled_rate.py`, `parity26.txt` | The fix through the server: prompt 4 seeded with thinking on eight fresh servers of the fixed build; the parity prompts on the old and the fixed build; seeded and greedy decode rates, old against fixed and every-proposal-admitted against the governor; two runs of the parity prompts on the branch build |
| `seq29.txt`, `run_seq29.sh` | PR 464 head 69147f59 against main 42d14e94 on the M2 Air: a cold 19.6K-token first token, alternating |
| `seq30.txt`, `run_seq30.sh` | PR 471 head 1e8a685c against main 42d14e94 on the M2 Air with Qwen3.5-4B Q5_K_M: `bench` and greedy decode through the server, alternating |
| `seq31.txt`, `run_seq31.sh` | PR 467 head 05c64608 on the M2 Air: Decision-8B, stock attention tile against `LUNATIC_DECISION_PAIRED=1` in one build, alternating twice |
| `seq32.txt`, `seq33.txt`, `run_seq32.sh`, `run_seq33.sh`, `decision_cache_rows.py`, `decision_cache_rows_long.py` | PR 466 head b283c3bf on the M2 Air: Decision-8B with the state K/V cache on and off at short states, and each request twice at 4,231 and 7,111 tokens |
| `seq34.txt` | PR 469 head e9db6d25's real-model exact-width test on the M2 Air with Qwen4-35B-A3B UD-IQ1_M: fails at the first compared element |
| `seq35.txt`, `run_seq35.sh` | The scratch branch decf16-on-460 (PR 460's tile with PR 465's copies) on the M2 Air: Decision-8B default-layout rows, two runs |
| `idlewake-m2-air.json`, `idlewake-m2-air.txt` | The first-token-after-idle test of the plan lead (ten pairs, seven arms, 3 s and 30 s idle) on the stock build of main `596a56ed` |
| `idlewake-v2lead-m2air.json`, `idlewake-v2lead-m2air.txt` | The same test in its second form (ten pairs, six arms, 0, 3 and 30 s idle, chat shape with a cached prefix of 157 to 159 tokens) on the stock build of main `596a56ed` |
| `idlewake-qos-unset1`, `idlewake-qos-interactive`, `idlewake-qos-unset2` (`.json`, `.txt`), `idlewake-qos-summary.txt` | The first-token-after-idle test with the server's quality-of-service class set to user-interactive and unset, in the order unset, interactive, unset (two arms, 0, 3 and 30 s idle, chat shape) on a build of `perf/qos-idle-01a2` `4db9c93f` |
| `idlewake-spin-unset1`, `idlewake-spin-spin`, `idlewake-spin-unset2` (`.json`, `.txt`), `idlewake-spin-summary.txt`, `idlewake-spin-cost.txt` | The same test with the GPU completion polled instead of waited for, in the order unset, on, unset, plus the first-token and decode cost rows of that setting on the 0.8B and 4B models, on a build of `perf/spinwait-idle-01a2` `947a97f7` |
| `idlewake-duty-m2air.json`, `idlewake-duty-m2air.txt` | The first-token-after-idle test with a duty-cycled busy core (one core busy 10 or 1 percent of each 10 ms) next to doing nothing and a full busy core (0, 3 and 30 s idle, chat shape) on the stock build of main `596a56ed` |
| `dec8b-rows-481cacheon.jsonl`, `dec8b-rows-481cacheoff.jsonl` | Decision-8B rows with the split-source state cache on and off (PR 481), Apple M2 Air, state_sees_no_questions layout, Q=1/Q=2/Q=8 and footprint by region |
| `dec8b-32k-481.jsonl` | One 32K-state decision request, its repeat and Q8, with the split-source state cache (PR 481), Apple M2 Air, 30,880 input tokens |
| `seq10.txt`, `run_seq10.sh` | The staged build through the server: replies of 128 tokens at positions with short replies on either side, once staged and once with `LUNATIC_ATTN_STAGE=0` |

Sources of the microbenchmarks, which compile with `xcrun clang++ -O2 -std=c++17 -framework Metal -framework Foundation <file>.mm`:

- `kqbench.mm`: `gemv_kq`'s two-row Q4_K loop lifted into a standalone program (`stock`, `direct`), or the real shader file (`engine:<path>`); usage `kqbench <variant> [groups] [reps]`, `LUNATIC_KQ_CHECK=1` compares two variants.
- `layoutbench.mm`: the same bytes read contiguous per threadgroup or row-strided like the matvec, with and without the block math and a 9.7 KiB threadgroup buffer; `layoutbench <groups> <blocks/row> <c|r|rp|m|mp|ms|msp>`.
- `latbench.mm`, `combench.mm`: streaming rate at the matvec's grid for several loads in flight per lane, with and without the block math.
- `occprobe.mm`: how many 256-thread threadgroups with a dependent-load chain run at once; `occprobe <threads> <hops> <slm KiB, 116 for the register-heavy variant>`.
- `sustained.py`, `run_sustained.sh`, `run_thermal.sh`: the server timing client and the two scripts that drove the thermal and footprint rows.
