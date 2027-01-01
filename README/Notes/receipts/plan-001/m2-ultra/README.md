# M2 Ultra decode receipts

Standalone programs behind the claims in [M2 Ultra decode](../../m2-ultra-decode.md). Build each `.mm` with `xcrun clang++ -x objective-c++ -framework Metal -framework Foundation -O2 NAME.mm -o NAME` and run them on an idle GPU under the GPU lock.

| Program | Measures |
| --- | --- |
| `kq3 engine:PATH ROWS 128` | the real `gemv_kq.metal` at `PATH` on synthetic weights in the sidecar's layout (Q4_K, one activation row), one dispatch drained. `KQ2_NB` blocks of 256 weights per row, `KQ2_ROWS` 1 or 2 rows per simdgroup, `KQ2_TG` threads per threadgroup, `KQ2_SPEC7` 1 to select the faster block, `KQ2_RING` distinct weight sets per rotation (1 keeps the matrix in the system cache, 40 forces DRAM), `KQ2_REF_ENGINE=STOCK.metal` compares the outputs bit for bit. |
| `kq3 stock ROWS 128` | a copy of the block math with switches for the variants tried here (`KQ2_SC`, `KQ2_DQ`, `KQ2_PREF`, `KQ2_AM`, `KQ2_ABL` ablation bits), compared against the engine's geometry |
| `abk.sh A.metal B.metal ROWS_PER_LANE ROWS NB PAIRS` | two engine shaders, alternating |
| `kqrun.py ROUNDS ROWS 'KQ2_..=..' ...` | several `kq3 stock` configurations, alternating, medians |
| `ab9.sh A B OUT PAIRS` | two `perf_graph` builds on Qwen3.5-9B and 4B, alternating, plus a 512-token prefill with greedy decode for each |
| `baseline.sh TAG BIN` | stock `perf_graph` default mode and `--breakdown` on the 0.8B and 4B, with the streaming read beside them |
| `dumpbin.mm` | writes the compiled AGX code of a kernel to a file |
| `wgab.sh` | the K-quant matvec with 256 against 128 threads per threadgroup through `perf_graph` (needs a build that reads `LUNATIC_KQ_WG`; raw rows on request) |

`kq3.metal` is the copy of the block with its switches; `PR 443` carries the engine version.

Long-context rows (2026-12-31, stock `7ad0bdc2`):

| Program | Measures |
| --- | --- |
| `nd_rows.py MODEL OUT.json CTX,.. TOKENS,..` | Nemotron-3.5-Decision through `lunatic-local serve`: ready time, `phys_footprint`, latency and scored answers of `/v1/systemone` for one and eight questions in both layouts. `ND_LAYOUTS`, `ND_QS`, `ND_WARM` select layouts, question counts and whether a warm request precedes the timed one; the raw rows are `nd-rows-8k.json`, `nd-rows-32k.json` and `nd-rows-long.json` (answers cut to their decisions). |
| `nd_long.sh OUT.json TOKENS [Qs] [ctx]` | one shared-state row of eight questions at a long state |
| `lm_rows.py MODEL OUT.json CTX PROMPT_TOKENS,.. [serve args]` | a chat model through `lunatic-local serve`: first-token time of a cold and a repeated prompt, cached tokens, the answer, `phys_footprint`; rows in `lm-qwen4-131k.json` and `lm-qwen4-131k-32k.json` |
| `gemmprobe.sh` | the trunk matrix multiplies drained, quantized weights against 16-bit copies |
| `bnsweep.sh` | the same multiplies by token-tile width (64, 128, 256) |
| `pfab.sh` | prefill A/B of the token tile with one `perf_graph` build, `LUNATIC_PF_TRUNK_BN=64` against the default |

| `pfab.sh` | whole-prefill rows of the token tile by `perf_graph --pp`; raw rows in `prefill-tile/pfab-rows.txt`, the greedy line of each run in `prefill-tile/greedy-lines.txt`. Written when the tile was the default: its `bn=64` arm sets `LUNATIC_PF_TRUNK_BN=64` and its other arm sets `=128`, which is now the way to select the wide tile |
| `logits_ab.sh` | logits after a long prefill with each tile, exact comparison (`pf_logits_dump.rs` is its scratch binary: copy into `crates/cli/src/bin`) |
| `lm35ab.sh` | first token of a cold 37,657-token prompt through `lunatic-local serve` with each tile |

The dense Qwen3.5 rows are `lm-qwen35-4b-256k.json` and `lm-qwen35-9b-256k.json`.

`attn_pf_probe.rs` (scratch binary of the `cli` crate: copy into `crates/cli/src/bin`) times the dense prefill attention kernel drained for one layer; `KV_BEFORE N_Q N_HEAD N_KV HD` lays the prompt out as one chunk; `RANGE_TEST=1` makes it report how many keys a query attends.

`pplx-flash-rows.json`: `nd_rows.py` rows for `pplx-decider-flash-v1.3` from its directory (`ND_LAYOUTS=default`; the binary is read from `LUNATIC_BIN`).

`nd_rows.py` and `lm_rows.py` are the row scripts (they read the binary from `LUNATIC_BIN` and record its SHA-256 as `bin_sha` in every row); `lm464b.sh` is the corrected PR 464 server pair and `lm-464-*.json` its rows; `ablate.sh` times one pass of the dense prefill attention in the engine through a scratch hook in `crates/vk/src/metal.rs` (`LUNATIC_PF_ABLATE=dup:2` runs every dispatch whose push constant is 32 bytes and starts with the attention code twice, `drop:2` leaves it out).

`decode-position-462-{short,long}.txt` are the outputs of PR 462's `qwen35_decode_position` test on the M2 Ultra at 512 to 8,192 and at 16,384 and 32,768 tokens of context.

`nd_attn_ablate.rs` does the same for the decision attention kernel (`nd-attn-ablate-16k.txt`). `paired_decode_block.metal` and `attn-split16.patch` are the two scratch forms of the long-context decode attention against PR 462's head (`d691d95a`); `qwen35_paired_decode.rs` is the test that compares their logits with the one-head threadgroup's step by step and times the step.

`qwen4-breakdown-hook.patch` is the scratch hook that lists, duplicates, keeps or drops classes of dispatch in the Qwen4 decode step (`QWEN4_BREAKDOWN=list|dup=<class>|only=<class>|drop=<class>`); `qwen4-dup.txt` and `qwen4-breakdown.txt` are its M2 Ultra rows; `srv_decode.py` times a streaming reply.

`attn_pf_ablate.rs` (scratch binary of the `cli` crate) times the dense prefill attention kernel with one phase left out; `attn-ablate.txt` is its M2 Ultra output.

`nd_cache.py` sends three requests over one long state (eight questions, four other questions, the same four again) and reads the footprint peak; `nd-rows-466-cache.json` holds its two M2 Ultra rows.

`nd_attn_probe.rs` (scratch binary of the `cli` crate) times the decision model's bidirectional attention kernel drained for one layer at one state length.

Set `LUNATIC_BIN` to the `lunatic-local` binary and replace `<models dir>` and `<scratch dir>` with local paths; the decision rows need the lock held for the whole run, since one 65,790-token request takes 9.5 minutes.

Measured on the M2 Ultra on 2026-12-31: streaming read 757 GB/s (`memstream 1 256 8192`); a dependent device load 0.53 us (64 hops in 33 us) and about 100 threadgroups of 256 threads resident at once; the real two-row kernel alone 267 GB/s at 2560 rows up to 405 GB/s at 131072 rows with the matrix in the system cache.
