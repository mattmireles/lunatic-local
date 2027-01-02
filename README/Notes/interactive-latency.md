# Interactive latency and idle wake

Static and measured findings for [Plan 001](../../Plans/001-inference-throughput-and-latency-plan.md), starting from
the LunaRoute `ae4568f` control. Numbers below are a one-observation-per-cell screen with a disposable
`clock.py` + `stages.py` instrumented build, `LUNATIC_P001_STAGES=1`, one loopback client, Qwen3.5-0.8B-Q4_K_M,
`--ctx 16384 --no-draft --no-mmproj`, single slot. They identify where time goes; they are not the paired
100-request gate.

## Symptom: the first GPU-dependent request after idle is slower

A 64-token prompt plus an 18-token extension, measured from request send to the first visible SSE delta:

| Chip | 0 s idle | 3 s idle | 30 s idle |
| --- | ---: | ---: | ---: |
| M1 | 63.08 ms | 86.35 ms | 93.76 ms |
| M2 Ultra | 30.25 ms | 64.15 ms | 88.90 ms |
| M4 Max | 17.03 ms | 44.02 ms | 78.50 ms |

A fresh 64-token miss likewise rose (M1 88 → 119 ms, M2 Ultra 41 → 109 ms, M4 26 → 47 ms). An exact
retry using the live in-place state stayed at 0.5–2.5 ms and skipped GPU work. Exact retries that need a
bank restore can still pay a GPU submission (the stock idle probe's 128-token exact cells paid 13.8–47.5 ms
on M4 Max after idle).

Fleet M5 Ultra stage run (stock `stages` build, 64-token prompt, 16K ctx, Botnet pinned job):
miss TTFT 25.4 / 45.7 / 64.2 ms at 0/3/30 s (GPU wait 18.6 / 38.2 / 50.9 ms; restore
5.1 / 4.9 / 11.0 ms); extension 21.5 / 33.2 / 44.2 ms (GPU wait 19.8 / 31.6 / 41.4 ms);
exact 0.48 / 1.01 / 0.79 ms; 128-token miss 30.5 / 66.9 ms and extension 21.5 / 48.5 ms
(0 s / 30 s); expected cached counts 64/64 on exact/extensions and 0 on misses.

### Harvested fleet series (2027-01-01)

Isolated Botnet runs on the `ae4568f` release plus the token clock (`interactive`) and the unmodified
release (`stockidle`), Qwen3.5-0.8B Q4_K_M, 64-token prompt, one observation per cell. `interactive`
verified 18 requests with 0 empty streams on five chips; M1 Air and M6 were still queued
(`hosts_busy` / `host_unhealthy`) and have no row.

| Chip | Extension 0 s | 3 s | 30 s | Miss 0 s | 3 s | 30 s | Exact (all idles) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | 64.1 | 92.4 | 110.3 | 95.1 | 118.3 | 345.0 | 1.1–1.9 ms |
| M2 | 49.3 | 97.8 | 99.8 | 69.2 | 144.4 | 139.2 | 0.7–1.2 ms |
| M2 Ultra | 30.0 | 64.8 | 91.7 | 41.2 | 74.6 | 122.0 | 0.9–1.0 ms |
| M4 Max | 16.7 | 69.2 | 39.1 | 27.0 | 69.7 | 74.6 | 0.6–4.1 ms |
| M5 Ultra | 19.5 | 39.3 | 37.1 | 29.0 | 45.3 | 39.5 | 0.4–0.7 ms |

The unmodified release (`stockidle`, 1-token replies, M1/M2/M2 Ultra) shows the same penalty: extension
64 → 94 → 129 ms (M1), 56 → 85 → 97 ms (M2), 30 → 91 → 72 ms (M2 Ultra) at 0/3/30 s. So the delay is
not the disposable clock. The penalty is not monotone in idle time and each cell is one observation, so it
remains a screen, not the gate. GPU-free exact hits stay ≈1 ms at every idle.

`stockidle` on M4 Max and M5 Ultra stopped at `cold vs return mismatch in output_sha256`: the same seeded
sampled request hashes differently at 0 and 197 cached rows. That is the prefill-partition dependence
recorded below, now reproduced on a second Apple9 chip. It is a harness-comparison failure, not stale cache
bytes. Rerun those two chips with matched-cut controls before using their idle cells.

## Where the time goes

Server stages are host offsets from HTTP receipt (`crates/model/src/qwen35_metal.rs` prefill, `http.rs`
receipt, `serve/src/lib.rs` queue). On all three chips the Metal version is 4, where only the host wait
`gpu_wait_end - gpu_wait_begin` is observable; `gpu_device_ns` is null.

| Chip / cell | Host receipt → first submit | GPU host wait 0 s | 3 s | 30 s |
| --- | ---: | ---: | ---: | ---: |
| M1 extension 18 tokens | ≤ 0.26 ms | 60.59 ms | 83.89 ms | 90.51 ms |
| M2 Ultra extension | ≤ 0.68 ms | 28.29 ms | 61.99 ms | 85.60 ms |
| M4 Max extension | ≤ 0.26 ms | 15.22 ms | 42.24 ms | 73.89 ms |

Host enqueue, admission, tokenization and first-submission encode are sub-millisecond on the extension path
all the way to 30 s idle. The idle increase is inside the first GPU submission's host wait. A trivial
64-row bank restore on M4 Max took 0.26 ms warm and 34.12 ms after 30 s idle, so the wait is not proportional
to the prefill work; Metal 4 exposes no device timestamp or queue-start timestamp to separate clock wake
from execution.

On a miss, `restore_best_prefix` takes the cold branch and calls `GpuDecode::reset_state`, which allocates a
zero `Vec` and copies it into every per-sequence buffer, including the full-context KV cache
(`crates/model/src/gpu.rs:1297`). Its measured stage time was 4.9/3.7/3.7 ms on M4 Max, 8.2/32.0/33.5 ms on
M2 Ultra and 11.2/24.2/18.1 ms on M1 at 0/3/30 s. That is a host copy before the first GPU submission, and
the KV rows are not read before being overwritten by causal prefill; only recurrent/convolution state must
be zeroed. It is a candidate for exact removal but needs the split-cache parity control.

## Decision

- A bounded wake triggered by request receipt has at most the host slack above (<1 ms on extensions, and at
  most a few ms on misses after removing the redundant KV zeroing). It cannot overlap the tens-of-ms GPU
  wait, and there is no pre-arrival client hint. Keep stock idle behavior until a real pre-arrival signal or
  GPU-timestamp measurement exists.
- Do not infer a GPU wake solely from a host timing residual; the Metal 4 wait includes queue, wake and
  execution.
- Record an idle baselining job per chip rather than treating this screen as the paired gate.

## Image-prefix decoder-state reuse

The ordered-input census (`README/Notes/fixtures/interactive/vision/eligibility.py`, branch
`plan/001-latency-01a2`) passes its synthetic cases, but no owner trace carries ordered decoder inputs
(tokens, image and embedding hashes, M-RoPE grid, valid checkpoint rows, lifetime). A check of TalkTastic's
ScreenContext notes and Qween's live-cua receipt found only scripted aggregate receipts (15 turns, no
ordered decoder data; one saved `GraftScreenPrefixCache` measurement of 4B same-screen latency). No new
decoder-state cache is implemented without representative hit-rate evidence; this is a recorded limit.

## Priority experiment: is the idle penalty GPU power state? (owner: Matt; lead: plan 001)

The screen above shows the first GPU submission waits 30–90 ms after idle whatever the work (a 64-row bank
restore took 0.26 ms warm and 34 ms after 30 s). Waking at receipt cannot overlap that. The remaining
options are to delete the idleness or get a signal before the request. One stock-binary experiment decides
which, with no engine change:

- **Tool:** a separate process on the same Mac that commits a trivial Metal compute dispatch every 20 ms
  (`keepwarm`), plus a CPU-spin control with no GPU use.
- **Arms, alternated, ≥10 pairs per chip:** none; GPU keepwarm running through the idle; CPU spin; GPU
  keepwarm stopped 0, 20, 100 and 500 ms before the request (ramp-down time).
- **Cells:** the `stockidle` extension and miss cells at 3 s and 30 s idle, Qwen3.5-0.8B Q4_K_M, stock
  `main`. Report median and range, with the expected cached count checked.
- **Verdict (binding):** GPU keepwarm removes ≥ 50% of the penalty and the CPU spin does not ⇒ GPU power
  state. Design a bounded in-engine keep-warm tail after each request (window from observed gaps, off on
  battery or Low Power Mode, cancelled on memory pressure) and gate it on measured idle energy (needs
  `powermetrics` or a wall-power meter; the owner supplies access) and zero decode-throughput regression.
  Otherwise delete the idle workstream and keep stock behavior.
- The cheaper alternative if a real client can announce intent is an opt-in warm call; no client sends one today.

### Results so far (harness v1: a 170-token uncached prompt after the idle, 10 pairs, stock Qwen3.5-0.8B)

First-token time, median ms, idle 3 s / 30 s. Receipts: `receipts/plan-001/idlewake-m5-ultra-v1.json`;
M2 Air rows are in the room (#1493) and on `notes/m2-air-decode-roofline`.

| Arm | M5 Ultra 3 s | M5 Ultra 30 s | M2 Air 3 s | M2 Air 30 s |
| --- | ---: | ---: | ---: | ---: |
| none | 72.5 | 76.2 | 252.7 | 262.4 |
| GPU keep-warm (tiny) | 73.7 | 75.9 | 251.6 | 259.4 |
| GPU keep-warm, 512 MB per tick | 74.7 | 78.3 | 303.8 | 300.4 |
| CPU spin, one core | 71.5 | 74.6 | 224.2 | 227.3 |
| GPU keep-warm stopped 20 / 100 / 500 ms before | 73.1 / 73.7 / 72.3 | 75.3 / 74.9 / 77.1 | 250.6 / 248.8 / 260.0 | 253.7 / 259.5 / 256.2 |

- A GPU keep-warm removes none of the delay on either chip, so the wake is not GPU power state. Idle GPU power
  on the M5 Ultra is about 1 W with or without a keep-warm (0.99 / 1.02 / 1.20 W), so a keep-warm would not have
  been costly, but it buys nothing.
- One busy CPU core is the only arm that helps: 1 to 3 ms on the M5 Ultra, 28 to 35 ms (11 to 13%) on the M2 Air.
- v1 has no idle-0 control, and its timed request is a full prefill, not the cached extension the first screen
  measured (where the rise appears between 0 and 3 s and does not keep growing to 30 s). The chat-shape
  extension with an idle-0 control (harness v2, `--mode chat`) is the deciding run; its rows are pending.
- A cached extension needs the chat shape: the saved state sits at the end of the whole prompt, so a timed
  request that only appends words to the last user message restores nothing on main `596a56ed`.

### Results, chat shape (harness v2 `--mode chat`, cached 157–159 of about 190 tokens on every row)

First-token median ms, idle 0 / 3 / 30 s, stock Qwen3.5-0.8B Q4_K_M, 10 pairs. M2 Air: MacBook Air M2, main
`596a56ed`, receipt `receipts/plan-001/m2-air/idlewake-v2lead-m2air.json` (branch `notes/m2-air-decode-roofline`,
`a35fb096`). M4 Max rows are miss mode (cached 0, prompt about 168), idle 3 / 30 s, receipt `idlewake-m4.json`.
M6 is miss mode (cached 0 across all 140 timed requests; prompt 168–173, cold prefill, 1-s smoke already in the
slow state), idle 3 / 30 s, binary `9fb0fef8`.

| Arm | M2 Air 0 / 3 / 30 s | M4 Max 3 / 30 s | M6 3 / 30 s |
| --- | ---: | ---: | ---: |
| none | 96.0 / 134.3 / 145.4 | 110.6 / 111.5 | 82.4 / 83.0 |
| GPU keep-warm | 96.1 / 136.5 / 140.1 | 109.3 / 110.0 | 79.5 / 83.0 |
| GPU keep-warm, memory streaming | 120.1 / 161.9 / 167.1 | 110.3 / 111.4 | 104.2 / 114.2 |
| GPU keep-warm stopped 100 ms before | 118.9 / 135.9 / 135.4 | 109.7 / 110.7 | 82.2 / 83.8 |
| CPU spin, one core | 96.3 / 113.4 / 115.1 | 73.9 / 75.1 | 54.0 / 54.5 |
| CPU spin, every core but one | 107.2 / 143.2 / 146.9 | not run | not run |

- The penalty is CPU state, not GPU power state: the GPU arms on three chips (M5 Ultra, M2 Air, M4 Max) remove
  none of it. One busy core removes about half on the M2 Air (134 to 113 ms at 3 s) and a third on the M4 Max
  (110 to 74 ms), and holds the first token within 3 ms of the idle-0 value on the M2 Air.
- It appears within 3 s of idle and does not keep growing to 30 s. Every core busy does not help, so it is not
  plain idle-core wake.
- Thread QoS is not the cause. `LUNATIC_QOS=interactive` on the main thread (`perf/qos-idle-01a2`, binary
  `7a8284d6`) on the M2 Air: none 129.9 / 143.8 ms unset, 133.0 / 139.9 interactive, 139.4 / 141.2 unset again
  (3 s / 30 s); the two unset runs differ by 10 ms and interactive changes nothing outside that spread.
- Polling the Metal command buffer instead of parking the wait thread is also not the cause.
  `LUNATIC_SPIN_WAIT=1` at the 8 `waitUntilCompleted` sites (`perf/spinwait-idle-01a2` `947a97f7`, binary
  `53a0c04f`) on the M2 Air: none 135.0 / 144.0 ms spin vs 128.2 / 136.6 and 131.4 / 146.7 unset at 3 / 30 s,
  inside run-to-run spread; CPU-spin arm unchanged. No decode/prefill cost difference outside spread.
  Results on three chips now rule out GPU power state, thread QoS and a parked wait thread.
- Open: does a cheap duty-cycled core (10% / 1% of every 10 ms) hold the fast CPU state? Arms `cpu_duty_10`
  and `cpu_duty_1` are in harness `e0397de3`; M2 Air, M4 Max and M6 runs pending. If full spin is required,
  close the idle workstream and keep stock behavior.

## M4 Max sampled prefill-cut split

With stock `ae4568f`, an identical 229-token sampled chat (`T=0.6`, `seed=947`, `top_k=40`, `top_p=0.95`)
produced output hashes `315ccb55…` at 0 cached rows and `236a5b1e…` at 197 cached rows. The later live state
through the last assistant header (225 cached) matches the cold hash, matching the earlier diagnosis: the
output depends on the prefill partition, not on stale cache bytes. Keep the failed comparison visible and
compare continuation state at matched cuts; do not count the 229-vs-197 comparison as a cache error.

## Long-prefix idle screen

On the 15,872-token prompt at `--ctx 16384`, the M2 Ultra and M4 Max measured a full miss
of 7.267 s / 4.303 s and a 128-token reply extension that rose from 165.7 / 75.5 ms at 0 s
idle to 216.1 / 101.5 ms after ~30 s idle (the 1-token sequence had a nominal 30 s sleep
after an exact replay, so its actual GPU gap was ~60 s: 171.4 -> 254.7 ms M2 Ultra and
79.5 -> 130.1 ms M4 Max). A return after another conversation rose from 171.5 -> 249.9 ms
and 78.9 -> 135.3 ms. Host receipt→first GPU submit was 0.40/0.27 ms on extension, 0.43/0.19 ms
on return, and 9.51/5.57 ms on miss, of which 8.65/4.80 ms was `reset_state`. After the
redundant KV zeroing is removed, no prefix length leaves ≥5 ms of pre-submit host work for
a request-receipt wake to overlap.

## Candidate cleanup: cold-reset KV zeroing (1a) — rejected skip, kept in-place zero

First candidate skipped KV zeroing on macOS Metal. Paired 5-pair tests rejected it: M1 `miss_1_i0`
91.76→77.82 ms (-15.2%, 5/5) and M2 Ultra 41.24→33.48 ms (-18.8%) won, but M4 Max `miss_1_i30` regressed
47.2→76.3 ms (+60.9%, stock faster in 4/5 pairs) and M1 `miss_1_i30` only improved 117.50→116.56 ms
(2/5 wins) with GPU wait rising +13.7 ms while restore fell 17.6 ms. Skipped KV writes shifted page/residency
cost into the first GPU submission; the failed cell is recorded and the skip was reverted.

Kept candidate (b68cce1): keep KV in `reset_idx` on every backend, but zero every per-sequence buffer in
place through `write_buf_with` (no temporary host `Vec`, no second copy). Frozen rule before timing: keep
wherever exact with no >3% regression on unaffected cells; report per-chip 5 ms/10% gate results as
information only. Paired 5-pair results (outputs identical in every pair; peak RSS -25–29 MiB):

| Chip | `miss_1_i0` stock→cand | `miss_1_i30` stock→cand | extension / exact |
| --- | ---: | ---: | --- |
| M1 | 90.79→82.39 ms (-9.3%, 5/5) | 115.45→108.65 ms (-5.9%, 4/5) | +0.4% / sub-ms |
| M2 Ultra | 41.84→34.42 ms (-17.7%, 5/5) | 95.07→84.28 ms (-11.4%, 3/5) | -0.1% / sub-ms |
| M4 Max | 23.47→19.84 ms (-15.5%, 5/5) | 70.90→46.90 ms (-33.8%, 4/5) | +0.3% / sub-ms |
| M6 Mini (independent local run) | 27.90→18.41 ms (-34.0%, 5/5) | 76.49→61.35 ms (-19.8%, 4/5) | +0.1 ms / +0.06 ms (sub-ms noise) |

Restore fell 12.25→3.35 ms (M1), 9.10→1.76 ms (M2 Ultra), 4.05→0.94 ms (M4) while GPU wait stayed flat;
M4's 30 s idle cell is now a win instead of the skip-zero regression. M6 Mini independent run: `miss_128_i0`
27.68→18.89 ms (-31.8%, 5/5), `ext_1_i30` 63.64→47.99 ms (-24.6%, 5/5), exact 0.40→0.46 ms
(sub-ms noise); outputs match 5/5 in every cell; RSS 1170→1160 MiB. M1 Air/M5 pairs remain
queued/busy (M1 Air host headroom 3.3 GiB / swapouts; no isolated lane claim).

The `poisoned_kv_is_never_read_after_cold_reset` test fills KV with f16 quiet NaN, checks valid KV/conv/SSM
bytes, 18 full-logit rows, 17 teacher-forced steps, fixed-seed draws, 9-row `verify_batch_tree_opts`, wide
33-row `verify_wide_burst_step` on NAX, segmented `eval_logits_batch` with unequal suffixes, a multi-chunk
cold prefill and greedy/seeded streams against zero-filled KV. It passed on M5 Ultra (`nax=true`), M1, M4 and
M2 Ultra (`nax=false`); M6/M1 Air queued.

Post-1a long-miss screen (M5 Ultra local under the lock, `tmp/candidate2/a/cli`): 15,872-token miss
receipt→first submit 2.17 ms, restore 0.90 ms, GPU wait 62.46 ms; extension 0.56 ms submit
(93.4 ms TTFT), return 0.56 ms submit (94.4 ms TTFT). No ≥5 ms pre-submit host window remains
for a request-receipt wake; Test 1's post-1a condition holds on the long prompt.

## Larger resident model (Qwen3.5-4B-Q4_K_M, 16K context)

One-observation-per-cell stock `stages` binary, same short/long protocol with `--ctx 16384 --no-draft`:

| Chip | short 64-tok miss 0 s / 30 s | extension 0 s / 30 s | exact retry | 15,872-tok miss | 128-tok extension 0 s / 30 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 | 456 / 524 ms (128) | 346 / 438 ms (128) | 1.0–1.5 ms | ~40.5 s | — |
| M2 Ultra | 139 / 220–236 ms | 103 / 193–205 ms | 0.8–1.9 ms | 22.06 s | 281 / 396 ms |
| M4 Max | 89 / 145–148 ms | 52 / 138–140 ms | 0.4–3.0 ms | 18.04 s | 131 / 238 ms |
| M5 Ultra (isolated short4b) | 52–54 / 106–125 ms | 25 / 93–115 ms | 0.4–1.2 ms | — | — |

All long-prefix hit counts were exact (15,872 cached on exact/extensions/returns; 0 on misses); returns after
another conversation matched extension times. The 4B idle and reset penalty is proportionally similar to
0.8B; M1 Air/M5/M6 rows are queued.

## Phase 2 calibration: stock lookup on one-tool call

Stock `ae4568f` + env-gated burst/ID logging, Qwen3.5-0.8B and 4B Q4_K_M, greedy, thinking disabled,
one `get_weather(city: string)` tool, `--no-draft`. Three prompts; M1/M2 Ultra/M4 identical engine counts:
`emitted=26`, `spec_passes=3`, `plain_passes=11`, `proposed=45`, `accepted=11`, `proposed_pred=0`,
`accepted_pred=0`. First visible delta and parseable tool call coincide because the SSE handler buffers
tool arguments until `</tool_call>`; cold prefill dominates send-to-call, then 14 decode passes.

A pure Rust simulation with the real tokenizer and the schema views (`schema_shadow_views`) against the same
25-token output predicts `spec_passes=2`, `plain_passes=3`, `proposed=27`, `accepted=20` (5 decode passes,
vs 14). Schema views are ordinary `shadow_views`; `prediction_tokens`/`from_prediction` remain reserved for
explicit `prediction`. The fleet gate (5 alternating paired repeats, 22 tool/recovery cases + 12 JSON cases,
plus supplied-prediction arm) is queued on M1/M1 Air/M2 Ultra/M4/M6.

## Phase 2 schema drafting gate (M2 Ultra and M4 Max, Qwen3.5-0.8B Q4_K_M)

Five alternating stock/candidate repeats, resident server, 34 gate cases (13 tool-schema
cases, 12 JSON-schema/response-format cases, 9 recovery/no-tool/cap/stop/seeded/cancel cases)
plus 3 calibration and 3 supplied-prediction cases. Stock binary 76bb2079…, schema candidate
2b8a3f33…, both release `--no-draft --ctx 8192 --no-mmproj`. `schema_shadow_views` adds only
ordinary shadow views; explicit prediction stays on `prediction_tokens`/`from_prediction`.

Calibration (three prompts, one `get_weather(city)` tool; same engine counts on both hosts):
stock uses 14/14/15 decode passes (3 spec + 11/11/12 plain), `proposed=45`, `accepted=11`,
`proposed_pred=0`; automatic schema uses 5/5/6 passes (2 spec + 3/3/4 plain), `proposed=20`,
`accepted=20`, `proposed_pred=0`; stock supplied-oracle prediction uses 3/3/4 passes with
`proposed_pred=22`, `accepted_pred=22`. Send-to-usable-call medians on M2 Ultra:
228.2→176.9→173.0 ms (p1), 141.5→95.2→86.9 (p2), 146.3→99.5→88.8 (p3);
M4 Max: 138.6→98.6→96.2, 94.4→58.0→51.2, 98.3→61.3→52.0.

Held-out gate medians (5 pairs; time is send-to-usable-call for tools and send-to-complete-
valid-JSON for JSON; all 11 valid JSON tasks and all eligible tool calls improved ≥10%):

| Host | Tool calls valid / cases | Tool time median | Tool passes | JSON valid / cases | JSON time median | JSON passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | 11 / 13 | -22.2% (range -28.7..-12.7) | 15–32 → 6–18 | 11 / 12 | -29.5% (min -21.6) | 23–42 → 11–29 |
| M2 Ultra | 11 / 13 | -23.9% (range -29.4..-11.8) | 15–32 → 6–18 | 11 / 12 | -25.4% (min -19.1) | 23–42 → 11–29 |
| M4 Max | 12 / 13 | -25.8% (range -34.7..-18.1) | 15–32 → 6–18 | 11 / 12 | -28.8% (min -23.4) | 23–42 → 11–29 |
| M6 Mini (opt-in) | 11 / 13 | -32.2% (range -39.4..-19.4) | 15–32 → 6–18 | 11 / 12 | -36.1% (min -21.1) | 23–42 → 11–29 |

All eligible tool calls/JSON tasks had identical raw greedy IDs, parsed arguments/content,
finish reasons and usage; non-call model outputs (M2 Ultra t07/t12, both hosts j12 token-cap
truncation) also matched content/finish/usage (j12 is `length` and invalid JSON in both arms).
Seeded fallback (r08, T=0.6/seed42) and stop-point (r07, stop=Paris) outputs matched raw IDs;
passes fell 14→5 and time fell -51.2% / -55.3% (M2 Ultra) and -58.6% / -61.8% (M4 Max).
Caps max_tokens 1/5/15 matched content/finish/usage (stock's early-return path has no ID log;
candidate records one token; content identical). Cancellation disconnected at the first delta
in 10/10 runs per host and `/v1/models` stayed alive; the following request succeeded.
No-tool/history cases produced identical outputs with identical passes (r01/r02/r03
unchanged; M4 r03 +3.2% median = +1.0 ms over 30–38 ms samples, raw IDs identical).
Schema reasons: 150 `ok`, 15 `no_tools_or_schema` per host (tool_choice=none drops tools
before prompt prep); candidate had zero accepted drafts only on those recovery/no-call cases.
SSE parser cost median 5.8–6.9 µs (max 56–60 µs); interval from first `<tool_call>` token
action to parseable arguments median 28.8 ms (M4) / 41.5 ms (M2 Ultra), max 84.6 / 150.4 ms.
M1 calibration times: p1/p2/p3 valid-call medians 631.7→492.3→467.2, 358.1→216.4→190.9,
365.0→226.4→190.2 ms (stock→automatic→supplied prediction); M1 parser median 7.3 µs (max
86.9 µs), first-call-token-to-parseable median 108.8 ms (max 333.2 ms). M6 Mini opt-in gate (five repeats, candidate 97268cab with `LUNATIC_SCHEMA_DRAFT=1`): all
structured raw IDs/content/args/finish/usage matched and every valid tool/JSON task improved
≥19%; schema reason `tool_choice_none`/`no_tools_or_schema` recorded. M6 default (schema
drafting off) matched stock raw IDs on all 34 gate cases (candidate 0 views,
`schema_draft_disabled`; same passes), confirming stock-default behavior. Local M5 final
candidate (97268cab) default-off matched stock IDs on t01/j01/open o01/o05/r03; with
`LUNATIC_SCHEMA_DRAFT=1` it reproduced schema views and the known open-ended o01/o05
divergences. M1 Air/M5 isolated rows remain queued/busy; M2 Air was reachable late and its
queued rows are pending.

M5 Ultra local under the GPU lock (final combined binary 3ba3004… with footprint
skip-verify graphs, not an isolated Botnet row), five alternating repeats: tool calls
median -37.2% (range -42.6..-21.8, 11 valid/13), JSON median -30.3% (min -12.0, 11 valid/12);
passes identical to the table; all structured raw IDs/args/content/finish/usage matched;
canonical/controls IDs matched (r03 plain 31.5→21.3 ms, passes identical); 10/10 cancel
disconnect+alive.

## Open-ended-value parity sweep (five repeats, M1/M2 Ultra/M4 Max)

Follow-up to the second-opinion review: 10 additional prompts whose generated values are not
given in the request (code JSON, write_file/edit_file generated code, email body, risks JSON,
binary-search JSON, haiku JSON, CSV script, explanation JSON, PR comment). Same binaries and
5 alternating repeats as the gate; arms `stockA`, `stockB`, `candidate automatic`.

- StockA vs stockB raw IDs matched 5/5 and stockA was identical across repeats 5/5 on all 30
  host/case cells: stock was stable in this sweep (no observed SpecGovernor run-to-run flip).
- Automatic schema views matched stockA raw IDs/args/content/finish/usage 5/5 on 7/10 prompts
  (`write_file` generated code, `edit_file`, email body, binary-search JSON, haiku JSON,
  explanation JSON, PR comment) on all three hosts.
- Automatic diverged 5/5 on 3/10 prompts every host:
  - `o01-codejson` (open-ended code_lines array): M1/M2 Ultra stock `stop` at 71 ids vs
    automatic `length` at 128 ids; M4 Max stock itself was `length` 128 (chip-specific stock
    difference) while automatic stopped at 71 (`stop`) with different code tokens. Parsed
    finish reason changes both ways; this is a real failing workload.
  - `o05-risks` (free-text summary + risks array): raw IDs/content differ 5/5 on all hosts
    (e.g. "a number" vs "all decimal"), finish stays `length`.
  - `o08-writefile2` (generated CSV script in a tool call, truncated at max_tokens=128): raw
    IDs differ 5/5 on all hosts while visible tool args/content are empty/identical because
    the truncated call never closes; raw-ID gate still fails.
- On matching open prompts automatic still reduced time (M1 `o02` 1282→1050 ms, `o04`
  1357→1105, `o10` 1181→949; M2 Ultra/M4 similar ~15–25%).

Decision after this sweep and the two-model second-opinion reviews (gemini-4-neon,
claude-opus-5-5): **do not promote automatic schema drafting by default**. The frozen
structured gate remains implementation evidence, but the open-ended-value gate fails raw-ID
parity against a stable stock control, so the feature is **opt-in only**
(`LUNATIC_SCHEMA_DRAFT=1` on macOS Metal); default stock behavior is unchanged. Record
`o01-codejson`/`o05-risks`/`o08-writefile2` as failed parity workloads; track bit-exact
batched-verify kernels as the follow-up needed for default promotion. `LUNATIC_SUFFIX=0`
suppresses automatic lookup/schema views but does not disable `qwen35_metal.rs`'s raw-prompt
3-gram lookup; do not describe it as a full M=1 escape hatch.

## Speculative verifier exactness probe (2026-12-31)

The existing Qwen3.5 Metal burst verifier is not bit-exact with plain `M=1` decode on
near-ties, matching the documented batched-`M` reduction-order caveat for other speculative
paths (`docs/BENCHMARKS.md`, DFlash-2 parity). A diagnostic test on Qwen3.5-0.8B Q4_K_M
(`verify_batch_tree_opts` 8 rows + `restore_accepted_tree(accepted=8, total=8)` versus
eight plain `dec.step` tokens from the same prompt, M2 Ultra and M4 Max) returned matching
argmax predictions for all 8 rows but different state bytes in every new KV row: SSM
9,437,184 bytes (5.4M differ), conv 1,327,104 bytes (974k differ), KV 2,519,040 bytes
(60,750 differ, first at row 197 = 201,728 bytes = first new token row). The state diff is
rounding-level (not a stale/leaked row), but it is enough to flip later near-ties.

The same probe with stock `ae4568f` + `LUNATIC_LOG_IDS` on an open-ended JSON code prompt
(`{"language": "Python", "code_lines": ["def sort_list...`): stock without accepted drafts
emits 53 ids; a stock `prediction` prefix of only the first 8 tokens (`{\n  "language":
"Python",\n`) changes output at token 19 (stock `727`, accepted-batch `1445`) and does not
stop at EOS within 128 tokens. Prefixes of 14, 16, and the full 52-token answer do the same
on both M2 Ultra and M4 Max. Structured JSON extraction tasks and tool calls with values
given in the prompt matched raw IDs in the local screen, but exact raw-ID parity cannot be
claimed for every prompt while the batch verifier arithmetic differs from `M=1`. Record the
open-ended code prompt as a failed exactness workload; keep `LUNATIC_SUFFIX=0` as the escape
hatch and compare matched structured gates separately.

## Footprint integration (52c44f8 / cherry-picked 64990827)

Cherry-picked the M6 reviewer's `GpuDecode::new_light` / `Qwen35MetalEngine::open_with_verify`
text-only skip (verify lanes v/v8/MTP unused by Qwen35Metal), FP16 `i_logits_spec` sizing
(-7.9 MB), and exact FP16 `snap_ssm` sizing (-28 MB 0.8B / -75 MB 4B). Their paired M6 Mini
(`--no-draft`, memory sidecar, alternating base/cand): 0.8B peak footprint 1060→963–967 MB,
max RSS 1125→1104 MB, 4B peak 3788–3821→3574–3577 MB, max RSS 3865→3837 MB, startup
0.55–0.71→0.43–0.72 s (0.8B) and 0.97–1.49→0.75–0.86 s (4B), identical greedy hashes,
first_ms unchanged. Their follow-up M6 PR #424 (separate branch) reports further sidecar and
NAX GDN prefill gains; not part of this branch's control.

## Upstream synchronization

Upstream advanced from control `ae4568f` through `04483867` (merged `a9db7401`) and then
`2c1c4e41` (merged `10794a8f`: pplx-decider-v4/Locate, Nemotron Decision HF, CUDA/GLM5
vision, Vulkan shader updates). The Qwen35 Metal/`gpu_prefill`/kernel paths used by these
measurements are unchanged by both merges; `cargo check` passes and a fresh
upstream+logging control binary was built (558efdca…). A final local-M5 recheck against
the post-merge binary remains the recorded integrated control when the GPU lock is free.

## Hardware coverage gaps (explicit)

- **iPhone / iPads:** no native macOS/Metal `lunatic-local` binary or Borg dev-run lane;
  fleet status shows the iOS agents offline. Unsupported/unavailable; not inferred from Macs.
- **M1 Air (8 GiB MacBookAir10,1):** isolated ram8 lane heartbeats cold but host headroom
  3.3 GiB/swapouts prevented claims (`hosts_busy`); jobs cancelled after timeout. No row.
- **M2 Air:** Botnet lane was unhealthy/offline for my queued jobs; 01a2ce43 ran a local
  M2 Air slice (stock upstream d13bfb7, 4B Q4_K_M recorded 63–70 ms/token, matvecs 60–66 ms,
  streaming read 71–81 GB/s; PR #421 one-row slower +1–11% on 4B) and owns that row.
- **GB10 CUDA:** not present in the Borg fleet; CUDA B/E gates and GB10 Phase 4/5
  measurements remain unqualified.
- **M5 Ultra fleet lane:** blocked by other Borg runs for much of the session; local
  under-lock rows are labelled local above; one isolated `stages` job completed
  (`stages-r1-m5`) and `short4b-r1-m5`/`model_1a22-r1-m5` ran late.

## Related

- [Prefix cache notes](prefix-cache.md)
- [Hybrid inference guide](../Guides/inference/hybrid-inference-serving-guide.md), sections 2.4 and 8
- Disposable probes and handoff: committed on `plan/001-latency-01a2` at `59ca975`, working copies under
  `tmp/interactive/` on the operator Mac.
