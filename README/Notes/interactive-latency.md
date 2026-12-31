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

## Candidate cleanup: redundant cold-reset KV zeroing (1a)

`GpuDecode::reset_state` zeroed every per-sequence buffer including full-context KV. On
macOS Metal every attention path bounds KV reads to written causal rows; non-macOS backends
keep the stock zeroing until covered. SSM/conv are now zeroed in place via `write_buf_with`
instead of allocating a temporary `Vec`. Frozen decision rule before paired timing: keep
wherever exact with no >3% regression on unaffected cells; report per-chip 5 ms/10% gate
results as information only. The `poisoned_kv_is_never_read_after_cold_reset` test fills KV
with f16 quiet NaN, checks valid KV/conv/SSM bytes, 18 full-logit rows, 17 teacher-forced
steps, fixed-seed draws, 9-row `verify_batch_tree_opts`, wide 33-row `verify_wide_burst_step`
on NAX, and greedy/seeded streams against zero-filled KV. It passed on M5 Ultra (`nax=true`)
and is queued on the other fleet Macs; the non-Metal backends remain on stock zeroing.

## Related

- [Prefix cache notes](prefix-cache.md)
- [Hybrid inference guide](../Guides/inference/hybrid-inference-serving-guide.md), sections 2.4 and 8
- Disposable probes and handoff: committed on `plan/001-latency-01a2` at `59ca975`, working copies under
  `tmp/interactive/` on the operator Mac.
