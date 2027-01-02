# M4 Max R3 split-attention diagnostic (Plan 003 Phase 0B)

**Date:** 2027-01-02 PT
**Host:** m4-max-studio, Apple M4 Max (32 GPU cores), 36 GiB UMA, macOS 27.3.1 (26C91).
**Plan revision:** `da295502…` / read `ea7b4267e752c2aa9faa16d51cbfe0321291b742` in isolation; fork base `d3a4629e22195eab76db4557c7ed15984190c87f`.
**Status:** Diagnostic complete; no production files changed.

## Build and dispatch

Disposable scratch build from `d3a4629e` + `p003v2.patch` + `controls.py` + M5's `r3_diag.patch` + `r3_exact_shape_guard.patch` (restricts R3 to exactly 24Q/4KV/HD256), plus a 10-line `P003_DISPATCH` stderr instrumentation (`scripts/m4-dispatch-log.patch`). Binary SHA-256 `b11c257dcc296de2449e897c987fa027667f3f173ac2de848a2354b7ddbd8c8d` (`scripts/bin.sha`).

Every arm ran under `/usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock` + `heavy.sh --quiet --wait 7200` + `monitor`, with `LUNATIC_SIDECAR=file CAP=49152 P003_EXTEND=1 LUNATIC_BANK_BUDGET_MB=0 LUNATIC_ATTN_STAGE=4`, frozen 32,000-token prompt and 64-token suffix (hashes `981ee0a3…`/`4df04801…`, `d8dc8319…`/`f4e1e2a1…`), Q4_K_M GGUF SHA-256 `e00082f7…3e520`. All arms used the same diagnostic binary (no rebuild between arms).

Dispatch proof in each `runs/<arm>/dispatch.txt` / `err.log.gz`:

| Arm | Env switches | `P003_DISPATCH` |
| --- | --- | --- |
| `m4-r3-r1` | `P003_SPLIT=1 LUNATIC_ATTN_R3=0` | `split_ok=true r3_ok=false attn_stage=4 r3_env=Some("0") split_env=Some("1")` |
| `m4-r3-r3` | `P003_SPLIT=1 LUNATIC_ATTN_R3=1` | `split_ok=true r3_ok=true attn_stage=4 r3_env=Some("1") split_env=Some("1")` |
| `m4-r3-r3-r2` | reverse order R3 | `split_ok=true r3_ok=true attn_stage=4 r3_env=Some("1") split_env=Some("1")` |
| `m4-r3-staged-r2` | `P003_SPLIT=0 LUNATIC_ATTN_SPLIT=0 LUNATIC_ATTN_R3=0` | `split_ok=false r3_ok=false attn_stage=4 r3_env=Some("0") split_env=Some("0")` |

R3 followed a 12 s gap after R1 in the first pair; the reverse pair ran R3 then the split-off staged control on the same binary (separate lock acquisitions; no concurrent workload).

## Results

| Arm | Prefill s | Prefix decode ms/step (tok/s) | Cached ms/step (tok/s) | Cached TTFT ms | Replay full / rest / only ms | Phys peak/settled GiB | Wired peak/settled GiB | Compressed GiB | Swapout / swapin | Pressure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m4-r3-r1` | 208.26 | 89.31 (11.20) | 89.20 (11.21) | 1041.5 | 88.79 / 40.42 / 48.57 | 4.607 / 4.607 | 20.175 / 20.157 | 0.853 | 0 / 12 | 1 |
| `m4-r3-r3` | 208.48 | 62.15 (16.09) | 62.41 (16.02) | 1033.3 | 62.32 / 13.57 / 48.87 | 4.604 / 4.604 | 20.339 / 20.229 | 0.000 | 0 / 4 | 1 |
| `m4-r3-r3-r2` | 208.47 | 62.12 (16.10) | 62.15 (16.09) | 1025.1 | 62.09 / 13.46 / 48.69 | 4.604 / 4.603 | 20.223 / 20.223 | 0.000 | 0 / 12 | 1 |
| `m4-r3-staged-r2` | 208.36 | 64.76 (15.44) | 64.73 (15.45) | 1053.9 | 64.64 / 16.47 / 48.53 | 4.597 / 4.597 | 20.213 / 20.212 | 0.000 | 0 / 0 | 1 |

- **R3 carries on Apple9:** R1 split → R3 split: 89.31 → 62.15 ms/step (−27.16 ms, **+43.7% tok/s**) in the first pair and 62.12 ms/step in the reverse arm. Replay stripped remainder falls 40.42 → 13.57 ms while projection-only stays 48.57-48.87 ms. The native staged split-off control on the same diagnostic binary measured 64.76 / 64.73 ms/step (15.44 / 15.45 tok/s); R3's **same-binary** incremental gain over the staged control is **−2.64 ms/step / +4.2% tok/s** (reverse pair 64.76 → 62.12; stripped rest 16.47 → 13.46 ms, −3.01 ms). The first-pair comparison against the earlier staged memory-receipt control (64.61 → 62.15, −2.46 ms / +3.9%) uses a different diagnostic binary; it is cross-binary context only, not a same-binary claim. Ratios are within-chip, same checkpoint/prompt/capacity/files.
- **Parity:** R1/R3/R3-repeat are 128/128 greedy IDs identical and both 248,320-float branch endpoint rows bit-identical (`cosine 1`, `max_abs 0`, `KL 0`) between R1 and R3 and between the two R3 runs. Against the staged split-off control, all 128 IDs match and the prefix endpoint row is bit-identical, but the cached endpoint row drifts slightly: cosine `0.999993688733`, max abs `0.0862503`, KL `5.49e-7`, top-1 matches. That drift is present identically in R1 split and R3 split and absent in the staged split-off control (which is bit-identical to the earlier staged memory control); it is an experimental-split rounding effect, not an R3 arithmetic change. **No per-step logits were captured**; the 64+64 greedy IDs exercise decode steps, endpoints are prefill endpoints.
- **Memory:** all arms stay at 4.60 GiB process settled, 20.16-20.23 GiB wired settled, zero swapouts, pressure 1; R3 adds no buffers (same partial/reduce). R1 saw 0.853 GiB compressed growth and 12 swapins; R3-r2 saw 12 swapins, staged control 0. No clean physical-memory claim is attached to R3; it is timing/parity only.
- **Budget impact (prefix estimate):** using the two R3 arms (decode mean 62.1345 ms, rest mean 13.51485 ms), the joint both-target M4 projection budget becomes `35.8206 − 13.51485 = 22.31 ms` (previously 19.48 ms with staged rest), and the Q4-only 1.5× budget becomes `62.1345/1.5 − 13.51485 = 27.91 ms` (reverse arm alone: `62.1195/1.5 − 13.4558 = 27.96 ms`). The measured custom projection sum is still ~48.5-48.9 ms, so the projection gate remains the blocker.

## Decision

**Diagnostic candidate, not promoted.** In the same-binary reverse pair R3 beats the staged split-off control by −2.64 ms/step / +4.2%, with identical R1/R3 endpoints and all 128 IDs matching (the first-pair staged comparison is cross-binary context only). The split path shifts the cached endpoint row versus staged (cosine 0.9999937, max_abs 0.0863), and the change is diagnostic-only pending the 256K/parity decision. Keep FP16 KV and staged control as baseline; no production dispatch change. M4 GPU released for the M2 portable GEMV handoff.

## Receipts

- `runs/<arm>/{out.jsonl,dispatch.txt,err.log.gz,mem.csv.gz,info.json,after_load.json,chunks.jsonl,f32.sha256,32000/{prefix,cached,replay,fixture_ids}.json}`. Logits/activation `.f32` remain in scratch; `f32.sha256` records their hashes. `summary.json` holds timings, memory, dispatch and parity metrics.
- `scripts/{controls.py,r3_diag.patch,r3_exact_shape_guard.patch,m4-dispatch-log.patch,bin.sha,make_receipt_r3.py}`. Base patches and reference implementation are on M5's `origin/plan/003-bonsai-25-metal` receipt `README/Notes/receipts/plan-003/trials/m5-2027-01-02/r3-diag/`.
