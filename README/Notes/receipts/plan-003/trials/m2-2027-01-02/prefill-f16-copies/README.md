# 16-bit weight copies for the 27B's prefill on the M2 Ultra: faster, not reliable

Scratch test `q35_prefill_time.rs` (prefill of the frozen ids with 4,096-token chunks; the last logit row written
out) built twice from fork main `d3a4629e`: stock, and with `f16_weight_copies` opened for hidden sizes up to 5,120
by `LUNATIC_PF_F16=1` ([patch](rejected-scope-change.patch), not applied to any branch). Under the M2 GPU lock inside
`heavy.sh --quiet`, monitor pressure 1 and swap counters unchanged in every run. Logs: `run_pf*.log`.

| Length | Stock quantized multiplies, GPU s | 16-bit copies, GPU s |
| ---: | ---: | ---: |
| 4,096 | 19.65, 19.71, 20.01 (one cold run 41.2 excluded) | 12.55, 12.60, 12.61 |
| 16,384 | 88.52, 88.52, 88.59 | 60.13, 60.13, 60.16 |
| 19,712 (4 + 3,328) | 110.0 | 75.9 |
| 24,576 | not run | 94.1, 100.3 |
| 28,672 | 172.5, 172.6 | 110.0, 112.3, 122.9, 122.9 |
| 32,000 | 411 (one slow run, 05:28 PT; an earlier stock prefill of this prompt took 198.5 s) | 266 |

Logits of the last prompt position, stock against copies:

| Length | Result |
| ---: | --- |
| 4,096 | byte-identical in 3 pairs |
| 16,384 | byte-identical in 2 pairs |
| 19,712 | byte-identical |
| 28,672 | byte-identical in 3 of 4 pairs; one run cosine 0.999423 (same top-1) |
| 28,672, second session | one run cosine 0.880768, top-1 token 19 against 271; the stock build repeated byte-identical |
| 24,576 | two copy runs differ, cosine 0.997391 |
| 32,000 | cosine 0.999092, same top-1; prefill at this length is not repeatable on the stock build either |

Control, the default scope: Qwen3.5-4B (hidden size 2,560) with and without copies is byte-identical at 8,192
(2 pairs) and 28,672 tokens (3 pairs), and the copies take 5.8 s against 7.4 s and 30.1 s against 35.8 s.

Verdict: the copies cut the 27B's prefill by about a third at every length, but at 5,120-wide matrices the copy
path sometimes produces a different state, so the width stays excluded. Cause not found. Hypotheses only: a
dependency the copy path does not enforce at this width, or a tile or scratch-size case in the wide multiply
that only these shapes reach.
