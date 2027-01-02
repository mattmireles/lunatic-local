# M5 Ultra: Q4 32K decode-attention and GDN schedule controls

Provenance: Apple M5 Ultra, macOS 27.3.0; branch `plan/003-bonsai-25-metal` at
`da2955027869f96c0a67ec3c8834d0d47eeaf5e3`. Same verified Q4 checkpoint
(`e00082f7…e520`) and d3a4629e controls binary (`2fb78256…c2`) as
`../attention`. Environment for every arm: `LUNATIC_SIDECAR=memory`,
`LUNATIC_BANK_BUDGET_MB=0`, `P003_EXTEND=1`, `CAP=262144`,
`LUNATIC_ATTN_NAX=1` fixed for prefill, 32,000 live tokens, default 64-token
branches, and the per-arm switch below added on top. Host lock
`/tmp/qween-gpu.lock` + `heavy.sh --quiet`; no concurrent transfer. Arms ran
02:12:41–02:20:28 PT; `bin.sha`, `timestamps.txt`, and per-arm
`{config.txt,run.jsonl,chunks.jsonl,run.log,info.json,after_load.json,32000/*.json}`
are in `attn-*/`.

Command (scratch dir with `controls_d3`, `data/q.gguf`, `short.json`,
`suffix.json`):

```sh
export LUNATIC_SIDECAR=memory LUNATIC_BANK_BUDGET_MB=0 P003_EXTEND=1 CAP=262144 LUNATIC_ATTN_NAX=1
env [SWITCH] ./controls_d3 data/q.gguf short.json suffix.json out/attn-NAME 1
```

## Results

| arm | extra switch | prefill s | decode ms/step | decode tok/s | cached TTFT ms | cached tok/s | IDs vs auto (prefix/cached) | logits cos prefix/cached |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| auto | (default split S=32, chunk 512) | 38.018 | 36.3376 | 27.5197 | 212.480 | 27.3694 | baseline | 1 / 1 |
| off | `LUNATIC_ATTN_SPLIT=0` | 38.082 | 175.3807 | 5.7019 | 210.356 | 5.6895 | match / match | 1 / 0.9999946 |
| s8 | `LUNATIC_ATTN_SPLIT=8` | 37.629 | 44.4832 | 22.4804 | 209.060 | 22.1671 | **mismatch** / match | 1 / 0.9999585 |
| s16 | `LUNATIC_ATTN_SPLIT=16` | 37.838 | 43.4688 | 23.0050 | 211.210 | 22.7896 | match / match | 1 / 0.9999944 |
| chunk2048 | `LUNATIC_ATTN_SPLIT_CHUNK=2048` (auto S=16) | 37.949 | 43.3317 | 23.0778 | 212.916 | 22.9917 | match / match | 1 / 0.9999944 |
| gdn_off | `LUNATIC_GDN_NAX=0` | 39.727 | 36.1043 | 27.6976 | 217.309 | 27.7217 | match / match | 0.9999928 / 0.9999944 |
| gdn_fast_off | `LUNATIC_GDN_FAST=0` | 37.889 | 35.7948 | 27.9370 | 210.612 | 27.9303 | match / match | 0.9999929 / 0.9999935 |

- **Split-KV decode is essential and the default auto S=32 is best.** Turning
  split off slows decode 36.34 → 175.38 ms/step (5.70 vs 27.52 tok/s, 4.83×
  slower). Forcing S=8 or S=16 (or chunk 2048, which selects S=16) is 22–23
  tok/s, well below auto S=32's 27.52. The s8 arm also changed the generated
  prefix branch (first differing token index and IDs in `run.jsonl`); s16 and
  chunk2048 keep generated IDs and top-1 (cached logit max_abs 0.0694).
  No schedule improvement found over the auto policy at 32K.
- **`LUNATIC_GDN_NAX` is a baseline win (removal control).** Disabling it
  slows 32K prefill 38.018 → 39.727 s (+1.71 s, +4.5%) with IDs/top-1 matching
  and logits cos 0.9999928 (reduction-order change). Keep default on.
- **`LUNATIC_GDN_FAST` is neutral in this single pair.** Disabling it gives
  37.889 s prefill (−0.13 s, within run noise) and 27.94 tok/s decode
  (+0.42 tok/s, noise); logits cos 0.999993, IDs/top-1 match. Reject assigning
  a win either way until a paired repeat; it is not a measurable M5 win in
  baseline.
- All arms: sampled pressure 1, swapout delta 0, `phys_bytes` ≈36.77 GB,
  wired 48–50 GB; `info.json` per arm records ctx=262144, memory sidecar
  16,805,543,936 B, working set 35,059,154,944 B.
