# M4 Max 32K memory and KV trial (Plan 003 Phase 0B)

**Date:** 2027-01-02 PT
**Host:** m4-max-studio (`M4-Max-Studio.local`), Apple M4 Max (32 GPU cores), 36 GiB UMA, macOS 27.3.1 (26C91), 14 logical CPUs.
**Plan revision:** `da2955027869f96c0a67ec3c8834d0d47eeaf5e3` (merged into `perf/bonsai-003-m4` at `7c413f06876aa1d5a383c2486c1319b6c693e745`; common fork base `d3a4629e22195eab76db4557c7ed15984190c87f`).
**Status:** Trial complete; results below. No production files changed.

## Protocol

One timed workload at a time on this physical Mac under the host GPU lock:

```sh
/usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock \
  "$HOME/GitHub/Borg/scripts/heavy.sh" --quiet --wait 7200 \
  ./monitor runs/<arm>/mem.csv <command...>
```

- Frozen inputs: `prompt32000.json` / `prompt32000.u32` (same 32,000 token IDs as the frozen short prompt, SHA-256 `981ee0a3aeb10dd3713e7004c2cb315cd57ac77db1a07f439a1d5d05fc6eaede`) and `suffix.json` / `suffix.u32` (64 tokens, SHA-256 `d8dc8319f840b0377854f140334cf90264bdc3397c368b34b07a40b8c44000b8`), regenerated with the frozen `inputs.py` and verified against `README/Notes/receipts/plan-003/evidence/inputs.log`.
- Checkpoints (both re-verified locally before timing):
  - `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` — 5,993,834,848 bytes, SHA-256 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`.
  - `Qwen3.8-27B-Q4_K_M.gguf` — 16,810,714,336 bytes, SHA-256 `e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520` (`lmstudio-community/Qwen3.8-27B-GGUF@5a7da681…`).
- Loaded memory is sampled at 10 Hz by `monitor` (`phys`, lifetime peak, RSS, host wired, swapouts, compressed pages, swapins, pressure). Settled values are the median of the ten samples before the last two, matching `analysis.py`.
- Every arm runs 32,000 populated prompt tokens, the first sampled token, 63 greedy decode steps, then a 64-token continuation after 65 newly prefilled tokens (128 total new positions) and another 63 greedy decode steps. No speculative decoding. The reversed retest pair (`-r2`) was run after a 12 s idle gap before each arm, in opposite order (file then memory) on the same diagnostic binary (SHA-256 `75d435725968be63edbb55fee47e623c16168bed011f800e80bb5d67db061768`); earlier arms used binary `252e87f2acb864939f8bbddea69b2813c741d008f264289dc6211f68b97ccfe8` before the env-gated no-spec diagnostic branch was added; with the env unset the plain path is unchanged and all logits are bit-identical across both binaries.
- Lunatic runs use the common base `d3a4629e` + frozen `p003v2.patch` + the small diagnostic additions in `scripts/m4-p003trial.patch` and `scripts/p003trial.rs`: explicit `CAP`, dispatch logging (`attn_stage`, `split_graph_recorded`, `split_selected_at_pos`, `recorded_m1`), optional `P003_RELEASE_PF`, optional `P003_NO_SPEC_SCRATCH`, and 32,000-only sweep. `LUNATIC_BANK_BUDGET_MB=0`, `LUNATIC_ATTN_SPLIT=0`, `LUNATIC_ATTN_STAGE=4` (staged M4 default), `P003_EXTEND=1`, no probe. Diagnostic binary SHA-256 `252e87f2acb864939f8bbddea69b2813c741d008f264289dc6211f68b97ccfe8` before the env-gated no-spec branch and `75d435725968be63edbb55fee47e623c16168bed011f800e80bb5d67db061768` after; source commit `d3a4629e`, rustc 1.101.0, release `model` + `metal`.
- Prism runs use the pinned `prism-b12397-30256a2` release libraries (`llama_model_default_params` defaults except the arm switches below) and `scripts/series_trial.cpp`, which preserves `series.cpp`'s 2,048-token batches / 512-token microbatches, F16 KV, flash attention, greedy 64-step branches, and adds branch-start logits and `CTX`/`MMAP`/`KV` env switches. Binary SHA-256 `566cce4c62adb4663dc663f274a64de590f20b3fa8708bebd5e4d5a091ec68a2`; Apple clang 21.0.0.
- Q4 sidecar: built once atomically from the GGUF with `LUNATIC_SIDECAR=file P003_BUILD_ONLY=1 CAP=49152` (`built: 866 tensors, align 16384 in 5.5s`; `data/q.qsc` 16,805,543,936 bytes). Source GGUF unchanged. Mapped arms reuse it; resident arms use `LUNATIC_SIDECAR=memory` (anonymous layout).

## Arms

| Arm | Engine | Config |
| --- | --- | --- |
| `prism-f16-49152-mmap` | Prism Bonsai | `CTX=49152 MMAP=1 KV=f16` (control) |
| `prism-f16-49152-resident` | Prism Bonsai | `CTX=49152 MMAP=0 KV=f16` (resident weights) |
| `prism-f16-131072-mmap` | Prism Bonsai | `CTX=131072 MMAP=1 KV=f16` (reserved vs live KV) |
| `prism-q8both-49152-mmap` | Prism Bonsai | `CTX=49152 MMAP=1 KV=both8` (K+V Q8_0) |
| `prism-q8k-49152-mmap` | Prism Bonsai | `CTX=49152 MMAP=1 KV=k8` (K Q8_0, V F16) |
| `prism-q8v-49152-mmap` | Prism Bonsai | `CTX=49152 MMAP=1 KV=v8` (K F16, V Q8_0) |
| `lunatic-q4-memory-49152` | Lunatic Q4 | `LUNATIC_SIDECAR=memory CAP=49152` (control) |
| `lunatic-q4-file-49152` | Lunatic Q4 | `LUNATIC_SIDECAR=file CAP=49152` (mapped sidecar) |
| `lunatic-q4-memory-131072` | Lunatic Q4 | `LUNATIC_SIDECAR=memory CAP=131072` (reserved vs live KV) |
| `lunatic-q4-file-49152-release` | Lunatic Q4 | `LUNATIC_SIDECAR=file CAP=49152 P003_RELEASE_PF=1` |
| `lunatic-q4-file-49152-nospec` | Lunatic Q4 | `LUNATIC_SIDECAR=file CAP=49152 P003_NO_SPEC_SCRATCH=1` |
| `lunatic-q4-file-49152-r2` | Lunatic Q4 | spaced reversed retest (file first, 12 s gaps) |
| `lunatic-q4-memory-49152-r2` | Lunatic Q4 | spaced reversed retest (memory second) |
| `lunatic-q4-file-49152-nospec-r2` | Lunatic Q4 | reversed no-spec pair (nospec first, 12 s gaps, binary 75d435…) |
| `lunatic-q4-file-49152-control-r2` | Lunatic Q4 | reversed no-spec pair control (same binary) |
| `lunatic-q4-file-49152-pf256` | Lunatic Q4 | `LUNATIC_Q35_PF_CHUNK=256` (chunk-sized prefill scratch) |

## Results

Results are computed by `scripts/summarize.py` from each arm's `out.jsonl`, `chunks.jsonl`, `32000/*.json`, `scratch_lifecycle.json`, and `mem.csv`; raw files are in `runs/`.

### Prism Bonsai

All Prism arms generated the frozen 128 greedy IDs (32,000-token prefix + 64-token cached continuation); `decode` and `cached` match the M4 `p.jsonl` 32,000 stage exactly for the F16 arms. `logits_compare` is against `prism-f16-49152-mmap` at the two branch starts.

| Arm | Load s | Prefill s | Decode ms / tok/s | Cached ms / tok/s | Phys peak / settled GiB | RSS peak GiB | Wired growth peak / settled GiB | Swapout / swapin | Pressure | Branches vs baseline (cosine / max abs / KL) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `prism-f16-49152-mmap` | 6.21 | 230.20 | 34.81 / 28.73 | 35.08 / 28.51 | 3.590 / 3.535 | 8.959 | 10.345 / 9.126 | 0 / 186 | 1 | control |
| `prism-f16-49152-resident` | 4.54 | 229.91 | 34.82 / 28.72 | 35.03 / 28.55 | 9.164 / 9.107 | 9.049 | 9.642 / 9.150 | 0 / 20 | 1 | bit-identical (1 / 0 / 0) |
| `prism-f16-131072-mmap` | 4.08 | 229.29 | 34.96 / 28.61 | 35.00 / 28.58 | 8.611 / 8.545 | 14.052 | 14.761 / 14.378 | 0 / 145 | 1 | bit-identical (1 / 0 / 0) |
| `prism-q8both-49152-mmap` | 4.02 | 227.81 | 36.32 / 27.53 | 33.49 / 29.86 | 2.202 / 2.129 | 7.632 | 8.118 / 7.737 | 0 / 0 | 1 | 0.999999 / 0.0322 / 1.69e-6 (prefix); 0.999991 / 0.1299 / 2.22e-5 (cached); 128 IDs match |

Prism buffer logs: `KV buffer size` is 3,072 MiB at `CTX=49152` F16, 8,192 MiB at `CTX=131072` F16, 1,632 MiB for `KV=both8`, 2,352 MiB for each mixed K/V arm; compute buffer 525 / 751 / 525 MiB. `resident` (`load_mode=none`) copies the 5,440 MiB model into process-owned buffers: +5.57 GiB process footprint and 0.00 GiB wired difference, with no speed change. `CTX=131072` (8 GiB KV reserved for 1.953 GiB live at 32K) adds +5.02 GiB process footprint and +5.25 GiB settled wired growth with identical output and speed. `both8` halves KV and saves 1.406 GiB settled process/wired footprint; prefix decode was 4.3% slower and cached decode 4.5% faster in this single sweep, so speed is mixed/paired-retest-open.

Mixed K/V (`prism-q8k-49152-mmap`, `prism-q8v-49152-mmap`) is rejected on the observed graph and is retained as incomplete: the scheduler splits each graph into **34** splits instead of 2 (`nodes 5195`, vs `4501/4551` for `both8`), and 2,048-token prefill chunks grew from ~13 s to 19.3 / 31.8 / 46.7 / 66.2 s (K-only, 4 chunks) and 24.7 / 49.2 s (V-only, 2 chunks), growing linearly with position. Aborted after 4 and 2 chunks; no branch output or settled memory is claimed.

### Lunatic Q4

All Lunatic arms ran the common d3a4629e build with `P003_EXTEND=1`, `LUNATIC_BANK_BUDGET_MB=0`, `LUNATIC_ATTN_SPLIT=0`, `LUNATIC_ATTN_STAGE=4`, `CAP` as shown, no probe. Dispatch evidence in every `after_load.json`: `attn_stage=4`, `recorded_m1=true`, `split_graph_recorded=false`, `split_selected_at_pos=false`, `cpu_lane=false`. Both prefix and cached greedy IDs match the frozen M4 `q/32000` records exactly, and all Logits compare bit-identical (`cosine 1`, `max_abs 0`, `KL 0`) to the control except where noted.

| Arm | Load/open ms | Prefill s | Decode ms / tok/s | Cached ms / tok/s | Phys peak / settled GiB | RSS peak GiB | Wired growth peak / settled GiB | Compressed growth GiB | Swapout / swapin | Pressure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lunatic-q4-memory-49152` | 4460 / 4669 | 208.44 | 64.65 / 15.47 | 64.73 / 15.45 | 20.251 / 20.251 | 14.292 | 12.085 / 11.925 | 11.216 | 100 / 4 | 1 (affected: 100 swapouts) |
| `lunatic-q4-file-49152` | 6936 / 1213 | 208.26 | 64.61 / 15.48 | 64.68 / 15.45 | 4.597 / 4.597 | 18.788 | 20.400 / 20.231 | 0.000 | 0 / 4 | 1 |
| `lunatic-q4-memory-131072` | 4420 / 3614 | 208.69 | 64.70 / 15.46 | 64.77 / 15.40 | 25.681 / 25.662 | 10.508 | 25.806 / 25.622 | 11.045 | 0 / 511 | 2 (affected) |
| `lunatic-q4-file-49152-release` | — / 1227 | 208.37 | 64.72 / 15.45 | 64.58 / 15.47 | 4.597 / 4.597 | 18.757 | 20.373 / 20.223 | 0.000 | 0 / 0 | 1 |
| `lunatic-q4-file-49152-nospec` | — / 986 | 208.51 | 64.52 / 15.50 | 64.67 / 15.48 | 3.826 / 3.826 | 18.935 | 19.617 / 19.254 | 0.000 | 0 / 8 | 1 |
| `lunatic-q4-file-49152-r2` | — / 1213 | 208.93 | 64.67 / 15.46 | 64.87 / 15.43 | 4.597 / 4.597 | 19.011 | 20.498 / 20.435 | 0.000 | 0 / 223 | 1 |
| `lunatic-q4-memory-49152-r2` | — / 1410 | 208.30 | 64.87 / 15.41 | 64.65 / 15.48 | 20.248 / 20.248 | 19.026 | 20.130 / 20.130 | 0.180 | 0 / 8 | 1 |
| `lunatic-q4-file-49152-nospec-r2` | — / 1711 | 208.39 | 64.54 / 15.49 | 64.71 / 15.49 | 3.826 / 3.826 | 18.694 | 19.457 / 19.457 | 0.000 | 0 / 12 | 1 |
| `lunatic-q4-file-49152-control-r2` | — / 3990 | 209.38 | 64.78 / 15.44 | 64.76 / 15.44 | 4.600 / 4.600 | 15.855 | 20.388 / 20.192 | 0.245 | 0 / 4 | 1 |
| `lunatic-q4-file-49152-pf256` | — / 1272 | 209.81 | 64.71 / 15.45 | 64.62 / 15.47 | 4.510 / 4.510 | 19.031 | 20.089 / 20.087 | 0.000 | 0 / 20 | 1 |

- **Mapped vs resident sidecar:** `file` lowers process peak/settled footprint from 20.25 to 4.60 GiB, but it does **not** establish a physical RAM saving: the reversed spaced pair shows settled host wired growth of 20.435 GiB (file) vs 20.130 GiB (memory), ruling out crediting the 15.65 GiB process delta as physical memory. The mapped weight pages move from process-owned footprint/RSS (18.8-19.0 GiB) to wired file-backed pages (20.2-20.4 GiB) that are clean and reclaimable when GPU work ends. Both pairs have identical output and speed (64.61 vs 64.65 ms/step first pair; 64.67 vs 64.87 ms/step reversed). The first memory arm recorded 11.22 GiB host compression and 100 swapouts and is retained as **affected**; the reversed memory arm recorded 0.18 GiB compression and 0 swapouts, so host compression/swap/wired counters are host-state dependent. Mapped remains preferable for reclaimability and process-owned footprint, not as a 15.65 GiB physical saving.
- **Reserved vs live KV:** `CAP=131072` maps 8 GiB KV for the same 32K live prefix (1.953 GiB) against 3 GiB at `CAP=49152`; process settled footprint rises 5.41 GiB (25.66 vs 20.25 GiB) with pressure 2 and 511 swapins. Output and timing are bit-identical. Keep `CAP` near the requested context + headroom (49,152 for 32K); the 131,072 trace is retained as affected.
- **Scratch lifetime (`P003_RELEASE_PF=1`):** replacing `GpuPrefill` with a 16-row instance after prefill and dropping the old one, then rebuilding 512-row prefill for the cached follow-up, moves process footprint 4.370 → 4.385 GiB (release 203 ms), 4.414 → 4.246 GiB during prefix decode (-0.168 GiB vs control), then 4.286 GiB (rebuild 196 ms), 4.597 GiB after cached. Peak/settled footprint unchanged; rebuild costs ~0.20 s per follow-up request; rejected. Prefill scratch is not the memory lever.
- **Chunk-sized prefill scratch (`LUNATIC_Q35_PF_CHUNK=256`):** process peak/settled 4.600 → 4.510 GiB (-0.090 GiB), wired peak/settled 20.388/20.192 → 20.089/20.087 GiB, prefill 209.38 → 209.81 s (+0.43 s), decode 64.78 → 64.71 ms/step. Both 128 greedy IDs and top-1 match, but branch logits are not bit-identical (cosine 0.999994 / 0.999994, max abs 0.034 / 0.070, KL 3.5e-7 / 5.8e-8). Not promoted: parity drift for a 0.09 GiB process saving; retain as evidence that scratch resize is not the lever.
- **Unused eager verifier/MTP resources (`P003_NO_SPEC_SCRATCH=1`):** skipping construction of the two verify graphs (`v` lanes=3, `v8` lanes=8) and the MTP draft graph (`blk.64` weights + its 192 MiB attention KV) reduces process peak/settled from 4.597 to 3.826 GiB (-0.771 GiB, -16.8%) and wired growth peak/settled by 0.783 / 0.977 GiB, and cuts engine open from 1,213 to 986 ms, with bit-identical prefix/cached logits and IDs and unchanged prefill/decode speed. The reversed spaced pair under the same diagnostic binary (`75d435…6768`, 12 s gaps, no-spec first then control at `CAP=49152`) confirms it: control-r2 4.600 GiB process / 20.388 peak, 20.192 settled wired / 0.245 GiB compressed vs no-spec-r2 3.826 GiB process (-0.774 GiB) / 19.457 peak, 19.457 settled wired (-0.931 / -0.735 GiB) / 0 compression; logits and 128 IDs bit-identical, prefill 209.38 vs 208.39 s and decode 64.78 vs 64.54 ms/step. Engine open is lower for no-spec in both pairs but variable across processes (986 vs 1,213 ms; 1,711 vs 3,990 ms). Test-only disposable patch; confirm at 256K on an Ultra; production gpu.rs remains untouched pending reopening.

## Decisions

| Change | Decision | Scope and evidence |
| --- | --- | --- |
| Lunatic mapped `.qsc` sidecar (`LUNATIC_SIDECAR=file`) | **Preferred for reclaimability/process footprint; no physical RAM saving claimed** | 32K/49,152 slots: process footprint 20.25 → 4.60 GiB, output and speed identical; reversed pair host wired settled 20.435 (file) vs 20.130 GiB (memory) rules out crediting a 15.65 GiB physical saving. Mapped pages are clean/reclaimable; first memory arm's 11.22 GiB compression/100 swapouts retained as affected (retest 0.18 GiB/0 swapouts). |
| Prism `MMAP` mapped weights | **Adopt mapped** | 3.59 vs 9.16 GiB process footprint (5.57 GiB lower), 9.13 vs 9.15 GiB wired, bit-identical, same speed; resident load is not faster when page cache is warm. |
| `CAP=49152` (exact context + headroom) for 32K | **Adopt** | Saves 5.41 GiB process footprint and avoids pressure-2/511 swapins seen at `CAP=131072`; bit-identical output and speed. Do not carry the 131072 reserve on 36 GiB. |
| Prism `KV=both8` Q8_0 K+V | **Keep under evaluation; not default** | Saves 1.406 GiB process/wired KV; KV buffer 3,072 → 1,632 MiB; 128 greedy IDs and top-1 match; branch logits cosine 0.999999/0.999991, max abs 0.032/0.130, KL 1.7e-6/2.2e-5. Speed mixed in this sweep (prefix 27.53 vs 28.73 tok/s, cached 29.86 vs 28.51); paired retest and task/teacher-forced parity required before default. Retain FP16 KV for the primary gate. |
| Prism mixed K/V (`k8` or `v8` alone) | **Reject** | Graph splits 34 vs 2 and 2,048-token chunks 19-66 s K-only / 24.7-49.2 s V-only vs ~13 s baseline; aborted incomplete runs retained. |
| Lunatic `GpuPrefill` release/rebuild | **Reject** | Only -0.168 GiB during prefix decode, no peak/settled win, +196-203 ms rebuild per follow-up; bit-identical. |
| Chunk-sized prefill scratch (`LUNATIC_Q35_PF_CHUNK=256`) | **Reject default; retain evidence** | -0.090 GiB process, -0.105 GiB wired settled, prefill +0.43 s, but branch logits drift (cosine 0.999994, max abs 0.034/0.070) though IDs match; not worth parity drift. |
| Skipping eager verify graphs + MTP draft for plain decode (`P003_NO_SPEC_SCRATCH`, test-only) | **Confirmed memory win; coordinate 256K Ultra repeat** | -0.771 GiB process peak/settled, -0.783/-0.977 GiB wired growth, engine open -227 ms, bit-identical logits/IDs, same speed on M4 32K/49,152; reversed spaced same-binary pair 4.600 → 3.826 GiB process (-0.774 GiB) and wired peak/settled -0.931/-0.735 GiB, bit-identical. Production code untouched. |
| Mixed K/V and affected memory traces | **Retain as affected** | Keep `prism-q8k/q8v` partial records, the 100-swapout `lunatic-q4-memory-49152` trace, and the pressure-2 / 511-swapin `CAP=131072` trace unchanged in the receipt. |

## Receipts and hashes

- Raw run records: `runs/<arm>/{out.jsonl,err.log.gz,mem.csv.gz,buffers.txt,prefix.logits.f32,cached.logits.f32}` for Prism; `runs/<arm>/{out.jsonl,err.log.gz,mem.csv.gz,info.json,after_load.json,chunks.jsonl,scratch_lifecycle.json,32000/{prefix,cached,replay,fixture_ids}.json,f32.sha256}` for Lunatic; partial mixed K/V arms carry `out.partial.jsonl`, `mem.partial.csv.gz`, `buffers.txt`. Logits and model-derived activation binaries remain in scratch and are not committed; `f32.sha256` records their hashes and `summary.json` records every timing, memory counter and parity metric.
- Reproduction scripts: `scripts/{series_trial.cpp,run_arm.sh,prism_arms.sh,q_arms.sh,p003trial.rs,m4-p003trial.patch,summarize.py,make_receipt.py,logits_compare.cpp,binary-sha.txt,binary-sha2.txt,thermal-state.txt}`.
- Host: AC power, no thermal/performance warning (`thermal-state.txt`); macOS 27.3.1; rustc 1.101.0; Apple clang 21.0.0. Working branch `perf/bonsai-003-m4`, HEAD at receipt commit includes `da295502` plan/trials revision.
