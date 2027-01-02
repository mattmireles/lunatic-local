# M5 Ultra 256K no-spec scratch pair (guarded Q4 R3, file sidecar)

Status: prepared and queued behind the 128K/256K R3 A/B runs; results pending.

Base binary stack in scratch (`qbench-nospec`, cloned from `qbench-r3` after
`r3_diag.patch` + `r3_exact_shape_guard.patch`):
- `m4_p003trial.patch` (from M4 `2027-01-02-m4-memory`): env-gated
  `P003_NO_SPEC_SCRATCH=1` skips eager verify graphs (`v`/`v8`) and MTP draft
  graph aliasing (`build_mtp` with nextn_layers=0), and adds
  `p003_dispatch_info` to `after_load.json`; measured patch stays pinned.
- `p003trial256_harness.diff`: p003trial 256K sweep (`SIZES=[256000]`,
  extend accepts 32000/64000/128000/256000, env log includes
  `LUNATIC_ATTN_R3`). Binary `p003trial256` SHA-256
  `1974ddcf8f9f2ade21fcb1afcc770b25f212d6c0b61477e88e3b878ba8d60283`;
  `monitor` SHA-256
  `1a65545605c039cb9a82cdad04a3f5b39f8f0d16a3391bafb8dbfcac3c4e622f`
  (captures `swapins` plus `swapouts`, compressed pages, wired, pressure).

Build:
```sh
cp -cR ~/p003-m5/qbench-r3 ~/p003-m5/qbench-nospec
cp -cR ~/p003-m5/qbench-target-r3 ~/p003-m5/qbench-target-nospec
# in qbench-nospec:
#   patch -p1 < m4_p003trial.patch
#   copy M4 p003trial.rs and apply p003trial256_harness.diff differences
export PATH="$HOME/.cargo/bin:$PATH"
(cd qbench-nospec && CARGO_TARGET_DIR="$PWD/../qbench-target-nospec" \
  cargo build --release --locked --features metal -p model --bin p003trial)
cp qbench-target-nospec/release/p003trial ~/p003-m5/p003trial256
clang -O2 monitor.c -o monitor
```

Protocol:
- `build_nospec_sidecar.sh` (under both locks): APFS-clone exact GGUF into
  scratch `nospec-sidecar/q.gguf` (regular file, refuse symlink), verify
  SHA-256 `e00082f7…3e520`, then `P003_BUILD_ONLY=1 LUNATIC_SIDECAR=file
  CAP=262144 P003_EXTEND=1 ./p003trial256` to create `nospec-sidecar/q.qsc`.
- `run_nospec_256.sh [forward|reverse]` (under both locks): both arms use
  `LUNATIC_ATTN_R3=1` (per coordinator #128 if 256K R3 A/B passes; else
  R3=0), `CAP=262144`, `P003_EXTEND=1`, `LUNATIC_SIDECAR=file`,
  `LUNATIC_BANK_BUDGET_MB=0`, and explicit `LUNATIC_ATTN_NAX=1` (recorded in
  every `config.txt` and `launch.txt`; default NAX attention is off for
  n_embd=5120); only `P003_NO_SPEC_SCRATCH=0|1` differs.
  Plain 256K prompt + 65-token continuation (1 pending + 64 suffix), no
  speculative or serving calls. Start with one forward pair (off then on,
  12 s gap); repeat reverse only if promising and no drift.
- `summarize_nospec.py <run dir>` summarizes `monitor` `mem.csv` process
  footprint, host wired deltas, compressed pages, swapouts, swapins and
  pressure, plus p003trial lifecycle/timing and hardened `check_r3.py` parity.
- `run_after_256k.sh` is the queued chain: verifies the 256K R3 ABBA summary
  is fully exact (`ok`, 128 IDs, bit_equal rows) before building the sidecar
  and running the forward pair; if 256K R3 fails it exits without a no-spec
  claim and R3=0 must be used for both arms.

**Results/status:** forward pair complete 05:14:19 PT; reverse pair (on then
off) complete 05:44:46 PT; both pairs exact, normal pressure, zero new
swapouts. Isolated S sweep queued/running under lockf-10.

### Forward pair (`trials/nospec-256k`, off then on) — 256K, R3=1, NAX=1, file sidecar

Inputs: `prompt256k.json` SHA `13981a34…81f6`, `suffix.json` SHA
`f4e1e2a1…e231`, scratch-clone GGUF SHA `e00082f7…3e520` (regular file,
verified), scratch sidecar `q.qsc` 16,805,543,936 bytes SHA-256
`958eed41188864676b40aac8cb1432eae2e33b4b8a27f78c920bb935aae8924f`.
Arms: `attn-nospec-off` started 04:45:35, `nospec-on` started 04:59:57
(12 s gap); files in `forward/` (mem.csv.gz, logs/json/replay, logits hashes
in `bin.sha`; logits binaries stay in scratch).

| metric | nospec-off (flag 0) | nospec-on (flag 1) | on − off |
| --- | ---: | ---: | ---: |
| process `phys_footprint` peak | 19.041 GiB | 17.265 GiB | **−1.776 GiB** (−1,907,471,480 B) |
| process `phys_footprint` settled median | 18.819 GiB | 17.006 GiB | **−1.813 GiB** (−1,947,107,448 B) |
| RSS peak | 32.087 GiB | 32.178 GiB | +0.091 GiB |
| host wired peak Δ | 35.210 GiB | 33.855 GiB | −1.355 GiB |
| host wired settled Δ | 34.233 GiB | 33.157 GiB | −1.075 GiB |
| compressed pages peak / peak Δ | 278,672 / +35,927 | 257,066 / +1 | −35,926 pages |
| compressed pages settled Δ | +14,359 | −5,316 | — |
| swapouts Δ (base 30,247,681) | 0 | 0 | 0 |
| swap-ins Δ (base 6,328,799) | +135 | +431 | +296 pages |
| pressure max | 1 | 1 | — |
| engine open ms | 3147.8 | 2752.7 | −395.0 ms |
| prefill s | 832.151 | 832.565 | +0.414 s |
| decode tok/s prefix / cached | 21.886 / 21.755 | 21.938 / 21.872 | unchanged within noise |

Parity: hardened `check_r3.py` `ok=True`, 128/128 IDs identical
(`id_diff_count=0`, `first_differing_id=null`), both 248,320-float prefill
endpoint logits bit-identical (`bit_equal=true`, `max_abs=0`, `cosine=1`),
top-1 and `generated[0]` consistency true. Logits SHA-256 in both arms:
prefix `72d8ddcf78878274128e4381a23c873010c932e859b09886d2eb5c91cbc95570`,
cached `1cabaa0e1f62ff17ce91c674083e52511b0ed01c2bed789ac00393c92ed3a831`.
Dispatch recorded in `after_load.json`: `attn_stage=0`, `recorded_m1=true`,
`split_graph_recorded=true`, `split_for_pos=32`, `split_selected_at_pos=true`,
`cpu_lane=false`.

Forward criteria for the reverse pair (coordinator #228): parity true,
pressure normal (1), swapouts delta 0, allocation savings hold (process peak
and settled lower with no-spec). Swap-ins are explicit (+135 vs +431 pages) and
process/host counters overlap; do not add them or claim a clean physical
saving until the reversed pair is recorded.

### Reverse pair (`trials/nospec-256k-r2`, on then off) — same settings

Same binaries, inputs, scratch sidecar, `R3=1`, `NAX=1`, `CAP=262144`,
`P003_EXTEND=1`, `LUNATIC_SIDECAR=file`; only `P003_NO_SPEC_SCRATCH` differs.
`nospec-on` started 05:16:00, `nospec-off` started 05:30:23 (12 s gap).
Files in `reverse/` (raw `mem.csv.gz`, logs/json/replay, logits hashes in
`bin.sha`; logits binaries stay in scratch).

| metric | nospec-on (flag 1) | nospec-off (flag 0) | on − off |
| --- | ---: | ---: | ---: |
| process `phys_footprint` peak | 17.141 GiB | 19.084 GiB | **−1.943 GiB** |
| process `phys_footprint` settled median | 17.005 GiB | 18.819 GiB | **−1.814 GiB** |
| RSS peak | 32.116 GiB | 32.167 GiB | −0.051 GiB |
| host wired peak Δ | 33.683 GiB | 35.645 GiB | −1.962 GiB |
| host wired settled Δ | 32.690 GiB | 35.258 GiB | −2.568 GiB |
| compressed pages peak absolute / peak Δ | 251,733 / 0 | 248,604 / 0 | host state varies |
| compressed pages settled Δ | −3,094 | −4,405 | — |
| swapouts Δ (base 30,247,681) | 0 | 0 | 0 |
| swap-ins Δ | +206 | +760 | −554 pages |
| pressure max | 1 | 1 | — |
| engine open ms | 2726.4 | 3001.1 | −274.7 ms |
| prefill s | 833.841 | 832.742 | +1.099 s |
| decode tok/s prefix / cached | 21.987 / 21.964 | 21.852 / 21.786 | unchanged within noise |

Reverse parity: hardened `check_r3.py` `ok=True`, 128/128 IDs identical, both
248,320-float endpoint logits bit-identical (`max_abs=0`, `cosine=1`), top-1
and `generated[0]` match; SHA-256 same as forward (prefix `72d8ddcf…5570`,
cached `1cabaa0e…a831`). `after_load.json` dispatch matches forward
(`attn_stage=0`, `recorded_m1=true`, `split_graph_recorded=true`,
`split_for_pos=32`, `split_selected_at_pos=true`, `cpu_lane=false`).

### Combined conclusion (both orders)

- **Allocation saving reproduces in both orders.** Process `phys_footprint`
  peak saved **1.776 GiB (forward) / 1.943 GiB (reverse)**; settled median
  saved **1.813 / 1.814 GiB**. Host wired growth is also lower with no-spec in
  both orders (peak Δ −1.355 / −1.962 GiB; settled Δ −1.075 / −2.568 GiB),
  but magnitude varies with host state and overlaps the process counter.
  Do not add process and host counters or claim a clean physical saving.
- **No pressure or swapouts:** all four arms pressure 1, swapouts delta 0.
  Swap-ins are not zero and are reported explicitly: forward +135 off / +431
  on; reverse +760 off / +206 on (pages; host state differs).
- **Exact and speed-neutral:** 128/128 IDs and both endpoint logits
  bit-identical in both orders; engine open saves 275–395 ms; prefill and
  decode throughput unchanged within run noise (21.85–21.99 tok/s).
- No production files or dispatch changed; test-only diagnostic patch and
  scratch-built file sidecar only.
