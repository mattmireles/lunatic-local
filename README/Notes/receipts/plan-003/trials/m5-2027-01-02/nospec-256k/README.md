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

**Results/status:** 128K R3 ABBA complete and published; 256K R3 ABBA running
(lockf-7, started 03:45:52 PT); this no-spec chain is queued behind it.
