# M5 Ultra disposable Q4 diagnostic: opt-in R=3 query-grouped split decode attention

Host: Apple M5 Ultra (64 GPU cores, 96 GiB UMA, macOS 27.3.0). Base fork
commit `d3a4629e22195eab76db4557c7ed15984190c87f`; diagnostic built in scratch
from clean archive + `README/Notes/receipts/plan-003/p003v2.patch` +
`controls.py` + `r3_diag.patch` here. **No production files, dispatch or native
Bonsai graph were modified in the repository**; all runs used disposable
scratch copies under host lock `/tmp/qween-gpu.lock` + `heavy.sh --quiet`.

Opt-in switch: `LUNATIC_ATTN_R3=1` selects a new `SPEC_0 == 2` scan branch in
`attn_split.metal` that groups 3 query heads per warp (2 head groups per KV
head for 24Q/4KV) sharing K/V loads. It writes the unchanged per-head partial
layout; the existing `SPEC_0 == 1` reduce is used unchanged. Default/unset
keeps the R=1 path byte-for-byte. Shape gate in `gpu.rs`: `head_dim == 256`,
`head_count % 3 == 0`, `(head_count / head_count_kv) % 3 == 0`.

## Exact 32K diagnostic build steps

```sh
REPO=/Users/matt/.omp/wt/plan-003-bonsai-25-metal-739993c
REC=$REPO/README/Notes/receipts/plan-003
TRIAL=$REC/trials/m5-2027-01-02/r3-diag
mkdir -p ~/p003-m5/r3build && cd ~/p003-m5/r3build
mkdir -p qbench-r3
git -C "$REPO" archive d3a4629e22195eab76db4557c7ed15984190c87f Cargo.toml Cargo.lock crates \
  | tar -xf - -C qbench-r3
(cd qbench-r3 && patch -p1 < "$REC/p003v2.patch")
ln -sfn qbench-r3 qbench
python3 "$REC/controls.py"          # adds controls.rs (SIZES=[32000]) + P003_SPLIT hook
(cd qbench-r3 && patch -p1 < "$TRIAL/r3_diag.patch")
export PATH="$HOME/.cargo/bin:$PATH"
(cd qbench-r3 && CARGO_TARGET_DIR="$PWD/../target-r3" \
  cargo build --release --locked --features metal -p model --bin controls)
cp target-r3/release/controls ~/p003-m5/controls_r3   # SHA ebfe33f7…f172
```

`r3_diag.patch` (210 lines) contains only:
- `crates/vk/metal_shaders/attn_split.metal`: `#elif SPEC_0 == 2` R=3 scan;
- `crates/kernels/src/lib.rs`: `attn_split_r3_pipe` compiling `ATTN_SPLIT_SPV`
  with spec `(0, 2)`;
- `crates/model/src/gpu.rs`: `LUNATIC_ATTN_R3=1` opt-in, R3 pipe creation, scan
  grid `(nh/3)*ATTN_SPLIT_MAX`, and `pipe_op_override` registration.

## 32K ABBA command and inputs

Scratch dir `~/p003-m5` has `data/q.gguf` (Q4_K_M SHA-256
`e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520`),
`short.json` SHA `4df04801…aad`, `suffix.json` SHA `f4e1e2a1…e231`, and
`controls_r3` SHA `ebfe33f7b251efc5088455fe04a97f13e6857cb5f195b95559ec1f101a4bf172`.
Run under `/usr/bin/lockf … /tmp/qween-gpu.lock` and `heavy.sh --quiet`:

```sh
export LUNATIC_SIDECAR=memory LUNATIC_BANK_BUDGET_MB=0 P003_EXTEND=1 CAP=262144 LUNATIC_ATTN_NAX=1
for arm in r1a r3b r3c r1d; do
  case "$arm" in r1*) export LUNATIC_ATTN_R3=0 ;; *) export LUNATIC_ATTN_R3=1 ;; esac
  ./controls_r3 data/q.gguf short.json suffix.json "trials/r3-runtime/attn-$arm" 1 \
    > "trials/r3-runtime/attn-$arm/run.jsonl" 2> "trials/r3-runtime/attn-$arm/run.log"
done
```

`run_r3_abba.sh` wraps this (fresh output refusal, `bin.sha`, timestamps,
per-arm comparison; stops on drift and keeps the first differing ID).
`CAP`, `PY` (default `python3`; stdlib only) and `CHECK` are environment
overridable, e.g. `CAP=49152 PY=/local/bin/python3 ./run_r3_abba.sh` for a
32 GiB host (`check_r3.py` must be copied alongside unless `CHECK` is set).
`check_r3.py` compares exactly 64 prefix/cold + 64 cached generated IDs
(128 total, length enforced before zipping), requires each logits row to be
exactly 248,320 finite FP32 values, checks top-1 of each row baseline vs
candidate and against that branch's `generated[0]`, and reports bit equality,
max_abs and cosine. It exits 1 on any missing/extra IDs, wrong logits size,
non-finite logit, top-1 mismatch, max_abs > 1e-4 or cosine < 0.999999. Logits
rows are **prefill endpoints** (prefix endpoint and cached 65-token tail
endpoint); no per-step logits are captured; the 64+64 generated IDs exercise
the decode steps. Arms ran 02:28:17 r1a, 02:29:18 r3b, 02:30:17 r3c,
02:31:15 r1d PT; artifacts in `32k/attn-*/` (logits `.f32` binaries remain in
scratch; their hashes are in `32k/bin.sha`).

## 32K results

| arm | R switch | prefill s | prefix decode ms/step (tok/s) | cached decode ms/step (tok/s) | cached TTFT ms |
| --- | --- | ---: | ---: | ---: | ---: |
| r1a | R1 (`LUNATIC_ATTN_R3=0`) | 37.882 | 36.0285 (27.7558) | 36.0626 (27.7295) | 209.89 |
| r3b | R3 (`=1`) | 37.781 | 28.1032 (35.5832) | 28.1816 (35.4841) | 212.77 |
| r3c | R3 (`=1`) | 37.609 | 28.2849 (35.3546) | 28.1298 (35.5495) | 211.56 |
| r1d | R1 (`=0`) | 37.839 | 36.2329 (27.5992) | 36.1865 (27.6346) | 213.00 |

Replay at pos 32000 (median of 32 non-warmup rounds; `full` = whole step,
`rest` = stripped graph without the 401 folded projections, `only` = those
401 projection dispatches):

| arm | replay split | full ms | rest ms | only ms | full_submit ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| r1a | 32 | 36.1569 | 17.3364 | 19.2467 | 35.7368 |
| r3b | 32 | 28.0529 | 9.3300 | 18.9662 | 27.8891 |
| r3c | 32 | 28.0688 | 9.4263 | 18.8321 | 27.9065 |
| r1d | 32 | 36.0116 | 17.2341 | 19.0764 | 35.8421 |

- **Decode wall win:** R1 36.03–36.23 ms/step (27.60–27.76 tok/s) → R3
  28.10–28.28 ms/step (35.35–35.58 tok/s), −7.9 ms/step / **+28% tok/s** on
  both prefix and cached branches. Remaining replay `rest` drops 17.3→9.3 ms
  (−8.0 ms); projection-only `only` is unchanged (18.8–19.2 ms). Prefill and
  cached TTFT are unchanged within noise; this switch only affects split
  decode.
- **Exact parity (no drift):** all four arms have 128/128 identical generated
  IDs (64 prefix + 64 cached); all four comparison checks `ok=True` with
  `id_diff_count=0` and `first_differing_id=null`. Prefix and cached
  **prefill endpoint** logits (248,320 floats each; no per-step logits) are
  **bit-identical** across all arms: `bit_equal=true`, `max_abs=0`,
  `cosine=1.0`, finite; SHA-256 `prefix.logits.f32`
  `af0e367d…d2cb`, `cached.logits.f32` `88d7b3ab…4201` in every arm. The
  captured `xn/gdn/gatef` fixtures also hash identically across arms.
- **Tails exercised:** prefix decode covers positions 32000–32062 (KV length
  32001–32063, S=32, chunk 1001–1002, last-split tail 970–1001) and cached
  decode covers positions 32128–32190 (KV length 32129–32191, S=32, chunk
  1005–1006, last-split tail 974–1005); replay at pos 32000 uses S=32,
  chunk=1001, last=970. No drift across those non-uniform split tails.
- **Memory/pressure:** every arm has sampled pressure 1, swapouts
  30,247,681 constant (delta 0 from before load through prefix+cached),
  `phys_footprint` 36.85–36.93 GB, wired 48.4–49.0 GB; `info.json` and
  `after_load.json` are in each arm. R3 adds no buffer allocation (same
  partial buffer/reduce).

### Repriced 32K joint projection budget after R3

Mean of paired arms: R1 36.1307 ms/step, R3 28.1941 ms/step = **1.2815×**;
R3 mean replay rest 9.3782 ms, full 28.0609 ms, only 18.8992 ms. Prism Bonsai
32K wall is 18.3822 ms (`m5-ultra/summary.json`), Q4/1.5 is 18.7960 ms, so
Prism stays the tighter target. Using the plan's
`min(Q4 wall/1.5, Prism Bonsai wall) − stripped replay`:

- both-constraint budget: 18.3822 − 9.3782 = **9.004 ms** (coordinator #80);
- Q4-only budget: 18.7960 − 9.3782 = 9.418 ms;
- alternate estimate `Prism − (full − only)`: 18.3822 − (28.0609 − 18.8992)
  = 9.221 ms.

This replaces the original 1.569 ms illustrative budget; the existing
one-read-plus-transforms illustration (6.495 ms) now leaves +2.51 ms before
counting unpack, activation loads and small projections. 64K/128K/256K
repricing follows the same formula once the long-context replays land.

## 64K diagnostic ABBA

Harness: `controls64.rs` = `controls.rs` with `SIZES=[64000]` and the extend
guard accepting 32000 or 64000 (`controls64_harness.diff`; diagnostic harness
only, not part of `r3_diag.patch`). Build from the same `qbench-r3` tree:

```sh
cp qbench-r3/crates/model/src/bin/controls.rs qbench-r3/crates/model/src/bin/controls64.rs
(cd qbench-r3 && patch -p1 < "$TRIAL/controls64_harness.diff")
(cd qbench-r3 && CARGO_TARGET_DIR="$PWD/../target-r3" \
  cargo build --release --locked --features metal -p model --bin controls64)
cp target-r3/release/controls64 ~/p003-m5/controls_r3_64   # SHA 557a4697…b842ce
```

Input `prompt64k.json` = first 64,000 IDs of `~/p003-m5/prompt.json`
(prefix verified equal to `short.json`), SHA-256
`0c19013698c2c4d7f89421b03ff7bf4cbb738c90141e618e4686b63f68d09955`;
`suffix.json` `f4e1e2a1…e231`; Q4 GGUF `e00082f7…3e520`. Env:
`P003_EXTEND=1 CAP=65536 LUNATIC_SIDECAR=memory LUNATIC_BANK_BUDGET_MB=0
LUNATIC_ATTN_NAX=1`; arms ran 02:37:15 r1a, 02:39:07 r3b, 02:40:55 r3c,
02:42:44 r1d under host lock + `heavy.sh --quiet`. `run_r3_64.sh` wraps the
same ABBA/check loop; outputs in `64k/attn-*/` (logits `.f32` stay in scratch,
hashes in `64k/bin.sha`).

| arm | R switch | prefill s | prefix decode ms/step (tok/s) | cached decode ms/step (tok/s) | cached TTFT ms |
| --- | --- | ---: | ---: | ---: | ---: |
| r1a | R1 | 93.649 | 47.0941 (21.2341) | 47.2219 (21.1766) | 289.21 |
| r3b | R3 | 93.532 | 31.1108 (32.1432) | 30.9370 (32.3238) | 293.12 |
| r3c | R3 | 93.588 | 30.9660 (32.2935) | 31.0085 (32.2492) | 291.11 |
| r1d | R1 | 93.506 | 47.0572 (21.2507) | 47.1475 (21.2100) | 288.45 |

Replay at pos 64000 (median of 32 non-warmup rounds):

| arm | replay split | full ms | rest ms | only ms | full_submit ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| r1a | 32 | 46.7096 | 27.9988 | 18.9505 | 46.5367 |
| r3b | 32 | 30.8021 | 12.0636 | 18.8530 | 30.6275 |
| r3c | 32 | 30.8917 | 12.1500 | 19.1075 | 30.7323 |
| r1d | 32 | 47.0184 | 28.1303 | 18.7563 | 46.8353 |

- **64K decode win:** R1 47.06–47.09 ms/step (21.23–21.25 tok/s) → R3
  30.97–31.11 ms/step (32.14–32.29 tok/s), −16.0 ms/step / **+51–52% tok/s**
  on both prefix and cached branches. Replay `rest` drops 28.00–28.13 →
  12.06–12.15 ms (−16.0 ms); projection-only `only` is unchanged (18.76–19.11 ms).
  Prefill (93.5–93.65 s) and cached TTFT (288–293 ms) are unchanged within noise.
- **Exact parity (no drift):** 128/128 generated IDs identical in all arms;
  all four checks `ok=True`, `id_diff_count=0`, `first_differing_id=null`.
  Both 248,320-float **prefill endpoint** logit rows bit-identical
  (`max_abs=0`, `cosine=1.0`, finite); SHA-256 `prefix.logits.f32`
  `209d8af2…6567`, `cached.logits.f32` `baec1d6d…a4a4` in every arm.
- **Tails at 64K (corrected):** prefix decode positions 64000–64062 (KV
  64001–64063, S=32, chunk 2001–2002, last-split tail `KV − 31*ceil(KV/32)` =
  1970–2001); cached decode positions 64128–64190 (KV 64129–64191, S=32,
  chunk 2005–2006, tail 1974–2005); replay pos 64000 uses S=32, chunk=2001,
  last=1970. No drift.
- **Memory/pressure:** pressure 1 all arms; swapouts 30,247,681 constant
  (delta 0); `phys_footprint` 22.91–22.99 GB; wired 34.4–35.0 GB (no increase
  from R3; same buffers).
- Only the clean saved-state `P003_EXTEND=1` sweep is recorded; an earlier
  non-extend harness attempt was aborted in scratch before completing an arm.

## Long-context diagnostic harness (128K / 256K)

The measured 32K/64K binaries stay on the pinned `r3_diag.patch`. Any new
long-context build layers `r3_exact_shape_guard.patch` (restricts `r3_ok` to
exactly 24 query heads / 4 KV heads / head_dim 256) on top, and uses
`controlslong.rs` (`controlslong_harness.diff`: `P003_N=128000|256000` sets
`SIZES`, extend guard accepts 32000/64000/128000/256000). Built on the same
`qbench-r3` target as `--bin controlslong` → `controls_r3_long` SHA-256
`50b9690a5f9b7f2deffbcceccc2090b6022fc797edcd0f143628f13d48280429`.
Inputs: `prompt128k.json` = first 128,000 IDs of `prompt.json` SHA-256
`772bd338a16f49a5a26ae4c9a467e4ccb7bb058e1ffca1d614b2f1be880a63e0`;
`prompt256k.json` = all 256,000 IDs SHA-256
`13981a34995184a26ec825a55d5ca100f5f8d53e538221d07fc95164eaa181f6`;
`suffix.json` (64 tokens; saved-state sweep forms the 65-token tail as 1
pending generated token + 64 suffix tokens). `run_r3_long.sh N` runs the
same-binary R1/R3 ABBA loop with `P003_EXTEND=1 CAP=262144
LUNATIC_SIDECAR=memory LUNATIC_BANK_BUDGET_MB=0 LUNATIC_ATTN_NAX=1`.
### 128K ABBA results (CAP=262144)

Arms ran 03:25:28 r1a, 03:30:18 r3b, 03:35:03 r3c, 03:39:45 r1d PT under
the host lock; inputs/binaries above; artifacts in `128k/attn-*/` (logits
`.f32` stay in scratch; hashes in `128k/bin.sha`).

| arm | R switch | prefill s | prefix decode ms/step (tok/s) | cached decode ms/step (tok/s) | cached TTFT ms |
| --- | --- | ---: | ---: | ---: | ---: |
| r1a | R1 | 264.859 | 68.2421 (14.6537) | 68.4104 (14.6177) | 446.52 |
| r3b | R3 | 265.121 | 35.7832 (27.9461) | 35.8848 (27.8669) | 447.87 |
| r3c | R3 | 263.767 | 35.6866 (28.0217) | 35.7025 (28.0092) | 448.12 |
| r1d | R1 | 262.866 | 67.8667 (14.7348) | 67.8102 (14.7471) | 448.42 |

Replay at pos 128000 (median of 32 non-warmup rounds):

| arm | replay split | full ms | rest ms | only ms |
| --- | ---: | ---: | ---: | ---: |
| r1a | 32 | 68.6542 | 49.7186 | 19.0338 |
| r3b | 32 | 35.8674 | 17.0913 | 19.2840 |
| r3c | 32 | 35.7090 | 17.1044 | 18.7766 |
| r1d | 32 | 67.8284 | 48.9847 | 18.9227 |

- **128K decode win:** R1 67.87–68.24 ms/step (14.65–14.73 tok/s) → R3
  35.69–35.78 ms/step (27.95–28.02 tok/s), −32.3 ms/step / **+91% tok/s**
  (1.90×). Replay `rest` drops 49.0–49.7 → 17.09–17.10 ms (−32.0 ms);
  projection-only `only` is unchanged (18.78–19.28 ms). Prefill (262.9–265.1 s)
  and cached TTFT (446.5–448.4 ms) are unchanged within noise.
- **Exact parity (no drift):** 128/128 generated IDs identical in all arms;
  all four hardened checks `ok=True`, `id_diff_count=0`,
  `first_differing_id=null`, top-1 matches and `generated[0]` consistency.
  Both 248,320-float prefill-endpoint logit rows are bit-identical
  (`max_abs=0`, `cosine=1.0`, finite); SHA-256 `prefix.logits.f32`
  `11f4fd99a84a49607c8559c2e57fdb3aaf6b0f4c0ffbe53688645ad982cf1278`,
  `cached.logits.f32`
  `62d1050e7999a33e610a479a212135719a0cbbbaf99180e58b7a21c73dcbc94d`
  in every arm.
- **Tails at 128K:** prefix decode positions 128000–128062 (KV 128001–128063,
  S=32, chunk 4001–4002, `KV−31*ceil(KV/32)` = 3970–4001); cached decode
  positions 128128–128190 (KV 128129–128191, S=32, chunk 4005–4006, tail
  3974–4005); replay pos 128000 S=32 chunk=4001 last=3970. No drift.
- **Memory/pressure:** pressure 1 all arms; swapouts 30,247,681 constant
  (delta 0); `phys_footprint` 36.75–36.93 GB; wired 48.15–48.92 GB (no
  increase from R3).
- **Repriced 128K budget:** paired means R1 68.0544 ms, R3 35.7349 ms
  (1.904×), R3 rest 17.0979 ms, full 35.7882 ms, only 19.0303 ms. Prism
  128K `ms` 28.2976 ms vs Q4/1.5 23.8233 ms (Q4/1.5 now binds); both/Q4-only
  budget = 23.8233 − 17.0979 = **6.725 ms**; alternate
  `23.8233 − (35.7882 − 19.0303)` = 7.065 ms.

### 256K ABBA results (CAP=262144)

Arms ran 03:45:52 r1a, 04:00:17 r3b, 04:14:32 r3c, 04:28:47 r1d PT under the
host lock; inputs/binaries above; artifacts in `256k/attn-*/` (logits `.f32`
stay in scratch; hashes in `256k/bin.sha`).

| arm | R switch | prefill s | prefix decode ms/step (tok/s) | cached decode ms/step (tok/s) | cached TTFT ms |
| --- | --- | ---: | ---: | ---: | ---: |
| r1a | R1 | 830.571 | 111.3024 (8.9845) | 111.7787 (8.9462) | 762.87 |
| r3b | R3 | 833.416 | 45.8321 (21.8188) | 45.8047 (21.8318) | 763.05 |
| r3c | R3 | 833.624 | 45.7560 (21.8551) | 45.7574 (21.8544) | 765.18 |
| r1d | R1 | 832.818 | 111.8399 (8.9414) | 111.9372 (8.9336) | 766.45 |

Replay at pos 256000 (median of 32 non-warmup rounds):

| arm | replay split | full ms | rest ms | only ms |
| --- | ---: | ---: | ---: | ---: |
| r1a | 32 | 111.2384 | 92.5982 | 18.8542 |
| r3b | 32 | 45.7100 | 27.0689 | 18.8355 |
| r3c | 32 | 45.5171 | 27.1050 | 18.8841 |
| r1d | 32 | 111.3894 | 93.2113 | 18.6140 |

- **256K decode win:** R1 111.30–111.84 ms/step (8.94–8.98 tok/s) → R3
  45.76–45.83 ms/step (21.82–21.86 tok/s), −65.5 ms/step / **+143% tok/s**
  (2.43×). Replay `rest` drops 92.6–93.2 → 27.07–27.11 ms (−65.5 ms);
  projection-only `only` is unchanged (18.61–18.88 ms). Prefill
  (830.6–833.6 s) and cached TTFT (762.9–766.5 ms) are unchanged within noise.
- **Exact parity (no drift):** 128/128 generated IDs identical in all arms;
  all four hardened checks `ok=True`, `id_diff_count=0`,
  `first_differing_id=null`, top-1 matching and `generated[0]` consistent.
  Both 248,320-float prefill-endpoint logit rows are bit-identical
  (`max_abs=0`, `cosine=1.0`, finite); SHA-256 `prefix.logits.f32`
  `72d8ddcf78878274128e4381a23c873010c932e859b09886d2eb5c91cbc95570`,
  `cached.logits.f32`
  `1cabaa0e1f62ff17ce91c674083e52511b0ed01c2bed789ac00393c92ed3a831`
  in every arm.
- **Tails at 256K:** prefix decode positions 256000–256062 (KV 256001–256063,
  S=32, chunk 8001–8002, `KV−31*ceil(KV/32)` = 7970–8001); cached decode
  positions 256128–256190 (KV 256129–256191, S=32, chunk 8005–8006, tail
  7974–8005); replay pos 256000 S=32 chunk=8001 last=7970. No drift.
- **Memory/pressure:** pressure 1 all arms; swapouts 30,247,681 constant
  (delta 0); `phys_footprint` 36.73–36.93 GB; wired 48.02–49.10 GB (no
  increase from R3).
- **Repriced 256K budget:** paired means R1 111.5712 ms, R3 45.7941 ms
  (2.436×), R3 rest 27.0870 ms, full 45.6136 ms, only 18.8598 ms. Prism
  256K `ms` 45.4230 ms vs Q4/1.5 30.5294 ms (Q4/1.5 binds); both/Q4-only
  budget = 30.5294 − 27.0870 = **3.443 ms**; alternate
  `30.5294 − (45.6136 − 18.8598)` = 3.776 ms.
