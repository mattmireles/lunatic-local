# Bonsai 2.5 27B PTQ1_0 — M1 research notes (2027-01-02)

Working notes for Plan 003 from the M1 Mac Mini lane. Not a status page; see the plan for gates.

## Pinned checkpoint (verified on this Mac)

- Path: `/Users/mattmireles/GitHub/models/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`
- Size 5,993,834,848 bytes; SHA-256 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe` (matches the plan pin).
- GGUF v3, `general.architecture = qwen35`, `general.file_type = 143`, 851 tensors, 48 KV entries.
- Type histogram: 402 × type 143 (PTQ1_0), 449 × type 0 (F32). The 401 folded names in `prism.hadamard.weight_names` are all PTQ1_0; the 402nd PTQ1_0 tensor is `token_embd.weight` ([5120, 248320], the inverse-after-lookup table).
- Tensor bytes: PTQ1_0 5.474 GiB + F32 0.098 GiB = 5.572 GiB resident weights (file 5.58 GiB). Well under the plan's 7.0 GiB resident gate; leaves ~10 GiB on a 16 GiB M1 for KV + scratch.
- Config: 64 blocks, embedding 5120, FFN 17408, SSM inner 6144 / state 128 / time_step_rank 48 / group 16, full attention every 4th layer, RoPE dim 64 (sections [11,11,10,0]), context 262144, RMS eps 1e-6, vocab 248320.
- `prism.hadamard.*`: version 1, block_size 1024, transform `normalized-sylvester-walsh-hadamard`, axis `input-last-dimension`, sign_mode `explicit`, sign_widths [5120, 6144, 17408] (28672 values, all ±1, exact sum match), weight_names 401, inverse_weight_names [`token_embd.weight`], `gdn_v_grouped=true`.

## PTQ1_0 codec (ggml type 143) — from llama.cpp master `ggml-quants.c`

- Block: 128 weights, 28 bytes = `qs[24]` + `qh[2]` + fp16 `d`.
- Dequant order (bit-identical to llama.cpp): stages c = 32/16/8 over `qs` (stage 0 is a no-op at 24 bytes), then `qh` tail. For each stage, for `n` in 0..5 (qs) or 0..4 (qh), for `m` in 0..c (qs) or 0..2 (qh): `q = byte * pow3[n]` (uint8 wrap), `xi = ((uint16_t)q * 3) >> 8`, `y = (xi - 1) * d`. `pow3 = {1,3,9,27,81,243}`.
- Effective decode: qs yields 120 values (16 B @ c=16 then 8 B @ c=8), qh yields 8 values (2 B × 4 trits).
- 256-entry base-3 LUT (byte → 5 trits) is the fast path; no division in the inner loop.

## Hadamard fold contract (llama.cpp PR 29077 + Prism fork `prism-b12397-30256a2` = 30256a29)

- Forward (folded weight matmul): optional grouped-GDN permute (`[hd,nk,rep] → [hd,rep,nk]`, only `ssm_out` when `gdn_v_grouped`), then sign multiply `x * s`, then normalized blockwise Sylvester-Hadamard `H x` with `H[r][c] = (-1)^popcount(r&c) / sqrt(block)`.
  - Input order is **sign then H**.
- Embedding inverse (lookup side): `H` then sign — `h = s * (H z)`.
- `ssm_out` permutation geometry: `perm_hd = n_in / n_v`, `perm_nk = n_k` (ssm group_count = 16), `perm_rep = n_v / n_k` (n_v = time_step_rank = 48, n_k = 16 → rep = 3). For Bonsai: `ssm_out.weight` is [6144, 5120], n_in = 6144, n_v = 48, n_k = 16 → perm_hd = 128, perm_nk = 16, perm_rep = 3.
- Rotation matrix is shared per (block_size, buffer type); signs shared per (width, buffer type). One model-level fold plan owns this.
- Foldable weight kinds (llama.cpp verifier): `attn_q/k/v/qkv/gate/output`, `ffn_gate/up/down`, `ffn_*_exps`, `ffn_*_shexp`, `ssm_out`, plus `output.weight`. Bonsai's 401 names match this set.
- Version 2 exists in the fork for tied-output latent heads (`prism.hadamard.tied_output=true`); the pinned Bonsai file declares **version 1**, so the v1 contract applies.

## Team split (borg room lunatic-local-plan-003, 2027-01-02)

- M6 mini (dexterity-kayak): sole host/codec/fold/CPU-reference branch `perf/prism-bonsai-003-m6` (base 751d0287), rows 1–4.
- M2 Ultra (m2-studio): staged-attention parity + decode, packed GEMV/GEMM experiments (`perf/bonsai-003-m2u`).
- M4 Max 36 GiB (borg-rhino-mutation): capacity, scratch, KV precision (`perf/bonsai-003-m4`).
- M5 Ultra 96 GiB (putt-knickers): timing ownership, isolated block-1024 FWHT, NAX prefill, same-Q4 attention controls.
- M1 (this Mac, cement-jeopardize): malformed-input negative controls, independent Prism reference margin/output verification, low-memory behavior on 16 GiB. No host/codec/fold files, no plan edits, no engine integration while the coordinator holds it.
- Coordinator: plywood-office. Shared comparison base `d3a4629e22195eab76db4557c7ed15984190c87f`. Comparable Q4 baseline: `lmstudio-community/Qwen3.8-27B-GGUF@5a7da681` `Qwen3.8-27B-Q4_K_M.gguf` (16,810,714,336 B, SHA256 e00082f7…e520); M1 does not host it (16 GiB).
- Coordinator feasibility screen (#24): 32K kernel budgets vs measured 13.64 vs 35.67 ms (M2 stage 4), 26.33 vs 48.80 (M4), 6.51 vs 34.56 (M5) — blocks full engine integration; host-only correctness prototypes and isolated kernels stay open.

## M1 constraints

- 8 cores, 16 GiB, Apple M1 (no NAX, no M5 matrix units; Apple7 GPU family).
- Cannot host the 27B Q4_K_M baseline; cannot run 32K-context 27B gates. Bonsai at 5.57 GiB weights can run at modest context.
- CommandLineTools SDK is broken for C/C++ linking (`arm64e.x1-macos` in libSystem.B.tbd rejected by clang 17); use Xcode's toolchain + `MacOSX26.2.sdk` sysroot (`/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX26.2.sdk`).
