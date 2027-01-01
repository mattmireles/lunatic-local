# Verification harness

Traps found while making Lunatic's checks fail when they should (Plan 002). Link measurements, not prose, from the [benchmarks](../../docs/BENCHMARKS.md).

## Codex delegates cannot reach Metal or loopback

**Status:** workaround.

**Symptom:** a `codex exec -s workspace-write` worker reports `MTLCreateSystemDefaultDevice returned nil`, cannot bind loopback sockets, and cannot commit (`git` index of a linked worktree is outside its sandbox).

**Cause:** the workspace-write sandbox. Metal device creation, `127.0.0.1` listeners and writes to the main repository's `.git/worktrees/*` are all denied.

**What to do:** let delegates edit and typecheck, and have them return commits as a `git bundle`. The coordinator runs every GPU test and every test that binds a socket outside the sandbox, under `/usr/bin/lockf -t 7200 /tmp/qween-gpu.lock`. A delegate's "25 failed at device initialization" is not a test result.

## Logit comparisons that ignore NaN

**Status:** fixed in Plan 002 Phase 1.

**Symptom:** `a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)` returns `0.0` for an all-NaN row, so `dmax == 0.0` ("bit-identical") and `dmax < 1e-2` both pass. `zip` also stops at the shorter row, so a truncated row passes.

**Fix:** one helper per test target asserts equal lengths and finite inputs before reducing; bit-identical claims compare `to_bits()`. Each helper has `#[should_panic]` tests for one NaN, an all-NaN row and unequal lengths.

## Reply agreement on the random Qwen4 toy

**Status:** calibrated on an M5 Ultra ([receipt](receipts/plan-002/lanes-agreement-calibration.json)).

**Symptom:** a per-token logit-deficit bound of `1e-2` failed 18 of 43 lanes tests, and on a later run the existing "half the tokens are the target's" check failed once at 29 of 60 on a correct candidate.

**Cause:** the lanes path and the reference path round differently, so the toy's near-ties flip and the text drifts. 80% of checked tokens match exactly; the per-token deficit reaches 2.10.

**Fix:** three bounds, each with a margin from the measurement: per-token deficit `< 2.5`, mean deficit `< 1.0`, exact share `>= 1/3`. A wrong state reads like an arbitrary token: the median vocabulary token trails the top logit by at least 2.83, and a reply shifted by one token id fails. Recalibrate with the receipt's command if the toy or the lanes arithmetic changes.

## `LUNATIC_FORCE_NO_GPU` silently beat `LUNATIC_REQUIRE_GPU=1`

**Status:** fixed in Plan 002 Phase 1.

**Symptom:** a hardware lane that inherited `LUNATIC_FORCE_NO_GPU` passed every CUDA test by skipping it, and the Metal lanes tests ignored both variables and skipped whenever NAX was missing.

**Fix:** `cuda::runtime::has_cuda_gpu()` and the Metal lanes `Server::start` panic when both are set, and panic on a missing device or missing NAX when `LUNATIC_REQUIRE_GPU=1`. `scripts/hw-verify.sh` runs the serial hardware lane (`--test-threads=1`, because some CUDA tests set process-wide variables).

## Release Test Profile Timing (Plan 002 Phase 3)

- `gguf` + `prefix-cache` + `serve --lib --no-default-features` on M5 Ultra:
  - Warm debug: `3.96s` real (`0.10s + 0.00s + 0.20s = 0.30s` test runtime).
  - Cold `--release` with `ci.yml` flags (`LTO=off, CODEGEN_UNITS=16`): `19.49s` real (`0.02s + 0.00s + 0.06s = 0.08s` test runtime, 3.75× faster).
  - Cold `--release` with default `release.yml` flags (no `LTO`/`CODEGEN_UNITS` override): `21.68s` real (`0.02s + 0.00s + 0.09s = 0.11s` test runtime, 2.73× faster).
  - Switching `release.yml` to `--release` eliminates building and immediately deleting `target/debug` before packaging. (Full CUDA/Metal workspace timing is verified on GitHub Actions runners.)
