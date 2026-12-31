# Metal failures on M5 Ultra

31 December 2026 · macOS 27.3.1 · Xcode 27.3 · Rust 1.100.1

## Reproducing the failures

Start from [LunaRoute bb7b9da](https://github.com/lunaroute/lunatic-local/commit/bb7b9dad412fb4887fa9b45853baa204cb2198bb). Run each command there, then on the linked change alone. Use a fresh source archive and Cargo target directory per build. A hosted runner can return early from GPU tests. Check the device and numerical output.

```sh
unset LUNATIC_FORCE_NO_GPU
export LUNATIC_REQUIRE_GPU=1
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export MACOSX_DEPLOYMENT_TARGET=15.0
```

## Glimmer vision

An eight-row matrix tile also occurs on Metal. Selecting Intel XMX by tile height sent both synthetic projectors to a Vulkan shader. [#394](https://github.com/lunaroute/lunatic-local/pull/394) uses the same backend choice when constructing and dispatching the encoder. Both window layouts passed against the FP32 oracle. Maximum absolute errors were 0.026998 with default weights and 0.001634 with F16. The W8A8 test returned early.

```sh
cargo test --release --locked -p model --features metal --test glimmer_vision_vk -- --nocapture
LUNATIC_VISION_Q8=0 cargo test --release --locked -p model --features metal --test glimmer_vision_vk -- --nocapture
```

## Dense NVFP4

The Metal kernel computed the first row and ignored the extra packed inputs. The first two-token case missed the single-token reference by up to 506.1. [#395](https://github.com/lunaroute/lunatic-local/pull/395) computes all rows. All seven tests passed in both configurations. A separate check started with NaN output, set both expert strides to zero and applied a 2.25 routing weight only to the base row. The outputs were finite and within the existing tolerance in both modes. Model dispatch has not changed.

```sh
cargo test --release --locked -p kernels --test inkling_ops
LUNATIC_MSL3=1 LUNATIC_METAL4=0 cargo test --release --locked -p kernels --test inkling_ops
```

## Attention fixtures

Word 6 controls multislot dispatch. The 16-token fixture used random data there and left outputs untouched from token eight. Two other fixtures allocated only four words. [#396](https://github.com/lunaroute/lunatic-local/pull/396) initializes the mode flags. The wide test passed. Qwen3.5 passed twice with worst GQA error 0.000686 and Qwen4 passed for Q8 and F16 KV. An earlier Qwen3.5 stall remains unexplained.

```sh
cargo test --release --locked -p kernels --test qwen35_ops --test qwen4_gdn_chunk -- --nocapture
cargo test --release --locked -p kernels --test qwen4_verify_nax_adversarial other_steps_take_16_tokens -- --exact
```

## Streamed Qwen4 experts

Format validation saw a Q4K placeholder before loading a BF16 down projection with 128-wide rows. [#397](https://github.com/lunaroute/lunatic-local/pull/397) reads the actual bundle metadata. The HTTP test passed with both streaming headers and a profile written at shutdown. In a separate synthetic comparison with varied weights, streamed and resident models agreed bit for bit on 288 final logits at each of six lengths. Neither reported cached rows.

```sh
cargo test --release --locked -p serve --features metal --test moe_streaming_http -- --nocapture
```

## Earlier workspace run

A [combined build of #388–393](https://github.com/mattmireles/lunatic-local/pull/1) on this device reported 1,427 passed, 55 failed and 155 ignored. I stopped one other stalled test binary. The four changes above were tested separately after this run.

## Full run with all ten changes

I applied the crate changes from PRs #388 through #397 to the same `bb7b9da` base. The resulting Git tree was `afbbaf34b88102c8a0511dfda8d72804383a7e91`. All 16 affected source files matched their PR revisions before and after the test runs. The focused regressions reported 20 passed and two ignored. The W8A8 case counted as a pass after an early return.

```sh
unset LUNATIC_FORCE_NO_GPU LUNATIC_REQUIRE_GPU
cargo test --release --workspace --locked --features metal --no-fail-fast
```

On physical M5 Ultra, 253 test summaries reported 1,434 passed, 50 failed and 155 ignored. 5 of the 55 earlier failures passed on this run. Every remaining failure also appeared in the earlier run. The Qwen3.5 binary that previously stalled completed. The compact LM head rejected 59.7% of tiles against a 70% target.

Forcing GPU initialization off is a different test. Thirty Glimmer tests then reported a disabled device, and a subprocess returned without the message its parent checked for. Those 31 tests all passed with the device enabled.

The 50 remaining failures split across the compact LM head (1), Dory2 (2), Qwen4 lanes (2), Qwen4 Q4_K_M (24), Qwen multislot (1) and server lanes (20). The earlier six-PR run is a comparison point. Reproduction on a clean upstream tree is separate evidence and covers only selected failures.

## Automatic Qwen4 history banks

[PR #401](https://github.com/lunaroute/lunatic-local/pull/401) tests one live sequence rotating through four history banks. Passing four concurrent slots skips that path. With the corrected fixture alone, all three Macs (M2 Ultra, M4 Max and M5 Ultra) saved only D after four 5,000-token prompts. The cap allows two grown 16,384-row banks, but each evicted bank held 4,096 rows instead of its original 512. Both the fit calculation and the actual eviction have to use the same floor, including in lane preparation.

After the fix the saved lengths are `[0, 0, 5000, 5000]` on all three. The first logits from C and D after restoration match cold evaluation at the same split bit for bit. Default, F16, Q8 and NVFP4 settings passed. Test the no-room case before growing the banks. Resetting the cache keeps allocated capacity. The memory checks sample after each turn and cannot rule out transient peaks.

## Reserving KV before opening a sidecar

[PR #402](https://github.com/lunaroute/lunatic-local/pull/402) shares context alignment, format and concurrent slot count with the Metal allocator. The old device-independent estimator assumes long-context Q8. An inline MTP layer can be disabled, and two concurrent slots require three full regions with scratch. The placement check allows for concurrent fallback and a possible MTP head before the drafter loads. Actual usage can be smaller if lanes or DFlash are selected. The change can affect automatic sidecar placement near a memory boundary.

With a 16K to 32K increase on M5 Ultra, the default KV reservation grew 18,874,368 bytes with MTP, 9,437,184 without MTP and 28,311,552 with two concurrent slots and no MTP. Including auxiliary storage the corresponding measured growth was 21,102,592, 10,616,832 and 31,588,352 bytes. All 24 combinations met the original bounds. Test the default and separate processes with `QWEN4_EXACT_VERIFY=1|0`, `QWEN4_KV_FMT=q8|f16|nvfp4` and `QWEN4_KV_Q8=1|0`.

```sh
cargo test --release --locked --features metal -p model --test qwen4_q4km \
  qwen4_growing_banks_evict_instead_of_passing_the_memory_cap -- --exact --nocapture
cargo test --release --locked --features metal -p model --test qwen4_q4km \
  kv_estimate_follows_what_the_engine_allocates -- --exact --nocapture
```

## Disconnects on independent workers

[PR #403](https://github.com/lunaroute/lunatic-local/pull/403) puts the active cancellation scope on the synchronous compute thread. A request handler can still set the flag from another thread. Workers that take over a request need to install a scope there. The CUDA slot prefill checks also skip independent cancellation under tensor parallelism. I could only check that guard in source and the Linux build.

To reproduce, install scope A, install B on another thread, cancel A and drop the scopes in that order. With one global pointer, A can miss its disconnect and B can restore a stale flag. The barrier test failed on the original code. With [the corrected prefix fixture](https://github.com/lunaroute/lunatic-local/pull/390), attribution passed six solo runs on M5 Ultra, then failed in five of 20 runs paired with a disconnect on the ten- and twelve-PR builds. All 60 pairs passed with the worker-local scope. Each log showed a disconnect, 262 reused rows on turn two and a decisions request. All 46 tests in the binary passed together.

## Combined workspace on 31 December

I applied #388 through #399 and #401 through #403 together to `bb7b9da`. On M5 Ultra, tree `e5f6436` returned 1,437 passed, 48 failed and 158 ignored across 253 summaries. Every failure appeared in the earlier twelve-PR run. The Qwen4 KV estimate, automatic-bank eviction and live HTTP attribution tests now pass. Both runs exercised the physical GPU.

[Linux CI](https://github.com/mattmireles/lunatic-local/actions/runs/52992934294/job/164079927897) checked the same 21 changed files, passed 1,713 tests and ignored 177. The runner compiled 81 CUDA kernel cache entries and verified packaging. Physical CUDA execution remains open.

## A stop during another conversation’s prefill

[PR #406](https://github.com/lunaroute/lunatic-local/pull/406) reproduces the issue in a two-lane Qwen4 toy with DFlash-2. Start a 60-token request and admit a second prompt in two 64-token chunks. Between chunks let the first request run a round that accepts at least two tokens. Stop its sink on the first token. DecodeAhead has already committed a longer draft. Rewinding the first request in the live slot overwrites the paused second prompt.

With the same test on `bb7b9da`, default, F16, Q8 and NVFP4 KV all changed the paused prompt’s recurrent state, both convolutions, KV, index pool and drafter rings. At `083eaf5` all four passed on M5 Ultra. After the stop the first request can recover its 60-token prompt byte for byte. It reprocesses the suffix. The second request keeps its state and prefix report, and its first token and final state match the control. A separate callback error followed by an ordinary stop restores 61 rows.

```sh
LUNATIC_DECODE_AHEAD=1 cargo test --release --locked --features metal -p model \
  --test qwen4_lanes stopping_inside_a_draft_preserves_the_newcomers_prefill -- --exact --nocapture
```

The case needs a device with the required matrix units. It exercises a deterministic stopped sink and the selected KV encoding. It does not exercise NVFP4 weights. The M5 Ultra run of all sixteen contributions on `bb7b9da` at tree `19d5be0` returned 1,438 passed, the same 48 failures and 158 ignored. The Metal 4 compiler checked eight shader configurations and arm64 packaging succeeded.

## NVFP4 tests after upstream #404

[LunaRoute #404](https://github.com/lunaroute/lunatic-local/pull/404) changes which engine handles Qwen3.5 weights containing NVFP4 on Metal. The 0.8B Q4_K_M cache timings use the original engine path. On `1a821b1`, the two-row dense test still missed by 506.1 in both the default and Metal 3 runs. The streaming HTTP test still rejected a valid 128-wide BF16 expert. All three checks passed with the changes above. The serial NVFP4 cases reported the same cosine and maximum-error figures before and after.

On `73c3c8d`, [#407](https://github.com/lunaroute/lunatic-local/pull/407) isolates the six cases in one test executable. The Qwen3.5 engine reads `LUNATIC_SLOTS` even when the batch dimension is explicit. The snapshot header includes that slot count. Another test can change it between writing and reading. A separate prefix opt-out can also reach Qwen4 before its cold-slot check. Run the following on a physical M5 Ultra. Confirm the output contains the snapshot round-trip and both prefix reports.

```sh
unset LUNATIC_FORCE_NO_GPU LUNATIC_REQUIRE_GPU LUNATIC_SLOTS LUNATIC_NO_BATCH_PREFIX
check_nvfp4_fixture() {
    cargo test --release --locked --features metal -p model --test moe_nvfp4_vk -- --nocapture --test-threads="$1"
}
check_nvfp4_fixture 1
check_nvfp4_fixture 6
LUNATIC_SLOTS=7 LUNATIC_NO_BATCH_PREFIX=1 check_nvfp4_fixture 6
```

Each serial run passed. Both cases failed together in all nine parallel controls and all three controls with inherited settings. All 72 parallel checks passed with `65b8dfe`. This isolates the six tests from each other. A local lock cannot protect unrelated readers of the process environment. A separate file now holds the corrupt header so that a valid snapshot with the wrong slot count is tested independently.

## Comparing the 17 PRs against the same upstream revision

The [verification commit](https://github.com/mattmireles/lunatic-local/commit/110b95c2943ff9881cfc7d8eec699be2fd1eeecb) carries the crate sources from #388–399, #401–403 and #406–407 together on [`73c3c8d`](https://github.com/lunaroute/lunatic-local/commit/73c3c8d6b26d2aeebdc8e7954ec4831e11902f11). Two CUDA changes remain drafts. Use the command below on the upstream revision and the verification commit, in separate clean checkouts and build directories. The fork has its own workflow trigger. The crate sources match the tree used on the Mac.

```sh
unset LUNATIC_FORCE_NO_GPU LUNATIC_REQUIRE_GPU
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export MACOSX_DEPLOYMENT_TARGET=15.0
cargo test --release --workspace --locked --features metal --no-fail-fast
```

| M5 Ultra source tree | Passed | Failed | Ignored |
| --- | ---: | ---: | ---: |
| Upstream `b2da642` | 1,428 | 58 | 155 |
| Combined `6b708fa` | 1,445 | 48 | 158 |

The counts sum test summaries, including subprocesses. The upstream counts cover 252 summaries and exclude a separate stall. On `73c3c8d` the Qwen3.5 parity case waited inside `wait_shared_event` in both process samples (487/487 and 332/332 observations). I stopped the affected binary after 86 seconds and let the suite continue. Both cases in that binary passed in 1.44 seconds with the PRs. The combined run reported 253 summaries. The stacks locate the wait but do not establish a single cause.

All 48 failures in the combined run also failed on the same upstream revision. Another 10 failed on upstream and passed in the combined run. The three additional ignored cases are new model-dependent Qwen3.5 tests in #398 and #399. No existing test was newly ignored. The runs used separate compile roots. Compare by executable and test name. Some tests are timing sensitive and a passing test may have taken an early return.

The combined M5 build compiled eight Metal 4 shader configurations and passed the arm64 package checks. [Linux CI](https://github.com/mattmireles/lunatic-local/actions/runs/52999388010/job/164101548564) recorded 1,717 passes, 0 failures and 177 ignored with Vulkan and CUDA enabled. GitHub reported that no hosted Mac acquired the job, so the overall workflow failed. Hardware CUDA parity remains open. No package was published.

## Unresolved issues

The server lane suite failed 20 of 33 tests even on the original revision. The fixture requested six slots, selecting another mode. Matching the server’s lane count got past initialization but four token checks still failed. An experimental single-slot history fixture also left seven Qwen4 tests failing. Neither fixture change is part of the upstream contributions. Dory2 parity and a compact LM head rejection threshold also failed on the original revision. Preserve the existing thresholds when investigating these failures.

For timing methodology see the [benchmark guide](../../docs/BENCHMARKS.md). For long-prompt controls and forced eviction see the [cache results](prefix-cache.md).
