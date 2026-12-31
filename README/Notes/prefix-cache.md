# Prefix cache debug notes

For a slow return turn, check three things independently. Did the checkpoint survive? Did the scheduler choose the arena containing it? How many rows did the engine actually skip? The original audit examined `7caa5b0`. The initial reproduction used fork `e4f6f4d`. The [build provenance check](#check-the-linked-model-before-timing) covers tests after syncing to LunaRoute `bb7b9da`.

## Metal Qwen3.5 bank identity

[PR #392 at `e5e8b03`](https://github.com/lunaroute/lunatic-local/pull/392/commits/e5e8b0365caa923b4caeaa4f2e88429d17df5d54) changes one thing. Evicting A from `[A, B, C]` moves pinned B from 1 to 0. Clamping 1 still selects C. If the next eviction protects C, it can remove B itself. The fix moves the index after each earlier removal and returns the final index for the save. It leaves the allocation and checkpoint policies alone.

### Reproduce the eviction

From a checkout of this notes branch with Git, Python 3 and Rust 2024 available, run

```sh
git fetch https://github.com/lunaroute/lunatic-local.git refs/pull/392/head
python3 README/Notes/fixtures/check_pin.py
```

[check_pin.py](fixtures/check_pin.py) extracts the actual cache methods from upstream `bb7b9da` and the PR. The [oracle](fixtures/pin_cases.rs) removes the oldest eligible IDs with the original pin protected and compares the entire ordered survivor list and index. Try every distinct LRU order, pin and feasible number of evictions for one to eight equal-sized banks. The most-recent subset models a pin that has just been touched. Both rows use unit buffers with no interior anchors. They measure correctness under synthetic eviction orders. They do not estimate failure rates in production.

| Cases | Count | Upstream lost pin | Upstream kept pin but chose another bank | Fix errors |
| --- | ---: | ---: | ---: | ---: |
| All | 2,856,807 | 958,767 | 620,637 | 0 |
| Pinned bank most recent | 362,879 | 5,039 | 131,893 | 0 |

To run the [device test](fixtures/pin_metal.rs) on Apple Silicon, set `QWEN35_GGUF` to the absolute path of Qwen3.5-0.8B Q4_K_M (SHA-256 `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`). Use an empty source and build directory per revision. Substitute `bb7b9da` for `e5e8b03` to exercise the upstream failure.

```sh
set -eu
dest=$(mktemp -d)
git archive e5e8b03 | tar -xf - -C "$dest"
cat README/Notes/fixtures/pin_metal.rs >> "$dest/crates/model/src/qwen35_metal.rs"
(
    cd "$dest"
    export CARGO_TARGET_DIR="$dest/target" CARGO_BUILD_BUILD_DIR="$dest/build"
    export LUNATIC_SIDECAR=memory LUNATIC_SINGLE_BANK=0 RUST_MIN_STACK=33554432
    cargo test --release --locked --features metal -p model --lib \
        qwen35_metal::pin_bank_hardware_regression -- --ignored --exact --nocapture
)
```

The test opens one to three older conversations before B and C, caps the cache at the size of three initial banks and extends B from 128 to 145 tokens. It checks bank identity, both surviving prompts and five restores after clearing the live cursor. It then extends B again by 17 rows. Each comparison checks all 248,320 finite logits in the final row against a reference with matching prompt boundaries.

On an M4 Max with upstream `bb7b9da`, the first case failed with two banks left and active index 1 instead of 0. On M1, M2 Ultra and M4 Max, `e5e8b03` passed all three cases per device. The first B extension reused 128 tokens. Subsequent hits were 128, 145, 128, 128, 128 and 145 rows.

### Long prompts on the reduced patch

On each chip, the fixed and growing shapes below each used five pairs of fresh servers in alternating order, preceded by separate warmup servers. See the four-prompt procedure under “Returning to a long prompt with the default budget”. The growing shape shortens only the initial D to 8,192 tokens. All 300 measured prompt pairs matched by decoded output hash, completion length and finish reason. Across both builds, all 330 exact returns hit 15,872 rows, and all 30 extensions hit 8,192. Engine, response header and usage counts agreed.

Each cell is the median client time in milliseconds over five process medians with their range. Cold covers the first four requests. ABC covers three exact returns to the other conversations. D covers three exact returns for the fixed shape and two after extension for the growing shape. Wins count faster paired runs. RSS is maximum process memory across the five runs. None of 21 group medians exceeded a 3% slowdown. The largest increase was 2.90%. The test checks for replay of previously saved rows. It cannot establish a throughput gain.

| Chip | Shape | Group | Upstream ms | Corrected ms | Change | Wins | Peak RSS MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| M1 | fixed | cold | 40,581.345 (40,535.555–40,643.160) | 40,570.061 (40,544.243–40,584.348) | -0.03% | 4/5 | 1,233.8 → 1,230.3 |
| M1 | fixed | ABC | 10.152 (8.859–10.689) | 10.447 (8.910–11.095) | +2.90% | 1/5 | 1,233.8 → 1,230.3 |
| M1 | fixed | D | 10.016 (8.946–10.206) | 10.211 (8.902–10.655) | +1.94% | 1/5 | 1,233.8 → 1,230.3 |
| M1 | grow | cold | 40,534.990 (40,491.806–40,886.528) | 40,564.934 (40,528.155–40,590.328) | +0.07% | 3/5 | 1,232.7 → 1,231.2 |
| M1 | grow | ABC | 9.257 (8.935–10.289) | 9.368 (9.296–10.140) | +1.20% | 2/5 | 1,232.7 → 1,231.2 |
| M1 | grow | D | 9.116 (8.900–10.186) | 9.316 (8.659–10.052) | +2.19% | 3/5 | 1,232.7 → 1,231.2 |
| M1 | grow | extension | 25,964.403 (25,952.688–26,137.734) | 26,048.578 (26,000.035–26,056.879) | +0.32% | 1/5 | 1,232.7 → 1,231.2 |
| M2 Ultra | fixed | cold | 7,264.650 (7,258.966–7,267.938) | 7,259.045 (7,250.632–7,265.903) | -0.08% | 4/5 | 1,240.8 → 1,241.9 |
| M2 Ultra | fixed | ABC | 2.406 (2.372–2.704) | 2.419 (2.254–2.714) | +0.56% | 2/5 | 1,240.8 → 1,241.9 |
| M2 Ultra | fixed | D | 2.414 (2.354–2.482) | 2.453 (2.311–2.667) | +1.62% | 3/5 | 1,240.8 → 1,241.9 |
| M2 Ultra | grow | cold | 7,258.005 (7,255.225–7,265.846) | 7,259.114 (7,252.426–7,259.753) | +0.02% | 2/5 | 1,240.5 → 1,241.0 |
| M2 Ultra | grow | ABC | 2.654 (2.601–2.717) | 2.588 (2.482–2.668) | -2.49% | 3/5 | 1,240.5 → 1,241.0 |
| M2 Ultra | grow | D | 2.443 (2.331–2.524) | 2.332 (2.139–2.394) | -4.56% | 4/5 | 1,240.5 → 1,241.0 |
| M2 Ultra | grow | extension | 4,594.349 (4,590.424–4,614.486) | 4,597.496 (4,589.377–4,597.879) | +0.07% | 2/5 | 1,240.5 → 1,241.0 |
| M4 Max | fixed | cold | 4,290.864 (4,289.356–4,294.394) | 4,288.727 (4,287.771–4,297.063) | -0.05% | 4/5 | 1,235.3 → 1,229.1 |
| M4 Max | fixed | ABC | 2.083 (2.055–2.121) | 2.105 (2.006–3.123) | +1.05% | 2/5 | 1,235.3 → 1,229.1 |
| M4 Max | fixed | D | 2.054 (2.011–2.082) | 2.082 (1.984–2.964) | +1.37% | 2/5 | 1,235.3 → 1,229.1 |
| M4 Max | grow | cold | 4,287.694 (4,281.001–4,290.451) | 4,285.839 (4,282.841–4,288.789) | -0.04% | 3/5 | 1,232.1 → 1,229.2 |
| M4 Max | grow | ABC | 2.204 (2.147–2.290) | 2.206 (2.136–2.273) | +0.09% | 3/5 | 1,232.1 → 1,229.2 |
| M4 Max | grow | D | 2.115 (2.046–2.457) | 2.110 (2.004–2.712) | -0.25% | 3/5 | 1,232.1 → 1,229.2 |
| M4 Max | grow | extension | 2,603.304 (2,601.302–2,615.059) | 2,605.960 (2,603.732–2,609.805) | +0.10% | 1/5 | 1,232.1 → 1,229.2 |

### Other cache issues outside this change

When changing eviction policy, recheck the anchor index after eviction. Account for both KV buffers while they coexist during growth. An impossible save should leave every conversation intact.

The safe copy boundary is the last row restored or successfully copied to this bank. Even unchanged tokens can produce different floating-point state after a different prefill split. Combining fresh recurrent state with old KV can publish a checkpoint no evaluation produced.

### Replaying an unscored prime

Prime 197 rows, prime the next 28, then use an unrelated conversation to evict the 197-row anchor. The remaining 225-row prime can continue a longer prompt, but has no logits for an exact score. Scoring it must start at zero. Upstream `bb7b9da` reported 225 skipped rows and kept the old split KV beside the new recurrent state. Checking only the saved score misses the error.

Replay all 225 rows in one prefill, then add four rows. Compare the live and restored paths with that same split. Collect a full logit vector, teacher-force 17 more tokens, and sample each of the 18 vectors at seed 947, temperature 0.6, top-k 40 and top-p 0.95. For the 0.8B Q4_K_M file from the eviction test, this checks 4,469,760 elements per machine. Here each result compares two paths on one machine.

| Device | Upstream differing logits | Upstream differing draws | [PR #398](https://github.com/lunaroute/lunatic-local/pull/398) at `2b318f2` |
| --- | ---: | ---: | --- |
| M1 | 4,469,750 | 2 | Both zero |
| M2 Ultra | 4,469,750 | 2 | Both zero |
| M4 Max | 4,469,746 | 1 | Both zero |

On each chip the revised restore also had zero differing KV, convolution and recurrent bytes. The split and whole-prefill states themselves still differed, as intended. A separate 17 → 1,553 → 1,554 case checks a shorter score inside a longer bank. Returning to the shorter score after an unrelated request originally replayed 1,536 rows in a candidate that skipped every interior save. Allow a second bank for a recomputed endpoint when both fit. Without spare space the shorter score can still replace the longer branch.

Append [replay_probe.rs](fixtures/replay_probe.rs) to `crates/model/src/qwen35_metal.rs` in a disposable copy of either revision. Set `QWEN35_GGUF` as for the eviction test.

```sh
LUNATIC_SINGLE_BANK=0 LUNATIC_SIDECAR=memory RUST_MIN_STACK=33554432 \
  cargo test --release --locked --features metal -p model --lib \
  qwen35_metal::anchor_control -- --ignored --exact --nocapture --test-threads=1
```

Check the counters even when the diagnostic exits successfully. The three `upgrade` rows include a 993,280-byte logits vector. The `extend` cases grow within existing KV. The `impossible` save needs 24,340,480 bytes even after dropping the previous anchor, against an 18,049,024-byte cap. Artificial caps expose separate accounting defects on both revisions. These counters record final charges, so they cannot establish transient allocation safety.

Combining #392 and #398 at tree `6c88585` kept all 200 paired one-token replies and 240 return counts on M4 Max and M2 Ultra in the four-conversation test above. The M2 Ultra ABC returns in the run where D grew regressed from 2.513 ms to 2.668 ms against `bb7b9da` (+6.17%, slower in four of five pairs), exceeding the 3% control limit. A returned before the extension, B and C afterward. On M4 Max that group went from 2.154 to 2.176 ms (+1.04%). Treat these as correctness findings and preserve the regression when reporting further comparisons.

All 100 M1 pairs and 120 cache counts also matched on the combined build against `bb7b9da`. Fixed ABC increased from 9.258 to 9.875 ms (+6.66%) and D from 9.326 to 9.774 ms (+4.81%). Three of the five ABC pairs improved. The median within-pair change was −1.43% for ABC and +1.17% for D. With a growing D the changes to group medians were +1.64% and +1.87%. Cold and extension medians changed by at most 0.10%. Preserve both summaries. The control limit is on client medians.

To isolate #398, compare #392 against #392 plus #398. With the same prompts, ordering and five process pairs on each machine, all 200 paired replies and 240 return counts matched. The M2 Ultra growing ABC median changed by −0.39%. Other groups crossed the 3% limit.

| Device and history | #392 alone | #392 with #398 | Change | Slower pairs |
| --- | ---: | ---: | ---: | ---: |
| M2 Ultra fixed ABC | 2.387 ms | 2.836 ms | +18.78% | 4/5 |
| M2 Ultra fixed D | 2.380 ms | 2.691 ms | +13.08% | 4/5 |
| M4 Max growing D | 2.079 ms | 2.151 ms | +3.44% | 3/5 |

Each of these groups has only two or three returns per process. Client time includes request handling. The measurement does not isolate device copy time.

### First returns and sustained hits

With #392 as control and #392 plus #398 as candidate, five more process pairs per shape added 120 returns per server, repeating `ADBDCD` twenty times. Across M2 Ultra and M4 Max, 2,600 paired replies and 5,040 cache counts matched. The sustained medians changed by −0.90% to +1.00%. In the same run the first fixed ABC returns were slower by 5.19% on M2 Ultra and 10.25% on M4 Max. Fixed D on M4 Max was slower by 5.27%. The sustained figures do not erase the earlier regressions.

### Can the sampler borrow the cached scores?

A private experiment shared the 248,320-float vector between the live state and the saved anchor. Sampling could then read it without making another vector. Public evaluation still returns an independent copy. This avoids copying 993,280 bytes on a live hit and twice as much on a bank switch.

Run #392 plus #398 as the control. After the first ten calls, repeat `AADDBBDDCCDD` twenty times per process. Each pair switches conversations, then repeats the live one. Across five pairs per shape on two chips, all 5,000 paired one-token replies and 9,840 cache counts matched. These are nonstreaming HTTP client times. Negative changes mean lower latency.

| Machine | Fixed repeat | Growing repeat | Fixed switch | Growing switch |
| --- | ---: | ---: | ---: | ---: |
| M2 Ultra | −3.96% | −4.30% | −2.61% | −2.69% |
| M4 Max | −2.59% | −7.29% | +0.20% | +4.88% |

These changes compare the medians of the five processes for each build. M4 Max after growth illustrates why to retain the individual pairs. The medians went from 2.491 to 2.612 ms. Three of five pairs actually improved, with a median within-pair change of −0.70%. This fails the original 3% limit and does not establish a reliable speedup when switching conversations. All 11 sampling and retry records on each chip matched a second build without score sharing. The longer sampled sequences differed across chips in both builds. The experiment remains outside the PRs.

### Scope after upstream Metal NVFP4 support

At [upstream #404](https://github.com/lunaroute/lunatic-local/pull/404) (`1a821b1`), even one NVFP4 tensor routes a single-slot dense Qwen3.5 GGUF away from `Qwen35MetalEngine`. Check tensor types before comparing a file to the Q4_K_M controls here. The fused gate and up projection in Qwen3.5 MoE also changes its Metal intermediate to BF16 even for a non-NVFP4 down projection. Measure both arms on the same revision. The separate gate and up branch is different.

### Growth under pressure in the withdrawn draft

A test using the [original draft’s host cache fixtures at `edd9fe9`](https://github.com/lunaroute/lunatic-local/pull/392/commits/edd9fe942d8db0f38f6b0d787b09cd13512a6cb5) kept two 192-byte banks in a 576-byte budget. Adding token 17 required doubling the pinned bank’s KV capacity. The reservation refused before the first allocator call because the two old banks and a new 256-byte KV block total 640 bytes. Removing the unpinned LRU first made the same reservation succeed at a peak of 512 bytes. That includes the old pinned bank (192), new KV (256) and new recurrent pair (64).

Test the complete reservation path. A test that calls the eviction loop directly misses the earlier refusal. A fix also has to handle a failed allocation after reclaiming space, when evicting the only recoverable copy of another conversation may be irreversible. Count old KV, new KV and fresh recurrent storage together while they coexist.

### Returning to a long prompt with the default budget

On M2 Ultra and M4 Max the [withdrawn history draft](https://github.com/lunaroute/lunatic-local/pull/392/commits/835f33a604cb67657896b9c5d732931b1657a235) at `835f33a` replayed **3,072 rows** on each return to the fourth conversation. Upstream `bb7b9da` restored every row. Use Qwen3.5-0.8B Q4_K_M, Metal, one slot, context 16,384, no drafter or projector, an in-memory sidecar and the default cache budget. Send ten sequential `/v1/completions` requests in order A B C D A D B D C D with temperature zero and a one-token output limit. For A through D, use offsets 0 through 3 and token IDs `[15 + (offset + j) % 10 for j in range(15872)]`.

| Chip | D hit on all three returns, upstream → draft | Median client latency on those returns |
| --- | ---: | ---: |
| M2 Ultra | 15,872 → 12,800 | 2.35 → 2,060.06 ms |
| M4 Max | 15,872 → 12,800 | 2.08 → 1,143.54 ms |

A, B and C returned in full on both builds. All 20 paired replies matched. Engine reports agreed with response headers and usage. This diagnostic used one server lifetime per build per chip with opposite build orders and identical timing hooks. It isolates a missed checkpoint and does not measure the average effect across workloads.

A host replay with 12,288 KV bytes per row, 10,764,288 recurrent bytes per checkpoint and 993,280 bytes per final logit row puts resident storage at 917,600,256 bytes when D reaches 12,800. Allocating the next 13,312-row KV block exceeds 1 GiB by 7,436,288 bytes. The four complete banks and sixteen checkpoints would fit in 956,342,272 bytes after publication. The temporary copy is what prevents growth.

A shorter growth step can lose more than it saves. On both chips an isolated two-bank diagnostic set the budget **below the automatic minimum** at 48,676,864 bytes, 4,096 bytes short of fitting two old banks plus a 1,024-row replacement. The unchanged allocator retained A and B at 512 rows each. Reopening B at 529 rows and then A at 512 replayed 17 and zero rows. Requesting 768 rows for the replacement retained B at 529 but took A’s recurrent buffers, so the same revisits replayed zero and 512. Raising the original cap by 4,096 bytes had the same eviction effect. All 248,320 logit values matched bit for bit within each device. Measure both returns.

### Why preallocating the first prompt did not solve growth

A separate experiment reserved KV for a new bank’s known length when the budget could also hold two checkpoints and the last logit row. The table shows client milliseconds for exact returns to D after it reached 15,872 rows. The first two rows used five alternating sets of three fresh servers per chip, with three exact D returns per server. The last two used one set per chip as a counterexample. Only the first D was shorter, and its extension restored 8,192 rows before two exact returns.

| Chip | Initial D | Upstream | Withdrawn draft | Reserve new banks |
| --- | ---: | ---: | ---: | ---: |
| M2 Ultra | 15,872 | 2.402 | 2,060.012 | 2.413 |
| M4 Max | 15,872 | 2.121 | 1,140.284 | 2.108 |
| M2 Ultra | 8,192 | 2.331 | 2,049.438 | 2,046.806 |
| M4 Max | 8,192 | 2.089 | 1,139.377 | 1,136.631 |

The experiment restored all fixed-length prompts. After an extension it again replayed 3,072 rows on each exact D return. All 360 measured responses matched across builds by decoded output hash and finish reason. A separate CPU simulation interrupted publication at 512, 1,024, 8,192 and 15,360 rows. The reservation cleanup discarded the entire incomplete bank each time. The original draft retained all published rows. Both allocation changes were dropped.

## Separating prefill shape from restore errors

On Apple M4 Max with Qwen3.5-0.8B Q4_K_M, a 229-token chat (`seed=947`, `T=0.6`, `top_k=40`, `top_p=0.95`, 16 outputs, no draft model) produced different output hashes depending on the initial prefill boundary. The first mismatch also appeared at output cap 6. Greedy and top-1 agreed. M2 Ultra showed no output split for this prompt. Both the original and the first candidate reproduced their respective chip’s behavior in opposite arm orders.

| M4 Max path into the same request | Credited rows | Output SHA-256 prefix |
| --- | ---: | --- |
| Cold chat | 0 | `315ccb55` |
| Live prefix, before or after unrelated traffic | 197 | `236a5b1e` |
| Return to the first chat’s pre-scaffold anchor | 197 | `236a5b1e` |
| Live through the last assistant header | 225 | `315ccb55` |
| Exact replay | 229 | Same as the computation that saved it |

The live control reproduces the split without a bank restore. This isolates a dependency on prefill boundaries at the output level. It does not identify the first differing operator. Compare the same input slices with checkpointing disabled, resident in live buffers and restored after an unrelated request. Read back all valid KV rows, convolution history and recurrent state, compare full logits and teacher-force the same continuation. Hold the output cap fixed for sampling. A shorter cap can change speculation.

On the [standalone patch at `835f33a`](https://github.com/lunaroute/lunatic-local/pull/392/commits/835f33a604cb67657896b9c5d732931b1657a235), `metal_history_matches_split_prefill` compared a cache-off run at 197 + 28 + 4 prompt tokens to a live extension, reuse within the same bank and a bank restore after a different conversation. On M1, M2 Ultra and M4 Max, every populated K/V, convolution and recurrent byte matched at the prompt and after 17 teacher-forced steps. All 18 full logit rows matched bit for bit.

Changing only the cold partition to 225 + 4 changed all four kinds of state by row 225. The largest absolute logit difference was 0.375585 on M1 and M2 Ultra and 0.361052 on M4 Max. The first different sampled draw was the sixth on M4 Max. On M1 and M2 Ultra none changed. A token comparison alone would have missed the discrepancy on both chips. All three also passed the forced-eviction test.

The [GLM and GDNShift checks](inference-performance.md) explain why checking the first emitted token alone misses some state errors.

## Check the linked model before timing

**Reject the first two synchronized HTTP comparisons.** A release build from a Git archive reused a compiled model crate in a shared Cargo target directory. The first control contained the candidate-only assertion text `save fits without unpinned banks`. The second control and candidate had identical executable digests. Checking the archive and result checksums alone missed this. Neither run measures the effect of the cache change.

Use a separate, empty `CARGO_TARGET_DIR` and `CARGO_BUILD_BUILD_DIR` for each revision. Check the model source against the intended Git blob, verify both build logs compiled that crate and compare the linked executables. The patched binary at [835f33a](https://github.com/mattmireles/lunatic-local/commit/835f33a604cb67657896b9c5d732931b1657a235) also contains `room reserved for a new checkpoint`. Neither string belongs in the control. Keep the same measurement instrumentation on both builds.

The single-binary split experiment remains useful because the test varied the prefill cuts within one executable. On M1 and M2 Ultra, the [standalone patch](https://github.com/lunaroute/lunatic-local/pull/392) also passed forced eviction, interrupted extension, equal-cut state checks and 17 teacher-forced steps with the [Qwen3.5-0.8B checkpoint](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0), SHA-256 `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`. Neither machine changed a sampled draw under the 225 + 4 partition, although both had a maximum absolute logit difference of 0.375585.

### Isolated control for the original draft

**The corrected comparison does not support a performance claim.** On M4 Max, 7 client medians exceeded the [3% regression limit](../Plans/001-inference-throughput-and-latency-plan.md#success-criteria). The greedy chat retry took 32.490 → 34.838 ms end to end (+7.23%). End-to-end sampled chat return took 78.962 → 83.509 ms (+5.76%). No M1 or M2 Ultra client median exceeded that limit. On M2 Ultra the maximum server send gap increased 15.89%, from 42.627 to 49.401 ms.

- [Control bb7b9da](https://github.com/lunaroute/lunatic-local/commit/bb7b9dad412fb4887fa9b45853baa204cb2198bb) and [patch 835f33a](https://github.com/lunaroute/lunatic-local/pull/392/commits/835f33a604cb67657896b9c5d732931b1657a235) differ in one model file. Independent release builds produced CLI SHA-256 digests `ae0fa5f09d3be997ce36b2172240ea97589f19ebbb58112de55a15099860d396` and `b906592540606fdc72c066cae50ae3c8bf607a3625f425427da3c03a8cde5960`. Each recorded monotonic send times on the server.
- Five pairs per chip alternated build order. Each arm ran separate cold and history processes with matching warmups on macOS 27.3.1, Metal 4, 2,048-token context, one slot, one loopback client, prebuilt file sidecar and no draft or vision projector.
- 690 requests included buffered responses, SSE, immediate stops and 30 deliberate disconnects followed by recovery. All 345 pairs agreed on prefix reports. All 330 complete pairs agreed on output digests, counts and finish reasons. All 120 returns matched their buffered retries. Against natural cold, M1 and M2 Ultra each matched 90/90 and M4 Max matched 70/90. Both M4 builds reproduced the sampled chat split on every return and retry.
- Each text extension hit 512/529 rows. Chat A hit 173/205 and B hit 197/229. Exact retries hit the whole prompt. A used greedy decoding, B used the sampling settings above. All returns generated 16 tokens.

Times run from request send to the first nonempty generated SSE delta, in milliseconds. Brackets show the five-run range. Wins count pairs with a lower time on the patched build.

| Chip | Return | Control median [range] | Patch median [range] | Change (wins) |
| --- | --- | ---: | ---: | ---: |
| M1 | text-A | 72.539 [69.560–79.429] | 68.433 [67.758–77.791] | -5.661% (4/5) |
| M1 | text-B | 68.863 [67.931–71.793] | 67.806 [67.683–75.263] | -1.534% (4/5) |
| M1 | chat-A | 127.261 [125.468–130.617] | 124.242 [123.710–125.168] | -2.372% (5/5) |
| M1 | chat-B | 124.288 [123.204–133.310] | 126.524 [123.623–133.552] | +1.799% (2/5) |
| M2 Ultra | text-A | 35.697 [35.463–36.331] | 35.306 [35.158–36.154] | -1.095% (3/5) |
| M2 Ultra | text-B | 35.334 [35.292–35.589] | 35.204 [34.916–35.256] | -0.367% (5/5) |
| M2 Ultra | chat-A | 61.105 [60.993–61.595] | 61.083 [61.006–61.250] | -0.036% (2/5) |
| M2 Ultra | chat-B | 61.455 [61.171–61.540] | 61.657 [61.625–62.105] | +0.330% (0/5) |
| M4 Max | text-A | 18.569 [18.281–18.821] | 18.578 [18.374–19.339] | +0.047% (2/5) |
| M4 Max | text-B | 18.364 [18.145–18.425] | 18.333 [18.062–19.386] | -0.169% (3/5) |
| M4 Max | chat-A | 32.255 [31.172–32.513] | 31.452 [31.082–32.906] | -2.491% (3/5) |
| M4 Max | chat-B | 31.446 [31.172–32.796] | 31.902 [31.215–32.284] | +1.449% (3/5) |

The following inter-token gaps come from successful server sends. Each arm had 1,180 non-warmup gaps per chip. The RSS column gives the highest process peak in ten starts per arm.

| Chip | Control p95 / p99 / max, ms | Patch p95 / p99 / max, ms | Peak RSS in MiB |
| --- | ---: | ---: | ---: |
| M1 | 31.067 / 32.521 / 34.740 | 31.117 / 32.420 / 33.575 | 882.391 → 881.719 |
| M2 Ultra | 12.996 / 13.558 / 42.627 | 12.967 / 13.565 / 49.401 | 883.781 → 880.344 |
| M4 Max | 7.665 / 8.307 / 8.547 | 7.719 / 8.418 / 8.764 | 880.359 → 883.406 |

### Reusing recurrent buffers failed the client latency check

The [history patch](https://github.com/lunaroute/lunatic-local/pull/392) already reclaims discarded recurrent and convolution buffers at capacity. A separate experiment also reused them when new allocations would have fit. M1, M2 Ultra and M4 Max recovered the same handles after a conversation switch, with byte-identical state and 17 subsequent logit rows at both the 151-row prefill checkpoint and the 144-row decode checkpoint.

The timing control was the history patch, with its binary reproduced byte for byte in a fresh build. The trial changed only buffer selection. Repeating the five alternating pairs per chip above gave 690 more requests. All 330 complete response pairs and all 345 engine reports matched across builds.

| Chip | Lower retry residuals | Median paired change | Lower text-return residuals | Client medians over +3% |
| --- | ---: | ---: | ---: | ---: |
| M1 | 13/20 | −0.890 ms | 11/20 | 6 |
| M2 Ultra | 19/20 | −0.291 ms | 6/20 | 2 |
| M4 Max | 17/20 | −0.185 ms | 7/20 | 5 |

The residual subtracts elapsed time to the last server send from total client time. It includes setup, transport and teardown. M1 missed the exploratory threshold of 16 lower retry residuals out of 20. All three chips failed the client check. On M1, median sampled text return time rose from 137.817 to 147.521 ms. On M4 Max the sampled chat return rose from 79.099 to 84.087 ms. Keep the experiment separate. These timings cannot isolate allocator cost.

### A penalty can leave the draft behind

On a draft-loaded Qwen3.5 engine, a presence penalty sends generation through the target alone. For 17 emitted tokens, 16 enter the target cache before generation stops. None of those 16 enters the draft cache. A checkpoint that credits those rows on the next turn would skip the work needed to rebuild the draft.

The [Metal test in the earlier draft of PR #392](https://github.com/lunaroute/lunatic-local/pull/392/commits/edd9fe942d8db0f38f6b0d787b09cd13512a6cb5) opens the [4B Q4_K_M target](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523) with the [six-layer Q4_K_M draft](https://huggingface.co/Anbeeld/Qwen3.5-4B-DFlash-GGUF/tree/a79bafa7f383f8627f925250f547fe1ebbc43ff6). It uses a 2,048-token context, full draft vocabulary, in-memory sidecar, temperature 0.6, penalty 0.75 and seed 947. After switching to a different 160-token prompt, the original conversation restored 128 of 145 rows and recomputed 17.

M2 Ultra and M4 Max each matched a cache-disabled reference with the same cuts. Both matched all 3,563,520 draft KV bytes, 32,276,480 target-state bytes, 248,320 logits and the next 17 output tokens. This checks a single prompt with a full draft vocabulary. It does not establish latency or shortlist parity.

[PR #399](https://github.com/lunaroute/lunatic-local/pull/399) isolates the publication fix at `c3176f7`. On M1, M2 Ultra and M4 Max, `bb7b9da` credited 144 reusable rows against 128 injected. All three returned 128 under the fix, replayed the 17 tokens after an intervening 160-token conversation, and matched all bytes, logits and continuation tokens above. Use the earlier target and draft with a full vocabulary. Append [draft_penalty.rs](fixtures/draft_penalty.rs) in a disposable copy for the byte comparison. The public test uses the shorter `dflash_penalty_keeps_only_the_injected_prefix` case.

```sh
LUNATIC_SINGLE_BANK=0 LUNATIC_SIDECAR=memory LUNATIC_DFLASH_VOCAB=0 RUST_MIN_STACK=33554432 \
  cargo test --release --locked --features metal -p model --lib \
  qwen35_metal::metal_dflash_penalty_switch_restores_only_injected_rows -- --ignored --exact --test-threads=1
```

## CUDA Glimmer handoff

A scheduler probe cannot warm an all-sampled conversation. On an idle no-draft TP=1 server with multiple slots, [Glimmer](../../crates/cuda/src/glimmer.rs) must reserve pages, perform the real restore once, prefill the suffix and checkpoint even a cold prompt. Transfer the valid Global positions into pages and the live SWA window by logical position. The two rings differ in length. Preserve attention precision, image digests, draft compatibility and the caller’s seed. A joining peer must be able to decode alongside the first reply.

One linear Global history cannot promise hits across alternating conversations. A genuine paged wave bypasses that history. At 255, 256 and 257 tokens, test the partially filled page and the page needed to consume the first emitted token. A capacity refusal must leave active streams intact.

At [upstream `bb7b9da`](https://github.com/lunaroute/lunatic-local/blob/bb7b9dad412fb4887fa9b45853baa204cb2198bb/crates/serve/src/lib.rs#L440-L447) the CUDA graph supplies a zero reuse hint for Glimmer. An eligible lone sampled request can enter the [multi-slot path](https://github.com/lunaroute/lunatic-local/blob/bb7b9dad412fb4887fa9b45853baa204cb2198bb/crates/serve/src/lib.rs#L7051-L7060) and [start at zero](https://github.com/lunaroute/lunatic-local/blob/bb7b9dad412fb4887fa9b45853baa204cb2198bb/crates/cuda/src/glimmer.rs#L7307-L7334). A missed hit on that turn leaves the reuse target unmet. Check the next greedy turn separately for a lost checkpoint.

A host replay of a proposed precision-aware handoff rejected 32 of 384 strict extensions on arithmetic grounds. The decisive fact is whether a prior launch of at least 128 rows used MXFP8. Two launches of 64 rows or 127 followed by one can restore all 128 rows on the FP16 path. A 256-row checkpoint built as 64 + 64 + 128 with an MXFP8 final launch can still restore an earlier compatible 128-row checkpoint. A mode mismatch alone does not determine the restored count. This fixture simulates launch histories and does not establish kernel behavior or the frequency of misses.

Even row zero can change. In a 128-row attention launch, set Q, K and gate to zero. Put 33/32 in the first V row and zero elsewhere. For the first query the only unmasked value receives probability one. The MXFP8 scale maps 33/32 to 264, which rounds down to the nearest E4M3 value, 256. The gated outputs are 1/2 and 33/64 in BF16. The [arithmetic example](fixtures/glimmer_precision.py) finds different gated outputs for 120 of the 128 BF16 values from 1 inclusive to 2 exclusive. Run it with Python 3.9 or later. This establishes the precision problem at the attention boundary. Model-level latency and error still need GPU measurements.

The upper bound is the most recent otherwise usable checkpoint that ends before the first incompatible launch. A single wide 128-row launch gives no guarantee for its first 127 rows. Two 64-row launches may leave a compatible 128-row checkpoint. Record the actual launch cuts, precision, and SWA and Global backing. To test this, compare a 256-row greedy prefill with four 64-row extensions under identical flags. Request a sampled return after eviction pressure and compare each to its own cache-off control with identical cuts.

## CUDA slot and response accounting

In [the server](../../crates/serve/src/lib.rs), reserve free slots for the longest eligible strict extensions before assigning misses. Use queue order for ties. Keep snapshot recency across idle drains. For [Qwen3.5](../../crates/cuda/src/qwen35.rs) and [Qwen4 GGUF](../../crates/cuda/src/qwen4.rs), a seeded test must span both prefill and decode. A repeated random draw can escape a one-token test.

Only the row that actually performed the work knows the restored count. Publish its report before checking for an immediate stop. Test a miss and hit in both orders. An identical prompt is ineligible for strict chat restore. In-wave duplication and the Qwen4 HF multi-slot bypass get zero cross-request credit.

### Explicit zero seeds on CUDA host paths

[The server preserves the request seed](https://github.com/lunaroute/lunatic-local/blob/bb7b9dad412fb4887fa9b45853baa204cb2198bb/crates/serve/src/lib.rs#L26-L53). [The Qwen3.5 tensor-parallel text path](https://github.com/lunaroute/lunatic-local/blob/bb7b9dad412fb4887fa9b45853baa204cb2198bb/crates/cuda/src/engine.rs#L3936-L3957) can then pass zero to the host draw helper. With five equal logits, temperature 0.7, top-k 5 and top-p 1, upstream chose token zero on all 17 draws and the state stayed at zero. The model RNG maps zero to one and starts with token 1.

[PR #393](https://github.com/lunaroute/lunatic-local/pull/393) initializes a zero state at the draw, preserving the greedy path and request fields. A CPU comparison against the original helper matched every draw and resulting state for 32,770 nonzero starting states over 32 steps each. The [Linux job](https://github.com/mattmireles/lunatic-local/actions/runs/52971730792/job/164009180730) ran the new regression and existing rejection-sampling distribution test. This covers host code only.

### Measure slot selection before counting GPU hits

The [reservation fix in #391](https://github.com/lunaroute/lunatic-local/pull/391) delays assignment of misses until the engine has had a chance to reserve each available hit. A [host check](fixtures/check_slots.py) compared the original Rust planner functions and five hints with an [independent reference](fixtures/slots.rs) that sorts all eligible request and slot pairs. The hints come from CUDA Qwen3.5 and Qwen4 and the model crate’s Qwen3.5, Qwen4 and Inkling engines. The reference enforces strict extensions, a 16-row minimum and the candidate order used to break ties.

The matrix used three free slots and one busy slot. Each free slot started with one of six tags, including empty, 15 rows, 16 rows and conflicting 17-row extensions. All six free-list orders and all ordered waves of zero to three requests drawn from seven prompts gave **518,400 inputs**, including 1,296 empty waves. All 2,592,000 checks matched both the assignments and the remaining free list. Compared with the [original last-free policy](https://github.com/lunaroute/lunatic-local/blob/bb7b9dad412fb4887fa9b45853baa204cb2198bb/crates/serve/src/lib.rs#L124-L136), the patch assigned more eligible prefix rows in 73,812 waves, the same in 444,588 and fewer in zero.

Why does scanning the queue work here? Each slot holds one fixed tag. Its length is the same for every eligible request. In the sorted reference, the first request’s best match cannot be preceded by another pair for that slot or that request. Taking it first leaves the other pairs unchanged. Remove the pair and repeat. When a request misses, defer assigning its slot until every hit has been reserved.

These are counts before duplicate-prompt handling. A count of eligible rows establishes neither work skipped by the GPU nor the next turn’s cache retention. Check both on the actual server. This PR preserves the old order for misses and does not implement eviction by recency.

To reproduce, use a checkout of this notes branch with Git objects `bb7b9da` and `90966fc`, Python 3 and Rust with the 2021 edition. The script extracts the functions from Git and compiles a temporary binary. It uses simulated snapshot storage. Qwen3.5 and Inkling can truncate saved tags before a generation marker. A strict extension here is relative to the saved tag.

```sh
git fetch https://github.com/lunaroute/lunatic-local.git refs/pull/391/head
python3 README/Notes/fixtures/check_slots.py
```

### Distinguish reservation from retention

An idle queue rebuilds the free list. Even after warm requests reserve their slots, a sequence of unrelated single arrivals can overwrite slot zero on every drain. Using empty slots first helps until all of them hold snapshots. After 16 distinct one-shot prompts, E16, F16, E17, F17 had zero eligible rows under either policy. Choosing by the last successful save instead made both 16-row snapshots available. These are simulated reservations.

The replacement policy changes which conversations survive. The [host comparison](fixtures/slot_policies/run.sh) crosses slot placement with write order for both Qwen3.5 and Qwen4. The same 31,104 saturated histories produced 2,314 wins, 17,484 ties and 11,306 losses for least-recently-saved eviction against #391. Mean eligible rows fell from 66.21 to 54.66. When one long conversation was also frequent, the strict-extension comparison favored recency by 213.64 to 210.25 rows. On the same inputs both engines agreed. Measure the arrival mix and actual GPU work before changing the full-cache policy.

Run from the repository root with Python 3 and Rust. The fixture extracts the exact scheduler and hint functions, then verifies the generated source digest before comparing policies. It simulates publication and failure without loading a model.

```sh
git fetch https://github.com/mattmireles/lunatic-local.git ci/verify-qwen-reuse
bash README/Notes/fixtures/slot_policies/run.sh
```

## Related checks

- [Fast Weight Attention for Continual Learning](../Papers/fast-weight-attention-for-continual-learning.md), Appendices C.5 and C.7: distinguish a fresh sequence from a continuation. In the paper's shifted sliding update, the same matrix without the previous key and window tail is not the same checkpoint.
- [Marconi](../Papers/marconi-prefix-caching-for-the-era-of-hybrid-llms.md) and [replicated KV](../Papers/shared-kv-caching-for-replicated-27b-inference-correctness-failures-and-performance.md): verify that the retained recurrent checkpoint, convolution history and KV describe the same token boundary.
- [Rollback after cancellation](../Papers/aborted-but-not-forgotten-kv-cache-retention-breaks-rollback-consistency-in-language.md): inspect the next request, not just the request that was aborted.
- [Cached versus cold continuations](../Papers/same-request-different-answer-quantization-amplifies-cache-induced-divergence-in-llm.md): hold the quantization and execution path fixed when attributing differences to state reuse.
