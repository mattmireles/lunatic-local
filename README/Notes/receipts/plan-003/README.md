# Plan 003 experiment files

[Results and interpretation](../../bonsai-25-metal-benchmarks.md) · [Decision and optimization tests](../../../Plans/003-prism-bonsai-25-metal-plan.md)

The [M2 Ultra protocol](freeze.md) and [input hashes](evidence/freeze.sha) preceded timing. The [M4 Max](m4freeze.md) and [M5 Ultra](m5freeze.md) follow-ups used the same weights, token IDs and numerical limits. Each chip folder contains a summary, raw timing series, memory traces and executable hashes. The kernels are isolated experiments. No binary here is a Bonsai implementation in Lunatic.

## Inspect without a GPU

From this directory on Python 3.9+ run the following. The summaries use only the standard library. The shared [tensor directories](evidence/) include absolute byte offsets into the files, tensor shapes and GGML type numbers.

```sh
shasum -a 256 -c evidence/freeze.sha
for chip in m2-ultra m4-max m5-ultra; do
    (cd "$chip" && python3 -B ../check_validation.py &&
        python3 -B ../analysis.py | diff -u summary.json -) || exit 1
done
(cd m2-ultra && python3 -B ../compare.py)
```

- `b` in summaries and `p` in timing files mean Prism llama.cpp with Bonsai PTQ1_0. `q` means Lunatic with Qwen3.8-27B Q4_K_M. M5 `pq` uses that same Q4 file in Prism. M5 `kv8` changes only Prism Bonsai's K and V types to Q8_0.
- [Source pins and SHA-256](fetch.py), [Prism release and headers](prism/fetch_prism.sh), [input construction](inputs.py), [Prism runner](prism/series.cpp), [Lunatic runner](p003v2.patch) and [replay method](p003v2.md). The `split` field in a replay is the computed partition count. Actual split dispatch depends on graph construction. The primary M2 and M4 graphs used the fused path.
- `p.jsonl` holds load, each prefill chunk, stage and cumulative times, both greedy branches, token IDs and restoration checks. `q/chunks.jsonl` and `q/<positions>/{prefix,cached,replay}.json` are the corresponding Lunatic records. `q/probe_*.json` uses zero history. Use populated replays to make decisions. Each replay has four warmups and 32 timed rounds. Full replay must predict the same second token, while the stripped and projection-only schedules produce invalid outputs by design.
- `*-mem.csv.gz` contains [10 Hz samples](monitor.c). Wired, compressed and swap counters cover the entire host. Page size is 16 KiB. `phys`, `peak`, `rss` and `wired` use bytes. Summaries report GiB. Settled readings use the median of ten samples before the last two. See `*-buffers.txt` for selected Prism allocation lines. The M2 `cap/` series ran back-to-back with overlapping teardown. Use `settle/` for the repeated capacity probes with 12 s pauses. Both used 513 live positions.
- [Projection harness](kernels.py), [custom host](custom.mm) and [Prism host](prism/project.cpp). `kernels.jsonl` records normalized L2 error and per-repetition times in microseconds per dispatch. Each custom row has GPU and synchronized wall times. Prism has synchronous graph wall time only. Kernels use separate copies of the same real packed matrix, at least 256 MiB total per shape. They reuse an input. Whole-model timings have different cache locality and scheduling. In the summaries, `best` sums the fastest passing median per shape weighted by invocation count. `plus_fw` adds the shared transforms. Both use milliseconds. `proxy` adds the custom GPU estimate to the remaining Lunatic wall time. `alt_speedup` subtracts projection-only time from full replay to estimate the remainder instead. Neither proxy measures an integrated inference engine.
- Follow-ups are separate from the original screen. [controls.py](controls.py) permits a test-only split graph on pre-M5 chips. [controls.sh](controls.sh) runs `real4` (M2) and `split` (M2/M4) at 32K. [attention.sh](attention.sh) runs the M5 Q4 prefill attention switch in off/on/on/off order. [nax.sh](nax.sh) measures custom M5 projection prefill independently. [kv8.sh](kv8.sh) and [sameq.sh](sameq.sh) run M5 Prism controls. Logit comparisons cover two output positions per run, one at each branch start. The saved `control-logits.jsonl` includes hashes, cosine, top-1 and maximum absolute error. Divergence indices are zero-based and null means the 64 IDs matched.
- M4 NumPy emitted [warnings](m4-max/evidence/numpy-warnings.txt) in the FP64 matrix product. [A repeat](check_m4.sh) replaced BLAS with a direct contraction. All 69 relative errors matched the original series exactly. Only the first series contributes timing. [logits.py](logits.py) uses explicit elementwise products and sums.
- Large JSON records are whitespace-compacted. Only selected logs and hashes are retained. Regenerate large binary fixtures and logits in scratch. No checkpoint, compiled third-party runtime or model-derived binary is checked in.

## Reproduce on Apple Silicon

Use a dedicated Mac with the Metal compiler, Rust, uv and enough disk for both checkpoints (22.8 GB), a disposable build and Prism archives. The recorded runs used macOS 27.3.1 on M2/M4 and 27.3.0 on M5. Use the matching chip profile. M4 caps Lunatic at 131,072 allocated positions. Do not run the full Q4 allocation on a 36 GiB Mac. Watch pressure and swap, stop on sustained pressure and retain partial results. Expect hours of GPU time. The original M4 run used Python 3.9 with NumPy 2.0.2. The portable driver uses Python 3.12 and NumPy 2.6.0.

```sh
export REPO="$(git rev-parse --show-toplevel)"
scratch="$(mktemp -d)"
rsync -a --exclude=evidence/ --exclude=m2-ultra/ --exclude=m4-max/ --exclude=m5-ultra/ \
    "$REPO/README/Notes/receipts/plan-003/" "$scratch/"
cd "$scratch"
bash reproduce.sh m5   # m2, m4 or m5
```

[The driver](reproduce.sh) uses a disposable archive of Lunatic at `3e5b8c026172eddc9ee0441e02a4160de85da3f3`, builds the Metal test binaries, downloads and verifies the pinned input files, and serializes work with the GPU lock. The original runs compiled the Rust binaries on the M5 and copied them to the other Macs. The driver rebuilds locally and normalizes the delay between engines. New timings and binary hashes will vary. Do not apply the diagnostic patch to a production checkout.
