#!/bin/bash
# Plan 001 M2 Ultra lane: stock decode breakdown. Run under:
#   lockf -t 7200 /tmp/qween-gpu.lock ~/GitHub/Borg/scripts/heavy.sh --quiet bash tmp/m2-ultra/baseline.sh <tag> <bin-dir>
# Inputs: tmp/models/Qwen3.5-{0.8B,4B}-Q4_K_M.gguf (Plan 001 artifacts).
set -uo pipefail
TAG="${1:-base}"
BIN="${2:-$HOME/.borg/worktrees.noindex/lunatic-local/m2-ultra-herbs/target/release}"
ROOT=.
M=$ROOT/tmp/models
R=$ROOT/tmp/m2-ultra/receipts/roofline
OUT=$ROOT/tmp/m2-ultra/runs/$TAG
mkdir -p "$OUT"
export LUNATIC_SIDECAR=memory LUNATIC_NO_BURST=1
export PERF_BREAKDOWN_ROUNDS="${PERF_BREAKDOWN_ROUNDS:-5}" PERF_BREAKDOWN_TOKENS="${PERF_BREAKDOWN_TOKENS:-4}"
{
  date
  sysctl -n machdep.cpu.brand_string
  sw_vers | tr '\n' ' '; echo
  "$BIN/perf_graph" --help 2>&1 | head -1
  echo "gpu cores $(system_profiler SPDisplaysDataType 2>/dev/null | grep -E 'Total Number of Cores' | sed 's/^ *//')"
} > "$OUT/host.txt"
for cfg in "4 256 4096" "1 256 8192" "2 256 8192" "2 256 4096"; do
  echo "memstream $cfg: $($R/memstream $cfg 2>&1 | tail -2 | tr '\n' ' ')" | tee -a "$OUT/memstream.txt"
done
for m in 0.8B 4B; do
  "$BIN/perf_graph" --model "$M/Qwen3.5-$m-Q4_K_M.gguf" > "$OUT/default-$m.txt" 2>&1
  "$BIN/perf_graph" --model "$M/Qwen3.5-$m-Q4_K_M.gguf" --breakdown "$OUT/breakdown-$m.json" > "$OUT/breakdown-$m.txt" 2>&1
  tail -n 30 "$OUT/breakdown-$m.txt" | grep -v '^$' | head -40
done
