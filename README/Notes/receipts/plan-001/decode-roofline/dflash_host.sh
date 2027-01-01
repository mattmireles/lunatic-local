#!/bin/bash
# Plan 001: the DFlash drafter against plain decode of Qwen3.5-4B Q4_K_M on one Apple Silicon host
# (Botnet dev-run, pinned, isolated). Inputs (R2 model-artifacts): perf_graph-arms (stock Lunatic
# perf_graph), Qwen3.5-4B-Q4_K_M.gguf and its qwen35-4b-dflash-Q4_K_M.gguf drafter.
set -uo pipefail
OUT="$DEV_RUN_OUT"
cp "$DEV_RUN_INPUTS"/* .
chmod +x perf_graph-arms
export LUNATIC_SIDECAR=memory
{
  sysctl -n machdep.cpu.brand_string
  sw_vers
  echo "mem_bytes $(sysctl -n hw.memsize)"
  echo "gpu_cores $(system_profiler SPDisplaysDataType 2>/dev/null | grep -E 'Total Number of Cores' | head -1)"
} > "$OUT/host.txt" 2>&1
: > "$OUT/progress.txt"
for rep in 1 2 3; do
  for arm in plain dflash; do
    if [ "$arm" = plain ]; then
      LUNATIC_NO_BURST=1 ./perf_graph-arms --model Qwen3.5-4B-Q4_K_M.gguf --n-gen 256 > "$OUT/$arm-r$rep.txt" 2>&1
    else
      ./perf_graph-arms --model Qwen3.5-4B-Q4_K_M.gguf --dflash qwen35-4b-dflash-Q4_K_M.gguf --n-gen 256 > "$OUT/$arm-r$rep.txt" 2>&1
    fi
    echo "done $arm rep $rep exit $?" >> "$OUT/progress.txt"
  done
done
echo dflash-complete >> "$OUT/progress.txt"
