#!/bin/bash
# Plan 001: whole-pass prefill of Qwen3.5-4B Q4_K_M, stock trunk multiplies against 16-bit copies
# of the Q4_K and Q6_K tensors (LUNATIC_PF_F16=64, bit-identical products), on one Apple Silicon
# host (Botnet dev-run, pinned, isolated). The 16-bit arm dequantizes on the host at load (slow).
set -uo pipefail
OUT="$DEV_RUN_OUT"
cp "$DEV_RUN_INPUTS"/* .
chmod +x perf_graph-f16
export LUNATIC_SIDECAR=memory LUNATIC_NO_BURST=1
{
  sysctl -n machdep.cpu.brand_string
  sw_vers
  echo "mem_bytes $(sysctl -n hw.memsize)"
  echo "gpu_cores $(system_profiler SPDisplaysDataType 2>/dev/null | grep -E 'Total Number of Cores' | head -1)"
} > "$OUT/host.txt" 2>&1
: > "$OUT/progress.txt"
for rep in 1 2; do
  for arm in stock f16; do
    for pp in 512 4096; do
      if [ "$arm" = f16 ]; then export LUNATIC_PF_F16=64; else unset LUNATIC_PF_F16; fi
      s=$(date +%s)
      ./perf_graph-f16 --model Qwen3.5-4B-Q4_K_M.gguf --pp $pp > "$OUT/$arm-pp$pp-r$rep.txt" 2>&1
      echo "done $arm pp$pp rep $rep exit $? in $(( $(date +%s) - s )) s" >> "$OUT/progress.txt"
    done
  done
done
echo pf16-complete >> "$OUT/progress.txt"
