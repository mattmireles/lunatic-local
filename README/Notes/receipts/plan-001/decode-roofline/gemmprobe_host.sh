#!/bin/bash
# Plan 001: rate of the Qwen3.5-4B dense prefill matrix multiplies through the trunk pipe,
# quantized weights (dequantize per tile) against plain F16 weights (direct matmul path),
# drained, on one Apple Silicon host (Botnet dev-run, pinned, isolated).
set -uo pipefail
OUT="$DEV_RUN_OUT"
cp "$DEV_RUN_INPUTS"/* .
chmod +x pf_gemm_probe
export LUNATIC_SIDECAR=memory
{
  sysctl -n machdep.cpu.brand_string
  sw_vers
  echo "mem_bytes $(sysctl -n hw.memsize)"
  echo "gpu_cores $(system_profiler SPDisplaysDataType 2>/dev/null | grep -E 'Total Number of Cores' | head -1)"
} > "$OUT/host.txt" 2>&1
: > "$OUT/progress.txt"
for rep in 1 2; do
  for mode in quant f16; do
    for bn in 64 128; do
      if [ "$mode" = f16 ]; then export PROBE_F16=1; else unset PROBE_F16; fi
      ./pf_gemm_probe Qwen3.5-4B-Q4_K_M.gguf 512 $bn > "$OUT/$mode-bn$bn-r$rep.txt" 2>&1
      echo "done $mode bn$bn rep $rep exit $?" >> "$OUT/progress.txt"
    done
  done
done
echo gemmprobe-complete >> "$OUT/progress.txt"
