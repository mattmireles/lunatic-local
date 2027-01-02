#!/bin/bash
# rate of the trunk matrix multiplies through the stock prefill pipe, quantized against 16-bit weights
cd <a checkout with perf_graph, pf_gemm_probe and lunatic-local built in target/release>
M=<models dir>
export LUNATIC_SIDECAR=memory
for m in 4B 9B; do for n in 512 4096; do
  echo "== $m $n tokens: quantized | 16-bit copies"
  ./target/release/pf_gemm_probe $M/Qwen3.5-$m-Q4_K_M.gguf $n 2>&1 | grep -v '^Apple' | cut -c1-140
  PROBE_F16=1 ./target/release/pf_gemm_probe $M/Qwen3.5-$m-Q4_K_M.gguf $n 2>&1 | grep -v '^Apple' | cut -c1-140
done; done
