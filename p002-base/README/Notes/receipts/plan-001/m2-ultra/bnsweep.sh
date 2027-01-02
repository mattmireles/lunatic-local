#!/bin/bash
# trunk multiply time by token-tile width (64xBN) on this GPU, quantized weights, drained
cd <a checkout with perf_graph, pf_gemm_probe and lunatic-local built in target/release>
M=<models dir>
export LUNATIC_SIDECAR=memory
for m in 4B 9B; do for n in 512 4096; do for bn in 64 128 256; do
  ./target/release/pf_gemm_probe $M/Qwen3.5-$m-Q4_K_M.gguf $n $bn 2>&1 | grep "quantized weights" | sed -E "s/ blk.0./ $m pp$n bn=$bn /; s/ tokens, tile 64x[0-9]+, quantized weights//" | awk '{printf "%s %s x k %s: %s us per dispatch, %s TFLOPS\n", $1,$5,$7,$9,$12}' | sed 's/rows //'
done; done; done
