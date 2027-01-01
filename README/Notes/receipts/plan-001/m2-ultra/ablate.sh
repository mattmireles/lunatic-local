#!/bin/bash
# engine cost of one pass of the dense prefill attention: plain, attention twice (dup:2), attention dropped (drop:2)
cd ~/.borg/worktrees.noindex/lunatic-local/m2-ultra-herbs
M=<models dir>/Qwen3.5-4B-Q4_K_M.gguf
PP=${1:-4096}
export LUNATIC_SIDECAR=memory LUNATIC_NO_BURST=1
for rep in 1 2; do for mode in plain dup:2 drop:2 dup:2 plain drop:2; do
  if [ $mode = plain ]; then unset LUNATIC_PF_ABLATE; else export LUNATIC_PF_ABLATE=$mode; fi
  g=$(./target/release/perf_graph --model $M --pp $PP --n-gen 0 2>&1 | grep -o 'gpu [0-9.]* ms' | grep -o '[0-9.]*' | sort -n | head -1)
  echo "pp$PP $mode best_gpu_ms $g"
done; done
