#!/bin/bash
# PR 445 default on the M2 Ultra against forced off: perf_graph prefill GPU time, alternating
cd <a checkout of PR 465 at bfa44c73>
M=<models dir>
export LUNATIC_SIDECAR=memory LUNATIC_NO_BURST=1
for m in 4B 9B; do for rep in 1 2; do for arm in default off; do
  if [ $arm = off ]; then export LUNATIC_PF_F16=0; else unset LUNATIC_PF_F16; fi
  g=$(./target/release/perf_graph --model $M/Qwen3.5-$m-Q4_K_M.gguf --pp 4096 --n-gen 48 2>&1 | tee /tmp/pf445-$m-$arm-$rep.txt | grep -o 'gpu [0-9.]* ms' | grep -o '[0-9.]*' | sort -n | head -1)
  echo "$m $arm gpu_ms $g"
done; done; done
for m in 4B 9B; do for rep in 1 2; do
  a=$(grep -A8 "greedy verify" /tmp/pf445-$m-default-$rep.txt | grep -v "pp4096\|gpu\|wall" | md5); b=$(grep -A8 "greedy verify" /tmp/pf445-$m-off-$rep.txt | grep -v "pp4096\|gpu\|wall" | md5)
  [ "$a" = "$b" ] && echo "$m rep $rep greedy text IDENTICAL" || echo "$m rep $rep greedy text DIFFERS"
done; done
