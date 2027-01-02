#!/bin/bash
# prefill A/B of the token tile with one perf_graph build: LUNATIC_PF_TRUNK_BN=64 (stock tile) against the default
B=<a checkout>/target/release/perf_graph
M=<models dir>
OUT=${OUT:-<scratch dir>/runs/pfab2}
mkdir -p $OUT; export LUNATIC_SIDECAR=memory
for m in ${MODELS:-4B 9B}; do for n in ${LENS:-512 4096 16384}; do for i in $(seq 1 ${PAIRS:-3}); do for bn in 64 128; do
  LUNATIC_PF_TRUNK_BN=$bn $B --model $M/Qwen3.5-$m-Q4_K_M.gguf --pp $n > $OUT/pp-$m-$n-bn$bn-r$i.txt 2>&1
  echo "$m $n bn=$bn r$i $(grep -E "^pp[0-9]+ avg" $OUT/pp-$m-$n-bn$bn-r$i.txt | grep -o 'gpu [0-9.]* tok/s')" >> $OUT/rows.txt
done; done; done; done
echo done >> $OUT/rows.txt
