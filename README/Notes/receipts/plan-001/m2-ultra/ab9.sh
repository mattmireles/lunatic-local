#!/bin/bash
# paired A/B on the 9B and 4B only (the 0.8B token flips between two GPU states on this Mac)
A=$1; B=$2; OUT=$3; N=${4:-8}
mkdir -p $OUT; export LUNATIC_SIDECAR=memory LUNATIC_NO_BURST=1
M=../../../../../tmp/models
for m in 9B 4B; do : > $OUT/ab-$m.txt
  for i in $(seq 1 $N); do for v in A B; do
    bin=$A; [ $v = B ] && bin=$B
    g=$("$bin" --model $M/Qwen3.5-$m-Q4_K_M.gguf 2>&1 | grep -o 'full (gpu): [0-9.]* ms' | sed -E 's/[^0-9.].*([0-9]+\.[0-9]+).*/\1/')
    echo "pair $i $v $g" >> $OUT/ab-$m.txt
  done; done
done
for m in 9B 4B; do
  $A --model $M/Qwen3.5-$m-Q4_K_M.gguf --pp 512 --n-gen 48 > $OUT/pp-A-$m.txt 2>&1
  $B --model $M/Qwen3.5-$m-Q4_K_M.gguf --pp 512 --n-gen 48 > $OUT/pp-B-$m.txt 2>&1
done
