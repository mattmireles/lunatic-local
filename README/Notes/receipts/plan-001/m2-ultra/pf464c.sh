#!/bin/bash
# PR 464 head 69147f59 (diagonal-tile rescale) against stock 42d14e94 on the M2 Ultra: drained cells, alternating
S=<a checkout of upstream 42d14e94>/target/release/attn_pf_probe
B=<a checkout of PR 464 at 69147f59>/target/release/attn_pf_probe
for shape in "74912 512" "35550 512" "16384 512"; do for rep in 1 2 3; do for arm in stock branch; do
  bin=$S; [ $arm = branch ] && bin=$B
  echo "$shape $arm $($bin $shape 16 4 256 3 2>&1 | tail -1 | grep -o '[0-9]* us per layer for all heads, [0-9.]* TFLOPS')"
done; done; done
