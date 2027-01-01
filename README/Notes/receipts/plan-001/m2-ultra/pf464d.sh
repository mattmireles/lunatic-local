#!/bin/bash
# PR 464 head 69147f59 against stock 42d14e94 on the M2 Ultra, in the engine and the server, alternating
cd <scratch dir>
S=<a checkout of upstream 42d14e94>/target/release
B=<a checkout of PR 464 at 69147f59>/target/release
M=<models dir>/Qwen3.5-4B-Q4_K_M.gguf
export LUNATIC_SIDECAR=memory LUNATIC_NO_BURST=1
for rep in 1 2; do for arm in stock branch; do
  d=$S; [ $arm = branch ] && d=$B
  for pp in 4096 16384; do
    g=$($d/perf_graph --model $M --pp $pp --n-gen 0 2>&1 | grep -o 'gpu [0-9.]* ms' | grep -o '[0-9.]*' | sort -n | head -1)
    echo "pp$pp $arm best_gpu_ms $g"
  done
done; done
O=runs/lm464c; mkdir -p $O
for rep in 1 2; do for arm in stock branch; do
  bin=$S/lunatic-local; [ $arm = branch ] && bin=$B/lunatic-local
  LUNATIC_BIN=$bin python3 lm_rows.py $M $O/$arm-$rep.json 262144 32768 > $O/$arm-$rep.out 2>&1
done; done
python3 - <<'PY'
import json
O='/Users/mm/GitHub/lunatic-local/tmp/m2-ultra/runs/lm464c/'
for arm in ('stock','branch'):
    for rep in ('1','2'):
        d=json.load(open(f'{O}{arm}-{rep}.json')); x=d['cells'][0]
        print(arm, rep, 'first token', x['cold']['ttft_s'], 's; fact found', x['cold']['found'], '; build', d['bin_sha'])
PY
