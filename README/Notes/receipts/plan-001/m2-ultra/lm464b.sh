#!/bin/bash
# PR 464 in the engine, correct binaries this time: 37,646-token first token on Qwen3.5-4B, stock against branch, alternating
cd <scratch dir>
S=<a checkout of upstream 41130dbe with the scratch ablation hook>/target/release/lunatic-local
B=<a checkout of PR 464 at 8a7f231d>/target/release/lunatic-local
M=<models dir>/Qwen3.5-4B-Q4_K_M.gguf
O=runs/lm464b; mkdir -p $O
for rep in 1 2; do for arm in stock branch; do
  bin=$S; [ $arm = branch ] && bin=$B
  LUNATIC_BIN=$bin python3 lm_rows.py $M $O/$arm-$rep.json 262144 32768 > $O/$arm-$rep.out 2>&1
done; done
python3 - <<'PY'
import json
O='/Users/mm/GitHub/lunatic-local/tmp/m2-ultra/runs/lm464b/'
for arm in ('stock','branch'):
    for rep in ('1','2'):
        d=json.load(open(f'{O}{arm}-{rep}.json')); x=d['cells'][0]
        print(arm, rep, 'cold ttft', x['cold']['ttft_s'], 'found', x['cold']['found'], 'peak', d['footprint_peak_mb'])
PY
