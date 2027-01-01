#!/bin/bash
# PR 445 memory on the M2 Ultra: Qwen3.5-4B served at 32,768 context, default against forced off, footprint after load and peak
cd <scratch dir>
B=<a checkout of PR 465 at bfa44c73>/target/release/lunatic-local
M=<models dir>/Qwen3.5-4B-Q4_K_M.gguf
O=runs/pf445mem; mkdir -p $O
for rep in 1 2; do for arm in default off; do
  if [ $arm = off ]; then export LUNATIC_PF_F16=0; else unset LUNATIC_PF_F16; fi
  LUNATIC_BIN=$B python3 lm_rows.py $M $O/$arm-$rep.json 32768 4097 > $O/$arm-$rep.out 2>&1
done; done
python3 - <<'PY'
import json
O='/Users/mm/GitHub/lunatic-local/tmp/m2-ultra/runs/pf445mem/'
for arm in ('default','off'):
    for rep in ('1','2'):
        d=json.load(open(f'{O}{arm}-{rep}.json')); x=d['cells'][0]
        print(arm, rep, 'after load', d['footprint_after_load_mb'], 'peak', d['footprint_peak_mb'], 'cold ttft', x['cold']['ttft_s'], 'bin', d['bin_sha'])
PY
