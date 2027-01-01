#!/bin/bash
# PR 465 (default on the M2 Ultra) against forced off: 9,507-token state, shared layout, Q1 and Q8, alternating
cd <scratch dir>
B=<a checkout of PR 465 at bfa44c73>/target/release/lunatic-local
M=<models dir>/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf
O=runs/dec465d; mkdir -p $O
for rep in 1 2; do for arm in default off; do
  if [ $arm = off ]; then export LUNATIC_DEC_F16=0; else unset LUNATIC_DEC_F16; fi
  LUNATIC_BIN=$B ND_LAYOUTS=state_sees_no_questions ND_QS=1,8 ND_WARM=0 python3 nd_rows.py $M $O/$arm-$rep.json 8192 7000 > /dev/null 2>&1
done; done
python3 - <<'PY'
import json
O='/Users/mm/GitHub/lunatic-local/tmp/m2-ultra/runs/dec465d/'
rows=[]
for arm in ('default','off'):
    for rep in ('1','2'):
        r=json.load(open(f'{O}{arm}-{rep}.json'))[0]; rows.append(r)
        print(arm, rep, 'tokens', r['input_tokens'], 'Q1', r['q1']['median_s'], 'Q8', r['q8']['median_s'], r['q8']['correct'], 'after load', r['footprint_after_load_mb'], 'peak', r['footprint_peak_mb'], 'bin', r['bin_sha'])
for q in ('q1','q8'):
    print(q, 'answers equal across the four runs:', all(x[q]['answers']==rows[0][q]['answers'] for x in rows))
PY
