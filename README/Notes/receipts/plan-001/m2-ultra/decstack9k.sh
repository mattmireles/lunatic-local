#!/bin/bash
# paired-head attention opt-in against stock (one build): 9,507-token state, shared layout, Q1 and Q8, alternating
cd <scratch dir>
B=<a scratch checkout of PR 465 a26a8db5 with PR 467 05c64608 cherry-picked>/target/release/lunatic-local
M=<models dir>/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf
O=runs/decstack9k; mkdir -p $O
for rep in 1 2; do for arm in copies paired; do
  if [ $arm = paired ]; then export LUNATIC_DECISION_PAIRED=1; else unset LUNATIC_DECISION_PAIRED; fi
  LUNATIC_BIN=$B ND_LAYOUTS=state_sees_no_questions ND_QS=1,8 ND_WARM=0 python3 nd_rows.py $M $O/$arm-$rep.json 8192 7000 > /dev/null 2>&1
done; done
python3 - <<'PY'
import json
O='/Users/mm/GitHub/lunatic-local/tmp/m2-ultra/runs/decstack9k/'
rows=[]
for arm in ('copies','paired'):
    for rep in ('1','2'):
        r=json.load(open(f'{O}{arm}-{rep}.json'))[0]; rows.append(r)
        print(arm, rep, 'tokens', r['input_tokens'], 'Q1', r['q1']['median_s'], 'Q8', r['q8']['median_s'], r['q8']['correct'], 'after load', r['footprint_after_load_mb'], 'peak', r['footprint_peak_mb'], 'bin', r['bin_sha'])
for q in ('q1','q8'):
    print(q, 'answers equal across the four runs:', all(x[q]['answers']==rows[0][q]['answers'] for x in rows))
PY
