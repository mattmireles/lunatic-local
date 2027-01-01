#!/bin/bash
# Decision stack on the M2 Ultra (PR 465 copies + PR 467 paired tile, scratch build):
# a 31,528-token state, eight questions, shared layout, paired attention off against on, alternating
cd <scratch dir>
B=<a scratch checkout of PR 465 a26a8db5 with PR 467 05c64608 cherry-picked>/target/release/lunatic-local
M=<models dir>/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf
O=runs/decstack31k; mkdir -p $O
for rep in 1 2; do for arm in off on; do
  if [ $arm = on ]; then export LUNATIC_DECISION_PAIRED=1; else unset LUNATIC_DECISION_PAIRED; fi
  LUNATIC_BIN=$B ND_LAYOUTS=state_sees_no_questions ND_QS=8 ND_WARM=0 python3 nd_rows.py $M $O/$arm-$rep.json 32768 22000 > /dev/null 2>&1
done; done
python3 - <<'PY'
import json
O='/Users/mm/GitHub/lunatic-local/tmp/m2-ultra/runs/decstack31k/'
rows=[]
for arm in ('off','on'):
    for rep in ('1','2'):
        r=json.load(open(f'{O}{arm}-{rep}.json'))[0]; rows.append(r)
        print(arm, rep, 'tokens', r['input_tokens'], 'first', r['first_request_s'], 'Q8', r['q8']['median_s'], r['q8']['correct'], 'after load', r['footprint_after_load_mb'], 'peak', r['footprint_peak_mb'], 'bin', r['bin_sha'])
print('answers equal across the four runs:', all(x['q8']['answers']==rows[0]['q8']['answers'] for x in rows))
PY
