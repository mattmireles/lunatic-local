#!/bin/bash
# PR 465 forced pair on one build: LUNATIC_DEC_F16=1 against 0, 31,528-token state, shared layout, Q8 only
cd <scratch dir>
B=<a checkout of PR 465 at 9f104268>/target/release/lunatic-local
M=<models dir>/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf
O=runs/dec465-31k; mkdir -p $O
for rep in 1 2; do for arm in 1 0; do
  LUNATIC_DEC_F16=$arm LUNATIC_BIN=$B ND_LAYOUTS=state_sees_no_questions ND_QS=8 ND_WARM=0 python3 nd_rows.py $M $O/f16-$arm-$rep.json 32768 22000 > /dev/null 2>&1
done; done
python3 - <<'PY'
import json
O='/Users/mm/GitHub/lunatic-local/tmp/m2-ultra/runs/dec465-31k/'
for arm in ('1','0'):
    for rep in ('1','2'):
        r=json.load(open(f'{O}f16-{arm}-{rep}.json'))[0]
        print('F16',arm,'rep',rep,'tokens',r['input_tokens'],'Q1',r['q1']['median_s'],'Q8',r['q8']['median_s'],r['q8']['correct'],'after load',r['footprint_after_load_mb'],'peak',r['footprint_peak_mb'])
a=[json.load(open(f'{O}f16-{a}-{r}.json'))[0] for a in ('1','0') for r in ('1','2')]
for q in ('q1','q8'):
    print(q, 'answers equal across all four runs:', all(x[q]['answers']==a[0][q]['answers'] for x in a))
PY
