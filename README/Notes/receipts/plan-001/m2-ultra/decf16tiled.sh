#!/bin/bash
# PR 465's copies on PR 460's tiled workspace (scratch/decf16-on-460, 42866e80) on the M2 Ultra:
# LUNATIC_DEC_F16=0 against 1, alternating pairs, answers compared
cd <scratch dir>
B=<a checkout of scratch/decf16-on-460 at 42866e80>/target/release/lunatic-local
M=<models dir>/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf
O=runs/decf16tiled; mkdir -p $O
for cell in "8192 7000 1,8" "32768 22000 8"; do set -- $cell
for rep in 1 2; do for arm in off on; do
  if [ $arm = on ]; then export LUNATIC_DEC_F16=1; else export LUNATIC_DEC_F16=0; fi
  LUNATIC_BIN=$B ND_LAYOUTS=state_sees_no_questions ND_QS=$3 ND_WARM=0 python3 nd_rows.py $M $O/ctx$1-$arm-$rep.json $1 $2 > /dev/null 2>&1
done; done; done
python3 - <<'PY'
import json
O='/Users/mm/GitHub/lunatic-local/tmp/m2-ultra/runs/decf16tiled/'
for ctx in ('8192','32768'):
    rows=[]
    for arm in ('off','on'):
        for rep in ('1','2'):
            r=json.load(open(f'{O}ctx{ctx}-{arm}-{rep}.json'))[0]; rows.append((arm,rep,r))
            q=r.get('q8') or r.get('q1')
            print(ctx, arm, rep, 'tokens', r['input_tokens'], 'Q1', r.get('q1',{}).get('median_s'), 'Q8', r.get('q8',{}).get('median_s'), (q or {}).get('correct'), 'after load', r['footprint_after_load_mb'], 'peak', r['footprint_peak_mb'], r['bin_sha'])
    for q in ('q1','q8'):
        if q in rows[0][2]:
            print(ctx, q, 'answers equal across the four runs:', all(r[2][q]['answers']==rows[0][2][q]['answers'] for r in rows))
PY
