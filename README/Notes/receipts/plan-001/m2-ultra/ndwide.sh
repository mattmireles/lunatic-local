#!/bin/bash
# decision dense projections, 64 against 128-token tile (scratch build, LUNATIC_ND_WIDE), 9,507-token state
cd <scratch dir>
B=<a scratch checkout with LUNATIC_ND_WIDE read by the decision dense pipe>/target/release/lunatic-local
M=<models dir>/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf
for run in 128 64 128 64; do
  if [ $run = 128 ]; then export LUNATIC_ND_WIDE=1; else unset LUNATIC_ND_WIDE; fi
  LUNATIC_BIN=$B ND_LAYOUTS=state_sees_no_questions ND_QS=8 ND_WARM=0 python3 nd_rows.py $M runs/nd-wide-$run.json 8192 7000 > /dev/null 2>&1
  python3 - runs/nd-wide-$run.json $run <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))[0]; print("tile", sys.argv[2], "Q8 latency", r.get('q8',{}).get('latency_s'), "first", r.get('first_request_s'), "correct", r.get('q8',{}).get('correct'))
PY
done
