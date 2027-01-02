#!/bin/bash
# M2 Ultra decision roofline: 8K state, stock and paired, one request per arm. ND_ABLATE drops one class.
set -u
cd /Users/mm/GitHub/lunatic-local/tmp/m2-ultra
B=runs/ablate/lunatic-local-fb5fef4f-ndablate
M=/Users/mm/GitHub/lunatic-local/tmp/models/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf
for variant in stock paired; do
  for arm in full attn mm quant other; do
    if [ $variant = paired ]; then export LUNATIC_DECISION_PAIRED=1; else unset LUNATIC_DECISION_PAIRED; fi
    if [ $arm = full ]; then unset ND_ABLATE; else export ND_ABLATE=$arm; fi
    O=runs/ablate/8k/$variant-$arm.json
    mkdir -p runs/ablate/8k
    LUNATIC_BIN=$B ND_LAYOUTS=default ND_QS=1 REPS=1 ND_WARM=0 python3 nd_rows.py $M $O 10240 5818 > runs/ablate/8k/$variant-$arm.log 2>&1
    echo "done 8k $variant $arm exit $?"
  done
  # work of one request (same state); first line is one request, the file holds two identical requests
  if [ $variant = paired ]; then export LUNATIC_DECISION_PAIRED=1; else unset LUNATIC_DECISION_PAIRED; fi
  unset ND_ABLATE
  LUNATIC_BIN=$B ND_LAYOUTS=default ND_QS=1 REPS=1 ND_WARM=0 ND_WORK=runs/ablate/8k/$variant-work.jsonl \
    python3 nd_rows.py $M runs/ablate/8k/$variant-work.json 10240 5818 > runs/ablate/8k/$variant-work.log 2>&1
  echo "done 8k $variant work exit $?"
done
