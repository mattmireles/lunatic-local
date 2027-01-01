#!/bin/bash
# PR 467 rebased head 3f1998a2 (same binary; the env switch picks the arm). 28,197-token state (target 20800), Q1 and Q8, alternating, two reps.
set -u
cd /Users/mm/GitHub/lunatic-local/tmp/m2-ultra
B=/Users/mm/.borg/worktrees.noindex/lunatic-local/m2-ultra-paired/target/release/lunatic-local
M=/Users/mm/GitHub/lunatic-local/tmp/models/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf
O=runs/pair3f/28k; mkdir -p $O
cp "$B" runs/pair3f/lunatic-local-3f1998a2
B=runs/pair3f/lunatic-local-3f1998a2
for rep in 1 2; do for arm in stock paired; do
  if [ $arm = paired ]; then export LUNATIC_DECISION_PAIRED=1; else unset LUNATIC_DECISION_PAIRED; fi
  LUNATIC_BIN=$B ND_LAYOUTS=state_sees_no_questions ND_QS=1,8 ND_WARM=0 python3 nd_rows.py $M $O/$arm-$rep.json 32768 20800 > $O/$arm-$rep.log 2>&1
  echo "done $arm $rep exit $?"
done; done
