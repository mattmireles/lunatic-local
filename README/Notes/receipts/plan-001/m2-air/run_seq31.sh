#!/usr/bin/env bash
# PR 467 (paired decision attention) on the M2 Air: one build of pull/467/head, Nemotron-3.5-Decision-8B
# Q4_K_M, stock tile against LUNATIC_DECISION_PAIRED=1, alternating pairs; answers compared.
set -uo pipefail
lockf -t 7200 /tmp/qween-gpu.lock bash -c '
  export PYTHONUNBUFFERED=1; cd /Users/mattmireles/GitHub/lunatic-local; PORT=8109
  B=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m2-air-dflash-exact/tmp/bin-467/lunatic-local
  D8=tmp/models/decision8b/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf
  for arm in stock paired stock paired; do
    echo "$(date +%T) == $arm"
    if [ $arm = stock ]; then env -u LUNATIC_SIDECAR -u LUNATIC_DECISION_PAIRED $B serve $D8 --ctx 8192 --host 127.0.0.1 --port $PORT > tmp/m2air/seq31-$arm.serve.log 2>&1 &
    else env -u LUNATIC_SIDECAR LUNATIC_DECISION_PAIRED=1 $B serve $D8 --ctx 8192 --host 127.0.0.1 --port $PORT > tmp/m2air/seq31-$arm.serve.log 2>&1 &
    fi
    PID=$!
    for i in $(seq 1 900); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || { echo "server not ready"; tail -3 tmp/m2air/seq31-$arm.serve.log; break; }; sleep 0.2; done
    python3 tmp/decision_rows.py --port $PORT --layout default --tag $arm --pid $PID
    kill -TERM $PID; wait $PID 2>/dev/null; sleep 8
  done
  echo SEQ31_DONE'
