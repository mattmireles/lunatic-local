#!/usr/bin/env bash
# The seeded-thinking replies that differed, each as the only request of a fresh server:
# plain against staged, PR 462 binary, no cache restore before the reply.
set -uo pipefail
lockf -t 7200 /tmp/qween-gpu.lock bash -c '
  export PYTHONUNBUFFERED=1; cd /Users/mattmireles/GitHub/lunatic-local; PORT=8109; Q4=tmp/models/Qwen3.5-4B-Q4_K_M.gguf
  B=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m2-air-dflash-exact/tmp/bin-attn/lunatic-local
  for run in 1 2; do
    for idx in 2 3 4; do
      for stage in 0 4; do
        env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST LUNATIC_ATTN_STAGE=$stage $B serve $Q4 --ctx 8192 --host 127.0.0.1 --port $PORT --no-draft > /dev/null 2>&1 &
        PID=$!
        for i in $(seq 1 900); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
        python3 tmp/attn_single.py --port $PORT --tag "run$run-stage$stage" --index $idx --mode seeded-think
        kill -TERM $PID; wait $PID 2>/dev/null
      done
    done
  done
  echo "$(date +%T) == prompt 2 seeded-thinking with BurstEdit off (LUNATIC_NO_BURST=1), plain and staged, two runs each"
  for run in 1 2; do
    for stage in 0 4; do
      env -u LUNATIC_SIDECAR LUNATIC_NO_BURST=1 LUNATIC_ATTN_STAGE=$stage $B serve $Q4 --ctx 8192 --host 127.0.0.1 --port $PORT --no-draft > /dev/null 2>&1 &
      PID=$!
      for i in $(seq 1 900); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
      python3 tmp/attn_single.py --port $PORT --tag "noburst-run$run-stage$stage" --index 2 --mode seeded-think
      kill -TERM $PID; wait $PID 2>/dev/null
    done
  done
  echo SEQ18_DONE'
