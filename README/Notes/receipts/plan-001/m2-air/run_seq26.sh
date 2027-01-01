#!/usr/bin/env bash
# Greedy parity through the server, old build against the seeded-determinism fix: six prompts,
# greedy without and with thinking (and the seeded rows for the record).
set -uo pipefail
lockf -t 7200 /tmp/qween-gpu.lock bash -c '
  export PYTHONUNBUFFERED=1; cd /Users/mattmireles/GitHub/lunatic-local; PORT=8109; Q4=tmp/models/Qwen3.5-4B-Q4_K_M.gguf
  W=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m2-air-dflash-exact/tmp
  for build in old new old new; do
    if [ $build = old ]; then BIN=$W/bin-attn/lunatic-local; else BIN=$W/bin-fix/lunatic-local; fi
    echo "$(date +%T) == $build"
    env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST LUNATIC_ATTN_STAGE=0 $BIN serve $Q4 --ctx 8192 --host 127.0.0.1 --port $PORT --no-draft > /dev/null 2>&1 &
    PID=$!
    for i in $(seq 1 900); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
    python3 tmp/attn_parity.py --port $PORT --tag $build
    kill -TERM $PID; wait $PID 2>/dev/null
  done
  echo SEQ26_DONE'
