#!/usr/bin/env bash
# The seeded-determinism fix through the server: prompt 4 seeded with thinking on eight fresh
# servers (one build), then seeded decode rates, old build against new, chat and a repetitive document.
set -uo pipefail
lockf -t 7200 /tmp/qween-gpu.lock bash -c '
  export PYTHONUNBUFFERED=1; cd /Users/mattmireles/GitHub/lunatic-local; PORT=8109; Q4=tmp/models/Qwen3.5-4B-Q4_K_M.gguf
  W=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m2-air-dflash-exact/tmp
  NEW=$W/bin-fix/lunatic-local; OLD=$W/bin-attn/lunatic-local
  start() { env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST LUNATIC_ATTN_STAGE=0 $1 serve $Q4 --ctx 8192 --host 127.0.0.1 --port $PORT --no-draft > /dev/null 2>&1 & PID=$!; for i in $(seq 1 900); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done; }
  stop() { kill -TERM $PID; wait $PID 2>/dev/null; }
  echo "$(date +%T) == fixed build: prompt 4 seeded with thinking, eight fresh servers"
  for run in 1 2 3 4 5 6 7 8; do start $NEW; python3 tmp/attn_trace.py --port $PORT --index 4 --tag fix-p4-run$run; stop; done
  echo "$(date +%T) == seeded decode rate, old against new, chat then repetitive document, two pairs"
  for pair in 1 2; do for build in old new; do
    if [ $build = old ]; then BIN=$OLD; else BIN=$NEW; fi
    start $BIN
    python3 tmp/sampled_rate.py --port $PORT --kind chat --tag "$build-$pair-chat"
    python3 tmp/sampled_rate.py --port $PORT --kind document --tag "$build-$pair-document"
    stop
  done; done
  echo "$(date +%T) == new build with LUNATIC_NO_BURST=1: prompt 4 seeded with thinking, two fresh servers"
  for run in 1 2; do env -u LUNATIC_SIDECAR LUNATIC_NO_BURST=1 $NEW serve $Q4 --ctx 8192 --host 127.0.0.1 --port $PORT --no-draft > /dev/null 2>&1 & PID=$!; for i in $(seq 1 900); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done; python3 tmp/attn_trace.py --port $PORT --index 4 --tag noburst-p4-run$run; stop; done
  echo SEQ25_DONE'
