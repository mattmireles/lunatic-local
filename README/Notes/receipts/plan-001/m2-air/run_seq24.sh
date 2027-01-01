#!/usr/bin/env bash
# Eight fresh servers, plain attention, drafter off, prompt 4 seeded-thinking; the streamed
# deltas of each are saved for a token-by-token comparison.
set -uo pipefail
lockf -t 7200 /tmp/qween-gpu.lock bash -c '
  export PYTHONUNBUFFERED=1; cd /Users/mattmireles/GitHub/lunatic-local; PORT=8109; Q4=tmp/models/Qwen3.5-4B-Q4_K_M.gguf
  B=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m2-air-dflash-exact/tmp/bin-attn/lunatic-local
  for run in 1 2 3 4 5 6 7 8; do
    env -u LUNATIC_SIDECAR LUNATIC_NO_BURST=1 LUNATIC_ATTN_STAGE=0 $B serve $Q4 --ctx 8192 --host 127.0.0.1 --port $PORT --no-draft > /dev/null 2>&1 &
    PID=$!
    for i in $(seq 1 900); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
    python3 tmp/attn_trace.py --port $PORT --index 4 --penalty 0.000001 --tag p4pen-run$run
    kill -TERM $PID; wait $PID 2>/dev/null
  done
  echo SEQ24_DONE'
