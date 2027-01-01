#!/usr/bin/env bash
# Seeded determinism of the stock-path build (LUNATIC_ATTN_STAGE=0): fresh server, single
# request, prompts 2 and 4 seeded-thinking, six runs each, with and without BurstEdit.
set -uo pipefail
lockf -t 7200 /tmp/qween-gpu.lock bash -c '
  export PYTHONUNBUFFERED=1; cd /Users/mattmireles/GitHub/lunatic-local; PORT=8109; Q4=tmp/models/Qwen3.5-4B-Q4_K_M.gguf
  B=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m2-air-dflash-exact/tmp/bin-attn/lunatic-local
  for run in 1 2 3 4; do
    for idx in 4 5; do
      for burst in on off; do
        if [ $burst = on ]; then env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST LUNATIC_ATTN_STAGE=0 $B serve $Q4 --ctx 8192 --host 127.0.0.1 --port $PORT --no-draft > /dev/null 2>&1 &
        else env -u LUNATIC_SIDECAR LUNATIC_NO_BURST=1 LUNATIC_ATTN_STAGE=0 $B serve $Q4 --ctx 8192 --host 127.0.0.1 --port $PORT --no-draft > /dev/null 2>&1 &
        fi
        PID=$!
        for i in $(seq 1 900); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
        python3 tmp/attn_single.py --port $PORT --tag "plain-burst$burst-run$run" --index $idx --mode seeded --max-tokens 512
        kill -TERM $PID; wait $PID 2>/dev/null
      done
    done
  done
  echo SEQ21_DONE'
