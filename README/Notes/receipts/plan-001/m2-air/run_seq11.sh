#!/usr/bin/env bash
# Frozen-prompt parity set for the staged decode attention: plain loop against staged, without
# and with the DFlash drafter, one binary, alternating servers.
set -uo pipefail
lockf -t 7200 /tmp/qween-gpu.lock bash -c '
  cd /Users/mattmireles/GitHub/lunatic-local; PORT=8109; Q4=tmp/models/Qwen3.5-4B-Q4_K_M.gguf; B=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m2-air-dflash-exact/tmp/bin-attn/lunatic-local
  for cfg in "plain-nodraft 0 --no-draft" "staged-nodraft 4 --no-draft" "plain-draft 0 " "staged-draft 4 "; do
    set -- $cfg; tag=$1; stage=$2; shift 2
    echo "$(date +%T) == $tag (LUNATIC_ATTN_STAGE=$stage) $*"
    env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST LUNATIC_ATTN_STAGE=$stage $B serve $Q4 --ctx 8192 --host 127.0.0.1 --port $PORT "$@" > tmp/m2air/seq11-$tag.serve.log 2>&1 &
    PID=$!
    for i in $(seq 1 600); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
    grep -E "metal4|dflash|draft" tmp/m2air/seq11-$tag.serve.log | head -2
    python3 tmp/attn_parity.py --port $PORT --tag $tag
    kill -TERM $PID; wait $PID 2>/dev/null
  done
  echo SEQ11_DONE'
