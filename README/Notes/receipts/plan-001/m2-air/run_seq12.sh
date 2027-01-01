#!/usr/bin/env bash
# Coding-tier rows with the bank budget and the staged decode attention in one local build:
# Qwen3.5-4B at a 100K-token prompt (ctx 131072) and Qwen3.6-35B-A3B UD-IQ2_M at 32K (ctx 32768).
set -uo pipefail
lockf -t 7200 /tmp/qween-gpu.lock bash -c '
  export PYTHONUNBUFFERED=1; cd /Users/mattmireles/GitHub/lunatic-local; PORT=8109
  B=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m2-air-dflash-exact/tmp/bin-combo/lunatic-local
  Q4=tmp/models/Qwen3.5-4B-Q4_K_M.gguf; Q36=tmp/models/qwen36moe/Qwen3.6-35B-A3B-UD-IQ2_M.gguf
  memline() { echo "  memory $1: $(footprint $PID 2>/dev/null | grep -E "phys_footprint:" | sed -E "s/^ +//") ; $(vmmap --summary --resident $PID 2>/dev/null | grep -E "^TOTAL " | head -1 | awk "{print \"resident total \" \$4}") ; swap $(sysctl -n vm.swapusage | sed -E "s/.*used = ([0-9.]+[MG]).*/\1/")"; }
  echo "$(date +%T) == Qwen3.5-4B, ctx 131072, LUNATIC_ATTN_STAGE=4, bank budget branch"
  $B info $Q4 --ctx 131072 2>&1 | tail -5
  env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST LUNATIC_ATTN_STAGE=4 $B serve $Q4 --ctx 131072 --host 127.0.0.1 --port $PORT --no-draft > tmp/m2air/seq12-q4.serve.log 2>&1 &
  PID=$!
  for i in $(seq 1 900); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
  sleep 2; memline "after load"
  python3 tmp/prefix_probe.py --port $PORT --tokens 100000 --tag budget-staged-ctx131k-100k
  sleep 2; memline "after the 100K conversation"
  python3 tmp/decode_at_position.py --port $PORT --tokens 100000
  kill -TERM $PID; wait $PID 2>/dev/null
  echo "$(date +%T) == Qwen3.6-35B-A3B UD-IQ2_M, ctx 32768, stock decode attention (LUNATIC_ATTN_STAGE unset), bank budget branch"
  $B info $Q36 --ctx 32768 2>&1 | tail -5
  env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST $B serve $Q36 --ctx 32768 --host 127.0.0.1 --port $PORT --no-draft > tmp/m2air/seq12-q36.serve.log 2>&1 &
  PID=$!
  for i in $(seq 1 900); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || { echo "server exited"; tail -3 tmp/m2air/seq12-q36.serve.log; break; }; sleep 0.2; done
  sleep 2; memline "after load"
  python3 tmp/prefix_probe.py --port $PORT --tokens 32000 --tag q36moe-ctx32k
  python3 tmp/decode_at_position.py --port $PORT --tokens 32000
  sleep 2; memline "after the 32K conversation"
  kill -TERM $PID; wait $PID 2>/dev/null
  echo SEQ12_DONE'
