#!/usr/bin/env bash
# One lock hold for the remaining gates: the reasoning-hash control for PR 462, the PR 465
# fit check, and the PR 464 in-engine pair.
set -uo pipefail
lockf -t 7200 /tmp/qween-gpu.lock bash -c '
  export PYTHONUNBUFFERED=1; cd /Users/mattmireles/GitHub/lunatic-local; PORT=8109
  A=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m2-air-dflash-exact/tmp
  Q4=tmp/models/Qwen3.5-4B-Q4_K_M.gguf; D8=tmp/models/decision8b/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf
  wait_ready() { for i in $(seq 1 900); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && return 0; kill -0 $1 2>/dev/null || return 1; sleep 0.2; done; return 1; }
  stop_server() { kill -TERM $1 2>/dev/null; wait $1 2>/dev/null; sleep 8; }

  echo "$(date +%T) == PR 462 control: plain twice, staged once (thinking replies hashed)"
  for cfg in "plain-a 0" "plain-b 0" "staged-a 4"; do
    set -- $cfg; tag=$1; stage=$2
    echo "$(date +%T) == $tag"
    env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST LUNATIC_ATTN_STAGE=$stage $A/bin-attn/lunatic-local serve $Q4 --ctx 8192 --host 127.0.0.1 --port $PORT --no-draft > tmp/m2air/seq17-$tag.serve.log 2>&1 &
    PID=$!; wait_ready $PID || { echo "server not ready"; continue; }
    python3 tmp/attn_parity.py --port $PORT --tag $tag
    stop_server $PID
  done

  echo "$(date +%T) == PR 465 fit check: stock, 465"
  for build in stock pr465; do
    if [ $build = stock ]; then BIN=tmp/bin-stock2/lunatic-local; else BIN=$A/bin-465/lunatic-local; fi
    echo "$(date +%T) == $build"
    env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST $BIN serve $D8 --ctx 8192 --host 127.0.0.1 --port $PORT > tmp/m2air/seq17-$build.serve.log 2>&1 &
    PID=$!; wait_ready $PID || { echo "server not ready"; tail -3 tmp/m2air/seq17-$build.serve.log; continue; }
    python3 tmp/decision_rows.py --port $PORT --layout default --tag $build --pid $PID
    stop_server $PID
  done

  echo "$(date +%T) == PR 464 in-engine pair: stock, 464, stock, 464 (cold 37K first token)"
  for build in stock pr464 stock pr464; do
    if [ $build = stock ]; then BIN=tmp/bin-stock2/lunatic-local; else BIN=$A/bin-464/lunatic-local; fi
    echo "$(date +%T) == $build"
    env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST $BIN serve $Q4 --ctx 65536 --host 127.0.0.1 --port $PORT --no-draft > tmp/m2air/seq17-464-$build.serve.log 2>&1 &
    PID=$!; wait_ready $PID || { echo "server not ready"; continue; }
    python3 tmp/cold_prompt.py --port $PORT --tokens 36900
    stop_server $PID
  done
  echo SEQ17_DONE'
