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

  echo "$(date +%T) == PR 464 head 69147f59 against main 42d14e94: cold 19K first token, alternating"
  for build in main pr464b main pr464b; do
    if [ $build = main ]; then BIN=$A/bin-main/lunatic-local; else BIN=$A/bin-464b/lunatic-local; fi
    echo "$(date +%T) == $build"
    env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST $BIN serve $Q4 --ctx 65536 --host 127.0.0.1 --port $PORT --no-draft > tmp/m2air/seq17-464-$build.serve.log 2>&1 &
    PID=$!; wait_ready $PID || { echo "server not ready"; continue; }
    python3 tmp/cold_prompt.py --port $PORT --tokens 19000
    stop_server $PID
  done
  echo SEQ29_DONE'
