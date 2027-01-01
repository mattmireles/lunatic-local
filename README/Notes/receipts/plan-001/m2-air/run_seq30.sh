#!/usr/bin/env bash
# PR 471 (Q5_K fast decode matvec) on the M2 Air: main 42d14e94 against pull/471/head, Qwen3.5-4B Q5_K_M.
# Per-format matvec bandwidth, then greedy decode through the server, alternating pairs.
set -uo pipefail
lockf -t 7200 /tmp/qween-gpu.lock bash -c '
  export PYTHONUNBUFFERED=1; cd /Users/mattmireles/GitHub/lunatic-local; PORT=8109
  A=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m2-air-dflash-exact/tmp
  Q5=tmp/models/Qwen3.5-4B-Q5_K_M.gguf
  for build in main pr471 main pr471; do
    if [ $build = main ]; then BIN=$A/bin-main/lunatic-local; else BIN=$A/bin-471/lunatic-local; fi
    echo "$(date +%T) == $build: bench Q5_K_M (per-format matvec bandwidth)"
    env -u LUNATIC_SIDECAR $BIN bench $Q5 --iters 3 2>&1 | grep -E "Q5_K|Q4_K|Q8_0|composed|tok/s" | head -8
    echo "$(date +%T) == $build: server decode, greedy, chat and list"
    env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST $BIN serve $Q5 --ctx 8192 --host 127.0.0.1 --port $PORT --no-draft > tmp/m2air/seq30-$build.serve.log 2>&1 &
    PID=$!
    for i in $(seq 1 900); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || { echo "server not ready"; tail -3 tmp/m2air/seq30-$build.serve.log; break; }; sleep 0.2; done
    for kind in chat list chat; do python3 tmp/sampled_rate.py --port $PORT --kind $kind --greedy --tag "$build-$kind"; done
    kill -TERM $PID; wait $PID 2>/dev/null; sleep 8
  done
  echo SEQ30_DONE'
