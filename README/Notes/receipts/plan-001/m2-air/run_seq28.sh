#!/usr/bin/env bash
# Greedy decode with every proposal admitted (branch default) against the time-based governor
# (LUNATIC_SPEC_GOVERNOR=1), one build, alternating; then two runs of the branch default on the
# parity prompts to see whether greedy thinking replies now agree between runs.
set -uo pipefail
lockf -t 7200 /tmp/qween-gpu.lock bash -c '
  export PYTHONUNBUFFERED=1; cd /Users/mattmireles/GitHub/lunatic-local; PORT=8109; Q4=tmp/models/Qwen3.5-4B-Q4_K_M.gguf
  NEW=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m2-air-dflash-exact/tmp/bin-fix2/lunatic-local
  start() { env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST -u LUNATIC_SPEC_GOVERNOR $1 serve $Q4 --ctx 8192 --host 127.0.0.1 --port $PORT --no-draft > /dev/null 2>&1 & PID=$!; for i in $(seq 1 900); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done; }
  withgov() { env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST LUNATIC_SPEC_GOVERNOR=1 $NEW serve $Q4 --ctx 8192 --host 127.0.0.1 --port $PORT --no-draft > /dev/null 2>&1 & PID=$!; for i in $(seq 1 900); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done; }
  stop() { kill -TERM $PID; wait $PID 2>/dev/null; }
  echo "$(date +%T) == greedy, every proposal admitted (admit) against the governor (gov)"
  for pair in 1 2; do
    for mode in admit gov; do
      if [ $mode = admit ]; then start $NEW; else withgov; fi
      for kind in chat list haiku; do python3 tmp/sampled_rate.py --port $PORT --kind $kind --greedy --tag "$mode-$pair-$kind"; done
      stop
    done
  done
  echo "$(date +%T) == branch default, parity prompts, two runs"
  for run in a b; do start $NEW; python3 tmp/attn_parity.py --port $PORT --tag default-$run; stop; done
  echo SEQ28_DONE'
