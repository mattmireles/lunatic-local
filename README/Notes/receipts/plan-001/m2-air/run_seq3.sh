#!/usr/bin/env bash
# One GPU-lock hold: the Decision-8B workspace against request length, the decode step against
# position (GPU test), then the bank-budget build: a 38K conversation at ctx 65536 and a 64K
# conversation at ctx 131072 with their follow-up turns.
set -uo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
W=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m2-air-dflash-exact
M=/Users/mattmireles/GitHub/lunatic-local/tmp/models
B=$W/tmp/bin-budget/lunatic-local
PORT=8109
memline() { echo "  memory $1: footprint $(footprint $PID 2>/dev/null | grep -E 'phys_footprint:' | sed -E 's/^ +//') ; $(vmmap --summary --resident $PID 2>/dev/null | grep -E '^TOTAL ' | head -1 | awk '{print "resident total " $4 " dirty " $5}')"; }
lockf -t 7200 /tmp/qween-gpu.lock bash -c '
  export PATH="$HOME/.cargo/bin:$PATH"; cd /Users/mattmireles/GitHub/lunatic-local
  W=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m2-air-dflash-exact
  B=$W/tmp/bin-budget/lunatic-local; Q4=tmp/models/Qwen3.5-4B-Q4_K_M.gguf; PORT=8109
  M=/Users/mattmireles/GitHub/lunatic-local/tmp/models
  memline() { echo "  memory $1: footprint $(footprint $PID 2>/dev/null | grep -E "phys_footprint:" | sed -E "s/^ +//") ; $(vmmap --summary --resident $PID 2>/dev/null | grep -E "^TOTAL " | head -1 | awk "{print \"resident total \" \$4 \" dirty \" \$5}") ; swap $(sysctl -n vm.swapusage | sed -E "s/.*used = ([0-9.]+M).*/\1/")"; }
  echo "$(date +%T) == Decision-8B workspace against request length"
  env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST tmp/bin-stock2/lunatic-local serve tmp/models/decision8b/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf --ctx 8192 --host 127.0.0.1 --port $PORT > tmp/m2air/seq3-serve.log 2>&1 &
  PID=$!
  for i in $(seq 1 600); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
  python3 tmp/decision_workspace.py --port $PORT --pid $PID
  kill -TERM $PID; wait $PID 2>/dev/null
  echo "$(date +%T) == decode step against position (GPU test, stock graph of this branch; the bank budget does not touch it)"
  (cd $W && QWEN35_TEST_MODEL=$M/Qwen3.5-4B-Q4_K_M.gguf QWEN35_TEST_POSITIONS=2048,8192,16384 QWEN35_TEST_STEPS=12 ~/GitHub/Borg/scripts/heavy.sh --quiet cargo test --release --locked --features metal -p model --test qwen35_decode_position -- --ignored --nocapture 2>&1 | grep -E "^position|^graph|panicked|test result" | cut -c1-260)
  echo "$(date +%T) == bank budget build: 38K conversation at ctx 65536"
  echo "  build: $(git -C $W log --oneline -1 2>/dev/null) + $(git -C $W status --short | grep -c .) uncommitted files"
  env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST $B/lunatic-local serve $Q4 --ctx 65536 --host 127.0.0.1 --port $PORT --no-draft >> tmp/m2air/seq3-serve.log 2>&1 &
  PID=$!
  for i in $(seq 1 600); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
  sleep 2; memline "after load"
  python3 tmp/prefix_probe.py --port $PORT --tokens 38000 --tag budget-ctx65k-38k
  sleep 2; memline "after the 38K conversation"
  kill -TERM $PID; wait $PID 2>/dev/null
  echo "$(date +%T) == bank budget build: 64K conversation at ctx 131072"
  env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST $B/lunatic-local serve $Q4 --ctx 131072 --host 127.0.0.1 --port $PORT --no-draft >> tmp/m2air/seq3-serve.log 2>&1 &
  PID=$!
  for i in $(seq 1 600); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
  sleep 2; memline "after load"
  python3 tmp/prefix_probe.py --port $PORT --tokens 64000 --tag budget-ctx131k-64k
  sleep 2; memline "after the 64K conversation"
  kill -TERM $PID; wait $PID 2>/dev/null
  echo SEQ3_DONE'
