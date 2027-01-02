#!/bin/bash
set -u
cd /tmp/p003-m2-r3
BIN=/tmp/p003-m2-r3/serve-r3cand
M=/Users/mm/GitHub/lunatic-local/tmp/models/qwen38-27b-q4km-lms/Qwen3.8-27B-Q4_K_M.gguf
SRC=/Users/mm/.omp/wt/perf-bonsai-003-m2u-5db4901/crates/model/src/gpu.rs
run_arm() {
  name=$1; shift
  env "$@" "$BIN" serve "$M" --host 127.0.0.1 --port 18080 --ctx 49152 --slots 1 > srv-$name.log 2>&1 &
  pid=$!
  for i in $(seq 1 600); do
    if curl -fsS http://127.0.0.1:18080/v1/models >/dev/null 2>&1; then break; fi
    kill -0 $pid 2>/dev/null || { echo "server $name died"; tail -5 srv-$name.log; return 1; }
    sleep 1
  done
  echo "=== $name ($*) up after $i s, $(date '+%H:%M:%S') ==="
  python3 http_check.py 18080 "$name" 32000 "$SRC" 2>&1 | tail -3
  kill -TERM $pid; wait $pid 2>/dev/null; sleep 3
  grep -iE 'attn|split|r3|stage|vulkan|metal|sidecar|wired|residen' srv-$name.log | head -8 | cut -c1-200
}
run_arm a-stock LUNATIC_ATTN_STAGE=8
run_arm b-r3 LUNATIC_ATTN_R3=1 LUNATIC_ATTN_SPLIT=32
run_arm c-r3 LUNATIC_ATTN_R3=1 LUNATIC_ATTN_SPLIT=32
run_arm d-stock LUNATIC_ATTN_STAGE=8
echo DONE
