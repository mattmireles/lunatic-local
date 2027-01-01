#!/usr/bin/env bash
# Where the 4B server's weights live on this Mac: a valid .qsc file under the default mode,
# `--sidecar file`, and `--sidecar memory`. Prints every sidecar line the server logs, its
# time to ready (twice per mode, the second with the files warm in the page cache), and the
# footprint after load with the dirty (anonymous) and reclaimable (file-backed) columns.
#   lockf -t 1800 /tmp/qween-gpu.lock bash tmp/run_qsc_modes.sh <binary-dir> [port]
set -uo pipefail
cd "$(dirname "$0")/.."
BIN=${1:-tmp/bin-stock2}; PORT=${2:-8094}; MODEL=tmp/models/Qwen3.5-4B-Q4_K_M.gguf
OUT=tmp/m2air; mkdir -p "$OUT"
now() { python3 -c 'import time; print(time.time())'; }
serve() { # serve <label> <args...>
  local label=$1; shift
  local log="$OUT/qscmode-$label.serve.log"
  env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST -u PERF_BREAKDOWN_NAMED_ONLY -u PERF_BREAKDOWN_ROUNDS -u PERF_BREAKDOWN_TOKENS \
    "$BIN/lunatic-local" serve "$MODEL" --ctx 8192 --host 127.0.0.1 --port "$PORT" "$@" > "$log" 2>&1 &
  SERVE_PID=$!
  local t0; t0=$(now)
  for i in $(seq 1 2000); do
    curl -fsS "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && break
    kill -0 "$SERVE_PID" 2>/dev/null || { echo "server exited: $(tail -3 "$log")"; return 1; }
    sleep 0.1
  done
  local t1; t1=$(now)
  echo "  ready in $(python3 -c "print(round($t1-$t0,2))") s"
  echo "  sidecar lines: $(grep -i -E 'sidecar|laid out|qsc' "$log" | cut -c1-150 | tr '\n' '|')"
  footprint "$SERVE_PID" 2>/dev/null | awk 'NR<=3 || /Dirty/ || /Malloc Large/ || /App-Specific Tag/ || /File-backed/ || /phys_footprint/ {print "  " $0}' | cut -c1-150 | head -14
  curl -fsS "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"temperature":0,"max_tokens":64,"reasoning_effort":"none","messages":[{"role":"user","content":"Say hello in one sentence."}]}' > /dev/null
  echo "  after one 64-token reply: $(footprint "$SERVE_PID" 2>/dev/null | grep -E 'phys_footprint:' | sed -E 's/^ +//' | cut -c1-60) ; $(grep -E 'lunatic: done' "$log" | sed -E 's/.*(first_ms=[0-9]+ gen=[0-9]+ total_ms=[0-9]+).*/\1/')"
  kill -TERM "$SERVE_PID" 2>/dev/null; wait "$SERVE_PID" 2>/dev/null
}
ls -la tmp/models/*.qsc 2>/dev/null | awk '{print "  .qsc on disk:", $5, "bytes"}'
for rep in 1 2; do
  echo "default mode (.qsc present), run $rep:"; serve "auto$rep"
  echo "--sidecar file, run $rep:"; serve "file$rep" --sidecar file
  echo "--sidecar memory, run $rep:"; serve "memory$rep" --sidecar memory
done
echo QSC_MODES_DONE
