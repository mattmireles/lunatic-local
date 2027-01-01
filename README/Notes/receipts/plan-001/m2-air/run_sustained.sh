#!/usr/bin/env bash
# Fanless-sustained decode + footprint row for one model, inside one GPU-lock hold.
#   run_sustained.sh <stock-binary-dir> <model.gguf> <ctx> <replies> <max_tokens> <tag>
set -uo pipefail
cd "$(dirname "$0")/.."
BIN=$1; MODEL=$2; CTX=$3; REPLY=$4; MAXT=$5; TAG=$6
PORT=8093; OUT=tmp/m2air; LOG=$OUT/sustained-$TAG.serve.log
"$BIN/lunatic-local" info "$MODEL" --ctx "$CTX" 2>&1 | tail -8 > "$OUT/info-$TAG.txt"
T0=$(python3 -c 'import time; print(time.time())')
"$BIN/lunatic-local" serve "$MODEL" --ctx "$CTX" --host 127.0.0.1 --port $PORT > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 600); do
  curl -fsS "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && break
  kill -0 $PID 2>/dev/null || { echo "server died"; tail -5 "$LOG"; exit 1; }
  sleep 0.25
done
T1=$(python3 -c 'import time; print(time.time())')
echo "ready after $(python3 -c "print(round($T1-$T0,2))") s; $(grep -o 'laid out [^(]*([^)]*)' "$LOG" | head -1)"
echo "footprint after load: $(footprint $PID 2>/dev/null | grep -E 'Footprint:' | head -1 | sed -E 's/.*Footprint: //')"
python3 tmp/sustained.py --port $PORT --replies "$REPLY" --max-tokens "$MAXT" --out "$OUT/sustained-$TAG.json" 2>&1 | grep -v '^ "'
echo "footprint after replies: $(footprint $PID 2>/dev/null | grep -E 'phys_footprint' | tr '\n' ' ')"
kill -TERM $PID; wait $PID 2>/dev/null
echo "SUSTAINED_DONE $TAG"
