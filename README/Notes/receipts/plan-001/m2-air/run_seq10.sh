#!/usr/bin/env bash
# The fused decode attention with staged loads, through the server: decode against position
# with short-context replies on either side, as for the stock binary.
set -uo pipefail
lockf -t 7200 /tmp/qween-gpu.lock bash -c '
  export PATH="$HOME/.cargo/bin:$PATH"; cd /Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m2-air-dflash-exact
  mkdir -p tmp/bin-attn
  ~/GitHub/Borg/scripts/heavy.sh cargo build --release --locked --features metal -p lunatic-local --bin lunatic-local 2>&1 | grep -E "^error|Finished" -A6 | tail -3
  cp target/release/lunatic-local tmp/bin-attn/lunatic-local
  cd /Users/mattmireles/GitHub/lunatic-local; PORT=8109; Q4=tmp/models/Qwen3.5-4B-Q4_K_M.gguf
  echo "$(date +%T) == staged decode attention build: decode against position (ctx 32768)"
  env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST tmp/bin-attn/lunatic-local serve $Q4 --ctx 32768 --host 127.0.0.1 --port $PORT --no-draft > tmp/m2air/seq10-serve.log 2>&1 &
  PID=$!
  for i in $(seq 1 600); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
  python3 tmp/decode_vs_position.py --port $PORT --positions 1000,4000,8000,16000 --tag qwen35-4b-staged
  kill -TERM $PID; wait $PID 2>/dev/null
  echo "$(date +%T) == same build with the plain loop (LUNATIC_ATTN_STAGE=0), positions 1000,16000"
  env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST LUNATIC_ATTN_STAGE=0 tmp/bin-attn/lunatic-local serve $Q4 --ctx 32768 --host 127.0.0.1 --port $PORT --no-draft >> tmp/m2air/seq10-serve.log 2>&1 &
  PID=$!
  for i in $(seq 1 600); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
  python3 tmp/decode_vs_position.py --port $PORT --positions 1000,16000 --tag qwen35-4b-plain
  kill -TERM $PID; wait $PID 2>/dev/null
  echo SEQ10_DONE'
