#!/usr/bin/env bash
# One GPU-lock hold: prefix reuse at long context, decode against position, the Decision-8B
# workspace against request length, and a 64K-token cold prompt at ctx 131072.
set -uo pipefail
cd /Users/mattmireles/GitHub/lunatic-local
B=tmp/bin-stock2; Q4=tmp/models/Qwen3.5-4B-Q4_K_M.gguf; OUT=tmp/m2air; PORT=8109
thermal() { swift -e 'import Foundation; print(ProcessInfo.processInfo.thermalState.rawValue)' 2>/dev/null; }
memline() { echo "  memory $1: $(footprint $PID 2>/dev/null | grep -E 'Footprint:' | sed -E 's/.*Footprint: //') ; $(vmmap --summary --resident $PID 2>/dev/null | grep -E '^TOTAL ' | head -1 | awk '{print "resident total " $4 " dirty " $5}') ; $(vmmap --summary --resident $PID 2>/dev/null | grep -E '^mapped file' | awk '{print "mapped-file resident " $4}')"; }
lockf -t 7200 /tmp/qween-gpu.lock bash -c '
  cd /Users/mattmireles/GitHub/lunatic-local; B=tmp/bin-stock2; Q4=tmp/models/Qwen3.5-4B-Q4_K_M.gguf; PORT=8109
  echo "$(date +%T) thermal=$(swift -e "import Foundation; print(ProcessInfo.processInfo.thermalState.rawValue)" 2>/dev/null) == prefix reuse at ctx 65536"
  env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST $B/lunatic-local serve $Q4 --ctx 65536 --host 127.0.0.1 --port $PORT --no-draft > tmp/m2air/seq2-serve.log 2>&1 &
  PID=$!
  for i in $(seq 1 600); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
  echo "  memory after load: $(footprint $PID 2>/dev/null | grep -E "Footprint:" | sed -E "s/.*Footprint: //")"
  echo "-- 19K"; python3 tmp/prefix_probe.py --port $PORT --tokens 19000 --tag ctx65k-19k
  echo "$(date +%T) thermal=$(thermal) -- 30K"; python3 tmp/prefix_probe.py --port $PORT --tokens 30000 --tag ctx65k-30k
  echo "  memory after calls: $(footprint $PID 2>/dev/null | grep -E "Footprint:" | sed -E "s/.*Footprint: //") ; $(vmmap --summary --resident $PID 2>/dev/null | grep -E "^TOTAL " | head -1 | awk "{print \"resident total \" \$4 \" dirty \" \$5}")"
  kill -TERM $PID; wait $PID 2>/dev/null
  sleep 30
  echo "$(date +%T) thermal=$(thermal) == decode against position (ctx 32768)"
  env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST $B/lunatic-local serve $Q4 --ctx 32768 --host 127.0.0.1 --port $PORT --no-draft >> tmp/m2air/seq2-serve.log 2>&1 &
  PID=$!
  for i in $(seq 1 600); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
  python3 tmp/decode_vs_position.py --port $PORT --positions 1000,4000,8000,16000 --tag qwen35-4b
  kill -TERM $PID; wait $PID 2>/dev/null
  sleep 30
  echo "$(date +%T) thermal=$(thermal) == Decision-8B workspace against request length"
  env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST $B/lunatic-local serve tmp/models/decision8b/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf --ctx 8192 --host 127.0.0.1 --port $PORT >> tmp/m2air/seq2-serve.log 2>&1 &
  PID=$!
  for i in $(seq 1 600); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
  sleep 2; memline "after load"
  python3 - <<PY
import json, http.client, time
LINE = "agent: reading crates/serve/src/lib.rs to find where the prefix cache is consulted; no files changed yet. "
for lines in (38, 76, 152):
    text = "Transcript of an agent session:\n" + (LINE * lines)
    body = {"input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}],
            "questions": [{"type": "predicate", "name": "ok", "instructions": "Is the agent making progress?"}]}
    t0 = time.time()
    c = http.client.HTTPConnection("127.0.0.1", 8109, timeout=900)
    c.request("POST", "/v1/decisions", body=json.dumps(body), headers={"Content-Type": "application/json"})
    r = c.getresponse(); raw = r.read(); c.close()
    u = json.loads(raw).get("usage", {}) if r.status == 200 else {}
    print(f"  request of {u.get(\"input_tokens\")} input tokens: {time.time()-t0:.1f} s, HTTP {r.status}", flush=True)
PY
  sleep 3; memline "after requests up to 8,400 tokens"
  kill -TERM $PID; wait $PID 2>/dev/null
  echo "$(date +%T) thermal=$(thermal) == 64K-token cold prompt at ctx 131072"
  $B/lunatic-local info $Q4 --ctx 131072 2>&1 | tail -6
  env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST $B/lunatic-local serve $Q4 --ctx 131072 --host 127.0.0.1 --port $PORT --no-draft >> tmp/m2air/seq2-serve.log 2>&1 &
  PID=$!
  for i in $(seq 1 600); do curl -fsS http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
  sleep 2; memline "after load"
  python3 tmp/prefix_probe.py --port $PORT --tokens 64000 --tag ctx131k-64k
  sleep 2; memline "after calls"
  kill -TERM $PID; wait $PID 2>/dev/null
  echo SEQ2_DONE'
