#!/bin/bash
# cold first-token time of Qwen3.5-4B over HTTP, stock tile against the default, same binary
B=<a checkout>/target/release/lunatic-local
M=<models dir>
P=18630
export LUNATIC_SIDECAR=memory
ask() { # port -> ttft seconds for the prompt file
  python3 - "$1" <<'PY'
import json,sys,time,urllib.request
p=sys.argv[1]; text=open('<scratch dir>/runs/prompt35.txt').read()
body={"model":"default","temperature":0,"reasoning_effort":"none","max_tokens":8,"stream":True,"messages":[{"role":"user","content":text}]}
req=urllib.request.Request(f"http://127.0.0.1:{p}/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
t0=time.time(); first=None; usage=None
with urllib.request.urlopen(req,timeout=1800) as r:
    for line in r:
        line=line.strip()
        if not line.startswith(b"data:"): continue
        d=line[5:].strip()
        if d==b"[DONE]": break
        j=json.loads(d)
        if j.get("usage"): usage=j["usage"]
        if first is None and (j.get("choices") or [{}])[0].get("delta",{}).get("content"): first=time.time()-t0
print(f"{first:.3f} {usage['prompt_tokens'] if usage else '?'}")
PY
}
for bn in 128 64 128 64; do
  LUNATIC_PF_TRUNK_BN=$bn $B serve $M/Qwen3.5-4B-Q4_K_M.gguf --ctx 65536 --host 127.0.0.1 --port $P > <scratch dir>/runs/lm35-$bn.log 2>&1 &
  pid=$!
  for i in $(seq 1 200); do curl -fsS http://127.0.0.1:$P/v1/models >/dev/null 2>&1 && break; sleep 0.25; done
  echo "bn=$bn cold ttft s / prompt tokens: $(ask $P)"
  kill $pid; wait $pid 2>/dev/null
done
