#!/usr/bin/env python3
"""One cold prompt of about the requested size: seconds to the first token and prompt tokens."""
import argparse, http.client, json, time
TOPICS = ["bicycle", "rainbow", "compiler", "battery", "airport", "immune system", "harbor", "telescope"]
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8109); ap.add_argument("--tokens", type=int, default=36900)
a = ap.parse_args(); n = max(4, a.tokens // 35)
doc = "\n".join(f"{i % 97:02d}. Note {i}: the {TOPICS[i % 8]} review for batch {i // 8} concluded with status {i % 7}; see record {i * 31 % 9973} for the appendix." for i in range(n))
body = {"temperature": 0.0, "max_tokens": 16, "stream": True, "reasoning_effort": "none",
        "messages": [{"role": "system", "content": "You are a careful assistant. Answer from the document only."},
                     {"role": "user", "content": f"Document:\n{doc}\n\nIn one sentence, what is the status of note 5?"}]}
c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=3600); t0 = time.time()
c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
r = c.getresponse(); first = None; usage = None
while True:
    line = r.fp.readline()
    if not line: break
    line = line.decode(errors="replace").strip()
    if not line.startswith("data:"): continue
    data = line[5:].strip()
    if data == "[DONE]": break
    o = json.loads(data)
    if o.get("usage"): usage = o["usage"]
    if first is None and any((ch.get("delta") or {}).get("content") for ch in o.get("choices") or []): first = time.time()
c.close()
print(f"cold prompt: {first - t0:.1f} s to first token, {usage.get('prompt_tokens') if usage else '?'} prompt tokens", flush=True)
