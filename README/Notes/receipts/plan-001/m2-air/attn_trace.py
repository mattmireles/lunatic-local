#!/usr/bin/env python3
"""One seeded-thinking request to a fresh server, saving every streamed delta (reasoning and
content separately) so two runs can be compared token by token.

  attn_trace.py --port 8109 --index 4 --tag run1
"""
import argparse, http.client, json
PROMPTS = ["Explain unified memory in two sentences.",
           "Write a Python one-liner to reverse a list, then explain it.",
           "List the first twelve prime numbers.",
           "Dear team, write a three-line status update for a billing fix that shipped today.",
           "What is 17 * 23? Show the arithmetic.",
           "Translate 'the warehouse closes at noon on Fridays' into German."]
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8109); ap.add_argument("--index", type=int, default=4); ap.add_argument("--tag", default="run"); ap.add_argument("--penalty", type=float, default=0.0)
a = ap.parse_args()
body = {"temperature": 0.6, "max_tokens": 512, "seed": 777 + a.index, "reasoning_effort": "low", "stream": True,
        **({"presence_penalty": a.penalty} if a.penalty else {}),
        "messages": [{"role": "system", "content": "You are a precise coding assistant."}, {"role": "user", "content": PROMPTS[a.index]}]}
c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=600)
c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
r = c.getresponse(); deltas = []
while True:
    line = r.fp.readline()
    if not line: break
    line = line.decode(errors="replace").strip()
    if not line.startswith("data:"): continue
    data = line[5:].strip()
    if data == "[DONE]": break
    o = json.loads(data)
    for ch in o.get("choices") or []:
        d = ch.get("delta") or {}
        deltas.append([d.get("reasoning_content") or "", d.get("content") or ""])
json.dump(deltas, open(f"tmp/m2air/trace-{a.tag}.json", "w"))
print(f"{a.tag}: {len(deltas)} deltas, saved tmp/m2air/trace-{a.tag}.json", flush=True)
