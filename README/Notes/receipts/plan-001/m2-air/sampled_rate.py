#!/usr/bin/env python3
"""Seeded decode rate of one reply: tokens after the first over the time from the first token."""
import argparse, http.client, json, time
TOPICS = ["bicycle", "rainbow", "compiler", "battery", "airport", "immune system", "harbor", "telescope"]
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8109); ap.add_argument("--kind", default="chat"); ap.add_argument("--tag", default="x"); ap.add_argument("--greedy", action="store_true")
a = ap.parse_args()
if a.kind == "chat":
    user = "What is 17 * 23? Show the arithmetic."
elif a.kind in ("list", "haiku"):
    n = 150
    doc = "\n".join(f"{i % 97:02d}. Note {i}: the {TOPICS[i % 8]} review for batch {i // 8} concluded with status {i % 7}; see record {i * 31 % 9973} for the appendix." for i in range(n))
    user = f"Document:\n{doc}\n\n" + ("List the status numbers of notes 1 to 60, one per line." if a.kind == "list" else "Write a haiku about the sea.")
else:
    n = 150
    doc = "\n".join(f"{i % 97:02d}. Note {i}: the {TOPICS[i % 8]} review for batch {i // 8} concluded with status {i % 7}; see record {i * 31 % 9973} for the appendix." for i in range(n))
    user = f"Document:\n{doc}\n\nIn one sentence, what is the status of note 5?"
body = {"temperature": 0.0 if a.greedy else 0.6, "seed": 781, "max_tokens": 256, "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "none",
        "messages": [{"role": "system", "content": "You are a precise coding assistant."}, {"role": "user", "content": user}]}
c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=600); t0 = time.time()
c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
r = c.getresponse(); first = None; n = 0; usage = None; text = ""
while True:
    line = r.fp.readline()
    if not line: break
    line = line.decode(errors="replace").strip()
    if not line.startswith("data:"): continue
    data = line[5:].strip()
    if data == "[DONE]": break
    o = json.loads(data)
    if o.get("usage"): usage = o["usage"]
    for ch in o.get("choices") or []:
        d = (ch.get("delta") or {}).get("content") or ""
        if d:
            if first is None: first = time.time()
            n += 1; text += d
c.close()
dec = time.time() - first if first else 0
import hashlib
print(json.dumps({"tag": a.tag, "kind": a.kind, "prompt_tokens": (usage or {}).get("prompt_tokens"), "tokens": n, "decode_s": round(dec, 2), "tok_s": round(n / dec, 1) if dec else None, "sha": hashlib.sha256(text.encode()).hexdigest()[:12]}), flush=True)
