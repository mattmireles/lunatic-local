#!/usr/bin/env python3
"""Decode rate of a served model: a streaming chat reply, time to the first token and tokens a second after it.
usage: srv_decode.py PORT [max_tokens]"""
import json, sys, time, urllib.request

port = int(sys.argv[1]); max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 200
body = {"model": "default", "temperature": 0, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
        "reasoning_effort": "none",
        "messages": [{"role": "user", "content": "List forty distinct common English words, one per line, numbered."}]}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
t0 = time.time(); first = None; n = 0; usage = None
with urllib.request.urlopen(req, timeout=600) as r:
    for line in r:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        d = json.loads(line[6:])
        if d.get("usage"):
            usage = d["usage"]
        ch = (d.get("choices") or [{}])[0].get("delta", {}).get("content")
        if ch:
            n += 1
            if first is None:
                first = time.time()
last = time.time()
out = usage.get("completion_tokens") if usage else n
print(json.dumps({"ttft_s": round(first - t0, 3), "completion_tokens": out, "decode_s": round(last - first, 3),
                  "decode_tok_s": round((out - 1) / (last - first), 1)}))
