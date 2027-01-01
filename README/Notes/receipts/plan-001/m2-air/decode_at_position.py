#!/usr/bin/env python3
"""One 128-token greedy reply at the end of a long conversation: decode rate from the SSE stream
(first-token time excluded) and the cached-token count.

  decode_at_position.py --port 8109 --tokens 100000
"""
import argparse
import hashlib
import http.client
import json
import time

TOPICS = ["bicycle", "rainbow", "compiler", "battery", "airport", "immune system", "harbor", "telescope"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8109)
    ap.add_argument("--tokens", type=int, default=100000)
    a = ap.parse_args()
    n_lines = max(4, a.tokens // 35)
    doc = "\n".join(f"{i % 97:02d}. Note {i}: the {TOPICS[i % 8]} review for batch {i // 8} concluded with status {i % 7}; see record {i * 31 % 9973} for the appendix." for i in range(n_lines))
    system = {"role": "system", "content": "You are a careful assistant. Answer from the document only."}
    turn1 = {"role": "user", "content": f"Document:\n{doc}\n\nIn one sentence, what is the status of note 5?"}
    a1 = {"role": "assistant", "content": "Note 5 concluded with a status recorded in the document."}
    turn2 = {"role": "user", "content": "Now list the status numbers of notes 10, 20 and 30 in one line."}
    a2 = {"role": "assistant", "content": "10: 3; 20: 6; 30: 2."}
    turn3 = {"role": "user", "content": "Summarize the review method of the document in one paragraph of about 60 words."}
    body = {"temperature": 0.0, "max_tokens": 128, "stream": True, "reasoning_effort": "none",
            "stream_options": {"include_usage": True},
            "messages": [system, turn1, a1, turn2, a2, turn3]}
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=3600)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    first = None
    n = 0
    text = ""
    usage = None
    while True:
        line = r.fp.readline()
        if not line:
            break
        line = line.decode(errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        o = json.loads(data)
        if o.get("usage"):
            usage = o["usage"]
        for ch in o.get("choices") or []:
            delta = (ch.get("delta") or {}).get("content") or ""
            if delta:
                if first is None:
                    first = time.time()
                n += 1
                text += delta
    c.close()
    total = time.time() - t0
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    dec = (total - (first - t0)) if first else None
    print(json.dumps({"prompt_tokens": (usage or {}).get("prompt_tokens"), "cached": cached, "first_token_s": round((first - t0), 2) if first else None,
                      "completion_tokens": n, "decode_s": round(dec, 2) if dec else None,
                      "decode_tok_s": round(n / dec, 2) if dec else None, "sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
                      "text": text[:90]}))


if __name__ == "__main__":
    main()
