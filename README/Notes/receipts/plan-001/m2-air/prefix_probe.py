#!/usr/bin/env python3
"""Prefix reuse of a follow-up turn on a long conversation, with the server's own reason.

A cold prompt of about `--tokens` tokens gets a short answer; the same conversation plus a new
turn is sent again. The second request's `X-Lunatic-Prefix-*` headers and usage say whether the
prefill was reused and, when not, why. Non-streaming, so the headers are easy to read.

  prefix_probe.py --port 8109 --tokens 19000 --tag x
"""
import argparse
import hashlib
import http.client
import json
import time

TOPICS = ["bicycle", "rainbow", "compiler", "battery", "airport", "immune system", "harbor", "telescope"]


def call(port, messages, max_tokens):
    body = {"temperature": 0.0, "max_tokens": max_tokens, "reasoning_effort": "none", "messages": messages}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    headers = {k.lower(): v for k, v in r.getheaders()}
    raw = r.read()
    c.close()
    o = json.loads(raw)
    u = o.get("usage") or {}
    text = ""
    try:
        text = o["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        pass
    return {"s": round(time.time() - t0, 2), "status": r.status, "sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
            "text": text if len(text) <= 80 else text[:77] + "...", "prompt_tokens": u.get("prompt_tokens"),
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "prefix_status": headers.get("x-lunatic-prefix-status"),
            "cached_header": headers.get("x-lunatic-prefix-cached-tokens"),
            "miss_reason": headers.get("x-lunatic-prefix-miss-reason")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8109)
    ap.add_argument("--tokens", type=int, default=19000)
    ap.add_argument("--tag", default="x")
    a = ap.parse_args()
    n_lines = max(4, a.tokens // 35)
    doc = "\n".join(f"{i % 97:02d}. Note {i}: the {TOPICS[i % 8]} review for batch {i // 8} concluded with status {i % 7}; see record {i * 31 % 9973} for the appendix." for i in range(n_lines))
    system = {"role": "system", "content": "You are a careful assistant. Answer from the document only."}
    turn1 = {"role": "user", "content": f"Document:\n{doc}\n\nIn one sentence, what is the status of note 5?"}
    r1 = call(a.port, [system, turn1], 16)
    print(f"cold prompt: {r1['s']} s, {r1['prompt_tokens']} prompt tokens, cached {r1['cached']}, status {r1['prefix_status']}, reason {r1['miss_reason']}")
    turn2 = {"role": "user", "content": "Now list the status numbers of notes 10, 20 and 30 in one line."}
    a1 = {"role": "assistant", "content": "Note 5 concluded with a status recorded in the document."}
    r2 = call(a.port, [system, turn1, a1, turn2], 16)
    print(f"follow-up turn: {r2['s']} s, {r2['prompt_tokens']} prompt tokens, cached {r2['cached']} (header {r2['cached_header']}), status {r2['prefix_status']}, reason {r2['miss_reason']}")
    a2 = {"role": "assistant", "content": "10: 3; 20: 6; 30: 2."}
    turn3 = {"role": "user", "content": "And note 40?"}
    r3 = call(a.port, [system, turn1, a1, turn2, a2, turn3], 16)
    print(f"third turn: {r3['s']} s, {r3['prompt_tokens']} prompt tokens, cached {r3['cached']} (header {r3['cached_header']}), status {r3['prefix_status']}, reason {r3['miss_reason']}")
    json.dump({"cold": r1, "followup": r2, "third": r3, "lines": n_lines}, open(f"tmp/m2air/prefix-{a.tag}.json", "w"))


if __name__ == "__main__":
    main()
