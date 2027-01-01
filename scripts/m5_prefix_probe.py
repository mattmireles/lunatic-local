#!/usr/bin/env python3
"""Prefix reuse of a follow-up turn on a long conversation (M5 probe).

Adapted from the M2 Air Plan 001 receipt. The second and third requests append
a turn to the same document, so `usage.prompt_tokens_details.cached_tokens`
and the `X-Lunatic-Prefix-*` headers show whether the GPU history bank kept
the long conversation. Start `serve` first.
"""
import argparse, http.client, json, time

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
    text = (o.get("choices") or [{}])[0].get("message", {}).get("content", "")
    return {"s": round(time.time() - t0, 2), "status": r.status, "prompt_tokens": u.get("prompt_tokens"),
            "text": text,
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "prefix_status": headers.get("x-lunatic-prefix-status"),
            "cached_header": headers.get("x-lunatic-prefix-cached-tokens"),
            "miss_reason": headers.get("x-lunatic-prefix-miss-reason")}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8109)
    ap.add_argument("--tokens", type=int, default=19000)
    ap.add_argument("--tag", default="m5")
    ap.add_argument("--out", default="/tmp/m5-prefix.json")
    a = ap.parse_args()
    n_lines = max(4, a.tokens // 35)
    doc = "\n".join(f"{i % 97:02d}. Note {i}: the {TOPICS[i % 8]} review for batch {i // 8} concluded with status {i % 7}; see record {i * 31 % 9973} for the appendix." for i in range(n_lines))
    system = {"role": "system", "content": "You are a careful assistant. Answer from the document only."}
    turn1 = {"role": "user", "content": f"Document:\n{doc}\n\nIn one sentence, what is the status of note 5?"}
    r1 = call(a.port, [system, turn1], 16)
    print(f"cold prompt: {r1['s']} s, {r1['prompt_tokens']} prompt tokens, cached {r1['cached']}, status {r1['prefix_status']}, reason {r1['miss_reason']}")
    turn2 = {"role": "user", "content": "Now list the status numbers of notes 10, 20 and 30 in one line."}
    a1 = {"role": "assistant", "content": r1["text"]}
    r2 = call(a.port, [system, turn1, a1, turn2], 16)
    print(f"follow-up turn: {r2['s']} s, {r2['prompt_tokens']} prompt tokens, cached {r2['cached']} (header {r2['cached_header']}), status {r2['prefix_status']}, reason {r2['miss_reason']}")
    a2 = {"role": "assistant", "content": r2["text"]}
    turn3 = {"role": "user", "content": "And note 40?"}
    r3 = call(a.port, [system, turn1, a1, turn2, a2, turn3], 16)
    print(f"third turn: {r3['s']} s, {r3['prompt_tokens']} prompt tokens, cached {r3['cached']} (header {r3['cached_header']}), status {r3['prefix_status']}, reason {r3['miss_reason']}")
    json.dump({"cold": r1, "followup": r2, "third": r3, "lines": n_lines}, open(a.out, "w"))

if __name__ == "__main__":
    main()
