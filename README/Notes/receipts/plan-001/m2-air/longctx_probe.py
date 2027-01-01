#!/usr/bin/env python3
"""Long-context probe against a running chat server: a cold long prompt (time to the first token
and to a short answer), a follow-up turn on the same conversation (cache hit, first-token time),
then a longer reply at that position (decode rate)."""
import argparse
import http.client
import json
import time

TOPICS = ["bicycle", "rainbow", "compiler", "battery", "airport", "immune system", "harbor", "telescope"]


def stream(port, messages, max_tokens):
    body = {"temperature": 0.0, "max_tokens": max_tokens, "stream": True, "reasoning_effort": "none",
            "stream_options": {"include_usage": True}, "messages": messages}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    first = None
    last = None
    n = 0
    usage = None
    while True:
        line = r.readline()
        if not line:
            break
        now = time.time()
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        o = json.loads(payload)
        if o.get("usage"):
            usage = o["usage"]
        for ch in o.get("choices") or []:
            if (ch.get("delta") or {}).get("content"):
                n += 1
                if first is None:
                    first = now
                last = now
    c.close()
    u = usage or {}
    return {"http": r.status, "ttft_s": round(first - t0, 2) if first else None, "total_s": round(time.time() - t0, 2),
            "chunks": n, "prompt_tokens": u.get("prompt_tokens"),
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "completion_tokens": u.get("completion_tokens"),
            "decode_s": round(last - first, 2) if first and last else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8109)
    ap.add_argument("--tokens", type=int, default=8000)
    ap.add_argument("--tag", default="x")
    a = ap.parse_args()
    n_lines = max(4, a.tokens // 55)
    doc = "\n".join(f"{i % 97:02d}. Note {i}: the {TOPICS[i % 8]} review for batch {i // 8} concluded with status {i % 7}; see record {i * 31 % 9973} for the appendix." for i in range(n_lines))
    sys_msg = {"role": "system", "content": "You are a careful assistant. Answer from the document only."}
    user1 = {"role": "user", "content": f"Document:\n{doc}\n\nIn one sentence, what is the status of note 5?"}
    r1 = stream(a.port, [sys_msg, user1], 16)
    pt = r1["prompt_tokens"] or 0
    print(f"  cold long prompt: {r1['ttft_s']} s to first token, {r1['total_s']} s total; prompt {pt} tokens, cached {r1['cached']}; prefill about {round(pt / max(1e-9, r1['ttft_s']))} tok/s; answer chunks {r1['chunks']}")
    asst = {"role": "assistant", "content": "Note 5 concluded with a status recorded in the document."}
    user2 = {"role": "user", "content": "Now list the status numbers of notes 10, 20 and 30 in one line."}
    r2 = stream(a.port, [sys_msg, user1, asst, user2], 16)
    print(f"  follow-up turn: {r2['ttft_s']} s to first token, {r2['total_s']} s total; prompt {r2['prompt_tokens']} tokens, cached {r2['cached']}")
    user3 = {"role": "user", "content": "Finally, write a 200-word summary of what the document contains."}
    r3 = stream(a.port, [sys_msg, user1, asst, user2, {"role": "assistant", "content": "10: 3; 20: 6; 30: 2."}, user3], 160)
    dec = f"{r3['completion_tokens'] / r3['decode_s']:.2f}" if r3.get("decode_s") else "?"
    print(f"  long reply at that position: {r3['ttft_s']} s to first token, {r3['completion_tokens']} tokens in {r3['decode_s']} s of decode = {dec} tok/s; prompt {r3['prompt_tokens']} tokens, cached {r3['cached']}")
    json.dump({"cold": r1, "followup": r2, "reply": r3}, open(f"tmp/m2air/lc-{a.tag}.json", "w"))


if __name__ == "__main__":
    main()
