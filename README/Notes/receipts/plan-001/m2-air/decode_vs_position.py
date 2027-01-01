#!/usr/bin/env python3
"""Decode rate against context position through the real server.

For each position a fresh conversation is prefilled to about that many tokens and then decodes
160 tokens; a short-context reply (about 60 prompt tokens) is measured right before and right after
each position so a GPU that slows under sustained load can be told from a position effect.

  decode_vs_position.py --port 8109 --positions 1000,4000,8000,16000 --tag x
"""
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
    first = last = None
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
                first = first or now
                last = now
    c.close()
    u = usage or {}
    return {"ttft_s": round(first - t0, 2) if first else None,
            "prompt_tokens": u.get("prompt_tokens"), "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "completion_tokens": u.get("completion_tokens"),
            "decode_tok_s": round((u.get("completion_tokens") or 0) / (last - first), 2) if first and last and last > first else None}


def long_doc(tokens):
    n = max(4, tokens // 55)
    return "\n".join(f"{i % 97:02d}. Note {i}: the {TOPICS[i % 8]} review for batch {i // 8} concluded with status {i % 7}; see record {i * 31 % 9973} for the appendix." for i in range(n))


def short(port, i):
    sys_msg = {"role": "system", "content": "You are a careful assistant."}
    q = {"role": "user", "content": f"Session {i}. Explain in plain prose how a {TOPICS[i % 8]} works, in about 150 words."}
    return stream(port, [sys_msg, q], 128)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8109)
    ap.add_argument("--positions", default="1000,4000,8000,16000")
    ap.add_argument("--tag", default="x")
    a = ap.parse_args()
    rows = []
    for i, pos in enumerate([int(p) for p in a.positions.split(",")]):
        before = short(a.port, i)
        doc = long_doc(pos)
        msgs = [{"role": "system", "content": "You are a careful assistant. Answer from the document only."},
                {"role": "user", "content": f"Document:\n{doc}\n\nThen write a 150-word summary of what the document contains."}]
        at = stream(a.port, msgs, 160)
        after = short(a.port, i + 50)
        row = {"position": at["prompt_tokens"], "ttft_s": at["ttft_s"], "decode_tok_s": at["decode_tok_s"],
               "short_before_tok_s": before["decode_tok_s"], "short_after_tok_s": after["decode_tok_s"]}
        rows.append(row)
        print(json.dumps(row), flush=True)
        time.sleep(20)
    json.dump(rows, open(f"tmp/m2air/decode-vs-position-{a.tag}.json", "w"))


if __name__ == "__main__":
    main()
