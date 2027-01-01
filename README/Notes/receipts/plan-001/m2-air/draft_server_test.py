#!/usr/bin/env python3
"""Greedy replies from a running lunatic-local server, saved for a plain-versus-drafter
comparison. Non-streaming, temperature 0, thinking off. Writes JSON: [{prompt, text, tokens,
wall_s}].  draft_server_test.py --port 8095 --tag draft --out tmp/m2air/draft-<tag>.json"""
import argparse
import hashlib
import http.client
import json
import time

PROMPTS = [
    "Explain how a bicycle works, in plain prose.",
    "Write a Python function that returns the n-th Fibonacci number, then explain it.",
    "List five practical ways to reduce the energy a home uses, with one sentence each.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--tag", default="x")
    ap.add_argument("--max-tokens", type=int, default=512)
    a = ap.parse_args()
    rows = []
    for p in PROMPTS:
        body = {"temperature": 0.0, "max_tokens": a.max_tokens, "reasoning_effort": "none",
                "messages": [{"role": "user", "content": p}]}
        conn = http.client.HTTPConnection("127.0.0.1", a.port, timeout=600)
        t0 = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read()
        wall = time.perf_counter() - t0
        conn.close()
        if resp.status != 200:
            print("HTTP", resp.status, raw[:300])
            raise SystemExit(2)
        obj = json.loads(raw)
        text = obj["choices"][0]["message"].get("content") or ""
        u = obj.get("usage") or {}
        n = u.get("completion_tokens") or 0
        rows.append({"prompt": p, "text": text, "tokens": n, "wall_s": round(wall, 3),
                     "tok_s": round(n / wall, 2) if wall else 0,
                     "sha": hashlib.sha256(text.encode()).hexdigest()[:12]})
        print(f"{a.tag}: {n} tokens in {wall:.2f} s = {n / wall:.2f} tok/s  sha {rows[-1]['sha']}  finish {obj['choices'][0].get('finish_reason')}")
    with open(f"tmp/m2air/draft-{a.tag}.json", "w") as f:
        json.dump(rows, f)


if __name__ == "__main__":
    main()
