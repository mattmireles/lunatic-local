#!/usr/bin/env python3
"""Frozen-prompt parity set for the server: greedy and seeded replies, with and without the
drafter, printed as SHA-256 prefixes so two servers can be compared line by line.

  attn_parity.py --port 8109 --tag plain
"""
import argparse
import hashlib
import http.client
import json

PROMPTS = [
    "Explain unified memory in two sentences.",
    "Write a Python one-liner to reverse a list, then explain it.",
    "List the first twelve prime numbers.",
    "Dear team, write a three-line status update for a billing fix that shipped today.",
    "What is 17 * 23? Show the arithmetic.",
    "Translate 'the warehouse closes at noon on Fridays' into German.",
]


def chat(port, messages, max_tokens, temperature, seed, effort):
    body = {"model": "default", "messages": messages, "max_tokens": max_tokens, "stream": False,
            "reasoning_effort": effort}
    if temperature is not None:
        body["temperature"] = temperature
    if seed is not None:
        body["seed"] = seed
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    c.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    raw = r.read()
    c.close()
    if r.status != 200:
        return None, f"HTTP {r.status} {raw[:80]!r}"
    o = json.loads(raw)
    m = o["choices"][0]["message"]
    # Thinking replies carry their text in reasoning_content; hash both parts.
    r = m.get("reasoning_content") or ""
    c = m.get("content") or ""
    u = o.get("usage") or {}
    return r + "\n--\n" + c + "\n##\n" + f"prompt {u.get('prompt_tokens')} cached {(u.get('prompt_tokens_details') or {}).get('cached_tokens')} completion {u.get('completion_tokens')} finish {o['choices'][0].get('finish_reason')} reasoning {hashlib.sha256(r.encode()).hexdigest()[:16]} content {hashlib.sha256(c.encode()).hexdigest()[:16]}", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8109)
    ap.add_argument("--tag", default="x")
    ap.add_argument("--index", type=int, default=-1)
    ap.add_argument("--mode", default="")
    ap.add_argument("--max-tokens", type=int, default=0)
    a = ap.parse_args()
    if a.index >= 0:
        p = PROMPTS[a.index]
        temp, seed, effort = {"greedy": (0.0, None, "none"), "seeded": (0.6, 1234 + a.index, "none"),
                              "greedy-think": (0.0, None, "low"), "seeded-think": (0.6, 777 + a.index, "low")}[a.mode]
        text, err = chat(a.port, [{"role": "system", "content": "You are a precise coding assistant."},
                                  {"role": "user", "content": p}], a.max_tokens or (512 if effort != "none" else 192), temp, seed, effort)
        print(f"{a.tag} {a.index} {a.mode}: {err if err else hashlib.sha256(text.encode()).hexdigest()[:16]}", flush=True)
        return
    for i, p in enumerate(PROMPTS):
        for name, temp, seed, effort in [("greedy", 0.0, None, "none"), ("seeded", 0.6, 1234 + i, "none"),
                                         ("greedy-think", 0.0, None, "low"), ("seeded-think", 0.6, 777 + i, "low")]:
            text, err = chat(a.port, [{"role": "system", "content": "You are a precise coding assistant."},
                                      {"role": "user", "content": p}], a.max_tokens or (512 if effort != "none" else 192), temp, seed, effort)
            if err:
                print(f"{a.tag} {i} {name}: {err}")
                continue
            print(f"{a.tag} {i} {name}: {len(text)} chars {hashlib.sha256(text.encode()).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
