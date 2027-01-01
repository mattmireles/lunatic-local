#!/usr/bin/env python3
"""Compare greedy text between two engine settings of one server binary over a frozen prompt set.

    scripts/m6_attn_parity.py --bin <lunatic-local> --env LUNATIC_ATTN_NAX --values 0 1 --model <gguf>

Starts the server twice (once per value of the environment variable, alternating a second time),
answers every prompt twice per arm, and reports for each prompt whether the arms agree, the first
differing character, and whether each arm repeats itself.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import time
import urllib.request

PROMPTS = [
    ("code", "Write a Python function that returns the n-th Fibonacci number using memoization, with a docstring."),
    ("code", "Write a TypeScript function that debounces another function, with comments."),
    ("code", "Explain what this regex does, then rewrite it in Python: ^(https?://)?(www\\.)?([\\w-]+\\.)+[\\w]{2,}"),
    ("json", "Return a JSON object with keys name, age, email and city for a fictional user. Output only JSON."),
    ("json", "List five European capitals as a JSON array of objects with country and capital. Output only JSON."),
    ("json", "Return JSON {\"ok\": true, \"items\": [three integers]} and nothing else."),
    ("prose", "Explain why the sky is blue in two paragraphs."),
    ("prose", "Write a four-line poem about rain on a tin roof."),
    ("prose", "Summarise the causes of the 1929 stock market crash in three sentences."),
    ("chat", "What is the capital of Australia, and why is it not Sydney? Answer in two sentences."),
    ("chat", "Give three tips for writing clear commit messages."),
    ("short", "What is 17 times 23? Answer with the number only."),
]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def chat(port: int, text: str, max_tokens: int) -> str:
    body = json.dumps({"model": "default", "reasoning_effort": "none", "temperature": 0, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": text}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def run_arm(binary: str, model: str, env_name: str, value: str, ctx: int, max_tokens: int) -> dict:
    env = {**os.environ, env_name: value}
    port = free_port()
    p = subprocess.Popen([binary, "serve", model, "--ctx", str(ctx), "--host", "127.0.0.1",
                          "--port", str(port), "--no-draft"], env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        t0 = time.time()
        while time.time() - t0 < 600:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.1)
        out = {}
        for name, text in PROMPTS:
            a = chat(port, text, max_tokens)
            b = chat(port, text, max_tokens)
            out[name + "|" + text[:40]] = (a, a == b)
        return out
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=60)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--env", required=True)
    ap.add_argument("--values", nargs=2, default=["0", "1"])
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=96)
    a = ap.parse_args()
    arms = {}
    for v in a.values:  # each arm twice, alternating
        for i, res in enumerate(run_arm(a.bin, a.model, a.env, v, a.ctx, a.max_tokens).values()):
            arms.setdefault(v, {})[i] = res
    same = 0
    for i, (name, text) in enumerate(PROMPTS):
        (x, x_repeat), (y, y_repeat) = arms[a.values[0]][i], arms[a.values[1]][i]
        first = next((j for j, (c, d) in enumerate(zip(x, y)) if c != d), None)
        same += first is None and len(x) == len(y)
        print(json.dumps({"prompt": name, "identical": first is None and len(x) == len(y),
                          "first_diff_char": first, "len": [len(x), len(y)],
                          "self_repeat": [x_repeat, y_repeat],
                          "sha": [hashlib.sha256(x.encode()).hexdigest()[:10], hashlib.sha256(y.encode()).hexdigest()[:10]]}))
    print(json.dumps({"identical": same, "of": len(PROMPTS)}))


if __name__ == "__main__":
    main()
