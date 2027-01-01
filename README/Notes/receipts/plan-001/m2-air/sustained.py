#!/usr/bin/env python3
"""Fanless-sustained decode timing against a running lunatic-local server.

Sends sequential greedy replies and stamps every SSE chunk arrival on the
client (loopback). Reports decode tok/s per reply and per session third
(cold, warm, sustained) plus macOS thermal state samples. stdlib only.

  python3 sustained.py --port 8091 --replies 8 --max-tokens 1024 --out sustained.json
"""
import argparse
import http.client
import json
import subprocess
import sys
import threading
import time

TOPICS = ["bicycle", "rainbow", "compiler", "battery", "airport", "immune system",
          "harbor", "telescope", "forest", "engine", "printing press", "coral reef"]


def thermal_state():
    """0 nominal, 1 fair, 2 serious, 3 critical (ProcessInfo.thermalState)."""
    out = subprocess.run(
        ["swift", "-e", "import Foundation; print(ProcessInfo.processInfo.thermalState.rawValue)"],
        capture_output=True, text=True, timeout=60)
    return (out.stdout or "?").strip()


class ThermalSampler(threading.Thread):
    def __init__(self, every=3.0):
        super().__init__(daemon=True)
        self.every, self.samples, self.stop = every, [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            self.samples.append([round(time.time(), 1), thermal_state()])
            self.stop.wait(self.every)


def one_reply(port, max_tokens, prompt):
    body = {"temperature": 0.0, "max_tokens": max_tokens, "stream": True,
            "reasoning_effort": "none", "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": "Reply with plain prose only."},
                         {"role": "user", "content": prompt}]}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(),
                 headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    resp = conn.getresponse()
    if resp.status != 200:
        print("HTTP", resp.status, resp.read()[:300], file=sys.stderr)
        sys.exit(2)
    stamps, usage, ttft = [], None, None  # stamps: (seconds since t0, chars in this delta)
    while True:
        line = resp.readline()
        if not line:
            break
        now = time.perf_counter() - t0
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        obj = json.loads(payload)
        if obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices") or []:
            text = ((ch.get("delta") or {}).get("content") or "")
            if text:
                ttft = ttft if ttft is not None else now
                stamps.append((now, len(text)))
    conn.close()
    return {"ttft_s": ttft, "stamps": stamps, "usage": usage}


def tok_s(stamps):
    """Tokens over the span of the chunk arrivals; chunk weights are tokens (see token_weights)."""
    if len(stamps) < 2:
        return 0.0
    return sum(c for _, c in stamps) / (stamps[-1][0] - stamps[0][0])


def token_weights(stamps, n_tokens):
    """Spread the reply's `n_tokens` evenly over its chunk arrivals (a client cannot count
    tokens per SSE chunk); returns (arrival time, tokens) pairs."""
    return [(t, n_tokens / len(stamps)) for t, _ in stamps] if stamps else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--replies", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    thermal = ThermalSampler()
    thermal.start()
    session_t0 = time.perf_counter()
    replies = []
    for i in range(args.replies):
        prompt = (f"Session {i}. Write a long, plain-prose explanation of how a {TOPICS[i % len(TOPICS)]} "
                  f"works, in at least {args.max_tokens} words, with no headings and no lists.")
        r = one_reply(args.port, args.max_tokens, prompt)
        replies.append(r)
        u = r["usage"] or {}
        print(f"reply {i}: ttft {r['ttft_s'] and round(r['ttft_s']*1000,1)} ms  "
              f"decode {(((r['usage'] or {}).get('completion_tokens') or 0) / max(1e-9, r['stamps'][-1][0] - r['stamps'][0][0]) if len(r['stamps']) > 1 else 0):.2f} tok/s  "
              f"completion {u.get('completion_tokens')} tok  "
              f"prompt {u.get('prompt_tokens')} cached {(u.get('prompt_tokens_details') or {}).get('cached_tokens')}  "
              f"thermal {thermal.samples[-1][1] if thermal.samples else '?'}", flush=True)
    session_s = time.perf_counter() - session_t0
    thermal.stop.set()
    thermal.join(timeout=10)

    # session-clock stamps: each reply's stamps offset by its start
    all_stamps, offset = [], 0.0
    for r in replies:
        if not r["stamps"]:
            continue
        n_tok = (r["usage"] or {}).get("completion_tokens") or 0
        all_stamps.extend((t - r["stamps"][0][0] + offset, c) for t, c in token_weights(r["stamps"], n_tok))
        offset += r["stamps"][-1][0] - r["stamps"][0][0]
    span = offset
    thirds = []
    for k in range(3):
        a, b = span * k / 3, span * (k + 1) / 3
        part = [(t, c) for t, c in all_stamps if a <= t < b]
        thirds.append({"third": ["cold", "warm", "sustained"][k], "tok_s": round(tok_s(part), 2),
                       "seconds": round(b - a, 2)})
    levels = [int(s[1]) for s in thermal.samples if str(s[1]).isdigit()]
    summary = {"span_s": round(span, 2), "thirds": thirds, "thermal_max": max(levels, default=None),
               "thermal_samples": thermal.samples}
    print(json.dumps(summary, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"summary": summary, "replies": [{"ttft_s": r["ttft_s"], "usage": r["usage"],
                                                        "tok_s": ((r["usage"] or {}).get("completion_tokens") or 0) / max(1e-9, r["stamps"][-1][0] - r["stamps"][0][0]) if len(r["stamps"]) > 1 else 0.0,
                                                        "stamps": r["stamps"]} for r in replies]}, f)


if __name__ == "__main__":
    main()
