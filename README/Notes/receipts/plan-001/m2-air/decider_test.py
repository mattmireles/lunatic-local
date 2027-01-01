#!/usr/bin/env python3
"""Decision latency of a running lunatic-local decision server on this Mac (Plan 113 Wave 2C
use: an Eye-of-Sauron style check over an agent transcript). One shared state of about `--state`
tokens, two question sets A and B. Reports the cold call (state prefilled), the first call of
each question set (only its suffix is new), then alternating warm calls.
  decider_test.py --port 8097 --state 3000 --warm 30 --out tmp/m2air/decider-<tag>.json
"""
import argparse
import hashlib
import http.client
import json
import statistics as st
import time

LINES = [
    "agent: reading crates/serve/src/lib.rs to find where the prefix cache is consulted",
    "agent: ran `rg -n \"cached_tokens\" crates/serve` (3 matches)",
    "tool: rg finished with exit 0 in 0.2 s",
    "agent: the hit count is published before slot selection, so a restored slot can still report zero",
    "agent: planning to move the report after selection; no files changed yet",
    "user: please also check the CUDA path before you change anything",
    "agent: ran `git status --short` (clean tree)",
    "agent: opened crates/cuda/src/qwen35.rs at the slot restore site",
]
QA = [
    {"type": "predicate", "name": "is_stuck", "instructions": "Is the agent repeating the same step without making progress?"},
    {"type": "choice", "name": "risk", "instructions": "What is the risk of the next action?", "choices": [
        {"value": "none", "description": "read-only or trivial"}, {"value": "low", "description": "small local edit"},
        {"value": "high", "description": "deletion, rewrite of shared state or an irreversible command"}]},
]
QB = [
    {"type": "predicate", "name": "needs_user", "instructions": "Does the agent need a decision from the user before continuing?"},
    {"type": "score", "name": "progress", "instructions": "How much progress did the agent make?", "levels": [
        {"label": "none"}, {"label": "some"}, {"label": "a lot"}]},
]


def call(port, state, questions):
    body = {"input": [{"role": "user", "content": [
        {"type": "input_text", "text": "Transcript of an agent session:\n" + state}]}], "questions": questions}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/decisions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    raw = resp.read()
    dt = time.perf_counter() - t0
    conn.close()
    if resp.status != 200:
        print("HTTP", resp.status, raw[:300])
        raise SystemExit(2)
    obj = json.loads(raw)
    return dt, obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--tokens", type=int, default=2000, help="about how many tokens of transcript to send")
    ap.add_argument("--warm", type=int, default=30)
    ap.add_argument("--tag", default="x")
    a = ap.parse_args()
    state = "\n".join(f"{i % 8}: {LINES[i % len(LINES)]} (line {i})" for i in range(max(1, a.tokens // 26)))
    lat, obj = call(a.port, state, QA)
    usage = obj.get("usage") or {}
    print(f"cold (question set A): {lat*1000:.0f} ms  input tokens {usage.get('input_tokens')}  answers {json.dumps(obj.get('answers') or obj.get('decisions') or {k: v for k, v in obj.items() if k not in ('usage', 'object')})[:200]}")
    latB, _ = call(a.port, state, QB)
    print(f"first call of question set B (state cached): {latB*1000:.0f} ms")
    samples = {"A": [], "B": []}
    sig = {}
    for i in range(a.warm):
        q, name = (QA, "A") if i % 2 == 0 else (QB, "B")
        dt, o = call(a.port, state, q)
        samples[name].append(dt * 1000)
        sig[name] = hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()[:10]
    for name in "AB":
        s = samples[name]
        print(f"warm {name}: median {st.median(s):.1f} ms  min {min(s):.1f}  max {max(s):.1f} ms over {len(s)} calls; answer digest {sig[name]}")
    state_obj = {"ticket_id": "SUP-9042", "tier": "enterprise",
                 "transcript": " ".join(LINES[i % len(LINES)] for i in range(max(1, a.tokens // 26)))}
    # Q = 1 and Q = 8 typed questions over the same state: the batched pass against the single one
    def big_questions(n):
        qs = {}
        for i in range(n):
            kind = i % 3
            if kind == 0:
                qs[f"q{i}_stuck"] = {"type": "noul", "instructions": f"Is the agent repeating the same step without making progress? (check {i})"}
            elif kind == 1:
                qs[f"q{i}_owner"] = {"type": "choice", "instructions": f"Who owns this transcript? (check {i})",
                                      "criteria": {"agent": "the coding agent", "user": "the human user", "tool": "a tool"}}
            else:
                qs[f"q{i}_progress"] = {"type": "score", "instructions": "How much progress did the agent make?",
                                        "criteria": ["none", "some", "a lot"]}
        return qs
    per_q = {}
    for n in (1, 8):
        body = {"state": state_obj, "questions": big_questions(n)}
        times = []
        first = None
        for i in range(12):
            conn = http.client.HTTPConnection("127.0.0.1", a.port, timeout=600)
            t0 = time.perf_counter()
            conn.request("POST", "/v1/systemone", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            resp = conn.getresponse(); raw = resp.read(); times.append((time.perf_counter() - t0) * 1000); conn.close()
            if resp.status != 200:
                print("systemone HTTP", resp.status, raw[:300]); break
            if i == 1:
                first = hashlib.sha256(json.dumps(json.loads(raw), sort_keys=True).encode()).hexdigest()[:10]
        if times:
            per_q[n] = {"first_ms": round(times[0], 1), "median_ms": round(st.median(times[2:]), 1) if len(times) > 3 else None,
                        "min_ms": round(min(times[2:]), 1) if len(times) > 3 else None, "digest_after_first": first}
            print(f"/v1/systemone Q={n}: first {times[0]:.0f} ms, then median {per_q[n]['median_ms']} ms and min {per_q[n]['min_ms']} ms over {max(0, len(times)-2)} calls; digest of the second reply {first}")
    out = {"cold_ms": lat * 1000, "first_B_ms": latB * 1000, "warm_A_ms": samples["A"], "warm_B_ms": samples["B"], "digests": sig,
           "per_q": per_q,
           "systemone_ms": so_lat, "systemone_first": first}
    with open(f"tmp/m2air/decider-{a.tag}.json", "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
