#!/usr/bin/env python3
"""Sustained decode against a running lunatic-local server under three duty cycles.

For each gap, 64-token greedy replies are sent back to back for `--seconds` with `gap`
seconds of idle between them. Reports tokens per second of wall time (gaps included) for
the whole run and for its second half, so a GPU that slows under continuous load can be
compared with one that gets short pauses.

  duty_cycle.py --port 8098 --seconds 210 --gaps 0,1,2 --idle 60 --out tmp/m2air/duty.json
"""
import argparse
import hashlib
import http.client
import json
import time

TOPICS = ["bicycle", "rainbow", "compiler", "battery", "airport", "immune system", "harbor", "telescope"]


def one(port, prompt):
    body = {"temperature": 0.0, "max_tokens": 64, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": prompt}]}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(),
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    raw = resp.read()
    wall = time.perf_counter() - t0
    conn.close()
    if resp.status != 200:
        raise SystemExit(f"HTTP {resp.status} {raw[:200]}")
    obj = json.loads(raw)
    n = (obj.get("usage") or {}).get("completion_tokens") or 0
    text = obj["choices"][0]["message"].get("content") or ""
    return n, wall, hashlib.sha256(text.encode()).hexdigest()[:10]


def phase(port, gap, seconds, topic_start):
    t_end = time.perf_counter() + seconds
    rows = []
    i = topic_start
    while time.perf_counter() < t_end:
        prompt = f"Session {i}. In one short paragraph, what is a {TOPICS[i % len(TOPICS)]}? Vary the wording each time; item {i}."
        n, wall, h = one(port, prompt)
        rows.append((time.perf_counter(), n, wall, h))
        i += 1
        if gap:
            time.sleep(gap)
    span = rows[-1][0] + rows[-1][2] - rows[0][0]
    total = sum(r[1] for r in rows)
    half = span / 2
    late = [r for r in rows if r[0] - rows[0][0] >= half]
    late_n = sum(r[1] for r in late)
    late_span = (late[-1][0] + late[-1][2]) - late[0][0] if len(late) > 1 else 0
    busy = sum(r[2] for r in rows)
    return {"gap_s": gap, "replies": len(rows), "tokens": total, "wall_s": span,
            "tok_per_wall_s": total / span, "busy_fraction": busy / span,
            "tok_per_busy_s": total / busy, "late_tok_per_busy_s": late_n / late_span if late_span else 0,
            "distinct_texts": len({r[3] for r in rows})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--seconds", type=int, default=210)
    ap.add_argument("--gaps", default="0,1,2")
    ap.add_argument("--idle", type=int, default=60)
    ap.add_argument("--out", default="tmp/m2air/duty.json")
    a = ap.parse_args()
    res = []
    topic = 0
    for g in [float(x) for x in a.gaps.split(",")]:
        # one warm-up reply so model load and pipeline compilation are not counted
        one(a.port, f"Warm up. One sentence about {TOPICS[0]}.")
        r = phase(a.port, g, a.seconds, topic)
        topic += 1000
        res.append(r)
        print(f"gap {g:.0f} s: {r['replies']} replies, {r['tokens']} tokens in {r['wall_s']:.0f} s = "
              f"{r['tok_per_wall_s']:.2f} tok/s of wall time (busy {r['busy_fraction']*100:.0f} percent, "
              f"{r['tok_per_busy_s']:.2f} tok/s while busy, late {r['late_tok_per_busy_s']:.2f}); "
              f"{r['distinct_texts']} distinct texts", flush=True)
        time.sleep(a.idle)
    with open(a.out, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
