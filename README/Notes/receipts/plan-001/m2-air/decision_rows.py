#!/usr/bin/env python3
"""Decision-8B rows on one Mac: load footprint by region, latency against state length,
Q=1/Q=2/Q=8 in both layouts, and prefix reuse. Usage:
  decision_rows.py --port 8107 --layout state_sees_no_questions --tag noq
Prints one JSON object per line into tmp/m2air/dec8b-rows-<tag>.jsonl."""
import argparse
import hashlib
import http.client
import json
import subprocess
import time

LINE = "agent: reading crates/serve/src/lib.rs to find where the prefix cache is consulted; no files changed yet. "


def call(port, text, questions):
    body = {"input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}], "questions": questions}
    t0 = time.time()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    c.request("POST", "/v1/decisions", body=json.dumps(body), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    raw = r.read()
    c.close()
    dt = time.time() - t0
    o = json.loads(raw)
    u = o.get("usage", {})
    d = u.get("input_tokens_details") or {}
    return {"http": r.status, "s": round(dt, 2), "input_tokens": u.get("input_tokens"),
            "cached_tokens": d.get("cached_tokens"), "cache_write_tokens": d.get("cache_write_tokens"),
            "answers": [(a.get("name"), round(a.get("probability", a.get("confidence", 0.0)), 6)) for a in o.get("answers", [])],
            "digest": hashlib.sha256(json.dumps(o.get("answers"), sort_keys=True).encode()).hexdigest()[:10]}


def mem(pid):
    out = {"footprint": None, "peak": None, "regions": {}}
    fp = subprocess.run(["footprint", str(pid)], capture_output=True, text=True, timeout=30).stdout
    for l in fp.splitlines():
        if "phys_footprint_peak" in l:
            out["peak"] = l.split()[-2] + " " + l.split()[-1]
        elif l.strip().startswith("phys_footprint:"):
            out["footprint"] = l.split()[-2] + " " + l.split()[-1]
    vm = subprocess.run(["vmmap", "--summary", "--resident", str(pid)], capture_output=True, text=True, timeout=60).stdout
    for l in vm.splitlines():
        for key in ("shared memory", "mapped file", "IOAccelerator", "Malloc Large", "TOTAL "):
            if l.startswith(key) or (key == "TOTAL " and l.startswith("TOTAL")):
                f = l.split()
                out["regions"][key.strip()] = f"{f[-7]} virtual {f[-6]} resident {f[-5]} dirty"
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--layout", default="state_sees_own_questions")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--pid", type=int, required=True)
    a = ap.parse_args()
    rows = []
    rec = {"layout": a.layout, "after_load": mem(a.pid)}
    print(json.dumps(rec), flush=True)
    rows.append(rec)
    for n_lines in (1, 6, 15, 30):
        text = "Transcript of an agent session:\n" + (LINE * n_lines)
        q1 = [{"type": "predicate", "name": "ok", "instructions": "Is the agent making progress?"}]
        q2 = [{"type": "predicate", "name": "ok", "instructions": "Is the agent stuck?"},
              {"type": "choice", "name": "who", "instructions": "Who is acting?", "choices": [{"value": "agent"}, {"value": "user"}]}]
        q8 = [{"type": "predicate", "name": f"p{i}", "instructions": f"Is the agent making progress? (check {i})"} for i in range(4)] + [
              {"type": "choice", "name": f"c{i}", "instructions": f"Who is acting? (check {i})",
               "choices": [{"value": "agent"}, {"value": "user"}]} for i in range(4)]
        for label, qs in (("Q1", q1), ("Q1_again", q1), ("Q2", q2), ("Q8", q8)):
            r = call(a.port, text, qs)
            rec = {"layout": a.layout, "state_lines": n_lines, "q": label, **r}
            print(json.dumps(rec), flush=True)
            rows.append(rec)
        rec = {"layout": a.layout, "state_lines": n_lines, "after": mem(a.pid)}
        print(json.dumps(rec), flush=True)
        rows.append(rec)
    with open(f"tmp/m2air/dec8b-rows-{a.tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
