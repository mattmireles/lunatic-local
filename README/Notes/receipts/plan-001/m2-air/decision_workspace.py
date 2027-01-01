#!/usr/bin/env python3
"""Decision-8B workspace against request length: after each request the process's footprint,
peak and resident total are read, so the growth to the next power of two can be followed.

  decision_workspace.py --port 8109 --pid 1234
"""
import argparse
import http.client
import json
import subprocess
import time

LINE = "agent: reading crates/serve/src/lib.rs to find where the prefix cache is consulted; no files changed yet. "


def memory(pid):
    fp = subprocess.run(["footprint", str(pid)], capture_output=True, text=True, timeout=30).stdout
    vm = subprocess.run(["vmmap", "--summary", "--resident", str(pid)], capture_output=True, text=True, timeout=60).stdout
    now = next((l.split()[-2] + " " + l.split()[-1] for l in fp.splitlines() if l.strip().startswith("phys_footprint:")), "?")
    peak = next((l.split()[-2] + " " + l.split()[-1] for l in fp.splitlines() if "phys_footprint_peak" in l), "?")
    total = next((l.split()[3] + " " + l.split()[4] for l in vm.splitlines() if l.startswith("TOTAL ")), "?")
    return now, peak, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8109)
    ap.add_argument("--pid", type=int, required=True)
    a = ap.parse_args()
    print(f"after load: footprint {memory(a.pid)}", flush=True)
    for lines in (38, 76, 152):
        text = "Transcript of an agent session:\n" + (LINE * lines)
        body = {"input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}],
                "questions": [{"type": "predicate", "name": "ok", "instructions": "Is the agent making progress?"}]}
        t0 = time.time()
        c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=900)
        c.request("POST", "/v1/decisions", body=json.dumps(body), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        raw = r.read()
        c.close()
        u = json.loads(raw).get("usage", {}) if r.status == 200 else {}
        time.sleep(3)
        print(f"request of {u.get('input_tokens')} input tokens: {time.time() - t0:.1f} s, HTTP {r.status}; then footprint {memory(a.pid)}", flush=True)


if __name__ == "__main__":
    main()
