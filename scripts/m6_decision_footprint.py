#!/usr/bin/env python3
"""Decision-model memory and latency rows: `serve <model> --ctx N`, then /v1/systemone at Q=1 and Q=8.

    scripts/m6_decision_footprint.py --model <gguf> --label <name> [--ctx 8192 32768] [--out rows.jsonl]

Reports warm ready time, `/usr/bin/time -l` maximum RSS and peak physical footprint, the system
swap-out delta across the run, and the server's `total_ms` for a one-question and an eight-question
call. `phys_footprint` excludes clean file-backed pages, so read RSS next to it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get("LUNATIC_BIN", os.path.join(REPO, "target", "release", "lunatic-local"))
STATE = {
    "ticket_id": "SUP-9042", "tier": "enterprise",
    "message": "Our card was charged $499 twice for the same invoice and our production key was "
               "suspended. We need a refund and an incident number.",
}
Q1 = {"is_duplicate": {"type": "noul", "instructions": "Is the user reporting a duplicate charge?"}}
Q8 = {
    **Q1,
    "owner": {"type": "choice", "instructions": "Which team should handle the refund?",
             "criteria": {"billing": "Refunds, invoices, duplicate charges", "sales": "New quotes"}},
    "urgency": {"type": "score", "instructions": "Ticket urgency", "criteria": ["Low", "Medium", "High"]},
    "refund_due": {"type": "noul", "instructions": "Is a refund warranted?"},
    "prod_impact": {"type": "noul", "instructions": "Is production affected?"},
    "channel": {"type": "choice", "instructions": "Support channel", "criteria": {"email": "Email", "phone": "Phone"}},
    "priority": {"type": "score", "instructions": "Priority", "criteria": ["P3", "P2", "P1"]},
    "needs_eng": {"type": "noul", "instructions": "Does engineering need to act?"},
}


def long_state(tokens: int) -> dict:
    """A state of roughly `tokens` tokens: repeated licence prose plus the ticket text."""
    base = open(os.path.join(REPO, "LICENSE"), encoding="utf-8").read().replace("\n", " ")
    text = (base * (tokens // 300 + 1))[: tokens * 4]
    return {**STATE, "message": text + " Ticket: " + STATE["message"]}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def swapouts() -> int:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    m = re.search(r"Swapouts:\s+(\d+)", out)
    return int(m[1]) if m else -1


def vm_totals(pid: int) -> dict:
    """Steady-state `vmmap -summary` totals and physical footprint while the server is idle."""
    out = subprocess.run(["vmmap", "-summary", str(pid)], capture_output=True, text=True).stdout
    tot = re.search(r"^TOTAL\s+([\d.]+)\s*([KMG]?)B?\s+([\d.]+)\s*([KMG]?)B?\s+([\d.]+)\s*([KMG]?)B?\s+\d+[KMG]?\s", out, re.M)
    fp = subprocess.run(["footprint", str(pid)], capture_output=True, text=True).stdout
    phys = re.search(r"phys_footprint:\s*(\d+)\s*([KMG]?B)", fp)
    swap = re.search(r"used = (\d+)\s*([KMG]?)\.", subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True).stdout)
    to_mb = lambda n, u: float(n) * 1024 if u == "G" else float(n) if u == "M" else float(n) / 1024
    return {"resident_mb_idle": round(to_mb(tot[3], tot[4]), 1) if tot else None,
            "dirty_mb_idle": round(to_mb(tot[5], tot[6]), 1) if tot else None,
            "phys_footprint_idle": to_mb(phys[1], phys[2][0]) if phys else None,
            "swap_used_mb_system": round(to_mb(swap[1], swap[2]), 1) if swap else None}


def call(port: int, questions: dict, state: dict = STATE) -> dict:
    body = json.dumps({"model": "default", "state": state, "questions": questions}).encode()
    t0 = time.time()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/systemone", data=body,
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.load(r)
    return {"wall_ms": round((time.time() - t0) * 1e3, 1),
            "answers": {k: v.get("noul", v.get("choice", v.get("score"))) for k, v in resp.get("answers", {}).items()}}


def run(model: str, ctx: int, state: dict = STATE) -> dict:
    port = free_port()
    so0 = swapouts()
    p = subprocess.Popen(["/usr/bin/time", "-l", BIN, "serve", model, "--ctx", str(ctx), "--host", "127.0.0.1",
                         "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                        start_new_session=True)
    try:
        t0 = time.time()
        ready = None
        while time.time() - t0 < 600:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                    if r.status == 200:
                        ready = round((time.time() - t0) * 1e3)
                        break
            except Exception:
                time.sleep(0.1)
        if ready is None:
            err = p.stderr.read()[-600:] if p.poll() is not None else "timeout"
            return {"label": os.path.basename(model), "ctx": ctx, "error": err}
        call(port, Q1, state)  # warm-up: pipelines, sidecar pages
        server_pid = int(subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout.split()[0])
        vm = vm_totals(server_pid)
        q1 = [call(port, Q1, state) for _ in range(3)] if QS[0] is Q1 else [{"wall_ms": None}]
        q8 = [call(port, qs, state) for _ in range(3)] if len(QS) == 2 or QS[0] is Q8 else [{"wall_ms": None, "answers": None}]
        so1 = swapouts()
        kids = subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout.split()
        for k in kids:  # signal the server only so the `time` wrapper still prints its totals
            os.kill(int(k), signal.SIGTERM)
        _, err = p.communicate(timeout=60)
        rss = re.search(r"(\d+)\s+maximum resident set size", err)
        fp = re.search(r"(\d+)\s+peak memory footprint", err)
        return {"label": os.path.basename(model), "ctx": ctx, "state_tokens": a.state_tokens if False else len(state["message"]) // 4, "ready_ms": ready,
                "max_rss_mb": round(int(rss[1]) / 1048576, 1) if rss else None,
                "peak_footprint_mb": round(int(fp[1]) / 1048576, 1) if fp else None,
                "swapout_pages_delta": (so1 - so0) if so0 >= 0 and so1 >= 0 else None,
                **vm,
                "q1_ms": min(x["wall_ms"] for x in q1), "q8_ms": min(x["wall_ms"] for x in q8),
                "q8_answers": q8[-1]["answers"]}
    finally:
        try:
            for k in subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout.split():
                os.kill(int(k), signal.SIGTERM)
            p.wait(timeout=30)
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", nargs="+", type=int, default=[8192, 32768])
    ap.add_argument("--state-tokens", type=int, default=0, help="pad the state to about this many tokens")
    ap.add_argument("--questions", choices=["q1", "q8", "both"], default="both")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    state = long_state(a.state_tokens) if a.state_tokens else STATE
    globals()["QS"] = {"q1": [Q1], "q8": [Q8], "both": [Q1, Q8]}[a.questions]
    rows = [run(a.model, c, state) for c in a.ctx]
    for r in rows:
        print(json.dumps(r))
    if a.out:
        with open(a.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
