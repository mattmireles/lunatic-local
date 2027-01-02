#!/usr/bin/env python3
"""One uniform HTTP scoreboard row for an LLM checkpoint on this Mac.

Starts `lunatic-local serve` under `/usr/bin/time -l`, waits for readiness,
sends fixed prompts, and reports decode rate against the byte floor
(model file bytes / streaming read bandwidth), first-token latency, startup
time and peak memory. Every family goes through the same HTTP surface, so rows
are comparable across engines.

    scripts/m6_scoreboard.py --model tmp/m6/models/hy-mt3/Hy-MT3-1.8B-Q4_K_M.gguf \\
        --label hy-mt3-q4km [--serve-arg --no-draft] [--bw-gbps 156] [--out rows.jsonl]

`--bytes` overrides the per-token weight bytes (MoE active experts, looped
models); the default is the checkpoint file size.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get("LUNATIC_BIN", os.path.join(REPO, "target", "release", "lunatic-local"))

# Deterministic prompts. LONG is ~800 tokens of repository text.
LONG = (open(os.path.join(REPO, "LICENSE"), encoding="utf-8").read() * 3)[:4200] + (
    "\n\nSummarise the licence above in three sentences and list three of its conditions."
)
SHORT = "What is the capital of France, and what is one famous museum there? Answer briefly."
CODE = "Write a Python function that returns the n-th Fibonacci number using memoization, with a docstring."
PROSE = "Explain why the sky is blue in two paragraphs."


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def chat(port: int, text: str, max_tokens: int = 256, cold: bool = False) -> dict:
    if cold:  # an unseen prefix forces a full prefill, so first_ms is a real TTFT
        text = f"[ref {time.time_ns()}] " + text
    body = json.dumps({
        "model": "default", "reasoning_effort": "none", "temperature": 0,
        "max_tokens": max_tokens, "stream": False,
        "messages": [{"role": "user", "content": text}],
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def done_lines(log: str) -> list[dict]:
    rows = []
    for m in re.finditer(r"first_ms=(\d+) gen=(\d+) total_ms=(\d+)", log):
        rows.append(dict(first_ms=int(m[1]), gen=int(m[2]), total_ms=int(m[3])))
    return rows


def long_prompt(tokens: int) -> str:
    base = open(os.path.join(REPO, "LICENSE"), encoding="utf-8").read().replace("\n", " ")
    return (base * (tokens * 4 // len(base) + 1))[: tokens * 4] + (
        "\n\nSummarise the licence above in three sentences and list three of its conditions.")


def run_mode(model: str, serve_args: list[str], ctx: int, long_text: str = LONG) -> dict:
    port = free_port()
    logf = tempfile.NamedTemporaryFile("r", delete=False, suffix=".log", dir=os.path.dirname(model) or ".")
    cmd = ["/usr/bin/time", "-l", BIN, "serve", model, "--ctx", str(ctx),
           "--host", "127.0.0.1", "--port", str(port), *serve_args]
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    ready = None
    while time.time() - t0 < 600:
        if p.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                if r.status == 200:
                    ready = (time.time() - t0) * 1000
                    break
        except Exception:
            time.sleep(0.1)
    if ready is None:
        logf.close()
        txt = open(logf.name).read()[-2000:]
        raise SystemExit(f"serve failed to become ready:\n{txt}")
    out: dict = {"ready_ms": round(ready)}
    for name, prompt, mt in (("short", SHORT, 64), ("long", long_text, 128),
                             ("code", CODE, 256), ("prose", PROSE, 256)):
        chat(port, prompt, mt)  # warm pass (pipeline compile, projector load)
        n0 = len(done_lines(open(logf.name).read()))
        last = chat(port, prompt, mt, cold=(name in ("short", "long")))
        rows = done_lines(open(logf.name).read())
        d = rows[-1] if len(rows) > n0 else None
        if d is None:
            continue
        dec_ms = d["total_ms"] - d["first_ms"]
        out[name] = {"first_ms": d["first_ms"], "gen": d["gen"], "decode_ms": dec_ms,
                     "sha": hashlib.sha256((last.get("choices") or [{}])[0].get("message", {}).get("content", "").encode()).hexdigest()[:12],
                     "decode_tok_s": round(d["gen"] * 1000 / dec_ms, 2) if dec_ms > 0 else None}
    kids = subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout.split()
    for k in kids:  # signal the server only, so the `time` wrapper still prints its totals
        os.kill(int(k), signal.SIGTERM)
    p.wait(timeout=90)
    txt = open(logf.name).read()
    m = re.search(r"ctx \d+, ([^;]+)", txt)
    out["engine"] = m[1].strip() if m else "?"
    m = re.search(r"(\d+)\s+maximum resident set size", txt)
    out["max_rss_mb"] = round(int(m[1]) / 1048576, 1) if m else None
    m = re.search(r"(\d+)\s+peak memory footprint", txt)
    out["peak_footprint_mb"] = round(int(m[1]) / 1048576, 1) if m else None
    os.unlink(logf.name)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--serve-arg", action="append", default=[])
    ap.add_argument("--modes", default="plain,default",
                    help="comma list: plain (--no-draft) and/or default")
    ap.add_argument("--ctx", type=int, nargs="+", default=[8192])
    ap.add_argument("--prompt-tokens", type=int, default=0, help="pad the long prompt to about this many tokens")
    ap.add_argument("--bw-gbps", type=float, default=156.0,
                    help="measured streaming read bandwidth of this GPU")
    ap.add_argument("--bytes", type=int, default=None, help="bytes read per decode token")
    ap.add_argument("--out", default=None, help="append the JSON row to this file")
    a = ap.parse_args()
    path = a.model
    nbytes = a.bytes
    if nbytes is None:
        if os.path.isdir(path):
            nbytes = sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path))
        else:
            nbytes = os.path.getsize(path)
    row = {"label": a.label, "model": path, "bytes": nbytes,
           "floor_ms": round(nbytes / (a.bw_gbps * 1e9) * 1000, 3), "bw_gbps": a.bw_gbps}
    long_text = long_prompt(a.prompt_tokens) if a.prompt_tokens else LONG
    for mode in a.modes.split(","):
        args = list(a.serve_arg) + (["--no-draft"] if mode == "plain" else [])
        for ctx in a.ctx:
            r = run_mode(path, args, ctx, long_text)
            for k in ("code", "prose"):
                d = r.get(k)
                if d and d.get("decode_ms"):
                    d["floor_ratio"] = round(d["decode_ms"] / d["gen"] / row["floor_ms"], 3)
            row[f"{mode}@{ctx}"] = r
            print(f"[{a.label}] {mode}@{ctx}: engine={r['engine']} ready={r['ready_ms']}ms "
                  f"code={r.get('code', {}).get('decode_tok_s')} prose={r.get('prose', {}).get('decode_tok_s')} tok/s "
                  f"ratio(code)={r.get('code', {}).get('floor_ratio')} first(long)={r.get('long', {}).get('first_ms')}ms "
                  f"rss={r['max_rss_mb']}MB footprint={r['peak_footprint_mb']}MB", flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
    print(json.dumps(row))


if __name__ == "__main__":
    sys.exit(main())
