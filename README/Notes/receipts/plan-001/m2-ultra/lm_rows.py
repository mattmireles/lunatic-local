#!/usr/bin/env python3
"""Long-context rows for a chat model served by `lunatic-local serve` on this Mac.

usage: lm_rows.py MODEL OUT.json CTX [prompt_tokens,comma=4096,32768,65536] [extra serve args...]

Per prompt length: a synthetic transcript with one recorded fact per eighth of its depth, one
question about the last fact; records time to first token (streamed), decode rate after the first
token, the answer, `cached_tokens` on an immediate repeat, and the server's `phys_footprint` peak.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nd_rows

FILLER = ("Operations note {n}: the on-call engineer reviewed overnight alerts for service {s}, confirmed that the "
          "retry policy absorbed the transient failures on node {d}, and closed the incident review. Capacity headroom "
          "stayed within the planned margin for region {r}; the next maintenance window is unchanged.\n\n")
FACTS = [("Tallinn", "saffron kite"), ("Porto", "copper bell"), ("Kyoto", "paper crane"), ("Lima", "silver anchor"),
         ("Oslo", "birch whistle"), ("Pune", "jasmin thread"), ("Lyon", "glass falcon"), ("Tbilisi", "amber compass")]


def prompt(tokens):
    paras = max(8, tokens * 13 // 700)       # about 54 tokens per paragraph
    chunk = paras // 8
    parts = []
    for i in range(8):
        for j in range(chunk):
            n = i * chunk + j
            parts.append(FILLER.format(n=n, s=n % 97 + 11, d=n % 23 + 3, r=n % 7 + 1))
        city, token = FACTS[i]
        parts.append(f"Keystore recovery record {i + 1}: the vault custodian in {city} holds the passphrase {token}.\n\n")
    city, token = FACTS[7]
    parts.append(f"Question: What passphrase does the vault custodian in {city} hold? Answer with the passphrase only.")
    return "".join(parts), token


def footprint(pid):
    try:
        o = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return {}
    vals = {}
    for line in o.splitlines():
        for key in ("phys_footprint_peak:", "phys_footprint:"):
            if key in line:
                m = line.split(key)[1].strip().split()
                if m and m[0].isdigit():
                    vals[key[:-1]] = int(m[0]) * {"MB": 1, "GB": 1024, "KB": 0.001}.get(m[1] if len(m) > 1 else "MB", 1)
    return vals


def chat(port, body, timeout=7200):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    first = None
    text = []
    usage = None
    hdr = {}
    done = False
    with urllib.request.urlopen(req, timeout=timeout) as r:
        hdr = {k.lower(): v for k, v in r.getheaders()}
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            d = line[5:].strip()
            if d == b"[DONE]":
                done = True
                break
            j = json.loads(d)
            if "error" in j:
                raise RuntimeError(f"stream error payload: {j['error']}")
            if j.get("usage"):
                usage = j["usage"]
            ch = (j.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            if delta.get("content"):
                if first is None:
                    first = time.time() - t0
                text.append(delta["content"])
    if not done:
        raise RuntimeError("chat stream ended without [DONE]")
    if not isinstance(usage, dict) or "completion_tokens" not in usage:
        raise RuntimeError("chat stream missing usage.completion_tokens")
    t1 = time.time()
    n = usage["completion_tokens"]
    decode = (n - 1) / (t1 - t0 - first) if (n and first and t1 - t0 > first) else None
    return {
        "ttft_s": round(first, 3) if first else None,
        "total_s": round(t1 - t0, 3),
        "decode_tok_s": round(decode, 1) if decode else None,
        "usage": usage,
        "answer": "".join(text)[:120],
        "prefix": hdr.get("x-lunatic-prefix-status"),
    }


def main():
    model, out, ctx = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    targets = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "4096,32768,65536").split(",")]
    extra = sys.argv[5:]
    nd_rows.validate_extra_serve_args(extra)
    bin_path = os.environ.get("LUNATIC_BIN") or os.path.expanduser(
        "~/.borg/worktrees.noindex/lunatic-local/m2-ultra-herbs/target/release/lunatic-local"
    )
    bin_sha = hashlib.sha256(Path(bin_path).read_bytes()).hexdigest()[:16]
    rows = {"bin_sha": bin_sha, "bin": bin_path, "model": os.path.basename(model), "ctx": int(ctx), "cells": []}
    env = {**os.environ, "LUNATIC_PROXY_CHILD": "1"}
    log_path = out.parent / f"lm-{ctx}.log"
    argv = [bin_path, "serve", model, "--ctx", str(ctx), "--host", "127.0.0.1", "--port", "0", *extra]
    try:
        with log_path.open("w") as log:
            t0 = time.time()
            with nd_rows.owned_server(argv, env, log) as (proc, port):
                rows["ready_s"] = round(time.time() - t0, 2)
                rows["footprint_after_load_mb"] = footprint(proc.pid).get("phys_footprint")
                for n in targets:
                    text, token = prompt(n)
                    cell = {"prompt_tokens_target": n}
                    for label in ("cold", "repeat", "repeat2"):
                        r = chat(
                            port,
                            {
                                "model": "default",
                                "temperature": 0,
                                "max_tokens": 72,
                                "reasoning_effort": "none",
                                "stream": True,
                                "stream_options": {"include_usage": True},
                                "prompt_cache_key": "k1",
                                "messages": [{"role": "user", "content": text}],
                            },
                        )
                        r["found"] = token in r.pop("answer", "")
                        cell[label] = r
                        rows["footprint_peak_mb"] = footprint(proc.pid).get("phys_footprint_peak")
                    rows["cells"].append(cell)
                    print(json.dumps(cell)[:700], flush=True)
    except Exception as e:
        rows["error"] = str(e)[:300]
    out.write_text(json.dumps(rows, indent=1))
    return int("error" in rows)


if __name__ == "__main__":
    raise SystemExit(main())
