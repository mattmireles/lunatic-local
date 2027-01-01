#!/usr/bin/env python3
"""Long-context rows for a chat model served by `lunatic-local serve` on this Mac.

usage: lm_rows.py MODEL OUT.json CTX [prompt_tokens,comma=4096,32768,65536] [extra serve args...]

Per prompt length: a synthetic transcript with one recorded fact per eighth of its depth, one
question about the last fact; records time to first token (streamed), decode rate after the first
token, the answer, `cached_tokens` on an immediate repeat, and the server's `phys_footprint` peak.
"""
import json, os, subprocess, sys, time, urllib.request

model, out, ctx = sys.argv[1], sys.argv[2], sys.argv[3]
targets = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "4096,32768,65536").split(",")]
extra = sys.argv[5:]
BIN = os.environ.get("LUNATIC_BIN") or os.path.expanduser("~/.borg/worktrees.noindex/lunatic-local/m2-ultra-herbs/target/release/lunatic-local")
import hashlib
BIN_SHA = hashlib.sha256(open(BIN, "rb").read()).hexdigest()[:16]  # recorded with every row: proves which build ran
PORT = 18620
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

def chat(body, timeout=7200):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; text = []; usage = None; hdr = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            hdr = {k.lower(): v for k, v in r.getheaders()}
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                d = line[5:].strip()
                if d == b"[DONE]":
                    break
                j = json.loads(d)
                if j.get("usage"):
                    usage = j["usage"]
                ch = (j.get("choices") or [{}])[0]
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    if first is None:
                        first = time.time() - t0
                    text.append(delta["content"])
    except Exception as e:
        return {"error": str(e)[:200]}
    t1 = time.time()
    n = usage["completion_tokens"] if usage else None
    decode = (n - 1) / (t1 - t0 - first) if (usage and n and first and t1 - t0 > first) else None
    return {"ttft_s": round(first, 3) if first else None, "total_s": round(t1 - t0, 3), "decode_tok_s": round(decode, 1) if decode else None,
            "usage": usage, "answer": "".join(text)[:120], "prefix": hdr.get("x-lunatic-prefix-status")}

log = open(f"{os.path.dirname(out)}/lm-{ctx}.log", "w")
t0 = time.time()
p = subprocess.Popen([BIN, "serve", model, "--ctx", ctx, "--host", "127.0.0.1", "--port", str(PORT)] + extra, stdout=log, stderr=subprocess.STDOUT)
rows = {"bin_sha": BIN_SHA, "bin": BIN, "model": os.path.basename(model), "ctx": int(ctx), "cells": []}
try:
    while True:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).read()
            break
        except Exception:
            if p.poll() is not None:
                raise RuntimeError(f"server exited {p.returncode}")
            if time.time() - t0 > 900:
                raise RuntimeError("not ready after 900 s")
            time.sleep(0.25)
    rows["ready_s"] = round(time.time() - t0, 2)
    rows["footprint_after_load_mb"] = footprint(p.pid).get("phys_footprint")
    for n in targets:
        text, token = prompt(n)
        cell = {"prompt_tokens_target": n}
        for label, kwargs in (("cold", {}), ("repeat", {"prompt_cache_key": "k1"}), ("repeat2", {"prompt_cache_key": "k1"})):
            r = chat({"model": "default", "temperature": 0, "max_tokens": 72, "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True},
                      "prompt_cache_key": "k1", "messages": [{"role": "user", "content": text}]})
            r["found"] = token in r.pop("answer", "")
            cell[label] = r
            rows["footprint_peak_mb"] = footprint(p.pid).get("phys_footprint_peak")
        rows["cells"].append(cell)
        print(json.dumps(cell)[:700], flush=True)
except Exception as e:
    rows["error"] = str(e)[:300]
finally:
    p.terminate()
    try:
        p.wait(timeout=60)
    except Exception:
        p.kill()
    log.close()
json.dump(rows, open(out, "w"), indent=1)
