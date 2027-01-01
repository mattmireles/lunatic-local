#!/usr/bin/env python3
"""Decode rate of one Lunatic model family on this Mac, through the real server.

For each job: start `lunatic-local serve <model> ...` with a clean environment, record time to
ready and every sidecar line it logs, read its footprint after load, send one warm-up reply
and one measured greedy reply, read the server's own `lunatic: done` line for that reply, and
compute the decode rate from the generated tokens over the time after the first token.

  family_bench.py --jobs jobs.json --out tmp/m2air/family.json
jobs.json: [{"tag": ..., "model": ..., "prompt": ..., "args": [...], "max_tokens": 256,
             "weights_bytes": <optional, from `lunatic-local info`>, "port": 8100}]
"""
import argparse
import json
import os
import subprocess
import time
import urllib.request


def wait_ready(port, proc, timeout=600):
    t_end = time.time() + timeout
    while time.time() < t_end:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.2)
    return False


def chat(port, prompt, max_tokens, think=False):
    body = {"temperature": 0.0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}]}
    if not think:
        body["reasoning_effort"] = "none"
    body = json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        obj = json.loads(r.read())
    text = obj["choices"][0]["message"].get("content") or ""
    return obj, text


def footprint(pid):
    try:
        out = subprocess.run(["footprint", str(pid)], capture_output=True, text=True, timeout=20).stdout
        peak = [" ".join(l.split()[-2:]) for l in out.splitlines() if "phys_footprint_peak" in l]
        now = [" ".join(l.split()[-2:]) for l in out.splitlines() if l.strip().startswith("phys_footprint:")]
        return (now[0] if now else "?"), (peak[0] if peak else "?")
    except Exception as e:
        return "?", "?"


def run_job(bin_dir, job):
    port = job.get("port", 8100)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LUNATIC_") and not k.startswith("PERF_")}
    log_path = f"tmp/m2air/family-{job['tag']}.log"
    log = open(log_path, "w")
    cmd = [f"{bin_dir}/lunatic-local", "serve", job["model"], "--host", "127.0.0.1", "--port", str(port)] + job.get("args", [])
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    ok = wait_ready(port, proc)
    ready = time.time() - t0
    res = {"tag": job["tag"], "model": job["model"], "args": job.get("args", []), "ready_s": round(ready, 2) if ok else None}
    log.flush()
    lines = [l.strip() for l in open(log_path, errors="replace") if "sidecar" in l.lower() or "laid out" in l or "serving on" in l]
    res["sidecar_lines"] = [l[:140] for l in lines if "serving on" not in l][:3]
    res["backend"] = next((l.split("metal4", 1)[1][:40] for l in lines if "metal4" in l), "")
    if not ok:
        res["error"] = open(log_path, errors="replace").read()[-400:]
        proc.terminate()
        return res
    res["footprint_after_load"], res["footprint_peak"] = footprint(proc.pid)
    try:
        think = job.get("think", False)
        chat(port, job["prompt"], job.get("warm_tokens", 16), think)
        n_before = sum(1 for line in open(log_path, errors="replace") if "lunatic: done" in line)
        t1 = time.time()
        obj, text = chat(port, job["prompt"], job.get("max_tokens", 256), think)
        wall = time.time() - t1
        dones = [l.strip() for l in open(log_path, errors="replace") if "lunatic: done" in l]
        done = dones[-1] if len(dones) > n_before else ""
        gen = int(done.split("gen=")[1].split()[0]) if "gen=" in done else (obj.get("usage") or {}).get("completion_tokens")
        first_ms = int(done.split("first_ms=")[1].split()[0]) if "first_ms=" in done else None
        total_ms = int(done.split("total_ms=")[1].split()[0]) if "total_ms=" in done else wall * 1000
        dec_s = (total_ms - (first_ms or 0)) / 1000
        res.update({"tokens": gen, "first_ms": first_ms, "total_ms": total_ms, "finish": obj["choices"][0].get("finish_reason"),
                    "decode_tok_s": round(gen / dec_s, 2) if dec_s > 0 else None,
                    "ms_per_token": round(dec_s * 1000 / gen, 2) if gen else None,
                    "text_head": text[:80]})
        if job.get("weights_bytes"):
            res["gb_per_s"] = round(job["weights_bytes"] / (dec_s / gen) / 1e9, 1) if gen else None
        res["footprint_after_reply"], _ = footprint(proc.pid)
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="tmp/bin-stock2")
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--idle", type=float, default=0, help="seconds to sleep before the first job")
    a = ap.parse_args()
    jobs = json.load(open(a.jobs))
    time.sleep(a.idle)
    out = []
    for job in jobs:
        r = run_job(a.bin, job)
        out.append(r)
        print(json.dumps(r)[:600], flush=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
