#!/usr/bin/env python3
"""M5 per-family serving physics baseline: cold TTFT and streamed decode tok/s.

Starts one `lunatic-local serve` per model, sends fixed greedy chat requests,
records TTFT (first non-empty delta), decode rate (tokens after the first),
and peak RSS. Writes JSON. Requires no other GPU work; wrap in
`scripts/heavy.sh --quiet`.
"""
import argparse, json, os, signal, socket, subprocess, sys, time, urllib.request
from statistics import median

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "target/release/lunatic-local")
MODELS = "/Volumes/Borg/Fleet.noindex/Models/lunatic-local"

FAMILIES = {
    "qwen35-0.8b": [f"{MODELS}/Qwen3.5-0.8B-Q4_K_M.gguf"],
    "qwen35-4b": [f"{MODELS}/Qwen3.5-4B-Q4_K_M.gguf"],
    "qwen35-9b": [f"{MODELS}/Qwen3.5-9B-Q4_K_M.gguf"],
    "qwen35moe-35b": [f"{MODELS}/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"],
    "qwen4-35b": [f"{MODELS}/qwen4-35b/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"],
    "glimmer-30b": [f"{MODELS}/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"],
    "inkling-mini": [f"{MODELS}/Inkling-2-Mini-UD-IQ4_XS.gguf"],
    "dory2-4b": [f"{MODELS}/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf"],
    "hy-mt3-1.8b": [f"{MODELS}/Hy-MT3-1.8B-Q4_K_M.gguf"],
}

PROMPT = (
    "You are a precise engineering assistant. Explain in one paragraph why "
    "unified memory bandwidth matters for autoregressive decoding on Apple Silicon. "
    "Then list three concrete ways to reduce bytes read per generated token."
)

def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p

def wait_ready(proc, port, timeout=600):
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False, time.time() - t0
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True, time.time() - t0
        except Exception:
            time.sleep(0.5)
    return False, time.time() - t0

def stream_chat(port, prompt, max_tokens, temperature=0.0):
    body = json.dumps({
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "reasoning_effort": "none",
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    last = None
    n = 0
    text = []
    with urllib.request.urlopen(req, timeout=600) as r:
        buf = b""
        for chunk in r:
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    continue
                try:
                    obj = json.loads(data)
                except Exception:
                    continue
                delta = obj.get("choices", [{}])[0].get("delta", {})
                piece = delta.get("content") or ""
                if piece:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    n += 1
                    text.append(piece)
    t1 = time.perf_counter()
    ttft = (first - t0) if first else None
    decode_s = (last - first) if (first and last and last > first) else None
    return {
        "ttft_s": ttft,
        "total_s": t1 - t0,
        "chunks": n,
        "decode_s": decode_s,
        "decode_tok_s": ((n - 1) / decode_s) if (decode_s and n > 1) else None,
        "text": "".join(text),
    }

def peak_rss_kb(pid):
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True)
        return int(out.strip())
    except Exception:
        return None

def run_family(name, argv, port, repeats, max_tokens, prompt, binary):
    log = open(f"/tmp/m5bench-{name}.log", "wb")
    cmd = [binary, "serve"] + argv + [
        "--host", "127.0.0.1", "--port", str(port), "--ctx", "8192",
        "--no-draft", "--no-mmproj", "--sidecar", "memory",
    ]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        ok, load_s = wait_ready(proc, port)
        if not ok:
            return {"name": name, "error": "not ready", "load_s": load_s}
        runs = []
        for i in range(repeats):
            r = stream_chat(port, prompt, max_tokens)
            r["rss_kb"] = peak_rss_kb(proc.pid)
            runs.append(r)
        med = lambda key: median([r[key] for r in runs if r.get(key) is not None]) if any(r.get(key) is not None for r in runs) else None
        return {
            "name": name,
            "load_s": load_s,
            "ttft_s": med("ttft_s"),
            "total_s": med("total_s"),
            "decode_tok_s": med("decode_tok_s"),
            "chunks": runs[0]["chunks"],
            "rss_kb": med("rss_kb"),
            "sample": runs[0]["text"][:200],
            "runs": [{k: v for k, v in r.items() if k != "text"} for r in runs],
        }
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="all")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", default="m5-family-bench.json")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--bin", default=os.environ.get("LUNATIC_BIN", BIN))
    args = ap.parse_args()
    names = list(FAMILIES) if args.families == "all" else args.families.split(",")
    results = []
    for name in names:
        port = free_port()
        r = run_family(name, FAMILIES[name], port, args.repeats, args.max_tokens, args.prompt, args.bin)
        print(json.dumps(r), flush=True)
        results.append(r)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()