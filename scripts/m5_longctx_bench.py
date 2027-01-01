#!/usr/bin/env python3
"""M5 coding-model long-context rows: 32K/64K/100K TTFT, decode tok/s, RSS.

Starts one server per (family, ctx), calibrates a filler prompt to the target
prompt-token count with /v1/messages/count_tokens, runs a cold streamed
128-token reply and a warm (prefix-cache) repeat. Writes JSON.
"""
import argparse, json, os, random, signal, socket, subprocess, time, urllib.request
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
}
FILLER = (
    "The compiler lowers the graph into tiled matrix multiplies, then schedules each tile "
    "against the available memory bandwidth and execution units. Careful layout keeps the "
    "working set in cache while independent tiles overlap. "
)

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

def post(port, path, obj, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
        data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)

def wait_ready(proc, port, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None: return False, time.time() - t0
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                if r.status == 200: return True, time.time() - t0
        except Exception: time.sleep(0.5)
    return False, time.time() - t0

def count_tokens(port, text):
    with post(port, "/v1/messages/count_tokens", {
        "model": "default",
        "messages": [{"role": "user", "content": text}],
    }, timeout=300) as r:
        return json.loads(r.read()).get("input_tokens")

VOCAB = """amber anvil aspen basalt beacon birch bison briar canyon cedar cliff clover cobalt comet compass copper
crescent cypress delta drift dune ember falcon fern fjord flint forest gale garnet glacier grove harbor
hawk hazel heron hickory hollow horizon indigo island ivory jasper juniper kettle lagoon lark laurel
lavender ledge linen lotus lunar maple marble meadow mesa mineral mist moss nectar north oak oasis
ocean onyx opal orchard otter pebble pine prairie quartz quill raven reed ridge river robin sage
sandstone shadow shore sierra silver slate sparrow spring spruce stone summit thunder timber topaz
tundra valley velvet violet walnut willow winter zephyr""".split()

def random_words(n, seed=1234):
    # Unique suffix per position: no repeated n-grams, so prompt-lookup
    # drafting cannot fire during a decode-rate measurement.
    rng = random.Random(seed)
    return " ".join(f"{rng.choice(VOCAB)}{i}" for i in range(n))

def prompt_for(port, target, random_prompt=False):
    # Calibrate words -> tokens on a short sample, then build the target prompt.
    sample = random_words(960) if random_prompt else (FILLER * 20)
    n = count_tokens(port, sample)
    if not n: raise RuntimeError("count_tokens failed")
    ratio = n / max(1, len(sample.split()))
    want_words = int(target / ratio * 0.995)
    if random_prompt:
        text = random_words(want_words)
    else:
        text = " ".join((FILLER * ((want_words // 24) + 2)).split()[:want_words])
    n = count_tokens(port, text)
    # Adjust in small steps; each iteration is a cheap count-only request.
    for _ in range(8):
        if n is None: break
        delta = target - n
        if abs(delta) <= 2: break
        step = max(1, int(abs(delta) / max(ratio, 0.1) * 0.9))
        cur_words = len(text.split())
        new_words = max(1, cur_words + (step if delta > 0 else -step))
        if random_prompt:
            text = random_words(new_words)
        else:
            text = " ".join((FILLER * ((new_words // 24) + 2)).split()[:new_words])
        n = count_tokens(port, text)
    return text, n

def stream_reply(port, text, max_tokens=128):
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; n = 0; usage = None; text_parts = []
    with urllib.request.urlopen(req, timeout=1800) as r:
        buf = b""
        for chunk in r:
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1); line = line.strip()
                if not line.startswith(b"data:"): continue
                data = line[5:].strip()
                if data == b"[DONE]": continue
                try: obj = json.loads(data)
                except Exception: continue
                if obj.get("usage"): usage = obj["usage"]
                choices = obj.get("choices") or []
                delta = choices[0].get("delta", {}) if choices else {}
                if delta.get("content"):
                    now = time.perf_counter()
                    if first is None: first = now
                    last = now; n += 1; text_parts.append(delta.get("content") or "")
    t1 = time.perf_counter()
    return {
        "ttft_s": (first - t0) if first else None,
        "decode_tok_s": ((n - 1) / (last - first)) if first and last and last > first and n > 1 else None,
        "total_s": t1 - t0,
        "chunks": n,
        "usage": usage,
        "text": "".join(text_parts),
    }

def rss_kb(pid):
    try: return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip())
    except Exception: return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="qwen35-4b")
    ap.add_argument("--targets", default="32768,65536,102400")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", default="m5-longctx.json")
    ap.add_argument("--bin", default=os.environ.get("LUNATIC_BIN", BIN))
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--random-prompt", action="store_true")
    ap.add_argument("--skip-warm", action="store_true")
    args = ap.parse_args()
    results = []
    for fam in args.families.split(","):
        for target in [int(x) for x in args.targets.split(",")]:
            port = free_port()
            log = open(f"/tmp/m5long-{fam}-{target}.log", "wb")
            cmd = [args.bin, "serve"] + FAMILIES[fam] + [
                "--host", "127.0.0.1", "--port", str(port), "--ctx", str(args.ctx),
                "--no-draft", "--no-mmproj", "--sidecar", "memory", "--slots", "1",
            ] + ([a for a in args.extra_args.split(" ") if a])
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            row = {"family": fam, "target": target, "ctx": args.ctx}
            try:
                ok, load_s = wait_ready(proc, port)
                row["load_s"] = load_s
                if not ok:
                    row["error"] = "not ready"; results.append(row); print(json.dumps(row), flush=True); continue
                row["rss_load_kb"] = rss_kb(proc.pid)
                text, n = prompt_for(port, target, args.random_prompt)
                row["prompt_tokens"] = n
                row["rss_prompt_kb"] = rss_kb(proc.pid)
                cold = stream_reply(port, text, args.max_tokens)
                row["cold"] = cold
                row["rss_after_cold_kb"] = rss_kb(proc.pid)
                if not args.skip_warm:
                    warm = stream_reply(port, text, args.max_tokens)
                    row["warm"] = warm
                    row["rss_after_warm_kb"] = rss_kb(proc.pid)
                print(json.dumps(row), flush=True)
            finally:
                proc.send_signal(signal.SIGTERM)
                try: proc.wait(timeout=60)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
                log.close()
            results.append(row)
            with open(args.out, "w") as f: json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()