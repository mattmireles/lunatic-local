#!/usr/bin/env python3
"""Decision state cache on one Mac: three requests over one long state through `lunatic-local serve`.

Request A holds eight questions; request B holds four of them in another order (a different request
over the same state); request C repeats B. Prints each latency, whether the shared answers agree with
A, and the footprint peak. The binary comes from LUNATIC_BIN and is recorded with its SHA-256.
usage: nd_cache.py MODEL CTX STATE_WORDS
"""
import hashlib, json, os, subprocess, sys, time, urllib.request

model, ctx, words = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
BIN = os.environ.get("LUNATIC_BIN") or os.path.expanduser(
    "<a checkout>/target/release/lunatic-local")
BIN_SHA = hashlib.sha256(open(BIN, "rb").read()).hexdigest()[:16]
PORT = 18617
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nd_rows.py")).read().split("def footprint")[0]
ns = {}
exec(src, ns)
state, facts = ns["make_state"](words)


def footprint(pid):
    o = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True).stdout
    for l in o.splitlines():
        f = l.split()  # phys_footprint_peak: <n> <unit>
        if f and f[0] == "phys_footprint_peak:":
            n = float(f[1])
            return int(n * {"B": 1 / 1048576, "KB": 1 / 1024, "MB": 1, "GB": 1024}[f[2]])
    return None


def call(questions):
    body = {"model": "default", "state": state, "questions": questions}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/systemone", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=3000) as r:
        d = json.loads(r.read())
    return time.time() - t, d


env = dict(os.environ, LUNATIC_NEMOTRON_DECISION_LAYOUT="state_sees_no_questions")
env.pop("LUNATIC_METAL4", None)
log = open(f"<scratch dir>/runs/nd-cache-{os.environ.get('TAG', 'run')}.log", "w")
p = subprocess.Popen([BIN, "serve", model, "--ctx", str(ctx), "--host", "127.0.0.1", "--port", str(PORT)],
                     env=env, stdout=log, stderr=subprocess.STDOUT)
out = {"bin": BIN, "bin_sha": BIN_SHA, "state_cache": env.get("LUNATIC_NEMOTRON_DECISION_STATE_CACHE", "unset")}
try:
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).read()
            break
        except Exception:
            if p.poll() is not None:
                raise RuntimeError(f"server exited {p.returncode}")
            if time.time() - t0 > 300:
                raise RuntimeError("server not ready")
            time.sleep(0.25)
    out["ready_s"] = round(time.time() - t0, 2)
    q8 = ns["questions"](facts, 8)
    items = sorted(q8.items(), key=lambda kv: kv[0])
    q4 = dict(items[::-1][:4])  # four of the questions, newest first: a different request
    la, a = call(q8)
    lb, b = call(q4)
    lc, c = call(q4)
    good, n = ns["expected"](facts, a.get("answers", {}))
    shared = [k for k in q4 if a["answers"].get(k) == b["answers"].get(k) == c["answers"].get(k)]
    out.update({
        "tokens": a["usage"]["input_tokens"],
        "A_eight_questions_s": round(la, 3), "A_correct": f"{good}/{n}",
        "B_four_questions_s": round(lb, 3), "C_same_as_B_s": round(lc, 3),
        "answers_A_B_C_equal_for_shared_questions": f"{len(shared)}/{len(q4)}",
        "footprint_peak_mb": footprint(p.pid),  # process phys_footprint peak
    })
finally:
    p.terminate()
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
print(json.dumps(out))
