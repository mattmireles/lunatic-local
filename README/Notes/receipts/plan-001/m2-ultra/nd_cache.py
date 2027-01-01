#!/usr/bin/env python3
"""Decision state cache on one Mac: three requests over one long state through `lunatic-local serve`.

Request A holds eight questions; request B holds four of them in another order (a different request
over the same state); request C repeats B. Prints each latency, whether the shared answers agree with
A, and the footprint peak. The binary comes from LUNATIC_BIN and is recorded with its SHA-256.
usage: nd_cache.py MODEL CTX STATE_WORDS [extra serve args...]
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nd_rows


def footprint(pid):
    o = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True).stdout
    for l in o.splitlines():
        f = l.split()  # phys_footprint_peak: <n> <unit>
        if f and f[0] == "phys_footprint_peak:":
            n = float(f[1])
            return int(n * {"B": 1 / 1048576, "KB": 1 / 1024, "MB": 1, "GB": 1024}[f[2]])
    return None


def call(port, state, questions):
    body = {"model": "default", "state": state, "questions": questions}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/systemone",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t = time.time()
    with urllib.request.urlopen(req, timeout=3000) as r:
        d = json.loads(r.read())
    nd_rows.checked_answers(d, questions)
    return time.time() - t, d


def main():
    model, ctx, words = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    extra = sys.argv[4:]
    nd_rows.validate_extra_serve_args(extra)
    bin_path = os.environ.get("LUNATIC_BIN")
    if not bin_path:
        raise SystemExit("Set LUNATIC_BIN to the lunatic-local executable.")
    bin_sha = hashlib.sha256(Path(bin_path).read_bytes()).hexdigest()[:16]
    state, facts = nd_rows.make_state(words)
    env = {
        **os.environ,
        "LUNATIC_PROXY_CHILD": "1",
        "LUNATIC_NEMOTRON_DECISION_LAYOUT": "state_sees_no_questions",
    }
    env.pop("LUNATIC_METAL4", None)
    log_path = Path(tempfile.gettempdir()) / f"nd-cache-{os.environ.get('TAG', 'run')}.log"
    argv = [bin_path, "serve", model, "--ctx", str(ctx), "--host", "127.0.0.1", "--port", "0", *extra]
    out = {"bin": bin_path, "bin_sha": bin_sha, "state_cache": env.get("LUNATIC_NEMOTRON_DECISION_STATE_CACHE", "unset")}
    with log_path.open("w") as log:
        t0 = time.time()
        with nd_rows.owned_server(argv, env, log) as (proc, port):
            out["ready_s"] = round(time.time() - t0, 2)
            q8 = nd_rows.questions(facts, 8)
            items = sorted(q8.items(), key=lambda kv: kv[0])
            q4 = dict(items[::-1][:4])  # four of the questions, newest first: a different request
            la, a = call(port, state, q8)
            lb, b = call(port, state, q4)
            lc, c = call(port, state, q4)
            good, n = nd_rows.expected(facts, a["answers"])
            shared = [k for k in q4 if a["answers"][k] == b["answers"][k] == c["answers"][k]]
            out.update({
                "tokens": a["usage"]["input_tokens"],
                "A_eight_questions_s": round(la, 3),
                "A_correct": f"{good}/{n}",
                "B_four_questions_s": round(lb, 3),
                "C_same_as_B_s": round(lc, 3),
                "answers_A_B_C_equal_for_shared_questions": f"{len(shared)}/{len(q4)}",
                "footprint_peak_mb": footprint(proc.pid),
            })
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
