#!/usr/bin/env python3
"""Decision-model rows on one Mac: load time, footprint, latency and answers of `lunatic-local serve`
for Nemotron-3.5-Decision at several state lengths, question counts and layouts.

usage: nd_rows.py MODEL.gguf OUT.json [ctx,ctx,...] [target_tokens,comma]
Each cell starts a server (`--ctx`), waits for `/v1/models`, reads `phys_footprint`, sends one
warm-up, then three timed `/v1/systemone` requests with Q = 1 and Q = 8 and records the answers.
"""
import hashlib
import json
import os
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

BIN = os.environ.get("LUNATIC_BIN") or os.path.expanduser("~/.borg/worktrees.noindex/lunatic-local/m2-ultra-herbs/target/release/lunatic-local")
LAYOUT_ENV = "LUNATIC_NEMOTRON_DECISION_LAYOUT"

CITIES = ["Tallinn", "Porto", "Kyoto", "Lima", "Oslo", "Pune", "Lyon", "Tbilisi"]
FACTS = [  # (invoice, city, amount), one per depth eighth
    ("A-4107", CITIES[0], 812.50), ("B-2210", CITIES[1], 1290.00), ("C-7332", CITIES[2], 64.25), ("D-8145", CITIES[3], 2730.10),
    ("E-5190", CITIES[4], 918.75), ("F-3028", CITIES[5], 455.00), ("G-6401", CITIES[6], 1833.40), ("H-9177", CITIES[7], 77.99),
]
FILLER = ("Quarterly operations log entry {n}: the warehouse team reviewed inbound freight schedules, reconciled the "
          "carrier manifests against receiving records, and confirmed that pallet counts matched the advance ship "
          "notices for dock {d}. Staff rotated the forklift inspection checklist, cleared staging lane {l}, and "
          "scheduled the next cycle count. No exceptions were recorded for this entry.\n\n")

def make_state(tokens):
    # one filler paragraph is about 55 tokens; calibrate against usage.input_tokens afterwards
    paras = max(1, tokens // 55)
    chunk = paras // 8
    parts, facts = [], []
    for i in range(8):
        for j in range(chunk):
            n = i * chunk + j
            parts.append(FILLER.format(n=n, d=(n % 17) + 1, l=(n % 5) + 1))
        inv, city, amt = FACTS[i]
        parts.append(f"Recorded billing fact: invoice {inv} was billed to {city} on 14 March 2026 for {amt:.2f} euro.\n\n")
        facts.append((inv, city, amt))
    return "".join(parts), facts

def questions(facts, q):
    qs = {}
    inv, city, _ = facts[7]
    qs["billed_city"] = {"type": "choice", "instructions": f"Which city was invoice {inv} billed to?",
                         "criteria": {c: None for c in [city, CITIES[0]]}}
    if q == 8:
        qs["seen_h9177"] = {"type": "noul", "instructions": "Does the state mention invoice H-9177?"}
        qs["seen_zz000"] = {"type": "noul", "instructions": "Does the state mention invoice ZZ-000?"}
        qs["city_a4107"] = {"type": "choice", "instructions": "Which city was invoice A-4107 billed to?",
                            "criteria": {c: None for c in [CITIES[0], CITIES[5], CITIES[6]]}}
        qs["amount_d8145"] = {"type": "score", "instructions": "How large is the amount of invoice D-8145?",
                              "criteria": ["Under 100", "Between 100 and 1000", "Over 1000"]}
        qs["count_cities"] = {"type": "score", "instructions": "How many different cities appear in the billing facts?",
                              "criteria": ["Fewer than 4", "Between 4 and 7", "8 or more"]}
        qs["city_f3028"] = {"type": "choice", "instructions": "Which city was invoice F-3028 billed to?",
                           "criteria": {c: None for c in [CITIES[5], CITIES[2], CITIES[3]]}}
        qs["seen_e5190"] = {"type": "noul", "instructions": "Does the state mention invoice E-5190?"}
    return qs

def parse_question_counts(raw):
    counts = tuple(int(value) for value in raw.split(","))
    if any(count not in (1, 8) for count in counts):
        raise ValueError("ND_QS only supports question counts 1 and 8")
    return counts


def require_intervention(first, second):
    # Environment mappings compare by value and CLI flags compare in argument order.
    # Exactly one axis (binary, env, or flags) may vary; the other two must stay controlled.
    axes = (
        ("bin_sha", first["bin_sha"], second["bin_sha"]),
        ("env", first["env"], second["env"]),
        ("flags", tuple(first["flags"]), tuple(second["flags"])),
    )
    changed = [name for name, a, b in axes if a != b]
    if not changed:
        raise ValueError("benchmark arms have identical declared interventions")
    if len(changed) > 1:
        raise ValueError(f"benchmark arms change multiple axes ({', '.join(changed)}); hold controlled variables equal")


def validate_extra_serve_args(args):
    reserved = ("--port", "--host", "--ctx")
    for arg in args:
        if any(arg == flag or arg.startswith(f"{flag}=") for flag in reserved):
            raise ValueError(f"conflicting serve flag {arg!r}; harness owns host, port, and ctx")


def is_probability(value):
    return type(value) in (int, float) and 0 <= value <= 1


def checked_answers(response, requested):
    if "error" in response:
        raise ValueError(f"response contains an error: {response['error']!r}")
    answers = response.get("answers")
    if not isinstance(answers, dict):
        raise ValueError("response is missing an answers object")
    if answers.keys() != requested.keys():
        missing = sorted(requested.keys() - answers.keys())
        extra = sorted(answers.keys() - requested.keys())
        raise ValueError(f"unexpected answer keys: missing={missing}, extra={extra}")

    for key, question in requested.items():
        answer = answers[key]
        kind = question["type"]
        if not isinstance(answer, dict) or answer.get("type") != kind:
            raise ValueError(f"invalid {kind} answer for {key}")
        if kind == "noul":
            if not is_probability(answer.get("noul")):
                raise ValueError(f"invalid noul probability for {key}")
            continue

        criteria = question["criteria"]
        options = set(criteria) if kind == "choice" else {str(i) for i in range(len(criteria))}
        probabilities = answer.get("probabilities")
        if (
            not isinstance(probabilities, dict)
            or probabilities.keys() != options
            or not all(is_probability(p) for p in probabilities.values())
            or not is_probability(answer.get("confidence"))
        ):
            raise ValueError(f"invalid {kind} probabilities or confidence for {key}")
        if kind == "choice":
            choice = answer.get("choice")
            if not isinstance(choice, str) or choice not in options:
                raise ValueError(f"invalid choice for {key}")
        else:
            score = answer.get("score")
            if type(score) not in (int, float) or not 0 <= score <= len(criteria) - 1:
                raise ValueError(f"invalid score for {key}")
    return answers


def median_seconds(latencies):
    return statistics.median(latencies)


def expected(facts, answers):
    """number of answers that match the facts"""
    _, city, _ = facts[7]
    exp = {"billed_city": city}
    good = 0
    for k, a in answers.items():
        if k in exp:
            good += a["choice"] == exp[k]
        elif k.startswith("seen_"):
            good += (a["noul"] > 0.5) == (k != "seen_zz000")
        elif k == "city_a4107":
            good += a["choice"] == CITIES[0]
        elif k == "city_f3028":
            good += a["choice"] == CITIES[5]
        elif k in ("amount_d8145", "count_cities"):
            pr = a["probabilities"]
            good += max(pr, key=pr.get) == "2"
    return good, len(answers)

def post(port, path, body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    return time.time() - t0, d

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


@contextmanager
def owned_server(argv, env, log):
    parent, child = socket.socketpair()
    with parent, child:
        parent.settimeout(600)
        proc = subprocess.Popen(argv, env=env, stdin=child, stdout=log, stderr=subprocess.STDOUT)
        try:
            child.close()
            with parent.makefile("rb") as handoff:
                data = handoff.read(2)
            if len(data) != 2 or data == b"\x00\x00":
                raise RuntimeError(f"server did not report a usable port (exit: {proc.poll()})")
            port = int.from_bytes(data, "big")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30):
                pass
            yield proc, port
        finally:
            # The parent socket stays open until SIGTERM processing and reaping finish.
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise


def measure_row(row, proc, port, tokens, counts, reps):
    row["footprint_after_load_mb"] = footprint(proc.pid).get("phys_footprint")
    state, facts = make_state(tokens)
    for q in counts:
        requested = questions(facts, q)
        body = {"model": "default", "state": state, "questions": requested}
        if q == counts[0]:
            warmup_s, warmup = post(port, "/v1/systemone", body)
            checked_answers(warmup, requested)
            if os.environ.get("ND_WARM", "1") != "1":
                row["first_request_s"] = round(warmup_s, 3)
            row.setdefault("input_tokens", warmup.get("usage", {}).get("input_tokens"))

        latencies = []
        for _ in range(reps):
            dt, response = post(port, "/v1/systemone", body)
            answers = checked_answers(response, requested)
            if not latencies:
                first = response
                good, n = expected(facts, answers)
            latencies.append(dt)
        row[f"q{q}"] = {
            "latency_s": [round(dt, 3) for dt in latencies],
            "median_s": round(median_seconds(latencies), 3),
            "correct": f"{good}/{n}",
            "usage": first.get("usage"),
            "answers": first["answers"],
        }
    row["footprint_peak_mb"] = footprint(proc.pid).get("phys_footprint_peak")


def main():
    model, out = sys.argv[1], Path(sys.argv[2])
    ctxs = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "8192,32768,65536,100000").split(",")]
    targets = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "7000,30000,60000,95000").split(",")]
    raw_counts = os.environ.get("ND_QS")
    override_counts = parse_question_counts(raw_counts) if raw_counts else None
    reps = int(os.environ.get("REPS", "1"))
    if reps < 1:
        raise ValueError("REPS must be positive")

    bin_sha = hashlib.sha256(Path(BIN).read_bytes()).hexdigest()
    layouts = os.environ.get("ND_LAYOUTS", "default,state_sees_no_questions").split(",")
    rows = []
    for ctx, tokens in zip(ctxs, targets):
        flags = ["--ctx", str(ctx), "--host", "127.0.0.1", "--port", "0"]
        arms = [
            {"bin_sha": bin_sha, "env": {LAYOUT_ENV: None if layout == "default" else layout}, "flags": flags}
            for layout in layouts
        ]
        for index, arm in enumerate(arms):
            for earlier in arms[:index]:
                require_intervention(earlier, arm)
        for layout, arm in zip(layouts, arms):
            env = {**os.environ, "LUNATIC_PROXY_CHILD": "1"}
            layout_override = arm["env"][LAYOUT_ENV]
            env.pop(LAYOUT_ENV, None)
            if layout_override is not None:
                env[LAYOUT_ENV] = layout_override
            counts = override_counts
            if counts is None:
                skip_q8 = os.environ.get("SKIP_Q8") or (layout == "default" and os.environ.get("Q8_DEFAULT") != "1")
                counts = (1,) if skip_q8 else (1, 8)
            row = {"ctx": ctx, "layout": layout, "bin_sha": bin_sha[:16], "bin": BIN}
            log_path = out.parent / f"nd-{ctx}-{layout}.log"
            try:
                with log_path.open("w") as log:
                    t0 = time.time()
                    with owned_server([BIN, "serve", model, *arm["flags"]], env, log) as (proc, port):
                        row["ready_s"] = round(time.time() - t0, 2)
                        measure_row(row, proc, port, tokens, counts, reps)
            except Exception as e:
                row["error"] = str(e)[:300]
            print(json.dumps(row)[:600], flush=True)
            rows.append(row)
            out.write_text(json.dumps(rows, indent=1))
    return int(any("error" in row for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
