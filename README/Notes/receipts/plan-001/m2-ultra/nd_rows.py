#!/usr/bin/env python3
"""Decision-model rows on one Mac: load time, footprint, latency and answers of `lunatic-local serve`
for Nemotron-3.5-Decision at several state lengths, question counts and layouts.

usage: nd_rows.py MODEL.gguf OUT.json [ctx,ctx,...] [target_tokens,comma]
Each cell starts a server (`--ctx`), waits for `/v1/models`, reads `phys_footprint`, sends one
warm-up, then three timed `/v1/systemone` requests with Q = 1 and Q = 8 and records the answers.
"""
import json, os, subprocess, sys, time, urllib.request, urllib.error

model, out = sys.argv[1], sys.argv[2]
ctxs = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "8192,32768,65536,100000").split(",")]
targets = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "7000,30000,60000,95000").split(",")]
BIN = os.environ.get("LUNATIC_BIN") or os.path.expanduser("~/.borg/worktrees.noindex/lunatic-local/m2-ultra-herbs/target/release/lunatic-local")
import hashlib
BIN_SHA = hashlib.sha256(open(BIN, "rb").read()).hexdigest()[:16]  # recorded with every row: proves which build ran
PORT = 18610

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
    inv, city, amt = facts[7]
    qs["billed_city"] = {"type": "choice", "instructions": f"Which city was invoice {inv} billed to?",
                         "criteria": {c: None for c in [city, CITIES[(8 - 1) % 8], CITIES[0]] if c != city or True}}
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

def expected(facts, answers):
    """number of answers that match the facts"""
    inv, city, amt = facts[7]
    exp = {"billed_city": city}
    good = 0
    for k, a in answers.items():
        if k in exp:
            good += a.get("choice") == exp[k]
        elif k.startswith("seen_"):
            good += (a.get("noul", 0) > 0.5) == (k != "seen_zz000")
        elif k == "city_a4107":
            good += a.get("choice") == CITIES[0]
        elif k == "city_f3028":
            good += a.get("choice") == CITIES[5]
        elif k == "amount_d8145":
            pr = a.get("probabilities") or {}
            good += bool(pr) and max(pr, key=pr.get) == "2"
        elif k == "count_cities":
            pr = a.get("probabilities") or {}
            good += bool(pr) and max(pr, key=pr.get) == "2"
    return good, len(answers)

def post(path, body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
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

rows = []
for ctx, tokens in zip(ctxs, targets):
    for layout in os.environ.get("ND_LAYOUTS", "default,state_sees_no_questions").split(","):
        env = dict(os.environ)
        env.pop("LUNATIC_NEMOTRON_DECISION_LAYOUT", None)
        if layout != "default":
            env["LUNATIC_NEMOTRON_DECISION_LAYOUT"] = layout
        log = open(f"{os.path.dirname(out)}/nd-{ctx}-{layout}.log", "w")
        t0 = time.time()
        p = subprocess.Popen([BIN, "serve", model, "--ctx", str(ctx), "--host", "127.0.0.1", "--port", str(PORT)], env=env, stdout=log, stderr=subprocess.STDOUT)
        row = {"ctx": ctx, "layout": layout, "bin_sha": BIN_SHA, "bin": BIN}
        try:
            while True:
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).read()
                    break
                except Exception:
                    if p.poll() is not None:
                        raise RuntimeError(f"server exited {p.returncode}")
                    if time.time() - t0 > 600:
                        raise RuntimeError("not ready after 600 s")
                    time.sleep(0.25)
            row["ready_s"] = round(time.time() - t0, 2)
            row["footprint_after_load_mb"] = footprint(p.pid).get("phys_footprint")
            state, facts = make_state(tokens)
            # the default layout packs one copy of the state per question: Q=8 costs 8 forward passes of it
            qs = [int(x) for x in os.environ["ND_QS"].split(",")] if os.environ.get("ND_QS") else ((1,) if (os.environ.get("SKIP_Q8") or (layout == "default" and os.environ.get("Q8_DEFAULT") != "1")) else (1, 8))
            for q in qs:
                body = {"model": "default", "state": state, "questions": questions(facts, q)}
                if q == qs[0] and os.environ.get("ND_WARM", "1") == "1":
                    _, warm = post("/v1/systemone", body)
                    row.setdefault("input_tokens", warm.get("usage", {}).get("input_tokens"))
                elif q == qs[0]:
                    lat0, d0 = post("/v1/systemone", body)
                    row["first_request_s"] = round(lat0, 3)
                    row.setdefault("input_tokens", d0.get("usage", {}).get("input_tokens"))
                lat, ans = [], None
                for _ in range(int(os.environ.get("REPS", "1"))):
                    dt, d = post("/v1/systemone", body)
                    lat.append(round(dt, 3))
                    if ans is None:
                        ans = d
                good, n = expected(facts, ans.get("answers", {}))
                row[f"q{q}"] = {"latency_s": lat, "median_s": sorted(lat)[len(lat) // 2], "correct": f"{good}/{n}",
                                 "usage": ans.get("usage"), "answers": ans.get("answers")}
            row["footprint_peak_mb"] = footprint(p.pid).get("phys_footprint_peak")
        except Exception as e:
            row["error"] = str(e)[:300]
            log.flush()
        finally:
            p.terminate()
            try:
                p.wait(timeout=30)
            except Exception:
                p.kill()
            log.close()
        print(json.dumps({k: v for k, v in row.items() if k != "answers" and not isinstance(v, dict) or k in ("q1", "q8")}, default=str)[:600], flush=True)
        rows.append(row)
        json.dump(rows, open(out, "w"), indent=1)
