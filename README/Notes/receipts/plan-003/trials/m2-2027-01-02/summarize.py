"""Validate paired 32K Metal decode controls and recompute both budgets."""
import csv
import gzip
import json
import math
import statistics as stats
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from screen import inventory

ARMS = ("a0", "b4", "c8", "d8", "e4", "f0")
PAIRS = list(zip(ARMS[:3], reversed(ARMS[3:])))
GIB = 2**30


def read(path):
    return json.loads(path.read_text())


def check(value, why):
    if not value:
        raise ValueError(why)


def memory(base):
    with gzip.open(base / "mem.csv.gz", "rt") as f:
        samples = [{k: int(v) for k, v in r.items() if k != "epoch"} for r in csv.DictReader(f)]
    first, end = samples[0], samples[-1]
    check(len(samples) > 100 and first["phys"] == 0 and end["peak"] > 0, "incomplete trace")
    check(all(s["pressure"] == 1 and s["swapouts"] == first["swapouts"] for s in samples),
          f"{base.name} memory pressure or swapouts")
    return {
        "peak_phys_gib": max(s["peak"] for s in samples) / GIB,
        "peak_rss_gib": max(s["rss"] for s in samples) / GIB,
        "peak_wired_delta_gib": (max(s["wired"] for s in samples) - first["wired"]) / GIB,
        "peak_compressed_delta_gib": (max(s["compressed_pages"] for s in samples)
                                      - first["compressed_pages"]) * 16384 / GIB,
        "max_pressure": max(s["pressure"] for s in samples),
        "swapouts": end["swapouts"] - first["swapouts"],
        "swapins": end["swapins"] - first["swapins"],
    }


def validate(base, arm):
    info = read(base / "info.json")
    check(info["gpu"] == "Apple M2 Ultra" and info["ctx"] == 262144
          and info["sidecar_in_memory"] and info["sidecar_bytes"] == 16805543936, arm)
    check(info["env"] == {"LUNATIC_ATTN_SPLIT": "0", "LUNATIC_ATTN_STAGE": arm[1],
                         "LUNATIC_BANK_BUDGET_MB": "0", "LUNATIC_SIDECAR": "memory",
                         "P003_EXTEND": "1"}, f"{arm} environment")
    cursor = 0
    for line in (base / "chunks.jsonl").read_text().splitlines():
        chunk = json.loads(line)
        check(chunk["from"] == cursor < chunk["to"] and chunk["wall_ms"] > 0, f"{arm} prefill")
        cursor = chunk["to"]
    check(cursor == 32000, f"{arm} incomplete prefill")
    data = base / "32000"
    replay = read(data / "replay.json")
    folded, retained, _ = inventory()
    check(replay["pos"] == 32000 and sorted(replay["stripped"]) == sorted(folded)
          and sorted(replay["remaining_matvecs"]) == sorted(retained), f"{arm} graph")
    rows = [row for row in replay["rows"] if not row["warmup"]]
    check(len(rows) == 32 and len(replay["rows"]) == 36
          and [row["round"] for row in rows] == list(range(4, 36))
          and all(0 < row[k] < math.inf for row in rows for k in ("full_ms", "rest_ms", "only_ms")),
          f"{arm} repeats")
    result = {}
    for branch, prompt, cached in [("prefix", 32000, 0), ("cached", 32128, 32063)]:
        d = read(data / (branch + ".json"))
        ids = d["generated"]
        check(d["prompt_tokens"] == prompt and d["cached_tokens"] == cached
              and d["spec_passes"] == 0 and len(ids) == 64 and len(d["wall_ms"]) == 63
              and all(0 < x < math.inf for x in d["wall_ms"])
              and math.isclose(sum(d["wall_ms"]), d["decode_ms"], rel_tol=0.001)
              and d["decode_steps"] == 63 and d["decode_ms"] > 0
              and math.isclose(d["decode_tps"], 63000 / d["decode_ms"])
              and math.isclose(d["ms_per_step"], d["decode_ms"] / 63),
              f"{arm} {branch} invalid branch")
        if branch == "prefix":
            check(ids[:2] == [replay["token"], replay["expected"]], f"{arm} replay tokens")
        oracle = read(ROOT / "m2-ultra/evidence/q/32000" / (branch + ".json"))["generated"]
        result[branch] = {
            "ttft_ms": d["ttft_ms"], "ms": d["ms_per_step"], "tps": d["decode_tps"],
            "first_diff": next((i for i in range(64) if ids[i] != oracle[i]), None),
        }
    for name in ("rest_ms", "full_ms", "only_ms"):
        result[name] = stats.median(row[name] for row in rows)
    result["memory"] = memory(base)
    return result


def main():
    baseline = read(ROOT / "m2-ultra/summary.json")
    prism = baseline["b"]["rows"][0]["ms"]
    arms = {arm: validate(HERE / "runs" / arm, arm) for arm in ARMS}
    check(all(arm[branch]["first_diff"] is None for arm in arms.values()
              for branch in ("prefix", "cached")), "ID mismatch with frozen Q4")
    paired = {}
    for a, b in PAIRS:
        pair = [arms[a], arms[b]]
        q4 = stats.mean(x["prefix"]["ms"] for x in pair)
        remaining = stats.mean(x["rest_ms"] for x in pair)
        alt = stats.mean(x["full_ms"] - x["only_ms"] for x in pair)
        paired[a[1]] = {
            "ms": q4, "tps": 1000 / q4, "rest_ms": remaining,
            "ids_match": all(x[branch]["first_diff"] is None
                             for x in pair for branch in ("prefix", "cached")),
            "q4_budget_ms": q4 / 1.5 - remaining,
            "joint_budget_ms": min(q4 / 1.5, prism) - remaining,
            "alternate_joint_ms": min(q4 / 1.5, prism) - alt,
        }
    print(json.dumps(dict(prism_frozen_ms=prism, arms=arms, paired=paired), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
