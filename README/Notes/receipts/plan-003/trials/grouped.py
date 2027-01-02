"""Check one M5 grouped-attention ABBA. Usage: grouped.py 32k [raw/arm-parent].

The optional raw directory contains attn-r1a/N/*.logits.f32 and peers.
The two saved rows are prefill endpoints. Decode parity checks greedy IDs.
"""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from statistics import mean, median

from screen import ROOT, inventory, load

M5 = ROOT / "m5-ultra"
VOCAB = 248320
PROMPTS = {
    32000: "4df048014fe870a3177e0e624dbe626ac1c05fb0caa85fefecc3c1de2af05aad",
    64000: "0c19013698c2c4d7f89421b03ff7bf4cbb738c90141e618e4686b63f68d09955",
    128000: "772bd338a16f49a5a26ae4c9a467e4ccb7bb058e1ffca1d614b2f1be880a63e0",
    256000: "13981a34995184a26ec825a55d5ca100f5f8d53e538221d07fc95164eaa181f6",
}
ARMS = ("attn-r1a", "attn-r3b", "attn-r3c", "attn-r1d")
LONG = ("controls_r3_long", "50b9690a5f9b7f2deffbcceccc2090b6022fc797edcd0f143628f13d48280429")
CONTROLS = {
    32000: ("controls_r3", "ebfe33f7b251efc5088455fe04a97f13e6857cb5f195b95559ec1f101a4bf172"),
    64000: ("controls_r3_64", "557a4697edffbc91e0cdfc6c68178247fd864815c2afbd1b88790a5c77b842ce"),
    128000: LONG,
    256000: LONG,
}


def check(ok, where):
    if not ok:
        raise ValueError(f"invalid or inconsistent evidence: {where}")


def positive(x):
    return math.isfinite(x) and x > 0


def verify(folder, raw=None):
    folded, retained, _ = inventory()
    hashes = {}
    for line in (folder / "bin.sha").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        key = "/".join(Path(name).parts[-3:])
        check(key not in hashes and len(bytes.fromhex(digest)) == 32, name)
        hashes[key] = digest
    check(hashes["data/q.gguf"] == "e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520"
          and hashes["suffix.json"] == "f4e1e2a10e36350ef30a38fcd5577ba4f5befb6f8947ac21112ecbf78110e231", "inputs")
    n = load(folder / ARMS[0] / "run.jsonl")["n"]
    prompt = "short.json" if n == 32000 else f"prompt{n//1000}k.json"
    exe, binary = CONTROLS[n]
    check(hashes[exe] == binary and hashes[prompt] == PROMPTS[n], prompt)
    prism = next(x["ms"] for x in load(M5 / "summary.json")["b"]["rows"] if x["ctx"] == n)
    cap = load(folder / ARMS[0] / "info.json")["ctx"]
    check(cap == (65536 if n == 64000 else 262144) and positive(prism), "capacity")
    rows, splits, logits, ids = [], {}, {}, {}
    frozen_ids_match = True
    initial_swaps = load(folder / ARMS[0] / "info.json")["before"]["swapouts"]
    for arm in ARMS:
        path = folder / arm
        out = path / str(n)
        info, run = load(path / "info.json"), load(path / "run.jsonl")
        cfg = dict(v.split("=") for v in (path / "config.txt").read_text().split())
        check(int(cfg["LUNATIC_ATTN_R3"]) == int("r3" in arm)
              and int(cfg.get("P003_N", n)) == n and int(cfg.get("CAP", cap)) == cap, path)
        check(info["gpu"] == "Apple M5 Ultra" and info["ctx"] == cap and info["sidecar_in_memory"]
              and run["n"] == n and run["incremental_from"] == 0, path)
        samples = [info["before"], info["after_sidecar"], load(path / "after_load.json")["memory"]]
        cursor, prefill = 0, 0.0
        for line in (path / "chunks.jsonl").read_text().splitlines():
            chunk = json.loads(line)
            check(chunk["from"] == cursor < n and chunk["to"] == min(n, cursor + 4096)
                  and bool(chunk.get("head")) == (chunk["to"] == n) and positive(chunk["wall_ms"]), path)
            prefill += chunk["wall_ms"]
            samples.append(chunk["memory"])
            cursor = chunk["to"]
        check(cursor == n and math.isclose(prefill, run["cumulative_prefill_ms"])
              and math.isclose(prefill, run["prefix"]["ttft_ms"]), path)
        row = {}
        for k, length, hit in [("prefix", n, 0), ("cached", n + 128, n + 63)]:
            x = load(out / f"{k}.json")
            ref = load(M5 / "evidence/q" / str(n) / f"{k}.json")
            check(x == run[k] and x["prompt_tokens"] == length and x["cached_tokens"] == hit
                  and x["spec_passes"] == 0 and x["n_predict"] == len(x["generated"]) == 64
                  and all(type(t) is int and 0 <= t < VOCAB for t in x["generated"])
                  and x["generated"] == ids.setdefault(k, x["generated"]), out / k)
            frozen_ids_match &= x["generated"] == ref["generated"]
            check(x["decode_steps"] == len(x["wall_ms"]) == len(x["submit_ms"]) == 63
                  and all(map(positive, x["wall_ms"] + x["submit_ms"] + [x["ttft_ms"]]))
                  and math.isclose(sum(x["wall_ms"]), x["decode_ms"], rel_tol=.001)
                  and math.isclose(63 * x["ms_per_step"], x["decode_ms"])
                  and math.isclose(x["decode_tps"] * x["decode_ms"], 63000), out / k)
            samples.append(x["memory_after"])
            row[k + "_ms"], row[k + "_tps"] = x["ms_per_step"], x["decode_tps"]
            key = f"{arm}/{n}/{k}.logits.f32"
            check(logits.setdefault(k, hashes[key]) == hashes[key], key)
            if raw:
                data = (raw / key).read_bytes()
                check(len(data) == 4 * VOCAB and hashlib.sha256(data).hexdigest() == hashes[key], raw / key)
                scores = struct.unpack(f"<{VOCAB}f", data)
                check(all(map(math.isfinite, scores))
                      and scores.index(max(scores)) == x["generated"][0], raw / key)
        check(all(s["host_rc"] == s["proc_rc"] == s["pressure_rc"] == 0 and s["pressure"] == 1
                  and s["swapouts"] == initial_swaps for s in samples), f"{arm} pressure")
        replay = load(out / "replay.json")
        splits[arm] = replay["split"]
        check(replay["pos"] == n and 1 < replay["split"] <= 32 and (n > 64000 or replay["split"] == 32)
              and [replay["token"], replay["expected"]] == run["prefix"]["generated"][:2]
              and sorted(replay["stripped"]) == sorted(folded)
              and sorted(replay["remaining_matvecs"]) == sorted(retained), out / "replay.json")
        draws = replay["rows"]
        check(len(draws) == 36 and all(d["round"] == i and d["warmup"] == (i < 4)
              for i, d in enumerate(draws)), arm)
        for k in ("full_ms", "rest_ms", "only_ms"):
            check(all(positive(d[k]) for d in draws), k)
            row[k] = median(d[k] for d in draws[4:])
        rows.append(row)

    check(len(set(splits.values())) == 1, "split changed within the comparison")
    # Matched Q4 denominator in each arm. Remaining budget includes the FWHT.
    result = dict(n=n, ctx=cap, split=splits, raw_checked=bool(raw), prism_ms=prism,
                  frozen_q4_ids_match=frozen_ids_match)
    for tag, pair in (("r1", (rows[0], rows[3])), ("r3", rows[1:3])):
        avg = {k: mean(x[k] for x in pair) for k in rows[0]}
        target = min(prism, avg["prefix_ms"] / 1.5)
        result[tag] = dict(avg, q4_only=avg["prefix_ms"] / 1.5 - avg["rest_ms"],
                           both=target - avg["rest_ms"],
                           both_alt=target - (avg["full_ms"] - avg["only_ms"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("raw", type=Path, nargs="?")
    opts = parser.parse_args()
    print(json.dumps(verify(opts.folder, opts.raw), indent=2, allow_nan=False))
