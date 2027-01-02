#!/usr/bin/env python3
"""Compare two controls_r3 arms (R1 baseline vs R3 candidate).

Checks all 128 generated IDs (64 prefix + 64 cached follow-up), finite logits,
bit equality, max |logit diff| and cosine similarity for each branch. Exits 1
on any ID mismatch, non-finite logit, max_abs > 1e-4 or cosine < 0.999999.
"""
import array
import json
import math
import pathlib
import sys

VOCAB = 151936


def read_logits(path):
    a = array.array("f")
    with open(path, "rb") as f:
        a.fromfile(f, path.stat().st_size // 4)
    return a


def compare_logits(base_path, cand_path):
    bb = base_path.read_bytes()
    cb = cand_path.read_bytes()
    if bb == cb:
        n = len(bb) // 4
        return {"bit_equal": True, "count": n, "max_abs": 0.0, "cosine": 1.0, "finite": True}
    a = read_logits(base_path)
    b = read_logits(cand_path)
    if len(a) != len(b):
        return {"bit_equal": False, "count": [len(a), len(b)], "error": "length mismatch", "finite": False}
    finite = all(math.isfinite(v) for v in a) and all(math.isfinite(v) for v in b)
    max_abs = 0.0
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        d = abs(x - y)
        if d > max_abs:
            max_abs = d
        dot += x * y
        na += x * x
        nb += y * y
    cos = dot / math.sqrt(na * nb) if na > 0 and nb > 0 else 0.0
    return {"bit_equal": False, "count": len(a), "max_abs": max_abs, "cosine": cos, "finite": finite}


def main():
    base = pathlib.Path(sys.argv[1])
    cand = pathlib.Path(sys.argv[2])
    br = json.loads((base / "run.jsonl").read_text().strip().splitlines()[0])
    cr = json.loads((cand / "run.jsonl").read_text().strip().splitlines()[0])
    n = str(cr["n"])
    ids_base = br["prefix"]["generated"] + br["cached"]["generated"]
    ids_cand = cr["prefix"]["generated"] + cr["cached"]["generated"]
    diffs = [i for i, (x, y) in enumerate(zip(ids_base, ids_cand)) if x != y]
    first = None
    if diffs:
        i = diffs[0]
        first = {"index": i, "branch": "prefix" if i < 64 else "cached",
                 "offset": i if i < 64 else i - 64,
                 "baseline": ids_base[i], "candidate": ids_cand[i]}
    lp = compare_logits(base / n / "prefix.logits.f32", cand / n / "prefix.logits.f32")
    lc = compare_logits(base / n / "cached.logits.f32", cand / n / "cached.logits.f32")
    ok = (
        not diffs
        and lp.get("finite", False) and lc.get("finite", False)
        and lp.get("max_abs", 1e9) <= 1e-4 and lc.get("max_abs", 1e9) <= 1e-4
        and lp.get("cosine", 0.0) >= 0.999999 and lc.get("cosine", 0.0) >= 0.999999
    )
    out = {
        "baseline": str(base), "candidate": str(cand), "ok": ok,
        "id_count": [len(ids_base), len(ids_cand)], "id_diff_count": len(diffs),
        "first_differing_id": first, "prefix_logits": lp, "cached_logits": lc,
        "prefix_tps": cr["prefix"]["decode_tps"], "cached_tps": cr["cached"]["decode_tps"],
        "prefill_ms": cr["cumulative_prefill_ms"],
    }
    print(json.dumps(out, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
