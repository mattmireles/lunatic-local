#!/usr/bin/env python3
"""Compare two diagnostic Q4 arms (R1 baseline vs R3 candidate).

Hardened checks for further trials:
- exactly 64 generated IDs in each branch (64 prefix/cold + 64 cached = 128)
  before zipping, so missing/extra IDs fail rather than truncate;
- each logits row must be exactly 248320 little-endian FP32 values;
- every logit must be finite (byte equality alone is not trusted);
- top-1 of each logits row is compared baseline vs candidate and checked
  against generated[0] for that branch.
Exits 1 on any ID mismatch, size/format error, non-finite logit, top-1
mismatch, max_abs > 1e-4 or cosine < 0.999999.
"""
import array
import json
import math
import pathlib
import sys

EXPECTED_FLOATS = 248320
EXPECTED_BYTES = EXPECTED_FLOATS * 4


def read_logits(path):
    raw = path.read_bytes()
    if len(raw) != EXPECTED_BYTES:
        raise ValueError(f"{path}: expected {EXPECTED_BYTES} bytes ({EXPECTED_FLOATS} f32), got {len(raw)}")
    a = array.array("f")
    a.frombytes(raw)
    if sys.byteorder != "little":
        a.byteswap()
    for i, v in enumerate(a):
        if not math.isfinite(v):
            raise ValueError(f"{path}: non-finite logit at {i}")
    return raw, a


def top1(a):
    best_i = 0
    best = a[0]
    for i in range(1, len(a)):
        v = a[i]
        if v > best:
            best = v
            best_i = i
    return {"index": best_i, "value": float(best)}


def compare_logits(base_path, cand_path):
    try:
        bb, a = read_logits(base_path)
        cb, b = read_logits(cand_path)
    except Exception as e:
        return {"ok": False, "error": str(e), "finite": False, "bit_equal": False,
                "count": 0, "max_abs": None, "cosine": None, "top1": None}
    top = {"baseline": top1(a), "candidate": top1(b)}
    top["match"] = top["baseline"]["index"] == top["candidate"]["index"]
    if bb == cb:
        return {"ok": True, "bit_equal": True, "count": len(a), "max_abs": 0.0,
                "cosine": 1.0, "finite": True, "top1": top}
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
    return {"ok": max_abs <= 1e-4 and cos >= 0.999999, "bit_equal": False,
            "count": len(a), "max_abs": max_abs, "cosine": cos, "finite": True, "top1": top}


def main():
    base = pathlib.Path(sys.argv[1])
    cand = pathlib.Path(sys.argv[2])
    br = json.loads((base / "run.jsonl").read_text().strip().splitlines()[0])
    cr = json.loads((cand / "run.jsonl").read_text().strip().splitlines()[0])
    extend = "prefix" in br and "prefix" in cr
    if extend:
        n = str(cr["n"])
        keys = ["prefix", "cached"]
        stems = ["prefix", "cached"]
        base_dir = base / n
        cand_dir = cand / n
    else:
        i = cr.get("run", 0)
        keys = ["cold", "cached"]
        stems = [f"cold_{i}", f"cached_{i}"]
        base_dir = base
        cand_dir = cand
    labels = ["prefix" if extend else "cold", "cached"]
    errors = []
    for side, rec in (("baseline", br), ("candidate", cr)):
        for key in keys:
            gen = rec.get(key, {}).get("generated")
            if not isinstance(gen, list) or len(gen) != 64:
                errors.append(f"{side}.{key}.generated length {len(gen) if isinstance(gen, list) else None} != 64")
    if errors:
        out = {"baseline": str(base), "candidate": str(cand), "ok": False,
               "errors": errors, "id_count": [0, 0], "id_diff_count": None,
               "first_differing_id": None, "prefix_logits": None, "cached_logits": None}
        print(json.dumps(out, indent=1))
        sys.exit(1)
    ids_base = [t for k in keys for t in br[k]["generated"]]
    ids_cand = [t for k in keys for t in cr[k]["generated"]]
    if len(ids_base) != 128 or len(ids_cand) != 128:
        errors.append(f"id counts {len(ids_base)}/{len(ids_cand)} != 128")
    diffs = [i for i, (x, y) in enumerate(zip(ids_base, ids_cand)) if x != y]
    first = None
    if diffs:
        i = diffs[0]
        first = {"index": i, "branch": labels[0 if i < 64 else 1],
                 "offset": i if i < 64 else i - 64,
                 "baseline": ids_base[i], "candidate": ids_cand[i]}
    lp = compare_logits(base_dir / f"{stems[0]}.logits.f32", cand_dir / f"{stems[0]}.logits.f32")
    lc = compare_logits(base_dir / f"{stems[1]}.logits.f32", cand_dir / f"{stems[1]}.logits.f32")
    top1_generated = {}
    for label, logs, rec_b, rec_c in (
        (labels[0], lp, br, cr),
        (labels[1], lc, br, cr),
    ):
        if logs.get("top1"):
            top1_generated[label] = {
                "baseline_generated0_matches_top1": rec_b[keys[labels.index(label)]]["generated"][0] == logs["top1"]["baseline"]["index"],
                "candidate_generated0_matches_top1": rec_c[keys[labels.index(label)]]["generated"][0] == logs["top1"]["candidate"]["index"],
            }
        else:
            top1_generated[label] = None
    top1_ok = (
        lp.get("top1") is not None and lc.get("top1") is not None
        and lp["top1"]["match"] and lc["top1"]["match"]
        and all(v["baseline_generated0_matches_top1"] and v["candidate_generated0_matches_top1"]
                for v in top1_generated.values() if v is not None)
    )
    ok = (
        not errors and not diffs
        and lp.get("ok", False) and lc.get("ok", False)
        and top1_ok
    )
    out = {
        "baseline": str(base), "candidate": str(cand), "ok": ok,
        "errors": errors,
        "id_count": [len(ids_base), len(ids_cand)], "id_diff_count": len(diffs),
        "first_differing_id": first, "prefix_logits": lp, "cached_logits": lc,
        "top1_generated": top1_generated,
        "prefix_tps": cr[keys[0]]["decode_tps"], "cached_tps": cr[keys[1]]["decode_tps"],
        "prefill_ms": cr.get("cumulative_prefill_ms", cr[keys[0]].get("ttft_ms")),
    }
    print(json.dumps(out, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
