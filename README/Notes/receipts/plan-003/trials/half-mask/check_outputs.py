"""Check the eight shared M=1 projection outputs against signed scalar PTQ1_0.

Run after saving out_K_N.f32 per shape. The oracle samples 128 rows per shape,
including the first and last rows. Also check all 512 real rows of the
partially populated final 1,024-row head tile. No NumPy or Metal dependency.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from project import MANIFEST, MANIFEST_SHA, MODEL_SHA, LIMIT, check, digest, errors, oracle


def check_tail(gguf, shape, x, raw):
    # For N=128 the frozen scalar sampler visits every row in sequence.
    k, n = shape["K"], shape["N"]
    check((k, n) == (5120, 248320), "unexpected partial tile")
    refs = {}
    for start in range(n - n % 1024, n, 128):
        offset = shape["offset"] + start * (k // 128) * 28
        block = oracle(gguf, dict(shape, offset=offset, N=128), x)
        refs.update({start + i: value for i, value in block.items()})
    rel, peak = errors(raw, n, refs)
    return dict(rows=len(refs), relative_l2=rel, max_abs=peak, ok=rel <= LIMIT)


def compare(model, decode, outputs):
    check(digest(MANIFEST) == MANIFEST_SHA, "decode manifest mismatch")
    for line in MANIFEST.read_text().splitlines():
        sha, name = line.split()
        check(digest(decode / name) == sha, f"wrong fixture: {name}")
    check(model.stat().st_size == 5993834848 and digest(model) == MODEL_SHA, "wrong GGUF")
    shapes = json.loads((decode / "shapes.json").read_text())
    rows = []
    with model.open("rb") as gguf:
        for shape in shapes:
            k, n = shape["K"], shape["N"]
            x = struct.unpack(f"<{k}f", (decode / f"act_{k}.f32").read_bytes())
            target = oracle(gguf, shape, x)
            path = outputs / f"out_{k}_{n}.f32"
            raw = path.read_bytes()
            rel, peak = errors(raw, n, target)
            rows.append(dict(name=shape["name"], count=shape["count"], sha256=hashlib.sha256(raw).hexdigest(),
                             relative_l2=rel, max_abs=peak, row0=struct.unpack_from("<f", raw)[0],
                             expected0=target[0], ok=rel <= LIMIT))
            if n % 1024:
                rows[-1]["tail"] = check_tail(gguf, shape, x, raw)
                rows[-1]["ok"] &= rows[-1]["tail"]["ok"]
    check(len(rows) == 8 and sum(r["count"] for r in rows) == 401, "wrong coverage")
    check(sum("tail" in r for r in rows) == 1, "missing head tail")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("gguf", "decode", "outputs"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    results = compare(args.gguf, args.decode, args.outputs)
    print(json.dumps(results, indent=2, allow_nan=False))
    if not all(r["ok"] for r in results):
        raise SystemExit("Failed signed PTQ1_0 check")
