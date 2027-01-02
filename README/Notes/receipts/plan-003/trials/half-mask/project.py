"""Run frozen Prism project M=1 off/on/on/off under the caller's GPU lock.

Usage: python3 -B project.py PROJECT BONSAI.gguf DECODE_DIR FRESH_OUTPUT_DIR
Each arm is eight fresh processes. Graph times exclude FWHT and process setup.
The environment switch requests a dispatch. Only a trace can prove kernel identity.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import struct
import subprocess

MANIFEST = Path(__file__).resolve().parents[1] / "decode.sha256"
MANIFEST_SHA = "9cb932e4faa46ab6f18f81bd87ca0b062b12419e9199b2d57c6c0829241a6034"
MODEL_SHA = "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe"
ARMS = ("a0", "b1", "c1", "d0")
LIMIT = 0.002


def check(ok, what):
    if not ok:
        raise ValueError(what)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(4 << 20), b""):
            h.update(piece)
    return h.hexdigest()


# Signed base-three digits from successive floors. Logical order follows
# 16 bytes x 5 fields, then 8 x 5, then 2 x 4. No masked-half arithmetic.
TRITS = [[(3*p*b)//256 - 3*((p*b)//256) - 1 for b in range(256)]
         for p in (1, 3, 9, 27, 81)]
ORDER = [(base+i, TRITS[j]) for base, width, depth in ((0, 16, 5), (16, 8, 5), (24, 2, 4))
         for j in range(depth) for i in range(width)]


def oracle(gguf, shape, x):
    """Accumulate one signed scalar product at a time in logical K order, FP64."""
    stride = shape["K"] // 128 * 28
    targets = {}
    for i in range(128):
        row = i * (shape["N"] - 1) // 127
        gguf.seek(shape["offset"] + row * stride)
        raw = gguf.read(stride)
        check(len(raw) == stride, "short GGUF read")
        total = 0.0
        k = 0
        for codes, scale in struct.iter_unpack("<26se", raw):
            for byte, trits in ORDER:
                total += x[k] * (scale * trits[codes[byte]])
                k += 1
        targets[row] = total
    check(len(targets) == 128 and all(map(math.isfinite, targets.values()))
          and any(targets.values()), shape["name"])
    return targets


def errors(raw, n, targets):
    check(len(raw) == 4*n and all(math.isfinite(v) for v, in struct.iter_unpack("<f", raw)),
          "wrong output length or non-finite output")
    delta = [struct.unpack_from("<f", raw, 4*i)[0] - f for i, f in targets.items()]
    return math.hypot(*delta) / math.hypot(*targets.values()), max(map(abs, delta))


def validate_timing(t, k, n):
    wb = n * (k // 128) * 28
    copies = min(512, ((256 << 20) + wb - 1) // wb)
    check((t["m"], t["k"], t["n"], t["copies"], t["weight_bytes"], t["weight_set_bytes"])
          == (1, k, n, copies, wb, copies*wb), "unexpected projection shape or cache dilution")
    check(t["timer"] == "synchronous_ggml_wall" and t["warmups"] == 2
          and len(t["us"]) == t["reps"] == 7
          and all(math.isfinite(us) and us > 0 for us in t["us"])
          and math.isclose(t["median_us"], median(t["us"]), abs_tol=1e-6), "invalid timing")


def trial(project, model, decode, out):
    project = project.resolve(strict=True)
    check(not out.exists() and os.access(project, os.X_OK), "need fresh output and executable project")
    check(digest(MANIFEST) == MANIFEST_SHA, "unexpected decode manifest")
    hashes = {name: sha for sha, name in (s.split() for s in MANIFEST.read_text().splitlines())}
    for name, sha in hashes.items():
        check(digest(decode / name) == sha, f"wrong decode fixture {name}")
    shapes = json.loads((decode / "shapes.json").read_text())
    check(len(shapes) == 8 and sum(s["count"] for s in shapes) == 401, "wrong shape inventory")
    check(model.stat().st_size == 5993834848 and digest(model) == MODEL_SHA, "wrong Bonsai GGUF")
    refs = {}
    with model.open("rb") as f:
        for s in shapes:
            k = s["K"]
            x = struct.unpack(f"<{k}f", (decode / f"act_{k}.f32").read_bytes())
            refs[s["name"]] = oracle(f, s, x)

    # Prism caches getenv() in static locals. Start a new process for every shape.
    env = {key: v for key, v in os.environ.items() if not key.startswith("GGML_METAL_")}
    out.mkdir(parents=True)
    output = out / "current.f32"
    summary = dict(project_sha=digest(project), runner_sha=digest(Path(__file__)),
                   gguf_sha=MODEL_SHA, manifest_sha=MANIFEST_SHA, order=ARMS,
                   projections=401, limit=LIMIT, weighted_ms={}, failed=[])
    first = {}
    with (out / "rows.jsonl").open("w") as log, (out / "stderr.log").open("w") as err:
        for arm in ARMS:
            sn = int(arm[1])
            times = []
            for s in shapes:
                k, n, name = s["K"], s["N"], s["name"]
                act = f"act_{k}.f32"
                cmd = [project, model, str(s["offset"]), str(n), str(k), "1", decode / act, output]
                print(arm, name, file=err, flush=True)
                proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=err,
                                      env=dict(env, GGML_METAL_PTQ1_SN=str(sn)))
                t = json.loads(proc.stdout)
                validate_timing(t, k, n)
                raw = output.read_bytes()
                output.unlink()
                rel, peak = errors(raw, n, refs[name])
                key = (sn, name)
                repeat = raw == first[key] if key in first else None
                first.setdefault(key, raw)
                if repeat is False or rel > LIMIT:
                    summary["failed"].append([arm, name])
                row = dict(arm=arm, sn=sn, name=name, offset=s["offset"], count=s["count"],
                           input_sha=hashes[act], output_sha=hashlib.sha256(raw).hexdigest(),
                           repeat_equal=repeat, relative_l2=rel, max_abs=peak, raw=t)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                times.append(s["count"] * t["median_us"])
            summary["weighted_ms"][arm] = math.fsum(times)/1000
            print(arm, summary["weighted_ms"][arm], "ms", flush=True)
    a, b, c, d = summary["weighted_ms"].values()
    summary.update(off_ms=(a+d)/2, on_ms=(b+c)/2, off_over_on=(a+d)/(b+c),
                   identical_across_modes=[name for name in refs if first[0, name] == first[1, name]])
    report = json.dumps(summary, allow_nan=False, indent=2)
    (out / "summary.json").write_text(report + "\n")
    print(report)
    check(not summary["failed"], "relative L2 or within-mode repeat check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("project", "gguf", "decode", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    trial(args.project, args.gguf, args.decode, args.out)
