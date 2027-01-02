#!/usr/bin/env python3
"""M5 isolated split-count sweep: R=1,3,6 x S=2,4,6,8,12,16,24,32.

Runs the existing committed kv_attn.metal/kvbench/metallib only (no full-step,
no new shader). Two clearly separated records:
- kind=validate: toy kv_len=256, layers=1, dumped Q/K/V/part arrays kept in
  scratch (KV_ARRAYS_DIR) with SHA-256 hashes recorded; numpy reference checked.
- kind=timing: kv_len=32000, layers=16, each invocation's 7 raw timing reps
  preserved in `raw`; no legacy 64K/32K arrays are altered.
"""
import hashlib
import json
import os
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_kv_repeat as m  # noqa: E402

m.BENCH = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/kvbench")
m.LIB = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/kv_attn.metallib")
OUT = HERE
ARRAYS = pathlib.Path(os.environ.get("KV_ARRAYS_DIR", "/Users/matt/p003-m5/kv-s-sweep-arrays"))
KERNELS = [("kv_r1_nopref", 1), ("kv_r3", 3), ("kv_r6", 6)]
S_LIST = [2, 4, 6, 8, 12, 16, 24, 32]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if ARRAYS.exists():
        shutil.rmtree(ARRAYS)
    ARRAYS.mkdir(parents=True)
    rows = []
    for kernel, R in KERNELS:
        for S in S_LIST:
            d = ARRAYS / f"{kernel}_s{S}"
            d.mkdir()
            m.run(kernel, 256, S, 1, R, dump=d)
            err = m.validate(kernel, d, 256, S)
            rec = {
                "kind": "validate", "toy_kv_len": 256, "S": S, "kernel": kernel, "R": R,
                "max_rel": err,
                "arrays": {f: {"bytes": (d / f).stat().st_size, "sha256": sha(d / f)}
                           for f in ("q.f32", "k.u32", "v.u32", "part.f32")},
            }
            rows.append(rec)
            print(f"validate {kernel:14s} R={R} S={S:2d} max_rel={err:.3g}", flush=True)
    for kernel, R in KERNELS:
        for S in S_LIST:
            t = m.run(kernel, 32000, S, 16, R)
            ms = t["gpu_us_median"] / 1000.0
            rec = {
                "kind": "timing", "kernel": kernel, "R": R, "S": S,
                "kv_len": 32000, "layers": 16,
                "gpu_ms_median": ms,
                "gpu_ms_min": t["gpu_us_min"] / 1000.0,
                "gpu_ms_max": t["gpu_us_max"] / 1000.0,
                "wall_ms_median": t["wall_us_median"] / 1000.0,
                "raw": t["raw"],
            }
            rows.append(rec)
            print(f"timing   {kernel:14s} R={R} S={S:2d} gpu_ms={ms:.3f} "
                  f"[{rec['gpu_ms_min']:.3f},{rec['gpu_ms_max']:.3f}]", flush=True)
    (OUT / "s_sweep.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {}
    for r in rows:
        if r["kind"] == "timing":
            summary.setdefault(r["kernel"], {})[str(r["S"])] = round(r["gpu_ms_median"], 3)
    (OUT / "s_sweep_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
