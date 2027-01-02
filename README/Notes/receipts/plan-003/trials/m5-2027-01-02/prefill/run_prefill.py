"""Validate and time the M5 PTQ1_0 prefill kernels on the frozen common inputs.

Usage: run_prefill.py [prefbench] [pf_m5.metallib] [prefill_fixture_dir] [gguf]
Caller holds /tmp/qween-gpu.lock and heavy.sh --quiet. Writes results.jsonl and
summary.json beside this script.
"""
import json
import pathlib
import statistics
import subprocess
import sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
BENCH = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/prefbench")
LIB = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/pf_m5.metallib")
FIX = pathlib.Path(sys.argv[3] if len(sys.argv) > 3 else "/Users/matt/p003-m5/prefill-fixtures")
GGUF = pathlib.Path(sys.argv[4] if len(sys.argv) > 4 else "/Users/matt/models/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")
OUTDIR = HERE


def decode_sample_rows(gguf, offset, n, k, rows):
    raw = np.memmap(gguf, dtype="u1", mode="r", offset=offset, shape=(n, k // 128, 28))
    blk = np.array(raw[rows])
    del raw
    p = []
    for beg, end, sz in [(0, 16, 5), (16, 24, 5), (24, 26, 4)]:
        for power in range(sz):
            byte = (blk[:, :, beg:end].astype(np.int32) * 3 ** power) % 256
            p.append(byte * 3 // 256 - 1)
    d = blk[:, :, 26:28].copy().view("<f2").astype(np.float32)
    w = np.concatenate(p, axis=2) * d
    return w.reshape(len(rows), k).astype(np.float32)


def run(kernel, t, xfile, out):
    cmd = [str(BENCH), str(LIB), kernel, str(GGUF), str(t["offset"]),
           str(t["n"]), str(t["k"]), "128", str(xfile), str(out)]
    raw = subprocess.check_output(cmd, text=True)
    lines = [json.loads(l) for l in raw.splitlines() if l.strip().startswith("{")]
    assert len(lines) == 9, (kernel, lines[:1])
    reps = [l for l in lines if l["rep"] >= 0]
    return {
        "gpu_us_median": statistics.median(x["gpu_us"] for x in reps),
        "gpu_us_min": min(x["gpu_us"] for x in reps),
        "gpu_us_max": max(x["gpu_us"] for x in reps),
        "wall_us_median": statistics.median(x["wall_us"] for x in reps),
        "copies": lines[0]["copies"],
        "raw": lines,
    }


def main():
    manifest = json.loads((FIX / "manifest.json").read_text())
    results = []
    out = pathlib.Path("/tmp/m5_pref_out.f32")
    kernels = ["pf_ref", "pf_n64", "pf_n64_seq"]
    for t in manifest["tensors"]:
        x = np.fromfile(FIX / t["input"], "<f2").astype(np.float32).reshape(128, t["k"])
        rows = np.linspace(0, t["n"] - 1, 128, dtype=int)
        w = decode_sample_rows(GGUF, t["offset"], t["n"], t["k"], rows)
        ref = (x.astype(np.float64) @ w.astype(np.float64).T).astype(np.float32)
        for kernel in kernels:
            tm = run(kernel, t, FIX / t["input"], out)
            y = np.fromfile(out, "<f4").reshape(128, t["n"])[:, rows]
            err = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
            assert err <= 2e-3, f"{t['name']} {kernel}: rel {err}"
            rec = dict(name=t["name"], kernel=kernel, n=t["n"], k=t["k"], count=t["count"],
                       relative_l2=err, **tm)
            results.append(rec)
            print(f"{t['name']:26s} {kernel:7s} rel={err:.3g} gpu_med={tm['gpu_us_median']:.2f}us "
                  f"copies={tm['copies']}", flush=True)
    (OUTDIR / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    summary = {}
    for kernel in kernels:
        ks = [r for r in results if r["kernel"] == kernel]
        summary[kernel] = {
            "count": sum(r["count"] for r in ks),
            "sum_gpu_ms": round(sum(r["gpu_us_median"] * r["count"] for r in ks) / 1000.0, 4),
            "sum_wall_ms": round(sum(r["wall_us_median"] * r["count"] for r in ks) / 1000.0, 4),
        }
    (OUTDIR / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
