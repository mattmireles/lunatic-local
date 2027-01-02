"""Validate and time isolated M5 repeated-KV decode attention kernels.

Usage: run_kv_repeat.py [kvbench] [kv_attn.metallib] [outdir]
Caller holds /tmp/qween-gpu.lock and heavy.sh --quiet. Validation runs small
kv_len=256, S=4, layers=1 with dumped inputs and checks all kernels against an
independent numpy attention reference. Timing runs kv_len=32000, S=32, layers=16
(qwen35 Q4 has 16 full-attention layers) for R=1 nopref, R=1 prefetch, R=2, R=3,
R=6 and reports ms/token plus effective KV bytes/bandwidth.
"""
import json
import pathlib
import statistics
import subprocess
import sys
import tempfile
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
BENCH = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/kvbench")
LIB = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/kv_attn.metallib")
OUTDIR = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else HERE
KERNELS = [("kv_r1_nopref", 1), ("kv_r1_pf", 1), ("kv_r2", 2), ("kv_r3", 3), ("kv_r6", 6)]
N_HEADS, N_KV, HD = 24, 4, 256


def run(kernel, kv_len, S, layers, R, dump=None):
    cmd = [str(BENCH), str(LIB), kernel, str(kv_len), str(S), str(layers), str(R)]
    if dump:
        cmd.append(str(dump))
    raw = subprocess.check_output(cmd, text=True)
    lines = [json.loads(l) for l in raw.splitlines() if l.strip().startswith("{")]
    reps = [l for l in lines if l["rep"] >= 0]
    return {
        "gpu_us_median": statistics.median(x["gpu_us"] for x in reps),
        "gpu_us_min": min(x["gpu_us"] for x in reps),
        "gpu_us_max": max(x["gpu_us"] for x in reps),
        "wall_us_median": statistics.median(x["wall_us"] for x in reps),
        "raw": lines,
    }


def unpack_half2(dev_u32):
    halfs = dev_u32.view("<u2").astype(np.uint16)
    return halfs.view("<f2").astype(np.float32)


def validate(kernel, dump_dir, kv_len, S):
    q = np.fromfile(dump_dir / "q.f32", "<f4").reshape(N_HEADS, HD)
    k_raw = np.fromfile(dump_dir / "k.u32", "<u4")
    v_raw = np.fromfile(dump_dir / "v.u32", "<u4")
    # layout (kv_len, n_kv, hd/2 uint = hd halfs)
    k = unpack_half2(k_raw).reshape(kv_len, N_KV, HD)
    v = unpack_half2(v_raw).reshape(kv_len, N_KV, HD)
    part = np.fromfile(dump_dir / "part.f32", "<f4")
    pad = 2 + 2 * (HD // 2)
    part = part.reshape(N_HEADS, S, 8, pad)
    scale = 1.0 / np.sqrt(HD)
    outs = []
    for h in range(N_HEADS):
        kvh = h // (N_HEADS // N_KV)
        scores = (q[h] * scale).astype(np.float64) @ k[:, kvh, :].astype(np.float64).T
        scores -= scores.max()
        w = np.exp(scores)
        ref = (w / w.sum()) @ v[:, kvh, :].astype(np.float64)
        m = part[h, :, :, 0].astype(np.float64)  # [S,8]
        l = part[h, :, :, 1].astype(np.float64)
        acc = np.zeros((S, 8, HD // 2, 2), dtype=np.float64)
        acc[:, :, :, 0] = part[h, :, :, 2::2].astype(np.float64).reshape(S, 8, HD // 2)
        acc[:, :, :, 1] = part[h, :, :, 3::2].astype(np.float64).reshape(S, 8, HD // 2)
        valid = l > 0
        if not valid.any():
            raise AssertionError("no partials")
        M = max(float(m[valid].max()), 0.0)
        wgt = np.where(valid, np.exp(m - M), 0.0)
        L = float((l * wgt).sum())
        A = (acc * wgt[..., None, None]).sum(axis=(0, 1))
        o = (A / L).reshape(HD)
        err = float(np.linalg.norm(o - ref) / np.linalg.norm(ref))
        assert err <= 2e-3, f"{kernel} head {h}: rel {err}"
        outs.append(err)
    return max(outs)


def main():
    results = []
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        for kernel, R in KERNELS:
            d = td / kernel
            d.mkdir()
            run(kernel, 256, 4, 1, R, dump=d)
            err = validate(kernel, d, 256, 4)
            print(f"validate {kernel:14s} max_rel={err:.3g}", flush=True)
            results.append({"kind": "validate", "kernel": kernel, "R": R, "max_rel": err})

    # Timing: 32,000 positions, S=32 splits, 16 attention layers per token.
    kv_len, S, layers = 32000, 32, 16
    unique_bytes = 16 * N_KV * kv_len * (HD * 2) * 2  # K + V half per position
    for kernel, R in KERNELS:
        t = run(kernel, kv_len, S, layers, R)
        traffic = unique_bytes * (6.0 / R)
        ms = t["gpu_us_median"] / 1000.0
        gbs = traffic / (ms / 1000.0) / 1e9
        rec = dict(kind="timing", kernel=kernel, R=R, kv_len=kv_len, S=S, layers=layers,
                   gpu_ms_median=ms, wall_ms_median=t["wall_us_median"] / 1000.0,
                   gpu_ms_min=t["gpu_us_min"] / 1000.0, gpu_ms_max=t["gpu_us_max"] / 1000.0,
                   assumed_kv_bytes=traffic, implied_GBs=gbs, **{k: v for k, v in t.items() if k != "raw"},
                   raw=t["raw"])
        results.append(rec)
        print(f"{kernel:14s} R={R} gpu_ms={ms:.3f} [{rec['gpu_ms_min']:.3f},{rec['gpu_ms_max']:.3f}] "
              f"traffic={traffic/1e9:.3f}GB implied={gbs:.0f}GB/s", flush=True)
    (OUTDIR / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    summary = {r["kernel"]: {"R": r["R"], "gpu_ms": r.get("gpu_ms_median")}
               for r in results if r["kind"] == "timing"}
    (OUTDIR / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
