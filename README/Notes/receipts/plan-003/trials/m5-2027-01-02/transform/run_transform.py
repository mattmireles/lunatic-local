"""Validate and time the M5 block-1024 WHT kernels against the fixture manifest.

Caller must hold /tmp/qween-gpu.lock (and heavy.sh --quiet).

Usage:
  run_transform.py [fwbench] [wht.metallib] [bin_dir] [common_dir]

`bin_dir` is the scratch directory produced by
  gen_fixture.py --out <bin_dir> --manifest manifest.json --common <common_dir>
and holds signs_*.f32/f16, synthetic .in/.out files and real_*.out files.
"""
import hashlib
import json
import pathlib
import statistics
import subprocess
import sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
BENCH = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fwbench")
LIB = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/wht.metallib")
BIN = pathlib.Path(sys.argv[3] if len(sys.argv) > 3 else "/Users/matt/p003-m5/transform-fixtures")
COMMON = pathlib.Path(sys.argv[4] if len(sys.argv) > 4 else "/tmp/p003-common-JagllPqZ")
OUTDIR = HERE
PREFILL_COUNTS = {"std_5120": 128, "gdn_6144_perm": 48, "gdn_6144_plain": 16, "gatef_17408": 64}


def run_kernel(kernel, width, rows, perm, f16, xfile, sfile, yfile, copies=128):
    cmd = [str(BENCH), str(LIB), kernel, str(width), str(rows), str(perm),
           "1" if f16 else "0", str(xfile), str(sfile), str(yfile), str(copies)]
    raw = subprocess.check_output(cmd, text=True)
    lines = [json.loads(l) for l in raw.splitlines() if l.strip().startswith("{")]
    assert len(lines) == 9, (kernel, lines[:1])
    reps = [l for l in lines if l["rep"] >= 0]
    return {
        "gpu_us_median": statistics.median(x["gpu_us"] for x in reps),
        "gpu_us_min": min(x["gpu_us"] for x in reps),
        "gpu_us_max": max(x["gpu_us"] for x in reps),
        "wall_us_median": statistics.median(x["wall_us"] for x in reps),
        "copies": copies,
        "raw": lines,
    }


def rel_l2(got, want):
    got = got.astype(np.float64)
    want = want.astype(np.float64)
    return float(np.linalg.norm(got - want) / np.linalg.norm(want))


def sha_f32(a):
    return hashlib.sha256(np.asarray(a, dtype="<f4").tobytes()).hexdigest()


def permute_grouped(x, perm):
    if not perm:
        return x
    m, k = x.shape
    assert k == 6144
    return x.reshape(m, 3, 16, 128).transpose(0, 2, 1, 3).reshape(m, k)


def fwht(x):
    y = np.asarray(x, dtype=np.float32).copy()
    for b in range(10):
        z = y.reshape(-1, 2, 1 << b)
        first = z[:, 0, :].copy()
        z[:, 0, :] += z[:, 1, :]
        z[:, 1, :] = first - z[:, 1, :]
    return y / 32.0


def main():
    manifest = json.loads((HERE / "manifest.json").read_text())
    out = pathlib.Path("/tmp/m5_wht_out.bin")
    results = []

    for case in manifest["synthetic_forward"]:
        name, width, rows, perm, dtype = (case["name"], case["width"], case["rows"],
                                          case["perm"], case["dtype"])
        f16 = dtype == "f16"
        sign_ext = "f16" if f16 else "f32"
        sfile = BIN / manifest["signs_files"][str(width)][sign_ext]["file"]
        kernels = (["fw_f16_shared8", "fw_f16_vec8", "fw_f16_warp"] if f16
                   else ["fw_ref256", "fw_f32_shared8", "fw_f32_vec8", "fw_f32_warp"])
        for k in kernels:
            t = run_kernel(k, width, rows, perm, f16, BIN / case["input"], sfile, out)
            dt = "<f2" if f16 else "<f4"
            got = np.fromfile(out, dt)
            want = np.fromfile(BIN / case["expected"], dt)
            assert got.shape == want.shape and np.isfinite(got).all()
            err = rel_l2(got, want)
            maxabs = float(np.max(np.abs(got.astype(np.float64) - want.astype(np.float64))))
            tol = 2e-5 if not f16 else 2e-3
            assert err <= tol, f"{name} {k}: rel L2 {err}"
            results.append(dict(group="synthetic_forward", case=name, kernel=k, width=width,
                                rows=rows, perm=perm, dtype=dtype, relative_l2=err,
                                max_abs=maxabs, **t))
            print(f"{name:26s} {k:16s} rel={err:.3g} gpu_med={t['gpu_us_median']:.2f}us", flush=True)

    # Real M=128 frozen M2 activation retest (common fixture).
    bench = []
    for case in manifest["real_m128"]:
        label, width, perm = case["label"], case["width"], case["perm"]
        in32 = pathlib.Path(case["input"])
        if not in32.is_absolute():
            in32 = COMMON / in32
        s32 = BIN / manifest["signs_files"][str(width)]["f32"]["file"]
        s16 = BIN / manifest["signs_files"][str(width)]["f16"]["file"]
        x = np.fromfile(in32, "<f4").reshape(128, width)
        x16_path = pathlib.Path(f"/tmp/m5_frozen_{label}_f16.in")
        x16_path.write_bytes(x.astype(np.float16).astype("<f2").tobytes())
        x16g = permute_grouped(x.astype(np.float16).astype(np.float32), perm)
        ref16 = fwht(x16g * np.fromfile(s16, "<f2").astype(np.float32)).astype(np.float16)
        for k in ["fw_ref256", "fw_f32_shared8", "fw_f32_vec8"]:
            t = run_kernel(k, width, 128, perm, False, in32, s32, out)
            got = np.fromfile(out, "<f4").reshape(128, width)
            want = np.fromfile(BIN / case["expected"], "<f4").reshape(128, width)
            err = rel_l2(got, want)
            h16 = sha_f32(got.astype(np.float16))
            assert err <= 2e-5, f"{label} {k}: rel {err}"
            assert h16 == case["expected_f16_as_f32_sha256"], f"{label} {k}: f16 hash {h16}"
            bench.append(dict(group="real_m128", case=label, kernel=k, width=width, rows=128,
                              perm=perm, f16=False, count=PREFILL_COUNTS[label],
                              relative_l2=err, f16_hash_match=True, **t))
            print(f"m128 {label:16s} {k:16s} rel={err:.3g} hash16=True "
                  f"gpu_med={t['gpu_us_median']:.2f}us", flush=True)
        for k in ["fw_f16_shared8", "fw_f16_vec8"]:
            t = run_kernel(k, width, 128, perm, True, x16_path, s16, out)
            got = np.fromfile(out, "<f2").reshape(128, width)
            err = rel_l2(got, ref16)
            assert err <= 2e-3, f"{label} {k}: rel {err}"
            bench.append(dict(group="real_m128", case=label, kernel=k, width=width, rows=128,
                              perm=perm, f16=True, count=PREFILL_COUNTS[label],
                              relative_l2=err, **t))
            print(f"m128 {label:16s} {k:16s} rel={err:.3g} "
                  f"gpu_med={t['gpu_us_median']:.2f}us", flush=True)

    # Inverse-order fixture is checked by gen_fixture.py; report its hash only.
    inv = manifest.get("inverse", [])
    (OUTDIR / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results + bench))
    summary = {"inverse_cases": len(inv)}
    for f16 in (False, True):
        rows = [b for b in bench if b["f16"] == f16]
        for k in sorted(set(b["kernel"] for b in rows)):
            ks = [r for r in rows if r["kernel"] == k]
            if len(ks) == 4:
                summary[f"m128_{'f16' if f16 else 'f32'}_{k}_ms"] = round(
                    sum(r["gpu_us_median"] * r["count"] for r in ks) / 1000.0, 4)
    counts1 = {"std_5120_m1_f32": 129, "gdn_6144_perm_m1_f32": 48,
               "gdn_6144_plain_m1_f32": 16, "gatef_17408_m1_f32": 64}
    for k in ["fw_ref256", "fw_f32_shared8", "fw_f32_vec8", "fw_f32_warp"]:
        ks = [r for r in results if r["kernel"] == k and r["rows"] == 1]
        if len(ks) == 4:
            summary[f"decode257_{k}_ms"] = round(
                sum(r["gpu_us_median"] * counts1[r["case"]] for r in ks) / 1000.0, 4)
    (OUTDIR / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
