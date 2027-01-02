"""Portable generator for the M5 signed block-1024 transform fixtures.

Sections:
- synthetic_forward: deterministic exact F32 (M=1) and F16 (M=4) forward vectors
- real_m128: the coordinator's frozen M2 raw F32 activations (common fixture),
  checked against its rotated.tsv hashes under kernels.py conventions
- inverse: embedding-inverse order (H then signs) and composition identity

Oracle: normalized Sylvester Walsh-Hadamard H per 1024-element block, applied to
signs[j] * x[perm(j)] (sign then H). The width-6144 grouped-GDN permutation maps
tiled source [rep=3, nk=16, hd=128] to grouped [nk=16, rep=3, hd=128] as llama.cpp
ggml_permute(0,2,1,3). Signs come from the pinned Bonsai GGUF metadata.

Binary .in/.out/sign files are written to --out (scratch); only the generator,
manifest.json and hashes belong in Git.
"""
import argparse
import hashlib
import json
import pathlib
import struct
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_GGUF = pathlib.Path("/Users/matt/models/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")
DEFAULT_COMMON = pathlib.Path("/tmp/p003-common-JagllPqZ")
SIGN_WIDTHS = [5120, 6144, 17408]


def read_prism_signs(path):
    with open(path, "rb") as f:
        data = f.read(100 * 1024 * 1024)
    pos = 0
    def rd(n):
        nonlocal pos
        b = data[pos:pos + n]
        pos += n
        return b
    assert rd(4) == b"GGUF"
    ver, = struct.unpack("<I", rd(4))
    assert ver == 3
    nt, nkv = struct.unpack("<QQ", rd(16))
    del nt
    def rstr():
        n, = struct.unpack("<Q", rd(8))
        return rd(n).decode("utf-8", "replace")
    def rval(t):
        if t in (0, 1): return rd(1)[0]
        if t in (2, 3): return struct.unpack("<H", rd(2))[0]
        if t in (4, 5): return struct.unpack("<i", rd(4))[0]
        if t == 6: return struct.unpack("<f", rd(4))[0]
        if t == 7: return bool(rd(1)[0])
        if t == 8: return rstr()
        if t == 9:
            et, = struct.unpack("<I", rd(4))
            c, = struct.unpack("<Q", rd(8))
            return [rval(et) for _ in range(c)]
        if t == 10: return struct.unpack("<Q", rd(8))[0]
        if t == 11: return struct.unpack("<q", rd(8))[0]
        if t == 12: return struct.unpack("<d", rd(8))[0]
        raise ValueError(t)
    meta = {}
    for _ in range(nkv):
        k = rstr()
        t, = struct.unpack("<I", rd(4))
        meta[k] = rval(t)
    assert meta["prism.hadamard.block_size"] == 1024
    assert meta["prism.hadamard.sign_mode"] == "explicit"
    widths = meta["prism.hadamard.sign_widths"]
    values = meta["prism.hadamard.sign_values"]
    assert widths == SIGN_WIDTHS and len(values) == sum(widths)
    signs, off = {}, 0
    for w in widths:
        v = np.array(values[off:off + w], dtype=np.float32)
        assert set(np.unique(v)) <= {-1.0, 1.0}
        signs[w] = v
        off += w
    return signs


def fwht(x):
    y = np.asarray(x, dtype=np.float32).copy()
    for b in range(10):
        z = y.reshape(-1, 2, 1 << b)
        first = z[:, 0, :].copy()
        z[:, 0, :] += z[:, 1, :]
        z[:, 1, :] = first - z[:, 1, :]
    return y / 32.0


def direct_matrix_block(v):
    r = np.arange(1024, dtype=np.uint32)[:, None]
    c = np.arange(1024, dtype=np.uint32)[None, :]
    p = r & c
    p ^= p >> 16
    p ^= p >> 8
    p ^= p >> 4
    p ^= p >> 2
    p ^= p >> 1
    H = np.where((p & 1).astype(bool), -1.0, 1.0).astype(np.float64) / 32.0
    return (H @ np.asarray(v, dtype=np.float64)).astype(np.float32)


def permute_grouped(x, perm):
    if not perm:
        return x
    m, k = x.shape
    assert k == 6144
    return x.reshape(m, 3, 16, 128).transpose(0, 2, 1, 3).reshape(m, k)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    return sha_bytes(pathlib.Path(path).read_bytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", type=pathlib.Path, default=DEFAULT_GGUF)
    ap.add_argument("--common", type=pathlib.Path, default=DEFAULT_COMMON)
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "fixtures")
    ap.add_argument("--manifest", type=pathlib.Path, default=HERE / "manifest.json")
    ap.add_argument("--allow-missing-common", action="store_true")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    signs = read_prism_signs(args.gguf)
    rng = np.random.default_rng(20270102)
    probe = rng.standard_normal(1024).astype(np.float32)
    assert np.max(np.abs(fwht(fwht(probe)) - probe)) < 2e-5
    assert np.max(np.abs(fwht(probe) - direct_matrix_block(probe))) < 2e-5

    manifest = {
        "date": "2027-01-02",
        "chip": "Apple M5 Ultra",
        "block": 1024,
        "transform": "normalized-sylvester-walsh-hadamard",
        "order_forward": "sign then H",
        "order_embedding_inverse": "H then sign",
        "gdn_perm": "tiled [rep=3,nk=16,hd=128] -> grouped [nk=16,rep=3,hd=128]",
        "output_dir_note": "binary .in/.out/sign files live in the --out scratch directory; regenerate with gen_fixture.py",
        "gguf_sha256": "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe",
        "signs_files": {},
        "synthetic_forward": [],
        "real_m128": [],
        "inverse": [],
    }
    for w in SIGN_WIDTHS:
        f32 = out / f"signs_{w}.f32"
        f16 = out / f"signs_{w}.f16"
        signs[w].astype("<f4").tofile(f32)
        signs[w].astype("<f2").tofile(f16)
        manifest["signs_files"][str(w)] = {
            "f32": {"file": f32.name, "sha256": sha_file(f32)},
            "f16": {"file": f16.name, "sha256": sha_file(f16)},
        }

    # 1. Exact synthetic forward vectors (deterministic; m=1 F32 and m=4 F16).
    cases = [
        ("std_5120_m1_f32", 5120, 1, 0, "f32"),
        ("gdn_6144_perm_m1_f32", 6144, 1, 1, "f32"),
        ("gdn_6144_plain_m1_f32", 6144, 1, 0, "f32"),
        ("gatef_17408_m1_f32", 17408, 1, 0, "f32"),
        ("std_5120_m4_f16", 5120, 4, 0, "f16"),
        ("gdn_6144_perm_m4_f16", 6144, 4, 1, "f16"),
        ("gatef_17408_m4_f16", 17408, 4, 0, "f16"),
    ]
    for name, width, rows, perm, dt in cases:
        xf = rng.uniform(-1.0, 1.0, size=(rows, width)).astype(np.float32)
        if dt == "f16":
            xf = xf.astype(np.float16).astype(np.float32)
        xg = permute_grouped(xf, perm)
        y = fwht(xg * signs[width])
        if dt == "f16":
            y = y.astype(np.float16).astype(np.float32)
        if name == "std_5120_m1_f32":
            assert np.max(np.abs(y[0, :1024] - direct_matrix_block(xg[0, :1024] * signs[width][:1024]))) < 2e-5
        inp, exp = out / f"{name}.in", out / f"{name}.out"
        dtype = "<f4" if dt == "f32" else "<f2"
        xf.astype(dtype).tofile(inp)
        y.astype(dtype).tofile(exp)
        manifest["synthetic_forward"].append({
            "name": name, "width": width, "rows": rows, "perm": perm, "dtype": dt,
            "input": inp.name, "input_sha256": sha_file(inp),
            "expected": exp.name, "expected_sha256": sha_file(exp),
        })

    # 2. Real M=128 frozen M2 activations (inputs stay in --common; only expected outputs written).
    real_cases = [
        ("std_5120", "xn.f32", 5120, 0),
        ("gdn_6144_perm", "gdn.f32", 6144, 1),
        ("gdn_6144_plain", "gdn.f32", 6144, 0),
        ("gatef_17408", "gatef.f32", 17408, 0),
    ]
    if args.common.exists():
        rt = args.common / "rotated.tsv"
        if rt.exists():
            # All 15 frozen rotated.tsv hashes must be reproduced (kernels.py convention:
            # F32 forward transform; M=128 output rounded to FP16 and widened to F32).
            checked = 0
            for line in rt.read_text().splitlines():
                m, k, n, tname, h = line.split("\t")
                m, k = int(m), int(k)
                src = {5120: "xn.f32", 6144: "gdn.f32", 17408: "gatef.f32"}[k]
                x = np.fromfile(args.common / src, "<f4").reshape(128, k)[:m]
                if "ssm_out" in tname:
                    x = x.reshape(m, 3, 16, 128).transpose(0, 2, 1, 3).reshape(m, k)
                y = fwht(x * signs[k])
                if m == 128:
                    y = y.astype(np.float16).astype(np.float32)
                assert sha_bytes(y.astype("<f4").tobytes()) == h, (m, k, n, tname)
                checked += 1
            assert checked == 15, checked
            manifest["rotated_tsv_verified"] = {
                "file": "rotated.tsv", "rows": checked, "sha256": sha_file(rt)
            }
        for label, fn, width, perm in real_cases:
            x = np.fromfile(args.common / fn, "<f4").reshape(128, width)
            ref = fwht(permute_grouped(x, perm) * signs[width])
            exp = out / f"real_{label}_m128.out"
            ref.astype("<f4").tofile(exp)
            ref16 = ref.astype(np.float16).astype(np.float32)
            manifest["real_m128"].append({
                "name": f"real_{label}_m128", "label": label, "width": width, "rows": 128,
                "perm": perm, "input": fn, "input_sha256": sha_file(args.common / fn),
                "expected": exp.name, "expected_sha256": sha_file(exp),
                "expected_f16_as_f32_sha256": sha_bytes(ref16.astype("<f4").tobytes()),
            })
        manifest["common_fixture_sha256sums"] = (
            "aa7f0a5716e00a4469c7ea4992ee56bc2511eb71d067fd1b0a0c265860c5e783"
        )
        manifest["real_m128_verified_against_rotated_tsv"] = rt.exists()
    elif not args.allow_missing_common:
        raise SystemExit(f"common fixture directory missing: {args.common} (pass --common or --allow-missing-common)")
    else:
        manifest["real_m128_verified_against_rotated_tsv"] = False

    # 3. Embedding inverse (H then signs) and composition identity.
    z = rng.uniform(-1.0, 1.0, size=(1, 5120)).astype(np.float32)
    h = fwht(z) * signs[5120]
    assert np.max(np.abs(fwht(h * signs[5120]) - z)) < 2e-5
    zin, hout = out / "emb_inv_5120_m1_f32.in", out / "emb_inv_5120_m1_f32.out"
    z.astype("<f4").tofile(zin)
    h.astype("<f4").tofile(hout)
    manifest["inverse"].append({
        "name": "emb_inv_5120_m1_f32", "width": 5120, "rows": 1, "dtype": "f32",
        "order": "H then sign", "input": zin.name, "input_sha256": sha_file(zin),
        "expected": hout.name, "expected_sha256": sha_file(hout),
        "composition": "forward_input(inverse_embedding_row(z)) == z",
    })

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({
        "manifest": str(args.manifest),
        "out": str(out),
        "synthetic_forward": len(manifest["synthetic_forward"]),
        "real_m128": len(manifest["real_m128"]),
        "inverse": len(manifest["inverse"]),
        "rotated_tsv_rows": manifest.get("rotated_tsv_verified", {}).get("rows", 0),
    }, indent=1))


if __name__ == "__main__":
    main()
