"""Build the M5 prefill fixture: offsets of representative PTQ1_0 tensors and
rotated F16 activation inputs from the coordinator's frozen common activations.

All binary inputs/outputs go to --out (scratch); manifest.json records hashes.
"""
import argparse
import hashlib
import json
import pathlib
import struct
import sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "transform"))
from gen_fixture import read_prism_signs, fwht, permute_grouped, DEFAULT_GGUF, DEFAULT_COMMON

TENSORS = [
    ("blk.11.attn_k.weight", "std"),
    ("blk.0.attn_gate.weight", "std"),
    ("blk.0.attn_qkv.weight", "std"),
    ("blk.11.attn_q.weight", "std"),
    ("blk.0.ffn_gate.weight", "std"),
    ("blk.0.ssm_out.weight", "gdn_perm"),
    ("blk.0.ffn_down.weight", "gatef"),
]
# Counts over the 400 folded trunk projections (all folded names except output.weight).
COUNTS = {
    "blk.11.attn_k.weight": 32,       # attn_k + attn_v, k=5120 n=1024
    "blk.0.attn_gate.weight": 48,     # attn_gate, k=5120 n=6144
    "blk.0.attn_qkv.weight": 48,
    "blk.11.attn_q.weight": 16,
    "blk.0.ffn_gate.weight": 128,     # ffn_gate + ffn_up
    "blk.0.ssm_out.weight": 64,       # ssm_out 48 + attn_output 16 share shape k=6144 n=5120
    "blk.0.ffn_down.weight": 64,
}


def read_tensors_and_offsets(gguf_path):
    with open(gguf_path, "rb") as f:
        data = f.read(100 * 1024 * 1024)
    pos = 0
    def rd(n):
        nonlocal pos
        b = data[pos:pos + n]
        pos += n
        return b
    assert rd(4) == b"GGUF"
    assert struct.unpack("<I", rd(4))[0] == 3
    nt, nkv = struct.unpack("<QQ", rd(16))
    def rstr():
        n, = struct.unpack("<Q", rd(8))
        return rd(n).decode("utf-8", "replace")
    def skip_val(t):
        if t in (0, 1): rd(1)
        elif t in (2, 3): rd(2)
        elif t in (4, 5): rd(4)
        elif t == 6: rd(4)
        elif t == 7: rd(1)
        elif t == 8: rstr()
        elif t == 9:
            et, = struct.unpack("<I", rd(4))
            c, = struct.unpack("<Q", rd(8))
            for _ in range(c):
                skip_val(et)
        elif t == 10: rd(8)
        elif t == 11: rd(8)
        elif t == 12: rd(8)
        else: raise ValueError(t)
    for _ in range(nkv):
        rstr()
        t, = struct.unpack("<I", rd(4))
        skip_val(t)
    tensors = {}
    for _ in range(nt):
        name = rstr()
        nd, = struct.unpack("<I", rd(4))
        dims = list(struct.unpack(f"<{nd}Q", rd(8 * nd)))
        ty, = struct.unpack("<I", rd(4))
        off, = struct.unpack("<Q", rd(8))
        tensors[name] = (ty, dims, off)
    data_start = (pos + 31) // 32 * 32
    out = {}
    for name, (ty, dims, off) in tensors.items():
        out[name] = {"type": ty, "dims": dims, "offset": data_start + off}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=pathlib.Path, default=DEFAULT_GGUF)
    ap.add_argument("--common", type=pathlib.Path, default=DEFAULT_COMMON)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    signs = read_prism_signs(args.gguf)
    tensors = read_tensors_and_offsets(args.gguf)

    # Rotated F16 activation inputs (M=128) from the frozen common raw activations.
    src = {"std": "xn.f32", "gdn_perm": "gdn.f32", "gatef": "gatef.f32", "gdn_plain": "gdn.f32"}
    x = {}
    for label, fn in src.items():
        k = {"std": 5120, "gdn_perm": 6144, "gdn_plain": 6144, "gatef": 17408}[label]
        raw = np.fromfile(args.common / fn, "<f4").reshape(128, k)
        if label == "gdn_perm":
            raw = permute_grouped(raw, 1)
        rot = fwht(raw * signs[k])
        half = rot.astype(np.float16)
        p = out / f"x_{label}_m128.f16"
        half.astype("<f2").tofile(p)
        x[label] = {
            "file": p.name, "width": k, "rows": 128,
            "sha256_f16": hashlib.sha256(p.read_bytes()).hexdigest(),
            "rotated_f32_sha256": hashlib.sha256(rot.astype("<f4").tobytes()).hexdigest(),
        }
    manifest = {"date": "2027-01-02", "chip": "Apple M5 Ultra", "gguf_sha256":
                "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe",
                "inputs": x, "tensors": []}
    for name, label in TENSORS:
        entry = tensors[name]
        ty, dims, off = entry["type"], entry["dims"], entry["offset"]
        assert ty == 143 and dims[0] in (5120, 6144, 17408)
        manifest["tensors"].append({
            "name": name, "kind": label, "type": ty, "k": dims[0], "n": dims[1],
            "offset": off, "count": COUNTS[name], "input": x[label]["file"],
        })
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1)[:1200])


if __name__ == "__main__":
    main()
