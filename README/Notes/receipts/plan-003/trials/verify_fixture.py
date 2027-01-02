"""Verify shared 32K activation inputs against the frozen M2 projection records."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from meta import read


def verify(directory, model, decode_out=None):
    for line in (HERE / "common.sha256").read_text().splitlines():
        expected, name = line.split()
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"wrong shared fixture: {name}")
    for name in ["short", "suffix"]:
        ids = json.loads((directory / f"{name}.json").read_text())
        if np.asarray(ids, dtype="<u4").tobytes() != (directory / f"{name}.u32").read_bytes():
            raise ValueError(f"token arrays disagree: {name}")
    metadata, tensors = read(model)
    widths = metadata["prism.hadamard.sign_widths"]
    signs = np.asarray(metadata["prism.hadamard.sign_values"], dtype=np.float32)
    if sorted(widths) != [5120, 6144, 17408] or signs.size != sum(widths):
        raise ValueError("unexpected sign metadata")
    vectors = dict(zip(widths, np.split(signs, np.cumsum(widths)[:-1])))
    names = {5120: "xn", 6144: "gdn", 17408: "gatef"}
    records = HERE.parent / "m2-ultra/evidence/kernels.jsonl"
    checked = []
    activations, shapes = {}, []
    for line in records.read_text().splitlines():
        d = json.loads(line)
        if d["kernel"] != "prism":
            continue
        k, m = d["k"], d["m"]
        x = np.fromfile(directory / f"{names[k]}.f32", "<f4").reshape(128, k)[:m]
        if "ssm_out" in d["name"]:
            x = x.reshape(m, 3, 16, 128).transpose(0, 2, 1, 3).reshape(m, k)
        x = x * vectors[k]
        for stage in range(10):
            pairs = x.reshape(-1, 2, 1 << stage)
            left, right = pairs[:, 0].copy(), pairs[:, 1].copy()
            pairs[:, 0], pairs[:, 1] = left + right, left - right
        x /= 32
        if m == 128:
            x = x.astype("<f2").astype("<f4")
        if hashlib.sha256(x.tobytes()).hexdigest() != d["input_sha"]:
            raise ValueError(f"rotation mismatch for {d['name']} at M={m}")
        if m == 1:
            if activations.setdefault(k, x.tobytes()) != x.tobytes():
                raise ValueError(f"two different representatives for K={k}")
            kind, shape, offset = tensors[d["name"]]
            if kind != 143 or shape != [k, d["n"]]:
                raise ValueError(f"wrong checkpoint matrix: {d['name']}")
            shapes.append(dict(K=k, N=d["n"], count=d["count"], name=d["name"], offset=offset))
        checked.append("\t".join(str(d[key]) for key in ["m", "k", "n", "name", "input_sha"]))
    if len(checked) != 15 or checked != (directory / "rotated.tsv").read_text().splitlines():
        raise ValueError("missing or unexpected projection input")
    if decode_out is not None:
        if len(shapes) != 8 or sum(row["count"] for row in shapes) != 401:
            raise ValueError("missing decode shape")
        decode_out.mkdir()
        for width, raw in activations.items():
            (decode_out / f"act_{width}.f32").write_bytes(raw)
        (decode_out / "shapes.json").write_text(json.dumps(shapes, indent=2) + "\n")
    print("Shared inputs verified for eight decode and seven prefill shapes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("model", type=Path, help="SHA-verified PTQ1_0 GGUF")
    parser.add_argument("--decode-out", type=Path, help="write M=1 inputs to a new scratch directory")
    args = parser.parse_args()
    verify(args.directory, args.model, args.decode_out)
