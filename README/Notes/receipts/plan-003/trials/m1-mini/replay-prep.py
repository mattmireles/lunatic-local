#!/usr/bin/env python3
"""Extract replay case binaries and reference f32 vectors from the frozen reference snapshot.

Usage: replay-prep.py <snapshot-dir> <out-dir>

The snapshot directory holds reference.json, consecutive-list.f32.gz and
serialization-vectors.f32.gz (see reference.json for SHA-256s). Outputs:
  case-<i>-<name>.bin   - name[64] | cached_prefix i32 | n_prompt i32 | ids i32[n] | n_steps i32 | steps
  ref-<i>-<name>.f32    - raw little-endian f32 full-vocabulary logits (decompressed)
"""
import gzip
import json
import struct
import sys
from pathlib import Path

def main() -> int:
    snap = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    d = json.loads((snap / "reference.json").read_text())
    for i, c in enumerate(d["cases"]):
        name = c["name"]
        ids = c["prompt_ids"]
        cached = c["cached_prefix_tokens"]
        steps = c["steps"]
        with open(out / f"case-{i}-{name}.bin", "wb") as f:
            f.write(name.encode().ljust(64, b"\0"))
            f.write(struct.pack("<i", cached))
            f.write(struct.pack("<i", len(ids)))
            f.write(struct.pack(f"<{len(ids)}i", *ids))
            f.write(struct.pack("<i", len(steps)))
            for tok, glogit, ru_id, ru_logit in steps:
                f.write(struct.pack("<ifif", tok, glogit, ru_id, ru_logit))
        src = snap / f"{name}.f32.gz"
        with gzip.open(src, "rb") as f:
            raw = f.read()
        with open(out / f"ref-{i}-{name}.f32", "wb") as f:
            f.write(raw)
        print(f"case-{i}-{name}: ids={len(ids)} cached={cached} steps={len(steps)} ref_floats={len(raw)//4}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
