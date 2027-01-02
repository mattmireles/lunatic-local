"""Compare available Q4 control logits before removing binary fixtures."""
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    raw = path.read_bytes()
    x = np.frombuffer(raw, dtype="<f4").astype(float)
    assert x.size == 248320 and np.isfinite(x).all()
    return x, hashlib.sha256(raw).hexdigest()


p = Path("evidence")
for control in ("real4", "split", "attn-a0", "attn-b1", "attn-c1", "attn-d0"):
    if not (p / control).exists():
        continue
    ref = "attn-a0" if control.startswith("attn-") else "q"
    for branch in ("prefix", "cached"):
        a, b = [read(p / k / "32000" / (branch + ".logits.f32")) for k in (ref, control)]
        x, y = a[0], b[0]
        print(json.dumps(dict(control=control, ref=ref, branch=branch, ref_sha=a[1], sha=b[1],
                              cosine=float(np.sum(x*y) / np.sqrt(np.sum(x*x) * np.sum(y*y))),
                              max_abs=float(np.max(abs(x-y))), reference_top=int(x.argmax()),
                              candidate_top=int(y.argmax()))))
