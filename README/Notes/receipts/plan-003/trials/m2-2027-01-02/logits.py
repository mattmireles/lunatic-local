"""Check two FP32 logit rows per run while binary outputs are still available."""
from array import array
import hashlib
import json
import math
from pathlib import Path
import sys

from summarize import ARMS, PAIRS, check, read

base = Path(sys.argv[1])


def load(arm, name):
    path = base / arm / "32000"
    ids = read(path / f"{name}.json")["generated"]
    raw = (path / f"{name}.logits.f32").read_bytes()
    data = array("f")
    data.frombytes(raw)
    if sys.byteorder != "little":
        data.byteswap()
    check(len(data) == 248320 and all(map(math.isfinite, data)), "malformed logits")
    check(data.index(max(data)) == ids[0], "top-1 mismatch")
    return data, ids, hashlib.sha256(raw).hexdigest()


for ref, arm in [("a0", arm) for arm in ARMS[1:]] + PAIRS[1:]:
    same_history = True
    for branch in ("prefix", "cached"):
        x, ref_ids, ref_sha = load(ref, branch)
        y, ids, sha = load(arm, branch)
        dot = math.fsum(a*b for a, b in zip(x, y))
        cosine = dot / math.sqrt(math.fsum(a*a for a in x) * math.fsum(b*b for b in y))
        print(json.dumps(dict(arm=arm, branch=branch, ref=ref, ref_sha=ref_sha, sha=sha,
                              same_history=same_history, cosine=cosine, top1=ids[0],
                              ids_match=ids == ref_ids, max_abs=max(abs(a-b) for a,b in zip(x,y)))))
        same_history = ids == ref_ids
