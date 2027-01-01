#!/usr/bin/env python3
"""First differing streamed delta between saved traces, with the text around it."""
import glob, itertools, json, sys
files = sorted(glob.glob("tmp/m2air/trace-p4-run*.json"))
tr = {f: json.load(open(f)) for f in files}
def full(d): return "".join(r for r, c in d) + "\n--\n" + "".join(c for r, c in d)
h = {}
import hashlib
for f, d in tr.items(): h[f] = hashlib.sha256(full(d).encode()).hexdigest()[:12]
for f in files: print(f.split('/')[-1], len(tr[f]), "deltas", h[f])
for a, b in itertools.combinations(files, 2):
    if h[a] == h[b]: continue
    da, db = tr[a], tr[b]
    i = 0
    while i < min(len(da), len(db)) and da[i] == db[i]: i += 1
    ctx = "".join(r for r, c in da[max(0, i-12):i])
    print(f"DIFF {a.split('/')[-1]} vs {b.split('/')[-1]}: first differing delta {i} of {len(da)}/{len(db)}; before: {ctx[-80:]!r}; a: {da[i] if i < len(da) else None}; b: {db[i] if i < len(db) else None}")
