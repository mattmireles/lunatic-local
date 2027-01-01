#!/usr/bin/env python3
"""Interleaved comparison of kq3 kernel variants on one GPU.

usage: kqrun.py ROUNDS ROWS 'ENV=.. ENV=..' ['ENV=..' ...]
Each round runs every configuration once, alternating, so drift affects all arms alike.
Prints the median and best microseconds per dispatch, GB/s, the change against the first
configuration (the control) and whether the outputs match the engine's geometry bit for bit.
"""
import os, subprocess, sys, statistics, re

rounds = int(sys.argv[1]); rows = sys.argv[2]; configs = sys.argv[3:]
K = "./kq3"
env = dict(os.environ, LUNATIC_KQ_CHECK="1")
res = {c: [] for c in configs}; ident = {}; gbs = {}
for r in range(rounds):
    for c in configs:
        e = dict(env)
        for kv in c.split():
            k, v = kv.split("=", 1); e[k] = v
        out = subprocess.run([K, "stock", rows, "128"], env=e, capture_output=True, text=True).stdout
        m = re.search(r": ([0-9.]+) us/dispatch, ([0-9.]+) GB/s \(best ([0-9.]+)\)", out)
        if not m:
            print("no result for", c, out[-300:]); res[c].append(float("nan")); continue
        res[c].append((float(m.group(1)), float(m.group(3)), float(m.group(2))))
        d = re.search(r"vs engine geometry: (\d+) of (\d+) rows differ", out)
        ident[c] = "identical" if (d and d.group(1) == "0") else "DIFFERS"
base = statistics.median(x[0] for x in res[configs[0]])
print("%-52s %9s %8s %8s %7s  %s" % ("variant", "median us", "best GB/s", "GB/s", "vs ctl", "output"))
for c in configs:
    med = statistics.median(x[0] for x in res[c]); best = min(x[1] for x in res[c]); g = statistics.median(x[2] for x in res[c])
    print("%-52s %9.1f %8.1f %8.1f %+6.1f%%  %s" % (c or "(engine geometry)", med, best, g, (med / base - 1) * 100, ident[c]))
