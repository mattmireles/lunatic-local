#!/usr/bin/env python3
"""Resident-F16 MLX matmul timing for Decision-8B dense shapes.

DB_M=1024 DB_ITERS=10 DB_SHAPES=qkv:6144:4096,o:4096:4096 \
  python3 scripts/mlx_dense_bench.py

Pair with decision_dense_bench (same shapes and M). Requires `pip install mlx`.
Reports mean and best time; TFLOPS is 2*M*N*K / seconds.
"""
import os, sys, time
import mlx.core as mx
m = int(os.environ.get("DB_M", "1024"))
iters = int(os.environ.get("DB_ITERS", "10"))
shapes = os.environ["DB_SHAPES"].split(",")
for spec in shapes:
    name, n, k = spec.split(":")
    n = int(n); k = int(k)
    a = mx.random.normal((m, k)).astype(mx.float16)
    b = mx.random.normal((n, k)).astype(mx.float16)
    bt = b.T
    for _ in range(2):
        c = mx.matmul(a, bt)
        mx.eval(c)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        c = mx.matmul(a, bt)
        mx.eval(c)
        times.append(time.perf_counter() - t0)
    mean = sum(times) / len(times)
    best = min(times)
    tf = lambda s: 2.0 * m * n * k / s / 1e12
    print(f"shape {name} M={m} N={n} K={k}: mean {mean*1e3:.3f} ms ({tf(mean):.3f} TFLOPS) best {best*1e3:.3f} ms ({tf(best):.3f} TFLOPS)")
    del a, b, bt, c
    mx.metal.clear_cache()
