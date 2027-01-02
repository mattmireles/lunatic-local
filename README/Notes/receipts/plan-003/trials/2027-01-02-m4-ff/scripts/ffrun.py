"""PTQ1_0 float-floor decode GEMV qualifier: row-major bytes, byte-identical copies, common frozen inputs.
usage: python3 ffrun.py <ffhost> <ff.metal> <kernel[mode]> [--reps 21] [--shapes i,...] [--quick]"""
import hashlib, json, subprocess, sys, math, os
import numpy as np
GGUF = '/Users/mattmireles/GitHub/lunatic-local/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf'
COMMON = '/Users/mattmireles/GitHub/lunatic-local/tmp/p003-m4/relay/20270102T113526Z-ff-m4-r1/decode'
def dig(b, n):
    q = (b * np.int64(pow(3, n, 256))) & 255
    return ((q * 3) >> 8).astype(np.int64) - 1
D = np.stack([dig(np.arange(256), n) for n in range(5)], axis=1)
def tables(x, K):
    nb = K // 128; T = np.zeros((nb, 26, 256)); ar = np.arange(nb) * 128
    for j in range(16):
        for n in range(5): T[:, j, :] += D[:, n] * x[ar + j + 16 * n][:, None]
    for m in range(8):
        for n in range(5): T[:, 16 + m, :] += D[:, n] * x[ar + 80 + m + 8 * n][:, None]
    for h in range(2):
        for m in range(4): T[:, 24 + h, :] += D[:, m] * x[ar + 120 + h + 2 * m][:, None]
    return T.reshape(nb * 26, 256)
def oracle(rows, K, x):
    nb = K // 128; T = tables(x, K); out = np.empty(len(rows))
    for s in range(0, len(rows), 16384):
        w = np.frombuffer(rows[s:s + 16384].tobytes(), dtype=np.uint8).reshape(-1, nb, 28)
        pay = w[:, :, :26].reshape(len(w), nb * 26).astype(np.int64)
        d = w[:, :, 26:28].copy().view(np.float16).astype(np.float64).reshape(len(w), nb)
        g = (np.arange(nb * 26) * 256)[None, :] + pay
        out[s:s + len(w)] = (T.ravel()[g].reshape(len(w), nb, 26).sum(2) * d).sum(1)
    return out
def main():
    host, metal, kernel = sys.argv[1], sys.argv[2], sys.argv[3]
    reps = int(sys.argv[sys.argv.index('--reps') + 1]) if '--reps' in sys.argv else 21
    quick = '--quick' in sys.argv
    shapes = json.load(open(f'{COMMON}/shapes.json')); assert sum(s['count'] for s in shapes) == 401
    if '--shapes' in sys.argv:
        keep = set(int(v) for v in sys.argv[sys.argv.index('--shapes') + 1].split(',')); shapes = [s for i, s in enumerate(shapes) if i in keep]
    total = 0.0; total_min = 0.0; res = []
    for s in shapes:
        K, N, cnt, off = s['K'], s['N'], s['count'], s['offset']; nb = K // 128; bytes_ = N * nb * 28
        copies = 1 if quick else max(1, math.ceil((256 << 20) / bytes_))
        with open(GGUF, 'rb') as f:
            f.seek(off); W = np.frombuffer(f.read(bytes_), dtype=np.uint8).reshape(N, nb * 28)
        np.ascontiguousarray(np.tile(W, (copies, 1))).tofile('weights.bin')
        x = np.fromfile(f'{COMMON}/act_{K}.f32', dtype=np.float32).astype(np.float64)
        cmd = [host, metal, 'weights.bin', str(K), str(N), str(copies * N), f'{COMMON}/act_{K}.f32', kernel, str(reps), str(copies), str(bytes_), f'out_{K}_{N}.f32', s['name']]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0: print('FAIL', s['name'], p.stderr[-400:]); sys.exit(1)
        r = json.loads(p.stdout.strip().splitlines()[-1])
        y = np.fromfile(f'out_{K}_{N}.f32', dtype=np.float32).astype(np.float64); ref = oracle(W, K, x)
        rel = np.abs(y - ref).max() / max(np.abs(ref).max(), 1e-30); l2 = np.sqrt(((y - ref) ** 2).sum() / (ref ** 2).sum())
        if len(y) != N or not np.isfinite([rel,l2]).all() or l2 > .002: raise ValueError((s['name'],rel,l2))
        r['output_sha256'] = hashlib.sha256(open(f'out_{K}_{N}.f32','rb').read()).hexdigest()
        per = r['us_med'] / copies; total += cnt * per; total_min += cnt * r['us_min'] / copies; res.append(dict(r, shape=s, rel_max=rel, rel_l2=l2))
        print(f"{s['name']:24s} K={K:5d} N={N:6d} count={cnt:3d} copies={copies:3d} {per:8.1f} us/matrix {r['GBps_med']:6.1f} GB/s (min {r['us_min']/copies:8.1f}) rel_max={rel:.2e} rel_l2={l2:.2e}", flush=True)
    print(f"COUNT-WEIGHTED SUM ({sum(s['count'] for s in shapes)} projections, {kernel}, byte-identical copies, common inputs): medians {total/1000:.3f} ms; min dispatch {total_min/1000:.3f} ms")
    json.dump({'kernel': kernel, 'reps': reps, 'sum_ms': total / 1000, 'sum_min_ms': total_min / 1000, 'rows': res}, open(f'res_{kernel}.json', 'w'), indent=1, allow_nan=False)
main()
