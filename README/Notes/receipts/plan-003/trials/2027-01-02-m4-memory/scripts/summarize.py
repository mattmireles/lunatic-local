#!/usr/bin/env python3
"""Summarize M4 Plan 003 memory/KV trial runs (stdlib only)."""
import gzip, json, math, os, statistics, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = 16384


def read_csv(path):
    opener = gzip.open if path.endswith('.gz') else open
    rows = []
    with opener(path, 'rt') as f:
        hdr = f.readline().strip().split(',')
        for line in f:
            p = line.strip().split(',')
            if len(p) != len(hdr):
                continue
            rows.append(dict(zip(hdr, p)))
    return rows


def memory_stats(path):
    rows = read_csv(path)
    if not rows:
        return None
    num = lambda r, k: float(r[k])
    start, end = rows[0], rows[-1]
    late = rows[-12:-2] if len(rows) > 12 else rows
    num_start = lambda k: num(start, k)
    return {
        'samples': len(rows),
        'idle_wired_bytes': num_start('wired'),
        'phys_peak_bytes': max(num(r, 'peak') for r in rows),
        'phys_settled_bytes': statistics.median(num(r, 'phys') for r in late),
        'rss_peak_bytes': max(num(r, 'rss') for r in rows),
        'wired_peak_bytes': max(num(r, 'wired') for r in rows),
        'wired_peak_growth_bytes': max(num(r, 'wired') for r in rows) - num_start('wired'),
        'wired_settled_growth_bytes': statistics.median(num(r, 'wired') for r in late) - num_start('wired'),
        'compressed_growth_peak_bytes': (max(num(r, 'compressed_pages') for r in rows) - num_start('compressed_pages')) * PAGE,
        'swapouts_delta': num(end, 'swapouts') - num_start('swapouts'),
        'swapins_delta': num(end, 'swapins') - num_start('swapins'),
        'max_pressure': max(int(float(r['pressure'])) for r in rows),
    }


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def logits_metrics(ref, cand, compare_bin):
    if not (os.path.exists(ref) and os.path.exists(cand)):
        return None
    out = subprocess.check_output([compare_bin, ref, cand])
    return json.loads(out)


def summarize_run(name, root, compare_bin):
    d = os.path.join(root, 'runs', name)
    if not os.path.isdir(d):
        return None
    out = {'name': name, 'dir': d}
    q_prefix = os.path.join(d, '32000', 'prefix.json')
    if os.path.exists(q_prefix):
        kind = 'lunatic'
        info = json.load(open(os.path.join(d, 'info.json')))
        after = json.load(open(os.path.join(d, 'after_load.json')))
        pre = json.load(open(q_prefix))
        cached = json.load(open(os.path.join(d, '32000', 'cached.json')))
        chunks = [json.loads(l) for l in open(os.path.join(d, 'chunks.jsonl')) if l.strip()]
        prefill_ms = pre['ttft_ms']
        stage_chunks = sum(c['wall_ms'] for c in chunks)
        out['prefill_ms'] = prefill_ms
        out['chunks_sum_ms'] = stage_chunks
        out['decode_ms_per_step'] = pre['ms_per_step']
        out['decode_tps'] = pre['decode_tps']
        out['cached_ttft_ms'] = cached['ttft_ms']
        out['cached_ms_per_step'] = cached['ms_per_step']
        out['cached_tps'] = cached['decode_tps']
        out['decode_step_median_ms'] = median(pre['wall_ms'])
        out['cached_step_median_ms'] = median(cached['wall_ms'])
        out['prefix_ids'] = pre['generated']
        out['cached_ids'] = cached['generated']
        out['logits_prefix'] = os.path.join(d, '32000', 'prefix.logits.f32')
        out['logits_cached'] = os.path.join(d, '32000', 'cached.logits.f32')
        out['ctx'] = info.get('ctx')
        out['sidecar_in_memory'] = info.get('sidecar_in_memory')
        out['sidecar_bytes'] = info.get('sidecar_bytes')
        out['working_set_bytes'] = info.get('working_set_bytes')
        out['load_ms'] = info.get('gguf_and_sidecar_ms')
        out['open_ms'] = after.get('open_ms')
        out['dispatch'] = after.get('dispatch')
        out['env'] = info.get('env')
        out['after_prefill_memory'] = pre.get('memory_after')
        sc = os.path.join(d, 'scratch_lifecycle.json')
        if os.path.exists(sc):
            out['lifecycle'] = json.load(open(sc))
    elif os.path.exists(os.path.join(d, 'out.jsonl')):
        kind = 'prism'
        events = [json.loads(l) for l in open(os.path.join(d, 'out.jsonl')) if l.strip()]
        loaded = next(e for e in events if e['event'] == 'loaded')
        pre = next(e for e in events if e['event'] == 'prefill')
        dec = next(e for e in events if e['event'] == 'decode')
        cached = next(e for e in events if e['event'] == 'cached')
        chead = next((e for e in events if e['event'] == 'cached_head'), None)
        out['ctx'] = loaded['ctx']
        out['mmap'] = loaded['mmap']
        out['mlock'] = loaded['mlock']
        out['kv'] = loaded['kv']
        out['load_ms'] = loaded['load_warm_ms']
        out['prefill_ms'] = pre['stage_ms']
        out['prefill_tps'] = pre['stage_tps']
        out['sample_ms'] = pre.get('sample_ms')
        out['top1'] = pre.get('top1')
        out['top2'] = pre.get('top2')
        out['margin'] = pre.get('margin')
        out['cached_head'] = chead
        out['decode_ms_per_step'] = dec['decode_ms'] / 63.0
        out['decode_tps'] = dec['tps']
        out['decode_step_median_ms'] = median(dec['step_ms'])
        out['cached_ms_per_step'] = cached['decode_ms'] / 63.0
        out['cached_tps'] = cached['tps']
        out['cached_step_median_ms'] = median(cached['step_ms'])
        out['prefix_ids'] = dec['ids']
        out['cached_ids'] = cached['ids']
        out['logits_prefix'] = os.path.join(d, 'prefix.logits.f32')
        out['logits_cached'] = os.path.join(d, 'cached.logits.f32')
    else:
        return None
    out['kind'] = kind
    memcsv = os.path.join(d, 'mem.csv')
    if os.path.exists(memcsv):
        out['memory'] = memory_stats(memcsv)
    elif os.path.exists(memcsv + '.gz'):
        out['memory'] = memory_stats(memcsv + '.gz')
    return out


def main():
    if len(sys.argv) < 3:
        print('usage: summarize.py ROOT BASELINE_ARM [ARM...]')
        sys.exit(2)
    root = os.path.abspath(sys.argv[1])
    base_name = sys.argv[2]
    names = sys.argv[3:] or sorted(os.listdir(os.path.join(root, 'runs')))
    compare_bin = os.path.join(root, 'logits_compare')
    results = []
    base = None
    for n in names:
        r = summarize_run(n, root, compare_bin)
        if r is None:
            continue
        if n == base_name:
            base = r
        results.append(r)
    if base is not None:
        for r in results:
            if r is base:
                r['parity_vs_baseline'] = {'baseline': True}
                continue
            pv = {
                'baseline': base_name,
                'prefix_first_diff': first_diff(base.get('prefix_ids', []), r.get('prefix_ids', [])),
                'cached_first_diff': first_diff(base.get('cached_ids', []), r.get('cached_ids', [])),
            }
            if r.get('kind') == 'lunatic':
                ref_pre = base.get('logits_prefix'); ref_c = base.get('logits_cached')
            else:
                ref_pre = base.get('logits_prefix'); ref_c = base.get('logits_cached')
            pv['prefix_logits'] = logits_metrics(ref_pre, r.get('logits_prefix'), compare_bin)
            pv['cached_logits'] = logits_metrics(ref_c, r.get('logits_cached'), compare_bin)
            r['parity_vs_baseline'] = pv
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
