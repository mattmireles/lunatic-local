#!/usr/bin/env python3
"""Summarize and archive the M4 R1/R3 split-attention diagnostic."""
import gzip, hashlib, importlib.util, json, os, re, shutil, statistics, subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REPO = os.path.abspath(os.path.join(ROOT, '..', '..'))
RECEIPT = os.path.join(REPO, 'README', 'Notes', 'receipts', 'plan-003', 'trials', '2027-01-02-m4-r3')
GiB = 2 ** 30

spec = importlib.util.spec_from_file_location('summarize', os.path.join(ROOT, 'summarize.py'))
summarize = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summarize)
compare_bin = os.path.join(ROOT, 'logits_compare')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def gz_copy(src, dst):
    with open(src, 'rb') as f, open(dst, 'wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as g:
        shutil.copyfileobj(f, g, length=4 << 20)


def load_arm(name):
    d = os.path.join(ROOT, 'runs', name)
    info = json.load(open(os.path.join(d, 'info.json')))
    after = json.load(open(os.path.join(d, 'after_load.json')))
    pre = json.load(open(os.path.join(d, '32000', 'prefix.json')))
    cached = json.load(open(os.path.join(d, '32000', 'cached.json')))
    replay = json.load(open(os.path.join(d, '32000', 'replay.json')))
    chunks = [json.loads(l) for l in open(os.path.join(d, 'chunks.jsonl')) if l.strip()]
    err = open(os.path.join(d, 'err.log'), errors='replace').read()
    disp = [l for l in err.splitlines() if 'P003_DISPATCH' in l]
    draws = [r for r in replay['rows'] if not r['warmup']]
    med = lambda key: statistics.median(r[key] for r in draws)
    mem = summarize.memory_stats(os.path.join(d, 'mem.csv'))
    entry = {
        'name': name,
        'env': info.get('env'),
        'ctx': info.get('ctx'),
        'sidecar_in_memory': info.get('sidecar_in_memory'),
        'load_ms': info.get('gguf_and_sidecar_ms'),
        'open_ms': after.get('open_ms'),
        'prefill_ms': pre['ttft_ms'],
        'chunks_sum_ms': sum(c['wall_ms'] for c in chunks),
        'decode_ms_per_step': pre['ms_per_step'],
        'decode_tps': pre['decode_tps'],
        'decode_step_median_ms': statistics.median(pre['wall_ms']),
        'cached_ttft_ms': cached['ttft_ms'],
        'cached_ms_per_step': cached['ms_per_step'],
        'cached_tps': cached['decode_tps'],
        'cached_step_median_ms': statistics.median(cached['wall_ms']),
        'dispatch_log': disp[0] if disp else None,
        'replay': {
            'split': replay.get('split'),
            'stripped_count': len(replay.get('stripped', [])),
            'remaining_matvec_count': len(replay.get('remaining_matvecs', [])),
            'full_ms': med('full_ms'),
            'rest_ms': med('rest_ms'),
            'only_ms': med('only_ms'),
            'full_submit_ms': med('full_submit_ms'),
            'rest_submit_ms': med('rest_submit_ms'),
            'only_submit_ms': med('only_submit_ms'),
        },
        'memory_gib': {
            'phys_peak': mem['phys_peak_bytes'] / GiB,
            'phys_settled': mem['phys_settled_bytes'] / GiB,
            'rss_peak': mem['rss_peak_bytes'] / GiB,
            'wired_peak_growth': mem['wired_peak_growth_bytes'] / GiB,
            'wired_settled_growth': mem['wired_settled_growth_bytes'] / GiB,
            'compressed_growth_peak': mem['compressed_growth_peak_bytes'] / GiB,
            'swapouts_delta': mem['swapouts_delta'],
            'swapins_delta': mem['swapins_delta'],
            'max_pressure': mem['max_pressure'],
        },
        'prefix_ids': pre['generated'],
        'cached_ids': cached['generated'],
        'logits_paths': {
            'prefix': os.path.join(d, '32000', 'prefix.logits.f32'),
            'cached': os.path.join(d, '32000', 'cached.logits.f32'),
        },
    }
    entry['prefix_ids_sha256'] = hashlib.sha256(json.dumps(entry['prefix_ids']).encode()).hexdigest()
    entry['cached_ids_sha256'] = hashlib.sha256(json.dumps(entry['cached_ids']).encode()).hexdigest()
    entry['logits_sha256'] = {k: sha(v) for k, v in entry['logits_paths'].items() if os.path.exists(v)}
    return entry


def compare(a, b):
    out = {}
    for label in ['prefix', 'cached']:
        ai, bi = a[label + '_ids'], b[label + '_ids']
        out[label + '_first_diff'] = summarize.first_diff(ai, bi)
        m = summarize.logits_metrics(a['logits_paths'][label], b['logits_paths'][label], compare_bin)
        out[label + '_logits'] = m
    return out


def copy_arm(name):
    src = os.path.join(ROOT, 'runs', name)
    dst = os.path.join(RECEIPT, 'runs', name)
    os.makedirs(dst, exist_ok=True)
    shutil.copy2(os.path.join(src, 'out.jsonl'), os.path.join(dst, 'out.jsonl'))
    gz_copy(os.path.join(src, 'mem.csv'), os.path.join(dst, 'mem.csv.gz'))
    gz_copy(os.path.join(src, 'err.log'), os.path.join(dst, 'err.log.gz'))
    err = open(os.path.join(src, 'err.log'), errors='replace').read()
    disp = [l for l in err.splitlines() if 'P003_DISPATCH' in l]
    open(os.path.join(dst, 'dispatch.txt'), 'w').write('\n'.join(disp) + '\n')
    for f in ['info.json', 'after_load.json', 'chunks.jsonl']:
        if os.path.exists(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    for f in ['prefix.json', 'cached.json', 'replay.json', 'fixture_ids.json']:
        p = os.path.join(src, '32000', f)
        if os.path.exists(p):
            os.makedirs(os.path.join(dst, '32000'), exist_ok=True)
            shutil.copy2(p, os.path.join(dst, '32000', f))
    hashes = []
    for f in sorted(os.listdir(os.path.join(src, '32000'))):
        if f.endswith('.f32'):
            p = os.path.join(src, '32000', f)
            hashes.append(f'{sha(p)}  {f}')
    open(os.path.join(dst, 'f32.sha256'), 'w').write('\n'.join(hashes) + '\n')


def main():
    r1 = load_arm('m4-r3-r1')
    r3 = load_arm('m4-r3-r3')
    r3r2 = load_arm('m4-r3-r3-r2')
    s2 = load_arm('m4-r3-staged-r2')
    staged = load_arm('lunatic-q4-file-49152')
    arms = [r1, r3, r3r2, s2]
    summary = {'arms': arms}
    for entry in arms:
        entry['parity_vs_staged_control'] = compare(staged, entry)
    r3['parity_vs_r1'] = compare(r1, r3)
    r3r2['parity_vs_r3'] = compare(r3, r3r2)
    s2['parity_vs_r3_r2'] = compare(r3r2, s2)
    # drop bulky arrays from JSON
    for e in arms:
        e.pop('prefix_ids', None)
        e.pop('cached_ids', None)
        e.pop('logits_paths', None)
    os.makedirs(RECEIPT, exist_ok=True)
    open(os.path.join(RECEIPT, 'summary.json'), 'w').write(json.dumps(summary, indent=2) + '\n')
    for name in ['m4-r3-r1', 'm4-r3-r3', 'm4-r3-r3-r2', 'm4-r3-staged-r2']:
        copy_arm(name)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
