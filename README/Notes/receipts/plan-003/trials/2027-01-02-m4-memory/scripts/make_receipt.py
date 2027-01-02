#!/usr/bin/env python3
"""Build the compact receipt summary and copy raw trial records for M4 memory."""
import gzip, hashlib, importlib.util, json, os, re, shutil, subprocess, sys

ROOT = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(ROOT, '..', '..'))
RECEIPT = os.path.join(REPO, 'README', 'Notes', 'receipts', 'plan-003', 'trials',
                       '2027-01-02-m4-memory')
GiB = 2 ** 30

spec = importlib.util.spec_from_file_location('summarize', os.path.join(ROOT, 'summarize.py'))
summarize = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summarize)

FULL_ARMS = [
    'prism-f16-49152-mmap',
    'prism-f16-49152-resident',
    'prism-f16-131072-mmap',
    'prism-q8both-49152-mmap',
    'lunatic-q4-memory-49152',
    'lunatic-q4-file-49152',
    'lunatic-q4-memory-131072',
    'lunatic-q4-file-49152-release',
    'lunatic-q4-file-49152-nospec',
    'lunatic-q4-file-49152-r2',
    'lunatic-q4-memory-49152-r2',
    'lunatic-q4-file-49152-nospec-r2',
    'lunatic-q4-file-49152-control-r2',
    'lunatic-q4-file-49152-pf256',
]
PARTIAL_ARMS = ['prism-q8k-49152-mmap', 'prism-q8v-49152-mmap']


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def gz_copy(src, dst):
    with open(src, 'rb') as f, open(dst, 'wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as g:
        shutil.copyfileobj(f, g, length=4 << 20)


def gib(x):
    return round(x / GiB, 4) if x is not None else None


def compact_full(name):
    r = summarize.summarize_run(name, ROOT, os.path.join(ROOT, 'logits_compare'))
    mem = r.pop('memory', {}) or {}
    compact = {
        'name': name,
        'kind': r.get('kind'),
        'status': 'complete',
        'ctx': r.get('ctx'),
        'mmap': r.get('mmap'),
        'mlock': r.get('mlock'),
        'kv': r.get('kv'),
        'sidecar_in_memory': r.get('sidecar_in_memory'),
        'sidecar_bytes': r.get('sidecar_bytes'),
        'working_set_bytes': r.get('working_set_bytes'),
        'load_ms': r.get('load_ms'),
        'open_ms': r.get('open_ms'),
        'env': r.get('env'),
        'dispatch': r.get('dispatch'),
        'prefill_ms': r.get('prefill_ms'),
        'prefill_tps': r.get('prefill_tps'),
        'chunks_sum_ms': r.get('chunks_sum_ms'),
        'decode_ms_per_step': r.get('decode_ms_per_step'),
        'decode_tps': r.get('decode_tps'),
        'decode_step_median_ms': r.get('decode_step_median_ms'),
        'cached_ttft_ms': r.get('cached_ttft_ms'),
        'cached_ms_per_step': r.get('cached_ms_per_step'),
        'cached_tps': r.get('cached_tps'),
        'cached_step_median_ms': r.get('cached_step_median_ms'),
        'top1': r.get('top1'),
        'top2': r.get('top2'),
        'margin': r.get('margin'),
        'cached_head': r.get('cached_head'),
        'lifecycle': r.get('lifecycle'),
        'memory_gib': {
            'idle_wired': gib(mem.get('idle_wired_bytes')),
            'phys_peak': gib(mem.get('phys_peak_bytes')),
            'phys_settled': gib(mem.get('phys_settled_bytes')),
            'rss_peak': gib(mem.get('rss_peak_bytes')),
            'wired_peak_growth': gib(mem.get('wired_peak_growth_bytes')),
            'wired_settled_growth': gib(mem.get('wired_settled_growth_bytes')),
            'compressed_growth_peak': gib(mem.get('compressed_growth_peak_bytes')),
            'swapouts_delta': mem.get('swapouts_delta'),
            'swapins_delta': mem.get('swapins_delta'),
            'max_pressure': mem.get('max_pressure'),
            'samples': mem.get('samples'),
        },
        'prefix_ids_sha256': hashlib.sha256(json.dumps(r.get('prefix_ids', [])).encode()).hexdigest(),
        'cached_ids_sha256': hashlib.sha256(json.dumps(r.get('cached_ids', [])).encode()).hexdigest(),
        'prefix_ids_first8': r.get('prefix_ids', [])[:8],
        'cached_ids_first8': r.get('cached_ids', [])[:8],
        'logits_sha256': {},
    }
    for label, key in [('prefix', 'logits_prefix'), ('cached', 'logits_cached')]:
        p = r.get(key)
        if p and os.path.exists(p):
            compact['logits_sha256'][label] = sha256_file(p)
    def parity_labels(base_name):
        b = summarize.summarize_run(base_name, ROOT, os.path.join(ROOT, 'logits_compare'))
        pv = {
            'baseline': base_name,
            'prefix_first_diff': summarize.first_diff(b.get('prefix_ids', []), r.get('prefix_ids', [])),
            'cached_first_diff': summarize.first_diff(b.get('cached_ids', []), r.get('cached_ids', [])),
        }
        pv['prefix_logits'] = summarize.logits_metrics(b.get('logits_prefix'), r.get('logits_prefix'), os.path.join(ROOT, 'logits_compare'))
        pv['cached_logits'] = summarize.logits_metrics(b.get('logits_cached'), r.get('logits_cached'), os.path.join(ROOT, 'logits_compare'))
        return pv
    if name != 'prism-f16-49152-mmap' and name.startswith('prism-'):
        compact['parity_vs_baseline'] = parity_labels('prism-f16-49152-mmap')
    if name != 'lunatic-q4-memory-49152' and name.startswith('lunatic-'):
        base_name = {
            'lunatic-q4-file-49152-nospec': 'lunatic-q4-file-49152',
            'lunatic-q4-file-49152-nospec-r2': 'lunatic-q4-file-49152-control-r2',
            'lunatic-q4-file-49152-control-r2': 'lunatic-q4-file-49152-r2',
            'lunatic-q4-file-49152-pf256': 'lunatic-q4-file-49152-control-r2',
        }.get(name, 'lunatic-q4-memory-49152')
        compact['parity_vs_baseline'] = parity_labels(base_name)
    return compact


def compact_partial(name):
    d = os.path.join(ROOT, 'runs', name)
    out = os.path.join(d, 'out.partial.jsonl')
    if not os.path.exists(out):
        out = os.path.join(d, 'out.jsonl')
    events = [json.loads(l) for l in open(out) if l.strip()]
    chunks = [e for e in events if e.get('event') == 'chunk']
    err = open(os.path.join(d, 'err.log'), errors='replace').read()
    splits = sorted(set(int(x) for x in re.findall(r'splits = (\d+) /', err)))
    buffers = [l for l in err.splitlines() if re.search(r'KV buffer size|compute buffer size|model buffer size', l)]
    mem_rows = summarize.read_csv(os.path.join(d, 'mem.csv')) if os.path.exists(os.path.join(d, 'mem.csv')) else []
    return {
        'name': name,
        'kind': 'prism',
        'status': 'aborted',
        'aborted_reason': 'mixed K/V Q8/F16 graph splits 34; chunk time grows linearly (not viable)',
        'chunks_ms': [round(e['ms'], 1) for e in chunks],
        'chunk_pos': [e['pos'] for e in chunks],
        'graph_splits_observed': splits,
        'buffers': buffers,
        'memory_partial_gib': (gib(float(mem_rows[-1]['rss'])) if mem_rows else None),
        'mem_samples_partial': len(mem_rows),
    }


def copy_run(name, partial=False):
    src = os.path.join(ROOT, 'runs', name)
    dst = os.path.join(RECEIPT, 'runs', name)
    os.makedirs(dst, exist_ok=True)
    if partial:
        p = os.path.join(src, 'out.partial.jsonl')
        if not os.path.exists(p):
            p = os.path.join(src, 'out.jsonl')
        shutil.copy2(p, os.path.join(dst, 'out.partial.jsonl'))
        if os.path.exists(os.path.join(src, 'mem.csv')):
            gz_copy(os.path.join(src, 'mem.csv'), os.path.join(dst, 'mem.partial.csv.gz'))
        err = open(os.path.join(src, 'err.log'), errors='replace').read()
        sel = [l for l in err.splitlines()
               if re.search(r'n_ctx |KV buffer size|RS buffer size|compute buffer size|model buffer size|load_mode =|sched_reserve: graph|offloaded .* layers', l)]
        open(os.path.join(dst, 'buffers.txt'), 'w').write('\n'.join(sel) + '\n')
        return
    # always: out.jsonl, mem.csv.gz, err.log.gz
    shutil.copy2(os.path.join(src, 'out.jsonl'), os.path.join(dst, 'out.jsonl'))
    gz_copy(os.path.join(src, 'mem.csv'), os.path.join(dst, 'mem.csv.gz'))
    gz_copy(os.path.join(src, 'err.log'), os.path.join(dst, 'err.log.gz'))
    err = open(os.path.join(src, 'err.log'), errors='replace').read()
    sel = [l for l in err.splitlines()
           if re.search(r'n_ctx |KV buffer size|RS buffer size|compute buffer size|model buffer size|load_mode =|sched_reserve: graph|offloaded .* layers', l)]
    open(os.path.join(dst, 'buffers.txt'), 'w').write('\n'.join(sel) + '\n')
    if os.path.exists(os.path.join(src, 'info.json')):
        for f in ['info.json', 'after_load.json', 'chunks.jsonl', 'scratch_lifecycle.json']:
            p = os.path.join(src, f)
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(dst, f))
        for f in ['prefix.json', 'cached.json', 'replay.json', 'fixture_ids.json']:
            p = os.path.join(src, '32000', f)
            if os.path.exists(p):
                os.makedirs(os.path.join(dst, '32000'), exist_ok=True)
                shutil.copy2(p, os.path.join(dst, '32000', f))
        f32s = []
        for root, _, files in os.walk(os.path.join(src, '32000')):
            for f in sorted(files):
                if f.endswith('.f32'):
                    f32s.append(os.path.join(root, f))
        for f in ['prefix.logits.f32', 'cached.logits.f32']:
            p = os.path.join(src, '32000', f)
            if os.path.exists(p):
                f32s.append(p)
        hashes = []
        for p in sorted(set(f32s)):
            hashes.append(f'{sha256_file(p)}  {os.path.relpath(p, src)}')
        open(os.path.join(dst, 'f32.sha256'), 'w').write('\n'.join(hashes) + '\n')


def main():
    os.makedirs(os.path.join(RECEIPT, 'runs'), exist_ok=True)
    summary = {'arms': [], 'partial_arms': []}
    for name in FULL_ARMS:
        if not os.path.exists(os.path.join(ROOT, 'runs', name, 'out.jsonl')):
            print('missing', name, file=sys.stderr)
            continue
        summary['arms'].append(compact_full(name))
        copy_run(name)
    for name in PARTIAL_ARMS:
        if os.path.exists(os.path.join(ROOT, 'runs', name)):
            summary['partial_arms'].append(compact_partial(name))
            copy_run(name, partial=True)
    open(os.path.join(RECEIPT, 'summary.json'), 'w').write(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
