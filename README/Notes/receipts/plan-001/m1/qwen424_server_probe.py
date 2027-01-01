#!/usr/bin/env python3
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

stock, new, model, logdir = sys.argv[1:]
logdir = Path(logdir)
lib = ctypes.CDLL('/usr/lib/libSystem.B.dylib')
lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
lib.proc_pid_rusage.restype = ctypes.c_int

def rss_phys(pid):
    counters = (ctypes.c_uint64 * 24)()
    if lib.proc_pid_rusage(pid, 2, ctypes.byref(counters)) != 0:
        raise OSError('proc_pid_rusage')
    return {'rss_bytes': counters[8], 'phys_bytes': counters[9]}

def vm_counts():
    text = subprocess.check_output(['/usr/bin/vm_stat'], text=True)
    return {name: int(n) for name, n in re.findall(r'^(Swapins|Swapouts|Pages wired down):\s+(\d+)\.', text, re.M)}

def run(bin_path, tag, trial):
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    before = vm_counts()
    env = dict(os.environ)
    for key in ['LUNATIC_METAL4', 'LUNATIC_PF_F16', 'LUNATIC_PF_TRUNK_BN', 'LUNATIC_FAST_BPE']:
        env.pop(key, None)
    def request(path, body=None):
        req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', None if body is None else json.dumps(body).encode(), {'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=15 if body else 0.3) as r:
            return json.load(r)
    lp = logdir / f'qwen424-{tag}-{trial}.stderr'
    with lp.open('w') as log:
        t0 = time.monotonic()
        p = subprocess.Popen([bin_path, 'serve', model, '--sidecar', 'file', '--ctx', '2048', '--no-draft', '--no-mmproj', '--port', str(port), '--host', '127.0.0.1'], stdout=log, stderr=log, env=env)
        try:
            while True:
                if p.poll() is not None or time.monotonic() - t0 > 45:
                    raise RuntimeError(f'{tag} {trial} not ready: {lp}')
                try:
                    models = request('/v1/models')['data']
                    if models:
                        break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(0.025)
            ready_ms = (time.monotonic() - t0) * 1e3
            mem = rss_phys(p.pid)
            ready_vm = vm_counts()
            messages = [{'role':'system','content':'Answer plainly.'},{'role':'user','content':'In one phrase: what does `rows.chunks_exact(8)` do?'}]
            result = []
            for turn in range(2):
                r = request('/v1/chat/completions', {'model':models[0]['id'], 'messages': messages, 'temperature':0, 'reasoning_effort':'none', 'max_tokens': 12})
                c = r['choices'][0]
                text = c['message'].get('content')
                assert isinstance(text, str) and text
                u = r['usage']
                result.append({'answer_sha256':hashlib.sha256(text.encode()).hexdigest(), 'finish':c['finish_reason'], 'prompt_tokens':u['prompt_tokens'], 'completion_tokens':u['completion_tokens'], 'cached_tokens':u.get('prompt_tokens_details',{}).get('cached_tokens',0)})
                messages += [{'role':'assistant','content':text},{'role':'user','content':'How do I retrieve the remainder?'}]
            assert result[1]['cached_tokens'] > 0, result
            last = vm_counts()
            print(json.dumps({'arm':tag, 'trial':trial,'ready_ms':ready_ms,'ready':mem,'post':rss_phys(p.pid),'ready_vm_delta_pages':{k:ready_vm[k]-before[k] for k in before},'post_vm_delta_pages':{k:last[k]-before[k] for k in before},'trials':result}), flush=True)
            assert 'building sidecar' not in lp.read_text()
            return result
        finally:
            if p.poll() is None:
                p.terminate()
            try: p.wait(timeout=12)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()

results = [run(b, tag, i) for i, (b, tag) in enumerate([(stock,'stock'),(new,'new'),(new,'new'),(stock,'stock')], 1)]
assert all(x == results[0] for x in results[1:]), results
print('ABBA: both chat outputs, finish reasons, token counts and prefix reuse exact')
