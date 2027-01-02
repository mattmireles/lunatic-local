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
import threading
import time
import urllib.error
import urllib.request

binary, model, logdir = sys.argv[1:]
logdir = Path(logdir)
procinfo = ctypes.CDLL('/usr/lib/libSystem.B.dylib').proc_pid_rusage
procinfo.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
procinfo.restype = ctypes.c_int
PAGE = os.sysconf('SC_PAGE_SIZE')
questions = [
    ('duplicate', 'Was there a duplicate charge?'), ('refund', 'Did the customer request a refund?'),
    ('outage', 'Was there an outage?'), ('repeated', 'Did anyone else report the problem?'),
    ('billing', 'Is this a billing problem?'), ('hardware', 'Did a hardware device fail?'),
    ('priced', 'Does the report state a dollar amount?'), ('deployed', 'Was a new application deployed?'),
]
fixture = 'Account Beta has a duplicate $499 card charge. The customer requests a refund. Service is online. No one else reported the problem. '
states = [(fixture * 16).strip(), (fixture.replace('duplicate $499', 'single $499') * 16).strip()]
schedule = [('first', 0, 1), ('repeat', 0, 1), ('wider', 0, 8), ('changed', 1, 8), ('original', 0, 1)]
trace_re = re.compile(r'nd-state done tokens=(\d+) questions=(\d+) hits=(\d+) misses=(\d+) state=(\d+) ws=(\d+) suffix=(\d+) cache=(\d+)')
trace_names = ['packed_tokens', 'questions', 'hits', 'misses', 'state_rows', 'workspace_bytes', 'suffix_bytes', 'cache_bytes']

def vm():
    text = subprocess.check_output(['/usr/bin/vm_stat'], text=True)
    return {name: int(n) for name, n in re.findall(r'^(Pages wired down|Swapins|Swapouts):\s+(\d+)\.', text, re.M)}

def trial(route, enabled):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = str(sock.getsockname()[1])
    env = dict(os.environ, LUNATIC_NEMOTRON_DECISION_LAYOUT='state_sees_no_questions',
               LUNATIC_NEMOTRON_DECISION_STATE_CACHE=str(enabled), ND_STATE_HTTP_TRACE='1')
    env.pop('LUNATIC_METAL4', None)
    argv = [binary,'serve',model,'--sidecar','file','--ctx','8192','--no-mmproj','--host','127.0.0.1','--port',port]
    lp = logdir / f'decision-state-http-{route}-{enabled}.log'
    base = vm()
    phases = {}
    active = ['load']
    done = threading.Event()
    def sample(pid):
        counters = (ctypes.c_uint64 * 24)()
        while not done.is_set():
            phase = active[0]
            status = procinfo(pid, 2, ctypes.byref(counters))
            after = vm()
            if status == 0:
                row = [counters[9], counters[8], (after['Pages wired down']-base['Pages wired down'])*PAGE]
                phases[phase] = list(map(max, zip(row, phases.get(phase, row))))
            done.wait(.16)
    def call(path, body=None, timeout=60):
        req = urllib.request.Request('http://127.0.0.1:' + port + path,
                                     None if body is None else json.dumps(body).encode(),
                                     {'Content-Type':'application/json'})
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=timeout) as r:
            resp = json.load(r)
        return resp, round((time.monotonic()-t0)*1000, 2)
    with lp.open('w') as log:
        s = subprocess.Popen(argv, env=env, stdout=log, stderr=log)
        worker = threading.Thread(target=sample, args=(s.pid,), daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 45
            while True:
                if s.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f'not ready: {lp}')
                try:
                    models, _ = call('/v1/models', timeout=.4)
                    assert models['data'][0]['surfaces'] == ['decisions', 'systemone']
                    break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(.025)
            results = []
            for phase, state_id, n in schedule:
                active[0] = phase
                state = states[state_id]
                qs = questions[:n]
                body = ({'state': state, 'questions': {k:{'type':'noul','instructions':v} for k,v in qs}}
                        if route == 'systemone' else
                        {'input':[{'role':'user','content':[{'type':'input_text','text':state}]}],
                         'questions':[{'type':'predicate','name':k,'instructions':v} for k,v in qs]})
                resp, ms = call('/v1/' + route, body)
                assert len(resp['answers']) == n and 100 < resp['usage']['input_tokens'] < 1536, resp
                digest = hashlib.sha256(json.dumps(resp, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                trace = trace_re.findall(lp.read_text())[-1]
                stats = dict(zip(trace_names, map(int, trace)))
                print(json.dumps({'route':route,'cache':enabled,'phase':phase,'ms':ms,'sha256':digest,**stats}), flush=True)
                results.append((resp, stats))
            before_shutdown = vm()
        finally:
            done.set()
            worker.join()
            if s.poll() is None:
                s.terminate()
            try: s.wait(timeout=10)
            except subprocess.TimeoutExpired:
                s.kill()
                s.wait()
    completed = trace_re.findall(lp.read_text())
    assert len(completed) == len(schedule), completed
    counters = [(s['hits'], s['misses']) for _, s in results]
    assert counters == ([(0,1),(1,1),(2,1),(2,2),(2,3)] if enabled else [(0,0)]*len(schedule)), counters
    captures = [tuple(map(int, t)) for t in re.findall(r'nd-state capture state=(\d+) ws=(\d+) cache=(\d+)',lp.read_text())]
    assert len(captures) == 3 * enabled, captures
    assert results[0][0] == results[1][0] == results[4][0] and results[2][0] != results[3][0]
    print(json.dumps({'route':route,'cache':enabled,'capture_state_ws_cache':captures,
                      'sampled_peak_phys_rss_wired_delta_bytes':phases,
                      'system_swap_page_delta':{k:before_shutdown[k]-base[k] for k in ('Swapins','Swapouts')}}), flush=True)
    return [r for r, _ in results]

for route in ('systemone','decisions'):
    assert trial(route, 0) == trial(route, 1), route
    print(f'{route}: full HTTP JSON exact; build, hit, widened hit, changed-state rebuild and old-state miss verified', flush=True)
