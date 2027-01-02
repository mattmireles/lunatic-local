#!/usr/bin/env python3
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

binary, model, logdir = sys.argv[1:]
logdir = Path(logdir)
questions = {
    'duplicate': 'Was there a duplicate charge?',
    'refund': 'Did the customer request a refund?',
    'outage': 'Was there a service outage?',
    'repeated': 'Did any other customer report the problem?',
    'billing': 'Is the problem with billing?',
    'hardware': 'Did a hardware device fail?',
    'priced': 'Does the report state a dollar amount?',
    'deployed': 'Did the customer recently deploy a new application?',
}

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def trial(layout, pair):
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = str(s.getsockname()[1])
    origin = 'http://127.0.0.1:' + port
    env = dict(os.environ, ND_PAIR_HTTP=str(pair), LUNATIC_NEMOTRON_DECISION_LAYOUT=layout)
    env.pop('LUNATIC_METAL4', None)
    env['LUNATIC_ENABLE_NAX'] = '0'
    lp = logdir / f'decision-gqa-http-{layout}-{pair}.log'
    def call(path, body=None, timeout=150):
        req = urllib.request.Request(origin + path, None if body is None else json.dumps(body).encode(),
                                     {'Content-Type': 'application/json'})
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.load(r)
        return out, round((time.monotonic()-t0)*1000, 2)
    with lp.open('w') as log:
        argv = [binary, 'serve', model, '--sidecar', 'file', '--ctx', '8192', '--no-mmproj',
                '--host', '127.0.0.1', '--port', port]
        s = subprocess.Popen(argv, env=env, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 80
            while True:
                if s.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f'not ready: {lp}')
                try:
                    models, _ = call('/v1/models', timeout=.4)
                    assert models['data'][0]['surfaces'] == ['decisions', 'systemone'], models
                    break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(.025)
            results = {}
            for n in (1, 8):
                qs = list(questions.items())[:n]
                state = ('Account Beta has a duplicate $499 card charge. The customer requests a refund. '
                         'Service is online. No one else reported the problem. ' * (48 if n == 1 else 12)).strip()
                bodies = {
                    'systemone': {'state': state, 'questions': {k:{'type':'noul', 'instructions':v} for k,v in qs}},
                    'decisions': {'input':[{'role':'user','content':[{'type':'input_text','text':state}]}],
                                  'questions':[{'type':'predicate','name':k,'instructions':v} for k,v in qs]},
                }
                for route, body in bodies.items():
                    out, ms = call('/v1/' + route, body)
                    assert len(out['answers']) == n and 100 < out['usage']['input_tokens'] < 4096, out
                    print(json.dumps({'layout': layout, 'pair': pair, 'route': route, 'q': n,
                                      'wall_ms': ms, 'sha256': digest(out), 'usage': out['usage']}), flush=True)
                    results[(route,n)] = out
        finally:
            if s.poll() is None:
                s.terminate()
            try: s.wait(timeout=10)
            except subprocess.TimeoutExpired:
                s.kill()
                s.wait()
    text = lp.read_text()
    ws = re.findall(r'nd-http workspace pair=(\d) cap=(\d+/\d+/\d+) bytes=(\d+)', text)
    steps = re.findall(r'nd-http dispatch n_tok=(\d+) n_segs=(\d+) n_ro=(\d+) allocated=(\d+)', text)
    assert ws and all(int(mode) == pair for mode, _, _ in ws), ws
    assert len(steps) == 4, steps
    workspaces = [(cap, int(size)) for _, cap, size in ws]
    dispatches = [tuple(map(int, row)) for row in steps]
    print(json.dumps({'layout':layout,'pair':pair,'workspace_bytes':workspaces,
                      'dispatches_tok_segs_readouts_allocated':dispatches}), flush=True)
    return results, workspaces, dispatches

for layout in ('state_sees_own_question', 'state_sees_no_questions'):
    stock = trial(layout, 0)
    pair = trial(layout, 1)
    assert stock == pair, (layout, stock, pair)
    print(f'{layout}: four full HTTP responses, workspace bytes and tracked allocation counts match exactly', flush=True)
