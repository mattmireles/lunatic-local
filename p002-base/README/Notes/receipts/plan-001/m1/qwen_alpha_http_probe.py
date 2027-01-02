#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

binary, model, logdir = sys.argv[1:]
logdir = Path(logdir)

def ledger(start, count):
    return ''.join(
        f'Build note {i}: shard {i % 97} completed the collection filter. Review checked src/lib.rs, '
        f'kept test_{i % 213}, and recorded {i % 23} previous retries. No changes to the cache key.\n'
        for i in range(start, start + count)
    )

def trial(enabled):
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    env = dict(os.environ, LUNATIC_ATTN_RESCALE_SKIP=str(enabled))
    for key in ['LUNATIC_METAL4', 'LUNATIC_PF_F16', 'LUNATIC_PF_TRUNK_BN', 'LUNATIC_ATTN_STAGE']:
        env.pop(key, None)
    origin = f'http://127.0.0.1:{port}'
    lp = logdir / f'qwen-alpha-http-{enabled}.log'
    def call(model_id, messages):
        body = {'model': model_id, 'messages': messages, 'stream': True,
                'stream_options': {'include_usage': True}, 'reasoning_effort': 'none',
                'temperature': 0, 'max_tokens': 16}
        req = urllib.request.Request(origin + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        first = None
        chunks = []
        finish = None
        usage = None
        complete = False
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=150) as r:
            for line in r:
                if not line.startswith(b'data: '):
                    continue
                data = line[6:].strip()
                if data == b'[DONE]':
                    complete = True
                    break
                ev = json.loads(data)
                usage = ev.get('usage') or usage
                for c in ev.get('choices', []):
                    text = c.get('delta', {}).get('content')
                    if text:
                        if first is None:
                            first = (time.monotonic()-t0)*1000
                        chunks.append(text)
                    finish = c.get('finish_reason') or finish
        assert complete and first is not None and usage is not None and finish is not None
        text = ''.join(chunks)
        result = {'answer_sha256': hashlib.sha256(text.encode()).hexdigest(), 'finish': finish,
                  'prompt_tokens': usage['prompt_tokens'],
                  'cached_tokens': usage.get('prompt_tokens_details', {}).get('cached_tokens', 0),
                  'completion_tokens': usage['completion_tokens']}
        return result, text, first, (time.monotonic()-t0)*1000
    with lp.open('w') as log:
        s = subprocess.Popen([binary, 'serve', model, '--sidecar', 'file', '--ctx', '12288', '--no-draft', '--no-mmproj', '--host', '127.0.0.1', '--port', str(port)], env=env, stdout=log, stderr=log)
        try:
            t0 = time.monotonic()
            while True:
                if s.poll() is not None or time.monotonic()-t0 > 45:
                    raise RuntimeError(f'not ready: {lp}')
                try:
                    with urllib.request.urlopen(origin + '/v1/models', timeout=.3) as r:
                        model_id = json.load(r)['data'][0]['id']
                    break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(.025)
            messages = [{'role':'system', 'content':'Read the build ledger and answer the final question in one short sentence.'},
                        {'role':'user', 'content':ledger(0, 170) + '\nWhich file was reviewed?'}]
            rows = []
            for turn in range(2):
                result, answer, ttft, wall = call(model_id, messages)
                assert result['completion_tokens'] > 0
                if turn == 0:
                    assert 5800 < result['prompt_tokens'] < 9000 and result['cached_tokens'] == 0, result
                else:
                    assert result['cached_tokens'] >= rows[0]['prompt_tokens'] - 8, result
                    assert 400 <= result['prompt_tokens']-result['cached_tokens'] <= 1000, result
                print(json.dumps({'enabled': enabled, 'turn':turn+1, 'ttft_ms':ttft, 'wall_ms':wall, **result}), flush=True)
                rows.append(result)
                if turn == 0:
                    messages += [{'role':'assistant','content':answer}, {'role':'user','content':ledger(170, 14) + '\nHow many retries did build note 183 record?'}]
            return rows
        finally:
            if s.poll() is None:
                s.terminate()
            try: s.wait(timeout=10)
            except subprocess.TimeoutExpired:
                s.kill()
                s.wait()

a = trial(0)
b = trial(1)
assert a == b, (a, b)
print('same-binary pair: both reply hashes, finish reasons, prompt/output counts and cached tokens exact')
