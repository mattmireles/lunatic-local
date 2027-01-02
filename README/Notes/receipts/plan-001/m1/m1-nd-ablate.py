#!/usr/bin/env python3
"""M1 Decision state-pass bucket receipt via timing-only ND_ABLATE arms."""
import json, os, random, socket, subprocess, sys, time, urllib.request, urllib.error

WORDS = ('invoice receipt ledger balance credit debit statement account order shipment route depot parcel '
         'calendar meeting notes agenda review status update report ticket queue agent channel region '
         'weather harvest soil seed orchard river meadow forest harbor lantern canvas thread pattern').split()

def filler(rng, words):
    out = []
    while len(out) < words:
        n = rng.randint(6, 14)
        out.extend(rng.choice(WORDS) for _ in range(n))
        out[-1] += '.'
    return ' '.join(out[:words])

def make_state(tokens):
    rng = random.Random(1000)
    fact = "My card was charged twice for the same invoice and our prod key was suspended."
    body = filler(rng, int(tokens * 0.75))
    return {'ticket_id': 'M1-ROOF-001', 'tier': 'enterprise', 'message': fact + ' ' + body}

QUESTION = {"type": "noul", "instructions": "Is the customer reporting a duplicate charge?"}

def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0)); return s.getsockname()[1]

def run_arm(binary, model, tokens, ctx, arm):
    port = free_port()
    env = dict(os.environ)
    if arm != 'full':
        env['ND_ABLATE'] = arm
    log = open(out + f'.{arm}.server.log', 'w')
    p = subprocess.Popen([binary, 'serve', model, '--host', '127.0.0.1', '--port', str(port),
                          '--ctx', str(ctx)], stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        for _ in range(2400):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=2).read(); break
            except Exception:
                if p.poll() is not None: raise RuntimeError('server died: ' + open(out + f'.{arm}.server.log').read()[-2000:])
                time.sleep(0.5)
        state = make_state(tokens)
        body = json.dumps({'model': 'default', 'state': state, 'questions': {'is_duplicate': QUESTION}}).encode()
        t0 = time.perf_counter()
        r = urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/systemone', data=body,
                                                         headers={'Content-Type': 'application/json'}), timeout=14400)
        ans = json.loads(r.read())
        dt = time.perf_counter() - t0
        row = {'state_target': tokens, 'ctx': ctx, 'arm': arm, 'total_s': round(dt, 3),
               'prompt_tokens': ans.get('usage', {}).get('prompt_tokens'),
               'answers': ans.get('answers', ans)}
        with open(out + '.jsonl', 'a') as f: f.write(json.dumps(row) + '\n')
        print(json.dumps({k: row[k] for k in ('state_target','ctx','arm','total_s','prompt_tokens')}), flush=True)
    finally:
        p.terminate()
        try: p.wait(60)
        except Exception: p.kill(); p.wait()
        log.close()

if __name__ == '__main__':
    binary, model, tokens, ctx, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    arms = sys.argv[6].split(',') if len(sys.argv) > 6 else ['full', 'attn', 'mm', 'quant', 'other']
    for arm in arms:
        run_arm(binary, model, tokens, ctx, arm)
