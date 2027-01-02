#!/usr/bin/env python3
"""Does a GPU keep-warm remove the first-request-after-idle penalty?

Starts the stock server on one model, then alternates arms over idle gaps and
times the first streamed token of an extension request (prefix cached, suffix new).

  python3 scripts/idlewake/idlewake.py --bin target/release/lunatic-local \
      --model Qwen3.5-0.8B-Q4_K_M.gguf --out tmp/idlewake-m5.json [--pairs 10] [--energy]

Arms: none | cpu_all (every core but one busy) | gpu (tiny keepwarm runs through the idle and the request) | gpu_mem (keepwarm streaming 512 MB per tick) | cpu (busy loop, no GPU) | cpu_duty_P (one core busy P% of every 10 ms, e.g. cpu_duty_10, cpu_duty_1)
      | gpu_stop_<ms> (keepwarm stops <ms> before the request).
Hold the GPU lock (/tmp/qween-gpu.lock) before running; nothing else may use the GPU.
--energy adds a 60 s idle per arm under `sudo -n powermetrics` (mean CPU/GPU/combined mW).
"""
import argparse, http.client, json, os, random, re, statistics, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument('--bin', required=True)
ap.add_argument('--model', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--pairs', type=int, default=10)
ap.add_argument('--idles', default='0,3,30')
ap.add_argument('--mode', choices=['chat', 'extension', 'miss'], default='chat',
                help='chat: warm turn, the server reply, then a new user message (the shape the cache restores); '
                     'extension: user text with words appended (restores nothing on main 596a56ed); miss: uncached prompt (v1)')
ap.add_argument('--arms', default='none,gpu,gpu_mem,cpu,cpu_all,gpu_stop_100')
ap.add_argument('--keepwarm', default=os.path.join(os.path.dirname(__file__), 'keepwarm'))
ap.add_argument('--interval-ms', type=int, default=20)
ap.add_argument('--max-tokens', type=int, default=8,
                help='short reply of the warm turn; the timed request reuses it as the assistant message')
ap.add_argument('--port', type=int, default=18931)
ap.add_argument('--energy', action='store_true')
a = ap.parse_args()

PREFIX = ' '.join(f'word{i}' for i in range(48)) + ' Summarize the note above in one short sentence.'
WORDS = 'river stone cloud engine paper window copper tiger violet marble anchor pepper lantern harbor meadow circuit'.split()

def post(body):
    c = http.client.HTTPConnection('127.0.0.1', a.port, timeout=300)
    t0 = time.perf_counter()
    c.request('POST', '/v1/chat/completions', json.dumps(body), {'Content-Type': 'application/json'})
    r = c.getresponse()
    first = None; usage = None; usage_at = None; text = ''
    for line in r:
        if not line.startswith(b'data:'): continue
        d = line[5:].strip()
        if d == b'[DONE]': break
        ev = json.loads(d)
        now = time.perf_counter() - t0
        if ev.get('usage'):
            usage = ev['usage']; usage_at = now
        ch = ev.get('choices') or []
        d0 = (ch[0].get('delta') or {}) if ch else {}
        text += d0.get('content') or ''
        if first is None and (d0.get('content') or d0.get('reasoning_content')):
            first = now
    end = time.perf_counter() - t0
    c.close()
    if first is None: first = usage_at   # the only token was hidden (for example a think marker)
    return first, end, usage, text

def req(text, history=None, mt=None):
    msgs = list(history or []) + [{'role': 'user', 'content': text}]
    return dict(model='m', stream=True, max_tokens=mt or a.max_tokens, temperature=0,
                stream_options={'include_usage': True}, messages=msgs)

srv = subprocess.Popen([a.bin, 'serve', a.model, '--ctx', '16384', '--no-draft', '--no-mmproj', '--port', str(a.port)],
                       stdout=open(a.out + '.server.log', 'w'), stderr=subprocess.STDOUT)
for _ in range(600):
    try:
        c = http.client.HTTPConnection('127.0.0.1', a.port, timeout=2); c.request('GET', '/v1/models'); c.getresponse().read(); break
    except Exception:
        if srv.poll() is not None: sys.exit('server died')
        time.sleep(.5)

def launch(mb):
    k = subprocess.Popen([a.keepwarm, str(a.interval_ms), str(mb)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert k.stdout.readline().strip() == 'ready'
    return k
kws = {'tiny': launch(0), 'mem': launch(512)}   # mem: streams 512 MB per tick to keep the memory system awake too
def kwcmd(c, which=None):
    for name, k in kws.items():
        if which and name != which: continue
        k.stdin.write(c + '\n'); k.stdin.flush(); k.stdout.readline()

spin_proc = None
def cpu(on, n=1, duty=100):
    """n busy cores in separate processes (a thread here would contend for the client's GIL).
    duty < 100: spin `duty` percent of every 10 ms period and sleep the rest."""
    global spin_proc
    if on and not spin_proc:
        code = 'while True: pass' if duty >= 100 else (
            'import time\nd=%r/100*0.01\nwhile True:\n t=time.perf_counter()+d\n'
            ' while time.perf_counter()<t: pass\n time.sleep(0.01-d)' % duty)
        spin_proc = [subprocess.Popen([sys.executable, '-c', code]) for _ in range(n)]
    elif not on and spin_proc:
        for q in spin_proc: q.kill()
        for q in spin_proc: q.wait()
        spin_proc = None

def wait_idle(arm, idle):
    """Start the arm's background load, wait `idle` s, leave the arm in the state the request sees."""
    if arm == 'gpu': kwcmd('on', 'tiny')
    elif arm == 'gpu_mem': kwcmd('on', 'mem')
    elif arm == 'cpu': cpu(True)
    elif arm == 'cpu_all': cpu(True, os.cpu_count() - 1)
    elif arm.startswith('cpu_duty_'): cpu(True, 1, int(arm.split('_')[-1]))
    elif arm.startswith('gpu_stop_'):
        kwcmd('on', 'tiny'); time.sleep(max(0, idle - int(arm.split('_')[-1]) / 1000)); kwcmd('off')
        time.sleep(int(arm.split('_')[-1]) / 1000); return
    time.sleep(idle)

def stop_all():
    kwcmd('off'); cpu(False)

# prime: cache the prefix, then a couple of warm extensions so first-run costs are out
for i in range(3): post(req(PREFIX + ' prime ' + WORDS[i]))

rows = []
arms = a.arms.split(',')
try:
    for idle in [int(x) for x in a.idles.split(',')]:
        for pair in range(a.pairs):
            order = arms[:]; random.Random(pair * 7 + idle).shuffle(order)
            for arm in order:
                stop_all()
                warm = PREFIX + ' warm ' + ' '.join(random.choice(WORDS) for _ in range(3))
                _, _, _, reply = post(req(warm))                  # real GPU work, then the idle starts
                wait_idle(arm, idle)
                ask = ' ask ' + ' '.join(random.choice(WORDS) for _ in range(12))
                if a.mode == 'chat':
                    hist = [{'role': 'user', 'content': warm}, {'role': 'assistant', 'content': reply.strip() or 'Short.'}]
                    first, end, usage, _ = post(req('And again?' + ask, hist, 2))
                else:
                    text = (warm + ask) if a.mode == 'extension' else (PREFIX + ask)
                    first, end, usage, _ = post(req(text, None, 2))
                stop_all()
                cached = ((usage or {}).get('prompt_tokens_details') or {}).get('cached_tokens')
                rows.append(dict(idle=idle, pair=pair, arm=arm, first_ms=None if first is None else round(first * 1e3, 2),
                                 end_ms=round(end * 1e3, 2), cached=cached, prompt=(usage or {}).get('prompt_tokens')))
                print(rows[-1], flush=True)
    energy = []
    if a.energy:
        for arm in arms:
            stop_all(); post(req(PREFIX + ' warm')); 
            if arm == 'gpu': kwcmd('on', 'tiny')
            elif arm == 'gpu_mem': kwcmd('on', 'mem')
            elif arm == 'cpu': cpu(True)
            elif arm == 'cpu_all': cpu(True, os.cpu_count() - 1)
            elif arm.startswith('cpu_duty_'): cpu(True, 1, int(arm.split('_')[-1]))
            elif arm.startswith('gpu_stop_'): continue
            out = subprocess.run(['sudo', '-n', 'powermetrics', '--samplers', 'cpu_power,gpu_power', '-i', '1000', '-n', '60'],
                                 capture_output=True, text=True).stdout
            stop_all()
            def m(k): 
                v = [float(x) for x in re.findall(k + r' Power: ([0-9.]+) mW', out)]
                return round(statistics.mean(v), 1) if v else None
            energy.append(dict(arm=arm, cpu_mw=m('CPU'), gpu_mw=m('GPU'), combined_mw=m('Combined Power \\(CPU \\+ GPU \\+ ANE\\)')))
            print(energy[-1], flush=True)
finally:
    stop_all(); kwcmd('quit'); srv.terminate()

summary = {}
for r in rows:
    summary.setdefault(f"{r['idle']}s/{r['arm']}", []).append(r['first_ms'])
summary = {k: dict(n=len(v), median=round(statistics.median(x for x in v if x is not None), 2),
                   min=min(x for x in v if x is not None), max=max(x for x in v if x is not None)) for k, v in summary.items()}
json.dump(dict(rows=rows, summary=summary, energy=energy, args=vars(a)), open(a.out, 'w'), indent=1)
print(json.dumps(summary, indent=1))
