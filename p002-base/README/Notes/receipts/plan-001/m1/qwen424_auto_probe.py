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

stock, candidate, checkpoint, run_dir = sys.argv[1:]
root = Path(run_dir)
root.mkdir()
model = root / Path(checkpoint).name
os.link(checkpoint, model)
qsc = model.with_suffix('.qsc')
assert not qsc.exists()

def file_id():
    s = qsc.stat()
    return {'inode':s.st_ino, 'mtime_ns':s.st_mtime_ns, 'bytes':s.st_size}

def trial(label, binary, mode):
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = str(s.getsockname()[1])
    origin = 'http://127.0.0.1:' + port
    env = dict(os.environ, LUNATIC_ENABLE_NAX='0')
    for name in ('LUNATIC_GDN_NAX','LUNATIC_GDN_FAST','LUNATIC_SIDECAR','LUNATIC_METAL4',
                 'LUNATIC_FAST_BPE','LUNATIC_PF_F16','LUNATIC_PF_TRUNK_BN'):
        env.pop(name, None)
    def request(path, body=None, timeout=30):
        req = urllib.request.Request(origin+path,None if body is None else json.dumps(body).encode(),
                                     {'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=timeout) as r:
            return json.load(r)
    lp = root / (label+'.log')
    argv = [binary,'serve',str(model),'--sidecar',mode,'--ctx','2048','--no-draft','--no-mmproj',
            '--port',port,'--host','127.0.0.1']
    with lp.open('w') as log:
        t0 = time.monotonic()
        p = subprocess.Popen(argv,env=env,stdout=log,stderr=log)
        try:
            while True:
                if p.poll() is not None or time.monotonic()-t0 > 60:
                    raise RuntimeError(f'{label} not ready: {lp}')
                try:
                    mid = request('/v1/models',timeout=.4)['data'][0]['id']
                    break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(.025)
            ready_ms = round((time.monotonic()-t0)*1000,2)
            messages = [{'role':'system','content':'Answer plainly.'},
                        {'role':'user','content':'In one phrase: what does rows.chunks_exact(8) do?'}]
            replies = []
            for turn in range(2):
                body = {'model':mid,'messages':messages,'temperature':0,'reasoning_effort':'none','max_tokens':24}
                r = request('/v1/chat/completions',body)
                c = r['choices'][0]
                text = c['message']['content']
                assert text and c['finish_reason']
                replies.append({'content':text,'finish':c['finish_reason'],'usage':r['usage']})
                if turn == 0:
                    messages += [{'role':'assistant','content':text},
                                 {'role':'user','content':'How do I retrieve the remainder?'}]
        finally:
            if p.poll() is None:
                p.terminate()
            try: p.wait(timeout=12)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    lines = lp.read_text().splitlines()
    builds = [line for line in lines if 'building sidecar' in line or 'sidecar built' in line]
    assert qsc.is_file() and qsc.stat().st_size > 0, builds
    assert bool(builds) == (label == 'cold-auto'), builds
    evidence = [{'sha256':hashlib.sha256(r['content'].encode()).hexdigest(),
                 'finish':r['finish'], 'usage':r['usage']} for r in replies]
    identity = file_id()
    print(json.dumps({'label':label,'mode':mode,'ready_ms':ready_ms,'published_qsc':identity,
                      'build_log':[l.replace(str(root)+'/', '') for l in builds], 'replies':evidence}),flush=True)
    return (replies,identity)

cold = trial('cold-auto',candidate,'auto')
warm = trial('warm-auto',candidate,'auto')
reference = trial('stock-file',stock,'file')
assert cold == warm == reference, (cold,warm,reference)
print('Auto published one file; warm Auto and stock file reused the unchanged file and matched both replies and usage exactly',flush=True)
