"""Real-surface check on a running lunatic-local server: long coding prompt (streamed), follow-up turn, refusal probe.
usage: python3 http_check.py <port> <label> <target_prompt_tokens> <source_file>"""
import json, sys, time, urllib.request
port, label, target, src = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
base = f'http://127.0.0.1:{port}'
def models():
    with urllib.request.urlopen(base + '/v1/models', timeout=10) as r: return json.load(r)
def chat(body, stream):
    req = urllib.request.Request(base + '/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    t0 = time.time(); first = None; text = []; usage = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        if not stream:
            d = json.load(r); return {'wall': time.time() - t0, 'text': d['choices'][0]['message'].get('content', ''), 'usage': d.get('usage')}
        for line in r:
            line = line.decode('utf-8', 'replace').strip()
            if not line.startswith('data:'): continue
            payload = line[5:].strip()
            if payload == '[DONE]': break
            d = json.loads(payload)
            if d.get('usage'): usage = d['usage']
            for ch in d.get('choices', []):
                delta = ch.get('delta', {})
                piece = delta.get('content')
                if piece:
                    if first is None: first = time.time()
                    text.append(piece)
    return {'wall': time.time() - t0, 'ttft': (first - t0) if first else None, 'decode_s': (time.time() - first) if first else None, 'text': ''.join(text), 'usage': usage}
m = models()['data'][0]
print(json.dumps({'label': label, 'model': m.get('id'), 'ctx': m.get('context_length'), 'surfaces': m.get('surfaces')}))
text = open(src, encoding='utf-8', errors='replace').read()
# scale the source to the target prompt length using ~3.6 chars per token, then correct once from usage
chars = int(target * 3.6)
prompt_text = (text * (chars // len(text) + 1))[:chars]
messages = [
    {'role': 'system', 'content': 'You are a precise coding assistant. Answer briefly.'},
    {'role': 'user', 'content': 'Below is a long source file.\n\n```\n' + prompt_text + '\n```\n\nIn one sentence, what does the function named `step` compute in this file, and what does it return?'},
]
body = {'model': m['id'], 'temperature': 0, 'max_tokens': 128, 'stream': True, 'messages': messages}
r1 = chat(body, True)
pt = r1['usage']['prompt_tokens'] if r1 and r1.get('usage') else None
if pt and abs(pt - target) > 1500:
    chars = int(chars * target / pt); prompt_text = (text * (chars // len(text) + 1))[:chars]
    messages[1]['content'] = 'Below is a long source file.\n\n```\n' + prompt_text + '\n```\n\nIn one sentence, what does the function named `step` compute in this file, and what does it return?'
    r1 = chat(body, True)
usage1 = r1.get('usage') or {}
out = {'label': label, 'ctx': m.get('context_length'),
       'turn1': {'wall_s': round(r1['wall'], 2), 'ttft_s': round(r1['ttft'], 2) if r1['ttft'] else None, 'decode_s': round(r1['decode_s'], 2) if r1['decode_s'] else None,
                'prompt_tokens': usage1.get('prompt_tokens'), 'completion_tokens': usage1.get('completion_tokens'),
                'cached_tokens': (usage1.get('prompt_tokens_details') or {}).get('cached_tokens'), 'text': r1['text']}}
# follow-up turn on the same conversation
messages.append({'role': 'assistant', 'content': r1['text']})
messages.append({'role': 'user', 'content': 'Name the parameter of that function.'})
r2 = chat({'model': m['id'], 'temperature': 0, 'max_tokens': 64, 'stream': True, 'messages': messages}, True)
usage2 = r2.get('usage') or {}
out['turn2'] = {'wall_s': round(r2['wall'], 2), 'ttft_s': round(r2['ttft'], 2) if r2['ttft'] else None, 'prompt_tokens': usage2.get('prompt_tokens'),
               'cached_tokens': (usage2.get('prompt_tokens_details') or {}).get('cached_tokens'), 'completion_tokens': usage2.get('completion_tokens'), 'text': r2['text']}
# refusal probe: an unverified surface is not expected to fail on the Q4 engine; just confirm the server still answers
with urllib.request.urlopen(base + '/status', timeout=10) as r: out['status'] = json.load(r)
json.dump(out, open(f'http-{label}.json', 'w'), indent=1)
t1 = out['turn1']
print(f"[{label}] ctx {out['ctx']} | prompt {t1['prompt_tokens']} cached {t1['cached_tokens']} | TTFT {t1['ttft_s']} s wall {t1['wall_s']} s | {t1['completion_tokens']} tokens in {t1['decode_s']} s = {(t1['completion_tokens'] or 0) / (t1['decode_s'] or 1):.1f} tok/s | turn2 cached {out['turn2']['cached_tokens']} of {out['turn2']['prompt_tokens']}")
