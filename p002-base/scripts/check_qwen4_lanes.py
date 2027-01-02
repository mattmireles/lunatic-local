#!/usr/bin/env python3
"""Checks several requests at once against a running `lunatic-local serve <Qwen4 GGUF> --slots 3` (Apple M5+). About two minutes.

  check_qwen4_lanes.py --url URL --save-alone alone.json     # against a build to compare with: only lone requests
  check_qwen4_lanes.py --url URL --compare-alone alone.json  # against the build under test: those again, byte by byte,
                                                             # then 1-4 streams that join, leave, stop and break off

The streams copy or count, so that a token that is lost, doubled or sent to the wrong client shows in the text.
"""
import argparse
import base64
import http.client
import json
import struct
import sys
import threading
import time
import urllib.parse
import zlib

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--save-alone")
ap.add_argument("--compare-alone")
args = ap.parse_args()
host = urllib.parse.urlparse(args.url).netloc
failures = []


def check(ok, what):
    print(("ok    " if ok else "FAILED"), what, flush=True)
    if not ok:
        failures.append(what)


def post(path, body, headers={}):
    c = http.client.HTTPConnection(host, timeout=300)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json", **headers})
    return c, c.getresponse()


class Stream(threading.Thread):
    """One streamed chat. `leave_after`: break the connection after so many events with text."""

    def __init__(self, prompt, max_tokens=700, leave_after=None, **body):
        super().__init__()
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        self.body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none",
                     "stream": True, "stream_options": {"include_usage": True}, **body}
        self.leave_after = leave_after
        self.text = self.thought = ""
        self.tools, self.times = [], []
        self.usage = self.finish = self.error = None
        self.began = threading.Event()
        self.t0 = time.monotonic()
        self.start()

    def run(self):
        try:
            c, r = post("/v1/chat/completions", self.body)
            if r.status != 200:
                raise RuntimeError(f"{r.status} {r.read()[:200]}")
            for line in r:
                if not line.startswith(b"data: {"):
                    continue
                ev = json.loads(line[6:])
                if "error" in ev:
                    raise RuntimeError(ev["error"])
                self.usage = ev.get("usage") or self.usage
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    self.finish = ch.get("finish_reason") or self.finish
                    self.text += d.get("content") or ""
                    self.thought += d.get("reasoning_content") or d.get("reasoning") or ""
                    self.tools += d.get("tool_calls") or []
                    if d.get("content") or d.get("reasoning_content") or d.get("reasoning") or d.get("tool_calls"):
                        self.times.append(time.monotonic())
                        self.began.set()
                if self.leave_after and len(self.times) >= self.leave_after:
                    r.close()
                    c.close()
                    return
        except Exception as e:
            self.error = repr(e)
        finally:
            self.began.set()

    def first(self):
        return self.times[0] - self.t0 if self.times else float("inf")

    def done(self):
        self.join()
        return self


def count_prompt(a, b):
    return f"Write the whole numbers from {a} to {b} in order, separated by single spaces, on one line. Output nothing else."


def counted(s, a, b, what):
    s.done()
    want = " ".join(map(str, range(a, b + 1)))
    check(s.error is None and s.text.strip() == want and s.finish == "stop", f"{what}: {s.error or s.text.strip()[:60]!r}")


TEXTS = [
    "Жёлтый кот 🐈 прыгнул через забор, а 雨が降っていた。Ça va très bien, señor Ñandú! 🧑‍🚀🚀 Größe: 42 µm ≠ 43 µm. 한국어 문장도 있습니다. ",
    "数字は一二三四五。Ελληνικά γράμματα, עברית, العربية. 🏳️‍🌈👩‍👩‍👧 “quotes” — dashes… ½ ¾ ∑∏∫ नमस्ते दुनिया. ",
]
TASKS = [
    "Write a Python class for an LRU cache with O(1) get and put, type hints and a small test.",
    "Explain step by step how a B-tree splits a full node on insertion, then show it in C.",
    "Write a Rust function that parses an ISO 8601 date without any crates, and explain its error cases.",
]


def long_text(words, salt):
    return " ".join(f"{salt}{(i * 7919) % 9973}" for i in range(words))


def alone():
    out = []
    first = None
    for i, (prompt, body) in enumerate([
        (TASKS[0], dict(max_tokens=500)),
        (TASKS[1], dict(max_tokens=400, temperature=1.0, seed=5, top_p=0.95, top_k=20, reasoning_effort="high")),
        (TEXTS[0] * 3 + "\nRepeat the text above exactly.", dict(max_tokens=400)),
        ("Read this:\n" + long_text(2500, "k") + "\nWhich number comes first? Then write a poem about it.", dict(max_tokens=200)),
        (None, dict(max_tokens=300, temperature=0.7, seed=9)),
        (count_prompt(1, 300), dict(stop=["57"])),
        ("Hi", dict(max_tokens=1)),
    ]):
        if prompt is None:  # the next turn of the first chat
            prompt = [{"role": "user", "content": TASKS[0]}, {"role": "assistant", "content": first.text}, {"role": "user", "content": "Now make it thread-safe."}]
        s = Stream(prompt, **body).done()
        first = first or s
        n = s.usage and s.usage["completion_tokens"]
        rate = n / max(s.times[-1] - s.times[0], 1e-3) if n and s.times else 0
        print(f"      alone {i}: {n} tokens, first after {s.first():.3f} s, {rate:.0f} tok/s", flush=True)
        out.append([s.error, s.text, s.thought, s.finish, s.usage])
    return out


got = alone()
if args.save_alone:
    json.dump(got, open(args.save_alone, "w"))
    sys.exit(0)
if args.compare_alone:
    for i, (a, b) in enumerate(zip(json.load(open(args.compare_alone)), json.loads(json.dumps(got)))):
        check(a == b and a[0] is None, f"lone request {i} is byte-identical")

def copy(t):
    return Stream(t * 6 + "\nRepeat the text above exactly, and output nothing else.", 1500)


# The model itself changes a quote here and there: what it writes alone is the measure.
copies = [copy(t).done().text for t in TEXTS]

# Streams that join and leave; a fourth waits for a lane when there are three.
a = Stream(count_prompt(1000, 1300), 2500)
a.began.wait()
b = copy(TEXTS[0])
b.began.wait()
c = Stream(count_prompt(5000, 5040))
d = copy(TEXTS[1])
one = Stream("Say hello to everyone.", max_tokens=1)
counted(c, 5000, 5040, "a short count beside others")
counted(a, 1000, 1300, "a long count while others join and leave")
for s, want in zip((b, d), copies):
    s.done()
    same = next((i for i, (x, y) in enumerate(zip(s.text + "$", want + "$")) if x != y), None)
    check(same is None, f"text of many scripts, copied: {s.error or s.text[max(0, (same or 0) - 20):(same or 0) + 20]!r} at {same}")
one.done()
check(one.usage["completion_tokens"] == 1 and one.finish == "length", f"max_tokens 1: {one.usage}")
check(a.usage["prompt_tokens"] < 80 and a.usage["completion_tokens"] > 1000, f"usage of a request that changed its path: {a.usage}")

# Clients that break off, stop strings, a limit.
a = Stream(count_prompt(2000, 2250), 2500)
gone = [Stream(TASKS[i], 4000, leave_after=15 + 10 * i) for i in range(2)]
stop = Stream(count_prompt(1, 300), 2500, stop=["88 89"])
limit = Stream(TASKS[2], max_tokens=77)
for s in gone:
    s.done()
counted(a, 2000, 2250, "a count beside clients that break off")
stop.done()
check(stop.text.strip() == " ".join(map(str, range(1, 88))) and stop.finish == "stop", f"a stop string: ...{stop.text[-20:]!r} {stop.finish}")
limit.done()
check(limit.usage["completion_tokens"] == 77 and limit.finish == "length", f"max_tokens 77: {limit.usage} {limit.finish}")

# Thinking, and tool calls.
tool = {"type": "function", "function": {"name": "save_numbers", "description": "Save a list of numbers",
        "parameters": {"type": "object", "properties": {"numbers": {"type": "array", "items": {"type": "integer"}}}, "required": ["numbers"]}}}
calls = [Stream(f"Call save_numbers with all whole numbers from {n} to {n + 60}.", 2000, tools=[tool]) for n in (100, 400)]
think = Stream("What is 17 * 23? Think first, then answer with the number only.", 3000, reasoning_effort="high", temperature=1.0, seed=3)
for s, n in zip(calls, (100, 400)):
    s.done()
    try:
        numbers = json.loads("".join(t["function"].get("arguments") or "" for t in s.tools))["numbers"]
    except Exception as e:
        numbers = repr(e)
    check(numbers == list(range(n, n + 61)) and s.finish == "tool_calls", f"a tool call: {s.error or str(numbers)[:50]} {s.finish}")
think.done()
check("391" in think.text and think.thought and "think>" not in think.text + think.thought, f"thinking: {think.text[:40]!r}")

# A scored request, an image and a decision in the middle.
a, b = Stream(count_prompt(3000, 3250), 2500), Stream(count_prompt(7000, 7250), 2500)
a.began.wait()
b.began.wait()
t = time.monotonic()
c, r = post("/v1/systemone", {"state": {"message": "I was charged twice."}, "questions": {
    "dup": {"type": "noul", "instructions": "Does the customer report a duplicate charge?"},
    "team": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "Charges, refunds", "sales": "New contracts"}}}})
answer = json.loads(r.read())
took = time.monotonic() - t
check(r.status == 200 and "billing" in json.dumps(answer) and took < 5 and a.is_alive(), f"a decision after {took:.2f} s: {json.dumps(answer)[:200]}")
scored = {}


def score():
    c, r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Name a colour."}], "max_tokens": 8, "temperature": 0,
                                         "reasoning_effort": "none", "logprobs": True, "top_logprobs": 2})
    scored.update(json.loads(r.read()))


th = threading.Thread(target=score)
th.start()
time.sleep(0.2)
later = Stream(count_prompt(1, 60))
counted(a, 3000, 3250, "a count beside a decision and a scored request")
counted(b, 7000, 7250, "another")
counted(later, 1, 60, "a request behind the scored one")
th.join()
check(bool(scored.get("choices") and scored["choices"][0].get("logprobs")), f"the scored request: {str(scored)[:80]}")

c = http.client.HTTPConnection(host)
c.request("GET", "/v1/models")
if json.loads(c.getresponse().read())["data"][0].get("vision"):
    row = b"\0" + b"\xff\0\0" * 320
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 320, 320, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(row * 320)) + chunk(b"IEND", b"")
    a, b = Stream(count_prompt(4000, 4150), 2500), Stream(count_prompt(8000, 8200), 2500)
    a.began.wait()
    b.began.wait()
    image = Stream([{"role": "user", "content": [{"type": "text", "text": "Which colour is this image? One word."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}]}], 20)
    later = Stream(count_prompt(1, 60))
    counted(a, 4000, 4150, "a count beside an image")
    counted(b, 8000, 8200, "another")
    counted(later, 1, 60, "a request behind the image")
    image.done()
    check("red" in image.text.lower(), f"the image: {image.error or image.text!r}")

# A long prompt arrives while two write.
a, b = Stream(count_prompt(10000, 10600), 6000), Stream(count_prompt(20000, 20600), 6000)
a.began.wait()
b.began.wait()
long = Stream("Read this:\n" + long_text(2500, "z") + "\nWhat is the first item? Answer with it only.", 20)
long.began.wait()
gaps = [max([y - x for x, y in zip(s.times, s.times[1:])] or [0]) for s in (a, b)]
check(a.is_alive() or b.is_alive(), f"the others write on: first token of the long one after {long.first():.1f} s, longest silence {max(gaps):.2f} s")
counted(a, 10000, 10600, "a count beside a long prompt")
counted(b, 20000, 20600, "another")
long.done()
check(long.text.strip() == "z0", f"the long prompt: {long.error or long.text!r}")
c, r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 5})
check(r.status == 200, "the server still answers")
print(f"{len(failures)} failures")
sys.exit(bool(failures))
