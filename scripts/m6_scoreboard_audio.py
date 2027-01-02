#!/usr/bin/env python3
"""Audio-family rows for the M6 scoreboard: TTS, ASR and diarization on one spoken clip.

    scripts/m6_scoreboard_audio.py [--models tmp/m6/models] [--out rows.jsonl]

Caramel-2 synthesises a fixed sentence (`--steps 7 --best-of 1`); the same WAV is then
transcribed by every ASR checkpoint in `<models>/asr/*` through `serve`, and diarised by
`<models>/diar/*`. Each row reports latency against the clip duration (real-time factor).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import uuid

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get("LUNATIC_BIN", os.path.join(REPO, "target", "release", "lunatic-local"))
TEXT = ("The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. "
        "How vexingly quick daft zebras jump when the sphinx of black quartz judges my vow.")


def free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wav_seconds(path: str) -> float:
    with open(path, "rb") as f:
        d = f.read()
    i = d.find(b"data")
    data_bytes = int.from_bytes(d[i + 4:i + 8], "little")
    rate = int.from_bytes(d[24:28], "little")
    return data_bytes / 2 / rate


def tts(models: str) -> dict | None:
    out = os.path.join(models, "tts.wav")
    t0 = time.time()
    p = subprocess.run([BIN, "speak", os.path.join(models, "tts/caramel-2"), TEXT, "--voice", "caramel-2-female",
                        "--steps", "7", "--best-of", "1", "--out", out], capture_output=True, text=True)
    if p.returncode != 0:
        print("tts failed:", p.stderr[-400:], file=sys.stderr)
        return None
    secs = time.time() - t0
    dur = wav_seconds(out)
    return {"label": "caramel-2 tts (steps 7, best-of 1)", "clip_s": round(dur, 2),
            "wall_s": round(secs, 3), "rtf": round(secs / dur, 3)}


def asr(models: str, name: str, wav: str) -> dict | None:
    port = free_port()
    p = subprocess.Popen([BIN, "serve", os.path.join(models, "asr", name), "--host", "127.0.0.1",
                          "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    try:
        for _ in range(600):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.1)
        else:
            return {"label": f"{name} asr", "error": "not ready"}
        boundary = uuid.uuid4().hex
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
                "Content-Type: audio/wav\r\n\r\n").encode() + open(wav, "rb").read() + \
               (f"\r\n--{boundary}--\r\n").encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/transcriptions", data=body,
                                    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=300) as r:
            urllib.request.urlopen(req, timeout=300).read()  # warm-up
        times = []
        for _ in range(3):
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=300) as r:
                resp = json.load(r)
            times.append(time.time() - t0)
        dur = wav_seconds(wav)
        best = min(times)
        return {"label": f"{name} asr", "clip_s": round(dur, 2), "best_ms": round(best * 1e3, 1),
                "rtf": round(best / dur, 3), "text": (resp.get("text") or "")[:80]}
    finally:
        import signal
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=60)


def diarize(models: str, name: str, wav: str) -> dict | None:
    times = []
    for _ in range(3):
        t0 = time.time()
        p = subprocess.run([BIN, "diarize", os.path.join(models, "diar", name), wav, "--format", "json"],
                           capture_output=True, text=True)
        times.append(time.time() - t0)
    if p.returncode != 0:
        return {"label": f"{name} diarize", "error": p.stderr[-300:]}
    dur = wav_seconds(wav)
    best = min(times)
    return {"label": f"{name} diarize", "clip_s": round(dur, 2), "best_ms": round(best * 1e3, 1),
            "rtf": round(best / dur, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="tmp/m6/models")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = [tts(a.models)]
    wav = os.path.join(a.models, "tts.wav")
    asr_dir = os.path.join(a.models, "asr")
    if os.path.isdir(asr_dir):
        for name in sorted(os.listdir(asr_dir)):
            rows.append(asr(a.models, name, wav))
    diar_dir = os.path.join(a.models, "diar")
    if os.path.isdir(diar_dir):
        for name in sorted(os.listdir(diar_dir)):
            rows.append(diarize(a.models, name, wav))
    for r in rows:
        print(json.dumps(r))
    if a.out:
        with open(a.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
