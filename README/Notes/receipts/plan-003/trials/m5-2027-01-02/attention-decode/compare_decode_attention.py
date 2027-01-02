"""Summarize the M5 Q4 decode-attention / GDN schedule control batch.

Usage: compare_decode_attention.py <run_dir> [out_json]
Arms: auto, off, s8, s16, chunk2048, gdn_off, gdn_fast_off.
"""
import hashlib
import json
import pathlib
import sys
import numpy as np

RUN = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/Users/matt/p003-m5/trials/attn-decode")
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None
ARMS = ["auto", "off", "s8", "s16", "chunk2048", "gdn_off", "gdn_fast_off"]
VOCAB = 248320


def read_logits(path):
    raw = path.read_bytes()
    x = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    assert x.size == VOCAB and np.isfinite(x).all(), path
    return x, hashlib.sha256(raw).hexdigest()


def main():
    runs, logits, records = {}, {}, []
    for name in ARMS:
        d = RUN / f"attn-{name}"
        if not (d / "run.jsonl").exists():
            continue
        run = json.loads((d / "run.jsonl").read_text().strip().splitlines()[0])
        runs[name] = run
        chunks = [json.loads(l) for l in (d / "chunks.jsonl").read_text().splitlines()]
        mem = [x["memory"] for x in chunks]
        p, c = run["prefix"], run["cached"]
        rec = {
            "arm": name, "config": (d / "config.txt").read_text().strip().replace("\n", "; "),
            "prefill_ms": run["cumulative_prefill_ms"],
            "prefix_ms_per_step": p["ms_per_step"], "prefix_decode_tps": p["decode_tps"],
            "prefix_decode_ms": p["decode_ms"],
            "cached_tokens": c["cached_tokens"], "cached_ttft_ms": c["ttft_ms"],
            "cached_ms_per_step": c["ms_per_step"], "cached_decode_tps": c["decode_tps"],
            "pressure_max": max(m["pressure"] for m in mem),
            "swapouts_delta": mem[-1]["swapouts"] - mem[0]["swapouts"],
            "wired_bytes_end": mem[-1]["wired_bytes"],
            "phys_bytes_end": mem[-1]["phys_bytes"],
        }
        logits[name] = {}
        for br in ("prefix", "cached"):
            x, sha = read_logits(d / "32000" / f"{br}.logits.f32")
            logits[name][br] = (x, sha)
            rec[f"{br}_logits_sha256"] = sha
            rec[f"{br}_top1"] = int(x.argmax())
        records.append(rec)

    base = "auto"
    if base in logits:
        for rec in records:
            name = rec["arm"]
            for br in ("prefix", "cached"):
                x0, h0 = logits[base][br]
                x, h = logits[name][br]
                cos = float(np.sum(x0 * x) / np.sqrt(np.sum(x0 * x0) * np.sum(x * x)))
                rec[f"{br}_vs_{base}"] = {
                    "cosine": cos, "max_abs": float(np.max(np.abs(x0 - x))),
                    "same_sha": h == h0,
                    "same_top1": int(x.argmax()) == int(x0.argmax()),
                }
                rec[f"{br}_ids_match_{base}"] = (
                    runs[name][br]["generated"] == runs[base][br]["generated"]
                )
    summary = {"run_dir": str(RUN), "arms": records}
    text = json.dumps(summary, indent=1) + "\n"
    if OUT:
        OUT.write_text(text)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
