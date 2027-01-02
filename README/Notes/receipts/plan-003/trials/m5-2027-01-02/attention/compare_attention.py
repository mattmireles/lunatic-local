"""Summarize the M5 ABBA LUNATIC_ATTN_NAX=0/1/1/0 32K attention control.

Usage: compare_attention.py <run_dir> [out_json]
<run_dir> has attn-a0, attn-b1, attn-c1, attn-d0 produced by run_attention.sh.
Compares generated IDs and prefill/cached logits against a0, and reports timings.
"""
import hashlib
import json
import pathlib
import sys
import numpy as np

RUN = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/Users/matt/p003-m5/trials/attn-d3")
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None
ARMS = ["attn-a0", "attn-b1", "attn-c1", "attn-d0"]
VOCAB = 248320


def read_logits(path):
    raw = path.read_bytes()
    x = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    assert x.size == VOCAB and np.isfinite(x).all(), path
    return x, hashlib.sha256(raw).hexdigest()


def main():
    runs = {}
    logits = {}
    records = []
    for arm in ARMS:
        d = RUN / arm
        run = json.loads((d / "run.jsonl").read_text().strip().splitlines()[0])
        runs[arm] = run
        cfg = (d / "config.txt").read_text().strip()
        p = run["prefix"]
        c = run["cached"]
        chunks = [json.loads(l) for l in (d / "chunks.jsonl").read_text().splitlines()]
        mem = [x["memory"] for x in chunks]
        rec = {
            "arm": arm, "config": cfg, "n": run["n"],
            "prefill_ms": run["cumulative_prefill_ms"],
            "chunk_wall_ms": [round(x["wall_ms"], 3) for x in chunks],
            "prefix_decode_tps": p["decode_tps"],
            "prefix_ms_per_step": p["ms_per_step"],
            "cached_prompt_tokens": c["prompt_tokens"],
            "cached_tokens": c["cached_tokens"],
            "cached_ttft_ms": c["ttft_ms"],
            "cached_decode_tps": c["decode_tps"],
            "sampled_pressure_min": min(m["pressure"] for m in mem),
            "sampled_pressure_max": max(m["pressure"] for m in mem),
            "swapouts_start": mem[0]["swapouts"],
            "swapouts_end": mem[-1]["swapouts"],
            "swapouts_delta": mem[-1]["swapouts"] - mem[0]["swapouts"],
            "wired_bytes_start": mem[0]["wired_bytes"],
            "wired_bytes_end": mem[-1]["wired_bytes"],
            "phys_bytes_start": mem[0]["phys_bytes"],
            "phys_bytes_end": mem[-1]["phys_bytes"],
        }
        logits[arm] = {}
        for branch in ("prefix", "cached"):
            x, sha = read_logits(d / "32000" / f"{branch}.logits.f32")
            logits[arm][branch] = (x, sha)
            rec[f"{branch}_logits_sha256"] = sha
            rec[f"{branch}_top1"] = int(x.argmax())
            rec[f"{branch}_generated_prefix64"] = run[branch]["generated"][:64]
        records.append(rec)
    # Logit deltas and generated-ID checks against a0.
    for rec in records:
        arm = rec["arm"]
        for branch in ("prefix", "cached"):
            x0, h0 = logits["attn-a0"][branch]
            x, h = logits[arm][branch]
            cos = float(np.sum(x0 * x) / np.sqrt(np.sum(x0 * x0) * np.sum(x * x)))
            rec[f"{branch}_vs_a0"] = {
                "cosine": cos,
                "max_abs": float(np.max(np.abs(x0 - x))),
                "same_sha": h == h0,
                "same_top1": int(x.argmax()) == int(x0.argmax()),
            }
            ref_ids = runs["attn-a0"][branch]["generated"]
            rec[f"{branch}_ids_match_a0"] = runs[arm][branch]["generated"] == ref_ids
    # Pairwise ABBA timing comparison (off then on, on then off).
    def med(arm):
        return runs[arm]["cumulative_prefill_ms"]
    a0, b1, c1, d0 = (med(a) for a in ARMS)
    timing = {
        "off_first_a0_ms": a0, "on_first_b1_ms": b1,
        "on_second_c1_ms": c1, "off_second_d0_ms": d0,
        "off_median_ms": (a0 + d0) / 2, "on_median_ms": (b1 + c1) / 2,
        "prefill_reduction_pct": 100.0 * (1.0 - ((b1 + c1) / 2) / ((a0 + d0) / 2)),
        "pair1_delta_ms": b1 - a0, "pair2_delta_ms": c1 - d0,
        "rn_test_bound_off_ms": max(a0, d0), "rn_test_bound_on_ms": min(b1, c1),
        "non_overlapping_abba": max(b1, c1) < min(a0, d0),
    }
    summary = {"run_dir": str(RUN), "arms": records, "prefill_abba": timing}
    text = json.dumps(summary, indent=1) + "\n"
    if OUT:
        OUT.write_text(text)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
