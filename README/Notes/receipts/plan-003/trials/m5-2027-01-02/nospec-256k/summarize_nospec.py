#!/usr/bin/env python3
"""Summarize the M5 256K no-spec scratch pair from monitor mem.csv + p003trial outputs."""
import csv
import json
import pathlib
import statistics as st
import sys


def settled(vals):
    return st.median(vals[-12:-2]) if len(vals) >= 12 else st.median(vals)


def summarize_arm(d):
    rows = []
    with open(d / "mem.csv") as f:
        for row in csv.DictReader(f):
            rows.append({k: (float(v) if k == "epoch" else int(v)) for k, v in row.items()})
    base = rows[0]
    # Skip the pre-fork sample (index 0, pid=0) for process samples.
    proc = rows[1:]
    phys = [r["phys"] for r in proc]
    peak = [r["peak"] for r in proc]
    rss = [r["rss"] for r in proc]
    wired = [r["wired"] for r in proc]
    comp = [r["compressed_pages"] for r in proc]
    swapouts = [r["swapouts"] for r in proc]
    swapins = [r["swapins"] for r in proc]
    pressure = [r["pressure"] for r in proc]
    out = json.loads((d / "out.jsonl").read_text().strip().splitlines()[0])
    info = json.loads((d / "info.json").read_text())
    after_load = json.loads((d / "after_load.json").read_text())
    lifecycle = json.loads((d / "scratch_lifecycle.json").read_text()) if (d / "scratch_lifecycle.json").exists() else []
    replay = json.loads((d / "256000" / "replay.json").read_text()) if (d / "256000" / "replay.json").exists() else None
    rep = None
    if replay:
        draw = [r for r in replay["rows"] if not r["warmup"]]
        rep = {k: st.median(r[k] for r in draw) for k in ("full_ms", "rest_ms", "only_ms")}
    return {
        "samples": len(rows),
        "mem_first": {k: base[k] for k in ("phys", "rss", "wired", "swapouts", "compressed_pages", "swapins", "pressure")},
        "process_phys_peak_bytes": max(phys),
        "process_phys_settled_median_bytes": settled(phys),
        "lifetime_peak_max_bytes": max(peak),
        "rss_peak_bytes": max(rss),
        "rss_settled_median_bytes": settled(rss),
        "wired_peak_bytes": max(wired),
        "wired_peak_delta_bytes": max(wired) - base["wired"],
        "wired_settled_delta_bytes": settled(wired) - base["wired"],
        "compressed_peak_pages": max(comp),
        "compressed_peak_delta_pages": max(comp) - base["compressed_pages"],
        "compressed_settled_delta_pages": settled(comp) - base["compressed_pages"],
        "swapouts_first": base["swapouts"],
        "swapouts_last": swapouts[-1],
        "swapouts_delta": swapouts[-1] - base["swapouts"],
        "swapouts_max_delta": max(swapouts) - base["swapouts"],
        "swapins_first": base["swapins"],
        "swapins_last": swapins[-1],
        "swapins_delta": swapins[-1] - base["swapins"],
        "swapins_max_delta": max(swapins) - base["swapins"],
        "pressure_first": base["pressure"],
        "pressure_max": max(pressure),
        "info": info,
        "after_load": after_load,
        "out": out,
        "scratch_lifecycle": lifecycle,
        "replay_medians": rep,
        "stdout_memory_after": {
            "prefix": out["prefix"].get("memory_after"),
            "cached": out["cached"].get("memory_after"),
        },
        "tps": {
            "prefix": out["prefix"]["decode_tps"],
            "cached": out["cached"]["decode_tps"],
            "prefix_ms_per_step": out["prefix"]["ms_per_step"],
            "cached_ms_per_step": out["cached"]["ms_per_step"],
            "prefill_ms": out["cumulative_prefill_ms"],
        },
    }


def main():
    root = pathlib.Path(sys.argv[1])
    res = {}
    for name in ("nospec-off", "nospec-on"):
        res[name] = summarize_arm(root / f"attn-{name}")
    chk = json.loads((root / "check-nospec.json").read_text()) if (root / "check-nospec.json").exists() else None
    res["check"] = chk
    res["deltas_on_minus_off"] = {
        k: res["nospec-on"][k] - res["nospec-off"][k]
        for k in (
            "process_phys_peak_bytes", "process_phys_settled_median_bytes",
            "wired_peak_delta_bytes", "wired_settled_delta_bytes",
            "compressed_peak_delta_pages", "swapouts_delta", "swapins_delta",
        )
    }
    (root / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "check"} | {"check_ok": chk and chk.get("ok")}, indent=1))


if __name__ == "__main__":
    main()
