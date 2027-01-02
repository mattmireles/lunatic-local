"""Recompute memory, latency and the 32k screen. Run from a chip directory."""
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median

p = Path("evidence")
lengths = [32000, 64000, 128000, 256000]
limit = 0.002
GiB = 2**30


def rows(name):
    return [json.loads(row) for row in (p / name).read_text().splitlines() if row]


def load(name):
    return json.loads((p / name).read_text())


def memory(arm):
    path = p / (arm + "-mem.csv")
    with (open(path) if path.exists() else gzip.open(str(path) + ".gz", "rt")) as f:
        data = [{k: int(v) for k, v in row.items() if k != 'epoch'} for row in csv.DictReader(f)]
    start, end = data[0], data[-1]
    # Skip tear-down. For short controls this window can include the start of process exit.
    late = data[-12:-2]
    return dict(
        phys_peak=max(r["peak"] for r in data) / GiB,
        rss_peak=max(r["rss"] for r in data) / GiB,
        wired_growth_peak=(max(r["wired"] for r in data) - start["wired"]) / GiB,
        settled_phys=median(r["phys"] for r in late) / GiB,
        settled_wired_growth=(median(r["wired"] for r in late) - start["wired"]) / GiB,
        max_pressure=max(r["pressure"] for r in data),
        compressed_growth_peak=(max(r["compressed_pages"] for r in data) - start["compressed_pages"]) / 65536,
        swapout_pages=end["swapouts"] - start["swapouts"],
        swapin_pages=end["swapins"] - start["swapins"],
    )


def tensors(arm):
    name = arm + "-tensors.json"
    return load(name) if (p / name).exists() else json.loads((Path("../evidence") / name).read_text())


def payload(arm):
    def size(t, n):
        # F32, Q4_K, Q6_K, PTQ1_0
        block, width = {0: (1, 4), 12: (256, 144), 14: (256, 210), 143: (128, 28)}[t]
        assert n % block == 0
        return (n // block) * width

    weights = tensors(arm)
    active = {k: size(t, math.prod(shape)) for k, (t, shape, _) in weights.items()
              if not k.startswith("blk.64.")}
    resident = sum(active.values())
    stream = resident - active["token_embd.weight"] + size(weights["token_embd.weight"][0], 5120)
    state = 48 * (48 * 128 * 128 * (4 if arm == "b" else 2) + 3 * 10240 * 4)
    return dict(weights=resident, stream=stream, state=state)


def replay(path):
    r = [v for v in load(path + "/replay.json")["rows"] if not v["warmup"]]
    full, rest, only = (median(row[k] for row in r) for k in ("full_ms", "rest_ms", "only_ms"))
    d, c = (load(path + "/" + name + ".json") for name in ("prefix", "cached"))
    return dict(ms=d["ms_per_step"], tps=d["decode_tps"], cached_tps=c["decode_tps"],
                suffix_ms=c["ttft_ms"], increment_s=d["ttft_ms"] / 1000,
                replay=full, rest=rest, only=only, alternative=full - only,
                budget=d["ms_per_step"] / 1.5 - rest)


def projections(records, m):
    def time(d, clock):
        if d["kernel"] == "prism" or clock == "gpu":
            return d["us_median"]
        return median(v["wall_us"] for v in d["raw"] if v["rep"] >= 0)

    result = {}
    for clock in ("gpu", "wall"):
        # ggml exposes only synchronous wall time here.
        r = [d for d in records if d["m"] == m and (clock == "wall" or d["kernel"] != "prism")]
        good = [d for d in r if d["relative_l2"] <= limit]
        stats = result[clock] = {}

        def total(group):
            return sum(time(d, clock) * d["count"] for d in group) / 1000

        fw = [d for d in good if d["kernel"] == "fw"]
        assert len(fw) == 4 and sum(d["count"] for d in fw) == 256 + (m == 1)
        stats["fw"] = total(fw)
        for key in sorted(set(d["kernel"] for d in r) - {"fw"}):
            group = [d for d in good if d["kernel"] == key]
            if sum(d["count"] for d in group) == 400 + (m == 1):
                stats[key] = total(group)
        names = set(d["name"] for d in r if d["kernel"] != "fw")
        winners = [min((d for d in good if d["name"] == name and d["kernel"] != "prism"),
                       key=lambda d: time(d, clock)) for name in sorted(names)]
        assert sum(d["count"] for d in winners) == 400 + (m == 1)
        stats["best"] = total(winners)
        stats["plus_fw"] = stats["best"] + stats["fw"]
        stats["chosen"] = {d["name"]: d["kernel"] for d in winners}
    return result


def all_results():
    bw = rows("bw.jsonl")
    B = max(median(z["GBs"] for z in bw if z["rep"] >= 0 and z["threads"] == t)
            for t in set(r["threads"] for r in bw))
    F = max(z.get("median_TFLOPs", 0) for z in rows("dense.jsonl"))
    pr = rows("p.jsonl")
    q = load("q/info.json")
    # One MAC = two operations. Exclude embedding, output, vectors and depthwise conv.
    trunk = sum(math.prod(shape) for name, (_, shape, _) in tensors("b").items()
                if name.startswith("blk.") and len(shape) == 2 and "conv1d" not in name)
    res = dict(chip=q["gpu"], GBs=B, TFLOPs=F, trunk=trunk, sidecar_bytes=q["sidecar_bytes"])
    # Rounded decimal GB/s for the specific GPUs, see the measurement note for Apple specs.
    nominal = res["rated_GBs"] = {"Apple M2 Ultra": 800, "Apple M4 Max": 410, "Apple M5 Ultra": 1200}[q["gpu"]]
    for arm in ["b", "q"]:
        a = res[arm] = payload(arm)
        a["rows"] = []
        mem = "p" if arm == "b" else "q"
        a["memory"] = memory(mem)
        capacity = a["capacity"] = pr[0]["ctx"] if arm == "b" else q["ctx"]
        for n in lengths:
            kv = n * 16 * 4 * 256 * 2 * 2
            traffic = a["stream"] + kv + 2 * a["state"]
            ref = traffic / B / 1e6
            # Two dense attention contractions over the causal triangle plus projections.
            flops = 2 * trunk * n + 2 * 16 * 24 * 256 * n * (n + 1)
            z = dict(ctx=n, kv=kv / GiB, traffic=traffic, min_gib=(a["weights"] + kv + a["state"]) / GiB,
                     reserved_gib=(a["weights"] + capacity * 65536 + a["state"]) / GiB if n <= capacity else None,
                     stream_ms=ref, stream_tps=1000 / ref, fp16_ref_s=flops / F / 1e12)
            a["rows"].append(z)
            if n > capacity:
                continue
            cap = f"settle/{arm}-{n + 512}"
            if list(p.glob(cap + "-mem.csv*")):
                z["provisioned"] = memory(cap)
            if arm == "b":
                lookup = {r["event"]: r for r in pr if r.get("ctx") == n}
                d, c, pp = [lookup[v] for v in ["decode", "cached", "prefill"]]
                z.update(ms=d["decode_ms"] / 63, tps=d["tps"], cached_tps=c["tps"],
                         suffix_ms=c["ttft_ms"], prefill_s=pp["cumulative_ms"] / 1e3,
                         increment_s=pp["stage_ms"] / 1e3)
            else:
                z.update(replay(f"q/{n}"))
                z["prefill_s"] = sum(x["increment_s"] for x in a["rows"])
            z.update(stream_fraction=ref / z["ms"], fp16_fraction=z["fp16_ref_s"] / z["prefill_s"])
    # M5 cross-checks change one factor at a time. The same-Q4 Prism
    # run inherits the FP32 recurrent state of the Bonsai Prism run.
    if (p / "pq.jsonl").exists():
        data = rows("pq.jsonl")
        pq = res["pq"] = dict(memory=memory("pq"), rows=[])
        for n in lengths:
            events = {r["event"]: r for r in data if r.get("ctx") == n}
            state = res["b"]["state"]
            k = n * 65536
            ref = (res["q"]["stream"] + k + 2 * state) / B / 1e6
            d = events["decode"]
            pq["rows"].append(dict(
                ctx=n, kv=k / GiB, min_gib=(res["q"]["weights"] + state + k) / GiB,
                stream_ms=ref, stream_fraction=ref / (d["decode_ms"] / 63),
                ms=d["decode_ms"] / 63, tps=d["tps"], cached_tps=events["cached"]["tps"],
                prefill_s=events["prefill"]["cumulative_ms"] / 1e3,
                suffix_ms=events["cached"]["ttft_ms"]))
    if (p / "kv8.jsonl").exists():
        data = rows("kv8.jsonl")
        b = res["b"]
        kv8 = res["kv8"] = dict(memory=memory("kv8"), rows=[])
        for n in lengths:
            events = {r["event"]: r for r in data if r.get("ctx") == n}
            original = {r["event"]: r for r in pr if r.get("ctx") == n}
            def first_change(label):
                a, b = original[label]["ids"], events[label]["ids"]
                return next((i for i in range(64) if a[i] != b[i]), None)
            k = 34 * 1024 * n
            state = b["weights"] + b["state"]
            ref = (b["stream"] + k + 2 * b["state"]) / B / 1e6
            d = events["decode"]
            kv8["rows"].append(dict(
                ctx=n, kv=k / GiB, min_gib=(state + k) / GiB,
                reserved_gib=(state + data[0]["ctx"] * 34 * 1024) / GiB,
                stream_ms=ref, stream_fraction=ref / (d["decode_ms"] / 63),
                ms=d["decode_ms"] / 63, tps=d["tps"], cached_tps=events["cached"]["tps"],
                prefill_s=events["prefill"]["cumulative_ms"] / 1e3,
                suffix_ms=events["cached"]["ttft_ms"],
                first_divergence=first_change("decode"),
                cached_first_divergence=first_change("cached")))
    for m in [1, 128]:
        res[f"projection_{m}"] = projections(rows("kernels.jsonl"), m)
    if (p / "nax.jsonl").exists():
        res["nax_128"] = projections(rows("nax.jsonl"), 128)
    controls = res["extra_32k"] = {}
    for name in ("real4", "split", "attn-a0", "attn-b1", "attn-c1", "attn-d0"):
        path = name + "/32000"
        if not (p / path / "replay.json").exists():
            continue
        z = controls[name] = replay(path)
        for label in ("prefix", "cached"):
            before, after = (load(f"{src}/32000/{label}.json")["generated"] for src in ("q", name))
            z[label + "_first_divergence"] = next((i for i in range(64) if before[i] != after[i]), None)
    for z in [*res["q"]["rows"], *controls.values()]:
        if "rest" not in z:
            continue
        kernel = res["projection_1"]["gpu"]["plus_fw"]
        proxy = z["rest"] + kernel
        z.update(proxy=proxy, proxy_tps=1000 / proxy, speedup=z["ms"] / proxy,
                 alt_speedup=z["ms"] / (kernel + z["alternative"]))
    for arm in ("b", "q", "kv8", "pq"):
        for z in res.get(arm, {}).get("rows", []):
            z["rated_ms"] = z["stream_ms"] * B / nominal
            z["rated_tps"] = 1000 / z["rated_ms"]
            if "ms" in z:
                z["rated_fraction"] = z["rated_ms"] / z["ms"]
    return res


if __name__ == "__main__":
    print(json.dumps(all_results(), indent=2, allow_nan=False))
