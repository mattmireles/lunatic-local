"""Fail on missing contexts, incomplete branches or unpaired kernel fixtures."""
import math
from analysis import all_results, lengths, limit, load, p, rows

prism = rows("p.jsonl")
info = load("q/info.json")
short = info["gpu"] == "Apple M4 Max"
assert info["ctx"] == (131072 if short else 262144)
q_lengths = lengths[:3] if short else lengths
assert prism[0]["ctx"] == 262144
assert [r["ctx"] for r in prism if r["event"] == "restored"] == lengths
assert [r["n"] for r in rows("q.jsonl")] == q_lengths
for source, expected in [("q/chunks.jsonl", q_lengths), ("p.jsonl", lengths)]:
    cursor = 0
    seen = set()
    for row in rows(source):
        if row.get("event", "chunk") != "chunk":
            continue
        a, b = (row["from"], row["to"]) if "from" in row else (row["pos"] - row["n"], row["pos"])
        assert a == cursor and b > cursor
        cursor = b
        seen.add(b)
    assert cursor == expected[-1] and set(expected) <= seen


def valid_replay(r):
    assert len(set(r["stripped"])) == 401 and len(r["remaining_matvecs"]) == 96
    assert len(r["rows"]) == 36 and sum(row["warmup"] for row in r["rows"]) == 4
    assert all(row[k] > 0 for row in r["rows"] for k in ("full_ms", "only_ms", "rest_ms"))


for n in lengths:
    sources = ["q"] if n in q_lengths else []
    if n == 32000:
        sources += {
            "Apple M5 Ultra": ["attn-a0", "attn-b1", "attn-c1", "attn-d0"],
            "Apple M2 Ultra": ["real4", "split"],
            "Apple M4 Max": ["split"],
        }[info["gpu"]]
    for label, file, off in [("decode", "prefix", 0), ("cached", "cached", 128)]:
        pr, = [r for r in prism if r["event"] == label and r["ctx"] == n]
        assert len(pr["ids"]) == 64 and len(pr["step_ms"]) == 63
        assert pr["prefix"] == n + off
        assert math.isclose(pr["tps"], 63000 / pr["decode_ms"], abs_tol=1e-5)
        for src in sources:
            q = load(f"{src}/{n}/{file}.json")
            assert len(q["generated"]) == 64 and len(q["wall_ms"]) == 63
            assert q["prompt_tokens"] == n + off and q["spec_passes"] == 0
            assert math.isclose(q["decode_tps"], 1000 / q["ms_per_step"])
            if file == "prefix":
                r = load(f"{src}/{n}/replay.json")
                valid_replay(r)
                assert [r["token"], r["expected"]] == q["generated"][:2]
    if n in q_lengths:
        valid_replay(load(f"q/probe_{n}.json"))
        if (p / "staged").exists():
            valid_replay(load(f"staged/probe_{n}.json"))

kernels = rows("kernels.jsonl")
assert len(kernels) == 8 + 8 * 5 + 7 * 3
if short:
    control = rows("recheck.jsonl")
    assert len(control) == len(kernels)
    for a, b in zip(kernels, control):
        for field in ("name", "kernel", "m", "k", "input_sha"):
            assert a.get(field) == b.get(field)
        assert math.isclose(a["relative_l2"], b["relative_l2"], abs_tol=1e-9)
if info["gpu"] == "Apple M2 Ultra":
    for n in lengths:
        for arm in ("b", "q"):
            assert list(p.glob(f"settle/{arm}-{n+512}-mem.csv*"))
for m, count, names in [(1, 8, {"mv1", "mv2", "mv3", "mv4"}), (128, 7, {"pf", "pf64"})]:
    r = [v for v in kernels if v["m"] == m and v["kernel"] != "fw"]
    shapes = set((d["k"], d["n"]) for d in r)
    assert len(shapes) == count
    for k, n in shapes:
        group = [d for d in r if (d["k"], d["n"]) == (k, n)]
        assert set(d["kernel"] for d in group) == names | {"prism"}
        assert len(set(d["input_sha"] for d in group)) == 1
        assert any(d["relative_l2"] <= limit and d["kernel"] != "prism" for d in group)

if info["gpu"] == "Apple M5 Ultra":
    for control in ("kv8", "pq"):
        data = rows(control + ".jsonl")
        assert [r["ctx"] for r in data if r["event"] == "restored"] == lengths
        assert [(r["pos"], r["n"]) for r in data if r["event"] == "chunk"] == [
            (r["pos"], r["n"]) for r in prism if r["event"] == "chunk"]
        for label in ("cached", "decode"):
            subset = [r for r in data if r["event"] == label]
            assert [r["ctx"] for r in subset] == lengths
            assert all(len(r["ids"]) == 64 and len(r["step_ms"]) == 63 for r in subset)
    nax = rows("nax.jsonl")
    expected = {(d["name"], d["kernel"], d.get("input_sha")) for d in kernels
                if d["m"] == 128 and d["kernel"] != "prism"}
    assert {(d["name"], d["kernel"], d.get("input_sha")) for d in nax} == expected
    kernels += nax
for d in kernels:
    assert math.isfinite(d["relative_l2"]) and d["us_median"] > 0
    if d["kernel"] == "prism":
        assert len(d["raw"][0]["us"]) == 7 and d["raw"][0]["warmups"] == 2
    else:
        assert [v["rep"] for v in d["raw"]] == list(range(-2, 7))
    if d["relative_l2"] > limit:
        print("Excluded", d["name"], d["kernel"], d["relative_l2"])
all_results()
print("Validated", info["gpu"], "Prism", lengths, "Q4", q_lengths, "kernel series", len(kernels))
