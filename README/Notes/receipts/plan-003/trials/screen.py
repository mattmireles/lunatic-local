"""Reproduce the two 32K timing constraints on the frozen, populated prefixes."""
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text())


def inventory():
    b, q = (load(ROOT / "evidence" / f"{arm}-tensors.json") for arm in "bq")
    folded = {k for k, (t, _, _) in b.items() if t == 143 and k != "token_embd.weight"}
    retained = {k for k in b if k.endswith((".ssm_alpha.weight", ".ssm_beta.weight"))}
    if len(folded) != 401 or len(retained) != 96:
        raise ValueError("wrong projection inventory")
    folded_bytes = sum(math.prod(b[k][1]) // 128 * 28 for k in folded)
    for k in retained:
        if b[k][:2] != [0, [5120, 48]] or q[k][:2] != [12, [5120, 48]]:
            raise ValueError(f"unexpected alpha/beta format for {k}")
    return folded, retained, folded_bytes


def screen(chip, arm):
    folded, retained, size = inventory()
    root = ROOT / chip
    s = load(root / "summary.json")
    path = root / "evidence" / arm / "32000"
    replay = load(path / "replay.json")
    if (replay["pos"] != 32000 or sorted(replay["stripped"]) != sorted(folded)
            or sorted(replay["remaining_matvecs"]) != sorted(retained)):
        raise ValueError("wrong replay position or projection inventory")
    for branch in ("prefix", "cached"):
        ids = load(path / f"{branch}.json")["generated"]
        reference = load(root / "evidence/q/32000" / f"{branch}.json")["generated"]
        if len(ids) != 64 or ids != reference:
            raise ValueError(f"{chip} {arm} {branch} differs from the Q4 reference")
    draws = [x for x in replay["rows"] if not x["warmup"]]
    if len(draws) != 32:
        raise ValueError("incomplete replay")
    full, rest, only = (median(x[k + "_ms"] for x in draws) for k in ("full", "rest", "only"))
    q4 = load(path / "prefix.json")["ms_per_step"]
    prism = next(x["ms"] for x in s["b"]["rows"] if x["ctx"] == 32000)
    target = min(q4 / 1.5, prism)
    projected = s["projection_1"]["gpu"]
    read = size / s["GBs"] / 1e6
    return {
        "q4_only": q4 / 1.5 - rest,
        "both": target - rest,
        "both_alt": target - (full - only),
        "dots_and_fwht": projected["plus_fw"],
        "stream_and_fwht": read + projected["fw"],
        "slack_at_stream": target - rest - read - projected["fw"],
    }


if __name__ == "__main__":
    for chip, arm in [("m2-ultra", "real4"), ("m4-max", "q"), ("m5-ultra", "q")]:
        print(chip, arm, *(f"{k}={v:.3f}" for k, v in screen(chip, arm).items()))
