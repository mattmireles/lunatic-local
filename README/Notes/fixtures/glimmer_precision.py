"""Exact single-column Glimmer attention example for LunaRoute bb7b9da.

Uses Python 3.9+ standard library. No model, GPU or repository required.
See ../prefix-cache.md, section CUDA Glimmer handoff for the assumptions, source lines and what this cannot prove.
"""
from fractions import Fraction as F
from struct import pack, unpack


def bits(x):
    return unpack(">I", pack(">f", float(x)))[0]


def f32(x):
    return F(unpack(">f", pack(">f", float(x)))[0])


def power(e):
    return F(2) ** e


def value_scale(column):
    # gl_pack_kv_mxfp8_from_fp16_sm120: one V column over 32 *positions*.
    assert len(column) == 32
    peak = max(map(abs, column))
    if not peak:
        return 127, F(0)
    # gl_ceil_ue8m0_sm120. Reproduce both f32 roundings, not log2(peak).
    # All products here have <= 32 significant binary digits before rounding.
    raw = bits(peak * f32(F(1, 448)))
    tag = min(254, max(1, (raw + 0x007FFFFF) >> 23))
    return tag, power(127 - tag)


def e4m3(code):
    # Positive finite codes, including zero and subnormals. 0x7f is NaN.
    exponent, significand = divmod(code, 8)
    return (8 * bool(exponent) + significand) * power(max(1, exponent) - 10)


VALUES = tuple(e4m3(i) for i in range(127))


def rn(x):
    # cvt.rn.satfinite.e4m3x2. Exact nearest, ties to the even code.
    assert x >= 0
    idx = min(range(127), key=lambda i: (abs(VALUES[i] - x), i % 2))
    return VALUES[idx]


def row_zero(v):
    # m=128 at position zero. Q=K=gate=0. Only V[0,0] is nonzero in
    # the selected KV head. The other 96 rows use disjoint 32-row blocks.
    assert F(unpack(">e", pack(">e", float(v)))[0]) == v
    tag, inv = value_scale([v] + [0] * 31)
    payload = rn(v * inv)
    # A single visible key with score zero gives exp2(0)=1. The MXFP8
    # path embeds a factor of 256 in P, cancelled by UE8M0 tag 119.
    p = rn(256) * power(119 - 127)
    assert p == 1
    mx = p * payload * power(tag - 127) / 2  # sigmoid(0) = 1/2
    paged = v / 2
    for y in (mx, paged):
        assert f32(y) == y and bits(y) & 0xFFFF == 0  # exact BF16
    return tag, inv, v * inv, payload, mx, paged


def overlap(launches, checkpoints, *, q8=False, shadow=True, opt_out=False):
    # Bound against a target with no MXFP8 attention. The caller supplies
    # actual launch sizes and surviving otherwise eligible chat checkpoints.
    assert all(n > 0 for n in launches)
    assert all(16 <= n <= sum(launches) for n in checkpoints)
    limit = 0
    for m in launches:
        if not q8 and shadow and not opt_out and m >= 128:
            break
        limit += m
    return max((n for n in checkpoints if n <= limit), default=0)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable verification.")
    assert VALUES[-1] == 448 and rn(272) == 256 and rn(304) == 320
    result = row_zero(F(33, 32))
    assert result == (119, 256, 264, 256, F(1, 2), F(33, 64))
    print("V tag, inverse scale, scaled value, E4M3", *result[:4])
    print("MXFP8 and paged gated BF16", *result[4:])
    mismatches = 0
    for i in range(128):
        *_, mx, paged = row_zero(F(128 + i, 128))
        assert (mx == paged) == (i % 16 == 0)
        mismatches += mx != paged
    assert mismatches == 120
    print("Distinct gated outputs for BF16 inputs in [1, 2)", mismatches, "of 128")

    for launches, saved, expect in (
        ([127], [127], 127),
        ([128], [128], 0),
        ([64, 64], [128], 128),
        ([127, 1], [128], 128),
        ([128, 1], [129], 0),
        ([64, 64, 128], [128, 256], 128),
        ([64, 64, 128], [256], 0),
        ([64] * 32, [2048], 2048),
        ([2048], [2048], 0),
    ):
        got = overlap(launches, saved)
        assert got == expect
        assert overlap(launches, saved, q8=True, shadow=False) == max(saved)
        assert overlap(launches, saved, shadow=False) == max(saved)
        assert overlap(launches, saved, opt_out=True) == max(saved)
        print("FP16 Global + shadow", launches if len(launches) < 5 else "32 x 64",
              "checkpoints", saved, "upper bound", got)
    print("Q8, shadowless FP16 and opt-out controls passed the MXFP8 overlap check.")
