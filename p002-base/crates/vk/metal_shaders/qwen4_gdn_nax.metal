// LMTL_SLOTS: 0,1,2,3,4,5,6
// LMTL_PUSH: 30
// Qwen4's delta rule over a prompt chunk on the Neural Accelerators of M5+ (Apple10, Metal 4) only, in blocks of 16
// tokens. `qwen4_gdn_chunk.metal` does the same everywhere else.
// - KIND 0: normalizes every block's keys and queries and solves the block's triangular system, all blocks at once.
// - KIND 1: the scan. A simdgroup carries 16 rows of a head's state through the chunk in registers, without a barrier:
//   three matrix products a block.
//
// Over the block's tokens t, with S the state before them, A_t the product of their decays up to t and r_t = v_t -
// A_t S k_t, the state after them is A S + sum_s (sum_t C[s][t] r_t) k_s' and token t's output A_t S q_t +
// sum_s Y[t][s] r_s. C and Y are lower triangular and depend on the keys, queries and gates alone.
//
// Adapted from Splash 1.9.1 (https://github.com/incoai/splash, commit 4250b86, Apache-2.0), under
// runtime/metal/kernels: prefill/gdn_blocks.metal, common/gdn_blocks.h, common/gdn_solve.h and common/matmul_lanes.h.
// Changed to this project's inputs (raw FP16 keys and queries, log decays), head order, FP16 or FP32 state and
// read-only segments. See NOTICE.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
// `Parts` and the decays' product need their rounding errors.
#pragma clang fp reassociate(off)

#ifndef SPEC_3
#define SPEC_3 0u
#endif
#ifndef SPEC_4
#define SPEC_4 0u
#endif
constexpr constant bool FAST_F16 = SPEC_3 != 0u;
constexpr constant bool OUT_F16 = SPEC_4 != 0u;

constexpr constant uint S = 128u;    // state rows and columns
constexpr constant uint B = 16u;     // tokens a block
constexpr constant uint ROWS = 16u;  // state rows a simdgroup
constexpr constant uint BLOCK = 2u * B * S; // halves of a key head's block: its keys, then its queries

struct Pc { uint block; uint n_v_heads; uint n_k_heads; uint conv_dim; uint snap_stride; uint n_tokens; };

struct Solution {
    float decay[B];          // A_t
    float decay_rest;        // what decay[B - 1] rounds off
    uint padding[3];
    float inverse[2u * B];   // the scales' inverses of the rows of C, then of Y
    half parts[FAST_F16 ? 1u : 2u][2u * B][B]; // the rows, scaled to the top of half's range (1 half when FAST_F16, 2 halves otherwise)
};

// Lane layout of matmul2d(16, 32, 16) in registers (`verify_nax_ok` checks it at load). Left element 4 r + i is row
// y + 8 r, input x + i; right element 4 j + i is row y + 8 j, input x + i; destination element 8 h + 4 r + i is row
// y + 8 r, column 16 h + x + i. So one product's sums are the next one's left operand and never leave their lane.
inline uint lane_x(uint lane) { return ((lane >> 3u) & 1u) * 8u + (lane & 1u) * 4u; }
inline uint lane_y(uint lane) { return ((lane >> 4u) & 1u) * 4u + ((lane >> 1u) & 3u); }

// matmul2d multiplies halves. An FP32 value goes in as its rounding to half and what that left, which loses at most a
// unit in FP32's last place.
struct Parts {
    half4 high, low;
    Parts(float4 v) : high(half4(v)), low(half4(v - float4(high))) {}
};

// Powers of two that bring magnitudes of at most `most` to the top of half's range (below 2^15), and their inverses.
inline float2 half_scale(float2 most, thread float2& inverse) {
    constexpr uint TOP = 14u;
    const uint2 e = clamp(as_type<uint2>(most) >> 23u, uint2(TOP + 1u), uint2(254u));
    inverse = as_type<float2>((e - TOP) << 23u);
    return as_type<float2>(min(uint2(254u + TOP) - e, uint2(254u)) << 23u);
}

inline float largest(float4 v) {
    const float4 a = abs(v);
    return max(max(a.x, a.y), max(a.z, a.w));
}
// Over the four lanes that share rows y and y + 8 (and, in the solve, y + 16 and y + 24).
template <class V> inline V row_max(V v) { v = max(v, simd_shuffle_xor(v, 1u)); return max(v, simd_shuffle_xor(v, 8u)); }
template <class V> inline V row_sum(V v) { v += simd_shuffle_xor(v, 1u); return v + simd_shuffle_xor(v, 8u); }

template <class T, class V> inline void put(thread T& t, ushort e, V v) {
    #pragma unroll
    for (ushort i = 0; i < 4; ++i) { t[e + i] = v[i]; }
}
template <class T> inline float4 four(thread T& t, ushort e) { return float4(t[e], t[e + 1], t[e + 2], t[e + 3]); }

constant constexpr auto OUTER = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constant constexpr auto OUTER_FIRST = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
constant constexpr auto OUTER32 = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constant constexpr auto OUTER32_FIRST = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
constant constexpr auto UPDATE = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);

// The tokens of the group's segment: the whole chunk, or segment `z` of a read-only (or cold-lane-write) batch.
// Its blocks lie from `slot` on, where those of the segments before it end at the latest: their (groups of 4 + 3) / 4 sum to no more.
struct Span { uint first, tokens, slot; bool read_only; bool seg_write; };
inline Span span(device const uint* fr, uint n_tokens, uint z) {
    const uint n_segs = (fr[3] & 0x40000000u) != 0u ? fr[5] : 0u;
    const uint raw = n_tokens > 0u ? n_tokens : fr[3];
    if (n_segs == 0u) { return {0u, raw & 0x0FFFFFFFu, 0u, (raw & 0x20000000u) != 0u, false}; }
    if (z >= n_segs) { return {0u, 0u, 0u, true, false}; }
    device const uint* seg = fr + fr[6] + z * 4u;
    const bool sw = ((fr[7] & 0x80000000u) != 0u) && ((fr[3] & 0x20000000u) == 0u);
    return {seg[0], seg[1], (seg[3] + 3u * z) / 4u, !sw, sw};
}

#if SPEC_0 == 0
constexpr constant uint HEADS = SPEC_2; // value heads a key head, a simdgroup each

kernel void main0(
    device const half* qkv [[buffer(0)]],
    device const float* gb [[buffer(1)]],
    device half* keys [[buffer(2)]],
    device Solution* solutions [[buffer(3)]],
    device const uint* fr [[buffer(6)]],
    constant Pc& pc [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const Span at = span(fr, pc.n_tokens, tgid.z);
    const uint kh = tgid.x, first = tgid.y * B;
    if (first >= at.tokens) { return; }
    const uint live = min(B, at.tokens - first), slot = at.slot + tgid.y;

    threadgroup float4 products[2][B][B / 4u]; // [k_t . k_s | q_t . k_s][t][s]
    if (sg == 0u) {
        // The lane's keys of tokens y and y + 8, then their queries, at inputs x to x + 3 of every 16. A partial block
        // repeats its last token, whose further copies neither decay nor write below.
        const uint x = lane_x(lane), y = lane_y(lane);
        float4 v[4][S / 16u];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint t = y + 8u * (j & 1u);
            device const half* row = qkv + ulong(at.first + first + min(t, live - 1u)) * pc.conv_dim + (kh + (j < 2u ? pc.n_k_heads : 0u)) * S + x;
            float squares = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < S / 16u; ++h) {
                v[j][h] = float4(*reinterpret_cast<device const half4*>(row + 16u * h));
                squares += dot(v[j][h], v[j][h]);
            }
            const float scale = rsqrt(row_sum(squares) + 1e-6f);
            #pragma unroll
            for (uint h = 0u; h < S / 16u; ++h) { v[j][h] *= scale; }
        }
        device half* rows = keys + (ulong(slot) * pc.n_k_heads + kh) * BLOCK;
#if SPEC_3 != 0
        #pragma unroll
        for (uint h = 0u; h < S / 16u; ++h) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                *reinterpret_cast<device half4*>(rows + (y + 8u * j) * S + 16u * h + x) = half4(v[j][h]);
            }
        }
        simdgroup_barrier(mem_flags::mem_device);
        matmul2d<OUTER32, execution_simdgroup> op;
        matmul2d<OUTER32_FIRST, execution_simdgroup> op_first;
        auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
        const auto right_of = [&](uint g) { return tensor(rows + 32u * g, extents<int, 32, 32>(), array<int, 2>{1, int(S)}); };
        auto sums = op.template get_destination_cooperative_tensor<decltype(left), decltype(right_of(0u)), float>();
        #pragma unroll
        for (uint g = 0u; g < S / 32u; ++g) {
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                #pragma unroll
                for (uint r = 0u; r < 2u; ++r) {
                    put(left, 8u * h + 4u * r, half4(v[r][2u * g + h]));
                }
            }
            auto right = right_of(g);
            if (g == 0u) { op_first.run(left, right, sums); } else { op.run(left, right, sums); }
        }
#else
        matmul2d<OUTER, execution_simdgroup> op;
        auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
        auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto sums = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
        #pragma unroll
        for (ushort e = 0; e < 16; ++e) { sums[e] = 0.0f; }
        #pragma unroll
        for (uint h = 0u; h < S / 16u; ++h) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const half4 u = half4(v[j][h]);
                *reinterpret_cast<device half4*>(rows + (y + 8u * j) * S + 16u * h + x) = u;
                if (j < 2u) { put(left, 4u * j, u); }
                put(right, 4u * j, u);
            }
            op.run(left, right, sums);
        }
#endif
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            products[0][y + 8u * r][x / 4u] = four(sums, 4u * r);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                reinterpret_cast<threadgroup float*>(products[1][x + i])[y + 8u * r] = sums[8u + 4u * r + i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Lane j < 16 finds column j of C and of Y, what a unit residual at token j does: the recurrence itself over 16
    // coefficients in place of 128 state columns. Tokens past `live` neither decay nor write.
    const uint h = kh + pc.n_k_heads * sg;
    device Solution& solution = solutions[slot * pc.n_v_heads + h];
    device const float* g = gb + ulong(at.first + first) * (2u * pc.n_v_heads) + h;
    if (lane >= B) { return; }
    float updates[B], outputs[B];
    float reached = 1.0f, rest = 0.0f;
    #pragma unroll
    for (uint t = 0u; t < B; ++t) {
        const float d = t < live ? exp(g[t * 2u * pc.n_v_heads]) : 1.0f;
        const float beta = t < live ? g[(t * 2u + 1u) * pc.n_v_heads] : 0.0f;
        const float product = reached * d, error = fma(rest, d, fma(reached, d, -product));
        reached = product + error;
        rest = error - (reached - product);
        if (lane == t) { solution.decay[t] = reached; }
        float memory = 0.0f, read = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < t; ++s) {
            updates[s] *= d;
            memory = fma(products[0][t][s / 4u][s % 4u], updates[s], memory);
            read = fma(products[1][t][s / 4u][s % 4u], updates[s], read);
        }
        updates[t] = beta * ((lane == t ? 1.0f : 0.0f) - memory);
        outputs[t] = fma(products[1][t][t / 4u][t % 4u], updates[t], read);
    }
    if (lane == 0u) { solution.decay_rest = rest; }
    #pragma unroll
    for (uint row = 0u; row < 2u * B; ++row) {
        const float v = row < B ? updates[row] : outputs[row - B];
        float2 inverse;
        const float scaled = v * half_scale(float2(simd_max(abs(v))), inverse).x;
        if (lane == 0u) { solution.inverse[row] = inverse.x; }
        const half high = half(scaled);
        solution.parts[0][row][lane] = high;
#if SPEC_3 == 0
        solution.parts[1][row][lane] = half(scaled - float(high));
#endif
    }
}

#else
#if SPEC_1 == 1
typedef half State;
#else
typedef float State;
#endif
#if SPEC_4 == 1
typedef half OutElem;
#else
typedef float OutElem;
#endif

kernel void main0(
    device const half* qkv [[buffer(0)]],
    device half* keys [[buffer(2)]],
    device Solution* solutions [[buffer(3)]],
    device State* states [[buffer(4)]],
    device OutElem* out [[buffer(5)]],
    device const uint* fr [[buffer(6)]],
    constant Pc& pc [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const Span at = span(fr, pc.n_tokens, tgid.z);
    if (at.tokens == 0u) { return; }
    const uint head = tgid.x, x = lane_x(lane), y = lane_y(lane);
    const uint sg_row0 = (tgid.y * sgs + sg) * ROWS;
    const uint row0 = sg_row0 + y; // the lane's state rows are row0 and row0 + 8
    const uint val_dim = pc.n_v_heads * S;
    device half* block = keys + (ulong(at.slot) * pc.n_k_heads + head % pc.n_k_heads) * BLOCK;
    device Solution* solution = solutions + at.slot * pc.n_v_heads + head;
    device const half* values = qkv + ulong(at.first) * pc.conv_dim + 2u * pc.n_k_heads * S + head * S + row0;
    device OutElem* outputs_at = out + ulong(at.first) * val_dim + head * S + row0;
#if SPEC_4 == 1
    // Coalesced half4 output staging: [sg][16 tokens][16 rows] = 2 KiB for up to 4 SGs/TG!
    alignas(16) threadgroup half sh_out[4][B][ROWS];
#endif
    const uint state_slot = at.seg_write ? ((fr[7] >> (4u * tgid.z)) & 0xFu) : fr[1];
    device State* state = states + ulong(state_slot) * (pc.snap_stride & 0x7FFFFFFFu) + (ulong(pc.block * pc.n_v_heads + head) * S + row0) * S + x;

    matmul2d<OUTER, execution_simdgroup> outer;
    matmul2d<OUTER_FIRST, execution_simdgroup> outer_first;
    matmul2d<OUTER32, execution_simdgroup> outer32;
    matmul2d<OUTER32_FIRST, execution_simdgroup> outer32_first;
    matmul2d<UPDATE, execution_simdgroup> update;
    // The keys then the queries at key columns 16 h on (or 32 g on for FAST_F16), the keys at columns 32 g on, and a solution's rows.
    const auto steps = [&](device half* b, uint h) { return tensor(b + 16u * h, extents<int, 16, 32>(), array<int, 2>{1, int(S)}); };
    const auto steps32 = [&](device half* b, uint g) { return tensor(b + 32u * g, extents<int, 32, 32>(), array<int, 2>{1, int(S)}); };
    const auto columns = [&](device half* b, uint g) { return tensor(b + 32u * g, extents<int, 32, 16>(), array<int, 2>{1, int(S)}); };
    const auto solution_rows = [&](device half* p) { return tensor(p, extents<int, 16, 32>(), array<int, 2>{1, int(B)}); };
    using Steps = decltype(steps(block, 0u));
    using Steps32 = decltype(steps32(block, 0u));
    using Columns = decltype(columns(block, 0u));
    using Rows = decltype(solution_rows(solution->parts[0][0]));
    auto high = outer.template get_left_input_cooperative_tensor<half, half, float>();
    auto low = outer.template get_left_input_cooperative_tensor<half, half, float>();
    auto left32 = outer32.template get_left_input_cooperative_tensor<half, half, float>();
    auto update_high = update.template get_left_input_cooperative_tensor<half, half, float>();
    auto update_low = update.template get_left_input_cooperative_tensor<half, half, float>();

    // The state lives in the destinations of the update's products, which add to it in place, a tensor for each 32
    // columns. A power of two a row keeps it in half's range; it follows a bound on the state's growth, as |k| <= 1.
#define STATE update.template get_destination_cooperative_tensor<decltype(update_high), Columns, float>()
    auto s0 = STATE, s1 = STATE, s2 = STATE, s3 = STATE;
#undef STATE
    const auto each = [&](auto fn) __attribute__((always_inline)) {
        fn(0u, s0);
        fn(1u, s1);
        fn(2u, s2);
        fn(3u, s3);
    };
    float2 bound = 0.0f, inverse;
    if (at.seg_write) {
        each([&](uint, thread auto& s) __attribute__((always_inline)) {
            #pragma unroll
            for (ushort e = 0; e < 16; ++e) { s[e] = 0.0f; }
        });
        (void)half_scale(float2(0.0f), inverse);
    } else {
        each([&](uint g, thread auto& s) __attribute__((always_inline)) {
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                #pragma unroll
                for (uint r = 0u; r < 2u; ++r) {
                    const float4 v = float4(*reinterpret_cast<device const vec<State, 4>*>(state + 8u * r * S + 32u * g + 16u * h));
                    bound[r] = max(bound[r], largest(v));
                    put(s, 8u * h + 4u * r, v);
                }
            }
        });
        {
            const float2 scale = half_scale(row_max(bound), inverse);
            bound = row_max(bound);
            each([&](uint, thread auto& s) __attribute__((always_inline)) {
                #pragma unroll
                for (ushort e = 0; e < 16; ++e) { s[e] *= scale[(e >> 2) & 1]; }
            });
        }
    }

    float carry = 0.0f; // what the decays of the blocks before rounded off, as a part of theirs
    for (uint first = 0u; first < at.tokens; first += B, block += pc.n_k_heads * BLOCK, solution += pc.n_v_heads) {
        // [M | O] = S [K Q]'
#if SPEC_3 != 0
        auto sums = outer32.template get_destination_cooperative_tensor<decltype(left32), Steps32, float>();
        each([&](uint g, thread auto& s) __attribute__((always_inline)) {
            #pragma unroll
            for (ushort e = 0; e < 16; ++e) { left32[e] = half(s[e]); }
            auto right = steps32(block, g);
            if (g == 0u) { outer32_first.run(left32, right, sums); } else { outer32.run(left32, right, sums); }
        });
#else
        auto sums = outer.template get_destination_cooperative_tensor<decltype(high), Steps, float>();
        each([&](uint g, thread auto& s) __attribute__((always_inline)) {
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                #pragma unroll
                for (uint r = 0u; r < 2u; ++r) {
                    const Parts p(four(s, 8u * h + 4u * r));
                    put(high, 4u * r, p.high);
                    put(low, 4u * r, p.low);
                }
                auto right = steps(block, 2u * g + h);
                if (g == 0u && h == 0u) { outer_first.run(low, right, sums); } else { outer.run(low, right, sums); }
                outer.run(high, right, sums);
            }
        });
#endif

        // R = V - A M, then [U | O'] = R [C | Y]'. A row's residuals share a scale.
        const float4 decay = *reinterpret_cast<device const float4*>(solution->decay + x);
        float4 outputs[2], updates[2], residual[2];
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            float4 v;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) { v[i] = float(values[ulong(min(first + x + i, at.tokens - 1u)) * pc.conv_dim + 8u * r]); }
            residual[r] = fma(-decay * inverse[r], four(sums, 4u * r), v);
            outputs[r] = four(sums, 8u + 4u * r) * inverse[r];
        }
        float2 unit;
        const float2 scale = half_scale(row_max(float2(largest(residual[0]), largest(residual[1]))), unit);
        auto rows_high = solution_rows(solution->parts[0][0]);
        auto solved = outer.template get_destination_cooperative_tensor<decltype(high), Rows, float>();
#if SPEC_3 != 0
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            put(high, 4u * r, half4(residual[r] * scale[r]));
        }
        outer_first.run(high, rows_high, solved);
#else
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const Parts p(residual[r] * scale[r]);
            put(high, 4u * r, p.high);
            put(low, 4u * r, p.low);
        }
        auto rows_low = solution_rows(solution->parts[1][0]);
        outer_first.run(low, rows_low, solved);
        outer.run(low, rows_high, solved);
        outer.run(high, rows_low, solved);
        outer.run(high, rows_high, solved);
#endif
        const float4 update_unit = *reinterpret_cast<device const float4*>(solution->inverse + x);
        const float4 output_unit = *reinterpret_cast<device const float4*>(solution->inverse + B + x);
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            // One unit at a time: their product may underflow where the sums' does not.
            updates[r] = four(solved, 4u * r) * update_unit * unit[r];
            outputs[r] = fma(decay, outputs[r], four(solved, 8u + 4u * r) * output_unit * unit[r]);
#if SPEC_4 == 1
            const half4 oh = half4(clamp(outputs[r] * 0.08838834764831845f, -65504.0f, 65504.0f));
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) { sh_out[sg][x + i][y + 8u * r] = oh[i]; }
#else
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                if (first + x + i < at.tokens) { outputs_at[ulong(first + x + i) * val_dim + 8u * r] = outputs[r][i] * 0.08838834764831845f; } // 1 / sqrt(S)
            }
#endif
        }
#if SPEC_4 == 1
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint r4 = (lane & 3u) * 4u;
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint t_loc = pass * 8u + (lane >> 2u);
                if (first + t_loc < at.tokens) {
                    *reinterpret_cast<device half4*>(out + ulong(at.first + first + t_loc) * val_dim + head * S + sg_row0 + r4) =
                        *reinterpret_cast<threadgroup const half4*>(&sh_out[sg][t_loc][r4]);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#endif

        // S = A S + U K
        const float end = solution->decay[B - 1u], rest = solution->decay_rest + carry * end, decayed = end + rest;
        carry = decayed > 0.0f ? (rest - (decayed - end)) / decayed : 0.0f;
        // Half holds twice what the scale lets the bound reach, which covers a key's norm past one and every rounding.
        bound = bound * decayed + row_sum(float2(dot(abs(updates[0]), 1.0f), dot(abs(updates[1]), 1.0f)));
        float2 next_inverse;
        const float2 next_scale = half_scale(bound, next_inverse), keep = decayed * min(inverse * next_scale, float2(MAXFLOAT));
#if SPEC_3 != 0
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            put(update_high, 4u * r, half4(updates[r] * next_scale[r]));
        }
        each([&](uint g, thread auto& s) __attribute__((always_inline)) {
            #pragma unroll
            for (ushort e = 0; e < 16; ++e) { s[e] *= keep[(e >> 2) & 1]; }
            auto right = columns(block, g);
            update.run(update_high, right, s);
        });
#else
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const Parts p(updates[r] * next_scale[r]);
            put(update_high, 4u * r, p.high);
            put(update_low, 4u * r, p.low);
        }
        each([&](uint g, thread auto& s) __attribute__((always_inline)) {
            #pragma unroll
            for (ushort e = 0; e < 16; ++e) { s[e] *= keep[(e >> 2) & 1]; }
            auto right = columns(block, g);
            update.run(update_low, right, s);
            update.run(update_high, right, s);
        });
#endif
        inverse = next_inverse;
    }
    if (at.read_only) { return; }
    each([&](uint g, thread auto& s) __attribute__((always_inline)) {
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                float4 v = four(s, 8u * h + 4u * r) * inverse[r];
#if SPEC_1 == 1
                v = clamp(v, -65504.0f, 65504.0f);
#endif
                *reinterpret_cast<device vec<State, 4>*>(state + 8u * r * S + 32u * g + 16u * h) = vec<State, 4>(v);
            }
        }
    });
}
#endif
