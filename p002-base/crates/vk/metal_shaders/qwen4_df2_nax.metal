// LMTL_SLOTS: 0,1,2,3,4,5,6,7
// LMTL_PUSH: 30
// Dedicated M5+ (Apple10, Metal 4) NAX kernels for DFlash-2 speculative drafting (`qwen4_df2_nax.metal`):
// - KIND 0: K-split GGUF dense matmul (`COLS=32`, `SPLITS=4|8` SGs along K, `HEIGHT=8|16|24|32`, `DEPTH=16`,
//           direct device `half` tensor for A, `parts[SPLITS][8][32]` compact TG fold for 2x occupancy).
// - KIND 1: Fused K-split `Gate + Up + SwiGLU -> F16` (`COLS=32`, `sg 0..3` = gate, `sg 4..7` = up,
//           compact `parts[8][8][32]` = 8 KB TG fold, zero F32 intermediate DRAM roundtrip).
// - KIND 2: Fused K-split `LM Head (proposal rows only) + Partitioned Top-16` (`SPLITS=4|8`, `n_parts=64|128`,
//           compact `parts[SPLITS][8][32]` TG fold, running Top-16 with `simd_max` fast-skip, zero `logits` DRAM).
// - KIND 3: Runtime lane-layout self-check probe for `matmul2d(HEIGHT, 32, 16)` on Apple10+.
// - KIND 4: Pack proposal rows `[n_lanes, bs, H]` F16 -> `[n_lanes * (bs - 1), H]` F16.
// - KIND 5: Fused multi-lane `df2_attn_prep_f16` (Q/K RMSNorm + RoPE -> pre-scaled `q_f16 [lanes, nkv, gqa*bs, hd]`
//           and `noise_kv [lanes, 2, 16, nkv, hd]`, 1 dispatch for all lanes).
// - KIND 6: Split-K NAX `df2_attn_ring_split` (`M=64` = all 8 GQA heads x 8 rows, `N=64`, `execution_simdgroups<8>`,
//           reads the 2048-token KV ring ONCE instead of 4x-8x; last split attends the 8 noise tokens).
// - KIND 7: Split-K `df2_attn_ring_reduce` (merges `splits` partials in fixed order -> `attn_out_f16 [lanes, bs, nh, hd]`).
// - KIND 8: Vectorized multi-lane `df2_conv` (`side=0`: `half4` 4-way channel-tiled; `side=1`: `float4` + residual + RMSNorm,
//           1 dispatch for all lanes).
//
// Lane-quad mapping (`MatmulLaneQuads`), `matmul2d(HEIGHT, 32, 16)` K-split structure, `HEIGHT=8|16|32`
// selection, and Split-K `execution_simdgroups<8>` draft ring attention adapted from Splash 1.9.2
// (`runtime/metal/kernels/common/matmul_lanes.h`, `gguf_matrix_tile.h`, `decode/linear_gguf_matrix.metal`,
// `decode/draft.metal`, Apache-2.0) and tailored to lunatic-local's canonical sidecar & ring layout.
#pragma clang fp reassociate(off)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constexpr constant uint KIND     = SPEC_0;
constexpr constant uint FMT      = SPEC_1; // Q4_MOE_* (0=IQ4_XS, 1=Q4_K, 2=Q5_K, 4=Q6_K, 5=Q8_0, 20=BF16, 21=F16, 22=F32)
constexpr constant uint HEIGHT   = SPEC_2; // 8, 16, 24, or 32
constexpr constant uint SPLITS   = SPEC_3; // 4 or 8 (KIND 1 always uses 8: 4 gate + 4 up)
constexpr constant uint OUT_MODE = SPEC_4; // KIND 0: 0=F32, 1=F16; KIND 6: noncausal (0|1); KIND 8: side (0|1)

constexpr constant uint COLS = 32u;
constexpr constant uint CB = (FMT == 0u || FMT == 1u) ? 128u : ((FMT == 2u) ? 160u : ((FMT == 4u) ? 192u : ((FMT == 5u) ? 256u : ((FMT == 22u) ? 1024u : 512u))));
constexpr constant uint PB = (FMT == 0u) ? 8u : ((FMT == 4u) ? 18u : 16u);
constexpr constant bool SCALED = FMT < 20u;
constexpr constant uint HALVES = FMT == 4u ? 2u : 1u;
constexpr constant float CODE = 0x1p24f;

#if SPEC_1 == 20
typedef bfloat W;
#else
typedef half W;
#endif
#if SPEC_1 == 1 || SPEC_1 == 2
typedef float2 Coef;
#else
typedef float Coef;
#endif

constant float IQ4NL[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f};

inline uint lane_x(uint lane) { return ((lane >> 3u) & 1u) * 8u + (lane & 1u) * 4u; }
inline uint lane_y(uint lane) { return ((lane >> 4u) & 1u) * 4u + ((lane >> 1u) & 3u); }

inline float4 codes4(uint v) {
    return float4(as_type<half4>(uint2((v & 0xFFu) | ((v & 0xFF00u) << 8u), ((v >> 16u) & 0xFFu) | ((v >> 8u) & 0xFF0000u))));
}

inline Coef coef_at(device const uchar* p, uint ib, uint h) {
#if SPEC_1 == 0
    const uint2 v = *reinterpret_cast<device const uint2*>(p);
    const uint ls = ((v.y >> (4u * ib)) & 0xFu) | (((v.x >> (16u + 2u * ib)) & 3u) << 4u);
    return float(as_type<half2>(v.x).x) * float(int(ls) - 32);
#elif SPEC_1 == 1 || SPEC_1 == 2
    const uint4 v = *reinterpret_cast<device const uint4*>(p);
    uint sc, mn;
    if (ib < 4u) {
        sc = (v.y >> (8u * ib)) & 63u;
        mn = (v.z >> (8u * ib)) & 63u;
    } else {
        const uint i = 8u * (ib - 4u);
        sc = ((v.w >> i) & 0xFu) | (((v.y >> i) >> 2u) & 0x30u);
        mn = ((v.w >> (i + 4u)) & 0xFu) | (((v.z >> i) >> 2u) & 0x30u);
    }
    const float2 dm = float2(as_type<half2>(v.x));
    return float2(dm.x * float(sc) * CODE, -dm.y * float(mn));
#elif SPEC_1 == 4
    return float(*reinterpret_cast<device const half*>(p + 16u)) * float(reinterpret_cast<device const char*>(p)[2u * ib + h]);
#else
    return float(reinterpret_cast<device const half*>(p)[ib]);
#endif
}

inline void decode_chunk(
    device const uchar* codes, uint ib, uint c,
    threadgroup const half2* lut, Coef s, Coef s_hi,
    thread vec<W, 4>& lo, thread vec<W, 4>& hi
) {
#if SPEC_1 == 0
    const uint v = *reinterpret_cast<device const uint*>(codes + ib * 16u + c * 4u);
    uint a = v & 0x0F0F0F0Fu, b = (v >> 4u) & 0x0F0F0F0Fu;
    a |= a >> 4u;
    b |= b >> 4u;
    lo = half4(float4(half4(lut[a & 0xFFu], lut[(a >> 16u) & 0xFFu])) * s);
    hi = half4(float4(half4(lut[b & 0xFFu], lut[(b >> 16u) & 0xFFu])) * s);
#elif SPEC_1 == 1 || SPEC_1 == 2
    const uint sh = (ib & 1u) * 4u;
    #if SPEC_1 == 1
    device const uint* q = reinterpret_cast<device const uint*>(codes + (ib >> 1u) * 32u + c * 4u);
    const uint2 v = (uint2(q[0], q[4]) >> sh) & 0x0F0F0F0Fu;
    #else
    device const uint* h = reinterpret_cast<device const uint*>(codes + c * 4u);
    device const uint* q = reinterpret_cast<device const uint*>(codes + 32u + (ib >> 1u) * 32u + c * 4u);
    const uint2 v = ((uint2(q[0], q[4]) >> sh) & 0x0F0F0F0Fu) | (((uint2(h[0], h[4]) >> ib) & 0x01010101u) << 4u);
    #endif
    lo = half4(fma(codes4(v.x), float4(s.x), float4(s.y)));
    hi = half4(fma(codes4(v.y), float4(s.x), float4(s.y)));
#elif SPEC_1 == 4
    const uint r = ib & 3u, part = ib >> 2u;
    device const uint* q = reinterpret_cast<device const uint*>(codes + part * 64u + (r & 1u) * 32u + c * 4u);
    device const uint* h = reinterpret_cast<device const uint*>(codes + 128u + part * 32u + c * 4u);
    const uint2 v = ((uint2(q[0], q[4]) >> ((r >> 1u) * 4u)) & 0x0F0F0F0Fu) | (((uint2(h[0], h[4]) >> (2u * r)) & 0x03030303u) << 4u);
    lo = half4(fma(codes4(v.x), float4(s * CODE), float4(s * -32.0f)));
    hi = half4(fma(codes4(v.y), float4(s_hi * CODE), float4(s_hi * -32.0f)));
#elif SPEC_1 == 5
    device const char4* q = reinterpret_cast<device const char4*>(codes + ib * 32u + c * 4u);
    lo = half4(float4(q[0]) * s);
    hi = half4(float4(q[4]) * s);
#elif SPEC_1 == 22
    device const float4* q = reinterpret_cast<device const float4*>(codes + ib * 128u + c * 16u);
    lo = half4(q[0]);
    hi = half4(q[4]);
#else
    device const vec<W, 4>* q = reinterpret_cast<device const vec<W, 4>*>(codes + ib * 64u + c * 8u);
    lo = q[0];
    hi = q[4];
#endif
}

inline void fill_lut(threadgroup half2* lut, uint tid, uint n_threads) {
    if (FMT != 0u) { return; }
    for (uint i = tid; i < 256u; i += n_threads) {
        lut[i] = half2(half(IQ4NL[i & 15u]), half(IQ4NL[i >> 4u]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#if SPEC_0 <= 3
template <uint N_PARTS, class Acc>
inline void accumulate_ksplit(
    device const uchar* codes,
    device const uchar* params,
    device const half* x,
    uint row0,
    uint K,
    uint blocks,
    uint part_id,
    uint lane,
    threadgroup const half2* lut,
    threadgroup Coef* stage,
    thread Acc& acc
) {
    constexpr auto desc = matmul2d_descriptor(int(HEIGHT), int(COLS), 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto first = op.template get_right_input_cooperative_tensor<half, W, float>();
    auto second = op.template get_right_input_cooperative_tensor<half, W, float>();
    device half* x_mut = const_cast<device half*>(x);
    const array<int, 2> strides{1, int(K)};

    #pragma unroll
    for (ushort e = 0; e < acc.get_capacity(); ++e) { acc[e] = 0.0f; }

    const uint y = lane_y(lane);
    const uint c = lane_x(lane) >> 2u;
    const ulong c8 = ulong(8u * blocks) * CB;
    device const uchar* cw = codes + ulong((row0 + y) * blocks) * CB;
    device const uchar* pw = params + ulong((row0 + lane) * blocks) * PB;
    constexpr uint SUBS = 8u / N_PARTS;

    for (uint blk = 0u; blk < blocks; ++blk) {
        device const uchar* p_blk = pw + ulong(blk) * PB;
        device const uchar* c_blk = cw + ulong(blk) * CB;
        #pragma unroll
        for (uint sub = 0u; sub < SUBS; ++sub) {
            const uint ib = part_id + sub * N_PARTS;
            if (SCALED) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                stage[lane] = coef_at(p_blk, ib, 0u);
                if (HALVES > 1u) { stage[32u + lane] = coef_at(p_blk, ib, 1u); }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                Coef s = Coef(0.0f), s_hi = Coef(0.0f);
                if (SCALED) { s = stage[y + 8u * j]; }
                if (HALVES > 1u) { s_hi = stage[32u + y + 8u * j]; }
                vec<W, 4> lo, hi;
                decode_chunk(c_blk + j * c8, ib, c, lut, s, s_hi, lo, hi);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    first[4u * j + i] = lo[i];
                    second[4u * j + i] = hi[i];
                }
            }
            const uint in0 = blk * 256u + ib * 32u;
            auto a0 = tensor(x_mut + in0, extents<int, 16, int(HEIGHT)>(), strides);
            auto a1 = tensor(x_mut + in0 + 16u, extents<int, 16, int(HEIGHT)>(), strides);
            op.run(a0, first, acc);
            op.run(a1, second, acc);
        }
    }
}
#endif

struct Pc {
    uint M;
    uint N;
    uint K;
    uint a3;
    uint a4;
    float f0;
    float f1;
};

#if SPEC_0 == 0
// KIND 0: K-split GGUF dense matmul (`COLS = 32`, `SPLITS = 4|8` SGs along K).
// Folds 8 rows at a time (`parts[SPLITS][8][32]` = 4..8 KB TG mem) for high occupancy on M5 Pro.
kernel void main0(
    device const uchar* codes [[buffer(0)]],
    device const uchar* params [[buffer(1)]],
    device const half* x [[buffer(2)]],
    device void* out [[buffer(3)]],
    device const uchar* dummy4 [[buffer(4)]],
    device const uchar* dummy5 [[buffer(5)]],
    device const uchar* dummy6 [[buffer(6)]],
    device const uchar* dummy7 [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    (void)dummy4; (void)dummy5; (void)dummy6; (void)dummy7;
    constexpr uint STRIPS = HEIGHT / 8u; // 1, 2, 3, or 4 strips of 8 rows

    threadgroup half2 lut[FMT == 0u ? 256u : 1u];
    alignas(16) threadgroup Coef stage[SPLITS][SCALED ? (HALVES * 32u) : 1u];
    threadgroup float parts[SPLITS][8u][COLS];
    fill_lut(lut, tid, SPLITS * 32u);

    const uint tile = tgid.x * COLS;
    if (tile >= pc.M || pc.N == 0u) { return; }
    const uint row0 = min(tile, pc.M - COLS);
    const uint live = min(pc.N, HEIGHT);
    const uint blocks = pc.K >> 8u;

    constexpr auto desc = matmul2d_descriptor(int(HEIGHT), int(COLS), 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto dummy_a = tensor(const_cast<device half*>(x), extents<int, 16, int(HEIGHT)>(), array<int, 2>{1, int(pc.K)});
    auto dummy_b = op.template get_right_input_cooperative_tensor<half, W, float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(dummy_a), decltype(dummy_b), float>();

    accumulate_ksplit<SPLITS>(codes, params, x, row0, pc.K, blocks, sg, lane, lut, stage[sg], acc);

    const uint x0 = lane_x(lane), y0 = lane_y(lane);
    #pragma unroll
    for (uint st = 0u; st < STRIPS; ++st) {
        const uint r_base = st * 8u;
        const uint count = (live > r_base) ? min(live - r_base, 8u) : 0u;
        if (count == 0u) { break; }
        const uint fi = st >> 1u;
        const uint half_off = (st & 1u) * 4u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (y0 < count) {
            #pragma unroll
            for (uint c_hi = 0u; c_hi < 2u; ++c_hi) {
                const uint e0 = fi * 16u + c_hi * 8u + half_off;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    parts[sg][y0][x0 + c_hi * 16u + i] = acc[e0 + i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r_loc = sg; r_loc < count; r_loc += SPLITS) {
            float total = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < SPLITS; ++s) { total += parts[s][r_loc][lane]; }
            if (lane >= tile - row0) {
                const ulong o = ulong(r_base + r_loc) * pc.M + row0 + lane;
                #if SPEC_4 == 1
                static_cast<device half*>(out)[o] = half(clamp(total, -65504.0f, 65504.0f));
                #else
                static_cast<device float*>(out)[o] = total;
                #endif
            }
        }
    }
}

#elif SPEC_0 == 1
// KIND 1: Fused K-split `Gate + Up + SwiGLU -> F16` (`COLS = 32`, `8` SGs: `sg 0..3` = gate, `sg 4..7` = up).
// Compact `parts[8][8][32]` = 8 KB TG fold for 2x occupancy.
kernel void main0(
    device const uchar* gate_codes [[buffer(0)]],
    device const uchar* gate_params [[buffer(1)]],
    device const uchar* up_codes [[buffer(2)]],
    device const uchar* up_params [[buffer(3)]],
    device const half* x [[buffer(4)]],
    device half* out_f16 [[buffer(5)]],
    device const uchar* dummy6 [[buffer(6)]],
    device const uchar* dummy7 [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    (void)dummy6; (void)dummy7;
    constexpr uint STRIPS = HEIGHT / 8u;

    threadgroup half2 lut[FMT == 0u ? 256u : 1u];
    alignas(16) threadgroup Coef stage[8u][SCALED ? (HALVES * 32u) : 1u];
    threadgroup float parts[8u][8u][COLS];
    fill_lut(lut, tid, 256u);

    const uint tile = tgid.x * COLS;
    if (tile >= pc.M || pc.N == 0u) { return; }
    const uint row0 = min(tile, pc.M - COLS);
    const uint live = min(pc.N, HEIGHT);
    const uint blocks = pc.K >> 8u;
    const bool is_up = sg >= 4u;
    const uint part_id = sg & 3u;

    constexpr auto desc = matmul2d_descriptor(int(HEIGHT), int(COLS), 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto dummy_a = tensor(const_cast<device half*>(x), extents<int, 16, int(HEIGHT)>(), array<int, 2>{1, int(pc.K)});
    auto dummy_b = op.template get_right_input_cooperative_tensor<half, W, float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(dummy_a), decltype(dummy_b), float>();

    accumulate_ksplit<4u>(
        is_up ? up_codes : gate_codes,
        is_up ? up_params : gate_params,
        x, row0, pc.K, blocks, part_id, lane, lut, stage[sg], acc
    );

    const uint x0 = lane_x(lane), y0 = lane_y(lane);
    #pragma unroll
    for (uint st = 0u; st < STRIPS; ++st) {
        const uint r_base = st * 8u;
        const uint count = (live > r_base) ? min(live - r_base, 8u) : 0u;
        if (count == 0u) { break; }
        const uint fi = st >> 1u;
        const uint half_off = (st & 1u) * 4u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (y0 < count) {
            #pragma unroll
            for (uint c_hi = 0u; c_hi < 2u; ++c_hi) {
                const uint e0 = fi * 16u + c_hi * 8u + half_off;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    parts[sg][y0][x0 + c_hi * 16u + i] = acc[e0 + i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < count && lane >= tile - row0) {
            const float g = (parts[0][sg][lane] + parts[1][sg][lane]) + (parts[2][sg][lane] + parts[3][sg][lane]);
            const float u = (parts[4][sg][lane] + parts[5][sg][lane]) + (parts[6][sg][lane] + parts[7][sg][lane]);
            const float v = (g / (1.0f + exp(-g))) * u;
            out_f16[ulong(r_base + sg) * pc.M + row0 + lane] = half(clamp(v, -65504.0f, 65504.0f));
        }
    }
}

#elif SPEC_0 == 2
// KIND 2: Fused K-split `LM Head (proposal rows only) + Partitioned Top-16`.
// Compact `parts[SPLITS][8][32]` (4 KB for SPLITS=4) + `n_parts` up to 128 for peak occupancy.
kernel void main0(
    device const uchar* codes [[buffer(0)]],
    device const uchar* params [[buffer(1)]],
    device const half* x [[buffer(2)]],
    device float* part_vals [[buffer(3)]],
    device uint* part_ids [[buffer(4)]],
    device const uchar* dummy5 [[buffer(5)]],
    device const uchar* dummy6 [[buffer(6)]],
    device const uchar* dummy7 [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    (void)dummy5; (void)dummy6; (void)dummy7;
    constexpr uint STRIPS = HEIGHT / 8u;
    constexpr uint TOPK = 16u;

    threadgroup half2 lut[FMT == 0u ? 256u : 1u];
    alignas(16) threadgroup Coef stage[SPLITS][SCALED ? (HALVES * 32u) : 1u];
    threadgroup float parts[SPLITS][8u][COLS];
    threadgroup float top_v[HEIGHT][TOPK];
    threadgroup uint  top_i[HEIGHT][TOPK];
    threadgroup float top_min[HEIGHT];
    fill_lut(lut, tid, SPLITS * 32u);

    const uint part = tgid.x;
    const uint n_parts = pc.a3;
    const uint live = min(pc.N, HEIGHT);
    if (part >= n_parts || live == 0u) { return; }

    for (uint i = tid; i < live * TOPK; i += SPLITS * 32u) {
        top_v[i / TOPK][i % TOPK] = -3.4e38f;
        top_i[i / TOPK][i % TOPK] = 0xFFFFFFFFu;
    }
    if (tid < live) { top_min[tid] = -3.4e38f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_tiles = (pc.M + COLS - 1u) / COLS;
    const uint t_begin = (part * total_tiles) / n_parts;
    const uint t_end   = ((part + 1u) * total_tiles) / n_parts;
    const uint blocks = pc.K >> 8u;
    const uint x0 = lane_x(lane), y0 = lane_y(lane);

    constexpr auto desc = matmul2d_descriptor(int(HEIGHT), int(COLS), 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto dummy_a = tensor(const_cast<device half*>(x), extents<int, 16, int(HEIGHT)>(), array<int, 2>{1, int(pc.K)});
    auto dummy_b = op.template get_right_input_cooperative_tensor<half, W, float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(dummy_a), decltype(dummy_b), float>();

    for (uint ti = t_begin; ti < t_end; ++ti) {
        const uint raw_row0 = ti * COLS;
        const uint row0 = min(raw_row0, pc.M - COLS);
        const uint valid_start = raw_row0 - row0;
        accumulate_ksplit<SPLITS>(codes, params, x, row0, pc.K, blocks, sg, lane, lut, stage[sg], acc);

        #pragma unroll
        for (uint st = 0u; st < STRIPS; ++st) {
            const uint r_base = st * 8u;
            const uint count = (live > r_base) ? min(live - r_base, 8u) : 0u;
            if (count == 0u) { break; }
            const uint fi = st >> 1u;
            const uint half_off = (st & 1u) * 4u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (y0 < count) {
                #pragma unroll
                for (uint c_hi = 0u; c_hi < 2u; ++c_hi) {
                    const uint e0 = fi * 16u + c_hi * 8u + half_off;
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        parts[sg][y0][x0 + c_hi * 16u + i] = acc[e0 + i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r_loc = sg; r_loc < count; r_loc += SPLITS) {
                const uint g_row = r_base + r_loc;
                float val = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < SPLITS; ++s) { val += parts[s][r_loc][lane]; }
                const bool is_nan = (as_type<uint>(val) & 0x7FFFFFFFu) > 0x7F800000u;
                if (is_nan || lane < valid_start || row0 + lane >= pc.M) { val = -3.4e38f; }

                float thresh = top_min[g_row];
                if (!(simd_max(val) > thresh)) { continue; }

                float cur_v = (lane < TOPK) ? top_v[g_row][lane] : 3.4e38f;
                uint  cur_i = (lane < TOPK) ? top_i[g_row][lane] : 0u;
                float cand_v = val;
                const uint cand_i = row0 + lane;
                for (uint iter = 0u; iter < 32u; ++iter) {
                    const float mx = simd_max(cand_v);
                    if (!(mx > thresh)) { break; }
                    const uint best_l = simd_min((cand_v == mx) ? lane : 32u);
                    if (best_l >= 32u) { break; }
                    const uint best_id = simd_shuffle(cand_i, best_l);
                    const float mn = simd_min(cur_v);
                    const uint worst_id = simd_max((lane < TOPK && cur_v == mn) ? cur_i : 0u);
                    const uint min_l = simd_min((lane < TOPK && cur_v == mn && cur_i == worst_id) ? lane : 32u);
                    if (lane == min_l) {
                        cur_v = mx;
                        cur_i = best_id;
                    }
                    if (lane == best_l) { cand_v = -3.4e38f; }
                    thresh = simd_min(cur_v);
                }
                if (lane < TOPK) {
                    top_v[g_row][lane] = cur_v;
                    top_i[g_row][lane] = cur_i;
                }
                if (lane == 0u) { top_min[g_row] = thresh; }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < live * TOPK; i += SPLITS * 32u) {
        const uint g_row = i / TOPK;
        const uint k = i % TOPK;
        const uint out_off = (g_row * n_parts + part) * TOPK + k;
        part_vals[out_off] = top_v[g_row][k];
        part_ids[out_off]  = top_i[g_row][k];
    }
}

#elif SPEC_0 == 3
// KIND 3: Runtime lane-layout self-check probe for `matmul2d(HEIGHT, 32, 16)` on Apple10+.
kernel void main0(
    device const uchar* dummy0 [[buffer(0)]],
    device const uchar* dummy1 [[buffer(1)]],
    device const half* a_in [[buffer(2)]],
    device float* out [[buffer(3)]],
    device const uchar* dummy4 [[buffer(4)]],
    device const uchar* dummy5 [[buffer(5)]],
    device const uchar* dummy6 [[buffer(6)]],
    device const uchar* dummy7 [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)dummy0; (void)dummy1; (void)dummy4; (void)dummy5; (void)dummy6; (void)dummy7; (void)pc;
    constexpr auto desc = matmul2d_descriptor(int(HEIGHT), int(COLS), 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto a = tensor(const_cast<device half*>(a_in), extents<int, 16, int(HEIGHT)>(), array<int, 2>{1, 16});
    auto acc = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    #pragma unroll
    for (ushort e = 0; e < acc.get_capacity(); ++e) { acc[e] = 0.0f; }

    const uint x0 = lane_x(lane), y0 = lane_y(lane);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint col = y0 + 8u * j;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint k = x0 + i;
            b[4u * j + i] = half(1.0f + float(col) * 0.25f + float(k) * 0.125f);
        }
    }
    op.run(a, b, acc);

    constexpr uint STRIPS = HEIGHT / 8u;
    #pragma unroll
    for (uint st = 0u; st < STRIPS; ++st) {
        const uint fi = st >> 1u;
        const uint half_off = (st & 1u) * 4u;
        const uint r = st * 8u + y0;
        #pragma unroll
        for (uint c_hi = 0u; c_hi < 2u; ++c_hi) {
            const uint e0 = fi * 16u + c_hi * 8u + half_off;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                out[r * COLS + x0 + c_hi * 16u + i] = acc[e0 + i];
            }
        }
    }
}

#elif SPEC_0 == 4
// KIND 4: Pack proposal rows `[n_lanes, bs, H]` F16 (skipping row 0 of each lane) -> `[n_lanes * (bs-1), H]` F16.
kernel void main0(
    device const half4* src [[buffer(0)]],
    device half4* dst [[buffer(1)]],
    device const uchar* dummy2 [[buffer(2)]],
    device const uchar* dummy3 [[buffer(3)]],
    device const uchar* dummy4 [[buffer(4)]],
    device const uchar* dummy5 [[buffer(5)]],
    device const uchar* dummy6 [[buffer(6)]],
    device const uchar* dummy7 [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    (void)dummy2; (void)dummy3; (void)dummy4; (void)dummy5; (void)dummy6; (void)dummy7;
    const uint out_row = tgid.x;
    if (out_row >= pc.N) { return; }
    const uint lane_id = out_row / pc.a3;
    const uint step_id = out_row % pc.a3;
    const uint in_row = lane_id * pc.K + (step_id + 1u);
    const uint h4 = pc.M;
    device const half4* s = src + ulong(in_row) * h4;
    device half4* d = dst + ulong(out_row) * h4;
    for (uint i = tid; i < h4; i += 256u) {
        d[i] = s[i];
    }
}

#elif SPEC_0 == 6
// KIND 6: Split-K NAX `df2_attn_ring_split` (`M = 32` = `4` GQA heads x `8` rows, `N = 64`, `D = 128`, `execution_simdgroups<8>`).
// TG memory: `q_tg[32 * 128]` half (8 KB) + `score_storage[32 * 64]` float (8 KB) + metadata (0.4 KB) = 16.4 KB!
// Grid: `[nkv * (gqa / 4), splits, 1]`, 256 threads (8 simdgroups).
// `pc.M = nh`, `pc.N = nkv`, `pc.K = win`, `pc.a3 = bs(8)`, `pc.a4 = splits`, `pc.f0 = noncausal(0|1)`.
kernel void main0(
    device const float4* q_in [[buffer(0)]],
    device const half* k_ring [[buffer(1)]],
    device const half* v_ring [[buffer(2)]],
    device const half* noise [[buffer(3)]],
    device float* partials [[buffer(4)]],
    device const uint* frame [[buffer(5)]],
    device const uchar* dummy6 [[buffer(6)]],
    device const uchar* dummy7 [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    (void)dummy6; (void)dummy7;
    constexpr ushort M = 32u;
    constexpr ushort N = 64u;
    constexpr ushort D = 128u;
    constexpr ushort TileK = 64u;
    constexpr uint PARTIAL_STRIDE = uint(M) * (uint(D) + 2u);

    const uint nh = pc.M, nkv = pc.N, win = pc.K, bs = pc.a3, splits = pc.a4;
    const uint gqa = nh / nkv;
    const uint groups_per_kv = gqa / 4u;
    const uint total_groups = nkv * groups_per_kv;
    const uint qg = tgid.x;
    const uint split = tgid.y;
    if (qg >= total_groups || split >= splits) { return; }

    const uint kh = qg / groups_per_kv;
    const uint h0 = (qg % groups_per_kv) * 4u;
    const bool noncausal = (pc.f0 != 0.0f);
    const uint ctx_len = frame[0];
    const uint common_start = (ctx_len >= win - 1u) ? (ctx_len - (win - 1u)) : 0u;
    const uint old_count = ctx_len - common_start;
    const uint physical_start = common_start % win;
    const uint physical_end = physical_start + old_count;
    const uint wrapped = (physical_end > win) ? ((physical_end - win + N - 1u) / N) : 0u;
    const uint tail_end = (min(physical_end, win) + N - 1u) / N;
    const uint resume = max(physical_start / N, wrapped);
    const uint live_tiles = wrapped + tail_end - resume;

    device float* partial = partials + ulong(qg * splits + split) * PARTIAL_STRIDE;
    if (split >= live_tiles && split + 1u != splits) {
        if (tid < M) { partial[M * D + tid] = -INFINITY; }
        return;
    }

    alignas(16) threadgroup half  q_tg[M * D];            // 8 KB
    alignas(16) threadgroup float score_storage[M * N];   // 8 KB (also reused for half P[32*64] = 4 KB + noise V[16*128] = 4 KB!)
    threadgroup float row_max[M];
    threadgroup float row_sum[M];
    threadgroup float prev_scale[M];

    // Stage Q[32, 128] scaled by 1/sqrt(128): row `m = h_loc * 8 + r` (`h_loc in 0..3`, `r in 0..7`).
    const float qscale = rsqrt(float(D));
    threadgroup half4* q_tg4 = reinterpret_cast<threadgroup half4*>(q_tg);
    for (uint e = tid; e < (uint(M) * uint(D)) / 4u; e += 256u) {
        const uint m = e >> 5u;
        const uint d4 = e & 31u;
        const uint h_loc = m >> 3u;
        const uint r = m & 7u;
        const uint qh = kh * gqa + h0 + h_loc;
        q_tg4[e] = (r < bs) ? half4(q_in[(r * nh + qh) * 32u + d4] * qscale) : half4(0.0h);
    }
    if (tid < M) {
        row_max[tid] = -INFINITY;
        row_sum[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kv_stride = nkv * D;
    const uint kh_off = kh * D;
    auto qt = tensor(q_tg, dextents<int, 2>{D, M}, array<int, 2>{1, D});
    constexpr auto qk_desc = matmul2d_descriptor(M, N, TileK, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<8>> qk;
    auto q0 = qt.slice<TileK, M>(0, 0);

    threadgroup half* p_tg = reinterpret_cast<threadgroup half*>(score_storage);
    auto pt_h = tensor(p_tg, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    auto p0 = pt_h.slice<TileK, M>(0, 0);
    constexpr auto pv_desc = matmul2d_descriptor(M, D, TileK, false, false, false);
    matmul2d<pv_desc, execution_simdgroups<8>> pv;
    auto dummy_vt = tensor(const_cast<device half*>(v_ring) + kh_off, dextents<int, 2>{D, N}, array<int, 2>{1, int(kv_stride)});
    auto dummy_v0 = dummy_vt.slice<D, TileK>(0, 0);
    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(dummy_v0), float>();
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) { running[i] = 0.0f; }

    auto st_f = tensor(score_storage, dextents<int, 2>{N, M}, array<int, 2>{1, N});

    for (uint tile = split; tile < live_tiles; tile += splits) {
        const uint slot = (tile < wrapped ? tile : resume + tile - wrapped) * N;
        auto kt = tensor(const_cast<device half*>(k_ring) + ulong(slot) * kv_stride + kh_off,
                         dextents<int, 2>{D, N}, array<int, 2>{1, int(kv_stride)});
        auto k0 = kt.slice<TileK, N>(0, 0);
        auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        #pragma unroll
        for (ushort i = 0; i < scores.get_capacity(); ++i) { scores[i] = 0.0f; }
        #pragma unroll
        for (ushort chunk = 0; chunk < D / TileK; ++chunk) {
            auto qs = qt.slice<TileK, M>(chunk * TileK, 0);
            auto ks = kt.slice<TileK, N>(chunk * TileK, 0);
            auto ps = qk.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
            qk.run(qs, ks, ps);
            #pragma unroll
            for (ushort i = 0; i < scores.get_capacity(); ++i) { scores[i] += ps[i]; }
        }
        scores.store(st_f.slice<N, M>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Softmax over 32 rows x 64 cols (8 SGs x 4 batches = 32 rows; 2 cols per lane).
        // Read float scores into registers first, then write half probabilities to `p_tg` (aliased with `score_storage`).
        float reg_s[4][2];
        #pragma unroll
        for (ushort batch = 0; batch < 4; ++batch) {
            const uint m = batch * 8u + sg;
            const uint r = m & 7u;
            const uint q_pos = ctx_len + r;
            const uint row_start = (q_pos >= win - 1u) ? (q_pos - (win - 1u)) : 0u;
            const uint hidden_prefix = row_start - common_start;
            float tile_max = -INFINITY;
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const uint col = lane + i * 32u;
                const uint key = slot + col;
                const uint logical_key = (key >= physical_start) ? (key - physical_start) : (key + win - physical_start);
                const bool valid = (logical_key < old_count) && (logical_key >= hidden_prefix);
                const float sc = valid ? score_storage[m * N + col] : -INFINITY;
                reg_s[batch][i] = sc;
                tile_max = max(tile_max, sc);
            }
            tile_max = simd_max(tile_max);
            const float next_max = max(row_max[m], tile_max);
            const bool empty = (next_max == -INFINITY);
            const float scale = empty ? 1.0f : fast::exp(row_max[m] - next_max);
            float tile_sum = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const float p = empty ? 0.0f : fast::exp(reg_s[batch][i] - next_max);
                reg_s[batch][i] = p;
                tile_sum += p;
            }
            tile_sum = simd_sum(tile_sum);
            if (lane == 0u) {
                prev_scale[m] = scale;
                row_sum[m] = row_sum[m] * scale + tile_sum;
                row_max[m] = next_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (ushort batch = 0; batch < 4; ++batch) {
            const uint m = batch * 8u + sg;
            p_tg[m * N + lane] = half(reg_s[batch][0]);
            p_tg[m * N + lane + 32u] = half(reg_s[batch][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto vt = tensor(const_cast<device half*>(v_ring) + ulong(slot) * kv_stride + kh_off,
                         dextents<int, 2>{D, N}, array<int, 2>{1, int(kv_stride)});
        auto vs = vt.slice<D, TileK>(0, 0);
        auto part_out = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(vs), float>();
        pv.run(p0, vs, part_out);
        #pragma unroll
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            auto idx = running.get_multidimensional_index(i);
            running[i] = running[i] * prev_scale[idx[1]] + part_out[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Last split also attends the current `bs` (=8) noise K/V rows.
    if (split + 1u == splits) {
        constexpr ushort CN = 16u;
        // Layout inside `score_storage` (8192 bytes):
        //   [0 .. 32*16 half = 1024 B]: current P (half)
        //   [1024 .. 1024 + 16*128 half = 5120 B]: current K or V staged (half, 4096 B)
        //   [5120 .. 5120 + 32*16 float = 7168 B]: current scores (float, 2048 B)
        threadgroup half* cur_p = reinterpret_cast<threadgroup half*>(score_storage);
        threadgroup half* cur_kv = cur_p + M * CN;
        threadgroup float* cur_sc = reinterpret_cast<threadgroup float*>(cur_kv + CN * D);

        const uint noise_plane = bs * kv_stride;
        for (uint e = tid; e < uint(CN) * uint(D); e += 256u) {
            const uint tok = e / D;
            const uint d = e % D;
            cur_kv[e] = (tok < bs) ? noise[tok * kv_stride + kh_off + d] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cur_kt = tensor(cur_kv, dextents<int, 2>{D, CN}, array<int, 2>{1, D});
        constexpr auto cqk_desc = matmul2d_descriptor(M, CN, TileK, false, true, false);
        matmul2d<cqk_desc, execution_simdgroups<8>> cqk;
        auto ck0 = cur_kt.slice<TileK, CN>(0, 0);
        auto cscores = cqk.template get_destination_cooperative_tensor<decltype(q0), decltype(ck0), float>();
        #pragma unroll
        for (ushort i = 0; i < cscores.get_capacity(); ++i) { cscores[i] = 0.0f; }
        #pragma unroll
        for (ushort chunk = 0; chunk < D / TileK; ++chunk) {
            auto qs = qt.slice<TileK, M>(chunk * TileK, 0);
            auto ks = cur_kt.slice<TileK, CN>(chunk * TileK, 0);
            auto ps = cqk.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
            cqk.run(qs, ks, ps);
            #pragma unroll
            for (ushort i = 0; i < cscores.get_capacity(); ++i) { cscores[i] += ps[i]; }
        }
        auto cst = tensor(cur_sc, dextents<int, 2>{CN, M}, array<int, 2>{1, CN});
        cscores.store(cst.slice<CN, M>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (ushort batch = 0; batch < 4; ++batch) {
            const uint m = batch * 8u + sg;
            const uint r = m & 7u;
            const bool vis = (lane < bs) && (noncausal || lane <= r);
            const float sc = vis ? cur_sc[m * CN + lane] : -INFINITY;
            const float tile_max = simd_max(sc);
            const float next_max = max(row_max[m], tile_max);
            const float scale = (row_max[m] == -INFINITY) ? 0.0f : fast::exp(row_max[m] - next_max);
            const float prob = vis ? fast::exp(sc - next_max) : 0.0f;
            const float tile_sum = simd_sum(prob);
            if (lane == 0u) {
                prev_scale[m] = scale;
                row_sum[m] = row_sum[m] * scale + tile_sum;
                row_max[m] = next_max;
            }
            if (lane < CN) {
                cur_p[m * CN + lane] = half(prob);
            }
        }
        // Stage noise V into `cur_kv` in parallel before barrier!
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < uint(CN) * uint(D); e += 256u) {
            const uint tok = e / D;
            const uint d = e % D;
            cur_kv[e] = (tok < bs) ? noise[noise_plane + tok * kv_stride + kh_off + d] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cp_t = tensor(cur_p, dextents<int, 2>{CN, M}, array<int, 2>{1, CN});
        auto cv_t = tensor(cur_kv, dextents<int, 2>{D, CN}, array<int, 2>{1, D});
        auto cp0 = cp_t.slice<CN, M>(0, 0);
        auto cv0 = cv_t.slice<D, CN>(0, 0);
        constexpr auto cpv_desc = matmul2d_descriptor(M, D, CN, false, false, false);
        matmul2d<cpv_desc, execution_simdgroups<8>> cpv;
        auto cout = cpv.template get_destination_cooperative_tensor<decltype(cp0), decltype(cv0), float>();
        cpv.run(cp0, cv0, cout);
        #pragma unroll
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            auto idx = running.get_multidimensional_index(i);
            running[i] = running[i] * prev_scale[idx[1]] + cout[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto out_t = tensor(partial, dextents<int, 2>{D, M}, array<int, 2>{1, D});
    running.store(out_t.slice<D, M>(0, 0));
    if (tid < M) {
        partial[M * D + tid] = row_max[tid];
        partial[M * D + M + tid] = row_sum[tid];
    }
}

#elif SPEC_0 == 7
// KIND 7: Split-K `df2_attn_ring_reduce` for KIND 6 (`M = 32`, `D = 128`).
// Grid: `[nkv * (gqa / 4), 1, 1]`, 256 threads (each thread handles 16 dims of 1 row: `row = tid / 8`, `dim = (tid % 8) * 16`).
// `pc.M = nh`, `pc.N = nkv`, `pc.a3 = bs`, `pc.a4 = splits`.
kernel void main0(
    device const float* partials [[buffer(0)]],
    device half* out_f16 [[buffer(1)]],
    device const uchar* dummy2 [[buffer(2)]],
    device const uchar* dummy3 [[buffer(3)]],
    device const uchar* dummy4 [[buffer(4)]],
    device const uchar* dummy5 [[buffer(5)]],
    device const uchar* dummy6 [[buffer(6)]],
    device const uchar* dummy7 [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    (void)dummy2; (void)dummy3; (void)dummy4; (void)dummy5; (void)dummy6; (void)dummy7;
    constexpr uint M = 32u;
    constexpr uint D = 128u;
    constexpr uint PARTIAL_STRIDE = M * (D + 2u);
    constexpr uint CHUNK = 16u;

    const uint nh = pc.M, nkv = pc.N, bs = pc.a3, splits = pc.a4;
    const uint gqa = nh / nkv;
    const uint groups_per_kv = gqa / 4u;
    const uint qg = tgid.x;
    const uint kh = qg / groups_per_kv;
    const uint h0 = (qg % groups_per_kv) * 4u;

    const uint m = tid >> 3u; // 0..31
    const uint dim = (tid & 7u) * CHUNK;
    const uint h_loc = m >> 3u;
    const uint r = m & 7u;
    if (r >= bs) { return; }

    device const float* base = partials + ulong(qg * splits) * PARTIAL_STRIDE;
    float peak = -INFINITY;
    for (uint s = 0u; s < splits; ++s) {
        peak = max(peak, base[s * PARTIAL_STRIDE + M * D + m]);
    }
    float total = 0.0f;
    float acc[CHUNK];
    #pragma unroll
    for (uint i = 0u; i < CHUNK; ++i) { acc[i] = 0.0f; }
    for (uint s = 0u; s < splits; ++s) {
        device const float* p = base + s * PARTIAL_STRIDE;
        const float smax = p[M * D + m];
        if (smax == -INFINITY) { continue; }
        const float sc = fast::exp(smax - peak);
        total += sc * p[M * D + M + m];
        #pragma unroll
        for (uint i = 0u; i < CHUNK; ++i) {
            acc[i] = fma(sc, p[m * D + dim + i], acc[i]);
        }
    }
    const float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
    const uint qh = kh * gqa + h0 + h_loc;
    device half* dst = out_f16 + ulong(r * nh + qh) * D + dim;
    #pragma unroll
    for (uint i = 0u; i < CHUNK; ++i) {
        dst[i] = half(acc[i] * inv);
    }
}

#elif SPEC_0 == 8
// KIND 8: Vectorized multi-lane `df2_conv` (`kern = 2`, `gsz = 16`, `H % 4 == 0`).
// - `OUT_MODE == 0` (`side = 0`, conv_in): grid `[n_lanes * bs * 4, 1, 1]`, 128 threads (each TG handles H/4 channels).
// - `OUT_MODE == 1` (`side = 1`, conv_out + residual + RMSNorm): grid `[n_lanes * bs, 1, 1]`, 256 threads, `float4` vectorized.
// `pc.M = H`, `pc.N = n_lanes * bs`, `pc.K = bs`, `pc.a3 = gsz(16)`, `pc.f0 = eps`.
kernel void main0(
    device const uchar* x_raw [[buffer(0)]],
    device const float4* conv_base [[buffer(1)]],
    device const float* dyn_k [[buffer(2)]],
    device float4* res_f4 [[buffer(3)]],
    device const float4* norm_w [[buffer(4)]],
    device half4* out_h4 [[buffer(5)]],
    device const uchar* dummy6 [[buffer(6)]],
    device const uchar* dummy7 [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    (void)dummy6; (void)dummy7;
    const uint h = pc.M;
    const uint h4 = h >> 2u;
    const uint bs = pc.K;
    const uint gsz4 = pc.a3 >> 2u; // 4
    const uint ng = h / pc.a3;
    const uint dyn_stride = 4u * ng; // 2 * kern(2) * ng

    #if SPEC_4 == 0
    const uint g_tok = tgid.x;
    if (g_tok >= pc.N) { return; }
    const uint tok_in_lane = g_tok % bs;
    device const half4* x_h4 = reinterpret_cast<device const half4*>(x_raw);
    device const float* dyn_t = dyn_k + ulong(g_tok) * dyn_stride;
    for (uint c4 = tid; c4 < h4; c4 += 256u) {
        const uint grp = c4 / gsz4;
        const float4 b0 = conv_base[c4] + dyn_t[grp];
        float4 acc = float4(x_h4[ulong(g_tok) * h4 + c4]) * b0;
        if (tok_in_lane > 0u) {
            const float4 b1 = conv_base[h4 + c4] + dyn_t[ng + grp];
            acc = fma(float4(x_h4[ulong(g_tok - 1u) * h4 + c4]), b1, acc);
        }
        out_h4[ulong(g_tok) * h4 + c4] = half4(acc);
    }
    #else
    threadgroup float sm[8];
    const uint g_tok = tgid.x;
    if (g_tok >= pc.N) { return; }
    const uint tok_in_lane = g_tok % bs;
    device const float4* x_f4 = reinterpret_cast<device const float4*>(x_raw);
    device const float4* base_side = conv_base + 2u * h4;
    device const float* dyn_t = dyn_k + ulong(g_tok) * dyn_stride + 2u * ng;
    float ss = 0.0f;
    for (uint c4 = tid; c4 < h4; c4 += 256u) {
        const uint grp = c4 / gsz4;
        const float4 b0 = base_side[c4] + dyn_t[grp];
        float4 acc = x_f4[ulong(g_tok) * h4 + c4] * b0;
        if (tok_in_lane > 0u) {
            const float4 b1 = base_side[h4 + c4] + dyn_t[ng + grp];
            acc = fma(x_f4[ulong(g_tok - 1u) * h4 + c4], b1, acc);
        }
        acc += res_f4[ulong(g_tok) * h4 + c4];
        res_f4[ulong(g_tok) * h4 + c4] = acc;
        ss = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, ss))));
    }
    ss = simd_sum(ss);
    if (lane == 0u) { sm[sg] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((sm[0] + sm[1]) + (sm[2] + sm[3])) + ((sm[4] + sm[5]) + (sm[6] + sm[7]));
    const float rrms = rsqrt(tot / float(h) + pc.f0);
    for (uint c4 = tid; c4 < h4; c4 += 256u) {
        out_h4[ulong(g_tok) * h4 + c4] = half4(res_f4[ulong(g_tok) * h4 + c4] * rrms * norm_w[c4]);
    }
    #endif
}
#endif
