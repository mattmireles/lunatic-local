// LMTL_SLOTS: 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14
// LMTL_PUSH: 30
// Chained MoE `gate + up + SwiGLU -> Q8_0 -> down` in a single indirect dispatch on Apple10+ (M5+, Metal 4).
// Eliminates the 40 inter-dispatch `gate_up -> down` barriers per verify pass and keeps each expert's Q8_0
// intermediate (`exp_q8` / `exp_sa`) hot in L2 cache while its `down` tiles consume it immediately.
//
// Deadlock-free per-expert polling/fallback handshake (`kReady` / `kGivenUp` with bounded `polls`) adapted from
// Splash 1.9.2 (`runtime/metal/kernels/shared/moe_gguf.metal:447`, commit 9b9c018, Apache-2.0).
// Matmul lane layout and GGUF INT8 NAX decoding follow `qwen4_verify_nax.metal` (adapted from Splash 1.9.1,
// Apache-2.0, and ggml, MIT). See NOTICE.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constexpr constant uint FMT_GU    = SPEC_0; // Q4_MOE_* (0=IQ4_XS, 1=Q4_K, 2=Q5_K, 4=Q6_K, 5=Q8_0)
constexpr constant uint FMT_DN    = SPEC_1; // Q4_MOE_* (0=IQ4_XS, 1=Q4_K, 2=Q5_K, 4=Q6_K, 5=Q8_0)
constexpr constant uint M         = SPEC_2; // tokens: 1..32
constexpr constant uint DN_SPLITS = SPEC_3; // 1 (4 SGs x 32 = 128 rows/TG, D=E/128) or 2 (2 sides x 2 splits = 64 rows/TG, D=E/64)

constexpr constant uint COLS   = 32u;
constexpr constant uint TILE   = 16u;
constexpr constant uint TILE_H = (M > 8u) ? 2u : 1u;

constant char IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline uint lane_k(uint lane)   { return ((lane >> 3u) & 1u) * 8u + (lane & 1u) * 4u; }
inline uint lane_row(uint lane) { return ((lane >> 4u) & 1u) * 4u + ((lane >> 1u) & 3u); }

constexpr uint cb_of(uint fmt) {
    return (fmt == 0u || fmt == 1u) ? 128u : ((fmt == 2u) ? 160u : ((fmt == 4u) ? 192u : 256u));
}
constexpr uint pb_of(uint fmt) {
    return (fmt == 0u) ? 8u : ((fmt == 4u) ? 18u : 16u);
}

template <uint FMT>
inline void unpack_stage_blk(device const uchar* p, threadgroup float (&st)[2][8][32], uint lane) {
    if constexpr (FMT == 0u) {
        const uint2 v = *reinterpret_cast<device const uint2*>(p);
        const float d = float(as_type<half2>(v.x).x);
        #pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            const uint ls = ((v.y >> (4u * ib)) & 0xFu) | (((v.x >> (16u + 2u * ib)) & 3u) << 4u);
            st[0][ib][lane] = d * float(int(ls) - 32);
        }
    } else if constexpr (FMT == 1u || FMT == 2u) {
        const uint4 v = *reinterpret_cast<device const uint4*>(p);
        const float2 dm = float2(as_type<half2>(v.x));
        #pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            uint sc, mn;
            if (ib < 4u) {
                sc = (v.y >> (8u * ib)) & 63u;
                mn = (v.z >> (8u * ib)) & 63u;
            } else {
                const uint i = 8u * (ib - 4u);
                sc = ((v.w >> i) & 0xFu) | (((v.y >> i) >> 2u) & 0x30u);
                mn = ((v.w >> (i + 4u)) & 0xFu) | (((v.z >> i) >> 2u) & 0x30u);
            }
            st[0][ib][lane] = dm.x * float(sc);
            st[1][ib][lane] = -dm.y * float(mn);
        }
    } else if constexpr (FMT == 4u) {
        const float d = float(*reinterpret_cast<device const half*>(p + 16u));
        device const char* sc = reinterpret_cast<device const char*>(p);
        #pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            st[0][ib][lane] = d * float(sc[2u * ib]);
            st[1][ib][lane] = d * float(sc[2u * ib + 1u]);
        }
    } else {
        device const half* hp = reinterpret_cast<device const half*>(p);
        #pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            st[0][ib][lane] = float(hp[ib]);
        }
    }
}

template <uint FMT, uint TH, class XPtr, class SaPtr, class Op, class CTa, class CTw, class CTs>
__attribute__((always_inline)) inline void moe_ib_step(
    thread Op& op, thread CTa& a, thread CTw& w, thread CTs& sums,
    thread const char4 (&lo)[4], thread const char4 (&hi)[4],
    XPtr x, SaPtr x_sa,
    thread const uint (&xrow)[TH], uint flive, uint y, uint k0, uint k4, uint k32, uint b, uint ib,
    threadgroup const float (&st)[2][8][32], thread float4 (&acc)[TH][2]
) {
    char4 x0[TH], x1[TH];
    float s[TH];
    #pragma unroll
    for (uint h = 0u; h < TH; ++h) {
        x0[h] = char4(0);
        x1[h] = char4(0);
        s[h] = 0.0f;
        if (y + 8u * h < flive) {
            auto q = x + ulong(xrow[h]) * k4 + k0 / 4u + (b * 8u + ib) * 8u;
            x0[h] = q[0];
            x1[h] = q[4];
            s[h] = x_sa[ulong(xrow[h]) * k32 + b * 8u + ib];
        }
    }
    if constexpr (FMT == 4u) {
        #pragma unroll
        for (uint t = 0u; t < 2u; ++t) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                #pragma unroll
                for (uint h = 0u; h < TH; ++h) { a[4u * h + i] = t == 0u ? x0[h][i] : x1[h][i]; }
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { w[4u * j + i] = t == 0u ? lo[j][i] : hi[j][i]; }
            }
            op.run(a, w, sums);
            #pragma unroll
            for (uint c = 0u; c < 2u; ++c) {
                const float4 scale = *reinterpret_cast<threadgroup const float4*>(st[t][ib] + 16u * c + k0);
                #pragma unroll
                for (uint h = 0u; h < TH; ++h) {
                    const uint e = 8u * c + 4u * h;
                    acc[h][c] = fma(float4(sums[e], sums[e + 1u], sums[e + 2u], sums[e + 3u]), scale * s[h], acc[h][c]);
                }
            }
        }
    } else {
        constexpr bool OFFSETS = (FMT == 1u || FMT == 2u);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            #pragma unroll
            for (uint h = 0u; h < TH; ++h) {
                a[4u * h + i] = x0[h][i];
                a[8u + 4u * h + i] = x1[h][i];
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                w[4u * j + i] = lo[j][i];
                w[16u + 4u * j + i] = hi[j][i];
            }
        }
        op.run(a, w, sums);
        #pragma unroll
        for (uint h = 0u; h < TH; ++h) {
            float total = 0.0f;
            if constexpr (OFFSETS) {
                const int4 s4 = int4(x0[h]) + int4(x1[h]);
                int sx = (s4.x + s4.y) + (s4.z + s4.w);
                sx += simd_shuffle_xor(sx, 1u);
                sx += simd_shuffle_xor(sx, 8u);
                total = float(sx);
            }
            #pragma unroll
            for (uint c = 0u; c < 2u; ++c) {
                const uint e = 8u * c + 4u * h;
                float4 v = float4(sums[e], sums[e + 1u], sums[e + 2u], sums[e + 3u]) * *reinterpret_cast<threadgroup const float4*>(st[0][ib] + 16u * c + k0);
                if constexpr (OFFSETS) { v = fma(*reinterpret_cast<threadgroup const float4*>(st[1][ib] + 16u * c + k0), float4(total), v); }
                acc[h][c] = fma(v, float4(s[h]), acc[h][c]);
            }
        }
    }
}

template <uint FMT, uint TH, uint K_SPLITS, class XPtr, class SaPtr>
inline void moe_k_loop(
    device const uchar* cp, device const uchar* pp, ulong c8, uint nb, uint part,
    XPtr x, SaPtr x_sa,
    thread const uint (&xrow)[TH], uint flive, uint lane, uint y, uint k0, uint k4, uint k32,
    threadgroup const char2* lut, threadgroup float (&st)[2][8][32],
    thread float4 (&acc)[TH][2]
) {
    constexpr uint DEPTH = (FMT == 4u) ? 16u : 32u;
    constexpr uint CB = cb_of(FMT);
    constexpr uint PB = pb_of(FMT);
    constexpr auto desc = matmul2d_descriptor(int(TILE), int(COLS), int(DEPTH), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto w = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto sums = op.template get_destination_cooperative_tensor<decltype(a), decltype(w), int32_t>();
    #pragma unroll
    for (ushort e = 0; e < DEPTH / 2u; ++e) { a[e] = int8_t(0); }
    #pragma unroll
    for (uint h = 0u; h < TH; ++h) { acc[h][0] = 0.0f; acc[h][1] = 0.0f; }

    const uint c_off = k0 / 4u;
    #pragma clang loop unroll(disable)
    for (uint b = part; b < nb; b += K_SPLITS) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        unpack_stage_blk<FMT>(pp + b * PB, st, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(disable)
        for (uint ib = 0u; ib < 8u; ++ib) {
            char4 lo[4], hi[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                device const uchar* base = cp + j * c8 + b * CB;
                if constexpr (FMT == 0u) {
                    const uint v = *reinterpret_cast<device const uint*>(base + ib * 16u + c_off * 4u);
                    uint a_ = v & 0x0F0F0F0Fu, b_ = (v >> 4u) & 0x0F0F0F0Fu;
                    a_ |= a_ >> 4u;
                    b_ |= b_ >> 4u;
                    lo[j] = char4(lut[a_ & 0xFFu], lut[(a_ >> 16u) & 0xFFu]);
                    hi[j] = char4(lut[b_ & 0xFFu], lut[(b_ >> 16u) & 0xFFu]);
                } else if constexpr (FMT == 1u) {
                    const uint sh = (ib & 1u) * 4u;
                    device const uint* q = reinterpret_cast<device const uint*>(base + (ib >> 1u) * 32u + c_off * 4u);
                    const uint2 v = (uint2(q[0], q[4]) >> sh) & 0x0F0F0F0Fu;
                    lo[j] = as_type<char4>(v.x);
                    hi[j] = as_type<char4>(v.y);
                } else if constexpr (FMT == 2u) {
                    const uint sh = (ib & 1u) * 4u;
                    device const uint* h = reinterpret_cast<device const uint*>(base + c_off * 4u);
                    device const uint* q = reinterpret_cast<device const uint*>(base + 32u + (ib >> 1u) * 32u + c_off * 4u);
                    const uint2 v = ((uint2(q[0], q[4]) >> sh) & 0x0F0F0F0Fu) | (((uint2(h[0], h[4]) >> ib) & 0x01010101u) << 4u);
                    lo[j] = as_type<char4>(v.x);
                    hi[j] = as_type<char4>(v.y);
                } else if constexpr (FMT == 4u) {
                    const uint r = ib & 3u, part6 = ib >> 2u;
                    device const uint* q = reinterpret_cast<device const uint*>(base + part6 * 64u + (r & 1u) * 32u + c_off * 4u);
                    device const uint* h = reinterpret_cast<device const uint*>(base + 128u + part6 * 32u + c_off * 4u);
                    const uint2 v = ((uint2(q[0], q[4]) >> ((r >> 1u) * 4u)) & 0x0F0F0F0Fu) | (((uint2(h[0], h[4]) >> (2u * r)) & 0x03030303u) << 4u);
                    lo[j] = as_type<char4>(v.x) - char4(32);
                    hi[j] = as_type<char4>(v.y) - char4(32);
                } else {
                    device const char4* q = reinterpret_cast<device const char4*>(base + ib * 32u + c_off * 4u);
                    lo[j] = q[0];
                    hi[j] = q[4];
                }
            }
            moe_ib_step<FMT, TH>(op, a, w, sums, lo, hi, x, x_sa, xrow, flive, y, k0, k4, k32, b, ib, st, acc);
        }
    }
}

struct Pc {
    uint n_ff;
    uint e;
    uint k_exp;
    uint polls;
};

constexpr constant uint kChainedReady   = 1u;
constexpr constant uint kChainedGivenUp = 2u;
constexpr constant uint kMaxDownTiles   = 64u;

kernel void main0(
    device const uchar* g_codes [[buffer(0)]],
    device const uchar* g_params [[buffer(1)]],
    device const uchar* u_codes [[buffer(2)]],
    device const uchar* u_params [[buffer(3)]],
    device const uchar* d_codes [[buffer(4)]],
    device const uchar* d_params [[buffer(5)]],
    device const char4* x_q8 [[buffer(6)]],
    device const float* x_sa [[buffer(7)]],
    device const uint* sslots [[buffer(8)]],
    device const uint* ttab [[buffer(9)]],
    device const float* rw_buf [[buffer(10)]],
    device coherent(device) char4* exp_q8 [[buffer(11)]],
    device coherent(device) float* exp_sa [[buffer(12)]],
    device float4* exp_down [[buffer(13)]],
    device atomic_uint* grids [[buffer(14)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint live_experts = ttab[0];
    if (live_experts == 0u) { return; }

    const uint G = pc.n_ff / COLS;
    const uint D = (DN_SPLITS == 1u) ? (pc.e / (4u * COLS)) : (pc.e / (2u * COLS));
    const uint stride_w = 1u + D;
    const uint i = tgid.x;
    if (i >= (G + D) * live_experts) { return; }

    alignas(16) threadgroup float stage[4][2][8][32];
    threadgroup float4 (*sums_of)[64][2] = reinterpret_cast<threadgroup float4 (*)[64][2]>(stage);
    threadgroup char2 lut[(FMT_GU == 0u || FMT_DN == 0u) ? 256 : 1];
    threadgroup uint arrival[1];
    threadgroup uint marks[kMaxDownTiles];

    if constexpr (FMT_GU == 0u || FMT_DN == 0u) {
        for (uint idx = tid; idx < 256u; idx += 128u) {
            lut[idx] = char2(IQ4NL[idx & 15u], IQ4NL[idx >> 4u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint y_lane = lane_row(lane);
    const uint k0 = lane_k(lane);
    device atomic_uint* counters = grids + 16u;

    auto run_down_tile = [&](uint dx, uint exp_idx) {
        const uint eid = ttab[1u + exp_idx * 3u];
        const uint start = ttab[2u + exp_idx * 3u];
        const uint cnt = ttab[3u + exp_idx * 3u];
        if (cnt == 0u) { return; }
        const uint nb_dn = pc.n_ff / 256u;
        const uint k4_dn = pc.n_ff / 4u;
        const uint k32_dn = pc.n_ff / 32u;
        constexpr uint CB_DN = cb_of(FMT_DN);
        constexpr uint PB_DN = pb_of(FMT_DN);
        const ulong c8_dn = ulong(8u * nb_dn) * CB_DN;

        const uint row0 = (DN_SPLITS == 1u)
            ? ((dx * 4u + sg) * COLS)
            : ((dx * 2u + (sg % 2u)) * COLS);
        const uint part = (DN_SPLITS == 1u) ? 0u : (sg / 2u);
        device const uchar* cp = d_codes + ulong(eid * pc.e + row0 + y_lane) * nb_dn * CB_DN;
        device const uchar* pp = d_params + ulong(eid * pc.e + row0 + lane) * nb_dn * PB_DN;

        for (uint frag0 = 0u; frag0 < cnt; frag0 += 16u) {
            if (frag0 > 0u) { threadgroup_barrier(mem_flags::mem_threadgroup); }
            const uint flive = min(16u, cnt - frag0);
            float4 acc[TILE_H][2];
            if (TILE_H == 1u || flive <= 8u) {
                uint xrow1[1];
                xrow1[0] = (y_lane < flive) ? (start + frag0 + y_lane) : 0u;
                float4 acc1[1][2];
                moe_k_loop<FMT_DN, 1u, DN_SPLITS>(
                    cp, pp, c8_dn, nb_dn, part, exp_q8, exp_sa, xrow1, flive,
                    lane, y_lane, k0, k4_dn, k32_dn, lut, stage[sg], acc1
                );
                acc[0][0] = acc1[0][0];
                acc[0][1] = acc1[0][1];
                if constexpr (TILE_H > 1u) { acc[1][0] = 0.0f; acc[1][1] = 0.0f; }
            } else {
#if SPEC_2 > 8
                uint xrow2[2];
                #pragma unroll
                for (uint h = 0u; h < 2u; ++h) {
                    xrow2[h] = (y_lane + 8u * h < flive) ? (start + frag0 + y_lane + 8u * h) : 0u;
                }
                moe_k_loop<FMT_DN, 2u, DN_SPLITS>(
                    cp, pp, c8_dn, nb_dn, part, exp_q8, exp_sa, xrow2, flive,
                    lane, y_lane, k0, k4_dn, k32_dn, lut, stage[sg], acc
                );
#endif
            }
            if constexpr (DN_SPLITS > 1u) {
                const uint side = sg % 2u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint h = 0u; h < TILE_H; ++h) {
                    if (h > 0u && flive <= 8u) { continue; }
                    sums_of[sg][32u * h + lane][0] = acc[h][0];
                    sums_of[sg][32u * h + lane][1] = acc[h][1];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (part == 0u) {
                    #pragma unroll
                    for (uint h = 0u; h < TILE_H; ++h) {
                        if (h > 0u && flive <= 8u) { continue; }
                        acc[h][0] += sums_of[2u + side][32u * h + lane][0];
                        acc[h][1] += sums_of[2u + side][32u * h + lane][1];
                    }
                }
            }
            if (part == 0u) {
                #pragma unroll
                for (uint h = 0u; h < TILE_H; ++h) {
                    if (y_lane + 8u * h >= flive) { continue; }
                    const uint slot = sslots[start + frag0 + y_lane + 8u * h];
                    const float rw = rw_buf[slot];
                    device float4* out = exp_down + (slot * pc.e + row0 + k0) / 4u;
                    out[0] = acc[h][0] * rw;
                    out[4] = acc[h][1] * rw;
                }
            }
        }
    };

    if (i < G * live_experts) {
        // Gate + Up tile `gx = i % G`, expert `exp_idx = i / G` (SPLITS = 2 -> 4 SGs).
        const uint exp_idx = i / G;
        const uint gx = i % G;
        const uint eid = ttab[1u + exp_idx * 3u];
        const uint start = ttab[2u + exp_idx * 3u];
        const uint cnt = ttab[3u + exp_idx * 3u];
        const uint side = sg % 2u;
        const uint part = sg / 2u;
        const uint row0 = gx * COLS;

        if (cnt > 0u) {
            const uint nb_gu = pc.e / 256u;
            const uint k4_gu = pc.e / 4u;
            const uint k32_gu = pc.e / 32u;
            constexpr uint CB_GU = cb_of(FMT_GU);
            constexpr uint PB_GU = pb_of(FMT_GU);
            const ulong c8_gu = ulong(8u * nb_gu) * CB_GU;
            device const uchar* cp = ((side == 0u) ? g_codes : u_codes) + ulong(eid * pc.n_ff + row0 + y_lane) * nb_gu * CB_GU;
            device const uchar* pp = ((side == 0u) ? g_params : u_params) + ulong(eid * pc.n_ff + row0 + lane) * nb_gu * PB_GU;

            for (uint frag0 = 0u; frag0 < cnt; frag0 += 16u) {
                if (frag0 > 0u) { threadgroup_barrier(mem_flags::mem_threadgroup); }
                const uint flive = min(16u, cnt - frag0);
                float4 acc[TILE_H][2];
                if (TILE_H == 1u || flive <= 8u) {
                    uint xrow1[1];
                    xrow1[0] = (y_lane < flive) ? (sslots[start + frag0 + y_lane] / pc.k_exp) : 0u;
                    float4 acc1[1][2];
                    moe_k_loop<FMT_GU, 1u, 2u>(
                        cp, pp, c8_gu, nb_gu, part, x_q8, x_sa, xrow1, flive,
                        lane, y_lane, k0, k4_gu, k32_gu, lut, stage[sg], acc1
                    );
                    acc[0][0] = acc1[0][0];
                    acc[0][1] = acc1[0][1];
                    if constexpr (TILE_H > 1u) { acc[1][0] = 0.0f; acc[1][1] = 0.0f; }
                } else {
#if SPEC_2 > 8
                    uint xrow2[2];
                    #pragma unroll
                    for (uint h = 0u; h < 2u; ++h) {
                        xrow2[h] = (y_lane + 8u * h < flive) ? (sslots[start + frag0 + y_lane + 8u * h] / pc.k_exp) : 0u;
                    }
                    moe_k_loop<FMT_GU, 2u, 2u>(
                        cp, pp, c8_gu, nb_gu, part, x_q8, x_sa, xrow2, flive,
                        lane, y_lane, k0, k4_gu, k32_gu, lut, stage[sg], acc
                    );
#endif
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint h = 0u; h < TILE_H; ++h) {
                    if (h > 0u && flive <= 8u) { continue; }
                    sums_of[sg][32u * h + lane][0] = acc[h][0];
                    sums_of[sg][32u * h + lane][1] = acc[h][1];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (part == 0u && side == 1u) {
                    #pragma unroll
                    for (uint h = 0u; h < TILE_H; ++h) {
                        if (y_lane + 8u * h >= flive) { continue; }
                        const uint place = start + frag0 + y_lane + 8u * h;
                        float4 v[2];
                        #pragma unroll
                        for (uint c = 0u; c < 2u; ++c) {
                            const float4 g = sums_of[0][32u * h + lane][c] + sums_of[2][32u * h + lane][c];
                            const float4 u = acc[h][c] + sums_of[3][32u * h + lane][c];
                            v[c] = g / (1.0f + exp(-g)) * u;
                        }
                        const float4 m4 = max(fabs(v[0]), fabs(v[1]));
                        float amax = max(max(m4.x, m4.y), max(m4.z, m4.w));
                        amax = max(amax, simd_shuffle_xor(amax, 1u));
                        amax = max(amax, simd_shuffle_xor(amax, 8u));
                        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        auto out = exp_q8 + (place * pc.n_ff + row0 + k0) / 4u;
                        out[0] = char4(clamp(int4(rint(v[0] * inv)), -127, 127));
                        out[4] = char4(clamp(int4(rint(v[1] * inv)), -127, 127));
                        if (k0 == 0u) { exp_sa[(place * pc.n_ff + row0) / 32u] = amax * (1.0f / 127.0f); }
                    }
                }
            }
        }

        // Publish this TG's `exp_q8` / `exp_sa` writes to device scope before signaling arrival.
        // Fence BEFORE the device-scope threadgroup barrier so SG 1's stores are visible to
        // SG 0 (`tid == 0`) before `tid == 0` publishes arrival to peer TGs.
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        device atomic_uint* tile = counters + exp_idx * stride_w;
        if (tid == 0u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            arrival[0] = (atomic_fetch_add_explicit(tile, 1u, memory_order_relaxed) + 1u == G) ? 1u : 0u;
            if (arrival[0]) {
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (!arrival[0]) { return; }

        // Last gate+up TG for `exp_idx`: observe all peer writes, mark D down slots ready,
        // and execute any down tiles that already timed out and gave up.
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        if (tid < D) {
            marks[tid] = atomic_exchange_explicit(tile + 1u + tid, kChainedReady, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint dx = 0u; dx < D; ++dx) {
            if (marks[dx] == kChainedGivenUp) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                run_down_tile(dx, exp_idx);
            }
        }
        return;
    }

    // Down tile `dx = j % D`, expert `exp_idx = j / D`.
    const uint j = i - G * live_experts;
    const uint exp_idx = j / D;
    const uint dx = j % D;
    device atomic_uint* mark = counters + exp_idx * stride_w + 1u + dx;
    if (tid == 0u) {
        bool ready = false;
        for (uint poll = 0u; poll < pc.polls && !ready; ++poll) {
            ready = (atomic_load_explicit(mark, memory_order_relaxed) == kChainedReady);
        }
        arrival[0] = (ready || atomic_exchange_explicit(mark, kChainedGivenUp, memory_order_relaxed) == kChainedReady) ? 1u : 0u;
        if (arrival[0]) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!arrival[0]) { return; }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    run_down_tile(dx, exp_idx);
}
