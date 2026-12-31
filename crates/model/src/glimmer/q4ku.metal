// Apple10+ NAX INT8 (int8 x int8 -> int32) kernels for uniform Q4_K (q4ku) weights.
// Cooperative-tensor lane layout (MatmulLaneQuads) and tiled 64-row q4ku packing adapted
// from Splash 1.9.3 (Apache-2.0; see NOTICE).
#include <metal_stdlib>
#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define Q4KU_HAS_MPP 1
#else
#define Q4KU_HAS_MPP 0
#endif

using namespace metal;

struct Q4kuFrame { uint pos, n, flags, n_segs; };
struct Q4kuParams {
    uint k, m, x_off, n_fixed;
    uint storage_rows, m_src;
    float scale, cap;
};

#ifndef Q4KU_OP
#define Q4KU_OP 0
#endif
#ifndef Q4KU_EP
#define Q4KU_EP 0
#endif
#ifndef Q4KU_FRAGS
#define Q4KU_FRAGS 1
#endif
#ifndef Q4KU_SPLITS
#define Q4KU_SPLITS 8
#endif
#ifndef Q4KU_SPLIT_QKV
#define Q4KU_SPLIT_QKV 0
#endif

// ============================================================================
// OP 0: GPU repack from raw GGUF Q4_K stripe -> tiled q4ku (nibbles + half2 meta)
// Verifies strict subgroup scale/min uniformity across every 256-element block.
// Grid: (k / 256, stripe_rows), 32 threads/TG (1 block_q4_K per thread? No: 1 TG = 1 row x 32 blocks?
// Keep simple & coalesced: 1 thread per (block256, row) -> grid (nb.div_ceil(32), stripe_rows), 32 threads).
// ============================================================================
#if Q4KU_OP == 0
kernel void main0(device const uchar *raw [[buffer(0)]],
                  device uchar *dst [[buffer(1)]],
                  device atomic_uint *non_uniform [[buffer(2)]],
                  constant Q4kuParams &p [[buffer(3)]],
                  uint2 gid [[thread_position_in_grid]]) {
    uint nb = p.k >> 8u;
    uint b = gid.x;
    uint local_row = gid.y;
    if (b >= nb || local_row >= p.n_fixed) return;
    uint row = p.x_off + local_row;
    uint m_total = p.m;
    device const uchar *blk = raw + (ulong(local_row) * ulong(nb) + ulong(b)) * 144u;

    uint sc0 = blk[4] & 63u;
    uint mn0 = blk[8] & 63u;
    bool ok = true;
    #pragma unroll
    for (uint j = 1u; j < 4u; ++j) {
        if ((blk[4u + j] & 63u) != sc0 || (blk[8u + j] & 63u) != mn0) ok = false;
    }
    #pragma unroll
    for (uint j = 4u; j < 8u; ++j) {
        uint s = (blk[8u + j] & 15u) | ((blk[j] >> 6u) << 4u);
        uint m = (blk[8u + j] >> 4u) | ((blk[4u + j] >> 6u) << 4u);
        if (s != sc0 || m != mn0) ok = false;
    }
    if (!ok) {
        atomic_store_explicit(non_uniform, 1u, memory_order_relaxed);
        return;
    }

    half2 dm = *reinterpret_cast<device const half2 *>(blk);
    half2 sz = half2(half(float(dm.x) * float(sc0)), half(-float(dm.y) * float(mn0)));
    if ((isfinite(dm.x) && !isfinite(sz.x)) || (isfinite(dm.y) && !isfinite(sz.y))) {
        atomic_store_explicit(non_uniform, 1u, memory_order_relaxed);
        return;
    }
    ulong meta_off = (ulong(m_total) * ulong(p.k)) >> 1u;
    device half2 *meta = reinterpret_cast<device half2 *>(dst + meta_off);
    ulong tile_m = ulong(row >> 6u);
    ulong in_tile = ulong(row & 63u);
    meta[(tile_m * ulong(nb) + ulong(b)) * 64u + in_tile] = sz;

    ulong groups32 = ulong(p.k >> 5u);
    ulong tile_base = tile_m * groups32 * 64u + in_tile;

    // Pack 8 groups of 32 4-bit weights into MatmulLaneQuads order:
    // For each 16-elem half c in {0,1}: bytes [0..4] = w[0..4] | (w[4..8]<<4),
    // bytes [4..8] = w[8..12] | (w[12..16]<<4).
    #pragma unroll
    for (uint plane = 0u; plane < 4u; ++plane) {
        device const uchar *src_p = blk + 16u + plane * 32u;
        #pragma unroll
        for (uint hi = 0u; hi < 2u; ++hi) {
            uint shift = hi * 4u;
            ulong g32 = ulong(b) * 8u + ulong(plane * 2u + hi);
            device uchar *out16 = dst + (tile_base + g32 * 64u) * 16u;
            #pragma unroll
            for (uint c = 0u; c < 2u; ++c) {
                uint base = c * 16u;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uchar w0 = (src_p[base + j] >> shift) & 15u;
                    uchar w4 = (src_p[base + 4u + j] >> shift) & 15u;
                    uchar w8 = (src_p[base + 8u + j] >> shift) & 15u;
                    uchar w12 = (src_p[base + 12u + j] >> shift) & 15u;
                    out16[c * 8u + j] = w0 | (w4 << 4u);
                    out16[c * 8u + 4u + j] = w8 | (w12 << 4u);
                }
            }
        }
    }
}

// ============================================================================
// OP 1: Quantize FP32 activations [N, K] -> int8 codes [N, K] + float2 scales [K/64, storage_rows]
// Grid: (K / 64, max_rows), 32 threads (1 simdgroup) per TG.
// ============================================================================
#elif Q4KU_OP == 1
kernel void main0(device const float *x [[buffer(0)]],
                  device char *codes [[buffer(1)]],
                  device float2 *scales [[buffer(2)]],
                  constant uint *f_ext [[buffer(3)]],
                  constant Q4kuParams &p [[buffer(4)]],
                  uint2 tg [[threadgroup_position_in_grid]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    uint fn = f_ext[1u];
    uint flags = f_ext[2u];
    uint x_off = (p.x_off == 0xFFFFFFFFu) ? (fn > 0u ? fn - 1u : 0u) : p.x_off;
    uint n_eff = (p.n_fixed != 0u) ? p.n_fixed : (fn > x_off ? fn - x_off : 0u);
    uint row = tg.y;
    if (row >= n_eff) return;
    uint src_row = (p.m_src == 1u && flags == 1u) ? f_ext[520u + row] : (x_off + row);
    uint g = tg.x;
    uint k_off = g * 64u + uint(lane) * 2u;
    ulong src_off = ulong(src_row) * ulong(p.k) + ulong(k_off);
    float2 v = *reinterpret_cast<device const float2 *>(x + src_off);
    float amax = simd_max(max(abs(v.x), abs(v.y)));
    float sum_x = simd_sum(v.x + v.y);
    float s = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    char2 q = char2(rint(clamp(v * inv, -127.0f, 127.0f)));
    ulong dst_off = ulong(row) * ulong(p.k) + ulong(k_off);
    *reinterpret_cast<device char2 *>(codes + dst_off) = q;
    if (lane == 0u) {
        scales[ulong(g) * ulong(p.storage_rows) + ulong(row)] = float2(s, sum_x);
    }
}

// ============================================================================
// OP 4: Copy 1 row between two tiled q4ku buffers (for dynamic shortlist updates)
// Grid: (K / 256, 1), 32 threads/TG (1 thread per 32-elem group = 8 threads/block? Use 1 thread/block256)
// ============================================================================
#elif Q4KU_OP == 4
kernel void main0(device const uchar *src [[buffer(0)]],
                  device uchar *dst [[buffer(1)]],
                  constant Q4kuParams &p [[buffer(2)]],
                  uint gid [[thread_position_in_grid]]) {
    uint nb = p.k >> 8u;
    if (gid >= nb) return;
    uint b = gid;
    uint src_row = p.x_off;
    uint dst_row = p.n_fixed;
    uint m_src = p.m_src;
    uint m_dst = p.m;
    ulong groups32 = ulong(p.k >> 5u);

    ulong src_meta_off = (ulong(m_src) * ulong(p.k)) >> 1u;
    ulong dst_meta_off = (ulong(m_dst) * ulong(p.k)) >> 1u;
    device const half2 *smeta = reinterpret_cast<device const half2 *>(src + src_meta_off);
    device half2 *dmeta = reinterpret_cast<device half2 *>(dst + dst_meta_off);
    dmeta[(ulong(dst_row >> 6u) * ulong(nb) + ulong(b)) * 64u + ulong(dst_row & 63u)] =
        smeta[(ulong(src_row >> 6u) * ulong(nb) + ulong(b)) * 64u + ulong(src_row & 63u)];

    ulong st_base = ulong(src_row >> 6u) * groups32 * 64u + ulong(src_row & 63u);
    ulong dt_base = ulong(dst_row >> 6u) * groups32 * 64u + ulong(dst_row & 63u);
    #pragma unroll
    for (uint sub = 0u; sub < 8u; ++sub) {
        ulong g32 = ulong(b) * 8u + ulong(sub);
        *reinterpret_cast<device uint4 *>(dst + (dt_base + g32 * 64u) * 16u) =
            *reinterpret_cast<device const uint4 *>(src + (st_base + g32 * 64u) * 16u);
    }
}

#elif (Q4KU_OP == 2 || Q4KU_OP == 3 || Q4KU_OP == 5 || Q4KU_OP == 6 || Q4KU_OP == 7) && Q4KU_HAS_MPP
// ============================================================================
// Shared Apple10 NAX int8 x int8 -> int32 core (MatmulLaneQuads)
// ============================================================================
struct Q4kuLaneQuads {
    static constexpr constant ushort Stride = 16;
    static inline ushort2 at(ushort lane) {
        return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
    }
    static constexpr inline uint2 offset(uint e, uint runs) {
        return uint2(e / 8 % runs * Stride + e % 4, (e / (8 * runs) * 2 + e / 4 % 2) * 8);
    }
};

template <class T> __attribute__((always_inline)) inline void q4ku_int8_put(thread T &tensor, int base, uint word) {
    const char4 bytes = as_type<char4>(word);
    *reinterpret_cast<thread char2 *>(&tensor[base]) = bytes.xy;
    *reinterpret_cast<thread char2 *>(&tensor[base + 2]) = bytes.zw;
}

template <ushort Fragments>
__attribute__((always_inline)) inline void q4ku_group_sums(
    device const uchar *w_all,
    device const char *codes,
    device const float2 *scales,
    uint k,
    uint k_act,
    uint m_total,
    uint storage_rows,
    uint last_row,
    uint column0,
    uint row0,
    uint g_begin,
    uint g_end,
    uint stride,
    ushort lane,
    thread float (&sums)[Fragments][16]) {
    using namespace mpp::tensor_ops;
    constexpr uint T = 64u;
    const uint groups32 = k >> 5u;
    const uint nb = k >> 8u;
    const ushort2 coord = Q4kuLaneQuads::at(lane);
    const int cx = coord.x >> 2;

    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = matmul2d_descriptor(16, 32, 16, false, true, false,
                                                  matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    matmul2d<desc_set, execution_simdgroup> op_set;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

    #pragma unroll
    for (int f = 0; f < Fragments; ++f)
        #pragma unroll
        for (int e = 0; e < 16; ++e) sums[f][e] = 0.0f;

    const uint n_lane = column0 + coord.y;
    const ulong record = ulong(n_lane / T) * ulong(groups32) * T + ulong(n_lane % T) + ulong(cx >> 1) * T;
    device const uchar *wl0 = w_all + record * 16u + 8u * (cx & 1);

    const ulong meta_off = (ulong(m_total) * ulong(k)) >> 1u;
    const uint n_run = column0 + coord.x;
    device const half2 *pairs = reinterpret_cast<device const half2 *>(w_all + meta_off)
        + ulong(n_run / T) * ulong(nb) * T + ulong(n_run % T);

    const uint m_base = row0 + coord.y;

    for (uint g = g_begin; g < g_end; g += stride) {
        const ulong g32 = ulong(2u * g) * T;
        uint2 wv[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int off = (q & 1) * 8 + (q >> 1) * 16;
            wv[q] = *reinterpret_cast<device const uint2 *>(wl0 + (g32 + ulong(off)) * 16u);
        }

        float2 sa[Fragments][2];
        #pragma unroll
        for (int f = 0; f < Fragments; ++f) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                uint mr = min(m_base + uint(f * 16 + r * 8), last_row);
                sa[f][r] = scales[ulong(g) * ulong(storage_rows) + ulong(mr)];
            }
        }

        half4 pair0, pair1, pair2, pair3;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint bits = (wv[q][t >> 1] >> (4 * (t & 1))) & 0x0f0f0f0fu;
                q4ku_int8_put(ct_b, (q >> 1) * 8 + (q & 1) * 4, bits);
            }
            if (t == 3) {
                device const half4 *at = reinterpret_cast<device const half4 *>(pairs + ulong(g >> 2u) * T);
                pair0 = at[0]; pair1 = at[1]; pair2 = at[8]; pair3 = at[9];
            }
            uint at_k = g * 64u + uint(cx) * 16u + uint(t) * 4u;
            #pragma unroll
            for (int f = 0; f < Fragments; ++f) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    uint mr = min(m_base + uint(f * 16 + r * 8), last_row);
                    uint quad = *reinterpret_cast<device const uint *>(codes + ulong(mr) * ulong(k_act) + ulong(at_k));
                    q4ku_int8_put(ct_a, r * 4, quad);
                }
                if (t == 0) {
                    if (f == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1);
                } else {
                    if (f == 0) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1);
                }
            }
        }

        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            const half4 of = (e >> 3) ? ((e & 2) ? pair3 : pair2) : ((e & 2) ? pair1 : pair0);
            const float2 sz = float2((e & 1) ? of.zw : of.xy);
            #pragma unroll
            for (int f = 0; f < Fragments; ++f) {
                const float2 s_a = sa[f][(e & 7) >> 2];
                const int32_t iv = (f == 0) ? acc0[e] : acc1[e];
                sums[f][e] = fma(s_a.x * sz.x, float(iv), fma(sz.y, s_a.y, sums[f][e]));
            }
        }
    }
}

inline float q4ku_apply_ep(float total, device const float *aux, ulong o, constant Q4kuParams &p) {
#if Q4KU_EP == 1
    float val = total * p.scale;
    if (p.cap > 0.0f) val = p.cap * tanh(clamp(val / p.cap, -10.0f, 10.0f));
    return val;
#elif Q4KU_EP == 2
    float g = aux[o];
    return (g / (1.0f + exp(-g))) * total;
#else
    return total;
#endif
}

// ============================================================================
// OP 2: Decode / Verify (1 <= N <= 32)
// - Q4KU_SPLITS == 1 (large M, moderate K: e.g. q, gate, ffn_gate/up, output.weight):
//   2 SGs = 64 cols/TG, ZERO SLM, ZERO barriers! Grid: (M / 64, ceil(N / (16 * FRAGS))), 64 threads/TG.
// - Q4KU_SPLITS == 8 (large K or small M: e.g. ffn_down, k, v, attn_output):
//   8 SGs K-split, 32 cols/TG, 16 KiB SLM reduction. Grid: (M / 32, ceil(N / (16 * FRAGS))), 256 threads/TG.
// ============================================================================
#if Q4KU_OP == 2
kernel void main0(device const uchar *w_all [[buffer(0)]],
                  device const char *codes [[buffer(1)]],
                  device const float2 *scales [[buffer(2)]],
                  device float *out [[buffer(3)]],
#if Q4KU_SPLIT_QKV
                  device float *out_k [[buffer(4)]],
                  device float *out_v [[buffer(5)]],
                  device float *out_gate [[buffer(6)]],
                  constant Q4kuFrame &f [[buffer(7)]],
                  constant Q4kuParams &p [[buffer(8)]],
#else
                  device const float *aux [[buffer(4)]],
                  constant Q4kuFrame &f [[buffer(5)]],
                  constant Q4kuParams &p [[buffer(6)]],
#endif
                  uint2 tg [[threadgroup_position_in_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    constexpr ushort FRAGS = Q4KU_FRAGS;
    constexpr uint GROUP_ROWS = FRAGS * 16u;
    uint x_off = (p.x_off == 0xFFFFFFFFu) ? (f.n > 0u ? f.n - 1u : 0u) : p.x_off;
    uint n_eff = (p.n_fixed != 0u) ? p.n_fixed : (f.n > x_off ? f.n - x_off : 0u);
    uint row0 = tg.y * GROUP_ROWS;
    if (n_eff == 0u || row0 >= n_eff) return;

#if Q4KU_SPLITS == 1
    uint col0 = tg.x * 64u + uint(sg) * 32u;
#if Q4KU_SPLIT_QKV
    const uint k_act = p.k;
#else
    const uint m_out = ((p.m_src & 0xFFFFu) != 0u) ? (p.m_src & 0xFFFFu) : p.m;
    const uint k_act = ((p.m_src >> 16u) != 0u) ? ((p.m_src >> 16u) << 6u) : p.k;
#endif
    float sums[FRAGS][16];
    q4ku_group_sums<FRAGS>(
        w_all, codes, scales, p.k, k_act, p.m, p.storage_rows, n_eff - 1u,
        col0, row0, 0u, k_act >> 6u, 1u, lane, sums);
    const ushort2 coord = Q4kuLaneQuads::at(lane);
    const uint m_base = row0 + coord.y;
#if Q4KU_SPLIT_QKV
    const uint qd = p.m_src & 0xFFFFu;
    const uint kd = p.m_src >> 16u;
    device float *dst_out;
    uint dst_m, dst_c;
    if (col0 < qd) {
        dst_out = out; dst_m = qd; dst_c = col0;
    } else if (col0 < qd + kd) {
        dst_out = out_k; dst_m = kd; dst_c = col0 - qd;
    } else if (col0 < qd + 2u * kd) {
        dst_out = out_v; dst_m = kd; dst_c = col0 - qd - kd;
    } else {
        dst_out = out_gate; dst_m = qd; dst_c = col0 - qd - 2u * kd;
    }
    const uint n_run = dst_c + coord.x;
    #pragma unroll
    for (ushort fr = 0u; fr < FRAGS; ++fr) {
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) {
            const uint2 off = Q4kuLaneQuads::offset(e, 2u);
            uint row = m_base + uint(fr) * 16u + off.y;
            if (row >= n_eff) continue;
            dst_out[ulong(row) * ulong(dst_m) + ulong(n_run + off.x)] = sums[fr][e];
        }
    }
#else
    const uint n_run = col0 + coord.x;
    #pragma unroll
    for (ushort fr = 0u; fr < FRAGS; ++fr) {
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) {
            const uint2 off = Q4kuLaneQuads::offset(e, 2u);
            uint row = m_base + uint(fr) * 16u + off.y;
            if (row >= n_eff) continue;
            ulong o = ulong(row) * ulong(m_out) + ulong(n_run + off.x);
            out[o] = q4ku_apply_ep(sums[fr][e], aux, o, p);
        }
    }
#endif
#else
    uint col0 = tg.x * 32u;
#if Q4KU_SPLIT_QKV
    const uint k_act = p.k;
#else
    const uint m_out = ((p.m_src & 0xFFFFu) != 0u) ? (p.m_src & 0xFFFFu) : p.m;
    const uint k_act = ((p.m_src >> 16u) != 0u) ? ((p.m_src >> 16u) << 6u) : p.k;
#endif
    float sums[FRAGS][16];
    q4ku_group_sums<FRAGS>(
        w_all, codes, scales, p.k, k_act, p.m, p.storage_rows, n_eff - 1u,
        col0, row0, uint(sg), k_act >> 6u, Q4KU_SPLITS, lane, sums);

    threadgroup float shared[Q4KU_SPLITS][16][32];
    const ushort2 coord = Q4kuLaneQuads::at(lane);
#if Q4KU_SPLIT_QKV
    const uint qd = p.m_src & 0xFFFFu;
    const uint kd = p.m_src >> 16u;
    device float *dst_out;
    uint dst_m, dst_c;
    if (col0 < qd) {
        dst_out = out; dst_m = qd; dst_c = col0;
    } else if (col0 < qd + kd) {
        dst_out = out_k; dst_m = kd; dst_c = col0 - qd;
    } else if (col0 < qd + 2u * kd) {
        dst_out = out_v; dst_m = kd; dst_c = col0 - qd - kd;
    } else {
        dst_out = out_gate; dst_m = qd; dst_c = col0 - qd - 2u * kd;
    }
#endif
    #pragma unroll
    for (ushort fr = 0u; fr < FRAGS; ++fr) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) {
            const uint2 off = Q4kuLaneQuads::offset(e, 2u);
            shared[sg][coord.y + off.y][coord.x + off.x] = sums[fr][e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint r = sg; r < 16u; r += Q4KU_SPLITS) {
            uint row = row0 + uint(fr) * 16u + r;
            if (row >= n_eff) continue;
            float total = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < Q4KU_SPLITS; ++s) total += shared[s][r][lane];
#if Q4KU_SPLIT_QKV
            dst_out[ulong(row) * ulong(dst_m) + ulong(dst_c + lane)] = total;
#else
            ulong o = ulong(row) * ulong(m_out) + ulong(col0 + lane);
            out[o] = q4ku_apply_ep(total, aux, o, p);
#endif
        }
    }
#endif
}

// ============================================================================
// OP 3: Prefill (N > 32): 4 simdgroups = 2 col-tiles (64 cols) x 2 row-tiles (64 rows),
// ZERO SLM, ZERO barriers! (Handles 16-row half-tiles cleanly when row0 + 16 >= n_eff.)
// Grid: (M / 64, ceil(N / 64)), 128 threads/TG.
// ============================================================================
#elif Q4KU_OP == 3
kernel void main0(device const uchar *w_all [[buffer(0)]],
                  device const char *codes [[buffer(1)]],
                  device const float2 *scales [[buffer(2)]],
                  device float *out [[buffer(3)]],
#if Q4KU_SPLIT_QKV
                  device float *out_k [[buffer(4)]],
                  device float *out_v [[buffer(5)]],
                  device float *out_gate [[buffer(6)]],
                  constant Q4kuFrame &f [[buffer(7)]],
                  constant Q4kuParams &p [[buffer(8)]],
#else
                  device const float *aux [[buffer(4)]],
                  constant Q4kuFrame &f [[buffer(5)]],
                  constant Q4kuParams &p [[buffer(6)]],
#endif
                  uint2 tg [[threadgroup_position_in_grid]],
                  uint2 grid [[threadgroups_per_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    uint x_off = (p.x_off == 0xFFFFFFFFu) ? (f.n > 0u ? f.n - 1u : 0u) : p.x_off;
    uint n_eff = (p.n_fixed != 0u) ? p.n_fixed : (f.n > x_off ? f.n - x_off : 0u);
    // Column-major strip walk (adapted from Splash prefill_int8_walk): keeps weight
    // columns resident in L2 across consecutive row-tiles instead of thrashing L2 per row.
    constexpr uint WALK = 8u;
    uint at = tg.y * grid.x + tg.x;
    uint blk = at / (WALK * grid.x);
    uint height = min(WALK, grid.y - blk * WALK);
    uint rem = at - blk * WALK * grid.x;
    uint col_tile = rem / height;
    uint row_tile = blk * WALK + (rem % height);
    uint sg_col = sg & 1u;
    uint sg_row = sg >> 1u;
    uint col0 = col_tile * 64u + sg_col * 32u;
    uint row0 = row_tile * 64u + sg_row * 32u;
    if (n_eff == 0u || row0 >= n_eff) return;

    const ushort2 coord = Q4kuLaneQuads::at(lane);
    const uint m_base = row0 + coord.y;
#if Q4KU_SPLIT_QKV
    const uint qd = p.m_src & 0xFFFFu;
    const uint kd = p.m_src >> 16u;
    device float *dst_out;
    uint dst_m, dst_c;
    if (col0 < qd) {
        dst_out = out; dst_m = qd; dst_c = col0;
    } else if (col0 < qd + kd) {
        dst_out = out_k; dst_m = kd; dst_c = col0 - qd;
    } else if (col0 < qd + 2u * kd) {
        dst_out = out_v; dst_m = kd; dst_c = col0 - qd - kd;
    } else {
        dst_out = out_gate; dst_m = qd; dst_c = col0 - qd - 2u * kd;
    }
    const uint n_run = dst_c + coord.x;
    const uint k_act = p.k;
#else
    const uint n_run = col0 + coord.x;
    const uint m_out = ((p.m_src & 0xFFFFu) != 0u) ? (p.m_src & 0xFFFFu) : p.m;
    const uint k_act = ((p.m_src >> 16u) != 0u) ? ((p.m_src >> 16u) << 6u) : p.k;
#endif

    if (row0 + 16u >= n_eff) {
        float sums[1][16];
        q4ku_group_sums<1>(
            w_all, codes, scales, p.k, k_act, p.m, p.storage_rows, n_eff - 1u,
            col0, row0, 0u, k_act >> 6u, 1u, lane, sums);
        #pragma unroll
        for (ushort e = 0u; e < 16u; ++e) {
            const uint2 off = Q4kuLaneQuads::offset(e, 2u);
            uint row = m_base + off.y;
            if (row >= n_eff) continue;
#if Q4KU_SPLIT_QKV
            dst_out[ulong(row) * ulong(dst_m) + ulong(n_run + off.x)] = sums[0][e];
#else
            ulong o = ulong(row) * ulong(m_out) + ulong(n_run + off.x);
            out[o] = q4ku_apply_ep(sums[0][e], aux, o, p);
#endif
        }
    } else {
        float sums[2][16];
        q4ku_group_sums<2>(
            w_all, codes, scales, p.k, k_act, p.m, p.storage_rows, n_eff - 1u,
            col0, row0, 0u, k_act >> 6u, 1u, lane, sums);
        #pragma unroll
        for (int fr = 0; fr < 2; ++fr) {
            #pragma unroll
            for (ushort e = 0u; e < 16u; ++e) {
                const uint2 off = Q4kuLaneQuads::offset(e, 2u);
                uint row = m_base + uint(fr * 16) + off.y;
                if (row >= n_eff) continue;
#if Q4KU_SPLIT_QKV
                dst_out[ulong(row) * ulong(dst_m) + ulong(n_run + off.x)] = sums[fr][e];
#else
                ulong o = ulong(row) * ulong(m_out) + ulong(n_run + off.x);
                out[o] = q4ku_apply_ep(sums[fr][e], aux, o, p);
#endif
            }
        }
    }
}
// ============================================================================
// OP 5: Direct BF16 NAX matmul (bfloat x bfloat -> float) reading raw GGUF BF16
// weights directly (zero repack, zero extra memory) with 8-SG K-split.
// Grid: (M / 32, ceil(N / (16 * FRAGS))), 256 threads/TG.
// ============================================================================
#elif Q4KU_OP == 5
kernel void main0(device bfloat *w [[buffer(0)]],
                  device const float *x [[buffer(1)]],
                  device float *out [[buffer(2)]],
                  constant Q4kuFrame &f [[buffer(3)]],
                  constant Q4kuParams &p [[buffer(4)]],
                  uint2 tg [[threadgroup_position_in_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr ushort FRAGS = Q4KU_FRAGS;
    constexpr uint GROUP_ROWS = FRAGS * 16u;
    uint x_off = (p.x_off == 0xFFFFFFFFu) ? (f.n > 0u ? f.n - 1u : 0u) : p.x_off;
    uint n_eff = (p.n_fixed != 0u) ? p.n_fixed : (f.n > x_off ? f.n - x_off : 0u);
    uint row0 = tg.y * GROUP_ROWS;
    if (n_eff == 0u || row0 >= n_eff) return;

    uint col0 = tg.x * 32u;
    uint last_row = n_eff - 1u;
    uint k_blocks = p.k >> 5u; // K / 32

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    const auto make_wt = [&](uint kk) __attribute__((always_inline)) {
        return tensor(w + ulong(col0) * ulong(p.k) + ulong(kk),
                      extents<int, 32, 32>(), array<int, 2>{1, int(p.k)});
    };
    using WTile = decltype(make_wt(0u));
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(ct_a), WTile, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(ct_a), WTile, float>();
    #pragma unroll
    for (uint16_t j = 0; j < acc0.get_capacity(); ++j) {
        if (acc0.is_valid_element(j)) acc0[j] = 0.0f;
        if (FRAGS > 1u && acc1.is_valid_element(j)) acc1[j] = 0.0f;
    }

    for (uint kb = uint(sg); kb < k_blocks; kb += Q4KU_SPLITS) {
        uint kk = kb * 32u;
        auto wt = make_wt(kk);
        #pragma unroll
        for (ushort fr = 0u; fr < FRAGS; ++fr) {
            uint r_base = row0 + uint(fr) * 16u;
            #pragma unroll
            for (uint16_t j = 0; j < ct_a.get_capacity(); ++j) {
                if (ct_a.is_valid_element(j)) {
                    auto c = ct_a.get_multidimensional_index(j);
                    uint mr = min(r_base + uint(c[1]), last_row);
                    ct_a[j] = bfloat(x[ulong(x_off + mr) * ulong(p.k) + ulong(kk + uint(c[0]))]);
                }
            }
            if (fr == 0u) op.run(ct_a, wt, acc0);
            else op.run(ct_a, wt, acc1);
        }
    }

    threadgroup float shared[Q4KU_SPLITS][16][32];
    #pragma unroll
    for (ushort fr = 0u; fr < FRAGS; ++fr) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (fr == 0u) {
            #pragma unroll
            for (uint16_t j = 0; j < acc0.get_capacity(); ++j) {
                if (acc0.is_valid_element(j)) {
                    auto c = acc0.get_multidimensional_index(j);
                    shared[sg][uint(c[1])][uint(c[0])] = acc0[j];
                }
            }
        } else {
            #pragma unroll
            for (uint16_t j = 0; j < acc1.get_capacity(); ++j) {
                if (acc1.is_valid_element(j)) {
                    auto c = acc1.get_multidimensional_index(j);
                    shared[sg][uint(c[1])][uint(c[0])] = acc1[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint r = sg; r < 16u; r += Q4KU_SPLITS) {
            uint row = row0 + uint(fr) * 16u + r;
            if (row >= n_eff) continue;
            float total = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < Q4KU_SPLITS; ++s) total += shared[s][r][lane];
            out[ulong(row) * ulong(p.m) + ulong(col0 + lane)] = total;
        }
    }
}

// ============================================================================
// OP 6: Fused FFN gate + up + SwiGLU + inline INT8 activation quantization.
// 4 simdgroups = 64 output cols (exact 1 quant group!) x 32 rows:
//   sg 0: gate [col0..+31], sg 1: up [col0..+31],
//   sg 2: gate [col0+32..+63], sg 3: up [col0+32..+63].
// Eliminates 100% of intermediate FP32 `a` buffer writes/reads and the separate
// `quant_act` dispatch, writing `out_codes` [N, m_out] + `out_scales` directly.
// Supports both full `m` and ANE-sliced `m_out = p.m_src & 0xFFFF`.
// Grid: (m_out / 64, ceil(N / 32)), 128 threads/TG, 8 KiB SLM.
// ============================================================================
#elif Q4KU_OP == 6
kernel void main0(device const uchar *w_gate [[buffer(0)]],
                  device const uchar *w_up [[buffer(1)]],
                  device const char *in_codes [[buffer(2)]],
                  device const float2 *in_scales [[buffer(3)]],
                  device char *out_codes [[buffer(4)]],
                  device float2 *out_scales [[buffer(5)]],
                  constant Q4kuFrame &f [[buffer(6)]],
                  constant Q4kuParams &p [[buffer(7)]],
                  uint2 tg [[threadgroup_position_in_grid]],
                  uint2 grid [[threadgroups_per_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    uint x_off = (p.x_off == 0xFFFFFFFFu) ? (f.n > 0u ? f.n - 1u : 0u) : p.x_off;
    uint n_eff = (p.n_fixed != 0u) ? p.n_fixed : (f.n > x_off ? f.n - x_off : 0u);
    constexpr uint WALK = 16u;
    uint at = tg.y * grid.x + tg.x;
    uint blk = at / (WALK * grid.x);
    uint height = min(WALK, grid.y - blk * WALK);
    uint rem = at - blk * WALK * grid.x;
    uint col_tile = rem / height;
    uint row_tile = blk * WALK + (rem % height);
    uint row0 = row_tile * 32u;
    if (n_eff == 0u || row0 >= n_eff) return;

    const uint m_out = ((p.m_src & 0xFFFFu) != 0u) ? (p.m_src & 0xFFFFu) : p.m;
    const uint half_c = (uint(sg) >> 1u) * 32u;
    const uint col0 = col_tile * 64u + half_c;
    const bool is_up = (uint(sg) & 1u) != 0u;
    device const uchar *w_use = is_up ? w_up : w_gate;
    const ushort2 coord = Q4kuLaneQuads::at(lane);

    threadgroup float smem[32][64];

    if (row0 + 16u >= n_eff) {
        float sums[1][16];
        q4ku_group_sums<1>(
            w_use, in_codes, in_scales, p.k, p.k, p.m, p.storage_rows, n_eff - 1u,
            col0, row0, 0u, p.k >> 6u, 1u, lane, sums);
        if (!is_up) {
            #pragma unroll
            for (ushort e = 0u; e < 16u; ++e) {
                const uint2 off = Q4kuLaneQuads::offset(e, 2u);
                smem[coord.y + off.y][half_c + coord.x + off.x] = sums[0][e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_up) {
            #pragma unroll
            for (ushort e = 0u; e < 16u; ++e) {
                const uint2 off = Q4kuLaneQuads::offset(e, 2u);
                uint rl = coord.y + off.y;
                uint cl = half_c + coord.x + off.x;
                float g = smem[rl][cl];
                smem[rl][cl] = (g / (1.0f + exp(-g))) * sums[0][e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        float sums[2][16];
        q4ku_group_sums<2>(
            w_use, in_codes, in_scales, p.k, p.k, p.m, p.storage_rows, n_eff - 1u,
            col0, row0, 0u, p.k >> 6u, 1u, lane, sums);
        if (!is_up) {
            #pragma unroll
            for (uint fr = 0u; fr < 2u; ++fr) {
                #pragma unroll
                for (ushort e = 0u; e < 16u; ++e) {
                    const uint2 off = Q4kuLaneQuads::offset(e, 2u);
                    smem[coord.y + fr * 16u + off.y][half_c + coord.x + off.x] = sums[fr][e];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_up) {
            #pragma unroll
            for (uint fr = 0u; fr < 2u; ++fr) {
                #pragma unroll
                for (ushort e = 0u; e < 16u; ++e) {
                    const uint2 off = Q4kuLaneQuads::offset(e, 2u);
                    uint rl = coord.y + fr * 16u + off.y;
                    uint cl = half_c + coord.x + off.x;
                    float g = smem[rl][cl];
                    smem[rl][cl] = (g / (1.0f + exp(-g))) * sums[fr][e];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint rr = uint(sg); rr < 32u; rr += 4u) {
        uint row = row0 + rr;
        if (row >= n_eff) break;
        float2 v = float2(smem[rr][uint(lane) * 2u], smem[rr][uint(lane) * 2u + 1u]);
        float amax = simd_max(max(abs(v.x), abs(v.y)));
        float sum_x = simd_sum(v.x + v.y);
        float s = amax * (1.0f / 127.0f);
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        char2 q = char2(rint(clamp(v * inv, -127.0f, 127.0f)));
        *reinterpret_cast<device char2 *>(
            out_codes + ulong(row) * ulong(m_out) + ulong(col_tile * 64u + uint(lane) * 2u)) = q;
        if (lane == 0u) {
            out_scales[ulong(col_tile) * ulong(p.storage_rows) + ulong(row)] = float2(s, sum_x);
        }
    }
}

// ============================================================================
// OP 7: Prefill Fused FFN Gate + Up + SwiGLU + Inline INT8 Quantize (N > 32)
// 8 simdgroups = 256 threads, tile = 64 rows x 64 cols (exact 1 quant group).
// SG mapping: row_half = (sg >> 2) * 32, half_c = ((sg >> 1) & 1) * 32, is_up = sg & 1.
// Gives 2x weight L1 reuse across row halves (exact same L2 weight traffic as Q4KU_OP == 3)
// + 4x activation L1 reuse across gate/up/col halves + ZERO FP32 intermediate `a` traffic.
// Grid: (m_out / 64, ceil(N / 64)), 256 threads/TG, 16 KiB SLM.
// ============================================================================
#elif Q4KU_OP == 7
kernel void main0(device const uchar *w_gate [[buffer(0)]],
                  device const uchar *w_up [[buffer(1)]],
                  device const char *in_codes [[buffer(2)]],
                  device const float2 *in_scales [[buffer(3)]],
                  device char *out_codes [[buffer(4)]],
                  device float2 *out_scales [[buffer(5)]],
                  constant Q4kuFrame &f [[buffer(6)]],
                  constant Q4kuParams &p [[buffer(7)]],
                  uint2 tg [[threadgroup_position_in_grid]],
                  uint2 grid [[threadgroups_per_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    uint x_off = (p.x_off == 0xFFFFFFFFu) ? (f.n > 0u ? f.n - 1u : 0u) : p.x_off;
    uint n_eff = (p.n_fixed != 0u) ? p.n_fixed : (f.n > x_off ? f.n - x_off : 0u);
    constexpr uint WALK = 8u;
    uint at = tg.y * grid.x + tg.x;
    uint blk = at / (WALK * grid.x);
    uint height = min(WALK, grid.y - blk * WALK);
    uint rem = at - blk * WALK * grid.x;
    uint col_tile = rem / height;
    uint row_tile = blk * WALK + (rem % height);
    uint row0 = row_tile * 64u;
    if (n_eff == 0u || row0 >= n_eff) return;

    const uint m_out = ((p.m_src & 0xFFFFu) != 0u) ? (p.m_src & 0xFFFFu) : p.m;
    const uint row_half = (uint(sg) >> 2u) * 32u;
    const uint r_base = row0 + row_half;
    const uint half_c = ((uint(sg) >> 1u) & 1u) * 32u;
    const uint col0 = col_tile * 64u + half_c;
    const bool is_up = (uint(sg) & 1u) != 0u;
    device const uchar *w_use = is_up ? w_up : w_gate;
    const ushort2 coord = Q4kuLaneQuads::at(lane);

    threadgroup float smem[64][64];

    float sums[2][16];
    const bool active_half = (r_base < n_eff);
    const bool single_frag = active_half && (r_base + 16u >= n_eff);
    if (active_half) {
        if (single_frag) {
            float s1[1][16];
            q4ku_group_sums<1>(
                w_use, in_codes, in_scales, p.k, p.k, p.m, p.storage_rows, n_eff - 1u,
                col0, r_base, 0u, p.k >> 6u, 1u, lane, s1);
            #pragma unroll
            for (ushort e = 0u; e < 16u; ++e) sums[0][e] = s1[0][e];
        } else {
            q4ku_group_sums<2>(
                w_use, in_codes, in_scales, p.k, p.k, p.m, p.storage_rows, n_eff - 1u,
                col0, r_base, 0u, p.k >> 6u, 1u, lane, sums);
        }
    }
    if (active_half && !is_up) {
        const uint nfr = single_frag ? 1u : 2u;
        for (uint fr = 0u; fr < nfr; ++fr) {
            #pragma unroll
            for (ushort e = 0u; e < 16u; ++e) {
                const uint2 off = Q4kuLaneQuads::offset(e, 2u);
                smem[row_half + coord.y + fr * 16u + off.y][half_c + coord.x + off.x] = sums[fr][e];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active_half && is_up) {
        const uint nfr = single_frag ? 1u : 2u;
        for (uint fr = 0u; fr < nfr; ++fr) {
            #pragma unroll
            for (ushort e = 0u; e < 16u; ++e) {
                const uint2 off = Q4kuLaneQuads::offset(e, 2u);
                uint rl = row_half + coord.y + fr * 16u + off.y;
                uint cl = half_c + coord.x + off.x;
                float g = smem[rl][cl];
                smem[rl][cl] = (g / (1.0f + exp(-g))) * sums[fr][e];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rr = uint(sg); rr < 64u; rr += 8u) {
        uint row = row0 + rr;
        if (row >= n_eff) break;
        float2 v = float2(smem[rr][uint(lane) * 2u], smem[rr][uint(lane) * 2u + 1u]);
        float amax = simd_max(max(abs(v.x), abs(v.y)));
        float sum_x = simd_sum(v.x + v.y);
        float s = amax * (1.0f / 127.0f);
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        char2 q = char2(rint(clamp(v * inv, -127.0f, 127.0f)));
        *reinterpret_cast<device char2 *>(
            out_codes + ulong(row) * ulong(m_out) + ulong(col_tile * 64u + uint(lane) * 2u)) = q;
        if (lane == 0u) {
            out_scales[ulong(col_tile) * ulong(p.storage_rows) + ulong(row)] = float2(s, sum_x);
        }
    }
}
#endif
#endif
