// LMTL_SLOTS: 0,1,2,3,4,5,6,7,8,9,10,11,12
// LMTL_PUSH: 30
// Lossless true 5+3 bit-plane split ranked Q8_0 LM head for Apple10 (M5+, Metal 4) Qwen4 decode & verify (M = 1..32).
//
// Each 32-row tile x nb K-blocks of canonical Q8_0 (signed int8 q, half scale d) is split into:
//   - w0 (640 B / tile / K-block, 5 x 128 B aligned): 5-bit leading codes only
//       * w0_low4[32][4] (512 B, 4 x 128 B): bits 3..6 of lo/hi quads
//       * w0_hi1_pack[8][4] (128 B, 1 x 128 B): byte j of uint32[y * 4 + q_idx] holds sign bits for row (8*j + y)
//     q_lead = 8 * (q >> 3) + 3.5; residual r = (q & 7) - 3.5 in [-3.5, +3.5].
//   - w1 (384 B / tile / K-block, 3 x 128 B aligned): 3-bit trailing residual codes (q & 7 in 0..=7)
//       * w1_lo2_0[32] (128 B): uint32[hi_slot] holds 2-bit bits 0..1 for j=0 (lo16) and j=1 (hi16)
//       * w1_lo2_1[32] (128 B): uint32[hi_slot] holds 2-bit bits 0..1 for j=2 (lo16) and j=3 (hi16)
//       * w1_b2[32]    (128 B): byte j of uint32[hi_slot] holds bit 2 for row (8*j + y), matching w0_hi1_pack
//   - norms[ceil(V/32)*32]: per-row residual L2 norm ||w_row - w_lead_row||_2 (with FP32 rounding margin).
//   - Pass 2 (most > 0, surviving tiles ONLY) keeps Pass 1's `acc` in registers and adds the 3-bit residual
//     `(dot(q & 7, a) - 3.5 * sum(a)) * dw * sa` from `w1` in place without reading `src_codes` or `w0`.
//   - Full-vocab calls (most == 0) skip Pass 1 and run a single full 8-bit pass directly on zero-copy `src_codes`.
//
// - KIND 0: one-shot GPU repack of canonical Q8_0 (src_codes, src_params) -> (w0, w1, norms).
// - KIND 1: per-step ranked-row prep (||x||_2, 3.5 * sum_e(a_e), reset floor/best/stats).
// - KIND 2: ranked or full bit-plane split LM head (SPEC_1 = M 1..32, SPEC_2 = SPLITS 4|8,
//           SPEC_3 = WRITE_LOGITS 0|1, SPEC_4 = DYNAMIC_CFG 0|1, SPEC_5 = COMPACT_TILES 0|1).
//
// Bit-plane split ranking, sortable logit_key, atomic top-K floor (`rank`), and Cauchy-Schwarz residual L2 norm bound
// are adapted from Splash 1.9.2 (https://github.com/incoai/splash, commit 9b9c018, Apache-2.0), under
// runtime/metal/kernels: decode/linear_gguf_matrix.metal, shared/gguf_repack.metal, common/quant_formats.h,
// common/logit_key.h, and runtime/ops/LinearGguf.cpp. Changed to Apple10 INT8 NAX matmul2d, tile-major 5-bit leading +
// 3-bit residual plane packing, in-place Pass-2 residual accumulation, Q8_0 activations, and single-pass tile argmax. See NOTICE.
#pragma clang fp reassociate(off)
#include <metal_stdlib>
#if SPEC_0 == 2
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;

#ifndef SPEC_5
#define SPEC_5 0u
#endif

constexpr constant uint COMPACT_TILES = SPEC_5;
constexpr constant uint W0_BLK_BYTES  = 640u; // 512 (low4) + 128 (hi1_pack), 5 x 128 B
constexpr constant uint W1_BLK_BYTES  = 384u; // 128 (lo2 j=0,1) + 128 (lo2 j=2,3) + 128 (b2), 3 x 128 B
constexpr constant uint RANKED_MAX_K  = 64u;
constexpr constant uint kNoKey        = 0u;
constexpr constant uint kTilesFull    = 0xFFFFFFFFu;

// Sortable unsigned key preserving IEEE-754 float order above kNoKey; -0 and +0 share one key.
inline uint logit_key(float value) {
    uint bits = as_type<uint>(value);
    bits = (bits << 1u) ? bits : 0u;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

struct RankedRow {
    atomic_uint floor;
    float norm;
    uint pad0;
    uint pad1;
    atomic_uint best[RANKED_MAX_K];
};

// =================================================================================================
// KIND 0: Repack canonical Q8_0 (src_codes [V, K], src_params [V, K/32]) -> tile-major (w0, w1, norms)
// Grid: (ceil(V / 32), 1, 1), Threads: (256, 1, 1) = 8 simdgroups x 32 lanes
// =================================================================================================
#if SPEC_0 == 0
struct PcRepack {
    uint n_rows;
    uint n_blocks;
    uint pad0;
    uint pad1;
};

kernel void main0(
    device const char*  src_codes  [[buffer(0)]],
    device const half*  src_params [[buffer(1)]],
    device uchar*       dst_w0     [[buffer(2)]],
    device float*       dst_norms  [[buffer(3)]],
    device uchar*       dst_w1     [[buffer(4)]],
    constant PcRepack&  pc         [[buffer(30)]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint3 tgid                     [[threadgroup_position_in_grid]]
) {
    threadgroup float sh_moved[8][32];
    threadgroup float sh_whole[8][32];

    const uint tile  = tgid.x;
    const uint row   = tile * 32u + lane;
    const uint nb    = pc.n_blocks;
    const ulong k    = ulong(nb) * 32ul;
    const bool valid = row < pc.n_rows;
    const uint j_grp = lane >> 3u; // 0..3
    const uint y_row = lane & 7u;  // 0..7

    device uchar* tile_w0 = dst_w0 + ulong(tile) * nb * W0_BLK_BYTES;
    device uchar* tile_w1 = dst_w1 + ulong(tile) * nb * W1_BLK_BYTES;

    float row_moved = 0.0f;
    float row_whole = 0.0f;

    for (uint b = sg; b < nb; b += 8u) {
        device uchar*  p0      = tile_w0 + ulong(b) * W0_BLK_BYTES;
        device uint*   w0_low4 = reinterpret_cast<device uint*>(p0);
        device uchar*  w0_hi1  = p0 + 512u;
        device uchar*  p1      = tile_w1 + ulong(b) * W1_BLK_BYTES;
        device ushort* w1_lo2  = reinterpret_cast<device ushort*>(p1 + ((j_grp >= 2u) ? 128u : 0u));
        device uchar*  w1_b2   = p1 + 256u;

        if (valid) {
            const float fd = float(src_params[ulong(row) * nb + b]);
            float blk_moved = 0.0f;
            float blk_whole = 0.0f;
            device const char* qrow = src_codes + ulong(row) * k + ulong(b) * 32ul;

            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const char4 lo = *reinterpret_cast<device const char4*>(qrow + 4u * c);
                const char4 hi = *reinterpret_cast<device const char4*>(qrow + 16u + 4u * c);
                uint low4 = 0u, hi1 = 0u, lo2 = 0u, b2 = 0u;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint ql = uint(uchar(lo[i]));
                    const uint qh = uint(uchar(hi[i]));
                    low4 |= (((ql >> 3u) & 0xFu) << (4u * i)) | (((qh >> 3u) & 0xFu) << (16u + 4u * i));
                    hi1  |= (((ql >> 7u) & 1u)   << i)        | (((qh >> 7u) & 1u)   << (4u + i));
                    lo2  |= ((ql & 3u) << (2u * i))           | ((qh & 3u) << (8u + 2u * i));
                    b2   |= (((ql >> 2u) & 1u)   << i)        | (((qh >> 2u) & 1u)   << (4u + i));
                    const float rl = float(ql & 7u) - 3.5f;
                    const float rh = float(qh & 7u) - 3.5f;
                    blk_moved += rl * rl + rh * rh;
                    const float fl = float(lo[i]);
                    const float fh = float(hi[i]);
                    blk_whole += fl * fl + fh * fh;
                }
                const uint slot = lane * 4u + c;
                const uint hi_byte = (y_row * 4u + c) * 4u + j_grp;
                const uint lo2_slot = (y_row * 4u + c) * 2u + (j_grp & 1u);
                w0_low4[slot]    = low4;
                w0_hi1[hi_byte]  = uchar(hi1);
                w1_lo2[lo2_slot] = ushort(lo2);
                w1_b2[hi_byte]   = uchar(b2);
            }
            const float fd2 = fd * fd;
            row_moved += fd2 * blk_moved;
            row_whole += fd2 * blk_whole;
        } else {
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const uint slot = lane * 4u + c;
                const uint hi_byte = (y_row * 4u + c) * 4u + j_grp;
                const uint lo2_slot = (y_row * 4u + c) * 2u + (j_grp & 1u);
                w0_low4[slot]    = 0u;
                w0_hi1[hi_byte]  = uchar(0u);
                w1_lo2[lo2_slot] = ushort(0u);
                w1_b2[hi_byte]   = uchar(0u);
            }
        }
    }

    sh_moved[sg][lane] = row_moved;
    sh_whole[sg][lane] = row_whole;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float moved = 0.0f, whole = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            moved += sh_moved[s][lane];
            whole += sh_whole[s][lane];
        }
        dst_norms[tile * 32u + lane] = valid
            ? (sqrt(moved) * (1.0f + 0x1p-10f) + sqrt(whole) * 0x1p-11f)
            : 0.0f;
    }
}

// =================================================================================================
// KIND 1: Prep ranked rows (||x||_2, per-block 3.5 * sum_e(a_e), zero floor/best/stats)
// Grid: (M, 1, 1), Threads: (256, 1, 1) = 8 simdgroups x 32 lanes
// =================================================================================================
#elif SPEC_0 == 1
struct PcPrep {
    uint m;
    uint n_blocks;
    uint pad0;
    uint pad1;
};

kernel void main0(
    device const char*   act_q8         [[buffer(0)]],
    device const float*  act_sa         [[buffer(1)]],
    device RankedRow*    ranked         [[buffer(2)]],
    device float*        sum_a          [[buffer(3)]],
    device atomic_uint*  cfg_stats      [[buffer(4)]],
    device atomic_uint*  survived_tiles [[buffer(11)]],
    constant PcPrep&     pc             [[buffer(30)]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint3 tgid                          [[threadgroup_position_in_grid]]
) {
    threadgroup float sh_sq[8];
    const uint row = tgid.x;
    if (row >= pc.m) { return; }

    const uint nb = pc.n_blocks;
    float row_sq = 0.0f;
    for (uint b = sg; b < nb; b += 8u) {
        const ulong blk = ulong(row) * nb + b;
        const int a = int(act_q8[blk * 32ul + lane]);
        const int s1 = simd_sum(a);
        const int s2 = simd_sum(a * a);
        if (lane == 0u) {
            sum_a[blk] = 3.5f * float(s1);
            const float sa = act_sa[blk];
            row_sq += (sa * sa) * float(s2);
        }
    }
    if (lane == 0u) { sh_sq[sg] = row_sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < RANKED_MAX_K) {
        atomic_store_explicit(&ranked[row].best[tid], kNoKey, memory_order_relaxed);
    }
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) { tot += sh_sq[s]; }
        atomic_store_explicit(&ranked[row].floor, kNoKey, memory_order_relaxed);
        ranked[row].norm = sqrt(tot) * (1.0f + 0x1p-20f);
        if (row == 0u) {
            atomic_store_explicit(&cfg_stats[2], 0u, memory_order_relaxed);
            atomic_store_explicit(&cfg_stats[3], 0u, memory_order_relaxed);
            if constexpr (COMPACT_TILES != 0u) {
                atomic_store_explicit(&survived_tiles[0], 0u, memory_order_relaxed);
            }
        }
    }
}

// =================================================================================================
// KIND 2: Bit-Plane Split Ranked / Full Q8_0 LM Head (Apple10 INT8 NAX)
// SPEC_1 = M (1..32), SPEC_2 = SPLITS (4 or 8), SPEC_3 = WRITE_LOGITS (0|1), SPEC_4 = DYNAMIC_CFG (0|1)
// Grid: (ceil(V / 32), 1, 1), Threads: (SPLITS * 32, 1, 1)
// =================================================================================================
#elif SPEC_0 == 2
constexpr constant uint M            = SPEC_1;
constexpr constant uint SPLITS       = SPEC_2;
constexpr constant uint WRITE_LOGITS = SPEC_3;
constexpr constant uint DYNAMIC_CFG  = SPEC_4;
constexpr constant uint COLS         = 32u;
constexpr constant uint RUNS         = 4u;
constexpr constant uint STEP         = 32u;
constexpr constant uint TILE         = 16u;
constexpr constant uint OWN          = 2u; // COLS / 16
constexpr constant uint HALVES       = (M + 7u) / 8u;
constexpr constant uint FRAGS        = (M + 15u) / 16u;
constexpr constant uint CHUNK        = (M < 8u) ? M : 8u;

inline uint lane_k(uint lane)   { return ((lane >> 3u) & 1u) * 8u + (lane & 1u) * 4u; }
inline uint lane_row(uint lane) { return ((lane >> 4u) & 1u) * 4u + ((lane >> 1u) & 3u); }

// Insert a tile's maximum key into the row's top-`most` table and raise `row.floor`.
inline void rank_tile(device RankedRow& row, uint most, uint key, uint lane) {
    if (most == 1u) {
        if (lane == 0u) {
            atomic_fetch_max_explicit(&row.floor, key, memory_order_relaxed);
        }
        return;
    }
    for (bool placed = false;;) {
        uint held = ~0u, at = 0u;
        for (uint i = lane; i < most; i += 32u) {
            const uint best = atomic_load_explicit(&row.best[i], memory_order_relaxed);
            if (best < held) { held = best; at = i; }
        }
        uint least = simd_min(held);
        if (lane == 0u) {
            atomic_fetch_max_explicit(&row.floor, least, memory_order_relaxed);
        }
        if (placed || key <= least) { return; }
        const bool first = simd_min(held == least ? lane : 32u) == lane;
        placed = simd_or(uint(first && atomic_compare_exchange_weak_explicit(
            &row.best[at], &least, key, memory_order_relaxed, memory_order_relaxed)));
    }
}

inline float4 load_d4(device const half* src_params, uint row_base, uint n_rows, uint nb, uint b) {
    float4 dw = float4(0.0f);
    if (row_base + 3u < n_rows) {
        device const half* dc = src_params + ulong(row_base) * nb + b;
        dw = float4(half4(dc[0], dc[nb], dc[2u * nb], dc[3u * nb]));
    } else {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            if (row_base + i < n_rows) {
                dw[i] = float(src_params[ulong(row_base + i) * nb + b]);
            }
        }
    }
    return dw;
}

constexpr constant uint SPLIT_LEADING  = 0u;
constexpr constant uint SPLIT_RESIDUAL = 1u;
constexpr constant uint SPLIT_FULL     = 2u;

template <uint MODE>
inline void split_sums(
    device const uchar* w0,
    device const uchar* w1,
    device const char*  src_codes,
    device const half*  src_params,
    device const char*  act,
    device const float* asc,
    device const float* sum_a,
    uint tile,
    uint n_rows,
    uint nb,
    uint first,
    uint step,
    uint lane,
    thread float4 (&acc)[HALVES * OWN]
) {
    const uint k = nb * 32u;
    const uint y = lane_row(lane);
    const uint k0 = lane_k(lane);
    const uint q_idx = k0 >> 2u; // 0..3
    const uint hi_slot = y * 4u + q_idx;
    const uint row0 = tile * COLS;

    constexpr auto desc = matmul2d_descriptor(
        int(TILE), int(COLS), int(STEP), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto x     = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto w     = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto sums0 = op.template get_destination_cooperative_tensor<decltype(x), decltype(w), int32_t>();

    if constexpr (MODE != SPLIT_RESIDUAL) {
        #pragma unroll
        for (uint c = 0u; c < HALVES * OWN; ++c) { acc[c] = 0.0f; }
    }
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) { x[e] = int8_t(0); }

    const bool live = y < M;
    device const char*  cx  = act + ulong(y) * k + k0;
    device const float* sa  = asc + ulong(y) * nb;
    device const float* sma = sum_a + ulong(y) * nb;
    device const uchar* tile_w0 = w0 + ulong(tile) * nb * W0_BLK_BYTES;
    device const uchar* tile_w1 = w1 + ulong(tile) * nb * W1_BLK_BYTES;

    for (uint b = first; b < nb; b += step) {
        if constexpr (MODE == SPLIT_LEADING) {
            device const uchar* p0 = tile_w0 + ulong(b) * W0_BLK_BYTES;
            device const uint*  w0_low4 = reinterpret_cast<device const uint*>(p0);
            const uint hi1_all = reinterpret_cast<device const uint*>(p0 + 512u)[hi_slot];
            #pragma unroll
            for (uint j = 0u; j < RUNS; ++j) {
                const uint slot = (8u * j + y) * 4u + q_idx;
                const uint low4 = w0_low4[slot];
                const uint hi1  = (hi1_all >> (8u * j)) & 0xFFu;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const int q5_lo = int((low4 >> (4u * i)) & 0xFu) - int(((hi1 >> i) & 1u) << 4u);
                    const int q5_hi = int((low4 >> (16u + 4u * i)) & 0xFu) - int(((hi1 >> (4u + i)) & 1u) << 4u);
                    w[4u * j + i]          = int8_t(q5_lo);
                    w[4u * (RUNS + j) + i] = int8_t(q5_hi);
                }
            }
        } else if constexpr (MODE == SPLIT_RESIDUAL) {
            device const uint* p1 = reinterpret_cast<device const uint*>(tile_w1 + ulong(b) * W1_BLK_BYTES);
            const uint lo2_01 = p1[hi_slot];
            const uint lo2_23 = p1[32u + hi_slot];
            const uint b2_all = p1[64u + hi_slot];
            #pragma unroll
            for (uint j = 0u; j < RUNS; ++j) {
                const uint lo2 = (j < 2u ? lo2_01 : lo2_23) >> (16u * (j & 1u));
                const uint b2  = b2_all >> (8u * j);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint q3_lo = ((lo2 >> (2u * i)) & 3u) | (((b2 >> i) & 1u) << 2u);
                    const uint q3_hi = ((lo2 >> (8u + 2u * i)) & 3u) | (((b2 >> (4u + i)) & 1u) << 2u);
                    w[4u * j + i]          = int8_t(q3_lo);
                    w[4u * (RUNS + j) + i] = int8_t(q3_hi);
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < RUNS; ++j) {
                const uint r = row0 + y + 8u * j;
                if (r < n_rows) {
                    device const char* q = src_codes + ulong(r) * k + ulong(b) * 32ul + k0;
                    const char4 lo = *reinterpret_cast<device const char4*>(q);
                    const char4 hi = *reinterpret_cast<device const char4*>(q + 16u);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        w[4u * j + i]          = lo[i];
                        w[4u * (RUNS + j) + i] = hi[i];
                    }
                } else {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        w[4u * j + i]          = int8_t(0);
                        w[4u * (RUNS + j) + i] = int8_t(0);
                    }
                }
            }
        }

        const float4 dw0 = live ? load_d4(src_params, row0 + k0, n_rows, nb, b)       : float4(0.0f);
        const float4 dw1 = live ? load_d4(src_params, row0 + 16u + k0, n_rows, nb, b) : float4(0.0f);

        #pragma unroll
        for (uint f = 0u; f < FRAGS; ++f) {
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                const uint H = 2u * f + h;
                if (H >= HALVES || y + 8u * H >= M) { continue; }
                device const char* at = cx + ulong(8u * H) * k + ulong(b) * 32ul;
                const char4 lo = *reinterpret_cast<device const char4*>(at);
                const char4 hi = *reinterpret_cast<device const char4*>(at + 16u);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    x[4u * h + i]      = lo[i];
                    x[8u + 4u * h + i] = hi[i];
                }
            }
            op.run(x, w, sums0);
            if (live) {
                #pragma unroll
                for (uint h = 0u; h < 2u; ++h) {
                    const uint H = 2u * f + h;
                    if (H >= HALVES || y + 8u * H >= M) { continue; }
                    const ulong s_idx = ulong(8u * H) * nb + b;
                    const float sa_b = sa[s_idx];
                    const float4 sc0 = dw0 * sa_b;
                    const float4 sc1 = dw1 * sa_b;
                    const uint e0 = 4u * h;
                    const uint e1 = 8u + 4u * h;
                    const float4 v0 = float4(sums0[e0], sums0[e0 + 1u], sums0[e0 + 2u], sums0[e0 + 3u]);
                    const float4 v1 = float4(sums0[e1], sums0[e1 + 1u], sums0[e1 + 2u], sums0[e1 + 3u]);
                    if constexpr (MODE == SPLIT_LEADING) {
                        const float sb = sma[s_idx];
                        acc[H * OWN + 0u] = fma(fma(v0, 8.0f, sb), sc0, acc[H * OWN + 0u]);
                        acc[H * OWN + 1u] = fma(fma(v1, 8.0f, sb), sc1, acc[H * OWN + 1u]);
                    } else if constexpr (MODE == SPLIT_RESIDUAL) {
                        const float sb = sma[s_idx];
                        acc[H * OWN + 0u] = fma(v0 - sb, sc0, acc[H * OWN + 0u]);
                        acc[H * OWN + 1u] = fma(v1 - sb, sc1, acc[H * OWN + 1u]);
                    } else {
                        acc[H * OWN + 0u] = fma(v0, sc0, acc[H * OWN + 0u]);
                        acc[H * OWN + 1u] = fma(v1, sc1, acc[H * OWN + 1u]);
                    }
                }
            }
        }
    }
}

struct PcLm {
    uint n_rows;
    uint n_blocks;
    uint most;
    uint flags; // bit 0: collect tile survival stats in cfg_stats[2..3]
};

kernel void main0(
    device const uchar*  w0             [[buffer(0)]],
    device const char*   src_codes      [[buffer(1)]],
    device const half*   src_params     [[buffer(2)]],
    device const float*  norms          [[buffer(3)]],
    device const char*   act_q8         [[buffer(4)]],
    device const float*  act_sa         [[buffer(5)]],
    device const float*  sum_a          [[buffer(6)]],
    device RankedRow*    ranked         [[buffer(7)]],
    device float*        out_logits     [[buffer(8)]],
    device float*        out_am         [[buffer(9)]],
    device atomic_uint*  cfg_stats      [[buffer(10)]],
    device atomic_uint*  survived_tiles [[buffer(11)]],
    device const uchar*  w1             [[buffer(12)]],
    constant PcLm&       pc             [[buffer(30)]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint3 tgid                          [[threadgroup_position_in_grid]]
) {
    static_assert(SPLITS == 4u || SPLITS == 8u, "SPLITS must be 4 or 8");
    threadgroup float parts[SPLITS][CHUNK * COLS];
    threadgroup uint  sh_any[SPLITS];

    const uint tile    = tgid.x;
    const uint row0    = tile * COLS;
    const uint n_tiles = (pc.n_rows + COLS - 1u) / COLS;
    const uint y       = lane_row(lane);
    const uint k0      = lane_k(lane);
    const uint raw_most = DYNAMIC_CFG ? atomic_load_explicit(&cfg_stats[0], memory_order_relaxed) : pc.most;
    const uint most     = (raw_most > RANKED_MAX_K) ? 0u : raw_most;
    const uint row_mask = DYNAMIC_CFG ? atomic_load_explicit(&cfg_stats[1], memory_order_relaxed) : 0u;
    const bool track    = (pc.flags & 1u) != 0u;

    if (track && tid == 0u) {
        atomic_fetch_add_explicit(&cfg_stats[3], 1u, memory_order_relaxed);
    }

    float4 acc[HALVES * OWN];

    // Pass 1: Leading 5-bit plane bound check when ranked (most > 0).
    if (most > 0u) {
        split_sums<SPLIT_LEADING>(w0, w1, src_codes, src_params, act_q8, act_sa, sum_a, tile, pc.n_rows, pc.n_blocks, sg, SPLITS, lane, acc);

        const float col_norm = norms[row0 + lane];
        const bool col_valid = (row0 + lane) < pc.n_rows;
        bool reaches = false;

        #pragma unroll
        for (uint h = 0u; h < HALVES; ++h) {
            const uint t0  = 8u * h;
            const uint cnt = min(8u, M - t0);
            if (h > 0u) { threadgroup_barrier(mem_flags::mem_threadgroup); }
            if (y < cnt) {
                #pragma unroll
                for (uint c = 0u; c < OWN; ++c) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        parts[sg][y * COLS + 16u * c + k0 + i] = acc[h * OWN + c][i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint n = 0u; n < (CHUNK + SPLITS - 1u) / SPLITS; ++n) {
                const uint tl = n * SPLITS + sg;
                if (tl >= cnt) { break; }
                const uint t = t0 + tl;
                float v = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < SPLITS; ++s) { v += parts[s][tl * COLS + lane]; }
                if (col_valid && (row_mask == 0u || ((row_mask >> t) & 1u) != 0u)) {
                    const float bound = fma(col_norm, ranked[t].norm, v);
                    const uint fl = atomic_load_explicit(&ranked[t].floor, memory_order_relaxed);
                    reaches |= (logit_key(bound) >= fl);
                }
            }
        }

        const uint sg_any = simd_or(uint(reaches));
        if (lane == 0u) { sh_any[sg] = sg_any; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint any_reached = 0u;
        #pragma unroll
        for (uint s = 0u; s < SPLITS; ++s) { any_reached |= sh_any[s]; }

        if (any_reached == 0u) {
            // Rejected tile: skip reading w1 residual completely!
            // In COMPACT_TILES mode, skip writing out_logits completely (0 DRAM writes to out_logits);
            // only out_am is set to -inf so OP_ARGMAX_REDUCE stays exact.
            if constexpr (WRITE_LOGITS != 0u && COMPACT_TILES == 0u) {
                for (uint i = tid; i < M * COLS; i += SPLITS * 32u) {
                    const uint t   = i >> 5u;
                    const uint col = i & 31u;
                    if (row0 + col < pc.n_rows) {
                        out_logits[ulong(t) * pc.n_rows + row0 + col] = -HUGE_VALF;
                    }
                }
            }
            for (uint t = tid; t < M; t += SPLITS * 32u) {
                const uint at = t * n_tiles + tile;
                out_am[at] = -HUGE_VALF;
                reinterpret_cast<device uint*>(out_am)[M * n_tiles + at] = 0u;
            }
            return;
        }
        if (tid == 0u) {
            if (track) {
                atomic_fetch_add_explicit(&cfg_stats[2], 1u, memory_order_relaxed);
            }
            if constexpr (COMPACT_TILES != 0u && WRITE_LOGITS != 0u) {
                const uint slot = atomic_fetch_add_explicit(&survived_tiles[0], 1u, memory_order_relaxed);
                atomic_store_explicit(&survived_tiles[1u + slot], tile, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid == 0u) {
            if (track) {
                atomic_fetch_add_explicit(&cfg_stats[2], 1u, memory_order_relaxed);
            }
            if constexpr (COMPACT_TILES != 0u && WRITE_LOGITS != 0u) {
                if (tile == 0u) {
                    atomic_store_explicit(&survived_tiles[0], kTilesFull, memory_order_relaxed);
                }
            }
        }
    }

    if (most > 0u) {
        // Pass 2 (surviving tiles only): add 3-bit residual from w1 directly into Pass 1's acc (0 src_codes reads).
        split_sums<SPLIT_RESIDUAL>(w0, w1, src_codes, src_params, act_q8, act_sa, sum_a, tile, pc.n_rows, pc.n_blocks, sg, SPLITS, lane, acc);
    } else {
        // Sole pass when most == 0: exact full 8-bit Q8_0 matmul directly from zero-copy src_codes.
        split_sums<SPLIT_FULL>(w0, w1, src_codes, src_params, act_q8, act_sa, sum_a, tile, pc.n_rows, pc.n_blocks, sg, SPLITS, lane, acc);
    }

    const bool col_valid = (row0 + lane) < pc.n_rows;
    #pragma unroll
    for (uint h = 0u; h < HALVES; ++h) {
        const uint t0  = 8u * h;
        const uint cnt = min(8u, M - t0);
        if (h > 0u) { threadgroup_barrier(mem_flags::mem_threadgroup); }
        if (y < cnt) {
            #pragma unroll
            for (uint c = 0u; c < OWN; ++c) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    parts[sg][y * COLS + 16u * c + k0 + i] = acc[h * OWN + c][i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint n = 0u; n < (CHUNK + SPLITS - 1u) / SPLITS; ++n) {
            const uint tl = n * SPLITS + sg;
            if (tl >= cnt) { break; }
            const uint t = t0 + tl;
            float v = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < SPLITS; ++s) { v += parts[s][tl * COLS + lane]; }

            if constexpr (WRITE_LOGITS != 0u) {
                if (col_valid) {
                    out_logits[ulong(t) * pc.n_rows + row0 + lane] = v;
                }
            }

            const float vv = col_valid ? v : -HUGE_VALF;
            const float best = simd_max(vv);
            const uint best_row = simd_min((col_valid && vv == best) ? (row0 + lane) : 0xFFFFFFFFu);
            if (lane == 0u) {
                const uint at = t * n_tiles + tile;
                out_am[at] = best;
                reinterpret_cast<device uint*>(out_am)[M * n_tiles + at] = (best_row == 0xFFFFFFFFu) ? 0u : best_row;
            }
            if (most > 0u && (row_mask == 0u || ((row_mask >> t) & 1u) != 0u)) {
                const uint key = simd_max(col_valid ? logit_key(v) : kNoKey);
                if (key != kNoKey) {
                    rank_tile(ranked[t], most, key, lane);
                }
            }
        }
    }
}
#endif
