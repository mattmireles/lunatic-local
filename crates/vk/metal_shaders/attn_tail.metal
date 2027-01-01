// LMTL_PUSH: 30
// Qwen3.5 GQA short-tail prefill attention: 4 query heads share each KV head.
//
// One workgroup covers 8 positions x 4 query heads (32 rows) for one KV head.
// SPEC_1=0 stages each K/V tile once and shares it across the four heads.
// SPEC_1=1 reads K/V in place in the simdgroup products and drops two barriers.
// Both keep the stock kernel's K order, online-softmax recurrence and PV order.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 256u
#endif
#ifndef SPEC_1
#define SPEC_1 0u
#endif

constant uint HD = 256u;
constant uint Q_TILE = 8u;
constant uint HEADS_PER_KV = 4u;
constant uint STRIDE_H = HD + 8u;

struct Pc {
    uint op;
    uint pos;
    uint ctx;
    uint n_heads;
    uint n_kv;
    uint hd;
    float scale;
    uint meta;
};

kernel void main0(
    device const float* A       [[buffer(0)]],
    device float*       B       [[buffer(1)]],
    device uint*        K       [[buffer(2)]],
    device uint*        V       [[buffer(3)]],
    device float*       O       [[buffer(4)]],
    device float*       scr     [[buffer(5)]],
    constant Pc&        pc      [[buffer(30)]],
    uint3               wg_id [[threadgroup_position_in_grid]],
    uint                t     [[thread_index_in_threadgroup]],
    uint                lane  [[thread_index_in_simdgroup]],
    uint                warp  [[simdgroup_index_in_threadgroup]]
) {
    (void)B;
    (void)scr;
    if (pc.hd != HD || pc.n_heads != pc.n_kv * HEADS_PER_KV) return;

    const uint n_tok = pc.meta & 0xFFFFu;
    const uint pos0 = pc.pos;
    const uint q_base = wg_id.x / pc.n_kv * Q_TILE;
    const uint kvh = wg_id.x % pc.n_kv;
    if (q_base >= n_tok) return;

    const uint sg_q = warp >> 1u; // query head within this KV group
    const uint sg_h = warp & 1u;  // key-row half / output-column half
    const uint h = kvh * HEADS_PER_KV + sg_q;
    const uint q_stride = pc.n_heads * HD;
    const uint kvw = pc.n_kv * HD;

    threadgroup half  sh_q[HEADS_PER_KV * Q_TILE * STRIDE_H];
#if SPEC_1 == 0
    threadgroup half  sh_kv[16u * STRIDE_H];
#endif
    threadgroup float sh_s[HEADS_PER_KV * Q_TILE * 17u];
    threadgroup half  sh_p[HEADS_PER_KV * Q_TILE * 16u];
    threadgroup float sh_alpha[HEADS_PER_KV * Q_TILE];
    threadgroup float sh_l[HEADS_PER_KV * Q_TILE];

    // Same half4 coalescing as the stock kernel, laid out as [head][row][dim].
    for (uint idx4 = t; idx4 < HEADS_PER_KV * Q_TILE * (HD / 4u); idx4 += 256u) {
        const uint hh = idx4 / (Q_TILE * (HD / 4u));
        const uint qr = (idx4 / (HD / 4u)) % Q_TILE;
        const uint qc = (idx4 % (HD / 4u)) * 4u;
        const uint gt = q_base + qr;
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(
            sh_q + (hh * Q_TILE + qr) * STRIDE_H + qc);
        if (gt < n_tok) {
            const uint at = (gt * 2u * q_stride) + (kvh * HEADS_PER_KV + hh) * HD + qc;
            *dst = half4(*reinterpret_cast<device const float4*>(A + at) * pc.scale);
        } else {
            *dst = half4(0.0h);
        }
    }

    // Discover the 8x8 fragment row/column mapping once, as the stock kernel does.
    if (t < 64u) sh_s[t] = float(t);
    if (t < HEADS_PER_KV * Q_TILE) {
        sh_l[t] = 0.0f;
        sh_alpha[t] = -3.4e38f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 idx_m;
    simdgroup_load(idx_m, sh_s, 8u, ulong2(0, 0), false);
    const uint rc0 = uint(idx_m.thread_elements()[0]);
    const uint rc1 = uint(idx_m.thread_elements()[1]);
    const uint tr0 = rc0 >> 3u, tc0 = rc0 & 7u;
    const uint tr1 = rc1 >> 3u, tc1 = rc1 & 7u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint tiles = HD / 16u;
    simdgroup_float8x8 o_acc[tiles];
    #pragma unroll
    for (uint d8 = 0u; d8 < tiles; ++d8) {
        o_acc[d8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_prev = -3.4e38f;
    float l_prev = 0.0f;
    const uint max_q_tok = min(q_base + Q_TILE - 1u, n_tok - 1u);
    const uint max_kv = pos0 + max_q_tok + 1u;
    device const half* K_h = reinterpret_cast<device const half*>(K);
    device const half* V_h = reinterpret_cast<device const half*>(V);
    const uint k_sub = sg_h * 8u;
    const uint d0 = sg_h * (HD / 2u);
    const uint out_row = sg_q * Q_TILE;

    for (uint k0 = 0u; k0 < max_kv; k0 += 16u) {
        const bool full_tile = k0 + 16u <= max_kv;
#if SPEC_1 == 0
        // Stage K once per KV head; all four query heads reuse these rows.
        for (uint idx4 = t; idx4 < 16u * (HD / 4u); idx4 += 256u) {
            const uint kr = idx4 / (HD / 4u);
            const uint kc = (idx4 % (HD / 4u)) * 4u;
            const uint kp = k0 + kr;
            const half4 kv4 = (kp < max_kv)
                ? *reinterpret_cast<device const half4*>(K_h + kp * kvw + kvh * HD + kc)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sh_kv + kr * STRIDE_H + kc) = kv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
        // Q @ K^T. Each row keeps the stock kernel's dimension order and tile size.
        simdgroup_float8x8 s_tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint ks = 0u; ks < HD / 8u; ++ks) {
            simdgroup_half8x8 mq, mk;
            simdgroup_load(mq, sh_q + out_row * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
#if SPEC_1 == 0
            simdgroup_load(mk, sh_kv + k_sub * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
#else
            if (full_tile) {
                simdgroup_load(mk, K_h + (k0 + k_sub) * kvw + kvh * HD + ks * 8u, kvw, ulong2(0, 0), true);
            } else {
                // The fragment's logical layout is the same for a transposed
                // load: element e is (row tr, col tc). Bounds-check rows so a
                // partial tile never reads past the valid KV prefix.
                const uint valid = max_kv - k0;
                // transpose=true: logical row is the K dimension and logical
                // column is the key. Keep the same 8x8 fragment coordinates
                // the hardware load would produce.
                const uint kk0 = k_sub + tc0, kk1 = k_sub + tc1;
                mk.thread_elements()[0] = (kk0 < valid)
                    ? K_h[(k0 + kk0) * kvw + kvh * HD + ks * 8u + tr0]
                    : half(0.0h);
                mk.thread_elements()[1] = (kk1 < valid)
                    ? K_h[(k0 + kk1) * kvw + kvh * HD + ks * 8u + tr1]
                    : half(0.0h);
            }
#endif
            simdgroup_multiply_accumulate(s_tile, mq, mk, s_tile);
        }
        sh_s[(out_row + tr0) * 17u + (k_sub + tc0)] = s_tile.thread_elements()[0];
        sh_s[(out_row + tr1) * 17u + (k_sub + tc1)] = s_tile.thread_elements()[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Four warps each own one head's eight rows; lanes 0..7 are the rows.
        if (sg_h == 0u && lane < Q_TILE) {
            const uint qr = lane;
            const uint q_pos = pos0 + q_base + qr;
            float m_new = m_prev;
            #pragma unroll
            for (uint kc = 0u; kc < 16u; ++kc) {
                const uint kp = k0 + kc;
                const bool vis = kp <= q_pos;
                const float sv = vis ? sh_s[(out_row + qr) * 17u + kc] : -3.4e38f;
                sh_s[(out_row + qr) * 17u + kc] = sv;
                m_new = max(m_new, sv);
            }
            const float alpha = (l_prev > 0.0f) ? exp(m_prev - m_new) : 0.0f;
            float l_new = l_prev * alpha;
            #pragma unroll
            for (uint kc = 0u; kc < 16u; ++kc) {
                const uint kp = k0 + kc;
                const bool vis = kp <= q_pos;
                const float pv = vis ? exp(sh_s[(out_row + qr) * 17u + kc] - m_new) : 0.0f;
                l_new += pv;
                sh_p[(out_row + qr) * 16u + kc] = half(pv);
            }
            m_prev = m_new;
            l_prev = l_new;
            sh_alpha[out_row + qr] = alpha;
            sh_l[out_row + qr] = l_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a_r0 = sh_alpha[out_row + tr0];
        const float a_r1 = sh_alpha[out_row + tr1];
        #pragma unroll
        for (uint d8 = 0u; d8 < tiles; ++d8) {
            o_acc[d8].thread_elements()[0] *= a_r0;
            o_acc[d8].thread_elements()[1] *= a_r1;
        }
#if SPEC_1 == 0
        for (uint idx4 = t; idx4 < 16u * (HD / 4u); idx4 += 256u) {
            const uint vr = idx4 / (HD / 4u);
            const uint vc = (idx4 % (HD / 4u)) * 4u;
            const uint vp = k0 + vr;
            const half4 vv4 = (vp < max_kv)
                ? *reinterpret_cast<device const half4*>(V_h + vp * kvw + kvh * HD + vc)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sh_kv + vr * STRIDE_H + vc) = vv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
        // P @ V. The two key-row halves use the same stock half-width split.
        simdgroup_half8x8 mp0, mp1;
        simdgroup_load(mp0, sh_p + out_row * 16u + 0u, 16u, ulong2(0, 0), false);
        simdgroup_load(mp1, sh_p + out_row * 16u + 8u, 16u, ulong2(0, 0), false);
        #pragma unroll
        for (uint d8 = 0u; d8 < tiles; ++d8) {
            simdgroup_half8x8 mv0, mv1;
#if SPEC_1 == 0
            simdgroup_load(mv0, sh_kv + 0u * STRIDE_H + d0 + d8 * 8u, STRIDE_H, ulong2(0, 0), false);
            simdgroup_load(mv1, sh_kv + 8u * STRIDE_H + d0 + d8 * 8u, STRIDE_H, ulong2(0, 0), false);
#else
            if (full_tile) {
                simdgroup_load(mv0, V_h + (k0 + 0u) * kvw + kvh * HD + d0 + d8 * 8u, kvw, ulong2(0, 0), false);
                simdgroup_load(mv1, V_h + (k0 + 8u) * kvw + kvh * HD + d0 + d8 * 8u, kvw, ulong2(0, 0), false);
            } else {
                const uint valid = max_kv - k0;
                mv0.thread_elements()[0] = (tr0 < valid)
                    ? V_h[(k0 + tr0) * kvw + kvh * HD + d0 + d8 * 8u + tc0]
                    : half(0.0h);
                mv0.thread_elements()[1] = (tr1 < valid)
                    ? V_h[(k0 + tr1) * kvw + kvh * HD + d0 + d8 * 8u + tc1]
                    : half(0.0h);
                mv1.thread_elements()[0] = (8u + tr0 < valid)
                    ? V_h[(k0 + 8u + tr0) * kvw + kvh * HD + d0 + d8 * 8u + tc0]
                    : half(0.0h);
                mv1.thread_elements()[1] = (8u + tr1 < valid)
                    ? V_h[(k0 + 8u + tr1) * kvw + kvh * HD + d0 + d8 * 8u + tc1]
                    : half(0.0h);
            }
#endif
            simdgroup_multiply_accumulate(o_acc[d8], mp0, mv0, o_acc[d8]);
            simdgroup_multiply_accumulate(o_acc[d8], mp1, mv1, o_acc[d8]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device half* O_h = reinterpret_cast<device half*>(O);
    const uint gr0 = q_base + tr0;
    const uint gr1 = q_base + tr1;
    const float inv0 = (gr0 < n_tok && sh_l[out_row + tr0] > 0.0f) ? (1.0f / sh_l[out_row + tr0]) : 0.0f;
    const float inv1 = (gr1 < n_tok && sh_l[out_row + tr1] > 0.0f) ? (1.0f / sh_l[out_row + tr1]) : 0.0f;
    #pragma unroll
    for (uint d8 = 0u; d8 < tiles; ++d8) {
        const uint col0 = d0 + d8 * 8u + tc0;
        const uint col1 = d0 + d8 * 8u + tc1;
        if (gr0 < n_tok) {
            const float gate = A[(gr0 * 2u + 1u) * q_stride + h * HD + col0];
            const float sig = 1.0f / (1.0f + exp(-gate));
            O_h[(gr0 * pc.n_heads + h) * HD + col0] = half(o_acc[d8].thread_elements()[0] * inv0 * sig);
        }
        if (gr1 < n_tok) {
            const float gate = A[(gr1 * 2u + 1u) * q_stride + h * HD + col1];
            const float sig = 1.0f / (1.0f + exp(-gate));
            O_h[(gr1 * pc.n_heads + h) * HD + col1] = half(o_acc[d8].thread_elements()[1] * inv1 * sig);
        }
    }
}