// M5 Ultra isolated repeated-KV decode attention kernels (Plan 003, qwen35 Q4).
// 24 query heads, 4 KV heads (6 queries per KV head), head_dim=256, FP16 KV.
// Baseline layout matches attn_split.metal: device uint K/V = packed half2,
// row [kv_len][n_kv * hd/2], lane reads c*32+lane for c=0..3.
// R queries per warp share each K/V load; grid = (n_heads/R * S) threadgroups
// with split varying fastest like attn_split.metal (wg_id = h*Smax + split),
// so baseline R=1 reads each KV head six separate times (> L2).
#include <metal_stdlib>
using namespace metal;

struct Pc {
    uint kv_len;
    uint S;
    uint n_heads;
    uint n_kv;
    uint hd;
    uint group;      // R query heads per warp
    uint part_warp;  // 2 + 2 * (hd/2) = 258
    float scale;     // 1/sqrt(hd)
};

template <uint R, bool PF>
inline void kv_impl(
    device const float* Q [[buffer(0)]],
    device const uint* K [[buffer(1)]],
    device const uint* V [[buffer(2)]],
    device float* part [[buffer(3)]],
    constant Pc& pc,
    uint wg,
    uint lane,
    uint warp
) {
    const uint hd = pc.hd;
    const uint hd2 = hd >> 1u;
    const uint rep = pc.n_heads / pc.n_kv;
    const uint S = pc.S;
    const uint split = wg % S;
    const uint hg = wg / S;
    const uint h0 = hg * R;
    const uint kvh = h0 / rep;
    const uint kvw2 = pc.n_kv * hd2;
    const uint kvh2 = kvh * hd2;
    const uint pwarp = pc.part_warp;
    const uint kv_len = pc.kv_len;
    const uint chunk = (kv_len + S - 1u) / S;
    const uint p0 = split * chunk;
    if (p0 >= kv_len) {
        if (lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                uint base = ((h0 + r) * S + split) * (8u * pwarp) + warp * pwarp;
                part[base] = -3.4e38f;
                part[base + 1u] = 0.0f;
            }
        }
        return;
    }
    const uint p1 = min(p0 + chunk, kv_len);

    float2 q2[R][4];
    float2 acc2[R][4];
    float m_w[R];
    float l_w[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        const uint qb = (h0 + r) * hd;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            uint d0 = (c * 32u + lane) * 2u;
            q2[r][c] = float2(Q[qb + d0], Q[qb + d0 + 1u]) * pc.scale;
            acc2[r][c] = float2(0.0f);
        }
        m_w[r] = -3.4e38f;
        l_w[r] = 0.0f;
    }

    for (uint p = p0 + warp; p < p1; p += 8u) {
        const uint row_u = p * kvw2 + kvh2 + lane;
        float2 k0 = float2(as_type<half2>(K[row_u]));
        float2 k1 = float2(as_type<half2>(K[row_u + 32u]));
        float2 k2 = float2(as_type<half2>(K[row_u + 64u]));
        float2 k3 = float2(as_type<half2>(K[row_u + 96u]));
        float2 v0, v1, v2, v3;
        if (PF) {
            v0 = float2(as_type<half2>(V[row_u]));
            v1 = float2(as_type<half2>(V[row_u + 32u]));
            v2 = float2(as_type<half2>(V[row_u + 64u]));
            v3 = float2(as_type<half2>(V[row_u + 96u]));
        }
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            float d = 0.0f;
            d = fma(q2[r][0].x, k0.x, fma(q2[r][0].y, k0.y, d));
            d = fma(q2[r][1].x, k1.x, fma(q2[r][1].y, k1.y, d));
            d = fma(q2[r][2].x, k2.x, fma(q2[r][2].y, k2.y, d));
            d = fma(q2[r][3].x, k3.x, fma(q2[r][3].y, k3.y, d));
            float score = simd_sum(d);
            float m_new = max(m_w[r], score);
            float alpha = exp(m_w[r] - m_new);
            float w = exp(score - m_new);
            l_w[r] = l_w[r] * alpha + w;
            m_w[r] = m_new;
            if (PF) {
                acc2[r][0] = fma(float2(w), v0, acc2[r][0] * alpha);
                acc2[r][1] = fma(float2(w), v1, acc2[r][1] * alpha);
                acc2[r][2] = fma(float2(w), v2, acc2[r][2] * alpha);
                acc2[r][3] = fma(float2(w), v3, acc2[r][3] * alpha);
            } else {
                float2 u0 = float2(as_type<half2>(V[row_u]));
                float2 u1 = float2(as_type<half2>(V[row_u + 32u]));
                float2 u2 = float2(as_type<half2>(V[row_u + 64u]));
                float2 u3 = float2(as_type<half2>(V[row_u + 96u]));
                acc2[r][0] = fma(float2(w), u0, acc2[r][0] * alpha);
                acc2[r][1] = fma(float2(w), u1, acc2[r][1] * alpha);
                acc2[r][2] = fma(float2(w), u2, acc2[r][2] * alpha);
                acc2[r][3] = fma(float2(w), u3, acc2[r][3] * alpha);
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        const uint base = ((h0 + r) * S + split) * (8u * pwarp) + warp * pwarp;
        if (lane == 0u) {
            part[base] = m_w[r];
            part[base + 1u] = l_w[r];
        }
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint di = c * 32u + lane;
            part[base + 2u + 2u * di] = acc2[r][c].x;
            part[base + 3u + 2u * di] = acc2[r][c].y;
        }
    }
}

#define KV_KERNEL(NAME, R, PF) \
kernel void NAME( \
    device const float* Q [[buffer(0)]], \
    device const uint* K [[buffer(1)]], \
    device const uint* V [[buffer(2)]], \
    device float* part [[buffer(3)]], \
    constant Pc& pc [[buffer(4)]], \
    uint wg [[threadgroup_position_in_grid]], \
    uint t [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint warp [[simdgroup_index_in_threadgroup]] \
) { (void)t; kv_impl<R, PF>(Q, K, V, part, pc, wg, lane, warp); }

KV_KERNEL(kv_r1_nopref, 1, false)
KV_KERNEL(kv_r1_pf, 1, true)
KV_KERNEL(kv_r2, 2, true)
KV_KERNEL(kv_r3, 3, true)
KV_KERNEL(kv_r6, 6, true)
