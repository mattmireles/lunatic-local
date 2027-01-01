// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7
// LMTL_PUSH: 30
// Split-KV GQA decode attention for the Qwen3.5 fused Q8 attention tail (M5+).
//
// The fused 256-thread `attn.metal` decode keeps one threadgroup per head and
// eight KV warps. At long context that is latency-bound (~30 GB/s of KV), so an
// M5 Ultra decodes a 4B model at 32K context in ~86 ms/token. This pair splits
// the KV range across `S` threadgroups per head (8 warps each) and reduces the
// per-warp online-softmax partials in a second dispatch:
//   SPEC_0 == 0: per-head/per-split/per-warp (m, l, acc) partials.
//   SPEC_0 == 1: reduce partials, apply the sigmoid gate, write F32 B and the
//                Q8_0 attention rows + scales consumed by `attn_output`.
// `pos_buf[0]` is the decode position and `pos_buf[1]` the split count `S`
// (written by `GpuDecode::step`); `pc.meta` is the S_MAX scratch capacity.
#include <metal_stdlib>
using namespace metal;

constexpr constant uint KV_WARPS = 8u;

struct Pc {
    uint op;
    uint pos;
    uint ctx;
    uint n_heads;
    uint n_kv;
    uint hd;
    float scale;
    uint meta; // Smax
};

kernel void main0(
    device const float* A       [[buffer(0)]],
    device float*       B       [[buffer(1)]],
    device uint*        K       [[buffer(2)]],
    device uint*        V       [[buffer(3)]],
    device float*       O       [[buffer(4)]],
    device float*       scr     [[buffer(5)]],
    device const uint*  pos_buf [[buffer(6)]],
    device float*       part    [[buffer(7)]],
    constant Pc&        pc      [[buffer(30)]],
    uint3               wg_id [[threadgroup_position_in_grid]],
    uint                t     [[thread_index_in_threadgroup]],
    uint                lane  [[thread_index_in_simdgroup]],
    uint                warp  [[simdgroup_index_in_threadgroup]]
) {
    const uint hd = pc.hd;
    const uint hd2 = hd >> 1u;
    const uint KV_STRIDE = (hd == 128u) ? 64u : 128u; // float2 entries per warp
    const uint part_warp = 2u + 2u * KV_STRIDE;
    const uint Smax = pc.meta;
#if SPEC_0 == 0
    const uint split = wg_id.x % Smax;
    const uint h = wg_id.x / Smax;
    if (h >= pc.n_heads) return;
    uint S = pos_buf[1];
    if (S == 0u || S > Smax) S = 1u;
    if (split >= S) return;
    const uint pos = pos_buf[0];
    const uint kv_len = pos + 1u;
    const uint chunk = (kv_len + S - 1u) / S;
    const uint p0 = split * chunk;
    if (p0 >= kv_len) {
        if (lane == 0u) {
            const uint b = (h * Smax + split) * (KV_WARPS * part_warp) + warp * part_warp;
            part[b + 1u] = 0.0f;
        }
        return;
    }
    const uint p1 = min(p0 + chunk, kv_len);

    const uint rep = pc.n_heads / pc.n_kv;
    const uint kvh = h / rep;
    const uint kvw2 = pc.n_kv * hd2;
    const uint kvh2 = kvh * hd2;
    const uint q_stride = pc.n_heads * hd;
    const uint qb = h * hd;
    const uint n_pairs = hd2 >> 5u;
    float2 q2[4];
    float2 acc2[4];
    for (uint c = 0u; c < n_pairs; ++c) {
        const uint d0 = (c * 32u + lane) * 2u;
        q2[c] = float2(A[qb + d0], A[qb + d0 + 1u]) * pc.scale;
        acc2[c] = float2(0.0f);
    }
    float m_w = -3.4e38f;
    float l_w = 0.0f;
    uint p = p0 + warp;
    // Two independent KV positions per iteration: both loads issue before the
    // dependent online-softmax updates, preserving the exact per-warp order.
    for (; p + KV_WARPS < p1; p += 2u * KV_WARPS) {
        float2 kb[2][4];
        float2 vb[2][4];
        #pragma unroll
        for (uint b = 0u; b < 2u; ++b) {
            const uint row_u = (p + b * KV_WARPS) * kvw2 + kvh2;
            #pragma unroll
            for (uint c = 0u; c < n_pairs; ++c) {
                kb[b][c] = float2(as_type<half2>(K[row_u + c * 32u + lane]));
                vb[b][c] = float2(as_type<half2>(V[row_u + c * 32u + lane]));
            }
        }
        #pragma unroll
        for (uint b = 0u; b < 2u; ++b) {
            float dot_p = 0.0f;
            #pragma unroll
            for (uint c = 0u; c < n_pairs; ++c) {
                dot_p = fma(q2[c].x, kb[b][c].x, fma(q2[c].y, kb[b][c].y, dot_p));
            }
            const float score = simd_sum(dot_p);
            const float m_new = max(m_w, score);
            const float alpha = exp(m_w - m_new);
            const float w = exp(score - m_new);
            l_w = l_w * alpha + w;
            m_w = m_new;
            #pragma unroll
            for (uint c = 0u; c < n_pairs; ++c) {
                acc2[c] = fma(float2(w), vb[b][c], acc2[c] * alpha);
            }
        }
    }
    for (; p < p1; p += KV_WARPS) {
        const uint row_u = p * kvw2 + kvh2;
        float dot_p = 0.0f;
        for (uint c = 0u; c < n_pairs; ++c) {
            const float2 kv = float2(as_type<half2>(K[row_u + c * 32u + lane]));
            dot_p = fma(q2[c].x, kv.x, fma(q2[c].y, kv.y, dot_p));
        }
        const float score = simd_sum(dot_p);
        const float m_new = max(m_w, score);
        const float alpha = exp(m_w - m_new);
        const float w = exp(score - m_new);
        l_w = l_w * alpha + w;
        m_w = m_new;
        for (uint c = 0u; c < n_pairs; ++c) {
            const float2 vv = float2(as_type<half2>(V[row_u + c * 32u + lane]));
            acc2[c] = fma(float2(w), vv, acc2[c] * alpha);
        }
    }
    const uint base = (h * Smax + split) * (KV_WARPS * part_warp) + warp * part_warp;
    part[base] = m_w;
    part[base + 1u] = l_w;
    for (uint c = 0u; c < n_pairs; ++c) {
        const uint di = c * 32u + lane;
        part[base + 2u + 2u * di] = acc2[c].x;
        part[base + 2u + 2u * di + 1u] = acc2[c].y;
    }
#else
    const uint h = wg_id.x;
    if (h >= pc.n_heads || t >= hd) return;
    uint S = pos_buf[1];
    if (S == 0u || S > Smax) S = 1u;
    const uint kv_len = pos_buf[0] + 1u;
    const uint chunk = (kv_len + S - 1u) / S;
    S = min(S, (kv_len + chunk - 1u) / chunk); // skip splits that start past the KV end
    const uint rep = pc.n_heads / pc.n_kv;
    (void)rep;
    const uint q_stride = pc.n_heads * hd;
    const uint qb = h * hd;
    const uint pair_i = t >> 1u;
    const bool is_odd = (t & 1u) != 0u;
    float m_all = -3.4e38f;
    for (uint s = 0u; s < S; ++s) {
        const uint sb = (h * Smax + s) * (KV_WARPS * part_warp);
        for (uint w = 0u; w < KV_WARPS; ++w) {
            const uint base = sb + w * part_warp;
            if (part[base + 1u] > 0.0f) m_all = max(m_all, part[base]);
        }
    }
    float l_all = 0.0f;
    float o_val = 0.0f;
    for (uint s = 0u; s < S; ++s) {
        const uint sb = (h * Smax + s) * (KV_WARPS * part_warp);
        for (uint w = 0u; w < KV_WARPS; ++w) {
            const uint base = sb + w * part_warp;
            const float l = part[base + 1u];
            if (l > 0.0f) {
                const float e = exp(part[base] - m_all);
                l_all += l * e;
                const float2 p2 = *reinterpret_cast<device const float2*>(part + base + 2u + 2u * pair_i);
                o_val = fma(is_odd ? p2.y : p2.x, e, o_val);
            }
        }
    }
    const float gate = A[q_stride + qb + t];
    const float y = (o_val / l_all) / (1.0f + exp(-gate));
    B[qb + t] = y;
    const float amax = simd_max(fabs(y));
    const float d = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = clamp(int(rint(y * inv)), -127, 127);
    const int q1 = simd_shuffle_xor(q0, 1u);
    const int q2 = simd_shuffle_xor(q0, 2u);
    const int q3 = simd_shuffle_xor(q1, 2u);
    const uint grp_idx = (qb >> 5u) + warp;
    if ((lane & 3u) == 0u) {
        const uint pk = (uint(q0) & 0xFFu)
                      | ((uint(q1) & 0xFFu) << 8u)
                      | ((uint(q2) & 0xFFu) << 16u)
                      | ((uint(q3) & 0xFFu) << 24u);
        O[grp_idx * 8u + (lane >> 2u)] = as_type<float>(pk);
    }
    if (lane == 0u) {
        scr[grp_idx] = d;
    }
#endif
}
