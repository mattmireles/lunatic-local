// Prototype v1: causal GQA prefill attention (head dim 256) with Metal 4 `matmul2d` on the Neural
// Accelerators. One threadgroup (4 simdgroups, 128 threads) per (head, 32-query tile); 64 keys per
// step; Q, K and V are read straight from device memory; the scores go through 8 KiB of threadgroup
// memory for the softmax and P returns to the matmul as its transpose in 4 KiB.
// Buffers: 0 = Q (float, [tok][n_heads * 256]), 1 = K (half rows [pos][n_kv * 256] as uint),
// 2 = V (same), 3 = O (half, [tok][n_heads * 256]), 4 = Q as half (scratch, [tok][n_heads * 256]),
// 5 = (n_tok, n_heads, n_kv, ctx), 6 = (pos0 | 0, scale as float bits).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

kernel void fa_nax(
    device const float* Qf,
    device const uint*   Kin,
    device const uint*   Vin,
    device half*         O,
    device half*         Qh,
    constant uint4&      n,
    constant uint2&      p,
    device float*        dbg,
    uint3                wg   [[threadgroup_position_in_grid]],
    uint                 t    [[thread_index_in_threadgroup]],
    uint                 sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint HD = 256u;
    constexpr uint KT = 64u;   // keys per step
    uint n_tok = n.x, n_heads = n.y, n_kv = n.z, ctx = n.w;
    uint pos0  = p.x;
    float scale = as_type<float>(p.y);
    uint q_tile = wg.x;
    uint h      = wg.y;
    uint q0     = q_tile * 32u;
    if (q0 >= n_tok) return;
    uint kvh   = h / (n_heads / n_kv);
    uint kvw   = n_kv * HD;
    uint qrow  = n_heads * HD;
    uint max_kv = min(ctx, pos0 + min(q0 + 32u, n_tok));

    device const half* K_h = reinterpret_cast<device const half*>(Kin);
    device const half* V_h = reinterpret_cast<device const half*>(Vin);
    device half* K_m = const_cast<device half*>(K_h);
    device half* V_m = const_cast<device half*>(V_h);

    threadgroup float sh_s [32u * 64u];   // scores, [query][key]
    threadgroup half  sh_p [32u * 64u];   // probabilities, [query][key], 64 keys contiguous
    threadgroup float sh_rm[32u * 4u];    // per-row partial maxima over the 4 key quarters
    threadgroup float sh_rs[32u * 4u];    // per-row partial sums
    threadgroup float sh_m [32u];
    threadgroup float sh_l [32u];
    threadgroup float sh_a [32u];

    // Q as scaled half, into scratch.
    for (uint idx = t; idx < 32u * HD; idx += 128u) {
        uint r = idx / HD, c = idx % HD;
        uint g = q0 + r;
        Qh[g * qrow + h * HD + c] = (g < n_tok) ? half(Qf[g * qrow + h * HD + c] * scale) : 0.0h;
    }
    if (t < 32u) { sh_m[t] = -3.4e38f; sh_l[t] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    constexpr auto descS = mpp::tensor_ops::matmul2d_descriptor(32, 64, 256, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto descP = mpp::tensor_ops::matmul2d_descriptor(32, 32, 32, false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<descS, execution_simdgroups<4>> opS;
    mpp::tensor_ops::matmul2d<descP, execution_simdgroup> opP;

    float acc[2][32];
    uint2 pv_coord[2][32];
    auto tA0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sh_p, dextents<int32_t, 2>(32, 32), array<int32_t, 2>{1, 64});
    #pragma unroll
    for (uint k = 0; k < 2; ++k) {
        #pragma unroll
        for (uint i = 0; i < 32; ++i) acc[k][i] = 0.0f;
    }

    device half* q_ptr = Qh + ulong(q0) * qrow + h * HD;
    for (uint k0 = 0; k0 < max_kv; k0 += KT) {
        uint valid = min(KT, max_kv - k0);
        // 1. S = Q K^T over the 4 simdgroups; every lane stores its elements with the mask applied.
        {
            auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                q_ptr, dextents<int32_t, 2>(int(HD), 32), array<int32_t, 2>{1, int(qrow)});
            auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                K_m + ulong(k0) * kvw + kvh * HD, dextents<int32_t, 2>(int(HD), int(valid)), array<int32_t, 2>{1, int(kvw)});
            auto S = opS.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
            opS.run(tQ, tK, S);
            for (uint16_t i = 0; i < S.get_capacity(); ++i) {
                if (S.is_valid_element(i)) {
                    auto c = S.get_multidimensional_index(i);
                    uint key = uint(c[0]), qr = uint(c[1]);
                    uint q = q0 + qr;
                    bool vis = (k0 + key <= pos0 + q) && (key < valid) && (q < n_tok);
                    sh_s[qr * KT + key] = vis ? S[i] : -3.4e38f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 == 0u && wg.x == 0u && wg.y == 0u && dbg != nullptr) {
            for (uint i = t; i < 32u * 64u; i += 128u) dbg[i] = sh_s[i];
        }

        // 2. Softmax: 4 threads per query row, each over 16 keys.
        {
            uint r  = t >> 2;
            uint kq = t & 3u;
            float mx = -3.4e38f;
            for (uint j = 0; j < 16u; ++j) mx = max(mx, sh_s[r * KT + kq * 16u + j]);
            sh_rm[r * 4u + kq] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((t & 3u) == 0u) {
            uint r = t >> 2;
            float m_new = max(max(sh_rm[r * 4u], sh_rm[r * 4u + 1u]), max(sh_rm[r * 4u + 2u], sh_rm[r * 4u + 3u]));
            m_new = max(m_new, sh_m[r]);
            float a = (sh_l[r] > 0.0f) ? exp(sh_m[r] - m_new) : 0.0f;
            sh_m[r] = m_new;
            sh_a[r] = a;
            sh_l[r] = sh_l[r] * a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            uint r  = t >> 2;
            uint kq = t & 3u;
            float m_new = sh_m[r];
            float lsum = 0.0f;
            for (uint j = 0; j < 16u; ++j) {
                uint key = kq * 16u + j;
                float pv = exp(sh_s[r * KT + key] - m_new);
                lsum += pv;
                sh_p[r * 64u + key] = half(pv);
            }
            sh_rs[r * 4u + kq] = lsum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((t & 3u) == 0u) {
            uint r = t >> 2;
            sh_l[r] += sh_rs[r * 4u] + sh_rs[r * 4u + 1u] + sh_rs[r * 4u + 2u] + sh_rs[r * 4u + 3u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 == 0u && wg.x == 0u && wg.y == 0u && dbg != nullptr && t < 32u) {
            uint r = t;
            for (uint key = 0; key < 8u; ++key) dbg[40000u + r * 8u + key] = float(sh_p[r * 64u + key]);
            dbg[41000u + r] = sh_m[r]; dbg[42000u + r] = sh_l[r];
        }
        // 3. O += P V: each simdgroup owns 64 output channels, two 32-channel tiles, in two key halves.
        #pragma unroll
        for (uint k = 0; k < 2; ++k) {
            auto Co = opP.get_destination_cooperative_tensor<decltype(tA0), decltype(tA0), float>();
            for (uint16_t i = 0; i < Co.get_capacity(); ++i) {
                if (Co.is_valid_element(i)) {
                    auto c = Co.get_multidimensional_index(i);
                    if (k0 == 0u) pv_coord[k][i] = uint2(uint(c[0]), uint(c[1]));
                    Co[i] = acc[k][i] * sh_a[pv_coord[k][i].y];
                }
            }
            #pragma unroll
            for (uint kg = 0; kg < 2; ++kg) {
                uint vvalid = (valid > kg * 32u) ? min(32u, valid - kg * 32u) : 0u;
                if (vvalid == 0u) break;
                auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                    sh_p + kg * 32u, dextents<int32_t, 2>(32, 32), array<int32_t, 2>{1, 64});
                auto tV = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    V_m + ulong(k0 + kg * 32u) * kvw + kvh * HD + sg * 64u + k * 32u,
                    dextents<int32_t, 2>(32, int(vvalid)), array<int32_t, 2>{1, int(kvw)});
                opP.run(tA, tV, Co);
            }
            for (uint16_t i = 0; i < Co.get_capacity(); ++i) {
                if (Co.is_valid_element(i)) acc[k][i] = Co[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (wg.x == 0u && wg.y == 0u && dbg != nullptr) {
        for (uint k = 0; k < 2; ++k) for (uint16_t i = 0; i < 32; ++i)
            dbg[(sg * 2 + k) * 128 + i * 4 + (t & 31u) * 0 + ((t & 31u) % 1u)] = 0.0f;  // placeholder (unused)
        // per lane: [k][i] -> (c, m, acc) packed as three floats at dbg[((sg*2+k)*32 + (t&31))*3 + {0,1,2}]
        for (uint k = 0; k < 2; ++k) {
            for (uint16_t i = 0; i < 32; ++i) {
                uint base = (((sg * 2u + k) * 32u + (t & 31u)) * 32u + i) * 4u;
                dbg[base] = float(pv_coord[k][i].x);
                dbg[base + 1] = float(pv_coord[k][i].y);
                dbg[base + 2] = acc[k][i];
                dbg[base + 3] = float(i);
            }
        }
    }
    // 4. Normalize and store.
    #pragma unroll
    for (uint k = 0; k < 2; ++k) {
        #pragma unroll
        for (uint16_t i = 0; i < 32; ++i) {
            uint m = pv_coord[k][i].y, c = pv_coord[k][i].x;
            uint q = q0 + m;
            if (q < n_tok && sh_l[m] > 0.0f) {
                O[ulong(q) * qrow + h * HD + sg * 64u + k * 32u + c] = half(acc[k][i] / sh_l[m]);
            }
        }
    }
}
