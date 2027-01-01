    // Paired-head decode (SPEC_3 = 2 or 4): one threadgroup of 256 threads serves that many query
    // heads that share a key-value head (op 3, 256-wide), reading each key and value row once for
    // all of them. Every head's dot, its online-softmax updates and its accumulator run exactly as
    // they do in the one-head threadgroup above (the same positions in the same order, the same
    // staging batch if any), so each head's result is the one-head threadgroup's; the merge of the
    // eight warps' partials and the gated-Q8 epilogue then run once per head.
#if defined(SPEC_3) && SPEC_3 > 1u && SPEC_1 == 3u && SPEC_0 == 256u
    if (fuse_sigq && !is_pf && !is_df && !batch_row) {
        constexpr uint G = SPEC_3;
        constexpr uint PAIRS = 4u;
        uint hd = pc.hd;
        uint h0 = wg_id.x * G;
        uint rep = pc.n_heads / pc.n_kv;
        if (h0 + G > pc.n_heads || (h0 % rep) + G > rep) return;
        uint kvh = h0 / rep;
        uint kvh2 = kvh * (hd >> 1u);
        uint kv_len = eff_pos + 1u;
        uint kv_start = 0u;
        uint q_stride = pc.n_heads * hd;

        float2 q2[G][PAIRS];
        float2 acc2[G][PAIRS];
        float m_w[G], l_w[G];
        #pragma unroll
        for (uint g = 0u; g < G; ++g) {
            uint qb = (h0 + g) * hd;
            #pragma unroll
            for (uint c = 0u; c < PAIRS; ++c) {
                uint d0 = (c * 32u + lane) * 2u;
                q2[g][c] = float2(A[qb + d0], A[qb + d0 + 1u]) * pc.scale;
                acc2[g][c] = float2(0.0f);
            }
            m_w[g] = -3.4e38f;
            l_w[g] = 0.0f;
        }
        uint cursor = kv_start + warp;
#if defined(SPEC_2) && SPEC_2 > 1u
        constexpr uint batch = SPEC_2;
        for (; cursor + (batch - 1u) * KV_WARPS < kv_len; cursor += batch * KV_WARPS) {
            float scores[batch][G];
            half2 values[batch][PAIRS];
            #pragma unroll
            for (uint i = 0u; i < batch; ++i) {
                uint base = (cursor + i * KV_WARPS) * kvw2 + kvh2 + lane;
                half2 k[PAIRS];
                #pragma unroll
                for (uint c = 0u; c < PAIRS; ++c) {
                    k[c] = as_type<half2>(K[base + c * 32u]);
                    values[i][c] = as_type<half2>(V[base + c * 32u]);
                }
                #pragma unroll
                for (uint g = 0u; g < G; ++g) {
                    float d = 0.0f;
                    #pragma unroll
                    for (uint c = 0u; c < PAIRS; ++c) {
                        float2 kk = float2(k[c]);
                        d = fma(q2[g][c].x, kk.x, fma(q2[g][c].y, kk.y, d));
                    }
                    scores[i][g] = simd_sum(d);
                }
            }
            #pragma unroll
            for (uint i = 0u; i < batch; ++i) {
                #pragma unroll
                for (uint g = 0u; g < G; ++g) {
                    float next = max(m_w[g], scores[i][g]);
                    float alpha = exp(m_w[g] - next);
                    float w = exp(scores[i][g] - next);
                    l_w[g] = l_w[g] * alpha + w;
                    m_w[g] = next;
                    #pragma unroll
                    for (uint c = 0u; c < PAIRS; ++c) {
                        acc2[g][c] = fma(float2(w), float2(values[i][c]), acc2[g][c] * alpha);
                    }
                }
            }
        }
#endif
        for (uint p = cursor; p < kv_len; p += KV_WARPS) {
            uint row_u = p * kvw2 + kvh2;
            half2 k[PAIRS], v[PAIRS];
            #pragma unroll
            for (uint c = 0u; c < PAIRS; ++c) {
                k[c] = as_type<half2>(K[row_u + c * 32u + lane]);
                v[c] = as_type<half2>(V[row_u + c * 32u + lane]);
            }
            #pragma unroll
            for (uint g = 0u; g < G; ++g) {
                float dot_p = 0.0f;
                #pragma unroll
                for (uint c = 0u; c < PAIRS; ++c) {
                    float2 kk = float2(k[c]);
                    dot_p = fma(q2[g][c].x, kk.x, fma(q2[g][c].y, kk.y, dot_p));
                }
                float score = simd_sum(dot_p);
                float m_new = max(m_w[g], score);
                float alpha = exp(m_w[g] - m_new);
                float w     = exp(score - m_new);
                l_w[g] = l_w[g] * alpha + w;
                m_w[g] = m_new;
                #pragma unroll
                for (uint c = 0u; c < PAIRS; ++c) {
                    acc2[g][c] = fma(float2(w), float2(v[c]), acc2[g][c] * alpha);
                }
            }
        }

        threadgroup float*  sh_m = sh_alpha;
        threadgroup float2* sh_o = reinterpret_cast<threadgroup float2*>(sh_q);
        #pragma unroll
        for (uint g = 0u; g < G; ++g) {
            if (lane == 0u) {
                sh_m[warp] = m_w[g];
                sh_l[warp] = l_w[g];
            }
            for (uint c = 0u; c < PAIRS; ++c) {
                sh_o[warp * KV_STRIDE + c * 32u + lane] = acc2[g][c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t < hd) {
                float m_all = -3.4e38f;
                #pragma unroll
                for (uint w = 0u; w < KV_WARPS; ++w) {
                    if (sh_l[w] > 0.0f) m_all = max(m_all, sh_m[w]);
                }
                float l_all = 0.0f;
                float o_val = 0.0f;
                uint pair_i = t >> 1u;
                bool is_odd = (t & 1u) != 0u;
                #pragma unroll
                for (uint w = 0u; w < KV_WARPS; ++w) {
                    if (sh_l[w] > 0.0f) {
                        float e_w = exp(sh_m[w] - m_all);
                        l_all += sh_l[w] * e_w;
                        float2 p2 = sh_o[w * KV_STRIDE + pair_i];
                        o_val = fma(is_odd ? p2.y : p2.x, e_w, o_val);
                    }
                }
                uint qb = (h0 + g) * hd;
                float y = (o_val / l_all) / (1.0f + exp(-A[q_stride + qb + t]));
                B[qb + t] = y;
                float amax = simd_max(fabs(y));
                float d    = amax * (1.0f / 127.0f);
                float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int q0 = clamp(int(rint(y * inv)), -127, 127);
                int q1 = simd_shuffle_xor(q0, 1u);
                int q2_ = simd_shuffle_xor(q0, 2u);
                int q3 = simd_shuffle_xor(q1, 2u);
                uint grp_idx = (qb >> 5u) + warp;
                if ((lane & 3u) == 0u) {
                    uint pk = (uint(q0) & 0xFFu)
                            | ((uint(q1) & 0xFFu) << 8u)
                            | ((uint(q2_) & 0xFFu) << 16u)
                            | ((uint(q3) & 0xFFu) << 24u);
                    O[grp_idx * 8u + (lane >> 2u)] = as_type<float>(pk);
                }
                if (lane == 0u) {
                    scr[grp_idx] = d;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
#endif

