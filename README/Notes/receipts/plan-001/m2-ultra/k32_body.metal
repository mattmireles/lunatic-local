            // 1. Two halves of sixteen keys: each half is staged, scored against the eight rows of every
            //    warp with the full head, and released; the scores of the thirty-two keys of the step
            //    then sit in shared memory.
            for (uint KH = 0u; KH < 2u; ++KH) {
                for (uint idx4 = t; idx4 < 16u * (FA_HD / 4u); idx4 += 256u) {
                    uint kr = idx4 / (FA_HD / 4u);
                    uint kc = (idx4 % (FA_HD / 4u)) * 4u;
                    uint kp = k0 + KH * 16u + kr;
                    uint kp_phys = (is_seg && kp >= pos0) ? (kv_off + kp) : slot + kp;
                    half4 kv4 = (kp < max_kv)
                        ? *reinterpret_cast<device const half4*>(K_h + (kp_phys * kvw + kvh * FA_HD + kc))
                        : half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(sh_kv + kr * STRIDE_H + kc) = kv4;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_float8x8 s_tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                uint k_sub = sg_h * 8u;
                #pragma unroll
                for (uint ks = 0u; ks < FA_HD / 8u; ++ks) {
                    simdgroup_half8x8 mq, mk;
                    simdgroup_load(mq, sh_q  + q0 * STRIDE_H + ks * 8u,    STRIDE_H, ulong2(0, 0), false);
                    simdgroup_load(mk, sh_kv + k_sub * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_tile, mq, mk, s_tile);
                }
                sh_s[(q0 + tr0) * 33u + (KH * 16u + k_sub + tc0)] = s_tile.thread_elements()[0];
                sh_s[(q0 + tr1) * 33u + (KH * 16u + k_sub + tc1)] = s_tile.thread_elements()[1];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // 3. Warp 0 (`lane = 0..31`, 1 lane per Q row `0..31`!) applies the mask and one online-softmax
            //    update over the thirty-two keys of the step, in key order.
            if (warp == 0u) {
                uint qr = lane;
                uint gt = q_base + qr;
                uint q_pos = pos0 + gt;
                bool is_alt = (l_main > 0u && gt >= l_main);
                float m_new = m_prev;
                if (gt < n_tok) {
                    #pragma unroll
                    for (uint kc = 0u; kc < 32u; ++kc) {
                        uint kp = k0 + kc;
                        bool vis = !is_alt ? (kp <= q_pos) : ((kp <= pos0 + parent_b) || (kp >= pos0 + l_main && kp <= q_pos));
                        float sv = vis ? sh_s[qr * 33u + kc] : -3.4e38f;
                        sh_s[qr * 33u + kc] = sv;
                        m_new = max(m_new, sv);
                    }
                    float alpha = (l_prev > 0.0f) ? exp(m_prev - m_new) : 0.0f;
                    float l_new = l_prev * alpha;
                    #pragma unroll
                    for (uint kc = 0u; kc < 32u; ++kc) {
                        uint kp = k0 + kc;
                        bool vis = !is_alt ? (kp <= q_pos) : ((kp <= pos0 + parent_b) || (kp >= pos0 + l_main && kp <= q_pos));
                        float pv = vis ? exp(sh_s[qr * 33u + kc] - m_new) : 0.0f;
                        l_new += pv;
                        sh_p[qr * 32u + kc] = half(pv);
                    }
                    m_prev = m_new;
                    l_prev = l_new;
                    sh_alpha[qr] = alpha;
                    sh_l[qr]     = l_new;
                } else {
                    sh_alpha[qr] = 0.0f;
                    #pragma unroll
                    for (uint kc = 0u; kc < 32u; ++kc) sh_p[qr * 32u + kc] = 0.0h;
                }
            }

            // The first half of the values, staged while the softmax runs; the second half replaces
            // them once the first half's products are in the accumulators.
            for (uint idx4 = t; idx4 < 16u * (FA_HD / 4u); idx4 += 256u) {
                uint vr = idx4 / (FA_HD / 4u);
                uint vc = (idx4 % (FA_HD / 4u)) * 4u;
                uint vp = k0 + vr;
                uint vp_phys = (is_seg && vp >= pos0) ? (kv_off + vp) : slot + vp;
                half4 vv4 = (vp < max_kv)
                    ? *reinterpret_cast<device const half4*>(V_h + (vp_phys * kvw + kvh * FA_HD + vc))
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sh_kv + vr * STRIDE_H + vc) = vv4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float a_r0 = sh_alpha[q0 + tr0];
            float a_r1 = sh_alpha[q0 + tr1];
            #pragma unroll
            for (uint d8 = 0u; d8 < tiles; ++d8) {
                o_acc[d8].thread_elements()[0] *= a_r0;
                o_acc[d8].thread_elements()[1] *= a_r1;
            }

            // 4. P @ V, the first sixteen keys then the second sixteen, each as the stock step orders them.
            simdgroup_half8x8 mp0, mp1, mp2, mp3;
            simdgroup_load(mp0, sh_p + q0 * 32u + 0u,  32u, ulong2(0, 0), false);
            simdgroup_load(mp1, sh_p + q0 * 32u + 8u,  32u, ulong2(0, 0), false);
            simdgroup_load(mp2, sh_p + q0 * 32u + 16u, 32u, ulong2(0, 0), false);
            simdgroup_load(mp3, sh_p + q0 * 32u + 24u, 32u, ulong2(0, 0), false);
            #pragma unroll
            for (uint d8 = 0u; d8 < tiles; ++d8) {
                simdgroup_half8x8 mv0, mv1;
                simdgroup_load(mv0, sh_kv + 0u * STRIDE_H + d0 + d8 * 8u, STRIDE_H, ulong2(0, 0), false);
                simdgroup_load(mv1, sh_kv + 8u * STRIDE_H + d0 + d8 * 8u, STRIDE_H, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_acc[d8], mp0, mv0, o_acc[d8]);
                simdgroup_multiply_accumulate(o_acc[d8], mp1, mv1, o_acc[d8]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx4 = t; idx4 < 16u * (FA_HD / 4u); idx4 += 256u) {
                uint vr = idx4 / (FA_HD / 4u);
                uint vc = (idx4 % (FA_HD / 4u)) * 4u;
                uint vp = k0 + 16u + vr;
                uint vp_phys = (is_seg && vp >= pos0) ? (kv_off + vp) : slot + vp;
                half4 vv4 = (vp < max_kv)
                    ? *reinterpret_cast<device const half4*>(V_h + (vp_phys * kvw + kvh * FA_HD + vc))
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sh_kv + vr * STRIDE_H + vc) = vv4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint d8 = 0u; d8 < tiles; ++d8) {
                simdgroup_half8x8 mv0, mv1;
                simdgroup_load(mv0, sh_kv + 0u * STRIDE_H + d0 + d8 * 8u, STRIDE_H, ulong2(0, 0), false);
                simdgroup_load(mv1, sh_kv + 8u * STRIDE_H + d0 + d8 * 8u, STRIDE_H, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_acc[d8], mp2, mv0, o_acc[d8]);
                simdgroup_multiply_accumulate(o_acc[d8], mp3, mv1, o_acc[d8]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

