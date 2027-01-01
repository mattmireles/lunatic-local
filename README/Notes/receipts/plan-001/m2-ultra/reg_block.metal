        // Register-resident prefill (SPEC_4 = 1): a threadgroup of 256 threads covers 64 query rows
        // of one head, eight rows a simdgroup, and each simdgroup owns its eight rows end to end:
        // the query rows stay in its registers as matrix tiles, and the scores and the probabilities
        // pass through shared memory only inside the simdgroup. Every row's sums run in the order
        // the 32-row tile above uses them (the query-key dot over the head in steps of eight, the
        // softmax over the sixteen keys of a step in order, the value products of the first eight
        // keys and then of the second eight), so the outputs are the same bits.
#if defined(SPEC_4) && SPEC_4 == 1u
        if (FA_HD == 256u) {
            constexpr uint R_TILE = 64u;
            constexpr uint D_TILES = FA_HD / 8u;
            uint q_base64 = q_tile * R_TILE;
            if (q_base64 >= n_tok) return;
            uint q0r = warp * 8u;
            uint row0 = q_base64 + q0r;
            // Row factors and sums: rows 0..31 in `sh_alpha` and `sh_l`, rows 32..63 in `sh_s`.
            #define ROW_FACTOR(r) ((r) < 32u ? sh_alpha[(r)] : sh_s[(r) - 32u])
            #define ROW_SUM(r) ((r) < 32u ? sh_l[(r)] : sh_s[32u + (r) - 32u])

            // Scratch inside the memory the stock tile already asks for. In `sh_q`'s 16,896 bytes:
            // the scores, 64 rows of 17 floats (4,352 B); then the probabilities, 64 rows of 16 halves
            // (2,048 B); then eight diagonal tiles of row factors (2,048 B). The row factors and sums
            // of rows 0..31 live in `sh_alpha` and `sh_l`, those of rows 32..63 at the start of `sh_s`.
            threadgroup char* qbytes = reinterpret_cast<threadgroup char*>(sh_q);
            threadgroup float* sc = reinterpret_cast<threadgroup float*>(qbytes);
            threadgroup half* pr = reinterpret_cast<threadgroup half*>(qbytes + 4352u);
            threadgroup float* diag = reinterpret_cast<threadgroup float*>(qbytes + 6400u) + warp * 64u;

            // Where this thread's two elements of an 8x8 tile of halves lie (the float tile's are
            // `tr0, tc0` and `tr1, tc1`, found above).
            if (t < 64u) sh_kv[t] = half(t);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_half8x8 idx_h;
            simdgroup_load(idx_h, sh_kv, 8u, ulong2(0, 0), false);
            uint hc0 = uint(idx_h.thread_elements()[0]);
            uint hc1 = uint(idx_h.thread_elements()[1]);
            uint hr0 = hc0 >> 3u, hcx0 = hc0 & 7u;
            uint hr1 = hc1 >> 3u, hcx1 = hc1 & 7u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // The eight query rows, scaled and rounded to 16 bits as the stock tile loads them.
            simdgroup_half8x8 q_reg[D_TILES];
            #pragma unroll
            for (uint d = 0u; d < D_TILES; ++d) {
                bool live0 = row0 + hr0 < n_tok;
                bool live1 = row0 + hr1 < n_tok;
                float v0 = live0 ? A[((seg_off + row0 + hr0) * (gated ? 2u : 1u) * q_stride) + h * FA_HD + d * 8u + hcx0] * pc.scale : 0.0f;
                float v1 = live1 ? A[((seg_off + row0 + hr1) * (gated ? 2u : 1u) * q_stride) + h * FA_HD + d * 8u + hcx1] * pc.scale : 0.0f;
                q_reg[d] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                q_reg[d].thread_elements()[0] = half(v0);
                q_reg[d].thread_elements()[1] = half(v1);
            }

            simdgroup_float8x8 o_reg[D_TILES];
            #pragma unroll
            for (uint d = 0u; d < D_TILES; ++d) {
                o_reg[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            float m_prev = -3.4e38f; // lanes 0..7: the running state of the row `lane` of this simdgroup
            float l_prev = 0.0f;
            float row_alpha = 1.0f;

            uint max_q_tok = min(q_base64 + R_TILE - 1u, n_tok - 1u);
            uint max_kv = (l_main > 0u) ? (pos0 + n_tok) : (pos0 + max_q_tok + 1u);
            device const half* K_h = reinterpret_cast<device const half*>(K);
            device const half* V_h = reinterpret_cast<device const half*>(V);

            for (uint k0 = 0u; k0 < max_kv; k0 += 16u) {
                // 1. Sixteen keys, staged once for every simdgroup.
                for (uint idx4 = t; idx4 < 16u * (FA_HD / 4u); idx4 += 256u) {
                    uint kr = idx4 / (FA_HD / 4u);
                    uint kc = (idx4 % (FA_HD / 4u)) * 4u;
                    uint kp = k0 + kr;
                    uint kp_phys = (is_seg && kp >= pos0) ? (kv_off + kp) : slot + kp;
                    half4 kv4 = (kp < max_kv)
                        ? *reinterpret_cast<device const half4*>(K_h + (kp_phys * kvw + kvh * FA_HD + kc))
                        : half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(sh_kv + kr * STRIDE_H + kc) = kv4;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 2. The scores of this simdgroup's eight rows with all sixteen keys: the dot over
                //    the head in steps of eight, as the stock tile accumulates it.
                simdgroup_float8x8 s_tile[2];
                s_tile[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                s_tile[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (uint ks = 0u; ks < D_TILES; ++ks) {
                    simdgroup_half8x8 mk0, mk1;
                    simdgroup_load(mk0, sh_kv + 0u * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
                    simdgroup_load(mk1, sh_kv + 8u * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_tile[0], q_reg[ks], mk0, s_tile[0]);
                    simdgroup_multiply_accumulate(s_tile[1], q_reg[ks], mk1, s_tile[1]);
                }
                sc[(q0r + tr0) * 17u + tc0] = s_tile[0].thread_elements()[0];
                sc[(q0r + tr1) * 17u + tc1] = s_tile[0].thread_elements()[1];
                sc[(q0r + tr0) * 17u + 8u + tc0] = s_tile[1].thread_elements()[0];
                sc[(q0r + tr1) * 17u + 8u + tc1] = s_tile[1].thread_elements()[1];
                simdgroup_barrier(mem_flags::mem_threadgroup);

                // 3. The online softmax of the simdgroup's rows, one lane a row, in the stock order.
                if (lane < 8u) {
                    uint qr = q0r + lane;
                    uint gt = q_base64 + qr;
                    uint q_pos = pos0 + gt;
                    bool is_alt = (l_main > 0u && gt >= l_main);
                    float m_new = m_prev;
                    if (gt < n_tok) {
                        #pragma unroll
                        for (uint kc = 0u; kc < 16u; ++kc) {
                            uint kp = k0 + kc;
                            bool vis = !is_alt ? (kp <= q_pos) : ((kp <= pos0 + parent_b) || (kp >= pos0 + l_main && kp <= q_pos));
                            float sv = vis ? sc[qr * 17u + kc] : -3.4e38f;
                            sc[qr * 17u + kc] = sv;
                            m_new = max(m_new, sv);
                        }
                        float alpha = (l_prev > 0.0f) ? exp(m_prev - m_new) : 0.0f;
                        float l_new = l_prev * alpha;
                        #pragma unroll
                        for (uint kc = 0u; kc < 16u; ++kc) {
                            uint kp = k0 + kc;
                            bool vis = !is_alt ? (kp <= q_pos) : ((kp <= pos0 + parent_b) || (kp >= pos0 + l_main && kp <= q_pos));
                            float pv = vis ? exp(sc[qr * 17u + kc] - m_new) : 0.0f;
                            l_new += pv;
                            pr[qr * 16u + kc] = half(pv);
                        }
                        m_prev = m_new;
                        l_prev = l_new;
                        row_alpha = alpha;
                        ROW_FACTOR(qr) = alpha;
                        ROW_SUM(qr) = l_new;
                    } else {
                        row_alpha = 0.0f;
                        ROW_FACTOR(qr) = 0.0f;
                        #pragma unroll
                        for (uint kc = 0u; kc < 16u; ++kc) pr[qr * 16u + kc] = 0.0h;
                    }
                }
                // Every simdgroup has read the keys before their rows are overwritten with values.
                threadgroup_barrier(mem_flags::mem_threadgroup);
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
                // The diagonal tile of this simdgroup's row factors (the scores are no longer needed).
                diag[tr0 * 8u + tc0] = (tr0 == tc0) ? ROW_FACTOR(q0r + tr0) : 0.0f;
                diag[tr1 * 8u + tc1] = (tr1 == tc1) ? ROW_FACTOR(q0r + tr1) : 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 4. The rows' accumulators take their factors, then the value products of the first
                //    eight keys and of the second eight, as the stock tile orders them.
                simdgroup_float8x8 amat;
                simdgroup_load(amat, diag, 8u, ulong2(0, 0), false);
                #pragma unroll
                for (uint d = 0u; d < D_TILES; ++d) {
                    simdgroup_multiply(o_reg[d], amat, o_reg[d]);
                }
                simdgroup_half8x8 mp0, mp1;
                simdgroup_load(mp0, pr + q0r * 16u + 0u, 16u, ulong2(0, 0), false);
                simdgroup_load(mp1, pr + q0r * 16u + 8u, 16u, ulong2(0, 0), false);
                #pragma unroll
                for (uint d = 0u; d < D_TILES; ++d) {
                    simdgroup_half8x8 mv0, mv1;
                    simdgroup_load(mv0, sh_kv + 0u * STRIDE_H + d * 8u, STRIDE_H, ulong2(0, 0), false);
                    simdgroup_load(mv1, sh_kv + 8u * STRIDE_H + d * 8u, STRIDE_H, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(o_reg[d], mp0, mv0, o_reg[d]);
                    simdgroup_multiply_accumulate(o_reg[d], mp1, mv1, o_reg[d]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // 5. Normalize by the row's sum, apply the gate, store 16-bit halves.
            device half* O_h = reinterpret_cast<device half*>(O);
            uint gr0 = q_base64 + q0r + tr0;
            uint gr1 = q_base64 + q0r + tr1;
            uint g_tok0 = seg_off + gr0;
            uint g_tok1 = seg_off + gr1;
            float inv0 = (gr0 < n_tok && ROW_SUM(q0r + tr0) > 0.0f) ? (1.0f / ROW_SUM(q0r + tr0)) : 0.0f;
            float inv1 = (gr1 < n_tok && ROW_SUM(q0r + tr1) > 0.0f) ? (1.0f / ROW_SUM(q0r + tr1)) : 0.0f;
            #pragma unroll
            for (uint d = 0u; d < D_TILES; ++d) {
                uint col0 = d * 8u + tc0;
                uint col1 = d * 8u + tc1;
                if (gr0 < n_tok) {
                    float sig = gated ? 1.0f / (1.0f + exp(-A[(g_tok0 * 2u + 1u) * q_stride + h * FA_HD + col0])) : 1.0f;
                    O_h[(g_tok0 * pc.n_heads + h) * FA_HD + col0] = half(o_reg[d].thread_elements()[0] * inv0 * sig);
                }
                if (gr1 < n_tok) {
                    float sig = gated ? 1.0f / (1.0f + exp(-A[(g_tok1 * 2u + 1u) * q_stride + h * FA_HD + col1])) : 1.0f;
                    O_h[(g_tok1 * pc.n_heads + h) * FA_HD + col1] = half(o_reg[d].thread_elements()[1] * inv1 * sig);
                }
            }
            return;
        }
        #undef ROW_FACTOR
        #undef ROW_SUM
#endif
