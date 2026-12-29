// LMTL_SLOTS: 0,1,2,3,4
// LMTL_PUSH: 30
// Native Apple Silicon Metal `simdgroup_matrix` Lightning Indexer + Zero-Skip Radix Top-512 + 4-Query Hash Union (`qwen4_qsa_idx.metal`).
// Fits comfortably in 32 KiB Apple threadgroup SRAM across all 3 ops:
//   SPEC_OP 0 (WG=128 = 4 simdgroups): 16.4 KiB
//   SPEC_OP 1 (WG=256 = 8 simdgroups):  1.0 KiB
//   SPEC_OP 2 (WG=256 = 8 simdgroups): 18.0 KiB (packed 4-bit atomic mask array!)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif
#ifndef SPEC_1
#define SPEC_1 128u
#endif

constexpr constant uint SPEC_OP = SPEC_0;
constexpr constant uint WG_SIZE = SPEC_1;

struct Pc {
    uint layer;
    uint max_pool;
    uint q_off;
    uint q_cnt;
    uint top_blk;
    float scale;
};

constexpr constant uint HD2 = 64u;
constexpr constant uint SDH = 128u;
constexpr constant uint UNION_STRIDE = 2049u;

kernel void main0(
    device const uint* iq [[buffer(0)]],
    device const uint* kp [[buffer(1)]],
    device uint*       sc [[buffer(2)]],
    device uint*       sel [[buffer(3)]],
    device const uint* fr [[buffer(4)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint pos0 = fr[0];
    uint n_segs = ((fr[3] & 0x40000000u) != 0u) ? fr[5] : 0u;

#if SPEC_0 == 3u
    // OP 3: Zero-Sort Packed 4-Bit Atomic Bitmap 4-Query Union (28.8 KiB TG SRAM < 32 KiB, covers max_pool <= 57344 -> ctx <= 229376).
    // Produces strictly ascending (blk << 4 | mask4) entries bit-exact with OP 2 (bitonic sort), in ~5 barriers instead of 66!
    constexpr uint BITMAP_WORDS = 7168u; // 7168 * 8 = 57344 blocks
    threadgroup atomic_uint sh_bits[BITMAP_WORDS]; // 28,672 B
    threadgroup uint sm_wcnt[8];
    threadgroup uint sm_woff[8];
    threadgroup uint sm_wr_tot;

    uint g = tgid.x;
    uint N = pc.q_cnt;
    uint seg_off = 0u;
    uint seg_gbase = 0u;
    if (n_segs > 0u) {
        uint seg_idx = tgid.z;
        if (seg_idx >= n_segs) { return; }
        uint stab = fr[6] + seg_idx * 4u;
        seg_off = fr[stab];
        N = fr[stab + 1u];
        seg_gbase = fr[stab + 3u];
    }
    uint q_local = g * 4u;
    if (q_local >= N) { return; }
    uint q_len = min(4u, N - q_local);
    uint q0 = seg_off + q_local;

    uint limit_blk = min(min(pc.max_pool, (pos0 + q_local + q_len + 1u) >> 2u), BITMAP_WORDS * 8u);
    uint n_words = (limit_blk + 7u) >> 3u;
    for (uint w = tid; w < n_words; w += 256u) {
        atomic_store_explicit(&sh_bits[w], 0u, memory_order_relaxed);
    }
    if (tid == 0u) { sm_wr_tot = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_in = q_len * pc.top_blk;
    for (uint idx = tid; idx < total_in; idx += 256u) {
        uint r = idx / pc.top_blk;
        uint k = idx - r * pc.top_blk;
        uint blk = sel[(q0 + r) * pc.top_blk + k];
        if (blk < limit_blk) {
            uint w = blk >> 3u;
            uint sh = (blk & 7u) * 4u;
            atomic_fetch_or_explicit(&sh_bits[w], (1u << r) << sh, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint obase = (seg_gbase + g) * UNION_STRIDE;
    for (uint base = 0u; base < n_words; base += 256u) {
        uint w = base + tid;
        uint bits = (w < n_words) ? atomic_load_explicit(&sh_bits[w], memory_order_relaxed) : 0u;
        uint nz = (bits | (bits >> 1u) | (bits >> 2u) | (bits >> 3u)) & 0x11111111u;
        uint cnt_t = popcount(nz);
        uint in_sg = simd_prefix_exclusive_sum(cnt_t);
        uint sg_tot = simd_sum(cnt_t);
        if (lane == 0u) { sm_wcnt[sg] = sg_tot; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint run = sm_wr_tot;
            for (uint s = 0u; s < 8u; ++s) {
                sm_woff[s] = run;
                run += sm_wcnt[s];
            }
            sm_wr_tot = run;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (bits != 0u) {
            uint dst = sm_woff[sg] + in_sg;
            uint blk_base = w * 8u;
            #pragma unroll
            for (uint b = 0u; b < 8u; ++b) {
                uint m4 = (bits >> (b * 4u)) & 0xFu;
                if (m4 != 0u && dst < (UNION_STRIDE - 1u)) {
                    sc[obase + 1u + dst] = ((blk_base + b) << 4u) | m4;
                    dst += 1u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        sc[obase] = min(sm_wr_tot, UNION_STRIDE - 1u);
    }
    return;

#elif SPEC_0 == 2u
    // OP 2: Zero-Atomic 4-Query Bitonic Sort-Merge Union (8.1 KiB threadgroup SRAM < 32 KiB, 100% deterministic!)
    threadgroup uint sh_u[2048]; // 8,192 B
    threadgroup uint sm_wcnt[8];
    threadgroup uint sm_woff[8];
    threadgroup uint sm_wr_tot;

    uint g = tgid.x;
    uint N = pc.q_cnt;
    uint seg_off = 0u;
    uint seg_gbase = 0u;
    if (n_segs > 0u) {
        uint seg_idx = tgid.z;
        if (seg_idx >= n_segs) { return; }
        uint stab = fr[6] + seg_idx * 4u;
        seg_off = fr[stab];
        N = fr[stab + 1u];
        seg_gbase = fr[stab + 3u];
    }
    uint q_local = g * 4u;
    if (q_local >= N) { return; }
    uint q_len = min(4u, N - q_local);
    uint q0 = seg_off + q_local;

    uint total_in = q_len * pc.top_blk;
    for (uint idx = tid; idx < 2048u; idx += 256u) {
        uint val = 0xFFFFFFFFu;
        if (idx < total_in) {
            uint r = idx / pc.top_blk;
            uint k = idx - r * pc.top_blk;
            uint blk = sel[(q0 + r) * pc.top_blk + k];
            if (blk != 0xFFFFFFFFu) {
                val = (blk << 4u) | (1u << r);
            }
        }
        sh_u[idx] = val;
    }
    if (tid == 0u) { sm_wr_tot = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k_sz = 2u; k_sz <= 2048u; k_sz <<= 1u) {
        for (uint j_st = k_sz >> 1u; j_st > 0u; j_st >>= 1u) {
            for (uint pair_id = tid; pair_id < 1024u; pair_id += 256u) {
                uint i_lo = ((pair_id / j_st) * (2u * j_st)) + (pair_id & (j_st - 1u));
                uint i_hi = i_lo ^ j_st;
                bool asc_dir = ((i_lo & k_sz) == 0u);
                uint a = sh_u[i_lo];
                uint b = sh_u[i_hi];
                if ((a > b) == asc_dir) {
                    sh_u[i_lo] = b;
                    sh_u[i_hi] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint obase = (seg_gbase + g) * UNION_STRIDE;
    for (uint base = 0u; base < 2048u; base += 256u) {
        uint i = base + tid;
        uint v = sh_u[i];
        uint blk = v >> 4u;
        bool is_head = (v != 0xFFFFFFFFu) && (i == 0u || sh_u[i - 1u] == 0xFFFFFFFFu || (sh_u[i - 1u] >> 4u) != blk);
        uint mask4 = 0u;
        if (is_head) {
            mask4 = v & 0xFu;
            for (uint d = 1u; d < 4u; ++d) {
                if ((i + d) < 2048u && sh_u[i + d] != 0xFFFFFFFFu && (sh_u[i + d] >> 4u) == blk) {
                    mask4 |= (sh_u[i + d] & 0xFu);
                } else {
                    break;
                }
            }
        }
        uint keep = uint(is_head);
        uint in_sg = simd_prefix_exclusive_sum(keep);
        uint sg_tot = simd_sum(keep);
        if (lane == 0u) { sm_wcnt[sg] = sg_tot; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint run = sm_wr_tot;
            for (uint w = 0u; w < 8u; ++w) {
                sm_woff[w] = run;
                run += sm_wcnt[w];
            }
            sm_wr_tot = run;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_head) {
            sc[obase + 1u + sm_woff[sg] + in_sg] = (blk << 4u) | mask4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        sc[obase] = sm_wr_tot;
    }
    return;

#elif SPEC_0 == 0u
    // OP 0: `simdgroup_matrix` Indexer Score [32, 32] -> packed f16 (WG=128 = 4 simdgroups)
    threadgroup half2 sh_k[32u * HD2]; // 8,192 B
    threadgroup half2 sh_q[32u * HD2]; // 8,192 B
    threadgroup float sh_s[32u * 32u]; // 4,096 B (20 KiB total!)

    threadgroup half* sh_kh = reinterpret_cast<threadgroup half*>(sh_k);
    threadgroup half* sh_qh = reinterpret_cast<threadgroup half*>(sh_q);

    uint q_blk = tgid.x;
    uint k_blk = tgid.y;
    uint k0 = k_blk * 32u;
    uint seg_off = 0u;
    uint seg_len = pc.q_cnt;
    uint seg_pbase = 0u;
    if (n_segs > 0u) {
        uint seg_idx = tgid.z;
        if (seg_idx >= n_segs) { return; }
        uint stab = fr[6] + seg_idx * 4u;
        seg_off = fr[stab];
        seg_len = fr[stab + 1u];
        seg_pbase = fr[stab + 2u];
    }
    uint q0 = q_blk * 32u;
    if (q0 >= seg_len) { return; }
    uint q_len = min(32u, seg_len - q0);
    uint max_pool_valid = (pos0 + ((n_segs > 0u) ? 0u : pc.q_off) + q0 + q_len) >> 2u;
    if (k0 >= max_pool_valid) { return; }
    uint k_len = min(32u, max_pool_valid - k0);
    uint prefix_pool = pos0 >> 2u;
    uint q_iq0 = (n_segs > 0u) ? (seg_off + q0) : (pc.q_off + q0);
    uint q_sc0 = (n_segs > 0u) ? (seg_off + q0) : q0;

    uint kp_layer_base = pc.layer * pc.max_pool * HD2;
    for (uint c = sg; c < 32u; c += 4u) {
        uint dst = c * HD2;
        if (c < k_len) {
            uint log_kb = k0 + c;
            uint phys_kb = (n_segs > 0u && log_kb >= prefix_pool) ? (seg_pbase + (log_kb - prefix_pool)) : log_kb;
            uint kb = kp_layer_base + phys_kb * HD2;
            sh_k[dst + lane]       = as_type<half2>(kp[kb + lane]);
            sh_k[dst + 32u + lane] = as_type<half2>(kp[kb + 32u + lane]);
        } else {
            sh_k[dst + lane]       = half2(0.0h);
            sh_k[dst + 32u + lane] = half2(0.0h);
        }
    }

    // 4 simdgroups partition [32, 32] as 2 along Q (16 rows/sg) x 2 along K (16 cols/sg) = 4 `8x8` tiles/sg!
    uint sg_q = sg & 1u;
    uint sg_k = sg >> 1u;
    uint r0 = sg_q * 16u;
    uint c0 = sg_k * 16u;

    for (uint i = tid; i < 1024u; i += 128u) { sh_s[i] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint h = 0u; h < 4u; ++h) {
        for (uint r = sg; r < 32u; r += 4u) {
            uint dst = r * HD2;
            if (r < q_len) {
                uint qb = ((q_iq0 + r) * 4u + h) * HD2;
                sh_q[dst + lane]       = as_type<half2>(iq[qb + lane]);
                sh_q[dst + 32u + lane] = as_type<half2>(iq[qb + 32u + lane]);
            } else {
                sh_q[dst + lane]       = half2(0.0h);
                sh_q[dst + 32u + lane] = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dot_t[2][2];
        #pragma unroll
        for (uint rt = 0u; rt < 2u; ++rt) {
            #pragma unroll
            for (uint ct = 0u; ct < 2u; ++ct) {
                dot_t[rt][ct] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        #pragma unroll
        for (uint ks = 0u; ks < 16u; ++ks) {
            simdgroup_half8x8 mq0, mq1, mk0, mk1;
            simdgroup_load(mq0, sh_qh + (r0 + 0u) * SDH + ks * 8u, SDH, ulong2(0, 0), false);
            simdgroup_load(mq1, sh_qh + (r0 + 8u) * SDH + ks * 8u, SDH, ulong2(0, 0), false);
            simdgroup_load(mk0, sh_kh + (c0 + 0u) * SDH + ks * 8u, SDH, ulong2(0, 0), true);
            simdgroup_load(mk1, sh_kh + (c0 + 8u) * SDH + ks * 8u, SDH, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(dot_t[0][0], mq0, mk0, dot_t[0][0]);
            simdgroup_multiply_accumulate(dot_t[0][1], mq0, mk1, dot_t[0][1]);
            simdgroup_multiply_accumulate(dot_t[1][0], mq1, mk0, dot_t[1][0]);
            simdgroup_multiply_accumulate(dot_t[1][1], mq1, mk1, dot_t[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Accumulate ReLU(dot) into sh_s via dead sh_qh slice
        threadgroup float* stg = reinterpret_cast<threadgroup float*>(sh_q) + sg * 64u;
        #pragma unroll
        for (uint rt = 0u; rt < 2u; ++rt) {
            #pragma unroll
            for (uint ct = 0u; ct < 2u; ++ct) {
                simdgroup_store(dot_t[rt][ct], stg, 8u, ulong2(0, 0), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint it = 0u; it < 2u; ++it) {
                    uint idx = it * 32u + lane;
                    uint rr = idx >> 3u, cc = idx & 7u;
                    sh_s[(r0 + rt * 8u + rr) * 32u + c0 + ct * 8u + cc] += max(stg[idx], 0.0f);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sc_stride2 = (pc.max_pool + 1u) >> 1u;
    for (uint idx = tid; idx < 32u * 16u; idx += 128u) {
        uint r = idx >> 4u;
        uint p2 = idx & 15u;
        uint col = k0 + p2 * 2u;
        if (r < q_len && col < pc.max_pool) {
            float v0 = sh_s[r * 32u + p2 * 2u + 0u] * pc.scale;
            float v1 = sh_s[r * 32u + p2 * 2u + 1u] * pc.scale;
            sc[(q_sc0 + r) * sc_stride2 + (col >> 1u)] = as_type<uint>(half2(half(v0), half(v1)));
        }
    }
    return;

#else
    // OP 1: Zero-Barrier 2-Pass 10-Bit Radix Top-512 Emitter (256 threads, ~7 KiB TG SRAM -> 4 TGs/core!).
    // Pass 1: 1024-bin histogram on (val >> 5u) + parallel prefix-sum pivot.
    // Pass 2: ZERO-BARRIER warp-aggregated atomic emission of (val >> 5u) > piv_hi + TG capture of == piv_hi ties.
    // Exact same top-512 set & lowest-block tie-breaking as the 4-pass kernel, at 2x less DRAM and 0 Pass-2 barriers!
    constexpr uint HIST_BINS = 1024u;
    constexpr uint TIE_CAP = 512u;
    threadgroup atomic_uint sm_hist[HIST_BINS]; // 4,096 B
    threadgroup uint sm_tie_blk[TIE_CAP];       // 2,048 B
    threadgroup uchar sm_tie_sub[TIE_CAP];      //   512 B
    threadgroup atomic_uint sm_sub_cnt[32];     //   128 B
    threadgroup uint sm_sg_sum[8];
    threadgroup uint sm_piv_hi;
    threadgroup uint sm_rem_hi;
    threadgroup uint sm_piv_lo;
    threadgroup atomic_uint sm_wr;
    threadgroup atomic_uint sm_tie_wr;

    uint q_loc = tgid.x;
    uint seg_off = 0u;
    uint seg_len = pc.q_cnt;
    if (n_segs > 0u) {
        uint seg_idx = tgid.z;
        if (seg_idx >= n_segs) { return; }
        uint stab = fr[6] + seg_idx * 4u;
        seg_off = fr[stab];
        seg_len = fr[stab + 1u];
    }
    if (q_loc >= seg_len) { return; }
    uint q = (n_segs > 0u) ? (seg_off + q_loc) : (pc.q_off + q_loc);
    uint pos = pos0 + ((n_segs > 0u) ? q_loc : q);
    uint n_pool = (pos + 1u) >> 2u;
    uint obase = q * pc.top_blk;

    if (n_pool <= pc.top_blk) {
        for (uint b = tid; b < pc.top_blk; b += 256u) {
            sel[obase + b] = (b < n_pool) ? b : 0xFFFFFFFFu;
        }
        return;
    }

    uint sc_stride2 = (pc.max_pool + 1u) >> 1u;
    uint sc_base = ((n_segs > 0u) ? q : q_loc) * sc_stride2;
    uint n_pairs = n_pool >> 1u;
    bool has_odd = (n_pool & 1u) != 0u;

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        atomic_store_explicit(&sm_hist[i * 256u + tid], 0u, memory_order_relaxed);
    }
    if (tid < 32u) { atomic_store_explicit(&sm_sub_cnt[tid], 0u, memory_order_relaxed); }
    if (tid == 0u) {
        atomic_store_explicit(&sm_wr, 0u, memory_order_relaxed);
        atomic_store_explicit(&sm_tie_wr, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1 (1st DRAM read): 10-bit histogram on positive FP16 (val >> 5u).
    for (uint p = tid; p < n_pairs; p += 256u) {
        uint w = sc[sc_base + p];
        uint lo = w & 0xFFFFu;
        uint hi = w >> 16u;
        if (lo != 0u && (lo & 0x8000u) == 0u) { atomic_fetch_add_explicit(&sm_hist[lo >> 5u], 1u, memory_order_relaxed); }
        if (hi != 0u && (hi & 0x8000u) == 0u) { atomic_fetch_add_explicit(&sm_hist[hi >> 5u], 1u, memory_order_relaxed); }
    }
    if (has_odd && tid == 0u) {
        uint lo = sc[sc_base + n_pairs] & 0xFFFFu;
        if (lo != 0u && (lo & 0x8000u) == 0u) { atomic_fetch_add_explicit(&sm_hist[lo >> 5u], 1u, memory_order_relaxed); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel count of non-zeros to fold zero/negative entries into bin 0.
    uint nz_local = 0u;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        nz_local += atomic_load_explicit(&sm_hist[tid * 4u + j], memory_order_relaxed);
    }
    uint nz_sg = simd_sum(nz_local);
    if (lane == 0u) { sm_sg_sum[sg] = nz_sg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint nz_tot = 0u;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) { nz_tot += sm_sg_sum[s]; }
        atomic_fetch_add_explicit(&sm_hist[0], n_pool - nz_tot, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel descending prefix sum over 1024 bins to locate (piv_hi, rem_hi).
    uint run_v[4];
    uint local_sum = 0u;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint bin = (HIST_BINS - 1u) - (tid * 4u + j);
        run_v[j] = atomic_load_explicit(&sm_hist[bin], memory_order_relaxed);
        local_sum += run_v[j];
    }
    uint inc = simd_prefix_inclusive_sum(local_sum);
    if (lane == 31u) { sm_sg_sum[sg] = inc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_v = (lane < 8u) ? sm_sg_sum[lane] : 0u;
    uint sg_off = simd_shuffle(simd_prefix_exclusive_sum(sg_v), ushort(sg));
    uint above = sg_off + (inc - local_sum);
    if (above < pc.top_blk && above + local_sum >= pc.top_blk) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (above + run_v[j] >= pc.top_blk) {
                sm_piv_hi = (HIST_BINS - 1u) - (tid * 4u + j);
                sm_rem_hi = pc.top_blk - above;
                break;
            }
            above += run_v[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint piv_hi = sm_piv_hi;
    uint rem_hi = sm_rem_hi;

    // Pass 2 (2nd DRAM read): ZERO threadgroup_barrier inside loop!
    for (uint p = tid; p < n_pairs; p += 256u) {
        uint w = sc[sc_base + p];
        uint lo = ((w & 0x8000u) != 0u) ? 0u : (w & 0xFFFFu);
        uint hi = ((w & 0x80000000u) != 0u) ? 0u : (w >> 16u);
        uint h0 = lo >> 5u, h1 = hi >> 5u;
        uint g0 = uint(h0 > piv_hi), g1 = uint(h1 > piv_hi);
        uint t0 = uint(h0 == piv_hi), t1 = uint(h1 == piv_hi);

        uint cg = g0 + g1;
        uint sg_g = simd_sum(cg);
        if (sg_g != 0u) {
            uint in_g = simd_prefix_exclusive_sum(cg);
            uint base_g = (lane == 0u) ? atomic_fetch_add_explicit(&sm_wr, sg_g, memory_order_relaxed) : 0u;
            uint dst_g = simd_shuffle(base_g, 0u) + in_g;
            if (g0 != 0u && dst_g < pc.top_blk) { sel[obase + dst_g] = p * 2u; }
            if (g1 != 0u && (dst_g + g0) < pc.top_blk) { sel[obase + dst_g + g0] = p * 2u + 1u; }
        }
        uint ct = t0 + t1;
        uint sg_t = simd_sum(ct);
        if (sg_t != 0u) {
            uint s0 = lo & 31u, s1 = hi & 31u;
            if (t0 != 0u) { atomic_fetch_add_explicit(&sm_sub_cnt[s0], 1u, memory_order_relaxed); }
            if (t1 != 0u) { atomic_fetch_add_explicit(&sm_sub_cnt[s1], 1u, memory_order_relaxed); }
            uint in_t = simd_prefix_exclusive_sum(ct);
            uint base_t = (lane == 0u) ? atomic_fetch_add_explicit(&sm_tie_wr, sg_t, memory_order_relaxed) : 0u;
            uint dst_t = simd_shuffle(base_t, 0u) + in_t;
            if (t0 != 0u && dst_t < TIE_CAP) { sm_tie_blk[dst_t] = p * 2u; sm_tie_sub[dst_t] = uchar(s0); }
            if (t1 != 0u && (dst_t + t0) < TIE_CAP) { sm_tie_blk[dst_t + t0] = p * 2u + 1u; sm_tie_sub[dst_t + t0] = uchar(s1); }
        }
    }
    if (has_odd && tid == 0u) {
        uint w = sc[sc_base + n_pairs];
        uint lo = ((w & 0x8000u) != 0u) ? 0u : (w & 0xFFFFu);
        uint h0 = lo >> 5u;
        if (h0 > piv_hi) {
            uint dst = atomic_fetch_add_explicit(&sm_wr, 1u, memory_order_relaxed);
            if (dst < pc.top_blk) { sel[obase + dst] = n_pairs * 2u; }
        } else if (h0 == piv_hi) {
            uint s0 = lo & 31u;
            atomic_fetch_add_explicit(&sm_sub_cnt[s0], 1u, memory_order_relaxed);
            uint dst = atomic_fetch_add_explicit(&sm_tie_wr, 1u, memory_order_relaxed);
            if (dst < TIE_CAP) { sm_tie_blk[dst] = n_pairs * 2u; sm_tie_sub[dst] = uchar(s0); }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&sm_wr, memory_order_relaxed) >= pc.top_blk) { return; }

    // Find exact 5-bit sub-pivot in 1 simdgroup (32 lanes = 32 sub-bins!).
    if (sg == 0u) {
        uint b = 31u - lane;
        uint cnt = atomic_load_explicit(&sm_sub_cnt[b], memory_order_relaxed);
        uint inc_s = simd_prefix_inclusive_sum(cnt);
        if ((inc_s - cnt) < rem_hi && inc_s >= rem_hi) { sm_piv_lo = b; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint piv_lo = sm_piv_lo;
    uint tie_tot = atomic_load_explicit(&sm_tie_wr, memory_order_relaxed);
    uint eq_cnt = atomic_load_explicit(&sm_sub_cnt[piv_lo], memory_order_relaxed);

    if (tie_tot <= TIE_CAP) {
        // Emit all ties with sub > piv_lo (zero DRAM reads!).
        for (uint base = 0u; base < tie_tot; base += 256u) {
            uint i = base + tid;
            uint keep = (i < tie_tot && uint(sm_tie_sub[i]) > piv_lo) ? 1u : 0u;
            uint sg_k = simd_sum(keep);
            if (sg_k != 0u) {
                uint in_k = simd_prefix_exclusive_sum(keep);
                uint b_k = (lane == 0u) ? atomic_fetch_add_explicit(&sm_wr, sg_k, memory_order_relaxed) : 0u;
                uint dst = simd_shuffle(b_k, 0u) + in_k;
                if (keep != 0u && dst < pc.top_blk) { sel[obase + dst] = sm_tie_blk[i]; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint wr_now = atomic_load_explicit(&sm_wr, memory_order_relaxed);
        if (wr_now >= pc.top_blk) { return; }
        uint need = pc.top_blk - wr_now;
        if (eq_cnt <= need) {
            // Take ALL sub == piv_lo entries directly from TG!
            for (uint base = 0u; base < tie_tot; base += 256u) {
                uint i = base + tid;
                uint keep = (i < tie_tot && uint(sm_tie_sub[i]) == piv_lo) ? 1u : 0u;
                uint sg_k = simd_sum(keep);
                if (sg_k != 0u) {
                    uint in_k = simd_prefix_exclusive_sum(keep);
                    uint b_k = (lane == 0u) ? atomic_fetch_add_explicit(&sm_wr, sg_k, memory_order_relaxed) : 0u;
                    uint dst = simd_shuffle(b_k, 0u) + in_k;
                    if (keep != 0u && dst < pc.top_blk) { sel[obase + dst] = sm_tie_blk[i]; }
                }
            }
            return;
        }
        // Exact lowest-block-index tie-breaking among sub == piv_lo inside TG (0 extra DRAM reads!).
        // Reuse sm_hist[0..eq_cnt) to hold the equal-score block IDs.
        if (tid == 0u) { atomic_store_explicit(&sm_tie_wr, 0u, memory_order_relaxed); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint base = 0u; base < tie_tot; base += 256u) {
            uint i = base + tid;
            uint keep = (i < tie_tot && uint(sm_tie_sub[i]) == piv_lo) ? 1u : 0u;
            uint sg_k = simd_sum(keep);
            if (sg_k != 0u) {
                uint in_k = simd_prefix_exclusive_sum(keep);
                uint b_k = (lane == 0u) ? atomic_fetch_add_explicit(&sm_tie_wr, sg_k, memory_order_relaxed) : 0u;
                uint dst = simd_shuffle(b_k, 0u) + in_k;
                if (keep != 0u && dst < HIST_BINS) { atomic_store_explicit(&sm_hist[dst], sm_tie_blk[i], memory_order_relaxed); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_eq = min(atomic_load_explicit(&sm_tie_wr, memory_order_relaxed), HIST_BINS);
        for (uint i = tid; i < n_eq; i += 256u) {
            uint bi = atomic_load_explicit(&sm_hist[i], memory_order_relaxed);
            uint rank = 0u;
            for (uint j = 0u; j < n_eq; ++j) {
                rank += uint(atomic_load_explicit(&sm_hist[j], memory_order_relaxed) < bi);
            }
            if (rank < need) { sel[obase + wr_now + rank] = bi; }
        }
        return;
    }

    // Fallback when >512 ties fall in the single 32-ULP bucket piv_hi (e.g. piv_hi == 0 all-zeros).
    uint piv = (piv_hi << 5u) | piv_lo;
    // Pass A: emit (val >> 5u) == piv_hi && val > piv (zero-barrier!)
    for (uint p = tid; p < n_pairs; p += 256u) {
        uint w = sc[sc_base + p];
        uint lo = ((w & 0x8000u) != 0u) ? 0u : (w & 0xFFFFu);
        uint hi = ((w & 0x80000000u) != 0u) ? 0u : (w >> 16u);
        uint c0 = uint((lo >> 5u) == piv_hi && lo > piv);
        uint c1 = uint((hi >> 5u) == piv_hi && hi > piv);
        uint ct = c0 + c1;
        uint sg_t = simd_sum(ct);
        if (sg_t != 0u) {
            uint in_t = simd_prefix_exclusive_sum(ct);
            uint b_t = (lane == 0u) ? atomic_fetch_add_explicit(&sm_wr, sg_t, memory_order_relaxed) : 0u;
            uint dst = simd_shuffle(b_t, 0u) + in_t;
            if (c0 != 0u && dst < pc.top_blk) { sel[obase + dst] = p * 2u; }
            if (c1 != 0u && (dst + c0) < pc.top_blk) { sel[obase + dst + c0] = p * 2u + 1u; }
        }
    }
    if (has_odd && tid == 0u) {
        uint w = sc[sc_base + n_pairs];
        uint lo = ((w & 0x8000u) != 0u) ? 0u : (w & 0xFFFFu);
        if ((lo >> 5u) == piv_hi && lo > piv) {
            uint dst = atomic_fetch_add_explicit(&sm_wr, 1u, memory_order_relaxed);
            if (dst < pc.top_blk) { sel[obase + dst] = n_pairs * 2u; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Pass B: ascending emission of val == piv (lowest block index wins ties!).
    threadgroup uint sm_wcnt[8];
    threadgroup uint sm_woff[8];
    threadgroup uint sm_wr_tot;
    if (tid == 0u) { sm_wr_tot = atomic_load_explicit(&sm_wr, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p_base = 0u; p_base <= n_pairs; p_base += 256u) {
        if (sm_wr_tot >= pc.top_blk) { break; }
        uint p = p_base + tid;
        uint c0 = 0u, c1 = 0u;
        if (p < n_pairs) {
            uint w = sc[sc_base + p];
            uint lo = ((w & 0x8000u) != 0u) ? 0u : (w & 0xFFFFu);
            uint hi = ((w & 0x80000000u) != 0u) ? 0u : (w >> 16u);
            c0 = uint(lo == piv);
            c1 = uint(hi == piv);
        } else if (has_odd && p == n_pairs) {
            uint w = sc[sc_base + n_pairs];
            uint lo = ((w & 0x8000u) != 0u) ? 0u : (w & 0xFFFFu);
            c0 = uint(lo == piv);
        }
        uint cnt_t = c0 + c1;
        uint in_sg = simd_prefix_exclusive_sum(cnt_t);
        uint sg_tot = simd_sum(cnt_t);
        if (lane == 0u) { sm_wcnt[sg] = sg_tot; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint run = sm_wr_tot;
            for (uint w = 0u; w < 8u; ++w) {
                sm_woff[w] = run;
                run += sm_wcnt[w];
            }
            sm_wr_tot = run;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint dst0 = sm_woff[sg] + in_sg;
        if (c0 != 0u && dst0 < pc.top_blk) { sel[obase + dst0] = p * 2u; }
        if (c1 != 0u && (dst0 + c0) < pc.top_blk) { sel[obase + dst0 + c0] = p * 2u + 1u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}
