// gemv_kq Q4_K loop variants (bench only; driven by kq3.mm). Block arithmetic follows
// crates/vk/metal_shaders/gemv_kq.metal (FORMAT 5, M = 1) operation for operation.
// Define before including: ROWS (rows per lane), PREF (blocks in flight per lane), AMODE
// (0 half2 staging as the engine, 1 float staging), NBC (blocks of 256 weights per row),
// SCC (1: scales and mins unpacked to bytes once per threadgroup), DQ (1: nibbles converted
// two at a time from 16-bit lanes), TGS (threads per threadgroup), ABL (ablation bits).
#include <metal_stdlib>
using namespace metal;

#ifndef ROWS
#define ROWS 2u
#endif
#ifndef PREF
#define PREF 1u
#endif
#ifndef AMODE
#define AMODE 0u
#endif
#ifndef NBC
#define NBC 10u
#endif
#ifndef ABL
#define ABL 0u
#endif
#ifndef SCC
#define SCC 0u
#endif
#ifndef TGS
#define TGS 256u
#endif
#ifndef DQ
#define DQ 0u
#endif

struct Pc { uint n_rows; uint n_blocks; };
#define SB_STRIDE 17u
#define TILE_K 16u
constexpr constant uint R = ROWS, P = PREF, NB = NBC, TG = TGS;
constexpr constant uint tile = (NB <= TILE_K) ? NB : TILE_K;
constexpr constant uint TGROWS = ((TG >> 5u) * R);
constexpr constant bool AM      = (AMODE != 0u);
constexpr constant bool SC_ON   = (SCC != 0u);
constexpr constant bool DQ1     = (DQ == 1u);
constexpr constant bool A_LDS   = ((ABL & 1u) != 0u);
constexpr constant bool A_CVTW  = ((ABL & 2u) != 0u);
constexpr constant bool A_FMA   = ((ABL & 4u) != 0u);
constexpr constant bool A_PARAM = ((ABL & 8u) != 0u);

struct Sh {
    threadgroup half2* af_h;
    threadgroup float* af_f;
    threadgroup float* sa;
    threadgroup float* sum;
    threadgroup uchar* tbl;     // [row in threadgroup][block][16]: 8 scales, then 8 mins
};
struct Ld { uint4 pv[R]; uint2 qw[R]; };

// One 256-weight block for all R rows of this lane (16 weights per row). The block arithmetic follows
// gemv_kq.metal (FORMAT 5, M = 1) operation for operation; with int8 activations and 4-bit weights every
// partial product and partial sum is an exact integer, so the dot products may be grouped differently.
// What differs from the engine: the activations are fetched and converted once for all rows, the packed
// 6-bit scales and mins are read from a table of bytes the threadgroup unpacked once (SC_ON), and each
// nibble pair is converted from a 16-bit lane (DQ1).
template <bool AM, bool SC_ON, bool DQ1, bool A_LDS, bool A_CVTW, bool A_FMA, bool A_PARAM>
inline void blockR(uint4 pv[R], uint2 qw[R], uint tb, uint row_in_tg, uint pair, uint qlane,
                   thread float* acc, Sh sh) {
    uint sb_lo = pair * 2u, sb_hi = sb_lo + 1u;
    float dl_lo[R], dl_hi[R], ml_lo[R], ml_hi[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        half2 d_dm = as_type<half2>(pv[r].x);
        float d = float(d_dm.x), dmin = float(d_dm.y);
        if (A_PARAM) { dl_lo[r] = d; dl_hi[r] = d; ml_lo[r] = dmin; ml_hi[r] = dmin; }
        else {
            uint sc_lo, sc_hi, mn_lo, mn_hi;
            if (SC_ON) {
                uint ti = ((row_in_tg + r) * tile + tb) * 16u;
                sc_lo = sh.tbl[ti + sb_lo]; sc_hi = sh.tbl[ti + sb_hi];
                mn_lo = sh.tbl[ti + 8u + sb_lo]; mn_hi = sh.tbl[ti + 8u + sb_hi];
            } else {
                uint scales = pair < 2u ? pv[r].y : ((pv[r].w & 0x0f0f0f0fu) | ((pv[r].y >> 2u) & 0x30303030u));
                uint mins   = pair < 2u ? pv[r].z : (((pv[r].w >> 4u) & 0x0f0f0f0fu) | ((pv[r].z >> 2u) & 0x30303030u));
                uint shift = (pair & 1u) * 16u;
                sc_lo = (scales >> shift) & 63u; sc_hi = (scales >> (shift + 8u)) & 63u;
                mn_lo = (mins >> shift) & 63u; mn_hi = (mins >> (shift + 8u)) & 63u;
            }
            dl_lo[r] = d * float(sc_lo); ml_lo[r] = (qlane == 0u) ? (dmin * float(mn_lo)) : 0.0f;
            dl_hi[r] = d * float(sc_hi); ml_hi[r] = (qlane == 0u) ? (dmin * float(mn_hi)) : 0.0f;
        }
    }
    uint sb_t = tb * 8u;
    float dot_lo[R], dot_hi[R];
    if (DQ1) {
        float2 a02, a13, a46, a57, c02, c13, c46, c57;
        if (AM) {
            const threadgroup float4* f4 = reinterpret_cast<threadgroup const float4*>(sh.af_f);
            uint fl = ((sb_t + sb_lo) * 8u + qlane * 8u) >> 2u, fh = ((sb_t + sb_hi) * 8u + qlane * 8u) >> 2u;
            float4 A = f4[fl], B = f4[fl + 1u], C = f4[fh], D = f4[fh + 1u];
            a02 = float2(A.x, A.z); a13 = float2(A.y, A.w); a46 = float2(B.x, B.z); a57 = float2(B.y, B.w);
            c02 = float2(C.x, C.z); c13 = float2(C.y, C.w); c46 = float2(D.x, D.z); c57 = float2(D.y, D.w);
        } else {
            uint bl = ((sb_t + sb_lo) * SB_STRIDE) + qlane * 4u, bh = ((sb_t + sb_hi) * SB_STRIDE) + qlane * 4u;
            half2 h0 = sh.af_h[bl], h1 = sh.af_h[bl + 1u], h2 = sh.af_h[bl + 2u], h3 = sh.af_h[bl + 3u];
            half2 g0 = sh.af_h[bh], g1 = sh.af_h[bh + 1u], g2 = sh.af_h[bh + 2u], g3 = sh.af_h[bh + 3u];
            a02 = float2(h0.x, h1.x); a13 = float2(h0.y, h1.y); a46 = float2(h2.x, h3.x); a57 = float2(h2.y, h3.y);
            c02 = float2(g0.x, g1.x); c13 = float2(g0.y, g1.y); c46 = float2(g2.x, g3.x); c57 = float2(g2.y, g3.y);
        }
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            uint x = qw[r].x, y = qw[r].y;
            float2 wlA = float2(as_type<ushort2>(x & 0x000F000Fu)), wlB = float2(as_type<ushort2>((x >> 8) & 0x000F000Fu));
            float2 wlC = float2(as_type<ushort2>(y & 0x000F000Fu)), wlD = float2(as_type<ushort2>((y >> 8) & 0x000F000Fu));
            float2 whA = float2(as_type<ushort2>((x >> 4) & 0x000F000Fu)), whB = float2(as_type<ushort2>((x >> 12) & 0x000F000Fu));
            float2 whC = float2(as_type<ushort2>((y >> 4) & 0x000F000Fu)), whD = float2(as_type<ushort2>((y >> 12) & 0x000F000Fu));
            float2 pl1 = fma(wlB, a13, wlA * a02), pl2 = fma(wlD, a57, wlC * a46);
            float2 ph1 = fma(whB, c13, whA * c02), ph2 = fma(whD, c57, whC * c46);
            dot_lo[r] = (pl1.x + pl1.y) + (pl2.x + pl2.y);
            dot_hi[r] = (ph1.x + ph1.y) + (ph2.x + ph2.y);
        }
    } else {
        float4 al0, al1, ah0, ah1;
        if (A_LDS) { al0 = float4(1.0f); al1 = float4(1.0f); ah0 = float4(1.0f); ah1 = float4(1.0f); }
        else if (AM) {
            const threadgroup float4* f4 = reinterpret_cast<threadgroup const float4*>(sh.af_f);
            uint fl = ((sb_t + sb_lo) * 8u + qlane * 8u) >> 2u, fh = ((sb_t + sb_hi) * 8u + qlane * 8u) >> 2u;
            al0 = f4[fl]; al1 = f4[fl + 1u]; ah0 = f4[fh]; ah1 = f4[fh + 1u];
        } else {
            uint bl = ((sb_t + sb_lo) * SB_STRIDE) + qlane * 4u, bh = ((sb_t + sb_hi) * SB_STRIDE) + qlane * 4u;
            al0 = float4(half4(sh.af_h[bl], sh.af_h[bl + 1u])); al1 = float4(half4(sh.af_h[bl + 2u], sh.af_h[bl + 3u]));
            ah0 = float4(half4(sh.af_h[bh], sh.af_h[bh + 1u])); ah1 = float4(half4(sh.af_h[bh + 2u], sh.af_h[bh + 3u]));
        }
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            uint x = qw[r].x, y = qw[r].y;
            float4 wl0, wl1, wh0, wh1;
            if (A_CVTW) {
                wl0 = float4(x & 0x0F0F0F0Fu); wl1 = float4(y & 0x0F0F0F0Fu);
                wh0 = float4((x >> 4) & 0x0F0F0F0Fu); wh1 = float4((y >> 4) & 0x0F0F0F0Fu);
            } else {
                wl0 = float4(as_type<uchar4>(x & 0x0F0F0F0Fu));
                wl1 = float4(as_type<uchar4>(y & 0x0F0F0F0Fu));
                wh0 = float4(as_type<uchar4>((x >> 4) & 0x0F0F0F0Fu));
                wh1 = float4(as_type<uchar4>((y >> 4) & 0x0F0F0F0Fu));
            }
            float4 pl = fma(wl1, al1, wl0 * al0);
            float4 ph = fma(wh1, ah1, wh0 * ah0);
            dot_lo[r] = (pl.x + pl.y) + (pl.z + pl.w);
            dot_hi[r] = (ph.x + ph.y) + (ph.z + ph.w);
        }
    }
    if (A_FMA) {
        #pragma unroll
        for (uint r = 0u; r < R; ++r) acc[r] += dot_lo[r] + dot_hi[r];
        return;
    }
    float sa_lo = sh.sa[sb_t + sb_lo], sa_hi = sh.sa[sb_t + sb_hi];
    float sum_lo = sh.sum[sb_t + sb_lo], sum_hi = sh.sum[sb_t + sb_hi];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        acc[r] = fma(sa_lo, fma(dl_lo[r], dot_lo[r], -ml_lo[r] * sum_lo), acc[r]);
        acc[r] = fma(sa_hi, fma(dl_hi[r], dot_hi[r], -ml_hi[r] * sum_hi), acc[r]);
    }
}

kernel void kq3(
    device const uint*  codes  [[buffer(0)]],
    device const uint*  params [[buffer(1)]],
    device const int*   act    [[buffer(2)]],
    device const float* asc    [[buffer(3)]],
    device float*       o0     [[buffer(4)]],
    constant Pc&        pc     [[buffer(30)]],
    uint                tid    [[thread_index_in_threadgroup]],
    uint                lane   [[thread_index_in_simdgroup]],
    uint                warp   [[simdgroup_index_in_threadgroup]],
    uint                tgid   [[threadgroup_position_in_grid]])
{
    const uint tgsz = TG;
    const uint nb = NB;
    threadgroup half2 sh_af_h[(AM ? 1u : tile * 8u * SB_STRIDE)];
    threadgroup float sh_af_f[(AM ? tile * 64u : 1u)];
    threadgroup float sh_sa[tile * 8u];
    threadgroup float sh_sum[tile * 8u];
    threadgroup uchar sc_tbl[(SC_ON ? TGROWS * tile * 16u : 1u)];
    uint row = (tgid * (TG >> 5u) + warp) * R;
    uint sub16 = lane & 15u, lb2 = lane >> 4u, pair = sub16 >> 2u, qlane = sub16 & 3u;
    float acc[R];
    Sh sh{ sh_af_h, sh_af_f, sh_sa, sh_sum, sc_tbl };
    #pragma unroll
    for (uint r = 0u; r < R; ++r) acc[r] = 0.0f;
    for (uint k_tile = 0u; k_tile < nb; k_tile += TILE_K) {
        uint tile_blks = min(TILE_K, nb - k_tile);
        uint words_per_m = tile_blks * 64u;
        for (uint w_i = tid; w_i < words_per_m; w_i += tgsz) {
            uint sb    = (w_i >> 3u);
            uint in_sb = (w_i & 7u) * 2u;
            char4 c = as_type<char4>(act[k_tile * 64u + w_i]);
            if (AM) {
                sh_af_f[sb * 8u + in_sb * 2u + 0u] = float(c.x);
                sh_af_f[sb * 8u + in_sb * 2u + 1u] = float(c.y);
                sh_af_f[sb * 8u + in_sb * 2u + 2u] = float(c.z);
                sh_af_f[sb * 8u + in_sb * 2u + 3u] = float(c.w);
            } else {
                sh_af_h[sb * SB_STRIDE + in_sb + 0u] = half2(half(c.x), half(c.y));
                sh_af_h[sb * SB_STRIDE + in_sb + 1u] = half2(half(c.z), half(c.w));
            }
            float s4 = float(int(c.x) + int(c.y) + int(c.z) + int(c.w));
            s4 += simd_shuffle_xor(s4, 1u);
            s4 += simd_shuffle_xor(s4, 2u);
            s4 += simd_shuffle_xor(s4, 4u);
            if ((w_i & 7u) == 0u) { sh_sum[sb] = s4; }
        }
        uint sc_per_m = tile_blks * 8u;
        for (uint s_idx = tid; s_idx < sc_per_m; s_idx += tgsz) sh_sa[s_idx] = asc[k_tile * 8u + s_idx];
        if (SC_ON) {
            for (uint job = tid; job < TGROWS * tile_blks; job += tgsz) {
                uint jr = job / tile_blks, jb = job - jr * tile_blks;
                uint rr = tgid * TGROWS + jr;
                if (rr < pc.n_rows) {
                    uint4 pvj = *reinterpret_cast<device const uint4*>(params + (rr * nb + k_tile + jb) * 4u);
                    threadgroup uchar* t = sh.tbl + (jr * tile + jb) * 16u;
                    for (uint p = 0u; p < 4u; ++p) {
                        uint sj = p < 2u ? pvj.y : (pvj.w & 0x0f0f0f0fu) | ((pvj.y >> 2u) & 0x30303030u);
                        uint mj = p < 2u ? pvj.z : ((pvj.w >> 4u) & 0x0f0f0f0fu) | ((pvj.z >> 2u) & 0x30303030u);
                        uint shf = (p & 1u) * 16u;
                        t[p * 2u] = (uchar)((sj >> shf) & 63u); t[p * 2u + 1u] = (uchar)((sj >> (shf + 8u)) & 63u);
                        t[8u + p * 2u] = (uchar)((mj >> shf) & 63u); t[8u + p * 2u + 1u] = (uchar)((mj >> (shf + 8u)) & 63u);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint nblk = (tile_blks + 1u - lb2) >> 1u;
        Ld cur[P];
        #pragma unroll
        for (uint p = 0u; p < P; ++p) {
            if (p < nblk) {
                uint b0 = k_tile + lb2 + p * 2u;
                #pragma unroll
                for (uint r = 0u; r < R; ++r) {
                    cur[p].pv[r] = (SC_ON ? uint4(*reinterpret_cast<device const uint*>(params + ((row + r) * nb + b0) * 4u), 0u, 0u, 0u) : *reinterpret_cast<device const uint4*>(params + ((row + r) * nb + b0) * 4u));
                    cur[p].qw[r] = *reinterpret_cast<device const uint2*>(codes + ((row + r) * nb + b0) * 32u + sub16 * 2u);
                }
            }
        }
        for (uint i = 0u; i < nblk; i += P) {
            #pragma unroll
            for (uint p = 0u; p < P; ++p) {
                if (p == 0u || i + p < nblk) {
                    uint tb = lb2 + (i + p) * 2u;
                    blockR<AM, SC_ON, DQ1, A_LDS, A_CVTW, A_FMA, A_PARAM>(cur[p].pv, cur[p].qw, tb, warp * R, pair, qlane, acc, sh);
                }
            }
            if (i + P < nblk) {
                #pragma unroll
                for (uint p = 0u; p < P; ++p) {
                    if (i + P + p < nblk) {
                        uint bn = k_tile + lb2 + (i + P + p) * 2u;
                        #pragma unroll
                        for (uint r = 0u; r < R; ++r) {
                            cur[p].pv[r] = (SC_ON ? uint4(*reinterpret_cast<device const uint*>(params + ((row + r) * nb + bn) * 4u), 0u, 0u, 0u) : *reinterpret_cast<device const uint4*>(params + ((row + r) * nb + bn) * 4u));
                            cur[p].qw[r] = *reinterpret_cast<device const uint2*>(codes + ((row + r) * nb + bn) * 32u + sub16 * 2u);
                        }
                    }
                }
            }
        }
        if (k_tile + TILE_K < nb) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) acc[r] = simd_sum(acc[r]);
    if (lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < R; ++r) if (row + r < pc.n_rows) o0[row + r] = acc[r];
    }
}
