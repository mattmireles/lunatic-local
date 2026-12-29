// LMTL_SLOTS: 0,1,2,3,4,5,6,7,8
// LMTL_PUSH: 30
// Qwen4 prefill matrix products on the Neural Accelerators of M5+ (Apple10, Metal 4) only, in place of
// `qwen4_mm.metal` and `qwen4_moe_mm.metal`.
//
// Each lane decodes its share of a step straight into `matmul2d`'s operands, with no threadgroup staging of weights or
// activations. A simdgroup takes 32 weight rows by 32 tokens, as two multiplies of 16 tokens that share the decoded
// weights: with one of 32, or with more tokens, the compiler runs out of registers and the tile takes 1.2-1.4x as long.
// - KIND 0: dense projections, to FP32 or F16.
// - KIND 1: gate + up + SwiGLU of one expert, reading each token's activations where they lie.
// - KIND 2: the experts' down projection, from KIND 1's rows, which lie in sorted order.
// - KIND 3: a hyper-connection's up projection and the gate mix that follows it.
//
// Range: activations are F16 (BF16 in KIND 2, all of whose values it takes) and sums FP32. A decoded weight must fit
// half (65504), except in BF16 tensors, which go in as they are. F16 results are clamped to +-65504.
//
// Adapted from Splash 1.9.1 (https://github.com/incoai/splash, commit 4250b86, Apache-2.0) and changed to this project's
// weight layout, activation formats and expert tables. Under runtime/metal/kernels: common/matmul_lanes.h (the lane
// layout), common/gguf_matrix_tile.h (decoding into registers, fragments of 16 rows) and common/moe_matrix_tile.h (the
// expert tiles, their staged scales and rows read in place). Splash's GGUF decoding follows ggml's (MIT, Copyright (c)
// 2023-2026 The ggml authors). See NOTICE.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constexpr constant uint KIND = SPEC_0;
constexpr constant uint FMT  = SPEC_1; // Q4_MOE_*
constexpr constant uint SGS  = SPEC_3; // simdgroups per threadgroup, each with its own 32 weight rows or tensor
constexpr constant uint COLS = 32u;    // weight rows per simdgroup
constexpr constant uint FRAG = 16u;    // tokens per matmul
constexpr constant uint TOKS = 2u * FRAG;

// Bytes of codes and parameters per 256 weights.
constexpr constant uint CB = (FMT == 0u || FMT == 1u || FMT == 15u) ? 128u : ((FMT == 2u) ? 160u : ((FMT == 4u) ? 192u : ((FMT == 5u) ? 256u : ((FMT == 22u) ? 1024u : 512u))));
constexpr constant uint PB = (FMT == 0u) ? 8u : ((FMT == 4u) ? 18u : 16u);
constexpr constant bool SCALED = FMT < 20u;
constexpr constant uint HALVES = FMT == 4u ? 2u : 1u; // scales per 32 weights

#if SPEC_0 == 2
typedef bfloat X;
#else
typedef half X;
#endif
#if SPEC_1 == 20
typedef bfloat W;
#else
typedef half W;
#endif
#if SPEC_1 == 1 || SPEC_1 == 2
typedef float2 Coef; // a weight is x * code + y
#else
typedef float Coef;
#endif

constant float IQ4NL[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f};

// Lane layout of matmul2d(16, 32, 32)'s 16-bit operands on Apple10, checked at load (`prefill_nax_ok`). Right element
// 4 (4 t + j) + i is weight row lane_row + 8 j, input 16 t + lane_k + i; left element 4 (2 t + j) + i is token
// lane_row + 8 j and the same input. The destination lies like the left operand, with weight rows for inputs.
inline uint lane_k(uint lane) { return ((lane >> 3u) & 1u) * 8u + (lane & 1u) * 4u; }
inline uint lane_row(uint lane) { return ((lane >> 4u) & 1u) * 4u + ((lane >> 1u) & 3u); }
// Token within its fragment, and weight row within the 32, of run `q` of four destination elements.
inline uint2 run_at(uint q, uint lane) { return uint2(lane_row(lane) + 8u * (q % 2u), lane_k(lane) + 16u * (q / 2u)); }

// Unsigned codes go through half's subnormals, where code c is c * 2^-24 exactly.
constexpr constant float CODE = 0x1p24f;

// Scale (and offset) of weights `ib * 32 ..`, or in Q6_K of the 16 from `ib * 32 + 16 h`, from a 256-weight header.
inline Coef coef(device const uchar* p, uint ib, uint h) {
#if SPEC_1 == 0
    const uint2 v = *reinterpret_cast<device const uint2*>(p);
    const uint ls = ((v.y >> (4u * ib)) & 0xFu) | (((v.x >> (16u + 2u * ib)) & 3u) << 4u);
    return float(as_type<half2>(v.x).x) * float(int(ls) - 32);
#elif SPEC_1 == 1 || SPEC_1 == 2
    const uint4 v = *reinterpret_cast<device const uint4*>(p);
    uint sc, mn;
    if (ib < 4u) {
        sc = (v.y >> (8u * ib)) & 63u;
        mn = (v.z >> (8u * ib)) & 63u;
    } else {
        const uint i = 8u * (ib - 4u);
        sc = ((v.w >> i) & 0xFu) | (((v.y >> i) >> 2u) & 0x30u);
        mn = ((v.w >> (i + 4u)) & 0xFu) | (((v.z >> i) >> 2u) & 0x30u);
    }
    const float2 dm = float2(as_type<half2>(v.x));
    return float2(dm.x * float(sc) * CODE, -dm.y * float(mn));
#elif SPEC_1 == 4
    // 18-byte headers are only 2-byte aligned.
    return float(*reinterpret_cast<device const half*>(p + 16u)) * float(reinterpret_cast<device const char*>(p)[2u * ib + h]);
#else
    return float(reinterpret_cast<device const half*>(p)[ib]);
#endif
}

// Four unsigned codes, one a byte, as half subnormals.
inline float4 codes4(uint v) {
    return float4(as_type<half4>(uint2((v & 0xFFu) | ((v & 0xFF00u) << 8u), ((v >> 16u) & 0xFFu) | ((v >> 8u) & 0xFF0000u))));
}

// Weights of block `ib` (32 weights) at inputs 4 c .. 4 c + 3, in `lo`, and 16 + 4 c .., in `hi`, each rounded once.
inline void chunk(device const uchar* codes, uint ib, uint c, threadgroup const half2* lut, Coef s, Coef s_hi, thread vec<W, 4>& lo, thread vec<W, 4>& hi) {
#if SPEC_1 == 0
    const uint v = *reinterpret_cast<device const uint*>(codes + ib * 16u + c * 4u);
    uint a = v & 0x0F0F0F0Fu, b = (v >> 4u) & 0x0F0F0F0Fu;
    a |= a >> 4u;
    b |= b >> 4u;
    lo = half4(float4(half4(lut[a & 0xFFu], lut[(a >> 16u) & 0xFFu])) * s);
    hi = half4(float4(half4(lut[b & 0xFFu], lut[(b >> 16u) & 0xFFu])) * s);
#elif SPEC_1 == 1 || SPEC_1 == 2
    const uint sh = (ib & 1u) * 4u;
    #if SPEC_1 == 1
    device const uint* q = reinterpret_cast<device const uint*>(codes + (ib >> 1u) * 32u + c * 4u);
    const uint2 v = (uint2(q[0], q[4]) >> sh) & 0x0F0F0F0Fu;
    #else
    device const uint* h = reinterpret_cast<device const uint*>(codes + c * 4u);
    device const uint* q = reinterpret_cast<device const uint*>(codes + 32u + (ib >> 1u) * 32u + c * 4u);
    const uint2 v = ((uint2(q[0], q[4]) >> sh) & 0x0F0F0F0Fu) | (((uint2(h[0], h[4]) >> ib) & 0x01010101u) << 4u);
    #endif
    lo = half4(fma(codes4(v.x), float4(s.x), float4(s.y)));
    hi = half4(fma(codes4(v.y), float4(s.x), float4(s.y)));
#elif SPEC_1 == 4
    const uint r = ib & 3u, part = ib >> 2u;
    device const uint* q = reinterpret_cast<device const uint*>(codes + part * 64u + (r & 1u) * 32u + c * 4u);
    device const uint* h = reinterpret_cast<device const uint*>(codes + 128u + part * 32u + c * 4u);
    const uint2 v = ((uint2(q[0], q[4]) >> ((r >> 1u) * 4u)) & 0x0F0F0F0Fu) | (((uint2(h[0], h[4]) >> (2u * r)) & 0x03030303u) << 4u);
    lo = half4(fma(codes4(v.x), float4(s * CODE), float4(s * -32.0f)));
    hi = half4(fma(codes4(v.y), float4(s_hi * CODE), float4(s_hi * -32.0f)));
#elif SPEC_1 == 5
    device const char4* q = reinterpret_cast<device const char4*>(codes + ib * 32u + c * 4u);
    lo = half4(float4(q[0]) * s);
    hi = half4(float4(q[4]) * s);
#elif SPEC_1 == 15
    const uchar4 raw = *reinterpret_cast<device const uchar4*>(codes + ib * 16u + c * 4u);
    lo = half4(float4(char4(raw & 0x0Fu) - char4(8)) * s);
    hi = half4(float4(char4(raw >> 4u)   - char4(8)) * s);
#elif SPEC_1 == 22
    device const float4* q = reinterpret_cast<device const float4*>(codes + ib * 128u + c * 16u);
    lo = half4(q[0]);
    hi = half4(q[4]);
#else
    device const vec<W, 4>* q = reinterpret_cast<device const vec<W, 4>*>(codes + ib * 64u + c * 8u);
    lo = q[0];
    hi = q[4];
#endif
}

struct Weights {
    device const uchar* codes;  // of the simdgroup's first row
    device const uchar* params;
    uint blocks;                // of 256 weights a row
};

typedef float4 Sums[2][4]; // [fragment][run], see `run_at`

// Rows of 256-weight blocks `first .. last` times F fragments of 16 tokens, whose activations start at `rows[f][j]`
// for the lane's tokens lane_row + 8 j.
template <uint F>
inline void sums_of(thread device const X* (&rows)[2][2], Weights w, uint first, uint last, threadgroup const half2* lut, threadgroup Coef* stage, uint lane, thread Sums& out) {
    constexpr auto desc = matmul2d_descriptor(int(FRAG), int(COLS), 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<X, W, float>();
    auto b = op.template get_right_input_cooperative_tensor<X, W, float>();
    auto s0 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    auto s1 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) {
        s0[e] = 0.0f;
        if (F > 1u) { s1[e] = 0.0f; }
    }
    const uint y = lane_row(lane), c = lane_k(lane) / 4u;
    const ulong c8 = ulong(8u * w.blocks) * CB; // to the lane's next weight row
    device const uchar* cw = w.codes + ulong(y * w.blocks) * CB;
    device const uchar* pw = w.params + ulong(lane * w.blocks) * PB;
    for (uint blk = first; blk < last; ++blk) {
        if (SCALED) {
            // Four lanes need a row's scales: each lane unpacks those of one row for all.
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i = 0u; i < 8u * HALVES; ++i) { stage[i * 32u + lane] = coef(pw + blk * PB, i / HALVES, i % HALVES); }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint ib = 0u; ib < 8u; ++ib) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                Coef s = Coef(0.0f), s_hi = Coef(0.0f);
                if (SCALED) { s = stage[ib * HALVES * 32u + y + 8u * j]; }
                if (HALVES > 1u) { s_hi = stage[(ib * HALVES + 1u) * 32u + y + 8u * j]; }
                vec<W, 4> lo, hi;
                chunk(cw + j * c8 + blk * CB, ib, c, lut, s, s_hi, lo, hi);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    b[4u * j + i] = lo[i];
                    b[16u + 4u * j + i] = hi[i];
                }
            }
            const uint at = (blk * 8u + ib) * 32u;
            #pragma unroll
            for (uint f = 0u; f < F; ++f) {
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    const vec<X, 4> v0 = *reinterpret_cast<device const vec<X, 4>*>(rows[f][j] + at);
                    const vec<X, 4> v1 = *reinterpret_cast<device const vec<X, 4>*>(rows[f][j] + at + 16u);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        a[4u * j + i] = v0[i];
                        a[8u + 4u * j + i] = v1[i];
                    }
                }
                if (f == 0u) { op.run(a, b, s0); } else { op.run(a, b, s1); }
            }
        }
    }
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        out[0][q] = float4(s0[4u * q], s0[4u * q + 1u], s0[4u * q + 2u], s0[4u * q + 3u]);
        if (F > 1u) { out[1][q] = float4(s1[4u * q], s1[4u * q + 1u], s1[4u * q + 2u], s1[4u * q + 3u]); }
    }
}

// `sums_of` for `live` tokens, at most TOKS; the last one again stands in for those past it. A token's sums are the same
// bits whatever the other rows hold.
template <class Row>
inline void sums(Row row, uint live, Weights w, uint first, uint last, threadgroup const half2* lut, threadgroup Coef* stage, uint lane, thread Sums& out) {
    device const X* rows[2][2];
    #pragma unroll
    for (uint f = 0u; f < 2u; ++f) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) { rows[f][j] = row(min(f * FRAG + lane_row(lane) + 8u * j, live - 1u)) + lane_k(lane); }
    }
    if (live <= FRAG) { sums_of<1>(rows, w, first, last, lut, stage, lane, out); } else { sums_of<2>(rows, w, first, last, lut, stage, lane, out); }
}

inline half4 to_f16(float4 v) { return half4(clamp(v, -65504.0f, 65504.0f)); }

// The code pairs of IQ4_XS, by both nibbles.
inline void fill_lut(threadgroup half2* lut, uint tid) {
    if (FMT != 0u) { return; }
    for (uint i = tid; i < 256u; i += SGS * 32u) { lut[i] = half2(half(IQ4NL[i & 15u]), half(IQ4NL[i >> 4u])); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#if SPEC_0 == 0 || SPEC_0 == 3
struct Pc { uint M; uint N; uint K; uint split_k; uint hc; }; // `qwen4_mm`'s

// Threadgroup (x, y, z): weight rows x * 32 SGS .., tokens y * 32 .., part z of K. KIND 3 has a tensor of M rows a stream.
kernel void main0(
    device const uchar* codes [[buffer(0)]],
    device const uchar* params [[buffer(1)]],
    device const half* x [[buffer(2)]],
    device void* out [[buffer(3)]],
    device const half* xn [[buffer(4)]],  // KIND 3: the streams that the gates weigh
    device half* out_f16 [[buffer(5)]],   // KIND 3: `out` in F16
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup half2 lut[FMT == 0u ? 256 : 1];
    alignas(16) threadgroup Coef stage[SGS][SCALED ? 8u * HALVES * 32u : 1u];
    fill_lut(lut, tid);
    const uint tile = (tgid.x * SGS + sg) * COLS, tok0 = tgid.y * TOKS;
    if (tile >= pc.M || tok0 >= pc.N) { return; }
    // The last tile overlaps the one before it when 32 does not divide the rows; both write the same values.
    const uint row0 = min(tile, pc.M - COLS), live = min(pc.N - tok0, TOKS), blocks = pc.K / 256u, K = pc.K;
    device const half* rows = x + ulong(tok0) * K;
    const auto row = [rows, K](uint t) { return rows + ulong(t) * K; };
    Sums s;
#if SPEC_0 == 0
    const uint part = (blocks + pc.split_k - 1u) / pc.split_k;
    const Weights w = {codes + ulong(row0 * blocks) * CB, params + ulong(row0 * blocks) * PB, blocks};
    sums(row, live, w, tgid.z * part, min((tgid.z + 1u) * part, blocks), lut, stage[sg], lane, s);
#else
    float4 mix[2][4];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) { mix[i / 4u][i % 4u] = 0.0f; }
    for (uint h = 0u; h < pc.hc; ++h) {
        const Weights w = {codes + ulong((h * pc.M + row0) * blocks) * CB, params + ulong((h * pc.M + row0) * blocks) * PB, blocks};
        sums(row, live, w, 0u, blocks, lut, stage[sg], lane, s);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint2 at = run_at(i % 4u, lane);
            const uint t = i / 4u * FRAG + at.x;
            if (t >= live) { continue; }
            const float4 v = float4(*reinterpret_cast<device const half4*>(xn + ulong((tok0 + t) * pc.hc + h) * pc.M + row0 + at.y));
            mix[i / 4u][i % 4u] += v / (1.0f + exp(-s[i / 4u][i % 4u]));
        }
    }
#endif
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint2 at = run_at(i % 4u, lane);
        const uint t = i / 4u * FRAG + at.x;
        if (t >= live) { continue; }
        const ulong o = ulong(tgid.z * pc.N + tok0 + t) * pc.M + row0 + at.y;
        // Rows start at any multiple of four elements when the last tile is shifted, but not of sixteen bytes.
#if SPEC_0 == 3
        const float4 v = mix[i / 4u][i % 4u] * (1.0f / float(pc.hc));
        #if SPEC_2 == 0
        *reinterpret_cast<device packed_float4*>(static_cast<device float*>(out) + o) = v;
        #endif
        *reinterpret_cast<device packed_half4*>(out_f16 + o) = to_f16(v);
#elif SPEC_2 == 0
        *reinterpret_cast<device packed_float4*>(static_cast<device float*>(out) + o) = s[i / 4u][i % 4u];
#else
        *reinterpret_cast<device packed_half4*>(static_cast<device half*>(out) + o) = to_f16(s[i / 4u][i % 4u]);
#endif
    }
}

#else
constexpr constant uint EXP_C_BYTES   = SPEC_5; // bytes from expert to expert where they are streamed, or 0
constexpr constant uint EXP_P_BYTES   = SPEC_6;
constexpr constant uint PINNED_PARAMS = SPEC_7;
struct Pc { uint M; uint K; uint k_exp; }; // `qwen4_moe_mm`'s

// Buffers, tile table and streamed experts as in `qwen4_moe_mm`. Threadgroup (x, y): weight rows x * 32 .. of the gate
// and the up tensor (KIND 1) or x * 64 .. (KIND 2) of tile y, which holds any number of tokens of one expert.
kernel void main0(
    device const uchar* codes [[buffer(0)]],
    device const uchar* params [[buffer(1)]],
    device const X* x [[buffer(2)]],          // KIND 1: by token; KIND 2: by sorted slot
    device const uint* sslots [[buffer(3)]],
    device const uint* ttab [[buffer(4)]],
    device const uchar* aux [[buffer(5)]],    // KIND 1: the up codes; KIND 2: the routing weights
    device void* out [[buffer(6)]],           // by sorted slot: KIND 1 BF16, KIND 2 F16
    device const uchar* up_params [[buffer(8)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    static_assert(SGS == 2u, "a simdgroup for the gate and one for up");
    if (tgid.y >= ttab[0]) { return; }
    const uint eid = ttab[1u + tgid.y * 3u], start = ttab[2u + tgid.y * 3u], cnt = ttab[3u + tgid.y * 3u];
    if (cnt == 0u) { return; }
    threadgroup half2 lut[FMT == 0u ? 256 : 1];
    alignas(16) threadgroup Coef stage[SGS][SCALED ? 8u * HALVES * 32u : 1u];
    fill_lut(lut, tid);

    const uint K = pc.K, blocks = K / 256u;
#if SPEC_0 == 1
    alignas(16) threadgroup float gate[TOKS][COLS];
    const uint row0 = tgid.x * COLS;
    device const uchar* cp = sg == 0u ? codes : aux;
    device const uchar* pp = sg == 0u ? params : up_params;
#else
    const uint row0 = (tgid.x * 2u + sg) * COLS;
    device const uchar* cp = codes;
    device const uchar* pp = params;
#endif
    if (EXP_C_BYTES != 0u) {
        cp += ulong(PINNED_PARAMS != 0u ? eid & 0xFFFFu : eid) * EXP_C_BYTES;
        pp += ulong(PINNED_PARAMS != 0u ? eid >> 16u : eid) * EXP_P_BYTES;
    } else {
        cp += ulong(eid * pc.M * blocks) * CB;
        pp += ulong(eid * pc.M * blocks) * PB;
    }
    const Weights w = {cp + ulong(row0 * blocks) * CB, pp + ulong(row0 * blocks) * PB, blocks};
    for (uint at0 = start; at0 < start + cnt; at0 += TOKS) {
        const uint live = min(start + cnt - at0, TOKS);
        Sums s;
#if SPEC_0 == 1
        const uint k_exp = pc.k_exp;
        sums([=](uint t) { return x + ulong(sslots[at0 + t] / k_exp) * K; }, live, w, 0u, blocks, lut, stage[sg], lane, s);
        threadgroup_barrier(mem_flags::mem_threadgroup); // the up tensor's simdgroup has read the last tokens' gate
#else
        sums([=](uint t) { return x + ulong(at0 + t) * K; }, live, w, 0u, blocks, lut, stage[sg], lane, s);
#endif
#if SPEC_0 == 1
        if (sg == 0u) {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint2 at = run_at(i % 4u, lane);
                *reinterpret_cast<threadgroup float4*>(&gate[i / 4u * FRAG + at.x][at.y]) = s[i / 4u][i % 4u];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) { continue; }
#endif
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint2 at = run_at(i % 4u, lane);
            const uint t = i / 4u * FRAG + at.x;
            if (t >= live) { continue; }
            const ulong o = ulong(at0 + t) * pc.M + row0 + at.y;
#if SPEC_0 == 1
            const float4 g = *reinterpret_cast<threadgroup const float4*>(&gate[t][at.y]);
            *reinterpret_cast<device bfloat4*>(static_cast<device bfloat*>(out) + o) = bfloat4(g / (1.0f + exp(-g)) * s[i / 4u][i % 4u]);
#else
            *reinterpret_cast<device half4*>(static_cast<device half*>(out) + o) = to_f16(s[i / 4u][i % 4u] * reinterpret_cast<device const float*>(aux)[sslots[at0 + t]]);
#endif
        }
    }
}
#endif
