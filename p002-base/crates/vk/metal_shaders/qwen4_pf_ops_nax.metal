// LMTL_SLOTS: 0,1,2,3,4,5,6,7,8,9,10,11
// LMTL_PUSH: 30
// Qwen4 prefill's element-wise passes for M5+ (Apple10, Metal 4) only, in place of operators of `qwen4_pf_ops.metal`
// and `qwen4_qsa.metal`. They run on the shader cores. Memory traffic limits them, so each touches a row as few times
// as it can, and the projections they read are F16.
// - KIND 0: the norms of the feed-forward half's hyper-connection. It adds the mixer's output to the streams on the way
//   but does not store them: KIND 1 has to read them again anyway, and adds both halves' outputs.
// - KIND 1: the experts' and the shared expert's sum into the streams, with the mixer's, and the next layer's norms.
// - KIND 2: the recurrent layers' causal convolution and SiLU, in blocks of tokens.
// - KIND 3: the attention's queries, straight into the staging of `qwen4_qsa_nax.metal`, with its gates, keys and values.
//
// The streams stay FP32. F16 results are clamped to +-65504.
//
// Taking a pass's loads ahead of its arithmetic (KIND 0 and 1) and preparing queries, keys and values in one pass that
// stages the queries for the attention (KIND 3) follow Splash 1.9.1 (https://github.com/incoai/splash, commit 4250b86,
// Apache-2.0), under runtime/metal/kernels: shared/hyper_connection.metal and common/attention_qkv_prepare.h. See NOTICE.
#include <metal_stdlib>
using namespace metal;

#if SPEC_0 < 3 || SPEC_0 == 4 || SPEC_0 == 5
struct Pc { uint op; uint a0; uint a1; uint a2; uint a3; uint a4; float f0; float f1; }; // `qwen4_pf_ops`'s
#endif

inline half4 to_f16(float4 v) { return half4(clamp(v, -65504.0f, 65504.0f)); }

#if SPEC_0 <= 1
#ifndef SPEC_4
#define SPEC_4 0u
#endif
constexpr constant uint N = 2048u, STREAMS = 4u, EXPERTS = 8u;
constexpr constant uint THREADS = SPEC_1, SGS = THREADS / 32u;
constexpr constant uint RUNS = N / 4u / THREADS; // float4s a thread holds of a row

// The threadgroup's sum of each lane's `v`.
template <class V>
inline V sum_all(V v, threadgroup V* parts, uint lane, uint sg) {
    v = simd_sum(v);
    if (lane == 0u) { parts[sg] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = parts[0];
    #pragma unroll
    for (uint i = 1u; i < SGS; ++i) { v += parts[i]; }
    return v;
}

template <class V>
inline V max_all(V v, threadgroup V* parts, uint lane, uint sg) {
    v = simd_max(v);
    if (lane == 0u) { parts[sg] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = parts[0];
    #pragma unroll
    for (uint i = 1u; i < SGS; ++i) { v = max(v, parts[i]); }
    return v;
}

// Row `tok` of the streams times the norms' weights over each stream's RMS.
// When SPEC_4 != 0, also quantizes the F16-rounded normed streams in registers into `(out_i8, out_sc)`
// (SPEC_4 == 1: per-token full-K scale; SPEC_4 == 2048: per-stream scale) so `hc_down` skips `quant_x`.
inline void store_norms(
    thread float4 (&v)[STREAMS][RUNS],
    device const float4* weights,
    device half4* out,
    device char4* out_i8,
    device float* out_sc,
    ulong tok,
    float eps,
    threadgroup float4* parts,
    uint tid, uint lane, uint sg
) {
    float4 squares = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < STREAMS; ++s) {
        #pragma unroll
        for (uint i = 0u; i < RUNS; ++i) { squares[s] += dot(v[s][i], v[s][i]); }
    }
    const float4 scale = rsqrt(sum_all(squares, parts, lane, sg) * (1.0f / float(N)) + eps);
#if SPEC_4 != 0
    float4 amax4 = 0.0f;
#endif
    #pragma unroll
    for (uint s = 0u; s < STREAMS; ++s) {
        #pragma unroll
        for (uint i = 0u; i < RUNS; ++i) {
            const uint at = s * (N / 4u) + i * THREADS + tid;
            const half4 yh = to_f16(v[s][i] * scale[s] * weights[at]);
#if SPEC_4 != 2
            out[at] = yh;
#endif
#if SPEC_4 != 0
            const float4 yf = float4(yh);
            v[s][i] = yf;
            const float4 a = abs(yf);
            amax4[s] = max(amax4[s], max(max(a.x, a.y), max(a.z, a.w)));
#endif
        }
    }
#if SPEC_4 != 0
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 mx4 = max_all(amax4, parts, lane, sg);
    device char4* dst_i8 = out_i8 + tok * (STREAMS * N / 4u);
#if SPEC_4 == 1 || SPEC_4 == 2
    const float amax = max(max(mx4.x, mx4.y), max(mx4.z, mx4.w));
    const float sc = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) { out_sc[tok] = sc; }
    #pragma unroll
    for (uint s = 0u; s < STREAMS; ++s) {
        #pragma unroll
        for (uint i = 0u; i < RUNS; ++i) {
            const uint at = s * (N / 4u) + i * THREADS + tid;
            dst_i8[at] = char4(clamp(int4(rint(v[s][i] * inv)), -127, 127));
        }
    }
#else
    const float4 sc4 = mx4 * (1.0f / 127.0f);
    const float4 inv4 = select(float4(0.0f), 127.0f / mx4, mx4 > 0.0f);
    if (tid < STREAMS) { out_sc[tok * STREAMS + tid] = sc4[tid]; }
    #pragma unroll
    for (uint s = 0u; s < STREAMS; ++s) {
        #pragma unroll
        for (uint i = 0u; i < RUNS; ++i) {
            const uint at = s * (N / 4u) + i * THREADS + tid;
            dst_i8[at] = char4(clamp(int4(rint(v[s][i] * inv4[s])), -127, 127));
        }
    }
#endif
#endif
}
#endif

#if SPEC_0 == 0
// Threadgroup y: a token. SPEC_2 == 1 reads in-slot BF16 streams (first half of each token's FP32 row slot).
kernel void main0(
    device const uchar* streams_raw [[buffer(0)]],
    device const half4* mixer [[buffer(1)]],
    device const float4* mixer_inject [[buffer(2)]], // by token: a weight a stream
    device const float4* norm [[buffer(3)]],
    device half4* normed [[buffer(4)]],
    device uchar* dummy5 [[buffer(5)]],
    device uchar* dummy6 [[buffer(6)]],
    device uchar* dummy7 [[buffer(7)]],
    device uchar* dummy8 [[buffer(8)]],
    device uchar* dummy9 [[buffer(9)]],
    device char4* out_i8 [[buffer(10)]],
    device float* out_sc [[buffer(11)]],
    constant Pc& pc [[buffer(30)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float4 parts[SGS];
    const ulong tok = tgid.y;
    const ulong slot_off = tok * (STREAMS * N * 4u);
#if SPEC_2 == 0
    device const float4* row = reinterpret_cast<device const float4*>(streams_raw + slot_off) + tid;
#else
    device const bfloat4* row = reinterpret_cast<device const bfloat4*>(streams_raw + slot_off) + tid;
#endif
    const float4 inject = mixer_inject[tok];
    float4 v[STREAMS][RUNS], m[RUNS];
    #pragma unroll
    for (uint i = 0u; i < RUNS; ++i) { m[i] = float4(mixer[tok * (N / 4u) + i * THREADS + tid]); }
    #pragma unroll
    for (uint s = 0u; s < STREAMS; ++s) {
        #pragma unroll
        for (uint i = 0u; i < RUNS; ++i) { v[s][i] = fma(m[i], inject[s], float4(row[s * (N / 4u) + i * THREADS])); }
    }
    store_norms(v, norm, normed + tok * (STREAMS * N / 4u), out_i8, out_sc, tok, pc.f0, parts, tid, lane, sg);
}

#elif SPEC_0 == 1
// Threadgroup y: a token. a3: where `inject` holds each token's 8 sorted slots; a4: whether to write the next norms.
// SPEC_2 == 1 reads in-slot BF16 streams; SPEC_3 == 1 writes in-slot BF16 streams.
kernel void main0(
    device const half4* experts [[buffer(0)]], // by sorted slot
    device const half4* shared [[buffer(1)]],
    device const half4* x [[buffer(2)]],       // the feed-forward half's input
    device const float4* gate [[buffer(3)]],
    device const float* inject [[buffer(4)]],  // by token: a weight a stream; from a3 on, the slots
    device uchar* streams_raw [[buffer(5)]],
    device const float4* norm [[buffer(6)]],
    device half4* normed [[buffer(7)]],
    device const half4* mixer [[buffer(8)]],
    device const float4* mixer_inject [[buffer(9)]],
    device char4* out_i8 [[buffer(10)]],
    device float* out_sc [[buffer(11)]],
    constant Pc& pc [[buffer(30)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float gate_parts[SGS];
    threadgroup float4 parts[SGS];
    const ulong tok = tgid.y, at = tok * (N / 4u) + tid;
    const ulong slot_off = tok * (STREAMS * N * 4u);
#if SPEC_2 == 0
    device const float4* row_in = reinterpret_cast<device const float4*>(streams_raw + slot_off) + tid;
#else
    device const bfloat4* row_in = reinterpret_cast<device const bfloat4*>(streams_raw + slot_off) + tid;
#endif
#if SPEC_3 == 0
    device float4* row_out = reinterpret_cast<device float4*>(streams_raw + slot_off) + tid;
#else
    device bfloat4* row_out = reinterpret_cast<device bfloat4*>(streams_raw + slot_off) + tid;
#endif
    device const uint* slots = reinterpret_cast<device const uint*>(inject) + pc.a3 + tok * EXPERTS;
    const float4 w_mixer = mixer_inject[tok], w = reinterpret_cast<device const float4*>(inject)[tok];
    float4 v[STREAMS][RUNS], m[RUNS], sum[RUNS], own[RUNS];
    float open = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < RUNS; ++i) {
        m[i] = float4(mixer[at + i * THREADS]);
        own[i] = float4(shared[at + i * THREADS]);
        open += dot(float4(x[at + i * THREADS]), gate[i * THREADS + tid]);
        sum[i] = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < EXPERTS; ++k) { sum[i] += float4(experts[ulong(slots[k]) * (N / 4u) + i * THREADS + tid]); }
    }
    #pragma unroll
    for (uint s = 0u; s < STREAMS; ++s) {
        #pragma unroll
        for (uint i = 0u; i < RUNS; ++i) { v[s][i] = fma(m[i], w_mixer[s], float4(row_in[s * (N / 4u) + i * THREADS])); }
    }
    open = 1.0f / (1.0f + exp(-sum_all(open, gate_parts, lane, sg)));
#if SPEC_2 != SPEC_3
    threadgroup_barrier(mem_flags::mem_device);
#endif
    #pragma unroll
    for (uint s = 0u; s < STREAMS; ++s) {
        #pragma unroll
        for (uint i = 0u; i < RUNS; ++i) {
            v[s][i] = fma(fma(own[i], open, sum[i]), w[s], v[s][i]);
#if SPEC_3 == 0
            row_out[s * (N / 4u) + i * THREADS] = v[s][i];
#else
            row_out[s * (N / 4u) + i * THREADS] = bfloat4(v[s][i]);
#endif
        }
    }
    if (pc.a4 != 0u) { store_norms(v, norm, normed + tok * (STREAMS * N / 4u), out_i8, out_sc, tok, pc.f0, parts, tid, lane, sg); }
}

#elif SPEC_0 == 2
constexpr constant uint TOKS = SPEC_1;    // tokens a threadgroup
constexpr constant uint THREADS = SPEC_2; // each with four channels

// Threadgroup (x, y, z): channels x * 4 THREADS .. of tokens y * TOKS .. of segment z. Pushes as PF_OP_GDN_CONV_SILU.
kernel void main0(
    device const half* in [[buffer(0)]],
    device const float4* taps [[buffer(1)]],  // by channel, the oldest token's first
    device float* states [[buffer(2)]],       // by channel: the three tokens before the chunk, the oldest first
    device half* out [[buffer(3)]],
    device const uint* fr [[buffer(5)]],
    constant Pc& pc [[buffer(30)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint c = (tgid.x * THREADS + tid) * 4u, n_segs = (fr[3] & 0x40000000u) != 0u ? fr[5] : 0u;
    if (c >= pc.a0) { return; }
    const uint raw = pc.a4 > 0u ? pc.a4 : fr[3];
    const bool seg_write = (n_segs > 0u) && ((fr[7] & 0x80000000u) != 0u) && ((fr[3] & 0x20000000u) == 0u);
    uint start = 0u, tokens = raw & 0x0FFFFFFFu;
    if (n_segs > 0u) {
        if (tgid.z >= n_segs) { return; }
        device const uint* seg = fr + fr[6] + tgid.z * 4u;
        start = seg[0];
        tokens = seg[1];
    }
    const uint first = tgid.y * TOKS, last = min(first + TOKS, tokens);
    if (first >= tokens) { return; }
    const float4x4 w = transpose(float4x4(taps[c], taps[c + 1u], taps[c + 2u], taps[c + 3u]));
    device const half* x = in + ulong(start) * pc.a2 + c;
    const auto at = [&](uint t) { return float4(*reinterpret_cast<device const half4*>(x + ulong(t) * pc.a2)); };
    float4 h[3];
    if (first > 0u) {
        #pragma unroll
        for (uint i = 0u; i < 3u; ++i) { h[i] = at(first - 3u + i); }
    } else {
        const uint state_slot = seg_write ? ((fr[7] >> (4u * tgid.z)) & 0xFu) : fr[1];
        device packed_float3* state = reinterpret_cast<device packed_float3*>(states + ulong(state_slot) * ulong(pc.a3) + pc.a1) + c;
        if (seg_write) {
            h[0] = float4(0.0f); h[1] = float4(0.0f); h[2] = float4(0.0f);
        } else {
            const float4x3 s = float4x3(float3(state[0]), float3(state[1]), float3(state[2]), float3(state[3]));
            #pragma unroll
            for (uint i = 0u; i < 3u; ++i) { h[i] = float4(s[0][i], s[1][i], s[2][i], s[3][i]); }
        }
        // Only this threadgroup touches these channels' state, so it also leaves the next chunk's.
        if ((n_segs == 0u && (raw & 0x20000000u) == 0u) || seg_write) {
            float4 next[3];
            #pragma unroll
            for (uint i = 0u; i < 3u; ++i) { next[i] = tokens + i < 3u ? h[min(tokens + i, 2u)] : at(tokens + i - 3u); }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) { state[j] = packed_float3(next[0][j], next[1][j], next[2][j]); }
        }
    }
    device half* to = out + ulong(start) * pc.a0 + c;
    for (uint t = first; t < last; ++t) {
        const float4 v = at(t), y = h[0] * w[0] + h[1] * w[1] + h[2] * w[2] + v * w[3];
        *reinterpret_cast<device half4*>(to + ulong(t) * pc.a0) = to_f16(y / (1.0f + exp(-y)));
        h[0] = h[1];
        h[1] = h[2];
        h[2] = v;
    }
}

#elif SPEC_0 == 4
// Fused `PF_OP_GDN_NORM_GATE_F16` + per-token INT8 quantization directly into `(out_i8, out_sc)` for `w_out` INT8 NAX!
// SPEC_1 == 0: FP32 `gdn_out`; SPEC_1 == 1: FP16 `gdn_out` (2x lower DRAM bandwidth!).
// Grid: [1, N, 1], 256 threads (8 simdgroups, 4 heads/sg, 8 lanes/head, 16 dims/lane = 4 float4s).
#ifndef SPEC_1
#define SPEC_1 0u
#endif
#if SPEC_1 != 0
typedef half4 GdnIn4;
#else
typedef float4 GdnIn4;
#endif
kernel void main0(
    device const GdnIn4* gdn_out [[buffer(0)]], // [N, nv * 128] FP32 or F16
    device const half4*  qkvz_f16 [[buffer(1)]], // [N, qkvz_dim] F16 (z starts at conv_dim)
    device const float4* norm_w [[buffer(2)]],   // [128] FP32
    device char4*        out_i8 [[buffer(3)]],   // [N, nv * 128] INT8
    device float*        out_sc [[buffer(4)]],   // [N] FP32
    constant Pc& pc [[buffer(30)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    // pc.a0 = hd (128), pc.a1 = nv (32), pc.a2 = conv_dim, pc.a3 = qkvz_dim, pc.f0 = eps.
    const ulong tok = tgid.y;
    const uint head = sg * 4u + (lane >> 3u); // 0..31
    const uint hlane = lane & 7u;             // 0..7 (each holds 4 float4s = 16 dims of the 128-dim head)
    const ulong h_base4 = (tok * 32u + head) * 32u;
    const ulong z_base4 = (tok * ulong(pc.a3) + ulong(pc.a2)) / 4u + ulong(head) * 32u;

    float4 v[4];
    float ss = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint d4 = i * 8u + hlane;
        v[i] = float4(gdn_out[h_base4 + d4]);
        ss += dot(v[i], v[i]);
    }
    // 8-lane intra-head reduction (zero barriers!)
    ss += simd_shuffle_xor(ss, 1u);
    ss += simd_shuffle_xor(ss, 2u);
    ss += simd_shuffle_xor(ss, 4u);
    const float sc = rsqrt(ss * (1.0f / 128.0f) + pc.f0);

    float amax = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint d4 = i * 8u + hlane;
        const float4 zv = float4(qkvz_f16[z_base4 + d4]);
        const float4 gate = 1.0f / (1.0f + exp(-zv));
        const half4 yh = to_f16((v[i] * sc * norm_w[d4]) * gate);
        const float4 yf = float4(yh);
        v[i] = yf;
        const float4 a = abs(yf);
        amax = max(amax, max(max(a.x, a.y), max(a.z, a.w)));
    }

    threadgroup float parts[8];
    amax = simd_max(amax);
    if (lane == 0u) { parts[sg] = amax; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_max = parts[0];
    #pragma unroll
    for (uint i = 1u; i < 8u; ++i) { tot_max = max(tot_max, parts[i]); }
    const float q_sc = tot_max * (1.0f / 127.0f);
    const float inv = (tot_max > 0.0f) ? (127.0f / tot_max) : 0.0f;
    if (tid == 0u) { out_sc[tok] = q_sc; }

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint d4 = i * 8u + hlane;
        out_i8[h_base4 + d4] = char4(clamp(int4(rint(v[i] * inv)), -127, 127));
    }
}

#elif SPEC_0 == 5
// Segmented cold-lane `PF_OP_PLE_CONV_ADD` (Metal-only): starts from zero conv state per segment and writes
// the final 9-step conv state into `states[lane_slot * pc.a1 + c * 9]` when `fr[7] & 0x80000000u` is set.
kernel void main0(
    device const float* b0f [[buffer(0)]],
    device const float* b1f [[buffer(1)]],
    device float*       b2f [[buffer(2)]],
    device const float* b3f [[buffer(3)]],
    device float*       b4f [[buffer(4)]],
    device const uint*  b5u [[buffer(5)]],
    constant Pc&        pc  [[buffer(30)]],
    uint3               wg_id [[threadgroup_position_in_grid]],
    uint3               gid   [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint ch = pc.a0;
    if (c >= ch) { return; }
    const uint n_segs = ((b5u[3] & 0x40000000u) != 0u) ? b5u[5] : 0u;
    const uint raw_n = (pc.a2 > 0u) ? pc.a2 : b5u[3];
    const bool seg_write = (n_segs > 0u) && ((b5u[7] & 0x80000000u) != 0u) && ((b5u[3] & 0x20000000u) == 0u);
    const bool ro_verify = ((n_segs > 0u) && !seg_write) || ((raw_n & 0x20000000u) != 0u);
    const bool state_only = (raw_n & 0x10000000u) != 0u;
    uint m0 = 0u;
    uint m_end = raw_n & 0x0FFFFFFFu;
    if (n_segs > 0u) {
        const uint seg_idx = wg_id.z;
        if (seg_idx >= n_segs) { return; }
        const uint stab = b5u[6] + seg_idx * 4u;
        m0 = b5u[stab];
        m_end = m0 + b5u[stab + 1u];
    }
    const uint slot = seg_write ? ((b5u[7] >> (4u * wg_id.z)) & 0xFu) : b5u[1];
    const ulong so = ulong(slot) * ulong(pc.a1) + ulong(c) * 9u;
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    float h3 = 0.0f, h4 = 0.0f, h5 = 0.0f;
    float h6 = 0.0f, h7 = 0.0f, h8 = 0.0f;
    if (!seg_write) {
        h0 = b2f[so + 0u]; h1 = b2f[so + 1u]; h2 = b2f[so + 2u];
        h3 = b2f[so + 3u]; h4 = b2f[so + 4u]; h5 = b2f[so + 5u];
        h6 = b2f[so + 6u]; h7 = b2f[so + 7u]; h8 = b2f[so + 8u];
    }
    const ulong wo = ulong(c) * 4u;
    const float w0 = b1f[wo], w1 = b1f[wo + 1u], w2 = b1f[wo + 2u], w3 = b1f[wo + 3u];
    for (uint m = m0; m < m_end; ++m) {
        const float x = b0f[ulong(m) * ch + c];
        if (!state_only) {
            const float acc = h0 * w0 + h3 * w1 + h6 * w2 + x * w3;
            b4f[ulong(m) * ch + c] += b3f[ulong(m) * ch + c] + acc / (1.0f + exp(-acc));
        }
        h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = x;
    }
    if (!ro_verify) {
        b2f[so + 0u] = h0; b2f[so + 1u] = h1; b2f[so + 2u] = h2;
        b2f[so + 3u] = h3; b2f[so + 4u] = h4; b2f[so + 5u] = h5;
        b2f[so + 6u] = h6; b2f[so + 7u] = h7; b2f[so + 8u] = h8;
    }
}

#else
constexpr constant uint KV_FMT = SPEC_1;
constexpr constant float EPS = as_type<float>(SPEC_2), ROPE_BASE = as_type<float>(SPEC_3);
constexpr constant uint HD = 256u, HEADS = 8u, RUNS = HD / 128u; // dimensions a head, query heads a KV head
constexpr constant uint ROPED = 64u;                             // of a head's first dimensions, in pairs 32 apart
constexpr constant uint KV_WORDS = (KV_FMT == 2u) ? (4u + HD / 8u) : ((KV_FMT == 1u) ? (4u + HD / 4u) : (HD / 2u));

struct Pc { uint layer; uint ctx; uint n_head; uint n_kv; uint n_tokens; uint top_blk; float scale; }; // `qwen4_qsa_nax`'s

// NVFP4 KV quantization adapted from Splash 1.9.2 runtime/metal/kernels/common/kv_nvfp4.h (commit 9b9c018, Apache-2.0).
constant float NVFP4_MIDPOINTS[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
constexpr constant uint NVFP4_NAN_SCALE = 0x7Fu;

inline float nvfp4_scale(float amax) {
    const float y = clamp(amax * (1.0f / 6.0f), 0x1p-9f, 448.0f);
    const uint exponent = max(as_type<uint>(y) >> 23u, 127u - 6u) - 3u;
    const float quantum = as_type<float>(exponent << 23u);
    const float inverse = as_type<float>((254u - exponent) << 23u);
    return rint(y * inverse) * quantum;
}

inline uint nvfp4_scale_byte(float scale) {
    return uint(as_type<ushort>(half(scale * (1.0f / 256.0f)))) >> 7u;
}

inline uint nvfp4_code(float value, float scale) {
    const float magnitude = as_type<float>(as_type<uint>(value) & 0x7FFFFFFFu);
    uint code = 0u;
    #pragma unroll
    for (uint m = 0u; m < 7u; ++m) {
        code += uint((m & 1u) != 0u ? (magnitude >= NVFP4_MIDPOINTS[m] * scale)
                                    : (magnitude >  NVFP4_MIDPOINTS[m] * scale));
    }
    return (code != 0u && (as_type<uint>(value) & 0x80000000u) != 0u) ? (code | 8u) : code;
}

// Store a head's row of keys or values in F16 (`KV_FMT == 0`), Q8_0 (`KV_FMT == 1`), or NVFP4 (`KV_FMT == 2`).
inline void store_kv(device uint* row, thread const float4 (&v)[RUNS], uint lane) {
    #pragma unroll
    for (uint i = 0u; i < RUNS; ++i) {
        const uint at = i * 32u + lane;
        if (KV_FMT == 0u) {
            reinterpret_cast<device half4*>(row)[at] = to_f16(v[i]);
            continue;
        }
        if (KV_FMT == 2u) {
            const uint4 bits = as_type<uint4>(v[i]);
            uint nf = uint((bits.x & 0x7F800000u) == 0x7F800000u)
                    | uint((bits.y & 0x7F800000u) == 0x7F800000u)
                    | uint((bits.z & 0x7F800000u) == 0x7F800000u)
                    | uint((bits.w & 0x7F800000u) == 0x7F800000u);
            const float4 a = select(as_type<float4>(bits & 0x7FFFFFFFu), float4(0.0f), (bits & 0x7F800000u) == 0x7F800000u);
            float most = max(max(a.x, a.y), max(a.z, a.w));
            most = max(most, simd_shuffle_xor(most, 1u));
            most = max(most, simd_shuffle_xor(most, 2u));
            nf |= simd_shuffle_xor(nf, 1u);
            nf |= simd_shuffle_xor(nf, 2u);
            const float scale = nvfp4_scale(most);
            const uint sc_byte = (nf != 0u) ? NVFP4_NAN_SCALE : nvfp4_scale_byte(scale);
            const uint p16 = nvfp4_code(v[i].x, scale)
                           | (nvfp4_code(v[i].y, scale) << 4u)
                           | (nvfp4_code(v[i].z, scale) << 8u)
                           | (nvfp4_code(v[i].w, scale) << 12u);
            const uint p32 = p16 | (simd_shuffle_xor(p16, 1u) << 16u);
            if ((lane & 1u) == 0u) {
                row[4u + i * 16u + (lane >> 1u)] = p32;
            }
            const uint s1 = simd_shuffle_xor(sc_byte, 4u);
            const uint s2 = simd_shuffle_xor(sc_byte, 8u);
            const uint s3 = simd_shuffle_xor(s1, 8u);
            if ((lane & 15u) == 0u) {
                row[i * 2u + (lane >> 4u)] = sc_byte | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
            }
            continue;
        }
        const float4 a = abs(v[i]);
        float most = max(max(a.x, a.y), max(a.z, a.w));
        #pragma unroll
        for (ushort d = 1u; d < 8u; d <<= 1u) { most = max(most, simd_shuffle_xor(most, d)); }
        const float inverse = most > 0.0f ? 127.0f / most : 0.0f;
        reinterpret_cast<device char4*>(row + 4u)[at] = char4(clamp(int4(rint(v[i] * inverse)), -127, 127));
        if (lane % 8u == 0u) { reinterpret_cast<device half*>(row)[at / 8u] = half(most * (1.0f / 127.0f)); }
    }
}

// A head's row over its RMS times `norm`, its first ROPED values turned to the positions `at`.
inline void norm_rope(thread float4 (&v)[RUNS], device const float4* norm, uint3 at, uint lane) {
    float squares = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < RUNS; ++i) { squares += dot(v[i], v[i]); }
    const float scale = rsqrt(simd_sum(squares) * (1.0f / float(HD)) + EPS);
    #pragma unroll
    for (uint i = 0u; i < RUNS; ++i) { v[i] *= scale * norm[i * 32u + lane]; }
    const float4 other = simd_shuffle_xor(v[0], 8u);
    if (lane >= ROPED / 4u) { return; }
    const uint4 pair = (lane % 8u) * 4u + uint4(0u, 1u, 2u, 3u), r = pair % 3u;
    const uint4 p = select(select(uint4(at.x), uint4(at.z), r == 2u && pair < 30u), uint4(at.y), r == 1u && pair < 33u);
    float4 c;
    const float4 s = sincos(float4(p) * pow(float4(ROPE_BASE), -2.0f * float4(pair) / float(ROPED)), c);
    v[0] = lane < 8u ? v[0] * c - other * s : other * s + v[0] * c;
}

// In place of KIND 0 of `qwen4_qsa_nax.metal`, with its grid: threadgroup (x, y, z) takes the 4 tokens of group x of
// segment z for KV head y, a simdgroup a query head. The first four also store a token's keys and values each.
kernel void main0(
    device const half4* queries [[buffer(0)]], // by token and head: its queries, then its gates
    device const half4* keys [[buffer(1)]],
    device const half4* values [[buffer(2)]],
    device const float4* norm [[buffer(3)]],   // the queries', then the keys'
    device half4* staged [[buffer(4)]],
    device float4* gates [[buffer(5)]],
    device uint* kv [[buffer(6)]],
    device const uint* fr [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n_segs = (fr[3] & 0x40000000u) != 0u ? fr[5] : 0u;
    uint first = tgid.x * 4u, end = pc.n_tokens > 0u ? pc.n_tokens : (fr[3] & 0x0FFFFFFFu), list = tgid.x;
    if (n_segs > 0u) {
        if (tgid.z >= n_segs) { return; }
        device const uint* seg = fr + fr[6] + tgid.z * 4u;
        first += seg[0];
        end = seg[0] + seg[1];
        list += seg[3];
    }
    if (first >= end) { return; }
    staged += (ulong(list) * pc.n_kv + tgid.y) * (4u * HEADS * HD / 4u) + lane;
    const uint mode = (fr[3] & 0x80000000u) != 0u ? fr[4] : 0u;
    for (uint t = 0u; t < 4u; ++t) {
        const uint tok = first + t, row = (t * HEADS + sg) * (HD / 4u);
        if (tok >= end) {
            #pragma unroll
            for (uint i = 0u; i < RUNS; ++i) { staged[row + i * 32u] = 0.0h; }
            continue;
        }
        uint3 at = fr[0] + tok;
        if (mode == 1u) { at = fr[5] + tok; }
        if (mode == 2u) { at = uint3(fr[8u + tok * 3u], fr[9u + tok * 3u], fr[10u + tok * 3u]); }
        const ulong head = ulong(tok) * pc.n_head + tgid.y * HEADS + sg;
        device const half4* q = queries + head * (2u * HD / 4u) + lane;
        float4 v[RUNS], u[RUNS];
        #pragma unroll
        for (uint i = 0u; i < RUNS; ++i) {
            v[i] = float4(q[i * 32u]);
            gates[head * (HD / 4u) + i * 32u + lane] = float4(q[HD / 4u + i * 32u]);
        }
        norm_rope(v, norm, at, lane);
        #pragma unroll
        for (uint i = 0u; i < RUNS; ++i) { staged[row + i * 32u] = half4(v[i] * pc.scale); }
        if (sg != t) { continue; }
        const ulong from = (ulong(tok) * pc.n_kv + tgid.y) * (HD / 4u) + lane;
        #pragma unroll
        for (uint i = 0u; i < RUNS; ++i) {
            v[i] = float4(keys[from + i * 32u]);
            u[i] = float4(values[from + i * 32u]);
        }
        norm_rope(v, norm + HD / 4u, at, lane);
        device uint* to = kv + (ulong(pc.layer) * pc.ctx + fr[0] + tok) * (2u * pc.n_kv * KV_WORDS);
        store_kv(to + tgid.y * KV_WORDS, v, lane);
        store_kv(to + (pc.n_kv + tgid.y) * KV_WORDS, u, lane);
    }
}
#endif
