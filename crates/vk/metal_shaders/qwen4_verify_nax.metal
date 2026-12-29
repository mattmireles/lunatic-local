// LMTL_SLOTS: 0,1,2,3,4,5,6,7,8,9
// LMTL_PUSH: 30
// Qwen4 verify pass (2..8 tokens in one forward) on the Neural Accelerators of M5+ (Apple10, Metal 4) only. The kinds
// that keep no state of a conversation (0, 1, 2, 5, 6 and 9) also take up to 16 tokens, from several conversations.
//
// At 8 tokens, and at 16, the multiply is nearly free and the weights' trip from memory sets the time, so the K loops do
// nothing else: each lane decodes its share of a step straight into `matmul2d`'s operands, with no threadgroup staging
// and no barrier. (Operands read by `matmul2d` from device memory took 1.6-3x as long on a 20-core M5 Pro.)
// - KIND 0: dense projections. Q8_0 keeps the arithmetic of its GEMV: whole int8 activations go in and each block's
//   sums are scaled by its activation scale afterwards. BF16 and F16 weights meet FP32 activations.
// - KIND 1: gate + up + SwiGLU of one expert, for all M tokens (a tile costs about the same at 1 token and at 16),
//   storing only the tokens routed to it.
// - KIND 2: the experts' down projection, from KIND 1's rows, which lie in sorted order.
// - KIND 3: reports where a lane's operand elements lie, which the others take for granted.
// - KIND 4: the recurrent layers' delta rule with the norm and gate that follow it.
// - KIND 5: a hyper-connection's up projection (kind 0) and the gate mix that follows it.
// - KIND 6: a layer's output into the residual streams and their norm.
// - KINDS 7 and 8: the sparse attention's block scores and its split-K attention.
// - KIND 9: the router's choice and its order by expert.
//
// Kinds 0, 1, 2 and 5 are adapted from Splash 1.9.1 (https://github.com/incoai/splash, commit 4250b86, Apache-2.0) and
// changed to this project's weight layout, activation formats and expert tables. Under runtime/metal/kernels:
// common/matmul_lanes.h (the lane layout, which every kind uses), common/gguf_matrix_tile.h and
// decode/linear_gguf_matrix.metal (decoding into registers, the split along K, the fused mix) and
// common/moe_matrix_tile.h (the expert tiles and their staged scales). Splash's GGUF decoding follows ggml's (MIT,
// Copyright (c) 2023-2026 The ggml authors). See NOTICE.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constexpr constant uint FMT  = SPEC_1; // Q4_MOE_* (kinds 1, 2); 0 Q8_0, 1 BF16, 2 F16, 3 Q4_0 (kind 0)
constexpr constant uint M    = SPEC_2; // tokens: up to 16 in state steps (4, 7, 8), up to 32 in stateless (0, 1, 2, 5, 9)
constexpr constant uint HALVES = (M + 7u) / 8u;   // 8-token halves a lane holds: 1..4
constexpr constant uint FRAGS  = (M + 15u) / 16u; // 16-token matmul2d fragments: 1 or 2
constexpr constant uint COLS = SPEC_3; // weight rows per simdgroup: 16 or 32
constexpr constant uint RUNS = COLS / 8u;
constexpr constant uint STEP = 32u;    // inputs per matmul
constexpr constant uint TILE = 16u;    // token rows per matmul: the fewest it takes when both operands are in registers

// Lane layout of matmul2d(16, COLS, 32)'s 16-bit operands on Apple10, checked at load by KIND 3 (i < 4, t < 2). Right
// element 4 (RUNS t + j) + i is weight row lane_row + 8 j, input 16 t + lane_k + i. Left element 4 (2 t + j) + i is
// token lane_row + 8 j and the same input, and the destination lies like the left operand with columns for inputs: of its
// elements, 8 c + 4 j + i (c < COLS / 16) are token lane_row + 8 j, columns 16 c + lane_k + i. Up to 8 tokens leave j = 1
// as padding.
inline uint lane_k(uint lane) { return ((lane >> 3u) & 1u) * 8u + (lane & 1u) * 4u; }
inline uint lane_row(uint lane) { return ((lane >> 4u) & 1u) * 4u + ((lane >> 1u) & 3u); }

// `matmul2d` multiplies halves. An FP32 value goes in as its rounding to half and, in a second multiply, what the rounding
// left out, times 4096 to stay clear of half's subnormals.
constexpr constant float LOW = 4096.0f;
inline half4 low4(float4 v, half4 rounded) { return half4((v - float4(rounded)) * LOW); }

#if SPEC_0 == 0 || SPEC_0 == 5 || SPEC_0 == 11
#if SPEC_1 == 0 || SPEC_1 == 3
typedef int8_t X;  // int8 activations directly into Apple10 INT8 NAX
typedef int8_t W;
typedef int32_t D;
typedef char Act;
#if SPEC_1 == 3
typedef uchar Code;
#else
typedef char Code;
#endif
#elif SPEC_1 == 1
typedef half X;  // FP32 activations in two halves; BF16 weights go in as they are
typedef bfloat W;
typedef float D;
typedef float Act;
typedef bfloat Code;
#else
typedef half X;
typedef half W;
typedef float D;
typedef float Act;
typedef half Code;
#endif

// One simdgroup's sums of weight rows row0 .. row0 + COLS for all tokens (up to 32 via FRAGS=1..2 fragments of 16),
// over blocks `first`, `first + step`, ... of 32 inputs, into `acc[H * (COLS/16) + c]`. Nothing is rounded to half on
// the way: M=1 decode sums in FP32, and a later int8 rounding would amplify the difference.
inline void dense_sums(
    device const Code* codes, device const half* params, device const Act* act, device const float* asc,
    uint nb, uint row0, uint first, uint step, uint lane, thread float4 (&acc)[HALVES * (COLS / 16u)]
) {
    const uint k = nb * 32u, y = lane_row(lane);
    constexpr auto desc = matmul2d_descriptor(int(TILE), int(COLS), int(STEP), false, true, false,
        (FMT == 0u || FMT == 3u) ? matmul2d_descriptor::mode::multiply : matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto x = op.template get_left_input_cooperative_tensor<X, W, D>();
    auto w = op.template get_right_input_cooperative_tensor<X, W, D>();
    auto sums0 = op.template get_destination_cooperative_tensor<decltype(x), decltype(w), D>();
#if SPEC_1 != 0 && SPEC_1 != 3
    auto xl = op.template get_left_input_cooperative_tensor<X, W, D>();
    auto low0 = op.template get_destination_cooperative_tensor<decltype(x), decltype(w), D>();
#if SPEC_2 > 16
    auto sums1 = op.template get_destination_cooperative_tensor<decltype(x), decltype(w), D>();
    auto low1 = op.template get_destination_cooperative_tensor<decltype(x), decltype(w), D>();
#endif
#endif
    constexpr uint OWN = COLS / 16u;
    #pragma unroll
    for (uint c = 0u; c < HALVES * OWN; ++c) { acc[c] = 0.0f; }
    #pragma unroll
    for (ushort e = 0; e < COLS / 2u; ++e) { sums0[e] = D(0); }
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) { x[e] = X(0); }
#if SPEC_1 != 0 && SPEC_1 != 3
    #pragma unroll
    for (ushort e = 0; e < COLS / 2u; ++e) {
        low0[e] = 0.0f;
#if SPEC_2 > 16
        sums1[e] = 0.0f; low1[e] = 0.0f;
#endif
    }
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) { xl[e] = 0.0h; }
#endif

    const bool live = y < M;
#if SPEC_1 == 3
    const uint k_half = nb * 16u;
    device const uchar* cw = codes + ulong(row0 + y) * k_half + lane_k(lane);
#else
    device const Code* cw = codes + ulong(row0 + y) * k + lane_k(lane);
#endif
    device const Act* cx = act + y * k + lane_k(lane);
#if SPEC_1 == 0 || SPEC_1 == 3
    device const half* d = params + ulong(row0 + lane_k(lane)) * nb;
    device const float* sa = asc + y * nb;
#endif
    for (uint b = first; b < nb; b += step) {
        #pragma unroll
        for (uint j = 0u; j < RUNS; ++j) {
#if SPEC_1 == 3
            device const uchar* q = cw + ulong(8u * j) * k_half + b * 16u;
            const uchar4 raw = *reinterpret_cast<device const uchar4*>(q);
            const char4 lo = char4(raw & 0x0Fu) - char4(8);
            const char4 hi = char4(raw >> 4u)   - char4(8);
#else
            device const Code* q = cw + ulong(8u * j) * k + b * 32u;
            const vec<W, 4> lo = vec<W, 4>(*reinterpret_cast<device const vec<Code, 4>*>(q));
            const vec<W, 4> hi = vec<W, 4>(*reinterpret_cast<device const vec<Code, 4>*>(q + 16));
#endif
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                w[4u * j + i] = lo[i];
                w[4u * (RUNS + j) + i] = hi[i];
            }
        }
        #pragma unroll
        for (uint f = 0u; f < FRAGS; ++f) {
#if SPEC_1 == 0 || SPEC_1 == 3
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                const uint H = 2u * f + h;
                if (H >= HALVES || y + 8u * H >= M) { continue; }
                device const Act* at = cx + 8u * H * k + b * 32u;
                const char4 lo = *reinterpret_cast<device const char4*>(at);
                const char4 hi = *reinterpret_cast<device const char4*>(at + 16);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    x[4u * h + i] = lo[i];
                    x[8u + 4u * h + i] = hi[i];
                }
            }
            op.run(x, w, sums0);
            if (live) {
                #pragma unroll
                for (uint c = 0u; c < OWN; ++c) {
                    device const half* dc = d + 16u * c * nb + b;
                    const float4 dw = float4(half4(dc[0], dc[nb], dc[2u * nb], dc[3u * nb]));
                    #pragma unroll
                    for (uint h = 0u; h < 2u; ++h) {
                        const uint H = 2u * f + h;
                        if (H >= HALVES || y + 8u * H >= M) { continue; }
                        const uint e = 8u * c + 4u * h;
                        acc[H * OWN + c] = fma(float4(sums0[e], sums0[e + 1u], sums0[e + 2u], sums0[e + 3u]), dw * sa[8u * H * nb + b], acc[H * OWN + c]);
                    }
                }
            }
#else
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                const uint H = 2u * f + h;
                if (H >= HALVES || y + 8u * H >= M) { continue; }
                device const Act* at = cx + 8u * H * k + b * 32u;
                const float4 a0 = *reinterpret_cast<device const float4*>(at);
                const float4 a1 = *reinterpret_cast<device const float4*>(at + 16);
                const half4 lo = half4(a0), hi = half4(a1);
                const half4 l0 = low4(a0, lo), l1 = low4(a1, hi);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    x[4u * h + i] = lo[i];
                    x[8u + 4u * h + i] = hi[i];
                    xl[4u * h + i] = l0[i];
                    xl[8u + 4u * h + i] = l1[i];
                }
            }
#if SPEC_2 > 16
            if (f == 0u) {
                op.run(x, w, sums0);
                op.run(xl, w, low0);
            } else {
                op.run(x, w, sums1);
                op.run(xl, w, low1);
            }
#else
            op.run(x, w, sums0);
            op.run(xl, w, low0);
#endif
#endif
        }
    }
#if SPEC_1 != 0 && SPEC_1 != 3
    if (!live) { return; }
    constexpr float LO_SCALE = 1.0f / LOW;
    #pragma unroll
    for (uint f = 0u; f < FRAGS; ++f) {
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            const uint H = 2u * f + h;
            if (H >= HALVES || y + 8u * H >= M) { continue; }
            #pragma unroll
            for (uint c = 0u; c < OWN; ++c) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint e = 8u * c + 4u * h + i;
#if SPEC_2 > 16
                    acc[H * OWN + c][i] = (f == 0u)
                        ? (float(sums0[e]) + float(low0[e]) * LO_SCALE)
                        : (float(sums1[e]) + float(low1[e]) * LO_SCALE);
#else
                    acc[H * OWN + c][i] = float(sums0[e]) + float(low0[e]) * LO_SCALE;
#endif
                }
            }
        }
    }
#endif
}
#endif

#if SPEC_0 == 4 || SPEC_0 == 5 || SPEC_0 == 11
// One Q8_0 block, a value a lane (`warp_quant_store` of qwen4_ops.metal).
inline void quant_store(float v, uint lane, uint blk, device char4* q8, device float* sa) {
    const float amax = simd_max(fabs(v));
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = clamp(int(rint(v * inv)), -127, 127);
    const int4 four = int4(q, simd_shuffle_xor(q, 1u), simd_shuffle_xor(q, 2u), simd_shuffle_xor(q, 3u));
    if ((lane & 3u) == 0u) { q8[blk * 8u + (lane >> 2u)] = char4(four); }
    if (lane == 0u) { sa[blk] = amax * (1.0f / 127.0f); }
}
#endif
#if SPEC_0 == 5 || SPEC_0 == 6 || SPEC_0 == 9
struct Pc { uint op; uint a0; uint a1; uint a2; uint a3; uint a4; float f0; float f1; };
#endif

#if SPEC_0 == 0
constexpr constant uint SPLITS = SPEC_4; // simdgroups along K
struct Pc { uint n_rows; uint n_blocks; uint mode; };

kernel void main0(
    device const Code* codes [[buffer(0)]],
    device const half* params [[buffer(1)]],
    device const Act* act [[buffer(2)]],
    device const float* asc [[buffer(3)]],
    device float* outv [[buffer(4)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    static_assert(COLS == 16u || COLS == 32u, "weight rows per simdgroup");
    constexpr uint CHUNK = (M < 8u) ? M : 8u;
    constexpr uint OWN = COLS / 16u;
    threadgroup float parts[SPLITS][CHUNK * COLS];
    // The last tile overlaps the one before it when COLS does not divide the rows; both write the same values.
    const uint row0 = min(tgid.x * COLS, pc.n_rows - COLS);
    float4 acc[HALVES * OWN];
    dense_sums(codes, params, act, asc, pc.n_blocks, row0, sg, SPLITS, lane, acc);
    const uint y = lane_row(lane), k0 = lane_k(lane);
    #pragma unroll
    for (uint h = 0u; h < HALVES; ++h) {
        const uint t0 = 8u * h, cnt = min(8u, M - t0);
        if (h > 0u) { threadgroup_barrier(mem_flags::mem_threadgroup); }
        if (y < cnt) {
            #pragma unroll
            for (uint c = 0u; c < OWN; ++c) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    parts[sg][y * COLS + 16u * c + k0 + i] = acc[h * OWN + c][i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pc.mode == 2u) {
            // Greedy output head: only the tile's best row of each token, as `gemv_q8` stores it.
            #pragma unroll
            for (uint n = 0u; n < (CHUNK + SPLITS - 1u) / SPLITS; ++n) {
                const uint tl = n * SPLITS + sg;
                if (tl >= cnt) { break; }
                const uint t = t0 + tl;
                float v = 0.0f;
                #pragma unroll
                for (uint s = 0; s < SPLITS; ++s) { v += parts[s][tl * COLS + lane]; }
                const float best = simd_max(v);
                const uint row = simd_min(v == best ? row0 + lane : 0xFFFFFFFFu);
                if (lane == 0u) {
                    const uint tiles = (pc.n_rows + COLS - 1u) / COLS, at = t * tiles + tgid.x;
                    outv[at] = best;
                    reinterpret_cast<device uint*>(outv)[M * tiles + at] = min(row, pc.n_rows - 1u);
                }
            }
        } else {
            for (uint i = tid; i < cnt * COLS; i += SPLITS * 32u) {
                float v = 0.0f;
                #pragma unroll
                for (uint s = 0; s < SPLITS; ++s) { v += parts[s][i]; }
                outv[(t0 + i / COLS) * pc.n_rows + row0 + i % COLS] = v;
            }
        }
    }
}

#elif SPEC_0 == 5
// Hyper-connection up projection with its gate mix: cur = f0 * sum over 4 streams of xn[s] * sigmoid(up[s]), stored in
// FP32 and Q8_0. A threadgroup takes 32 columns of `cur`: 4 streams by 2 halves of K.
// When `pc.a2 != 0` (`stride` of `lo_inj`), also fuses `Q4_OP_HC_LO_SILU_Q` in threadgroup memory (`act` is FP32
// `lo_inj`, `asc` is output `inject_w` written when `pc.a3 != 0`), eliminating 81 dispatches and barriers per pass.
inline void dense_sums_tg(
    device const Code* codes, device const half* params, threadgroup const char* act, threadgroup const float* asc,
    uint nb, uint row0, uint first, uint step, uint lane, thread float4 (&acc)[HALVES * (COLS / 16u)]
) {
    const uint k = nb * 32u, y = lane_row(lane);
    constexpr auto desc = matmul2d_descriptor(int(TILE), int(COLS), int(STEP), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto x = op.template get_left_input_cooperative_tensor<X, W, D>();
    auto w = op.template get_right_input_cooperative_tensor<X, W, D>();
    auto sums0 = op.template get_destination_cooperative_tensor<decltype(x), decltype(w), D>();
    constexpr uint OWN = COLS / 16u;
    #pragma unroll
    for (uint c = 0u; c < HALVES * OWN; ++c) { acc[c] = 0.0f; }
    #pragma unroll
    for (ushort e = 0; e < COLS / 2u; ++e) { sums0[e] = D(0); }
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) { x[e] = X(0); }

    const bool live = y < M;
    device const Code* cw = codes + ulong(row0 + y) * k + lane_k(lane);
    threadgroup const char* cx = act + y * k + lane_k(lane);
    device const half* d = params + ulong(row0 + lane_k(lane)) * nb;
    threadgroup const float* sa = asc + y * nb;
    for (uint b = first; b < nb; b += step) {
        #pragma unroll
        for (uint j = 0u; j < RUNS; ++j) {
            device const Code* q = cw + ulong(8u * j) * k + b * 32u;
            const char4 lo = *reinterpret_cast<device const char4*>(q);
            const char4 hi = *reinterpret_cast<device const char4*>(q + 16);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                w[4u * j + i] = lo[i];
                w[4u * (RUNS + j) + i] = hi[i];
            }
        }
        #pragma unroll
        for (uint f = 0u; f < FRAGS; ++f) {
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                const uint H = 2u * f + h;
                if (H >= HALVES || y + 8u * H >= M) { continue; }
                threadgroup const char* at = cx + 8u * H * k + b * 32u;
                const char4 lo = *reinterpret_cast<threadgroup const char4*>(at);
                const char4 hi = *reinterpret_cast<threadgroup const char4*>(at + 16);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    x[4u * h + i] = lo[i];
                    x[8u + 4u * h + i] = hi[i];
                }
            }
            op.run(x, w, sums0);
            if (live) {
                #pragma unroll
                for (uint c = 0u; c < OWN; ++c) {
                    device const half* dc = d + 16u * c * nb + b;
                    const float4 dw = float4(half4(dc[0], dc[nb], dc[2u * nb], dc[3u * nb]));
                    #pragma unroll
                    for (uint h = 0u; h < 2u; ++h) {
                        const uint H = 2u * f + h;
                        if (H >= HALVES || y + 8u * H >= M) { continue; }
                        const uint e = 8u * c + 4u * h;
                        acc[H * OWN + c] = fma(float4(sums0[e], sums0[e + 1u], sums0[e + 2u], sums0[e + 3u]), dw * sa[8u * H * nb + b], acc[H * OWN + c]);
                    }
                }
            }
        }
    }
}

kernel void main0(
    device const Code* codes [[buffer(0)]],
    device const half* params [[buffer(1)]],
    device const Act* act [[buffer(2)]],
    device float* asc [[buffer(3)]],
    device const float* xn [[buffer(4)]],
    device float* cur [[buffer(5)]],
    device char4* cur_q8 [[buffer(6)]],
    device float* cur_sa [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint CHUNK = (M < 8u) ? M : 8u;
    constexpr uint OWN = COLS / 16u;
    constexpr uint PARTS_F = 4u * CHUNK * COLS;
    constexpr uint STAGE_F = (PARTS_F > M * 72u) ? PARTS_F : (M * 72u);
    alignas(16) threadgroup float raw_tg[STAGE_F];
    threadgroup float (*parts)[CHUNK * COLS] = reinterpret_cast<threadgroup float (*)[CHUNK * COLS]>(raw_tg);
    const uint n = pc.a0, col = tgid.x * COLS;
    float4 acc[HALVES * OWN];
    if (pc.a2 != 0u) {
        const uint lr = pc.a1, stride = pc.a2, n_blk = lr / 32u;
        device const float* lo_inj = reinterpret_cast<device const float*>(act);
        threadgroup char4* tg_q8 = reinterpret_cast<threadgroup char4*>(raw_tg);
        threadgroup float* tg_sa = raw_tg + M * 64u;
        for (uint t = 0u; t < M; ++t) {
            for (uint bk = sg; bk < n_blk; bk += 4u) {
                const float v = lo_inj[t * stride + bk * 32u + lane] * pc.f0;
                const float yv = v / (1.0f + exp(-v));
                const float amax = simd_max(fabs(yv));
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int q = clamp(int(rint(yv * inv)), -127, 127);
                const int4 four = int4(q, simd_shuffle_xor(q, 1u), simd_shuffle_xor(q, 2u), simd_shuffle_xor(q, 3u));
                if ((lane & 3u) == 0u) { tg_q8[(t * n_blk + bk) * 8u + (lane >> 2u)] = char4(four); }
                if (lane == 0u) { tg_sa[t * n_blk + bk] = amax * (1.0f / 127.0f); }
            }
            if (tgid.x == 0u && pc.a3 != 0u && sg == 0u && lane < pc.a3) {
                const float iv = (stride >= lr + pc.a3) ? (lo_inj[t * stride + lr + lane] * pc.f0) : 0.0f;
                asc[t * pc.a3 + lane] = 2.0f / (1.0f + exp(-iv));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dense_sums_tg(codes, params, reinterpret_cast<threadgroup const char*>(raw_tg), tg_sa, n_blk, sg * n + col, 0u, 1u, lane, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        dense_sums(codes, params, act, asc, pc.a1 / 32u, sg * n + col, 0u, 1u, lane, acc);
    }
    const uint y = lane_row(lane), k0 = lane_k(lane);
    #pragma unroll
    for (uint h = 0u; h < HALVES; ++h) {
        const uint t0 = 8u * h, cnt = min(8u, M - t0);
        if (h > 0u) { threadgroup_barrier(mem_flags::mem_threadgroup); }
        if (y < cnt) {
            #pragma unroll
            for (uint c = 0u; c < OWN; ++c) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    parts[sg][y * COLS + 16u * c + k0 + i] = acc[h * OWN + c][i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint tl = sg; tl < cnt; tl += 4u) {
            const uint t = t0 + tl;
            float mix = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const float g = parts[s][tl * COLS + lane];
                mix += xn[(t * 4u + s) * n + col + lane] / (1.0f + exp(-g));
            }
            const float v = mix * pc.f0;
            cur[t * n + col + lane] = v;
            quant_store(v, lane, t * (n / 32u) + tgid.x, cur_q8, cur_sa);
        }
    }
}

#elif SPEC_0 == 6
// A layer's output into residual stream tgid.x of token tgid.y, and that stream's norm for the next hyper-connection, in
// FP32 and Q8_0: `Q4_OP_HC_COMBINE_NORM_Q` (FMT 1: the mixer's output) or `Q4_OP_MOE_COMBINE_NORM_Q` (FMT 0: the sum of
// the experts) for 2048 columns, four to a lane.
constexpr constant uint N = 2048u, GROUPS = 4u, ROUNDS = N / 4u / (GROUPS * 32u);

kernel void main0(
#if SPEC_1 == 0
    device const float4* down [[buffer(0)]],
    device const float4* sh_down [[buffer(1)]],
    device const float4* cur [[buffer(2)]],
    device const float4* sh_gate_w [[buffer(3)]],
    device const float* inject [[buffer(4)]],
    device float4* res [[buffer(5)]],
    device const float4* norm [[buffer(6)]],
    device float4* xn [[buffer(7)]],
    device char4* xn_q8 [[buffer(8)]],
    device float* xn_sa [[buffer(9)]],
#else
    device float4* res [[buffer(0)]],
    device const float4* mixed [[buffer(1)]],
    device const float* inject [[buffer(2)]],
    device const float4* norm [[buffer(3)]],
    device float4* xn [[buffer(4)]],
    device char4* xn_q8 [[buffer(5)]],
    device float* xn_sa [[buffer(6)]],
#endif
    constant Pc& pc [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    // Eight neighbouring lanes share a Q8_0 block, and Metal leaves open how `thread_index_in_threadgroup` runs over lanes.
    const uint tid = sg * 32u + lane;
    const uint s = tgid.x, tok = tgid.y, n4 = N / 4u, row = tok * n4, stream = tok * 4u + s;
    const float iw = inject[stream];
    threadgroup float part[GROUPS];
#if SPEC_1 == 0
    const uint k_exp = pc.a1;
    float g = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < ROUNDS; ++k) { const uint i = k * GROUPS * 32u + tid; g += dot(cur[row + i], sh_gate_w[i]); }
    g = simd_sum(g);
    if (lane == 0u) { part[sg] = g; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = 1.0f / (1.0f + exp(-((part[0] + part[1]) + (part[2] + part[3]))));
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    device float4* r = res + stream * n4;
    float4 v[ROUNDS];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < ROUNDS; ++k) {
        const uint i = k * GROUPS * 32u + tid;
#if SPEC_1 == 0
        float4 add = gate * sh_down[row + i];
        for (uint e = 0u; e < k_exp; ++e) { add += down[(tok * k_exp + e) * n4 + i]; }
#else
        const float4 add = mixed[row + i];
#endif
        v[k] = fma(add, iw, r[i]);
        r[i] = v[k];
        ss += dot(v[k], v[k]);
    }
    ss = simd_sum(ss);
    if (lane == 0u) { part[sg] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = rsqrt(((part[0] + part[1]) + (part[2] + part[3])) * (1.0f / float(N)) + pc.f0);
    #pragma unroll
    for (uint k = 0u; k < ROUNDS; ++k) {
        const uint i = k * GROUPS * 32u + tid;
        const float4 y = v[k] * sc * norm[s * n4 + i];
        xn[stream * n4 + i] = y;
        // Eight lanes hold a Q8_0 block.
        const float4 m4 = fabs(y);
        float amax = max(max(m4.x, m4.y), max(m4.z, m4.w));
        amax = max(amax, simd_shuffle_xor(amax, 1u));
        amax = max(amax, simd_shuffle_xor(amax, 2u));
        amax = max(amax, simd_shuffle_xor(amax, 4u));
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        xn_q8[stream * n4 + i] = char4(clamp(int4(rint(y * inv)), -127, 127));
        if ((lane & 7u) == 0u) { xn_sa[(stream * n4 + i) / 8u] = amax * (1.0f / 127.0f); }
    }
}

#elif SPEC_0 == 1 || SPEC_0 == 2
struct Pc { uint M; uint K; uint k_exp; };

// Bytes of codes and parameters per 256 weights.
constexpr constant uint CB = (FMT == 0u || FMT == 1u) ? 128u : ((FMT == 2u) ? 160u : ((FMT == 4u) ? 192u : 256u));
constexpr constant uint PB = (FMT == 0u) ? 8u : ((FMT == 4u) ? 18u : 16u);
constexpr constant bool OFFSETS = FMT == 1u || FMT == 2u; // a weight is scale * code + offset, else scale * code
constexpr constant uint SPLITS = SPEC_4;                  // simdgroups along K, of each half of the threadgroup
constexpr constant uint DEPTH = FMT == 4u ? 16u : 32u;    // weights to a scale

constant char IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Unpack one 256-weight super-block header for row `lane` ONCE per super-block into `stage[sg]`.
inline void unpack_stage_blk(device const uchar* p, threadgroup float (&st)[2][8][32], uint lane) {
#if SPEC_1 == 0
    const uint2 v = *reinterpret_cast<device const uint2*>(p);
    const float d = float(as_type<half2>(v.x).x);
    #pragma unroll
    for (uint ib = 0u; ib < 8u; ++ib) {
        const uint ls = ((v.y >> (4u * ib)) & 0xFu) | (((v.x >> (16u + 2u * ib)) & 3u) << 4u);
        st[0][ib][lane] = d * float(int(ls) - 32);
    }
#elif SPEC_1 == 1 || SPEC_1 == 2
    const uint4 v = *reinterpret_cast<device const uint4*>(p);
    const float2 dm = float2(as_type<half2>(v.x));
    #pragma unroll
    for (uint ib = 0u; ib < 8u; ++ib) {
        uint sc, mn;
        if (ib < 4u) {
            sc = (v.y >> (8u * ib)) & 63u;
            mn = (v.z >> (8u * ib)) & 63u;
        } else {
            const uint i = 8u * (ib - 4u);
            sc = ((v.w >> i) & 0xFu) | (((v.y >> i) >> 2u) & 0x30u);
            mn = ((v.w >> (i + 4u)) & 0xFu) | (((v.z >> i) >> 2u) & 0x30u);
        }
        st[0][ib][lane] = dm.x * float(sc);
        st[1][ib][lane] = -dm.y * float(mn);
    }
#elif SPEC_1 == 4
    // One signed byte scales 16 weights; 18-byte headers are only 2-byte aligned.
    const float d = float(*reinterpret_cast<device const half*>(p + 16u));
    device const char* sc = reinterpret_cast<device const char*>(p);
    #pragma unroll
    for (uint ib = 0u; ib < 8u; ++ib) {
        st[0][ib][lane] = d * float(sc[2u * ib]);
        st[1][ib][lane] = d * float(sc[2u * ib + 1u]);
    }
#else
    device const half* hp = reinterpret_cast<device const half*>(p);
    #pragma unroll
    for (uint ib = 0u; ib < 8u; ++ib) {
        st[0][ib][lane] = float(hp[ib]);
    }
#endif
}

// Helper: execute one 32-weight sub-block `ib` of MoE `int8_t x int8_t -> int32_t` NAX matmul for `TH` halves (1 or 2).
template <uint TH, class Op, class CTa, class CTw, class CTs>
__attribute__((always_inline)) inline void moe_ib_step(
    thread Op& op, thread CTa& a, thread CTw& w, thread CTs& sums,
    thread const char4 (&lo)[4], thread const char4 (&hi)[4],
    device const char4* x, device const float* x_sa,
    thread const uint (&xrow)[TH], uint flive, uint y, uint k0, uint k4, uint k32, uint b, uint ib,
    threadgroup const float (&st)[2][8][32], thread float4 (&acc)[TH][2]
) {
    char4 x0[TH], x1[TH];
    float s[TH];
    #pragma unroll
    for (uint h = 0u; h < TH; ++h) {
        x0[h] = char4(0);
        x1[h] = char4(0);
        s[h] = 0.0f;
        if (y + 8u * h < flive) {
            device const char4* q = x + ulong(xrow[h]) * k4 + k0 / 4u + (b * 8u + ib) * 8u;
            x0[h] = q[0];
            x1[h] = q[4];
            s[h] = x_sa[ulong(xrow[h]) * k32 + b * 8u + ib];
        }
    }
#if SPEC_1 == 4
    #pragma unroll
    for (uint t = 0u; t < 2u; ++t) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            #pragma unroll
            for (uint h = 0u; h < TH; ++h) { a[4u * h + i] = t == 0u ? x0[h][i] : x1[h][i]; }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) { w[4u * j + i] = t == 0u ? lo[j][i] : hi[j][i]; }
        }
        op.run(a, w, sums);
        #pragma unroll
        for (uint c = 0u; c < 2u; ++c) {
            const float4 scale = *reinterpret_cast<threadgroup const float4*>(st[t][ib] + 16u * c + k0);
            #pragma unroll
            for (uint h = 0u; h < TH; ++h) {
                const uint e = 8u * c + 4u * h;
                acc[h][c] = fma(float4(sums[e], sums[e + 1u], sums[e + 2u], sums[e + 3u]), scale * s[h], acc[h][c]);
            }
        }
    }
#else
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint h = 0u; h < TH; ++h) {
            a[4u * h + i] = x0[h][i];
            a[8u + 4u * h + i] = x1[h][i];
        }
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            w[4u * j + i] = lo[j][i];
            w[16u + 4u * j + i] = hi[j][i];
        }
    }
    op.run(a, w, sums);
    #pragma unroll
    for (uint h = 0u; h < TH; ++h) {
        float total = 0.0f;
        if (OFFSETS) {
            const int4 s4 = int4(x0[h]) + int4(x1[h]);
            int sx = (s4.x + s4.y) + (s4.z + s4.w);
            sx += simd_shuffle_xor(sx, 1u);
            sx += simd_shuffle_xor(sx, 8u);
            total = float(sx);
        }
        #pragma unroll
        for (uint c = 0u; c < 2u; ++c) {
            const uint e = 8u * c + 4u * h;
            float4 v = float4(sums[e], sums[e + 1u], sums[e + 2u], sums[e + 3u]) * *reinterpret_cast<threadgroup const float4*>(st[0][ib] + 16u * c + k0);
            if (OFFSETS) { v = fma(*reinterpret_cast<threadgroup const float4*>(st[1][ib] + 16u * c + k0), float4(total), v); }
            acc[h][c] = fma(v, float4(s[h]), acc[h][c]);
        }
    }
#endif
}

template <uint TH>
inline void moe_k_loop(
    device const uchar* cp, device const uchar* pp, ulong c8, uint nb, uint part,
    device const char4* x, device const float* x_sa,
    thread const uint (&xrow)[TH], uint flive, uint lane, uint y, uint k0, uint k4, uint k32,
    threadgroup const char2* lut, threadgroup float (&st)[2][8][32],
    thread float4 (&acc)[TH][2]
) {
    constexpr auto desc = matmul2d_descriptor(int(TILE), int(COLS), int(DEPTH), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto w = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto sums = op.template get_destination_cooperative_tensor<decltype(a), decltype(w), int32_t>();
    #pragma unroll
    for (ushort e = 0; e < DEPTH / 2u; ++e) { a[e] = int8_t(0); }
    #pragma unroll
    for (uint h = 0u; h < TH; ++h) { acc[h][0] = 0.0f; acc[h][1] = 0.0f; }

    const uint c_off = k0 / 4u;
    #pragma clang loop unroll(disable)
    for (uint b = part; b < nb; b += SPLITS) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        unpack_stage_blk(pp + b * PB, st, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(disable)
        for (uint ib = 0u; ib < 8u; ++ib) {
            char4 lo[4], hi[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                device const uchar* base = cp + j * c8 + b * CB;
#if SPEC_1 == 0
                const uint v = *reinterpret_cast<device const uint*>(base + ib * 16u + c_off * 4u);
                uint a_ = v & 0x0F0F0F0Fu, b_ = (v >> 4u) & 0x0F0F0F0Fu;
                a_ |= a_ >> 4u;
                b_ |= b_ >> 4u;
                lo[j] = char4(lut[a_ & 0xFFu], lut[(a_ >> 16u) & 0xFFu]);
                hi[j] = char4(lut[b_ & 0xFFu], lut[(b_ >> 16u) & 0xFFu]);
#elif SPEC_1 == 1
                const uint sh = (ib & 1u) * 4u;
                device const uint* q = reinterpret_cast<device const uint*>(base + (ib >> 1u) * 32u + c_off * 4u);
                const uint2 v = (uint2(q[0], q[4]) >> sh) & 0x0F0F0F0Fu;
                lo[j] = as_type<char4>(v.x);
                hi[j] = as_type<char4>(v.y);
#elif SPEC_1 == 2
                const uint sh = (ib & 1u) * 4u;
                device const uint* h = reinterpret_cast<device const uint*>(base + c_off * 4u);
                device const uint* q = reinterpret_cast<device const uint*>(base + 32u + (ib >> 1u) * 32u + c_off * 4u);
                const uint2 v = ((uint2(q[0], q[4]) >> sh) & 0x0F0F0F0Fu) | (((uint2(h[0], h[4]) >> ib) & 0x01010101u) << 4u);
                lo[j] = as_type<char4>(v.x);
                hi[j] = as_type<char4>(v.y);
#elif SPEC_1 == 4
                const uint r = ib & 3u, part6 = ib >> 2u;
                device const uint* q = reinterpret_cast<device const uint*>(base + part6 * 64u + (r & 1u) * 32u + c_off * 4u);
                device const uint* h = reinterpret_cast<device const uint*>(base + 128u + part6 * 32u + c_off * 4u);
                const uint2 v = ((uint2(q[0], q[4]) >> ((r >> 1u) * 4u)) & 0x0F0F0F0Fu) | (((uint2(h[0], h[4]) >> (2u * r)) & 0x03030303u) << 4u);
                lo[j] = as_type<char4>(v.x) - char4(32);
                hi[j] = as_type<char4>(v.y) - char4(32);
#else
                device const char4* q = reinterpret_cast<device const char4*>(base + ib * 32u + c_off * 4u);
                lo[j] = q[0];
                hi[j] = q[4];
#endif
            }
            moe_ib_step<TH>(op, a, w, sums, lo, hi, x, x_sa, xrow, flive, y, k0, k4, k32, b, ib, st, acc);
        }
    }
}

kernel void main0(
    device const uchar* codes [[buffer(0)]],
    device const uchar* params [[buffer(1)]],
    device const char4* x [[buffer(2)]],     // Q8_0 rows of K: by token (kind 1) or by sorted slot (kind 2)
    device const uint* sslots [[buffer(3)]],
    device const uint* ttab [[buffer(4)]],
    device const uchar* aux [[buffer(5)]],   // kind 1: the up codes; kind 2: the routing weights
    device void* out_raw [[buffer(6)]],      // kind 1: Q8_0 by sorted slot; kind 2: FP32 by token-major slot
    device const float* x_sa [[buffer(7)]],
    device const uchar* up_params [[buffer(8)]],
    device float* out_sa [[buffer(9)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    if (tgid.y >= ttab[0]) { return; }
    const uint eid = ttab[1u + tgid.y * 3u], start = ttab[2u + tgid.y * 3u], cnt = ttab[3u + tgid.y * 3u];

    // Two sides, gate and up or 32 rows each, of SPLITS simdgroups.
    const uint side = sg % 2u, part = sg / 2u;
    // The rows' scales and offsets, which each lane unpacks for one row of its simdgroup, and then the lanes' sums.
    // Floats, as lanes that write components of one vector undo each other's.
    alignas(16) threadgroup float stage[2u * SPLITS][2][8][32];
    threadgroup float4 (*sums_of)[64][2] = reinterpret_cast<threadgroup float4 (*)[64][2]>(stage);
    threadgroup char2 lut[FMT == 0u ? 256 : 1];
    if (FMT == 0u) {
        for (uint i = tid; i < 256u; i += 64u * SPLITS) { lut[i] = char2(IQ4NL[i & 15u], IQ4NL[i >> 4u]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if SPEC_0 == 1
    const uint row0 = tgid.x * COLS, live = cnt;
    device const uchar* cp = (side == 0u) ? codes : aux;
    device const uchar* pp = (side == 0u) ? params : up_params;
#else
    const uint row0 = (tgid.x * 2u + side) * COLS, live = cnt, x_row = start;
    device const uchar* cp = codes;
    device const uchar* pp = params;
#endif
    if (live == 0u) { return; }
    const uint nb = pc.K / 256u, y = lane_row(lane), k0 = lane_k(lane);
    pp += ulong(eid * pc.M + row0 + lane) * nb * PB;
    cp += ulong(eid * pc.M + row0 + y) * nb * CB;
    const ulong c8 = ulong(8u * nb) * CB; // to the lane's next weight row
    const uint k4 = pc.K / 4u, k32 = pc.K / 32u;

    constexpr uint TILE_H = (M > 8u) ? 2u : 1u;

    for (uint frag0 = 0u; frag0 < live; frag0 += 16u) {
        if (frag0 > 0u) { threadgroup_barrier(mem_flags::mem_threadgroup); }
        const uint flive = min(16u, live - frag0);
        float4 acc[TILE_H][2]; // columns 16 c + lane_k + i
        if (TILE_H == 1u || flive <= 8u) {
            uint xrow1[1];
            const uint slot_i = frag0 + y;
#if SPEC_0 == 1
            xrow1[0] = (y < flive) ? (sslots[start + slot_i] / pc.k_exp) : 0u;
#else
            xrow1[0] = (y < flive) ? (x_row + slot_i) : 0u;
#endif
            float4 acc1[1][2];
            moe_k_loop<1u>(cp, pp, c8, nb, part, x, x_sa, xrow1, flive, lane, y, k0, k4, k32, lut, stage[sg], acc1);
            acc[0][0] = acc1[0][0];
            acc[0][1] = acc1[0][1];
            if (TILE_H > 1u) { acc[1][0] = 0.0f; acc[1][1] = 0.0f; }
        } else {
#if SPEC_2 > 8
            uint xrow2[2];
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                const uint slot_i = frag0 + y + 8u * h;
#if SPEC_0 == 1
                xrow2[h] = (y + 8u * h < flive) ? (sslots[start + slot_i] / pc.k_exp) : 0u;
#else
                xrow2[h] = (y + 8u * h < flive) ? (x_row + slot_i) : 0u;
#endif
            }
            moe_k_loop<2u>(cp, pp, c8, nb, part, x, x_sa, xrow2, flive, lane, y, k0, k4, k32, lut, stage[sg], acc);
#endif
        }

#if SPEC_0 == 1 || SPEC_4 > 1
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint h = 0u; h < TILE_H; ++h) {
            if (h > 0u && flive <= 8u) { continue; }
            sums_of[sg][32u * h + lane][0] = acc[h][0];
            sums_of[sg][32u * h + lane][1] = acc[h][1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part == 0u) {
            #pragma unroll
            for (uint p = 1u; p < SPLITS; ++p) {
                #pragma unroll
                for (uint h = 0u; h < TILE_H; ++h) {
                    if (h > 0u && flive <= 8u) { continue; }
                    acc[h][0] += sums_of[2u * p + side][32u * h + lane][0];
                    acc[h][1] += sums_of[2u * p + side][32u * h + lane][1];
                }
            }
        }
#endif
#if SPEC_0 == 1
        if (part == 0u && side == 1u) {
            #pragma unroll
            for (uint h = 0u; h < TILE_H; ++h) {
                if (y + 8u * h >= flive) { continue; }
                const uint place = start + frag0 + y + 8u * h;
                float4 v[2];
                #pragma unroll
                for (uint c = 0u; c < 2u; ++c) {
                    float4 g = 0.0f;
                    #pragma unroll
                    for (uint p = 0u; p < SPLITS; ++p) { g += sums_of[2u * p][32u * h + lane][c]; }
                    v[c] = g / (1.0f + exp(-g)) * acc[h][c];
                }
                const float4 m4 = max(fabs(v[0]), fabs(v[1]));
                float amax = max(max(m4.x, m4.y), max(m4.z, m4.w));
                amax = max(amax, simd_shuffle_xor(amax, 1u));
                amax = max(amax, simd_shuffle_xor(amax, 8u));
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                device char4* out = static_cast<device char4*>(out_raw) + (place * pc.M + row0 + k0) / 4u;
                out[0] = char4(clamp(int4(rint(v[0] * inv)), -127, 127));
                out[4] = char4(clamp(int4(rint(v[1] * inv)), -127, 127));
                if (k0 == 0u) { out_sa[(place * pc.M + row0) / 32u] = amax * (1.0f / 127.0f); }
            }
        }
#else
        if (part == 0u) {
            #pragma unroll
            for (uint h = 0u; h < TILE_H; ++h) {
                if (y + 8u * h >= flive) { continue; }
                const uint slot = sslots[start + frag0 + y + 8u * h];
                const float rw = reinterpret_cast<device const float*>(aux)[slot];
                device float4* out = static_cast<device float4*>(out_raw) + (slot * pc.M + row0 + k0) / 4u;
                out[0] = acc[h][0] * rw;
                out[4] = acc[h][1] * rw;
            }
        }
#endif
    }
}

#elif SPEC_0 == 4
// Read-only delta rule of a verify pass (M <= 16): `qwen4_gdn` with rmode bit 29, for F16 states of 128 x 128 a head.
// Adjoint path transform (adapted from Splash 1.9.2 `runtime/metal/kernels/common/gdn_decode.h`, commit 9b9c018,
// Apache-2.0): walking backwards along token m's ancestor chain from z = q_m with c_{m,a} = beta_a (k_a . z) and
// z <- d_a (z - c_{m,a} k_a) yields o_m = (S z_m^* + sum_a c_{m,a} v_a) / sqrt(128). Eliminates the sg0-only Gram
// matmul and halves TG memory (`4.4 KiB` for M<=8, `9.4 KiB` for M=9..16) across all 30 GDN layers.
// Then `Q4_OP_GDN_NORM_GATE_Q`: the head's RMS norm, its sigmoid gate and Q8_0.
struct Pc { uint block; uint n_v_heads; uint n_k_heads; uint z_stride; uint conv_dim; uint snap_stride; float eps; };

inline uint gdn_parent(uint m, uint p0, uint p1) {
    return (M <= 8u) ? ((p0 >> (m * 4u)) & 7u) : (((m < 8u ? p0 : p1) >> ((m & 7u) * 4u)) & 15u);
}

kernel void main0(
    device const float* qkv [[buffer(0)]],
    device const float* gb [[buffer(1)]],
    device const half4* st [[buffer(2)]],
    device char4* out_q8 [[buffer(3)]],
    device const uint* fr [[buffer(4)]],
    device const float* qkvz [[buffer(5)]],
    device const float* norm [[buffer(6)]],
    device float* out_sa [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint S = 128u;
    constexpr uint CAP = (M <= 8u) ? 8u : 16u;
    constexpr uint HH_LIM = (M <= 8u) ? 1u : 2u;
    const uint h = tgid.x, j0 = sg * COLS;
    const uint key_dim = pc.n_k_heads * S, khead = h % pc.n_k_heads;
    const uint m_lim = (fr[6] & 0xFFu) != 0u ? min(M, fr[6] & 0xFFu) : M;
    const bool tree = (fr[6] & 0x08000000u) != 0u;
    const uint y = lane_row(lane), k0 = lane_k(lane);

    constexpr auto desc = matmul2d_descriptor(int(TILE), int(COLS), int(STEP), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    st += ulong(fr[1]) * ((pc.snap_stride & 0x7FFFFFFFu) >> 2u) + ((pc.block * pc.n_v_heads + h) * S + j0 + y) * (S / 4u) + k0 / 4u;

    const uint q_off = khead * S, k_off = key_dim + khead * S, v_off = 2u * key_dim + h * S;
    const uint p0 = tree ? fr[8] : 0u;
    const uint p1 = (tree && M > 8u) ? fr[13] : 0u;
    const float scale = rsqrt(float(S));

    // Shared TG buffer (`4 KiB` for M<=8, `8 KiB` for M=9..16): holds `z_tg[CAP][128]` in Phase 1-2, then `sv_[4][CAP][32]` in Phase 3.
    alignas(16) threadgroup float raw_tg[CAP * S];
    threadgroup float (*z_tg)[S] = reinterpret_cast<threadgroup float (*)[S]>(raw_tg);
    threadgroup float (*sv_)[CAP][COLS] = reinterpret_cast<threadgroup float (*)[CAP][COLS]>(raw_tg);
    threadgroup float coeffs[CAP][CAP];
    threadgroup float squares[4][M];
    threadgroup float d_tg[M], beta_tg[M];

    if (sg == 0u && lane < m_lim) {
        d_tg[lane] = exp(gb[2u * lane * pc.n_v_heads + h]);
        beta_tg[lane] = gb[(2u * lane + 1u) * pc.n_v_heads + h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: Adjoint path transform (all 4 SGs share tokens 0..m_lim-1; 1 SG per token, 4 dims/lane = 128).
    for (uint m = sg; m < m_lim; m += 4u) {
        if (lane < CAP) { coeffs[m][lane] = 0.0f; }
        float4 z = *reinterpret_cast<device const float4*>(qkv + m * pc.conv_dim + q_off + lane * 4u);
        uint a = m;
        for (uint st_i = 0u; st_i <= m; ++st_i) {
            const float4 ka = *reinterpret_cast<device const float4*>(qkv + a * pc.conv_dim + k_off + lane * 4u);
            const float c = beta_tg[a] * simd_sum(dot(ka, z));
            z = d_tg[a] * fma(-c, ka, z);
            if (lane == a) { coeffs[m][a] = c; }
            if (a == 0u) { break; }
            a = tree ? gdn_parent(a, p0, p1) : (a - 1u);
        }
        *reinterpret_cast<threadgroup float4*>(&z_tg[m][lane * 4u]) = z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Single-pass State * z^* (`S * z_tg^T`, only 5 cooperative tensors live, 2 matmul2d/step!).
    auto x = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto xl = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto w = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto sums = op.template get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
    auto sums_l = op.template get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) { sums[e] = 0.0f; sums_l[e] = 0.0f; x[e] = 0.0h; xl[e] = 0.0h; }

    for (uint b = 0u; b < S / STEP; ++b) {
        #pragma unroll
        for (uint t = 0u; t < 2u; ++t) {
            const uint col = b * STEP + 16u * t + k0;
            #pragma unroll
            for (uint hh = 0u; hh < HH_LIM; ++hh) {
                const uint tok = y + 8u * hh;
                if (tok < m_lim) {
                    const float4 fv = *reinterpret_cast<threadgroup const float4*>(&z_tg[tok][col]);
                    const half4 hv = half4(fv);
                    const half4 lv = low4(fv, hv);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        x[8u * t + 4u * hh + i] = hv[i];
                        xl[8u * t + 4u * hh + i] = lv[i];
                    }
                }
            }
            const uint at = b * 8u + t * 4u;
            #pragma unroll
            for (uint j = 0u; j < RUNS; ++j) {
                const half4 v = st[8u * j * (S / 4u) + at];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) { w[4u * (RUNS * t + j) + i] = v[i]; }
            }
        }
        op.run(x, w, sums);
        op.run(xl, w, sums_l);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: Reuse `raw_tg` as `sv_[4][CAP][32]`, add `sum_a coeffs[m][a] * v[a][j]`, RMSNorm + sigmoid gate + Q8_0.
    threadgroup float (&sv)[CAP][COLS] = sv_[sg];
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) {
        const auto at = sums.get_multidimensional_index(e);
        const uint tok = uint(at[1]);
        if (tok < m_lim) {
            sv[tok][uint(at[0])] = float(sums[e]) + float(sums_l[e]) * (1.0f / LOW);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = 0u; m < m_lim; ++m) {
        float om = sv[m][lane];
        for (uint a = 0u; a <= m; ++a) {
            const float cm = coeffs[m][a];
            if (cm != 0.0f) {
                om = fma(cm, qkv[a * pc.conv_dim + v_off + j0 + lane], om);
            }
        }
        om *= scale;
        sv[m][lane] = om;
        const float ss = simd_sum(om * om);
        if (lane == 0u) { squares[sg][m] = ss; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if SPEC_1 != 0
    for (uint m = 0u; m < m_lim; ++m) {
        const float sc = rsqrt(((squares[0][m] + squares[1][m]) + (squares[2][m] + squares[3][m])) / float(S) + pc.eps);
        const float z = qkvz[m * pc.z_stride + pc.conv_dim + h * S + j0 + lane];
        float v = sv[m][lane] * sc * norm[j0 + lane] / (1.0f + exp(-z));
        #pragma unroll
        for (uint st = 1u; st < 32u; st <<= 1u) {
            const float o = simd_shuffle_xor(v, st);
            v = ((lane & st) == 0u) ? (v + o) : (o - v);
        }
        sv[m][lane] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0u; m < m_lim; ++m) {
        const float a0 = sv_[0][m][lane], a1 = sv_[1][m][lane], a2 = sv_[2][m][lane], a3 = sv_[3][m][lane];
        float y = (sg == 0u) ? ((a0 + a1) + (a2 + a3))
                : (sg == 1u) ? ((a0 - a1) + (a2 - a3))
                : (sg == 2u) ? ((a0 + a1) - (a2 + a3))
                             : ((a0 - a1) - (a2 - a3));
        quant_store(y * 0.08838834764831844f, lane, (m * pc.n_v_heads + h) * 4u + sg, out_q8, out_sa);
    }
#else
    for (uint m = 0u; m < m_lim; ++m) {
        const float sc = rsqrt(((squares[0][m] + squares[1][m]) + (squares[2][m] + squares[3][m])) / float(S) + pc.eps);
        const float z = qkvz[m * pc.z_stride + pc.conv_dim + h * S + j0 + lane];
        quant_store(sv[m][lane] * sc * norm[j0 + lane] / (1.0f + exp(-z)), lane, (m * pc.n_v_heads + h) * 4u + sg, out_q8, out_sa);
    }
#endif
}

#elif SPEC_0 == 9
// `Q4_OP_ROUTER_TOP8` for all tokens (M <= 32, SLOTS = M*8 <= 256 -> fits in one 256-thread TG!), then
// `PF_OP_MOE_SORT_TILES`. With SPEC_1, bit t of rows[a0] says whether token t is in use.
kernel void main0(
    device const float* logits [[buffer(0)]],
    device float* weights [[buffer(1)]],
    device uint* sslots [[buffer(2)]],
    device uint* ttab [[buffer(3)]],
    device uint* grids [[buffer(4)]],
    device const uint* rows [[buffer(5)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint K_EXP = 8u, N_EXP = 256u, SLOTS = M * K_EXP;
    threadgroup uint expert[SLOTS];
    const uint used = SPEC_1 != 0u ? rows[pc.a0] : 0xFFFFFFFFu;
    #pragma unroll
    for (uint h = 0u; h < HALVES; ++h) {
        const uint t = sg + 8u * h;
        if (t >= M) { break; }
        if (((used >> t) & 1u) == 0u) {
            if (lane < K_EXP) { expert[t * K_EXP + lane] = 0xFFFFFFFFu; }
            continue;
        }
        // The eight largest softmax scores, the lower expert first among equals.
        float p[8];
        float top = -3.4e38f;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            p[c] = logits[t * N_EXP + c * 32u + lane];
            top = max(top, p[c]);
        }
        top = simd_max(top);
        float sum = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            p[c] = exp(p[c] - top);
            sum += p[c];
        }
        const float inv = 1.0f / simd_sum(sum);
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) { p[c] *= inv; }
        float picked[K_EXP], total = 0.0f;
        #pragma unroll
        for (uint r = 0u; r < K_EXP; ++r) {
            float best = p[0];
            uint at = lane;
            #pragma unroll
            for (uint c = 1u; c < 8u; ++c) {
                if (p[c] > best) { best = p[c]; at = c * 32u + lane; }
            }
            const float all = simd_max(best);
            const uint e = simd_min(best == all ? at : 0xFFFFFFFFu);
            if ((e & 31u) == lane) { p[e >> 5u] = -1.0f; }
            picked[r] = all;
            total += all;
            if (lane == 0u) { expert[t * K_EXP + r] = e; }
        }
        if (lane < K_EXP) {
            float mine = 0.0f;
            #pragma unroll
            for (uint r = 0u; r < K_EXP; ++r) { mine = r == lane ? picked[r] : mine; }
            weights[t * K_EXP + lane] = mine * (pc.f0 / max(total, 6.103515625e-5f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // An expert comes at most once a token, so a slot's place follows from counting.
    // All 256 threads must reach every threadgroup_barrier uniformly (MSL §6.9).
    threadgroup uint first[SLOTS];
    uint e = 0u, before = 0u, same_before = 0u, same = 0u;
    bool dead = true;
    if (tid < SLOTS) {
        e = expert[tid];
        dead = SPEC_1 != 0u && e == 0xFFFFFFFFu; // sorts last
        #pragma unroll 8
        for (uint s = 0u; s < SLOTS; ++s) {
            before += uint(expert[s] < e);
            same += uint(expert[s] == e);
            same_before += uint(expert[s] == e && s < tid);
        }
        if (!dead) { sslots[before + same_before] = tid; }
        // The first slot of each expert writes its tile, at the number of smaller experts.
        first[tid] = uint(same_before == 0u && !dead);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint tg_tiles[1];
    if (tid < SLOTS) {
        uint tile = 0u, tiles = 0u;
        #pragma unroll 8
        for (uint s = 0u; s < SLOTS; ++s) {
            tile += first[s] & uint(expert[s] < e);
            tiles += first[s];
        }
        if (same_before == 0u && !dead) {
            ttab[1u + tile * 3u] = e;
            ttab[2u + tile * 3u] = before;
            ttab[3u + tile * 3u] = same;
        }
        if (tid == 0u) {
            ttab[0] = tiles;
            tg_tiles[0] = tiles;
            if (pc.a4 != 0u) {
                const uint gx_gu = pc.a4 & 0xFFFFu;
                const uint gx_dn = pc.a4 >> 16u;
                grids[0] = gx_gu;
                grids[1] = tiles;
                grids[2] = 1u;
                grids[4] = gx_dn;
                grids[5] = tiles;
                grids[6] = 1u;
                if (pc.a1 != 0u) {
                    grids[8] = (gx_gu + pc.a1) * tiles;
                    grids[9] = 1u;
                    grids[10] = 1u;
                    grids[11] = 0u;
                }
            }
        }
    }
    if (pc.a1 != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint n_zero = tg_tiles[0] * (1u + pc.a1);
        for (uint i = tid; i < n_zero; i += 256u) {
            grids[16u + i] = 0u;
        }
    }
}

#elif SPEC_0 == 7
// `QSA_OP_IDX_SCORE` for 4 index heads of 128 (M <= 16): scores[token][block] = f1 * sum over heads of max(q . k, 0).
// Pooled keys are loaded once and shared across TOK_HALVES = ceil(M / 8) query halves.
struct Pc { uint op; uint layer; uint ctx; uint n_head; uint n_kv; uint hd; uint n_rot; uint top_blk; float f0; float f1; };

kernel void main0(
    device const float* queries [[buffer(0)]],
    device const half* pool [[buffer(1)]],
    device float* scores [[buffer(2)]],
    device const uint* fr [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint HD = 128u;
    constexpr uint TOK_HALVES = (M + 7u) / 8u;
    const bool tree = (fr[6] & 0x08000000u) != 0u;
    const uint most = tree ? (fr[0] >> 2u) : ((fr[0] + M) >> 2u);
    const uint block = (tgid.x * 2u + sg) * TILE, max_pool = pc.ctx >> 2u;
    if (most <= pc.top_blk || block >= most) { return; }

    constexpr auto desc = matmul2d_descriptor(int(TILE), int(COLS), int(STEP), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto x = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto w = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto wl = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto sums0 = op.template get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
    auto low0 = op.template get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
    auto sums1 = op.template get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
    auto low1 = op.template get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
    constexpr ushort CAP = COLS / 2u;
    #pragma unroll
    for (ushort e = 0; e < CAP; ++e) {
        sums0[e] = 0.0f; low0[e] = 0.0f;
        if (TOK_HALVES > 1u) { sums1[e] = 0.0f; low1[e] = 0.0f; }
    }

    const uint y = lane_row(lane), k0 = lane_k(lane);
    device const half* keys = pool + ulong(pc.layer * max_pool + block + y) * HD + k0;
    for (uint b = 0u; b < HD; b += STEP) {
        #pragma unroll
        for (uint t = 0u; t < 2u; ++t) {
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                const bool in = block + y + 8u * j < max_pool;
                const half4 v = in ? *reinterpret_cast<device const half4*>(keys + 8u * j * HD + b + 16u * t) : half4(0.0h);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) { x[4u * (2u * t + j) + i] = v[i]; }
            }
        }
        #pragma unroll
        for (uint th = 0u; th < TOK_HALVES; ++th) {
            #pragma unroll
            for (uint t = 0u; t < 2u; ++t) {
                #pragma unroll
                for (uint j = 0u; j < RUNS; ++j) {
                    const uint q = 32u * th + y + 8u * j;
                    const float4 f = q < 4u * M ? *reinterpret_cast<device const float4*>(queries + q * HD + b + 16u * t + k0) : float4(0.0f);
                    const half4 v = half4(f), l = low4(f, v);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        w[4u * (RUNS * t + j) + i] = v[i];
                        wl[4u * (RUNS * t + j) + i] = l[i];
                    }
                }
            }
            if (th == 0u) {
                op.run(x, w, sums0);
                op.run(x, wl, low0);
            } else {
                op.run(x, w, sums1);
                op.run(x, wl, low1);
            }
        }
    }
    #pragma unroll
    for (uint th = 0u; th < TOK_HALVES; ++th) {
        #pragma unroll
        for (ushort e = 0; e < CAP; e += 4) {
            const auto at = sums0.get_multidimensional_index(e);
            const uint tok = 8u * th + uint(at[0]) / 4u, blk = block + uint(at[1]);
            const uint n = tree ? most : ((fr[0] + tok + 1u) >> 2u);
            if (tok >= M || n <= pc.top_blk || blk >= n) { continue; }
            float v = 0.0f;
            #pragma unroll
            for (ushort i = 0; i < 4; ++i) {
                const float val = (th == 0u)
                    ? (float(sums0[e + i]) + float(low0[e + i]) * (1.0f / LOW))
                    : (float(sums1[e + i]) + float(low1[e + i]) * (1.0f / LOW));
                v += max(val, 0.0f);
            }
            scores[tok * max_pool + blk] = v * pc.f1;
        }
    }
}

#elif SPEC_0 == 8
// Operator 0 of `qwen4_qsa_dec_xmx` (one of `split_k` parts of a token's attention, for the 8 query heads of 256 that
// share a KV head) with keys and values going straight into `matmul2d`. A threadgroup has 4 simdgroups: for the
// scores each takes 32 of a step's 128 KV rows, for the output each takes 64 of the 256 dimensions.
struct Pc { uint layer; uint ctx; uint n_head; uint n_kv; uint top_blk; uint split_k; float scale; };
constexpr constant uint KV_FMT = SPEC_1;
constexpr constant uint HD = 256u;
constexpr constant uint ROW = (KV_FMT == 2u) ? 144u : ((KV_FMT == 1u) ? 272u : 512u);

// Four dimensions `d .. d + 3` of a row, with preloaded Q8 block scale `sc` when `KV_FMT == 1`.
inline half4 kv4_sc(device const uchar* row, uint d, float sc) {
#if SPEC_1 == 0
    (void)sc;
    return *reinterpret_cast<device const half4*>(row + 2u * d);
#else
    return half4(float4(*reinterpret_cast<device const char4*>(row + 16u + d)) * sc);
#endif
}

constant half NVFP4_LUT_DEC[16] = {
     0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h,
};

inline half4 kv4_nvfp4(device const uchar* row, uint d, uint sb) {
    const half sc_h = as_type<half>(ushort((sb & 0x7Fu) << 7u)) * 256.0h;
    const ushort nan_h = (sb == 0x7Fu) ? ushort(0x7E00u) : ushort(0u);
    const uint p16 = uint(*reinterpret_cast<device const ushort*>(row + 16u + (d >> 1u)));
    const half4 raw = half4(NVFP4_LUT_DEC[p16 & 0xFu],
                            NVFP4_LUT_DEC[(p16 >> 4u) & 0xFu],
                            NVFP4_LUT_DEC[(p16 >> 8u) & 0xFu],
                            NVFP4_LUT_DEC[(p16 >> 12u) & 0xFu]) * sc_h;
    return as_type<half4>(as_type<ushort4>(raw) | nan_h);
}

kernel void main0(
    device const float* queries [[buffer(0)]],
    device const uchar* kv [[buffer(1)]],
    device const uint* selected [[buffer(2)]],
    device float* out [[buffer(3)]],
    device float* max_sum [[buffer(4)]],
    device const uint* fr [[buffer(5)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint tok = tgid.y / pc.n_kv, kvh = tgid.y % pc.n_kv, h0 = kvh * 8u, pos0 = fr[0];
    const bool tree = (fr[6] & 0x08000000u) != 0u;
    const uint ancestors = tree
        ? (M <= 8u
            ? ((fr[tok < 4u ? 10 : 11] >> ((tok & 3u) * 8u)) & 0xFFu)
            : ((fr[16u + (tok >> 1u)] >> ((tok & 1u) * 16u)) & 0xFFFFu))
        : 0xFFFFu;
    const uint live = (fr[6] & 0xFFu) != 0u ? min(M, fr[6] & 0xFFu) : M;
    if (tok >= live) { return; }
    const uint q_pos = tree ? (pos0 + live - 1u) : (pos0 + tok);
    const uint n_pool = tree ? (pos0 >> 2u) : ((q_pos + 1u) >> 2u);
    const bool sparse = n_pool > pc.top_blk;
    // The rows in play: the selected blocks of 4 and the unpooled tail, or everything up to the query.
    const uint n_sel = sparse ? pc.top_blk * 4u : 0u, tail = sparse ? n_pool * 4u : 0u;
    const uint n_rows = n_sel + (q_pos + 1u - tail);
    const uint tiles = (n_rows + 31u) / 32u;
    const uint first = tgid.x * tiles / pc.split_k * 32u, last = (tgid.x + 1u) * tiles / pc.split_k * 32u;
    const uint lim_r = min(last, n_rows);
    device float* o = out + ((tok * pc.split_k + tgid.x) * pc.n_head + h0) * HD + sg * 64u;
    if (first >= lim_r) {
        #pragma unroll
        for (uint h = 0u; h < 8u; ++h) {
            o[h * HD + lane] = 0.0f;
            o[h * HD + 32u + lane] = 0.0f;
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint hh = 0u; hh < 2u; ++hh) {
                device float* ml = max_sum + ((tok * pc.split_k + tgid.x) * pc.n_head + h0 + sg * 2u + hh) * 2u;
                ml[0] = -3.4e38f;
                ml[1] = 0.0f;
            }
        }
        return;
    }

    // Read and written four at a time.
    alignas(16) threadgroup float scores[8][128];
    alignas(16) threadgroup half probs[8][128];
    threadgroup uint rows[128];
    threadgroup float alphas[8];

    const uint y = lane_row(lane), k0 = lane_k(lane);
    half4 q[16];
    device const float* qp = queries + (tok * pc.n_head + h0 + y) * HD + k0;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) { q[i] = half4(*reinterpret_cast<device const float4*>(qp + i * 16u) * pc.scale); }

    // Scores and output: the rows of the left operand are the heads, 8 to 15 padding.
    constexpr auto desc_s = matmul2d_descriptor(int(TILE), 32, int(STEP), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_o = matmul2d_descriptor(int(TILE), 32, int(STEP), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_s, execution_simdgroup> op_s;
    matmul2d<desc_o, execution_simdgroup> op_o;
    auto xs = op_s.template get_left_input_cooperative_tensor<half, half, float>();
    auto ks = op_s.template get_right_input_cooperative_tensor<half, half, float>();
    auto ss = op_s.template get_destination_cooperative_tensor<decltype(xs), decltype(ks), float>();
    auto xo = op_o.template get_left_input_cooperative_tensor<half, half, float>();
    auto vo = op_o.template get_right_input_cooperative_tensor<half, half, float>();
    auto o0 = op_o.template get_destination_cooperative_tensor<decltype(xo), decltype(vo), float>();
    auto o1 = op_o.template get_destination_cooperative_tensor<decltype(xo), decltype(vo), float>();
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) { xs[e] = 0.0h; xo[e] = 0.0h; o0[e] = 0.0f; o1[e] = 0.0f; }

    const ulong slot = 2u * pc.n_kv * ROW;
    device const uchar* keys = kv + ulong(pc.layer) * pc.ctx * slot + kvh * ROW;
    device const uchar* values = keys + pc.n_kv * ROW;
    float top[2] = {-3.4e38f, -3.4e38f}, total[2] = {0.0f, 0.0f}; // of heads 2 sg, 2 sg + 1

    for (uint r0 = first; r0 < lim_r; r0 += 128u) {
        const uint r = r0 + tid;
        uint row = 0xFFFFFFFFu;
        if (r < lim_r) {
            row = r < n_sel ? selected[tok * pc.top_blk + r / 4u] * 4u + r % 4u : tail + (r - n_sel);
            if (tree && row >= pos0 && ((ancestors >> (row - pos0)) & 1u) == 0u) { row = 0xFFFFFFFFu; }
        }
        // The other simdgroups may still read the last step's rows for its values.
        if (r0 != first) { threadgroup_barrier(mem_flags::mem_threadgroup); }
        rows[tid] = row;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Skip simdgroups whose 32-row slice is completely past `lim_r` (huge win at short/tail split-K).
        if (r0 + sg * 32u < lim_r) {
            // The lane's four KV rows; a masked one reads row 0 and is dropped below.
            #pragma unroll
            for (ushort e = 0; e < 16; ++e) { ss[e] = 0.0f; }
            device const uchar* k[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint at = rows[sg * 32u + y + 8u * j];
                k[j] = keys + (at == 0xFFFFFFFFu ? 0ul : ulong(at) * slot);
            }
            #pragma unroll
            for (uint b = 0u; b < HD / STEP; ++b) {
#if SPEC_1 == 2
                uint ksc_pair[4];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    ksc_pair[j] = uint(*reinterpret_cast<device const ushort*>(k[j] + b * 2u));
                }
#else
                float ksc[4];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    ksc[j] = (KV_FMT == 1u) ? float(reinterpret_cast<device const half*>(k[j])[b]) : 0.0f;
                }
#endif
                #pragma unroll
                for (uint t = 0u; t < 2u; ++t) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) { xs[8u * t + i] = q[2u * b + t][i]; }
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
#if SPEC_1 == 2
                        const uint sb = (t == 0u) ? (ksc_pair[j] & 0xFFu) : (ksc_pair[j] >> 8u);
                        const half4 v = kv4_nvfp4(k[j], b * STEP + 16u * t + k0, sb);
#else
                        const half4 v = kv4_sc(k[j], b * STEP + 16u * t + k0, ksc[j]);
#endif
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) { ks[4u * (4u * t + j) + i] = v[i]; }
                    }
                }
                op_s.run(xs, ks, ss);
            }
            #pragma unroll
            for (ushort e = 0; e < 16; ++e) {
                const auto at = ss.get_multidimensional_index(e);
                if (ss.is_valid_element(e) && uint(at[1]) < 8u) { scores[uint(at[1])][sg * 32u + uint(at[0])] = ss[e]; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Softmax so far: `top` the largest score, `total` the sum of exp(score - top). Two heads a simdgroup.
        const uint4 at = uint4(rows[lane * 4u], rows[lane * 4u + 1u], rows[lane * 4u + 2u], rows[lane * 4u + 3u]);
        #pragma unroll
        for (uint hh = 0u; hh < 2u; ++hh) {
            const uint h = sg * 2u + hh;
            const float4 v = select(*reinterpret_cast<threadgroup const float4*>(scores[h] + lane * 4u), float4(-3.4e38f), at == 0xFFFFFFFFu);
            const float best = simd_max(max(max(v.x, v.y), max(v.z, v.w)));
            const float now = max(top[hh], best);
            const bool any = best > -1e30f;
            const float4 p = any ? select(exp(v - now), float4(0.0f), v < -1e30f) : float4(0.0f);
            const float alpha = any ? (top[hh] > -1e30f ? exp(top[hh] - now) : 0.0f) : 1.0f;
            total[hh] = total[hh] * alpha + simd_sum((p.x + p.y) + (p.z + p.w));
            top[hh] = now;
            *reinterpret_cast<threadgroup half4*>(probs[h] + lane * 4u) = half4(p);
            if (lane == 0u) { alphas[h] = alpha; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float alpha = alphas[y];
        #pragma unroll
        for (ushort e = 0; e < 16; ++e) { o0[e] *= alpha; o1[e] *= alpha; }
        const uint v_blks = min(4u, (lim_r - r0 + 31u) / 32u);
        for (uint b = 0u; b < v_blks; ++b) {
            device const uchar* v[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint row_ = rows[b * 32u + y + 8u * j];
                v[j] = values + (row_ == 0xFFFFFFFFu ? 0ul : ulong(row_) * slot);
            }
            #pragma unroll
            for (uint t = 0u; t < 2u; ++t) {
                const half4 p = *reinterpret_cast<threadgroup const half4*>(probs[y] + b * 32u + 16u * t + k0);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) { xo[8u * t + i] = p[i]; }
            }
            #pragma unroll
            for (uint d = 0u; d < 2u; ++d) {
                const uint vblk = sg * 2u + d;
                // Right element 4 (4 (j / 2) + 2 t + j % 2) + i is KV row lane_row + 8 j, dimension 16 t + lane_k + i.
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
#if SPEC_1 == 2
                    const uint vsc_pair = uint(*reinterpret_cast<device const ushort*>(v[j] + vblk * 2u));
#else
                    const float vsc = (KV_FMT == 1u) ? float(reinterpret_cast<device const half*>(v[j])[vblk]) : 0.0f;
#endif
                    #pragma unroll
                    for (uint t = 0u; t < 2u; ++t) {
#if SPEC_1 == 2
                        const uint sb = (t == 0u) ? (vsc_pair & 0xFFu) : (vsc_pair >> 8u);
                        const half4 a = kv4_nvfp4(v[j], sg * 64u + d * 32u + 16u * t + k0, sb);
#else
                        const half4 a = kv4_sc(v[j], sg * 64u + d * 32u + 16u * t + k0, vsc);
#endif
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) { vo[4u * (4u * (j / 2u) + 2u * t + j % 2u) + i] = a[i]; }
                    }
                }
                if (d == 0u) { op_o.run(xo, vo, o0); } else { op_o.run(xo, vo, o1); }
            }
        }
    }

    #pragma unroll
    for (ushort e = 0; e < 16; ++e) {
        const auto at = o0.get_multidimensional_index(e);
        if (!o0.is_valid_element(e) || uint(at[1]) >= 8u) { continue; }
        o[uint(at[1]) * HD + uint(at[0])] = o0[e];
        o[uint(at[1]) * HD + 32u + uint(at[0])] = o1[e];
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint hh = 0u; hh < 2u; ++hh) {
            device float* ml = max_sum + ((tok * pc.split_k + tgid.x) * pc.n_head + h0 + sg * 2u + hh) * 2u;
            ml[0] = top[hh];
            ml[1] = total[hh];
        }
    }
}

#elif SPEC_0 == 3
// Writes, per lane, input | row << 8 of each element: 16 of the left operand, 32 of the right, 16 of the destination.
// SPEC_1: the operand types in use (0 half x half, 1 half x bfloat, 2 bfloat x half, 4 bfloat x bfloat,
// 5 int8_t x int8_t -> int32_t), or 3 for half x half with the right operand by columns (kind 8), whose index is
// weight column | input << 8. FP32 operands lie otherwise.
// SPEC_4: inputs per matmul.
#if SPEC_1 == 5
typedef int8_t X;
typedef int8_t W;
typedef int32_t D;
#else
#if SPEC_1 == 2 || SPEC_1 == 4
typedef bfloat X;
#else
typedef half X;
#endif
#if SPEC_1 == 1 || SPEC_1 == 4
typedef bfloat W;
#else
typedef half W;
#endif
typedef float D;
#endif
kernel void main0(
    device uint* out [[buffer(0)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr auto desc = matmul2d_descriptor(int(TILE), int(COLS), int(SPEC_4), false, SPEC_1 != 3, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto x = op.template get_left_input_cooperative_tensor<X, W, D>();
    auto w = op.template get_right_input_cooperative_tensor<X, W, D>();
    auto sums = op.template get_destination_cooperative_tensor<decltype(x), decltype(w), D>();
    out += lane * 64u;
    #pragma unroll
    for (ushort e = 0; e < 64; ++e) { out[e] = 0xFFFFFFFFu; }
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) {
        if (e < x.get_capacity()) { const auto at = x.get_multidimensional_index(e); out[e] = uint(at[0]) | (uint(at[1]) << 8u); }
        if (e < sums.get_capacity()) { const auto at = sums.get_multidimensional_index(e); out[48u + e] = uint(at[0]) | (uint(at[1]) << 8u); }
    }
    #pragma unroll
    for (ushort e = 0; e < 32; ++e) {
        if (e < w.get_capacity()) { const auto at = w.get_multidimensional_index(e); out[16u + e] = uint(at[0]) | (uint(at[1]) << 8u); }
    }
}

#elif SPEC_0 == 10
// Fused `Q4_OP_GDN_CONV_SILU` + `Q4_OP_GDN_QK_NORM_GB` for `d_state = 128` (`M <= 16`).
// Grid: `(2 * nk + nv + 1, 1, 1)`, 128 threads/TG (4 simdgroups).
// TGs `0..2*nk`: depthwise conv1d + SiLU + immediate in-TG L2 norm -> `qkv_silu`.
// TGs `2*nk..2*nk+nv`: depthwise conv1d + SiLU -> `qkv_silu`.
// TG `2*nk+nv`: `gb` decay/beta for all `nv` heads across `0..m_lim`.
struct Pc {
    uint conv_dim;
    uint layer_conv_off;
    uint qkvz_dim;
    uint gdn_conv_elems;
    uint nk;
    uint nv;
    uint flags; // bit 0: replay_mode; bit 31: reserved (must stay 0)
    float eps;
};

constexpr constant uint Q4_RMODE_TREE_BIT = 0x08000000u;

inline uint gdn_nib(uint lo, uint hi, uint idx) {
    return (M <= 8u)
        ? ((lo >> (idx * 4u)) & 7u)
        : ((((idx < 8u) ? lo : hi) >> ((idx & 7u) * 4u)) & 15u);
}

kernel void main0(
    device const float* qkvz [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device float* gdn_conv [[buffer(2)]],
    device float* qkv_silu [[buffer(3)]],
    device const float* ba [[buffer(4)]],
    device const float* ssm_dt [[buffer(5)]],
    device const float* ssm_a [[buffer(6)]],
    device float* gb [[buffer(7)]],
    device const uint* frame [[buffer(8)]],
    constant Pc& pc [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint tid = sg * 32u + lane;
    const uint wg = tgid.x;
    const uint rmode = frame[6];
    const bool ro_verify = (rmode & 0x20000000u) != 0u;
    const bool replay_commit = (rmode & 0x40000000u) != 0u;
    const bool tree_mode = (rmode & Q4_RMODE_TREE_BIT) != 0u;
    const uint m_lim = ((rmode & 0xFFu) > 0u) ? min(M, rmode & 0xFFu) : M;

    if (wg == 2u * pc.nk + pc.nv) {
        if (tid < pc.nv) {
            const uint path_lo = ((pc.flags & 1u) != 0u && tree_mode && replay_commit) ? frame[12] : 0u;
            const uint path_hi = ((pc.flags & 1u) != 0u && tree_mode && replay_commit && M > 8u) ? frame[15] : 0u;
            const bool map_path = ((pc.flags & 1u) != 0u) && tree_mode && replay_commit;
            const float dt = ssm_dt[tid];
            const float a_val = ssm_a[tid];
            for (uint m = 0u; m < m_lim; ++m) {
                const uint ba_tok = map_path ? gdn_nib(path_lo, path_hi, m) : m;
                const uint ba_in = ba_tok * (2u * pc.nv);
                const uint ba_out = m * (2u * pc.nv);
                const float b_raw = ba[ba_in + tid];
                const float a_raw = ba[ba_in + pc.nv + tid] + dt;
                const float sp = (a_raw > 20.0f) ? a_raw : log(1.0f + exp(a_raw));
                gb[ba_out + tid] = a_val * sp;
                gb[ba_out + pc.nv + tid] = 1.0f / (1.0f + exp(-b_raw));
            }
        }
        return;
    }

    const uint c = wg * 128u + tid;
    if (c >= pc.conv_dim) { return; }
    const bool is_qk = wg < 2u * pc.nk;
    const uint src_slot = frame[1];
    const uint n_slots = max(frame[2], 1u);
    const uint so = pc.layer_conv_off + c * 3u;
    const uint sso = src_slot * pc.gdn_conv_elems + so;
    float h0 = gdn_conv[sso], h1 = gdn_conv[sso + 1u], h2 = gdn_conv[sso + 2u];
    const uint wo = c * 4u;
    const float w0 = conv_w[wo], w1 = conv_w[wo + 1u], w2 = conv_w[wo + 2u], w3 = conv_w[wo + 3u];
    threadgroup float sm[4];

    if (tree_mode && ro_verify) {
        const uint p0 = frame[8], p1 = (M > 8u) ? frame[13] : 0u;
        const uint d0 = frame[9], d1 = (M > 8u) ? frame[14] : 0u;
        for (uint m = 0u; m < m_lim; ++m) {
            const float x = qkvz[m * pc.qkvz_dim + c];
            const uint d = gdn_nib(d0, d1, m);
            float p0v, p1v, p2v;
            if (d == 0u) {
                p0v = h0; p1v = h1; p2v = h2;
            } else if (d == 1u) {
                const uint a1 = gdn_nib(p0, p1, m);
                p0v = h1; p1v = h2; p2v = qkvz[a1 * pc.qkvz_dim + c];
            } else if (d == 2u) {
                const uint a1 = gdn_nib(p0, p1, m);
                const uint a2 = gdn_nib(p0, p1, a1);
                p0v = h2; p1v = qkvz[a2 * pc.qkvz_dim + c]; p2v = qkvz[a1 * pc.qkvz_dim + c];
            } else {
                const uint a1 = gdn_nib(p0, p1, m);
                const uint a2 = gdn_nib(p0, p1, a1);
                const uint a3 = gdn_nib(p0, p1, a2);
                p0v = qkvz[a3 * pc.qkvz_dim + c]; p1v = qkvz[a2 * pc.qkvz_dim + c]; p2v = qkvz[a1 * pc.qkvz_dim + c];
            }
            float y = p0v * w0 + p1v * w1 + p2v * w2 + x * w3;
            y = y / (1.0f + exp(-y));
            if (is_qk) {
                const float ss = simd_sum(y * y);
                if (lane == 0u) { sm[sg] = ss; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Keep `tot` materialized before `+ pc.eps` (matching `Q4_OP_GDN_QK_NORM_GB`'s
                // `if (hd > 128u)` join) so fast-math cannot fold `pc.eps` into `sm[0..3]` and
                // drift 1-2 ULP on `inv`.
                const float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
                const float inv = rsqrt(tot + pc.eps);
                qkv_silu[m * pc.conv_dim + c] = y * inv;
                if ((pc.flags & 0x80000000u) != 0u && m == 0u && tid == 0u) { qkv_silu[0] = tot; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                qkv_silu[m * pc.conv_dim + c] = y;
            }
        }
        return;
    }

    const uint path_lo = (tree_mode && replay_commit) ? frame[12] : 0u;
    const uint path_hi = (tree_mode && replay_commit && M > 8u) ? frame[15] : 0u;
    for (uint m = 0u; m < m_lim; ++m) {
        const uint src_m = (tree_mode && replay_commit) ? gdn_nib(path_lo, path_hi, m) : m;
        const float x = qkvz[src_m * pc.qkvz_dim + c];
        float y = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
        y = y / (1.0f + exp(-y));
        if (is_qk) {
            const float ss = simd_sum(y * y);
            if (lane == 0u) { sm[sg] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Keep `tot` materialized before `+ pc.eps` (matching `Q4_OP_GDN_QK_NORM_GB`'s
            // `if (hd > 128u)` join) so fast-math cannot fold `pc.eps` into `sm[0..3]` and
            // drift 1-2 ULP on `inv`.
            const float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
            const float inv = rsqrt(tot + pc.eps);
            qkv_silu[m * pc.conv_dim + c] = y * inv;
            if ((pc.flags & 0x80000000u) != 0u && m == 0u && tid == 0u) { qkv_silu[0] = tot; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            qkv_silu[m * pc.conv_dim + c] = y;
        }
        h0 = h1; h1 = h2; h2 = x;
        if (!ro_verify && !replay_commit) {
            const uint dst_slot = (M == 1u) ? src_slot : ((src_slot + m + 1u) % n_slots);
            const uint dso = dst_slot * pc.gdn_conv_elems + so;
            gdn_conv[dso] = h0; gdn_conv[dso + 1u] = h1; gdn_conv[dso + 2u] = h2;
        }
    }
    if (replay_commit) {
        gdn_conv[sso] = h0; gdn_conv[sso + 1u] = h1; gdn_conv[sso + 2u] = h2;
    }
}

#elif SPEC_0 == 11
// Fused shared-expert Q8_0 gate + up + SwiGLU + Q8_0 quantization (`w_sh_gate_up` of `[2 * n_ff, K]`).
// Grid: `(n_ff / 32, 1, 1)`, `2 * SPLITS` simdgroups (`side = sg & 1`: 0 gate, 1 up; `part = sg >> 1`).
constexpr constant uint SPLITS = SPEC_4;
struct Pc { uint n_ff; uint n_blocks; uint pad0; uint pad1; };

kernel void main0(
    device const Code* codes [[buffer(0)]],
    device const half* params [[buffer(1)]],
    device const Act* act [[buffer(2)]],
    device const float* asc [[buffer(3)]],
    device char4* out_q8 [[buffer(4)]],
    device float* out_sa [[buffer(5)]],
    constant Pc& pc [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    static_assert(COLS == 32u && SPEC_1 == 0, "fused shared gate+up is Q8_0 COLS=32");
    constexpr uint CHUNK = (M < 8u) ? M : 8u;
    constexpr uint OWN = COLS / 16u;
    constexpr uint NSG = 2u * SPLITS;
    threadgroup float parts[NSG][CHUNK * COLS];
    const uint side = sg & 1u, part = sg >> 1u;
    const uint row0 = side * pc.n_ff + tgid.x * COLS;
    float4 acc[HALVES * OWN];
    dense_sums(codes, params, act, asc, pc.n_blocks, row0, part, SPLITS, lane, acc);
    const uint y = lane_row(lane), k0 = lane_k(lane);
    #pragma unroll
    for (uint h = 0u; h < HALVES; ++h) {
        const uint t0 = 8u * h, cnt = min(8u, M - t0);
        if (h > 0u) { threadgroup_barrier(mem_flags::mem_threadgroup); }
        if (y < cnt) {
            #pragma unroll
            for (uint c = 0u; c < OWN; ++c) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    parts[sg][y * COLS + 16u * c + k0 + i] = acc[h * OWN + c][i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint tl = sg; tl < cnt; tl += NSG) {
            const uint t = t0 + tl;
            float g = 0.0f, u = 0.0f;
            #pragma unroll
            for (uint p = 0u; p < SPLITS; ++p) {
                g += parts[2u * p][tl * COLS + lane];
                u += parts[2u * p + 1u][tl * COLS + lane];
            }
            const float v = g / (1.0f + exp(-g)) * u;
            quant_store(v, lane, t * (pc.n_ff / 32u) + tgid.x, out_q8, out_sa);
        }
    }
}
#endif
