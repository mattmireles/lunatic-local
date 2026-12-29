// LMTL_SLOTS: 0,1,2,3,4,5,6
// LMTL_PUSH: 30
// Qwen4's attention over a prompt chunk, through its block lists or (SPEC_2) to the whole history, on the Neural
// Accelerators of M5+ (Apple10, Metal 4) only. `qwen4_qsa_fa_sparse.metal` and `qwen4_qsa_fa.metal` do the same everywhere
// else.
// - KIND 0: the chunk's queries as scaled halves, the 32 rows of a list and KV head (4 tokens x 8 heads) in a run.
// - KIND 1: the attention of such 32 rows. Each of 8 simdgroups scores 4 blocks of 4 tokens a step alone, their keys
//   going from the cache straight into registers, and takes their softmax there. All weights of the step then meet
//   values that come straight from the cache too, 32 dimensions a simdgroup.
// - KIND 2: reports where a lane's operand elements lie, which KINDS 1 and 3 take for granted.
// - KIND 3: the indexer's scores, 0 of `qwen4_qsa_idx.metal`. A threadgroup stages the 4 index heads of 16 tokens; its
//   simdgroups then go through the pooled keys 32 blocks at a time, from the pool into registers, without a barrier.
//
// A row's weights are 2^(score - reference) in FP16. The reference puts the largest weight of the row's first step at
// 2^HEAD. A later weight may pass that; only where a step's weights could leave FP16's range does the row take a new
// reference and rescale what it holds.
//
// Adapted from Splash 1.9.1 (https://github.com/incoai/splash, commit 4250b86, Apache-2.0), under
// runtime/metal/kernels: prefill/sparse_chunk_attention.metal, common/sparse_chunk_tile.h, common/chunk_attention_tile.h
// (the references and their raise), common/chunk_softmax.h and common/matmul_lanes.h. Changed to this project's KV rows
// (a scale per 32 dimensions, or FP16), block lists with an unpooled tail, and segments; the values are not staged. See
// NOTICE. KIND 3 owes shared/block_indexer.metal only the idea of one product for all heads.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constexpr constant uint KV_FMT = SPEC_1;
constexpr constant bool DENSE = SPEC_2 != 0u;
constexpr constant uint HD = 256u;                 // dimensions a head
constexpr constant uint HEADS = 8u;                // query heads a KV head
constexpr constant uint M = 4u * HEADS;            // rows: 4 tokens of 8 heads
constexpr constant uint SGS = 8u;                  // simdgroups
constexpr constant uint ENTRIES = 32u;             // blocks a step
constexpr constant uint TOKENS = 4u * ENTRIES;
constexpr constant uint ROW = (KV_FMT == 2u) ? 144u : ((KV_FMT == 1u) ? 272u : 512u); // bytes of a KV row
constexpr constant uint LIST_STRIDE = 2049u;

#if SPEC_0 == 3 || SPEC_0 == 8 || SPEC_0 == 9
struct Pc { uint layer; uint max_pool; uint q_off; uint q_cnt; uint top_blk; float scale; };
#elif SPEC_0 == 4
struct Pc { uint op; uint a0; uint a1; uint a2; uint a3; uint a4; float f0; float f1; };
#else
struct Pc { uint layer; uint ctx; uint n_head; uint n_kv; uint n_tokens; uint top_blk; float scale; };
#endif

// Lane layout, checked at load by KIND 2: a lane's rows are y + 8 r, its columns or inputs x + i of every 16 (i < 4).
inline uint lane_x(uint lane) { return ((lane >> 3u) & 1u) * 8u + (lane & 1u) * 4u; }
inline uint lane_y(uint lane) { return ((lane >> 4u) & 1u) * 4u + ((lane >> 1u) & 3u); }

constant constexpr auto SCORE = matmul2d_descriptor(int(M), 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constant constexpr auto OUTPUT = matmul2d_descriptor(int(M), 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
constexpr constant uint IDX_HD = 128u, IDX_HEADS = 4u, IDX_TOKENS = 16u;
constant constexpr auto INDEX = matmul2d_descriptor(int(IDX_TOKENS * IDX_HEADS), 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

#if SPEC_0 < 2 || SPEC_0 == 5 || SPEC_0 == 6 || SPEC_0 == 7
// Four tokens of the chunk, or of segment `z` of a batch: `rows` of them from row `first` of the chunk, at positions from
// `pos`; `list` is their block list.
struct Group { uint first, rows, pos, list, seg_off; bool segments; };
inline Group group(device const uint* fr, uint n_tokens, uint g, uint z) {
    const uint n_segs = (fr[3] & 0x40000000u) != 0u ? fr[5] : 0u;
    uint off = 0u, len = n_tokens > 0u ? n_tokens : (fr[3] & 0x0FFFFFFFu), base = 0u;
    if (n_segs > 0u) {
        if (z >= n_segs) { return {0u, 0u, 0u, 0u, 0u, true}; }
        device const uint* seg = fr + fr[6] + z * 4u;
        off = seg[0];
        len = seg[1];
        base = seg[3];
    }
    const uint at = g * 4u;
    return {off + at, at < len ? min(4u, len - at) : 0u, fr[0] + at, base + g, off, n_segs > 0u};
}
#endif

#if SPEC_0 == 0
kernel void main0(
    device const float4* queries [[buffer(0)]],
    device const uint* fr [[buffer(4)]],
    device half4* staged [[buffer(6)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const Group at = group(fr, pc.n_tokens, tgid.x, tgid.z);
    if (at.rows == 0u) { return; }
    staged += (at.list * pc.n_kv + tgid.y) * (M * HD / 4u);
    #pragma unroll
    for (uint i = 0u; i < M * HD / 4u / 256u; ++i) {
        const uint e = i * 256u + tid, row = e / (HD / 4u), t = row / HEADS;
        const uint from = ((at.first + t) * pc.n_head + tgid.y * HEADS + row % HEADS) * (HD / 4u) + e % (HD / 4u);
        staged[e] = t < at.rows ? half4(queries[from] * pc.scale) : half4(0.0h);
    }
}

#elif SPEC_0 == 1
constexpr constant float LOG2E = 1.44269504088896f;
constexpr constant float HEAD = 4.0f;
constexpr constant float MOST = 32768.0f; // the sum of a lane's four weights of a row at which the row's reference is raised
constexpr constant float NONE = -3.4e38f;

struct Scratch {
    alignas(16) half weights[M * TOKENS];
    uint tok_row[2][TOKENS];
    uchar tok_seen[2][TOKENS];
    float reference[M];
    float sums[M];
    float rescale[M];
    float reduced[SGS * M];
    atomic_uint raised; // a bit a row
};

// Dimensions d to d + 3 of a KV row, all within one block of 32 (Q8) or 16 (NVFP4), given its hoisted scale.
inline half4 kv4_scaled(device const uchar* row, uint d, half sc) {
#if SPEC_1 == 0
    return *reinterpret_cast<device const half4*>(row + 2u * d);
#else
    return half4(*reinterpret_cast<device const char4*>(row + 16u + d)) * sc;
#endif
}

constant half NVFP4_LUT_PF[16] = {
     0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h,
};

inline half4 kv4_nvfp4(device const uchar* row, uint d, uint sb) {
    const half sc_h = as_type<half>(ushort((sb & 0x7Fu) << 7u)) * 256.0h;
    const ushort nan_h = (sb == 0x7Fu) ? ushort(0x7E00u) : ushort(0u);
    const uint p16 = uint(*reinterpret_cast<device const ushort*>(row + 16u + (d >> 1u)));
    const half4 raw = half4(NVFP4_LUT_PF[p16 & 0xFu],
                            NVFP4_LUT_PF[(p16 >> 4u) & 0xFu],
                            NVFP4_LUT_PF[(p16 >> 8u) & 0xFu],
                            NVFP4_LUT_PF[(p16 >> 12u) & 0xFu]) * sc_h;
    return as_type<half4>(as_type<ushort4>(raw) | nan_h);
}

inline float row_sum(float v) { v += simd_shuffle_xor(v, 1u); return v + simd_shuffle_xor(v, 8u); }
inline float row_max(float v) { v = max(v, simd_shuffle_xor(v, 1u)); return max(v, simd_shuffle_xor(v, 8u)); }

kernel void main0(
    device const float4* gates [[buffer(1)]],
    device const uchar* kv [[buffer(2)]],
    device half4* out [[buffer(3)]],
    device const uint* fr [[buffer(4)]],
    device const uint* lists [[buffer(5)]],
    device half* staged [[buffer(6)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup Scratch scratch;
    const Group at = group(fr, pc.n_tokens, tgid.x, tgid.z);
    if (at.rows == 0u) { return; }
    const uint kvh = tgid.y, x = lane_x(lane), y = lane_y(lane), pos0 = fr[0];
    staged += (at.list * pc.n_kv + kvh) * (M * HD);
    device const uint* list = lists + at.list * LIST_STRIDE;
    // The list's blocks, then those of the tokens too new to be pooled, which their mask below tells apart by token.
    // Dense attention is all tail.
    const uint end = at.pos + at.rows, listed = DENSE ? 0u : min(list[0], LIST_STRIDE - 1u), tail = DENSE ? 0u : (at.pos + 1u) >> 2u;
    const uint total = listed + (end > tail * 4u ? (end - tail * 4u + 3u) / 4u : 0u);

    const ulong slot = 2u * pc.n_kv * ROW;
    device const uchar* keys = kv + ulong(pc.layer) * pc.ctx * slot + kvh * ROW;
    device const uchar* values = keys + pc.n_kv * ROW;

    // Pre-decode all TOKENS of a step in parallel (1 token per thread for tid < TOKENS) into double-buffered scratch.
    const auto fill_step = [&](uint buf_idx, uint step_first) __attribute__((always_inline)) {
        if (tid < TOKENS) {
            const uint e = step_first + (tid >> 2u);
            const uint i = tid & 3u;
            uint row = 0xFFFFFFFFu;
            uint seen = 0u;
            if (e < total) {
                const uint entry = e < listed ? list[1u + e] : (tail + e - listed) << 4u;
                const uint pos = (entry >> 4u) * 4u + i;
                seen = entry & 0xFu;
                if (e >= listed) {
                    #pragma unroll
                    for (uint q = 0u; q < 4u; ++q) {
                        const uint p = at.pos + q;
                        seen |= uint(q < at.rows && pos <= p && (DENSE || pos >= ((p + 1u) >> 2u) * 4u)) << q;
                    }
                }
                const uint phys = at.segments && pos >= pos0 ? pos + at.seg_off : pos;
                if (phys < pc.ctx && seen != 0u) {
                    row = phys;
                } else {
                    seen = 0u;
                }
            }
            scratch.tok_row[buf_idx][tid] = row;
            scratch.tok_seen[buf_idx][tid] = uchar(seen);
        }
    };

    if (tid < M) {
        scratch.reference[tid] = NONE;
        scratch.sums[tid] = 0.0f;
    }
    if (tid == 0u) { atomic_store_explicit(&scratch.raised, ~0u, memory_order_relaxed); }
    if (0u < total) { fill_step(0u, 0u); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    matmul2d<SCORE, execution_simdgroup> score;
    matmul2d<OUTPUT, execution_simdgroup> output;
    const auto query = [&](uint d) { return tensor(staged + d, extents<int, 32, int(M)>(), array<int, 2>{1, int(HD)}); };
    const auto weight = [&](uint t) { return tensor(scratch.weights + t, extents<int, 32, int(M)>(), array<int, 2>{1, int(TOKENS)}); };
    auto k = score.template get_right_input_cooperative_tensor<half, half, float>();
    auto v = output.template get_right_input_cooperative_tensor<half, half, float>();
    auto running = output.template get_destination_cooperative_tensor<decltype(weight(0u)), decltype(v), float>();
    #pragma unroll
    for (ushort e = 0; e < M; ++e) { running[e] = 0.0f; }

    // The first step sets every row's reference. One that a weight would overflow adds nothing and runs again, raising it.
    bool raise = true;
    uint cur = 0u;
    for (uint first = 0u; first < total;) {
        auto scores = score.template get_destination_cooperative_tensor<decltype(query(0u)), decltype(k), float>();
        #pragma unroll
        for (ushort e = 0; e < M / 2u; ++e) { scores[e] = 0.0f; }
        {
            // The lane's keys: tokens y and y + 8 of the simdgroup's 16, unseen ones zero.
            const uint r0 = scratch.tok_row[cur][sg * 16u + y];
            const uint r1 = scratch.tok_row[cur][sg * 16u + y + 8u];
            const bool ok0 = (r0 != 0xFFFFFFFFu), ok1 = (r1 != 0xFFFFFFFFu);
            device const uchar* p0 = ok0 ? (keys + ulong(r0) * slot) : keys;
            device const uchar* p1 = ok1 ? (keys + ulong(r1) * slot) : keys;
#if SPEC_1 == 2
            const uint4 s0_raw = ok0 ? *reinterpret_cast<device const uint4*>(p0) : uint4(0u);
            const uint4 s1_raw = ok1 ? *reinterpret_cast<device const uint4*>(p1) : uint4(0u);
#elif SPEC_1 == 1
            const half4 s0_lo = ok0 ? *reinterpret_cast<device const half4*>(p0) : half4(0.0h);
            const half4 s0_hi = ok0 ? *reinterpret_cast<device const half4*>(p0 + 8u) : half4(0.0h);
            const half4 s1_lo = ok1 ? *reinterpret_cast<device const half4*>(p1) : half4(0.0h);
            const half4 s1_hi = ok1 ? *reinterpret_cast<device const half4*>(p1 + 8u) : half4(0.0h);
#endif
            #pragma unroll
            for (uint blk = 0u; blk < 8u; ++blk) {
                const uint d = blk * 32u;
#if SPEC_1 == 1
                const half sc0 = (blk < 4u) ? s0_lo[blk] : s0_hi[blk - 4u];
                const half sc1 = (blk < 4u) ? s1_lo[blk] : s1_hi[blk - 4u];
#elif SPEC_1 == 0
                const half sc0 = 1.0h, sc1 = 1.0h;
#endif
                #pragma unroll
                for (uint t = 0u; t < 2u; ++t) {
#if SPEC_1 == 2
                    const uint nb = 2u * blk + t;
                    const uint sb0 = (s0_raw[nb >> 2u] >> ((nb & 3u) * 8u)) & 0xFFu;
                    const uint sb1 = (s1_raw[nb >> 2u] >> ((nb & 3u) * 8u)) & 0xFFu;
                    const half4 a = ok0 ? kv4_nvfp4(p0, d + 16u * t + x, sb0) : half4(0.0h);
                    const half4 b = ok1 ? kv4_nvfp4(p1, d + 16u * t + x, sb1) : half4(0.0h);
#else
                    const half4 a = ok0 ? kv4_scaled(p0, d + 16u * t + x, sc0) : half4(0.0h);
                    const half4 b = ok1 ? kv4_scaled(p1, d + 16u * t + x, sc1) : half4(0.0h);
#endif
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        k[8u * t + i] = a[i];
                        k[8u * t + 4u + i] = b[i];
                    }
                }
                auto q = query(d);
                score.run(q, k, scores);
            }
        }

        // The lane's scores: of head y's four tokens, with the four tokens of one block.
        const uint own = sg * 4u + x / 4u;
        uint4 seen;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) { seen[i] = uint(scratch.tok_seen[cur][own * 4u + i]); }
        const auto scored = [&](uint r) __attribute__((always_inline)) {
            return float4(scores[4u * r], scores[4u * r + 1u], scores[4u * r + 2u], scores[4u * r + 3u]) * LOG2E;
        };
        if (raise) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const float4 s = select(float4(NONE), scored(r), ((seen >> r) & 1u) != 0u);
                const float top = row_max(max(max(s.x, s.y), max(s.z, s.w)));
                if (x == 0u) { scratch.reduced[sg * M + y + 8u * r] = top; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < M) {
                const float before = scratch.reference[tid];
                float now = before;
                if (((atomic_load_explicit(&scratch.raised, memory_order_relaxed) >> tid) & 1u) != 0u) {
                    float top = NONE;
                    #pragma unroll
                    for (uint g = 0u; g < SGS; ++g) { top = max(top, scratch.reduced[g * M + tid]); }
                    if (top > -1e30f) { now = max(before, top - HEAD); }
                }
                const float rescale = now == before ? 1.0f : before < -1e30f ? 0.0f : exp2(before - now);
                scratch.reference[tid] = now;
                scratch.rescale[tid] = rescale;
                scratch.sums[tid] *= rescale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { atomic_store_explicit(&scratch.raised, 0u, memory_order_relaxed); }
            #pragma unroll
            for (ushort e = 0; e < M; ++e) { running[e] *= scratch.rescale[running.get_multidimensional_index(e)[1]]; }
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint row = y + 8u * r;
            const float4 w = select(float4(0.0f), exp2(min(scored(r) - scratch.reference[row], 64.0f)), ((seen >> r) & 1u) != 0u);
            const half4 stored = half4(min(w, 65504.0f));
            *reinterpret_cast<threadgroup half4*>(scratch.weights + row * TOKENS + own * 4u) = stored;
            const float4 f = float4(stored);
            const float added = (f.x + f.y) + (f.z + f.w), sum = row_sum(added);
            if (x == 0u) { scratch.reduced[sg * M + row] = sum; }
            if (!raise && added >= MOST) { atomic_fetch_or_explicit(&scratch.raised, 1u << row, memory_order_relaxed); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!raise && atomic_load_explicit(&scratch.raised, memory_order_relaxed) != 0u) {
            raise = true;
            continue;
        }
        raise = false;
        if (tid < M) {
            float sum = scratch.sums[tid];
            #pragma unroll
            for (uint g = 0u; g < SGS; ++g) { sum += scratch.reduced[g * M + tid]; }
            scratch.sums[tid] = sum;
        }
        // The simdgroup's 32 dimensions of the output, from 8 blocks at a time.
        #pragma unroll
        for (uint b = 0u; b < ENTRIES / 8u; ++b) {
            if (first + b * 8u >= total) { break; }
            // Right element 4 (4 (j / 2) + 2 t + j % 2) + i is token y + 8 j, dimension 16 t + x + i.
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint r_phys = scratch.tok_row[cur][b * 32u + y + 8u * j];
                const bool ok = (r_phys != 0xFFFFFFFFu);
                device const uchar* vp = ok ? (values + ulong(r_phys) * slot) : values;
#if SPEC_1 == 2
                const uint sv_pair = ok ? uint(*reinterpret_cast<device const ushort*>(vp + sg * 2u)) : 0u;
#elif SPEC_1 == 1
                const half sv = ok ? reinterpret_cast<device const half*>(vp)[sg] : 0.0h;
#else
                const half sv = 1.0h;
#endif
                #pragma unroll
                for (uint t = 0u; t < 2u; ++t) {
#if SPEC_1 == 2
                    const uint sb = (t == 0u) ? (sv_pair & 0xFFu) : (sv_pair >> 8u);
                    const half4 a = ok ? kv4_nvfp4(vp, sg * 32u + 16u * t + x, sb) : half4(0.0h);
#else
                    const half4 a = ok ? kv4_scaled(vp, sg * 32u + 16u * t + x, sv) : half4(0.0h);
#endif
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) { v[4u * (4u * (j / 2u) + 2u * t + j % 2u) + i] = a[i]; }
                }
            }
            auto w = weight(b * 32u);
            output.run(w, v, running);
        }
        // Prefetch next step's decoded rows into the alternate scratch buffer before the step barrier!
        const uint next_first = first + ENTRIES;
        const uint nxt = cur ^ 1u;
        if (next_first < total) { fill_step(nxt, next_first); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        first = next_first;
        cur = nxt;
    }

    #pragma unroll
    for (ushort e = 0; e < M; e += 4) {
        const auto index = running.get_multidimensional_index(e);
        const uint row = uint(index[1]), d = sg * 32u + uint(index[0]), t = row / HEADS;
        if (t >= at.rows) { continue; }
        const ulong to = ((at.first + t) * pc.n_head + kvh * HEADS + row % HEADS) * (HD / 4u) + d / 4u;
        const float sum = scratch.sums[row];
        const float4 o = float4(running[e], running[e + 1], running[e + 2], running[e + 3]) * (sum > 0.0f ? 1.0f / sum : 0.0f);
        out[to] = half4(clamp(o / (1.0f + exp(-gates[to])), -65504.0f, 65504.0f));
    }
}

#elif SPEC_0 == 3
kernel void main0(
    device const half4* queries [[buffer(0)]],
    device const half4* pool [[buffer(1)]],
    device half* scores [[buffer(2)]],
    device const uint* fr [[buffer(4)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]]
) {
    const uint pos0 = fr[0], n_segs = (fr[3] & 0x40000000u) != 0u ? fr[5] : 0u, prefix = pos0 >> 2u, at = tgid.x * IDX_TOKENS;
    // Rows of the queries and of the scores, the tokens there, and the first one's position.
    uint from = pc.q_off + at, to = at, len = pc.q_cnt, pos = pos0 + pc.q_off + at, pooled = 0u;
    if (n_segs > 0u) {
        if (tgid.z >= n_segs) { return; }
        device const uint* seg = fr + fr[6] + tgid.z * 4u;
        from = to = seg[0] + at;
        len = seg[1];
        pos = pos0 + at;
        pooled = seg[2] - prefix; // where the segment's own blocks lie past the prefix's
    }
    if (at >= len) { return; }
    const uint rows = min(IDX_TOKENS, len - at), blocks = min((pos + rows) >> 2u, pc.max_pool);
    if (blocks <= pc.top_blk) { return; } // every token takes all its blocks
    // The threadgroup's run of steps, 32 blocks a simdgroup each.
    const uint steps = (blocks + 32u * sgs - 1u) / (32u * sgs);
    const uint first = tgid.y * steps / grid.y, last = (tgid.y + 1u) * steps / grid.y;
    if (first == last) { return; }

    // Rows [token / 8][head][token % 8], so that a lane's rows are the four heads of two tokens.
    alignas(16) threadgroup half staged[IDX_TOKENS * IDX_HEADS * IDX_HD];
    for (uint e = tid; e < IDX_TOKENS * IDX_HEADS * IDX_HD / 4u; e += 32u * sgs) {
        const uint row = e / (IDX_HD / 4u), t = row / 32u * 8u + row % 8u, h = row / 8u % IDX_HEADS;
        reinterpret_cast<threadgroup half4*>(staged)[e] = t < rows ? queries[((from + t) * IDX_HEADS + h) * (IDX_HD / 4u) + e % (IDX_HD / 4u)] : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint x = lane_x(lane), y = lane_y(lane), stride = (pc.max_pool + 1u) / 2u * 2u;
    pool += ulong(pc.layer) * pc.max_pool * (IDX_HD / 4u) + x / 4u;
    matmul2d<INDEX, execution_simdgroup> op;
    const auto query = [&](uint d) { return tensor(staged + d, extents<int, 32, int(IDX_TOKENS * IDX_HEADS)>(), array<int, 2>{1, int(IDX_HD)}); };
    auto k = op.template get_right_input_cooperative_tensor<half, half, float>();
    for (uint step = first; step < last; ++step) {
        const uint b0 = (step * sgs + sg) * 32u;
        if (b0 >= blocks) { break; }
        auto sums = op.template get_destination_cooperative_tensor<decltype(query(0u)), decltype(k), float>();
        #pragma unroll
        for (ushort e = 0; e < 64; ++e) { sums[e] = 0.0f; }
        #pragma unroll
        for (uint d = 0u; d < IDX_HD; d += 32u) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint b = b0 + y + 8u * j;
                device const half4* key = pool + ulong(n_segs > 0u && b >= prefix ? b + pooled : b) * (IDX_HD / 4u) + d / 4u;
                #pragma unroll
                for (uint t = 0u; t < 2u; ++t) {
                    const half4 v = b < blocks ? key[4u * t] : half4(0.0h);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) { k[4u * (4u * t + j) + i] = v[i]; }
                }
            }
            auto q = query(d);
            op.run(q, k, sums);
        }
        // Destination element 16 (r / 2) + 8 c + 4 (r % 2) + i is row y + 8 r, block 16 c + x + i.
        #pragma unroll
        for (uint tt = 0u; tt < 2u; ++tt) {
            const uint t = 8u * tt + y;
            if (t >= rows) { break; }
            #pragma unroll
            for (uint c = 0u; c < 2u; ++c) {
                float4 score = 0.0f;
                #pragma unroll
                for (uint h = 0u; h < IDX_HEADS; ++h) {
                    const uint r = 4u * tt + h, e = r / 2u * 16u + 8u * c + r % 2u * 4u;
                    score += max(float4(sums[e], sums[e + 1u], sums[e + 2u], sums[e + 3u]), 0.0f);
                }
                const half4 v = half4(score * pc.scale);
                const uint b = b0 + 16u * c + x;
                device half* out = scores + ulong(to + t) * stride + b;
                if (b + 4u <= blocks) {
                    *reinterpret_cast<device half4*>(out) = v;
                } else {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) { if (b + i < blocks) { out[i] = v[i]; } }
                }
            }
        }
    }
}

#elif SPEC_0 == 4
// DFlash-2 sliding-window ring attention (`Q4_OP_DF2_ATTN_RING`) on M5+ Neural Accelerators (`matmul2d`), hd == 128.
// Shares every F16 K/V ring load across `ROW_TILE * min(8, gqa)` query rows in one threadgroup using `matmul2d(16, 32, 32)`.
// Uses Splash's lazy-raise reference (`HEAD = 4.0`, 2 barriers per step) and branchless conditional ring wrap (zero `% win` in loop).
// - SPEC_1 == 0: ROW_TILE = 2, SGS = 8 (256 threads, STEP_KV = 256, 2 KV-halves x 4 D-quarters -> merged once at end).
// - SPEC_1 == 1: ROW_TILE = 1, SGS = 8 (256 threads, STEP_KV = 256, 2x more TGs for 1-lane occupancy on 20-core M5 Pro).
// - SPEC_1 == 2: ROW_TILE = 2, SGS = 4 (128 threads, STEP_KV = 128, 4 D-quarters).
constexpr constant uint DF_HD = 128u;
constexpr constant uint DF_ROW_TILE = (SPEC_1 == 1u) ? 1u : 2u;
constexpr constant uint DF_SGS = (SPEC_1 == 2u) ? 4u : 8u;
constexpr constant uint DF_KV_HALVES = DF_SGS / 4u; // 1 (SGS=4) or 2 (SGS=8)
constexpr constant uint DF_MQ = 16u;
constexpr constant uint DF_KV_PER_SG = 32u;
constexpr constant uint DF_STEP_KV = DF_SGS * DF_KV_PER_SG; // 128 or 256
constexpr constant float DF_LOG2E = 1.44269504088896f;
constexpr constant float DF_HEAD = 4.0f;
constexpr constant float DF_MOST = 32768.0f;
constexpr constant float DF_NONE = -3.4e38f;

inline float df_row_sum(float v) { v += simd_shuffle_xor(v, 1u); return v + simd_shuffle_xor(v, 8u); }
inline float df_row_max(float v) { v = max(v, simd_shuffle_xor(v, 1u)); return max(v, simd_shuffle_xor(v, 8u)); }

kernel void main0(
    device const float4* q_in [[buffer(0)]],
    device const half4* k_ring [[buffer(1)]],
    device const half4* v_ring [[buffer(2)]],
    device const half4* noise [[buffer(3)]],
    device half4* out_f16 [[buffer(4)]],
    device const uint* frame [[buffer(5)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint nh = pc.a0, nkv = pc.a1, win = pc.a3, bs = pc.a4;
    const uint gqa = nh / nkv;
    const uint gqa_tiles = (gqa + 7u) >> 3u;
    const uint kh = tgid.x / gqa_tiles;
    const uint h_base = (tgid.x % gqa_tiles) * 8u;
    const uint row0 = tgid.y * DF_ROW_TILE;
    if (kh >= nkv || row0 >= bs) { return; }

    const bool noncausal = (pc.f0 != 0.0f);
    const uint ctx_len = frame[0];
    const uint base_lo = (ctx_len + row0 + 1u > win) ? (ctx_len + row0 + 1u - win) : 0u;
    const uint base_sl = base_lo % win; // single division outside loop; ctx_cnt < win guarantees base_sl + idx < 2*win
    const uint ctx_cnt = (ctx_len > base_lo) ? (ctx_len - base_lo) : 0u;
    const uint total_kv = ctx_cnt + bs;
    const float scale = rsqrt(float(DF_HD));
    const uint hd4 = DF_HD >> 2u; // 32
    const uint noise_stride4 = bs * nkv * hd4;
    device const half4* kn_all = noise;
    device const half4* vn_all = noise + noise_stride4;

    alignas(16) threadgroup half q_tg[DF_MQ * DF_HD];
    alignas(16) threadgroup half w_tg[DF_MQ * DF_STEP_KV];
    threadgroup float reference[DF_MQ];
    threadgroup float sums[DF_MQ];
    threadgroup float rescale[DF_MQ];
    threadgroup float reduced[DF_SGS * DF_MQ];
    threadgroup atomic_uint raised;

    // Stage Q[DF_MQ, 128] scaled by 1/sqrt(128) into threadgroup half4s.
    threadgroup half4* q_tg4 = reinterpret_cast<threadgroup half4*>(q_tg);
    for (uint e = tid; e < (DF_MQ * DF_HD) / 4u; e += DF_SGS * 32u) {
        const uint q_row = e / hd4;
        const uint d4 = e % hd4;
        const uint r = q_row >> 3u;
        const uint h_loc = q_row & 7u;
        const uint grow = row0 + r;
        const uint gh = h_base + h_loc;
        if (r < DF_ROW_TILE && grow < bs && gh < gqa) {
            const uint qh = kh * gqa + gh;
            q_tg4[e] = half4(q_in[(grow * nh + qh) * hd4 + d4] * scale);
        } else {
            q_tg4[e] = half4(0.0h);
        }
    }
    if (tid < DF_MQ) {
        reference[tid] = DF_NONE;
        sums[tid] = 0.0f;
        rescale[tid] = 1.0f;
    }
    if (tid == 0u) { atomic_store_explicit(&raised, ~0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint win_lo_r[DF_ROW_TILE];
    #pragma unroll
    for (uint r = 0u; r < DF_ROW_TILE; ++r) {
        const uint grow = row0 + r;
        win_lo_r[r] = (ctx_len + grow + 1u > win) ? (ctx_len + grow + 1u - win) : 0u;
    }
    const auto kv_visible = [&](uint r, uint idx) __attribute__((always_inline)) -> bool {
        const uint grow = row0 + r;
        if (grow >= bs || idx >= total_kv) { return false; }
        if (idx < ctx_cnt) { return (base_lo + idx) >= win_lo_r[r]; }
        return noncausal || ((idx - ctx_cnt) <= grow);
    };
    const auto k_row_ptr = [&](uint idx) __attribute__((always_inline)) -> device const half4* {
        if (idx < ctx_cnt) {
            uint sl = base_sl + idx;
            if (sl >= win) { sl -= win; }
            return k_ring + ulong(sl * nkv + kh) * hd4;
        }
        return kn_all + ulong((idx - ctx_cnt) * nkv + kh) * hd4;
    };
    const auto v_row_ptr = [&](uint idx) __attribute__((always_inline)) -> device const half4* {
        if (idx < ctx_cnt) {
            uint sl = base_sl + idx;
            if (sl >= win) { sl -= win; }
            return v_ring + ulong(sl * nkv + kh) * hd4;
        }
        return vn_all + ulong((idx - ctx_cnt) * nkv + kh) * hd4;
    };

    const uint x = lane_x(lane), y = lane_y(lane);
    const uint sg_d = sg & 3u;
    const uint sg_k = sg >> 2u; // 0 (or 0..1 when SGS=8)
    constexpr auto DF_SCORE = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto DF_OUT   = matmul2d_descriptor(16, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<DF_SCORE, execution_simdgroup> score_op;
    matmul2d<DF_OUT, execution_simdgroup> out_op;
    const auto q_tens = [&](uint d) { return tensor(q_tg + d, extents<int, 32, 16>(), array<int, 2>{1, int(DF_HD)}); };
    const auto w_tens = [&](uint off) { return tensor(w_tg + off, extents<int, 32, 16>(), array<int, 2>{1, int(DF_STEP_KV)}); };
    auto k_mat = score_op.template get_right_input_cooperative_tensor<half, half, float>();
    auto v_mat = out_op.template get_right_input_cooperative_tensor<half, half, float>();
    auto running = out_op.template get_destination_cooperative_tensor<decltype(w_tens(0u)), decltype(v_mat), float>();
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) { running[e] = 0.0f; }

    bool raise = true;
    for (uint step0 = 0u; step0 < total_kv;) {
        auto scores = score_op.template get_destination_cooperative_tensor<decltype(q_tens(0u)), decltype(k_mat), float>();
        #pragma unroll
        for (ushort e = 0; e < 16; ++e) { scores[e] = 0.0f; }

        device const half4* kp[4];
        bool kv_ok[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint idx = step0 + sg * 32u + y + 8u * j;
            kv_ok[j] = idx < total_kv;
            kp[j] = kv_ok[j] ? k_row_ptr(idx) : k_ring;
        }
        #pragma unroll
        for (uint d = 0u; d < DF_HD; d += 32u) {
            #pragma unroll
            for (uint t = 0u; t < 2u; ++t) {
                const uint d4 = (d + 16u * t + x) >> 2u;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const half4 kv = kv_ok[j] ? kp[j][d4] : half4(0.0h);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        k_mat[4u * (4u * t + j) + i] = kv[i];
                    }
                }
            }
            auto qt = q_tens(d);
            score_op.run(qt, k_mat, scores);
        }

        if (raise) {
            #pragma unroll
            for (uint r = 0u; r < DF_ROW_TILE; ++r) {
                float lmax = DF_NONE;
                #pragma unroll
                for (uint c = 0u; c < 2u; ++c) {
                    const uint base_idx = step0 + sg * 32u + 16u * c + x;
                    const uint e0 = 8u * c + 4u * r;
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        if (kv_visible(r, base_idx + i)) {
                            lmax = max(lmax, float(scores[e0 + i]) * DF_LOG2E);
                        }
                    }
                }
                const float top = df_row_max(lmax);
                if (x == 0u) { reduced[sg * DF_MQ + y + 8u * r] = top; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DF_ROW_TILE * 8u) {
                const float before = reference[tid];
                float now = before;
                if (((atomic_load_explicit(&raised, memory_order_relaxed) >> tid) & 1u) != 0u) {
                    float top = DF_NONE;
                    #pragma unroll
                    for (uint g = 0u; g < DF_SGS; ++g) { top = max(top, reduced[g * DF_MQ + tid]); }
                    if (top > -1e30f) { now = max(before, top - DF_HEAD); }
                }
                const float sc = (now == before) ? 1.0f : (before < -1e30f ? 0.0f : exp2(before - now));
                reference[tid] = now;
                rescale[tid] = sc;
                sums[tid] *= sc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { atomic_store_explicit(&raised, 0u, memory_order_relaxed); }
            #pragma unroll
            for (uint r = 0u; r < DF_ROW_TILE; ++r) {
                const float sc = rescale[y + 8u * r];
                #pragma unroll
                for (uint c = 0u; c < 2u; ++c) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) { running[8u * c + 4u * r + i] *= sc; }
                }
            }
        }

        #pragma unroll
        for (uint r = 0u; r < DF_ROW_TILE; ++r) {
            const uint q_row = y + 8u * r;
            const float ref = reference[q_row];
            float lsum = 0.0f;
            #pragma unroll
            for (uint c = 0u; c < 2u; ++c) {
                const uint base_idx = step0 + sg * 32u + 16u * c + x;
                const uint e0 = 8u * c + 4u * r;
                float4 w = float4(0.0f);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    if (kv_visible(r, base_idx + i)) {
                        w[i] = exp2(min(float(scores[e0 + i]) * DF_LOG2E - ref, 64.0f));
                    }
                }
                const half4 stored = half4(min(w, 65504.0f));
                *reinterpret_cast<threadgroup half4*>(w_tg + q_row * DF_STEP_KV + sg * 32u + 16u * c + x) = stored;
                const float4 pf = float4(stored);
                const float added = (pf.x + pf.y) + (pf.z + pf.w);
                lsum += added;
                if (!raise && added >= DF_MOST) {
                    atomic_fetch_or_explicit(&raised, 1u << q_row, memory_order_relaxed);
                }
            }
            const float rsum = df_row_sum(lsum);
            if (x == 0u) { reduced[sg * DF_MQ + q_row] = rsum; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!raise && atomic_load_explicit(&raised, memory_order_relaxed) != 0u) {
            raise = true;
            continue;
        }
        raise = false;
        if (tid < DF_ROW_TILE * 8u) {
            float sum = sums[tid];
            #pragma unroll
            for (uint g = 0u; g < DF_SGS; ++g) { sum += reduced[g * DF_MQ + tid]; }
            sums[tid] = sum;
        }

        // Each (sg_k, sg_d) simdgroup accumulates 128 KV tokens (4 chunks of 32) on its 32 output dims.
        const uint k_off = sg_k * 128u;
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            const uint chunk0 = step0 + k_off + b * 32u;
            if (chunk0 >= total_kv) { break; }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint idx = chunk0 + y + 8u * j;
                const bool ok = idx < total_kv;
                device const half4* vp = ok ? v_row_ptr(idx) : v_ring;
                #pragma unroll
                for (uint t = 0u; t < 2u; ++t) {
                    const half4 vv = ok ? vp[(sg_d * 32u + 16u * t + x) >> 2u] : half4(0.0h);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        v_mat[4u * (4u * (j / 2u) + 2u * t + j % 2u) + i] = vv[i];
                    }
                }
            }
            auto wt = w_tens(k_off + b * 32u);
            out_op.run(wt, v_mat, running);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        step0 += DF_STEP_KV;
    }

    // If DF_KV_HALVES == 2 (SGS=8), merge sg_k == 1 into sg_k == 0 via w_tg (reused as float4[4][16][8] = 8 KiB).
    if (DF_KV_HALVES == 2u) {
        threadgroup float* merge = reinterpret_cast<threadgroup float*>(w_tg);
        if (sg_k == 1u) {
            #pragma unroll
            for (uint r = 0u; r < DF_ROW_TILE; ++r) {
                #pragma unroll
                for (uint c = 0u; c < 2u; ++c) {
                    const uint e0 = 8u * c + 4u * r;
                    *reinterpret_cast<threadgroup float4*>(merge + (sg_d * DF_MQ + y + 8u * r) * 32u + 16u * c + x) =
                        float4(running[e0], running[e0 + 1u], running[e0 + 2u], running[e0 + 3u]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k != 0u) { return; }
        #pragma unroll
        for (uint r = 0u; r < DF_ROW_TILE; ++r) {
            #pragma unroll
            for (uint c = 0u; c < 2u; ++c) {
                const uint e0 = 8u * c + 4u * r;
                const float4 add = *reinterpret_cast<threadgroup const float4*>(merge + (sg_d * DF_MQ + y + 8u * r) * 32u + 16u * c + x);
                running[e0]      += add.x;
                running[e0 + 1u] += add.y;
                running[e0 + 2u] += add.z;
                running[e0 + 3u] += add.w;
            }
        }
    }

    // Normalize by 1 / sums and store F16 output.
    #pragma unroll
    for (uint r = 0u; r < DF_ROW_TILE; ++r) {
        const uint q_row = y + 8u * r;
        const uint grow = row0 + r;
        const uint gh = h_base + y;
        if (grow >= bs || gh >= gqa) { continue; }
        const float sum = sums[q_row];
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        const uint qh = kh * gqa + gh;
        #pragma unroll
        for (uint c = 0u; c < 2u; ++c) {
            const uint e0 = 8u * c + 4u * r;
            const float4 o = float4(running[e0], running[e0 + 1u], running[e0 + 2u], running[e0 + 3u]) * inv;
            const uint d = sg_d * 32u + 16u * c + x;
            out_f16[(grow * nh + qh) * hd4 + (d >> 2u)] = half4(o);
        }
    }
}

#elif SPEC_0 == 8
// M5+ Apple10 INT8 Block Indexer Encoder (adapted from Splash 1.9.2 shared/block_indexer.metal, Apache-2.0).
// Quantizes pooled block keys [0..blocks) into codes[0..blocks) and queries [0..q_cnt*4) into
// codes[k_pad..k_pad+q_cnt*4), padding the tail of both by 32/16 zero rows for branchless matmul2d loads.
// Buffer 0: queries [N, 4, 128] half4; Buffer 1: pool [layers, max_pool, 128] half4;
// Buffer 2: codes [(k_pad + q_pad), 128] int8_t; Buffer 3: scales [k_pad + q_pad] float; Buffer 4: fr.
kernel void main0(
    device const half4* queries [[buffer(0)]],
    device const half4* pool [[buffer(1)]],
    device char4* codes [[buffer(2)]],
    device float* scales [[buffer(3)]],
    device const uint* fr [[buffer(4)]],
    constant Pc& pc [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint pos0 = fr[0];
    const uint blocks = min((pos0 + pc.q_cnt) >> 2u, pc.max_pool);
    if (blocks <= pc.top_blk) { return; }
    const uint k_pad = (pc.max_pool + 31u) & ~31u;
    const uint q_rows = pc.q_cnt * IDX_HEADS;
    const uint q_pad = ((pc.q_cnt + 15u) & ~15u) * IDX_HEADS;
    const uint at = tgid.x * 8u + sg;
    const uint k_end = (blocks + 31u) & ~31u;
    if (at < k_end) {
        if (at < blocks) {
            const float4 x = float4(pool[(ulong(pc.layer) * pc.max_pool + at) * (IDX_HD / 4u) + lane]);
            const float4 a = abs(x);
            const float amax = simd_max(max(max(a.x, a.y), max(a.z, a.w)));
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            codes[ulong(at) * (IDX_HD / 4u) + lane] = char4(clamp(int4(rint(x * inv)), -127, 127));
            if (lane == 0u) { scales[at] = amax * (1.0f / 127.0f); }
        } else {
            codes[ulong(at) * (IDX_HD / 4u) + lane] = char4(0);
            if (lane == 0u) { scales[at] = 0.0f; }
        }
        return;
    }
    const uint qi = at - k_end;
    if (qi >= q_pad) { return; }
    const uint dst = k_pad + qi;
    if (qi < q_rows) {
        const float4 x = float4(queries[ulong(qi) * (IDX_HD / 4u) + lane]);
        const float4 a = abs(x);
        const float amax = simd_max(max(max(a.x, a.y), max(a.z, a.w)));
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        codes[ulong(dst) * (IDX_HD / 4u) + lane] = char4(clamp(int4(rint(x * inv)), -127, 127));
        if (lane == 0u) { scales[dst] = amax * (1.0f / 127.0f); }
    } else {
        codes[ulong(dst) * (IDX_HD / 4u) + lane] = char4(0);
        if (lane == 0u) { scales[dst] = 0.0f; }
    }
}

#elif SPEC_0 == 9
// M5+ Apple10 INT8xINT8->INT32 Block Indexer Score (adapted from Splash 1.9.2 shared/block_indexer.metal, Apache-2.0).
// 8 SGs (256 threads): 4 along Q (64 tokens/TG, 16/SG) x 2 along K (64 blocks/step, 32/SG).
// Loads 32 block keys ONCE into registers (`matmul2d(16, 32, 128)`), multiplies all 4 indexer heads against them!
// Buffer 0: codes; Buffer 1: scales; Buffer 2: scores [q_cnt, stride] half; Buffer 4: fr.
kernel void main0(
    device int8_t* codes [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device half* scores [[buffer(2)]],
    device const uint* fr [[buffer(4)]],
    constant Pc& pc [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]]
) {
    constexpr uint R = 16u, N = 32u, D = IDX_HD;
    constexpr auto DESC = matmul2d_descriptor(int(R), int(N), int(D), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<DESC, execution_simdgroup> op;

    const uint row0 = (tgid.x * 4u + (sg & 3u)) * R;
    if (row0 >= pc.q_cnt) { return; }
    const uint pos0 = fr[0];
    const uint blocks = min((pos0 + pc.q_off + min(row0 + R, pc.q_cnt)) >> 2u, pc.max_pool);
    if (blocks <= pc.top_blk) { return; }

    const uint k_pad = (pc.max_pool + 31u) & ~31u;
    const uint head0 = k_pad + (pc.q_off + row0) * IDX_HEADS;
    const uint x = lane_x(lane), y = lane_y(lane);
    const uint stride = (pc.max_pool + 1u) / 2u * 2u;

    float4 q_sc[2];
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        q_sc[r] = *reinterpret_cast<device const float4*>(scales + head0 + (y + 8u * r) * IDX_HEADS) * pc.scale;
    }

    const uint steps = (blocks + 2u * N - 1u) / (2u * N);
    const uint first = tgid.y * steps / grid.y;
    const uint last = (tgid.y + 1u) * steps / grid.y;
    const uint sg_k = sg >> 2u;
    for (uint step = first; step < last; ++step) {
        const uint b0 = (step * 2u + sg_k) * N;
        if (b0 >= blocks) { break; }
        auto keys = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        keys.load(tensor(codes + ulong(b0) * D, extents<int, int(D), int(N)>(), array<int, 2>{1, int(D)}));
        float4 sums[2][2] = {{float4(0.0f), float4(0.0f)}, {float4(0.0f), float4(0.0f)}};
        #pragma unroll
        for (uint h = 0u; h < IDX_HEADS; ++h) {
            auto q_t = tensor(codes + ulong(head0 + h) * D, extents<int, int(D), int(R)>(), array<int, 2>{1, int(IDX_HEADS * D)});
            auto dots = op.template get_destination_cooperative_tensor<decltype(q_t), decltype(keys), int32_t>();
            op.run(q_t, keys, dots);
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    const uint i = 8u * j + 4u * r;
                    sums[r][j] = fma(max(float4(dots[i], dots[i + 1u], dots[i + 2u], dots[i + 3u]), 0.0f), q_sc[r][h], sums[r][j]);
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const uint row = row0 + y + 8u * r;
            if (row >= pc.q_cnt) { continue; }
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                const uint b = b0 + x + 16u * j;
                if (b + 4u <= stride) {
                    const float4 ks = *reinterpret_cast<device const float4*>(scales + b);
                    *reinterpret_cast<device half4*>(scores + ulong(row) * stride + b) = half4(clamp(sums[r][j] * ks, 0.0f, 65504.0f));
                } else if (b < stride) {
                    const float4 ks = *reinterpret_cast<device const float4*>(scales + b);
                    const float4 v = clamp(sums[r][j] * ks, 0.0f, 65504.0f);
                    for (uint i = 0u; i < 4u && (b + i) < stride; ++i) {
                        scores[ulong(row) * stride + b + i] = half(v[i]);
                    }
                }
            }
        }
    }
}

#elif SPEC_0 == 10
// M5+ Apple10 1-Scale Blocked INT8 KV Repacker (from 8-scale KV_Q8 -> Splash-style 4-token blocked 1-scale INT8 K +
// pre-biased UINT8 V + float4 scales inside dead `i_big0` scratch, 0 B extra VRAM!).
// Adapted from Splash 1.9.2 runtime/metal/kernels/common/sparse_chunk_tile.h (Apache-2.0).
// Buffer 0: kv1 (output in i_big0); Buffer 2: kv_cache (input 8-scale KV_Q8); Buffer 4: fr; Buffer 30: PcQ4QsaFaSparse.
// Grid: [n_blks, n_kv, 2] (z=0: keys, z=1: values), 128 threads (4 SGs = 4 tokens/block).
kernel void main0(
    device uchar* kv1 [[buffer(0)]],
    device const uchar* kv [[buffer(2)]],
    device const uint* fr [[buffer(4)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint total_toks = min(fr[0] + pc.n_tokens, pc.ctx);
    const uint n_blks = (total_toks + 3u) >> 2u;
    const uint b = tgid.x;
    const uint kvh = tgid.y;
    const uint is_v = tgid.z;
    if (b >= n_blks || kvh >= pc.n_kv) { return; }

    // Stage [256 dims][4 tokens] in 1 KiB TG SRAM so the final store is 100% coalesced uint2 writes!
    alignas(16) threadgroup uchar sh_blk[256][4];

    const uint tok = b * 4u + sg;
    const ulong slot = 2u * pc.n_kv * ROW;
    const uint sb = lane >> 2u;          // 0..7 (32-dim scale block)
    const uint off = (lane & 3u) * 8u;   // 0, 8, 16, 24 within the 32-dim block

    float tok_sc = 0.0f;
    uchar4 q0 = (is_v != 0u) ? uchar4(0x80u) : uchar4(0u);
    uchar4 q1 = q0;
    if (tok < total_toks) {
        device const uchar* row = kv + ulong(pc.layer) * pc.ctx * slot + ulong(tok) * slot + ulong(is_v * pc.n_kv + kvh) * ROW;
#if SPEC_1 == 2
        const uint sc_b = uint(row[lane >> 1u]);
        const uint has_nan = simd_or(uint(sc_b == 0x7Fu));
        const float scaled = float(as_type<half>(ushort((sc_b & 0x7Fu) << 7u))) * 0x1p22f;
        const uint w = *reinterpret_cast<device const uint*>(row + 16u + lane * 4u);
        const ushort4 n0 = ushort4(ushort(w)) >> ushort4(0u, 4u, 8u, 12u);
        const ushort4 n1 = ushort4(ushort(w >> 16u)) >> ushort4(0u, 4u, 8u, 12u);
        const ushort4 h0 = ((n0 & ushort4(7u)) << 9u) | ((n0 & ushort4(8u)) << 12u);
        const ushort4 h1 = ((n1 & ushort4(7u)) << 9u) | ((n1 & ushort4(8u)) << 12u);
        const float4 x0 = (sc_b == 0x7Fu) ? as_type<float4>(uint4(0x7FC00000u)) : (float4(as_type<half4>(h0)) * scaled);
        const float4 x1 = (sc_b == 0x7Fu) ? as_type<float4>(uint4(0x7FC00000u)) : (float4(as_type<half4>(h1)) * scaled);
#else
        const float sc = float(reinterpret_cast<device const half*>(row)[sb]);
        const float4 x0 = float4(*reinterpret_cast<device const char4*>(row + 16u + sb * 32u + off)) * sc;
        const float4 x1 = float4(*reinterpret_cast<device const char4*>(row + 16u + sb * 32u + off + 4u)) * sc;
#endif
        const float4 a0 = abs(x0), a1 = abs(x1);
        const float amax = simd_max(max(max(max(a0.x, a0.y), max(a0.z, a0.w)), max(max(a1.x, a1.y), max(a1.z, a1.w))));
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#if SPEC_1 == 2
        tok_sc = (has_nan != 0u) ? as_type<float>(0x7FC00000u) : (amax * (1.0f / 127.0f));
#else
        tok_sc = amax * (1.0f / 127.0f);
#endif
        char4 c0 = char4(clamp(int4(rint(x0 * inv)), -127, 127));
        char4 c1 = char4(clamp(int4(rint(x1 * inv)), -127, 127));
        q0 = as_type<uchar4>(c0) ^ ((is_v != 0u) ? uchar4(0x80u) : uchar4(0u));
        q1 = as_type<uchar4>(c1) ^ ((is_v != 0u) ? uchar4(0x80u) : uchar4(0u));
    }
    // Pack each 32-dim run in NAX lane order [yy = d32 & 7][ki = d32 >> 3][tok = 0..3] so uint4[run*8 + y]
    // directly supplies (dim = run*32 + y + 8*ki, tok = 0..3) for BOTH QK and PV with zero shuffle!
    const uint d0 = sb * 32u + off;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint d_a = off + i;
        const uint d_b = off + 4u + i;
        sh_blk[sb * 32u + (d_a & 7u) * 4u + (d_a >> 3u)][sg] = q0[i];
        sh_blk[sb * 32u + (d_b & 7u) * 4u + (d_b >> 3u)][sg] = q1[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced write of 1024 B (128 threads x 8 B = 1024 B)
    const ulong blk_idx = ulong(is_v) * ulong(pc.n_kv) * n_blks + ulong(kvh) * n_blks + b;
    reinterpret_cast<device uint2*>(kv1 + blk_idx * 1024u)[tid] = reinterpret_cast<threadgroup const uint2*>(sh_blk)[tid];
    if (lane == 0u) {
        const ulong sc_base = ulong(2u * pc.n_kv) * n_blks * 1024u + (ulong(kvh) * n_blks + b) * 32u + ulong(is_v) * 16u;
        reinterpret_cast<device float*>(kv1 + sc_base)[sg] = tok_sc;
    }
}

#elif SPEC_0 == 11
// M5+ Apple10 Pure INT8 QK + UINT8 PV 1-Scale Blocked QSA Attention (`DENSE = SPEC_2 != 0`).
// Adapted from Splash 1.9.2 runtime/metal/kernels/common/sparse_chunk_tile.h (Apache-2.0):
// - Stages M=32 FP16 queries once into 8 KiB TG SRAM as int8_t + float scale (zero device reads in inner loop!).
// - QK: matmul2d(32, 16, 32, transB=false) <int8_t, int8_t, int32_t> across all 256 dims (1 uint4 load/run, 0 dequant!).
// - Softmax: no-replay Splash per-step scaling absorbing v_sc into uint8_t weights [0..255].
// - PV: matmul2d(32, 32, 64, transB=true) <uint8_t, uint8_t, int32_t> on pre-biased uint8_t V (0 dequant, 0 XOR!).
// Buffer 0: kv1 (repacked 1-scale KV in i_big0); Buffer 1: gates; Buffer 3: out_f16; Buffer 4: fr;
// Buffer 5: union_blks; Buffer 6: staged_f16 (from SPEC_0=0 or qwen4_pf_ops_nax).
constexpr constant float LOG2E11 = 1.44269504088896f;
constexpr constant float NONE11 = -0x1p100f;
constexpr constant float MIN_VSC11 = 1e-18f;

struct Scratch11 {
    alignas(16) int8_t q_i8[M * HD];        // 8,192 B (TG-resident INT8 queries!)
    alignas(16) uchar weights[M * TOKENS];  // 4,096 B (uint8_t attention weights!)
    uint v_blk[ENTRIES];                    //   128 B (held block id or 0xFFFFFFFFu)
    float q_sc[M];                          //   128 B (query scale * LOG2E)
    float heights[SGS * M];                 // 1,024 B
    float2 added[SGS * M];                  // 2,048 B -> Total 15,616 B (2 TGs/core!)
};

inline float row_max11(float v) { v = max(v, simd_shuffle_xor(v, 1u)); return max(v, simd_shuffle_xor(v, 8u)); }
inline float2 row_sum11(float2 v) { v += simd_shuffle_xor(v, 1u); return v + simd_shuffle_xor(v, 8u); }

kernel void main0(
    device const uchar* kv1 [[buffer(0)]],
    device const float4* gates [[buffer(1)]],
    device half4* out [[buffer(3)]],
    device const uint* fr [[buffer(4)]],
    device const uint* lists [[buffer(5)]],
    device const half* staged [[buffer(6)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]]
) {
    threadgroup Scratch11 scratch;
    // Supports both 2D (n_grp, n_kv, 1) and kvh-major 1D (n_kv * n_grp, 1, 1) grids!
    const uint n_grp = (pc.n_tokens + 3u) >> 2u;
    const uint kvh = (grid.y == 1u && pc.n_kv > 1u) ? (tgid.x / n_grp) : tgid.y;
    const uint g_idx = (grid.y == 1u && pc.n_kv > 1u) ? (tgid.x % n_grp) : tgid.x;
    if (kvh >= pc.n_kv || g_idx >= n_grp) { return; }

    const uint pos0 = fr[0];
    const uint first_tok = g_idx * 4u;
    const uint rows = min(4u, pc.n_tokens - first_tok);
    const uint at_pos = pos0 + first_tok;
    const uint x = lane_x(lane), y = lane_y(lane), own = x >> 2u;

    // 1. Quantize M=32 staged FP16 queries -> TG-resident q_i8[32][256] + q_sc[32] (4 rows per SG, 1 pass!).
    device const half4* stg4 = reinterpret_cast<device const half4*>(staged + ulong(g_idx * pc.n_kv + kvh) * (M * HD));
    #pragma unroll
    for (uint q = sg; q < M; q += SGS) {
        const float4 v0 = float4(stg4[q * 64u + lane]);
        const float4 v1 = float4(stg4[q * 64u + 32u + lane]);
        const float4 a0 = abs(v0), a1 = abs(v1);
        const float amax = simd_max(max(max(max(a0.x, a0.y), max(a0.z, a0.w)), max(max(a1.x, a1.y), max(a1.z, a1.w))));
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        reinterpret_cast<threadgroup char4*>(scratch.q_i8 + q * HD)[lane]       = char4(clamp(int4(rint(v0 * inv)), -127, 127));
        reinterpret_cast<threadgroup char4*>(scratch.q_i8 + q * HD)[32u + lane] = char4(clamp(int4(rint(v1 * inv)), -127, 127));
        if (lane == 0u) { scratch.q_sc[q] = amax * (LOG2E11 / 127.0f); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint* list = lists + ulong(g_idx) * LIST_STRIDE;
    const uint end = at_pos + rows;
    const uint listed = DENSE ? 0u : min(list[0], LIST_STRIDE - 1u);
    const uint tail = DENSE ? 0u : (at_pos + 1u) >> 2u;
    const uint total = listed + (end > tail * 4u ? (end - tail * 4u + 3u) / 4u : 0u);

    const uint total_toks = min(pos0 + pc.n_tokens, pc.ctx);
    const uint n_blks = (total_toks + 3u) >> 2u;
    device const uchar* k_blks = kv1 + ulong(kvh) * n_blks * 1024u;
    device const uchar* v_blks = kv1 + ulong(pc.n_kv + kvh) * n_blks * 1024u;
    device const float4* kv_sc = reinterpret_cast<device const float4*>(kv1 + ulong(2u * pc.n_kv) * n_blks * 1024u + ulong(kvh) * n_blks * 32u);

    constexpr auto QK_DESC = matmul2d_descriptor(int(M), 16, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto PV_DESC = matmul2d_descriptor(int(M), 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<QK_DESC, execution_simdgroup> qk;
    matmul2d<PV_DESC, execution_simdgroup> pv;
    const auto q_slice = [&](uint d) __attribute__((always_inline)) {
        return tensor(scratch.q_i8 + d, extents<int, 32, int(M)>(), array<int, 2>{1, int(HD)});
    };
    const auto w_slice = [&](uint t) __attribute__((always_inline)) {
        return tensor(scratch.weights + t, extents<int, 64, int(M)>(), array<int, 2>{1, int(TOKENS)});
    };
    auto k_mat = qk.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto v_mat = pv.template get_right_input_cooperative_tensor<uint8_t, uint8_t, int32_t>();

    float qsc_r[4];
    float ref[4], tot[4];
    float4 running[4][2];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        qsc_r[r] = scratch.q_sc[y + 8u * r];
        ref[r] = NONE11;
        tot[r] = 0.0f;
        running[r][0] = float4(0.0f);
        running[r][1] = float4(0.0f);
    }

    for (uint first = 0u; first < total; first += ENTRIES) {
        const uint e_idx = first + sg * 4u + own;
        uint blk_id = 0xFFFFFFFFu;
        uint entry_seen = 0u;
        uint4 tok_pos = uint4(0xFFFFFFFFu);
        bool is_tail = false;
        if (e_idx < total) {
            const uint entry = (e_idx < listed) ? list[1u + e_idx] : ((tail + e_idx - listed) << 4u);
            const uint b = entry >> 4u;
            if (b < n_blks) {
                blk_id = b;
                entry_seen = entry & 0xFu;
                tok_pos = b * 4u + uint4(0u, 1u, 2u, 3u);
                is_tail = (e_idx >= listed);
            }
        }

        // QK: 8 runs of 32 dims -> int32_t scores[16] with 1 uint4 load/run and ZERO dequant!
        auto scores = qk.template get_destination_cooperative_tensor<decltype(q_slice(0u)), decltype(k_mat), int32_t>();
        #pragma unroll
        for (ushort e = 0; e < 16; ++e) { scores[e] = 0; }
        device const uint4* kb = (blk_id != 0xFFFFFFFFu) ? reinterpret_cast<device const uint4*>(k_blks + ulong(blk_id) * 1024u) : nullptr;
        #pragma clang loop unroll(disable)
        for (uint run = 0u; run < 8u; ++run) {
            const uint4 words = kb ? kb[run * 8u + y] : uint4(0u);
            #pragma unroll
            for (uint ki = 0u; ki < 4u; ++ki) {
                const char4 c = as_type<char4>(words[ki]);
                k_mat[4u * ki + 0u] = c.x;
                k_mat[4u * ki + 1u] = c.y;
                k_mat[4u * ki + 2u] = c.z;
                k_mat[4u * ki + 3u] = c.w;
            }
            auto qs = q_slice(run * 32u);
            qk.run(qs, k_mat, scores);
        }

        // Per-step Splash softmax with v_sc absorbed into uint8_t weights (NO step replay!).
        const float4 k_sc = (blk_id != 0xFFFFFFFFu) ? kv_sc[ulong(blk_id) * 2u] : float4(0.0f);
        const float4 v_sc = (blk_id != 0xFFFFFFFFu) ? kv_sc[ulong(blk_id) * 2u + 1u] : float4(0.0f);
        const float4 counted = max(v_sc, float4(MIN_VSC11));
        const float4 lift = log2(counted);
        const float4 inv_v = 1.0f / counted;

        float4 h[4];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint p = at_pos + r;
            bool4 vis;
            if (blk_id == 0xFFFFFFFFu || r >= rows) {
                vis = bool4(false);
            } else if (!is_tail) {
                vis = bool4((entry_seen >> r) & 1u) && (tok_pos < total_toks);
            } else {
                vis = (tok_pos <= p) && (DENSE ? bool4(true) : (tok_pos >= (((p + 1u) >> 2u) * 4u)));
            }
            const float4 raw = float4(scores[4u * r], scores[4u * r + 1u], scores[4u * r + 2u], scores[4u * r + 3u]);
            h[r] = select(float4(NONE11), fma(raw, k_sc * qsc_r[r], lift), vis);
            const float most = row_max11(max(max(h[r].x, h[r].y), max(h[r].z, h[r].w)));
            if (x == 0u) { scratch.heights[sg * M + y + 8u * r] = most; }
        }
        if (y == 0u) { scratch.v_blk[sg * 4u + own] = blk_id; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float top[4];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint row = y + 8u * r;
            float t_max = NONE11;
            #pragma unroll
            for (uint g = 0u; g < SGS; ++g) { t_max = max(t_max, scratch.heights[g * M + row]); }
            top[r] = t_max;
            const float4 w = select(255.0f * fast::exp2(h[r] - t_max), float4(0.0f), h[r] <= -1e30f);
            const float4 code = rint(w);
            *reinterpret_cast<threadgroup uchar4*>(scratch.weights + row * TOKENS + (sg * 4u + own) * 4u) = uchar4(code);
            const float2 sum = row_sum11(float2(dot(w, inv_v), dot(code, float4(1.0f))));
            if (x == 0u) { scratch.added[sg * M + row] = sum; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // PV: 2 stages of 64 tokens -> matmul2d(32, 32, 64, transB=true) <uint8_t, uint8_t, int32_t>!
        auto pv_sums = pv.template get_destination_cooperative_tensor<decltype(w_slice(0u)), decltype(v_mat), int32_t>();
        #pragma unroll
        for (ushort e = 0; e < 32; ++e) { pv_sums[e] = 0; }
        #pragma clang loop unroll(disable)
        for (uint stage = 0u; stage < 2u; ++stage) {
            if (first + stage * 16u >= total) { break; }
            #pragma unroll
            for (uint t = 0u; t < 4u; ++t) {
                const uint vb_id = scratch.v_blk[stage * 16u + 4u * t + own];
                const uint4 words = (vb_id != 0xFFFFFFFFu)
                    ? reinterpret_cast<device const uint4*>(v_blks + ulong(vb_id) * 1024u)[sg * 8u + y]
                    : uint4(0u);
                #pragma unroll
                for (uint ki = 0u; ki < 4u; ++ki) {
                    const uchar4 u = as_type<uchar4>(words[ki]);
                    v_mat[16u * t + 4u * ki + 0u] = u.x;
                    v_mat[16u * t + 4u * ki + 1u] = u.y;
                    v_mat[16u * t + 4u * ki + 2u] = u.z;
                    v_mat[16u * t + 4u * ki + 3u] = u.w;
                }
            }
            auto ws = w_slice(stage * 64u);
            pv.run(ws, v_mat, pv_sums);
        }

        // Merge step into FP32 running accumulators (subtracting 128 * sum_code bias once per step!).
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint row = y + 8u * r;
            float2 sum = float2(0.0f);
            #pragma unroll
            for (uint g = 0u; g < SGS; ++g) { sum += scratch.added[g * M + row]; }
            const float next = max(ref[r], top[r]);
            if (next <= -1e30f) { continue; }
            const float keep = (ref[r] <= -1e30f) ? 0.0f : fast::exp2(ref[r] - next);
            const float add  = (top[r] <= -1e30f) ? 0.0f : fast::exp2(top[r] - next);
            ref[r] = next;
            tot[r] = tot[r] * keep + sum.x * add;
            const int raised = 128 * int(sum.y);
            #pragma unroll
            for (uint t = 0u; t < 2u; ++t) {
                const uint e = 16u * (r >> 1u) + 8u * t + 4u * (r & 1u);
                const int4 raw(pv_sums[e], pv_sums[e + 1u], pv_sums[e + 2u], pv_sums[e + 3u]);
                running[r][t] = fma(running[r][t], keep, float4(raw - raised) * add);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write gated FP16 output!
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        if (r >= rows) { continue; }
        const float inv_tot = (tot[r] > 0.0f) ? (1.0f / tot[r]) : 0.0f;
        #pragma unroll
        for (uint t = 0u; t < 2u; ++t) {
            const uint d = sg * 32u + 16u * t + x;
            const ulong to = (ulong(first_tok + r) * pc.n_head + kvh * HEADS + y) * (HD / 4u) + (d >> 2u);
            const float4 o = running[r][t] * inv_tot;
            out[to] = half4(clamp(o / (1.0f + exp(-gates[to])), -65504.0f, 65504.0f));
        }
    }
}

#else
// Per lane, column or input | row << 8 of each element.
// SPEC_1 == 0: FP16 SCORE (k:16, s:16), OUTPUT (v:32, o:32), INDEX (p:32, n:64).
// SPEC_1 == 1: INT8 SCORE (k:16, s:16), OUTPUT (w:32, v:32, o:32), MOE32 (a:32, b:32, d:32) -> 224 u32s/lane.
kernel void main0(device uint* out [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
#if SPEC_1 == 0
    matmul2d<SCORE, execution_simdgroup> score;
    matmul2d<OUTPUT, execution_simdgroup> output;
    auto q = score.template get_left_input_cooperative_tensor<half, half, float>();
    auto k = score.template get_right_input_cooperative_tensor<half, half, float>();
    auto s = score.template get_destination_cooperative_tensor<decltype(q), decltype(k), float>();
    auto w = output.template get_left_input_cooperative_tensor<half, half, float>();
    auto v = output.template get_right_input_cooperative_tensor<half, half, float>();
    auto o = output.template get_destination_cooperative_tensor<decltype(w), decltype(v), float>();
    matmul2d<INDEX, execution_simdgroup> index;
    auto r = index.template get_left_input_cooperative_tensor<half, half, float>();
    auto p = index.template get_right_input_cooperative_tensor<half, half, float>();
    auto n = index.template get_destination_cooperative_tensor<decltype(r), decltype(p), float>();
    out += lane * 192u;
    #pragma unroll
    for (ushort e = 0; e < 192; ++e) { out[e] = 0xFFFFFFFFu; }
#define REPORT(from, count, t) \
    _Pragma("unroll") for (ushort e = 0; e < count; ++e) { \
        if (e < t.get_capacity()) { const auto at = t.get_multidimensional_index(e); out[from + e] = uint(at[0]) | (uint(at[1]) << 8u); } \
    }
    REPORT(0, 16, k)
    REPORT(16, 16, s)
    REPORT(32, 32, v)
    REPORT(64, 32, o)
    REPORT(96, 32, p)
    REPORT(128, 64, n)
#undef REPORT
#elif SPEC_1 == 1
    constexpr auto SCORE_I8 = matmul2d_descriptor(int(M), 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto OUTPUT_I8 = matmul2d_descriptor(int(M), 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto MOE32_I8 = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<SCORE_I8, execution_simdgroup> score;
    matmul2d<OUTPUT_I8, execution_simdgroup> output;
    matmul2d<MOE32_I8, execution_simdgroup> moe32;
    auto q = score.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto k = score.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto s = score.template get_destination_cooperative_tensor<decltype(q), decltype(k), int32_t>();
    auto w = output.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto v = output.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto o = output.template get_destination_cooperative_tensor<decltype(w), decltype(v), int32_t>();
    auto a = moe32.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto b = moe32.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto d = moe32.template get_destination_cooperative_tensor<decltype(a), decltype(b), int32_t>();
    out += lane * 224u;
    #pragma unroll
    for (ushort e = 0; e < 224; ++e) { out[e] = 0xFFFFFFFFu; }
#define REPORT(from, count, t) \
    _Pragma("unroll") for (ushort e = 0; e < count; ++e) { \
        if (e < t.get_capacity()) { const auto at = t.get_multidimensional_index(e); out[from + e] = uint(at[0]) | (uint(at[1]) << 8u); } \
    }
    REPORT(0, 16, k)
    REPORT(16, 16, s)
    REPORT(32, 32, w)
    REPORT(64, 32, v)
    REPORT(96, 32, o)
    REPORT(128, 32, a)
    REPORT(160, 32, b)
    REPORT(192, 32, d)
#undef REPORT
#else
    // SPEC_1 == 2: QK_I8 (32,16,32, transB=false) <i8,i8,i32> & PV_U8 (32,32,64, transB=true) <u8,u8,i32>
    constexpr auto QK_I8 = matmul2d_descriptor(32, 16, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto PV_U8 = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<QK_I8, execution_simdgroup> qk;
    matmul2d<PV_U8, execution_simdgroup> pv;
    auto q = qk.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto k = qk.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto s = qk.template get_destination_cooperative_tensor<decltype(q), decltype(k), int32_t>();
    auto w = pv.template get_left_input_cooperative_tensor<uint8_t, uint8_t, int32_t>();
    auto v = pv.template get_right_input_cooperative_tensor<uint8_t, uint8_t, int32_t>();
    auto o = pv.template get_destination_cooperative_tensor<decltype(w), decltype(v), int32_t>();
    out += lane * 224u;
    #pragma unroll
    for (ushort e = 0; e < 224; ++e) { out[e] = 0xFFFFFFFFu; }
#define REPORT(from, count, t) \
    _Pragma("unroll") for (ushort e = 0; e < count; ++e) { \
        if (e < t.get_capacity()) { const auto at = t.get_multidimensional_index(e); out[from + e] = uint(at[0]) | (uint(at[1]) << 8u); } \
    }
    REPORT(0, 16, k)
    REPORT(16, 16, s)
    REPORT(32, 64, v)
    REPORT(96, 32, o)
#undef REPORT
#endif
}
#endif
