// Metal kernels for the GPU side of Muse Glimmer 1.5's Apple Neural Engine (ANE) FFN split.
// Hadamard rotation (R = diag(sign) H / sqrt(n)), tiled int8 IOSurface packing, q4ku weight
// dequantization + rotation into double-buffered weight IOSurfaces, and finite-checked partial
// join into FP32 FFN output. Adapted from Splash 1.9.3 (Apache-2.0; see NOTICE).
#include <metal_stdlib>
using namespace metal;

#ifndef ANE_OP
#define ANE_OP 0
#endif
#ifndef ANE_ROT_K
#define ANE_ROT_K 1
#endif

constexpr constant uint ANE_ROT_UNIT = 128u;
constexpr constant uint ANE_INTER_BLOCK = 512u;
constexpr constant uint ANE_WEIGHT_ROWS = 8u;
constexpr constant uint ANE_TILE = 32u;
constexpr constant uint ANE_TILE_ROWS = 8u;
constexpr constant float ANE_INT8_PEAK = 127.0f;
constexpr constant float ANE_INT8_UNIT = 128.0f;
constexpr constant float ANE_PEAK_FLOOR = 0x1p-14f;

struct AneParams {
    uint u0, u1, u2, u3, u4, u5, u6, u7;
};

inline float4 ane_hadamard4(float4 v) {
    float2 a = float2(v.x + v.y, v.x - v.y);
    float2 b = float2(v.z + v.w, v.z - v.w);
    return float4(a + b, a - b);
}

template <class T>
inline T ane_hadamard32(T v, uint lane) {
    #pragma unroll
    for (ushort s = 1u; s < 32u; s <<= 1u) {
        T peer = simd_shuffle_xor(v, s);
        v = (lane & s) ? (peer - v) : (v + peer);
    }
    return v;
}

template <uint K>
inline void ane_rotate_block(thread float (&val)[K][4], uint lane, device const float *sign) {
    #pragma unroll
    for (uint k = 0u; k < K; ++k) {
        float4 b = ane_hadamard32(ane_hadamard4(float4(val[k][0], val[k][1], val[k][2], val[k][3])), lane);
        val[k][0] = b.x; val[k][1] = b.y; val[k][2] = b.z; val[k][3] = b.w;
    }
    for (uint hs = 1u; hs < K; hs <<= 1u) {
        for (uint k = 0u; k < K; ++k) {
            if ((k & hs) == 0u) {
                #pragma unroll
                for (uint e = 0u; e < 4u; ++e) {
                    float a = val[k][e], b = val[k + hs][e];
                    val[k][e] = a + b;
                    val[k + hs][e] = a - b;
                }
            }
        }
    }
    float norm = rsqrt(float(K * ANE_ROT_UNIT));
    #pragma unroll
    for (uint k = 0u; k < K; ++k) {
        float4 sg = *reinterpret_cast<device const float4 *>(sign + k * ANE_ROT_UNIT + lane * 4u);
        val[k][0] *= sg.x * norm;
        val[k][1] *= sg.y * norm;
        val[k][2] *= sg.z * norm;
        val[k][3] *= sg.w * norm;
    }
}

inline float4 ane_q4ku_load4(device const uchar *w_all, uint k_total, uint m_total, uint row, uint input) {
    uint nb = k_total >> 8u;
    uint groups32 = k_total >> 5u;
    uint tile_m = row >> 6u;
    uint in_tile = row & 63u;
    ulong meta_off = (ulong(m_total) * ulong(k_total)) >> 1u;
    device const half2 *meta = reinterpret_cast<device const half2 *>(w_all + meta_off);
    half2 sz = meta[(ulong(tile_m) * ulong(nb) + ulong(input >> 8u)) * 64u + ulong(in_tile)];
    ulong g32 = ulong(input >> 5u);
    device const uchar *out16 = w_all + ((ulong(tile_m) * ulong(groups32) + g32) * 64u + ulong(in_tile)) * 16u;
    uint c = (input >> 4u) & 1u;
    uint hi_half = (input >> 3u) & 1u;
    uint hi_nib = (input >> 2u) & 1u;
    uint word = *reinterpret_cast<device const uint *>(out16 + c * 8u + hi_half * 4u);
    uchar4 nibs = as_type<uchar4>((word >> (hi_nib * 4u)) & 0x0f0f0f0fu);
    return fma(float4(nibs), float4(float(sz.x)), float4(float(sz.y)));
}

// ============================================================================
// ANE_OP == 0: Rotate FP32 activations [rows, hidden] (128-elem Hadamard) -> int8 codes + half token_scale.
// Grid: (rows, 1), threads = simd_groups * 32 (for hidden=6656: 13 SGs = 416 threads, 4 blocks/SG).
// Params: u0 = hidden.
// ============================================================================
#if ANE_OP == 0
kernel void main0(device const float *input [[buffer(0)]],
                  device const float *sign [[buffer(1)]],
                  device char *codes [[buffer(2)]],
                  device half *token_scale [[buffer(3)]],
                  constant AneParams &p [[buffer(4)]],
                  uint row [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]],
                  uint n_sg [[simdgroups_per_threadgroup]]) {
    threadgroup float peaks[32];
    uint hidden = p.u0;
    uint blocks = hidden / ANE_ROT_UNIT / n_sg;
    float val[8][1][4];
    float peak = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        ulong origin = ulong(row) * ulong(hidden) + ulong((sg * blocks + b) * ANE_ROT_UNIT + lane * 4u);
        float4 v = *reinterpret_cast<device const float4 *>(input + origin);
        val[b][0][0] = v.x; val[b][0][1] = v.y; val[b][0][2] = v.z; val[b][0][3] = v.w;
        ane_rotate_block<1>(val[b], lane, sign);
        peak = max(peak, max(max(fabs(val[b][0][0]), fabs(val[b][0][1])),
                             max(fabs(val[b][0][2]), fabs(val[b][0][3]))));
    }
    peak = simd_max(peak);
    if (lane == 0u) peaks[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = 0.0f;
    for (uint g = 0u; g < n_sg; ++g) peak = max(peak, peaks[g]);
    float scale = max(peak, ANE_PEAK_FLOOR) / ANE_INT8_PEAK;
    float inv = 1.0f / scale;
    for (uint b = 0u; b < blocks; ++b) {
        ulong origin = ulong(row) * ulong(hidden) + ulong((sg * blocks + b) * ANE_ROT_UNIT + lane * 4u);
        float4 v = float4(val[b][0][0], val[b][0][1], val[b][0][2], val[b][0][3]) * inv;
        half4 rounded = rint(half4(v));
        *reinterpret_cast<device char4 *>(codes + origin) =
            char4(clamp(rounded, half(-ANE_INT8_PEAK), half(ANE_INT8_PEAK)));
    }
    if (sg == 0u && lane == 0u) {
        token_scale[row] = half(scale * ANE_INT8_UNIT);
    }
}

// ============================================================================
// ANE_OP == 1: Pack & transpose int8 codes [rows, hidden] -> IOSurface [width, rows] (stride bytes).
// Grid: (ceil(rows/32), width/32), threads = 256 (32 x 8).
// Params: u0 = hidden, u1 = channel_off, u2 = stride_bytes, u3 = rows.
// ============================================================================
#elif ANE_OP == 1
kernel void main0(device const char *codes [[buffer(0)]],
                  device char *packed [[buffer(1)]],
                  constant AneParams &p [[buffer(2)]],
                  uint2 tile [[threadgroup_position_in_grid]],
                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup char staged[ANE_TILE][ANE_TILE + 1u];
    uint px = tid & 31u;
    uint py = tid >> 5u;
    uint row0 = tile.x * ANE_TILE;
    uint ch0 = tile.y * ANE_TILE;
    uint hidden = p.u0;
    uint ch_off = p.u1;
    uint stride = p.u2;
    uint rows = p.u3;
    for (uint j = py; j < ANE_TILE; j += ANE_TILE_ROWS) {
        uint r = row0 + j;
        staged[j][px] = (r < rows) ? codes[ulong(r) * ulong(hidden) + ulong(ch_off + ch0 + px)] : char(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = py; j < ANE_TILE; j += ANE_TILE_ROWS) {
        packed[ulong(ch0 + j) * ulong(stride) + ulong(row0 + px)] = staged[px][j];
    }
}

// ============================================================================
// ANE_OP == 2: Precompute per-row int8 scale for a q4ku weight slice (one-time at model load).
// ANE_ROT_K = 1 for gate/up (128-elem input rotation), 4 for down (512-elem intermediate rotation).
// Grid: (rows / 8, 1), threads = 256 (8 SGs x 32 lanes).
// Params: u0 = k_total, u1 = m_total, u2 = row_off, u3 = input_off, u4 = width, u5 = rows.
// ============================================================================
#elif ANE_OP == 2
kernel void main0(device const uchar *w_all [[buffer(0)]],
                  device half *row_scale [[buffer(1)]],
                  device const float *sign [[buffer(2)]],
                  constant AneParams &p [[buffer(3)]],
                  uint tile [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    uint k_total = p.u0;
    uint m_total = p.u1;
    uint row_off = p.u2;
    uint input_off = p.u3;
    uint width = p.u4;
    uint rows = p.u5;
    uint row = tile * ANE_WEIGHT_ROWS + sg;
    if (row >= rows) return;
    uint src_row = row_off + row;
    float peak = 0.0f;
    for (uint blk = 0u; blk < width; blk += ANE_ROT_K * ANE_ROT_UNIT) {
        float val[ANE_ROT_K][4];
        #pragma unroll
        for (uint k = 0u; k < ANE_ROT_K; ++k) {
            float4 v = ane_q4ku_load4(w_all, k_total, m_total, src_row, input_off + blk + k * ANE_ROT_UNIT + lane * 4u);
            val[k][0] = v.x; val[k][1] = v.y; val[k][2] = v.z; val[k][3] = v.w;
        }
        ane_rotate_block<ANE_ROT_K>(val, lane, sign);
        #pragma unroll
        for (uint k = 0u; k < ANE_ROT_K; ++k) {
            peak = max(peak, max(max(fabs(val[k][0]), fabs(val[k][1])),
                                 max(fabs(val[k][2]), fabs(val[k][3]))));
        }
    }
    peak = simd_max(peak);
    if (lane == 0u) {
        row_scale[row] = half(max(peak, ANE_PEAK_FLOOR) / ANE_INT8_PEAK * ANE_INT8_UNIT);
    }
}

// ============================================================================
// ANE_OP == 3: Dequantize + rotate q4ku weight segment -> double-buffered IOSurface int8 + scale.
// Grid: (rows / 8, ceil(width / 512)), threads = 256 (8 SGs x 32 lanes).
// Params: u0 = k_total, u1 = m_total, u2 = row_off, u3 = input_off, u4 = width,
//         u5 = stride_bytes, u6 = scale_stride_halves, u7 = rows.
// ============================================================================
#elif ANE_OP == 3
kernel void main0(device const uchar *w_all [[buffer(0)]],
                  device const half *row_scale [[buffer(1)]],
                  device char *output [[buffer(2)]],
                  device half *scale_out [[buffer(3)]],
                  device const float *sign [[buffer(4)]],
                  constant AneParams &p [[buffer(5)]],
                  uint2 tile [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kBlock = ANE_ROT_K * ANE_ROT_UNIT;
    uint k_total = p.u0;
    uint m_total = p.u1;
    uint row_off = p.u2;
    uint input_off = p.u3;
    uint width = p.u4;
    uint stride = p.u5;
    uint scale_stride = p.u6;
    uint rows = p.u7;
    uint row = tile.x * ANE_WEIGHT_ROWS + sg;
    if (row >= rows) return;
    uint src_row = row_off + row;
    uint begin = tile.y * ANE_INTER_BLOCK;
    float rsc = float(row_scale[row]);
    float inv = ANE_INT8_UNIT / rsc;
    #pragma unroll
    for (uint blk = begin; blk < begin + ANE_INTER_BLOCK; blk += kBlock) {
        if (blk >= width) break;
        float val[ANE_ROT_K][4];
        #pragma unroll
        for (uint k = 0u; k < ANE_ROT_K; ++k) {
            float4 v = ane_q4ku_load4(w_all, k_total, m_total, src_row, input_off + blk + k * ANE_ROT_UNIT + lane * 4u);
            val[k][0] = v.x; val[k][1] = v.y; val[k][2] = v.z; val[k][3] = v.w;
        }
        ane_rotate_block<ANE_ROT_K>(val, lane, sign);
        #pragma unroll
        for (uint k = 0u; k < ANE_ROT_K; ++k) {
            float4 v = float4(val[k][0], val[k][1], val[k][2], val[k][3]) * inv;
            *reinterpret_cast<device char4 *>(output + ulong(row) * ulong(stride) + ulong(blk + k * ANE_ROT_UNIT + lane * 4u)) =
                char4(clamp(rint(v), -ANE_INT8_PEAK, ANE_INT8_PEAK));
        }
    }
    if (tile.y == 0u && lane == 0u) {
        scale_out[ulong(row) * ulong(scale_stride)] = row_scale[row];
    }
}

// ============================================================================
// ANE_OP == 4: Join ANE partial [hidden+1, stride] FP16 into GPU FP32 output [rows, hidden].
// Checks exponent bits of every half for Inf/NaN -> sets atomic status=1 on non-finite.
// Grid: (ceil(rows/32), hidden/32), threads = 256 (32 x 8).
// Params: u0 = hidden, u1 = stride_halves, u2 = rows.
// ============================================================================
#elif ANE_OP == 4
inline bool ane_not_finite(half v) { return (as_type<ushort>(v) & 0x7c00u) == 0x7c00u; }

kernel void main0(device float *output [[buffer(0)]],
                  device const half *partial [[buffer(1)]],
                  device const half *token_scale [[buffer(2)]],
                  device atomic_uint *status [[buffer(3)]],
                  constant AneParams &p [[buffer(4)]],
                  uint2 tile [[threadgroup_position_in_grid]],
                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float staged[ANE_TILE][ANE_TILE + 1u];
    threadgroup float scale[ANE_TILE];
    uint px = tid & 31u;
    uint py = tid >> 5u;
    uint row0 = tile.x * ANE_TILE;
    uint ch0 = tile.y * ANE_TILE;
    uint hidden = p.u0;
    uint stride = p.u1;
    uint rows = p.u2;
    uint token = row0 + px;
    bool in_rows = (token < rows);
    bool finite = true;
    for (uint j = py; j < ANE_TILE; j += ANE_TILE_ROWS) {
        half v = partial[ulong(ch0 + j) * ulong(stride) + ulong(token)];
        if (in_rows && ane_not_finite(v)) finite = false;
        staged[j][px] = float(v);
    }
    if (py == 0u) {
        half inter = partial[ulong(hidden) * ulong(stride) + ulong(token)];
        half inp = token_scale[token];
        if (in_rows && (ane_not_finite(inter) || ane_not_finite(inp))) finite = false;
        scale[px] = float(inter) * float(inp);
    }
    if (!finite) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = py; j < ANE_TILE; j += ANE_TILE_ROWS) {
        uint r = row0 + j;
        if (r >= rows) continue;
        ulong idx = ulong(r) * ulong(hidden) + ulong(ch0 + px);
        output[idx] += staged[px][j] * scale[j];
    }
}
#endif
