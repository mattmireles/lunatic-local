// M5 Ultra Plan 003 isolated signed block-1024 WHT kernels.
// Input x is row-major [rows, width] (F32 or F16); signs has `width` +/-1 values.
// Output y[row][j] = blockwise_H( signs[j] * x[row][perm(j)] ) * 1/32,
// with the optional grouped-GDN input permutation for ssm_out (width 6144):
//   perm=1 maps grouped output position j to tiled source position
//   ((j/128 % 3) * 16 + (j/128) / 3) * 128 + (j % 128), matching llama.cpp
//   ggml_permute(0,2,1,3) on [128, nk=16, rep=3].
#include <metal_stdlib>
using namespace metal;

inline uint gdn_src(uint j, uint perm) {
    if (perm == 0u) { return j; }
    uint h = j >> 7u;
    return ((h % 3u) * 16u + (h / 3u)) * 128u + (j & 127u);
}

// Baseline: existing receipts fw kernel (256 threads, 4 elems/thread, 4 KiB shared).
kernel void fw_ref256(
    device const float* src [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint l [[thread_index_in_threadgroup]]
) {
    threadgroup float sm[1024];
    uint base = g.x * 1024u, off = g.y * dims.x;
    #pragma unroll
    for (uint i = 0u; i < 4u; i++) {
        uint j = base + l + 256u * i;
        uint t = dims.w ? gdn_src(j, dims.w) : j;
        float a = src[off + t] * signs[j];
        #pragma unroll
        for (uint b = 1u; b < 32u; b *= 2u) {
            float other = simd_shuffle_xor(a, ushort(b));
            a = (l & b) ? other - a : a + other;
        }
        sm[l + 256u * i] = a;
    }
    #pragma unroll
    for (uint b = 32u; b < 1024u; b *= 2u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 2u; i++) {
            uint j = l + 256u * i;
            j += j / b * b;
            float a = sm[j], o = sm[j + b];
            sm[j] = a + o;
            sm[j + b] = a - o;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < 4u; i++) {
        dst[off + base + l + 256u * i] = sm[l + 256u * i] * (1.0f / 32.0f);
    }
}

// One warp per 1024-block, 32 register values/lane, zero shared memory/barriers.
kernel void fw_f32_warp(
    device const float* src [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint base = g.x * 1024u, off = g.y * dims.x;
    float v[32];
    #pragma unroll
    for (uint i = 0u; i < 32u; i++) {
        uint j = base + lane + 32u * i;
        v[i] = src[off + gdn_src(j, dims.w)] * signs[j];
    }
    #pragma unroll
    for (ushort b = 1u; b < 32u; b *= 2u) {
        #pragma unroll
        for (uint i = 0u; i < 32u; i++) {
            float o = simd_shuffle_xor(v[i], b);
            v[i] = (lane & b) ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (uint s = 1u; s < 32u; s *= 2u) {
        #pragma unroll
        for (uint i = 0u; i < 32u; i++) {
            if ((i & s) == 0u) {
                float a = v[i], b = v[i | s];
                v[i] = a + b;
                v[i | s] = a - b;
            }
        }
    }
    #pragma unroll
    for (uint i = 0u; i < 32u; i++) {
        uint j = base + lane + 32u * i;
        dst[off + j] = v[i] * (1.0f / 32.0f);
    }
}

// 8 warps/256 threads per 1024-block; each warp owns 128 contiguous elements,
// 4 registers/thread. Register stages b=1..64, three shared stages b=128..512.
kernel void fw_f32_shared8(
    device const float* src [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sm[1024];
    uint warp = tid >> 5u, lane = tid & 31u;
    uint base = g.x * 1024u, off = g.y * dims.x;
    float v[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; i++) {
        uint loc = warp * 128u + lane + 32u * i;
        uint j = base + loc;
        v[i] = src[off + gdn_src(j, dims.w)] * signs[j];
    }
    #pragma unroll
    for (ushort b = 1u; b < 32u; b *= 2u) {
        #pragma unroll
        for (uint i = 0u; i < 4u; i++) {
            float o = simd_shuffle_xor(v[i], b);
            v[i] = (lane & b) ? (o - v[i]) : (v[i] + o);
        }
    }
    { float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b;
      a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b; }
    { float a = v[0], b = v[2]; v[0] = a + b; v[2] = a - b;
      a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b; }
    #pragma unroll
    for (uint t = 1u; t < 8u; t *= 2u) {
        if (t > 1u) { threadgroup_barrier(mem_flags::mem_threadgroup); }
        #pragma unroll
        for (uint i = 0u; i < 4u; i++) {
            sm[warp * 128u + lane + 32u * i] = v[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pw = warp ^ t;
        #pragma unroll
        for (uint i = 0u; i < 4u; i++) {
            float o = sm[pw * 128u + lane + 32u * i];
            v[i] = (warp & t) ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (uint i = 0u; i < 4u; i++) {
        uint loc = warp * 128u + lane + 32u * i;
        dst[off + base + loc] = v[i] * (1.0f / 32.0f);
    }
}

// Vector-layout 8-warp kernel: each lane owns 4 consecutive elements (float4/half4
// loads and stores); element index = warp*128 + 4*lane + i. Register stages
// b=1,2, lane-xor stages b=4..64, shared stages b=128..512.
inline uint gdn_vec_src(uint j, uint perm) {
    return perm ? gdn_src(j, perm) : j;
}

kernel void fw_f32_vec8(
    device const float* src [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sm[1024];
    uint warp = tid >> 5u, lane = tid & 31u;
    uint base = g.x * 1024u, off = g.y * dims.x;
    uint j0 = base + warp * 128u + 4u * lane;
    uint t0 = gdn_vec_src(j0, dims.w);
    float4 xv = *reinterpret_cast<device const float4*>(src + off + t0);
    float4 sv = *reinterpret_cast<device const float4*>(signs + j0);
    float v[4] = {xv.x * sv.x, xv.y * sv.y, xv.z * sv.z, xv.w * sv.w};
    { float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b;
      a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b; }
    { float a = v[0], b = v[2]; v[0] = a + b; v[2] = a - b;
      a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b; }
    #pragma unroll
    for (ushort b = 1u; b < 32u; b *= 2u) {
        #pragma unroll
        for (uint i = 0u; i < 4u; i++) {
            float o = simd_shuffle_xor(v[i], b);
            v[i] = (lane & b) ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (uint t = 1u; t < 8u; t *= 2u) {
        if (t > 1u) { threadgroup_barrier(mem_flags::mem_threadgroup); }
        *reinterpret_cast<threadgroup float4*>(sm + warp * 128u + 4u * lane) = float4(v[0], v[1], v[2], v[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 o = *reinterpret_cast<threadgroup const float4*>(sm + (warp ^ t) * 128u + 4u * lane);
        float ov[4] = {o.x, o.y, o.z, o.w};
        #pragma unroll
        for (uint i = 0u; i < 4u; i++) {
            v[i] = (warp & t) ? (ov[i] - v[i]) : (v[i] + ov[i]);
        }
    }
    float4 out = float4(v[0], v[1], v[2], v[3]) * (1.0f / 32.0f);
    *reinterpret_cast<device float4*>(dst + off + j0) = out;
}

kernel void fw_f16_vec8(
    device const half* src [[buffer(0)]],
    device const half* signs [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sm[1024];
    uint warp = tid >> 5u, lane = tid & 31u;
    uint base = g.x * 1024u, off = g.y * dims.x;
    uint j0 = base + warp * 128u + 4u * lane;
    uint t0 = gdn_vec_src(j0, dims.w);
    half4 xh = *reinterpret_cast<device const half4*>(src + off + t0);
    half4 sh = *reinterpret_cast<device const half4*>(signs + j0);
    float4 xf = float4(xh), sf = float4(sh);
    float v[4] = {xf.x * sf.x, xf.y * sf.y, xf.z * sf.z, xf.w * sf.w};
    { float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b;
      a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b; }
    { float a = v[0], b = v[2]; v[0] = a + b; v[2] = a - b;
      a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b; }
    #pragma unroll
    for (ushort b = 1u; b < 32u; b *= 2u) {
        #pragma unroll
        for (uint i = 0u; i < 4u; i++) {
            float o = simd_shuffle_xor(v[i], b);
            v[i] = (lane & b) ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (uint t = 1u; t < 8u; t *= 2u) {
        if (t > 1u) { threadgroup_barrier(mem_flags::mem_threadgroup); }
        *reinterpret_cast<threadgroup float4*>(sm + warp * 128u + 4u * lane) = float4(v[0], v[1], v[2], v[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 o = *reinterpret_cast<threadgroup const float4*>(sm + (warp ^ t) * 128u + 4u * lane);
        float ov[4] = {o.x, o.y, o.z, o.w};
        #pragma unroll
        for (uint i = 0u; i < 4u; i++) {
            v[i] = (warp & t) ? (ov[i] - v[i]) : (v[i] + ov[i]);
        }
    }
    float4 y = clamp(float4(v[0], v[1], v[2], v[3]) * (1.0f / 32.0f), float4(-65504.0f), float4(65504.0f));
    *reinterpret_cast<device half4*>(dst + off + j0) = half4(y);
}

// F16 prefill boundary: half in/out, F32 butterflies, half clamp on output.
kernel void fw_f16_warp(
    device const half* src [[buffer(0)]],
    device const half* signs [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint base = g.x * 1024u, off = g.y * dims.x;
    float v[32];
    #pragma unroll
    for (uint i = 0u; i < 32u; i++) {
        uint j = base + lane + 32u * i;
        v[i] = float(src[off + gdn_src(j, dims.w)]) * float(signs[j]);
    }
    #pragma unroll
    for (ushort b = 1u; b < 32u; b *= 2u) {
        #pragma unroll
        for (uint i = 0u; i < 32u; i++) {
            float o = simd_shuffle_xor(v[i], b);
            v[i] = (lane & b) ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (uint s = 1u; s < 32u; s *= 2u) {
        #pragma unroll
        for (uint i = 0u; i < 32u; i++) {
            if ((i & s) == 0u) {
                float a = v[i], b = v[i | s];
                v[i] = a + b;
                v[i | s] = a - b;
            }
        }
    }
    #pragma unroll
    for (uint i = 0u; i < 32u; i++) {
        uint j = base + lane + 32u * i;
        dst[off + j] = half(clamp(v[i] * (1.0f / 32.0f), -65504.0f, 65504.0f));
    }
}

kernel void fw_f16_shared8(
    device const half* src [[buffer(0)]],
    device const half* signs [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sm[1024];
    uint warp = tid >> 5u, lane = tid & 31u;
    uint base = g.x * 1024u, off = g.y * dims.x;
    float v[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; i++) {
        uint loc = warp * 128u + lane + 32u * i;
        uint j = base + loc;
        v[i] = float(src[off + gdn_src(j, dims.w)]) * float(signs[j]);
    }
    #pragma unroll
    for (ushort b = 1u; b < 32u; b *= 2u) {
        #pragma unroll
        for (uint i = 0u; i < 4u; i++) {
            float o = simd_shuffle_xor(v[i], b);
            v[i] = (lane & b) ? (o - v[i]) : (v[i] + o);
        }
    }
    { float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b;
      a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b; }
    { float a = v[0], b = v[2]; v[0] = a + b; v[2] = a - b;
      a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b; }
    #pragma unroll
    for (uint t = 1u; t < 8u; t *= 2u) {
        if (t > 1u) { threadgroup_barrier(mem_flags::mem_threadgroup); }
        #pragma unroll
        for (uint i = 0u; i < 4u; i++) {
            sm[warp * 128u + lane + 32u * i] = v[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pw = warp ^ t;
        #pragma unroll
        for (uint i = 0u; i < 4u; i++) {
            float o = sm[pw * 128u + lane + 32u * i];
            v[i] = (warp & t) ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (uint i = 0u; i < 4u; i++) {
        uint loc = warp * 128u + lane + 32u * i;
        dst[off + base + loc] = half(clamp(v[i] * (1.0f / 32.0f), -65504.0f, 65504.0f));
    }
}
