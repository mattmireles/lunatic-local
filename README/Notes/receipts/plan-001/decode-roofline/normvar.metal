#include <metal_stdlib>
using namespace metal;

struct Pc { uint op; uint n; float p0; float p1; uint a0; uint a1; uint a2; };

inline float qstore(float y, uint lane, uint grp, device float *B, device float *V) {
    float amax = simd_max(fabs(y));
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = clamp(int(rint(y * inv)), -127, 127);
    int q1 = simd_shuffle_xor(q0, 1u);
    int q2 = simd_shuffle_xor(q0, 2u);
    int q3 = simd_shuffle_xor(q1, 2u);
    if ((lane & 3u) == 0u) {
        uint pk = (uint(q0) & 0xFFu) | ((uint(q1) & 0xFFu) << 8u) | ((uint(q2) & 0xFFu) << 16u) | ((uint(q3) & 0xFFu) << 24u);
        B[grp * 8u + (lane >> 2u)] = as_type<float>(pk);
    }
    if (lane == 0u) V[grp] = d;
    return d;
}

// Faithful replica of elementwise.metal case 23 (256 threads, two passes, threadgroup_barrier).
kernel void cur(device float *A [[buffer(0)]], device float *B [[buffer(1)]], device float *W [[buffer(2)]],
                device float *V [[buffer(3)]], device float *O [[buffer(4)]], device const float *Y_add [[buffer(5)]],
                constant Pc &pc [[buffer(30)]],
                uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[8];
    float acc = 0.0f;
    for (uint i = t; i < pc.n; i += 256u) { float v = A[pc.a2 + i] + Y_add[pc.a2 + i]; A[pc.a2 + i] = v; acc = fma(v, v, acc); }
    acc = simd_sum(acc);
    if (lane == 0u) sm[warp] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
    float scale = rsqrt(tot / float(pc.n) + pc.p0);
    uint n_grp = pc.n >> 5u;
    for (uint grp = warp; grp < n_grp; grp += 8u) {
        uint i = grp * 32u + lane;
        float y = A[pc.a2 + i] * scale * W[i];
        O[pc.a1 + i] = y;
        qstore(y, lane, grp, B, V);
    }
}

// Pass 1 only (timing: where the time goes).
kernel void curp1(device float *A [[buffer(0)]], device float *B [[buffer(1)]], device float *W [[buffer(2)]],
                  device float *V [[buffer(3)]], device float *O [[buffer(4)]], device const float *Y_add [[buffer(5)]],
                  constant Pc &pc [[buffer(30)]],
                  uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[8];
    float acc = 0.0f;
    for (uint i = t; i < pc.n; i += 256u) { float v = A[pc.a2 + i] + Y_add[pc.a2 + i]; A[pc.a2 + i] = v; acc = fma(v, v, acc); }
    acc = simd_sum(acc);
    if (lane == 0u) sm[warp] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
    if (tot == 1.0f) A[0] = tot;
}

// One 32-lane simdgroup; each lane owns n/32 elements; no threadgroup barrier.
kernel void simd1(device float *A [[buffer(0)]], device float *B [[buffer(1)]], device float *W [[buffer(2)]],
                  device float *V [[buffer(3)]], device float *O [[buffer(4)]], device const float *Y_add [[buffer(5)]],
                  constant Pc &pc [[buffer(30)]],
                  uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]]) {
    float acc = 0.0f;
    for (uint i = lane; i < pc.n; i += 32u) { float v = A[pc.a2 + i] + Y_add[pc.a2 + i]; A[pc.a2 + i] = v; acc = fma(v, v, acc); }
    acc = simd_sum(acc);
    float scale = rsqrt(acc / float(pc.n) + pc.p0);
    uint n_grp = pc.n >> 5u;
    for (uint grp = 0u; grp < n_grp; grp++) {
        uint i = grp * 32u + lane;
        float y = A[pc.a2 + i] * scale * W[i];
        O[pc.a1 + i] = y;
        qstore(y, lane, grp, B, V);
    }
}

// One 32-lane simdgroup reproducing the replica's reduction order:
// lane l runs thread (w*32+l)'s 10-term chain for each warp w, simd_sum per warp, same tree.
kernel void simd_ex(device float *A [[buffer(0)]], device float *B [[buffer(1)]], device float *W [[buffer(2)]],
                    device float *V [[buffer(3)]], device float *O [[buffer(4)]], device const float *Y_add [[buffer(5)]],
                    constant Pc &pc [[buffer(30)]],
                    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]]) {
    float s[8];
    for (uint w = 0u; w < 8u; w++) {
        float acc = 0.0f;
        for (uint j = 0u; j < 10u; j++) {
            uint i = (w * 32u + lane) + 256u * j;
            float v = A[pc.a2 + i] + Y_add[pc.a2 + i];
            A[pc.a2 + i] = v;
            acc = fma(v, v, acc);
        }
        s[w] = simd_sum(acc);
    }
    float tot = ((s[0]+s[1]) + (s[2]+s[3])) + ((s[4]+s[5]) + (s[6]+s[7]));
    float scale = rsqrt(tot / float(pc.n) + pc.p0);
    uint n_grp = pc.n >> 5u;
    for (uint grp = 0u; grp < n_grp; grp++) {
        uint i = grp * 32u + lane;
        float y = A[pc.a2 + i] * scale * W[i];
        O[pc.a1 + i] = y;
        qstore(y, lane, grp, B, V);
    }
}

// Pass 1 spread over 8 warps as in the replica, then each lane re-reads its 80 values (no barrier).
kernel void simd_ex2(device float *A [[buffer(0)]], device float *B [[buffer(1)]], device float *W [[buffer(2)]],
                     device float *V [[buffer(3)]], device float *O [[buffer(4)]], device const float *Y_add [[buffer(5)]],
                     constant Pc &pc [[buffer(30)]],
                     uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]]) {
    float s[8];
    for (uint w = 0u; w < 8u; w++) {
        float acc = 0.0f;
        for (uint j = 0u; j < 10u; j++) {
            uint i = (w * 32u + lane) + 256u * j;
            float v = A[pc.a2 + i] + Y_add[pc.a2 + i];
            A[pc.a2 + i] = v;
            acc = fma(v, v, acc);
        }
        s[w] = simd_sum(acc);
    }
    float tot = ((s[0]+s[1]) + (s[2]+s[3])) + ((s[4]+s[5]) + (s[6]+s[7]));
    float scale = rsqrt(tot / float(pc.n) + pc.p0);
    uint n_grp = pc.n >> 5u;
    for (uint grp = 0u; grp < n_grp; grp++) {
        uint i = grp * 32u + lane;
        float y = A[pc.a2 + i] * scale * W[i];
        O[pc.a1 + i] = y;
        qstore(y, lane, grp, B, V);
    }
}

// Same arithmetic order as `cur` (256 threads, thread t chains i = t + 256 j in j order),
// with every load issued before any store: the store->load ordering inside the
// original loop serialises at one memory latency per element.
kernel void cur_re(device float *A [[buffer(0)]], device float *B [[buffer(1)]], device float *W [[buffer(2)]],
                   device float *V [[buffer(3)]], device float *O [[buffer(4)]], device const float *Y_add [[buffer(5)]],
                   constant Pc &pc [[buffer(30)]],
                   uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const uint MAXI = 32u;
    float a[MAXI];
    float y[MAXI];
    uint ni = 0u;
    for (uint i = t; i < pc.n; i += 256u) { if (ni < MAXI) { a[ni] = A[pc.a2 + i]; y[ni] = Y_add[pc.a2 + i]; } ni++; }
    float acc = 0.0f;
    float v[MAXI];
    for (uint j = 0u; j < ni && j < MAXI; j++) { v[j] = a[j] + y[j]; acc = fma(v[j], v[j], acc); }
    for (uint j = 0u; j < ni && j < MAXI; j++) A[pc.a2 + t + 256u * j] = v[j];
    acc = simd_sum(acc);
    if (lane == 0u) sm[warp] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
    float scale = rsqrt(tot / float(pc.n) + pc.p0);
    uint n_grp = pc.n >> 5u;
    const uint MAXG = 32u;
    float ga[MAXG];
    float gw[MAXG];
    uint ng = 0u;
    for (uint grp = warp; grp < n_grp; grp += 8u) { if (ng < MAXG) { uint i = grp * 32u + lane; ga[ng] = A[pc.a2 + i]; gw[ng] = W[i]; } ng++; }
    float gy[MAXG];
    for (uint g = 0u; g < ng && g < MAXG; g++) gy[g] = ga[g] * scale * gw[g];
    ng = 0u;
    for (uint grp = warp; grp < n_grp; grp += 8u) { if (ng < MAXG) { uint i = grp * 32u + lane; float yy = gy[ng]; O[pc.a1 + i] = yy; qstore(yy, lane, grp, B, V); } ng++; }
}

// Fixed-shape (n = 2560: 10 per thread in pass 1, 10 groups per warp in pass 2), fully
// unrolled, loads before stores. Arithmetic order identical to `cur`.
kernel void cur_fix(device float *A [[buffer(0)]], device float *B [[buffer(1)]], device float *W [[buffer(2)]],
                    device float *V [[buffer(3)]], device float *O [[buffer(4)]], device const float *Y_add [[buffer(5)]],
                    constant Pc &pc [[buffer(30)]],
                    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[8];
    float a[10], y[10];
    #pragma unroll
    for (uint j = 0u; j < 10u; j++) { uint i = t + 256u * j; a[j] = A[pc.a2 + i]; y[j] = Y_add[pc.a2 + i]; }
    float acc = 0.0f;
    float v[10];
    #pragma unroll
    for (uint j = 0u; j < 10u; j++) { v[j] = a[j] + y[j]; acc = fma(v[j], v[j], acc); }
    #pragma unroll
    for (uint j = 0u; j < 10u; j++) A[pc.a2 + t + 256u * j] = v[j];
    acc = simd_sum(acc);
    if (lane == 0u) sm[warp] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
    float scale = rsqrt(tot / float(pc.n) + pc.p0);
    float ga[10], gw[10];
    #pragma unroll
    for (uint g = 0u; g < 10u; g++) { uint grp = warp + 8u * g; uint i = grp * 32u + lane; ga[g] = A[pc.a2 + i]; gw[g] = W[i]; }
    float gy[10];
    #pragma unroll
    for (uint g = 0u; g < 10u; g++) gy[g] = ga[g] * scale * gw[g];
    #pragma unroll
    for (uint g = 0u; g < 10u; g++) { uint grp = warp + 8u * g; uint i = grp * 32u + lane; O[pc.a1 + i] = gy[g]; qstore(gy[g], lane, grp, B, V); }
}
