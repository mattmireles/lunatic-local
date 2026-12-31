#include <metal_stdlib>
using namespace metal;

// Dependent chain of `groups` x `threads` threadgroups, stage i reading stage i-1's
// per-threadgroup output. Each stage streams `per` uint4 of weights.
//
// spin: no encoder barrier between stages. Every threadgroup first loads its first
//       P0 weight words (independent of the producer), then thread 0 waits until the
//       producer stage's done-flag is set. The last threadgroup to finish a stage
//       sets that flag (device atomic, acq_rel).
kernel void stage_spin(const device uint4 *w [[buffer(0)]], device float *x [[buffer(1)]],
                       device atomic_uint *cnt [[buffer(2)]], device atomic_uint *done [[buffer(3)]],
                       constant uint3 &shape [[buffer(4)]],
                       uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                       uint3 ts [[threads_per_threadgroup]]) {
    const uint P0 = 8u;
    uint nt = ts.x;
    uint groups = shape.x;      // threadgroups per stage
    uint iter = shape.y;        // stage index
    uint per = shape.z;          // uint4 words per threadgroup
    uint base = g.x * per;
    uint4 pre[P0];
    for (uint j = 0u; j < P0; j++) pre[j] = w[base + t + j * nt];
    if (t == 0u && iter > 0u) {
        while (atomic_load_explicit(done + iter, memory_order_relaxed) == 0u) {}
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint4 a = 0;
    for (uint j = 0u; j < P0; j++) a ^= pre[j];
    for (uint i = t + P0 * nt; i < per; i += nt) a ^= w[base + i];
    float s = float(a.x ^ a.y ^ a.z ^ a.w);
    float prev = 0.0f;
    if (iter > 0u) prev = x[((iter - 1u) & 1u) * groups + g.x];
    s = s * 1e-9f + prev + 1.0f;       // dependent on the previous stage's value for this threadgroup
    threadgroup_barrier(mem_flags::mem_device);
    x[(iter & 1u) * groups + g.x] = s;
    threadgroup_barrier(mem_flags::mem_device);
    if (t == 0u) {
        if (atomic_fetch_add_explicit(cnt + iter, 1u, memory_order_relaxed) == groups - 1u)
            atomic_store_explicit(done + iter, 1u, memory_order_relaxed);
    }
}

// Same chain with the encoder barrier between stages (the ordering Lunatic uses).
kernel void stage_bar(const device uint4 *w [[buffer(0)]], device float *x [[buffer(1)]],
                      constant uint3 &shape [[buffer(4)]],
                      uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                      uint3 ts [[threads_per_threadgroup]]) {
    uint nt = ts.x;
    uint groups = shape.x;
    uint iter = shape.y;
    uint per = shape.z;
    uint base = g.x * per;
    uint4 a = 0;
    for (uint i = t; i < per; i += nt) a ^= w[base + i];
    float s = float(a.x ^ a.y ^ a.z ^ a.w);
    float prev = 0.0f;
    if (iter > 0u) prev = x[((iter - 1u) & 1u) * groups + g.x];
    s = s * 1e-9f + prev + 1.0f;
    x[(iter & 1u) * groups + g.x] = s;
}
