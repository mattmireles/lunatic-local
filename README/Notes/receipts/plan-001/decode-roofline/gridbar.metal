#include <metal_stdlib>
using namespace metal;

// Persistent grid barrier: every threadgroup must be resident together.
// Each iteration: threadgroup barrier, one relaxed count per threadgroup, the
// last arrival flips the sense, everyone else spins on the sense word.
kernel void gridbar(device atomic_uint *count [[buffer(0)]], device atomic_uint *sense [[buffer(1)]],
                    device float *out [[buffer(2)]], constant uint2 &cfg [[buffer(3)]],
                    uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    uint groups = cfg.x;
    uint iters = cfg.y;
    float acc = float(t);
    for (uint i = 0u; i < iters; i++) {
        for (uint j = 0u; j < 8u; j++) acc = fma(acc, 1.0001f, float(i + j));   // ~8 dependent FMAs between barriers
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (t == 0u) {
            uint s = atomic_load_explicit(sense, memory_order_relaxed);
            if (atomic_fetch_add_explicit(count, 1u, memory_order_relaxed) == groups - 1u) {
                atomic_store_explicit(count, 0u, memory_order_relaxed);
                atomic_store_explicit(sense, s ^ 1u, memory_order_relaxed);
            } else {
                while (atomic_load_explicit(sense, memory_order_relaxed) == s) {}
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    out[g.x * 1024u + t] = acc;
}
