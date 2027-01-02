// Isolated PTQ1_0 arithmetic probe. No model, GGML ABI or production dispatch.
// Pinned comparison: Prism 30256a29 ggml-metal/kernels/mul_mv.metal:1508-1623.
#include <metal_stdlib>
using namespace metal;

// Expose the actual widening of each masked field, independently of the dot.
kernel void fields(device const ushort *lut [[buffer(0)]],
                   device uint4 *out [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    uint b = i % 256, shift = 2 * (i / 256);
    uint pair = uint(lut[b]) | (uint(lut[255-b]) << 16);
    half2 h = as_type<half2>(pair & (0x00030003u << shift));
    ushort bit = ushort(lut[b] & (3u << shift));
    float h2 = float(as_type<half>(bit));
    out[i] = uint4(as_type<uint>(float(h[0])), as_type<uint>(float(h[1])),
                   as_type<uint>(h2), bit);
}

// One thread per 16-element lane contribution. Stop before cross-lane reduction.
// The result of this kernel is independent of the diagnostic stores in fields.
kernel void partials(device const ushort *table [[buffer(0)]],
                     device float *out [[buffer(1)]],
                     device const uchar *bytes [[buffer(2)]],
                     device const float *x [[buffer(3)]],
                     uint i [[thread_position_in_grid]],
                     uint t [[thread_index_in_threadgroup]]) {
    threadgroup ushort lut[256];
    lut[t] = table[t];
    lut[128+t] = table[128+t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row = i / 8, lane = i % 8;
    device const float *a = x + 128*row;
    device const uchar *p = bytes + 28*row;
    ushort q01 = *reinterpret_cast<device const ushort *>(p + 2*lane);
    ushort q2 = *reinterpret_cast<device const ushort *>(p + 16 + (lane & 6u));
    uint tail = *reinterpret_cast<device const uint *>(p + 24);
    uint pair = uint(lut[q01 & 255]) | (uint(lut[q01 >> 8]) << 16);
    uint parity = 8*(lane & 1), shift = 2*(lane / 2);
    ushort word = lut[(q2 >> parity) & 255];
    ushort end = ushort(lut[(tail >> parity) & 255] & (3u << shift));
    float total = 0, acc = 0;
    #pragma unroll
    for (uint j = 0; j < 5; ++j) {
        float x0 = a[16*j + 2*lane], x1 = a[16*j + 2*lane + 1], x2 = a[80 + 8*j + lane];
        total += (x0 + x1) + x2;
        float scale = float(1u << (24 - 2*j));
        half2 h = as_type<half2>(pair & (0x00030003u << (2*j)));
        half g = as_type<half>(ushort(word & (3u << (2*j))));
        acc = fma(float(h[0]), x0*scale, acc);
        acc = fma(float(h[1]), x1*scale, acc);
        acc = fma(float(g), x2*scale, acc);
    }
    float last = a[120+lane];
    total += last;
    acc = fma(float(as_type<half>(end)), last*float(1u << (24-shift)), acc);
    out[i] = float(as_type<half>(ushort(tail >> 16))) * (acc - total);
}
