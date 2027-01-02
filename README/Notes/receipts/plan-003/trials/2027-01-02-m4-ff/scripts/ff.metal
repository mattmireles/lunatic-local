#include <metal_stdlib>
using namespace metal;
struct Pc { uint rows; uint nb; uint mode; uint pad; };

kernel void x_sums(device const float* x [[buffer(0)]], device float* S [[buffer(1)]], constant Pc& pc [[buffer(30)]], uint b [[thread_position_in_grid]])
{
    if (b < pc.nb) { float acc = 0.0f; for (uint i = 0; i < 128; i++) acc += x[b * 128 + i]; S[b] = acc; }
}

inline void slot_y(device const float* x, uint base, uint q, thread float* y)
{
    if (q < 16)      { for (int n = 0; n < 5; n++) y[n] = x[base + q + 16 * n]; }
    else if (q < 24) { uint m = q - 16; for (int n = 0; n < 5; n++) y[n] = x[base + 80 + m + 8 * n]; }
    else             { uint h = q - 24; y[4] = 0.0f; for (int m = 0; m < 4; m++) y[m] = x[base + 120 + h + 2 * m]; }
}

#define FF_BYTE(bf, c4, c5, acc)                                                               \
    acc = fma(floor((bf) * 0.01171875f),  (c4).x, acc);                                         \
    acc = fma(floor((bf) * 0.03515625f),  (c4).y, acc);                                         \
    acc = fma(floor((bf) * 0.10546875f),  (c4).z, acc);                                         \
    acc = fma(floor((bf) * 0.31640625f),  (c4).w, acc);                                         \
    acc = fma(floor((bf) * 0.94921875f),  (c5),    acc);

kernel void mv_ff(device const uint* w [[buffer(0)]], device const float* x [[buffer(1)]],
                  device float* y [[buffer(2)]], device const float* S [[buffer(4)]], constant Pc& pc [[buffer(30)]],
                  uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                  uint warp [[simdgroup_index_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    uint nb = pc.nb, total = nb * 7, rows = pc.rows, mode = pc.mode;
    uint row = tgid.x * 8 + warp; bool live = row < rows; if (!live) row = 0;
    device const uint* wr = w + (size_t)row * total;
    threadgroup float4 shC[6 * 26];
    threadgroup float  shC5[6 * 26];
    threadgroup float  shS[6];
    float acc = 0.0f;
    for (uint u0 = 0; u0 < total; u0 += 32) {
        uint b_lo = u0 / 7, b_hi = min(nb - 1u, (u0 + 31u) / 7u);
        for (uint idx = t; idx < 6 * 26; idx += 256) {
            uint bi = idx / 26, q = idx % 26, b = b_lo + bi;
            if (b > b_hi) continue;
            float y[5]; slot_y(x, b * 128, q, y);
            // g(n+1) - 3g(n) yields digit n. qh has only 4 digits.
            shC[idx] = float4(y[0] - 3.0f * y[1], y[1] - 3.0f * y[2], y[2] - 3.0f * y[3], y[3] - 3.0f * y[4]);
            shC5[idx] = y[4];
        }
        for (uint bi = t; bi < 6; bi += 256) { uint b = b_lo + bi; shS[bi] = (b <= b_hi) ? S[b] : 0.0f; }
        uint u = u0 + lane;
        uint v = (u < total) ? wr[u] : 0u;
        uint d6 = (u < total) ? wr[u - (u % 7u) + 6u] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (u < total) {
            uint b = u / 7u, j = u - b * 7u, bi = b - b_lo;
            float d = float(as_type<half2>(d6).y);
            float part = 0.0f;
            if (mode == 2) part = (float)(v & 255u) * 1e-9f;
            else if (j < 6u) {
                uint s = bi * 26u + 4u * j;
                FF_BYTE((float)(v & 255u),        shC[s],     shC5[s],     part)
                FF_BYTE((float)((v >> 8) & 255u),  shC[s + 1u], shC5[s + 1u], part)
                FF_BYTE((float)((v >> 16) & 255u), shC[s + 2u], shC5[s + 2u], part)
                FF_BYTE((float)(v >> 24),          shC[s + 3u], shC5[s + 3u], part)
                if (j == 0u) part -= shS[bi];
            } else {
                uint s = bi * 26u + 24u;
                FF_BYTE((float)(v & 255u),        shC[s],     shC5[s],     part)
                FF_BYTE((float)((v >> 8) & 255u), shC[s + 1u], shC5[s + 1u], part)
            }
            acc = fma(d, part, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc = simd_sum(acc);
    if (lane == 0u && live) y[row] = acc;
}
