// PTQ1_0 decode GEMV, weight-stationary warp-slice layout (Apple7-9 experiment).
// Tile (row-tile rt of 1024 rows, block-tile bt of 4 blocks) = uint[8 warp slices][112 planes][32 lanes]:
//   plane p of block i (0..3): p = i*28 + q, q<26 payload byte-plane, q=26,27 scale byte-planes.
//   uint at [slice s][plane p][lane l] packs rows 128*s + 4*l .. +3 of that plane (little-endian bytes).
// A warp streams its slice's 112 planes (14 KB) contiguously per tile; all 8 warps work on the same
// block at a step, so the 26 slot tables of that block are shared (T[slot*256 + byte], slot = b*26 + q).
#include <metal_stdlib>
using namespace metal;
struct Pc { uint rows; uint nb; uint mode; uint nbt; };

kernel void tb_build(device const float* x [[buffer(0)]], device float* T [[buffer(1)]], constant Pc& pc [[buffer(30)]],
                      uint2 g [[thread_position_in_grid]])
{   // T[slot*256 + byte] = sum_k digit_k(byte) * x[col_k(slot)], slot = block*26 + q
    uint s = g.x, part = g.y; uint blk = s / 26, q = s % 26, base = blk * 128;
    float xs[5] = {0, 0, 0, 0, 0}; int cnt;
    if (q < 16)      { cnt = 5; for (int n = 0; n < 5; n++) xs[n] = x[base + q + 16 * n]; }
    else if (q < 24) { uint m = q - 16; cnt = 5; for (int n = 0; n < 5; n++) xs[n] = x[base + 80 + m + 8 * n]; }
    else             { uint h = q - 24; cnt = 4; for (int m = 0; m < 4; m++) xs[m] = x[base + 120 + h + 2 * m]; }
    device float* t = T + (size_t)s * 256 + part * 32;
    for (int e = 0; e < 32; e++) {
        uint b = part * 32 + e, q2 = b; float sum = 0.0f;
        for (int n = 0; n < cnt; n++) { sum += (float)(((q2 & 255) * 3) >> 8) * xs[n]; q2 *= 3; }
        t[e] = sum;
    }
}

// S[b] = sum of the block's 128 activations; the slot tables hold sum(digit * x) and trit = digit - 1.
kernel void tb_sums(device const float* x [[buffer(0)]], device float* S [[buffer(1)]], constant Pc& pc [[buffer(30)]], uint b [[thread_position_in_grid]])
{
    if (b < pc.nb) { float acc = 0.0f; for (uint i = 0; i < 128; i++) acc += x[b * 128 + i]; S[b] = acc; }
}

#define MV_V3(NAME, HTAB, STEP)                                                                \
kernel void NAME(device const uint* w [[buffer(0)]], device const float* T [[buffer(1)]],      \
                  device float* y [[buffer(2)]], device const float* S [[buffer(4)]], constant Pc& pc [[buffer(30)]],               \
                  uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]], \
                  uint3 tgid [[threadgroup_position_in_grid]])                                 \
{                                                                                              \
    uint nb = pc.nb, nbt = pc.nbt, rows = pc.rows, mode = pc.mode;                             \
    uint row0 = tgid.x * 1024 + warp * 128 + lane * 4; bool live = row0 < rows; if (!live) row0 = 0; \
    device const half* Th = (device const half*)T;                                             \
    device const uint* ws = w + (size_t)tgid.x * nbt * (8 * 112 * 32) + warp * (112 * 32) + lane; \
    float acc[4] = {0, 0, 0, 0};                                                               \
    for (uint b0 = 0; b0 < nb; b0 += STEP) {                                                   \
        uint v[STEP][28];                                                                       \
        _Pragma("unroll")                                                                      \
        for (int i = 0; i < STEP; i++) _Pragma("unroll")                                        \
        for (int p = 0; p < 28; p++) v[i][p] = ws[(size_t)(b0 / 4) * (8 * 112 * 32) + ((b0 % 4) + i) * 28 * 32 + p * 32]; \
        _Pragma("unroll")                                                                      \
        for (int i = 0; i < STEP; i++) {                                                        \
            uint b = b0 + i; if (b >= nb) break;                                                \
            float part[4] = {0, 0, 0, 0};                                                       \
            float Sb = (mode == 2) ? 0.0f : S[b];                                               \
            _Pragma("unroll")                                                                  \
            for (int q = 0; q < 26; q++) {                                                      \
                uchar4 e = as_type<uchar4>(v[i][q]);                                           \
                size_t slot = (size_t)(b * 26 + q) * 256;                                       \
                uint bytes_[4] = {e.x, e.y, e.z, e.w};                                         \
                _Pragma("unroll")                                                              \
                for (int k = 0; k < 4; k++) {                                                   \
                    float g;                                                                    \
                    if (mode == 2) g = (float)bytes_[k] * 1e-9f;                               \
                    else g = HTAB ? (float)Th[slot + bytes_[k]] : T[slot + bytes_[k]];          \
                    part[k] += g;                                                               \
                }                                                                              \
            }                                                                                  \
            uchar4 lo = as_type<uchar4>(v[i][26]), hi = as_type<uchar4>(v[i][27]);              \
            uint lb[4] = {lo.x, lo.y, lo.z, lo.w}, hb[4] = {hi.x, hi.y, hi.z, hi.w};            \
            _Pragma("unroll")                                                                  \
            for (int k = 0; k < 4; k++) {                                                       \
                half d = as_type<half>((ushort)(lb[k] | (hb[k] << 8)));                         \
                acc[k] = fma((float)d, part[k] - Sb, acc[k]);                                  \
            }                                                                                  \
        }                                                                                      \
    }                                                                                          \
    _Pragma("unroll")                                                                          \
    for (int k = 0; k < 4; k++) if (live && row0 + k < rows) y[row0 + k] = acc[k];            \
}
MV_V3(mv_v3, 0, 1)      // f32 tables
MV_V3(mv_v3h, 1, 1)     // f16 tables
MV_V3(mv_v3s2, 0, 2)    // two blocks per step

// Diagnostics on the same loads: STREAM = fold uints (0.25 ops/byte), BYTES = extract+convert+add per byte (2 ops/byte).
#define MV_V3D(NAME, KIND)                                                                     \
kernel void NAME(device const uint* w [[buffer(0)]], device const float* T [[buffer(1)]],      \
                  device float* y [[buffer(2)]], constant Pc& pc [[buffer(30)]],               \
                  uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]], \
                  uint3 tgid [[threadgroup_position_in_grid]])                                 \
{                                                                                              \
    uint nb = pc.nb, nbt = pc.nbt, rows = pc.rows;                                             \
    uint row0 = tgid.x * 1024 + warp * 128 + lane * 4; bool live = row0 < rows;                 \
    device const uint* ws = w + (size_t)tgid.x * nbt * (8 * 112 * 32) + warp * (112 * 32) + lane; \
    float acc = 0.0f; uint fold = 0;                                                            \
    for (uint b0 = 0; b0 < nb; b0++) {                                                          \
        uint v[28];                                                                             \
        _Pragma("unroll")                                                                      \
        for (int p = 0; p < 28; p++) v[p] = ws[(size_t)(b0 / 4) * (8 * 112 * 32) + ((b0 % 4)) * 28 * 32 + p * 32]; \
        if (KIND == 0) { _Pragma("unroll") for (int p = 0; p < 28; p++) fold ^= v[p]; }          \
        else { _Pragma("unroll") for (int p = 0; p < 28; p++) { uint u = v[p];                  \
            acc += (float)(u & 255) * 1e-9f; acc += (float)((u >> 8) & 255) * 1e-9f;            \
            acc += (float)((u >> 16) & 255) * 1e-9f; acc += (float)(u >> 24) * 1e-9f; } }       \
    }                                                                                          \
    if (live) y[row0] = acc + (float)(fold & 1);                                                \
}
MV_V3D(mv_v3stream, 0)
MV_V3D(mv_v3bytes, 1)

// Threadgroup-resident f16 slot tables (13,312 B per block): cooperative load per block, then each
// lane's four rows gather from on-chip memory. trit = digit - 1 is applied with S[b].
kernel void mv_v3t(device const uint* w [[buffer(0)]], device const half* Th [[buffer(1)]],
                   device float* y [[buffer(2)]], device const float* S [[buffer(4)]], constant Pc& pc [[buffer(30)]],
                   uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                   uint warp [[simdgroup_index_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    uint nb = pc.nb, nbt = pc.nbt, rows = pc.rows, mode = pc.mode;
    uint row0 = tgid.x * 1024 + warp * 128 + lane * 4; bool live = row0 < rows; if (!live) row0 = 0;
    device const uint* ws = w + (size_t)tgid.x * nbt * (8 * 112 * 32) + warp * (112 * 32) + lane;
    threadgroup half shT[26 * 256];
    float acc[4] = {0, 0, 0, 0};
    for (uint b = 0; b < nb; b++) {
        uint v[28];
        _Pragma("unroll")
        for (int p = 0; p < 28; p++) v[p] = ws[(size_t)(b / 4) * (8 * 112 * 32) + (b % 4) * 28 * 32 + p * 32];
        device const uint4* src4 = (device const uint4*)(Th + (size_t)b * 26 * 256);
        threadgroup uint4* dst4 = (threadgroup uint4*)shT;
        for (uint i = t; i < 26 * 256 * 2 / 16; i += 256) dst4[i] = src4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float Sb = (mode == 2) ? 0.0f : S[b];
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        _Pragma("unroll")
        for (int q = 0; q < 26; q++) {
            uint u = v[q];
            threadgroup const half* Ts = shT + q * 256;
            if (mode == 2) { p0 += (float)(u & 255) * 1e-9f; p1 += (float)((u >> 8) & 255) * 1e-9f; p2 += (float)((u >> 16) & 255) * 1e-9f; p3 += (float)(u >> 24) * 1e-9f; }
            else {
                p0 += (float)Ts[u & 255]; p1 += (float)Ts[(u >> 8) & 255]; p2 += (float)Ts[(u >> 16) & 255]; p3 += (float)Ts[u >> 24];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint lo = v[26], hi = v[27];
        float d0 = float(as_type<half>((ushort)((lo & 255) | ((hi & 255) << 8))));
        float d1 = float(as_type<half>((ushort)(((lo >> 8) & 255) | (((hi >> 8) & 255) << 8))));
        float d2 = float(as_type<half>((ushort)(((lo >> 16) & 255) | (((hi >> 16) & 255) << 8))));
        float d3 = float(as_type<half>((ushort)((lo >> 24) | ((hi >> 24) << 8))));
        acc[0] = fma(d0, p0 - Sb, acc[0]); acc[1] = fma(d1, p1 - Sb, acc[1]);
        acc[2] = fma(d2, p2 - Sb, acc[2]); acc[3] = fma(d3, p3 - Sb, acc[3]);
    }
    _Pragma("unroll")
    for (int k = 0; k < 4; k++) if (live && row0 + k < rows) y[row0 + k] = acc[k];
}

// Double-buffered threadgroup f16 tables: block b+1's tables and words are in flight while block b is reduced.
kernel void mv_v3td(device const uint* w [[buffer(0)]], device const half* Th [[buffer(1)]],
                    device float* y [[buffer(2)]], device const float* S [[buffer(4)]], constant Pc& pc [[buffer(30)]],
                    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                    uint warp [[simdgroup_index_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    uint nb = pc.nb, nbt = pc.nbt, rows = pc.rows, mode = pc.mode;
    uint row0 = tgid.x * 1024 + warp * 128 + lane * 4; bool live = row0 < rows; if (!live) row0 = 0;
    device const uint* ws = w + (size_t)tgid.x * nbt * (8 * 112 * 32) + warp * (112 * 32) + lane;
    threadgroup half shT[2][26 * 256];
    float acc[4] = {0, 0, 0, 0};
    auto load_words = [&](uint b, thread uint* dst) {
        _Pragma("unroll")
        for (int p = 0; p < 28; p++) dst[p] = ws[(size_t)(b / 4) * (8 * 112 * 32) + (b % 4) * 28 * 32 + p * 32];
    };
    auto load_tables = [&](uint b, uint buf) {
        device const uint4* src4 = (device const uint4*)(Th + (size_t)b * 26 * 256);
        threadgroup uint4* dst4 = (threadgroup uint4*)shT[buf];
        for (uint i = t; i < 26 * 256 * 2 / 16; i += 256) dst4[i] = src4[i];
    };
    uint v[28], vn[28];
    if (nb > 0) { load_tables(0, 0); load_words(0, v); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0; b < nb; b++) {
        if (b + 1 < nb) { load_tables(b + 1, (b + 1) & 1); load_words(b + 1, vn); }
        threadgroup const half* Tb = shT[b & 1];
        float Sb = (mode == 2) ? 0.0f : S[b];
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        _Pragma("unroll")
        for (int q = 0; q < 26; q++) {
            uint u = v[q];
            threadgroup const half* Ts = Tb + q * 256;
            if (mode == 2) { p0 += (float)(u & 255) * 1e-9f; p1 += (float)((u >> 8) & 255) * 1e-9f; p2 += (float)((u >> 16) & 255) * 1e-9f; p3 += (float)(u >> 24) * 1e-9f; }
            else { p0 += (float)Ts[u & 255]; p1 += (float)Ts[(u >> 8) & 255]; p2 += (float)Ts[(u >> 16) & 255]; p3 += (float)Ts[u >> 24]; }
        }
        uint lo = v[26], hi = v[27];
        float d0 = float(as_type<half>((ushort)((lo & 255) | ((hi & 255) << 8))));
        float d1 = float(as_type<half>((ushort)(((lo >> 8) & 255) | (((hi >> 8) & 255) << 8))));
        float d2 = float(as_type<half>((ushort)(((lo >> 16) & 255) | (((hi >> 16) & 255) << 8))));
        float d3 = float(as_type<half>((ushort)((lo >> 24) | ((hi >> 24) << 8))));
        acc[0] = fma(d0, p0 - Sb, acc[0]); acc[1] = fma(d1, p1 - Sb, acc[1]);
        acc[2] = fma(d2, p2 - Sb, acc[2]); acc[3] = fma(d3, p3 - Sb, acc[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll")
        for (int p = 0; p < 28; p++) v[p] = vn[p];
    }
    _Pragma("unroll")
    for (int k = 0; k < 4; k++) if (live && row0 + k < rows) y[row0 + k] = acc[k];
}
