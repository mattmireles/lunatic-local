#include <metal_stdlib>
using namespace metal;
typedef vec<half, 8> h8;

// FP16 storage, FP32 accumulate matrix multiply in 64x64x32 tiles, one
// threadgroup of 512 threads per 64x64 output tile, 16 simdgroups each owning a
// 16x16 block (a 2x2 grid of 8x8 simdgroup matrices). Shared tiles are stored as
// panels of eight columns so that every 8x8 simdgroup load is contiguous.
// A plain reference kernel for the sustained matmul rate of one GPU.
kernel void matmul(const device half *A [[buffer(0)]], const device half *B [[buffer(1)]],
                   device half *C [[buffer(2)]], constant uint3 &mnk [[buffer(3)]],
                   uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint BM = 64, BN = 64, BK = 32;
    const uint M = mnk.x, N = mnk.y, K = mnk.z;
    threadgroup float sa[BK * BM];    // [k / 8][row][8]
    threadgroup float sb[BN * BK];    // [n / 8][k][8]
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++) for (uint j = 0; j < 2; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    const uint sg_row = sg >> 2, sg_col = sg & 3;
    const uint row0 = g.x * BM, col0 = g.y * BN;
    for (uint k0 = 0; k0 < K; k0 += BK) {
        // A tile: BM rows x BK columns, 2048 halves, 4 per thread as half4 is 512 threads x half4
        for (uint t = tid; t < BM * BK / 8; t += 512) {
            uint r = t / 4, c8 = (t % 4) * 8;
            uint gr = row0 + r;
            h8 v = 0;
            if (gr < M) v = *(const device h8 *)(A + gr * K + k0 + c8);
            for (uint e = 0; e < 8; e++) sa[c8 * BM + r * 8 + e] = float(v[e]);
        }
        for (uint t = tid; t < BN * BK / 8; t += 512) {
            uint n8 = (t >> 5) * 8, r = t & 31u;   // eight panels of 32 k rows, one h8 of n each row
            h8 v = 0;
            if (k0 + r < K) v = *(const device h8 *)(B + (k0 + r) * N + col0 + n8);
            for (uint e = 0; e < 8; e++) sb[n8 * BK + r * 8 + e] = float(v[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sa + kk * BM + (sg_row * 16 + 0) * 8);
            simdgroup_load(a1, sa + kk * BM + (sg_row * 16 + 8) * 8);
            simdgroup_load(b0, sb + (sg_col * 16 + 0) * BK + kk * 8);
            simdgroup_load(b1, sb + (sg_col * 16 + 8) * BK + kk * 8);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; i++) for (uint j = 0; j < 2; j++) {
        threadgroup float out[64];
        simdgroup_store(acc[i][j], out);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r0 = sg_row * 16 + i * 8, c0 = sg_col * 16 + j * 8;
        for (uint t = lane; t < 64; t += 32) {
            uint gr = row0 + r0 + t / 8, gc = col0 + c0 + t % 8;
            if (gr < M && gc < N) C[gr * N + gc] = out[t];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
