// Standalone device-resident 4096^3 half x half -> float simdgroup calibration.
// Layout C = A * B^T. 32x32 output per simdgroup. 64x64 and 64x128 tiles.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

template<uint n>
inline void dense_impl(device const half *a, device const half *b, device float *c,
                       uint2 grid, uint t, uint sg, threadgroup half *scratch) {
    constexpr uint dim=4096, stride=36, threads=n*2;
    uint m0 = grid.y*64, n0 = grid.x*n;
    uint si = sg % 2 * 32, sj = sg / 2 * 32;
    threadgroup half *sa = scratch, *sb = scratch + 64*stride;
    simdgroup_float8x8 accum[4][4];
    #pragma unroll
    for (uint i=0; i<4; ++i) {
        #pragma unroll
        for (uint j=0; j<4; ++j)
            accum[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    for (uint k0=0; k0<dim; k0+=32) {
        if (k0) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j=t; j<64*8; j+=threads) {
            *reinterpret_cast<threadgroup half4 *>(sa + (j/8)*stride + (j%8)*4) =
                *reinterpret_cast<device const half4 *>(a + (m0+j/8)*dim + k0 + (j%8)*4);
        }
        #pragma unroll
        for (uint j=t; j<n*8; j+=threads) {
            *reinterpret_cast<threadgroup half4 *>(sb + (j/8)*stride + (j%8)*4) =
                *reinterpret_cast<device const half4 *>(b + (n0+j/8)*dim + k0 + (j%8)*4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k=0; k<32; k+=8) {
            simdgroup_half8x8 ax[4];
            #pragma unroll
            for (uint i=0; i<4; ++i)
                simdgroup_load(ax[i],sa + (si+i*8)*stride + k,stride,ulong2(0),false);
            #pragma unroll
            for (uint j=0; j<4; ++j) {
                simdgroup_half8x8 bx;
                simdgroup_load(bx,sb + (sj+j*8)*stride + k,stride,ulong2(0),true);
                #pragma unroll
                for (uint i=0; i<4; ++i)
                    simdgroup_multiply_accumulate(accum[i][j],ax[i],bx,accum[i][j]);
            }
        }
    }
    #pragma unroll
    for (uint i=0; i<4; ++i) {
        #pragma unroll
        for (uint j=0; j<4; ++j)
            simdgroup_store(accum[i][j],c + (m0+si+i*8)*dim + n0+sj+j*8,dim);
    }
}
#define GEMM(NAME,N) \
kernel void NAME(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]], \
                 device float *c [[buffer(2)]], uint2 tile [[threadgroup_position_in_grid]], \
                 uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup half scratch[(64+N)*36]; \
    dense_impl<N>(a,b,c,tile,t,sg,scratch); \
}
GEMM(dense64,64)
GEMM(dense128,128)
