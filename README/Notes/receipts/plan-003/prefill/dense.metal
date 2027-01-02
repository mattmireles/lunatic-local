// Standalone device-resident 4096^3 half by half -> float NAX calibration.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

template<int m, int n, int sg>
inline void dense_gemm(device half *a, device half *b, device float *c, uint2 tile) {
    constexpr int k = 4096;
    constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(
        m,n,int(metal::dynamic_extent),false,true,false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<descriptor, execution_simdgroups<sg>> op;
    using H = tensor<device half, dextents<int,2>, tensor_inline>;
    const uint i = tile.y * m, j = tile.x * n;
    H lhs(a + i*k, dextents<int,2>(k,m), array<int,2>{1,k});
    H rhs(b + j*k, dextents<int,2>(k,n), array<int,2>{1,k});
    auto acc = op.template get_destination_cooperative_tensor<H,H,float>();
    op.run(lhs,rhs,acc);
    #pragma unroll
    for (ushort u = 0; u < acc.get_capacity(); ++u) {
        if (acc.is_valid_element(u)) {
            auto xy = acc.get_multidimensional_index(u);
            c[(i+uint(xy[1]))*k+j+uint(xy[0])] = acc[u];
        }
    }
}

#define GEMM(NAME,M,N,SG) \
kernel void NAME(device half *a [[buffer(0)]], device half *b [[buffer(1)]], \
                 device float *c [[buffer(2)]], uint2 tile [[threadgroup_position_in_grid]]) { \
    dense_gemm<M,N,SG>(a,b,c,tile); \
}
GEMM(dense64,64,64,4)
GEMM(dense128,128,128,8)
