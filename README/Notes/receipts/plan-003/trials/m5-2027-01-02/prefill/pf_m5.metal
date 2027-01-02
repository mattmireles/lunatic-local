// M5 prefill only. PTQ1_0 GGUF layout pinned to Prism b12397-30256a2.
// Requires K % 128 == 0, N % 32 == 0, M % 128 == 0.
// pf N/32 x M/128 (128 threads), pf64 N/32 x M/64 (64 threads). x is post-rotation half [M,K].
// Each group dequantizes one 32 output x 128 weight tile (8.25 KiB of
// threadgroup storage). Four simdgroups reuse it over 128 input rows.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// bit positions 2*i = (((byte * 3^i) & 255) * 3) >> 8, before subtracting 1.
constant ushort pf_trit_lut[256] = {
      0,   0, 256, 512,  64, 320, 576, 128, 384, 640,  16, 272, 528,  80, 336, 592,
    144, 400, 656,  32,  32, 288, 544,  96, 352, 608, 160, 416, 672,   4, 260, 516,
     68, 324, 580, 132, 388, 644,  20, 276, 276, 532,  84, 340, 596, 148, 404, 660,
     36, 292, 548, 100, 356, 612, 164, 420, 676,   8, 264, 520, 520,  72, 328, 584,
    136, 392, 648,  24, 280, 536,  88, 344, 600, 152, 408, 664,  40, 296, 552, 552,
    104, 360, 616, 168, 424, 680,   1, 257, 513,  65, 321, 577, 129, 385, 641,  17,
    273, 529,  81,  81, 337, 593, 145, 401, 657,  33, 289, 545,  97, 353, 609, 161,
    417, 673,   5, 261, 517,  69, 325, 325, 581, 133, 389, 645,  21, 277, 533,  85,
    341, 597, 149, 405, 661,  37, 293, 549, 101, 357, 357, 613, 165, 421, 677,   9,
    265, 521,  73, 329, 585, 137, 393, 649,  25, 281, 537,  89, 345, 601, 601, 153,
    409, 665,  41, 297, 553, 105, 361, 617, 169, 425, 681,   2, 258, 514,  66, 322,
    578, 130, 130, 386, 642,  18, 274, 530,  82, 338, 594, 146, 402, 658,  34, 290,
    546,  98, 354, 610, 162, 162, 418, 674,   6, 262, 518,  70, 326, 582, 134, 390,
    646,  22, 278, 534,  86, 342, 598, 150, 406, 406, 662,  38, 294, 550, 102, 358,
    614, 166, 422, 678,  10, 266, 522,  74, 330, 586, 138, 394, 650, 650,  26, 282,
    538,  90, 346, 602, 154, 410, 666,  42, 298, 554, 106, 362, 618, 170, 426, 682,
};

template<uint size>
inline void pf_impl(device const uchar *w, device const half *x, device float *y,
                    uint4 dims, uint2 g, uint t, uint sg, threadgroup half *tile) {
    constexpr int stride = 132;
    const uint K = dims.x, N = dims.y;
    const uint n0 = g.x * 32, m0 = g.y * size + sg * 32;
    const uint p = t % 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using A = tensor<threadgroup half, dextents<int,2>, tensor_inline>;
    using B = tensor<device half, dextents<int,2>, tensor_inline>;
    auto accum = op.get_destination_cooperative_tensor<A, B, float>();
    #pragma unroll
    for (ushort i = 0; i < accum.get_capacity(); ++i)
        if (accum.is_valid_element(i)) accum[i] = 0.0f;

    for (uint b = 0; b < K / 128; ++b) {
        if (b != 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint r = t / 4; r < 32; r += size / 4) {
            device const uchar *block = w + ((n0 + r) * (K / 128) + b) * 28;
            uchar4 lo = *reinterpret_cast<device const uchar4 *>(block + p * 4);
            uchar2 hi = *reinterpret_cast<device const uchar2 *>(block + 16 + p * 2);
            ushort4 a(pf_trit_lut[lo.x], pf_trit_lut[lo.y], pf_trit_lut[lo.z], pf_trit_lut[lo.w]);
            ushort2 h(pf_trit_lut[hi.x], pf_trit_lut[hi.y]);
            ushort2 q(pf_trit_lut[block[24]], pf_trit_lut[block[25]]);
            half d = *reinterpret_cast<device const half *>(block + 26);
            threadgroup half *out = tile + r * 132;
            #pragma unroll
            for (ushort i = 0; i < 5; ++i) {
                *reinterpret_cast<threadgroup half4 *>(out + i * 16 + p * 4) =
                    (half4((a >> (2*i)) & 3) - 1.0h) * d;
                *reinterpret_cast<threadgroup half2 *>(out + 80 + i * 8 + p * 2) =
                    (half2((h >> (2*i)) & 3) - 1.0h) * d;
            }
            *reinterpret_cast<threadgroup half2 *>(out + 120 + p * 2) =
                (half2((q >> (2*p)) & 3) - 1.0h) * d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        A weights(tile, dextents<int,2>(128,32), array<int,2>{1,stride});
        B acts(const_cast<device half *>(x + m0*K + 128*b), dextents<int,2>(128,32),
               array<int,2>{1,int(K)});
        op.run(weights, acts, accum);
    }
    #pragma unroll
    for (ushort i = 0; i < accum.get_capacity(); ++i) {
        if (accum.is_valid_element(i)) {
            auto xy = accum.get_multidimensional_index(i);
            y[(m0 + uint(xy[0])) * N + n0 + uint(xy[1])] = accum[i];
        }
    }
}

kernel void pf_ref(device const uchar *w [[buffer(0)]],
               device const half *x [[buffer(1)]],
               device float *y [[buffer(2)]],
               constant uint4 &dims [[buffer(3)]],
               uint2 g [[threadgroup_position_in_grid]],
               uint t [[thread_index_in_threadgroup]],
               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half tile[32 * 132];
    pf_impl<128>(w,x,y,dims,g,t,sg,tile);
}

kernel void pf_ref64(device const uchar *w [[buffer(0)]],
               device const half *x [[buffer(1)]],
               device float *y [[buffer(2)]],
               constant uint4 &dims [[buffer(3)]],
               uint2 g [[threadgroup_position_in_grid]],
               uint t [[thread_index_in_threadgroup]],
               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half tile[32 * 132];
    pf_impl<64>(w,x,y,dims,g,t,sg,tile);
}

// N=64 output rows per threadgroup as two 32-row matmul2d(32,32,128) ops per
// simdgroup sharing the decoded 64x128 weight tile and the same activation
// block: halves activation traffic and WG count vs pf_ref.
kernel void pf_n64(device const uchar *w [[buffer(0)]],
                   device const half *x [[buffer(1)]],
                   device float *y [[buffer(2)]],
                   constant uint4 &dims [[buffer(3)]],
                   uint2 g [[threadgroup_position_in_grid]],
                   uint t [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int stride = 132;
    threadgroup half tile[64 * 132];
    const uint K = dims.x, N = dims.y;
    const uint n0 = g.x * 64, m0 = g.y * 128 + sg * 32;
    const uint p = t % 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using A = tensor<threadgroup half, dextents<int,2>, tensor_inline>;
    using B = tensor<device half, dextents<int,2>, tensor_inline>;
    auto acc0 = op.get_destination_cooperative_tensor<A, B, float>();
    auto acc1 = op.get_destination_cooperative_tensor<A, B, float>();
    #pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
        if (acc1.is_valid_element(i)) acc1[i] = 0.0f;
    }

    for (uint b = 0; b < K / 128; ++b) {
        if (b != 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint r = t / 4; r < 64; r += 32) {
            if (n0 + r >= N) { continue; }
            device const uchar *block = w + ((n0 + r) * (K / 128) + b) * 28;
            uchar4 lo = *reinterpret_cast<device const uchar4 *>(block + p * 4);
            uchar2 hi = *reinterpret_cast<device const uchar2 *>(block + 16 + p * 2);
            ushort4 a(pf_trit_lut[lo.x], pf_trit_lut[lo.y], pf_trit_lut[lo.z], pf_trit_lut[lo.w]);
            ushort2 h(pf_trit_lut[hi.x], pf_trit_lut[hi.y]);
            ushort2 q(pf_trit_lut[block[24]], pf_trit_lut[block[25]]);
            half d = *reinterpret_cast<device const half *>(block + 26);
            threadgroup half *out = tile + r * 132;
            #pragma unroll
            for (ushort i = 0; i < 5; ++i) {
                *reinterpret_cast<threadgroup half4 *>(out + i * 16 + p * 4) =
                    (half4((a >> (2*i)) & 3) - 1.0h) * d;
                *reinterpret_cast<threadgroup half2 *>(out + 80 + i * 8 + p * 2) =
                    (half2((h >> (2*i)) & 3) - 1.0h) * d;
            }
            *reinterpret_cast<threadgroup half2 *>(out + 120 + p * 2) =
                (half2((q >> (2*p)) & 3) - 1.0h) * d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        A w0(tile, dextents<int,2>(128,32), array<int,2>{1,stride});
        A w1(tile + 32 * stride, dextents<int,2>(128,32), array<int,2>{1,stride});
        B acts(const_cast<device half *>(x + m0*K + 128*b), dextents<int,2>(128,32),
               array<int,2>{1,int(K)});
        op.run(w0, acts, acc0);
        op.run(w1, acts, acc1);
    }
    #pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            auto xy = acc0.get_multidimensional_index(i);
            y[(m0 + uint(xy[0])) * N + n0 + uint(xy[1])] = acc0[i];
            if (acc1.is_valid_element(i)) {
                auto xy1 = acc1.get_multidimensional_index(i);
                y[(m0 + uint(xy1[0])) * N + n0 + 32u + uint(xy1[1])] = acc1[i];
            }
        }
    }
}

// Sequential N=64 variant: one 8.25 KiB weight tile (pf_ref occupancy),
// two 32-row matmul2d ops per K block; the second op reuses the same activation
// pointer from L1/L2. Extra barriers trade against halved activation DRAM traffic.
kernel void pf_n64_seq(device const uchar *w [[buffer(0)]],
                       device const half *x [[buffer(1)]],
                       device float *y [[buffer(2)]],
                       constant uint4 &dims [[buffer(3)]],
                       uint2 g [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int stride = 132;
    threadgroup half tile[32 * 132];
    const uint K = dims.x, N = dims.y;
    const uint n0 = g.x * 64, m0 = g.y * 128 + sg * 32;
    const uint p = t % 4;
    const uint r = t / 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using A = tensor<threadgroup half, dextents<int,2>, tensor_inline>;
    using B = tensor<device half, dextents<int,2>, tensor_inline>;
    auto acc0 = op.get_destination_cooperative_tensor<A, B, float>();
    auto acc1 = op.get_destination_cooperative_tensor<A, B, float>();
    #pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
        if (acc1.is_valid_element(i)) acc1[i] = 0.0f;
    }
    for (uint b = 0; b < K / 128; ++b) {
        #pragma unroll
        for (uint ph = 0; ph < 2; ++ph) {
            if (b != 0 || ph != 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint row_abs = n0 + ph * 32 + r;
            if (row_abs < N) {
                device const uchar *block = w + (row_abs * (K / 128) + b) * 28;
                uchar4 lo = *reinterpret_cast<device const uchar4 *>(block + p * 4);
                uchar2 hi = *reinterpret_cast<device const uchar2 *>(block + 16 + p * 2);
                ushort4 a(pf_trit_lut[lo.x], pf_trit_lut[lo.y], pf_trit_lut[lo.z], pf_trit_lut[lo.w]);
                ushort2 h(pf_trit_lut[hi.x], pf_trit_lut[hi.y]);
                ushort2 q(pf_trit_lut[block[24]], pf_trit_lut[block[25]]);
                half d = *reinterpret_cast<device const half *>(block + 26);
                threadgroup half *out = tile + r * 132;
                #pragma unroll
                for (ushort i = 0; i < 5; ++i) {
                    *reinterpret_cast<threadgroup half4 *>(out + i * 16 + p * 4) =
                        (half4((a >> (2*i)) & 3) - 1.0h) * d;
                    *reinterpret_cast<threadgroup half2 *>(out + 80 + i * 8 + p * 2) =
                        (half2((h >> (2*i)) & 3) - 1.0h) * d;
                }
                *reinterpret_cast<threadgroup half2 *>(out + 120 + p * 2) =
                    (half2((q >> (2*p)) & 3) - 1.0h) * d;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            A wt(tile, dextents<int,2>(128,32), array<int,2>{1,stride});
            B acts(const_cast<device half *>(x + m0*K + 128*b), dextents<int,2>(128,32),
                   array<int,2>{1,int(K)});
            if (ph == 0) { op.run(wt, acts, acc0); } else { op.run(wt, acts, acc1); }
        }
    }
    #pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            auto xy = acc0.get_multidimensional_index(i);
            y[(m0 + uint(xy[0])) * N + n0 + uint(xy[1])] = acc0[i];
            if (acc1.is_valid_element(i)) {
                auto xy1 = acc1.get_multidimensional_index(i);
                y[(m0 + uint(xy1[0])) * N + n0 + 32u + uint(xy1[1])] = acc1[i];
            }
        }
    }
}
