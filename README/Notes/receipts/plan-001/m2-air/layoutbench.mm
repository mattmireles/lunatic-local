// Does the K-quant matvec's weight layout hold it back on this GPU? The real kernel gives one
// threadgroup 16 rows at once (rows of 144 B per 256-weight block, 128 B of codes then 16 B of
// params per block); each lane reads 8 B of codes and a 16 B params word per iteration, from
// two rows. This runs the same bytes either in that row-strided layout or contiguous per
// threadgroup, same grid, same loads per lane, and reports GB/s for each.
// Args: [groups=576] [blocksPerRow=10] [variant=c|r|rp|m|mp] [depth=1]
//   c  = contiguous per WG, one 8-byte load per lane per iteration (reference)
//   r  = row-strided, 8-byte code load + 16-byte broadcast params load per lane per iteration, two rows
//   rp = r with the params left out
//   m  = row-strided with the matvec block math per iteration
//   mp = m with the params left out
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

static NSString* kSrc = @R"METAL(#include <metal_stdlib>
using namespace metal;
inline float4 block_dot(uint2 qw, threadgroup const float4 *sh, uint idx) {
  float4 wl0 = float4(as_type<uchar4>(qw.x & 0x0F0F0F0Fu));
  float4 wl1 = float4(as_type<uchar4>(qw.y & 0x0F0F0F0Fu));
  float4 wh0 = float4(as_type<uchar4>((qw.x >> 4u) & 0x0F0F0F0Fu));
  float4 wh1 = float4(as_type<uchar4>((qw.y >> 4u) & 0x0F0F0F0Fu));
  float4 al0 = sh[idx & 255u], al1 = sh[(idx + 17u) & 255u], ah0 = sh[(idx + 34u) & 255u], ah1 = sh[(idx + 51u) & 255u];
  float4 pl = fma(wl1, al1, wl0 * al0);
  float4 ph = fma(wh1, ah1, wh0 * ah0);
  return float4((pl.x + pl.y) + (pl.z + pl.w), (ph.x + ph.y) + (ph.z + ph.w), 0.0f, 0.0f);
}
#define GEN(NAME, V, MATH)                                                         \
kernel void NAME(const device uchar *xx [[buffer(0)]], device uint *out [[buffer(1)]], \
                 constant uint &blocks [[buffer(2)]], constant uint2 &base [[buffer(3)]], \
                 uint tid [[thread_index_in_threadgroup]], uint gid [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]]) { \
  const device uchar *x = xx + (size_t)base.x + ((size_t)base.y << 32);             \
  threadgroup half2 big[(V == 6u) ? 136 * 17u : 1u];                                   \
  threadgroup float4 sh[256];                                                      \
  sh[tid] = float4((float)(lane & 1u), 0.25f, 0.5f, 0.75f);                         \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                  \
  const uint row_bytes = blocks * 144u;                                             \
  const uint wg_bytes = 16u * row_bytes;                                            \
  float4 acc0 = 0.0f, acc1 = 0.0f;                                                  \
  if (V == 6u || V == 7u) { big[tid % 136u] = half2(1.0h, 0.0h); threadgroup_barrier(mem_flags::mem_threadgroup); }                          \
  if (V == 0u) {                                                                    \
    /* contiguous: 8 bytes per lane per iteration, wg_bytes / step iterations */      \
    const device uchar *base = x + (size_t)gid * wg_bytes;                           \
    for (uint off = tid * 8u; off < wg_bytes; off += 256u * 8u) {                    \
      uint2 u = *reinterpret_cast<device const uint2*>(base + off);                  \
      acc0.x += (float)(u.x ^ u.y);                                                 \
    }                                                                               \
  } else {                                                                          \
    /* row-strided: warp w takes rows 2w and 2w+1; half-warp h takes blocks h, h+2, ...; lane sub16 reads its 8 B of codes */ \
    const uint sub16 = lane & 15u, h = lane >> 4u;                                   \
    const uint row0 = gid * 16u + warp * 2u;                                        \
    const uint n_it = (blocks - h + 1u) >> 1u;                                      \
    for (uint j = 0u; j < n_it; ++j) {                                              \
      const uint b = h + 2u * j;                                                    \
      const uint c0 = (row0 * row_bytes) + b * 128u + sub16 * 8u;                   \
      uint2 q0 = *reinterpret_cast<device const uint2*>(x + c0);                    \
      uint2 q1 = uint2(0u); uint4 p0 = uint4(0u), p1 = uint4(0u);                   \
      if (V != 3u && V != 5u && V != 7u) {                                                     \
        p0 = *reinterpret_cast<device const uint4*>(x + row0 * row_bytes + blocks * 128u + b * 16u); \
        p1 = *reinterpret_cast<device const uint4*>(x + (row0 + 1u) * row_bytes + blocks * 128u + b * 16u); \
      }                                                                             \
      q1 = *reinterpret_cast<device const uint2*>(x + c0 + row_bytes);               \
      if (MATH == 0u) {                                                             \
        acc0.x += (float)(q0.x ^ q0.y ^ p0.x ^ p0.y ^ p0.z ^ p0.w);                  \
        acc1.x += (float)(q1.x ^ q1.y ^ p1.x ^ p1.y ^ p1.z ^ p1.w);                 \
      } else {                                                                      \
        uint bi = (tid * 7u + j * 13u) % 136u;                                          \
        big[bi] += half2(half(float(q0.x & 1u)), 0.0h);                                \
        float4 r0 = block_dot(q0, sh, tid + j), r1 = block_dot(q1, sh, tid * 3u + j); \
        acc0 = fma(r0.xxxx, float4(float2(big[bi]), float2(big[(bi + 1u) % 136u])), acc0);                                          \
        acc1 = fma(r1.xxxx, sh[(tid + 7u) & 255u], acc1);                            \
      }                                                                             \
    }                                                                               \
  }                                                                                 \
  uint s = as_type<uint>(acc0.x + acc0.y + acc0.z + acc0.w + acc1.x + acc1.y + acc1.z + acc1.w); \
  if (s == 0xdeadbeefu) out[1 + gid] = s;                                           \
}
GEN(rs_c, 0u, 0u) GEN(rs_r, 1u, 0u) GEN(rs_rp, 3u, 0u) GEN(rs_m, 2u, 1u) GEN(rs_mp, 5u, 1u) GEN(rs_ms, 6u, 1u) GEN(rs_msp, 7u, 1u)
)METAL";

int main(int argc, char** argv) {
  uint32_t groups = argc > 1 ? atoi(argv[1]) : 576;
  uint32_t blocks = argc > 2 ? atoi(argv[2]) : 10;
  const char* variant = argc > 3 ? argv[3] : "r";
  const size_t row_bytes = blocks * 144, wg_bytes = 16 * row_bytes;
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  NSError* err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:kSrc options:nil error:&err];
  if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 1; }
  id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithFormat:@"rs_%s", variant]];
  if (!fn) { fprintf(stderr, "no function rs_%s\n", variant); return 1; }
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!p) { fprintf(stderr, "pipeline: %s\n", err.description.UTF8String); return 1; }
  // one dispatch = `groups` threadgroups over a contiguous run of 16 * groups rows; consecutive
  // dispatches slide through a large buffer so nothing is cached
  size_t per_dispatch = (size_t)groups * wg_bytes;
  const size_t kBuf = (size_t)1536 << 20;
  uint32_t nd = (uint32_t)(kBuf / per_dispatch);
  id<MTLBuffer> buf = [dev newBufferWithLength:(size_t)nd * per_dispatch options:MTLResourceStorageModeShared];
  id<MTLBuffer> out = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
  id<MTLBuffer> cb = [dev newBufferWithLength:(size_t)nd * 32 options:MTLResourceStorageModeShared];
  uint8_t* cbp = (uint8_t*)cb.contents;
  memset(buf.contents, 1, buf.length);
  id<MTLCommandQueue> q = [dev newCommandQueue];
  const int reps = 7; double vals[reps];
  for (int r = -2; r < reps; ++r) {
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:p];
    [enc setBuffer:buf offset:0 atIndex:0]; [enc setBuffer:out offset:0 atIndex:1];
    for (uint32_t d = 0; d < nd; ++d) {
      uint32_t* a = (uint32_t*)((uint8_t*)cb.contents + d * 32);
      size_t off = (size_t)d * per_dispatch;
      a[0] = blocks; a[1] = groups; a[2] = (uint32_t)(off & 0xffffffffu); a[3] = (uint32_t)(off >> 32);
      [enc setBuffer:cb offset:d * 32 atIndex:2];
      [enc setBuffer:cb offset:d * 32 + 8 atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "cmd status %ld err %s\n", (long)cmd.status, cmd.error ? cmd.error.description.UTF8String : "-"); return 2; }
    if (r < 0) continue;
    vals[r] = (double)((size_t)nd * per_dispatch) / (cmd.GPUEndTime - cmd.GPUStartTime) / 1e9;
  }
  std::sort(vals, vals + reps);
  printf("%s rs_%-2s groups=%u blocks/row=%u (%.0f KiB per WG): median %.1f GB/s (best %.1f, min %.1f)\n",
         dev.name.UTF8String, variant, groups, blocks, wg_bytes / 1024.0, vals[reps / 2], vals[reps - 1], vals[0]);
  return 0;
}
