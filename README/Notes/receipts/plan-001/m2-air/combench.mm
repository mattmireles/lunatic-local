// Does the K-quant matvec's per-block compute starve its loads on this GPU?
// Same access pattern as latbench (each lane: one 8-byte load per iteration,
// 576 x 256 thread), but each loaded value feeds the matvec's per-block math
// (two rows' worth of nibble unpack, activation loads, dot products) instead
// of an XOR. `depth` = how many iterations' loads are in flight per lane.
// Args: [tg=256] [groups=576] [regionKiB=20] [depth=1] [variant=c]
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

static NSString* kSrc = @R"METAL(#include <metal_stdlib>
using namespace metal;
// One "row block" of math: what gemv_kq does for one 32-weight block of one row.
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
#define GEN(NAME, D, V)                                                           \
kernel void NAME(const device uchar *x [[buffer(0)]], device uint *out [[buffer(1)]], \
                 constant uint &region [[buffer(2)]], constant uint4 &cfg [[buffer(3)]], \
                 uint tid [[thread_index_in_threadgroup]], uint gid [[threadgroup_position_in_grid]], \
                 uint lid [[thread_index_in_simdgroup]]) { \
  const device uchar *base = x + (size_t)cfg.x + ((size_t)cfg.y << 32) + (size_t)gid * region; \
  const uint per = 8u, step = cfg.z * per, n = region / step;                        \
  float4 acc0 = 0.0f, acc1 = 0.0f;                                                  \
  threadgroup float4 sh[256];                                                       \
  float4 a0 = float4((float)(lid & 1u), 0.25f, 0.5f, 0.75f);                         \
  sh[tid] = a0;                                                                     \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                  \
  uint2 v[D];                                                                       \
  uint k = 0;                                                                       \
  for (; k + D <= n; k += D) {                                                      \
    for (uint j = 0; j < D; ++j)                                                    \
      v[j] = *reinterpret_cast<device const uint2*>(base + (k + j) * step + tid * per); \
    if (V == 0u) { for (uint j = 0; j < D; ++j) acc0.x += (float)(v[j].x ^ v[j].y); continue; } \
    for (uint j = 0; j < D; ++j) {                                                  \
      float4 r0 = block_dot(v[j], sh, tid + k + j);                       \
      float4 r1 = block_dot(v[j] ^ 0x0F0F0F0Fu, sh, tid * 3u + k + j);    \
      acc0 = fma(r0.xxxx, a0, acc0);                                                \
      acc1 = fma(r1.xxxx, a0.wzyx, acc1);                                           \
    }                                                                               \
  }                                                                                 \
  for (; k < n; ++k) { uint2 u = *reinterpret_cast<device const uint2*>(base + k * step + tid * per); acc0.x += (float)(u.x); } \
  uint s = as_type<uint>(acc0.x + acc0.y + acc0.z + acc0.w + acc1.x + acc1.y + acc1.z + acc1.w); \
  if (s == 0xdeadbeefu) out[1 + gid] = s;                                           \
}
GEN(rc_1, 1u, 1u) GEN(rc_2, 2u, 1u) GEN(rc_3, 3u, 1u) GEN(rc_4, 4u, 1u) GEN(rc_6, 6u, 1u) GEN(rc_8, 8u, 1u)
GEN(rx_1, 1u, 0u) GEN(rx_2, 2u, 0u) GEN(rx_4, 4u, 0u)
)METAL";

int main(int argc, char** argv) {
  uint32_t tg = argc > 1 ? atoi(argv[1]) : 256;
  uint32_t groups = argc > 2 ? atoi(argv[2]) : 576;
  double regionKiB = argc > 3 ? atof(argv[3]) : 20.0;
  uint32_t depth = argc > 4 ? atoi(argv[4]) : 1;
  const char* variant = argc > 5 ? argv[5] : "c";
  if (tg != 256) { fprintf(stderr, "tg must be 256 (threadgroup array size)\n"); return 1; }
  size_t step = (size_t)tg * 8, region = (size_t)(regionKiB * 1024.0);
  region -= region % (step * depth);
  size_t per_dispatch = region * groups;
  const size_t kBuf = (size_t)1536 << 20;
  const int nd = (int)(kBuf / 2 / per_dispatch);
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  NSError* err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:kSrc options:nil error:&err];
  if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 1; }
  char fname[64]; snprintf(fname, sizeof fname, "%s_%u", strcmp(variant, "c") == 0 ? "rc" : "rx", depth);
  id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithFormat:@"%s", fname]];
  if (!fn) { fprintf(stderr, "no function %s\n", fname); return 1; }
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!p) { fprintf(stderr, "pipeline: %s\n", err.description.UTF8String); return 1; }
  id<MTLBuffer> buf = [dev newBufferWithLength:kBuf options:MTLResourceStorageModeShared];
  id<MTLBuffer> out = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
  id<MTLBuffer> cb = [dev newBufferWithLength:(size_t)nd * 64 options:MTLResourceStorageModeShared];
  memset(buf.contents, 1, kBuf);
  id<MTLCommandQueue> q = [dev newCommandQueue];
  const int reps = 7; double vals[reps];
  size_t cursor = 0;
  for (int r = -2; r < reps; ++r) {
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:p];
    size_t bytes_done = 0;
    for (int d = 0; d < nd; ++d) {
      uint32_t* args = (uint32_t*)((uint8_t*)cb.contents + d * 64);
      args[0] = (uint32_t)region; args[2] = (uint32_t)(cursor & 0xffffffffu); args[3] = (uint32_t)(cursor >> 32); args[4] = tg;
      [enc setBuffer:buf offset:0 atIndex:0]; [enc setBuffer:out offset:0 atIndex:1];
      [enc setBuffer:cb offset:d * 64 atIndex:2]; [enc setBuffer:cb offset:d * 64 + 8 atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
      cursor = (cursor + per_dispatch) % kBuf;
      bytes_done += per_dispatch;
    }
    [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "cmd status %ld err %s\n", (long)cmd.status, cmd.error ? cmd.error.description.UTF8String : "-"); return 2; }
    if (r < 0) continue;
    vals[r] = (double)bytes_done / (cmd.GPUEndTime - cmd.GPUStartTime) / 1e9;
  }
  std::sort(vals, vals + reps);
  printf("%s %s tg=%u groups=%u region=%.1fKiB depth=%u: median %.1f GB/s (best %.1f, min %.1f)\n",
         dev.name.UTF8String, strcmp(variant, "c") == 0 ? "matvec-math" : "xor        ", tg, groups, region / 1024.0, depth, vals[reps / 2], vals[reps - 1], vals[0]);
  return 0;
}
