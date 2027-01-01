// Latency-hiding microbench for the K-quant matvec's access pattern on one GPU.
// Each threadgroup streams one contiguous region; every lane issues `depth`
// independent 8-byte loads before consuming them, as the matvec's lane would
// if it prefetched. Args: [tg=256] [groups=576] [regionKiB=20] [depth=1] [bytes=8]
// Reports GB/s (GPU-timestamped, median of 7 after 2 warmups).
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

static NSString* kSrc = @R"METAL(#include <metal_stdlib>
using namespace metal;
#define GEN(NAME, D, B)                                                          \
kernel void NAME(const device uchar *x [[buffer(0)]], device uint *out [[buffer(1)]], \
                 constant uint &region [[buffer(2)]], constant uint4 &cfg [[buffer(3)]], \
                 uint tid [[thread_index_in_threadgroup]], uint gid [[threadgroup_position_in_grid]]) { \
  const device uchar *base = x + (size_t)cfg.x + ((size_t)cfg.y << 32) + (size_t)gid * region;                             \
  const uint per = B;                                                              \
  const uint step = cfg.z * per;                                               \
  const uint n = region / step;                                                    \
  uint4 a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0, h = 0;                     \
  uint4 v[D];                                                                      \
  uint k = 0;                                                                      \
  for (; k + D <= n; k += D) {                                                     \
    for (uint j = 0; j < D; ++j) {                                                 \
      uint4 w = 0;                                                                 \
      if (B == 8) { uint2 u = *reinterpret_cast<device const uint2*>(base + (k + j) * step + tid * per); w = uint4(u.x, u.y, 0, 0); } \
      else { w = *reinterpret_cast<device const uint4*>(base + (k + j) * step + tid * per); } \
      v[j] = w;                                                                    \
    }                                                                              \
    for (uint j = 0; j < D; ++j) {                                                 \
      switch (j & 7) { case 0: a ^= v[j]; break; case 1: b ^= v[j]; break; case 2: c ^= v[j]; break; case 3: d ^= v[j]; break; \
                       case 4: e ^= v[j]; break; case 5: f ^= v[j]; break; case 6: g ^= v[j]; break; default: h ^= v[j]; break; } \
    }                                                                              \
  }                                                                                \
  for (; k < n; ++k) a.x ^= *reinterpret_cast<device const uint*>(base + k * step + tid * per); \
  uint s = a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w \
         ^ e.x ^ e.y ^ e.z ^ e.w ^ f.x ^ f.y ^ f.z ^ f.w ^ g.x ^ g.y ^ g.z ^ g.w ^ h.x ^ h.y ^ h.z ^ h.w; \
  if (s == 0xdeadbeefu) out[1 + gid] = s;                                          \
}
GEN(rd_1_8, 1u, 8u) GEN(rd_2_8, 2u, 8u) GEN(rd_3_8, 3u, 8u) GEN(rd_4_8, 4u, 8u) GEN(rd_6_8, 6u, 8u) GEN(rd_8_8, 8u, 8u)
GEN(rd_1_16, 1u, 16u) GEN(rd_2_16, 2u, 16u) GEN(rd_4_16, 4u, 16u) GEN(rd_8_16, 8u, 16u)
GEN(rd_1_4, 1u, 4u) GEN(rd_2_4, 2u, 4u) GEN(rd_4_4, 4u, 4u)
)METAL";

int main(int argc, char** argv) {
  uint32_t tg = argc > 1 ? atoi(argv[1]) : 256;
  uint32_t groups = argc > 2 ? atoi(argv[2]) : 576;
  double regionKiB = argc > 3 ? atof(argv[3]) : 20.0;
  uint32_t depth = argc > 4 ? atoi(argv[4]) : 1;
  uint32_t bytes = argc > 5 ? atoi(argv[5]) : 8;
  size_t step = (size_t)tg * bytes;
  size_t region = (size_t)(regionKiB * 1024.0);
  region -= region % (step * depth);
  if (region < step * depth) { fprintf(stderr, "region too small\n"); return 1; }
  size_t total = region * groups;
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  NSError* err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:kSrc options:nil error:&err];
  if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 1; }
  char fname[64]; snprintf(fname, sizeof fname, "rd_%u_%u", depth, bytes);
  id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithFormat:@"%s", fname]];
  if (!fn) { fprintf(stderr, "no function %s\n", fname); return 1; }
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!p) { fprintf(stderr, "pipeline: %s\n", err.description.UTF8String); return 1; }
  // Each dispatch streams `groups` x `region` bytes from a fresh offset of a 1.5 GiB
  // buffer, so nothing is served from cache; one command buffer holds 96 dispatches
  // (about 1 GiB), timed as a whole with GPU timestamps.
  const size_t kBuf = (size_t)1536 << 20;
  size_t per_dispatch = region * groups;
  const int nd = (int)(kBuf / 2 / per_dispatch);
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
      [enc setBuffer:buf offset:0 atIndex:0];
      [enc setBuffer:out offset:0 atIndex:1];
      [enc setBuffer:cb offset:d * 64 atIndex:2];
      [enc setBuffer:cb offset:d * 64 + 8 atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
      cursor = (cursor + per_dispatch) % kBuf;   // slide the window so regions are fresh
      bytes_done += per_dispatch;
    }
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "cmd status %ld err %s\n", (long)cmd.status, cmd.error ? cmd.error.description.UTF8String : "-"); return 2; }
    if (r < 0) continue;
    double s = cmd.GPUEndTime - cmd.GPUStartTime;
    vals[r] = (double)bytes_done / s / 1e9;
  }
  std::sort(vals, vals + reps);
  printf("%s tg=%u groups=%u region=%.1fKiB depth=%u bytes=%u dispatches=%d x %.1fMiB: median %.1f GB/s (best %.1f)  per-dispatch %.1f us\n",
         dev.name.UTF8String, tg, groups, region / 1024.0, depth, bytes, nd, per_dispatch / 1048576.0, vals[reps / 2], vals[reps - 1],
         vals[reps / 2] > 0 ? (double)per_dispatch / (vals[reps / 2] * 1e9) * 1e6 : 0.0);
  return 0;
}
