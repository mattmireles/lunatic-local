// Fixed cost of one dependent dispatch boundary on a Metal GPU: a chain of M
// single-threadgroup kernels over a small vector, each reading the previous
// one's output. With a buffer barrier between dispatches (the ordering Lunatic
// uses) and, for reference, without (incorrect for real data, launch cost only).
// Usage: chain [elements=2560] [dispatches=1000] [threads=256] [mode=bar|nobar|tg]
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
  uint32_t n = argc > 1 ? (uint32_t)atoi(argv[1]) : 2560;
  uint32_t m = argc > 2 ? (uint32_t)atoi(argv[2]) : 1000;
  uint32_t tg = argc > 3 ? (uint32_t)atoi(argv[3]) : 256;
  const char* mode = argc > 4 ? argv[4] : "bar";
  bool bar = !strcmp(mode, "bar"), tgsync = !strcmp(mode, "tg");
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  NSError* err = nil;
  NSString* src = [NSString stringWithFormat:
      @"#include <metal_stdlib>\nusing namespace metal;\n"
      "kernel void k(device float *x [[buffer(0)]], device float *y [[buffer(1)]], constant uint &n [[buffer(2)]], uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroups_per_grid]], uint3 tgsize [[threads_per_threadgroup]]) {\n"
      "  float a = x[t];\n"
      "  for (uint i = t + tgsize.x; i < n; i += tgsize.x) a += x[i] * 1.0001f;\n"
      "  y[t] = a;\n"
      "}\n"];
  id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
  if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 1; }
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:&err];
  id<MTLBuffer> x = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
  id<MTLBuffer> y = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
  id<MTLBuffer> cb = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
  *(uint32_t*)cb.contents = n;
  id<MTLCommandQueue> q = [dev newCommandQueue];
  double best = 1e9, med[8];
  for (int r = -2; r < 6; r++) {
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    MTLSize gs = MTLSizeMake(1, 1, 1), ts = MTLSizeMake(tg, 1, 1);
    double g0 = 0;
    for (uint32_t i = 0; i < m; i++) {
      [enc setComputePipelineState:p];
      [enc setBuffer:x offset:0 atIndex:0];
      [enc setBuffer:y offset:0 atIndex:1];
      [enc setBuffer:cb offset:0 atIndex:2];
      [enc dispatchThreadgroups:gs threadsPerThreadgroup:ts];
      if (bar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "status %ld %s\n", (long)cmd.status, cmd.error.description.UTF8String); return 2; }
    if (r >= 0) {
      double us = (cmd.GPUEndTime - cmd.GPUStartTime) / (m - 1) * 1e6;
      med[r] = us;
      if (us < best) best = us;
    }
  }
  printf("%s n=%u tg=%u mode=%s: per dispatch %.2f us (best), last run %.2f us\n", dev.name.UTF8String, n, tg, mode, best, med[5]);
  return 0;
}
