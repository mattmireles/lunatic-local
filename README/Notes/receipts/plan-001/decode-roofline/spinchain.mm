// Dependent-chain handshake microbenchmark (see spinchain.metal).
// Usage: spinchain [groups=320] [per=2867] [threads=256] [stages=60] [runs=50]
#import <Metal/Metal.h>
#include <libgen.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
  uint32_t groups = argc > 1 ? (uint32_t)atoi(argv[1]) : 320;
  uint32_t per = argc > 2 ? (uint32_t)atoi(argv[2]) : 2867;
  uint32_t threads = argc > 3 ? (uint32_t)atoi(argv[3]) : 256;
  uint32_t stages = argc > 4 ? (uint32_t)atoi(argv[4]) : 60;
  uint32_t runs = argc > 5 ? (uint32_t)atoi(argv[5]) : 50;
  NSError* err = nil;
  NSString* dir = [NSString stringWithFormat:@"%s", dirname(argv[0])];
  NSString* src = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:@"spinchain.metal"] encoding:NSUTF8StringEncoding error:&err];
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
  if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 1; }
  id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stage_spin"] error:&err];
  id<MTLComputePipelineState> pb = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stage_bar"] error:&err];
  if (!ps || !pb) { fprintf(stderr, "pipeline: %s\n", err.description.UTF8String); return 1; }
  id<MTLBuffer> w = [dev newBufferWithLength:(size_t)groups * per * 16 options:MTLResourceStorageModeShared];
  memset(w.contents, 1, (size_t)groups * per * 16);
  id<MTLBuffer> x = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
  id<MTLBuffer> cnt = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
  id<MTLBuffer> done = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
  id<MTLBuffer> shapeb = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
  id<MTLCommandQueue> q = [dev newCommandQueue];
  const char* modes[3] = {"bar", "spin", "nobar"};
  double best[3] = {1e9, 1e9, 1e9};
  uint32_t ref[2] = {0, 0};
  uint32_t mismatches = 0;
  for (uint32_t r = 0; r < runs; r++) {
    for (int m = 0; m < 3; m++) {
      memset(x.contents, 0, 4096);
      memset(cnt.contents, 0, 4096);
      memset(done.contents, 0, 4096);
      id<MTLCommandBuffer> cmd = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      for (uint32_t i = 0; i < stages; i++) {
        ((uint32_t*)shapeb.contents)[0] = groups; ((uint32_t*)shapeb.contents)[1] = i; ((uint32_t*)shapeb.contents)[2] = per;
        if (m == 1) {
          [enc setComputePipelineState:ps];
          [enc setBuffer:w offset:0 atIndex:0]; [enc setBuffer:x offset:0 atIndex:1];
          [enc setBuffer:cnt offset:0 atIndex:2]; [enc setBuffer:done offset:0 atIndex:3];
          [enc setBuffer:shapeb offset:0 atIndex:4];
        } else {
          [enc setComputePipelineState:pb];
          [enc setBuffer:w offset:0 atIndex:0]; [enc setBuffer:x offset:0 atIndex:1]; [enc setBuffer:shapeb offset:0 atIndex:4];
        }
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        if (m == 0) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      }
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "status %ld %s\n", (long)cmd.status, cmd.error.description.UTF8String); return 2; }
      double us = (cmd.GPUEndTime - cmd.GPUStartTime) / stages * 1e6;
      if (r > 0 && us < best[m]) best[m] = us;
      float v = ((float*)x.contents)[((stages - 1) & 1) * groups];
      uint32_t bits; memcpy(&bits, &v, 4);
      if (m == 0) ref[r & 1] = bits;
      else if (bits != ref[r & 1]) mismatches++;
    }
  }
  printf("%s groups=%u per=%u threads=%u stages=%u: bar %.2f us/stage | spin %.2f us/stage | nobar %.2f us/stage | spin+nobar value mismatches vs bar: %u of %u\n",
         dev.name.UTF8String, groups, per, threads, stages, best[0], best[1], best[2], mismatches, 2 * (runs - 1));
  return mismatches ? 3 : 0;
}
