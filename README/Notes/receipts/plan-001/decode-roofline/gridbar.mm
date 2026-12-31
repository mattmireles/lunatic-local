// Time of one grid-wide barrier in a persistent kernel (all threadgroups resident).
// Usage: gridbar <path.metal> [groups=64] [threads=1024] [iters=2000]
#import <Metal/Metal.h>
#include <libgen.h>
#include <cstdio>
#include <cstdlib>
int main(int argc, char** argv) {
  uint32_t groups = argc > 2 ? (uint32_t)atoi(argv[2]) : 64;
  uint32_t threads = argc > 3 ? (uint32_t)atoi(argv[3]) : 1024;
  uint32_t iters = argc > 4 ? (uint32_t)atoi(argv[4]) : 2000;
  NSError* err = nil;
  NSString* dir = [NSString stringWithFormat:@"%s", dirname(argv[0])];
  NSString* src = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:@"gridbar.metal"] encoding:NSUTF8StringEncoding error:&err];
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
  if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 1; }
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gridbar"] error:&err];
  if (!p) { fprintf(stderr, "pipeline: %s\n", err.description.UTF8String); return 1; }
  id<MTLBuffer> count = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
  id<MTLBuffer> sense = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
  id<MTLBuffer> out = [dev newBufferWithLength:(size_t)groups * 4096 options:MTLResourceStorageModeShared];
  id<MTLBuffer> cfg = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
  ((uint32_t*)cfg.contents)[0] = groups; ((uint32_t*)cfg.contents)[1] = iters;
  id<MTLCommandQueue> q = [dev newCommandQueue];
  double best = 1e9;
  for (int r = -2; r < 6; r++) {
    memset(count.contents, 0, 4096); memset(sense.contents, 0, 4096);
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:p];
    [enc setBuffer:count offset:0 atIndex:0]; [enc setBuffer:sense offset:0 atIndex:1]; [enc setBuffer:out offset:0 atIndex:2]; [enc setBuffer:cfg offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "status %ld %s\n", (long)cmd.status, cmd.error.description.UTF8String); return 2; }
    double ns = (cmd.GPUEndTime - cmd.GPUStartTime) / iters * 1e9;
    if (r >= 0 && ns < best) best = ns;
  }
  printf("%s groups=%u threads=%u: %.0f ns per grid barrier (best of 6, %u barriers); max tg threads %d\n", dev.name.UTF8String, groups, threads, best, iters, (int)p.maxTotalThreadsPerThreadgroup);
  return 0;
}
