// Chain one kernel of a .metal file `dispatches` times with buffer barriers.
// Usage: normvar2 <source.metal> <kernel> <threads> [dispatches=1000] [check]
// `check` prints O[0..3] and V[0] so two kernels' reduction orders can be compared.
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: normvar2 src.metal kernel threads [dispatches] [check]\n"); return 2; }
  uint32_t threads = (uint32_t)atoi(argv[3]);
  uint32_t m = argc > 4 ? (uint32_t)atoi(argv[4]) : 1000;
  bool check = argc > 5;
  NSError* err = nil;
  NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithFormat:@"%s", argv[1]] encoding:NSUTF8StringEncoding error:&err];
  if (!src) { fprintf(stderr, "read: %s\n", err.description.UTF8String); return 1; }
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
  if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 1; }
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithFormat:@"%s", argv[2]]] error:&err];
  if (!p) { fprintf(stderr, "pipeline: %s\n", err.description.UTF8String); return 1; }
  const uint32_t n = 2560;
  id<MTLBuffer> bufs[6];
  for (int i = 0; i < 6; i++) {
    bufs[i] = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
    for (uint32_t k = 0; k < 16384; k++) ((float*)bufs[i].contents)[k] = 0.01f * (float)(k % 17);
  }
  struct Pc { uint32_t op, n; float p0, p1; uint32_t a0, a1, a2; } pc = {23u, n, 1e-6f, 0.f, 0u, 4096u, 0u};
  id<MTLBuffer> pcb = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
  memcpy(pcb.contents, &pc, sizeof(pc));
  id<MTLCommandQueue> q = [dev newCommandQueue];
  double best = 1e9;
  for (int r = -3; r < 8; r++) {
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    for (uint32_t i = 0; i < m; i++) {
      [enc setComputePipelineState:p];
      for (int b = 0; b < 6; b++) [enc setBuffer:bufs[b] offset:0 atIndex:b];
      [enc setBuffer:pcb offset:0 atIndex:30];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "status %ld %s\n", (long)cmd.status, cmd.error.description.UTF8String); return 2; }
    double us = (cmd.GPUEndTime - cmd.GPUStartTime) / m * 1e6;
    if (r >= 0 && us < best) best = us;
  }
  float* O = (float*)bufs[4].contents; float* V = (float*)bufs[3].contents;
  printf("%s %s threads=%u: %.2f us per dispatch (best of 8)%s O[0..3]=%.9g %.9g %.9g %.9g V[0..1]=%.9g %.9g\n", dev.name.UTF8String, argv[2], threads, best,
         check ? " --" : "", O[4096], O[4097], O[4098], O[4099], V[0], V[1]);
  return 0;
}
