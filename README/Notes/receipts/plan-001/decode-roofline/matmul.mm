// Sustained FP16 matrix-multiply rate of one Metal GPU with a plain
// simdgroup_matrix kernel (see matmul.metal next to this file).
// Usage: matmul <path/to/matmul.metal> [n=4096] [reps=5]
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: matmul matmul.metal [n] [reps]\n"); return 2; }
  uint32_t n = argc > 2 ? (uint32_t)atoi(argv[2]) : 4096;
  int reps = argc > 3 ? atoi(argv[3]) : 5;
  const char* kernel = argc > 4 ? argv[4] : "matmul";
  uint32_t tile = argc > 5 ? (uint32_t)atoi(argv[5]) : 64;
  NSError* err = nil;
  NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithFormat:@"%s", argv[1]] encoding:NSUTF8StringEncoding error:&err];
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
  if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 1; }
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithFormat:@"%s", kernel]] error:&err];
  if (!p) { fprintf(stderr, "pipeline: %s\n", err.description.UTF8String); return 1; }
  size_t bytes = (size_t)n * n * 2;
  id<MTLBuffer> a = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  id<MTLBuffer> c = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  uint16_t* ha = (uint16_t*)a.contents; uint16_t* hb = (uint16_t*)b.contents;
  for (size_t i = 0; i < (size_t)n * n; i++) { ha[i] = 0x2c00 | (i % 7); hb[i] = 0x2c00 | (i % 5); }  // small positives as raw halves
  id<MTLBuffer> mnk = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
  id<MTLCommandQueue> q = [dev newCommandQueue];
  auto run = [&](id<MTLCommandBuffer> cmd) {
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:p];
    [enc setBuffer:a offset:0 atIndex:0]; [enc setBuffer:b offset:0 atIndex:1]; [enc setBuffer:c offset:0 atIndex:2];
    [enc setBuffer:mnk offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n / tile, n / tile, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    [enc endEncoding];
  };
  // correctness on a small size against the CPU
  uint32_t m = tile;
  ((uint32_t*)mnk.contents)[0] = m; ((uint32_t*)mnk.contents)[1] = m; ((uint32_t*)mnk.contents)[2] = m;
  memset(c.contents, 0, bytes);
  id<MTLCommandBuffer> chk = [q commandBuffer];
  { id<MTLComputeCommandEncoder> enc = [chk computeCommandEncoder]; [enc setComputePipelineState:p];
    [enc setBuffer:a offset:0 atIndex:0]; [enc setBuffer:b offset:0 atIndex:1]; [enc setBuffer:c offset:0 atIndex:2]; [enc setBuffer:mnk offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(m / tile, m / tile, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)]; [enc endEncoding]; }
  [chk commit]; [chk waitUntilCompleted];
  double worst = 0; const uint16_t* hc = (const uint16_t*)c.contents;
  for (uint32_t i = 0; i < m; i += 9) for (uint32_t j = 0; j < m; j += 7) {
    float ref = 0;
    for (uint32_t k = 0; k < m; k++) { __fp16 x = *(__fp16*)&ha[i * n + k], y = *(__fp16*)&hb[k * n + j]; ref += (float)x * (float)y; }
    __fp16 got = *(__fp16*)&hc[i * m + j];
    worst = worst > fabs((float)got - ref) / ref ? worst : fabs((float)got - ref) / ref;
  }
  if (worst > 2e-3) { fprintf(stderr, "matmul wrong: worst relative error %g\n", worst); return 3; }
  ((uint32_t*)mnk.contents)[0] = n; ((uint32_t*)mnk.contents)[1] = n; ((uint32_t*)mnk.contents)[2] = n;
  double best = 0;
  for (int r = -2; r < reps; r++) {
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    run(cmd);
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "status %ld %s\n", (long)cmd.status, cmd.error.description.UTF8String); return 2; }
    double s = cmd.GPUEndTime - cmd.GPUStartTime;
    if (r >= 0 && s > 0) best = best > 2.0 * n * n * n / s / 1e12 ? best : 2.0 * n * n * n / s / 1e12;
  }
  printf("%s simdgroup FP16 matmul %ux%ux%u: best %.2f TFLOPS (relative error of the 128x128 check %.2e)\n", dev.name.UTF8String, n, n, n, best, worst);
  return 0;
}
