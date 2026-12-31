// Streaming-read roofline for one Metal GPU: unit-stride uint4 reads over a
// large shared buffer, GPU-timestamped. Reports GB/s per run.
// Usage: memstream [GiB=4] [threadgroup threads=512] [threadgroups=1024]
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

static NSString* kSrc = @"#include <metal_stdlib>\nusing namespace metal;\n"
    "kernel void rd(const device uint4 *x [[buffer(0)]], device uint4 *out [[buffer(1)]],\n"
    "               constant uint32_t &count [[buffer(2)]], constant uint32_t &nt [[buffer(3)]],\n"
    "               uint2 gp [[thread_position_in_grid]]) {\n"
    "  const uint tid = gp.x;\n"
    "  uint4 a = 0, b = 0, c = 0, d = 0;\n"
    "  uint n4 = nt * 4u;\n"
    "  for (uint i = tid; i < count; i += n4) {\n"
    "    a ^= x[i];\n"
    "    if (i + nt < count) b ^= x[i + nt];\n"
    "    if (i + 2u * nt < count) c ^= x[i + 2u * nt];\n"
    "    if (i + 3u * nt < count) d ^= x[i + 3u * nt];\n"
    "  }\n"
    "  if ((a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w) == 0xdeadbeefu) out[1] = a;\n"
    "}\n";

int main(int argc, char** argv) {
  size_t gib1000 = argc > 1 ? (size_t)(atof(argv[1]) * 1024) : 4 * 1024;
  uint32_t tg = argc > 2 ? (uint32_t)atoi(argv[2]) : 512;
  uint32_t groups = argc > 3 ? (uint32_t)atoi(argv[3]) : 1024;
  size_t gib = gib1000 >> 10; size_t bytes = (size_t)((double)gib1000 / 1024.0 * 1073741824.0);
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  NSError* err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:kSrc options:nil error:&err];
  if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 1; }
  id<MTLFunction> fn = [lib newFunctionWithName:@"rd"];
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!p) { fprintf(stderr, "pipeline: %s\n", err.description.UTF8String); return 1; }
  id<MTLBuffer> buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  id<MTLBuffer> out = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
  id<MTLBuffer> cb = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
  memset(buf.contents, 1, bytes);
  uint32_t* args = (uint32_t*)cb.contents;
  args[0] = (uint32_t)(bytes / 16);
  args[1] = tg * groups;
  id<MTLCommandQueue> q = [dev newCommandQueue];
  double best = 0, sum = 0;
  const int reps = 7;
  double vals[16];
  for (int r = -2; r < reps; r++) {
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:p];
    [enc setBuffer:buf offset:0 atIndex:0];
    [enc setBuffer:out offset:0 atIndex:1];
    [enc setBuffer:cb offset:0 atIndex:2];
    [enc setBuffer:cb offset:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    fflush(stdout);
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "cmd status %ld err %s\n", (long)cmd.status, cmd.error ? cmd.error.description.UTF8String : "-"); return 2; }
    if (r < 0) continue;
    double s = (cmd.GPUEndTime - cmd.GPUStartTime);
    double gbs = bytes / s / 1e9;
    vals[r] = gbs;
    best = std::max(best, gbs);
    sum += gbs;
  }
  std::sort(vals, vals + reps);
  printf("%s tg=%u groups=%u threads=%u GiB=%zu: median %.1f GB/s  best %.1f GB/s  min %.1f GB/s\n",
         dev.name.UTF8String, tg, groups, tg * groups, gib, vals[reps / 2], best, vals[0]);
  return 0;
}
