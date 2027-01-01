// How many 256-thread threadgroups of this GPU run at once? Each thread walks a dependent
// pointer chain (each hop's address comes from the previous load), so one threadgroup
// finishes in about `hops` x memory latency however many others run beside it. Grids up to
// that concurrency take the same time; larger grids take proportionally longer.
// Args: [tg=256] [hops=64] [regs=0] [maxGroups=160]
// `regs` keeps that many float4 values live across every hop (register pressure).
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

static NSString* kSrc = @R"METAL(#include <metal_stdlib>
using namespace metal;
kernel void chase(device const uint *x [[buffer(0)]], device uint *out [[buffer(1)]],
                  constant uint &hops [[buffer(2)]], constant uint &span [[buffer(3)]],
                  uint tid [[thread_index_in_threadgroup]], uint gid [[threadgroup_position_in_grid]]) {
  threadgroup uint slm[4096];                      // 16 KiB, indexed only up to the requested size
  uint i = (gid * 256u + tid) * 7u % span;
  uint4 a = uint4(0u), b = uint4(0u), c = uint4(0u), d = uint4(0u), e = uint4(0u), f = uint4(0u);
  for (uint h = 0; h < hops; ++h) {
    uint v = x[i];
    i = (i + v) % span;
    slm[tid] = v;
  }
  uint s = slm[(tid + 1u) & 255u];
  if (i == 0xdeadbeefu) out[1 + gid] = i + a.x + b.y + c.z + d.w + e.x + f.y + s;
}
kernel void chase_fat(device const uint *x [[buffer(0)]], device uint *out [[buffer(1)]],
                     constant uint &hops [[buffer(2)]], constant uint &span [[buffer(3)]],
                     uint tid [[thread_index_in_threadgroup]], uint gid [[threadgroup_position_in_grid]]) {
  threadgroup uint slm[4096];
  uint i = (gid * 256u + tid) * 7u % span;
  float4 r[12];
  for (uint j = 0; j < 12u; ++j) r[j] = float4(float(j), float(tid & 3u), 0.5f, 1.5f);
  for (uint h = 0; h < hops; ++h) {
    uint v = x[i];
    r[h % 12u] = fma(r[(h + 1u) % 12u], float4(float(v & 7u)), r[h % 12u]);
    i = (i + v) % span;
    slm[tid] = v;
  }
  float4 s = r[0] + r[1] + r[2] + r[3] + r[4] + r[5] + r[6] + r[7] + r[8] + r[9] + r[10] + r[11];
  if (i + as_type<uint>(s.x) + slm[(tid + 1u) & 255u] == 0xdeadbeefu) out[1 + gid] = i;
}
)METAL";

int main(int argc, char** argv) {
  uint32_t tg = argc > 1 ? atoi(argv[1]) : 256;
  uint32_t hops = argc > 2 ? atoi(argv[2]) : 64;
  uint32_t slmKiB = argc > 3 ? atoi(argv[3]) : 16;   // threadgroup memory each WG touches
  uint32_t maxGroups = argc > 4 ? atoi(argv[4]) : 160;
  const uint32_t span = 1u << 22;              // 16 Mi of uint = 64 MiB, larger than any cache
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  NSError* err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:kSrc options:nil error:&err];
  if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 1; }
  id<MTLFunction> fn = [lib newFunctionWithName:(slmKiB >= 100) ? @"chase_fat" : @"chase"];
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!p) { fprintf(stderr, "pipeline: %s\n", err.description.UTF8String); return 1; }
  id<MTLBuffer> buf = [dev newBufferWithLength:(size_t)span * 4 options:MTLResourceStorageModeShared];
  id<MTLBuffer> out = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
  id<MTLBuffer> cb = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
  uint32_t* x = (uint32_t*)buf.contents;
  for (uint32_t i = 0; i < span; ++i) x[i] = 1u + (i * 2654435761u % 1023u);
  uint32_t* args = (uint32_t*)cb.contents; args[0] = hops; args[1] = span - 1024u;
  id<MTLCommandQueue> q = [dev newCommandQueue];
  // the kernel indexes only 256 words; request the real footprint with setThreadgroupMemoryLength
  printf("%s tg=%u hops=%u slm=%uKiB%s: per-threadgroup time vs grid\n", dev.name.UTF8String, tg, hops, slmKiB % 100, slmKiB >= 100 ? " (fat registers)" : "");
  for (uint32_t g = 5; g <= maxGroups; g += (g < 40 ? 5 : 20)) {
    double best = 1e9;
    for (int r = 0; r < 5; ++r) {
      id<MTLCommandBuffer> cmd = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:p];
      [enc setBuffer:buf offset:0 atIndex:0]; [enc setBuffer:out offset:0 atIndex:1];
      [enc setBuffer:cb offset:0 atIndex:2]; [enc setBuffer:cb offset:4 atIndex:3];
      [enc setThreadgroupMemoryLength:(slmKiB % 100) * 1024 atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake(g, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
      [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
      best = std::min(best, cmd.GPUEndTime - cmd.GPUStartTime);
    }
    printf("  groups=%3u: %8.1f us  (%.2f us per threadgroup)\n", g, best * 1e6, best * 1e6 / g);
  }
  return 0;
}
