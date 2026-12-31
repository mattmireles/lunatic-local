// Cost of a single-threadgroup norm kernel when it follows a wide matvec-sized
// dispatch (the Lunatic decode pattern: down/o projection -> ADD_RMS_NORM_QUANT).
// wide: 320 threadgroups x 512 threads streaming ~14 MiB (a 2560x9728 Q4_K down projection).
// n256: faithful replica of elementwise.metal case 23 with its fixed 256-thread group.
// nT:   same math with T threads per group (different reduction order; timing only).
// Usage: widechain [iterations=200] [mode=wide|n256|n512|n1024|n1024nb|epi] [bar=1]
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static NSString* kSrc = @"#include <metal_stdlib>\nusing namespace metal;\n"
"struct Pc { uint op; uint n; float p0; float p1; uint a0; uint a1; uint a2; };\n"
"kernel void wide(const device uint4 *w [[buffer(0)]], device float *out [[buffer(1)]], constant uint &groups [[buffer(2)]],\n"
"                 uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint3 ts [[threads_per_threadgroup]]) {\n"
"  uint nt = ts.x;\n"
"  uint4 a = 0;\n"
"  // ~14 MiB over `groups` threadgroups: each threadgroup streams 14MiB/groups/16 uint4\n"
"  uint per = (14u * 1024u * 64u) / groups;\n"
"  uint base = g.x * per;\n"
"  for (uint i = t; i < per; i += nt) a ^= w[base + i];\n"
"  if ((a.x ^ a.y ^ a.z ^ a.w) == 0xdeadbeefu) out[g.x] = 1.0f;\n"
"}\n"
"kernel void n256(device float *A [[buffer(0)]], device float *B [[buffer(1)]], device float *W [[buffer(2)]], device float *V [[buffer(3)]], device float *O [[buffer(4)]],\n"
"                 device const float *Y_add [[buffer(5)]], constant Pc &pc [[buffer(30)]],\n"
"                 uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]]) {\n"
"  threadgroup float sm[8];\n"
"  float acc = 0.0f;\n"
"  for (uint i = t; i < pc.n; i += 256u) { float v = A[pc.a2 + i] + Y_add[pc.a2 + i]; A[pc.a2 + i] = v; acc = fma(v, v, acc); }\n"
"  acc = simd_sum(acc);\n"
"  if (lane == 0u) sm[warp] = acc;\n"
"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"  float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);\n"
"  float scale = rsqrt(tot / float(pc.n) + pc.p0);\n"
"  uint n_grp = pc.n >> 5u;\n"
"  for (uint grp = warp; grp < n_grp; grp += 8u) {\n"
"    uint i = grp * 32u + lane;\n"
"    float y = A[pc.a2 + i] * scale * W[i];\n"
"    O[pc.a1 + i] = y;\n"
"    float amax = simd_max(fabs(y));\n"
"    float d = amax * (1.0f / 127.0f);\n"
"    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;\n"
"    int q0 = clamp(int(rint(y * inv)), -127, 127);\n"
"    int q1 = simd_shuffle_xor(q0, 1u);\n"
"    int q2 = simd_shuffle_xor(q0, 2u);\n"
"    int q3 = simd_shuffle_xor(q1, 2u);\n"
"    if ((lane & 3u) == 0u) { uint pk = (uint(q0) & 0xFFu) | ((uint(q1) & 0xFFu) << 8u) | ((uint(q2) & 0xFFu) << 16u) | ((uint(q3) & 0xFFu) << 24u); B[grp * 8u + (lane >> 2u)] = as_type<float>(pk); }\n"
"    if (lane == 0u) V[grp] = d;\n"
"  }\n"
"}\n"
"kernel void nT(device float *A [[buffer(0)]], device float *B [[buffer(1)]], device float *W [[buffer(2)]], device float *V [[buffer(3)]], device float *O [[buffer(4)]],\n"
"               device const float *Y_add [[buffer(5)]], constant Pc &pc [[buffer(30)]],\n"
"               uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]], uint3 ts [[threads_per_threadgroup]], uint ws [[simdgroups_per_threadgroup]]) {\n"
"  threadgroup float sm[32];\n"
"  float acc = 0.0f;\n"
"  for (uint i = t; i < pc.n; i += ts.x) { float v = A[pc.a2 + i] + Y_add[pc.a2 + i]; A[pc.a2 + i] = v; acc = fma(v, v, acc); }\n"
"  acc = simd_sum(acc);\n"
"  if (lane == 0u) sm[warp] = acc;\n"
"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"  float tot = 0.0f;\n"
"  for (uint w4 = 0; w4 < ws; w4 += 4u) { float s4 = sm[w4]; if (w4 + 1u < ws) s4 += sm[w4 + 1u]; if (w4 + 2u < ws) s4 += sm[w4 + 2u]; if (w4 + 3u < ws) s4 += sm[w4 + 3u]; tot += s4; }\n"
"  float scale = rsqrt(tot / float(pc.n) + pc.p0);\n"
"  uint n_grp = pc.n >> 5u;\n"
"  for (uint grp = warp; grp < n_grp; grp += ws) {\n"
"    uint i = grp * 32u + lane;\n"
"    float y = A[pc.a2 + i] * scale * W[i];\n"
"    O[pc.a1 + i] = y;\n"
"    float amax = simd_max(fabs(y));\n"
"    float d = amax * (1.0f / 127.0f);\n"
"    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;\n"
"    int q0 = clamp(int(rint(y * inv)), -127, 127);\n"
"    int q1 = simd_shuffle_xor(q0, 1u);\n"
"    int q2 = simd_shuffle_xor(q0, 2u);\n"
"    int q3 = simd_shuffle_xor(q1, 2u);\n"
"    if ((lane & 3u) == 0u) { uint pk = (uint(q0) & 0xFFu) | ((uint(q1) & 0xFFu) << 8u) | ((uint(q2) & 0xFFu) << 16u) | ((uint(q3) & 0xFFu) << 24u); B[grp * 8u + (lane >> 2u)] = as_type<float>(pk); }\n"
"    if (lane == 0u) V[grp] = d;\n"
"  }\n"
"}\n";

int main(int argc, char** argv) {
  uint32_t iters = argc > 1 ? (uint32_t)atoi(argv[1]) : 200;
  const char* mode = argc > 2 ? argv[2] : "wide";
  uint32_t threads = argc > 3 ? (uint32_t)atoi(argv[3]) : 256;
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  NSError* err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:kSrc options:nil error:&err];
  if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 1; }
  id<MTLComputePipelineState> pw = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"wide"] error:&err];
  id<MTLComputePipelineState> pn = !strcmp(mode, "n256") ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"n256"] error:&err]
                                                         : [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"nT"] error:&err];
  if (!pw || (!strcmp(mode, "n256") && !pn)) { fprintf(stderr, "pipeline: %s\n", err.description.UTF8String); return 1; }
  const uint32_t n = 2560, groups = 320;
  id<MTLBuffer> w = [dev newBufferWithLength:(14u << 20) options:MTLResourceStorageModeShared];
  id<MTLBuffer> bufs[6];
  for (int i = 0; i < 6; i++) { bufs[i] = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared]; memset(bufs[i].contents, 1, 65536); }
  id<MTLBuffer> gb = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
  ((uint32_t*)gb.contents)[0] = groups;
  struct Pc { uint32_t op, n; float p0, p1; uint32_t a0, a1, a2; } pc = {23u, n, 1e-6f, 0.f, 0u, 4096u, 0u};
  id<MTLBuffer> pcb = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
  memcpy(pcb.contents, &pc, sizeof(pc));
  id<MTLCommandQueue> q = [dev newCommandQueue];
  double best = 1e9;
  for (int r = -3; r < 8; r++) {
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    for (uint32_t i = 0; i < iters; i++) {
      [enc setComputePipelineState:pw];
      [enc setBuffer:w offset:0 atIndex:0];
      [enc setBuffer:bufs[0] offset:0 atIndex:1];
      [enc setBuffer:gb offset:0 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
      if (!getenv("WIDE_NOBAR")) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      if (!strcmp(mode, "wide")) continue;
      [enc setComputePipelineState:pn];
      [enc setBuffer:bufs[0] offset:0 atIndex:0];
      [enc setBuffer:bufs[1] offset:0 atIndex:1];
      [enc setBuffer:bufs[2] offset:0 atIndex:2];
      [enc setBuffer:bufs[3] offset:0 atIndex:3];
      [enc setBuffer:bufs[4] offset:0 atIndex:4];
      [enc setBuffer:bufs[5] offset:0 atIndex:5];
      [enc setBuffer:pcb offset:0 atIndex:30];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "status %ld %s\n", (long)cmd.status, cmd.error.description.UTF8String); return 2; }
    double us = (cmd.GPUEndTime - cmd.GPUStartTime) / iters * 1e6;
    if (r >= 0) printf("%s %s t=%u: %.2f us per iteration\n", dev.name.UTF8String, mode, threads, us);
  }
  return 0;
}
