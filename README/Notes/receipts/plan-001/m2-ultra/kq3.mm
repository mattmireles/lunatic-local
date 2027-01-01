// gemv_kq Q4_K loop variants for one GPU. Derived from the m2-air lane's kqbench.mm (same
// synthetic data in the engine's sidecar layout, random Q8 activations). The block math is the
// engine's, verbatim in operation order; what varies is how many blocks and rows a lane keeps
// in flight, how the staged activations are converted, and (for the ablations only) which
// parts of the block are removed. With LUNATIC_KQ_CHECK=1 every variant is compared bit for bit
// against the engine's geometry (R = 2, P = 1, AM = 0, TG = 256, no ablation).
//   KQ2_ROWS  rows per lane (1, 2 = engine, 4)
//   KQ2_PREF  blocks in flight per lane (1 = engine, 2, 3, 4)
//   KQ2_AM    0 = engine staging (half2, converted to float on each use); 1 = float staging
//   KQ2_TG    threads per threadgroup (engine: 256)
//   KQ2_NB    blocks of 256 weights per row (10 = K 2560, 16 = K 4096, 36 = K 9216)
//   KQ2_RING  distinct weight sets rotated per dispatch (1 = the same matrix again and again,
//             which sits in the system cache on an Ultra; 40 x 13 MB forces a DRAM read)
//   KQ2_ABL   ablation bits, timing only: 1 no threadgroup activation loads, 2 no nibble
//             unpack / uchar -> float, 4 no dot product / scaled accumulate, 8 no scale
//             extraction, 16 distinct output buffer per dispatch (no write-after-write order)
// Args: [variant=stock|engine[:PATH]] [rows=9216] [reps=128]
// `engine[:PATH]` runs the real shader file with the engine's specialization for this shape.
#import <Metal/Metal.h>
#include <fstream>
#include <sstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static uint32_t rng(uint64_t& x) { x ^= x << 13u; x ^= x >> 7u; x ^= x << 17u; return (uint32_t)x; }
static uint32_t envu(const char* k, uint32_t d) { const char* v = getenv(k); return v ? (uint32_t)atoi(v) : d; }

;

int main(int argc, char** argv) {
  const char* variant = argc > 1 ? argv[1] : "stock";
  uint32_t rows_arg = argc > 2 ? (uint32_t)atoi(argv[2]) : 9216;
  uint32_t reps = argc > 3 ? (uint32_t)atoi(argv[3]) : 128;
  uint32_t R = envu("KQ2_ROWS", 2), P = envu("KQ2_PREF", 1), AM = envu("KQ2_AM", 0);
  uint32_t TG = envu("KQ2_TG", 256), sc = envu("KQ2_SC", 0), nb = envu("KQ2_NB", 10), ring = envu("KQ2_RING", 1), abl = envu("KQ2_ABL", 0);
  BOOL engine = (strncmp(variant, "engine", 6) == 0);
  uint32_t rows_per_tg = (TG / 32u) * (engine ? 2u : R);
  uint32_t groups = rows_arg / rows_per_tg;
  uint32_t rows = groups * rows_per_tg;
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  NSError* err = nil;
  NSString* src; NSString* fn_name;
  NSString* defs = [NSString stringWithFormat:@"#define ROWS %uu\n#define PREF %uu\n#define AMODE %uu\n#define NBC %uu\n#define ABL %uu\n#define SCC %uu\n#define TGS %uu\n#define DQ %uu\n", R, P, AM, nb, abl, sc, TG, envu("KQ2_DQ", 0)];
  if (engine) {
    const char* path = strchr(variant, ':') ? strchr(variant, ':') + 1 : "crates/vk/metal_shaders/gemv_kq.metal";
    NSString* body = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path] encoding:NSUTF8StringEncoding error:nil];
    if (!body) { fprintf(stderr, "cannot read %s\n", path); return 1; }
    src = [NSString stringWithFormat:@"#define SPEC_0 5u\n#define SPEC_1 128u\n#define SPEC_2 16u\n#define SPEC_3 1u\n#define SPEC_4 0u\n#define SPEC_5 %uu\n#define SPEC_6 %uu\n#define SPEC_7 0u\n#define SPEC_8 0u\n#define SPEC_7 %uu\n%@", nb, R > 1u ? 1u : 0u, envu("KQ2_SPEC7", 0), body];
    fn_name = @"main0";
  } else {
    std::ifstream kf("./kq3.metal");
    std::stringstream ss; ss << kf.rdbuf();
    src = [defs stringByAppendingString:[NSString stringWithUTF8String:ss.str().c_str()]];
    fn_name = @"kq3";
  }
  id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
  if (!lib) { fprintf(stderr, "compile: %.800s\n", err.description.UTF8String); return 1; }
  id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
  if (!fn) { fprintf(stderr, "no function\n"); return 1; }
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!p) { fprintf(stderr, "pipeline: %s\n", err.description.UTF8String); return 1; }

  uint64_t x = 0x1234567;
  size_t codes_bytes = (size_t)rows * nb * 128, params_bytes = (size_t)rows * nb * 16;
  std::vector<std::vector<uint8_t>> vc(ring), vp(ring);
  std::vector<id<MTLBuffer>> bc(ring), bp(ring);
  for (uint32_t s = 0; s < ring; ++s) {
    vc[s].resize(codes_bytes); vp[s].resize(params_bytes);
    for (auto& v : vc[s]) v = (uint8_t)rng(x);
    for (auto& v : vp[s]) v = (uint8_t)rng(x);
    for (size_t i = 0; i < params_bytes; i += 16) { uint16_t h[2] = {0x3c00, 0x1400}; memcpy(&vp[s][i], h, 4); } // d = 1.0, dmin = 0.00625
    bc[s] = [dev newBufferWithBytes:vc[s].data() length:codes_bytes options:MTLResourceStorageModeShared];
    bp[s] = [dev newBufferWithBytes:vp[s].data() length:params_bytes options:MTLResourceStorageModeShared];
  }
  std::vector<int> act(640); std::vector<float> asc(80);
  for (auto& v : act) v = (int)(rng(x) % 256) - 128;
  for (auto& v : asc) v = 0.001f * (float)(rng(x) % 1000 + 1);
  id<MTLBuffer> ba = [dev newBufferWithBytes:act.data() length:act.size() * 4 options:MTLResourceStorageModeShared];
  id<MTLBuffer> bs = [dev newBufferWithBytes:asc.data() length:asc.size() * 4 options:MTLResourceStorageModeShared];
  const uint32_t nout = (abl & 16u) ? 16u : 1u;
  std::vector<id<MTLBuffer>> outs;
  for (uint32_t i = 0; i < nout; ++i) outs.push_back([dev newBufferWithLength:(size_t)rows * 4 options:MTLResourceStorageModeShared]);
  id<MTLBuffer> pcb = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
  { struct { uint32_t a, b, c; } pc = { rows, nb, 640u }; memcpy(pcb.contents, &pc, engine ? 8 : 12); }
  id<MTLCommandQueue> q = [dev newCommandQueue];
  auto run = [&](id<MTLComputePipelineState> ps, uint32_t n) {
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:ba offset:0 atIndex:2]; [enc setBuffer:bs offset:0 atIndex:3];
    [enc setBuffer:pcb offset:0 atIndex:30];
    if (engine) {
      for (int i = 0; i < 4; ++i) { id<MTLBuffer> b = i == 0 ? bc[0] : (i == 1 ? bp[0] : (i == 2 ? ba : bs)); [enc setBuffer:b offset:0 atIndex:i + 8]; }
      for (int i = 5; i < 8; ++i) [enc setBuffer:outs[0] offset:0 atIndex:i];
    }
    for (uint32_t r = 0; r < n; ++r) {
      uint32_t s = r % ring;
      if (s != 0 || r == 0) {
        [enc setBuffer:bc[s] offset:0 atIndex:0]; [enc setBuffer:bp[s] offset:0 atIndex:1];
        if (engine) { [enc setBuffer:bc[s] offset:0 atIndex:8]; [enc setBuffer:bp[s] offset:0 atIndex:9]; }
      }
      [enc setBuffer:outs[nout > 1u ? (r % nout) : 0u] offset:0 atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG, 1, 1)];
    }
    [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "cmd err %s\n", cmd.error.description.UTF8String); exit(2); }
    return cmd.GPUEndTime - cmd.GPUStartTime;
  };
  double t0 = run(p, reps); (void)t0;
  double vals[9];
  for (int r = 0; r < 9; ++r) vals[r] = run(p, reps);
  std::sort(vals, vals + 9);
  double per = vals[4] / reps;
  double bytes = (double)(codes_bytes + params_bytes);
  printf("%s %-6s rows=%-6u tg=%-4u R=%u P=%u AM=%u sc=%u dq=%u abl=%-2u nb=%-2u ring=%-2u: %.1f us/dispatch, %.1f GB/s (best %.1f) | maxThreads/TG %lu, tgMem %lu\n",
         dev.name.UTF8String, engine ? "engine" : "kq3", rows, TG, R, P, AM, sc, envu("KQ2_DQ", 0), abl, nb, ring, per * 1e6, bytes / per / 1e9, bytes / (vals[0] / reps) / 1e9,
         (unsigned long)p.maxTotalThreadsPerThreadgroup, (unsigned long)p.staticThreadgroupMemoryLength);
  if (std::getenv("LUNATIC_KQ_CHECK") && (!engine || std::getenv("KQ2_REF_ENGINE"))) {
    if (std::getenv("KQ2_REF_ENGINE") && engine) {
      // reference = another build of the engine shader, same specialization, same inputs: compare bit for bit
      const char* rpath = std::getenv("KQ2_REF_ENGINE");
      NSString* rbody = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:rpath] encoding:NSUTF8StringEncoding error:nil];
      NSString* rsrc = [NSString stringWithFormat:@"#define SPEC_0 5u\n#define SPEC_1 128u\n#define SPEC_2 16u\n#define SPEC_3 1u\n#define SPEC_4 0u\n#define SPEC_5 %uu\n#define SPEC_6 %uu\n#define SPEC_7 0u\n#define SPEC_8 0u\n%@", nb, R > 1u ? 1u : 0u, rbody];
      id<MTLLibrary> rlib = [dev newLibraryWithSource:rsrc options:nil error:&err];
      id<MTLComputePipelineState> p2 = rlib ? [dev newComputePipelineStateWithFunction:[rlib newFunctionWithName:@"main0"] error:&err] : nil;
      if (!p2) { fprintf(stderr, "reference pipeline failed: %.300s\n", err.description.UTF8String); return 1; }
      std::vector<float> a(rows), b(rows);
      auto enc_fn = [&](id<MTLComputePipelineState> ps, id<MTLBuffer> out) {
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ps];
        for (int i = 0; i < 4; ++i) { id<MTLBuffer> bb = i == 0 ? bc[0] : (i == 1 ? bp[0] : (i == 2 ? ba : bs)); [enc setBuffer:bb offset:0 atIndex:i]; [enc setBuffer:bb offset:0 atIndex:i + 8]; }
        for (int i = 4; i < 8; ++i) [enc setBuffer:out offset:0 atIndex:i];
        [enc setBuffer:pcb offset:0 atIndex:30];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG, 1, 1)];
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
      };
      enc_fn(p2, outs[0]); memcpy(a.data(), outs[0].contents, rows * 4);
      enc_fn(p, outs[0]);  memcpy(b.data(), outs[0].contents, rows * 4);
      size_t bad = 0; double worst = 0;
      for (uint32_t i = 0; i < rows; ++i) { uint32_t ia, ib; memcpy(&ia, &a[i], 4); memcpy(&ib, &b[i], 4); if (ia != ib) { bad++; double d = fabs(a[i] - b[i]) / ((fabs((double)a[i]) > 1e-9) ? fabs((double)a[i]) : 1e-9); if (d > worst) worst = d; } }
      printf("  vs reference engine shader (%s): %zu of %u rows differ, worst rel %.3e\n", rpath, bad, rows, worst);
      return 0;
    }
    std::ifstream kf2("./kq3.metal");
    std::stringstream rs; rs << kf2.rdbuf();
    NSString* refsrc = [NSString stringWithFormat:@"#define ROWS 2u\n#define PREF 1u\n#define AMODE 0u\n#define NBC %uu\n#define ABL 0u\n#define SCC 0u\n#define TGS 256u\n#define DQ 0u\n%@", nb, [NSString stringWithUTF8String:rs.str().c_str()]];
    id<MTLLibrary> rlib = [dev newLibraryWithSource:refsrc options:nil error:&err];
    id<MTLComputePipelineState> p2 = rlib ? [dev newComputePipelineStateWithFunction:[rlib newFunctionWithName:@"kq3"] error:&err] : nil;
    if (!p2) { fprintf(stderr, "reference pipeline failed\n"); return 1; }
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:p2];
    [enc setBuffer:bc[0] offset:0 atIndex:0]; [enc setBuffer:bp[0] offset:0 atIndex:1]; [enc setBuffer:ba offset:0 atIndex:2]; [enc setBuffer:bs offset:0 atIndex:3];
    [enc setBuffer:outs[0] offset:0 atIndex:4]; [enc setBuffer:pcb offset:0 atIndex:30];
    [enc dispatchThreadgroups:MTLSizeMake(rows_arg / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
    std::vector<float> a(rows); memcpy(a.data(), outs[0].contents, rows * 4);
    run(p, 1); std::vector<float> b(rows); memcpy(b.data(), outs[0].contents, rows * 4);
    size_t bad = 0; double worst = 0;
    for (uint32_t i = 0; i < rows; ++i) { uint32_t ia, ib; memcpy(&ia, &a[i], 4); memcpy(&ib, &b[i], 4); if (ia != ib) { bad++; double d = fabs(a[i] - b[i]) / ((fabs((double)a[i]) > 1e-9) ? fabs((double)a[i]) : 1e-9); if (d > worst) worst = d; } }
    printf("  vs engine geometry: %zu of %u rows differ, worst rel %.3e\n", bad, rows, worst);
  }
  return 0;
}
