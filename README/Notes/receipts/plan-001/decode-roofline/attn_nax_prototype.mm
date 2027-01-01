// Driver for fa_nax.metal: correctness against a float CPU reference, then drained timing.
// Usage: fa fa_nax.metal [n_tok=512] [pos0=0] [ctx=pos0+n_tok] [reps=20]
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>
static uint16_t f2h(float x) { _Float16 h = (_Float16)x; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }

int main(int argc, char** argv) {
  @autoreleasepool {
    uint32_t n_tok = argc > 2 ? atoi(argv[2]) : 512;
    uint32_t pos0 = argc > 3 ? atoi(argv[3]) : 0;
    uint32_t ctx = argc > 4 ? atoi(argv[4]) : pos0 + n_tok;
    int reps = argc > 5 ? atoi(argv[5]) : 20;
    const uint32_t n_heads = 16, n_kv = 4, HD = 256;
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithFormat:@"%s", argv[1]] encoding:NSUTF8StringEncoding error:&err];
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion4_0;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 1; }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fa_nax"] error:&err];
    if (!p) { fprintf(stderr, "pipeline: %s\n", err.description.UTF8String); return 1; }

    std::vector<float> q((size_t)n_tok * n_heads * HD);
    std::vector<float> k((size_t)ctx * n_kv * HD), v((size_t)ctx * n_kv * HD);
    srand(7);
    auto frand = []() { return (rand() / (float)RAND_MAX - 0.5f); };
    for (auto& x : q) x = frand();
    for (auto& x : k) x = frand();
    for (auto& x : v) x = frand();
    float scale = 1.0f / sqrtf((float)HD);
    id<MTLBuffer> bq = [dev newBufferWithLength:q.size() * 4 options:MTLResourceStorageModeShared];
    memcpy(bq.contents, q.data(), q.size() * 4);
    auto pack = [&](const std::vector<float>& f) {
      id<MTLBuffer> b = [dev newBufferWithLength:f.size() * 2 options:MTLResourceStorageModeShared];
      uint16_t* h = (uint16_t*)b.contents;
      for (size_t i = 0; i < f.size(); ++i) h[i] = f2h(f[i]);
      return b;
    };
    id<MTLBuffer> bk = pack(k), bv = pack(v);
    id<MTLBuffer> bo = [dev newBufferWithLength:q.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bqh = [dev newBufferWithLength:q.size() * 2 options:MTLResourceStorageModeShared];
    uint32_t np[4] = {n_tok, n_heads, n_kv, ctx};
    uint32_t pp[2] = {pos0, 0}; memcpy(&pp[1], &scale, 4);
    id<MTLBuffer> bn = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared]; memcpy(bn.contents, np, 16);
    id<MTLBuffer> bdbg = [dev newBufferWithLength:65536 * 4 options:MTLResourceStorageModeShared]; memset(bdbg.contents, 0, 65536 * 4);
    id<MTLBuffer> bp = [dev newBufferWithLength:8 options:MTLResourceStorageModeShared]; memcpy(bp.contents, pp, 8);
    id<MTLCommandQueue> cq = [dev newCommandQueue];
    auto run = [&](id<MTLCommandBuffer> cmd) {
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:p];
      [enc setBuffer:bq offset:0 atIndex:0]; [enc setBuffer:bk offset:0 atIndex:1]; [enc setBuffer:bv offset:0 atIndex:2];
      [enc setBuffer:bo offset:0 atIndex:3]; [enc setBuffer:bqh offset:0 atIndex:4]; [enc setBuffer:bn offset:0 atIndex:5]; [enc setBuffer:bp offset:0 atIndex:6]; [enc setBuffer:bdbg offset:0 atIndex:7];
      [enc setThreadgroupMemoryLength:32 * 64 * 4 + 64 * 32 * 2 + 32 * 4 * 8 + 32 * 4 * 4 atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake(n_tok / 32, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
    };
    id<MTLCommandBuffer> c0 = [cq commandBuffer]; run(c0); [c0 commit]; [c0 waitUntilCompleted];
    if (c0.error) { fprintf(stderr, "run: %s\n", c0.error.description.UTF8String); return 1; }

    // CPU reference in float (double sums).
    const uint16_t* ho = (const uint16_t*)bo.contents;
    const uint16_t* hk = (const uint16_t*)bk.contents, *hv = (const uint16_t*)bv.contents;
    { float* dd = (float*)bdbg.contents;
      for (uint32_t r = 0; r < 4; ++r) { printf("  P row %u:", r); for (uint32_t key = 0; key < 4; ++key) printf(" %.4f", dd[40000 + r * 8 + key]); printf("   m %g l %g\n", dd[41000 + r], dd[42000 + r]); } }
    { float* sd = (float*)bdbg.contents;
      // expected score for query 0, key 0 and a few others, head 0 (kvh 0)
      for (uint32_t pr : {0u, 1u, 5u}) for (uint32_t pk : {0u, 1u, 7u, 63u}) {
        double acc = 0; for (uint32_t d = 0; d < HD; ++d) acc += (double)q[pr * n_heads * HD + 0 * HD + d] * h2f(hk[pk * n_kv * HD + 0 * HD + d]);
        printf("  S[q %u][k %u]: gpu %g  cpu %g\n", pr, pk, sd[pr * 64 + pk], acc * scale);
      } }
    double max_err = 0; size_t n_bad = 0;
    for (uint32_t tq = 0; tq < n_tok; ++tq) {
      uint32_t pos = pos0 + tq;
      for (uint32_t h = 0; h < n_heads; ++h) {
        uint32_t kvh = h / (n_heads / n_kv);
        std::vector<double> s(pos + 1);
        for (uint32_t kp = 0; kp <= pos; ++kp) {
          double acc = 0;
          for (uint32_t d = 0; d < HD; ++d) acc += (double)q[(size_t)tq * n_heads * HD + h * HD + d] * h2f(hk[(size_t)kp * n_kv * HD + kvh * HD + d]);
          s[kp] = acc * scale;
        }
        double mx = *std::max_element(s.begin(), s.end());
        double l = 0; std::vector<double> pw(pos + 1);
        for (uint32_t kp = 0; kp <= pos; ++kp) { pw[kp] = exp(s[kp] - mx); l += pw[kp]; }
        for (uint32_t d = 0; d < HD; ++d) {
          double o = 0;
          for (uint32_t kp = 0; kp <= pos; ++kp) o += pw[kp] * h2f(hv[(size_t)kp * n_kv * HD + kvh * HD + d]);
          o /= l;
          float got = h2f(ho[(size_t)tq * n_heads * HD + h * HD + d]);
          double e = fabs(got - o);
          if (e > max_err) max_err = e;
          if (e > 5e-3 && n_bad < 5) {
            printf("  mismatch tok %u head %u d %u: got %g want %g ->", tq, h, d, got, (double)o);
            // where in V does the got value come from? (key, channel)
            for (uint32_t kk = 0; kk < ctx && n_bad < 5; ++kk) for (uint32_t hh = 0; hh < n_kv; ++hh) for (uint32_t dd = 0; dd < HD; ++dd) {
              if (h2f(hv[(size_t)kk * n_kv * HD + hh * HD + dd]) == got) { printf(" V[key %u kvh %u ch %u]", kk, hh, dd); kk = ctx; break; }
            }
            printf("\n"); n_bad++;
          }
        }
      }
    }
    printf("n_tok %u pos0 %u ctx %u: max abs error %.3e (half outputs; values in [0,1])\n", n_tok, pos0, ctx, max_err);

    // timing
    double best = 1e9;
    for (int r = 0; r < reps; ++r) {
      id<MTLCommandBuffer> cmd = [cq commandBuffer];
      run(cmd); [cmd commit]; [cmd waitUntilCompleted];
      double ms = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
      best = std::min(best, ms);
    }
    double pairs = 0;
    for (uint32_t tq = 0; tq < n_tok; ++tq) pairs += (double)(pos0 + tq + 1);
    double flops = 4.0 * HD * n_heads * pairs;
    printf("best %.3f ms = %.1f TFLOPS (causal work %.2f GFLOP)\n", best, flops / (best * 1e-3) / 1e12, flops / 1e9);
  }
  return 0;
}
