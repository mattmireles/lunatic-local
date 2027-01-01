// Drives the engine's attention shader (attn.metal, main0) at op 8 (ATTEND_PREFILL_NAX) on the same
// synthetic layout the engine uses: A = float [tok][2][n_heads * 256] (Q, gate), K/V = half rows
// [pos][n_kv * 256] packed as uint, O = half [tok][n_heads * 256], push = AttnPush at slot 30.
// Usage: attn_engine attn.metal [n_tok=64] [pos0=0] [ctx=pos0+n_tok] [reps=20]
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>

struct AttnPush { uint32_t op, pos, ctx, n_heads, n_kv, hd; float scale; uint32_t meta; };
static uint16_t f2h(float x) { _Float16 h = (_Float16)x; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }

int main(int argc, char** argv) {
  @autoreleasepool {
    uint32_t n_tok = argc > 2 ? atoi(argv[2]) : 64;
    uint32_t pos0 = argc > 3 ? atoi(argv[3]) : 0;
    uint32_t ctx = argc > 4 ? atoi(argv[4]) : pos0 + n_tok;
    int reps = argc > 5 ? atoi(argv[5]) : 20;
    const uint32_t n_heads = 16, n_kv = 4, HD = 256;
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithFormat:@"%s", argv[1]] encoding:NSUTF8StringEncoding error:&err];
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion4_0;
    NSMutableDictionary* macros = [NSMutableDictionary dictionary];
    macros[@"LUNATIC_HAS_NAX"] = @1; macros[@"SPEC_0"] = @256; macros[@"SPEC_1"] = @8;
    opts.preprocessorMacros = macros;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 1; }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"main0"] error:&err];
    if (!p) { fprintf(stderr, "pipeline: %s\n", err.description.UTF8String); return 1; }

    std::vector<float> a((size_t)n_tok * 2 * n_heads * HD), k((size_t)ctx * n_kv * HD), v((size_t)ctx * n_kv * HD);
    srand(7);
    auto frand = []() { return (rand() / (float)RAND_MAX - 0.5f); };
    for (auto& x : a) x = frand();
    for (auto& x : k) x = frand();
    for (auto& x : v) x = frand();
    float scale = 1.0f / sqrtf((float)HD);
    id<MTLBuffer> ba = [dev newBufferWithLength:a.size() * 4 options:MTLResourceStorageModeShared]; memcpy(ba.contents, a.data(), a.size() * 4);
    auto pack = [&](const std::vector<float>& f) {
      id<MTLBuffer> b = [dev newBufferWithLength:f.size() * 2 options:MTLResourceStorageModeShared];
      uint16_t* h = (uint16_t*)b.contents; for (size_t i = 0; i < f.size(); ++i) h[i] = f2h(f[i]); return b;
    };
    id<MTLBuffer> bk = pack(k), bv = pack(v);
    id<MTLBuffer> bo = [dev newBufferWithLength:(size_t)n_tok * n_heads * HD * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bscr = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bpos = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bqh = [dev newBufferWithLength:((size_t)n_tok * n_heads * HD + 1048576 + 4096) * 2 options:MTLResourceStorageModeShared]; memset(bqh.contents, 0, ((size_t)n_tok * n_heads * HD + 1048576 + 4096) * 2);
    id<MTLBuffer> bpush = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    AttnPush ap = {8u, pos0, ctx, n_heads, n_kv, HD, scale, n_tok};
    memcpy(bpush.contents, &ap, sizeof(ap));
    id<MTLCommandQueue> cq = [dev newCommandQueue];
    auto run = [&](id<MTLCommandBuffer> cmd) {
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:p];
      [enc setBuffer:ba offset:0 atIndex:0]; [enc setBuffer:ba offset:0 atIndex:1]; [enc setBuffer:bk offset:0 atIndex:2]; [enc setBuffer:bv offset:0 atIndex:3];
      [enc setBuffer:bo offset:0 atIndex:4]; [enc setBuffer:bscr offset:0 atIndex:5]; [enc setBuffer:bpos offset:0 atIndex:6]; [enc setBuffer:bqh offset:0 atIndex:7];
      [enc setBuffer:bpush offset:0 atIndex:30];
      [enc dispatchThreadgroups:MTLSizeMake((n_tok + 31) / 32 * n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
    };
    id<MTLCommandBuffer> c0 = [cq commandBuffer]; run(c0); [c0 commit]; [c0 waitUntilCompleted];
    if (c0.error) { fprintf(stderr, "run: %s\n", c0.error.description.UTF8String); return 1; }

    const uint16_t* ho = (const uint16_t*)bo.contents, *hk = (const uint16_t*)bk.contents, *hv = (const uint16_t*)bv.contents;
    double max_err = 0; size_t n_bad = 0;
    for (uint32_t tq = 0; tq < n_tok; ++tq) {
      uint32_t pos = pos0 + tq;
      for (uint32_t h = 0; h < n_heads; ++h) {
        uint32_t kvh = h / (n_heads / n_kv);
        std::vector<double> s(pos + 1);
        for (uint32_t kp = 0; kp <= pos; ++kp) {
          double acc = 0;
          for (uint32_t d = 0; d < HD; ++d) acc += (double)a[((size_t)tq * 2) * n_heads * HD + h * HD + d] * h2f(hk[(size_t)kp * n_kv * HD + kvh * HD + d]);
          s[kp] = acc * scale;
        }
        double mx = *std::max_element(s.begin(), s.end());
        double l = 0; std::vector<double> pw(pos + 1);
        for (uint32_t kp = 0; kp <= pos; ++kp) { pw[kp] = exp(s[kp] - mx); l += pw[kp]; }
        for (uint32_t d = 0; d < HD; ++d) {
          double o = 0;
          for (uint32_t kp = 0; kp <= pos; ++kp) o += pw[kp] * h2f(hv[(size_t)kp * n_kv * HD + kvh * HD + d]);
          o /= l;
          double sig = 1.0 / (1.0 + exp(-a[((size_t)tq * 2 + 1) * n_heads * HD + h * HD + d]));
          o *= sig;
          float got = h2f(ho[(size_t)tq * n_heads * HD + h * HD + d]);
          double e = fabs(got - o);
          if (e > max_err) max_err = e;
          if (tq < 3 && h == 0 && d < 20) printf("  tok %u d %3u: got %9.5f want %9.5f\n", tq, d, got, o);
          if (e > 5e-3 && n_bad < 5) { n_bad++; }
        }
      }
    }
    { const uint16_t* sd = (const uint16_t*)bqh.contents + 1048576;
      for (uint32_t key = 0; key < 36; ++key) {
        double acc = 0; for (uint32_t d = 0; d < HD; ++d) acc += (double)a[d] * h2f(hk[(size_t)key * n_kv * HD + d]);
        printf("  S[0][%u]: gpu %.5f cpu %.5f\n", key, h2f(sd[key]), acc * scale);
      } }
    printf("n_tok %u pos0 %u ctx %u: max abs error %.3e\n", n_tok, pos0, ctx, max_err);
    double best = 1e9;
    for (int r = 0; r < reps; ++r) { id<MTLCommandBuffer> cmd = [cq commandBuffer]; run(cmd); [cmd commit]; [cmd waitUntilCompleted]; best = std::min(best, (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3); }
    printf("best %.3f ms\n", best);
  }
  return 0;
}
