// gemv_kq Q4_K two-row loop, lifted out of the engine so single changes can be measured on
// this GPU against the stock loop. Synthetic weights in the engine's sidecar layout (codes
// stream: 128 B per 256-weight block per row; params stream: 16 B per block per row), random
// Q8 activations. Same lanes, same loads, same math as crates/vk/metal_shaders/gemv_kq.metal
// for SPEC_0 = 5, SPEC_5 = 10 (K = 2560), SPEC_6 = 1 (two rows), M = 1.
// Args: [variant=stock|nostage|direct] [groups=576] [reps=64]
//   stock    = the engine loop: cooperative staging of the tile into threadgroup memory, one barrier, then the block loop
//   direct   = same loop, but every lane reads its own activation bytes from device memory (L1) and converts them; no staging, no barrier
//   both print GB/s per dispatch and, with LUNATIC_KQ_CHECK=1, compare the two variants' outputs.
#import <Metal/Metal.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>


static NSString* kSrc = @R"METAL(#include <metal_stdlib>
using namespace metal;
struct Pc { uint n_rows; uint n_blocks; uint act_words; };
#define SB_STRIDE 17u
#define TILE_K 16u
// ---- the engine's block math, verbatim in operation order (sh_af holds the staged Q8 activations as half2) ----
#define Q4K_MATH(TB, PV, QW, PV1, QW1, SHF, SA, SUM)                               \
    half2 d_dm = as_type<half2>((PV).x);                                           \
    float d = float(d_dm.x), dmin = float(d_dm.y);                                 \
    uint scales = pair < 2u ? (PV).y : ((PV).w & 0x0f0f0f0fu) | (((PV).y >> 2u) & 0x30303030u); \
    uint mins   = pair < 2u ? (PV).z : (((PV).w >> 4u) & 0x0f0f0f0fu) | (((PV).z >> 2u) & 0x30303030u); \
    uint shift = (pair & 1u) * 16u;                                                \
    uint sc_lo = (scales >> shift) & 63u, sc_hi = (scales >> (shift + 8u)) & 63u; \
    uint mn_lo = (mins >> shift) & 63u, mn_hi = (mins >> (shift + 8u)) & 63u;      \
    float dl_lo = d * float(sc_lo), ml_lo = (qlane == 0u) ? (dmin * float(mn_lo)) : 0.0f; \
    float dl_hi = d * float(sc_hi), ml_hi = (qlane == 0u) ? (dmin * float(mn_hi)) : 0.0f; \
    float4 wl0 = float4(as_type<uchar4>((QW).x & 0x0F0F0F0Fu));                    \
    float4 wl1 = float4(as_type<uchar4>((QW).y & 0x0F0F0F0Fu));                   \
    float4 wh0 = float4(as_type<uchar4>(((QW).x >> 4u) & 0x0F0F0F0Fu));           \
    float4 wh1 = float4(as_type<uchar4>(((QW).y >> 4u) & 0x0F0F0F0Fu));            \
    uint sb_lo = pair * 2u, sb_hi = sb_lo + 1u;                                    \
    float dl1_lo = 0.0f, ml1_lo = 0.0f, dl1_hi = 0.0f, ml1_hi = 0.0f;              \
    float4 wl10 = float4(0.0f), wl11 = float4(0.0f), wh10 = float4(0.0f), wh11 = float4(0.0f); \
    if (has1) {                                                                    \
        half2 d_dm1 = as_type<half2>((PV1).x);                                     \
        float d1 = float(d_dm1.x), dmin1 = float(d_dm1.y);                         \
        uint scales1 = pair < 2u ? (PV1).y : ((PV1).w & 0x0f0f0f0fu) | (((PV1).y >> 2u) & 0x30303030u); \
        uint mins1   = pair < 2u ? (PV1).z : (((PV1).w >> 4u) & 0x0f0f0f0fu) | (((PV1).z >> 2u) & 0x30303030u); \
        dl1_lo = d1 * float((scales1 >> shift) & 63u); ml1_lo = (qlane == 0u) ? (dmin1 * float((mins1 >> shift) & 63u)) : 0.0f; \
        dl1_hi = d1 * float((scales1 >> (shift + 8u)) & 63u); ml1_hi = (qlane == 0u) ? (dmin1 * float((mins1 >> (shift + 8u)) & 63u)) : 0.0f; \
        wl10 = float4(as_type<uchar4>((QW1).x & 0x0F0F0F0Fu));                     \
        wl11 = float4(as_type<uchar4>((QW1).y & 0x0F0F0F0Fu));                     \
        wh10 = float4(as_type<uchar4>(((QW1).x >> 4u) & 0x0F0F0F0Fu));             \
        wh11 = float4(as_type<uchar4>(((QW1).y >> 4u) & 0x0F0F0F0Fu));             \
    }                                                                              \
    for (uint m2 = 0u; m2 < 1u; ++m2) {                                            \
        uint sb_t  = TB * 8u;                                                      \
        uint a2_lo = (sb_t + sb_lo) * SB_STRIDE + qlane * 4u;                      \
        uint a2_hi = a2_lo + SB_STRIDE;                                            \
        float4 al0 = float4(half4((SHF)[a2_lo + 0u], (SHF)[a2_lo + 1u]));          \
        float4 al1 = float4(half4((SHF)[a2_lo + 2u], (SHF)[a2_lo + 3u]));          \
        float4 ah0 = float4(half4((SHF)[a2_hi + 0u], (SHF)[a2_hi + 1u]));          \
        float4 ah1 = float4(half4((SHF)[a2_hi + 2u], (SHF)[a2_hi + 3u]));          \
        float4 pl = fma(wl1, al1, wl0 * al0);                                      \
        float4 ph = fma(wh1, ah1, wh0 * ah0);                                      \
        float sa_lo = (SA)[sb_t + sb_lo], sa_hi = (SA)[sb_t + sb_hi];              \
        float sum_lo = (SUM)[sb_t + sb_lo], sum_hi = (SUM)[sb_t + sb_hi];          \
        acc = fma(sa_lo, fma(dl_lo, (pl.x + pl.y) + (pl.z + pl.w), -ml_lo * sum_lo), acc); \
        acc = fma(sa_hi, fma(dl_hi, (ph.x + ph.y) + (ph.z + ph.w), -ml_hi * sum_hi), acc); \
        if (has1) {                                                                \
            float4 pl1 = fma(wl11, al1, wl10 * al0);                               \
            float4 ph1 = fma(wh11, ah1, wh10 * ah0);                               \
            acc1 = fma(sa_lo, fma(dl1_lo, (pl1.x + pl1.y) + (pl1.z + pl1.w), -ml1_lo * sum_lo), acc1); \
            acc1 = fma(sa_hi, fma(dl1_hi, (ph1.x + ph1.y) + (ph1.z + ph1.w), -ml1_hi * sum_hi), acc1); \
        }                                                                          \
    }
#define GEN(NAME, DIRECT)                                                          \
kernel void NAME(device const uint* codes [[buffer(0)]], device const uint* params [[buffer(1)]], \
                 device const int* act [[buffer(2)]], device const float* asc [[buffer(3)]],       \
                 device float* o0 [[buffer(4)]], constant Pc& pc [[buffer(30)]],       \
                 uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
                 uint warp [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]], \
                 uint tgsz [[threads_per_threadgroup]]) {                            \
    constexpr uint nb = 10u;                                                        \
    constexpr uint tile_blks = nb;                                                  \
    float acc = 0.0f, acc1 = 0.0f;                                                  \
    uint row = tgid * 16u + warp * 2u;                                              \
    bool has1 = (row + 1u) < pc.n_rows;                                             \
    uint sub16 = lane & 15u;                                                        \
    uint lb2   = lane >> 4u;                                                        \
    uint pair  = sub16 >> 2u;                                                       \
    uint qlane = sub16 & 3u;                                                        \
    uint cbase_u32  = row * nb * 32u;                                               \
    uint pbase_u32  = row * nb * 4u;                                                \
    uint cbase1_u32 = (row + 1u) * nb * 32u;                                        \
    uint pbase1_u32 = (row + 1u) * nb * 4u;                                         \
    const uint AB = nb * 64u;                                                       \
    const uint ABs = nb * 8u;                                                       \
    threadgroup half2 sh_af[80u * SB_STRIDE];                                       \
    threadgroup float sh_sa[80u];                                                   \
    threadgroup float sh_sum[80u];                                                  \
    if (!DIRECT) {                                                                  \
      for (uint w_i = tid; w_i < tile_blks * 64u; w_i += tgsz) {                    \
        uint sb    = (w_i >> 3u);                                                    \
        uint in_sb = (w_i & 7u) * 2u;                                                \
        char4 c = as_type<char4>(act[w_i]);                                          \
        sh_af[sb * SB_STRIDE + in_sb + 0u] = half2(half(c.x), half(c.y));            \
        sh_af[sb * SB_STRIDE + in_sb + 1u] = half2(half(c.z), half(c.w));            \
        float s4 = float(int(c.x) + int(c.y) + int(c.z) + int(c.w));                \
        s4 += simd_shuffle_xor(s4, 1u);                                             \
        s4 += simd_shuffle_xor(s4, 2u);                                             \
        s4 += simd_shuffle_xor(s4, 4u);                                             \
        if ((w_i & 7u) == 0u) { sh_sum[sb] = s4; }                                   \
      }                                                                             \
      for (uint s_idx = tid; s_idx < tile_blks * 8u; s_idx += tgsz) {               \
        sh_sa[s_idx] = asc[s_idx];                                                   \
      }                                                                             \
      threadgroup_barrier(mem_flags::mem_threadgroup);                              \
    }                                                                               \
    for (uint lb_off = 0u; lb_off < tile_blks; lb_off += 2u) {                      \
        uint tb = lb_off + lb2;                                                     \
        if (tb < tile_blks) {                                                       \
            uint b = tb;                                                            \
            uint4 pv = *reinterpret_cast<device const uint4*>(params + pbase_u32 + b * 4u); \
            uint2 qw = *reinterpret_cast<device const uint2*>(codes + cbase_u32 + b * 32u + sub16 * 2u); \
            uint4 pv1 = uint4(0u); uint2 qw1 = uint2(0u);                           \
            if (has1) {                                                             \
                pv1 = *reinterpret_cast<device const uint4*>(params + pbase1_u32 + b * 4u); \
                qw1 = *reinterpret_cast<device const uint2*>(codes + cbase1_u32 + b * 32u + sub16 * 2u); \
            }                                                                       \
            if (DIRECT) {                                                           \
                /* the lane's own 32 activation bytes of sub-blocks sb_lo, sb_hi of block tb, read straight from Q8 */ \
                uint a_lo = tb * 8u + pair * 2u, a_hi = a_lo + 1u;                   \
                float4 al0, al1, ah0, ah1; float sa_lo, sa_hi, sum_lo, sum_hi;      \
                {                                                                     \
                  device const uchar* a8 = reinterpret_cast<device const uchar*>(act); \
                  uint o_lo = (tb * 64u + a_lo * 8u) * 4u + qlane * 8u;              \
                  uint o_hi = (tb * 64u + a_hi * 8u) * 4u + qlane * 8u;              \
                  uint2 u_lo = *reinterpret_cast<device const uint2*>(a8 + o_lo);    \
                  uint2 u_hi = *reinterpret_cast<device const uint2*>(a8 + o_hi);    \
                  char4 c0 = as_type<char4>(u_lo.x), c1 = as_type<char4>(u_lo.y);   \
                  char4 c2 = as_type<char4>(u_hi.x), c3 = as_type<char4>(u_hi.y);    \
                  al0 = float4(half4(half(c0.x), half(c0.y), half(c0.z), half(c0.w))); \
                  al1 = float4(half4(half(c1.x), half(c1.y), half(c1.z), half(c1.w))); \
                  ah0 = float4(half4(half(c2.x), half(c2.y), half(c2.z), half(c2.w))); \
                  ah1 = float4(half4(half(c3.x), half(c3.y), half(c3.z), half(c3.w))); \
                  float s4l = float(int(c0.x) + int(c0.y) + int(c0.z) + int(c0.w) + int(c1.x) + int(c1.y) + int(c1.z) + int(c1.w)); \
                  float s4h = float(int(c2.x) + int(c2.y) + int(c2.z) + int(c2.w) + int(c3.x) + int(c3.y) + int(c3.z) + int(c3.w)); \
                  s4l += simd_shuffle_xor(s4l, 1u); s4l += simd_shuffle_xor(s4l, 2u); s4l += simd_shuffle_xor(s4l, 4u); \
                  s4h += simd_shuffle_xor(s4h, 1u); s4h += simd_shuffle_xor(s4h, 2u); s4h += simd_shuffle_xor(s4h, 4u); \
                  sum_lo = s4l; sum_hi = s4h;                                        \
                  sa_lo = asc[tb * 8u + a_lo]; sa_hi = asc[tb * 8u + a_hi];         \
                }                                                                   \
                /* same math as Q4K_MATH with the lane-read activations */           \
                half2 d_dm = as_type<half2>(pv.x);                                  \
                float d = float(d_dm.x), dmin = float(d_dm.y);                       \
                uint scales = pair < 2u ? pv.y : (pv.w & 0x0f0f0f0fu) | ((pv.y >> 2u) & 0x30303030u); \
                uint mins   = pair < 2u ? pv.z : ((pv.w >> 4u) & 0x0f0f0f0fu) | ((pv.z >> 2u) & 0x30303030u); \
                uint shift = (pair & 1u) * 16u;                                      \
                uint sc_lo = (scales >> shift) & 63u, sc_hi = (scales >> (shift + 8u)) & 63u; \
                uint mn_lo = (mins >> shift) & 63u, mn_hi = (mins >> (shift + 8u)) & 63u; \
                float dl_lo = d * float(sc_lo), ml_lo = (qlane == 0u) ? (dmin * float(mn_lo)) : 0.0f; \
                float dl_hi = d * float(sc_hi), ml_hi = (qlane == 0u) ? (dmin * float(mn_hi)) : 0.0f; \
                float4 wl0 = float4(as_type<uchar4>(qw.x & 0x0F0F0F0Fu));           \
                float4 wl1 = float4(as_type<uchar4>(qw.y & 0x0F0F0F0Fu));            \
                float4 wh0 = float4(as_type<uchar4>((qw.x >> 4u) & 0x0F0F0F0Fu));    \
                float4 wh1 = float4(as_type<uchar4>((qw.y >> 4u) & 0x0F0F0F0Fu));    \
                float4 pl = fma(wl1, al1, wl0 * al0);                               \
                float4 ph = fma(wh1, ah1, wh0 * ah0);                               \
                acc = fma(sa_lo, fma(dl_lo, (pl.x + pl.y) + (pl.z + pl.w), -ml_lo * sum_lo), acc); \
                acc = fma(sa_hi, fma(dl_hi, (ph.x + ph.y) + (ph.z + ph.w), -ml_hi * sum_hi), acc); \
                if (has1) {                                                         \
                    half2 d_dm1 = as_type<half2>(pv1.x);                            \
                    float d1 = float(d_dm1.x), dmin1 = float(d_dm1.y);              \
                    uint scales1 = pair < 2u ? pv1.y : (pv1.w & 0x0f0f0f0fu) | ((pv1.y >> 2u) & 0x30303030u); \
                    uint mins1   = pair < 2u ? pv1.z : ((pv1.w >> 4u) & 0x0f0f0f0fu) | ((pv1.z >> 2u) & 0x30303030u); \
                    float dl1_lo = d1 * float((scales1 >> shift) & 63u); float ml1_lo = (qlane == 0u) ? (dmin1 * float((mins1 >> shift) & 63u)) : 0.0f; \
                    float dl1_hi = d1 * float((scales1 >> (shift + 8u)) & 63u); float ml1_hi = (qlane == 0u) ? (dmin1 * float((mins1 >> (shift + 8u)) & 63u)) : 0.0f; \
                    float4 wl10 = float4(as_type<uchar4>(qw1.x & 0x0F0F0F0Fu));     \
                    float4 wl11 = float4(as_type<uchar4>(qw1.y & 0x0F0F0F0Fu));      \
                    float4 wh10 = float4(as_type<uchar4>((qw1.x >> 4u) & 0x0F0F0F0Fu)); \
                    float4 wh11 = float4(as_type<uchar4>((qw1.y >> 4u) & 0x0F0F0F0Fu)); \
                    float4 pl1 = fma(wl11, al1, wl10 * al0);                         \
                    float4 ph1 = fma(wh11, ah1, wh10 * ah0);                         \
                    acc1 = fma(sa_lo, fma(dl1_lo, (pl1.x + pl1.y) + (pl1.z + pl1.w), -ml1_lo * sum_lo), acc1); \
                    acc1 = fma(sa_hi, fma(dl1_hi, (ph1.x + ph1.y) + (ph1.z + ph1.w), -ml1_hi * sum_hi), acc1); \
                }                                                                   \
            } else {                                                                \
                Q4K_MATH(tb, pv, qw, pv1, qw1, sh_af, sh_sa, sh_sum)                 \
            }                                                                       \
        }                                                                           \
    }                                                                               \
    if (row < pc.n_rows) { float v = acc; v += simd_shuffle_xor(v, 8u); v += simd_shuffle_xor(v, 4u); v += simd_shuffle_xor(v, 2u); v += simd_shuffle_xor(v, 1u); if (lane == 0u) o0[row] = v; } \
    if (has1) { float v = acc1; v += simd_shuffle_xor(v, 8u); v += simd_shuffle_xor(v, 4u); v += simd_shuffle_xor(v, 2u); v += simd_shuffle_xor(v, 1u); if (lane == 0u) o0[row + 1u] = v; } \
}
GEN(kq_stock, 0) GEN(kq_direct, 1)
)METAL";
struct Pc { uint32_t n_rows; uint32_t n_blocks; uint32_t act_words; };
static uint32_t rng(uint64_t& x) { x ^= x << 13u; x ^= x >> 7u; x ^= x << 17u; return (uint32_t)x; }

int main(int argc, char** argv) {
  const char* variant = argc > 1 ? argv[1] : "stock";
  uint32_t groups = argc > 2 ? atoi(argv[2]) : 576;
  uint32_t reps = argc > 3 ? atoi(argv[3]) : 64;
  const uint32_t nb = 10, rows = groups * 16u;
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  NSError* err = nil;
  BOOL engine = (strncmp(variant, "engine", 6) == 0);
  NSString* src = kSrc; NSString* fn_name = [NSString stringWithFormat:@"kq_%s", variant];
  if (engine) {
    // the real shader with the engine's specialization for this shape (Q4_K, two rows, K = 2560)
    const char* path = strchr(variant, ':') ? strchr(variant, ':') + 1 : "crates/vk/metal_shaders/gemv_kq.metal";
    NSString* body = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path] encoding:NSUTF8StringEncoding error:nil];
    if (!body) { fprintf(stderr, "cannot read %s\n", path); return 1; }
    src = [@"#define SPEC_0 5u\n#define SPEC_1 128u\n#define SPEC_2 16u\n#define SPEC_3 1u\n#define SPEC_4 0u\n#define SPEC_5 10u\n#define SPEC_6 1u\n#define SPEC_7 0u\n#define SPEC_8 0u\n" stringByAppendingString:body];
    fn_name = @"main0";
  }
  id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
  if (!lib) { fprintf(stderr, "compile: %.600s\n", err.description.UTF8String); return 1; }
  id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
  if (!fn) { fprintf(stderr, "no function\n"); return 1; }
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!p) { fprintf(stderr, "pipeline: %s\n", err.description.UTF8String); return 1; }
  uint64_t x = 0x1234567;
  size_t codes_bytes = (size_t)rows * nb * 128, params_bytes = (size_t)rows * nb * 16;
  std::vector<uint8_t> codes(codes_bytes), params(params_bytes);
  std::vector<int> act(640); std::vector<float> asc(80);
  for (auto& v : codes) v = (uint8_t)rng(x);
  for (auto& v : params) v = (uint8_t)rng(x);
  for (size_t i = 0; i < params_bytes; i += 16) { uint16_t h[2] = {0x3c00, 0x1400}; memcpy(&params[i], h, 4); } // d = 1.0, dmin = 0.00625
  for (auto& v : act) v = (int)(rng(x) % 256) - 128;
  for (auto& v : asc) v = 0.001f * (float)(rng(x) % 1000 + 1);
  id<MTLBuffer> bc = [dev newBufferWithBytes:codes.data() length:codes_bytes options:MTLResourceStorageModeShared];
  id<MTLBuffer> bp = [dev newBufferWithBytes:params.data() length:params_bytes options:MTLResourceStorageModeShared];
  id<MTLBuffer> ba = [dev newBufferWithBytes:act.data() length:act.size() * 4 options:MTLResourceStorageModeShared];
  id<MTLBuffer> bs = [dev newBufferWithBytes:asc.data() length:asc.size() * 4 options:MTLResourceStorageModeShared];
  id<MTLBuffer> bo = [dev newBufferWithLength:(size_t)rows * 4 options:MTLResourceStorageModeShared];
  id<MTLBuffer> pcb = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
  { struct { uint32_t a, b, c; } pc = { rows, nb, 640u }; memcpy(pcb.contents, &pc, engine ? 8 : 12); }
  id<MTLCommandQueue> q = [dev newCommandQueue];
  auto run = [&](id<MTLComputePipelineState> ps, id<MTLBuffer> out, uint32_t n) {
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:ps];
    for (int i = 0; i < 4; ++i) {
      id<MTLBuffer> b = i == 0 ? bc : (i == 1 ? bp : (i == 2 ? ba : bs));
      [enc setBuffer:b offset:0 atIndex:i]; [enc setBuffer:b offset:0 atIndex:i + 8];
    }
    [enc setBuffer:out offset:0 atIndex:4]; [enc setBuffer:out offset:0 atIndex:5]; [enc setBuffer:out offset:0 atIndex:6]; [enc setBuffer:out offset:0 atIndex:7];
    [enc setBuffer:pcb offset:0 atIndex:30];
    for (uint32_t r = 0; r < n; ++r) [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "cmd err %s\n", cmd.error.description.UTF8String); exit(2); }
    return cmd.GPUEndTime - cmd.GPUStartTime;
  };
  double t0 = run(p, bo, reps); (void)t0;
  double vals[7];
  for (int r = 0; r < 7; ++r) vals[r] = run(p, bo, reps);
  std::sort(vals, vals + 7);
  double per = vals[3] / reps;
  double bytes = (double)(codes_bytes + params_bytes);
  printf("%s kq_%-6s groups=%u rows=%u: %.1f us per dispatch (drained), %.1f GB/s (median; best %.1f)\n", dev.name.UTF8String, variant, groups, rows, per * 1e6, bytes / per / 1e9, bytes / (vals[0] / reps) / 1e9);
  if (std::getenv("LUNATIC_KQ_CHECK")) {
    id<MTLFunction> f2 = [lib newFunctionWithName:@"kq_stock"];
    id<MTLComputePipelineState> p2 = [dev newComputePipelineStateWithFunction:f2 error:&err];
    id<MTLBuffer> bo2 = [dev newBufferWithLength:(size_t)rows * 4 options:MTLResourceStorageModeShared];
    run(p2, bo2, 1); run(p, bo, 1);
    std::vector<float> a(rows), b(rows);
    memcpy(a.data(), bo2.contents, rows * 4); memcpy(b.data(), bo.contents, rows * 4);
    size_t bad = 0; double worst = 0;
    for (uint32_t i = 0; i < rows; ++i) { uint32_t ia, ib; memcpy(&ia, &a[i], 4); memcpy(&ib, &b[i], 4); if (ia != ib) { bad++; double d = fabs(a[i] - b[i]) / ((fabs((double)a[i]) > 1e-9) ? fabs((double)a[i]) : 1e-9); if (d > worst) worst = d; } }
    printf("  vs stock: %zu of %u rows differ, worst rel %.3e; sample stock %.6f direct %.6f\n", bad, rows, worst, a[5], b[5]);
  }
  return 0;
}

