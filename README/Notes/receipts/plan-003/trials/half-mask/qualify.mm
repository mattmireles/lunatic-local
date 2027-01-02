#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

// Digits are pseudoradix-3 fractions of an 8-bit code. Build the LUT by
// modular arithmetic and check it independently by differencing two floors.
static int digit(int b, int n) {
    constexpr int p[] = {1, 3, 9, 27, 81};
    return (3*p[n]*b)/256 - 3*((p[n]*b)/256);
}
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static void check(bool ok, const char *s) { if (!ok) throw std::runtime_error(s); }

constexpr int HOT=128*256, EXACT=HOT+256, ROWS=EXACT+1024, FIELDS=256*5;
struct Block { uint8_t q[26]; uint16_t scale; };
static_assert(sizeof(Block)==28 && ROWS*8%128==0 && FIELDS%128==0);
static constexpr uint16_t scaleBits[]={0x3c00,0x3800,0x3e00,0x0400,0x0001};
static constexpr float scales[]={1.f,.5f,1.5f,0x1p-14f,0x1p-24f};
static uint16_t lut[256];
static Block blocks[ROWS];
static float activations[ROWS][128];
static int offset(int e) { return e<80 ? e%16 : e<120 ? 16+(e-80)%8 : 24+e%2; }
static int field(int e) { return e<80 ? e/16 : e<120 ? (e-80)/8 : (e-120)/2; }

static void fixtures() {
    for(int b=0;b<256;b++) {
        int u=b;
        for(int j=0;j<5;j++) {
            int d=(u*3)>>8;
            check(d==digit(b,j), "inconsistent oracle");
            lut[b]|=uint16_t(d << (2*j));
            u=u*3 & 255;
        }
    }
    uint32_t rng=12345;
    auto next=[&]() { return rng=rng*1664525u+1013904223u; };
    for(int r=0;r<ROWS;r++) {
        auto &w=blocks[r];
        for(auto &q:w.q) q=uint8_t(next()>>24);
        w.scale=scaleBits[r%5];
        if(r<HOT) {
            int e=r/256;
            w.q[offset(e)]=uint8_t(r%256);
            activations[r][e]=(r&1) ? -1.f : 1.f;
        } else {
            for(float &v:activations[r]) {
                if(r<EXACT) v=(int(next()>>24)-128)/64.f;
                else {
                    int m=int(next()>>8)-(1<<23);
                    v=std::ldexp(float(m),int(next()>>27)-38);
                }
            }
        }
    }
}

struct Ref { double direct, l1; float ordered; };
static Ref reference(int r,int lane) {
    const auto *x=activations[r];
    auto u=[&](int e){ return digit(blocks[r].q[offset(e)],field(e)); };
    // Independent scalar signed trits in original logical element order.
    double sum=0,l1=0;
    for(int e=0;e<128;e++) {
        int owner=e<80 ? (e%16)/2 : e%8;
        if(owner!=lane) continue;
        sum+=double(x[e])*(u(e)-1);
        l1+=std::abs(double(x[e]));
    }
    // The masked value and inverse power-of-two multiplier cancel exactly
    // in FP32 here. Simulate the source's sum and FMA order with integers.
    float bias=0,acc=0;
    for(int j=0;j<5;j++) {
        int a=16*j+2*lane,b=a+1,c=80+8*j+lane;
        bias+=(x[a]+x[b])+x[c];
        for(int k:{a,b,c}) acc=std::fma(float(u(k)),x[k],acc);
    }
    bias+=x[120+lane];
    acc=std::fma(float(u(120+lane)),x[120+lane],acc);
    float d=scales[r%5];
    return {sum*d,l1*d,(acc-bias)*d};
}

static bool compare(const uint32_t *fields,const float *parts,bool strict) {
    int badFields=0,badExact=0,badStress=0,changed=0,sensitive=0;
    double maxRatio=0;
    if(fields) for(int i=0;i<FIELDS;i++) {
        int b=i%256,j=i/256;
        uint32_t h=bits(std::ldexp(float(digit(b,j)),2*j-24));
        uint32_t expected[]={h,bits(std::ldexp(float(digit(255-b,j)),2*j-24)),h,
                             uint32_t(digit(b,j)<<(2*j))};
        for(int k=0;k<4;k++) if(fields[i*4+k]!=expected[k]) {
            if(badFields++==0) fprintf(stderr,"field byte=%d digit=%d component=%d got=%08x want=%08x\n",
                                        b,j,k,fields[i*4+k],expected[k]);
        }
    }
    for(int r=0;r<ROWS;r++) for(int lane=0;lane<8;lane++) {
        Ref z=reference(r,lane);
        double limit=64*FLT_EPSILON*z.l1;
        bool exact=r<EXACT;
        check(std::abs(z.direct-z.ordered)<=(exact ? 0 : limit),"CPU order outside tolerance");
        if(!exact && float(z.direct)!=z.ordered) sensitive++;
        if(!parts) continue;
        float got=parts[8*r+lane];
        double err=std::abs(double(got)-z.direct);
        if(z.l1 && std::isfinite(err)) maxRatio=std::max(maxRatio,err/z.l1);
        if(!exact && got!=z.ordered) changed++;
        if(!std::isfinite(got) || err>(exact ? 0 : limit) || (strict && got!=z.ordered)) {
            int &count=exact ? badExact : badStress;
            if(count++==0) fprintf(stderr,"row=%d lane=%d scale=%04x got=%a ordered=%a direct=%a\n",
                                   r,lane,blocks[r].scale,got,z.ordered,z.direct);
        }
    }
    check(sensitive>0,"rounding stress is ineffective");
    if(!parts) printf("CPU PASS fields=%d exact_lanes=%d stress_lanes=%d order_sensitive=%d\n",
                      FIELDS,8*EXACT,8*(ROWS-EXACT),sensitive);
    else printf("fields_failed=%d exact_lanes_failed=%d stress_lanes_failed=%d "
                "stress_diff_ordered=%d/%d max_abs_over_scaled_l1=%.9g strict=%d\n",
                badFields,badExact,badStress,changed,8*(ROWS-EXACT),maxRatio,int(strict));
    return !badFields && !badExact && !badStress;
}

static int deviceTest(const char *path,bool strict) {
    auto d=MTLCreateSystemDefaultDevice();
    check(d!=nil,"no Metal device");
    printf("device=%s library=%s\n",d.name.UTF8String,path);
    NSError *err=nil;
    NSURL *url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    auto lib=[d newLibraryWithURL:url error:&err];
    if(!lib) throw std::runtime_error(err.localizedDescription.UTF8String);
    auto buffer=[&](const void *p,size_t n) {
        auto b=[d newBufferWithBytes:p length:n options:MTLResourceStorageModeShared];
        check(b!=nil,"buffer creation");
        return b;
    };
    auto l=buffer(lut,sizeof lut),w=buffer(blocks,sizeof blocks),x=buffer(activations,sizeof activations);
    std::vector<uint32_t> sentinel(8*ROWS,0xffffffffu);
    auto f=buffer(sentinel.data(),FIELDS*16),y=buffer(sentinel.data(),8*ROWS*4);
    auto q=[d newCommandQueue];
    auto cb=[q commandBuffer];
    for(int k=0;k<2;k++) {
        auto fn=[lib newFunctionWithName:(k ? @"partials" : @"fields")];
        check(fn!=nil,"missing kernel");
        auto ps=[d newComputePipelineStateWithFunction:fn error:&err];
        if(!ps) throw std::runtime_error(err.localizedDescription.UTF8String);
        check(ps.maxTotalThreadsPerThreadgroup>=128,"128 threads unsupported");
        auto encoder=[cb computeCommandEncoder];
        [encoder setComputePipelineState:ps];
        [encoder setBuffer:l offset:0 atIndex:0];
        [encoder setBuffer:(k ? y : f) offset:0 atIndex:1];
        if(k) {
            [encoder setBuffer:w offset:0 atIndex:2];
            [encoder setBuffer:x offset:0 atIndex:3];
        }
        [encoder dispatchThreadgroups:MTLSizeMake((k ? 8*ROWS : FIELDS)/128,1,1)
                threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [encoder endEncoding];
    }
    [cb commit]; [cb waitUntilCompleted];
    check(cb.status==MTLCommandBufferStatusCompleted,"Metal command failed");
    bool ok=compare((const uint32_t*)f.contents,(const float*)y.contents,strict);
    puts(ok ? "METAL PASS" : "METAL FAIL");
    return ok ? 0 : 1;
}

int main(int argc,char **argv) try { @autoreleasepool {
    check(argc==2 || (argc==3 && !strcmp(argv[2],"--ordered")),
          "usage: qualify --cpu | qualify library.metallib [--ordered]");
    fixtures();
    if(!strcmp(argv[1],"--cpu")) return compare(nullptr,nullptr,true) ? 0 : 1;
    return deviceTest(argv[1],argc==3);
}} catch(const std::exception &e) {
    fprintf(stderr,"error: %s\n",e.what());
    return 2;
}
