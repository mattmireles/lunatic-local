#import <Metal/Metal.h>
#include <cstdio>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cmath>
#include <chrono>

int main(int argc, char **argv) {
 @autoreleasepool {
    if (argc != 2) { fprintf(stderr,"Usage: ./calib dense_m2.metallib (or dense.metallib for M5)\n"); return 1; }
    NSString *path = [NSString stringWithUTF8String:argv[1]];
    const bool m2 = [path.lastPathComponent isEqualToString:@"dense_m2.metallib"];
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (!d) return 2;
    NSError *err = nil;
    id<MTLLibrary> lib = [d newLibraryWithURL:[NSURL fileURLWithPath:path] error:&err];
    if (!lib) { NSLog(@"%@",err); return 3; }
    id<MTLCommandQueue> q = [d newCommandQueue];
    constexpr uint32_t D=4096;
    id<MTLBuffer> A = [d newBufferWithLength:D*D*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> B = [d newBufferWithLength:D*D*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> C = [d newBufferWithLength:D*D*4 options:MTLResourceStorageModeShared];
    if (!q || !A || !B || !C) return 4;
    auto a = static_cast<__fp16 *>(A.contents), b = static_cast<__fp16 *>(B.contents);
    auto c = static_cast<float *>(C.contents);
    uint32_t seed=3102027;
    auto next = [&](){ seed=seed*1664525u+1013904223u;return (int(seed >> 26)-32)*(1.f/32); };
    for (uint32_t i=0;i<D*D;i++) { a[i]=next(); b[i]=next(); }
    for (int n:{64,128}) {
        NSString *name = [NSString stringWithFormat:@"dense%d",n];
        id<MTLFunction> f = [lib newFunctionWithName:name];
        if (!f) return 5;
        id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:f error:&err];
        if (!p) { NSLog(@"%@",err); return 6; }
        std::fill_n(c,D*D,NAN);
        std::vector<double> times;
        for (int rep=-3;rep<7;rep++) {
            id<MTLCommandBuffer> cmd = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:p];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:B offset:0 atIndex:1];
            [enc setBuffer:C offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(D/n,D/(m2?64:n),1) threadsPerThreadgroup:MTLSizeMake(n*2,1,1)];
            [enc endEncoding];
            auto start=std::chrono::steady_clock::now();
            [cmd commit]; [cmd waitUntilCompleted];
            double wall=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            if (cmd.status!=MTLCommandBufferStatusCompleted) { NSLog(@"%@",cmd.error);return 7; }
            double ms=(cmd.GPUEndTime-cmd.GPUStartTime)*1e3;
            if (!(ms>0.)) return 8;
            if (rep>=0) times.push_back(ms);
            printf("{\"device\":\"%s\",\"dense_n\":%d,\"rep\":%d,\"wall_ms\":%.7f,\"gpu_ms\":%.7f,\"TFLOPs\":%.7f}\n",
                d.name.UTF8String,n,rep,wall,ms,2.*D*D*D/(ms*1e9));
        }
        for (uint32_t i=0;i<D*D;i++) if (!std::isfinite(c[i])) return 9;
        for (uint32_t i=0;i<128;i++) {
            int r=(i*173+63)%D, s=(i*127+37)%D;
            float ref=0.f;
            for (uint32_t k=0;k<D;k++) ref+=float(a[r*D+k])*float(b[s*D+k]);
            if (ref!=c[r*D+s]) {
                fprintf(stderr,"Mismatch %d,%d cpu %.9g gpu %.9g\n",r,s,ref,c[r*D+s]);return 10;
            }
        }
        std::sort(times.begin(),times.end());
        printf("{\"dense_n\":%d,\"max_threads\":%lu,\"checked\":128,\"median_gpu_ms\":%.7f,\"median_TFLOPs\":%.7f}\n",
            n,(unsigned long)p.maxTotalThreadsPerThreadgroup,times[3],2.*D*D*D/(times[3]*1e9));
    }
    return 0;
 }
}
