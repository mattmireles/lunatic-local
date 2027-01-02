// usage: ffhost <ff.metal> <weights.bin (copies x row-major tensor bytes)> <K> <N> <rows(total)> <act.f32> <kernel[mode]> <reps> <copies> <bytes_per_copy> <out.f32> <label>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
#include <sys/stat.h>
int main(int argc, char** argv) {
    if (argc != 13) { fprintf(stderr, "bad args\n"); return 2; }
    const char* metalPath = argv[1]; const char* wfile = argv[2];
    const uint32_t K = atoi(argv[3]), N = atoi(argv[4]), rows = atoi(argv[5]);
    const char* actPath = argv[6]; std::string kernel = argv[7];
    const int reps = atoi(argv[8]); const int copies = atoi(argv[9]);
    const uint64_t bytes = strtoull(argv[10], nullptr, 10);
    const char* outPath = argv[11]; const char* label = argv[12];
    const uint32_t nb = K / 128;
    const uint32_t mode = (kernel.size() > 2 && kernel[kernel.size() - 2] == 'm') ? (uint32_t)atoi(kernel.c_str() + kernel.size() - 1) : 0;
    if (mode || kernel != "ff" || copies <= 0 || reps <= 0 || reps % 2 == 0 ||
        rows != (size_t)N * copies || N == 0 || K % 128 || bytes != (size_t)N * nb * 28) return 2;
    @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); if (!dev) { fprintf(stderr, "no device\n"); return 3; }
    id<MTLCommandQueue> q = [dev newCommandQueue]; NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metalPath] encoding:NSUTF8StringEncoding error:&err];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 5; }
    id<MTLComputePipelineState> pMV = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mv_ff"] error:&err];
    id<MTLComputePipelineState> pS = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"x_sums"] error:&err];
    if (!pMV || !pS) { fprintf(stderr, "pipe: %s\n", err.description.UTF8String); return 6; }
    std::vector<float> x(K);
    { FILE* f = fopen(actPath, "rb"); if (!f || fread(x.data(), 4, K, f) != K) { fprintf(stderr, "act read\n"); return 7; } fclose(f); }
    id<MTLBuffer> bx = [dev newBufferWithBytes:x.data() length:(size_t)K * 4 options:MTLResourceStorageModeShared];
    struct stat st; uint64_t wt = 0; if (stat(wfile, &st) == 0) wt = (uint64_t)st.st_size;
    if (wt != bytes * copies) return 4;
    id<MTLBuffer> bw = [dev newBufferWithLength:(size_t)wt options:MTLResourceStorageModeShared];
    { FILE* f = fopen(wfile, "rb"); if (!f || fread(bw.contents, 1, (size_t)wt, f) != (size_t)wt) { fprintf(stderr, "weights read\n"); return 7; } fclose(f); }
    id<MTLBuffer> bS = [dev newBufferWithLength:(size_t)nb * 4 + 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:(size_t)rows * 4 options:MTLResourceStorageModeShared];
    struct Pc { uint32_t rows, nb, mode, pad; } pc = { rows, nb, mode, 0 };
    auto run = [&](bool build) {
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        if (build) { [e setComputePipelineState:pS]; [e setBuffer:bx offset:0 atIndex:0]; [e setBuffer:bS offset:0 atIndex:1]; [e setBytes:&pc length:16 atIndex:30];
                     [e dispatchThreads:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; }
        [e setComputePipelineState:pMV]; [e setBuffer:bw offset:0 atIndex:0]; [e setBuffer:bx offset:0 atIndex:1]; [e setBuffer:by offset:0 atIndex:2]; [e setBuffer:bS offset:0 atIndex:4]; [e setBytes:&pc length:16 atIndex:30];
        [e dispatchThreadgroups:MTLSizeMake((rows + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "gpu: %s\n", cb.error.description.UTF8String); exit(8); }
        return (double)(cb.GPUEndTime - cb.GPUStartTime);
    };
    const size_t span = (size_t)N * sizeof(float);
    auto verify = [&]() {
        float *y = (float*)by.contents;
        for (uint32_t i = 0; i < N; i++) if (!std::isfinite(y[i])) exit(9);
        for (int c = 1; c < copies; ++c) if (memcmp(y, y + c * (size_t)N, span)) exit(10);
    };
    memset(by.contents, 0xff, span * copies);
    run(true);
    verify();
    std::vector<float> reference(N);
    memcpy(reference.data(), by.contents, span);
    std::vector<double> ts, ws;
    for (int r = 0; r < reps; r++) {
        if (r == 0 || r == reps - 1) memset(by.contents, 0xff, span * copies);
        auto t0 = std::chrono::steady_clock::now();
        double gpu = run(true) * 1e6;
        double wall = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (!(gpu > 0 && wall > 0)) return 11;
        ts.push_back(gpu);
        ws.push_back(wall);
        if (r == 0 || r == reps - 1) {
            verify();
            if (memcmp(reference.data(), by.contents, span)) return 12;
        }
    }
    FILE* f = fopen(outPath,"wb");
    if (!f || fwrite(by.contents, 1, span, f) != span || fclose(f)) return 13;
    printf("{\"gpu_us\":[");
    for (int i = 0; i < reps; ++i) printf("%s%.6f",i ? "," : "", ts[i]);
    printf("],\"wall_us\":[");
    for (int i = 0; i < reps; ++i) printf("%s%.6f",i ? "," : "", ws[i]);
    std::sort(ts.begin(), ts.end()); std::sort(ws.begin(), ws.end()); double med = ts[ts.size()/2];
    printf("],\"sums_timed\":true,\"verified_copies\":%d,\"wall_med\":%.6f,",copies,ws[ws.size()/2]);
    printf("\"label\":\"%s\",\"kernel\":\"%s\",\"mode\":%u,\"K\":%u,\"N\":%u,\"rows\":%u,\"copies\":%d,\"us_min\":%.6f,\"us_med\":%.6f,\"us_max\":%.6f,\"GBps_med\":%.2f}\n",
           label, kernel.c_str(), mode, K, N, rows, copies, ts[0], med, ts.back(), (double)copies * bytes / med / 1e3);
    }
    return 0;
}
