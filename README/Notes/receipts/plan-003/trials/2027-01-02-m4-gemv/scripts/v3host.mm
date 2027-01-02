// usage: v3host <v3.metal> <tiles.bin> <K> <N(total rows incl. copies)> <act.f32> <kernel[mode]> <reps> <copies> <payload_bytes_per_copy> <out.f32> <label>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
#include <sys/stat.h>
int main(int argc, char** argv) {
    if (argc < 12) { fprintf(stderr, "bad args\n"); return 2; }
    const char* metalPath = argv[1]; const char* tiles = argv[2];
    const uint32_t K = atoi(argv[3]); const uint32_t rows = atoi(argv[4]);
    const char* actPath = argv[5]; std::string kernel = argv[6];
    const int reps = atoi(argv[7]); const int copies = atoi(argv[8]);
    const uint64_t bytes = strtoull(argv[9], nullptr, 10);
    const char* outPath = argv[10]; const char* label = argv[11];
    const uint32_t nb = K / 128, nbt = nb / 4;
    const uint32_t mode = (kernel.size() > 3 && kernel[kernel.size() - 2] == 'm') ? (uint32_t)atoi(kernel.c_str() + kernel.size() - 1) : 0;
    std::string kn = kernel.substr(0, kernel.size() - (mode ? 2 : 0));
    if (kernel == "mv_v3stream") kn = "mv_v3str"; if (kernel == "mv_v3bytes") kn = "mv_v3byt";
    @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); if (!dev) { fprintf(stderr, "no device\n"); return 3; }
    id<MTLCommandQueue> q = [dev newCommandQueue]; NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metalPath] encoding:NSUTF8StringEncoding error:&err];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 5; }
    const char* f32n = (kernel.rfind("mv_v3td",0)==0) ? "mv_v3td" : (kernel.rfind("mv_v3t",0)==0) ? "mv_v3t" : kn == "mv_v3h" ? "mv_v3h" : kn == "mv_v3s2" ? "mv_v3s2" : kn == "mv_v3str" ? "mv_v3stream" : kn == "mv_v3byt" ? "mv_v3bytes" : "mv_v3";
    const bool htab = kn == "mv_v3h" || kernel.rfind("mv_v3t",0)==0;
    id<MTLComputePipelineState> pMV = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:f32n]] error:&err];
    id<MTLComputePipelineState> pTB = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tb_build"] error:&err];
    id<MTLComputePipelineState> pS = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tb_sums"] error:&err];
    if (!pMV || !pTB || !pS) { fprintf(stderr, "pipe: %s\n", err.description.UTF8String); return 6; }
    std::vector<float> x(K);
    { FILE* f = fopen(actPath, "rb"); if (!f || fread(x.data(), 4, K, f) != K) { fprintf(stderr, "act read\n"); return 7; } fclose(f); }
    id<MTLBuffer> bx = [dev newBufferWithBytes:x.data() length:(size_t)K * 4 options:MTLResourceStorageModeShared];
    struct stat st; uint64_t wt = 0; if (stat(tiles, &st) == 0) wt = (uint64_t)st.st_size;
    id<MTLBuffer> bw = [dev newBufferWithLength:(size_t)wt options:MTLResourceStorageModeShared];
    { FILE* f = fopen(tiles, "rb"); if (!f || fread(bw.contents, 1, (size_t)wt, f) != (size_t)wt) { fprintf(stderr, "tiles read\n"); return 7; } fclose(f); }
    const size_t fb = (size_t)nb * 26 * 256 * 4, hb = (size_t)nb * 26 * 256 * 2;
    id<MTLBuffer> bT = [dev newBufferWithLength:(htab ? fb + hb : fb) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bS = [dev newBufferWithLength:(size_t)nb * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:(size_t)rows * 4 options:MTLResourceStorageModeShared];
    struct Pc { uint32_t rows, nb, mode, nbt; } pc = { rows, nb, mode, nbt };
    auto run = [&](bool build, bool compute) {
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        if (build) { [e setComputePipelineState:pS]; [e setBuffer:bx offset:0 atIndex:0]; [e setBuffer:bS offset:0 atIndex:1]; [e setBytes:&pc length:16 atIndex:30]; [e dispatchThreads:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; [e setComputePipelineState:pTB]; [e setBuffer:bx offset:0 atIndex:0]; [e setBuffer:bT offset:(htab ? hb : 0) atIndex:1]; [e setBytes:&pc length:16 atIndex:30];
                     [e dispatchThreads:MTLSizeMake(nb * 26, 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 8, 1)]; }
        if (!compute) { [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; return 0.0; }
        [e setComputePipelineState:pMV]; [e setBuffer:bw offset:0 atIndex:0]; [e setBuffer:bT offset:0 atIndex:1]; [e setBuffer:by offset:0 atIndex:2]; [e setBuffer:bS offset:0 atIndex:4]; [e setBytes:&pc length:16 atIndex:30];
        [e dispatchThreadgroups:MTLSizeMake((rows + 1023) / 1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "gpu: %s\n", cb.error.description.UTF8String); exit(8); }
        return (double)(cb.GPUEndTime - cb.GPUStartTime);
    };
    run(true, false);
    if (htab) { float* tf = (float*)((uint8_t*)bT.contents + hb); __fp16* th = (__fp16*)bT.contents; for (size_t i = 0; i < (size_t)nb * 26 * 256; i++) th[i] = (__fp16)tf[i]; }
    run(false, true);
    { FILE* f = fopen(outPath, "wb"); fwrite(by.contents, 4, (size_t)(rows / copies), f); fclose(f); }
    std::vector<double> ts; for (int r = 0; r < reps; r++) ts.push_back(run(false, true));
    std::sort(ts.begin(), ts.end()); double med = ts[ts.size() / 2];
    printf("{\"label\":\"%s\",\"kernel\":\"%s\",\"mode\":%u,\"K\":%u,\"rows\":%u,\"copies\":%d,\"payload_bytes\":%llu,\"us_min\":%.1f,\"us_med\":%.1f,\"us_max\":%.1f,\"GBps_med\":%.1f}\n",
           label, kernel.c_str(), mode, K, rows, copies, (unsigned long long)(copies * bytes), ts[0] * 1e6, med * 1e6, ts.back() * 1e6, (double)copies * bytes / med / 1e9);
    }
    return 0;
}
