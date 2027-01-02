// Isolated M5 PTQ1_0 prefill benchmark for the kernels in pf_m5.metal.
// Usage: prefbench <metallib> <kernel> <gguf> <offset> <n> <k> <m> <x.f16> <out.f32> [copies]
// Allocates `copies` copies of the weight matrix (up to ~256 MiB) as the receipt
// custom.mm does, dispatches once per copy in one command buffer, reports
// averaged GPU/wall time per full projection, and writes the first copy's output.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
using namespace std;
using Clock = chrono::steady_clock;

static void readfile(const char* path, void* ptr, size_t len, long long offset = 0) {
    ifstream f(path, ios::binary);
    assert(f);
    if (offset) f.seekg(offset);
    assert(f.read((char*)ptr, len));
}

int main(int argc, char** argv) { @autoreleasepool {
    assert(argc >= 10);
    string libpath = argv[1], kernel = argv[2], gguf = argv[3];
    long long off = atoll(argv[4]);
    uint n = atoi(argv[5]), k = atoi(argv[6]), m = atoi(argv[7]);
    size_t wb = (size_t)n * (k / 128) * 28;
    size_t xb = (size_t)m * k * 2, yb = (size_t)m * n * 4;
    uint copies = argc >= 11 ? atoi(argv[10])
                             : (uint)min<size_t>(512, max<size_t>(1, ((256ull << 20) + wb - 1) / wb));
    uint dims[4] = {k, n, m, 0};
    auto dev = MTLCreateSystemDefaultDevice();
    auto queue = [dev newCommandQueue];
    NSError* err = nil;
    auto lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:libpath.c_str()]] error:&err];
    if (!lib) { NSLog(@"%@", err); return 2; }
    auto pipe = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:kernel.c_str()]] error:&err];
    if (!pipe) { NSLog(@"%@", err); return 3; }
    auto opts = MTLResourceStorageModeShared;
    auto x = [dev newBufferWithLength:xb options:opts];
    auto w = [dev newBufferWithLength:wb * copies options:opts];
    auto y = [dev newBufferWithLength:yb * copies options:opts];
    assert(x && w && y);
    readfile(argv[8], x.contents, xb);
    readfile(gguf.c_str(), w.contents, wb, off);
    for (uint i = 1; i < copies; i++) memcpy((char*)w.contents + i * wb, w.contents, wb);
    memset(y.contents, 0xFF, yb * copies);
    MTLSize grid, threads;
    if (kernel == "pf_n64" || kernel == "pf_n64_seq") { grid = MTLSizeMake(n / 64, m / 128, 1); threads = MTLSizeMake(128, 1, 1); }
    else if (kernel == "pf_ref64") { grid = MTLSizeMake(n / 32, m / 64, 1); threads = MTLSizeMake(64, 1, 1); }
    else { grid = MTLSizeMake(n / 32, m / 128, 1); threads = MTLSizeMake(128, 1, 1); }
    for (int rep = -2; rep < 7; rep++) { @autoreleasepool {
        auto t0 = Clock::now();
        auto cb = [queue commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:pipe];
        [e setBytes:dims length:sizeof(dims) atIndex:3];
        [e setBuffer:x offset:0 atIndex:1];
        for (uint j = 0; j < copies; j++) {
            [e setBuffer:w offset:(size_t)j * wb atIndex:0];
            [e setBuffer:y offset:(size_t)j * yb atIndex:2];
            [e dispatchThreadgroups:grid threadsPerThreadgroup:threads];
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(!cb.error);
        double wall = chrono::duration<double, micro>(Clock::now() - t0).count() / copies;
        double gpu = 1e6 * (cb.GPUEndTime - cb.GPUStartTime) / copies;
        printf("{\"kernel\":\"%s\",\"n\":%u,\"k\":%u,\"m\":%u,\"rep\":%d,\"copies\":%u,\"wall_us\":%.3f,\"gpu_us\":%.3f}\n",
               kernel.c_str(), n, k, m, rep, copies, wall, gpu);
        fflush(stdout);
    }}
    auto bytes = (const uint8_t*)y.contents;
    for (uint j = 1; j < copies; j++) assert(memcmp(bytes, bytes + (size_t)j * yb, yb) == 0);
    for (size_t i = 0; i < yb / 4; i++) {
        float v;
        memcpy(&v, bytes + i * 4, 4);
        assert(isfinite(v));
    }
    ofstream(argv[9], ios::binary).write((const char*)bytes, yb);
    return 0;
}}
