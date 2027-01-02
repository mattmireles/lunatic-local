// Isolated benchmark/check harness for the M5 block-1024 WHT kernels in wht.metal.
// Usage: fwbench <metallib> <kernel> <width> <rows> <perm> <f16:0|1>
//                 <x.bin> <signs.bin> <out.bin> [copies]
// Writes JSON timing lines to stdout and the final output rows to <out.bin>.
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
#include <vector>
using namespace std;
using Clock = chrono::steady_clock;

static void readfile(const char* path, void* ptr, size_t len) {
    ifstream f(path, ios::binary);
    assert(f && f.read((char*)ptr, len));
}

int main(int argc, char** argv) { @autoreleasepool {
    assert(argc >= 10);
    string libpath = argv[1], name = argv[2];
    uint width = atoi(argv[3]), rows = atoi(argv[4]), perm = atoi(argv[5]);
    bool f16 = atoi(argv[6]) != 0;
    uint copies = argc >= 11 ? atoi(argv[10]) : (rows == 1 ? 128u : 128u);
    uint elem = f16 ? 2u : 4u;
    size_t xb = (size_t)rows * width * elem, sb = (size_t)width * elem, yb = xb;
    uint dims[4] = {width, rows, 0, perm};
    auto dev = MTLCreateSystemDefaultDevice();
    auto queue = [dev newCommandQueue];
    NSError* err = nil;
    auto lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:libpath.c_str()]] error:&err];
    if (!lib) { NSLog(@"%@", err); return 2; }
    auto pipe = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]] error:&err];
    if (!pipe) { NSLog(@"%@", err); return 3; }
    auto opts = MTLResourceStorageModeShared;
    auto x = [dev newBufferWithLength:xb options:opts];
    auto s = [dev newBufferWithLength:sb options:opts];
    auto y = [dev newBufferWithLength:yb * copies options:opts];
    assert(x && s && y);
    readfile(argv[7], x.contents, xb);
    readfile(argv[8], s.contents, sb);
    memset(y.contents, 0xFF, yb * copies);
    MTLSize grid = MTLSizeMake(width / 1024, rows, 1);
    bool warp = name.find("warp") != string::npos;
    MTLSize threads = MTLSizeMake(warp ? 32 : 256, 1, 1);
    for (int rep = -2; rep < 7; rep++) { @autoreleasepool {
        auto t0 = Clock::now();
        auto cb = [queue commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:pipe];
        [e setBytes:dims length:sizeof(dims) atIndex:3];
        [e setBuffer:x offset:0 atIndex:0];
        [e setBuffer:s offset:0 atIndex:1];
        for (uint j = 0; j < copies; j++) {
            [e setBuffer:y offset:(size_t)j * yb atIndex:2];
            [e dispatchThreadgroups:grid threadsPerThreadgroup:threads];
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(!cb.error);
        double wall = chrono::duration<double, micro>(Clock::now() - t0).count() / copies;
        double gpu = 1e6 * (cb.GPUEndTime - cb.GPUStartTime) / copies;
        printf("{\"kernel\":\"%s\",\"width\":%u,\"rows\":%u,\"perm\":%u,\"f16\":%d,\"rep\":%d,\"copies\":%u,\"wall_us\":%.3f,\"gpu_us\":%.3f}\n",
               name.c_str(), width, rows, perm, int(f16), rep, copies, wall, gpu);
        fflush(stdout);
    }}
    // Validate all copies agree, output is finite, and write copy 0.
    auto bytes = (const uint8_t*)y.contents;
    for (uint j = 1; j < copies; j++) assert(memcmp(bytes, bytes + (size_t)j * yb, yb) == 0);
    if (f16) {
        for (size_t i = 0; i < yb / 2; i++) {
            _Float16 v;
            memcpy(&v, bytes + i * 2, 2);
            assert(isfinite((float)v));
        }
    } else {
        for (size_t i = 0; i < yb / 4; i++) {
            float v;
            memcpy(&v, bytes + i * 4, 4);
            assert(isfinite(v));
        }
    }
    ofstream(argv[9], ios::binary).write((const char*)bytes, yb);
    return 0;
}}
