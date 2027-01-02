// Isolated M5 repeated-KV attention benchmark for kv_attn.metal.
// Usage: kvbench <metallib> <kernel> <kv_len> <S> <layers> <R> [dump_dir]
// Times one decode token = `layers` dispatches (16 attention layers for Qwen35),
// each reading its own layer's FP16 K/V buffer. With dump_dir (layers=1, small
// kv_len) writes q.f32, k.u32, v.u32 and part.f32 for independent validation.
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

struct Pc {
    uint kv_len, S, n_heads, n_kv, hd, group, part_warp;
    float scale;
};

static void write_file(const char* path, const void* ptr, size_t len) {
    ofstream(path, ios::binary).write((const char*)ptr, len);
}

int main(int argc, char** argv) { @autoreleasepool {
    assert(argc >= 7);
    string libpath = argv[1], kernel = argv[2];
    uint kv_len = atoi(argv[3]), S = atoi(argv[4]), layers = atoi(argv[5]), R = atoi(argv[6]);
    const char* dump = argc >= 8 ? argv[7] : nullptr;
    const uint n_heads = 24, n_kv = 4, hd = 256, hd2 = hd / 2;
    const uint kvw2 = n_kv * hd2;
    const uint pad = 2 + 2 * hd2; // 258
    size_t q_bytes = (size_t)n_heads * hd * 4;
    size_t kv_layer_bytes = (size_t)kv_len * kvw2 * 4;
    size_t part_count = (size_t)n_heads * S * 8 * pad;
    auto dev = MTLCreateSystemDefaultDevice();
    auto queue = [dev newCommandQueue];
    NSError* err = nil;
    auto lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:libpath.c_str()]] error:&err];
    if (!lib) { NSLog(@"%@", err); return 2; }
    auto pipe = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:kernel.c_str()]] error:&err];
    if (!pipe) { NSLog(@"%@", err); return 3; }
    auto opts = MTLResourceStorageModeShared;
    auto qbuf = [dev newBufferWithLength:q_bytes options:opts];
    auto kbuf = [dev newBufferWithLength:kv_layer_bytes * layers options:opts];
    auto vbuf = [dev newBufferWithLength:kv_layer_bytes * layers options:opts];
    auto pbuf = [dev newBufferWithLength:part_count * 4 * max(1u, layers) options:opts];
    assert(qbuf && kbuf && vbuf && pbuf);
    // Deterministic finite inputs.
    float* q = (float*)qbuf.contents;
    for (uint i = 0; i < n_heads * hd; i++) q[i] = sinf((float)i * 0.37f) * 0.5f;
    auto fill_kv = [&](void* dst, size_t count, uint64_t seed) {
        uint16_t* h = (uint16_t*)dst;
        uint64_t x = seed;
        for (size_t i = 0; i < count; i++) {
            x = x * 6364136223846793005ull + 1442695040888963407ull;
            uint32_t r = (uint32_t)(x >> 32);
            uint16_t sign = (uint16_t)((r >> 31) & 1u) << 15;
            uint16_t exp = (uint16_t)(0x36u + ((r >> 8) & 7u)) << 10; // ~0.05..2.0
            uint16_t man = (uint16_t)(r & 0x3ffu);
            h[i] = sign | exp | man;
        }
    };
    fill_kv(kbuf.contents, (size_t)kv_len * kvw2 * layers * 2, 0x12345678ull);
    fill_kv(vbuf.contents, (size_t)kv_len * kvw2 * layers * 2, 0x9abcdef0ull);
    memset(pbuf.contents, 0, part_count * 4 * max(1u, layers));
    Pc pc = {kv_len, S, n_heads, n_kv, hd, R, pad, 1.0f / sqrtf((float)hd)};
    MTLSize grid = MTLSizeMake((n_heads / R) * S, 1, 1);
    MTLSize threads = MTLSizeMake(256, 1, 1);
    for (int rep = -2; rep < 7; rep++) { @autoreleasepool {
        auto t0 = Clock::now();
        auto cb = [queue commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:pipe];
        [e setBytes:&pc length:sizeof(pc) atIndex:4];
        for (uint l = 0; l < layers; l++) {
            [e setBuffer:qbuf offset:0 atIndex:0];
            [e setBuffer:kbuf offset:(size_t)l * kv_layer_bytes atIndex:1];
            [e setBuffer:vbuf offset:(size_t)l * kv_layer_bytes atIndex:2];
            [e setBuffer:pbuf offset:(size_t)l * part_count * 4 atIndex:3];
            [e dispatchThreadgroups:grid threadsPerThreadgroup:threads];
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(!cb.error);
        double wall = chrono::duration<double, micro>(Clock::now() - t0).count();
        double gpu = 1e6 * (cb.GPUEndTime - cb.GPUStartTime);
        printf("{\"kernel\":\"%s\",\"kv_len\":%u,\"S\":%u,\"layers\":%u,\"R\":%u,\"rep\":%d,\"wall_us\":%.3f,\"gpu_us\":%.3f}\n",
               kernel.c_str(), kv_len, S, layers, R, rep, wall, gpu);
        fflush(stdout);
    }}
    if (dump) {
        string d = dump;
        write_file((d + "/q.f32").c_str(), qbuf.contents, q_bytes);
        write_file((d + "/k.u32").c_str(), kbuf.contents, kv_layer_bytes);
        write_file((d + "/v.u32").c_str(), vbuf.contents, kv_layer_bytes);
        write_file((d + "/part.f32").c_str(), pbuf.contents, part_count * 4);
    }
    return 0;
}}
