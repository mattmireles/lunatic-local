// Peak stable-stream f16 (and f32) matrix multiply-accumulate throughput on the Metal GPU.
// Each simdgroup executes ACC independent 8x8x8 simdgroup MMA ops per loop iteration; buffers are tiny
// so the measured FLOPs are register/compute bound, not DRAM bound. Usage: simd_peak [threadgroups] [reps]
import Foundation
import Metal
let device = MTLCreateSystemDefaultDevice()!
let ntg = CommandLine.arguments.count > 1 ? Int(CommandLine.arguments[1]) ?? 512 : 512
let reps = CommandLine.arguments.count > 2 ? Int(CommandLine.arguments[2]) ?? 4096 : 4096
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void peak_half(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]],
                      device float *o [[buffer(2)]], constant uint &reps [[buffer(3)]],
                      uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    simdgroup_half8x8 A, B0, B1, B2, B3;
    simdgroup_float8x8 C0 = simdgroup_float8x8(0.0), C1 = simdgroup_float8x8(0.0), C2 = simdgroup_float8x8(0.0), C3 = simdgroup_float8x8(0.0);
    simdgroup_load(A, a + (tg & 31) * 64, 8);
    simdgroup_load(B0, b + 0, 8);
    simdgroup_load(B1, b + 64, 8);
    simdgroup_load(B2, b + 128, 8);
    simdgroup_load(B3, b + 192, 8);
    for (uint r = 0; r < reps; ++r) {
        simdgroup_multiply_accumulate(C0, A, B0, C0);
        simdgroup_multiply_accumulate(C1, A, B1, C1);
        simdgroup_multiply_accumulate(C2, A, B2, C2);
        simdgroup_multiply_accumulate(C3, A, B3, C3);
    }
    simdgroup_store(C0, o + (tg * 4 + 0) * 64, 8);
    simdgroup_store(C1, o + (tg * 4 + 1) * 64, 8);
    simdgroup_store(C2, o + (tg * 4 + 2) * 64, 8);
    simdgroup_store(C3, o + (tg * 4 + 3) * 64, 8);
}
kernel void peak_float(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                       device float *o [[buffer(2)]], constant uint &reps [[buffer(3)]],
                       uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    simdgroup_float8x8 A;
    simdgroup_float8x8 B0, B1, B2, B3;
    simdgroup_float8x8 C0 = simdgroup_float8x8(0.0), C1 = simdgroup_float8x8(0.0), C2 = simdgroup_float8x8(0.0), C3 = simdgroup_float8x8(0.0);
    simdgroup_load(A, a + (tg & 31) * 64, 8);
    simdgroup_load(B0, b + 0, 8);
    simdgroup_load(B1, b + 64, 8);
    simdgroup_load(B2, b + 128, 8);
    simdgroup_load(B3, b + 192, 8);
    for (uint r = 0; r < reps; ++r) {
        simdgroup_multiply_accumulate(C0, A, B0, C0);
        simdgroup_multiply_accumulate(C1, A, B1, C1);
        simdgroup_multiply_accumulate(C2, A, B2, C2);
        simdgroup_multiply_accumulate(C3, A, B3, C3);
    }
    simdgroup_store(C0, o + (tg * 4 + 0) * 64, 8);
    simdgroup_store(C1, o + (tg * 4 + 1) * 64, 8);
    simdgroup_store(C2, o + (tg * 4 + 2) * 64, 8);
    simdgroup_store(C3, o + (tg * 4 + 3) * 64, 8);
}

kernel void peak8(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]],
                  device float *o [[buffer(2)]], constant uint &reps [[buffer(3)]],
                  uint tg [[threadgroup_position_in_grid]]) {
    simdgroup_half8x8 A, B0, B1, B2, B3, B4, B5, B6, B7;
    simdgroup_float8x8 C0 = simdgroup_float8x8(0.0), C1 = simdgroup_float8x8(0.0), C2 = simdgroup_float8x8(0.0), C3 = simdgroup_float8x8(0.0);
    simdgroup_float8x8 C4 = simdgroup_float8x8(0.0), C5 = simdgroup_float8x8(0.0), C6 = simdgroup_float8x8(0.0), C7 = simdgroup_float8x8(0.0);
    simdgroup_load(A, a + (tg & 31) * 64, 8);
    simdgroup_load(B0, b + 0, 8); simdgroup_load(B1, b + 64, 8); simdgroup_load(B2, b + 128, 8); simdgroup_load(B3, b + 192, 8);
    simdgroup_load(B4, b + 256, 8); simdgroup_load(B5, b + 320, 8); simdgroup_load(B6, b + 384, 8); simdgroup_load(B7, b + 448, 8);
    for (uint r = 0; r < reps; ++r) {
        simdgroup_multiply_accumulate(C0, A, B0, C0); simdgroup_multiply_accumulate(C1, A, B1, C1);
        simdgroup_multiply_accumulate(C2, A, B2, C2); simdgroup_multiply_accumulate(C3, A, B3, C3);
        simdgroup_multiply_accumulate(C4, A, B4, C4); simdgroup_multiply_accumulate(C5, A, B5, C5);
        simdgroup_multiply_accumulate(C6, A, B6, C6); simdgroup_multiply_accumulate(C7, A, B7, C7);
    }
    simdgroup_store(C0, o + (tg * 8 + 0) * 64, 8); simdgroup_store(C1, o + (tg * 8 + 1) * 64, 8);
    simdgroup_store(C2, o + (tg * 8 + 2) * 64, 8); simdgroup_store(C3, o + (tg * 8 + 3) * 64, 8);
    simdgroup_store(C4, o + (tg * 8 + 4) * 64, 8); simdgroup_store(C5, o + (tg * 8 + 5) * 64, 8);
    simdgroup_store(C6, o + (tg * 8 + 6) * 64, 8); simdgroup_store(C7, o + (tg * 8 + 7) * 64, 8);
}
"""
let lib = try device.makeLibrary(source: src, options: nil)
let q = device.makeCommandQueue()!
func buf(_ bytes: Int) -> MTLBuffer { device.makeBuffer(length: bytes, options: .storageModeShared)! }
let a16 = buf(32 * 64 * 2), b16 = buf(512 * 2), o16 = buf(ntg * 256 * 4)
let a32 = buf(32 * 64 * 4), b32 = buf(256 * 4), o32 = buf(ntg * 256 * 4)
memset(a16.contents(), 0x3c, 32 * 64 * 2); memset(b16.contents(), 0x3c, 512 * 2)
memset(a32.contents(), 0x3f, 32 * 64 * 4); memset(b32.contents(), 0x3f, 256 * 4)
func run(_ name: String, _ ab: MTLBuffer, _ bb: MTLBuffer, _ ob: MTLBuffer) -> Double {
    let pso = try! device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
    var reps32 = UInt32(reps)
    func once() -> Double {
        let cb = q.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pso); enc.setBuffer(ab, offset: 0, index: 0); enc.setBuffer(bb, offset: 0, index: 1)
        enc.setBuffer(ob, offset: 0, index: 2); enc.setBytes(&reps32, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: ntg, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        return cb.gpuEndTime - cb.gpuStartTime
    }
    for _ in 0..<8 { _ = once() }
    var times: [Double] = []
    for _ in 0..<15 { times.append(once()) }
    times.sort()
    let med = times[times.count / 2]
    let acc: Double = name == "peak8" ? 8.0 : 4.0
    let flops = Double(ntg) * Double(reps) * acc * 1024.0
    let tflops = flops / med / 1e12
    print(String(format: "%@ threadgroups=%d reps=%d median=%.4f ms min=%.4f ms peak_median=%.2f TFLOPS peak_min=%.2f TFLOPS", name, ntg, reps, med * 1e3, times[0] * 1e3, tflops, flops / times[0] / 1e12))
    return tflops
}
_ = run("peak_half", a16, b16, o16)
let o8 = buf(ntg * 512 * 4)
_ = run("peak8", a16, b16, o8)
_ = run("peak_float", a32, b32, o32)
