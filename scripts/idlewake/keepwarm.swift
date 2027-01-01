// keepwarm: commit one trivial Metal compute dispatch every INTERVAL_MS while "on".
// Controlled over stdin: "on", "off", "quit". Used only to test whether the idle penalty is GPU power state.
// Usage: keepwarm [interval_ms] [buffer_MB]   (0 MB = one tiny dispatch; >0 MB = read+write that much memory per tick)
// Build: swiftc -O keepwarm.swift -o keepwarm
import Foundation
import Metal

let interval = UInt32((CommandLine.arguments.count > 1 ? Int(CommandLine.arguments[1]) : 20) ?? 20)
guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
    FileHandle.standardError.write("no Metal device\n".data(using: .utf8)!)
    exit(2)
}
let src = "kernel void tick(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = o[i] + 1u; }"
let lib = try! device.makeLibrary(source: src, options: nil)
let pso = try! device.makeComputePipelineState(function: lib.makeFunction(name: "tick")!)
let mb = CommandLine.arguments.count > 2 ? (Int(CommandLine.arguments[2]) ?? 0) : 0
let n = max(1024, mb * 1024 * 1024 / 4)          // uint elements; with MB > 0 every tick streams the whole buffer
let buf = device.makeBuffer(length: n * 4, options: .storageModePrivate)!
var running = false
let lock = NSLock()
var quit = false

func tick() {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(buf, offset: 0, index: 0)
    enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
}

let worker = Thread {
    while true {
        lock.lock(); let r = running; let q = quit; lock.unlock()
        if q { return }
        if r { tick() }
        usleep(interval * 1000)
    }
}
worker.start()
print("ready"); fflush(stdout)
while let line = readLine() {
    lock.lock()
    switch line.trimmingCharacters(in: .whitespaces) {
    case "on": running = true
    case "off": running = false
    case "quit": quit = true
    default: break
    }
    lock.unlock()
    print("ok"); fflush(stdout)
    if line == "quit" { break }
}
