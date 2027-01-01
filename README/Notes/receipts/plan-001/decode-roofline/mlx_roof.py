"""Practical FP16 matmul rate of this GPU with Apple's MLX: a big square matmul and a loop over
the 4B model's prefill GEMM shapes at M=512 tokens. Prints TFLOPS and the tokens per second the
same weight work would allow if the GPU ran only these matmuls at this rate."""
import sys, time
import mlx.core as mx

def rate(flops_per_call, fn, reps=12, warm=3):
    for _ in range(warm):
        mx.eval(fn())
    out = [fn() for _ in range(reps)]
    mx.eval(out)
    t0 = time.perf_counter(); mx.eval(out); dt = time.perf_counter() - t0  # synchronize
    best = 1e9
    for _ in range(4):
        o = fn(); t0 = time.perf_counter(); mx.eval(o); best = min(best, time.perf_counter() - t0)
    return flops_per_call / best

for n in (4096, 8192):
    a = mx.random.uniform(shape=(n, n)).astype(mx.float16); b = mx.random.uniform(shape=(n, n)).astype(mx.float16)
    tf = rate(2.0 * n ** 3, lambda: a @ b)
    print(f"{mx.default_device()} MLX FP16 matmul {n}^3: {tf / 1e12:.1f} TFLOPS")

# Qwen3.5-4B Q4_K_M weight shapes per layer type (rows x K), 32 layers: 24 linear-attention, 8 full
# attention; a 16/16 split of two feed-forward widths. Every tensor once per token.
shapes = []
for i in range(24):
    shapes += [(8192, 2560), (4096, 2560), (32, 2560), (32, 2560), (2560, 4608), (2560, 2560)]
for i in range(8):
    shapes += [(8192, 2560), (4096, 2560), (1024, 2560), (2048, 2560), (4096, 2560), (2560, 4096)]
for i in range(32):
    shapes += [(9216, 2560), (9216, 2560), (2560, 9216 if i < 16 else 4608)]
shapes += [(248320, 2560)]
M = int(sys.argv[1]) if len(sys.argv) > 1 else 512
X = mx.random.uniform(shape=(M, 2560)).astype(mx.float16)
pairs = [(mx.random.uniform(shape=(M, k)).astype(mx.float16), mx.random.uniform(shape=(r, k)).astype(mx.float16)) for r, k in shapes]
flops = sum(2.0 * M * r * k for r, k in shapes)
tf = rate(flops, lambda: [x @ w.T for x, w in pairs], reps=3, warm=1)
print(f"4B prefill GEMM shapes at M={M}, {len(pairs)} tensors: {tf / 1e12:.1f} TFLOPS, which would be {tf * M / flops:.0f} tokens per second for the GEMMs alone")
