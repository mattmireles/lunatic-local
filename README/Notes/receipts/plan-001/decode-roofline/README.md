# Decode roofline microbenchmarks

Standalone Metal programs behind the claims in [decode roofline](../../decode-roofline.md). Each builds with `xcrun clang++ -x objective-c++ -framework Metal -framework Foundation -O2 NAME.mm -o NAME` and takes a Metal source file next to the executable where it has one. Run them on an idle GPU.

| Program | Measures |
| --- | --- |
| `memstream 4 256 4096` | uint4 streaming read in GB/s over 4 GiB; the per-chip roof |
| `chain 2560 2000 512 bar` | cost of one dependent dispatch of a single-threadgroup kernel |
| `widechain 600 wide 256` and `widechain 600 n256 256` | a matvec-sized read alone and with one norm kernel after it |
| `normvar2 normvar.metal cur 256 1000 check` against `cur_fix` | the norm kernel's generic loop and the unrolled path: time and bit-identical outputs |
| `gridbar x 64 1024 2000` | one grid barrier inside a persistent kernel, all threadgroups resident |
| `spinchain 320 2867 256 8 5` | a consumer that spins on the previous kernel's flag: hangs when the consumer fills the slots the producer needs, so run it under a timeout |
| `mlx_roof.py 512` (needs a venv with `mlx`) | Apple's MLX on this GPU: FP16 square matmul in TFLOPS, and the rate over the Qwen3.5-4B prefill matrix shapes at M tokens with the tokens per second the multiplies alone would allow; 95.4 TFLOPS and 10,850 tokens per second at 512 tokens on the M5 Ultra |
| `pf_gemm_probe.rs` (a scratch binary of the `cli` crate: copy into `crates/cli/src/bin`, build with `--features metal`; `pf_gemm_probe MODEL.gguf TOKENS BN`; `PROBE_F16=1` plain 16-bit weights only, `PROBE_CMP=1` both on the same weights with a count of differing 16-bit outputs, `PROBE_BN16=128` the 16-bit pipe's token tile) | one Qwen3.5 trunk matrix multiply through the stock prefill pipe, drained, best of 4: microseconds per dispatch and TFLOPS for four tensors of the first block |
| `dflash_host.sh` | Botnet job: plain decode against the Qwen3.5-4B DFlash drafter, three repetitions each |
| `gemmprobe_host.sh` | Botnet job: the trunk matrix multiplies drained, quantized weights against plain 16-bit weights, at two token tiles |
| `attn_nax_prototype.mm attn_nax_prototype.metal 512 0 512 20` (clang++ with Metal and Foundation, macOS 26 SDK) | the `matmul2d` attention prototype on synthetic data: maximum error against a float CPU reference, then the drained time of one head's worth of attention for 16 heads as TFLOPS |
| `attn_engine.mm attn.metal 32 0 32 5` | the engine's own attention shader driven at op 8 on the engine's buffer layout: error against the CPU reference and the drained time |
| `dec_engine.mm nemotron_decision_attn.metal 8192 32 2 0 1` (clang++ with Metal and Foundation, macOS 26 SDK; last argument 1 selects the Neural-Accelerator path) | the decision model's attention shader on synthetic packed rows: error against a float CPU reference with `check` 1, then the drained time of one layer's attention over the heads given |
| `matmul matmul.metal 4096 5` | a plain simdgroup_matrix FP16 matmul: 6.4 TFLOPS on the M5 Ultra, a lower bound on what the chip can do, not a roof |
| `attn_pf_probe KV_BEFORE N_Q 16 4 256 3` (a `cli` bin; `attnabl.py VARIANT...` patches `attn.metal`, builds it and times two cells) | the dense prefill attention kernel of one layer over 16 heads, drained: `PROBE_REPS=1` one dispatch per timing, `RANDOM_QK RANDOM_V` dirty key and value pages, `EVICT` a cache-evicting dispatch before each timing, `KV_ALLOC_ROWS` larger buffers, `LOAD=<dir>` the engine's own buffers (`LUNATIC_PF_DUMP` in the fork), `SUSTAIN` sixty back-to-back batches with every tenth printed. On the M5 Ultra the first batch of eight dispatches takes about 40 ms and the tenth to the sixtieth 366 to 382 ms (512 new tokens after 15,872 keys), and 330 to 350 against about 50 with 4,096 new tokens after none; 512 new after 64 keys stays at 7.5 ms. The probe's best-of-trials figure is a burst rate |
| `m4foot` (in the roofline worktree's `tmp/membench`, not kept here) | the physical footprint after creating each Metal 4 object: 4 MiB in total, so the Metal runtime memory of a Lunatic process appears when pipelines are built and run, not when the device is opened |

Measured on the M5 Ultra on 2026-12-31: streaming read 1.03 to 1.12 TB/s; one dependent dispatch 2.7 us at 512 threads; a grid barrier 2.2 to 2.4 us; the norm kernel 7.9 us with the generic loop and 3.1 us unrolled with identical outputs. The Metal compiler on macOS 27.3.1 rejects every atomic memory order except `memory_order_relaxed`.
