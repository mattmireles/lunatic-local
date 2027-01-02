# Bonsai 2.5 27B on the M1 — physics limits and verification (2027-01-02)

Synthesis of the M1 Mac Mini (Apple M1, 8 cores, 16 GiB, macOS 27.3.1) measurements for Plan 003. Evidence lives in [receipts/plan-003/trials/m1-mini/](receipts/plan-003/trials/m1-mini/README.md).

## The M1's physical limits

- Metal read bandwidth: **58.23 GB/s** best median (rated 68.25 GB/s, ~85%); Qween measured 61.11 GB/s best / 60.64 p50; lunatic-local measured 60 GB/s sustained. Three independent measurements agree within 5%.
- 8 GPU cores, Apple7 family (`MTLGPUFamilyMetal4` reported by macOS 27.3, but `has tensor = false` — no NAX matrix units). Apple7–9 `simdgroup` tiles only; 32 KiB threadgroup memory limit; register-file occupancy cliff at 52 GPRs.
- 11.84 GiB Metal working set; `recommendedMaxWorkingSetSize` 12,713 MB for the Bonsai checkpoint.
- 16 GiB unified memory; ~5.09 GB process phys_footprint for the Bonsai checkpoint (no-copy Metal mapping).

## Bonsai 2.5 27B PTQ1_0 on the M1

- Checkpoint: 5,993,834,848 bytes, SHA-256 `929560ec…dbbe` (verified). 402 PTQ1_0 + 449 F32 tensors; 5.572 GiB resident weights.
- **Prism Metal backend** (pinned `prism-b12397-30256a2`, `GGML_METAL=ON`): pp64 **30.38 tok/s**, tg16 **6.08 tok/s**, prefill 27.82 tok/s on 1,240 tokens, load 2.2–3.6 s, footprint 5,090 MB. Roofline (active-byte convention: 5,704,596,576 + 2×156,893,184 bytes + KV at 65,536/position) ≈ **103.36 ms/token** at 58.23 GB/s; Prism Metal decode at 6.08 tok/s (164.5 ms/token) ≈ **62.8%** of that one-pass bandwidth.
- Bounded prefill diagnostic (Prism Metal, same checkpoint, fixed prompt text): prefill rate is constant ~26–28 tok/s at 992 / 1,984 / 3,968 / 5,952 tokens with a flat ~5,090–5,100 MB footprint. The p4k/p6k runs recorded 4,844 and 35,128 host swapouts (cumulative-counter deltas, not per-run attribution), so they are excluded from clean claims. The earlier "~6,100-token prompt did not finish in 400 s" observation was a muddle of two runs that both exceeded their timeouts: /tmp/longprompt.txt (12,400 tokens, 300 s tool timeout) and /tmp/8kprompt.txt (20,150 tokens, 400 s tool timeout). No timed full result exists for either; no memory wall, no Apple7 fault.
- **Prism CPU backend**: 5.00 tok/s eval, 5.51 tok/s prompt eval (4 threads).
- **lunatic-local**: cannot run the checkpoint (PTQ1_0 unsupported; `serve` fails closed with `tensor output.weight uses ggml type id 143, which this build cannot decode`; `info` under-reports weights as 0.10 GiB — to be fixed by the M6 prototype).
- The M1's GPU is only marginally faster than its CPU for this model; the chip is bandwidth-bound and far from the roofline.

## What the M1 verified (independent of the M6 host prototype)

- Pinned Prism CPU reference reproduced; both frozen cases replay with cosine ≥ 0.9999, top-1 match, greedy 64/64 (case 0 consecutive-list: 0.999995; case 1 serialization-vectors: 0.999993 with the 512+512+71 cached-prefix split).
- Shared 32K activation fixtures verify on CPU (eight decode + seven prefill shapes).
- Top-2 margins on a 20 KB Rust corpus (3,825 positions): min 0.0046, median 5.15, PPL 2.1049.
- M1 Metal read bandwidth 58.23 GB/s; lunatic-local Qwen3.5-0.8B Q4_K_M plain decode ~81 tok/s (~73% of roofline), ~245 tok/s with burst-lookup.

## What the M1 cannot do

- Run the 27B Q4_K_M baseline (16.8 GB; 16 GiB RAM). The identical two-chip gate needs M6 + M4/M5.
- Run 32K+ context 27B gates. Bonsai at 32K needs ~7.7 GiB (weights + KV); 128K is the practical ceiling (~13.7 GiB) and is untested.
- Contribute kernel timings — the M1 is not in the projection-trial rotation; the coordinator runs those on M1/M2/M4/M5/M6 under locks.

## Open items (blocked on the owner's decision for the M6 Phase 1 hard stop)

- M6 host-fixture replay (codec/fold/parity + malformed-input negative controls).
- `info` undercount regression check on the M6 prototype (851 packed tensors must total 5,982,713,856 bytes / 5.57 GiB, or an explicit unsupported error; `serve` must refuse before GPU allocation).
