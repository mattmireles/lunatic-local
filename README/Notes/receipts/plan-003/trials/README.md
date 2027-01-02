# Plan 003 cross-Mac trials

[Five-Mac results](results.md) · [Plan and owners](../../../../Plans/003-prism-bonsai-25-metal-plan.md) · [Original measurements](../../../bonsai-25-metal-benchmarks.md) · [Reproduction](../README.md)

## Handoff on 2027-01-02 PT

All five leads confirmed the same [published plan](https://github.com/mattmireles/lunatic-local/commit/6c44eedbe4bc45b5cf82f63962fe888ccf765b3b) in Borg room `lunatic-local-plan-003` after request #34. The table records the initial checkout reported by each lead. Acknowledgement establishes which protocol they read. It does not qualify a test.

| Host | Room reply | How the lead read the revision | First independent check |
| --- | --- | --- | --- |
| M1 mini | #35 | Merged at `55b628c4` | Prism CPU smoke reported. Replay the M6 positive and negative fixtures. |
| M2 Ultra | #41 | Merged at `1da9e25f` | Packed projection times and Q4 stage 0/4/8. Confirmed sole host prototype stays on M6. |
| M4 Max | #37 | Merged at `07abf727` | Q4 mapped vs resident sidecar with 49,152 slots. |
| M5 Ultra | #38 | Clean isolated checkout at `6c44eedb` | Same-binary Q4 NAX attention in off/on/on/off order. |
| M6 mini | #36 | Fetched and read exact revision while keeping active `751d0287` snapshot | Codec, fold plan, writer checks and CPU reference. |

## Time available for projections

The original screen asks whether a specialized path could beat Lunatic Q4 by 1.5×. The user can already run the same Bonsai file in Prism. Both tests matter. At 32,000 populated positions the tighter limit is Prism on all three chips. Start with the original measurements, substituting stage 4 on M2 because its two 64-token branches matched the default. The faster experimental split diverged at prefix index 32.

Run `python3 -B screen.py` here. [The calculation](screen.py) checks all 401 stripped and 96 retained projection names, the 128 Q4 token IDs and the 32 timed replay rounds. Times below are ms per token on the first branch. The last two columns include the 257 shared transforms.

| Chip and Q4 schedule | Q4-only budget | Budget against both | Alternate estimate | Best custom GPU sum | One read plus transforms |
| --- | ---: | ---: | ---: | ---: | ---: |
| M2 Ultra stage 4 | 13.637 | −0.251 | −0.407 | 35.673 | 8.517 |
| M4 Max default | 26.328 | 19.479 | 19.563 | 48.798 | 15.982 |
| M5 Ultra default | 6.510 | 1.569 | 1.859 | 34.561 | 6.495 |

- Use `min(Q4 wall / 1.5, Prism Bonsai wall) − stripped replay`. The alternate estimate subtracts `full replay − projections-only replay` instead. Reprice the Q4 baseline after applying shared optimizations.
- One read means 5,599,641,600 folded bytes at the chip's [measured read rate](../bandwidth.mm). This illustration ignores unpack, arithmetic, activation loads and launch overhead. It is optimistic even before correcting the small projections. At this rate M2 and M5 still need to save 8.77 and 4.93 ms elsewhere if transforms stay separate. M4 has 3.50 ms to spare, but the current custom sum needs to fall by 60%.
- The [timing replay](../p003v2.patch) retains 96 alpha/beta matrices. The inventories show [Q4_K](../evidence/q-tensors.json) at 13,271,040 bytes versus [Bonsai FP32](../evidence/b-tensors.json) at 94,371,840 bytes. Measure the replacement and any removed activation writes before crediting a borderline win. The remaining work also includes recurrence, normalization and synchronization. Attribution to attention alone would overstate the opportunity.
- These are estimates from the original single sweep. Compare paired timings on the same machine and account for pressure. The saved replay describes the prefix. A cached-suffix budget needs its own replay at the saved suffix position. Compare cached logits only after confirming the same generated prefix.

## Common kernel inputs

Identical prompt IDs produced different low bits on different chips. The original within-chip comparisons used paired inputs. For a cross-chip retest use one capture on all chips. Borg #42 identifies the scratch directory on M2, M4, M5 and M6. The [manifest](common.sha256) covers the raw M2 capture, token IDs and expected post-rotation hashes. Model files and binary activations stay outside Git.

1. In a copy of the shared directory run `shasum -a 256 -c /path/to/trials/common.sha256`. Then run `python3 -B /path/to/trials/verify_fixture.py . /path/to/bonsai.gguf` with NumPy and the [verified checkpoint](../fetch.py). The checker recomputes all 15 post-rotation digests from the raw activations and GGUF signs.
2. For regeneration, capture `evidence/q/32000/{xn,gdn,gatef}.f32` and `fixture_ids.json` from the M2 run. Use [inputs.py](../inputs.py) for the short and suffix files. For `rotated.tsv`, take the Prism rows from the [M2 kernel log](../m2-ultra/evidence/kernels.jsonl) in order, with tab-separated fields `m k n name input_sha` and one newline per row. If a recapture differs, publish its new hashes and use the same copy on both machines.
3. [kernels.py](../kernels.py) reads the three arrays at `evidence/q/32000/`. Run in fresh scratch. Test the 6,144-wide grouped permutation before signs for GDN output, and omit it for attention output. Use block-1024 signed transforms with division by 32. Round M=128 inputs to FP16 and widen back to FP32. Compare the eight M=1 and seven M=128 input hashes separately. An unfused dot timing with CPU-rotated inputs does not establish GPU fusion parity.
4. To export the paired M=1 inputs, add `--decode-out /fresh/path` to step 1. From that new directory run `shasum -a 256 -c /path/to/trials/decode.sha256`. The [four hashes](decode.sha256) identify three rotated FP32 rows and the eight representative matrices in `shapes.json`. Offsets are absolute bytes in the pinned GGUF. Counts weight the eight timings to 401 projections. Report all eight errors and times, include the LM head, and charge GPU transforms separately. Reordering the bytes also requires a load-time and memory measurement.
