# Receipts: the decision attention kernel's promotion gate

| File | What it is |
| --- | --- |
| `decision_gate.py` | builds the candidate states, runs the stock server to pick the near-threshold and clear cases, freezes them, and later compares the stock and kernel servers on the frozen set |
| `decision_gate_set.json` | the frozen held-out set: nine cases chosen at 4,096 tokens by their stock margins (sha256 of the file `7531bf93362a6817c01eaeae1e5a6e18ba1354a71e106cac2a34a5017a3c8b06`) |

Usage (a `lunatic-local` build of the branch under test):

```
python3 decision_gate.py search  ./lunatic-local <Decision-8B.gguf> 4096 set.json
python3 decision_gate.py compare ./lunatic-local <Decision-8B.gguf> set.json 8192,16384,32768 result.json
```

`search` runs the stock server (the kernel is opt-in, so the environment carries no `LUNATIC_DEC_ATTN`); `compare` starts one server without the variable and one with `LUNATIC_DEC_ATTN=1`. Every state is deterministic in its case number and the filler is seeded, so both servers see the same bytes.

The result files as run on the M5 Ultra with the PR 452 branch build (cfe53022):

| File | What it holds |
| --- | --- |
| `decision_gate_result_a.json` | the frozen set at 8,192 and 16,384 tokens: 27 comparisons each, no choice flip, largest probability delta 0.00055 and 0.00131 |
| `decision_gate_result_32k.json` | the frozen set at 32,768 tokens: 27 comparisons, no flip, largest delta 0.00052 |
| `decision_gate_result_100k_070.json` | case 70 at 100,000 tokens: 3 comparisons, 2 choice flips (stock's margins 0.000), largest delta 0.0660 |
- `decision_gate.py compare <binary> <model> decision_gate_set.json 8192,16384 out.json` on PR 452 head 58e12a46 (M5 Ultra, 2027-01-01): the frozen set again. With the default three-question layout at 8,192 tokens (state packed three times, 24,576 rows, accelerator path): 27 comparisons, 0 flips, largest probability delta 0.000554, median 11.6 s stock against 8.1 s; the same at 16,384 tokens packs 49,152 rows and takes the tile path (delta 0.000000, 36.6 against 36.2 s). With `LUNATIC_NEMOTRON_DECISION_LAYOUT=state_sees_no_questions` at 16,384 tokens (state packed once, accelerator path): 27 comparisons, 0 flips, largest delta 0.001493, median 12.3 s stock against 7.3 s. Files: `decision_gate_result_58e12a46_8k16k.json`, `decision_gate_result_58e12a46_16k_noq.json`.
- `decision_gate.py compare <binary> <model> decision_gate_set.json 16384,32768 out.json` on PR 452 head 5bb5d358 (the attention path chosen by the longest key span; M5 Ultra, 2026-01-01): the default three-question layout, which packs the state three times. 16,384 tokens (49,152 rows, key span 16.4K, accelerator path): 27 comparisons, 0 flips, largest probability delta 0.001312, median 35.8 s stock against 21.2 s; 32,768 tokens (98,304 rows, key span 32.8K, accelerator path): 27 comparisons, 0 flips, largest delta 0.000523, median 123.9 s stock against 64.4 s. On the previous heads these requests took the tile path because the cap counted packed rows. File: `decision_gate_result_5bb5d358_16k32k_default.json`.
- `decision_gate.py compare <scratch build with the cap at 131,072> <model> decision_gate_set.json 100000 out.json 62,16` (M5 Ultra, 2026-01-01): cases 062 and 016 at 100K. Stock margins 0.000 on all six questions; four of six choices differ with the accelerator path, largest probability delta 0.072; stock 2,084 and 1,879 s, accelerator 475 and 511 s. File: `decision_gate_result_100k_062_016.json`.

Decision dense copies as merged (PR 465, `596a56ed`, on the tiled workspace of PR 460), measured on the M5 Ultra on 2027-01-01 through the server with the same binary and `LUNATIC_DEC_F16=0|1`, two pairs each, an 8,000-word state, Q4_K_M: one question 10.16 / 10.25 → 9.92 / 9.96 s (−2.6%); eight questions 27.26 / 26.82 → 26.07 / 26.00 s (−3.7%). Answers byte-identical with eight questions (the saved JSON compared), same printed probabilities with one. The tiled regression `nemotron_decision_dense_copies_match_the_quantized_kernel_in_tiles` (2,049 rows: one full tile on the copies, a one-row tail on the quantized pipes) passes on that head with logits bit-identical.

## Layout ruling, stock engine, frozen set (27 questions over 9 cases)

Default layout (`StateSeesOwnQuestion`) against `state_sees_no_questions`. Same binary (`tmp/lunatic-local.dec465head`, PR #465 head `60e4fc41`), Q4_K_M, lock `/tmp/qween-gpu.lock`.

| length | choice flips | largest margin move | median s (default / no-questions) | receipts |
|---|---|---|---|---|
| 8,192 | 0 | 0.4 (case 16 is_duplicate 0.88 to 0.57) | see 8k JSONs | `decision_layout_8k_{default,no_questions}.json` |
| 16,384 | 2: case 7 urgency 0 (0.42) to 1 (0.10); case 9 owner billing (0.04) to sales (0.51) | 0.465 | 35.9 / 12.2 | `decision_layout_16384.*.json` |

The median time gap is not a kernel effect: the no-questions layout prefills fewer tokens, so the time difference is the layout's token count. Treat it as a workload difference, not a speedup of the same work.

Ruling input: stock default stays. `state_sees_no_questions` is not a drop-in at 16K because it flips two choices, including a near-tie (case 9) that moves by 0.47 margin.

### Layout ruling, all lengths (stock engine, 27 questions, same binary)

| length | choice flips | largest margin move | median s default / no-questions (token count differs) |
|---|---|---|---|
| 8,192 | 0 | 0.4 | see `decision_layout_8k_*.json` |
| 16,384 | 2 (case 7 urgency, case 9 owner) | 0.465 | 35.9 / 12.2 |
| 32,768 | 4 (cases 4 urgency, 7 urgency, 9 owner, 16 is_duplicate) | 0.46 | 123.9 / 41.6 |
| 65,536 | 1 (case 4 urgency, margin 0.552 to 0.087) | 0.594 | 460.2 / 151.4 |

Flips are not monotone in length (0, 2, 4, 1), so this is near-tie sensitivity, not a length trend. No length passes the zero-flip gate. Shared layout stays opt-in; stock default unchanged.
