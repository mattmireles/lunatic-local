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
