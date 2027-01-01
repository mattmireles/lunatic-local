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
