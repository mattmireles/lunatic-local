#!/bin/bash
# Secondary precision experiment after the FP16 comparison, M5 Ultra only.
set -eu
sed 's/c.type_k=c.type_v=GGML_TYPE_F16;/c.type_k=c.type_v=GGML_TYPE_Q8_0;/' prism/series.cpp > prism/series8.cpp
grep -q 'c.type_k=c.type_v=GGML_TYPE_Q8_0;' prism/series8.cpp
sed 's/series/series8/g' prism/build_series.sh > prism/build_series8.sh
bash prism/build_series8.sh
shasum -a 256 prism/series8 >evidence/kv8.sha
./monitor evidence/kv8-mem.csv ./prism/series8 data/b.gguf prompt.u32 suffix.u32 >evidence/kv8.jsonl 2>evidence/kv8.log
grep 'KV buffer size' evidence/kv8.log
touch evidence/kv8.done
