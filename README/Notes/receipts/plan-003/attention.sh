#!/bin/bash
# M5 Ultra only. ABBA on one controls binary with default split decode.
set -eu
export LUNATIC_SIDECAR=memory LUNATIC_BANK_BUDGET_MB=0 P003_EXTEND=1 CAP=262144
shasum -a 256 controls >>evidence/bin.sha
for t in a0 b1 c1 d0; do
    dir="evidence/attn-$t"
    mkdir -p "$dir"
    export LUNATIC_ATTN_NAX=${t:1:1}
    echo "LUNATIC_ATTN_NAX=$LUNATIC_ATTN_NAX" > "$dir/config.txt"
    ./controls data/q.gguf short.json suffix.json "$dir" 1 >"$dir/run.jsonl" 2>"$dir/run.log"
    shasum -a 256 "$dir/32000/"*.f32 >>evidence/bin.sha
    sleep 5
done
