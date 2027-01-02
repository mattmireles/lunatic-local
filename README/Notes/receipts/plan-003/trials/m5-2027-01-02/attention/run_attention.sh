#!/bin/bash
# M5 Ultra: ABBA same-binary 32K Q4 attention control (LUNATIC_ATTN_NAX=0/1/1/0).
# Run in a scratch copy holding controls_d3, data/q.gguf, short.json, suffix.json.
# Caller holds /tmp/qween-gpu.lock and heavy.sh --quiet; no other host transfer runs.
set -eu
export LUNATIC_SIDECAR=memory LUNATIC_BANK_BUDGET_MB=0 P003_EXTEND=1 CAP=262144
out="$PWD/trials/attn-d3"
if [ -e "$out" ]; then echo "refusing to overwrite existing $out" >&2; exit 1; fi
mkdir -p "$out"
shasum -a 256 controls_d3 data/q.gguf short.json suffix.json > "$out/bin.sha"
for t in a0 b1 c1 d0; do
  dir="$out/attn-$t"; mkdir -p "$dir"
  export LUNATIC_ATTN_NAX=${t:1:1}
  echo "LUNATIC_ATTN_NAX=$LUNATIC_ATTN_NAX" > "$dir/config.txt"
  echo "=== arm $t LUNATIC_ATTN_NAX=$LUNATIC_ATTN_NAX $(date '+%H:%M:%S') ==="
  /usr/bin/time -p ./controls_d3 data/q.gguf short.json suffix.json "$dir" 1 > "$dir/run.jsonl" 2> "$dir/run.log"
  tail -3 "$dir/run.log" | sed 's/^/  /'
  shasum -a 256 "$dir/32000/"*.f32 >> "$out/bin.sha"
  sleep 5
done
echo DONE
