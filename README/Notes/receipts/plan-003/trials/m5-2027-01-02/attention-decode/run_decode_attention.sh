#!/bin/bash
# M5 Ultra 32K Q4 decode attention schedule controls (NAX prefill fixed on).
set -eu
export LUNATIC_SIDECAR=memory LUNATIC_BANK_BUDGET_MB=0 P003_EXTEND=1 CAP=262144 LUNATIC_ATTN_NAX=1
out="$PWD/trials/attn-decode"
if [ -e "$out" ]; then echo "refusing to overwrite existing $out" >&2; exit 1; fi
mkdir -p "$out"
shasum -a 256 controls_d3 short.json suffix.json > "$out/bin.sha"
names=(auto off s8 s16 chunk2048 gdn_off gdn_fast_off)
settings=("" "LUNATIC_ATTN_SPLIT=0" "LUNATIC_ATTN_SPLIT=8" "LUNATIC_ATTN_SPLIT=16" "LUNATIC_ATTN_SPLIT_CHUNK=2048" "LUNATIC_GDN_NAX=0" "LUNATIC_GDN_FAST=0")
for i in "${!names[@]}"; do
  name=${names[$i]}; setting=${settings[$i]}
  dir="$out/attn-$name"; mkdir -p "$dir"
  { echo "LUNATIC_ATTN_NAX=1"; [ -z "$setting" ] || echo "$setting"; } > "$dir/config.txt"
  echo "=== arm $name [$setting] $(date '+%H:%M:%S') ==="
  if [ -z "$setting" ]; then
    /usr/bin/time -p ./controls_d3 data/q.gguf short.json suffix.json "$dir" 1 > "$dir/run.jsonl" 2> "$dir/run.log"
  else
    env "$setting" /usr/bin/time -p ./controls_d3 data/q.gguf short.json suffix.json "$dir" 1 > "$dir/run.jsonl" 2> "$dir/run.log"
  fi
  tail -3 "$dir/run.log" | sed 's/^/  /'
  shasum -a 256 "$dir/32000/"*.f32 >> "$out/bin.sha"
  sleep 3
done
echo DONE
