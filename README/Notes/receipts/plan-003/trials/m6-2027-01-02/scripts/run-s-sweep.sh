#!/bin/bash
# Runtime split-count sweep for the M5 kv-repeat kernel; no source change needed.
# Run from the M6 scratch root holding kv-build/kvbench and the NOPF metallib.
set -eu
ROOT=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/prism-bonsai-003-m6/tmp/p003-m6
BENCH="$ROOT/kv-build/kvbench"
LIB="$ROOT/kv-build-nopref/kv_attn_nopref.metallib"
for S in 2 4 6 8 12 16 24 32; do
  for pair in "kv_r1_nopref 1" "kv_r1_pf 1" "kv_r2 2" "kv_r3 3" "kv_r6 6"; do
    set -- $pair
    "$BENCH" "$LIB" "$1" 32000 "$S" 16 "$2"
  done
done
