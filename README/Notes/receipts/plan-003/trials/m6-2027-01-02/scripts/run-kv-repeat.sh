#!/bin/bash
set -eu
repo=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/prism-bonsai-003-m6
base="$repo/tmp/m5-latest/README/Notes/receipts/plan-003/trials/m5-2027-01-02/kv-repeat"
work="$repo/tmp/p003-m6/kv-repeat"
build="$repo/tmp/p003-m6/kv-build"
rm -rf "$work" "$build"
mkdir -p "$work" "$build"
cp -a "$base/." "$work/"
xcrun metal -std=metal3.1 -Werror -c "$work/kv_attn.metal" -o "$build/kv_attn.air"
xcrun metallib "$build/kv_attn.air" -o "$build/kv_attn.metallib"
clang++ -fobjc-arc -std=c++17 -O3 -framework Metal -framework Foundation \
  "$work/kvbench.mm" -o "$build/kvbench"
/usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock \
  /Users/mattmireles/GitHub/Borg/scripts/heavy.sh --quiet --wait 7200 \
  uv run --with numpy python "$work/run_kv_repeat.py" \
    "$build/kvbench" "$build/kv_attn.metallib" "$work"