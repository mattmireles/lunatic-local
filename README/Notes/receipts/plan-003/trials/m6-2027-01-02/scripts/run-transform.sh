#!/bin/bash
set -eu
repo=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/prism-bonsai-003-m6
base="$repo/tmp/m5-latest/README/Notes/receipts/plan-003/trials/m5-2027-01-02/transform"
work="$repo/tmp/p003-m6/transform"
fixtures="$repo/tmp/p003-m6/transform-fixtures"
build="$repo/tmp/p003-m6/build"
rm -rf "$work" "$fixtures" "$build"
mkdir -p "$work" "$build"
cp -a "$base/." "$work/"
uv run --with numpy python "$work/gen_fixture.py" \
  --gguf "$repo/tmp/prism-reference/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf" \
  --common "$repo/tmp/plan003-common" \
  --out "$fixtures" --manifest "$work/manifest.json"
sed -i '' 's/Apple M5 Ultra/Apple M6/g' "$work/manifest.json"
xcrun metal -std=metal3.1 -Werror -c "$work/wht.metal" -o "$build/wht.air"
xcrun metallib "$build/wht.air" -o "$build/wht.metallib"
clang++ -fobjc-arc -std=c++17 -O3 -framework Metal -framework Foundation \
  "$work/fwbench.mm" -o "$build/fwbench"
/usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock \
  /Users/mattmireles/GitHub/Borg/scripts/heavy.sh --quiet --wait 7200 \
  uv run --with numpy python "$work/run_transform.py" \
    "$build/fwbench" "$build/wht.metallib" "$fixtures" "$repo/tmp/plan003-common"