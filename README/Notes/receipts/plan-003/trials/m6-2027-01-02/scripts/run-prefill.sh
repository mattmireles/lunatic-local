#!/bin/bash
set -eu
repo=/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/prism-bonsai-003-m6
base="$repo/tmp/m5-latest/README/Notes/receipts/plan-003/trials/m5-2027-01-02/prefill"
work="$repo/tmp/p003-m6/prefill"
fixtures="$repo/tmp/p003-m6/prefill-fixtures"
build="$repo/tmp/p003-m6/prefill-build"
rm -rf "$work" "$fixtures" "$build"
mkdir -p "$work" "$build"
cp -a "$base/." "$work/"
uv run --with numpy python "$work/make_prefill_fixtures.py" \
  --gguf "$repo/tmp/prism-reference/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf" \
  --common "$repo/tmp/plan003-common" --out "$fixtures"
sed -i '' 's/Apple M5 Ultra/Apple M6/g' "$fixtures/manifest.json"
xcrun metal -std=metal4.0 -Werror -c "$work/pf_m5.metal" -o "$build/pf_m5.air"
xcrun metallib "$build/pf_m5.air" -o "$build/pf_m5.metallib"
clang++ -fobjc-arc -std=c++17 -O3 -framework Metal -framework Foundation \
  "$work/prefbench.mm" -o "$build/prefbench"
/usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock \
  /Users/mattmireles/GitHub/Borg/scripts/heavy.sh --quiet --wait 7200 \
  uv run --with numpy python "$work/run_prefill.py" \
    "$build/prefbench" "$build/pf_m5.metallib" "$fixtures" \
    "$repo/tmp/prism-reference/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"