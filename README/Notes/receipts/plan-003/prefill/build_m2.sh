#!/bin/bash
set -eu
cd "$(dirname "$0")"
for src in pf_m2 dense_m2; do
    xcrun -sdk macosx metal -std=metal3.1 -Werror -c "$src.metal" -o "$src.air"
    xcrun -sdk macosx metallib "$src.air" -o "$src.metallib"
done
xcrun clang++ -fobjc-arc -std=c++17 -O3 -framework Foundation -framework Metal -o calib calib.mm
