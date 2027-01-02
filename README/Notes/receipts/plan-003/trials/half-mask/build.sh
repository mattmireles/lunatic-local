#!/bin/bash
# Compile offline, then run only the CPU self-check. No Metal device creation.
set -eu
cd "$(dirname "$0")"
std=${METAL_STD:-metal3.1}
xcrun clang++ -O2 -Wall -Wextra -Werror -std=c++17 -fobjc-arc -fno-fast-math -ffp-contract=off \
  qualify.mm -o qualify -framework Foundation -framework Metal
./qualify --cpu
for mode in default strict; do
    set -- -O3 -std="$std" -Werror
    if [[ $mode == strict ]]; then set -- "$@" -fno-fast-math; fi
    echo "masked.metal $mode $*"
    xcrun metal "$@" -c masked.metal -o "$mode.air"
    xcrun metallib "$mode.air" -o "$mode.metallib"
done
shasum -a 256 build.sh qualify.mm masked.metal qualify default.metallib strict.metallib
