#!/bin/bash
set -eu
python3 lut.py
xcrun metal -std=metal3.1 -Werror -c decode.metal -o decode.air
xcrun metallib decode.air -o decode.metallib
for a in custom bandwidth;do
 xcrun clang++ -fobjc-arc -std=c++17 -O3 -framework Metal -framework Foundation "$a.mm" -o "$a"
done
clang -O2 monitor.c -o monitor
bash prefill/build_m2.sh
