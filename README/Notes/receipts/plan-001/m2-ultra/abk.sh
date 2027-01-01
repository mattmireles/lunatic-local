#!/bin/bash
# paired timing of two engine shader builds (engine:PATH mode of kq3), interleaved; R = rows per lane (1 or 2)
A=$1; B=$2; R=${3:-1}; rows=${4:-9216}; nb=${5:-10}; N=${6:-5}
cd <a checkout with the binaries built in target/release>
ta=(); tb=()
for i in $(seq 1 $N); do
  ta+=($(KQ2_NB=$nb KQ2_ROWS=$R ./kq3 engine:$A $rows 128 2>&1 | grep -o '[0-9.]* us/dispatch' | grep -o '[0-9.]*'))
  tb+=($(KQ2_NB=$nb KQ2_ROWS=$R ./kq3 engine:$B $rows 128 2>&1 | grep -o '[0-9.]* us/dispatch' | grep -o '[0-9.]*'))
done
python3 - "${ta[@]}" -- "${tb[@]}" <<'PY'
import sys, statistics
raw = sys.argv[1:]; i = raw.index("--"); a = list(map(float, raw[:i])); b = list(map(float, raw[i+1:]))
print(f"stock {statistics.median(a):.1f} us (best {min(a):.1f}) | new {statistics.median(b):.1f} us (best {min(b):.1f}) | {(statistics.median(b)/statistics.median(a)-1)*100:+.1f}%, new faster in {sum(y<x for x,y in zip(a,b))}/{len(a)}")
PY
