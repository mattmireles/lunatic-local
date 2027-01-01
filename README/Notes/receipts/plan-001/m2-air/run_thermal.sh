#!/usr/bin/env bash
# Fanless decay and recovery: back-to-back 4B decode measurements (about 9 s each) for 4 minutes,
# then the streaming read, then idle gaps of 30/60/120/240 s each followed by one measurement.
set -uo pipefail
cd "$(dirname "$0")/.."
Q=("$HOME/GitHub/Borg/scripts/heavy.sh" --quiet)
export LUNATIC_SIDECAR=memory LUNATIC_NO_BURST=1 PERF_BREAKDOWN_ROUNDS=5 PERF_BREAKDOWN_TOKENS=4 PERF_BREAKDOWN_NAMED_ONLY=1
M=tmp/models/Qwen3.5-4B-Q4_K_M.gguf
one() { # one <tag>
  r=$("${Q[@]}" tmp/bin-p420/perf_graph --model $M --breakdown tmp/m2air/thermal_$1.json 2>&1 | grep -E "^recorded |^matvecs " | tr '\n' ' ' | sed -E 's/ms\/token \(gpu [0-9.]+\)//g; s/recorded path.*//; s/matvecs only:[^m]*//')
  t=$(swift -e 'import Foundation; print(ProcessInfo.processInfo.thermalState.rawValue)' 2>/dev/null)
  echo "$(date +%T) $1: $r thermal=$t"
}
T0=$(date +%s)
for i in $(seq 1 26); do one "load$i"; done
echo "stream during load: $("${Q[@]}" tmp/bin-roofline/memstream 1 256 8192 2>&1 | tail -1 | sed -E 's#.*median ([0-9.]+) GB/s.*#\1#') GB/s at +$(( $(date +%s) - T0 )) s"
for gap in 30 60 120 240; do sleep $gap; one "after_${gap}idle"; done
echo "stream after recovery: $("${Q[@]}" tmp/bin-roofline/memstream 1 256 8192 2>&1 | tail -1 | sed -E 's#.*median ([0-9.]+) GB/s.*#\1#') GB/s"
echo THERMAL_DONE
