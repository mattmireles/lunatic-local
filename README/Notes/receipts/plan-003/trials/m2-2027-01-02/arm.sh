#!/bin/bash
# Invoked by run.sh under the GPU and heavy-job locks.
set -euo pipefail
dir=$1
stage=$2
test "$(sysctl -n kern.memorystatus_vm_pressure_level)" = 1
date "+%FT%T%z" >"$dir/start.txt"
pmset -g therm >>"$dir/start.txt" 2>&1 || true
env -i PATH=/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" TMPDIR="${TMPDIR:-/tmp}" \
    CAP=262144 P003_EXTEND=1 LUNATIC_SIDECAR=memory LUNATIC_BANK_BUDGET_MB=0 \
    LUNATIC_ATTN_STAGE="$stage" LUNATIC_ATTN_SPLIT=0 \
    ./monitor "$dir/mem.csv" ./controls runs/q.gguf short.json suffix.json "$dir" 1 \
    >"$dir/run.jsonl" 2>"$dir/run.log" &
monitor=$!
# Only stop our own controls process. Leave other jobs on this Mac untouched.
bad=0
while kill -0 "$monitor" 2>/dev/null; do
    pressure=$(sysctl -n kern.memorystatus_vm_pressure_level)
    if (( pressure > 1 )); then bad=$((bad+1)); else bad=0; fi
    if (( pressure >= 4 || bad >= 5 )); then
        echo "pressure $pressure" >"$dir/stopped.txt"
        pkill -TERM -P "$monitor" -x controls || true
        wait "$monitor" || true
        exit 4
    fi
    sleep 1
done
wait "$monitor"
date "+%FT%T%z" >"$dir/end.txt"
pmset -g therm >>"$dir/end.txt" 2>&1 || true
(cd "$dir" && shasum -a 256 32000/*.f32 >outputs.sha)
