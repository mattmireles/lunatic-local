#!/bin/bash
# Run one timed arm of the M4 Plan 003 trial under the host GPU lock and monitor.
set -euo pipefail
cd "$(dirname "$0")"
name="$1"
shift
here="$PWD"
lock=/tmp/qween-gpu.lock
heavy="$HOME/GitHub/Borg/scripts/heavy.sh"
mkdir -p "runs/$name"
export OUT="${OUT:-$here/runs/$name}"
if [[ -x "$heavy" ]]; then
    /usr/bin/lockf -k -t 7200 "$lock" "$heavy" --quiet --wait 7200 \
        ./monitor "runs/$name/mem.csv" "$@" >"runs/$name/out.jsonl" 2>"runs/$name/err.log"
else
    /usr/bin/lockf -k -t 7200 "$lock" \
        ./monitor "runs/$name/mem.csv" "$@" >"runs/$name/out.jsonl" 2>"runs/$name/err.log"
fi
