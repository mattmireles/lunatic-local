#!/bin/bash
# Run in fresh scratch on the M2 Ultra with the pinned controls binary and inputs.
set -euo pipefail
if [[ $# != 1 || ! -f "$1" ]]; then
    echo "Usage: bash run.sh /absolute/path/to/Qwen3.8-27B-Q4_K_M.gguf" >&2
    exit 2
fi
mkdir runs
ln -s "$1" runs/q.gguf
(
  cd runs
  ln -s ../controls ../monitor ../short.json ../suffix.json .
  shasum -a 256 -c ../inputs.sha
) >runs/checks.txt
sw_vers >runs/host.txt
sysctl machdep.cpu.brand_string hw.memsize hw.pagesize >>runs/host.txt
# Keep the host lock through each timed measurement. Yield between arms.
for arm in a0 b4 c8 d8 e4 f0; do
    [[ ! -f PAUSE ]] || exit 3
    dir="runs/$arm"
    mkdir "$dir"
    date "+%FT%T%z waiting $arm"
    /usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock \
        "$HOME/GitHub/Borg/scripts/heavy.sh" --quiet --wait 7200 \
        /bin/bash arm.sh "$dir" "${arm:1:1}"
    date "+%FT%T%z finished $arm"
    sleep 12
done
