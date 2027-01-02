#!/usr/bin/env bash
# Alternating paired decode comparison of two perf_graph binaries on one model.
# Usage: paired_decode.sh <binA> <binB> <model.gguf> [pairs=5] [labelA=stock] [labelB=cand]
# Prints each run's GPU ms/token (host overhead excluded) and the medians.
set -uo pipefail
A="$1"; B="$2"; M="$3"; N="${4:-5}"; LA="${5:-stock}"; LB="${6:-cand}"
gpums() { grep -o 'full (gpu): [0-9.]*' | grep -o '[0-9.]*$'; }
va=(); vb=()
for i in $(seq 1 "$N"); do
  # alternate the order every pair so thermal state cannot favour one arm
  if (( i % 2 )); then
    a=$(/usr/bin/lockf -t 900 /tmp/qween-gpu.lock "$A" --model "$M" 2>/dev/null | gpums)
    b=$(/usr/bin/lockf -t 900 /tmp/qwen-gpu.lock "$B" --model "$M" 2>/dev/null | gpums)
  else
    b=$(/usr/bin/lockf -t 900 /tmp/qwen-gpu.lock "$B" --model "$M" 2>/dev/null | gpums)
    a=$(/usr/bin/lockf -t 900 /tmp/qween-gpu.lock "$A" --model "$M" 2>/dev/null | gpums)
  fi
  va+=("$a"); vb+=("$b")
  printf 'pair %d  %s %s ms  %s %s ms  (%+.2f%%)\n' "$i" "$LA" "$a" "$LB" "$b" "$(awk -v a="$a" -v b="$b" 'BEGIN{print (b-a)/a*100}')"
done
med() { printf '%s\n' "$@" | sort -n | awk '{v[NR]=$1} END{if(NR%2) print v[(NR+1)/2]; else printf "%.3f\n", (v[NR/2]+v[NR/2+1])/2}'; }
ma=$(med "${va[@]}"); mb=$(med "${vb[@]}")
wins=$(paste <(printf '%s\n' "${vb[@]}") <(printf '%s\n' "${va[@]}") | awk '$1<$2{c++} END{print c+0}')
printf 'median %s %.3f ms  %s %.3f ms  %+.2f%%  %s faster in %d/%d pairs\n' "$LA" "$ma" "$LB" "$mb" \
  "$(awk -v a="$ma" -v b="$mb" 'BEGIN{print (b-a)/a*100}')" "$LB" "$wins" "$N"
