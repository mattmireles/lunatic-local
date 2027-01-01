#!/usr/bin/env bash
# Upstream 717a247c on the M2 Air: cool decode baseline, DFlash drafter against plain decode
# (perf_graph and the server), then where the server keeps its weights (.qsc modes).
set -uo pipefail
cd "$(dirname "$0")/.."
Q=("$HOME/GitHub/scripts/heavy.sh" --quiet); Q=("$HOME/GitHub/Borg/scripts/heavy.sh" --quiet)
BIN=tmp/bin-stock2; M4=tmp/models/Qwen3.5-4B-Q4_K_M.gguf; DF=tmp/models/Qwen3.5-4B-DFlash-Q8_0.gguf
OUT=tmp/m2air
sleep 45   # let the GPU leave its sustained state after the Botnet job
export LUNATIC_SIDECAR=memory LUNATIC_NO_BURST=1 PERF_BREAKDOWN_ROUNDS=5 PERF_BREAKDOWN_TOKENS=4 PERF_BREAKDOWN_NAMED_ONLY=1
t() { swift -e 'import Foundation; print(ProcessInfo.processInfo.thermalState.rawValue)' 2>/dev/null; }
echo "$(date +%T) thermal=$(t) start"
for m in Qwen3.5-4B-Q4_K_M.gguf Qwen3.5-0.8B-Q4_K_M.gguf; do for i in 1 2; do
  r=$("${Q[@]}" $BIN/perf_graph --model tmp/models/$m --breakdown $OUT/up_$m_$i.json 2>&1 | grep -E "^recorded |^matvecs " | tr '\n' ' ' | sed -E 's/ms\/token \(gpu [0-9.]+\)//g; s/recorded path.*//; s/matvecs only:[^m]*//')
  echo "$(date +%T) upstream $m run $i: $r"
done; done
unset PERF_BREAKDOWN_NAMED_ONLY PERF_BREAKDOWN_ROUNDS PERF_BREAKDOWN_TOKENS LUNATIC_SIDECAR LUNATIC_NO_BURST
P="$(cat tmp/prompt-bike.txt)"
for i in 1 2 3; do
  plain=$("${Q[@]}" $BIN/perf_graph --model $M4 --n-gen 256 --prompt "$P" 2>&1 | tail -3 | tr '\n' ' ' | cut -c1-220)
  draft=$("${Q[@]}" $BIN/perf_graph --model $M4 --dflash $DF --n-gen 256 --prompt "$P" 2>&1 | tail -3 | tr '\n' ' ' | cut -c1-260)
  echo "$(date +%T) perf_graph pair $i thermal=$(t)"; echo "  plain: $plain"; echo "  draft: $draft"
done
srv() { # srv <tag> <args...>
  local tag=$1; shift
  env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST $BIN/lunatic-local serve $M4 --ctx 8192 --host 127.0.0.1 --port 8095 "$@" > $OUT/draftsrv-$tag.log 2>&1 &
  local pid=$!
  for i in $(seq 1 600); do curl -fsS http://127.0.0.1:8095/v1/models >/dev/null 2>&1 && break; kill -0 $pid 2>/dev/null || { echo "server $tag died: $(tail -3 $OUT/draftsrv-$tag.log)"; return; }; sleep 0.2; done
  echo "$(date +%T) server $tag up; backend line: $(grep -o 'metal4[^;]*' $OUT/draftsrv-$tag.log | head -1); $(grep -i -E 'draft|dflash' $OUT/draftsrv-$tag.log | head -2 | cut -c1-160 | tr '\n' '|')"
  python3 tmp/draft_server_test.py --tag $tag --max-tokens 512
  echo "  $(grep -E 'lunatic: done' $OUT/draftsrv-$tag.log | sed -E 's/.*(first_ms=[0-9]+ gen=[0-9]+ total_ms=[0-9]+).*/\1/' | tr '\n' ' ')"
  kill -TERM $pid; wait $pid 2>/dev/null
}
srv nodraft --no-draft
srv draft
srv draft2
srv nodraft2
python3 - <<'PY'
import json
r={t: json.load(open(f"tmp/m2air/draft-{t}.json")) for t in ["nodraft","draft","draft2","nodraft2"]}
for i in range(3):
    same = all(r[t][i]["sha"] == r["nodraft"][i]["sha"] for t in r)
    print(f"prompt {i+1}: greedy text {'IDENTICAL' if same else 'DIFFERENT'} across the four runs; tokens", [r[t][i]["tokens"] for t in r])
    if not same:
        for t in r:
            if r[t][i]["sha"] != r["nodraft"][i]["sha"]:
                a, b = r["nodraft"][i]["text"], r[t][i]["text"]
                k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
                print(f"   {t}: first difference at char {k}: plain ...{a[max(0,k-40):k+40]!r} vs ...{b[max(0,k-40):k+40]!r}")
PY
bash tmp/run_qsc_modes.sh $BIN 8096
echo BATCH5_DONE
