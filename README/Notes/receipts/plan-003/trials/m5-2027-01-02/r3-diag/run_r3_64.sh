#!/bin/bash
# M5 Ultra disposable diagnostic: same-binary R1 vs R3 off/on/on/off at 64K.
# Run from scratch dir containing controls_r3_64, data/q.gguf, prompt64k.json,
# suffix.json. Caller holds /tmp/qween-gpu.lock and heavy.sh --quiet.
# Uses P003_EXTEND=0 (controls picks ctx=65536 for n=64000). Stops on drift.
set -eu
export LUNATIC_SIDECAR=memory LUNATIC_BANK_BUDGET_MB=0 P003_EXTEND=0 LUNATIC_ATTN_NAX=1
PY=/Users/matt/p003-m5/v/bin/python
CHECK="$(cd "$(dirname "$0")" && pwd)/check_r3.py"
out="$PWD/trials/r3-64"
if [ -e "$out" ]; then echo "refusing to overwrite existing $out" >&2; exit 1; fi
mkdir -p "$out"
shasum -a 256 controls_r3_64 data/q.gguf prompt64k.json suffix.json > "$out/bin.sha"
for arm in r1a r3b r3c r1d; do
  case "$arm" in r1*) flag=0 ;; *) flag=1 ;; esac
  export LUNATIC_ATTN_R3=$flag
  dir="$out/attn-$arm"; mkdir -p "$dir"
  echo "LUNATIC_ATTN_R3=$LUNATIC_ATTN_R3" > "$dir/config.txt"
  echo "=== arm $arm LUNATIC_ATTN_R3=$LUNATIC_ATTN_R3 $(date '+%H:%M:%S') ==="
  /usr/bin/time -p ./controls_r3_64 data/q.gguf prompt64k.json suffix.json "$dir" 1 > "$dir/run.jsonl" 2> "$dir/run.log"
  tail -3 "$dir/run.log" | sed 's/^/  /'
  cp "$dir/run.jsonl" "$out/$arm.run.jsonl"
  shasum -a 256 "$dir/64000/"*.f32 >> "$out/bin.sha"
  if [ "$arm" = r3b ] || [ "$arm" = r3c ]; then
    if ! "$PY" "$CHECK" "$out/attn-r1a" "$dir" > "$dir/check-vs-r1a.json"; then
      echo "DRIFT after $arm; see $dir/check-vs-r1a.json" >&2
      cat "$dir/check-vs-r1a.json" >&2
      exit 1
    fi
  fi
  sleep 5
done
"$PY" "$CHECK" "$out/attn-r1a" "$out/attn-r3b" > "$out/check-r3b.json"
"$PY" "$CHECK" "$out/attn-r1a" "$out/attn-r3c" > "$out/check-r3c.json"
"$PY" "$CHECK" "$out/attn-r1a" "$out/attn-r1d" > "$out/check-r1d.json"
"$PY" "$CHECK" "$out/attn-r3b" "$out/attn-r3c" > "$out/check-r3b-r3c.json"
cat > "$out/summary.json" <<EOF
{"check_r3b": $(cat "$out/check-r3b.json"), "check_r3c": $(cat "$out/check-r3c.json"), "check_r1d": $(cat "$out/check-r1d.json"), "check_r3b_r3c": $(cat "$out/check-r3b-r3c.json")}
EOF
echo DONE
