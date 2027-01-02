#!/bin/bash
# M5 Ultra: 256K no-spec scratch pair (one pair, off vs on) on guarded Q4 R3.
# Run from scratch dir (~/p003-m5) under host lock + heavy.sh --quiet after
# the 256K R3 A/B passes. Usage: run_nospec_256.sh [forward|reverse]
# forward = nospec-off then nospec-on; reverse = nospec-on then nospec-off.
set -eu
ORDER="${1:-forward}"
case "$ORDER" in
  forward) out="$PWD/trials/nospec-256k"; arms=("nospec-off 0" "nospec-on 1") ;;
  reverse) out="$PWD/trials/nospec-256k-r2"; arms=("nospec-on 1" "nospec-off 0") ;;
  *) echo "usage: $0 [forward|reverse]" >&2; exit 2 ;;
esac
SIDE="$PWD/nospec-sidecar"
WANT=e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520
[ -e "$SIDE/q.gguf" ] && [ -e "$SIDE/q.qsc" ] || { echo "run build_nospec_sidecar.sh first" >&2; exit 1; }
GOT=$(shasum -a 256 "$SIDE/q.gguf" | awk '{print $1}')
[ "$GOT" = "$WANT" ] || { echo "GGUF SHA mismatch: $GOT" >&2; exit 1; }
if [ -e "$out" ]; then echo "refusing existing $out" >&2; exit 1; fi
mkdir -p "$out"
export P003_EXTEND=1 CAP=262144 LUNATIC_BANK_BUDGET_MB=0 LUNATIC_SIDECAR=file LUNATIC_ATTN_R3=1 LUNATIC_ATTN_NAX=1
# Verify exact prompt/suffix hashes and record inputs/binaries (qsc size+hash).
shasum -a 256 p003trial256 monitor prompt256k.json suffix.json "$SIDE/q.gguf" > "$out/bin.sha"
echo "prompt256k $(shasum -a 256 prompt256k.json | awk '{print $1}')" >> "$out/bin.sha"
ls -l "$SIDE/q.qsc" > "$out/qsc.stat"
{
  echo "date=$(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "order=$ORDER"
  echo "P003_EXTEND=1 CAP=262144 LUNATIC_BANK_BUDGET_MB=0 LUNATIC_SIDECAR=file LUNATIC_ATTN_R3=1 LUNATIC_ATTN_NAX=1"
  echo "arms: $ORDER; P003_NO_SPEC_SCRATCH=0 and 1"
} > "$out/launch.txt"
for spec in "${arms[@]}"; do
  set -- $spec
  name=$1; flag=$2
  dir="$out/attn-$name"; mkdir -p "$dir"
  echo "P003_NO_SPEC_SCRATCH=$flag LUNATIC_ATTN_R3=1 LUNATIC_ATTN_NAX=1 CAP=262144 LUNATIC_SIDECAR=file P003_EXTEND=1 LUNATIC_BANK_BUDGET_MB=0" > "$dir/config.txt"
  echo "=== arm $name P003_NO_SPEC_SCRATCH=$flag $(date '+%H:%M:%S') ==="
  export P003_NO_SPEC_SCRATCH=$flag
  /usr/bin/time -p ./monitor "$dir/mem.csv" ./p003trial256 "$SIDE/q.gguf" prompt256k.json suffix.json "$dir" 1 > "$dir/out.jsonl" 2> "$dir/err.log"
  cp "$dir/out.jsonl" "$dir/run.jsonl"
  tail -3 "$dir/err.log" | sed 's/^/  /'
  shasum -a 256 "$dir/256000/"*.logits.f32 >> "$out/bin.sha"
  cp "$dir/run.jsonl" "$out/$name.run.jsonl"
  echo "arm $name done $(date '+%H:%M:%S')"
  sleep 12
done
# Compare off vs on (bit-identical expected). Keep result even on drift.
python3 check_r3.py "$out/attn-nospec-off" "$out/attn-nospec-on" > "$out/check-nospec.json" || true
cat "$out/check-nospec.json"
echo DONE
