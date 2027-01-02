#!/bin/bash
# M5 Ultra: queued post-256K chain — confirm 256K R3 ABBA passed, build scratch
# file sidecar, run one 256K no-spec pair (off then on) with R3=1, summarize.
# Run from ~/p003-m5 under host lock + heavy.sh --quiet (outer job holds lock).
set -eu
if [ ! -f trials/r3-256000/summary.json ]; then
  echo "256K R3 summary missing; refusing no-spec chain" >&2
  exit 2
fi
python3 - <<'EOF'
import json, sys
s = json.load(open('trials/r3-256000/summary.json'))
ok = True
for k, v in s.items():
    if not (v.get('ok') and v.get('id_count') == [128, 128] and v.get('id_diff_count') == 0
            and v.get('prefix_logits', {}).get('bit_equal') and v.get('cached_logits', {}).get('bit_equal')):
        print('256K check not ok:', k, file=sys.stderr)
        ok = False
if not ok:
    sys.exit(3)
print('256K R3 ABBA confirmed exact; proceeding to no-spec sidecar + pair')
EOF
./build_nospec_sidecar.sh
./run_nospec_256.sh forward
python3 summarize_nospec.py trials/nospec-256k > trials/nospec-256k/summary.stdout.json
echo "POST_256K_NOSPEC_DONE $(date '+%H:%M:%S')"
