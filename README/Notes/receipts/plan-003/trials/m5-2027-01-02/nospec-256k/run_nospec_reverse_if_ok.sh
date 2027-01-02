#!/bin/bash
# M5 Ultra: queued after the forward 256K no-spec pair. Verify criteria from
# coordinator #228 (matching 128 IDs + both logit rows, no pressure/swapouts,
# allocation savings hold), then run exactly one reversed pair (on then off).
# Run from ~/p003-m5 under host lock + heavy.sh --quiet (outer job holds lock).
set -eu
if [ ! -f trials/nospec-256k/summary.json ]; then
  echo "forward summary missing; refusing reverse chain" >&2
  exit 2
fi
python3 - <<'EOF'
import json, sys
s = json.load(open('trials/nospec-256k/summary.json'))
chk = s.get('check') or {}
off = s['nospec-off']; on = s['nospec-on']
parity = (chk.get('ok') is True and chk.get('id_count') == [128, 128]
          and chk.get('id_diff_count') == 0
          and chk.get('prefix_logits', {}).get('bit_equal')
          and chk.get('cached_logits', {}).get('bit_equal'))
pressure = off['pressure_max'] <= 1 and on['pressure_max'] <= 1
swapout = off['swapouts_delta'] == 0 and on['swapouts_delta'] == 0
savings = (on['process_phys_peak_bytes'] < off['process_phys_peak_bytes']
           and on['process_phys_settled_median_bytes'] < off['process_phys_settled_median_bytes'])
print('forward criteria:', {'parity': parity, 'pressure': pressure, 'swapout': swapout, 'savings': savings})
if not (parity and pressure and swapout and savings):
    print('forward pair does not qualify; skipping reverse pair')
    sys.exit(4)
EOF
./run_nospec_256.sh reverse
python3 summarize_nospec.py trials/nospec-256k-r2 > trials/nospec-256k-r2/summary.stdout.json
echo "REVERSE_NOSPEC_DONE $(date '+%H:%M:%S')"
