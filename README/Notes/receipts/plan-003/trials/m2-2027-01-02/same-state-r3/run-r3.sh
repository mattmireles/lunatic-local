#!/bin/bash
# Scratch-only M2 Ultra diagnostic: fused stage 8 against the forced split path with three query heads per warp,
# both stepping from one saved 32K state. Base archive d3a4629e plus receipts/plan-003/p003v2.patch, controls.py,
# the M5 r3_diag.patch and r3_exact_shape_guard.patch (the guard hunk applied by hand after controls.py's edit),
# then this directory's scratch patch (state save/restore, path report). No production file changes.
set -euo pipefail
SRC=${SRC:?set SRC to the patched scratch tree}
MODEL=${MODEL:?set MODEL to Qwen3.8-27B-Q4_K_M.gguf with a built .qsc sidecar}
IDS=${IDS:?set IDS to the frozen 32,000 prompt ids json}
TOKENS=${TOKENS:?set TOKENS to the 64 reference generated ids json}
MONITOR=${MONITOR:-./monitor}
cd "$SRC"
patch -p1 < "$(dirname "$0")/m2-r3-same-state-scratch.patch"
cargo build --release --locked --features metal -p model --test q35_r3_same_state
/usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock "$HOME/GitHub/Borg/scripts/heavy.sh" --quiet --wait 3600 \
  "$MONITOR" mem-r3.csv env Q35_SAME_MODEL="$MODEL" Q35_SAME_IDS="$IDS" Q35_SAME_TOKENS="$TOKENS" \
  target/release/deps/q35_r3_same_state-* --ignored --nocapture --test-threads=1
patch -R -p1 < "$(dirname "$0")/m2-r3-same-state-scratch.patch"
