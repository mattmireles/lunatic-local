#!/bin/bash
# Scratch-only same-state and prefill-determinism diagnostics for the M2 Ultra (Plan 003 M2 lane).
# Base: perf/bonsai-003-m2u at 5bcd9bc2 (fork main d3a4629e plus Plan 003 receipts). Applies the patch to the
# working tree, builds two test binaries, runs them under the GPU lock and heavy.sh --quiet, then reverts.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
MODEL=${MODEL:?set MODEL to Qwen3.8-27B-Q4_K_M.gguf (lmstudio-community 5a7da681)}
IDS=${IDS:?set IDS to the frozen 32,000 prompt ids json}
TOKENS=${TOKENS:?set TOKENS to the 64 reference generated ids json}
MONITOR=${MONITOR:-./monitor}
git apply README/Notes/receipts/plan-003/trials/m2-2027-01-02/same-state/m2-same-state-diagnostics.patch
cargo build --release --locked --features metal -p model --test q35_same_state_diag --test p003_prefill_determinism
trap 'git apply -R README/Notes/receipts/plan-003/trials/m2-2027-01-02/same-state/m2-same-state-diagnostics.patch' EXIT
# 1. One prefill; stages 0, 4, 8 and a stage-0 control step from the saved state, logits compared after each step.
/usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock "$HOME/GitHub/Borg/scripts/heavy.sh" --quiet --wait 3600 \
  "$MONITOR" mem-same.csv env Q35_SAME_MODEL="$MODEL" Q35_SAME_IDS="$IDS" Q35_SAME_TOKENS="$TOKENS" \
  target/release/deps/q35_same_state_diag-* --ignored --nocapture --test-threads=1
# 2. Prefill determinism: same ids prefilled twice on one graph and once on a second graph; state bytes compared.
/usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock "$HOME/GitHub/Borg/scripts/heavy.sh" --quiet --wait 3600 \
  "$MONITOR" mem-det.csv env Q35_SAME_MODEL="$MODEL" Q35_SAME_IDS="$IDS" Q35_SAME_LENS=4096,16384,32000 \
  target/release/deps/p003_prefill_determinism-* --ignored --nocapture --test-threads=1
