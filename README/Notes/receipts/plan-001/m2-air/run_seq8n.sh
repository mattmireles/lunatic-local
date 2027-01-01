#!/usr/bin/env bash
# Recorded decode step at the real position and at position 100 (16K context), with per-class ablation.
set -uo pipefail
lockf -t 7200 /tmp/qween-gpu.lock bash -c '
  export PATH="$HOME/.cargo/bin:$PATH"; cd /Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m2-air-dflash-exact
  M=/Users/mattmireles/GitHub/lunatic-local/tmp/models
  ~/GitHub/Borg/scripts/heavy.sh cargo build --release --locked --features metal -p model --test qwen35_decode_position 2>&1 | grep -E "^error|Finished" -A6 | tail -3
  echo "$(date +%T) == start"
  QWEN35_TEST_STAGE=4 QWEN35_TEST_MODEL=$M/Qwen3.5-4B-Q4_K_M.gguf QWEN35_TEST_POSITIONS=16384 QWEN35_TEST_STEPS=12 QWEN35_TEST_CHECK_STEPS=16 \
    cargo test --release --locked --features metal -p model --test qwen35_decode_position -- --ignored --nocapture --test-threads=1 2>&1 \
    | grep --line-buffered -E "^graph built|^plain graph|^grouped graph|^position|^  |panicked|^test result|Error" \
    | awk "{print substr(\$0,1,420); fflush()}"
  echo SEQ8N_DONE'
