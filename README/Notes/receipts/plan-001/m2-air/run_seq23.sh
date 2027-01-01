#!/usr/bin/env bash
# Plain against plain: two graphs of the same build, same synthetic prefill, 600 greedy steps,
# logits compared bit for bit after every step. Any difference is the GPU path, not a kernel change.
set -uo pipefail
lockf -t 7200 /tmp/qween-gpu.lock bash -c '
  export PATH="$HOME/.cargo/bin:$PATH"; cd /Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m2-air-dflash-exact
  M=/Users/mattmireles/GitHub/lunatic-local/tmp/models
  for pos in 300 2000; do
    echo "$(date +%T) == plain vs plain, prefill $pos, 600 steps"
    QWEN35_TEST_STAGE=0 QWEN35_TEST_MODEL=$M/Qwen3.5-4B-Q4_K_M.gguf QWEN35_TEST_POSITIONS=$pos QWEN35_TEST_STEPS=4 QWEN35_TEST_CHECK_STEPS=600 \
      cargo test --release --locked --features metal -p model --test qwen35_decode_position -- --ignored --nocapture --test-threads=1 2>&1 \
      | grep --line-buffered -E "^position.*(greedy steps|step plain|changed)|panicked|^test result" | cut -c1-300
  done
  echo SEQ23_DONE'
