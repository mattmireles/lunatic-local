#!/bin/bash
# Fork main carries code of its own that upstream main does not have (split attention, NAX
# prefill). Run after every sync of fork main with upstream: it fails if a merge resolved one of
# the files that hold that code by taking upstream's whole file.
# usage: scripts/check_fork_main_code.sh
set -u
cd "$(dirname "$0")/.."
status=0
check() { # file, pattern, what
  if ! grep -q "$2" "$1"; then
    echo "MISSING in $1: $3 (pattern: $2)"; status=1
  else
    echo "ok $1: $3"
  fi
}
check crates/model/src/gpu.rs "fn attn_split_for" "the split-attention dispatch of the decode attention"
check crates/model/src/gpu.rs "fn split_for" "the decode graph's split count"
check crates/model/src/gpu_prefill.rs "p_attend_nax" "the NAX prefill attention pipe"
check crates/model/src/gpu_prefill.rs "WIDE_BN" "the wide token tile of the trunk multiplies"
check crates/model/src/qwen35_metal.rs "fn pf_chunk" "the prefill chunk size of the Qwen3.5 engine"
check crates/model/src/qwen35_metal.rs "ShadowBurstDrafter::new(ids" "the prompt-lookup drafter of the Qwen3.5 engine"
exit $status
