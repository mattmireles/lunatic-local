#!/bin/bash
# Additional real-prefix timing arms on M2 and M4, separate from frozen controls.
set -eu
export LUNATIC_SIDECAR=memory LUNATIC_BANK_BUDGET_MB=0 P003_EXTEND=1
shasum -a 256 controls >>evidence/bin.sha
run_test() {
    ./controls data/q.gguf short.json suffix.json "evidence/$1" 1 >"evidence/$1.jsonl" 2>"evidence/$1.log"
    shasum -a 256 "evidence/$1/32000/"*.f32 >>evidence/bin.sha
}
case "$1" in
    m2) export CAP=262144; LUNATIC_ATTN_STAGE=4 run_test real4 ;;
    m4) export CAP=131072 ;;
    *) exit 2 ;;
esac
P003_SPLIT=1 run_test split
touch evidence/controls.done
