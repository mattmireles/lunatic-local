#!/bin/bash
# Sequential Lunatic Q4 32K memory/KV arms on M4 Max; each arm holds the host GPU lock.
set -u
cd "$(dirname "$0")"
status=0
arm() {
    local name="$1"; shift
    echo "[$(date +%H:%M:%S)] start $name" >&2
    if "$@"; then
        echo "[$(date +%H:%M:%S)] done $name" >&2
    else
        echo "[$(date +%H:%M:%S)] FAILED $name" >&2
        status=1
    fi
}
runq() {
    local name="$1"; shift
    env "$@" ./run_arm.sh "$name" ./qbench_d3/target/release/p003trial data/q.gguf prompt32000.json suffix.json "runs/$name" 1
}
base_env="P003_EXTEND=1 LUNATIC_BANK_BUDGET_MB=0 LUNATIC_ATTN_SPLIT=0 LUNATIC_ATTN_STAGE=4"
arm lunatic-q4-memory-49152 runq lunatic-q4-memory-49152 LUNATIC_SIDECAR=memory CAP=49152 $base_env
arm lunatic-q4-file-49152 runq lunatic-q4-file-49152 LUNATIC_SIDECAR=file CAP=49152 $base_env
arm lunatic-q4-memory-131072 runq lunatic-q4-memory-131072 LUNATIC_SIDECAR=memory CAP=131072 $base_env
arm lunatic-q4-file-49152-release runq lunatic-q4-file-49152-release LUNATIC_SIDECAR=file CAP=49152 P003_RELEASE_PF=1 $base_env
echo "q4 batch status=$status" >&2
exit "$status"
