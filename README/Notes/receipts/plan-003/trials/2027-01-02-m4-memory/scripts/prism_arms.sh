#!/bin/bash
# Sequential Prism Bonsai 32K memory/KV arms on M4 Max; each arm holds the host GPU lock.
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
run() {
    local name="$1"; shift
    env "$@" ./run_arm.sh "$name" ./series_trial data/b.gguf prompt32000.u32 suffix.u32
}
arm prism-f16-49152-resident run prism-f16-49152-resident CTX=49152 MMAP=0 KV=f16 PROMPT_N=32000
arm prism-f16-131072-mmap run prism-f16-131072-mmap CTX=131072 MMAP=1 KV=f16 PROMPT_N=32000
arm prism-q8both-49152-mmap run prism-q8both-49152-mmap CTX=49152 MMAP=1 KV=both8 PROMPT_N=32000
arm prism-q8k-49152-mmap run prism-q8k-49152-mmap CTX=49152 MMAP=1 KV=k8 PROMPT_N=32000
arm prism-q8v-49152-mmap run prism-q8v-49152-mmap CTX=49152 MMAP=1 KV=v8 PROMPT_N=32000
echo "prism batch status=$status" >&2
exit "$status"
