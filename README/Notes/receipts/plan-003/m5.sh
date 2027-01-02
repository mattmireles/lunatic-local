#!/bin/bash
set -eu
mkdir -p evidence
shasum -a 256 prism/{series,project} p003v2 custom monitor bandwidth *.metallib prefill/*.metallib >evidence/bin.sha
./bandwidth >evidence/bw.jsonl
./prefill/calib prefill/dense.metallib >evidence/dense.jsonl
./monitor evidence/q-mem.csv env LUNATIC_SIDECAR=memory LUNATIC_BANK_BUDGET_MB=0 P003_PROBE=1 P003_EXTEND=1 ./p003v2 data/q.gguf prompt.json suffix.json evidence/q 1 >evidence/q.jsonl 2>evidence/q.log
sleep 12
./monitor evidence/p-mem.csv ./prism/series data/b.gguf prompt.u32 suffix.u32 > evidence/p.jsonl 2> evidence/p.log
shasum -a 256 evidence/q/32000/*.f32 >>evidence/bin.sha
v/bin/python kernels.py >evidence/kernels.txt 2>evidence/kernels.log
touch evidence/finished
