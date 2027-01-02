#!/bin/bash
# Secondary comparison holding the Q4 checkpoint fixed, M5 Ultra only.
set -eu
./monitor evidence/pq-mem.csv ./prism/series data/q.gguf prompt.u32 suffix.u32 >evidence/pq.jsonl 2>evidence/pq.log
grep -E 'KV buffer size|RS buffer size|offloaded .* layers' evidence/pq.log
touch evidence/pq.done
