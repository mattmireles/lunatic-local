#!/bin/bash
# one decision row: usage nd_long.sh OUT.json TARGET_TOKENS [Qs=8] [ctx=131072]
cd <scratch dir>
export ND_LAYOUTS=state_sees_no_questions ND_QS=${3:-8} ND_WARM=0
python3 nd_rows.py <models dir>/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf "$1" ${4:-131072} "$2"
