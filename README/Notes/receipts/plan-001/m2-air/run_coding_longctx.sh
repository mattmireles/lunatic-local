#!/usr/bin/env bash
set -uo pipefail
cd /Users/mattmireles/GitHub/lunatic-local
lockf -t 3600 /tmp/qween-gpu.lock bash -c '
  cd /Users/mattmireles/GitHub/lunatic-local
  echo "$(date +%T) thermal=$(swift -e "import Foundation; print(ProcessInfo.processInfo.thermalState.rawValue)" 2>/dev/null)"
  bash tmp/run_longctx.sh tmp/models/Qwen3.5-4B-Q4_K_M.gguf 32768 30000 qwen35-4b-32k --no-draft
  echo "$(date +%T)"; bash tmp/run_longctx.sh tmp/models/Qwen3.5-4B-Q4_K_M.gguf 65536 60000 qwen35-4b-64k --no-draft
  echo "$(date +%T)"; bash tmp/run_longctx.sh tmp/models/Qwen3.5-4B-Q4_K_M.gguf 131072 100000 qwen35-4b-100k --no-draft
  echo CODING_LONGCTX_DONE'
