#!/bin/bash
# M5 Ultra: build a scratch file sidecar for the exact pinned Q4_K_M GGUF.
# Run from scratch dir (~/p003-m5) under host lock + heavy.sh --quiet.
# Uses a scratch hardlink path so data/q.gguf stays untouched; verifies SHA.
set -eu
GGUF_SRC="${GGUF_SRC:-data/q.gguf}"
SIDE="$PWD/nospec-sidecar"
WANT=e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520
mkdir -p "$SIDE"
if [ ! -e "$SIDE/q.gguf" ]; then cp -c "$GGUF_SRC" "$SIDE/q.gguf"; fi
GOT=$(shasum -a 256 "$SIDE/q.gguf" | awk '{print $1}')
if [ "$GOT" != "$WANT" ]; then echo "GGUF SHA mismatch: $GOT" >&2; exit 1; fi
if [ -L "$SIDE/q.gguf" ]; then echo "refusing symlink GGUF; need scratch regular clone" >&2; exit 1; fi
echo "verified GGUF $SIDE/q.gguf $GOT"
if [ -e "$SIDE/q.qsc" ]; then echo "refusing existing $SIDE/q.qsc" >&2; exit 1; fi
out="$PWD/trials/nospec-sidecar-build"
if [ -e "$out" ]; then echo "refusing existing $out" >&2; exit 1; fi
mkdir -p "$out"
export LUNATIC_SIDECAR=file P003_BUILD_ONLY=1 CAP=262144 P003_EXTEND=1 LUNATIC_BANK_BUDGET_MB=0 LUNATIC_ATTN_R3=1 LUNATIC_ATTN_NAX=1
echo "=== build sidecar $(date '+%H:%M:%S') ==="
/usr/bin/time -p ./p003trial256 "$SIDE/q.gguf" prompt256k.json suffix.json "$out" 1 > "$out/info.stdout" 2> "$out/build.log"
cat "$out/build.log"
ls -l "$SIDE/q.qsc" | tee "$out/qsc.stat"
shasum -a 256 "$SIDE/q.qsc" > "$out/qsc.sha256"
echo DONE
