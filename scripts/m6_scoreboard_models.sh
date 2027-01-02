#!/usr/bin/env bash
# Resumable fetch of the checkpoints used for the M6 Mini per-family physics
# scoreboard (README/Notes/m6-mini-physics-scoreboard.md). Usage:
#   scripts/m6_scoreboard_models.sh [tmp/m6/models]   # default dir
# A file named `pause-dl` next to the target directory stops the loop between
# files (timed runs should not share the bus with a download).
set -uo pipefail
ROOT="${1:-tmp/m6/models}"
mkdir -p "$ROOT"
hf_file() { # repo path destdir [min_bytes]
  local repo="$1" path="$2" dest="$3"
  local out="$ROOT/$dest/$(basename "$path")"
  [ -s "$out" ] && return 0
  while [ -e "$ROOT/pause-dl" ]; do sleep 5; done
  mkdir -p "$ROOT/$dest"
  local url="https://huggingface.co/$repo/resolve/main/$path"
  echo "[$(date +%H:%M:%S)] $dest/$(basename "$path")"
  curl -sS -L --retry 5 --retry-delay 3 -C - -o "$out.part" "$url" && mv "$out.part" "$out" \
    || { echo "FAILED $url" >&2; rm -f "$out.part"; return 1; }
}
hf_small() { # repo destdir  -> every non-weight file (< 8 MiB) of a directory checkpoint
  local repo="$1" dest="$2"
  curl -s -m 30 "https://huggingface.co/api/models/$repo/tree/main" \
    | jq -r '.[] | select(.type=="file" and .size<8000000) | .path' \
    | while read -r p; do case "$p" in .gitattributes|*.png|*.jpeg|*.jpg|*.gif|*.md|LICENSE*) continue;; esac; hf_file "$repo" "$p" "$dest"; done
}

# --- dense Qwen3.5 (have Q4_K_M 0.8B/4B already) ---------------------------------
hf_file magnitudedev/Qwen3.5-4B-DFlash-GGUF Qwen3.5-4B-DFlash-Q8_0.gguf qwen35-4b
cp -c -n "$ROOT/Qwen3.5-4B-Q4_K_M.gguf" "$ROOT/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf" 2>/dev/null
hf_file unsloth/Qwen3.5-4B-GGUF mmproj-F16.gguf qwen35-4b
hf_file unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-IQ4_XS.gguf qwen35
hf_file unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-Q8_0.gguf qwen35
hf_file unsloth/Qwen3.5-4B-MTP-GGUF Qwen3.5-4B-Q4_K_M.gguf qwen35-4b-mtp
hf_file unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-Q4_K_M.gguf qwen35-9b
hf_file unsloth/Qwen3.5-9B-GGUF mmproj-F16.gguf qwen35-9b
# --- Hunyuan / Nemotron-H / Dory2 ------------------------------------------------
hf_file tencent/Hy-MT3-1.8B-GGUF Hy-MT3-1.8B-Q4_K_M.gguf hy-mt3
hf_file unsloth/NVIDIA-Nemotron-3-Nano-4B-GGUF NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf nemotron_h
hf_file nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf dory2
# --- audio -----------------------------------------------------------------------
hf_small CohereLabs/cohere-transcribe-2.0-nano asr/cohere-nano
hf_file CohereLabs/cohere-transcribe-2.0-nano model.safetensors asr/cohere-nano
hf_small openai/whisper-large-v3-turbo asr/whisper-v3-turbo
hf_file openai/whisper-large-v3-turbo model.safetensors asr/whisper-v3-turbo
hf_small naklecha/caramel-2 tts/caramel-2
for f in model.safetensors vocoder.safetensors voices.safetensors; do hf_file naklecha/caramel-2 "$f" tts/caramel-2; done
hf_small nvidia/Nemotron-3-Diarization diar/nemotron-3-diarization
hf_file nvidia/Nemotron-3-Diarization model.safetensors diar/nemotron-3-diarization
# --- Neutrino-2 ------------------------------------------------------------------
hf_small FermionResearch/Neutrino-2 neutrino-2
hf_file FermionResearch/Neutrino-2 neutrino-2-mac.weights neutrino-2
hf_file FermionResearch/Neutrino-2-Draft neutrino-2-draft-mac-v4.weights neutrino-2
# --- MoE / larger ----------------------------------------------------------------
hf_file unsloth/Qwen3.6-35B-A3B-GGUF Qwen3.6-35B-A3B-UD-IQ4_XS.gguf qwen36-35b
hf_file unsloth/Qwen3.6-35B-A3B-GGUF mmproj-F16.gguf qwen36-35b
hf_file meta-models/Muse-Glimmer-1.5-30B-GGUF Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf glimmer
hf_file meta-models/Muse-Glimmer-1.5-30B-GGUF dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf glimmer
hf_file meta-models/Muse-Glimmer-1.5-30B-GGUF mmproj-Muse-Glimmer-1.5-30B-INT4.gguf glimmer
hf_file unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-IQ4_XS.gguf inkling
hf_file unsloth/Inkling-2-Mini-GGUF dspark-Inkling-2-Mini-Q8_0.gguf inkling
hf_file unsloth/flint-v1.1-GGUF flint-v1.1-UD-IQ2_XXS.gguf flint
hf_file incoai/Flint-DFlash2-GGUF Flint-DFlash2-Q8_0.gguf flint
echo "[$(date +%H:%M:%S)] ALL DONE"
