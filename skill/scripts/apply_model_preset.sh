#!/usr/bin/env bash
# Sourced after the workdir .env. Explicit Telegram selections apply to this run.
if [[ -n "${COLAB_BOT_PRESET_HF_REPO:-}" ]]; then
  export MODEL_SOURCE=hf
  export MODEL_HF_REPO="$COLAB_BOT_PRESET_HF_REPO"
  export MODEL_NAME="${COLAB_BOT_PRESET_FILE:?missing selected model filename}"
  export MODEL_ALIAS="${COLAB_BOT_PRESET_ALIAS:?missing selected model alias}"
fi
if [[ -n "${COLAB_BOT_KV_DTYPE:-}" ]]; then
  export BASALT_KV_DTYPE="$COLAB_BOT_KV_DTYPE"
fi
if [[ -n "${COLAB_BOT_RAG_ENABLED:-}" ]]; then
  export LLAMA_RAG_ENABLED="$COLAB_BOT_RAG_ENABLED"
fi
if [[ -n "${COLAB_BOT_COMFYUI_ENABLED:-}" ]]; then
  export COMFYUI_ENABLED="$COLAB_BOT_COMFYUI_ENABLED"
fi
if [[ -n "${COLAB_BOT_COMFYUI_PACKS:-}" ]]; then
  export COMFYUI_PACKS="$COLAB_BOT_COMFYUI_PACKS"
fi
