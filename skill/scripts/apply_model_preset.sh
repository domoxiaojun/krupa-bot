#!/usr/bin/env bash
# Sourced after the workdir .env. Explicit Telegram selections apply to this run.
if [[ -n "${COLAB_BOT_PRESET_HF_REPO:-}" || -n "${COLAB_BOT_PRESET_FILE:-}" || -n "${COLAB_BOT_PRESET_ALIAS:-}" ]]; then
  : "${COLAB_BOT_PRESET_HF_REPO:?missing selected model HF repo}"
  : "${COLAB_BOT_PRESET_FILE:?missing selected model filename}"
  : "${COLAB_BOT_PRESET_ALIAS:?missing selected model alias}"
  export MODEL_SOURCE=hf
  export MODEL_HF_REPO="$COLAB_BOT_PRESET_HF_REPO"
  export MODEL_NAME="$COLAB_BOT_PRESET_FILE"
  export MODEL_ALIAS="$COLAB_BOT_PRESET_ALIAS"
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
if [[ -n "${COLAB_BOT_COMFYUI_H3_PRECISION:-}" ]]; then
  export COMFYUI_H3_PRECISION="$COLAB_BOT_COMFYUI_H3_PRECISION"
fi
if [[ -n "${COLAB_BOT_COMFYUI_PACKS:-}" ]]; then
  export COMFYUI_PACKS="$COLAB_BOT_COMFYUI_PACKS"
fi
if [[ -n "${COLAB_BOT_AUDIO_ENABLED:-}" ]]; then
  export AUDIO_ENABLED="$COLAB_BOT_AUDIO_ENABLED"
fi
if [[ -n "${COLAB_BOT_AUDIO_PACKS:-}" ]]; then
  export AUDIO_PACKS="$COLAB_BOT_AUDIO_PACKS"
fi
if [[ -n "${COLAB_BOT_AUDIO_RESIDENCY:-}" ]]; then
  export AUDIO_RESIDENCY="$COLAB_BOT_AUDIO_RESIDENCY"
fi
if [[ -n "${COLAB_BOT_SINGLE_SLOT_BOOST:-}" ]]; then
  export BASALT_SINGLE_SLOT_BOOST="$COLAB_BOT_SINGLE_SLOT_BOOST"
fi
