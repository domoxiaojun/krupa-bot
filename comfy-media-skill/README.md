# comfy-media — 跨 Agent 多模态 Skill & MCP Server（全方案动态模型发现）

每次新任务先调用 `comfy_status({})` 或 CLI `status`，按服务端 `/v1/models` 实时能力选模。详见 [实时选模规则](SKILL.md)。更新脚本后重启 MCP 并刷新工具列表。

零第三方依赖（仅需 Python 3.9+ 标准库；多段视频无缝拼接可选本机 `ffmpeg`）的统一客户端，对接本仓库同域 G4 统一网关现役 8 媒体包（MiniMax H3 生图、FL2VA、Ref2VA；其他生图：`Qwen-Image 2.1` BF16 正常/无审查、`NoobAI-XL V-Pred 1.0` FP16；视频：`Wan 2.2 14B FP16`、`LTX-2.5 Uncensored v1.1 FP8` 带音频）与 `Qwen3-ASR / Qwen3-TTS` 语音服务，同时提供：

1. **标准 Agent Skill**（`SKILL.md` + `scripts/comfy_media.py`）：Pi、Claude Code、Codex、OpenCode 等任意支持 `~/.agents/skills/` 的 Agent 即装即用；
2. **标准 MCP stdio Server**（`comfy_media.py mcp`，**9 个精简工具 + 旧 5 工具名透明兼容**）：Claude Code、Codex、Cursor、Windsurf、Cline、Claude Desktop 等即插即用，含 `comfy_status`（支持 `include`/`compact` 一次拉齐模型/LoRA/音色/活跃视频）、`comfy_generate_image`、`comfy_edit_image`、`comfy_generate_video`、`comfy_video_job`（统一 `list`/`watch`/`cancel`）、`comfy_extend_video`、`comfy_run_workflow`、`audio_tts`、`audio_stt`；默认紧凑 JSON 输出与 512 KiB 内联图总预算防上下文污染；
3. **OpenAI 兼容 HTTP 协议**：服务端 `rag_gateway.py` 直接在同域 `/v1/*` 暴露 `/v1/models`、`/v1/models/{id}`、`/v1/loras`、`/v1/health`、`/v1/images/*`、`/v1/videos/*` 与 `/v1/audio/*`，OpenWebUI / Cherry Studio / LobeChat / OpenAI SDK 零配置直连。

## 两步安装到本机（所有 Agent 共享）

```bash
# 1) 显式安装全局 Skill（以 colab-g4-tgbot 根目录执行）
./sync-skill.sh --install-home

# 离线自检
uv run --no-project python -B comfy-media-skill/scripts/comfy_media.py --self-test

# 2) 写入全局凭据（权限 0600，所有 Agent 自动读取）
mkdir -p ~/.config/comfy-media
cat > ~/.config/comfy-media/.env <<'EOF'
COMFY_API_BASE=https://your-domain.example.com
COMFY_API_KEY=your-basalt-key
COMFY_OUTPUT_DIR=~/comfy_outputs
EOF
chmod 600 ~/.config/comfy-media/.env
```

完整 CLI 命令、MCP 配置片段（Claude Code / Codex / Cursor / Windsurf / Cline）与 OpenAI 协议说明见 [SKILL.md](./SKILL.md)。
