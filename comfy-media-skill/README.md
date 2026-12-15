# comfy-media — 跨 Agent 多模态 Skill & MCP Server（方案 A/B/C/D 与自定义组合）

每次新任务先调用 `comfy_status({})` 或 CLI `status`，按实时能力选模。方案 C（NoobAI-XL）和 D（Chroma1-HD）也可搭配 Wan HQ。详见 [实时选模规则](SKILL.md)。更新脚本后重启 MCP 并刷新工具列表。

零第三方依赖（仅需 Python 3.9+ 标准库；多段视频无缝拼接可选本机 `ffmpeg`）的统一客户端，对接本仓库同域 G4 统一网关（**方案 B 成人无审查满血套件：Chroma1-HD BF16 + WAI-NSFW-Illustrious v17 FP16 + Wan 2.2 14B FP16/FP8 + 自定义 LoRA**，以及 **方案 A 官方套件：Krea-2 Turbo BF16 + LTX-2.5 INT8 带音频视频**），同时提供：

1. **标准 Agent Skill**（`SKILL.md` + `scripts/comfy_media.py`）：Pi、Claude Code、Codex、OpenCode 等任意支持 `~/.agents/skills/` 的 Agent 即装即用；
2. **标准 MCP stdio Server**（`comfy_media.py mcp`，v2.2.0，10 个原生工具）：Claude Code、Codex、Cursor、Windsurf、Cline、Claude Desktop 等即插即用，含 `comfy_status`（直读 `/v1/models` 富元数据与 `/v1/models/{id}` 单模型详情）、`comfy_list_loras`、`comfy_generate_image`、`comfy_edit_image`、`comfy_generate_video`、`comfy_list_videos`、`comfy_watch_video`、`comfy_cancel_video`、`comfy_extend_video`（多段尾帧无损无缝长视频续写）与 `comfy_run_workflow`；生图/改图自动落盘并内联回传 `image` base64 视觉块，实现“生成 → 视觉看图验收 → 自动改图 → 图生视频 / 续写”闭环；
3. **OpenAI 兼容 HTTP 协议**：服务端 `rag_gateway.py` 直接在同域 `/v1/*` 暴露 `/v1/models`、`/v1/models/{id}`、`/v1/loras`、`/v1/health`、`/v1/images/generations`、`/v1/images/edits`、`/v1/videos/generations`（+ `async: true` 轮询防 Cloudflare 100s 524），OpenWebUI / Cherry Studio / LobeChat / OpenAI SDK 零配置直连。

## 两步安装到本机（所有 Agent 共享）

```bash
# 1) 安装全局 Skill（以本仓库根目录执行）
mkdir -p ~/.agents/skills/comfy-media
cp -r comfy-media-skill/* ~/.agents/skills/comfy-media/
chmod +x ~/.agents/skills/comfy-media/scripts/comfy_media.py

# 离线自检
python3 ~/.agents/skills/comfy-media/scripts/comfy_media.py --self-test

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
