---
name: comfy-media
description: >-
  通过同域统一网关（Krea-2 Turbo BF16 生图/改图 + LTX-2.5 INT8 带音频视频）为任意 Agent（Pi、Claude Code、Codex、Cursor、OpenCode 等）提供图像生成、图像编辑/重绘、文/图生视频与自定义 ComfyUI 工作流执行能力；内置零依赖 CLI 与标准 MCP stdio Server，支持“生成 → 视觉看图自检 → 迭代改图 → 图生视频”完整闭环。当用户要求生成图片、修改/重绘图片、把图片转成视频或直接生成视频时使用。
---

# ComfyUI 跨 Agent 多模态生成 Skill（生图 / 改图 / 视频）

本 Skill 封装了单文件零依赖工具 [scripts/comfy_media.py](./scripts/comfy_media.py)，直接对接方案 A 同域部署的 G4 统一网关（`/v1/images/generations`、`/v1/images/edits`、`/v1/videos/generations` 与原生 ComfyUI `/prompt` + `/view`）：

- **文生图（T2I）**：Krea-2 Turbo BF16（8 步快速出图，支持 `1024x1024` / `1280x768` / `768x1280` 等 16 的倍数分辨率）
- **改图 / 重绘（I2I / Inpaint）**：Krea-2 图生图微调（`denoise=0.4~0.75`）或带蒙版局部重绘（透明 alpha=0 或白色区域重绘；网关自动用 `zlib` 实解 PNG 像素 Alpha 防全不透明 RGBA 蒙版误判）
- **视频 + 同步音频（T2V / I2V）**：LTX-2.5 INT8 两阶段空间超分 + 同步音频 + 内置 `VAEDecodeTiled` 防 OOM；默认走 `async: true` + `GET /v1/videos/generations/{id}` 短轮询彻底免疫 Cloudflare 100s HTTP 524 超时，且网关在 Krea-2 ↔ LTX-2.5 切换时自动发 `/free unload_models=true` 保护 45 GiB 共享显存池
- **视觉自检闭环**：生成或编辑图片后，Agent 应使用视觉读取能力（MCP 直接返回 `image` base64 块；CLI 模式可用 `read` 打开生成的 PNG 文件）亲自检查构图、细节与文字，若与用户意图有偏差则调整 Prompt / `denoise` 自动迭代修复，满意后再交付或衔接 `i2v` 生成视频。

---

## 1. 凭据配置（一次配置，全部 Agent 通用）

工具按以下优先级自动读取连接信息（无需硬编码进脚本或仓库）：

1. 命令行 `--base-url` / `--api-key` / `--env-file`
2. 环境变量：`COMFY_API_BASE`（兼容 `PUBLIC_URL` / `PUBLIC_HOST`）与 `COMFY_API_KEY`（兼容 `BASALT_KEY`）
3. 配置文件：`$COMFY_ENV_FILE` → `./.env` → `~/.config/comfy-media/.env`

建议一次性写入全局私有配置（权限 `0600`）：

```bash
mkdir -p ~/.config/comfy-media
cat > ~/.config/comfy-media/.env <<'EOF'
COMFY_API_BASE=https://your-domain.example.com
COMFY_API_KEY=your-basalt-key
COMFY_OUTPUT_DIR=~/comfy_outputs
EOF
chmod 600 ~/.config/comfy-media/.env
```

---

## 2. CLI 调用速查（适用于所有能运行 Shell 的 Agent）

脚本路径：`~/.agents/skills/comfy-media/scripts/comfy_media.py`（仅需 Python 3.9+ 标准库，零 `pip` 依赖）。

```bash
SCRIPT=~/.agents/skills/comfy-media/scripts/comfy_media.py

# 1) 检查网关与 ComfyUI 状态 + 可用模型列表
python3 "$SCRIPT" status

# 2) 文生图（Krea-2 Turbo BF16）
python3 "$SCRIPT" t2i "cinematic cyberpunk ramen stall in rain at night, neon reflections on wet asphalt, shallow depth of field, 35mm film" \
  --size 1280x768 -o ./ramen.png

# 3) 改图 / 图生图（denoise 越小越保原图，推荐 0.45~0.65）
python3 "$SCRIPT" i2i ./ramen.png "same cyberpunk ramen stall at night, glowing red and cyan Chinese neon sign reading 拉面, steaming bowls on wooden counter" \
  --denoise 0.55 -o ./ramen_v2.png

# 4) 带蒙版局部重绘（透明 alpha=0 或白色像素标记重绘区）
python3 "$SCRIPT" i2i ./ramen.png "glowing Japanese lantern hanging above entrance" \
  --mask ./mask.png --denoise 0.78 -o ./ramen_inpaint.png

# 5) 文生视频 + 同步音频（LTX-2.5 INT8）
python3 "$SCRIPT" t2v "slow dolly-in shot of rain falling onto a steaming neon-lit ramen stall at night, distant city traffic and gentle rain sizzle audio" \
  --width 1280 --height 704 --duration 5 -o ./ramen.mp4

# 6) 图生视频 + 同步音频（直接衔接 Krea-2 刚画好的首帧图）
python3 "$SCRIPT" i2v ./ramen_v2.png "Use the provided start image as the first frame. Gentle camera push-in, steam rises from the ramen bowls, neon signs flicker softly in the rain, ambient rain and street sounds." \
  --strength 0.7 --duration 5 -o ./ramen_i2v.mp4

# 7) 运行任意自定义 ComfyUI API 工作流 JSON
python3 "$SCRIPT" workflow ./my_api_workflow.json --upload __INPUT_IMG__=./ref.png -o ./out/
```

---

## 3. MCP Server 接入（Pi / Claude Code / Codex / Cursor / Windsurf / Cline 通吃）

同一份脚本加 `mcp` 子命令即启动标准 **MCP stdio Server**（同时兼容 NDJSON 与 `Content-Length` 帧协议），暴露 5 个原生工具：
- `comfy_status`
- `comfy_generate_image`（自动落盘 + 直接回传 `image` base64 视觉块）
- `comfy_edit_image`（自动落盘 + 直接回传 `image` base64 视觉块）
- `comfy_generate_video`（支持 T2V / I2V，自动走 `async` 短轮询防 CF 524，落盘 MP4）
- `comfy_run_workflow`（任意自定义 ComfyUI API JSON）

**通用 MCP JSON 配置**（Cursor / Windsurf / Cline / Claude Desktop / 支持 `mcpServers` 的宿主，将 `<HOME>` 替换为实际家目录路径）：

```json
{
  "mcpServers": {
    "comfy-media": {
      "command": "python3",
      "args": ["<HOME>/.agents/skills/comfy-media/scripts/comfy_media.py", "mcp"]
    }
  }
}
```

**Claude Code 一行注册**：

```bash
claude mcp add comfy-media -- python3 ~/.agents/skills/comfy-media/scripts/comfy_media.py mcp
```

**Codex CLI (`~/.codex/config.toml`)**：

```toml
[mcp_servers.comfy-media]
command = "python3"
args = ["<HOME>/.agents/skills/comfy-media/scripts/comfy_media.py", "mcp"]
```

---

## 4. OpenAI 协议直连（OpenWebUI / Cherry Studio / LobeChat / 任意 OpenAI SDK）

网关同域直接暴露标准协议（使用同一把 `BASALT_KEY`，严格 Bearer / x-api-key 鉴权）：
- `POST https://<你的域名>/v1/images/generations`（`model: "krea2-turbo"`）
- `POST https://<你的域名>/v1/images/edits`（支持标准 `multipart/form-data` 或 JSON `image_b64` / `mask_b64`）
- `POST https://<你的域名>/v1/videos/generations`（`model: "ltx-2.5"`，可选 `image_b64` 切 I2V，支持 `"async": true` 返回 `202` + `GET /v1/videos/generations/{id}` 轮询防 CF 524）

---

## 5. Agent 执行最佳实践（给调用本 Skill 的模型）

1. **先扩写英文 Prompt**：用户用中文口语提需求时，先补全主体、构图、光线、镜头语言、材质风格（视频再补充镜头运动与环境音/对白），再调用生成接口。
2. **先看图再交付**：CLI 生成图片后务必调用 `read` 查看本地 PNG；MCP 模式会直接收到内联图片（超 2 MB 原图可设 `COMFY_MCP_MAX_IMAGE_BYTES` 或按路径读取）。检查无明显畸变或违背要求后再向用户汇报路径与结果。
3. **修改图片合理选 `denoise`**：小幅微调/改光影 `0.35–0.50`；换元素/改材质 `0.55–0.70`；局部重绘带蒙版 `0.70–0.85`。
4. **LTX-2.5 图生视频提示词**：以 `"Use the provided start image as the first frame."` 开头，重点写**接下来发生的动作、运镜与声音**，不要重复堆砌首帧里已经存在的静态细节。
5. **显存异常回退**：如高分辨率视频解码提示显存紧张，可降低分辨率（如 `1024x576`）或传入 `--video-vae ltx-2.5-video-vae-conv-bf16.safetensors`（若已下载卷积版 VAE）。
