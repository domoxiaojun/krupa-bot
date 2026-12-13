---
name: comfy-media
description: >-
  通过同域统一网关为任意 Agent（Pi、Claude Code、Codex、Cursor、OpenCode 等）提供多模型高质量图像生成、图像编辑/重绘、视频生成、多段尾帧长视频无缝续写与自定义 ComfyUI 工作流能力。支持方案 C（NoobAI-XL V-Pred）、方案 D（Chroma1-HD 720p）、方案 B 成人无审查满血套件（Chroma1-HD BF16 写实生图 + WAI-NSFW-Illustrious v15 FP16 二次元生图 + Wan 2.2 14B 满血 FP16 视频 + 自定义 LoRA）以及方案 A 官方套件（Krea-2 Turbo BF16 + LTX-2.5 INT8 带音频视频）。内置零依赖 CLI 与标准 MCP stdio Server。当用户要求生成图片、修改/重绘图片、生成视频或长视频续写时使用。
---

# ComfyUI 跨 Agent 多模态生成 Skill（方案 A + 方案 B 成人满血）

本 Skill 封装了单文件零依赖工具 [scripts/comfy_media.py](./scripts/comfy_media.py)（v2.1.0），直接对接同域 G4 统一网关（`/v1/models`、`/v1/models/{id}`、`/v1/images/generations`、`/v1/images/edits`、`/v1/videos/generations`、`/v1/loras` 与原生 ComfyUI `/prompt` + `/view`）。

## 模型能力矩阵（网关自动按已安装套餐暴露并智能选默认）

| 模型 ID | 适用方案 / 强项 | 关键参数与特性 |
| :--- | :--- | :--- |
| **`chroma1-hd`** | **方案 B / D · 无审查写实**（满血 BF16） | 26 步 `euler/beta` CFG 3.5（真实负向提示词生效），自然语言长 Prompt 遵循度极强，支持 `--lora` 与蒙版重绘。方案 D 与 Wan 720p 同开 |
| **`wai-illustrious`** | **方案 B · 无审查二次元 / 动漫写实**（满血 FP16 SDXL） | 28 步 `euler_ancestral` CFG 5.5 + `CLIPSetLastLayer -2`，支持 Danbooru 标签 + 全功能 `LoraLoader`（同时 patch UNet+CLIP），默认 `896x1152` 竖图 |
| **`noobai-xl`** | **方案 C · 露骨二次元**（NoobAI-XL V-Pred 1.0） | Euler、`v_prediction` + ZSNR、CFG 4.5、30 步、CLIP skip -2，默认 `832x1216`。Fair AI 许可，不可售图。视频默认 `720x1280` |
| **`anima-turbo`** | **可选二次元**（Anima Turbo v1.2，非方案 C 默认） | 8 步 `euler/simple` CFG 1，AuraFlow shift 3，默认 `1024x1280`。不要加 `masterpiece` |
| **`z-image`** | **可选写实**（Z-Image Base BF16，非方案 D 默认） | 30 步 `res_multistep/simple` CFG 4，CLIP 类型 `lumina2`，负面词生效，默认 `1024x1536` |
| **`wan2.2-hq`** | **方案 B · 无审查影视级视频**（Wan 2.2 14B 满血 FP16 MoE） | 默认 20 步 CFG 3.5 最高画质（`--fast` 可切 4 步 LightX2V LoRA `cfg=1.0` 极速预览），16fps `4k+1` 帧，内置 `VAEDecodeTiled`；无输入图时网关自动两段式 **T2I(Chroma/Illustrious ~1MP) → 卸载显存 → Wan 2.2 FP16 I2V** |
| **`wan2.2-fp8`** | **方案 B 可选 · 原生 T2V + I2V 双全 FP8_scaled** | 原生支持文生视频与图生视频 + 4 步 LightX2V LoRA |
| **`krea2-turbo`** | **方案 A · 官方极速写实生图/改图**（BF16 8 步） | 5–6 秒极速出图，适合常规 SFW 摄影/平面设计 |
| **`ltx-2.5`** | **方案 A · 官方音视频同步**（INT8，最高 20 秒 / 481 帧） | 同步生成 H.264 视频 + 48kHz 音频，适合常规 SFW 有声短视频 |

---

## 1. 凭据配置（一次配置，全部 Agent 通用）

工具按以下优先级自动读取连接信息（无需硬编码进脚本或仓库）：
1. 命令行 `--base-url` / `--api-key` / `--env-file`
2. 环境变量：`COMFY_API_BASE`（兼容 `PUBLIC_URL` / `PUBLIC_HOST`）与 `COMFY_API_KEY`（兼容 `BASALT_KEY`）
3. 配置文件：`$COMFY_ENV_FILE` → `./.env` → `~/.config/comfy-media/.env`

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

# 1) 检查网关、当前激活方案、实时 /v1/models 富元数据（权重就绪态 / 默认参数 / 量化）与可用 LoRA
python3 "$SCRIPT" status
python3 "$SCRIPT" status --model wan2.2-hq
python3 "$SCRIPT" loras

# 2) 写实生图（方案 B 默认自动用 chroma1-hd 满血 BF16；支持 3:4 / 9:16 / 16:9 等预设）
python3 "$SCRIPT" t2i "photorealistic cinematic portrait in warm candlelit room, natural skin texture, shallow depth of field, 50mm lens" \
  --model chroma1-hd --size 3:4 -o ./realistic.png

# 3) 二次元 / 动漫写实生图（wai-illustrious 满血 FP16，推荐 Danbooru 标签 + 英文描述）
python3 "$SCRIPT" t2i "1girl, solo, mature face, detailed eyes, moonlit bedroom, soft lighting, anime-realistic shading" \
  --model wai-illustrious --size 3:4 -o ./anime.png

# 4) 改图 / 蒙版局部重绘（可指定任意图片模型与 --lora）
python3 "$SCRIPT" i2i ./realistic.png "same woman, now wearing a red silk evening gown, warm candlelight" \
  --model chroma1-hd --denoise 0.55 -o ./realistic_v2.png

# 5) 最高画质图生视频（Wan 2.2 14B 满血 FP16；20 步 CFG 3.5；加 --fast 可切 4 步极速预览）
python3 "$SCRIPT" i2v ./realistic.png "slow cinematic camera push-in, gentle natural hair and fabric movement, warm breathing motion, smooth realistic physics" \
  --model wan2.2-hq --size 480x832 --duration 5 -o ./clip.mp4

# 6) 文生视频（wan2.2-hq 自动执行两段式：先 Chroma/Illustrious 画 ~1MP 首帧，再 Wan 2.2 FP16 生成视频）
python3 "$SCRIPT" t2v "slow dolly shot, warm sunset light moving across a sunlit studio portrait, natural subtle motion" \
  --model wan2.2-hq --style realistic --size 832x480 --duration 5 -o ./t2v.mp4
# 二次元风格自动用 wai-illustrious 画首帧再喂 Wan 2.2：
python3 "$SCRIPT" t2v "gentle breeze blowing long silver hair on a moonlit balcony, anime cinema motion" \
  --model wan2.2-hq --style anime --size 480x832 --duration 5 -o ./anime_vid.mp4

# 7) 多段尾帧无缝续写长视频（15s / 20s / 30s+；自动抽尾帧串接 I2V 并去重复边界帧，需本机有 ffmpeg）
python3 "$SCRIPT" extend \
  "camera slowly pushes in as the subject looks up toward the warm light" \
  "camera gently orbits right while soft breeze moves hair and silk fabric" \
  "camera pulls back to a medium wide shot under glowing candlelight" \
  --image ./realistic.png --model wan2.2-hq --size 480x832 --segment-duration 5 -o ./long_15s.mp4

# 8) 挂载服务器上已放置的 LoRA（格式 name.safetensors:strength[:both|high|low]，可重复传多个）
python3 "$SCRIPT" t2i "1girl, cinematic lighting" --model wai-illustrious --lora my_style.safetensors:0.8 -o ./lora.png

# 9) 运行任意自定义 ComfyUI API 工作流 JSON
python3 "$SCRIPT" workflow ./my_api_workflow.json --upload __INPUT_IMG__=./ref.png -o ./out/
```

---

## 3. MCP Server 接入（Pi / Claude Code / Codex / Cursor / Windsurf / Cline 通吃）

同一份脚本加 `mcp` 子命令即启动标准 **MCP stdio Server**（同时兼容 NDJSON 与 `Content-Length` 帧协议），暴露 **7 个原生工具**：
- `comfy_status`（返回 `/health`、模型列表及 `/v1/models` 富元数据 `model_details`；传 `model_id` 时调用 `GET /v1/models/{id}` 详查单模型）
- `comfy_list_loras`
- `comfy_generate_image`（支持 `size`/`width`/`height`/`steps`/`cfg`/`loras`，自动落盘 + 内联回传 `image` base64 视觉块）
- `comfy_edit_image`（支持 `mask_path`/`mask_channel`/`denoise`/`loras`，自动落盘 + 内联回传 `image` base64 视觉块）
- `comfy_generate_video`（支持 `steps`/`cfg`/`fast`/`style`/`first_frame_prompt`/`first_frame_model`/`loras`/`video_vae`；自动走 `async` 轮询防 CF 524；`wan2.2-hq` 无图自动两段式 T2I→I2V）
- `comfy_extend_video`（多段尾帧无缝长视频续写，15s–30s+；支持 `width`/`height`/`fps`/`fast`/`style`/`first_frame_model`/`negative_prompt`/`loras`）
- `comfy_run_workflow`（任意自定义 ComfyUI API JSON）

**Claude Code 一行注册（全局 user scope）**：
```bash
claude mcp add --scope user comfy-media -- python3 ~/.agents/skills/comfy-media/scripts/comfy_media.py mcp
```

**Codex CLI (`~/.codex/config.toml`)**：
```toml
[mcp_servers.comfy-media]
command = "python3"
args = ["<HOME>/.agents/skills/comfy-media/scripts/comfy_media.py", "mcp"]
```

**通用 MCP JSON（Cursor / Windsurf / Cline / Claude Desktop）**：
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

---

## 4. Agent 最佳实践（如何把画质拉满）

1. **先查 `status` 再选模型**：确认当前服务器运行的是方案 B（`chroma1-hd` / `wai-illustrious` / `wan2.2-hq`）还是方案 A（`krea2-turbo` / `ltx-2.5`），并通过 `model_details` 核对 `comfyui.assets_ready`、`default_for` 与推荐参数（或传 `--model <id>` / `model_id` 查 `/v1/models/{id}` 详情）。
2. **画幅务必显式匹配 Prompt**：竖屏人物务必传 `--size 3:4`（图）或 `--size 480x832` / `--size 576x768`（视频）；横屏传 `--size 16:9` 或 `--size 832x480`——切忌写着 `vertical` 却用横屏画布！
3. **写实与二次元分别选对提示词风格**：
   - `chroma1-hd`：使用完整自然的英文摄影描述（主体、姿势、服装/皮肤质感、光影、镜头焦段、构图），无需堆砌 `masterpiece` 咒语；
   - `wai-illustrious` / `noobai-xl`：采用精准 Danbooru 英文标签组合（如 `1girl, mature female, detailed eyes, lighting, camera angle`），网关会自动补齐质量前缀与精选负向词。NoobAI 只用 `euler`，不要改成 `euler_ancestral`。
4. **先图后视频永远画质最高**：先用 `chroma1-hd` 或 `wai-illustrious` 画出满意且经视觉自检通过的 ~1MP 首帧图，再调用 `i2v` / `extend` 用 `wan2.2-hq` 生成 5s–20s 流畅动作视频（不加 `--fast` 为满血 20 步最高画质，加 `--fast` 可 25 秒快速验构图与动作）。
5. **自定义 LoRA**：可在部署 `.env` 中设置 `COMFYUI_EXTRA_LORAS="owner/repo:path/to/lora.safetensors"`，热重启自动拉取到 `ComfyUI/models/loras/`，再通过 `loras` 查询并传给 `--lora`。
