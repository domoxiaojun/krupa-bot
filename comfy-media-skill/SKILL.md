---
name: comfy-media
description: >-
  通过同域统一网关为任意 Agent（Pi、Claude Code、Codex、Cursor、OpenCode 等）提供多模型高质量图像生成、图像编辑/重绘、视频生成、多段尾帧长视频无缝续写与自定义 ComfyUI 工作流能力。每个新任务先查实时模型列表。支持方案 C（NoobAI-XL V-Pred）、D（Chroma1-HD 720p）、方案 B 成人无审查满血套件（Chroma1-HD BF16 写实生图 + WAI-NSFW-Illustrious v17 FP16 二次元生图 + Wan 2.2 14B 满血 FP16 视频 + 自定义 LoRA）以及方案 A 官方套件（Krea-2 Turbo BF16 + LTX-2.5 INT8 带音频视频）。内置零依赖 CLI 与标准 MCP stdio Server。当用户要求生成图片、修改/重绘图片、生成视频或长视频续写时使用。
---

# ComfyUI 跨 Agent 多模态生成 Skill（方案 A/B/C/D 与自定义组合）

本 Skill 封装了单文件零依赖工具 [scripts/comfy_media.py](./scripts/comfy_media.py)（v2.2.0），直接对接同域 G4 统一网关（`/v1/models`、`/v1/models/{id}`、`/v1/images/generations`、`/v1/images/edits`、`/v1/videos/generations`、`/v1/loras` 与原生 ComfyUI `/prompt` + `/view`）。

## 每个新任务先查实时模型，再选参数

1. 生图、编辑、视频、续写或自定义工作流前，调用一次 MCP `comfy_status({})`（不传 model_id），或 CLI `python3 "$SCRIPT" status`；直接调用 API 用 `GET /v1/models`。不要沿用上次对话的方案。切换实例、热重启或模型报错后重新查；同一任务的轮询、下载、取消无需查。
2. 在 `model_details`（HTTP 为 `data`）按 `task`、`endpoints`、`capabilities` 过滤，编辑须有 `/v1/images/edits`。排除 `comfyui.assets_ready=false`；缺字段为未知，按需用 `model_id` 详查，仍无法确认时说明，不盲交。无合适模型或指定模型不可用时说明原因、列备选，不擅自换模型、降画质或切套餐。
3. 未指定时优先匹配需求的 `default_for`（image/video），按 `parameters` 选参。`auto` 是服务端默认，不识别提示词风格。Wan HQ 无图时确认 `capabilities.t2i_to_i2v_chain` 和可用首帧模型；需音频先查 audio。仅使用 LoRA 时查询 `comfy_list_loras`；自定义工作流另核对节点和权重。

## 模型能力矩阵（仅作参考，以实时列表为准）

| 模型 ID | 适用方案 / 强项 | 关键参数与特性 |
| :--- | :--- | :--- |
| **`qwen-image-2.1`** | **方案 A · 正常全能生图/原生改图**（BF16 8 步） | 14.2G BF16 + Qwen3-VL-8B INT8，中英文文字排版与原生指令编辑极强，免 HF 授权 |
| **`qwen-image-2.1-uncensored`** | **自定义 · 无审查全能生图/原生改图**（BF16 + 4 步 Turbo LoRA） | 4 步 CFG 1.0 极速出图与原生指令改图，免 HF 授权 |
| **`chroma1-hd`** | **方案 B / D · 无审查写实**（满血 BF16） | 26 步 `euler/beta` CFG 3.5（真实负向提示词生效），自然语言长 Prompt 遵循度极强，支持 `--lora` 与蒙版重绘。方案 D 与 Wan 720p 同开 |
| **`wai-illustrious`** | **方案 B · 无审查二次元 / 动漫写实**（满血 FP16 SDXL） | 28 步 `euler_ancestral` CFG 5.5 + `CLIPSetLastLayer -2`，支持 Danbooru 标签 + 全功能 `LoraLoader`（同时 patch UNet+CLIP），默认 `896x1152` 竖图 |
| **`noobai-xl`** | **方案 C · 露骨二次元**（NoobAI-XL V-Pred 1.0） | Euler、`v_prediction` + ZSNR、CFG 4.5、30 步、CLIP skip -2，默认 `832x1216`。Fair AI 许可，不可售图。视频默认 `720x1280` |
| **`anima-turbo`** | **可选二次元**（Anima Turbo v1.2b，非方案 C 默认） | 8 步 `euler/simple` CFG 1，AuraFlow shift 3，默认 `1024x1280`。不要加 `masterpiece` |
| **`z-image`** | **可选写实**（Z-Image Base BF16，非方案 D 默认） | 30 步 `res_multistep/simple` CFG 4，CLIP 类型 `lumina2`，负面词生效，默认 `1024x1536` |
| **`wan2.2-hq`** | **方案 B/C/D 共用 · 视频**（Wan 2.2 14B 满血 FP16 MoE） | 默认 20 步 CFG 3.5 最高画质（`--fast` 可切 4 步 LightX2V LoRA `cfg=1.0` 极速预览），16fps `4k+1` 帧，内置 `VAEDecodeTiled`；无输入图时网关自动两段式 **T2I(当前可用首帧模型 ~1MP) → 卸载显存 → Wan 2.2 FP16 I2V** |
| **`wan2.2-fp8`** | **方案 B 可选 · 原生 T2V + I2V 双全 FP8_scaled** | 原生支持文生视频与图生视频 + 4 步 LightX2V LoRA |
| **`ltx-2.5-uncensored`** | **自定义 · 无审查音视频同步**（FP8_scaled + Eros10/DMD，免 HF 授权） | 内置无审查 Gemma4-12B 文本编码器，4–8 步极速生成带原生人声/音效视频（最高 20 秒） |
| **`krea2-turbo`** | **可选 · 官方极速写实生图/改图**（BF16 8 步） | 5–6 秒极速出图，适合常规 SFW 摄影/平面设计 |
| **`ltx-2.5`** | **方案 A · 官方音视频同步**（INT8，最高 20 秒 / 481 帧，需 HF） | 同步生成 H.264 视频 + 48kHz 音频，适合常规 SFW 有声短视频 |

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
# 仅在查到可用动漫首帧模型时使用（如方案 B 的 WAI 或方案 C 的 NoobAI）：
python3 "$SCRIPT" t2v "gentle breeze blowing long silver hair on a moonlit balcony, anime cinema motion" \
  --model wan2.2-hq --style anime --size 480x832 --duration 5 -o ./anime_vid.mp4

# 7) 多段尾帧无缝续写长视频（15s / 20s / 30s+；推荐传 --resume-dir 缓存已完成段与在跑 job_id，跨短超时可断点续接）
python3 "$SCRIPT" extend \
  "camera slowly pushes in as the subject looks up toward the warm light" \
  "camera gently orbits right while soft breeze moves hair and silk fabric" \
  "camera pulls back to a medium wide shot under glowing candlelight" \
  --image ./realistic.png --model wan2.2-hq --size 720x1280 --segment-duration 5 \
  --resume-dir ./work_extend -o ./long_15s.mp4

# 8) 异步提交 + 查看在跑任务 + 断点接管下载（适合 720p 满血长视频与短超时 Agent 宿主）
python3 "$SCRIPT" i2v ./realistic.png "slow dolly push-in, gentle breeze" --model wan2.2-hq --detach
python3 "$SCRIPT" jobs
python3 "$SCRIPT" watch vid_xxxxxxxx -o ./clip.mp4

# 9) 挂载服务器上已放置的 LoRA（格式 name.safetensors:strength[:both|high|low]，可重复传多个）
python3 "$SCRIPT" t2i "1girl, cinematic lighting" --model wai-illustrious --lora my_style.safetensors:0.8 -o ./lora.png

# 10) 取消排队中或运行中的异步视频任务（立即向 ComfyUI 发中断释放 GPU）
python3 "$SCRIPT" cancel vid_xxxxxxxx

# 11) 运行任意自定义 ComfyUI API 工作流 JSON
python3 "$SCRIPT" workflow ./my_api_workflow.json --upload __INPUT_IMG__=./ref.png -o ./out/
```

---

视频防重、异步与断点续接（v2.2.0）：
- **防重复排队（HTTP 409 自动接管）**：网关对相同参数的在跑/排队视频任务返回 `409 duplicate_video_job` 与现有 `job_id`/`poll_url`，CLI 默认自动接管观察不再重复入队（需强行重跑传 `--force`）。
- **孤儿任务自动清理**：常规阻塞 `t2v`/`i2v`/`extend` 收到宿主超时的 `SIGTERM`/`SIGINT` 时会自动调 `DELETE /v1/videos/generations/{id}` 释放 GPU（不取消可传 `--no-cancel-on-exit`）；而 `watch`、409 接管与 `--resume-dir` 默认保留远端任务不中断，下次重跑 `--resume-dir` 自动跳过已完成段并接管在跑段。
- **短超时宿主推荐流**：提交 720p 满血视频时优先用 `--detach` + `jobs` + `watch <job_id>`，或多段 `extend --resume-dir <dir>`；轮询固定走轻量 `?response_format=url`，完成后直下二进制 MP4 绕开超大 base64 JSON。
- **尺寸边界与图/视频分离预设**：图片与视频使用独立比例预设表（视频 `3:4` 在 720p 方案为 `768×1024`、480p 方案为 `576×768`，不再误套 `896×1152` 生图大尺寸）；显式传入超限分辨率（如 `3840x2160`）或未知标签（如 `4k`/`2k`）直接返回 `400` 报错，不再静默裁成方图。
- **超时默认**：CLI/MCP 每段默认等待 **3900 秒**（`COMFY_MEDIA_VIDEO_POLL_SEC` / `--timeout`），网关视频阶段默认 **3600 秒**（`COMFYUI_VIDEO_TIMEOUT_SEC`）；重启网关会丢失内存任务记录。

### Wan 2.2 14B FP16（RTX PRO 6000 实测参考耗时）

| 分辨率 × 帧数 | 模式 | 3D 注意力 Token 倍率 | 参考耗时 | 适用场景 |
| :--- | :--- | :---: | :--- | :--- |
| `480×832` / `832×480` · 81 帧（5s @ 16fps） | `--fast`（4 步 CFG 1.0） | 1.0× | ~25–40 秒 | 快速试构图与动作 |
| `480×832` / `832×480` · 81 帧（5s @ 16fps） | 默认满血（20 步 CFG 3.5） | 1.0× | ~2–3 分钟 | 日常高质量 5s 成片 |
| `720×1280` · 81 帧（5s @ 16fps） | `--fast`（4 步 CFG 1.0） | 5.3× | ~1–2 分钟 | 720p 竖屏快速预览 |
| `720×1280` · 81 帧（5s @ 16fps） | 默认满血（20 步 CFG 3.5） | 5.3× | ~8–12 分钟 | 720p 竖屏高画质 5s |
| `768×1280` · 161 帧（6.7s @ 24fps / 10s @ 16fps） | `--fast`（4 步 CFG 1.0） | 23.1× | ~4–5 分钟 | 720p+ 超长单段快速出片 |
| `768×1280` · 161 帧 | 默认满血（20 步 CFG 3.5） | 23.1× | **~45–50 分钟**（~141s/步） | 极限单段；更推荐 `extend` 分段 5s 续写或 `--fast` |

## 3. MCP Server 接入（Pi / Claude Code / Codex / Cursor / Windsurf / Cline 通吃）

同一份脚本加 `mcp` 子命令即启动标准 **MCP stdio Server**（同时兼容 NDJSON 与 `Content-Length` 帧协议），暴露 **10 个原生工具**：
- `comfy_status`（返回 `/health`、模型列表、活跃视频任务及 `/v1/models` 富元数据 `model_details`；传 `model_id` 时调用 `GET /v1/models/{id}` 详查单模型）
- `comfy_list_loras`
- `comfy_generate_image`（支持 `size`/`width`/`height`/`steps`/`cfg`/`loras`，自动落盘 + 内联回传 `image` base64 视觉块）
- `comfy_edit_image`（支持 `mask_path`/`mask_channel`/`denoise`/`loras`，自动落盘 + 内联回传 `image` base64 视觉块）
- `comfy_generate_video`（支持 `steps`/`cfg`/`fast`/`detach`/`force`/`style`/`first_frame_prompt`/`first_frame_model`/`loras`/`video_vae`/`timeout_sec`；自动走 `async` + `response_format=url` 轮询防 CF 524 并输出步数进度，409 重复提交自动接管；`wan2.2-hq` 无图自动两段式 T2I→I2V）
- `comfy_list_videos`（列出当前在跑/排队视频任务与 ComfyUI `/queue` 深度，提交长任务前防重复排队）
- `comfy_watch_video`（按 `job_id` 接管观察已有异步视频任务并在完成后下载 MP4）
- `comfy_cancel_video`（取消排队中或运行中的异步视频任务并立即中断 ComfyUI 释放 GPU）
- `comfy_extend_video`（多段尾帧无缝长视频续写，15s–30s+；支持 `resume_dir`/`force`/`width`/`height`/`fps`/`fast`/`style`/`first_frame_model`/`negative_prompt`/`loras`/`timeout_sec`）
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

1. **按开头的实时选模规则执行**；以下示例只适用于已确认可用的模型。
2. **画幅务必显式匹配 Prompt**：生图 `3:4` 为 `896×1152`（最高单边 `2048` / Anima 与 NoobAI 为 `1536`，超限直接报 `400`，高清 16:9 推荐 `2048×1152` 或 `1536×864`）；视频 `3:4` 在 720p 方案自动走 `768×1024`（`9:16` 为 `720×1280`、`16:9` 为 `1280×720`），在 480p 方案走 `576×768` / `480×832` / `832×480`——切忌写着 `vertical` 却用横屏画布！
3. **写实与二次元分别选对提示词风格**：
   - `chroma1-hd` / `z-image` / `krea2-turbo`：使用完整自然的摄影描述（焦段、光位、材质、景深），无需堆砌 `4K/8K/masterpiece`；注意 `krea2-turbo` 和 `anima-turbo` 在默认 `cfg=1.0` 时负向提示词不生效（仅 `cfg > 1.0` 生效）。
   - `wai-illustrious` / `noobai-xl`：采用精准 Danbooru 英文标签组合（如 `1girl, mature female, detailed eyes, lighting, camera angle`），网关会自动补齐质量前缀与精选负向词。NoobAI 只用 `euler`，不要改成 `euler_ancestral`。
4. **先图后视频永远画质最高**：先用 `chroma1-hd` 或 `wai-illustrious` 画出满意且经视觉自检通过的 ~1MP 首帧图，再调用 `i2v` / `extend` 用 `wan2.2-hq` 生成 5s–20s 流畅动作视频（不加 `--fast` 为满血 20 步最高画质，加 `--fast` 可 25 秒快速验构图与动作）。
5. **自定义 LoRA**：可在部署 `.env` 中设置 `COMFYUI_EXTRA_LORAS="owner/repo:path/to/lora.safetensors"`，热重启自动拉取到 `ComfyUI/models/loras/`，再通过 `loras` 查询并传给 `--lora`。

---

## 5. 语音合成（TTS）与语音识别（STT）— Qwen3-TTS / Qwen3-ASR

当远端实例开启 `AUDIO_ENABLED=1` 时，同域网关自动暴露 OpenAI 兼容语音接口（支持 `AUDIO_RESIDENCY=ondemand` 按需加载空闲 120s 自动卸载，或 `AUDIO_RESIDENCY=resident` 常驻 GPU 0s 冷启；常驻装不下时会自动降级为 ondemand 并告警）：

- **OpenAI 兼容端点**：
  - `GET  /v1/audio/voices` — 列出 9 个内置 Qwen3-TTS 音色（`Vivian`/`Serena`/`Uncle_Fu`/`Dylan`/`Eric`/`Ryan`/`Aiden`/`Ono_Anna`/`Sohee` + OpenAI 别名）、支持格式与克隆/设计能力
  - `POST /v1/audio/speech` — 语音合成（支持 `qwen3-tts` 内置音色+情感指令、`qwen3-tts-clone` 零样本音色克隆、`qwen3-tts-design` 自然语言捏声；支持 `mp3`/`wav`/`opus`/`aac`/`flac`/`pcm`）
  - `POST /v1/audio/transcriptions` — 语音转文字（`qwen3-asr`，52 语种与 22 中文方言自动识别；注：Qwen3-ASR 专注转写，`/v1/audio/translations` 明确返回 501，如需翻译请转写后交由 `/v1/chat/completions`）
- **MCP 工具**：`audio_list_voices`、`audio_tts`、`audio_stt`
- **CLI 示例**：
```bash
python3 "$SCRIPT" voices
python3 "$SCRIPT" tts "你好，欢迎使用 Qwen3 语音服务！" --voice Vivian --format mp3 -o ./hello.mp3
python3 "$SCRIPT" tts "这段声音来自零样本克隆。" --ref-audio ./ref.wav --ref-text "参考音频原文" -o ./clone.mp3
python3 "$SCRIPT" stt ./hello.mp3 --format verbose_json
```
