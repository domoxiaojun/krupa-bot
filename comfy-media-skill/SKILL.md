---
name: comfy-media
description: >-
  通过同域统一网关为任意 Agent（Pi、Claude Code、Codex、Cursor、OpenCode 等）提供多模型高质量图像生成、图像编辑/重绘、视频生成（含同步音频与无声高画质）、多段尾帧长视频无缝续写与自定义 ComfyUI 工作流能力。模型清单、特性描述与默认参数全部通过实时 `/v1/models`（MCP `comfy_status` / CLI `status`）动态发现，服务端切换或新增任何模型均无需修改本 Skill 或 MCP。内置零依赖 CLI 与标准 MCP stdio Server。当用户要求生成图片、修改/重绘图片、生成视频或长视频续写时使用。
---

# ComfyUI 跨 Agent 多模态生成 Skill（动态模型发现，全方案自适应）

本 Skill 封装了单文件零依赖工具 [scripts/comfy_media.py](./scripts/comfy_media.py)（v2.3.0），直接对接同域 G4 统一网关（`/v1/models`、`/v1/models/{id}`、`/v1/images/generations`、`/v1/images/edits`、`/v1/videos/generations`、`/v1/loras` 与原生 ComfyUI `/prompt` + `/view`）。

### 图视频统一任务

- CLI 的 `t2i` / `i2i` 和 MCP 的 `comfy_generate_image` / `comfy_edit_image` 自动异步提交并等待结果；需要立即返回 ID 时用 `--detach` / `detach=true`。兼容未升级的同步响应。重复在途请求会接管旧任务；确实需要并行排队相同参数才用 force。
- 用 `jobs --media image` 列出图片任务，`watch img_… -o result.png` 下载，`cancel img_…` 取消。MCP 复用 comfy_video_job，list 传 media=image，watch/cancel 按 ID 自动识别。多实例请保留 ID 的点号后缀。
- HTTP：POST /v1/images/generations 或 /v1/images/edits 带 async=true；202 返回 poll_url，GET /v1/images/generations/{id} 查询，DELETE 取消。不传 async 保持同步。网关只恢复已提交最终 prompt 的跟踪和仍在磁盘的结果，不会自动重放丢失的排队任务。
- free_vram 省略时由服务端决定：H3 图与视频允许复用，Wan/LTX 视频默认立即回收。需要用完即释放时指定 true。

### H3 多素材（先按实时能力选模）

- `comfy_edit_image`：`image_path` 为待编辑图，`reference_images` 是至多 15 个额外本地图片路径的数组；`size` 可设 4096x4096。CLI：`i2i source.png "保留构图，参考第二张的配色" --model minimax-h3-image --ref-image style.png`。
- `comfy_generate_video`：FL2VA 不传图即文生；`image_path` 指定首帧，可加 `last_image_path`。CLI：`i2v first.png "镜头缓慢拉远" --last-image last.png --model minimax-h3`。
- Ref2VA：`reference_images`、`reference_videos`、`reference_audios` 为本地路径数组。图片最多 9 张（含 image_path），视频和音频各至多 3 段，各类累计不超过 15 秒，每段 2–15 秒，合计 1–12 个文件。视频使用 24 fps、最高 1080p 的 MP4，仅提取画面，声音另传。CLI：`t2v "参考动作和音乐" --model minimax-h3-ref --ref-image actor.png --ref-video movement.mp4 --ref-audio music.wav`。各 --ref-* 可重复。
- HTTP 对应 JSON：主图 `image_b64`、尾帧 `last_image_b64`、数组 `reference_images_b64` / `reference_videos_b64` / `reference_audios_b64`。multipart 去掉 _b64 后重复相应文件字段。H3 不支持 fast、LoRA 或负向提示词。新增参数复用已有工具，更新客户端后重启 MCP。

## 每个新任务先查实时模型（唯一真源，不硬编码模型表）

1. 生图、编辑、视频、续写或自定义工作流前，先调用一次 MCP `comfy_status({})`（不传 `model_id`），或 CLI `python3 "$SCRIPT" status`；直接调用 HTTP API 用 `GET /v1/models`。**不要凭记忆假设服务端当前装了哪些模型或套餐**；切换实例、热重启或报错后重新查询（同一任务的轮询、下载、取消无需重复查）。
2. 从实时返回的 `model_details`（HTTP 为 `data`）读取每个模型的自描述元数据：
   - **`id` / `aliases` / `description`**：模型 ID、别名与能力定位（如写实/二次元/中文文字/原生指令改图/无审查/带同步音频等，由服务端动态提供，换模型无需更新 Skill 或 MCP）；
   - **`task` & `endpoints`**：过滤 `image_generation` / `video_generation`，改图必须包含 `/v1/images/edits`；
   - **`capabilities`**：检查 `audio`（是否原生带声）、`t2i_to_i2v_chain`（无图时是否自动两段式生首帧→图生视频）、`loras`、`negative_prompt_requires_cfg_gt_1`；
   - **`parameters`**：读取默认分辨率、对齐步长、默认步数/CFG/FPS/时长上限，未显式要求时直接省略让服务端用模型最优默认值；
   - **`comfyui.assets_ready`**：排除 `false`（缺字段为未知，可按需传 `model_id` 详查）。
3. 未指定模型时优先选匹配需求的 `default_for`（`image` / `video`）或按 `description` 选最贴合场景的已就绪模型；`auto` 是服务端默认，不识别提示词风格。无合适模型或指定模型未安装时说明原因并列出当前实时可用备选，不擅自降画质或切套餐。需要 LoRA 或语音音色时，直接传 `comfy_status({"include": ["models", "loras", "voices"]})` 一次拉全，减少往返。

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

# 2) 写实/全能生图（正常版 qwen-image-2.1 BF16；无审查用 qwen-image-2.1-uncensored，支持 3:4 / 9:16 / 16:9 等预设）
python3 "$SCRIPT" t2i "photorealistic cinematic portrait in warm candlelit room, natural skin texture, shallow depth of field, 50mm lens" \
  --model qwen-image-2.1 --size 3:4 -o ./realistic.png
python3 "$SCRIPT" t2i "photorealistic cinematic portrait in warm candlelit room, natural skin texture, shallow depth of field, 50mm lens" \
  --model qwen-image-2.1-uncensored --size 3:4 -o ./realistic_unc.png

# 3) 二次元 / 动漫无审查生图（三件套按需选：anima 自然语言+标签双吃 / wai-illustrious 开箱稳 / noobai-xl 角色与 e621 标签最全）
python3 "$SCRIPT" t2i "1girl, solo, silver hair, moonlit bedroom, warm rim lighting, expressive eyes, detailed anime illustration" \
  --model anima --size 3:4 -o ./anime_anima.png
python3 "$SCRIPT" t2i "1girl, solo, mature face, detailed eyes, moonlit bedroom, soft lighting, anime-realistic shading" \
  --model wai-illustrious --size 3:4 -o ./anime_wai.png
python3 "$SCRIPT" t2i "1girl, solo, mature face, detailed eyes, moonlit bedroom, soft lighting, anime-realistic shading" \
  --model noobai-xl --size 3:4 -o ./anime.png

# 4) 改图 / 蒙版局部重绘（可指定任意图片模型与 --lora）
python3 "$SCRIPT" i2i ./realistic.png "same woman, now wearing a red silk evening gown, warm candlelight" \
  --model qwen-image-2.1 --denoise 0.55 -o ./realistic_v2.png

# 5) 最高画质图生视频（Wan 2.2 14B 满血 FP16；20 步 CFG 3.5；加 --fast 可切 4 步极速预览；二次元/NSFW 可加 --lora-preset anime_nsfw|nsfw|anime）
python3 "$SCRIPT" i2v ./realistic.png "slow cinematic camera push-in, gentle natural hair and fabric movement, warm breathing motion, smooth realistic physics" \
  --model wan2.2-hq --size 480x832 --duration 5 -o ./clip.mp4
python3 "$SCRIPT" i2v ./anime_anima.png "An1meStyl3, smooth cel-shaded anime motion, gentle hair sway and breathing, expressive eyes" \
  --model wan2.2-hq --lora-preset anime_nsfw --size 720x1280 --duration 5 -o ./anime_clip.mp4

# 6) 文生视频（wan2.2-hq 自动执行两段式：先由 Qwen-Image 2.1 / NoobAI-XL 画 ~1MP 首帧，再 Wan 2.2 FP16 生成视频）
python3 "$SCRIPT" t2v "slow dolly shot, warm sunset light moving across a sunlit studio portrait, natural subtle motion" \
  --model wan2.2-hq --style realistic --size 832x480 --duration 5 -o ./t2v.mp4
# 仅在查到可用动漫首帧模型时使用（如 noobai-xl）：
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
python3 "$SCRIPT" t2i "1girl, cinematic lighting" --model noobai-xl --lora my_style.safetensors:0.8 -o ./lora.png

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

同一份脚本加 `mcp` 子命令即启动标准 **MCP stdio Server**（同时兼容 NDJSON 与 `Content-Length` 帧协议，默认紧凑 JSON 输出与 512 KiB 内联图总预算防上下文膨胀），暴露 **9 个精简原生工具**（同时在分发层透明兼容旧 5 工具名 `comfy_list_loras`、`audio_list_voices`、`comfy_list_videos`、`comfy_watch_video`、`comfy_cancel_video`）：
- `comfy_status`（统一预检：默认 `compact=true` 仅返回选模核心字段；支持 `include: ["models","loras","voices","videos"]` 一次并发拉齐模型/LoRA/音色/活跃视频任务；传 `model_id` 时调用 `GET /v1/models/{id}` 详查单模型）
- `comfy_generate_image`（支持 `size`/`width`/`height`/`steps`/`cfg`/`loras`，自动落盘 + 在 512 KiB 预算内内联回传首张预览图）
- `comfy_edit_image`（支持 `mask_path`/`mask_channel`/`denoise`/`loras`，自动落盘 + 预算内联预览图）
- `comfy_generate_video`（支持 `steps`/`cfg`/`fast`/`detach`/`force`/`style`/`first_frame_prompt`/`first_frame_model`/`loras`/`lora_preset`/`video_vae`/`timeout_sec`；自动走 `async` + `response_format=url` 轮询防 CF 524，409 重复提交自动接管；`wan2.2-hq` 无图自动两段式 T2I→I2V，内置 `lora_preset=anime_nsfw|nsfw|anime`）
- `comfy_video_job`（统一图视频任务管理：`action="list"` 默认 `active_only=true, limit=10`；`action="watch"` 断点接管并下载 PNG/MP4；`action="cancel"` 立即中断释放 GPU）
- `comfy_extend_video`（多段尾帧无缝长视频续写，15s–30s+；支持 `resume_dir`/`force`/`width`/`height`/`fps`/`fast`/`style`/`first_frame_model`/`negative_prompt`/`loras`/`timeout_sec`）
- `comfy_run_workflow`（任意自定义 ComfyUI API JSON）
- `audio_tts`（Qwen3-TTS 语音合成：内置音色+情感指令 / 零样本克隆 / 自然语言捏声）
- `audio_stt`（Qwen3-ASR 语音转文字，默认紧凑 `json` 格式，超 16K 字符自动落盘并返回截断摘要；`/v1/audio/translations` 不支持）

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
2. **画幅务必显式匹配 Prompt**：生图 `3:4` 为 `896×1152`（最高单边 `2048` / NoobAI 为 `1536`，超限直接报 `400`，高清 16:9 推荐 `2048×1152` 或 `1536×864`）；视频 `3:4` 在 720p 方案自动走 `768×1024`（`9:16` 为 `720×1280`、`16:9` 为 `1280×720`），在 480p 方案走 `576×768` / `480×832` / `832×480`——切忌写着 `vertical` 却用横屏画布！
3. **写实与二次元分别选对提示词风格（含全自动中文编译机制）**：
   - **网关全自动中文→英文编译**：当发给英文二次元模型（`wai-illustrious` / `anima` / `noobai-xl`）或 `ltx-2.5-uncensored`（以及带二次元/NSFW `lora_preset` 的 `wan2.2-hq`）的提示词包含中文时，网关会自动调用同机常驻 LLM 按目标模型语法忠实编译成英文并在返回 JSON 附带 `revised_prompt`（如需强制跳过可传 `--raw-prompt` / `raw_prompt=true`；**切勿**对英文二次元模型传 `--raw-prompt` 硬塞裸中文，否则会输出乱码崩图）。
   - **严禁擅自对二次元模型加写实摄影核弹词**：调用 `wai-illustrious` / `anima` / `noobai-xl` 时，**不要**擅自往提示词里添加 `photorealistic`、`candid photograph`、`35mm film`、`live action`（除非用户明确要求画三次元真人或 Cosplay）；中文里的“写真/镜头感/光影/自然肤质”应转译为二次元动漫插画构图、景深、轮廓光与细腻赛璐璐/厚涂上色。
   - `qwen-image-2.1` / `qwen-image-2.1-uncensored`：原生中英双语强，可直接传中文自然描述（焦段、光位、材质、景深、中英文文字），无需堆砌 `4K/8K/masterpiece`；原生支持指令改图与 4 步（无审查）/ 8 步（正常）出图。
   - `wai-illustrious`（WAI-NSFW-Illustrious v17，二次元默认首选）：开箱最稳且极难漂移成真人的二次元 SDXL（默认 28 步 `euler_ancestral` CFG 5.5），采用英文 Danbooru 标签。
   - `anima`（Anima Aesthetic v1.1）：2B 动漫 DiT，同时吃英文自然语言描述与 Danbooru 标签（画师前缀 `@artist`，不要强加 `score_*`，默认 30 步 `er_sde` CFG 4.5，默认负向词已轻度屏蔽照片/Cosplay/3D）。
   - `noobai-xl`：采用精准 Danbooru / e621 英文标签组合（如 `1girl, mature female, detailed eyes, lighting, camera angle`），网关会自动补齐质量前缀与精选负向词。NoobAI 只用 `euler`，不要改成 `euler_ancestral`。
4. **推荐先图后视频**（首帧可控、画质上限最高）：先用 `anima` / `wai-illustrious` / `noobai-xl`（或写实用 `qwen-image-2.1-uncensored`）画出满意且经视觉自检通过的 ~1MP 首帧图，再调用 `i2v` / `extend` 用 `wan2.2-hq`（无声 14B FP16，二次元/NSFW 推荐加 `--lora-preset anime_nsfw` 或 `anime`/`nsfw`）或 `ltx-2.5-uncensored`（原生同步音视频，4–8 步）生成 5s–20s 流畅视频（Wan 不加 `--fast` 为满血 20 步最高画质，加 `--fast` 可快速验构图与动作）。
5. **自定义 LoRA**：可在部署 `.env` 中设置 `COMFYUI_EXTRA_LORAS="owner/repo:path/to/lora.safetensors"`，热重启自动拉取到 `ComfyUI/models/loras/`，再通过 `loras` 查询并传给 `--lora`。

---

## 5. 语音合成（TTS）与语音识别（STT）— Qwen3-TTS / Qwen3-ASR

当远端实例开启 `AUDIO_ENABLED=1` 时，同域网关自动暴露 OpenAI 兼容语音接口（支持 `AUDIO_RESIDENCY=ondemand` 按需加载空闲 120s 自动卸载，或 `AUDIO_RESIDENCY=resident` 常驻 GPU 0s 冷启；常驻装不下时会自动降级为 ondemand 并告警）：

- **OpenAI 兼容端点**：
  - `GET  /v1/audio/voices` — 列出 9 个内置 Qwen3-TTS 音色（`Vivian`/`Serena`/`Uncle_Fu`/`Dylan`/`Eric`/`Ryan`/`Aiden`/`Ono_Anna`/`Sohee` + OpenAI 别名）、支持格式与克隆/设计能力
  - `POST /v1/audio/speech` — 语音合成（支持 `qwen3-tts` 内置音色+情感指令、`qwen3-tts-clone` 零样本音色克隆、`qwen3-tts-design` 自然语言捏声；支持 `mp3`/`wav`/`opus`/`aac`/`flac`/`pcm`）
  - `POST /v1/audio/transcriptions` — 语音转文字（`qwen3-asr`，52 语种与 22 中文方言自动识别；注：Qwen3-ASR 专注转写，`/v1/audio/translations` 明确返回 501，如需翻译请转写后交由 `/v1/chat/completions`）
- **MCP 工具**：`audio_tts`、`audio_stt`（音色列表通过 `comfy_status({"include": ["voices"]})` 查询，仍兼容旧工具名 `audio_list_voices`）
- **CLI 示例**：
```bash
python3 "$SCRIPT" voices
python3 "$SCRIPT" tts "你好，欢迎使用 Qwen3 语音服务！" --voice Vivian --format mp3 -o ./hello.mp3
python3 "$SCRIPT" tts "这段声音来自零样本克隆。" --ref-audio ./ref.wav --ref-text "参考音频原文" -o ./clone.mp3
python3 "$SCRIPT" stt ./hello.mp3 --format verbose_json
```
