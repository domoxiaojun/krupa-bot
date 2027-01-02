# colab-g4-tgbot

基于 **Go（纯标准库、零第三方依赖、静态单二进制常驻 ~10 MB 内存）** 与 **Docker Compose** 部署的高性能、低占用 Colab G4 Basalt 运维与交互 Telegram Bot。

完整整合了 `colab-g4-basalt-skill`（**HuggingFace `hf_xet` 并行冷启动 + Basalt `main >= 0a7208ec7` (`v0.11.0+` 含 `qwen4exp;museglimmer` 多架构、PR `#4057` 核融合、单槽宽验证提速、`--kv-pool` 预留底限与 `prebuilt-sm120` 预编译秒启闭环) + 1M 原生上下文 + `--vision 0`/`dynamic` + `llama.cpp` RAG (`Qwen3-Embedding-4B` / `Qwen3-Reranker-4B` 统一 `18060` 入口) + ComfyUI 媒体 + Qwen3-ASR/TTS 语音 + 三模式隧道（CF / 反向 SSH / `both`），明确不启用 `--image-remote-only`**）以及最新 **Telegram Bot API 7.x–10.x** 原生交互与嵌入式 **Web UI / TG Mini App 网关控制台**。

---

## 1. 技术选型与架构

- **为什么选纯 Go 标准库？**
  - 常驻容器内存仅约 **10–15 MB RSS**（对比 Python + Bot 框架通常 80–150 MB），编译为单静态二进制，无任何第三方库漏洞与依赖漂移；
  - 原生 goroutine 调度长轮询 `getUpdates`、进程组子任务（`Setpgid` + `SIGTERM`/`SIGKILL` 一键中断整棵脚本树）以及 `240s` 三层保活定时器。

```mermaid
flowchart LR
    TG["Telegram 客户端 (Bot API 7.x-10.x)"] <-->|Polling 或 Webhook 单端口 18092| BOT["g4bot (Go 静态二进制 ~10MB RSS)"]
    API["运维脚本 / 监控 (/api/v1/status & /healthz)"] -->|同端口 HTTP| BOT
    subgraph Docker["colab-g4-tgbot 容器 (Debian Slim + uv + colab-ext)"]
        BOT --> SCHED["调度器: 三层保活 / 定时启停 / CCU 告警"]
        BOT --> RUN["任务进程组: grab / start / stop / ctl_g4 / bench"]
        BOT -->|健康及模型元数据检查| G4PUB["Named Cloudflare Tunnel (HTTPS)"]
        SCHED & RUN --> SKILL["./skill/ (同步自 colab-g4-basalt-skill)"]
        SKILL --> CLI["google-colab-cli + colab-ext (持久化在 ./data/colab-cli)"]
    end
    CLI <-->|WSS Kernel + TFE /keep-alive/| COLAB["Google Colab G4 (RTX PRO 6000 sm_120)"]
    COLAB -->|Basalt main 1M + dflash2| G4PUB
```

---

## 2. 最新 Telegram Bot API 特性适配清单

| Bot API 特性 | 在本项目的落地场景 | 降级兼容保障 |
| :--- | :--- | :--- |
| **可编辑任务进度**（`editMessageText`） | 部署、停机、冒烟和基准测试在同一消息里更新阶段与结果 | 卡片上的取消按钮只作用于该次任务 |
| **`InlineKeyboardButton.style`**（`primary` / `success` / `danger`） | 主控台与 6 大视图语义配色：绿色启动/抢卡、蓝色导航/热重启、红色停机/终止 | 服务端返回不支持 `style` 时自动剥离后重试 |
| **`CopyTextButton` (`copy_text`)**（Bot API 7.11+） | 主控面板一键本地复制 `OpenAI URL`、`Anthropic URL`、`模型别名`，无需回调延迟 | 严格限制 1–256 字符；不支持时自动剔除并保留其余按钮 |
| **可折叠富文本 `<blockquote expandable>`**（Bot API 7.3+ / 10.4+） | 日志查看器（`Basalt`/`Tunnel`/`Boot`/`保活`）、多账号原始配额 | 按 UTF-16 code units 二分精确裁剪后再 `Escape` 闭合标签，严格 `<= 4096` |
| **单卡片 SPA 仪表盘 + `link_preview_options`** | 6 个子视图（总览 / 账号 / 模型 / 日志 / 保活 / 压测）在单张消息原地切换，默认关闭链接预览 | — |
| **`setMessageReaction` & `setMyCommands`** | 收到指令即贴 `⚡` 反应（完成变 `✅`，失败变 `❌`）；启动自动注册 `/` 快捷命令菜单 | 静默忽略反应失败，不影响主流程 |

---

## 3. 目录结构

```text
colab-g4-tgbot/
├── cmd/g4bot/
│   ├── main.go                   # 入口、信号优雅退出、HTTP 多路复用与 /healthz 探针
│   ├── gateway_wiring.go         # 多实例网关路由零读盘解析与主密钥匹配
│   └── tunnel_receiver.go        # 可选容器内置反向 SSH 接收端守护
├── internal/
│   ├── config/                   # 静态配置、模型/Pack 单一真源、bot_state.json 原子落盘
│   ├── tgapi/                    # Bot API 客户端、非阻塞 StreamUpdater、HTML UTF-16 安全渲染
│   ├── colab/                    # 进程组任务管理、泛型 singleflight 探测、脱敏、保活、OAuth2
│   ├── gateway/                  # 多 Key 计量反代(/v1/*)、小时预聚合 Store、嵌入式 Web UI/Mini App(/panel/)
│   ├── scheduler/                # 三层保活协程、20h 自动重抢、每日定时启停、CCU 低水位告警
│   └── bot/                      # 白名单鉴权、模块化 4 层交互卡片(cards*.go)、命令与回调路由
├── skill/                        # 唯一真相源（SSOT）内置 G4 部署/运维 Skill（外部镜像软链至此）
├── comfy-media-skill/            # 跨 Agent 通用多模态 Skill + 零依赖 MCP stdio Server（9 工具 + 5 旧名兼容）
├── deploy/                       # Nginx/OpenResty 反代模板（含 keepalive upstream）与 SSH 接收端脚本
├── tests/                        # Go/Python/Shell 集成测试与历史故障离线 Evals (EVAL-01..08)
├── Dockerfile                    # BuildKit 分层缓存多阶段构建（Go 静态编译 + Debian + uv + colab-ext）
├── docker-compose.yml            # 通用单容器部署编排
├── compose.1panel.yml            # 1Panel 一体化部署编排（内置 SSH 接收端 + 1g 内存上限）
├── compose.tunnel.yml            # 通用 Compose 反向 SSH 隧道叠加编排
├── sync-skill.sh                 # 单向 SSOT 同步与 --check 校验脚本
├── .env.example                  # 环境变量模板（零真实密钥）
└── .gitignore / .dockerignore
```

---

## 4. 三步 Docker Compose 部署

### 第 1 步：准备唯一 `.env` 与 Tunnel Token

只需维护项目根目录这 **1 份** `.env`（无需在 `data/workdir/` 下再建第二个 `.env`）：

```bash
cd colab-g4-tgbot
cp .env.example .env
chmod 600 .env
# 编辑 .env，填入 TG_BOT_TOKEN、TG_ALLOWED_USERS、PUBLIC_HOST、BASALT_KEY（仅这 4 项必填）

mkdir -p data/workdir data/colab-cli
# 将你的 Cloudflare Named Tunnel Token 放入 workdir：
cp /path/to/cf-tunnel.token data/workdir/cf-tunnel.token
chmod 600 data/workdir/cf-tunnel.token
```

### 第 2 步：构建并启动容器

```bash
# 如修改过上级 Skill，可先同步最新脚本：
./sync-skill.sh

docker compose up -d --build
docker compose logs -f g4bot
```

### 第 3 步：在 Telegram 内完成首次无头 Google 账号授权

1. 给你的 Bot 发送 `/start` 或 `/panel` 呼出主控卡片；
2. 在私聊中点击 `💳 账号` → `🔑 续签 acc1`（或发送 `/login acc1`）；
3. 点开返回的 Google 授权链接完成同意，复制页面显示的 `code` 直接回复发送给 Bot，凭据会持久化保存在 `./data/colab-cli/`，容器重建不丢失；
4. 发送 `/login acc3` 或 `/login team_gpu` 添加更多账号。授权成功后，别名自动加入共享账号池，持久化于 `data/workdir/login-accounts.txt`，无需重启。`COLAB_KEEPALIVE_PEERS="acc1 acc2 acc3"` 可预设账号，列表按顺序去重。
5. 在 `.env` 中将 `TG_ALLOWED_USERS` 设为多个管理员的 Telegram 数字用户 ID，例如 `123456789,987654321`。重启 Bot 后，每位管理员都可管理共享账号池，并在各自选择的实例上操作。不同管理员可以同时授权不同账号，同一个账号同一时间仅接受一份授权。私聊中 `/cancel` 优先取消自己的待办授权。

---

## 5. 独立实例与常用命令

私聊 Bot 选中目标实例，进入 `/settings` 或「🔗 API 与维护」→「☁️ Colab 项目 ID」。回复 Google Cloud 项目 ID（不是编号或密钥），Bot 用绑定账号只读查询标准 G4 资格；验证通过才保存并切换本实例至公开 API。可重新验证或二次确认清除，清除后恢复自动选择。正在执行任务或有分配请求待核对时不可修改。

在 Telegram 实例列表点「新建实例」，依次选账号、模型、SSH 或 CF 入口，再确认保存。实例总览采用 4 层控制面板结构，可直接进入「🎛 模型方案」（含 LLM / ComfyUI / RAG 三个 L4 子页）、「⏰ 值班计划」、「🔌 连接运维」与「📊 硬件 / 日志 / 压测」视图。值班页支持点选启停时刻、开关值班和自动重抢，并修改保活周期及 CCU 预警阈值。修改时段后可在同一页开启值班。账号池支持点按搜索、登录、自定义别名和编辑备注。需要自由输入时，直接回复对应设置提示。

`/instances` 打开实例列表。每个实例独占账号、Colab 会话、模型预设、入口、任务锁、保活和定时配置。升级时已有工作目录的服务显示为 `main`，沿用已保存的活动账号与会话。新安装可以从空列表创建第一个实例。各管理员单独选择操作目标，按钮始终指向创建卡片的实例。

```text
/instance add alpha acc1 unbound-mxfp8 ssh:18095
/instance add Beta-1 acc2 official-mxfp8 ssh:18096
/use Beta-1
/deploy
/instance rename Beta-1 beta
/instance rm beta
```

`add` 保存配置并选中实例，`/deploy` 才开始申请 GPU。实例名支持 1–12 位大小写字母、数字、下划线和连字符（以字母开头，`main` 不区分大小写保留），实例间按不区分大小写唯一。实例卡片上的「✏️ 重命名」「🗑 删除」仅对非 `main` 实例显示；重命名/删除要求实例空闲且未持有 G4 会话，删除前会二次确认。账号须先登记，输入 `/instance add` 可查看可选模型 ID。已迁移的账号直接用 `/use main` 管理。SSH 实例复用部署主机配置的 SSH 目标与密钥，每个实例使用独立反向端口；VPS 的转发权限需允许对应端口，Bot 须能访问该端口。使用 Cloudflare 时入口写成 `cf:beta.example.com`，为该域名配置独立的 Named Tunnel，将它的 token 存为 `data/workdir/instances/beta/cf-tunnel.token`。新实例的服务 API 密钥保存在权限为 0600 的 `instance.json` 中。

- `/use <实例名>` 选择当前实例。新增实例初始处于待部署状态，每个实例可单独启动、热重启、压测、定时或停机。
- `/race`（或在实例控制台点击「🏁 多号竞速抢 G4」）：让所有空闲且认证正常的实例并发排队抢 1 台 G4（也支持 `/race 实例1 实例2` 指定子集）；任意实例率先抢占成功后，协调器自动向其余参赛实例写入 `cancel_release` 并触发防孤儿双复查安全停止（极端毫秒同时出机也会立即释放第二台），翻倍中签率且杜绝双开空烧 CU。
- `/panel` 或 `/status` 查看当前实例；`/hw` 查看硬件，`/accounts` 查看全局账号池，筛选已绑定、未绑定或待登录账号；`/accounts 关键词` 按别名、邮箱或备注搜索，`/login <别名>` 管理共享登录。
- `/bench` 完成后直接展示功能检查结果、冷/热首字延迟和并发吞吐。完整 JSON 位于该实例的 `logs/bench_quick.json`。`/smoke` 展示逐项 HTTP 检查，`/logs` 展示近期诊断事件。
- `/restart`：不断隧道热重启 Basalt（切换模型预设后使用）
- `/stop`：打开停机释放二次确认卡
- 受管 G4 申请使用[异步分配与同请求对账](skill/SKILL.md#3-实例抢占与部署)。`COLAB_ALLOC_BACKEND=auto`，可指定已启用 Colab API 的 `COLAB_ALLOC_PROJECT`。卡片区分创建请求与查询轮次，展示本实例/账号最近 24h 登记数和提交数。私聊手动排队可跨重启恢复；明确取消、过期或已抢到卡后不重放。未知归属的实例不会自动接管或释放。
- `/logs [task|basalt|rag|video|comfyui|audio|tunnel|boot|keepalive|all]`：打开可折叠日志卡片（`task` 查看当前/最近抢卡与部署任务流，任务输出持续落盘至 `logs/task_*.log`，支持查看最近 50/200/300 行，失败卡片优先提取具体原因如 `[boot_g4] FATAL` / `HTTP 503 while allocating` 而非通用收尾行；`video` 查看异步视频任务生命周期/进度/心跳/错误；`all` 一次汇总关键日志）。日志结果短时缓存 8s，切页秒开；「🔄 刷新」后台强制刷新。
- 实例总览和模型页显示 `/health` 返回的实时上下文窗口。API 单次最高输出受该窗口扣除输入与引擎预留后的余额约束；客户端可在请求中指定更小的输出预算。
- 账号卡片展示 CCU 余额、已知消耗速率及预计可用时长。只有硬件用量展示百分比。
- `/login <acc>`：无头 OAuth2 账号授权 / 续签
- `/hf`：交互式登录/管理 HuggingFace Token（支持 `/hf login`、`/hf check`、`/hf logout`，仅私聊收密并自动撤回明文消息，用于私有/自定义 HF 仓库或加速下载；现役全部内置 LLM 与 ComfyUI/Audio 模型权重均公开免 HF 授权；`0600` 持久化至 `data/workdir/hf.token` 全实例即时生效）
- `/schedule 08:50 02:00`：配置并开启每日定时值班启停（`TZ` 默认 `Asia/Singapore`）
- `/cancel`：取消当前登录流程或终止正在运行的重任务进程组

---

### MiniMax H3：TG「模型与方案」→「H3 图 + 视频」

整套按钮选 Muse Glimmer 原版 NVFP4、NVFP4 KV、RAG 关及 `h3_image,h3_video`，保留已存 H3 精度和语音开关。媒体页的同名套餐只换媒体。可在「生图与视频 / 精度」切换模型及精度，保存后点「应用配置」热重启。置顶保存在当前实例：点顶部恢复，底部替换或取消。置顶仅保存模型、KV、单槽、RAG、媒体、精度和语音选择，不复制账号、凭据或会话。

| COMFYUI_H3_PRECISION | 生图 / 视频 / 共享编码器 / 视频 VAE | H3 图 + FL2VA 磁盘 |
|---|---|---:|
| quality（默认） | bf16:bf16:int8:fp16 | 106.71 GiB |
| max | bf16:bf16:bf16:fp16 | 129.41 GiB |
| balanced | int8:fp8:int8:fp16 | 70.84 GiB |
| compact | nvfp4:w6a8:nvfp4:int8 | 45.44 GiB |

也可填写四段自定义值。各段可选：图 bf16/int8/nvfp4/w4a8；视频 bf16/fp8/int8/w6a8；编码 bf16/int8/nvfp4；视频 VAE fp16/int8。图像 VAE 固定 FP16，音频 VAE 固定 FP32。低精度可能改变细节，不自动改步数或分辨率。

- `h3_image` → `minimax-h3-image`：6 步，默认 2048²，可指定 4096²。支持 1–16 图编辑，不支持蒙版、负面提示或 LoRA。
- `h3_video` → `minimax-h3`：FL2VA 零图文生、一图首帧、两图首尾帧。`h3_ref` → `minimax-h3-ref`：多素材参考，不锁定首尾帧。两种视频包互斥；共同使用 24 fps、4–15 秒、17k+5 帧、默认 1344×768 和 20 步。参考输入见 [客户端接口](comfy-media-skill/SKILL.md)。
- 磁盘按 `skill/scripts/model_catalog.json` 中的文件字节数、目标路径去重后除以 2³⁰，语音和自定义权重为估算。约 185 GiB 可用盘另留 10 GiB，启动以实时缺失文件和可用空间为准。共卡预留采用大模型档（无 RAG 52 GiB、开 RAG 42 GiB），不是实测峰值。换精度不主动删历史文件，空间紧张时按现有清理策略回收。
- ComfyUI 默认固定在已验证 H3 的 `756a14f`，自定义 `COMFYUI_REF` 可覆盖，`HEAD` 才跟随上游。公开下载不等于可在任意地区提供 API。使用前核对 [视频许可](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) 和 [图片许可](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE)：美、英、欧盟、韩国不在社区授权范围，向第三方托管 H3-Image 需事先书面授权。

## 5.5 方案 A（官方）与方案 B（成人无审查画质满血）+ 跨 Agent Skill & MCP

单张 Colab G4（95.6 GiB RTX PRO 6000）支持在 TG Bot「🎛 模型方案」一键在 **9 套预设组合**（MiniMax H3、纯推理正常/无审查、方案 A 正常全套、无审查全能带声 `adult_omni`、无审查双图 `omni_img`、方案 B 成人满血 `adult`、方案 C 二次元 `anime` 720p、方案 D 写实 `photo` 720p）间在线热重启切换，无需重抢机器、无需额外域名：

1. **🔥 方案 B · 成人全套（无审查对话 + 满血写实 / 二次元 / 视频，免 HF 授权）**
   - `qwen4`（`CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-Basalt` 无审查 NVFP4 + `Q8_0` RAM PLE 44.6G + `nvfp4` KV，显存占用与 34.4G 相同，100% 10,240 专家常驻 GPU + 1.5M+ 上下文）让步至 `vram-reserve-mib: 43008`（42 GiB 保底）+ `max-running 2` + `RAG 关`（可按需手动重开）；
   - 支持 LoRA 的生图模型有 3 款（`qwen-image-2.1-uncensored`、`qwen-image-2.1`、`noobai-xl`），均原生支持 LoRA 叠加（`COMFYUI_EXTRA_LORAS` + `GET /v1/loras`）：
     - **`qwen-image-2.1-uncensored`**（`qwen_image_unc`，BF16 + 4 步 Turbo LoRA）：无审查全能生图 + 原生指令改图 + 中英文排版，支持模型 LoRA；
     - **`qwen-image-2.1`**（`qwen_image`，BF16，8 步）：正常版全能生图 + 原生改图 + 文字渲染，支持模型 LoRA；
     - **`noobai-xl`**（`noobai`，NoobAI-XL V-Pred 1.0 FP16）：二次元顶配，Euler + v-prediction + ZSNR，支持全功能 UNet+CLIP `LoraLoader`（Fair AI 非商用协议）；
     - **`wan2.2-hq`**（`wan22_hq`）：`Wan 2.2 14B MoE` 满血 FP16 High/Low 双专家 I2V（默认 20 步 CFG 3.5 满血画质，`fast=true` 切 4 步 LightX2V 极速；无输入图时网关自动两段式 `Qwen/NoobAI 1MP 首帧 → 卸载显存 → Wan 2.2 FP16 I2V`）；
     - **`ltx-2.5-uncensored`**（`ltx25_unc`）：LTX-2.5 22B v1.1 FP8 音视频同步（最高 20 秒 / 481 帧，4–8 步 DMD 极速，公开免 HF 授权）；
     - 支持通过 `COMFYUI_EXTRA_LORAS="owner/repo:path/to/lora.safetensors"` 预拉取自定义社区 LoRA，以及 `GET /v1/loras` 动态发现。
2. **方案 C · 二次元**（`COMFYUI_PACKS=anime`，免 HF）
   - 生图 `noobai-xl`：`Laxhar/noobai-XL-Vpred-1.0`，Euler、v-prediction、ZSNR、30 步、CFG 4.5、CLIP skip -2，默认 `832x1216`。许可证是 Fair AI Public License 1.0-SD：不要出售生成图，也不要做付费生图。
   - 视频与方案 B 共用 `wan2.2-hq`。默认画布 `720x1280`。RAG 关时显存预留升到 `53248` MiB（52 GiB），`max-running 1`。
3. **方案 D · 写实 720p**（`COMFYUI_PACKS=photo`，免 HF）
   - 生图 `qwen-image-2.1-uncensored`：无审查 Qwen-Image 2.1 Omni BF16，单图配 `wan2.2-hq` 触发 720p。
   - 视频同样是 `wan2.2-hq` / `720x1280`，配额与方案 C 相同。
4. **🏛 方案 A · 正常全套**
   - `Swift` 正常 NVFP4 (34.4G) + `nvfp4` KV + `vram-reserve-mib: 28672`（100% 10,240 专家 + 4M KV 池）+ 精简 Q6_K RAG 常驻 + ComfyUI（`qwen-image-2.1` BF16 + `ltx-2.5-uncensored` FP8 音视频同步，免 HF 授权）。
5. **🔓 纯推理 · 无审查 / 🏛 纯推理 · 官方 / 🛡️ 逆向安全 / 💎 Muse Glimmer 1.5**
   - 8 套内置 LLM 预设均公开免 HF 授权：Swift 正常（MXFP8 61.9G / NVFP4 34.4G）、Swift-Heretic 无审查（MXFP8 61.9G / NVFP4+Q8PLE 44.6G）、**Swift-Heretic Dual-Cyber v4 逆向安全**（MXFP8 61.9G / NVFP4+Q8PLE 44.7G，融合 Cyber-Frost-35B + rezraf v3，专为反编译/红蓝队优化）、**Meta Muse Glimmer 1.5 30B 稠密**（原版 / Unbound 无审查 NVFP4 仅 19.3G，~20G 显存支持共卡，DeepSWE 74.1% + 1M 上下文 + 自动 `--vision dynamic`）。
   - **🚀 单槽提速 & 预编译秒启**：支持在「🧠 对话模型与 KV」一键开关 `BASALT_SINGLE_SLOT_BOOST=1`（`max-running=1`，自动为 Qwen4 下发 `--spec 32`、为 Muse Glimmer 下发 `--spec 16` 解锁 32/64x 宽验证），并默认启用 `BASALT_PREBUILT=auto` 自动拉取 `prebuilt-sm120` 预编译包秒启（可由 `.github/workflows/build-prebuilt.yml` 或 `ctl_g4.sh export-prebuilt --publish` 刷新）。
- **显存与安全硬隔离**：Wan/LTX 视频默认立即卸载；H3 图视频尽量保留共享编码器的缓存，空闲显存不足 5 GiB 或统计失败时主动释放，`COMFYUI_REUSE_H3=0` 关闭复用。图片和保温的 H3 视频空闲 **300 秒**（`COMFYUI_IDLE_UNLOAD_SEC=300`）自动卸载回主机内存，并内置视频停滞看门狗（300s）与僵尸软重启自愈及 `ComfyUI/output/` 4 GiB LRU 清理；Web UI（`/` 与 `/ws`）强制 `/_comfy_auth/login` Cookie + 同源 `Origin` 防 CSRF，默认复用 `BASALT_KEY`。
- **同域 OpenAI 兼容媒体接口**（严格 `Bearer` / `x-api-key` 鉴权，自动合并当前方案模型至 `/v1/models`）：
  - `POST https://<域名>/v1/images/generations`（`model`: `auto` / `qwen-image-2.1-uncensored` / `qwen-image-2.1` / `noobai-xl` / `minimax-h3-image` / 语义别名 `realistic` / `anime`，支持 `loras`、`size` 比例预设）
  - 生图、改图、视频均支持 `async=true`；按 202 的 `poll_url` 查询或 DELETE 取消。相同在途任务返回 409 与已有 ID，`force=true` 可强制提交。多实例 ID 后缀用于绑定原机，须原样保存；同一 G4 仅网关重启时可恢复最终 prompt 的跟踪，不自动重跑未提交任务。
  - `POST https://<域名>/v1/images/edits`（支持 `multipart/form-data` 与 JSON `image_b64`，透明 Alpha / 灰度蒙版自动识别）
  - `POST https://<域名>/v1/videos/generations`（`model`: `auto` / `wan2.2-hq` / `ltx-2.5-uncensored` / `minimax-h3` / `minimax-h3-ref`，按模型支持 `fast`、`style`、`loras`、`async: true` 轮询防 Cloudflare 100s 524）
  - `GET https://<域名>/v1/models`、`GET https://<域名>/v1/models/{id}`（全模式自动补全真实上下文/量化/显存/默认参数与 ComfyUI/Audio 权重就绪状态）、`GET https://<域名>/v1/loras`、`GET https://<域名>/v1/health`
- **跨全 Agent 通用 Skill + MCP Server**（见 [comfy-media-skill/](./comfy-media-skill/)）：
  - 单文件零依赖脚本 `comfy-media-skill/scripts/comfy_media.py`，既是 CLI 又是标准 **MCP stdio Server**（**9 个精简工具**：`comfy_status`、`comfy_generate_image`、`comfy_edit_image`、`comfy_generate_video`、`comfy_extend_video`、`comfy_video_job`、`comfy_run_workflow`、`audio_tts`、`audio_stt`，同时透明兼容旧 5 工具名 `comfy_list_loras`/`audio_list_voices`/`comfy_list_videos`/`comfy_watch_video`/`comfy_cancel_video`；默认紧凑 JSON 输出与 512 KiB 内联图总预算防上下文污染；每个新任务先调用 `comfy_status({})` 动态选模）。
  - 安装全局 Skill 到本机（Pi / Claude Code / Codex / OpenCode 自动发现）：
    ```bash
    mkdir -p ~/.agents/skills/comfy-media
    cp -r comfy-media-skill/* ~/.agents/skills/comfy-media/
    chmod +x ~/.agents/skills/comfy-media/scripts/comfy_media.py
    ```
  - 写入一次全局凭据（`~/.config/comfy-media/.env`，权限 `0600`），随后即可在 **Claude Code**（`claude mcp add --scope user comfy-media -- python3 ~/.agents/skills/comfy-media/scripts/comfy_media.py mcp`）、**Codex**、**Cursor / Windsurf / Cline**、**Pi** 及 **OpenWebUI / Cherry Studio** 统一调用。详细配置模板见 [comfy-media-skill/SKILL.md](./comfy-media-skill/SKILL.md)。

---

## 6. 双模式切换与单端口复用（Polling | Webhook + API）

Bot 的所有 HTTP 路由均在同一端口（默认 `18092`，绑定到宿主机 `127.0.0.1:18092`）多路复用：

| 路径 | 认证方式 | 用途 |
| :--- | :--- | :--- |
| `GET /healthz` | 无 | 容器存活检查、当前模式 (`polling`/`webhook`)、保活摘要 |
| `GET /api/v1/status` | `Authorization: Bearer <BOT_API_KEY>`（未设置时返回 503） | 用 `?instance=beta` 查询指定实例的账号、算力与压测快照；加 `refresh=1` 强制重采 |
| `POST /telegram/webhook` | `X-Telegram-Bot-Api-Secret-Token` + `update_id` 去重 | 仅在 `TG_MODE=webhook` 时挂载接收 Telegram 推送 |
| `GET /panel/` & `/panel/api/*` | Telegram Mini App (`initData` HMAC + `TG_ALLOWED_USERS`) 或 Web 登录 (`PANEL_ADMIN_KEY` / `BOT_API_KEY`) | **G4 Studio 旗舰指挥台**（Web UI + TG Mini App，预压缩 Gzip + ETag、暗/亮双主题、⌘K 快捷命令）：实时 SSE 请求脉搏、P50/P95 延迟与 KV Cache 命中率、集群 GPU/路由健康态势、虚拟 Key 限流配额与一键轮换、全客户端一键接入向导（cURL/OpenAI/Claude Code/Codex/OpenWebUI/MCP）、在线流式测速台 Playground 与 CSV/JSON 导出及审计日志 |
| `ANY /v1/*` | 虚拟 Key (`sk-g4-...`) 或原有主密钥 (`BASALT_KEY`) | **多实例自适应路由反代**：有界请求元数据扫描、RPM/并发/日 Token 配额保护、最少并发 + EWMA 延迟智能调度、断路器与同权重故障切换（仅可重放、尚未输出的请求）、`X-G4-Instance` / `X-G4-Request-Id` / `Server-Timing` 全链路观测头。虚拟 Key 默认绑定**全部实例**（支持 `X-G4-Instance: <实例名>` 显式指定），主密钥同样优先自动择优连通实例 |

### 模型路由与旧客户端迁移

- 需要跟随 Telegram 部署时，把客户端的固定模型名改成 `auto`。多实例时按授权范围、可达性、熔断和负载选择；要始终跟随某台实例，使用仅绑定该实例的 Key，或传 `X-G4-Instance: domomidoo`。固定实例不绕过模型校验，也不切到别的实例。
- `qwen4` / `muse-glimmer` 只匹配相应家族。精确指定权重时用 `GET /v1/models` 中的 `presets`（如 `qwen4-official-mxfp8`、`muse-glimmer-unbound-nvfp4`）。同一请求重试不跨权重，即使使用 auto。已注册但离线返回 503，未知 404，权限不足 403，对话缺少、重复或非法模型名 400。虚拟 Key 白名单同时限制入口名称和实际目标，例：`auto,muse-glimmer`。只允许 auto 不会授权所有权重。
- Go 网关合并已授权的在线模型并按 ID 去重；权重不同的同一家族只汇总可选预设，不承诺单一实例的上下文和能力。`GET /v1/models/{id}` 可查看精确预设。实例列表与 TG 共享探测快照，正常有效期 15 秒，切换或失败会失效；实例侧复核本地身份，部署变化时拒绝旧目标。
- 对话入口覆盖 Chat Completions、Completions、Responses、Messages 和 Messages count_tokens。传稳定的 `X-G4-Session-ID`（也识别 X-Session-ID、Session-ID 或 JSON prompt_cache_key）可在同一个 Key 和模型选择下优先复用健康副本。只保存摘要和目标，最多 4096 项，空闲 30 分钟过期。未提供标识时不做会话绑定。
- 响应头 `X-G4-Requested-Model`、`X-G4-Resolved-Model`、`X-G4-Served-Model`、`X-G4-Model-Preset` 分别对应请求、已选目标、实例确认和权重（可识别时）。Web 日志可查命中实例、会话复用和故障切换。超过 2 MiB 的 JSON 会暂存到匿名临时文件，完整检查顶层字段后再转发，最大 512 MiB。大流式 Chat 请求如受日 Token 配额限制，请显式传 `stream_options.include_usage=true`。
- 权重预设唯一来源为 `skill/scripts/model_catalog.json` 的 chat 区，Go 嵌入和实例 Python 共用。升级时须同步更新实例网关和这份清单；不需重新下载模型。

### 切换方式
- **默认 Polling 模式**（零域名零配置）：`TG_MODE=polling`，启动时会自动 `deleteWebhook`。
- **切换为 Webhook 模式**（配合 Cloudflare Tunnel / Caddy / Nginx 反代到 `127.0.0.1:18092`）：
  ```env
  TG_MODE=webhook
  TG_WEBHOOK_URL=https://bot.example.com
  TG_WEBHOOK_PATH=/telegram/webhook
  # TG_WEBHOOK_SECRET=your_secret_token  # 留空自动生成随机 hex
  ```
  Caddy 反代示例：`bot.example.com { reverse_proxy 127.0.0.1:18092 }`；Nginx 完整生产模板见 [deploy/nginx-g4bot.conf](deploy/nginx-g4bot.conf)：
  ```bash
  sudo cp deploy/nginx-g4bot.conf /etc/nginx/sites-available/g4bot.conf
  sudo ln -s /etc/nginx/sites-available/g4bot.conf /etc/nginx/sites-enabled/g4bot.conf
  sudo nginx -t && sudo systemctl reload nginx
  ```

### 让独立 HTTPS 域名同时提供模型 API

同一台 Colab 可以并行运行 `cf-tunnel` 和 `ssh-tunnel`。CF 入口沿用原域名。SSH 由 Colab 主动连到原来的 `g4bot` 容器。容器里的 `sshd` 接收连接，专用用户为 `forward`。

1Panel 可以单独使用 [compose.1panel.yml](compose.1panel.yml)。`/v1/`、`/panel/`、`/telegram/webhook`、`/api/v1/status` 和 `/healthz` 统一回源到 `127.0.0.1:18092`（由 `g4bot` 网关校验虚拟 Key、记录用量并转发到本机回环 `18090/18095..18099`），Colab 主动接入 TCP `18091`。ComfyUI Web UI `/` 和 `/ws` 等直连路径回源到当前要展示的实例隧道端口（默认主实例 `127.0.0.1:18090`；改用第二个实例时改为 `127.0.0.1:18095`，其余 `18096..18099` 同理）；注意 `upstream g4bot_backend` 必须始终是 `127.0.0.1:18092`，且直连路径保留 `proxy_set_header Host 127.0.0.1`。可选在 `.env` 配置 `PANEL_ADMIN_KEY`（Web 登录独立密钥，未设时回退 `BOT_API_KEY`）与 `PANEL_URL`（显式覆盖 Mini App 地址，默认由 `TG_WEBHOOK_URL` 自动推导 `https://<域名>/panel/`）。迁移旧编排时，需在同一次切换中更新模型和 Bot 的反代目标，随后为已运行的实例重新接入 SSH。

使用通用 Compose 时，在同一步编排中加载 `docker-compose.yml` 和 `compose.tunnel.yml`（后者只补充 `g4bot` 的环境变量、端口和凭据卷），在 `.env` 设置 `SSH_TUNNEL_HOST=your-domain.example.com`（须直达宿主机）和可选的 `SSH_TUNNEL_PORT=18091`。允许 Colab 连接此 TCP 端口。宿主机 `127.0.0.1:18090` 映射到同一 `g4bot` 容器的 `18090`，该监听由 SSH 反向转发建立，目标是 Colab 内的 `127.0.0.1:18060`。保留 Compose 的 `tunnel-host` 和 `tunnel-client` 凭据卷。

叠加配置将 `main` 设为 `TUNNEL_MODE=both`。若 `data/workdir/.env` 显式设置了同名隧道参数，也须与叠加配置一致。已在提供 CF 服务的实例可在 Telegram 的「连接运维」点击「接入 SSH 副入口」，无需重新申请 GPU 或重新加载模型。新部署会启动两个连接。`both` 模式下，实例面板分别显示 CF 和 SSH 回源的探测结果；SSH 检查使用当前实例的端口、密钥与模型别名。热接入后会从 Bot 所在环境验证两个入口的鉴权和模型列表。

两份 SSH 编排都为主实例预留 `18090`，并将 `18095` 至 `18099` 逐一映射到宿主机回环，可再接入五个独立实例。新建实例可选 `ssh:18095` 或 `both:CF域名:18095`；「新建实例」会列出尚未绑定的 SSH 端口。若已在 `.env` 自定义 `SSH_TUNNEL_LISTEN_PORTS`，请将要使用的端口逐个列入，以逗号分隔。需要公网访问额外实例时，在 1Panel 中将它的独立域名反代至对应的回环端口。

[完整 Nginx 模板](deploy/nginx-g4bot.conf)已包含 `/v1/` 与同域 ComfyUI/WebSocket。在 1Panel OpenResty 站点上提供两种零冲突方案：
- **仅补齐全部 API / 健康检查 / ComfyUI 接口（不改现有 `proxy/root.conf`）**：将 [deploy/model-api.inc](deploy/model-api.inc) 保存为站点 `proxy/colab-model-api.conf`，即可打通 `/v1/*`（含 `/v1/images/*`、`/v1/videos/*`、`/v1/health`）、`/health`、`/metrics`、`/ws`、`/view`、`/upload/*`、`/prompt`、`/history/*`、`/system_stats`、`/_comfy_auth/*`；
- **同域打开完整 ComfyUI 浏览器 Web UI + g4bot Webhook/API + 网关面板**：用 [deploy/openresty-1panel-full.conf](deploy/openresty-1panel-full.conf) 替换 `proxy/root.conf`（将 `/telegram/webhook`、`/api/v1/status`、`/healthz`、`/panel/` 和 `/v1/` 分流到 `18092`，`/ws` 和 `/` 统一回源到 `18090`），注意不要在同一 `server` 下重复加载 `location /` 或 `location ^~ /v1/`。

宿主机访问 `http://127.0.0.1:18090/v1/models` 应收到 401，携带实例模型密钥应能列出 `qwen4`。

配置生效后，OpenAI 兼容客户端使用 `https://your-domain.example.com/v1`，Anthropic 兼容客户端使用 `https://your-domain.example.com`。两者均使用实例的模型 API Key。用 `GET /v1/models` 验收，无密钥应返回 401，携带有效 Bearer 密钥应返回包含 `qwen4` 的模型列表。

---

## 7. 开发、离线 Evals 与测试

```bash
gofmt -l cmd internal
go vet ./...
go test -race -count=1 ./...
uv run --no-project --with aiohttp python -B tests/evals_runner.py
bash sync-skill.sh --check
CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /tmp/g4bot ./cmd/g4bot
```
