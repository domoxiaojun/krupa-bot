---
name: colab-g4-basalt
description: >-
  在 Google Colab G4 (NVIDIA RTX PRO 6000 Blackwell, sm_120) 上通过 HuggingFace hf_xet 并行拉取模型与 Basalt main (>= 0a7208ec7, v0.11.0+ 含 qwen4exp + museglimmer 多架构、PR #4057 核融合、--kv-pool 预留底限与单槽宽验证提速，可选预编译二进制秒启) 部署（零 Drive 依赖）、独立实例管理、1M 原生上下文、--vision 0（Qwen4 常驻）/ --vision dynamic（共卡或 Muse Glimmer）与三模式隧道（TUNNEL_MODE=cf | ssh | both）部署并长期运维 Qwen4-35B-A3B / Muse Glimmer 1.5 服务，同时提供 ctl_g4.sh 统一运维入口、.boot_ready 防假就绪校验、三层无干扰保活与 Agent 基准测试。用于需要在 Colab G4 上抢占、部署、保活、热重启、巡检或验收 Basalt G4 服务（明确不加 --image-remote-only）的任务。
---

# Colab G4 Basalt 部署与运维 Skill

本 Skill 固化了 Google Colab G4（`sm_120`，`95.6 GiB` VRAM）上 `Qwen4-35B-A3B` 与 `Muse Glimmer 1.5 30B` 1M 原生上下文服务的全链路自动化部署与运维规范：

- **默认 HF `hf_xet` + 并行编译（零 Drive 依赖）**：默认从 HuggingFace（`ukisai/Swift-Qwen4-35B-A3B-Basalt` / `Swift-Qwen4-35B-A3B-MXFP8.basalt`，可选 `Swift-Heretic`、`Swift-Heretic Dual-Cyber v4` 逆向安全版，以及 Meta `Muse Glimmer 1.5 30B` 原版 / `Unbound` 无审查稠密版 19.3G）下载模型，同时并行编译 `Basalt main >= 0a7208ec7`（`v0.11.0+` 含 `qwen4exp;museglimmer` 多架构、PR `#4057` 核融合、单槽 `--spec 32` / 32-64x 宽验证、`--kv-pool full|N` 预留 KV 池底限与 DFlash 2 CUDA Graphs，`sm_120`），无需挂载 Google Drive（可选 `MODEL_SOURCE=drive|auto` 回落）。
- **推理配置（不加 `--image-remote-only`）**：`1,048,576` 原生上下文、弹性 KV（支持 `int8` 默认 / `fp16` / `nvfp4` 切换）、`dflash2` 投机解码（可选 `BASALT_SINGLE_SLOT_BOOST=1` 切单槽 `max-running=1` 解锁宽验证提速：Qwen4 `--spec 32`，Muse Glimmer `--spec 16` 自动 32/64x）、`--vision 0`（Qwen4 纯推理常驻，共卡或 Muse Glimmer 自动切 `dynamic`）、`--answer-room 0 --more-samplers on --max-running 16` 与 `64 GiB / 32 槽 / value 淘汰` 会话缓存 + `32 GiB` 检查点池 + `prompt-cache=32` / `root=2048` / `every=2048` 前缀缓存全套调优，**明确不启用 `--image-remote-only`**。
- **统一单入口网关与 `/v1/models` 真实参数自动补全（全模式常驻 `18060` + RAG / ComfyUI / Qwen3 语音热切换）**：无论是否开启 RAG、ComfyUI 或语音服务，`rag_gateway.py` 始终常驻 `18060` 负责单端口分流、`allowed-host` 校验与 `/v1/models`（及 `/v1/models/{id}`）；开启 `AUDIO_ENABLED=1` 时自动部署独立语音微服务 `audio_server.py`（`127.0.0.1:18063`，独立 `/opt/envs/qwen-asr` 与 `/opt/envs/qwen-tts` 隔离环境），通过 `/v1/audio/{speech,transcriptions,translations,voices}` 提供 Qwen3-ASR-1.7B + Qwen3-TTS-12Hz-1.7B（CustomVoice / Base 零样本克隆 / VoiceDesign）全公开权重服务。支持 `AUDIO_RESIDENCY=ondemand`（默认，空闲 `AUDIO_IDLE_UNLOAD_SEC=120` 退出 worker 释放 100% 显存）与 `AUDIO_RESIDENCY=resident`（启动预热并常驻 GPU、0s 冷启）；`resident` 若与当前模型/RAG/ComfyUI 预留装不下，boot_g4 自动降级为 `ondemand` 并告警（不阻断启动，`.boot_ready` 记录实际驻留，TG Bot 显示待生效漂移）；可用 `AUDIO_ALLOW_MXFP8=1` / `AUDIO_ALLOW_COMFY_CO_RESIDENT=1` 强制常驻。真实实例参数自动补全——非破坏性融合 Basalt `/props` + `/v1/status` + `/metrics` + `.basalt` v2 文件头 + `boot_g4.py` 写入的非敏感 `/content/work/instance_meta.json` + llama.cpp RAG `/props` + ComfyUI 资产探测（带单飞 TTL 缓存与超时 fail-open，绝不泄漏宿主机路径或密钥），后端 `Basalt` 固定监听 `18069`、RAG `llama-server` 监听 `18061`/`18062`；当设置 `COMFYUI_ENABLED=1` 时按套餐自动套用对应隔离配额（并自动启用 Basalt `--kv-pool` 预留 KV 池底限，确保 ComfyUI 渲染视频/生图占用 `vram-reserve-mib` 期间 LLM 仍可无阻塞扩容 KV）：
  - **方案 H · MiniMax H3**：`COMFYUI_PACKS=h3_image,h3_video`（生图 + FL2VA 文/图生有声视频），多素材参考则换 `h3_image,h3_ref`，两视频包互斥。`COMFYUI_H3_PRECISION=quality` 默认，亦可 max / balanced / compact 或四段自定义。使用前核对地区及托管授权，热重启后查 `/v1/models` 的权重、精度和就绪状态。详见 [配置](resources/env.example)。
  - **方案 B 成人全套**（`COMFYUI_PACKS=adult` + `LLAMA_RAG_ENABLED=0` + `CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-Basalt` / `Swift-Qwen4-35B-A3B-Heretic-NVFP4-Q8PLE-Multilingual-Fix.basalt` Swift-Heretic v3 无审查 44.6G + `nvfp4` KV）：Basalt 自动加 `vram-reserve-mib: 43008`、`ram-reserve-mib: 24576`、`--kv-pool 1048576`（约 7.5 GiB 预留 KV 底限，位于 42 GiB reserve 之上空闲显存中，不挤占 10240 GPU 专家与 ComfyUI 42 GiB 空间）、`--vision dynamic`、`--max-running 2`，ComfyUI `--reserve-vram 4` 拉取无审查双图 + Wan 套件（`qwen_image_unc` BF16 + `noobai` V-Pred FP16 + `wan22_hq` 14B FP16 480p，100% 公开仓库免 HF 授权，均支持 LoRA 叠加）；
  - **方案 A 正常全套**（`COMFYUI_PACKS=all` + `ukisai/Swift-Qwen4-35B-A3B-Basalt` / `Swift-Qwen4-35B-A3B-NVFP4.basalt` 34.4G + `nvfp4` KV）：RAG 切精简 `Q6_K`（`ctx 8192 / parallel 2`, `~7.5 GiB`），Basalt 自动加 `vram-reserve-mib: 28672`、`ram-reserve-mib: 20480`、`--kv-pool 1048576`（`int8` 为 `786432`）、`--vision dynamic`、`--max-running 4`，ComfyUI 以 `--reserve-vram 6`（严禁 `--highvram`）在 `127.0.0.1:8188` 运行 **Qwen-Image 2.1 Turbo BF16** + **LTX-2.5 v1.1 FP8**（全部媒体权重均公开免 HF 授权；生图精简为 `qwen_image_unc`、`qwen_image`、`noobai`，视频精简为 `wan22_hq`、`ltx25_unc`）；
  - **方案 C 二次元**（`COMFYUI_PACKS=anime`）：`noobai-xl`（`Laxhar/noobai-XL-Vpred-1.0`，Euler、v-prediction、ZSNR、30 步 CFG 4.5、CLIP skip -2，默认 `832x1216`，支持 UNet+CLIP LoRA）+ 与方案 B 共用的 Wan 2.2 14B FP16。默认视频 `720x1280`。RAG 关时 `vram-reserve-mib: 53248`（52 GiB）、`--kv-pool 524288`、`--max-running 1`、ComfyUI `--reserve-vram 3`（RAG 开时为 `4`）。许可证 Fair AI Public License 1.0-SD：不要出售生成图，也不要做付费生图；
  - **方案 D 写实 720p**（`COMFYUI_PACKS=photo`）：`qwen-image-2.1-uncensored`（无审查 Qwen-Image 2.1 Omni BF16，4步生图+原生改图+模型 LoRA）+ `wan22_hq` 720p，配额与方案 C 相同；
  - **无审查全能带声 & 双图扩展套餐**：`COMFYUI_PACKS=adult_omni`（`qwen_image_unc` + `ltx25_unc`）与 `omni_img`（`qwen_image_unc` + `noobai`），均全公开免 HF 授权；
  - 上述所有方案均通过 `/` 与 `/ws` WebSocket 同域对外提供服务（内置 `/_comfy_auth/login` Cookie 鉴权 + 同源 Origin 防 CSRF，默认复用 `BASALT_KEY` 或独立 `COMFYUI_KEY`），同时内置 OpenAI 兼容的 `POST /v1/images/generations`、`POST /v1/images/edits`、`POST /v1/videos/generations`（异步/同步均挂载 WS 进度看门狗 + 300s 停滞自动中断与僵尸软重启自愈 + 空闲 300s 显存自动回收 + `ComfyUI/output/` 4 GiB LRU 清理 + 已安装模型包校验）与 `GET /v1/loras`、`GET/DELETE /v1/videos/generations[/{id}]` 路由与跨 Agent 零依赖 CLI/MCP 工具 `scripts/comfy_media.py`（9 个精简 MCP 工具 + 5 个旧工具名兼容路由），且所有模型与编译支持阶段并行拉取与缓存清理防爆 180 GB NVMe 盘。
- **三模式隧道（`TUNNEL_MODE=cf | ssh | both`）与两阶段防假就绪**：
  - `TUNNEL_MODE=cf`（默认）：Named Cloudflare Tunnel 固定公网域名入口，收紧 `allowed-host`；
  - `TUNNEL_MODE=ssh`：从 Colab 发起反向 SSH 隧道（`ssh -N -R` + 自动重连），直接将推理服务映射到 VPS 本机 `http://127.0.0.1:18060`，无需暴露公网或经过 Cloudflare；
  - `TUNNEL_MODE=both`：同一实例同时启动 `cf-tunnel` 与 `ssh-tunnel`。容器化部署在原 `g4bot` 容器内运行 `sshd` 接收连接，宿主机回环映射模型端口。对已运行的 CF 实例，`ctl_g4.sh attach-ssh 账号 会话` 可单独接入 SSH；`ctl_g4.sh verify-ssh` 验证副入口鉴权和模型列表。
  - 各模式均通过远端 `/content/work/.boot_ready` + `BOOT_NONCE` 验证确认新实例就绪后再验收端点，避免切换账号时误命中旧隧道。
- **三层保活与 `ctl_g4.sh` 单入口运维**：覆盖 TFE `/keep-alive/`、Proxy Token 续期与静默 Kernel 心跳，兼容 `colab-ext` 多账号与沙盒冻结监测（`wall_gap_sec`）；日常巡检、看日志与不断隧道热重启全部通过 [scripts/ctl_g4.sh](./scripts/ctl_g4.sh) 完成。

---

### 媒体任务与部署版本

ComfyUI 默认锁定已验证的 756a14f；`COMFYUI_REF=HEAD` 可显式跟随上游。首次安装探测系统 CUDA Torch，优先沿用现有栈，依赖标记随提交、requirements、Python 和 Torch 变化。已有可工作的独立 Torch 不做原地卸载。

生图和改图支持 `async=true`，按返回的 `poll_url` 查询或 DELETE 取消。图视频共用单槽，单实例最多 32 个活跃任务。相同在途请求返回 409 和旧 ID；不要自动重放。H3 默认尝试复用加载器，显存不足、任务失败或空闲时回收。使用 `COMFYUI_REUSE_H3=0` 可关闭 H3 复用。网关在同一 G4 的 /content/work/media_jobs.json 记录最近 200 个任务状态，不记录提示词和媒体内容。仅网关重启时可继续跟踪已提交的最终 prompt；未提交任务及两阶段中间态需重新提交。机器回收或文件过期后不能恢复产物。

### 对话模型选择

用 `ctl_g4.sh verify-routing` 验证本机反向隧道，或 `ctl_g4.sh verify-routing domomidoo` 验证 Go 网关指定实例。先校验目录，再检查错误模型被拒绝及 `auto` 的实际回答模型；成功路径发送一次上限 1 个输出 Token 的对话。

先用同一 API Key 查询 `GET /v1/models`。需要跟随部署用 `auto`；指定 `qwen4` 或 `muse-glimmer` 不会跨家族；固定具体权重请使用条目 `presets` 中的名称。多实例入口可传 `X-G4-Instance` 固定实例或 `X-G4-Session-ID` 优先复用会话。同一请求在开始响应后不会自动重放。400 检查 model 是否缺失或重复；403 检查实例、能力和模型白名单（auto 也要允许实际目标）；404 未注册；503 目标不在线或部署已变化，重新查目录，不要偷换模型。升级时同步更新 rag_gateway.py、model_catalog.py 和 model_catalog.json。

## 1. 工作目录与配置准备

在项目工作目录（默认 `$PWD`，或通过 `COLAB_WORKDIR=/path/to/workdir` 指定）准备 `.env` 及对应模式的隧道凭据（权限均为 `0600`，切勿放入 Skill 目录或提交 Git）：

1. **`.env`**：参考 [resources/env.example](./resources/env.example) 创建（若不存在，`start_g4.sh` 会自动生成随机 `BASALT_KEY` 并写入默认 `MODEL_SOURCE=hf`）：
   - `BASALT_KEY`：API 鉴权密钥
   - `MODEL_SOURCE` / `MODEL_HF_REPO` / `MODEL_NAME` / `MODEL_ALIAS`：默认 `hf` + `ukisai/Swift-Qwen4-35B-A3B-Basalt` + `Swift-Qwen4-35B-A3B-MXFP8.basalt` + `qwen4`（若使用私有 HF 仓库可额外设置 `HF_TOKEN`）
   - `TUNNEL_MODE`：`cf`（默认，Named Cloudflare Tunnel）、`ssh`（反向 SSH 隧道直连）或 `both`（双隧道同时开启）
2. **模式 A（`TUNNEL_MODE=cf`，默认）**：
   - `.env` 配置 `PUBLIC_HOST` / `PUBLIC_URL` / `ALLOWED_HOSTS`；
   - 准备 `cf-tunnel.token`：Cloudflare Named Tunnel 令牌文件（单行）。
3. **模式 B（`TUNNEL_MODE=ssh`，VPS 本机 `127.0.0.1:18060` 直连）**：
   - `.env` 设置 `TUNNEL_MODE=ssh`、`SSH_TUNNEL_HOST=<VPS IP或域名>`、`SSH_TUNNEL_USER=<低权限用户>`（可选 `SSH_TUNNEL_PORT=22`、`SSH_TUNNEL_REMOTE_PORT=18060`）；不设 `ALLOWED_HOSTS` 时默认放行 `127.0.0.1,localhost`。
   - 生成专用无密码 SSH 私钥 `ssh-tunnel.key`（`0600`）并可选生成 `ssh-tunnel.known_hosts`：
     ```bash
     ssh-keygen -t ed25519 -N "" -f ssh-tunnel.key && chmod 600 ssh-tunnel.key
     ssh-keyscan -p 22 -H <VPS_IP> > ssh-tunnel.known_hosts && chmod 600 ssh-tunnel.known_hosts
     ```
   - 在 VPS 专用低权限账号 `~/.ssh/authorized_keys` 中配置最小权限（禁止登录 Shell，仅允许转发到 `127.0.0.1:18060`）：
     ```text
     restrict,port-forwarding,permitlisten="127.0.0.1:18060" ssh-ed25519 AAAA... colab-tunnel
     ```
   - 部署成功后，VPS 上任意程序直接请求 `http://127.0.0.1:18060/v1`（OpenAI）或 `http://127.0.0.1:18060`（Anthropic）即可。
4. **可选成本与加速开关**：
   - **Basalt / llama-server 预编译秒启闭环**：默认 `BASALT_PREBUILT=auto` 自动拉取 `BASALT_PREBUILT_MANIFEST_URL`（滚动 GitHub Release `prebuilt-sm120`，由 `.github/workflows/build-prebuilt.yml` 在 `ubuntu-24.04` + CUDA 13.0 自动构建，或由 `ctl_g4.sh export-prebuilt --publish` 从在线 G4 导出），经域名白名单 + 驱动/cuBLAS 兼容性 + SHA256 + 防穿越解包 + 功能探测后秒启，任一环节失败静默回退源码编译；如需固定版本可显式配置 `BASALT_PREBUILT_URL` + `BASALT_PREBUILT_SHA256`（以及 `LLAMA_PREBUILT_*`），设 `BASALT_PREBUILT=0` 或 `BASALT_BUILD_MODE=source` 可完全禁用；
   - `COLAB_KEEP_G4_TTL_MIN=30`：失败保卡超时自动释放防空烧 20h；`COLAB_IDLE_AUTO_STOP_MIN` / `COLAB_MIN_CCU_STOP`：可选业务空闲自动停机与低余额熔断（默认 `0` 关闭）。

> 默认 `MODEL_SOURCE=hf` 时**无需做任何 Google Drive 授权或上传**（可直接使用 `colab account add --no-drive` 注册的账号）。仅当设置 `MODEL_SOURCE=drive` 或 `COLAB_MOUNT_DRIVE=1` 时才会挂载 Drive。

---

## 2. 本地离线自检（零 GPU / 零网络）

```bash
# 1) 验证三层保活核心逻辑（Token 续期、TFE 请求、Kernel busy 跳过与静默心跳、缺失返回码 2）
uv run --no-project python -B .agents/skills/colab-g4-basalt/scripts/keepalive_3layer.py --self-test

# 2) 验证 Basalt 配置、.boot_ready 与命令行参数（默认 cf 模式，确认含 HF 默认源、不含 --image-remote-only 与密钥）
uv run --no-project python -B .agents/skills/colab-g4-basalt/scripts/boot_g4.py --dry-run

# 3) 验证 ssh 与 both 双隧道模式的生成脚本与配置
TUNNEL_MODE=ssh SSH_TUNNEL_HOST=your-vps.example.com SSH_TUNNEL_USER=colab-tunnel \
  uv run --no-project python -B .agents/skills/colab-g4-basalt/scripts/boot_g4.py --dry-run
TUNNEL_MODE=both SSH_TUNNEL_HOST=your-vps.example.com SSH_TUNNEL_USER=colab-tunnel \
  uv run --no-project python -B .agents/skills/colab-g4-basalt/scripts/boot_g4.py --dry-run
```

---

## 3. 实例抢占与部署

### 方式 A：单账号直接部署

```bash
COLAB_WORKDIR="$PWD" COLAB_ACCOUNT=acc1 COLAB_SESSION=g4_unbound \
  .agents/skills/colab-g4-basalt/scripts/start_g4.sh
```

`start_g4.sh` 会依次完成：核验配额并申请/复用 G4 → 打包单次上传（含自动重试） [scripts/boot_g4.py](./scripts/boot_g4.py) / 网关脚本 / 隧道凭据（`cf-tunnel.token` 或 `ssh-tunnel.key` + 可选 `ssh-tunnel.known_hosts`） / `.env` 并单次 `colab exec` 原子解包加锁启动 → 远端并行编译 `Basalt main` 与 `hf_xet` 拉取模型（任一并行阶段失败立即终止同级子进程组快速报错）→ 等待 `.boot_ready`（匹配 `BOOT_NONCE`，会话 404 丢失或 `.hardware_fuse_failed` 快速中止）→ 验证对应端点（`PUBLIC_URL` 或 `http://127.0.0.1:18060`）`401/200` + OpenAI + Anthropic + `/health`（每项含瞬态重试）→ 清除 `logs/manual_stop`、写入 `logs/online_state.json` 并拉起三层保活。若已抢到 G4 但后续远端启动失败或容器平滑重启（无 `cancel_release_<DEPLOY_ID>` 标记的 `SIGTERM`），默认 `COLAB_KEEP_G4_ON_BOOT_FAIL=1` 会保留该 G4 会话避免浪费抢卡，可用 `COLAB_REUSE_SESSION=1` 原机直接重试；Telegram 进度卡在抢占成功后区分「取消部署 (保卡)」与「取消并释放 G4」（复用原机仅显示「保留原机」）。

私聊 Telegram Bot 选择实例 → `/settings` 或「API 与维护」→「Colab 项目 ID」，回复项目 ID 进行只读验证。成功才保存并选用 public；清除需确认，恢复 auto。无需重启，下一次申请生效。不要发送 API Key。

受管申请（`COLAB_MANAGED_INSTANCE=1`）只使用绑定账号，仅申请标准 G4。默认 `COLAB_ALLOC_BACKEND=auto`，通过 uv 使用原 CLI 的 Python 环境和账号授权。配置 `COLAB_ALLOC_PROJECT` 时，项目须启用 [Colab API](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes/create)，当前账号需具备该项目使用权限。`public` 强制新接口；仅 auto 未指定项目且规格查询明确返回 SERVICE_DISABLED 时转 `tunnel`。`cli` 为不支持 SDK 的旧包装器兼容模式，不提供异步和原 nbh 恢复。

- 公开接口先核验 G4 资格，再用 UUID requestId、对应 runtimeId 创建并等待原 Operation。兼容接口每轮一次 POST，503、412 或超时后默认 120 秒内用同一 nbh 与会话列表对账。网络异常、未知归属、绑定失败不代表空闲。`logs/allocation_request.json` 存在时只核对原请求，不能并发换接口或手动删除文件绕过核对。未登记的 [?] 实例不会自动接管或释放。确认网页实例归属后，才可手动用 colab_adopt.py 指定 endpoint。
- SDK 普通失败前一小时退避 60–120 秒，1–3 小时 120–300 秒，之后 300–600 秒。429 从 30 秒指数退避至 600 秒；尊重 Retry-After。连续五次快拒、明确限制或配置错误暂停。`COLAB_ALLOC_MAX_WALL_SEC=0` 默认不设总时限；显式到期不再提交。`COLAB_ALLOC_MAX_POSTS_4H` / `COLAB_ALLOC_MAX_POSTS_24H` 按实例与账号滚动计数，默认 0 不另加上限；不能替代服务端配额。历史只统计本分配器提交和已登记的 G4，不代表部署成功或库存。
- Bot 私聊排队在重启后按原账号、会话、授权和停机计划恢复，保留原始等待时间、退避与计数。取消、到期、已抢到机器后不恢复排队。群组与竞速不自动重放；定时任务仍由调度器管理。超过一小时更新同一条提醒；日志可见本轮请求、容量与不确定状态。参见[故障排查](references/architecture-and-troubleshooting.md)。

### 管理多个实例

在 Telegram 中用 `/instance add Beta-1 acc2 official-mxfp8 ssh:18095` 创建实例（实例名支持 1–12 位字母/数字/下划线/连字符，以字母开头，不区分大小写唯一，`main` 保留；容器 SSH 接收端预留端口池为 `18095–18099`，主实例占用 `18090`），再发送 `/deploy`。每个实例单独绑定账号、会话、模型、工作目录与隧道入口。用 `/instances` 选择其他实例；实例卡片上的「✏️ 重命名」「🗑 删除」仅对非 `main` 实例显示，且要求实例空闲且未持有 G4 会话（删除需二次确认），也可用 `/instance rename 旧名 新名`、`/instance rm 名称`。直接运行脚本时请传入对应的 `COLAB_ACCOUNT`、`COLAB_SESSION`、`COLAB_WORKDIR` 和 `COLAB_MANAGED_INSTANCE=1`。

---

## 4. 日常运维入口（`ctl_g4.sh`）

日常巡检、看日志、修改参数后热重启应优先使用统一入口 [scripts/ctl_g4.sh](./scripts/ctl_g4.sh)（避免临场拼凑探测脚本）：

```bash
# 1) 全量状态巡检（多账号 CCU/sessions、远端 GPU/tmux/.boot_ready、端点 /health 与 /v1/models、ssh 模式含本机端口探测、保活状态）
COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/ctl_g4.sh status

# 2) 修改 .env 后不断隧道热重启 Basalt（保留 cf-tunnel 或 ssh-tunnel 在线）
COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/ctl_g4.sh restart-basalt

# 3) 拉取远端或本地日志（支持 basalt | rag | video | comfyui | audio | rag-gateway | llama-embed | llama-rerank | tunnel | cf-tunnel | ssh-tunnel | boot | keepalive | all；tunnel 自动匹配当前 TUNNEL_MODE；video 读 logs/video_jobs.log；all 汇总视频/网关/ComfyUI/语音/启动）
COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/ctl_g4.sh logs basalt 60
COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/ctl_g4.sh logs comfyui 60
COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/ctl_g4.sh logs video 80
COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/ctl_g4.sh logs all 40
COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/ctl_g4.sh logs rag 60
COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/ctl_g4.sh logs tunnel 60
COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/ctl_g4.sh logs keepalive 30

# 4) 查看远端 GPU / 显存 / 磁盘实时硬件指标，或按需清理未激活旧权重
COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/ctl_g4.sh hw
COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/ctl_g4.sh prune-models --dry-run

# 5) 强制重编最新 Basalt main 并热重启；或从在线 G4 一键导出/发布预编译 sm_120 二进制包
COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/ctl_g4.sh rebuild-basalt
COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/ctl_g4.sh export-prebuilt acc1 g4_unbound --publish

# 6) 在已运行的 Cloudflare 实例上动态接入 SSH 副入口并验收（需 TUNNEL_MODE=both）
COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/ctl_g4.sh attach-ssh acc1 g4_unbound
COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/ctl_g4.sh verify-ssh

# 7) 随时执行端到端安全与协议冒烟验收
COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/ctl_g4.sh smoke
```

---

## 5. 三层保活、自动重抢与优雅停机

- **手动启停保活**：
  ```bash
  COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/start-keepalive-g4.sh acc1 g4_unbound
  ```
  观察 `logs/keepalive-acc1-g4_unbound.log`（若从 `keepalive/` 运行则在同目录）：正常包含 `"tfe": "200"`、`"kernel": "ok"`（或 `"busy_skip"`）以及 `run_ms`、`wall_gap_sec`。若在会休眠的沙盒中运行出现 `WARN sandbox_freeze_suspected`，建议配合外部 5 分钟 cron 或迁至常驻容器运行保活。
- **20h 硬回收自动重抢**：在 `.env` 设置 `COLAB_KEEPALIVE_AUTO_REGRAB=1` 时，[scripts/box-keepalive-g4.sh](./scripts/box-keepalive-g4.sh) 在确认非人工停机导致的会话回收后会自动拉起 `start_g4.sh`。
- **优雅停机**：
  ```bash
  COLAB_WORKDIR="$PWD" .agents/skills/colab-g4-basalt/scripts/stop_g4.sh acc1 g4_unbound
  ```
  自动写入 `logs/manual_stop`、停止本机保活、先杀远端隧道（`cf-tunnel` / `ssh-tunnel`）与 `basalt-server` 再 `colab stop`。

---

## 6. Agent 基准测试

```bash
set -a && source .env && set +a
# TUNNEL_MODE=cf 时使用 "${PUBLIC_URL}/v1"；TUNNEL_MODE=ssh（在 VPS 上）使用 "http://127.0.0.1:${SSH_TUNNEL_REMOTE_PORT:-18060}/v1"
TARGET_BASE_URL="${PUBLIC_URL}/v1"
[[ "${TUNNEL_MODE:-cf}" == "ssh" ]] && TARGET_BASE_URL="http://127.0.0.1:${SSH_TUNNEL_REMOTE_PORT:-18060}/v1"

uv run --no-project python -B .agents/skills/colab-g4-basalt/scripts/bench_agent.py \
  --base-url "${TARGET_BASE_URL}" \
  --model "${MODEL_ALIAS}" \
  --tag g4-basalt-quick --quick \
  --temperature 1.0 --top-p 0.95 --seed 42 \
  --extra-body '{"top_k":20,"chat_template_kwargs":{"enable_thinking":true,"preserve_thinking":true}}' \
  -o logs/bench_quick.json --markdown-output logs/bench_quick.md
# 提示：脚本默认自动从环境变量 BASALT_KEY / OPENAI_API_KEY 或 --api-key-file 读取密钥，避免在进程列表中暴露；
# 质量门禁或隔离失败时默认仍返回 exit 0 以便保留报告（配合 --strict-gate 可开启 exit 2 阻断 CI）。
```

> 注意：Qwen4 禁止传入 `reasoning_effort: "medium"`（仅支持 `none`/`off`、`low`、`high`、`xhigh`）。

更多机制说明与故障排查详见 [references/architecture-and-troubleshooting.md](./references/architecture-and-troubleshooting.md)。
