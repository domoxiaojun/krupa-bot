# colab-g4-basalt

独立、可跨项目复用的 Google Colab G4（`NVIDIA RTX PRO 6000 Blackwell`，`sm_120`）部署与运维 Agent Skill：以 **HuggingFace `hf_xet` + 并行源码编译 `Basalt main >= e9273b75d` (`v0.7.3+` 含 `qwen4exp --kv-pool` 预留 KV 池) + `Qwen4-35B-A3B` 1M 原生上下文 + `--vision 0`（GPU 0 视觉常驻）+ 三模式隧道（`TUNNEL_MODE=cf` Named Cloudflare Tunnel / `TUNNEL_MODE=ssh` 反向 SSH 直连 VPS / `TUNNEL_MODE=both` 双隧道并发）** 对外或对本机提供稳定服务。

## 核心特点

- **零 Google Drive 依赖（默认 HF 并行冷启动）**：默认直接从 HuggingFace（`jesdga/Qwen4-35B-A3B-Basalt` / `Qwen4-35B-A3B-MXFP8.basalt`）用 `hf_xet` 拉取 `61.87 GB` 模型，并与 `Basalt main`（仅编 `qwen4exp` + `sm_120`）并行编译，整体冷启动约 `4.5–5` 分钟；保留 `MODEL_SOURCE=drive|auto` 开关。
- **三模式隧道（`TUNNEL_MODE=cf | ssh | both`）**：默认 `cf` 模式走 Named Cloudflare Tunnel；切换 `ssh` 模式后由 Colab 主动反向 `ssh -N -R` 映射到指定端（默认 `http://127.0.0.1:18060`），免公网暴露且绕开 Cloudflare 100s 超时；设为 `both` 可在同一实例并发运行 `cf-tunnel` 与 `ssh-tunnel`。
- **统一运维入口 `ctl_g4.sh`**：专为无人值守 bot 与 CLI 操作提供 `status` / `hw` / `prune-models` / `restart-basalt` / `rebuild-basalt` / `logs`（含 `comfyui`/`rag`/`rag-gateway`/`llama-embed`/`llama-rerank`/`tunnel`/`cf-tunnel`/`ssh-tunnel`） / `attach-ssh` / `verify-ssh` / `smoke` 单命令入口（自动感知当前 `TUNNEL_MODE` 与 `LLAMA_RAG_ENABLED`）。
- **统一单入口网关与 `/v1/models` 真实参数自动补全（全模式常驻 `18060`）**：无论纯 LLM、仅 RAG 还是共卡方案 A / 方案 B，`rag_gateway.py` 始终常驻 `18060` 并在 `GET/HEAD /v1/models` 与 `GET/HEAD /v1/models/{id}` 中自动融合 Basalt（`18069`）实时 `/props`/`/v1/status`/`/metrics`、`.basalt` v2 权重头、非敏感 `instance_meta.json`、RAG `llama-server`（`/v1/embeddings`、`qwen3-embed` + `/v1/rerank`、`qwen3-rerank`）及 ComfyUI 实际资产与默认生成参数（带单飞 TTL 缓存与 fail-open）；开启 `COMFYUI_ENABLED=1` 时按套餐自动套用资源隔离与 `--kv-pool` 预留 KV 池底限（方案 A：`jesdga` NVFP4 `vram-reserve-mib: 28672` + `--kv-pool 1048576`/`786432` + 精简 `Q6_K` RAG + Krea 2 Turbo / LTX-2.5；方案 B 成人全套：`Unbound v1.3` 无审查 NVFP4+Q8 `vram-reserve-mib: 43008` + `--kv-pool 1048576` + `RAG=0` + Chroma1-HD BF16 / WAI-Illustrious v17 FP16 / Wan 2.2 14B FP16），并配备异步视频后台托管/必释显存、ComfyUI 空闲显存自动回收与已安装模型包校验，通过内置 Cookie 登录页 + 同源 Origin 防 CSRF 暴露 `/` 与 `/ws` WebSocket，支持 `ctl_g4.sh restart-basalt` / TG Bot 一键热切换。
- **防假就绪两阶段门禁**：通过 `/content/work/.boot_ready` + `BOOT_NONCE` 验证新机确实就绪后再验收端点（`both` 模式同时验收 `cf` 与 `ssh`），彻底杜绝账号切换时打到旧隧道的竞态误判。
- **三层无干扰保活 + 沙盒冻结监测**：`keepalive_3layer.py` 同时维护 TFE `/keep-alive/`、Proxy Token 续期与静默 Kernel 心跳（兼容 `colab-ext` 多账号）；守护进程记录 `run_ms` 与 `wall_gap_sec`，支持 `COLAB_KEEPALIVE_AUTO_REGRAB=1` 20h 硬回收自动重抢。
- **独立实例**：每个实例独占账号、会话、模型与隧道入口。
- **定制视觉安全边界**：默认开启 `--vision 0`（GPU 0 视觉常驻，支持回切 `dynamic`，不加 `--image-remote-only`），同时收紧 `allowed-host` 并默认在部署后完成 `401/200` + OpenAI + Anthropic 端到端冒烟验证。

## 目录结构

```text
colab-g4-basalt/
├── SKILL.md                                     # Skill 主指南与标准执行流程
├── README.md                                    # 本说明文档
├── .gitignore                                   # 严禁提交密钥、token 与日志
├── resources/
│   └── env.example                              # 环境变量配置模板（无密钥）
├── references/
│   └── architecture-and-troubleshooting.md      # HF 并行冷启动、防假就绪、三层保活与排障
└── scripts/
    ├── apply_model_preset.sh                    # TG Bot 传入模型预设变量叠加辅助脚本
    ├── ctl_g4.sh                                # 统一运维入口（status/hw/prune-models/restart/rebuild/logs/attach-ssh/verify-ssh/smoke）
    ├── start_g4.sh                              # 单账号一键部署、失败保卡与两阶段端到端验收
    ├── stop_g4.sh                               # 优雅停机（manual_stop、停隧道、停会话）
    ├── rag_gateway.py                           # 统一 18060 HTTP/WS 网关（全模式常驻、/v1/models 真实参数自动补全 + 分流 Basalt/RAG/ComfyUI + OpenAI /v1/images & /v1/videos & /v1/loras，含 --self-test）
    ├── comfy_workflows.py                       # 方案 B（Chroma1-HD BF16 / WAI-Illustrious v17 FP16 / Wan 2.2 14B FP16 & FP8）与方案 A（Krea-2 Turbo BF16 / LTX-2.5 INT8）工作流构造器（零依赖，含 --self-test）
    ├── comfy_media.py                           # 跨 Agent 通用零依赖 CLI + MCP stdio Server（v2.2.0，10 工具：状态与 /v1/models 富元数据/LoRA/生图/改图/视频/视频列表/视频续看/视频取消/多段尾帧续写/自定义工作流）
    ├── boot_g4.py                               # 远端并行编译+HF拉取、tmux解耦(cf/ssh/both隧道)、.boot_ready、--dry-run
    ├── colab_probe.py                           # 单进程快速账号/余额/会话探针
    ├── grab_g4.sh                               # 单账号循环抢占
    ├── keepalive_3layer.py                      # 三层保活核心（含 --self-test）
    ├── box-keepalive-g4.sh                      # Box 侧保活守护进程（含 wall_gap_sec 监测与自动重抢）
    ├── start-keepalive-g4.sh                    # 多账号互斥幂等启停脚本
    ├── wait_live_acc1.sh                        # 端到端健康与模型就绪轮询脚本
    ├── ensure_us_socks.sh                       # 可选 SSH SOCKS5 代理辅助脚本（需设 US_SOCKS_SSH_TARGET/KEY）
    └── bench_agent.py                           # Agent 性能与质量门禁基准测试脚本（支持 --api-key-file 与 --strict-gate）
```

## 快速开始

```bash
# 1. 本地零依赖自检
uv run --no-project python -B scripts/keepalive_3layer.py --self-test
uv run --no-project python -B scripts/colab_probe.py --self-test
uv run --no-project python -B scripts/comfy_workflows.py --self-test
uv run --no-project python -B scripts/rag_gateway.py --self-test
uv run --no-project python -B scripts/comfy_media.py --self-test
uv run --no-project python -B scripts/boot_g4.py --dry-run
COMFYUI_ENABLED=1 MODEL_HF_REPO=jesdga/Qwen4-35B-A3B-Basalt MODEL_NAME=Qwen4-35B-A3B-NVFP4.basalt \
  uv run --no-project python -B scripts/boot_g4.py --dry-run
COMFYUI_ENABLED=1 COMFYUI_PACKS=adult LLAMA_RAG_ENABLED=0 BASALT_KV_DTYPE=nvfp4 \
  MODEL_HF_REPO=nokeepai/Qwen4-35B-A3B-Unbound-Basalt MODEL_NAME=Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt \
  uv run --no-project python -B scripts/boot_g4.py --dry-run
TUNNEL_MODE=ssh SSH_TUNNEL_HOST=your-vps.example.com SSH_TUNNEL_USER=colab-tunnel uv run --no-project python -B scripts/boot_g4.py --dry-run
TUNNEL_MODE=both SSH_TUNNEL_HOST=your-vps.example.com SSH_TUNNEL_USER=colab-tunnel uv run --no-project python -B scripts/boot_g4.py --dry-run

# 2. 在项目工作目录准备 .env（参考 resources/env.example）
#    - TUNNEL_MODE=cf  需准备 cf-tunnel.token（chmod 600）
#    - TUNNEL_MODE=ssh 需准备 ssh-tunnel.key（chmod 600）及可选 ssh-tunnel.known_hosts
# 3. 部署当前实例
COLAB_MANAGED_INSTANCE=1 COLAB_WORKDIR="$PWD" COLAB_ACCOUNT=acc2 COLAB_SESSION=g4_beta ./scripts/start_g4.sh

# 4. 日常一键巡检与热重启：
COLAB_WORKDIR="$PWD" ./scripts/ctl_g4.sh status
COLAB_WORKDIR="$PWD" ./scripts/ctl_g4.sh restart-basalt
```

完整步骤与参数说明见 [SKILL.md](./SKILL.md)。
