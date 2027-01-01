# colab-g4-basalt

独立、可跨项目复用的 Google Colab G4（`NVIDIA RTX PRO 6000 Blackwell`，`sm_120`）部署与运维 Agent Skill（单一真相源位于 `colab-g4-tgbot/skill/`）：以 **HuggingFace `hf_xet` 并行冷启动 + `Basalt main >= 1a30e60d3`（`v0.9.0+` 含 `qwen4exp --kv-pool` 与 DFlash 2 CUDA Graphs，可选预编译包秒启）+ `Qwen4-35B-A3B` 1M 原生上下文 + `--vision 0`（GPU 0 视觉常驻）+ 三模式隧道（`TUNNEL_MODE=cf | ssh | both`）** 提供高稳定推理、RAG、多模态生图/视频与语音服务。

## 核心特点

- **零 Google Drive 依赖（编译与模型下载全并行 + 预编译秒启闭环）**：默认从 HuggingFace（`ukisai/Swift-Qwen4-35B-A3B-Basalt` / `Swift-Qwen4-35B-A3B-MXFP8.basalt`，无审查版 `CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-Basalt`）用 `hf_xet` 拉取模型，并与 `Basalt main`、ComfyUI/Audio 权重下载真正并行重叠；默认 `BASALT_PREBUILT=auto` 自动拉取 `BASALT_PREBUILT_MANIFEST_URL`（滚动 `prebuilt-sm120` Release，或显式 `BASALT_PREBUILT_URL` + `BASALT_PREBUILT_SHA256` / `LLAMA_PREBUILT_*`）经驱动/CUDA/SHA256/功能强校验后跳过源码编译秒启，任一校验失败静默回退源码编译。
- **三模式隧道（`TUNNEL_MODE=cf | ssh | both`）**：`cf` 走 Named Cloudflare Tunnel；`ssh` 反向映射至 VPS `127.0.0.1:18060` 绕开公网与 CF 100s 超时；`both` 同实例双隧道并存。
- **统一单入口网关（全模式常驻 `18060`）**：`rag_gateway.py` 始终常驻 `18060` 负责 `/v1/models` 实时参数富化、Basalt (`18069`) / RAG (`18061`/`18062`) / ComfyUI (`8188`) / Audio (`18063`) 统一分流、WS 进度监听与 300s 停滞僵尸自愈、300s 空闲显存回收、`ComfyUI/output/` 4 GiB LRU 自动清理与 `/health` 活跃度追踪。
- **活跃 8 媒体包 + Qwen3 语音（H3 使用受地区及托管许可限制）**：生图 `qwen_image_unc`、`qwen_image`、`noobai`、`h3_image`；视频 `h3_video`（文生、图生及首尾帧）或 `h3_ref`（多素材）、`wan22_hq`（14B FP16）、`ltx25_unc`（22B v1.1 FP8 带声）；语音 `Qwen3-ASR-1.7B` + `Qwen3-TTS-12Hz-1.7B`（`ondemand`/`resident`）。
- **三层保活 + 算力防漏水**：`keepalive_3layer.py` + `box-keepalive-g4.sh`（10 MiB 日志轮转、失败保卡默认 30m TTL 回收、可选业务空闲自动停机 `COLAB_IDLE_AUTO_STOP_MIN` 与最低 CU 熔断 `COLAB_MIN_CCU_STOP`）。
- **定制视觉安全边界**：默认开启 `--vision 0`（共卡自动切 `--vision dynamic`，**明确不加 `--image-remote-only`**），远端 9 个服务日志全量 10 MiB 轮转。

## 目录结构

```text
skill/
├── SKILL.md                                     # Skill 主指南与标准执行流程
├── README.md                                    # 本说明文档
├── .gitignore                                   # 严禁提交密钥、token 与日志
├── resources/
│   └── env.example                              # 环境变量配置模板（无密钥）
├── references/
│   └── architecture-and-troubleshooting.md      # 并行冷启动、防假就绪、自愈、三层保活与排障
└── scripts/
    ├── _common.sh                               # 统一公共 Shell 库（.env 解析、timeout、curl、noproxy）
    ├── apply_model_preset.sh                    # TG Bot 传入模型预设变量叠加辅助脚本
    ├── ctl_g4.sh                                # 统一运维入口（status/hw/prune-models/restart/rebuild/export-prebuilt/logs/attach-ssh/verify-ssh/smoke）
    ├── package_prebuilt.py                      # sm_120 预编译二进制打包、SHA256 与 Manifest 生成器（含 --self-test）
    ├── start_g4.sh                              # 单账号一键部署、孤儿领养、失败保卡 TTL 与两阶段验收
    ├── stop_g4.sh                               # 优雅停机（manual_stop、停隧道、停会话）
    ├── colab_allocator.py                       # 公开 API 异步分配与兼容接口原请求核对
    ├── colab_adopt.py                           # 明确归属后手动接管网页 G4
    ├── check_smoke_reply.py                     # 冒烟响应正文与 Rerank 分数校验器
    ├── rag_gateway.py                           # 统一 18060 HTTP/WS 网关（含 --self-test）
    ├── audio_server.py                          # Qwen3-ASR + Qwen3-TTS 并发语音微服务（含 --self-test）
    ├── comfy_workflows.py                       # 5 活跃媒体包纯 Python 工作流构造器（含 --self-test）
    ├── comfy_media.py                           # 跨 Agent 通用零依赖 CLI + MCP stdio Server（9 精简工具 + 5 旧名兼容）
    ├── boot_g4.py                               # 远端并行构建/预编译/HF下载、tmux解耦、10MiB日志轮转、--dry-run
    ├── colab_probe.py                           # 单进程快速账号/余额/会话探针（含 --self-test）
    ├── keepalive_3layer.py                      # 三层保活核心（含 --self-test）
    ├── box-keepalive-g4.sh                      # 保活守护进程（含日志轮转、失败保卡 TTL 与空闲止损）
    ├── start-keepalive-g4.sh                    # 多账号互斥幂等启停脚本
    ├── grab_g4_dual.sh                          # 历史双账号迁移兼容入口
    └── bench_agent.py                           # Agent 性能与质量门禁基准测试脚本
```

## 快速开始

```bash
# 1. 本地零依赖自检
uv run --no-project python -B scripts/keepalive_3layer.py --self-test
uv run --no-project python -B scripts/colab_probe.py --self-test
uv run --no-project python -B scripts/comfy_workflows.py --self-test
uv run --no-project python -B scripts/rag_gateway.py --self-test
uv run --no-project python -B scripts/audio_server.py --self-test
uv run --no-project python -B scripts/comfy_media.py --self-test
BASALT_KEY=ci-dummy PUBLIC_HOST=ci.example.invalid TUNNEL_MODE=cf uv run --no-project python -B scripts/boot_g4.py --dry-run

# 2. 部署与日常运维
COLAB_MANAGED_INSTANCE=1 COLAB_WORKDIR="$PWD" COLAB_ACCOUNT=acc1 COLAB_SESSION=g4_unbound ./scripts/start_g4.sh
COLAB_WORKDIR="$PWD" ./scripts/ctl_g4.sh status
COLAB_WORKDIR="$PWD" ./scripts/ctl_g4.sh restart-basalt
```

完整步骤与参数说明见 [SKILL.md](./SKILL.md)。
