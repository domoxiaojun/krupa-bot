# 架构设计、三层保活、HF 并行冷启动与故障排查

## 1. HuggingFace `hf_xet` 并行冷启动（零 Google Drive 依赖）

- **默认行为（`MODEL_SOURCE=hf`，`COLAB_MOUNT_DRIVE=0`）**：
  - `start_g4.sh` 默认跳过 `colab drivemount`，新账号仅需 `colab account add --no-drive` 即可直接抢 G4；
  - `boot_g4.py` 使用 `ThreadPoolExecutor(max_workers=8)` **全阶段并行重叠**运行编译、依赖安装与模型下载：
    1. **预编译秒启闭环（零编译省 ~4 分钟）**：默认 `BASALT_PREBUILT=auto` 按“手动 `BASALT_PREBUILT_URL`+`SHA256` → 自动发现 `BASALT_PREBUILT_MANIFEST_URL`（单飞缓存，默认指向 `prebuilt-sm120` Release，校验域名白名单 + 架构覆盖 + 驱动版本 + `libcublas.so.<major>` 可加载 + SHA256 + 防穿越解包 + `basalt --help`/`llama-server --version` 探测）→ Drive 缓存 → 源码编译”的顺序自动降级；可通过 `.github/workflows/build-prebuilt.yml`（云端 `ubuntu-24.04` + CUDA 13.0 自动编译发布）或 `ctl_g4.sh export-prebuilt --publish`（从在线 G4 导出）刷新预编译资产；源码路径编译 `jesdga95/basalt` `main >= 0a7208ec7`（`v0.11.0+`，含 `qwen4exp;museglimmer` 多架构、PR `#4057` 核融合、单槽宽验证与 `--kv-pool` 预留 KV 池，目标 `sm_120`）；
    2. 通过 `huggingface_hub[hf_xet]` 并发预检并拉取主模型（支持 8 套公开预设：Swift 正常版、Swift-Heretic 无审查、Swift-Heretic Dual-Cyber v4 逆向安全版、以及 Meta Muse Glimmer 1.5 30B 原版 / Unbound 无审查 19.3G 稠密版）与 ComfyUI/Audio 权重（均走 `hf_xet` + stall watchdog），并拉取静态 `cloudflared`；
    3. 所有 9 个远端服务日志统一采用 10 MiB 自动轮转（保留 `.1`），且对 `comfyui.log` 的 tqdm `\r` 刷新做 1s 节流防止打满 NVMe。
  - 下载前会通过 HEAD 检查 `X-Linked-Size` / `Content-Length`，本地已存在同大小模型时直接跳过重复下载；若开启 `COLAB_MOUNT_DRIVE=1`，编译后的 `basalt-main-<sha>-sm120.tar.gz` 还会通过 `.tmp -> fsync -> os.replace -> sync` 原子回存 Drive。
- **回退 Drive（`MODEL_SOURCE=drive` 或 `auto`）**：若需使用未上传 HuggingFace 的私有 Drive 模型，可设 `MODEL_SOURCE=drive`；拷贝过程每 25% 输出进度日志，防止长时间静默被误判卡死。

---

## 2. 三模式隧道架构（`TUNNEL_MODE=cf` / `ssh` / `both`）

本 Skill 统一抽象了 `TUNNEL_MODE` 与自动推导的 `ENDPOINT_URL`，上层抢占、验收、保活、热重启与日志脚本均无感切换（`both` 模式下同时保持 `cf-tunnel` 与 `ssh-tunnel` 两个 `tmux` 会话，且在 Phase 2 验收中同时校验 Cloudflare 与反向 SSH 两路端点；`bench_agent.py` 使用纯 AST 静态安全求值验收补丁，并通过环境变量/`--api-key-file` 传入密钥以避免命令行泄漏）。

| 维度 | `TUNNEL_MODE=cf`（默认） | `TUNNEL_MODE=ssh`（直连 VPS） |
| :--- | :--- | :--- |
| **适用场景** | 需要公网固定 HTTPS 域名给多客户端调用 | 控制端 / 业务在常驻 VPS 上，希望直接用 `http://127.0.0.1:18060` 调用 |
| **远端 `tmux` 会话** | `cf-tunnel`（`cloudflared tunnel --no-autoupdate run`） | `ssh-tunnel`（`run_ssh_tunnel.sh` 守护循环 `ssh -N -R`） |
| **所需凭据文件** | `cf-tunnel.token` | `ssh-tunnel.key`（`0600`）+ 可选 `ssh-tunnel.known_hosts` |
| **默认 `allowed-host`** | `PUBLIC_HOST,127.0.0.1,localhost` | `127.0.0.1,localhost`（自动保序补齐） |
| **默认验收端点 `ENDPOINT_URL`** | `${PUBLIC_URL}`（如 `https://your-domain`） | `http://127.0.0.1:${SSH_TUNNEL_REMOTE_PORT}`（默认 `http://127.0.0.1:18060`） |
| **主要优势** | 免 VPS 中转、自带 TLS | 不暴露公网入口、零 Cloudflare 100s 超时/大包限制、延迟更低 |

### `TUNNEL_MODE=ssh` 实现要点与 VPS `sshd_config` 推荐

- **自动清理旧模式**：同一台 Colab 切换 `TUNNEL_MODE` 时，`boot_g4.py` 会在非 `--restart-basalt-only` 启动时自动清理另一模式的 tmux 会话和残留进程，防止双隧道并存。
- **防僵死与稳定门禁**：`run_ssh_tunnel.sh` 启用 `BatchMode=yes`、`ExitOnForwardFailure=yes`、`IdentitiesOnly=yes`、`ServerAliveInterval=30`、`ServerAliveCountMax=3`，断线后默认每 `3` 秒自动重连；`boot_g4.py` 在写 `.boot_ready` 前会验证 `ssh` 子进程连续 `3` 秒存活，避免认证失败或端口被占闪退导致误判就绪。
- **VPS `/etc/ssh/sshd_config` 推荐配置**（尤其重要，避免旧会话僵死导致新 Colab 实例 `-R` 绑定端口失败）：
  ```text
  AllowTcpForwarding remote
  ClientAliveInterval 30
  ClientAliveCountMax 3
  ```
- **VPS 专用账号 `~/.ssh/authorized_keys` 最小权限示例**：
  ```text
  restrict,port-forwarding,permitlisten="127.0.0.1:18060" ssh-ed25519 AAAA... colab-tunnel
  ```

---

## 3. 两阶段就绪验证（`.boot_ready` + `BOOT_NONCE`，防旧隧道假就绪）

当从 `acc2` 切换到 `acc1`（或短时间内重建同域名 Named Tunnel / 同端口 SSH 反向隧道）时，旧隧道边缘连接或 VPS 端口释放可能存在数秒延迟，直接轮询端点容易打到旧机器而误判新实例已上线。

- 每次启动前 `start_g4.sh` 生成唯一的 `BOOT_NONCE` 并清除旧 `/content/work/.boot_ready`；
- `boot_g4.py` 在确认本机 `127.0.0.1:18060/health` `loaded=true` 且隧道进程（`cf-tunnel` 存活或 `ssh-tunnel` 连续 3s 稳定建连）就绪后，才原子写入含当前 `nonce` 与 `tunnel_mode` 的 `/content/work/.boot_ready`；
- `start_g4.sh` **Phase 1** 先核对远端 `.boot_ready` 中的 `nonce` 与本次一致，**Phase 2** 再探测 `${ENDPOINT_URL}/v1/models` 并运行 `401/200` + OpenAI + Anthropic 端到端冒烟测试。

### 3.1 常驻网关与 `/v1/models` 真实参数自动补全

- `boot_g4.py` 在所有模式（纯 LLM / 仅 RAG / 方案 A / 方案 B）下均将 `Basalt` 固定在 `127.0.0.1:18069`，并将 `rag_gateway.py` 常驻于对外端口 `127.0.0.1:18060`，同时原子写入非敏感元数据 `/content/work/instance_meta.json`（仅记录模型来源、权重文件名、上下文/KV/预留配额、RAG 配置与 ComfyUI 套餐，绝不包含任何密钥）。
- `rag_gateway.py` 对 `GET/HEAD /v1/models` 与 `GET/HEAD /v1/models/{id}` 实施非破坏性自动补全：
  - **Basalt 主模型**：保留原始 `id`/`created`/`status`/`meta`/`architecture`/`reasoning`/`basalt`，补充 `max_model_len`、`context_length`、`default_sampling`、`capabilities`、`endpoints`、`weights`（`name`/`architecture`/`file` 仅基名/`hf_repo`/`quantization`/`ple_quantization`/`variant`/`size_bytes`，由 `.basalt` v2 头部与 `/props`+`/metrics` 自动解析）以及 `basalt` 运行时参数（`elastic_kv_ceiling`、`expert_slots`/`expert_total`/`expert_spill`、`spec_max_tokens`、`vram_reserve_mib`/`ram_reserve_mib`、`gpu_name`/`gpu_vram_total_mib`/`cuda_version`）；
  - **RAG 模型（`qwen3-embed` / `qwen3-rerank`）**：融合 llama.cpp `/v1/models` + `/props` + `instance_meta.json`，补充 `task`、`dimensions`（仅 embed）、`context_length`/`max_model_len`、`weights`、`llamacpp`（`slots`/`pooling`/`profile`/`batch_size`/`ubatch_size`）；
  - **ComfyUI 媒体模型**：基于当前激活套餐与实时 `/system_stats` + `/models/*` 探测补充 `task`、`default_for`、`aliases`、`architecture`（如 `wan2.2-hq` 无 T2I 协同包时自动降级为仅 `image` 输入）、`capabilities`、`parameters`（默认分辨率/步数/CFG/FPS/帧规则）、`comfyui`（`assets_ready`/`loras_available`/`reserve_vram_gib`/`idle_unload_sec`）；
  - **性能与安全边界**：同步维护顶层 `models` 与 `data` 一致；使用单飞 TTL 缓存（按 Basalt `(id, created, loaded)` 键控，热重启立即失效）；当 Basalt 处于 `loading`/`asleep` 时跳过 `/props` 防阻塞；每个辅助探测独立限时 fail-open（`1.2s`/`1.4s`）；严格过滤宿主机完整路径与密钥。

---

## 4. Colab 三层独立保活与沙盒冻结监测

仅靠 `colab exec` 或维持 SSH 连接仍会在约 90–180 分钟后触发 Colab 空闲回收。[keepalive_3layer.py](../scripts/keepalive_3layer.py) 同时维持三层独立状态：

| 层级 | 检测机制 | 对应动作 |
| :--- | :--- | :--- |
| **Layer 1：TFE 隧道前端** | `LastActiveTime` 计时器 | 请求 `GET /tun/m/<endpoint>/keep-alive/?authuser=0`（携带 `X-Colab-Tunnel: Google`） |
| **Layer 2：Proxy Token 续期** | `runtimeProxyInfo.token`（有效期 3600s） | 查 `/tun/m/assignments`，距过期 ≤15 分钟内加 `StateStore` 排他锁原子更新 `sessions.json` |
| **Layer 3：Jupyter Kernel** | `last_activity` 活动时间 | 先查 `/api/kernels/<id>`：`busy` 时跳过（`busy_skip`）；`idle` 时静默 `execute("pass", silent=True, store_history=False)` 并 `stop(shutdown_kernel=False)` |

### 沙盒休眠观测与应对

- [box-keepalive-g4.sh](../scripts/box-keepalive-g4.sh) 在每轮循环记录执行耗时 `run_ms` 与相邻两轮实际间隔 `wall_gap_sec`。若在云端 bot 沙盒（如 grok bot）中运行时出现 `wall_gap_sec > INTERVAL_SEC + 120`，日志会打印 `WARN sandbox_freeze_suspected`，提示沙盒发生了挂起/降频。
- 如所在沙盒无交互时会长时间休眠，建议通过周期 cron 每 5 分钟执行一次幂等的 `start-keepalive-g4.sh`，或将 `keepalive_3layer.py` + 凭据放到永不休眠的常驻主机 / Docker 容器中定时执行。

---

## 5. `tmux` 解耦热重启与 20 小时回收自愈

- `boot_g4.py` 将服务分别托管在独立 `tmux` 会话 `basalt-server` 与隧道会话（`cf-tunnel` 或 `ssh-tunnel`）中，退出码 `0` 后即返回，不作为父进程绑死两者。
- 改完 `.env` 后可直接热重启推理进程而不掉隧道：

```bash
COLAB_WORKDIR="$PWD" ./scripts/ctl_g4.sh restart-basalt
```

- 在 `.env` 设置 `COLAB_KEEPALIVE_AUTO_REGRAB=1` 后，若发生约 20 小时容器硬回收且无 `$WORKDIR/logs/manual_stop`，保活脚本在连续确认会话消失后会自动拉起 `start_g4.sh` 重建；使用 `stop_g4.sh` 停机时会写 `logs/manual_stop` 防止误重抢。

---

## 6. 常见故障排查速查

| 现象 | 常见根因 | 处置方法 |
| :--- | :--- | :--- |
| 日志出现 `WARN sandbox_freeze_suspected` | 运行保活的 bot 沙盒被挂起或宿主机休眠 | 加外部 5 分钟 cron 拉起，或迁至常驻 VPS / Docker 定时跑 `keepalive_3layer.py` |
| HF 下载私有模型 401/403 | 仓库需要授权 Token | 在 `.env` 设置 `HF_TOKEN=hf_...`（`chmod 600`） |
| 思考输出约 500 tokens 被截断 | 未关闭 `--answer-room auto` | 确认 `BASALT_ANSWER_ROOM=0` |
| `top_k: 20` 等采样参数报错 400 | 未开启 `--more-samplers on` | 确认 `BASALT_MORE_SAMPLERS=on` |
| Tunnel 返回 400/403 Host 错误 | `allowed-host` 未包含当前访问域名或 Host 头 | `cf` 模式检查 `.env` `ALLOWED_HOSTS` 是否包含 `PUBLIC_HOST`；`ssh` 模式确认含 `127.0.0.1,localhost` |
| 两台 G4 同时连同一个 Named Tunnel | 切换账号前未停旧隧道 | 始终通过 `stop_g4.sh`（先杀远端隧道再 `colab stop`）停机 |
| `ssh-tunnel` 报错 `remote port forwarding failed for listen port 18060` | VPS 上旧的僵死 `sshd` 会话仍占着 `18060`，或 `sshd_config` 禁用了端口转发 | 检查 VPS `sshd_config` 设置 `AllowTcpForwarding remote` 与 `ClientAliveInterval 30`；在 VPS 用 `ss -lntp \| grep 18060` 清理残留旧 `sshd` 进程 |
| `ssh-tunnel` 报错 `Host key verification failed` | 启用了 `SSH_TUNNEL_STRICT_HOST_KEY=yes` 但 `ssh-tunnel.known_hosts` 缺失或过期 | 用 `ssh-keyscan -p <PORT> -H <HOST> > ssh-tunnel.known_hosts` 更新主机公钥文件 |
| `SERVICE_DISABLED` / `USER_PROJECT_DENIED` | 公开 API 项目未启用 / 账号无权使用 | 确认 `COLAB_ALLOC_PROJECT` 对应项目开启 `colaboratory.googleapis.com` 且授予用户调用权限。只在未指定项目、auto 预检明确未启用时回退。 |
| `NO_RUNTIMES` / HTTP 503 | 前者为明确容量不足，后者不确定 | 观察 `phase=SAME_NBH` 或 `OPERATION_WAIT`。`REGISTRATION_PENDING` / `RUNTIME_LOOKUP` 可能已计费，先核对 Google 管理会话。禁止直接删除 `logs/allocation_request.json` 或用其他引擎重复创建。 |
| `G4_ALLOC_PAUSED` | 连续 5 次快速返回 503，或检测到明确访问限制、探测认证失败 | 任务已暂停，值班任务当天不再重试。登录 Colab 检查提示和会话，确认恢复后再手动部署。成功部署后清除当前实例的 `logs/allocation_paused` 标记。标记仅阻止对应账号自动重抢，已有会话保活和下一个值班日的计划不受影响。 |
| 查看日志报 `Session '<name>' not found` / `NO_ACTIVE_SESSION` | 当前账号没有活动 Colab 会话（尚未抢占或已释放） | 这是无会话时的预期状态；Telegram 日志页会直接提示并给出「🚀 抢占部署」按钮，先部署抢占 G4 后再读取远端日志 |
| 外部图片 URL 在公网调用被拒绝 | 通过 Cloudflare Tunnel 进入的请求被 Basalt 判为 remote | 客户端优先传 `data:` base64 图片块，或通过 `BASALT_EXTRA_ARGS="--image-url-host <host>"` 放行指定域名（本 Skill 不加 `--image-remote-only`） |
| `FATAL: Command '[…/opt/envs/qwen-tts/bin/python -c import torch, soundfile, qwen_tts…]' timed out after 60 seconds` | 冷启动 8 路并行安装/下载时，新建 venv 首次冷 `import torch` 读盘超过固定 60s；旧逻辑还会被 uv 无视 `--system-site-packages` 重复装入 torch+CUDA（~3.5 GB/venv）放大耗时 | 已改为 `_probe_venv_python`（每次 300s、超时重试 2 次并打印 `check completed in …s` 耗时），audio venv 改用 pip 优先以真正继承 Colab 系统 torch；重跑时 marker 已写则直接跳过安装 |


## 说明
- `comfy_media.py` 提供 **9 个精简 MCP 工具**（`comfy_status` 含 `include`/`compact` 统一预检、`comfy_video_job` 合并列表/续看/取消、`comfy_generate_image`、`comfy_edit_image`、`comfy_generate_video`、`comfy_extend_video`、`comfy_run_workflow`、`audio_tts`、`audio_stt`，同时透明兼容旧 5 工具名）；默认紧凑 JSON 输出与 512 KiB 内联图预算。
- **ComfyUI / Audio / 孤儿领养可靠性增强**：
  - 未登记的 `[?]` 不是归属证明；仅自动匹配原请求的 endpoint 或公开运行时的精确连接 URL，且必须是 G4。其他实例保持不动。先检查计费和所有权，明确后才手动使用 `colab_adopt.py --endpoint`。
  - `rag_gateway.py` 异步与同步视频均挂载 WS 进度看门狗（300s 无进展中断并触发隔离 `comfy_soft_restart` + 120s 冷却锁）、空闲 300s 显存自动回收（异常自恢复）、`ComfyUI/output/` 4 GiB LRU 自动清理，并在 `/health` 暴露 `last_business_activity_ts` 供可选空闲停机；
  - `audio_server.py` 采用按模型细粒度锁（`resident` 模式 ASR/TTS 真并发）、`select.select` 零泄漏管道超时与 `/free` 鉴权。
