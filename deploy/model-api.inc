# 1Panel / OpenResty 站点反代片断（可直接保存为站点 proxy/colab-model-api.conf）
# 宿主机 127.0.0.1:18090 映射到 g4bot 容器的 SSH 反向转发端口（-> Colab 127.0.0.1:18060 rag_gateway）。
# 性能优化提示：可在 http {} 上下文引入同目录 `upstreams-1panel.conf` 并将下方 `127.0.0.1:18092/18090`
# 替换为 `g4bot_backend`/`colab_ssh_tunnel`，复用长连接池避免每请求新建 SSH channel。
#
# 特点：
#   - 不声明 `location /`，不与 1Panel 已有的 `proxy/root.conf`（g4bot /telegram/webhook 等）冲突；
#   - 一次性打通 OpenAI/Anthropic/RAG/媒体 API（/v1/*）、健康检查（/health、/metrics）
#     以及 ComfyUI API / 媒体下载 / WebSocket（/system_stats、/prompt、/history、/view、/upload/、/ws 等）；
#   - 若还希望直接在浏览器通过本域名打开 ComfyUI 完整前端页面（/、/assets/*、/api/*），
#     请参见同目录 `openresty-1panel-full.conf` 将精确的 g4bot 路径分流到 18092、根路径 `/` 回源到 18090。

# 0. 网关用量与密钥控制台（Web UI + Telegram Mini App）
location = /panel {
    return 302 /panel/;
}

# SSE 实时遥测流与流式测速台：关闭缓冲并放宽读超时，确保实时脉冲与打字机零延迟
location = /panel/api/stream {
    proxy_pass http://127.0.0.1:18092;
    proxy_http_version 1.1;
    proxy_set_header Connection "";
    proxy_set_header Host $http_host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    gzip off;
    proxy_buffering off;
    proxy_cache off;
    proxy_connect_timeout 5s;
    proxy_read_timeout 3600s;
    proxy_send_timeout 3600s;
}

location ^~ /panel/api/playground/ {
    proxy_pass http://127.0.0.1:18092;
    proxy_http_version 1.1;
    proxy_set_header Connection "";
    proxy_set_header Host $http_host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    gzip off;
    proxy_buffering off;
    proxy_cache off;
    proxy_connect_timeout 5s;
    proxy_read_timeout 600s;
    proxy_send_timeout 600s;
}

location ^~ /panel/ {
    proxy_pass http://127.0.0.1:18092;
    proxy_http_version 1.1;
    proxy_set_header Connection "";
    proxy_set_header Host $http_host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_connect_timeout 5s;
    proxy_read_timeout 60s;
    proxy_send_timeout 30s;
}

# 0.5 g4bot 状态查询 JSON API（精确匹配优先于下方 /api/.* 正则，防止劫持管理接口并泄露 BOT_API_KEY 到 18090）
location = /api/v1/status {
    limit_except GET {
        deny all;
    }
    proxy_pass http://127.0.0.1:18092;
    proxy_http_version 1.1;
    proxy_set_header Connection "";
    proxy_set_header Host $http_host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_connect_timeout 5s;
    proxy_read_timeout 60s;
    proxy_send_timeout 15s;
}

# 1. OpenAI / Anthropic / RAG / OpenAI 兼容图片与视频生成 API（经 18092 g4bot 网关多 Key 鉴权与用量计量）
location ^~ /v1/ {
    proxy_pass http://127.0.0.1:18092;
    proxy_http_version 1.1;
    proxy_set_header Host $http_host;
    proxy_set_header X-Forwarded-Host $http_host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header Connection "";

    # 支持大上下文、高清 base64/multipart 图像上传与长耗时 LTX-2.5 / Wan 720p 视频渲染
    gzip off;
    client_max_body_size 512m;
    proxy_buffering off;
    proxy_request_buffering off;
    proxy_cache off;
    proxy_connect_timeout 10s;
    proxy_read_timeout 3900s;
    proxy_send_timeout 3900s;
}

# 2. 统一健康检查与 Basalt 指标（/health 无鉴权；/metrics 由网关透传校验）
location = /health {
    proxy_pass http://127.0.0.1:18090;
    proxy_http_version 1.1;
    proxy_set_header Host 127.0.0.1;
    proxy_set_header X-Forwarded-Host $http_host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header Connection "";
    proxy_buffering off;
    proxy_cache off;
    proxy_read_timeout 30s;
}

location = /metrics {
    proxy_pass http://127.0.0.1:18090;
    proxy_http_version 1.1;
    proxy_set_header Host 127.0.0.1;
    proxy_set_header X-Forwarded-Host $http_host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header Connection "";
    proxy_buffering off;
    proxy_cache off;
    proxy_read_timeout 30s;
}

# 3. ComfyUI WebSocket（无需 http {} 级 map 变量，兼容任意 OpenResty server {} 片段）
location = /ws {
    proxy_pass http://127.0.0.1:18090;
    proxy_http_version 1.1;
    proxy_set_header Host 127.0.0.1;
    proxy_set_header X-Forwarded-Host $http_host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";

    proxy_buffering off;
    proxy_cache off;
    proxy_read_timeout 3600s;
    proxy_send_timeout 3600s;
}

# 4. ComfyUI 程序化接口与媒体读取（供 comfy_media.py workflow、/view 下载与浏览器登录页使用；显式排除 /api/v1/status）
location ~ ^/(?:_comfy_auth(?:/.*)?|system_stats|prompt|queue|free|interrupt|view|view_metadata|embeddings|extensions|object_info(?:/.*)?|history(?:/.*)?|upload/.*|models(?:/.*)?|api/(?!v1/status(?:/|$)).*|rerank|reranking|embedding|props|slots|tokenize|detokenize|userdata(?:/.*)?|internal(?:/.*)?|users(?:/.*)?)$ {
    proxy_pass http://127.0.0.1:18090;
    proxy_http_version 1.1;
    proxy_set_header Host 127.0.0.1;
    proxy_set_header X-Forwarded-Host $http_host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header Connection "";

    gzip off;
    client_max_body_size 512m;
    proxy_buffering off;
    proxy_request_buffering off;
    proxy_cache off;
    proxy_connect_timeout 10s;
    proxy_read_timeout 3900s;
    proxy_send_timeout 3900s;
}
