# VPS 的 HTTPS 站点转发片断：宿主机回环 18090 映射到 g4bot 容器的 SSH 反向转发端口。
# OpenAI / Anthropic / RAG 模型 API：
location ^~ /v1/ {
    proxy_pass http://127.0.0.1:18090;
    proxy_http_version 1.1;
    proxy_set_header Host 127.0.0.1;
    proxy_set_header X-Forwarded-Host $http_host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header X-Forwarded-Host $http_host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header Connection "";

    # Authorization、x-api-key 和 anthropic-version 随原请求转发。
    client_max_body_size 256m;
    proxy_buffering off;
    proxy_cache off;
    proxy_read_timeout 900s;
}

# 可选同域 ComfyUI 转发（启用 COMFYUI_ENABLED=1 时，在 server {} 中保留精确的 /telegram/webhook /api/v1/status /healthz 后，
# 将以下片断用于根路径，支持浏览器 Cookie 登录与 /ws WebSocket）：
# location / {
#     proxy_pass http://127.0.0.1:18090;
#     proxy_http_version 1.1;
#     proxy_set_header Host 127.0.0.1;
    proxy_set_header X-Forwarded-Host $http_host;
    proxy_set_header X-Forwarded-Proto $scheme;
#     proxy_set_header X-Forwarded-Host $host;
#     proxy_set_header X-Forwarded-Proto $scheme;
#     proxy_set_header Upgrade $http_upgrade;
#     proxy_set_header Connection "upgrade";
#     client_max_body_size 512m;
#     proxy_buffering off;
#     proxy_cache off;
#     proxy_read_timeout 3600s;
#     proxy_send_timeout 3600s;
# }
