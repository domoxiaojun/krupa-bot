# VPS 的 HTTPS 站点转发片断：宿主机回环 18090 映射到 g4bot 容器的 SSH 反向转发端口。
location ^~ /v1/ {
    proxy_pass http://127.0.0.1:18090;
    proxy_http_version 1.1;
    proxy_set_header Host 127.0.0.1;
    proxy_set_header Connection "";

    # Authorization、x-api-key 和 anthropic-version 随原请求转发。
    client_max_body_size 64m;
    proxy_buffering off;
    proxy_cache off;
    proxy_read_timeout 600s;
}
