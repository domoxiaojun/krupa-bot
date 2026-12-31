# syntax=docker/dockerfile:1.7
# Stage 1: Build static Go binary (~10 MB)
FROM golang:1.24-bookworm AS builder
WORKDIR /src
COPY go.mod ./
COPY cmd ./cmd
COPY internal ./internal
COPY skill/catalog.go ./skill/
COPY skill/scripts/model_catalog.json ./skill/scripts/
RUN --mount=type=cache,target=/root/.cache/go-build \
    CGO_ENABLED=0 go build -tags timetzdata -trimpath -ldflags="-s -w" -o /out/g4bot ./cmd/g4bot

# Stage 2: Minimal Debian runtime with google-colab-cli + colab-ext + bundled skill
FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive \
    COLAB_TOKEN_STORAGE=file \
    PATH="/root/.local/bin:${PATH}"

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean && \
    apt-get update -qq && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    openssh-client \
    openssh-server \
    procps \
    python3 \
    && rm -rf /etc/ssh/ssh_host_* \
    && useradd --no-create-home --shell /usr/sbin/nologin --password '*' forward

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /usr/local/bin/

ARG GOOGLE_COLAB_CLI_VERSION=0.8.1
ARG JUPYTER_KERNEL_CLIENT_VERSION=0.9.0

# Heavy third-party toolchain layer: kept independent of local patch-colab-cli.py edits.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv tool install --with "jupyter-kernel-client==${JUPYTER_KERNEL_CLIENT_VERSION}" "google-colab-cli==${GOOGLE_COLAB_CLI_VERSION}" && \
    git clone https://github.com/deluxebear/colab-ext.git /opt/colab-ext && \
    git -C /opt/colab-ext checkout --detach 980a39748badc3168a5af8734b2467351bdafcbc && \
    rm -rf /opt/colab-ext/.git && \
    COLAB_PY="$(head -n1 /root/.local/bin/colab | sed -n 's/^#![[:space:]]*//p' | awk '{print $1}')" && \
    SITE_DIR="$("$COLAB_PY" -c 'import site; print(site.getsitepackages()[0])')" && \
    python3 /opt/colab-ext/install.py --site-dir "$SITE_DIR"

COPY deploy/patch-colab-cli.py /tmp/patch-colab-cli.py
RUN COLAB_PY="$(head -n1 /root/.local/bin/colab | sed -n 's/^#![[:space:]]*//p' | awk '{print $1}')" && \
    SITE_DIR="$("$COLAB_PY" -c 'import site; print(site.getsitepackages()[0])')" && \
    "$COLAB_PY" /tmp/patch-colab-cli.py --site-dir "$SITE_DIR" && \
    rm -f /tmp/patch-colab-cli.py && \
    colab ext doctor

WORKDIR /app
COPY skill /app/skill
COPY --chmod=755 deploy/tunnel-receiver.sh /app/tunnel-receiver
COPY --from=builder /out/g4bot /app/g4bot

RUN chmod +x /app/g4bot /app/skill/scripts/*.sh /app/skill/scripts/*.py && \
    mkdir -p -m 700 /data/workdir /root/.config/colab-cli

EXPOSE 18092

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD ["sh", "-c", "port=\"${HTTP_LISTEN##*:}\"; case \"$port\" in \"\"|*[!0-9]*) port=18092;; esac; curl --noproxy '*' -fsS \"http://127.0.0.1:${port}/healthz\" || exit 1"]

ENTRYPOINT ["/app/g4bot"]
