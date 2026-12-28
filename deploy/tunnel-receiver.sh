#!/bin/sh
set -eu
umask 077
# SSH_TUNNEL_PORT: external host port advertised to Colab clients in known_hosts (default 18091).
# SSH_TUNNEL_LISTEN_PORT: in-container sshd listen port (default 18091; match SSH_TUNNEL_PORT in host-network mode).
: "${SSH_TUNNEL_HOST:?set the public DNS name of the container host}"
: "${SSH_TUNNEL_PORT:=18091}"
: "${SSH_TUNNEL_LISTEN_PORT:=18091}"
PORTS_RAW="${SSH_TUNNEL_LISTEN_PORTS:-${SSH_TUNNEL_REMOTE_PORT:-18090}}"
case "$SSH_TUNNEL_HOST" in *[!A-Za-z0-9.-]*|'') echo "[tunnel-receiver] ERROR: invalid SSH_TUNNEL_HOST='$SSH_TUNNEL_HOST'" >&2; exit 2;; esac
case "$SSH_TUNNEL_PORT" in *[!0-9]*|'') echo "[tunnel-receiver] ERROR: invalid SSH_TUNNEL_PORT='$SSH_TUNNEL_PORT'" >&2; exit 2;; esac
case "$SSH_TUNNEL_LISTEN_PORT" in *[!0-9]*|'') echo "[tunnel-receiver] ERROR: invalid SSH_TUNNEL_LISTEN_PORT='$SSH_TUNNEL_LISTEN_PORT'" >&2; exit 2;; esac
case "$PORTS_RAW" in ,*|*,|'') echo "[tunnel-receiver] ERROR: invalid SSH_TUNNEL_LISTEN_PORTS='$PORTS_RAW'" >&2; exit 2;; esac
[ "$SSH_TUNNEL_PORT" -ge 1 ] && [ "$SSH_TUNNEL_PORT" -le 65535 ] || { echo "[tunnel-receiver] ERROR: SSH_TUNNEL_PORT out of range: $SSH_TUNNEL_PORT" >&2; exit 2; }
[ "$SSH_TUNNEL_LISTEN_PORT" -ge 1 ] && [ "$SSH_TUNNEL_LISTEN_PORT" -le 65535 ] || { echo "[tunnel-receiver] ERROR: SSH_TUNNEL_LISTEN_PORT out of range: $SSH_TUNNEL_LISTEN_PORT" >&2; exit 2; }
case "${1:-}" in
  prepare)
    mkdir -p /keys/server /keys/client /run/sshd
    for key in /keys/server/host /keys/client/ssh-tunnel.key; do
        if [ ! -s "$key" ]; then
            rm -f "$key" "${key}.pub"
            ssh-keygen -q -t ed25519 -N '' -f "$key" || { echo "[tunnel-receiver] ERROR: ssh-keygen failed for $key" >&2; exit 2; }
        fi
    done
    ssh-keygen -y -f /keys/client/ssh-tunnel.key >/run/tunnel-authorized
    name="[$SSH_TUNNEL_HOST]:$SSH_TUNNEL_PORT"
    if [ "$SSH_TUNNEL_PORT" = 22 ]; then name=$SSH_TUNNEL_HOST; fi
    printf '%s %s\n' "$name" "$(ssh-keygen -y -f /keys/server/host)" > /keys/client/known_hosts.tmp
    mv /keys/client/known_hosts.tmp /keys/client/ssh-tunnel.known_hosts
    # Public key, readable by sshd while running as the authenticated user.
    chmod 644 /run/tunnel-authorized
    mode_flag="-t"
    ;;
  serve)
    mode_flag=""
    ;;
  *) exit 2 ;;
esac

set --
if [ -n "$mode_flag" ]; then
    set -- "$mode_flag"
else
    set -- -D -e
fi

old_ifs=$IFS
IFS=','
set -f
listen_addresses=''
for raw_p in $PORTS_RAW; do
    p="$(printf '%s' "$raw_p" | tr -d '[:space:]')"
    [ -n "$p" ] || { echo "[tunnel-receiver] ERROR: empty port in SSH_TUNNEL_LISTEN_PORTS='$PORTS_RAW'" >&2; set +f; IFS=$old_ifs; exit 2; }
    case "$p" in *[!0-9]*|'') echo "[tunnel-receiver] ERROR: invalid port '$p'" >&2; set +f; IFS=$old_ifs; exit 2;; esac
    [ "$p" -ge 1 ] && [ "$p" -le 65535 ] || { echo "[tunnel-receiver] ERROR: port out of range '$p'" >&2; set +f; IFS=$old_ifs; exit 2; }
    listen_addresses="${listen_addresses}${listen_addresses:+ }0.0.0.0:${p}"
done
set +f
IFS=$old_ifs
[ -n "$listen_addresses" ] || exit 2

exec /usr/sbin/sshd "$@" -f /dev/null -p "$SSH_TUNNEL_LISTEN_PORT" -h /keys/server/host \
    -o AllowUsers=forward -o AuthorizedKeysFile=/run/tunnel-authorized \
    -o AuthenticationMethods=publickey -o PasswordAuthentication=no -o PermitRootLogin=no \
    -o MaxSessions=0 -o PermitTTY=no -o AllowStreamLocalForwarding=no \
    -o AllowTcpForwarding=remote -o GatewayPorts=clientspecified \
    -o "PermitListen=$listen_addresses" \
    -o ClientAliveInterval=15 -o ClientAliveCountMax=2 \
    -o LoginGraceTime=15 -o MaxAuthTries=2 -o MaxStartups=16:30:64
