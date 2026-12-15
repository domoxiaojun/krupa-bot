#!/usr/bin/env bash
# Compatibility entry for callers migrating to independently bound instances.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if (( $# > 1 )); then
  echo '请为每个账号创建独立实例，或每次传入一个账号。' >&2
  exit 2
fi
export COLAB_ACCOUNT="${1:-${COLAB_ACCOUNT:?请指定实例绑定的账号}}"
export COLAB_MANAGED_INSTANCE=1 COLAB_HANDOVER_FROM=''
exec "$SCRIPT_DIR/start_g4.sh"
