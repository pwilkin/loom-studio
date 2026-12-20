#!/usr/bin/env bash
# Start loom-studio. Usage: ./run.sh [port] [host]
#   host defaults to 127.0.0.1 (local only); use 0.0.0.0 for LAN access.
set -euo pipefail
data=$(realpath -m -- "${LOOM_STUDIO_VAR:-$(dirname "$0")/var}")
export LOOM_STUDIO_VAR="$data"
cd "$(dirname "$0")"
PORT="${1:-8090}"
HOST="${2:-127.0.0.1}"
umask 077
mkdir -p "$data"
if [[ -f "$data/server.pid" ]] && kill -0 "$(cat "$data/server.pid")" 2>/dev/null; then
  echo "loom-studio already running (pid $(cat "$data/server.pid"))"
  exit 0
fi
args=(--port "$PORT" --host "$HOST" --mcp-port "${LOOM_STUDIO_MCP_PORT:-8766}")
case "${LOOM_STUDIO_MCP_ACCESS:-edit}" in
  read) args+=(--mcp-read-only) ;;
  edit) ;;
  gpu) args+=(--mcp-allow-gpu) ;;
  *) echo "Use read, edit or gpu for LOOM_STUDIO_MCP_ACCESS" >&2; exit 1 ;;
esac
setsid nohup python3 -u server/app.py "${args[@]}" \
  >> "$data/server.log" 2>&1 < /dev/null &
echo $! > "$data/server.pid"
sleep 1
if kill -0 "$(cat "$data/server.pid")" 2>/dev/null; then
  echo "loom-studio: http://${HOST}:${PORT} (pid $(cat "$data/server.pid"))"
  tail -n 5 "$data/server.log" | grep -E "^LAN:|^note:|^MCP:" || true
else
  echo "failed to start; see $data/server.log" >&2
  exit 1
fi
