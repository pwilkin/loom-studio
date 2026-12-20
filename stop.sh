#!/usr/bin/env bash
# Stop loom-studio. Usage: ./stop.sh
set -euo pipefail
data=$(realpath -m -- "${LOOM_STUDIO_VAR:-$(dirname "$0")/var}")
export LOOM_STUDIO_VAR="$data"
cd "$(dirname "$0")"
if [[ -f "$data/server.pid" ]]; then
  PID="$(cat "$data/server.pid")"
  if kill -0 "$PID" 2>/dev/null; then
    kill "$PID" && echo "stopped loom-studio (pid $PID)"
  else
    echo "not running (stale pid file)"
  fi
  rm -f "$data/server.pid"
else
  echo "no pid file; nothing to stop"
fi
