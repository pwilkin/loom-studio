#!/usr/bin/env bash
# Install from a checkout or an unpacked source archive. No network access.
set -euo pipefail
case "${1:-}" in
  -h|--help) echo "Usage: ./install.sh [--prefix DIR]  (default: ~/.local)"; exit 0 ;;
  --prefix) [[ $# == 2 && -n "$2" ]] || { echo "Expected --prefix DIR" >&2; exit 2; }; prefix=$2 ;;
  "") prefix="$HOME/.local" ;;
  *) echo "Usage: ./install.sh [--prefix DIR]" >&2; exit 2 ;;
esac
for cmd in python3 setsid nohup realpath mktemp; do
  command -v "$cmd" >/dev/null || { echo "Missing required command: $cmd" >&2; exit 1; }
done
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "Python 3.11 or newer required")'
prefix=$(realpath -m -- "$prefix")
cd "$(dirname "$0")"
base="$prefix/share/loom-studio"
app="$base/app"
bin="$prefix/bin/loom-studio"
if [[ -L "$bin" || -e "$bin" ]]; then
  [[ -L "$bin" && $(readlink "$bin") == "$app/loom-studio" ]] ||
    { echo "Refusing to replace unrelated command $bin" >&2; exit 1; }
fi
if [[ -e "$app" || -L "$app" ]]; then
  [[ ! -L "$app" && -f "$app/.studio-install" && ! "$app" -ef . ]] ||
    { echo "Refusing to replace $app" >&2; exit 1; }
  if [[ -f "$base/var/server.pid" ]] && kill -0 "$(cat "$base/var/server.pid")" 2>/dev/null; then
    echo "Stop the installed server with '$bin stop' before upgrading." >&2
    exit 1
  fi
fi
mkdir -p "$prefix/bin" "$base"
stage=$(mktemp -d "$base/.install.XXXXXXXX")
cleanup() {
  if [[ -d "$stage/previous" && ! -e "$app" ]]; then mv "$stage/previous" "$app"; fi
  rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$stage/app/server/starter"
cp -R static examples "$stage/app/"
cp server/*.py server/*.loom "$stage/app/server/"
cp server/starter/{*.py,LICENSE,README.md} "$stage/app/server/starter/"
cp run.sh stop.sh loom-studio README.md MCP.md "$stage/app/"
chmod +x "$stage/app/"{run.sh,stop.sh,loom-studio}
touch "$stage/app/.studio-install"
LOOM_STUDIO_VAR="$stage/var" python3 -B "$stage/app/server/app.py" --help >/dev/null
if [[ -d "$app" ]]; then mv "$app" "$stage/previous"; fi
mv "$stage/app" "$app"
if [[ ! -L "$bin" ]]; then ln -s "$app/loom-studio" "$bin"; fi
printf 'Installed %s\nStart with "%s" then open http://127.0.0.1:8090/\n' "$bin" "$bin"
if [[ :$PATH: != *:"$prefix/bin":* ]]; then
  printf 'To use the short command, run: export PATH=%q:$PATH\n' "$prefix/bin"
fi
if [[ ! -x "${LOOM_VENV:-$HOME/loom/.venv}/bin/loom-link" ]]; then
  echo "The viewer and editor are ready. Set LOOM_VENV to a Loom SDK environment for benchmarks."
fi
