#!/usr/bin/env bash
# Offline installer checks. No sockets or external model files required.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .synagent/scratch/install
work=$(mktemp -d "$PWD/.synagent/scratch/install/test.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export HOME="$work/mock home" TMPDIR="$work"
prefix="$HOME/.local"
./install.sh
base="$prefix/share/loom-studio"
"$prefix/bin/loom-studio" --help
test -s "$base/app/examples/pulse/pulse.loom"
test -s "$base/app/server/starter/LICENSE"
test ! -e "$base/app/var"
mkdir -p "$base/var"
echo preserved >"$base/var/test"
./install.sh --prefix "$prefix"
grep -qx preserved "$base/var/test"
mkdir -p "$work/conflict/bin"
echo unrelated >"$work/conflict/bin/loom-studio"
if ./install.sh --prefix "$work/conflict"; then exit 1; fi
grep -qx unrelated "$work/conflict/bin/loom-studio"
