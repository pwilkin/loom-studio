#!/usr/bin/env bash
# Headless smoke tests for loom-studio. Requires the server on :8090
# (start with ./run.sh) and google-chrome.
set -euo pipefail
cd "$(dirname "$0")/.."

CHROME="${CHROME:-google-chrome}"
BASE="${LOOM_STUDIO_URL:-http://127.0.0.1:8090}"

echo "== parser unit tests =="
python3 tests/test_ir_parser.py 2>&1 | tail -3

echo "== graph semantics tests =="
python3 tests/test_graph.py 2>&1 | tail -3

echo "== server check =="
curl -sf "$BASE/api/packages" > /dev/null || {
  echo "server not running on $BASE — start it with ./run.sh" >&2; exit 1; }

run_headless() {
  local hash="$1" budget="${2:-30000}"
  timeout 240 "$CHROME" --headless --no-sandbox --disable-gpu \
    --virtual-time-budget="$budget" --dump-dom "$BASE/$hash" 2>/dev/null \
    | grep -o '<div id="smokeResult">[^<]*' | sed 's/<div id="smokeResult">//'
}

echo "== UI smoke =="
out="$(run_headless '#smoke')"
echo "$out"
echo "$out" | grep -q "SMOKE ERROR" && { echo "UI SMOKE FAILED" >&2; exit 1; }
echo "$out" | grep -q "kernelItem rect: 218x8" && {
  echo "LAYOUT REGRESSION: kernel items collapsed" >&2; exit 1; }

echo "== kernel drill-down navigation =="
out="$(run_headless '#view-gdn' 30000)"
echo "$out"
echo "$out" | grep -q "GDN ERROR" && { echo "KERNEL NAV FAILED" >&2; exit 1; }
echo "$out" | grep -q "L1:.*if live" || { echo "zoom into if live failed" >&2; exit 1; }
echo "$out" | grep -q "rich if boxes: 1" || { echo "rich if box missing" >&2; exit 1; }
echo "$out" | grep -q "L2:.*bands: 1" || { echo "if-group band missing" >&2; exit 1; }
echo "$out" | grep -q "L2:.*for c" || { echo "zoom into for loop failed" >&2; exit 1; }
echo "$out" | grep -q "L3:.*for c" || { echo "zoom into for loop failed" >&2; exit 1; }

echo "== if-then-else one-box display =="
out="$(run_headless '#view-ifbox' 30000)"
echo "$out"
echo "$out" | grep -q "IFBOX ERROR" && { echo "IF BOX FAILED" >&2; exit 1; }
echo "$out" | grep -q "rich: 1 boxes, sections: then · 116 ops" || {
  echo "rich if box sections regressed" >&2; exit 1; }
echo "$out" | grep -q "bands: 2 (then,else)" || {
  echo "then/else bands regressed" >&2; exit 1; }

echo "== identical-layer grouping =="
out="$(run_headless '#view-layers3' 40000)"
echo "$out"
echo "$out" | grep -q "LAYERS ERROR" && { echo "LAYER GROUPING FAILED" >&2; exit 1; }
echo "$out" | grep -q "grid: 14 boxes, 8 layer groups" || {
  echo "layer grouping regressed (expected 14 boxes / 8 groups)" >&2; exit 1; }
echo "$out" | grep -q "group ×30: 30 member boxes" || {
  echo "layer group member grid failed" >&2; exit 1; }
echo "$out" | grep -q "back1:.*30 identical layers" || {
  echo "back-nav nodes->group failed" >&2; exit 1; }
echo "$out" | grep -q "back2:.*14 boxes" || {
  echo "back-nav group->grid failed" >&2; exit 1; }

echo "== inlined arithmetic expressions =="
out="$(run_headless '#view-expr' 30000)"
echo "$out"
echo "$out" | grep -q "EXPR ERROR" && { echo "EXPRESSIONS FAILED" >&2; exit 1; }
echo "$out" | grep -q "boxes: 56 ops, 22 expressions" || {
  echo "expression inlining regressed (expected 56 ops / 22 expressions)" >&2; exit 1; }
echo "$out" | grep -q "inspector:.*expression" || {
  echo "expression inspector failed" >&2; exit 1; }
echo "$out" | grep -q "ops merged" || {
  echo "expression chain merge failed" >&2; exit 1; }
echo "$out" | grep -q "inline: 31 boxes" || {
  echo "inline notation regressed (expected 31 inline boxes)" >&2; exit 1; }
echo "$out" | grep -q "inline:.*sample: .*\[" || {
  echo "inline subscript notation missing" >&2; exit 1; }
echo "$out" | grep -q "cmp inline: 10" || {
  echo "comparison inlining regressed (expected 10 cmp inline boxes)" >&2; exit 1; }

echo "== func.call click-through =="
out="$(run_headless '#view-func' 40000)"
echo "$out"
echo "$out" | grep -q "FUNC ERROR" && { echo "FUNC CLICK-THROUGH FAILED" >&2; exit 1; }
echo "$out" | grep -q "A1: inspector button=true" || {
  echo "open-function inspector button missing" >&2; exit 1; }
echo "$out" | grep -q "A2: function @g_gdn_span" || {
  echo "kernel->func drill via inspector button failed" >&2; exit 1; }
echo "$out" | grep -q "crumb: g_gdn_conv_commit&gt;g_gdn_span | stack=1" || {
  echo "caller-chain breadcrumb missing after drill" >&2; exit 1; }
echo "$out" | grep -q "B2: function @g_k_scale_minimum" || {
  echo "func->func double-click drill failed" >&2; exit 1; }
echo "$out" | grep -q "g_k_metadata&gt;g_k_scale_minimum | stack=2" || {
  echo "3-level caller chain missing" >&2; exit 1; }
echo "$out" | grep -q "B4 back2: function @g_q4_k_icodes" &&
  echo "$out" | grep -q "B4 back2:.*stack=0" || {
  echo "back navigation down the caller chain failed" >&2; exit 1; }
echo "$out" | grep -q "B6 crumbJump: function @g_q4_k_icodes" || {
  echo "breadcrumb segment jump failed" >&2; exit 1; }

echo "== bench flow (GPU, ~1 min) =="
out="$(run_headless '#view-bench' 180000)"
echo "$out"
echo "$out" | grep -q "BENCH ERROR" && { echo "BENCH FLOW FAILED" >&2; exit 1; }
echo "$out" | grep -q "capture rc=0" || { echo "capture failed" >&2; exit 1; }
echo "$out" | grep -q "verify rc=0" || { echo "verify failed" >&2; exit 1; }

echo "ALL SMOKE TESTS PASSED"
