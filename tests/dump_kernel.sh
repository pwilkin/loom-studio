#!/bin/bash
# usage: dump_kernel.sh <kernel-name> [extra ~parts...]
NAME="$1"; shift
HASH="#view-kernel=$NAME"
for p in "$@"; do HASH="$HASH~$(python3 -c "import urllib.parse,sys;print(urllib.parse.quote(sys.argv[1]))" "$p")"; done
google-chrome --headless --no-sandbox --disable-gpu --virtual-time-budget=15000 --dump-dom "http://127.0.0.1:8090/$HASH" 2>/dev/null | python3 -c '
import sys, re
html = sys.stdin.read()
crumb = re.search(r"id=\"crumb\"[^>]*>(.*?)</", html, re.S)
print("CRUMB:", re.sub(r"<[^>]+>|\s+", " ", crumb.group(1)).strip() if crumb else "?")
ops = len(re.findall(r"class=\"kernel-op", html))
cont = len(re.findall(r"class=\"kcontainer", html))
runs = len(re.findall(r"kcontainer run", html))
print(f"op-boxes={ops} containers={cont} runs={runs}")
for m in re.finditer(r"<g[^>]*>(?:(?!</g>).)*?kcontainer(?:(?!</g>).)*?</g>", html, re.S):
    txt = re.sub(r"<[^>]+>", " ", m.group(0))
    txt = re.sub(r"\s+", " ", txt).strip()
    kind = "RUN " if "kcontainer run" in m.group(0) else "box "
    print(f"  {kind}: {txt[:160]}")
'
