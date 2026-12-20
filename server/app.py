"""loom-studio HTTP server — zero-dependency (Python stdlib only).

Serves the static frontend and a JSON API for exploring Loom IR graphs.

API:
  GET  /api/packages                     list discoverable model packages
  GET  /api/files?root=<path>            list .loom files under a root
  GET  /api/summary?file=<path>          file-level summary (programs, kernels)
  GET  /api/graph?file=<p>&command=<n>   command program graph
  GET  /api/kernel?file=<p>&name=<n>     kernel device-body dataflow graph
  GET  /api/source?file=<p>&start=&end=  source lines
  POST /api/bench/prepare                generate a check.case bench module
  POST /api/bench/run                    execute loom-test on a bench module
  GET  /api/bench/goldens                list stored golden results
  POST /api/assistant/chat               queue a question for an MCP client

Run:  python3 server/app.py [--port 8090]
"""

from __future__ import annotations

import json
import os
import sys
import time
import threading
from pathlib import Path
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from graph import FileCache, command_graph, file_summary, kernel_graph  # noqa: E402
import bench  # noqa: E402
import assistant  # noqa: E402
import variants
import projects
import modules
import roofline
import mcp_server
from questions import Questions
import analysis
from ir_parser import parse_text

STUDIO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(STUDIO_ROOT, "static")
VAR_DIR = os.path.abspath(os.environ.get("LOOM_STUDIO_VAR", os.path.join(STUDIO_ROOT, "var")))
SELECTION = {}
QUESTIONS = Questions()

# Roots the server may read .loom files from (env-overridable)
LOOM_SOURCE = os.environ.get("LOOM_SOURCE", os.path.join(os.path.dirname(STUDIO_ROOT), "hrx-system", "loom"))
DEFAULT_ROOTS = [
    os.path.join(STUDIO_ROOT, "examples"),
    os.path.join(LOOM_SOURCE, "models"),
    os.path.expanduser("~/loom/library/model"),
    os.path.expanduser("~/loom/library/motif"),
    os.path.join(LOOM_SOURCE, "docs", "examples"),
]
ALLOWED_ROOTS = [os.path.realpath(p) for p in os.environ.get(
    "LOOM_STUDIO_ROOTS", ":".join(DEFAULT_ROOTS)).split(":") if p]
ALLOWED_ROOTS.append(os.path.realpath(VAR_DIR))

PROJECTS = projects.Registry(Path(VAR_DIR, "projects.json"))
CACHE = FileCache()


def _roots():
    return list(dict.fromkeys([*ALLOWED_ROOTS, *PROJECTS.roots]))

_content_types = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}


def _safe_path(path: str) -> str | None:
    """Resolve path and verify it is under an allowed root."""
    if not path:
        return None
    real = os.path.realpath(os.path.expanduser(path))
    for root in _roots():
        if projects.inside(real, root):
            return real
    return None


_SRC_CACHE: dict[str, tuple[float, list[str]]] = {}


def _program(path):
    resolved = _safe_path(path)
    if not resolved or not resolved.endswith(".loom") or not os.path.isfile(resolved):
        raise ValueError("Choose a Loom file under an allowed root")
    return resolved


def _source_lines(path: str) -> list[str] | None:
    """Whole-file lines, cached by (path, mtime) for lazy chunk serving."""
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    entry = _SRC_CACHE.get(path)
    if entry and entry[0] == mtime:
        return entry[1]
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return None
    if len(_SRC_CACHE) > 8:          # keep the cache small
        _SRC_CACHE.clear()
    _SRC_CACHE[path] = (mtime, lines)
    return lines


def _project(root):
    root = _safe_path(root)
    if not root or not os.path.isdir(root):
        raise ValueError("Choose a folder under a shared project.")
    return projects.Project(root, projects.files(root))


def _links(qs, pf):
    if not qs.get("root"):
        return {}
    project = _project(qs["root"][0])
    if not projects.inside(pf.path, project.root):
        raise ValueError("File is outside this project.")
    links = project.links(pf.path)
    # Send links for this file's declarations and calls only.
    names = {d.name for d in pf.definitions}
    names.update(s.callee for d in pf.definitions for s in d.statements if s.callee)
    return {k: v for k, v in links.items() if k.split(":", 1)[1] in names}


class Handler(BaseHTTPRequestHandler):
    server_version = "LoomStudio/0.1"

    # -- helpers ------------------------------------------------------------
    def _send_json(self, obj, status: int = 200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, message: str, status: int = 400):
        self._send_json({"error": message}, status)

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0:
            return {}
        if length > 4_000_000:
            raise ValueError("Request exceeds 4 MB")
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return {}

    def log_message(self, fmt, *args):  # Skip routine client heartbeats and polling.
        if (len(args) >= 2 and str(args[1]) == "200" and
                getattr(self, "path", "") in ("/api/assistant/clients", "/api/assistant/turn", "/api/assistant/bridge")):
            return
        sys.stderr.write(f"[loom-studio] {fmt % args}\n")

    def _local(self):
        origin = self.headers.get("Origin")
        if (self.client_address[0] not in ("127.0.0.1", "::1") or
                (origin and urlparse(origin).netloc != self.headers.get("Host")) or
                urlparse("//" + self.headers.get("Host", "")).hostname not in ("localhost", "127.0.0.1", "::1")):
            raise ValueError("This operation requires a local Studio connection")

    def _assistant_token(self):
        try:
            self._local()
            return None
        except ValueError:
            return self.headers.get("X-Studio-Tab", "")

    # -- GET ------------------------------------------------------------------
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path == "/" or path == "/index.html":
                self._serve_static("index.html")
            elif path.startswith("/static/"):
                self._serve_static(path[len("/static/"):])
            elif path == "/api/packages":
                self._api_packages()
            elif path == "/api/folders":
                self._send_json(projects.directories(qs.get("path", [""])[0], _roots(),
                                                     self._assistant_token() is None))
            elif path == "/api/files":
                self._api_files(qs)
            elif path == "/api/summary":
                self._api_summary(qs)
            elif path == "/api/graph":
                self._api_graph(qs)
            elif path == "/api/kernel":
                self._api_kernel(qs)
            elif path == "/api/source":
                self._api_source(qs)
            elif path == "/api/mcp":
                self._local()
                self._send_json({"url": getattr(self.server, "mcp_url", None),
                    "access": getattr(self.server, "mcp_access", None),
                    "stdio": [sys.executable, os.path.join(STUDIO_ROOT, "server", "mcp_server.py"),
                              "--studio-port", str(self.server.server_port)]})
            elif path == "/api/variant/export":
                self._local()
                pf = CACHE.get(_program(qs["file"][0]))
                data = variants.export_program(VAR_DIR, pf, qs["id"][0]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", 'attachment; filename="experiment.loom"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif path == "/api/selection":
                self._local()
                self._send_json(SELECTION)
            elif path in ("/api/generation", "/api/dispatch", "/api/comparisons", "/api/variant"):
                q = {k: v[0] for k, v in qs.items()}
                file = _program(q.get("file"))
                name = q.get("name", "")
                pf = CACHE.get(file)
                if path == "/api/generation":
                    result = variants.describe(VAR_DIR, pf, name)
                    if q.get("root"):
                        result["sites"] = modules.sites(_project(q["root"]), CACHE, pf, name)
                    self._send_json(result)
                elif path == "/api/dispatch":
                    self._send_json(analysis.dispatch(pf, q["command"], q.get("tokens", 1),
                                                      name, json.loads(q.get("config", "{}"))))
                elif path == "/api/comparisons":
                    self._send_json({"comparisons": bench.comparisons(
                        VAR_DIR, file, name, q.get("variant", ""))})
                else:
                    self._send_json(variants.load(VAR_DIR, pf, q["id"]))
            elif path == "/api/roofline":
                if "id" in qs:
                    self._send_json(roofline.read(VAR_DIR, qs["id"][0]))
                else:
                    file = _program(qs["file"][0]) if "file" in qs else None
                    self._send_json(dict(sweeps=roofline.history(VAR_DIR, file)))
            elif path == "/api/bench/result":
                self._send_json(bench.read_run(VAR_DIR, qs["suite"][0], qs["runId"][0]))
            elif path == "/api/bench/goldens":
                self._send_json(bench.list_goldens(VAR_DIR))
            elif path == "/api/assistant/clients":
                self._send_json(QUESTIONS.status(self._assistant_token()))
            else:
                self._send_error_json(f"not found: {path}", 404)
        except BrokenPipeError:
            pass
        except (ValueError, KeyError, TypeError) as e:
            self._send_error_json(str(e))
        except Exception as e:  # surface errors as JSON for the frontend
            import traceback
            self._send_error_json(f"{type(e).__name__}: {e}\n"
                                  f"{traceback.format_exc(limit=3)}", 500)

    # -- POST -----------------------------------------------------------------
    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            global SELECTION
            if self.headers.get("Origin") and urlparse(self.headers["Origin"]).netloc != self.headers.get("Host"):
                self._send_error_json("Cross-origin requests are disabled", 403)
                return
            if path.startswith("/api/variant/") or path == "/api/selection":
                self._local()
            body = self._read_body()
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            ctx = body.get("context", {}) if path == "/api/assistant/chat" else body
            if not isinstance(ctx, dict):
                raise ValueError("Expected a context object")
            if ctx.get("file"):
                ctx["file"] = _program(ctx["file"])
            if path == "/api/projects":
                self._local()
                if self.headers.get_content_type() != "application/json" or self.headers.get("X-Studio-Project") != "add":
                    return self._send_error_json("Use the local project picker.", 403)
                self._send_json(PROJECTS.add(body["root"]))
            elif path == "/api/assistant/bridge":
                self._local()
                if self.headers.get("Origin") or self.headers.get_content_type() != "application/json":
                    return self._send_error_json("Local bridge only", 403)
                self._send_json(QUESTIONS.bridge(body))
            elif path == "/api/assistant/pair":
                self._send_json(QUESTIONS.pair(body.get("code"), body.get("remember") is True))
            elif path == "/api/assistant/unpair":
                self._send_json(QUESTIONS.unpair(self._assistant_token()))
            elif path == "/api/assistant/turn":
                self._send_json(QUESTIONS.check(self._assistant_token(), body["ticket"],
                                                body.get("cancel") is True))
            elif path == "/api/selection":
                SELECTION = {k: body[k] for k in ("file", "command", "kernel", "tokens",
                             "sourceRange", "nodeIds", "variant", "config") if k in body}
                self._send_json({"ok": True})
            elif path == "/api/assistant/context":
                self._send_json(assistant.build_context(body, CACHE, VAR_DIR))
            elif path in ("/api/variant/preview", "/api/variant/save"):
                self._send_json(variants.edit(VAR_DIR, CACHE.get(_program(body.get("file"))),
                                              body, save=path.endswith("/save")))
            elif path == "/api/variant/compare":
                body["file"] = _program(body.get("file"))
                if "caller" in body:
                    body["caller"] = _program(body["caller"])
                project = _project(body["root"]) if body.get("root") else None
                self._send_json(variants.compare(VAR_DIR, CACHE, body, project=project))
            elif path == "/api/roofline/prepare":
                body["file"] = _program(body.get("file"))
                self._send_json(roofline.prepare(body, CACHE, _project(body["root"])))
            elif path == "/api/roofline/run":
                self._send_json(roofline.run(VAR_DIR, body["id"], body.get("costs")))
            elif path == "/api/bench/prepare":
                body["file"] = _program(body.get("file"))
                project = _project(body["root"]) if body.get("root") else None
                self._send_json(bench.prepare(body, CACHE, VAR_DIR, project=project))
            elif path == "/api/bench/run":
                self._send_json(bench.run(body, CACHE, VAR_DIR))
            elif path == "/api/assistant/chat":
                self._send_json(QUESTIONS.ask(self._assistant_token(), body["client"],
                                               assistant.prompt(body, CACHE, VAR_DIR)))
            else:
                self._send_error_json(f"not found: {path}", 404)
        except (ValueError, KeyError, TypeError) as e:
            self._send_error_json(str(e))
        except Exception as e:
            import traceback
            self._send_error_json(f"{type(e).__name__}: {e}\n"
                                  f"{traceback.format_exc(limit=3)}", 500)

    # -- static ---------------------------------------------------------------
    def _serve_static(self, name: str):
        # prevent traversal
        full = os.path.realpath(os.path.join(STATIC_DIR, name))
        if not full.startswith(STATIC_DIR + os.sep) or not os.path.isfile(full):
            self._send_error_json("not found", 404)
            return
        ext = os.path.splitext(full)[1]
        ctype = _content_types.get(ext, "application/octet-stream")
        with open(full, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    # -- API ------------------------------------------------------------------
    def _api_packages(self):
        packages = {}
        for root in _roots():
            if not os.path.isdir(root) or os.path.realpath(root) != root:
                continue
            if (root in ALLOWED_ROOTS and os.path.basename(root) in ("models", "model", "motif", "examples")
                    and not os.path.isfile(os.path.join(root, "model.json"))):
                paths = [os.path.join(root, name) for name in sorted(os.listdir(root))
                         if not name.startswith(".")]
            else:
                paths = [root]
            for folder in paths:
                if not os.path.isdir(folder) or os.path.islink(folder) or folder in packages:
                    continue
                count = len(projects.files(folder))
                if count:
                    packages[folder] = dict(projects.describe(folder), fileCount=count)
        self._send_json({"packages": list(packages.values()), "allowedRoots": _roots(),
                         "local": self._assistant_token() is None})

    def _api_files(self, qs):
        self._send_json(_project(qs.get("root", [""])[0]).listing())

    def _api_summary(self, qs):
        path = _program(qs.get("file", [""])[0])
        if path is None or not path.endswith(".loom"):
            self._send_error_json("invalid file")
            return
        t0 = time.time()
        pf = CACHE.get(path)
        summary = file_summary(pf)
        summary["links"] = _links(qs, pf)
        summary["benchmarks"] = modules.benchmarks("\n".join(
            d.header for d in pf.definitions if d.header.startswith("check.benchmark")))
        # Keep suite details out of the library list. The inspector loads full records.
        for row in bench.comparisons(VAR_DIR, path):
            entry = summary["kernelMetadata"].get(row["kernel"])
            if entry and row["status"] == "verified":
                entry.setdefault("measurement", {k: row[k] for k in ("variant", "tokens", "speedup", "command", "device")})
        summary["parseMs"] = int((time.time() - t0) * 1000)
        self._send_json(summary)

    def _api_graph(self, qs):
        path = _program(qs.get("file", [""])[0])
        command = qs.get("command", [""])[0]
        if path is None or not command:
            self._send_error_json("invalid file or command")
            return
        t0 = time.time()
        pf = CACHE.get(path)
        links = _links(qs, pf)
        # Match launch arguments by position against the implementation. A
        # declaration may use different argument names or have no body at all.
        bodies = {}
        cmd = pf.by_name(command)
        if cmd:
            for name in {s.callee for s in cmd.statements if s.op == "kernel.launch"}:
                targets = links.get(f"kernel:{name}", [])
                if len(targets) == 1:
                    target = CACHE.get(_program(targets[0]["file"])).by_name(name)
                    if target and target.kind == "kernel" and target.end_line > target.line:
                        bodies[name] = target
        g = command_graph(pf, command, {} if bodies else CACHE.access_cache(path), bodies)
        g["buildMs"] = int((time.time() - t0) * 1000)
        self._send_json(g)

    def _api_kernel(self, qs):
        path = _program(qs.get("file", [""])[0])
        name = qs.get("name", [""])[0]
        if path is None or not name:
            self._send_error_json("invalid file or kernel")
            return
        pf = CACHE.get(path)
        if qs.get("variant"):
            item = variants.load(VAR_DIR, pf, qs["variant"][0])
            source = item["source"] if name == item["name"] else item["related"].get(name)
            if not source:
                raise ValueError("The variant has no such kernel")
            pf = parse_text(source, path)
        self._send_json(kernel_graph(pf, name))

    def _api_source(self, qs):
        path = _program(qs.get("file", [""])[0])
        if path is None:
            self._send_error_json("invalid file")
            return
        start = int(qs.get("start", ["1"])[0])
        end = int(qs.get("end", [str(start + 40)])[0])
        lines = _source_lines(path)
        if lines is None:
            self._send_error_json("unreadable file")
            return
        start = max(1, start)
        end = min(len(lines), end)
        self._send_json({
            "file": path, "start": start, "end": end,
            "total": len(lines),
            "lines": [{"n": i + 1, "text": lines[i].rstrip("\n")}
                      for i in range(start - 1, end)],
        })


def main():
    global QUESTIONS
    parser = argparse.ArgumentParser(description="Loom Studio")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--mcp-port", type=int, default=0, help="Local MCP port, 0 to disable")
    parser.add_argument("--mcp-token-file", type=Path, default=mcp_server.DEFAULT_TOKEN)
    access = parser.add_mutually_exclusive_group()
    access.add_argument("--mcp-read-only", action="store_true")
    access.add_argument("--mcp-allow-gpu", action="store_true")
    args = parser.parse_args()
    port, host = args.port, args.host
    if not 0 <= args.mcp_port <= 65535:
        parser.error("Use an MCP port from 0 to 65535")
    if args.mcp_port and host not in ("0.0.0.0", "127.0.0.1", "localhost"):
        parser.error("MCP needs Studio on loopback. Use --mcp-port 0 to disable it.")
    os.makedirs(VAR_DIR, exist_ok=True)
    QUESTIONS = Questions(Path(VAR_DIR, "assistant-pairings.json"))
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"loom-studio: http://{host}:{server.server_port}")
    mcp = None
    if args.mcp_port:
        bridge = mcp_server.Bridge(server.server_port, read_only=args.mcp_read_only,
                                   allow_gpu=args.mcp_allow_gpu)
        mcp = mcp_server.http_server(bridge, args.mcp_port, args.mcp_token_file)
        server.mcp_access = "read only" if args.mcp_read_only else "edit and GPU" if args.mcp_allow_gpu else "edit"
        server.mcp_url = f"http://127.0.0.1:{mcp.server_port}/mcp"
        threading.Thread(target=mcp.serve_forever, daemon=True).start()
        print(f"MCP: {server.mcp_url} (token file {args.mcp_token_file})")
    if host in ("0.0.0.0", "::"):
        # report LAN addresses so the user knows what to open
        import socket
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("192.0.2.1", 80))  # no traffic sent; just picks a route
            lan_ip = s.getsockname()[0]
            s.close()
            print(f"LAN: http://{lan_ip}:{port}")
        except OSError:
            pass
        print("note: bound to all interfaces — anyone on the LAN can reach "
              "this server (benchmark runs, file reads under allowed roots).")
    print(f"allowed roots: {ALLOWED_ROOTS}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if mcp:
            mcp.shutdown()
            mcp.server_close()
        server.server_close()


if __name__ == "__main__":
    main()
