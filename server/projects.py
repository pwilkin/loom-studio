"""Read Loom project manifests and locate definitions without loading weights."""
from collections import defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile
import threading

from ir_parser import _parse_def_header


def inside(path, root):
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def manifest(root):
    path = Path(root, "model.json")
    if not path.exists():
        return {}, ""
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 4_000_000:
            raise ValueError("Expected a regular model.json under 4 MB")
        data = json.loads(path.read_text())
        if not isinstance(data, dict) or not isinstance(data.get("programs", {}), dict):
            raise ValueError("Expected a model object with named programs")
        return data, ""
    except (OSError, ValueError, RecursionError) as e:
        return {}, f"Cannot read model.json ({e}). Showing Loom files instead."


def describe(root):
    data, warning = manifest(root)
    model = data.get("model")
    model = model if isinstance(model, dict) else {}
    name, ident = model.get("name"), model.get("id")
    return dict(root=root, name=name if isinstance(name, str) and name else os.path.basename(root) or root,
                modelId=ident if isinstance(ident, str) else "", manifest=bool(data), warning=warning)


def files(root):
    out = []
    for path, folders, names in os.walk(root):
        folders[:] = sorted(f for f in folders if not f.startswith(".") and f not in ("bazel-out", "target"))
        for name in sorted(names):
            if not name.endswith(".loom"):
                continue
            full = os.path.join(path, name)
            real = os.path.realpath(full)
            if not real.endswith(".loom") or not inside(real, root) or not os.path.isfile(real):
                continue
            try:
                out.append(dict(path=full, rel=os.path.relpath(full, root), name=name, size=os.path.getsize(full)))
            except OSError:
                continue
    return out


class Registry:
    """Only explicit local registrations can widen the server's read roots."""
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.roots = ()
        if self.path.is_file():
            roots = json.loads(self.path.read_text())
            self.roots = tuple(r for r in roots if isinstance(r, str) and r != os.sep and os.path.isabs(r)
                               and os.path.realpath(r) == r)

    def add(self, root):
        if (not isinstance(root, str) or not os.path.isabs(root)
                or not os.path.isdir(root) or os.path.realpath(root) == os.sep):
            raise ValueError("Choose a project directory on the Studio host.")
        root = os.path.realpath(root)
        data, warning = manifest(root)
        if warning:
            raise ValueError(warning)
        if not data and not any(p.is_file() for p in Path(root).glob("*.loom")):
            raise ValueError("Select a folder containing model.json or .loom files.")
        if not files(root):
            raise ValueError("This directory contains no Loom sources.")
        with self.lock:
            if root not in self.roots:
                updated = (*self.roots, root)
                with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as out:
                    json.dump(updated, out, indent=2)
                os.replace(out.name, self.path)
                self.roots = updated
        return describe(root)


def directories(path, roots, local):
    """List only directories. LAN users stay within the server's shared roots."""
    if not path:
        return dict(path="", parent="", folders=[describe(r) for r in roots if os.path.isdir(r)])
    path = os.path.realpath(os.path.expanduser(path))
    if not local and not any(inside(path, r) for r in roots):
        raise ValueError("This folder is outside the shared projects. Add it from localhost.")
    if not os.path.isdir(path):
        raise ValueError("Directory not found on the Studio host.")
    parent = os.path.dirname(path)
    if parent == path or not (local or any(inside(parent, r) for r in roots)):
        parent = ""
    with os.scandir(path) as entries:
        children = [describe(e.path) for e in entries if not e.name.startswith(".")
                    and e.is_dir(follow_symlinks=False)]
    return dict(path=path, parent=parent, current=describe(path),
                folders=sorted(children, key=lambda row: row["root"].casefold()))


@lru_cache(maxsize=512)
def _headers(path, signature):
    # Index headers only. Keep the full IR parser lazy, including on large packages.
    rows = []
    with open(path, encoding="utf-8", errors="replace") as stream:
        for line, text in enumerate(stream, 1):
            text = text.lstrip(" \t}").rstrip()
            if not text.startswith(("kernel.def", "func.def", "command.def")):
                continue
            d = _parse_def_header(text, line)
            if d and d.name:
                rows.append((d.kind, d.name, line, d.visibility))
    return rows


class Project:
    def __init__(self, root, entries):
        self.root = root
        self.entries = entries
        self.by_rel = {f["rel"]: f for f in entries}
        self.members = defaultdict(set)
        self.roles = {}
        self.missing = []
        data, self.warning = manifest(root)
        for group, spec in data.get("programs", {}).items():
            if not isinstance(spec, dict):
                continue
            for key, role in (("inputs", "Input"), ("libraries", "Library")):
                items = spec.get(key, [])
                if not isinstance(items, list):
                    continue
                for item in items:
                    name = item.get("path") if isinstance(item, dict) else item
                    if not isinstance(name, str) or not name.endswith(".loom"):
                        continue
                    rel = os.path.normpath(name)
                    directory = spec.get("directory")
                    if rel not in self.by_rel and isinstance(directory, str):
                        nested = os.path.normpath(os.path.join(directory, name))
                        if nested in self.by_rel:
                            rel = nested
                    if rel not in self.by_rel:
                        self.missing.append(name)
                        continue
                    self.members[rel].add(group)
                    self.roles.setdefault(rel, role)
        self.symbols = defaultdict(list)
        self.entry = None
        best = -1
        for f in entries:
            rel = f["rel"]
            if self.roles and rel not in self.roles:
                continue
            try:
                st = os.stat(f["path"])
                rows = _headers(f["path"], (st.st_ino, st.st_mtime_ns, st.st_size))
            except OSError:
                continue
            for kind, name, line, visibility in rows:
                self.symbols[kind, name].append((rel, line))
                if kind != "command":
                    continue
                # Cards describe compilation units, but often omit the execution entry.
                stem = Path(rel).stem
                score = (100 if name == "llm_advance" or name.endswith("_epoch") else
                         80 if name in ("main", "advance", "epoch") else
                         40 if name == stem else 0)
                score += 20 if visibility == "public" else 0
                score += 10 if rel == "program/llm.loom" else 0
                if score > best:
                    best = score
                    self.entry = dict(file=f["path"], command=name)
        if self.missing:
            self.warning = "Missing Loom files in model.json: " + ", ".join(self.missing[:5])

    def listing(self):
        for f in self.entries:
            f["role"] = self.roles.get(f["rel"], "")
        return dict(root=self.root, files=self.entries, entry=self.entry, warning=self.warning)

    def links(self, path):
        """Prefer local bodies. Never guess between same-name libraries."""
        source = os.path.relpath(path, self.root)
        links = {}
        for (kind, name), locations in self.symbols.items():
            if any(rel == source for rel, _ in locations):
                continue
            matches = [dict(file=self.by_rel[rel]["path"], rel=rel, line=line)
                       for rel, line in locations if not self.roles or
                       self.members[source] & self.members[rel]]
            if matches:
                links[f"{kind}:{name}"] = matches
        return links
