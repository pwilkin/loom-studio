"""Build standalone benchmark sources with the SDK's CPU-only Loom linker."""
import os
from pathlib import Path
import re
import subprocess
import tempfile

import analysis
from ir_parser import parse_text

BENCHMARK = re.compile(r"(?m)^\s*check\.benchmark\s*<\s*@([\w.]+)\s*>\s*@([\w.]+)")


def benchmarks(text):
    return [dict(case=case, name=name) for case, name in BENCHMARK.findall(text)]


def _member(project, path):
    rel = os.path.relpath(path, project.root)
    if rel not in project.by_rel or os.path.realpath(path) != path:
        raise ValueError("Choose a Loom source inside this project")
    return rel


def _scope(project, path, *, authored=False):
    rel = _member(project, path)
    if not project.roles:
        return set(project.by_rel)
    groups = project.members[rel]
    if authored and not groups:
        # A separate tests.loom need not be a production input. Only infer
        # its libraries when there is a single compilation unit.
        programs = set().union(*project.members.values())
        if len(programs) == 1:
            groups = programs
    if len(groups) > 1:
        raise ValueError(f"{rel} belongs to multiple manifest programs. Choose a specific program folder.")
    return {rel} | {r for r in project.roles if groups & project.members[r]}


def definition(project, caller, name):
    """Use exactly the same launch target as the project inspector."""
    source = _member(project, caller)
    scope = _scope(project, caller)
    found = [rel for rel, _ in project.symbols["kernel", name] if rel in scope]
    if source in found:
        found = [source]
    if len(found) != 1:
        detail = "Multiple definitions" if found else "No definition"
        raise ValueError(f"{detail} for @{name} in this program" +
                         (" (" + ", ".join(found) + ")" if found else ""))
    return project.by_rel[found[0]]["path"]


def sites(project, cache, pf, name):
    """Locate callers lazily, parsing only files containing a matching launch."""
    target = _member(project, pf.path)
    result = []
    for rel in dict.fromkeys(r for (kind, _), locs in project.symbols.items()
                             if kind == "command" for r, _ in locs):
        if project.roles and rel != target and not project.members[rel] & project.members[target]:
            continue
        path = project.by_rel[rel]["path"]
        if os.path.realpath(path) != path:
            continue
        if not re.search(r"kernel\.launch\s+@" + re.escape(name) + r"(?=[\s\[(])",
                         Path(path).read_text(errors="replace")):
            continue
        try:
            if definition(project, path, name) != pf.path:
                continue
        except ValueError:
            continue
        result.extend(dict(site, file=path, rel=rel) for site in analysis.call_sites(cache.get(path), name))
    return result


def _libraries(project, scope, primary):
    if project.roles:
        return sorted(scope - primary)
    # Example trees can contain unrelated modules with duplicate private symbols.
    # Only follow referenced symbols when there is no manifest compilation unit.
    seen = set(primary)
    todo = list(primary)
    while todo:
        rel = todo.pop()
        path = project.by_rel[rel]["path"]
        _member(project, path)
        text = Path(path).read_text(errors="replace")
        names = set(re.findall(r"@([\w.]+)", re.sub(r"//[^\n]*", "", text)))
        for (_, name), locs in project.symbols.items():
            if name not in names or any(r == rel for r, _ in locs):
                continue
            for other, _ in locs:
                if other in scope and other not in seen:
                    seen.add(other)
                    todo.append(other)
    return sorted(seen - primary)


def link(project, caller, names, linker, *, authored=False, overlay=None):
    """Root at requested symbols. Preserve private ownership, targets and helper bodies."""
    scope = _scope(project, caller, authored=authored)
    sources = ({name: caller for name in names} if authored else
               {name: definition(project, caller, name) for name in names})
    primary = {_member(project, path) for path in sources.values()}
    libs = _libraries(project, scope, primary)
    for rel in [*primary, *libs]:
        _member(project, project.by_rel[rel]["path"])
    scratch = Path(__file__).resolve().parents[1] / ".synagent/scratch/module-bench"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        args = [linker, "--mode=link", "--to=text", "--from=text"]
        for rel in sorted(primary):
            path = project.by_rel[rel]["path"]
            if overlay and overlay[0] == path:
                patch = Path(work, "candidate.loom")
                patch.write_text(overlay[1])
                path = str(patch)
            args.append(path)
        args.extend("--library=" + project.by_rel[r]["path"] for r in libs)
        args.extend("--root=@" + name for name in sources)
        try:
            proc = subprocess.run(args, cwd=work, capture_output=True, text=True, timeout=60,
                                  env={**os.environ, "TMPDIR": work})
        except (OSError, subprocess.TimeoutExpired) as e:
            raise ValueError(f"Cannot run loom-link: {e}") from e
    if proc.returncode or not proc.stdout.strip():
        raise ValueError("loom-link failed: " + proc.stderr[:2400])
    linked = parse_text(proc.stdout)
    if not authored:
        for name in sources:
            k = linked.by_name(name)
            if not k or k.kind != "kernel" or k.line == k.end_line:
                raise ValueError(f"loom-link did not materialize @{name}")
    meta = dict(root=project.root, caller=caller, sources=sources,
                libraryCount=len(libs), helpers=[d.name for d in linked.definitions if d.kind == "func"])
    return proc.stdout, linked, meta
