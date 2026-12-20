"""Benchmark harness generation and execution.

Generates self-contained check.case modules for kernels selected in the
graph view, runs them under loom-test (correctness, golden capture and
verification) and loom-benchmark (timing), and keeps a run history.

Workflow:
  1. prepare(): selected graph launches -> generated .loom module with one
     check.case + check.benchmark per selected kernel launch. Buffer args
     become deterministic byte tensors; scalar args become case parameters
     with values resolved from the command program where possible.
  2. run(mode="capture"): loom-test writes output tensors as .npy goldens.
  3. run(mode="verify"):  loom-test reads goldens back and checks equality;
     loom-benchmark measures timing. Results append to the run history.

Generated modules live in var/bench/<name>/ so relative check.file paths
resolve beside the module.
"""

from __future__ import annotations

import modules
import dataclasses
import hashlib
import math
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid
import threading
from functools import wraps

from ir_parser import Definition, ParsedFile, Statement, kernel_buffer_access, parse_text

LOOM_VENV = os.environ.get("LOOM_VENV",
                           os.path.expanduser("~/loom/.venv"))
LOOM_TEST = os.path.join(LOOM_VENV, "bin", "loom-test")
LOOM_BENCH = os.path.join(LOOM_VENV, "bin", "loom-benchmark")
LOOM_LINK = os.path.join(LOOM_VENV, "bin", "loom-link")

DEFAULT_BUFFER_BYTES = 65536
DEFAULT_INDEX_VALUE = 64
RUN_TIMEOUT_S = 300
MEMORY_MAX = os.environ.get("LOOM_STUDIO_BENCH_MEMORY", "8G")

_SCALAR_TYPES = {"index", "i32", "i64", "f32", "f16", "i1", "offset"}


# ---------------------------------------------------------------------------
# Source extraction helpers
# ---------------------------------------------------------------------------

def _source_lines(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.readlines()


def _def_source(lines: list[str], d: Definition) -> str:
    from ir_parser import definition_source
    return definition_source(lines, d)


def _transitive_deps(pf: ParsedFile, kernel: Definition,
                     lines: list[str]) -> list[Definition]:
    """Func/global definitions the kernel body references, transitively."""
    defs_by_name = {d.name: d for d in pf.definitions}
    seen: set[str] = set()
    ordered: list[Definition] = []

    def visit_name(name: str):
        if name in seen:
            return
        seen.add(name)
        d = defs_by_name.get(name)
        if d is None:
            return
        if d.kind in ("func", "other"):
            for st in d.statements:
                if st.callee:
                    visit_name(st.callee)
                if st.op == "global.load":
                    m = re.search(r'@([\w.]+)', st.text)
                    if m:
                        visit_name(m.group(1))
            ordered.append(d)

    for st in kernel.statements + kernel.config_statements:
        if st.callee:
            visit_name(st.callee)
        if st.op == "global.load":
            m = re.search(r'@([\w.]+)', st.text)
            if m:
                visit_name(m.group(1))
    return ordered


def _buffer_access(pf: ParsedFile, kernel: Definition) -> dict[str, set[str]]:
    """Include loads and stores hidden behind inline helpers such as g_store_row."""
    memo = {}

    def visit(d):
        if d.name not in memo:
            args = d.launch_args if d.kind == "kernel" else d.workload_args
            modes = kernel_buffer_access(dataclasses.replace(
                d, kind="kernel", launch_args=args))
            memo[d.name] = modes
            for st in d.statements:
                if st.op != "func.call" or not st.callee:
                    continue
                helper = pf.by_name(st.callee)
                if not helper or helper.kind != "func":
                    continue
                child = visit(helper)
                for actual, (formal, typ) in zip(st.args, helper.workload_args):
                    if typ == "buffer":
                        modes.setdefault(actual, set()).update(child.get(formal, ()))
        return memo[d.name]

    return visit(kernel)


def _resolve_constant(ref: str, def_map: dict[str, int],
                     stmts: dict[int, Statement], depth: int = 0, known=None
                     ) -> int | float | None:
    """Resolve an SSA ref to a constant value through simple index math."""
    if known is not None and ref in known:
        return known[ref]
    if depth > 8:
        return None
    idx = def_map.get(ref)
    if idx is None or idx < 0:
        return None
    st = stmts.get(idx)
    if st is None:
        return None
    if st.op in ("index.constant", "scalar.constant"):
        m = re.search(r'-?\d+(?:\.\d+)?', st.text.split(":", 1)[0]
                      .split("constant", 1)[-1])
        if m:
            txt = m.group(0)
            return float(txt) if "." in txt else int(txt)
    if known is not None and st.op in ("index.cast", "index.assume") and st.operands:
        return _resolve_constant(st.operands[0], def_map, stmts, depth + 1, known)
    # simple binary ops on constants
    if st.op in ("index.add", "index.sub", "index.mul", "index.div",
                 "index.rem", "index.scale") and len(st.operands) >= 2:
        a = _resolve_constant(st.operands[0], def_map, stmts, depth + 1, known)
        b = _resolve_constant(st.operands[1], def_map, stmts, depth + 1, known)
        if a is None or b is None:
            return None
        try:
            if st.op == "index.add":
                return a + b
            if st.op == "index.sub":
                return a - b
            if st.op in ("index.mul", "index.scale"):
                return a * b
            if st.op == "index.div":
                return int(a / b) if b else None
            if st.op == "index.rem":
                return a % b if b else None
        except (TypeError, ZeroDivisionError):
            return None
    return None


# ---------------------------------------------------------------------------
# Module generation
# ---------------------------------------------------------------------------

def _scalar_param_name(kernel: str, arg: str) -> str:
    return f"{kernel}_{arg}".replace(".", "_")


# Hold one lock across preparation and execution of a named suite, including
# the time between verification and timing. Paired runs call both functions.
_suite_lock = threading.RLock()


def _exclusive(fn):
    @wraps(fn)
    def locked(*args, **kwargs):
        with _suite_lock:
            return fn(*args, **kwargs)
    return locked


def _store(var_dir, name, mode, text, cases, args, linked=None, issues=()):
    suite = Path(var_dir, "bench", name)
    golden = suite / "golden"
    golden.mkdir(parents=True, exist_ok=True)
    path = suite / "module.loom"
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    result = dict(suite=name, mode=mode, digest=digest, cases=cases, argInfo=args,
                  modulePath=str(path), goldenDir=str(golden), linked=linked, issues=list(issues))
    path.write_text(text, encoding="utf-8")
    (suite / "prepared.json").write_text(json.dumps(result, indent=1))
    return dict(result, moduleSource=text)


def _authored(body, project, name, var_dir):
    path = body["file"]
    available = modules.benchmarks(Path(path).read_text())
    requested = body.get("benchmarks")
    if requested is None:
        requested = [b["name"] for b in available]
    if (not project or not requested or not isinstance(requested, list) or
            not all(isinstance(n, str) and n in {b["name"] for b in available} for n in requested)):
        raise ValueError("Choose a project root and check.benchmark records from this file")
    text, pf, meta = modules.link(project, path, requested, LOOM_LINK, authored=True)
    if re.search(r"\bcheck\.file\.", text):
        raise ValueError("Authored modules with external check files need a standalone run")
    records = modules.benchmarks(text)
    if {b["name"] for b in records} != set(requested):
        raise ValueError("Linked benchmarks do not match the selection")
    cases = []
    for case in dict.fromkeys(b["case"] for b in records):
        d = pf.by_name(case)
        if not d or not any(st.op.startswith("check.expect.") for st in d.statements):
            raise ValueError(f"@{case} needs a correctness expectation before timing")
        cases.append(dict(name=case, kind=d.kind, benchmarks=[b["name"] for b in records if b["case"] == case]))
    return _store(var_dir, name, "authored", text, cases, [], meta)


def _dense_sizes(kernel, dims):
    """Size the backing buffer through the end of its last known dense view."""
    # The launch configuration has its own SSA scope. Only use device-body
    # definitions here, and leave ambiguous names to the caller.
    aliases, defs, stmts = {}, {}, {}
    for st in kernel.statements:
        stmts[st.index] = st
        for result in st.results:
            defs[result] = st.index if result not in defs else -1
        if st.op == "buffer.assume.noalias":
            aliases.update(zip(st.results, st.operands))

    known = dict(dims)
    for name, typ in kernel.launch_args:
        short = name.removesuffix("_arg")
        if typ == "index" and short in dims:
            known[name] = dims[short]

    def resolve(name):
        return _resolve_constant(name, defs, stmts, known=known)

    sizes, unknown = {}, set()
    for st in kernel.statements:
        if st.op != "buffer.view" or not st.operands:
            continue
        name = aliases.get(st.operands[0], st.operands[0])
        view = re.fullmatch(r"view<([\w.%\[\]]+)x[if](8|16|32|64)>",
                            st.extra.get("view_type", ""))
        if not view:
            unknown.add(name)
            continue
        shape, bits = view.groups()
        start = resolve(st.extra["offset_ref"])
        extents = re.findall(r"\[%[\w.]+\]|\d+", shape)
        if type(start) is not int or start < 0 or "x".join(extents) != shape:
            unknown.add(name)
            continue
        count = int(bits) // 8
        for d in extents:
            factor = int(d) if d.isdigit() else resolve(d[2:-1])
            if type(factor) is not int or factor < 1:
                unknown.add(name)
                break
            count *= factor
        else:
            sizes[name] = max(sizes.get(name, 0), start + count)
    return {name: size for name, size in sizes.items() if name not in unknown}


def _mv_sizes(kernel, dims, text, pf, bindings):
    """Check packed weights against the caller and read the output view in the helper."""
    if not re.fullmatch(r"g_mv_\w+?_k\d+(?:_\w+)?", kernel.name):
        return {}
    stride = re.search(r"%row_bytes = index.constant (\d+) : offset", text)
    if not stride or not all(type(dims.get(d)) is int and dims[d] > 0 for d in ("tokens", "n")):
        return {}
    sizes = {}
    for st in kernel.statements:
        if st.op != "func.call":
            continue
        if st.args[:1] == ["w"] and "index.scale %row, %row_bytes" in text:
            weight = bindings.get("w")
            size = dims["n"] * int(stride[1])
            if (weight and weight.op == "command.parameter"
                    and weight.extra.get("view_type") == f"view<{size}xi8>"):
                sizes["w"] = size
        if st.callee == "g_store_row" and st.args[:3] == ["y", "tokens", "n"]:
            helper = pf.by_name(st.callee)
            if helper and helper.workload_args[:3] == [("y", "buffer"), ("tokens", "index"), ("n", "index")]:
                output = _dense_sizes(helper, dims).get("y")
                if output:
                    sizes["y"] = output
    return sizes


@_exclusive
def prepare(body: dict, cache, var_dir: str, *, paired=False, project=None, linked_source=None,
            resolved_inputs=None) -> dict:
    """Generate a benchmark module for the selected graph nodes.

    body: {
      file: path, command: name, nodeIds: [stmt indexes],
      name: bench suite name,
      params: {"<kernel>.<arg>": value, ...},        # scalar overrides
      bufferBytes: {"<kernel>.<arg>": int, ...},     # buffer size overrides
      mode: "capture" | "verify" | "authored",
      benchmarks: [names]                          # optional authored subset
    }
    """
    path = body.get("file", "")
    command = body.get("command", "")
    node_ids = body.get("nodeIds", [])
    name = re.sub(r'[^\w.-]', "_", body.get("name", "suite")) or "suite"
    if name in (".", ".."):
        raise ValueError("invalid suite")
    params = body.get("params", {})
    buffer_bytes = body.get("bufferBytes", {})
    mode = body.get("mode", "capture")
    if mode == "authored":
        return _authored(body, project, name, var_dir)
    if mode not in ("capture", "verify"):
        raise ValueError("Choose capture or verify")
    if not isinstance(params, dict) or any(type(v) not in (int, float) or
            not math.isfinite(v) for v in params.values()):
        raise ValueError("Scalar overrides must be finite numbers")
    if not isinstance(buffer_bytes, dict) or any(type(v) != int or v < 1 for v in buffer_bytes.values()):
        raise ValueError("Buffer sizes must be positive integers")

    pf: ParsedFile = cache.get(path)
    cmd = pf.by_name(command)
    if not cmd or cmd.kind != "command":
        raise ValueError(f"no command @{command}")

    lines = _source_lines(path)
    stmts = {s.index: s for s in cmd.statements}
    from ir_parser import build_use_def
    def_map, _ = build_use_def(cmd)

    selected = []
    for nid in dict.fromkeys(node_ids):
        idx = int(str(nid).removeprefix("n"))
        st = stmts.get(idx)
        if not st or st.op != "kernel.launch" or not st.callee:
            raise ValueError(f"Select a kernel launch, or open the child command first ({nid})")
        selected.append(st)
    if not selected:
        raise ValueError("no kernel launches selected")
    linked = None
    issues = []
    if project:
        linked_source = linked_source or modules.link(
            project, path, [s.callee for s in selected], LOOM_LINK)
        text, pf, linked = linked_source
        lines = text.splitlines(True)
    kernels = {k.name: k for k in pf.kernels() if k.end_line > k.line}

    # --- emit kernel + dependency sources -----------------------------------
    emitted: set[str] = set()
    source_parts: list[str] = [
        f"// Generated by loom-studio bench.prepare from {path}\n"
        f"// command @{command}, {len(selected)} selected launch(es)\n\n"]

    if linked:
        source_parts.append(text)
    arg_info: list[dict] = []
    cases: list[dict] = []

    for st in selected:
        def resolve(ref):
            value = (resolved_inputs or {}).get(ref)
            if value is not None:
                return value
            origin = stmts.get(def_map.get(ref))
            if (linked and origin and origin.op == "config.get"
                    and origin.extra.get("config_name") == "llm.tokens" and "tokens" in body):
                tokens = body["tokens"]
                if type(tokens) is not int or not 1 <= tokens <= 8192:
                    raise ValueError("tokens must be an integer in [1, 8192]")
                return tokens
            return _resolve_constant(ref, def_map, stmts)

        callee = st.callee or ""
        kernel = kernels.get(callee)
        if kernel is None:
            raise ValueError(f"No body for @{callee}. Supply its project root to link libraries.")
        if len(st.grid) != len(kernel.workload_args) or len(st.args) != len(kernel.launch_args):
            raise ValueError(f"Launch at L{st.line} does not match @{callee}")
        if not linked:
            for dep in [*_transitive_deps(pf, kernel, lines), kernel]:
                if dep.name not in emitted:
                    emitted.add(dep.name)
                    source_parts.append(_def_source(lines, dep) + "\n")

        access = _buffer_access(pf, kernel)
        wl_names = [n for n, _ in kernel.workload_args]
        launch_args = kernel.launch_args

        case_name = f"bench_{callee}_L{st.line}"
        case_lines = [f"check.case public @{case_name} {{"]
        case_lines.append(
            f'  %seed = check.param.seed base(1000) count(1) name("seed") : i64')

        # workload args -> case parameters (grid values)
        grid_values: dict[str, str] = {}
        dims = {}
        for wname, wtype in kernel.workload_args:
            key = f"{callee}.{wname}"
            val = params.get(key)
            resolved = None
            if val is None:
                # try resolving from the launch's grid refs
                for gpos, gref in enumerate(st.grid):
                    if gpos < len(wl_names) and wl_names[gpos] == wname:
                        resolved = resolve(gref)
                if resolved is None and linked and wname in ("n_tokens", "tokens") and body.get("tokens"):
                    resolved = body["tokens"]
                    if type(resolved) is not int or not 1 <= resolved <= 8192:
                        raise ValueError("tokens must be an integer in [1, 8192]")
                if linked and resolved is None:
                    issues.append(f"Set {key} for L{st.line}")
                val = resolved if resolved is not None else DEFAULT_INDEX_VALUE
            dims[wname] = val
            pname = _scalar_param_name(callee, wname)
            if wtype == "index":
                case_lines.append(
                    f"  %{pname} = check.param.choice values([{val}]) "
                    f'name("{pname}") : index')
            else:
                case_lines.append(
                    f"  %{pname} = check.literal value({val}) : {wtype}")
            grid_values[wname] = f"%{pname}"
            arg_info.append({"kernel": callee, "arg": wname, "type": wtype,
                             "kind": "workload", "value": val,
                             "source": "param" if key in params else
                             ("resolved" if resolved is not None
                              else "default")})

        # launch args -> values
        launch_refs: list[str] = []
        launch_types: list[str] = []
        out_tensors: list[tuple[str, str, int]] = []  # (ssa, arg, bytes)
        kernel_text = _def_source(lines, kernel)
        for pos, (aname, atype) in enumerate(launch_args):
            if atype in _SCALAR_TYPES:
                short = aname.removesuffix("_arg")
                val = params.get(f"{callee}.{aname}", resolve(st.args[pos]))
                if val is not None:
                    dims.setdefault(short, val)
        if linked:
            for field, lo, hi, multiple in re.findall(
                    r"index.assume %([\w.]+) \[range\(%[\w.]+, (\d+), (\d+)\)"
                    r"(?:, multiple_of\(%[\w.]+, (\d+)\))?", kernel_text):
                value = dims.get(field.removesuffix("_arg"))
                if value is not None and (not int(lo) <= value <= int(hi) or
                                          (multiple and value % int(multiple))):
                    issues.append(f"{callee}.{field} requires {lo}–{hi}" +
                                  (f" in multiples of {multiple}" if multiple else ""))
        sizes = _dense_sizes(kernel, dims) if linked else {}
        if linked:
            bindings = {arg: stmts.get(def_map.get(ref))
                        for (arg, typ), ref in zip(launch_args, st.args) if typ == "buffer"}
            for arg, size in _mv_sizes(kernel, dims, kernel_text, pf, bindings).items():
                sizes[arg] = max(sizes.get(arg, 0), size)
        for pos, (aname, atype) in enumerate(launch_args):
            key = f"{callee}.{aname}"
            if atype in _SCALAR_TYPES:
                # scalar launch arg: match workload arg by position among
                # scalars, else param
                val = params.get(key)
                ref = None
                if paired or linked:
                    short = aname.removesuffix("_arg")
                    ref = grid_values.get(short)
                    if ref and val is not None and val != dims[short]:
                        raise ValueError(f"Conflicting grid and launch values for {key}")
                if ref is None and val is None and pos < len(st.args):
                    resolved = resolve(st.args[pos])
                    if resolved is not None:
                        val = resolved
                if val is None:
                    # reuse same-named workload param when types match
                    for wname, wtype in kernel.workload_args:
                        if wtype == atype and wname.removesuffix("_arg") == \
                                aname.removesuffix("_arg"):
                            ref = grid_values.get(wname)
                            break
                if ref is None:
                    pname = _scalar_param_name(callee, aname)
                    inferred = val is not None
                    if val is None:
                        if linked:
                            issues.append(f"Set {key} for L{st.line}")
                        val = DEFAULT_INDEX_VALUE if atype == "index" else 0
                    if atype == "index":
                        case_lines.append(
                            f"  %{pname} = check.param.choice values([{val}]) "
                            f'name("{pname}") : index')
                    else:
                        case_lines.append(
                            f"  %{pname} = check.literal value({val}) : {atype}")
                    ref = f"%{pname}"
                    arg_info.append({"kernel": callee, "arg": aname,
                                     "type": atype, "kind": "scalar",
                                     "value": val,
                                     "source": "param" if key in params
                                     else "resolved" if inferred else "default"})
                launch_refs.append(ref)
                launch_types.append(atype)
            elif atype == "buffer":
                needed = sizes.get(aname)
                nbytes = int(buffer_bytes.get(key, needed or DEFAULT_BUFFER_BYTES))
                if linked and not needed and key not in buffer_bytes:
                    issues.append(f"Set {key} in bytes for L{st.line}")
                if needed and nbytes < needed:
                    issues.append(f"{key} needs at least {needed} bytes")
                tname = f"buf_{_scalar_param_name(callee, aname)}"
                modes = access.get(aname, set())
                is_out = "write" in modes or "readwrite" in modes
                is_in = "read" in modes or "readwrite" in modes or not modes
                if is_in:
                    # Restrict the exponent bytes of synthetic packed float
                    # scales so a comparison doesn't just reproduce NaNs.
                    bounds = "24 to 60" if paired or linked else "-128 to 127"
                    case_lines.append(
                        f"  %{tname} = check.generate.random.uniform "
                        f"seed(%seed) range({bounds}) : tensor<{nbytes}xi8>")
                else:
                    case_lines.append(
                        f"  %{tname} = check.generate.fill value(0) : "
                        f"tensor<{nbytes}xi8>")
                launch_refs.append(f"%{tname}")
                launch_types.append(f"tensor<{nbytes}xi8>")
                if is_out:
                    out_tensors.append((tname, aname, nbytes))
                arg_info.append({"kernel": callee, "arg": aname,
                                 "type": "buffer", "kind": "buffer",
                                 "bytes": nbytes, "minimum": needed,
                                 "access": sorted(modes) or ["unknown"],
                                 "source": "param" if key in buffer_bytes
                                 else "inferred" if needed else "default"})
            else:
                # views and other types: not auto-materializable in phase 1
                launch_refs.append(None)
                launch_types.append(atype)
                arg_info.append({"kernel": callee, "arg": aname,
                                 "type": atype, "kind": "unsupported",
                                 "error": f"type {atype} needs manual harness"})

        if not out_tensors:
            issues.append(f"No output buffers identified for @{callee}")
        if any(r is None for r in launch_refs):
            issues.append(f"Unsupported launch arguments for @{callee}")
            cases.append({"name": case_name, "kernel": callee,
                          "line": st.line, "error":
                          "unsupported arg types; see argInfo"})
            continue

        grid_refs = [grid_values[w] for w in wl_names]
        grid_types = [t for _, t in kernel.workload_args]
        grid_str = ""
        if grid_refs:
            grid_str = "[" + ", ".join(grid_refs) + "]"
        case_lines.append(
            f"  kernel.launch @{callee}{grid_str}"
            f"({', '.join(launch_refs)}) : "
            + (f"[{', '.join(grid_types)}]" if grid_types else "") +
            f"({', '.join(launch_types)})")

        # golden capture / verify
        for tname, aname, nbytes in out_tensors:
            gpath = f"golden/{case_name}_{aname}.npy"
            if mode == "capture":
                case_lines.append(
                    f'  check.file.write.npy value(%{tname}) path("{gpath}") '
                    f"mode(always) : tensor<{nbytes}xi8>")
            else:
                gname = f"golden_{tname}"
                case_lines.append(
                    f'  %{gname} = check.file.read.npy path("{gpath}") : '
                    f"tensor<{nbytes}xi8>")
                case_lines.append(
                    f"  check.expect.equal actual(%{tname}) expected(%{gname})"
                    f" : tensor<{nbytes}xi8>")
        case_lines.append("  check.return")
        case_lines.append("}")
        case_lines.append("")
        case_lines.append(f"check.benchmark<@{case_name}> @{case_name}_bench")
        case_lines.append("")
        source_parts.append("\n".join(case_lines))
        cases.append({"name": case_name, "kernel": callee, "line": st.line,
                      "outputs": [a for _, a, _ in out_tensors]})

    if paired and issues:
        raise ValueError("; ".join(issues))
    return _store(var_dir, name, mode, "\n".join(source_parts), cases, arg_info, linked, issues)


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def _run_tool(argv: list[str], cwd: str) -> dict:
    """Run a Loom tool, optionally under a memory-capped systemd scope."""
    systemd = shutil.which("systemd-run")
    if systemd:
        argv = [systemd, "--user", "--scope", "-p",
                f"MemoryMax={MEMORY_MAX}", "--"] + argv
    try:
        scratch = Path(__file__).resolve().parents[1] / ".synagent/scratch/module-bench"
        scratch.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True,
                              env={**os.environ, "TMPDIR": str(scratch)}, timeout=RUN_TIMEOUT_S)
        return {"returncode": proc.returncode, "stdout": proc.stdout,
                "stderr": proc.stderr}
    except subprocess.TimeoutExpired:
        return {"returncode": -1, "stdout": "",
                "stderr": f"timeout after {RUN_TIMEOUT_S}s"}
    except FileNotFoundError as e:
        return {"returncode": -1, "stdout": "", "stderr": str(e)}


def _parse_json_output(text: str) -> dict | None:
    """Extract the first JSON document from tool stdout."""
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        pass
    # find first { ... } block
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except ValueError:
                    return None
    return None


@_exclusive
def run(body: dict, cache, var_dir: str, *, _defer_record=False, dispatch_batch=None) -> dict:
    """Execute a prepared suite: correctness (loom-test) + timing
    (loom-benchmark). Appends to the suite's run history."""
    suite = re.sub(r'[^\w.-]', "_", body.get("suite", "suite"))
    if suite in (".", ".."):
        raise ValueError("invalid suite")
    suite_dir = os.path.join(var_dir, "bench", suite)
    module_path = os.path.join(suite_dir, "module.loom")
    if not os.path.isfile(module_path):
        raise ValueError(f"no prepared module for suite {suite!r}; "
                         "call prepare first")
    mode = body.get("mode", "verify")
    device = body.get("device", "amdgpu")
    do_timing = body.get("timing", True)
    case_filter = body.get("case", "")

    with open(module_path, "r", encoding="utf-8") as f:
        module_source = f.read()
    digest = hashlib.sha256(module_source.encode()).hexdigest()[:16]

    prepared = Path(suite_dir, "prepared.json")
    if body.get("digest", digest) != digest:
        raise ValueError("Suite changed. Prepare it again before running.")
    if prepared.exists():
        info = json.loads(prepared.read_text())
        if digest != info["digest"] or mode != info["mode"]:
            raise ValueError("Module or mode changed. Prepare this mode before running.")
        if info["issues"]:
            raise ValueError("; ".join(info["issues"]))
    elif mode == "authored":
        raise ValueError("Prepare the authored suite before running")
    result: dict = {"suite": suite, "mode": mode, "digest": digest,
                    "device": device, "timestamp": time.time()}

    # --- correctness ---------------------------------------------------------
    test_argv = [LOOM_TEST, module_path, f"--device={device}"]
    if mode == "capture":
        test_argv.append(f"--file-output-root={suite_dir}")
    if case_filter:
        test_argv.append(f"--case=@{case_filter}")
    t0 = time.time()
    test_res = _run_tool(test_argv, cwd=suite_dir)
    result["testSeconds"] = round(time.time() - t0, 2)
    result["testReturncode"] = test_res["returncode"]
    report = _parse_json_output(test_res["stdout"])
    result["testReport"] = report
    if report is None:
        result["testError"] = (test_res["stderr"][-2000:]
                               or test_res["stdout"][-2000:])
    else:
        result["testSummary"] = {
            "format": report.get("format"),
            "caseCount": report.get("case_count"),
            "sampleCount": report.get("sample_count"),
            "failedSampleCount": report.get("failed_sample_count"),
            "trialCount": report.get("trial_count"),
            "trials": [dict(scenario=t.get("scenario"), passed=t.get("passed"))
                       for t in (report.get("trials") or [])],
            "planningIssues": report.get("planning_issues", [])[:4],
            "failedTrialCount": report.get("failed_trial_count"),
            "skippedCaseCount": report.get("skipped_case_count"),
            "planningIssueCount": report.get("planning_issue_count"),
            "samples": [
                {"case": s.get("case"), "ordinal": s.get("sample_ordinal"),
                 "passed": s.get("passed"),
                 "expectations": s.get("expectations")}
                for s in (report.get("samples") or [])
            ],
        }

    samples = (report or {}).get("samples") or []
    trials = (report or {}).get("trials") or []
    passed = bool((samples or trials) and not test_res["returncode"]
                  and not any(report.get(k) for k in ("failed_sample_count", "failed_trial_count",
                                                      "planning_issue_count", "skipped_case_count"))
                  and not report.get("skipped_scenario_count")
                  and all(t.get("passed") for t in trials)
                  and all(s.get("passed") for s in samples))
    if passed and mode != "capture":
        for sample in [*samples, *trials]:
            expected = sample.get("expectations") or {}
            count = expected.get("passed_count", 0)
            if not count or count != expected.get("expectation_count", count):
                passed = False
    result["passed"] = passed
    if prepared.exists():
        result["linked"] = info.get("linked")
    if do_timing and mode in ("verify", "authored") and passed:
        _time_module(result, suite_dir, case_filter, dispatch_batch=dispatch_batch)
    if _defer_record:
        return result
    return _record(result, suite_dir)


def _time_module(result, suite_dir, case_filter="", *, dispatch_batch=None):
    device = result["device"]
    module_path = os.path.join(suite_dir, "module.loom")
    bench_out = os.path.join(suite_dir, "last_bench.json")
    Path(bench_out).unlink(missing_ok=True)
    bench_argv = [LOOM_BENCH, module_path, f"--device={device}",
                  f"--output={bench_out}"]
    if dispatch_batch is not None:
        bench_argv.extend(["--measure=dispatch_complete", f"--batch-size={dispatch_batch}",
                           "--warmup-iterations=4", "--max-batches=256", "--profile-final-batch=true",
                           "--input-ring-min-bytes=134217728"])
    if result["mode"] == "authored" and result["testSummary"].get("trialCount"):
        bench_argv.append("--scenario-correctness=true")
    if case_filter:
        bench_argv.append(f"--benchmark=@{case_filter}_bench")
    t0 = time.time()
    bench_res = _run_tool(bench_argv, cwd=suite_dir)
    result["benchSeconds"] = round(time.time() - t0, 2)
    result["benchReturncode"] = bench_res["returncode"]
    bench_report = None
    if os.path.isfile(bench_out):
        with open(bench_out) as f:
            try:
                bench_report = json.load(f)
            except ValueError:
                bench_report = None
    if bench_report is None:
        bench_report = _parse_json_output(bench_res["stdout"])
    result["benchReport"] = bench_report
    if bench_report is None:
        result["benchError"] = (bench_res["stderr"][-2000:]
                                or bench_res["stdout"][-2000:])
    else:
        # Cases report sample time. Scenarios report a normalized logical operation.
        items = bench_report.get("work_items", []) or \
            bench_report.get("workItems", [])
        timings = []
        for it in items:
            if not isinstance(it, dict):
                continue
            m = it.get("measurement", {}) or {}
            score = m.get("timing_interpretation", {}).get("score", "timing_ns")
            tns = m.get(score) or m.get("operation_timing_ns") or m.get("timing_ns") or {}
            entry = {
                "name": it.get("benchmark") or it.get("name") or "?",
                "case": it.get("case", it.get("scenario", "")),
                "configuration": it.get("configuration_ordinal"),
                "trial": it.get("trial_ordinal"),
                "dispatches": m.get("physical_dispatches_per_logical_operation"),
                "measurement": score,
                "state": it.get("state", ""),
                "iterations": tns.get("count"),
                "meanMs": (tns.get("mean") / 1e6
                           if tns.get("mean") is not None else None),
                "p50Ms": (tns.get("p50") / 1e6
                          if tns.get("p50") is not None else None),
                "minMs": (tns.get("min") / 1e6
                          if tns.get("min") is not None else None),
                "maxMs": (tns.get("max") / 1e6
                          if tns.get("max") is not None else None),
            }
            # per-launch info
            launches = it.get("launches", []) or []
            entry["launches"] = [
                {"entry": l.get("entry"),
                 "workgroups": (l.get("launch_config", {})
                                .get("workgroup_count", {}))}
                for l in launches]
            timings.append(entry)
        if (bench_res["returncode"] or not timings or
                any(t["state"] != "ok" or not t["meanMs"] for t in timings) or
                any(it.get("correctness", {}).get("state", "passed") != "passed" for it in items)):
            result["benchError"] = (bench_res["stderr"][-1500:] or
                                    str(bench_report.get("failures") or "No verified timings")[:1500])
        else:
            result["timings"] = timings


def _record(result, suite_dir):
    digest = result["digest"]
    runs_dir = os.path.join(suite_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns()}-{digest}"
    run_record = dict(result)
    # don't store full reports in history index; keep them in the record file
    with open(os.path.join(runs_dir, f"{run_id}.json"), "w") as f:
        json.dump(run_record, f, indent=1)
    result["runId"] = run_id

    # comparison vs previous verify run with the same digest
    result["previous"] = _previous_run_summary(runs_dir, run_id, digest)
    return result


def _previous_run_summary(runs_dir: str, run_id: str, digest: str) -> dict | None:
    try:
        files = sorted(f for f in os.listdir(runs_dir) if f.endswith(".json"))
    except OSError:
        return None
    for fn in reversed(files):
        if fn.startswith(run_id):
            continue
        try:
            with open(os.path.join(runs_dir, fn)) as f:
                prev = json.load(f)
        except (ValueError, OSError):
            continue
        if prev.get("digest") == digest and prev.get("mode") in ("verify", "authored") and prev.get("timings"):
            return {"runId": fn[:-5],
                    "timings": prev.get("timings"),
                    "testSummary": prev.get("testSummary")}
    return None


def read_run(var_dir, suite, run_id):
    if (not re.fullmatch(r"[\w.-]+", suite) or suite in (".", "..") or
            not re.fullmatch(r"\d{8}-\d{6}-(?:\d+-)?[a-f0-9]{16}", run_id)):
        raise ValueError("Invalid benchmark run")
    root = Path(var_dir, "bench").resolve()
    path = root / suite / "runs" / (run_id + ".json")
    if path.resolve() != path or not path.is_file():
        raise ValueError("Unknown benchmark run")
    record = json.loads(path.read_text())
    record.pop("testReport", None)
    record.pop("benchReport", None)
    return dict(record, runId=run_id)


def list_goldens(var_dir: str) -> dict:
    bench_root = os.path.join(var_dir, "bench")
    suites = []
    if os.path.isdir(bench_root):
        for name in sorted(os.listdir(bench_root)):
            sdir = os.path.join(bench_root, name)
            if not os.path.isdir(sdir):
                continue
            golden = os.path.join(sdir, "golden")
            goldens = sorted(os.listdir(golden)) if os.path.isdir(golden) \
                else []
            runs_dir = os.path.join(sdir, "runs")
            runs = sorted(os.listdir(runs_dir)) if os.path.isdir(runs_dir) \
                else []
            suites.append({"suite": name, "goldens": goldens,
                           "runCount": len(runs),
                           "runs": [r[:-5] for r in runs][-20:]})
    return {"suites": suites}


# Paired experiments ---------------------------------------------------------

def _comparison_args(body, cmd, launch, kernel, original, source):
    """Use one launch shape for both definitions. Never guess a weight size."""
    from ir_parser import build_use_def
    from starter.gen_gemm import FMT

    prefix = kernel.name + "."
    supplied = body.get("params", {})
    requested = body.get("bufferBytes", {})
    if not isinstance(supplied, dict) or not isinstance(requested, dict):
        raise ValueError("params and bufferBytes must be maps")
    stmts = {s.index: s for s in cmd.statements}
    defs, _ = build_use_def(cmd)
    tokens = body.get("tokens")
    mv = re.fullmatch(r"g_mv_\w+?_k(\d+)(?:_\w+)?", kernel.name)
    gemm = re.fullmatch(r"g_gemm_(\w+?)_(store|swiglu|acc)(?:_m\d+)?", kernel.name)
    if gemm and gemm[1] not in FMT:
        gemm = None
    if tokens is None:
        tg = re.search(r"%tg = index.constant (\d+)", original)
        tokens = int(tg[1]) if tg else (64 if gemm else 1)
    if type(tokens) is not int or not 1 <= tokens <= 8192:
        raise ValueError("tokens must be an integer in [1, 8192]")

    # The grid and matching device arguments must refer to the same value.
    params, dims, sizes = {}, {}, {}
    constraints = re.findall(
        r"index.assume %([\w.]+) \[range\(%[\w.]+, (\d+), (\d+)\)"
        r"(?:, multiple_of\(%[\w.]+, (\d+)\))?", original + "\n" + source)
    for args, refs in ((kernel.workload_args, launch.grid),
                       (kernel.launch_args, launch.args)):
        for pos, (name, typ) in enumerate(args):
            if typ not in _SCALAR_TYPES:
                continue
            key = name.removesuffix("_arg")
            val = supplied.get(prefix + name, supplied.get(prefix + key))
            if val is None and key in dims:
                val = dims[key]
            if val is None and pos < len(refs):
                val = _resolve_constant(refs[pos], defs, stmts)
            if val is None and key in ("rows", "tokens", "n_tokens"):
                val = tokens
                if gemm:
                    # Cover the same padded rows with either tile size.
                    step = max([64] + [int(m) for a, _, _, m in constraints
                                        if a == "rows_arg" and m])
                    val = (tokens + step - 1) // step * step
            if type(val) not in (int, float) or (not typ.startswith("f") and type(val) != int):
                raise ValueError(f"Set a numeric params value for {prefix}{name}")
            if key in dims:
                if dims[key] != val:
                    raise ValueError(f"Conflicting grid and launch values for {key}")
                continue
            dims[key] = val
            params[prefix + name] = val
    for name, lo, hi, multiple in constraints:
        val = dims.get(name.removesuffix("_arg"))
        if val is not None and (not int(lo) <= val <= int(hi)
                                or (multiple and val % int(multiple))):
            raise ValueError(f"{name}={val} violates the kernel range [{lo}, {hi}]"
                             + (f" or multiple of {multiple}" if multiple else ""))
    for key, multiple in body.get("multiples", {}).items():
        if (type(multiple) != int or multiple < 1 or key not in dims
                or dims[key] % multiple):
            raise ValueError(f"{key} must be a multiple of {multiple}")

    if (mv and {"tokens", "n"} <= dims.keys()) or (gemm and {"rows", "k", "n"} <= dims.keys()):
        n = dims["n"]
        if mv:
            k = int(mv[1])
            rows = dims["tokens"]
            strides = re.findall(r"%row_bytes = index.constant (\d+)", original + "\n" + source)
            if not strides:
                raise ValueError("Cannot determine the matrix-vector weight stride")
            row_bytes = max(map(int, strides))
            packed = all("%xq_view =" in text for text in (original, source))
            sizes["x"] = rows * k * (2 if packed else 4)
        else:
            k, rows = dims["k"], dims["rows"]
            fmt = FMT[gemm[1]]
            if k % fmt["block_values"]:
                raise ValueError("K must contain complete quantization blocks")
            row_bytes = k * fmt["block_bytes"] // fmt["block_values"]
            sizes.update(x=rows * k * 2, scales=rows * 8)
        sizes.update(w=n * row_bytes, w2=n * row_bytes, y=n * rows * 4, y2=n * rows * 4)
    else:
        for definition in (kernel, parse_text(source).by_name(kernel.name)):
            if not definition:
                raise ValueError("Missing candidate kernel definition")
            for arg, size in _dense_sizes(definition, dims).items():
                sizes[arg] = max(size, sizes.get(arg, 0))

    buffers = {}
    for arg, typ in kernel.launch_args:
        if typ != "buffer":
            continue
        key = prefix + arg
        size = requested.get(key, sizes.get(arg))
        if type(size) != int or size < max(sizes.get(arg, 0), 1):
            raise ValueError(f"Set bufferBytes for {key} to at least {max(sizes.get(arg, 0), 1)} bytes")
        buffers[key] = size
    return params, buffers, dims.get("tokens", tokens)


def _require_pass(report, outputs):
    summary = report.get("testSummary", {})
    samples = summary.get("samples", [])
    if (not report.get("passed") or report["testReturncode"] != 0 or len(samples) != 1
            or not samples[0].get("passed") or summary.get("planningIssueCount")
            or summary.get("failedSampleCount") or summary.get("skippedCaseCount")):
        raise ValueError(report.get("testError") or f"loom-test did not pass: {str(summary)[:1200]}")
    if outputs and (samples[0].get("expectations") or {}).get("passed_count") != len(outputs):
        raise ValueError("loom-test did not confirm every output")


def _execute_pair(pair, cache, var_dir, capture):
    """Capture once, check both against those bytes, then measure both."""
    def test(name, mode):
        return run(dict(suite=name, mode=mode, device=pair["device"], timing=False),
                   cache, var_dir, _defer_record=(mode == "verify"))

    capture_run = test(capture["suite"], "capture")
    pair["captureRunId"] = capture_run["runId"]
    _require_pass(capture_run, [])
    reports = {}
    for side in ("baseline", "candidate"):
        item = pair[side]
        root = Path(var_dir, "bench", item["suite"])
        for output in pair["outputs"]:
            golden = Path(capture["goldenDir"], f'{capture["cases"][0]["name"]}_{output}.npy')
            if not golden.is_file():
                raise ValueError("Missing captured output " + output)
            shutil.copyfile(golden, root / "golden" / golden.name)
        report = test(item["suite"], "verify")
        reports[side] = report
        item["passed"] = False
        if report["digest"] != item["digest"]:
            raise ValueError("Prepared module changed during comparison")
        _require_pass(report, pair["outputs"])
        item["passed"] = True

    for side, report in reports.items():
        item = pair[side]
        root = Path(var_dir, "bench", item["suite"])
        _time_module(report, str(root))
        item["runId"] = _record(report, str(root))["runId"]
        timings = report.get("timings", [])
        if (report["benchReturncode"] or len(timings) != 1 or timings[0]["state"] != "ok"
                or not timings[0]["meanMs"] or timings[0]["meanMs"] <= 0):
            raise ValueError(report.get("benchError") or f"Missing or invalid {side} timing")
        item.update({k: timings[0][k] for k in ("iterations", "meanMs", "p50Ms", "minMs")})
    pair["speedup"] = pair["baseline"]["meanMs"] / pair["candidate"]["meanMs"]
    pair["status"] = "verified"


@_exclusive
def compare(body: dict, cache, var_dir: str, source: str, *, project=None, overlay=None) -> dict:
    """Prepare or run one matched comparison without touching the model file."""
    path, command = body.get("caller", body["file"]), body["command"]
    pf = cache.get(path)
    cmd = pf.by_name(command)
    ids = body.get("nodeIds", [])
    if not cmd or cmd.kind != "command" or len(ids) != 1:
        raise ValueError("Choose one launch in a command")
    launch = next((s for s in cmd.statements if s.op == "kernel.launch"
                   and str(s.index) == str(ids[0]).removeprefix("n")), None)
    if launch and project and modules.definition(project, path, launch.callee) != body["file"]:
        raise ValueError("Variant source does not match the project definition")
    kernel = cache.get(body["file"]).by_name(launch.callee) if launch else None
    if not kernel or kernel.kind != "kernel" or kernel.line == kernel.end_line:
        raise ValueError("Select a launch with a local kernel definition")
    if not re.match(r'^kernel\.def [^\n]*?@' + re.escape(kernel.name) + r'\(', source.strip()):
        raise ValueError("Launch does not match the candidate kernel")
    original = _def_source(_source_lines(body["file"]), kernel)
    params, buffers, tokens = _comparison_args(body, cmd, launch, kernel, original, source)
    experiment = uuid.uuid4().hex
    prefix = f"pair-{experiment}-"
    inputs = dict(file=path, command=command, nodeIds=ids, params=params, bufferBytes=buffers)
    linked = modules.link(project, path, [kernel.name], LOOM_LINK) if project else None
    def build(label, mode, content):
        return prepare(dict(inputs, name=prefix + label, mode=mode), cache, var_dir,
                       paired=True, project=project, linked_source=content)
    baseline = build("baseline", "verify", linked)
    case = baseline["cases"][0]
    if case.get("error") or not case.get("outputs"):
        raise ValueError(case.get("error") or "No output buffers identified for verification")
    module = baseline["moduleSource"]
    if linked:
        edited = modules.link(project, path, [kernel.name], LOOM_LINK, overlay=overlay)
        candidate = build("candidate", "verify", edited)
        if candidate["moduleSource"].split("check.case public @")[-1] != module.split("check.case public @")[-1]:
            raise ValueError("Candidate changed the benchmark inputs or outputs")
    else:
        if module.count(original) != 1:
            raise ValueError("Kernel changed while preparing comparison")
        candidate = _store(var_dir, prefix + "candidate", "verify",
                           module.replace(original, source.rstrip() + "\n", 1),
                           baseline["cases"], baseline["argInfo"])
    capture = build("capture", "capture", linked)
    pair = dict(id=experiment, file=body["file"], caller=path, linked=baseline["linked"],
                command=command, nodeIds=ids,
                hash=hashlib.sha256(original.encode()).hexdigest(),
                sourceHash=hashlib.sha256(source.encode()).hexdigest(),
                kernel=kernel.name, variant=body["variant"], tokens=tokens, seed=1000,
                device=body.get("device", "amdgpu"), timestamp=time.time(),
                status="prepared", argInfo=baseline["argInfo"], outputs=case["outputs"],
                baseline=dict(suite=baseline["suite"], digest=baseline["digest"]),
                candidate=dict(suite=candidate["suite"], digest=candidate["digest"]))
    if body.get("run") is True:
        try:
            _execute_pair(pair, cache, var_dir, capture)
        except (OSError, ValueError) as exc:
            pair.update(status="failed", error=str(exc))
    history = Path(var_dir, "comparisons")
    history.mkdir(exist_ok=True)
    filename = history / f"{experiment}.json"
    pending = filename.with_suffix(".pending")
    pending.write_text(json.dumps(pair, indent=1), encoding="utf-8")
    pending.replace(filename)
    return pair


def comparisons(var_dir: str, file: str, kernel="", variant="") -> list[dict]:
    matches = []
    for path in Path(var_dir, "comparisons").glob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if (file in (record.get("file"), record.get("caller")) and (not kernel or record.get("kernel") == kernel)
                and (not variant or record.get("variant") == variant)):
            matches.append(record)
    return sorted(matches, key=lambda x: x["timestamp"], reverse=True)
