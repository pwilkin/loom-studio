"""Graph construction from parsed Loom IR.

Builds visualization-ready graph models:

- command_graph(): a command program's kernel launches as nodes, with
  buffer-flow edges (last-writer -> reader, using per-kernel read/write
  analysis), SSA data edges collapsed through scalar math, layer clusters
  from `// ---- layer N` markers, and a level-based layout.
- kernel_graph(): a kernel's device body as an SSA dataflow graph.
- file_summary(): top-level overview of a .loom file (programs, kernel
  library grouped by family, layer markers).
"""

from __future__ import annotations

import re
from collections import defaultdict

from analysis import family as _family, metadata, semantic_groups
from ir_parser import (Definition, ParsedFile, Statement, build_use_def,
                       kernel_buffer_access, parse_file)

# Ops whose results are visible graph nodes in command programs
_VISIBLE_DATA_OPS = {"buffer.alloca", "command.parameter", "config.get"}
_LAUNCH_OPS = {"kernel.launch", "command.launch"}

# Scalar/index math collapsed through when tracing data edges
_COLLAPSIBLE = re.compile(
    r"^(index\.|scalar\.|scf\.select|scf\.if|scf\.for|arith\.|config\.get)")




# ---------------------------------------------------------------------------
# File summary
# ---------------------------------------------------------------------------

def file_summary(pf: ParsedFile) -> dict:
    kernels = pf.kernels()
    families: dict[str, list[str]] = defaultdict(list)
    for k in kernels:
        families[_family(k.name)].append(k.name)

    commands = []
    for c in pf.commands():
        launches = [s for s in c.statements if s.op in _LAUNCH_OPS]
        callee_counts: dict[str, int] = defaultdict(int)
        for s in launches:
            callee_counts[s.callee or "?"] += 1
        commands.append({
            "name": c.name,
            "line": c.line,
            "endLine": c.end_line,
            "launchCount": len(launches),
            "statementCount": len(c.statements),
            "launchArgs": [{"name": n, "type": t} for n, t in c.launch_args],
            "workloadArgs": [{"name": n, "type": t} for n, t in c.workload_args],
            "topCallees": sorted(callee_counts.items(),
                                 key=lambda kv: -kv[1])[:12],
            "distinctCallees": len(callee_counts),
        })

    return {
        "path": pf.path,
        "dialect": pf.dialect,
        "warnings": pf.warnings[:20],
        "warningCount": len(pf.warnings),
        "kernelCount": len(kernels),
        "commandCount": len(pf.commands()),
        "funcCount": len([d for d in pf.definitions if d.kind == "func"]),
        "layerMarkers": [{"line": ln, "label": lb}
                         for ln, lb in pf.layer_markers],
        "kernelMetadata": {k.name: metadata(k) for k in kernels},
        "kernelFamilies": [
            {"family": fam, "count": len(names), "kernels": sorted(names)}
            for fam, names in sorted(families.items(),
                                     key=lambda kv: -len(kv[1]))
        ],
        "commands": commands,
    }


# ---------------------------------------------------------------------------
# Command program graph
# ---------------------------------------------------------------------------

def _resolve_buffer_root(ref: str, def_map: dict[str, int],
                         stmts: dict[int, Statement],
                         roots: set[str], depth: int = 0) -> tuple[str | None, str | None]:
    """Trace an SSA ref to its buffer root.

    Returns (root_name, via) where via describes the chain
    (e.g. 'param:blk.0.attn_qkv.weight' or 'view').
    """
    if depth > 12:
        return None, None
    if ref in roots:
        return ref, "root"
    idx = def_map.get(ref)
    if idx is None or idx < 0:
        return None, None
    st = stmts.get(idx)
    if st is None:
        return None, None
    if st.op == "buffer.alloca":
        return (st.results[0] if st.results else ref), "alloca"
    if st.op == "command.parameter":
        src = st.extra.get("source", "")
        root, _ = _resolve_buffer_root(src, def_map, stmts, roots, depth + 1)
        return root, f"param:{st.extra.get('param_name', '?')}"
    if st.op == "buffer.view":
        src = st.extra.get("source", "")
        root, via = _resolve_buffer_root(src, def_map, stmts, roots, depth + 1)
        return root, (via or "view")
    if st.op in ("func.call",):
        return None, f"call:{st.callee}"
    # scalar math producing a buffer? unusual; try first operand
    for op_ref in st.operands:
        root, via = _resolve_buffer_root(op_ref, def_map, stmts, roots, depth + 1)
        if root:
            return root, via
    return None, None


def _describe_ref(ref: str, def_map: dict[str, int],
                  stmts: dict[int, Statement], depth: int = 0) -> str:
    """Human description of an SSA ref with trivial constructs folded:
    constant value, config name, weight name, buffer name, or SSA name."""
    if depth > 10:
        return f"%{ref}"
    idx = def_map.get(ref)
    if idx is None or idx < 0:
        return f"%{ref}"
    st = stmts.get(idx)
    if st is None:
        return f"%{ref}"
    if st.op in ("index.constant", "scalar.constant"):
        m = re.search(r'-?\d+(?:\.\d+)?',
                      st.text.split(":", 1)[0].split("constant", 1)[-1])
        return m.group(0) if m else f"%{ref}"
    if st.op == "config.get":
        return f"@{st.extra.get('config_name', ref)}"
    if st.op == "command.parameter":
        return st.extra.get("param_name", f"%{ref}")
    if st.op == "buffer.alloca":
        return st.results[0] if st.results else f"%{ref}"
    if st.op == "buffer.view":
        return _describe_ref(st.extra.get("source", ""), def_map, stmts,
                             depth + 1)
    # fold through simple scalar/index math to the first meaningful operand
    for op_ref in st.operands:
        d = _describe_ref(op_ref, def_map, stmts, depth + 1)
        if d and not d.startswith("%"):
            return d
    return f"%{ref}"


def command_graph(pf: ParsedFile, command_name: str,
                  kernel_access_cache: dict[str, dict[str, set[str]]],
                  implementations: dict[str, Definition] | None = None
                  ) -> dict:
    """Build the data-flow graph for one command program.

    v2: nodes are kernel/command launches ONLY — constants, allocas,
    parameters and config gets are folded into node annotations
    (reads/writes/weights/gridDesc). Edges are buffer flow edges
    (last-writer -> reader, labeled with the buffer name). Parallel
    groups detect mutually independent launches (same dependency level
    and same region instance) and emit foreach-style groupings.
    """
    cmd = pf.by_name(command_name)
    if cmd is None or cmd.kind != "command":
        raise ValueError(f"no command program @{command_name}")

    stmts = {s.index: s for s in cmd.statements}
    def_map, _ = build_use_def(cmd)
    kernels = {k.name: k for k in pf.kernels()}
    kernels.update(implementations or {})

    def get_access(callee: str) -> dict[str, set[str]]:
        if callee not in kernel_access_cache:
            k = kernels.get(callee)
            kernel_access_cache[callee] = (
                kernel_buffer_access(k) if k is not None else {})
        return kernel_access_cache[callee]

    roots = {n for n, _ in cmd.launch_args}
    launches = [s for s in cmd.statements if s.op in _LAUNCH_OPS]

    # --- pass 1: resolve each launch's buffer args to roots + access -------
    # launch info: stmt.index -> {reads, writes, weights, flow: [(root, mode)]}
    info: dict[int, dict] = {}
    for st in launches:
        access = get_access(st.callee or "") if st.op == "kernel.launch" else {}
        kernel = kernels.get(st.callee or "")
        arg_names = ([n for n, _ in kernel.launch_args]
                     if kernel is not None else [])
        reads, writes, weights = [], [], []
        flow: list[tuple[str, str]] = []  # (root, "r"|"w"|"rw")
        for pos, arg_ref in enumerate(st.args):
            root, via = _resolve_buffer_root(arg_ref, def_map, stmts, roots)
            if root is None:
                continue
            arg_name = (arg_names[pos] if pos < len(arg_names) else "")
            modes = access.get(arg_name, set()) if arg_name else set()
            if not modes:
                modes = {"read"} if (via or "").startswith("param:") \
                    else {"read", "write"}
            is_weight = bool((via or "").startswith("param:"))
            # display name: weight param name, else the root SSA name
            disp = (via.split(":", 1)[1] if is_weight and ":" in via
                    else root)
            entry = {"name": disp, "kind":
                     "weight" if is_weight else
                     ("root" if root in roots else "buffer")}
            if "read" in modes or "readwrite" in modes:
                reads.append(dict(entry))
                flow.append((root, "r"))
            if "write" in modes or "readwrite" in modes:
                writes.append(dict(entry))
                flow.append((root, "w"))
            if is_weight:
                weights.append(disp)
        info[st.index] = {
            "reads": reads, "writes": writes, "weights": weights,
            "flow": flow,
            "gridDesc": [_describe_ref(g, def_map, stmts) for g in st.grid],
        }

    # --- pass 2: flow edges (last-writer -> reader, compatible regions) -----
    edges: list[dict] = []
    edge_keys: set[tuple] = set()

    def add_edge(frm: str, to: str, label: str):
        key = (frm, to, label)
        if key in edge_keys or frm == to:
            return
        edge_keys.add(key)
        edges.append({"from": frm, "to": to, "kind": "flow", "label": label})

    def region_path(st: Statement) -> tuple:
        return tuple(st.region_ids)

    def exclusive(a: tuple, b: tuple) -> bool:
        """True iff launches with region paths a and b can never co-execute:
        they diverged into the two branches of the same scf.if. Paths where
        one is a prefix of the other (nesting) or that diverged into
        different sequential ifs are NOT exclusive."""
        for x, y in zip(a, b):
            if x == y:
                continue
            # first divergence: exclusive iff these are an if/else pair
            return x == f"else({y})" or y == f"else({x})"
        return False  # one is a prefix of the other (nested)

    last_writer: dict[str, tuple[str, tuple]] = {}
    for st in launches:
        nid = f"n{st.index}"
        path = region_path(st)
        for root, mode in info[st.index]["flow"]:
            if mode in ("r", "rw"):
                lw = last_writer.get(root)
                if lw and lw[0] != nid and not exclusive(lw[1], path):
                    add_edge(lw[0], nid, root)
            if mode in ("w", "rw"):
                last_writer[root] = (nid, path)

    # reader->writer map from edges, for read annotations
    writer_of: dict[tuple[str, str], str] = {}
    for e in edges:
        writer_of[(e["to"], e["label"])] = e["from"]

    # --- nodes ---------------------------------------------------------------
    nodes: list[dict] = []
    for st in launches:
        nid = f"n{st.index}"
        inf = info[st.index]
        reads = []
        for r in inf["reads"]:
            r = dict(r)
            if r["kind"] == "buffer":
                r["from"] = writer_of.get((nid, r["name"]))
            else:
                r["from"] = None
            reads.append(r)
        nodes.append({
            "id": nid,
            "kind": "launch" if st.op == "kernel.launch" else "command",
            "label": st.callee or "?",
            "callee": st.callee,
            "line": st.line,
            "layer": st.extra.get("layer", ""),
            "region": list(st.regions),
            "regionIds": list(st.region_ids),
            "gridDesc": inf["gridDesc"],
            "reads": reads,
            "writes": inf["writes"],
            "weights": inf["weights"],
            "stmtIndex": st.index,
        })

    # --- clusters -------------------------------------------------------------
    has_layers = any(nd.get("layer") for nd in nodes)
    CHUNK = 250
    if not has_layers and len(nodes) > CHUNK:
        for i, nd in enumerate(nodes):
            chunk = i // CHUNK
            first = nodes[chunk * CHUNK]
            last = nodes[min((chunk + 1) * CHUNK, len(nodes)) - 1]
            nd["layer"] = f"L{first['line']}–{last['line']}"

    clusters: dict[str, dict] = {}
    for nd in nodes:
        key = nd.get("layer") or "(preamble)"
        c = clusters.setdefault(key, {
            "id": key, "label": key, "nodeIds": [],
            "launchCount": 0, "callees": defaultdict(int),
        })
        c["nodeIds"].append(nd["id"])
        c["launchCount"] += 1
        c["callees"][nd.get("callee") or "?"] += 1

    cluster_list = []
    for key, c in clusters.items():
        top = sorted(c["callees"].items(), key=lambda kv: -kv[1])[:6]
        cluster_list.append({
            "id": c["id"], "label": c["label"],
            "nodeIds": c["nodeIds"], "launchCount": c["launchCount"],
            "topCallees": top,
        })
    order = {nd["id"]: i for i, nd in enumerate(nodes)}
    cluster_list.sort(key=lambda c: min(order[n] for n in c["nodeIds"]))

    # --- per-cluster local levels ---------------------------------------------
    # Global levels span the whole program (layer 63 sits at depth ~900),
    # which makes intra-cluster layout unreadably wide. Re-rank levels within
    # each cluster using only intra-cluster flow edges: nodes whose
    # predecessors all live in other clusters start at local level 0.
    # Nodes are in source order and flow edges point forward, so one pass
    # computes longest-path levels.
    node_by_id = {nd["id"]: nd for nd in nodes}
    for cl in cluster_list:
        member_ids = set(cl["nodeIds"])
        local_preds: dict[str, list[str]] = defaultdict(list)
        for e in edges:
            if e["from"] in member_ids and e["to"] in member_ids:
                local_preds[e["to"]].append(e["from"])
        for nid in cl["nodeIds"]:  # source order
            nd = node_by_id[nid]
            nd["level"] = 1 + max(
                (node_by_id[p]["level"] for p in local_preds.get(nid, [])),
                default=-1)

    # --- parallel + select groups ---------------------------------------------
    # The IR uses nested scf.if/else chains for kernel-variant selection:
    # launches in the two branches of one if are EXCLUSIVE alternatives
    # (exactly one executes), while launches at the same dependency level in
    # different (sequential) ifs are independent and co-executable.
    # Levels here are per-cluster local levels (see above).
    #
    # Pass 1: greedily partition same-level launches into "select" cliques
    # (pairwise exclusive => alternatives, exactly one runs).
    # Pass 2: greedily group the resulting units (select cliques + singletons)
    # into "parallel" groups (all cross pairs non-exclusive => can run
    # concurrently). Same level => no dependency path between any members.
    def paths_exclusive(na: dict, nb: dict) -> bool:
        return exclusive(tuple(na["regionIds"]), tuple(nb["regionIds"]))

    groups: list[dict] = []
    for cl in cluster_list:
        members = [node_by_id[n] for n in cl["nodeIds"]]
        by_level: dict[int, list[dict]] = defaultdict(list)
        concurrent: list[dict] = []
        for nd in members:
            st = stmts[nd["stmtIndex"]]
            if "command.concurrent" in st.regions:
                concurrent.append(nd)
                continue
            by_level[nd["level"]].append(nd)
        gid = 0
        for lv in sorted(by_level):
            ordered = sorted(by_level[lv], key=lambda n: n["stmtIndex"])
            # pass 1: select cliques
            units: list[dict] = []
            current: list[dict] = []
            for nd in ordered:
                if current and all(paths_exclusive(nd, m) for m in current):
                    current.append(nd)
                else:
                    if current:
                        units.append(current)
                    current = [nd]
            if current:
                units.append(current)
            # emit select groups (size >= 2); singletons stay plain nodes
            unit_refs: list[dict] = []
            for u in units:
                if len(u) >= 2:
                    sg = {
                        "id": f"{cl['id']}#g{gid}", "cluster": cl["id"],
                        "kind": "select", "level": lv,
                        "label": f"select 1 of {len(u)}",
                        "nodeIds": [m["id"] for m in u],
                    }
                    gid += 1
                    groups.append(sg)
                    unit_refs.append({"kind": "select", "groupId": sg["id"],
                                      "nodes": u})
                else:
                    unit_refs.append({"kind": "node", "nodeId": u[0]["id"],
                                      "nodes": u})
            # pass 2: parallel groups over units
            pcurrent: list[dict] = []

            def units_coexecutable(u1: dict, u2: dict) -> bool:
                return all(not paths_exclusive(a, b)
                           for a in u1["nodes"] for b in u2["nodes"])

            def close_parallel():
                nonlocal gid
                if len(pcurrent) >= 2:
                    singles = [u for u in pcurrent if u["kind"] == "node"]
                    if len(singles) == len(pcurrent) and \
                            len({u["nodes"][0]["callee"] for u in singles}) == 1:
                        label = (f"foreach {singles[0]['nodes'][0]['callee']} "
                                 f"×{len(pcurrent)}")
                    else:
                        label = f"parallel ×{len(pcurrent)}"
                    groups.append({
                        "id": f"{cl['id']}#g{gid}", "cluster": cl["id"],
                        "kind": "parallel", "level": lv, "label": label,
                        "units": [{k: v for k, v in u.items() if k != "nodes"}
                                  for u in pcurrent],
                    })
                    gid += 1

            for u in unit_refs:
                if pcurrent and all(units_coexecutable(u, w)
                                    for w in pcurrent):
                    pcurrent.append(u)
                else:
                    close_parallel()
                    pcurrent = [u]
            close_parallel()
        if len(concurrent) >= 2:
            groups.append({
                "id": f"{cl['id']}#g{gid}", "cluster": cl["id"],
                "kind": "concurrent", "level": None,
                "label": f"concurrent ×{len(concurrent)}",
                "nodeIds": [m["id"] for m in concurrent],
            })

    # group membership: node -> innermost container (select group, or the
    # parallel group for singleton units inside one)
    group_of: dict[str, str] = {}
    for g in groups:
        if g["kind"] == "select" or g["kind"] == "concurrent":
            for nid in g["nodeIds"]:
                group_of[nid] = g["id"]
        elif g["kind"] == "parallel":
            for u in g["units"]:
                if u["kind"] == "node":
                    group_of[u["nodeId"]] = g["id"]

    # rows within (cluster, level), groups kept contiguous
    row_counters: dict[tuple, int] = defaultdict(int)
    for cl in cluster_list:
        members = [node_by_id[n] for n in cl["nodeIds"]]
        # order: by level, then group id (None last within level), then source
        def sort_key(nd):
            return (nd["level"], group_of.get(nd["id"], "~"), nd["stmtIndex"])
        for nd in sorted(members, key=sort_key):
            key = (cl["id"], nd["level"])
            nd["row"] = row_counters[key]
            row_counters[key] += 1

    max_level = max((nd["level"] for nd in nodes), default=0)

    return {
        "file": pf.path,
        "command": command_name,
        "launchArgs": [{"name": n, "type": t} for n, t in cmd.launch_args],
        "nodes": nodes,
        "edges": edges,
        "clusters": cluster_list,
        "groups": groups,
        "groupOf": group_of,
        "stats": {
            "nodeCount": len(nodes),
            "launchCount": len(launches),
            "edgeCount": len(edges),
            "flowEdges": len(edges),
            "groupCount": len(groups),
            "groupedLaunches": sum(
                len(g["nodeIds"]) for g in groups if "nodeIds" in g),
            "maxLevel": max_level,
            "line": cmd.line,
            "endLine": cmd.end_line,
        },
    }


# ---------------------------------------------------------------------------
# Kernel device-body graph
# ---------------------------------------------------------------------------

_KERNEL_OP_KINDS = {
    "buffer.view": "repack", "view.load": "load", "vector.load": "load",
    "view.store": "store", "vector.store": "store",
    "buffer.copy": "copy", "buffer.compare": "copy",
    "kernel.workgroup.id": "geometry", "kernel.workitem.id": "geometry",
    "kernel.launch.config": "geometry",
    "scf.if": "control", "scf.for": "control", "scf.yield": "control",
    "scf.select": "control", "scf.while": "control",
    "func.call": "call", "kernel.return": "control",
}


def _kernel_op_kind(op: str) -> str:
    if op in _KERNEL_OP_KINDS:
        return _KERNEL_OP_KINDS[op]
    if op.startswith("vector."):
        return "vector"
    if op.startswith("scalar."):
        return "scalar"
    if op.startswith("index."):
        return "index"
    if op.startswith("buffer."):
        return "buffer"
    return "other"


def kernel_graph(pf: ParsedFile, kernel_name: str) -> dict:
    """Build the SSA dataflow graph for a kernel's device body.

    Also serves func.def definitions (kind "func") so the UI can drill
    from a func.call into the callee's body; those have no launch-config
    region and no buffer access report."""
    k = pf.by_name(kernel_name)
    if k is None or k.kind not in ("kernel", "func"):
        raise ValueError(f"no kernel or function @{kernel_name}")

    def_map, use_map = build_use_def(k)
    stmts = {s.index: s for s in k.statements}

    nodes = []
    for st in k.statements:
        nodes.append({
            "id": f"n{st.index}",
            "op": st.op,
            "kind": _kernel_op_kind(st.op),
            "label": st.op,
            "results": list(st.results),
            "operands": list(st.operands),
            "line": st.line,
            "depth": st.indent,
            "region": list(st.regions),
            "regionIds": list(st.region_ids),
            "text": st.text,
            "callee": st.callee,
            "extra": {kk: vv for kk, vv in st.extra.items()
                      if kk in ("view_type", "param_name", "config_name",
                                "storage", "loop_var", "header")},
        })
    # launch-config region nodes, marked separately
    for st in k.config_statements:
        nodes.append({
            "id": f"c{st.index}",
            "op": st.op,
            "kind": "config",
            "label": st.op,
            "results": list(st.results),
            "operands": list(st.operands),
            "line": st.line,
            "depth": st.indent,
            "region": ["launch-config"],
            "regionIds": ["launch-config"],
            "text": st.text,
            "extra": {},
        })

    edges = []
    for st in k.statements + k.config_statements:
        to_id = (f"n{st.index}" if st in k.statements else f"c{st.index}")
        for ref in st.operands:
            idx = def_map.get(ref)
            if idx is None or idx < 0:
                continue
            src = stmts.get(idx)
            if src is None:
                # defined in config region
                edges.append({"from": f"c{idx}", "to": to_id,
                              "kind": "ssa", "label": ref})
            else:
                edges.append({"from": f"n{idx}", "to": to_id,
                              "kind": "ssa", "label": ref})

    # layout: topological level by SSA depth
    preds: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        preds[e["to"]].append(e["from"])
    level: dict[str, int] = {}
    for nd in nodes:
        nid = nd["id"]
        ps = preds.get(nid, [])
        level[nid] = 1 + max((level.get(p, 0) for p in ps), default=-1)
    row_counters: dict[int, int] = defaultdict(int)
    for nd in nodes:
        nid = nd["id"]
        nd["level"] = level[nid]
        nd["row"] = row_counters[level[nid]]
        row_counters[level[nid]] += 1

    access = kernel_buffer_access(k)

    return {
        "file": pf.path,
        "kernel": kernel_name,
        "groups": semantic_groups(nodes, edges),
        "defKind": k.kind,
        "exportName": k.export_name,
        "line": k.line,
        "endLine": k.end_line,
        "resultsType": k.results_type,
        "workloadArgs": [{"name": n, "type": t} for n, t in k.workload_args],
        "launchArgs": [{"name": n, "type": t} for n, t in k.launch_args],
        "bufferAccess": {a: sorted(m) for a, m in access.items()},
        "nodes": nodes,
        "edges": edges,
        "stats": {
            "nodeCount": len(nodes),
            "edgeCount": len(edges),
            "maxLevel": max(level.values()) if level else 0,
        },
    }


# ---------------------------------------------------------------------------
# Cache helper
# ---------------------------------------------------------------------------

class FileCache:
    """Parse cache keyed by (path, mtime)."""

    def __init__(self):
        self._cache: dict[str, tuple[tuple[int, int, int], ParsedFile]] = {}
        self._access_cache: dict[str, dict[str, dict[str, set[str]]]] = {}

    def get(self, path: str) -> ParsedFile:
        import os
        stat = os.stat(path)
        mtime = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        entry = self._cache.get(path)
        if entry and entry[0] == mtime:
            return entry[1]
        pf = parse_file(path)
        self._access_cache.pop(path, None)
        self._cache[path] = (mtime, pf)
        return pf

    def access_cache(self, path: str) -> dict[str, dict[str, set[str]]]:
        return self._access_cache.setdefault(path, {})
