"""Static facts from the open program. No generator or device is needed."""
from collections import Counter
import operator
import re

_MV = re.compile(r"(?:\w+_)?mv_(\w+?)_k(\d+)(?:_(swiglu|pair))?(?:_t(\d+))?(_q8)?(?:_r(\d+))?")
_MM = re.compile(r"(?:\w+_)?gemm_(\w+?)_(store|swiglu|acc|add)(?:_m(\d+))?(_rt)?")
_CONST = re.compile(r"\b(?:index|scalar)\.constant\s+(-?\d+|true|false)\s*:")
_CMP = re.compile(r"\.cmpi?\s+(\w+),")
_COMPARE = {"eq": ("=", operator.eq), "ne": ("≠", operator.ne),
            "lt": ("<", operator.lt), "gt": (">", operator.gt),
            "le": ("≤", operator.le), "ge": ("≥", operator.ge)}
_BINARY = {"add": ("+", operator.add), "sub": ("−", operator.sub),
           "mul": ("×", operator.mul), "div": ("÷", operator.floordiv),
           "rem": ("mod", operator.mod), "andi": ("&", operator.and_),
           "ori": ("|", operator.or_), "xori": ("xor", operator.xor),
           "min": ("min", min), "max": ("max", max)}


def family(name):
    return "_".join(p for p in name.split("_") if not re.fullmatch(r"[trm]\d+", p))


def metadata(kernel):
    name = kernel.name
    params = {}
    kind = "other"
    mv = _MV.fullmatch(name)
    mm = _MM.fullmatch(name)
    if mv:
        kind = "mv"
        fmt, k, fusion, tg, iq, rows = mv.groups()
        params.update(format=fmt, K=int(k), R=int(rows or 16), TG=int(tg or 1),
                      fusion=fusion or "none", activation="q8" if iq else "float")
    elif mm:
        kind = "gemm"
        fmt, mode, tile, rt = mm.groups()
        params.update(format=fmt, mode=mode, M=int(tile or 64), runtime=bool(rt))
    else:
        for part in name.split("_"):
            if re.fullmatch(r"[trm]\d+", part):
                params[{"t": "TG", "r": "R", "m": "M"}[part[0]]] = int(part[1:])
    # Constants take precedence over naming defaults (also for edited variants).
    constants = {}
    for st in kernel.config_statements:
        if st.results and (m := _CONST.search(st.text)) and m[1].isdigit():
            constants[st.results[0]] = int(m[1])
        if (st.results == ["row_tiles"] and st.op == "index.div" and
                st.operands and st.operands[-1] in constants):
            params["M"] = constants[st.operands[-1]]
    for key, arg in (("rows_per", "R"), ("tg", "TG"), ("lanes", "lanes")):
        if key in constants:
            params[arg] = constants[key]
    if "lanes" in params and params["lanes"] % 32 == 0:
        params["waves32"] = params["lanes"] // 32
    dots = sum(st.op == "vector.dot4i" for st in kernel.statements)
    if dots:
        params["dot4i"] = dots
    return dict(family=family(name), kind=kind, parameters=params,
                line=kernel.line, endLine=kernel.end_line)


def _evaluate(st, scopes, config):
    """Return a known integer or None, plus a bounded expression for display."""
    args = [next((scope[r] for scope in reversed(scopes) if r in scope), (None, "%"+r))
            for r in st.operands]
    if st.op == "config.get":
        key = st.extra.get("config_name", "")
        return config.get(key), key
    m = _CONST.search(st.text)
    if m:
        return int({"true": "1", "false": "0"}.get(m[1], m[1])), m[1]
    if st.op in ("index.assume", "scalar.assume") and args:
        return args[0]
    if st.op == "scf.select" and len(args) == 3 and args[0][0] is not None:
        return args[1 if args[0][0] else 2]
    if len(args) == 2:
        (a, left), (b, right) = args
        op = st.op.partition(".")[2]
        cmp = _CMP.search(st.text)
        if cmp:
            op = cmp[1]
            pair = _COMPARE.get(op.lstrip("us"))
        else:
            pair = _BINARY.get(op) if st.op.startswith(("index.", "scalar.")) else None
        if pair:
            symbol, fn = pair
            expr = f"({left} {symbol} {right})"
            value = None
            if a is not None and b is not None and not (b == 0 and op in ("rem", "div")):
                if not op.startswith("u") or min(a, b) >= 0:
                    value = fn(a, b)
                    if value.bit_length() > 63 or (st.op.startswith("index.") and value < 0):
                        value = None
            return value, expr if len(expr) <= 160 else st.text[:160]
    return None, "%" + st.results[0]


def dispatch(pf, command, tokens=1, name="", config=None, *, resolve_inputs=False):
    cmd = pf.by_name(command)
    if not cmd or cmd.kind != "command":
        raise ValueError("Select a command in this file")
    tokens = int(tokens)
    if not 1 <= tokens <= 2**31 - 1:
        raise ValueError("Token count must be a positive 32-bit integer")
    config = dict(config or {})
    if any(type(v) is not int or not 0 <= v < 2**63 for v in config.values()):
        raise ValueError("Configuration values must be nonnegative integers")
    config["llm.tokens"] = tokens
    keys = set()
    scopes, path, guards = [{}], [], {}
    counts = dict(active=0, inactive=0, unknown=0)
    sites = []
    for st in cmd.statements:
        while path and path != st.region_ids[:len(path)]:
            scopes.pop()
            path.pop()
        for region in st.region_ids[len(path):]:
            scopes.append({})
            path.append(region)
        if st.op == "config.get":
            keys.add(st.extra.get("config_name", ""))
        if st.op == "scf.if" and st.operands:
            ref = st.operands[0]
            val, expr = next((s[ref] for s in reversed(scopes) if ref in s), (None, "%"+ref))
            guards[f"scf.if@{st.index}"] = dict(expression=expr, line=st.line,
                                               value=None if val is None else bool(val))
        if st.results:
            value = _evaluate(st, scopes, config)
            for ref in st.results:
                scopes[-1][ref] = value if len(st.results) == 1 else (None, "%"+ref)
        if st.op not in ("kernel.launch", "command.launch") or (name and name != st.callee):
            continue
        conditions = []
        for region in path:
            positive = not region.startswith("else(")
            key = region if positive else region[5:-1]
            guard = guards.get(key) or dict(expression=region, value=None, line=None)
            conditions.append(dict(guard, expected=positive))
        state = "active"
        for condition in conditions:
            if condition["value"] is None:
                state = "unknown"
            elif condition["value"] != condition["expected"]:
                state = "inactive"
                break
        counts[state] += 1
        sites.append(dict(id=f"n{st.index}", line=st.line, kernel=st.callee,
                          state=state, conditions=conditions, grid=st.grid, args=st.args))
        if resolve_inputs:
            sites[-1]["values"] = {ref: next(s[ref][0] for s in reversed(scopes) if ref in s)
                                   for ref in [*st.grid, *st.args] if any(ref in s for s in scopes)}
    return dict(tokens=tokens, command=command, counts=counts, sites=sites,
                keys=sorted(keys), config=config)


def call_sites(pf, name):
    return [dict(id=f"n{s.index}", command=c.name, line=s.line, grid=s.grid, args=s.args)
            for c in pf.commands() for s in c.statements
            if s.op == "kernel.launch" and s.callee == name]


def _repetitions(nodes):
    """Recognize unrolled blocks by structure, including nested branches.

    Match operation, region depth, result and operand counts and callees.
    Ignore coordinates and SSA suffixes. The blocks are display groups, not
    assertions of interchangeability or runtime execution counts.
    """
    keys = [(n["op"], n["depth"], len(n["results"]), len(n["operands"]), n.get("callee"))
            for n in nodes]
    runs = {}
    i = 0
    while i < len(keys):
        op, _, _, _, _ = keys[i]
        # Avoid starting in the middle of the specialized dot-product chain.
        if nodes[i]["kind"] == "config" or op == "vector.dot4i":
            i += 1
            continue
        best = None
        for width in range(1, min(160, (len(keys)-i)//2)+1):
            if keys[i] != keys[i+width] or keys[i:i+width] != keys[i+width:i+2*width]:
                continue
            block = keys[i:i+width]
            ops = {k[0] for k in block}
            if "vector.dot4i" in ops or "kernel.barrier" in ops or not any(
                    x in ("view.load", "view.store", "func.call", "kernel.subgroup.shuffle",
                          "scalar.fmaf") or x.startswith("vector.") for x in ops):
                continue
            # A repeated scalar or vector op alone seldom delineates a stage.
            if (width < 3 or len(ops)==1) and not ops & {"vector.mma", "vector.fragment.store"}:
                continue
            count = 2
            while keys[i+count*width:i+(count+1)*width] == block:
                count += 1
            if i+count*width < len(nodes) and nodes[i+count*width]["op"] == "vector.dot4i":
                continue
            if best is None or count*width > best[0]:
                best = (count*width, width)
        if best:
            total, width = best
            runs[i] = (total, width)
            i += total
        else:
            i += 1
    return runs


def semantic_groups(nodes, edges):
    """Partition a kernel in source order. Link stages with actual SSA uses."""
    groups = []
    mapping = {}
    current = []

    def flush(width=None):
        if not current:
            return
        ops = Counter(n["op"] for n in current)
        if ops["kernel.return"] and len(current) == 1:
            label = "Return"
        elif current[0]["kind"] == "config":
            label = "Configure launch"
        elif ops["vector.dot4i"]:
            label = "Integer dot products"
        elif ops["scalar.logisticf"] and ops["scalar.fmaf"] and ops["view.load"]:
            label = "Convolve channels and apply SiLU"
        elif any("mma" in op for op in ops):
            label = "Matrix multiply and accumulate"
        elif ops["vector.expf"] and ops["vector.reduce"]:
            label = "Exponentiate and reduce"
        elif any("shuffle" in op or "reduce" in op for op in ops):
            label = "Exchange and reduce lanes"
        elif any("barrier" in op for op in ops):
            label = "Synchronize workgroup"
        elif any("store" in op for op in ops) or any("store" in (n.get("callee") or "") for n in current):
            label = "Store results"
        elif any("icodes" in (n.get("callee") or "") for n in current):
            label = "Decode weight codes"
        elif ops["vector.load"] and any("%xq_view[" in n["text"] for n in current):
            label = "Load quantized activations"
        elif any("load" in op for op in ops):
            label = "Load data"
        elif ops["func.call"]:
            label = "Call " + next((n.get("callee") or "helper" for n in current if n["op"] == "func.call"))
        elif ops["buffer.view"]:
            label = "Map buffers"
        elif any("kernel." in op or "index." in op for op in ops):
            label = "Compute indices and bounds"
        elif ops["vector.slice"] or ops["vector.bitcast"]:
            label = "Unpack vectors"
        elif ops["scalar.mulf"]:
            label = "Scale and combine"
        else:
            label = ops.most_common(1)[0][0]
        ids = [n["id"] for n in current]
        gid = len(groups)
        mapping.update(dict.fromkeys(ids, gid))
        groups.append(dict(id=gid, label=label, ids=ids, ops=dict(ops),
                           line=current[0]["line"], endLine=current[-1]["line"], inputs=[]))
        if width:
            groups[-1]["repetitions"] = [dict(start=n["line"], end=current[i+width-1]["line"],
                                               slot=i//width) for i, n in enumerate(current)
                                           if i % width == 0]
        current.clear()

    ordered = sorted(nodes, key=lambda n: n["line"])
    runs = _repetitions(ordered)
    dots = False
    skip = 0
    for i, node in enumerate(ordered):
        if i < skip:
            continue
        if i in runs:
            flush()
            total, width = runs[i]
            skip = i+total
            current.extend(ordered[i:skip])
            flush(width)
            dots = False
            continue
        op = node["op"]
        is_dot = op == "vector.dot4i" or (op == "vector.slice" and
                                          any(r.startswith("qk") for r in node["results"]))
        if current and (current[0]["kind"] == "config") != (node["kind"] == "config"):
            flush()
        if node["kind"] != "config":
            if is_dot and not dots:
                flush()
            if dots and not is_dot and op not in ("vector.extract", "scalar.sitofp",
                    "scalar.mulf", "scalar.subf", "scalar.addf"):
                flush()
                dots = False
            if not dots and (op in ("scf.for", "kernel.barrier") or
                    (current and len(current) > 24 and node["depth"] < current[-1]["depth"]) or
                    (op == "func.call" and "icodes" in (node.get("callee") or ""))):
                flush()
            dots |= is_dot
        current.append(node)
        if "barrier" in op:
            flush()
    flush()
    for edge in edges:
        a, b = mapping.get(edge["from"]), mapping.get(edge["to"])
        if a is not None and b is not None and a != b and a not in groups[b]["inputs"]:
            groups[b]["inputs"].append(a)
    return groups
