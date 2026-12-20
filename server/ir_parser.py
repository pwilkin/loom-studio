"""Parser for Loom IR (.loom) source files.

Line-oriented parser for the MLIR-style textual IR used by hrx-loom.
Produces a structured model of top-level definitions (kernels, command
programs, functions) and their body statements, with SSA use-def chains,
region nesting (scf.if / scf.for / command.serial / command.concurrent)
and layer-cluster annotations from `// ---- layer N` comments.

The parser is tolerant: it is built for visualization and analysis, not
validation. `loom-compile` remains the authority on validity.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Statement:
    """One line of IR inside a definition body."""
    index: int                  # sequential statement index within the file
    line: int                   # 1-based source line number
    indent: int                 # region nesting depth at statement start
    results: list[str]          # SSA result names (without %)
    op: str                     # op name, e.g. "kernel.launch", "index.add"
    text: str                   # full original line (stripped)
    operands: list[str] = field(default_factory=list)  # SSA refs used (no %)
    regions: list[str] = field(default_factory=list)   # enclosing region ops
    region_ids: list[str] = field(default_factory=list)  # region instance ids
    callee: str | None = None   # @callee for launch/call ops
    grid: list[str] = field(default_factory=list)      # launch grid SSA refs
    args: list[str] = field(default_factory=list)      # call/launch arg SSA refs
    extra: dict = field(default_factory=dict)          # op-specific payload


@dataclass
class Definition:
    """A top-level definition: kernel.def, command.def, func.def, check.case."""
    kind: str                   # "kernel" | "command" | "func" | "check.case" | "other"
    name: str
    line: int                   # 1-based line of the definition header
    end_line: int               # 1-based line of the closing brace
    header: str                 # full header text
    export_name: str | None = None
    visibility: str = ""        # "public", "inline", ...
    workload_args: list[tuple[str, str]] = field(default_factory=list)
    launch_args: list[tuple[str, str]] = field(default_factory=list)
    results_type: str = ""
    statements: list[Statement] = field(default_factory=list)
    # kernel-specific: launch-config region statements (before `} launch(`)
    config_statements: list[Statement] = field(default_factory=list)


@dataclass
class ParsedFile:
    path: str
    definitions: list[Definition] = field(default_factory=list)
    comments: dict[int, str] = field(default_factory=dict)  # line -> comment
    layer_markers: list[tuple[int, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    dialect: str = "loom"        # "loom" | "native-aie2p" | "unknown"

    def by_name(self, name: str) -> Definition | None:
        declaration = None
        for d in self.definitions:
            if d.name == name:
                if d.end_line > d.line:
                    return d
                declaration = d
        return declaration

    def kernels(self) -> list[Definition]:
        return [d for d in self.definitions if d.kind == "kernel"]

    def commands(self) -> list[Definition]:
        return [d for d in self.definitions if d.kind == "command"]


# ---------------------------------------------------------------------------
# Regexes
# ---------------------------------------------------------------------------

_RE_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
_RE_SSA = re.compile(r'%([A-Za-z_][\w.]*)')
_RE_RESULTS = re.compile(r'^((?:%[\w.]+(?:\s*,\s*)?)+)\s*=\s*(.*)$')
_RE_OP = re.compile(r'^([a-z][\w.]*)')
_RE_NAME = re.compile(r'@([\w.]+)')
_RE_LAUNCH = re.compile(r'@([\w.]+)\s*(?:\[([^\]]*)\])?\s*\(([^)]*)\)\s*:')
_RE_PARAM = re.compile(r'%([\w.]+)\s*,\s*"([^"]*)"\s*:\s*(.+)$')
_RE_CONFIG_GET = re.compile(r'@([\w.]+)\s*:\s*(.+)$')
_RE_ALLOCA = re.compile(
    r'buffer\.alloca(?:<(\w+)>)?\s*(?:align\((\d+)\))?\s*(?:%([\w.]+))?\s*:\s*(.+)$')
_RE_BUFFER_VIEW = re.compile(
    r'%([\w.]+)\s*\[\s*%?([\w.]*)\s*\]\s*:\s*buffer\s*->\s*(.+)$')
_RE_DEF_HEADER = re.compile(r'^(kernel|command|func|check|config)\.(def|decl|case|benchmark|scenario)\b(.*)$')
_RE_ARG_LIST = re.compile(r'\(([^)]*)\)')
_RE_LAYER = re.compile(r'^-+\s*layer\s+(\d+)(.*)$')
_RE_FOR = re.compile(r'^%([\w.]+)\s*=\s*\[')

_REGION_OPS = {"scf.if", "scf.for", "scf.while", "command.serial",
               "command.concurrent", "scf.index_switch"}


def _strip_strings(text: str) -> str:
    return _RE_STRING.sub('""', text)


def _ssa_refs(text: str) -> list[str]:
    return _RE_SSA.findall(_strip_strings(text))


def _split_args(arg_text: str) -> list[tuple[str, str]]:
    """Parse `%name: type, %name2: type2` into [(name, type), ...]."""
    out = []
    for part in arg_text.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.match(r'^%([\w.]+)\s*:\s*(.+)$', part)
        if m:
            out.append((m.group(1), m.group(2).strip()))
        else:
            out.append((part.lstrip("%"), ""))
    return out


# ---------------------------------------------------------------------------
# Statement parsing
# ---------------------------------------------------------------------------

def _parse_statement(text: str, index: int, line: int, indent: int,
                     regions: list[str], region_ids: list[str]
                     ) -> Statement | None:
    """Parse one body line into a Statement. None for blank/comment lines."""
    stripped = text.strip()
    if not stripped or stripped.startswith("//"):
        return None

    results: list[str] = []
    rest = stripped
    m = _RE_RESULTS.match(stripped)
    if m:
        results = [r.strip().lstrip("%") for r in m.group(1).split(",")]
        rest = m.group(2).strip()

    m = _RE_OP.match(rest)
    if not m:
        return None
    op = m.group(1)
    operand_text = rest[m.end():]

    st = Statement(index=index, line=line, indent=indent, results=results,
                   op=op, text=stripped, regions=list(regions),
                   region_ids=list(region_ids))

    if op in ("kernel.launch", "command.launch", "func.call"):
        lm = _RE_LAUNCH.search(_strip_strings(operand_text))
        if lm:
            st.callee = lm.group(1)
            if lm.group(2):
                st.grid = [g.strip().lstrip("%") for g in lm.group(2).split(",")
                           if g.strip()]
            if lm.group(3):
                st.args = [a.strip().lstrip("%") for a in lm.group(3).split(",")
                           if a.strip()]
        st.operands = _ssa_refs(operand_text)
    elif op == "command.parameter":
        pm = _RE_PARAM.search(operand_text)
        if pm:
            st.extra["source"] = pm.group(1)
            st.extra["param_name"] = pm.group(2)
            st.extra["view_type"] = pm.group(3).strip()
        st.operands = _ssa_refs(operand_text)
    elif op == "config.get":
        cm = _RE_CONFIG_GET.search(operand_text)
        if cm:
            st.extra["config_name"] = cm.group(1)
            st.extra["type"] = cm.group(2).strip()
    elif op == "buffer.alloca":
        am = _RE_ALLOCA.search(operand_text)
        if am:
            st.extra["storage"] = am.group(1) or ""
            st.extra["align"] = am.group(2) or ""
            st.extra["size_ref"] = am.group(3) or ""
            st.extra["type"] = am.group(4).strip()
        st.operands = _ssa_refs(operand_text)
    elif op == "buffer.view":
        vm = _RE_BUFFER_VIEW.search(operand_text)
        if vm:
            st.extra["source"] = vm.group(1)
            st.extra["offset_ref"] = vm.group(2)
            st.extra["view_type"] = vm.group(3).strip()
        st.operands = _ssa_refs(operand_text)
    elif op == "scf.for":
        # %result = scf.for %var = [%lo to %hi step %step](%acc = %init) -> (t) {
        fm = _RE_FOR.match(operand_text.strip())
        loop_var = None
        if fm:
            loop_var = fm.group(1)
            st.extra["loop_var"] = loop_var
            st.results.append(loop_var)  # loop var is defined here
        # iter_args: (%acc = %init : type, %acc2 = %init2 : type, ...) —
        # each defined here, init used. Match after "(" or "," since only
        # the first iter_arg directly follows the opening paren.
        for im in re.finditer(r'[, (]\s*%([\w.]+)\s*=\s*%([\w.]+)\s*:',
                              operand_text):
            st.results.append(im.group(1))
        st.operands = [r for r in _ssa_refs(operand_text)
                       if r != loop_var and r not in st.results]
        st.extra["header"] = operand_text.strip()
    elif op in ("scf.if", "scf.while", "scf.index_switch"):
        st.operands = _ssa_refs(operand_text)
        st.extra["header"] = operand_text.strip()
    elif op == "kernel.launch.config":
        st.operands = _ssa_refs(operand_text)
        st.extra["header"] = operand_text.strip()
    else:
        st.operands = _ssa_refs(operand_text)

    return st


# ---------------------------------------------------------------------------
# Definition header parsing
# ---------------------------------------------------------------------------

def _parse_def_header(line: str, line_no: int) -> Definition | None:
    m = _RE_DEF_HEADER.match(line)
    if not m:
        if re.match(r'^(global|hal)\.', line):
            name_m = _RE_NAME.search(line)
            return Definition(kind="other",
                              name=name_m.group(1) if name_m else "",
                              line=line_no, end_line=line_no, header=line)
        return None

    domain, form, rest = m.group(1), m.group(2), m.group(3)
    # target(@device) precedes the definition's own symbol in GPU libraries.
    name_m = re.search(r'@([\w.]+)(?=\s*\()', rest) or _RE_NAME.search(rest)
    name = name_m.group(1) if name_m else ""

    if form in ("decl", "benchmark"):
        kind = {"kernel": "kernel", "command": "command", "func": "func",
                "check": "other", "config": "config"}[domain]
        return Definition(kind=kind, name=name, line=line_no,
                          end_line=line_no, header=line)

    if domain == "check" and form in ("case", "scenario"):
        return Definition(kind="check." + form, name=name, line=line_no,
                          end_line=line_no, header=line)

    kind = {"kernel": "kernel", "command": "command", "func": "func",
            "config": "config"}[domain]
    d = Definition(kind=kind, name=name, line=line_no, end_line=line_no,
                   header=line)

    em = re.search(r'export\("([^"]+)"\)', rest)
    if em:
        d.export_name = em.group(1)
    vm = re.match(r'\s*(public|private|inline)\b', rest)
    if vm:
        d.visibility = vm.group(1)

    after_name = rest[name_m.end():] if name_m else rest
    am = _RE_ARG_LIST.search(after_name)
    if am:
        d.workload_args = _split_args(am.group(1))
        lm = re.search(r'\blaunch\s*\(([^)]*)\)', after_name)
        if lm:
            d.launch_args = _split_args(lm.group(1))
    rm = re.search(r'->\s*\(([^)]*)\)', after_name)
    if rm:
        d.results_type = rm.group(1).strip()
    return d


# ---------------------------------------------------------------------------
# Main parse loop
# ---------------------------------------------------------------------------

def parse_file(path: str) -> ParsedFile:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return parse_text(f.read(), path)


def parse_text(text: str, path: str = "<variant>") -> ParsedFile:
    pf = ParsedFile(path=path)
    lines = text.splitlines(keepends=True)

    # Foreign dialect detection: native NPU targets use a different syntax
    # family (aie2p.target / low.func.def) that this parser does not cover.
    head = "".join(lines[:5])
    if "aie2p.target" in head or "low.func.def" in head or "low.kernel.def" in head:
        pf.dialect = "native-aie2p"
        pf.warnings.append(
            f"{path}: native AIE2P dialect detected; not parsed by loom-studio")
        return pf

    stmt_index = 0
    i = 0
    n = len(lines)
    current: Definition | None = None
    region_stack: list[tuple[str, str]] = []  # (display name, instance id)
    in_kernel_config = False
    pending_layer: str | None = None

    while i < n:
        raw = lines[i]
        line_no = i + 1
        stripped = raw.strip()

        # Comments ---------------------------------------------------------
        if stripped.startswith("//"):
            comment = stripped[2:].strip()
            pf.comments[line_no] = comment
            lm = _RE_LAYER.match(comment)
            if lm:
                label = f"layer {lm.group(1)}"
                tail = lm.group(2).strip().strip("()").strip()
                if tail:
                    label += f" ({tail})"
                pf.layer_markers.append((line_no, label))
                pending_layer = label
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        # Inside a definition body -----------------------------------------
        if current is not None:
            work = _strip_strings(stripped)

            # kernel: `} launch(%args) {` transitions config -> body
            if current.kind == "kernel" and in_kernel_config:
                if re.match(r'^\}\s*launch\s*\(', work):
                    lm = re.search(r'\blaunch\s*\(([^)]*)\)', stripped)
                    if lm:
                        current.launch_args = _split_args(lm.group(1))
                    in_kernel_config = False
                    region_stack.clear()
                    i += 1
                    continue

            # leading closers (counted on raw text; strings never lead a line)
            closes = len(stripped) - len(stripped.lstrip("}"))
            rest = stripped[closes:].strip()
            rest_work = _strip_strings(rest)

            if rest == "":
                # pure closer line: pop regions; a closer that finds the
                # stack already empty closes the definition itself
                remaining = closes
                while remaining > 0:
                    if region_stack:
                        region_stack.pop()
                    elif in_kernel_config:
                        pf.warnings.append(
                            f"{path}:{line_no}: unexpected closer in kernel config")
                    else:
                        current.end_line = line_no
                        current = None
                    remaining -= 1
                i += 1
                continue

            if rest_work.startswith("else"):
                # `} else {` — the else branch is its own region instance,
                # exclusive with the if branch. The instance id encodes the
                # pairing: else(<if instance id>) so graph analysis can
                # detect exclusive branches.
                popped_id = None
                for _ in range(closes):
                    if region_stack:
                        popped_id = region_stack.pop()[1]
                else_id = f"else({popped_id})" if popped_id \
                    else f"scf.else#{line_no}"
                # Generated kernels often place the entire else branch on one line.
                body = rest.partition("{")[2].strip()
                region_stack.append(("scf.else", else_id))
                if body:
                    branch = _parse_statement(body.removesuffix("}").strip(), stmt_index,
                                              line_no, len(region_stack),
                                              [r for r, _ in region_stack], [r for _, r in region_stack])
                    if branch:
                        (current.config_statements if in_kernel_config else current.statements).append(branch)
                        stmt_index += 1
                if rest_work.count("{") <= rest_work.count("}"):
                    region_stack.pop()
                i += 1
                continue

            if closes > 0 and _RE_DEF_HEADER.match(rest_work):
                # compact style: `}kernel.def @x {` — closer + new header on
                # one line. End the current definition, reprocess the rest.
                for _ in range(max(0, closes - 1)):
                    if region_stack:
                        region_stack.pop()
                current.end_line = line_no
                current = None
                lines[i] = rest + "\n"
                continue  # reprocess lines[i] as a top-level line

            if closes > 0:
                for _ in range(closes):
                    if region_stack:
                        region_stack.pop()

            # net region opens on the remainder of this line
            opens = rest_work.count("{")
            mid_closes = rest_work.count("}")

            st = _parse_statement(rest, stmt_index, line_no,
                                  len(region_stack),
                                  [d for d, _ in region_stack],
                                  [i for _, i in region_stack])
            if st is not None:
                stmt_index += 1
                if pending_layer is not None:
                    st.extra["layer"] = pending_layer
                if current.kind == "kernel" and in_kernel_config:
                    current.config_statements.append(st)
                else:
                    current.statements.append(st)
                if opens > mid_closes:
                    disp = st.op if st.op in _REGION_OPS else f"{st.op}#region"
                    region_stack.append((disp, f"{disp}@{st.index}"))
                # A line can end a region after an instruction, e.g.
                # "scf.yield %x : i32 } else { scf.yield %y : i32 }".
                for _ in range(mid_closes - opens):
                    if region_stack:
                        region_stack.pop()
            else:
                pf.warnings.append(
                    f"{path}:{line_no}: unparsed: {stripped[:80]}")
            i += 1
            continue

        # Top level ---------------------------------------------------------
        d = _parse_def_header(stripped, line_no)
        if d is not None:
            pf.definitions.append(d)
            if d.kind in ("kernel", "command", "func", "check.case", "check.scenario") and \
                    _strip_strings(stripped).endswith("{"):
                current = d
                region_stack = []
                in_kernel_config = (d.kind == "kernel")
                pending_layer = None  # layer markers are per-definition
            i += 1
            continue

        pf.warnings.append(f"{path}:{line_no}: unparsed top-level: {stripped[:80]}")
        i += 1

    if current is not None:
        current.end_line = n
        pf.warnings.append(f"{path}: unterminated definition @{current.name}")

    return pf


# ---------------------------------------------------------------------------
# Use-def analysis
# ---------------------------------------------------------------------------

def build_use_def(defn: Definition) -> tuple[dict[str, int], dict[int, list[str]]]:
    """Return (def_map, use_map) for a definition's statements.

    def_map: SSA name -> statement index that defines it (-1 = block arg)
    use_map: statement index -> list of SSA names it uses
    """
    def_map: dict[str, int] = {}
    use_map: dict[int, list[str]] = {}
    for name, _ in defn.workload_args:
        def_map.setdefault(name, -1)
    for name, _ in defn.launch_args:
        def_map.setdefault(name, -1)
    for st in defn.statements + defn.config_statements:
        for r in st.results:
            def_map[r] = st.index
        use_map[st.index] = list(st.operands)
    return def_map, use_map


def kernel_buffer_access(defn: Definition) -> dict[str, set[str]]:
    """Analyze which launch args a kernel reads/writes.

    Returns {arg_name: set("read"|"write"|"readwrite")} based on
    buffer.view -> view.load/vector.load (read) and view.store/vector.store
    (write) chains inside the device body.
    """
    access: dict[str, set[str]] = {}
    if defn.kind != "kernel":
        return access

    arg_names = {name for name, _ in defn.launch_args}
    view_source: dict[str, str] = {}   # view SSA name -> arg name
    buf_source: dict[str, str] = {a: a for a in arg_names}

    for st in defn.statements:
        if st.op == "buffer.assume.noalias":
            for result, source in zip(st.results, st.operands):
                if source in buf_source:
                    buf_source[result] = buf_source[source]
        elif st.op == "buffer.view" and st.results:
            src = st.extra.get("source", "")
            if src in buf_source:
                view_source[st.results[0]] = buf_source[src]
            elif src in view_source:
                view_source[st.results[0]] = view_source[src]
        elif st.op in ("view.load", "vector.load", "vector.fragment.load"):
            for ref in st.operands:
                if ref in view_source:
                    access.setdefault(view_source[ref], set()).add("read")
        elif st.op in ("view.store", "vector.store", "vector.fragment.store"):
            for ref in st.operands:
                if ref in view_source:
                    access.setdefault(view_source[ref], set()).add("write")
        elif st.op in ("buffer.copy", "buffer.compare", "buffer.fill"):
            for ref in st.operands:
                if ref in buf_source:
                    access.setdefault(buf_source[ref], set()).add("readwrite")
    return access


def definition_source(lines, definition):
    """Slice one definition even when two share a compact }kernel.def line."""
    chunk = lines[definition.line - 1:definition.end_line]
    if chunk and chunk[0].lstrip().startswith("}"):
        chunk[0] = chunk[0].split("}", 1)[1].lstrip()
    if chunk and re.match(r"^\s*}\s*\w+\.def\b", chunk[-1]):
        chunk[-1] = chunk[-1].split("}", 1)[0] + "}\n"
    return "".join(chunk)
