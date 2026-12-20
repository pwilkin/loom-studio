"""Immutable kernel experiments. Original model files are always read-only."""
import difflib
import hashlib
import json
from pathlib import Path
import re
import time
import uuid

import analysis
import bench
import generation
from ir_parser import parse_text, definition_source


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _root(var_dir, pf):
    return Path(var_dir) / "variants" / digest(pf.path)


def _kernel(pf, name):
    kernel = pf.by_name(name)
    if not kernel or kernel.kind != "kernel" or kernel.header.startswith("kernel.decl"):
        raise ValueError(f"Open a kernel definition for @{name}")
    return kernel


def _span(lines, kernel):
    return definition_source(lines, kernel)


def _diff(before, after, name):
    return "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                       f"original/{name}", f"candidate/{name}"))


def _validate(original, source):
    if not isinstance(source, str) or not 1 <= len(source) <= 2_000_000:
        raise ValueError("Provide one kernel definition, up to 2 MB")
    parsed = parse_text(source)
    if (parsed.warnings or len(parsed.definitions) != 1 or
            parsed.definitions[0].end_line != len(source.splitlines()) or
            not source.startswith("kernel.def ") or not source.endswith("}\n")):
        raise ValueError("Expected one complete kernel definition. " + " ".join(parsed.warnings[:2]))
    edited = parsed.definitions[0]
    if (edited.kind != "kernel" or edited.name != original.name or
            edited.export_name != original.export_name or
            edited.launch_args != original.launch_args or
            edited.workload_args != original.workload_args or
            not any(s.op == "kernel.return" for s in edited.statements)):
        raise ValueError("Keep the kernel name, export, arguments and kernel.return")
    return parsed


def load(var_dir, pf, variant):
    if not re.fullmatch("[0-9a-f]{32}", variant or ""):
        raise ValueError("Invalid variant ID")
    file = _root(var_dir, pf) / (variant + ".json")
    if not file.is_file():
        raise ValueError("No such variant for this source file")
    item = json.loads(file.read_text())
    if item["file"] != pf.path or item["id"] != variant or digest(item["source"]) != item["sourceHash"]:
        raise ValueError("Variant metadata does not match the saved source")
    return item


def _brief(item):
    return {k: item[k] for k in ("id", "name", "hash", "sourceHash", "label", "timestamp",
                                  "settings", "scope", "parent", "mode", "affected")}


def history(var_dir, pf, name, current_hash, file_hash):
    entries = []
    for path in _root(var_dir, pf).glob("*.json"):
        item = load(var_dir, pf, path.stem)
        if name == item["name"]:
            entries.append(dict(_brief(item), stale=item["hash"] != current_hash or item["fileHash"] != file_hash))
    return sorted(entries, key=lambda x: -x["timestamp"])


def describe(var_dir, pf, name):
    k = _kernel(pf, name)
    text = Path(pf.path).read_bytes().decode()
    lines = text.splitlines(True)
    source = _span(lines, k)
    sha = digest(source)
    file_hash = digest(text)
    info = generation.inspect(pf, name)
    return {**analysis.metadata(k), **info, "name": name, "hash": sha, "source": source,
            "fileHash": file_hash,
            "sites": analysis.call_sites(pf, name),
            "variants": history(var_dir, pf, name, sha, file_hash),
            "derived": [d.name for d in pf.kernels() if d.name == name + "_lv"],
            "comparisons": bench.comparisons(var_dir, pf.path, name)}


def _reapply(base, edited, generated):
    """Carry edits only through spans the new generator left unchanged."""
    if edited == base or edited == generated:
        return generated
    if generated == base:
        return edited
    old, custom, new = (s.splitlines(True) for s in (base, edited, generated))
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    blocks = matcher.get_matching_blocks()
    changes = difflib.SequenceMatcher(None, old, custom, autojunk=False).get_opcodes()
    for tag, i, j, a, b in reversed(changes):
        if tag == "equal":
            continue
        block = next((x for x in blocks if x.size and x.a <= i and j <= x.a + x.size
                      and (i != j or x.a < i < x.a + x.size)), None)
        if not block:
            raise ValueError(f"Generation conflicts with a local edit near line {i+1}. "
                             "Edit the current source directly to resolve it.")
        offset = block.b - block.a
        new[i+offset:j+offset] = custom[a:b]
    return "".join(new)


def _related(pf, lines, name, source, scope):
    if scope == "single":
        return {}
    if scope == "base":
        other = _kernel(pf, name + "_lv")
        base = _span(lines, _kernel(pf, name))
        result = _reapply(generation.derive_live(name, base), _span(lines, other),
                          generation.derive_live(name, source))
        _validate(other, result)
        return {other.name: result}
    if scope != "transformation" or not name.endswith("_lv"):
        raise ValueError("Choose single, base or a live-row transformation")
    # Restrict shared edits to the common part of the guard. View shapes and
    # row variables above this marker are specific to each derived kernel.
    old = _span(lines, _kernel(pf, name))
    start = old.find("  %lv_dead = ")
    stop = old.find("  scf.if %lv_live {\n", start)
    if start < 0 or stop <= start or not source.startswith(old[:start]) or not source.endswith(old[stop:]):
        raise ValueError("Edit only the shared %lv_dead and %lv_live guard before scf.if")
    guard = old[start:stop]
    replacement = source[start:-len(old[stop:])]
    related = {}
    for other in pf.kernels():
        if other.name != name and other.name.endswith("_lv"):
            text = _span(lines, other)
            if text.count(guard) == 1:
                result = text.replace(guard, replacement)
                _validate(other, result)
                related[other.name] = result
    if not related:
        raise ValueError("No other kernel has the same guard")
    return related


def edit(var_dir, pf, body, save=False):
    name = body["name"]
    k = _kernel(pf, name)
    text = Path(pf.path).read_bytes().decode()
    lines = text.splitlines(True)
    original = _span(lines, k)
    sha = digest(original)
    if (save or body.get("hash")) and body.get("hash") != sha:
        raise ValueError("Source changed or hash missing. Inspect this kernel again.")
    if body.get("fileHash") and body["fileHash"] != digest(text):
        raise ValueError("The program changed. Refresh before editing.")
    parent = load(var_dir, pf, body["parent"]) if body.get("parent") else None
    if parent and (parent["name"] != name or parent["fileHash"] != digest(text)):
        raise ValueError("Parent belongs to another kernel or program revision")
    current = parent["source"] if parent else original
    info = generation.inspect(pf, name)
    settings = parent["settings"] if parent else info["settings"]
    provenance = parent["provenance"].copy() if parent else {
        key: info.get(key) for key in ("revision", "generator", "status", "origins", "base", "multiples")}
    if type(body.get("cleanGeneration", False)) is not bool:
        raise ValueError("cleanGeneration must be a boolean")
    if "source" in body:
        if "settings" in body:
            raise ValueError("Use settings or source, one at a time")
        mode = "manual"
        if not isinstance(body["source"], str):
            raise ValueError("Expected source text")
        source = body["source"].replace("\r\n", "\n").rstrip("\n") + "\n"
    else:
        mode = "generated"
        before = generation.generate(pf, name, settings)
        candidate = generation.generate(pf, name, {**settings, **body.get("settings", {})})
        source = candidate["source"]
        provenance_mode = "clean" if body.get("cleanGeneration") else "retain"
        if provenance_mode == "retain":
            source = _reapply(before["source"], current, source)
        settings, provenance = candidate["settings"], candidate["provenance"].copy()
        provenance["generationMode"] = provenance_mode
        provenance["preservedEdits"] = source != candidate["source"]
    parsed = _validate(k, source)
    scope = body.get("scope", "single")
    related = _related(pf, lines, name, source, scope)
    if parent:
        related = {**parent["related"], **related}
    patches = {key: _diff(_span(lines, _kernel(pf, key)), value, key)
               for key, value in related.items()}
    item = dict(file=pf.path, fileHash=digest(text), name=name, hash=sha,
                sourceHash=digest(source), source=source, scope=scope, settings=settings,
                provenance=provenance, mode=mode, parent=body.get("parent"),
                label=str(body.get("label") or name)[:100], diff=_diff(original, source, name),
                parentDiff=_diff(current, source, name), related=related, relatedDiffs=patches,
                affected=[name, *related], parameters=analysis.metadata(parsed.definitions[0])["parameters"])
    if save:
        if body.get("sourceHash") and item["sourceHash"] != body["sourceHash"]:
            raise ValueError("Preview changed. Review the diff again.")
        root = _root(var_dir, pf)
        root.mkdir(parents=True, exist_ok=True)
        item.update(id=uuid.uuid4().hex, timestamp=time.time())
        tmp = root / (item["id"] + ".pending")
        tmp.write_text(json.dumps(item))
        tmp.replace(tmp.with_suffix(".json"))
    return item


def compare(var_dir, cache, body, *, project=None):
    pf = cache.get(body["file"])
    item = load(var_dir, pf, body["variant"])
    if item["fileHash"] != digest(Path(pf.path).read_bytes().decode()):
        raise ValueError("Program changed since this variant was created")
    if body.get("caller") and not project:
        raise ValueError("Supply the project root for a cross-file comparison")
    cmd = cache.get(body.get("caller", pf.path)).by_name(body["command"])
    ids = body["nodeIds"]
    if not cmd or cmd.kind != "command" or len(ids) != 1 or not any(
            s.op == "kernel.launch" and f"n{s.index}" == ids[0] and s.callee == item["name"]
            for s in cmd.statements):
        raise ValueError("Choose exactly one launch of the variant's kernel")
    return bench.compare(dict(body, multiples=item["provenance"].get("multiples") or {}),
                         cache, var_dir, item["source"], project=project,
                         overlay=(pf.path, export_program(var_dir, pf, item["id"])) if project else None)


def export_program(var_dir, pf, variant):
    """Replace only the selected definition spans in an in-memory copy."""
    item = load(var_dir, pf, variant)
    text = Path(pf.path).read_bytes().decode()
    if digest(text) != item["fileHash"]:
        raise ValueError("Cannot export against a different source revision")
    starts = [0] + [m.end() for m in re.finditer("\n", text)]
    changes = []
    for name, source in {item["name"]: item["source"], **item["related"]}.items():
        kernel = _kernel(pf, name)
        _validate(kernel, source)
        start = text.index("kernel.def", starts[kernel.line-1])
        end = text.index("}", starts[kernel.end_line-1]) + 1
        changes.append((start, end, source.rstrip("\r\n")))
    for start, end, replacement in sorted(changes, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text
