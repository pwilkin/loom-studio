"""Context shared by the browser assistant and the Studio MCP tools."""
from __future__ import annotations

import json

import analysis
import roofline
import variants
from ir_parser import kernel_buffer_access, definition_source


# ---------------------------------------------------------------------------
# Context assembly
# ---------------------------------------------------------------------------

def build_context(body: dict, cache, var_dir=None) -> dict:
    """Assemble grounded context for the current selection.

    body: {file, command?, nodeIds?, kernel?, sourceRange? [start,end],
           question?}
    """
    ctx: dict = {"file": body.get("file", "")}
    path = body.get("file", "")
    if not path:
        return ctx
    try:
        pf = cache.get(path)
    except Exception as e:
        ctx["error"] = str(e)
        return ctx

    command = body.get("command", "")
    node_ids = body.get("nodeIds", [])
    kernel_name = body.get("kernel", "")

    if command:
        cmd = pf.by_name(command)
        if cmd is not None:
            ctx["command"] = {
                "name": cmd.name,
                "line": cmd.line,
                "endLine": cmd.end_line,
                "launchArgs": [{"name": n, "type": t}
                               for n, t in cmd.launch_args],
                "statementCount": len(cmd.statements),
            }
            stmts = {s.index: s for s in cmd.statements}
            selected = []
            for nid in node_ids:
                idx = int(str(nid).lstrip("n"))
                st = stmts.get(idx)
                if st is not None:
                    selected.append({
                        "line": st.line,
                        "op": st.op,
                        "callee": st.callee,
                        "text": st.text,
                        "grid": st.grid,
                        "args": st.args,
                        "layer": st.extra.get("layer", ""),
                        "regions": st.regions,
                    })
            if selected:
                ctx["selection"] = selected

    # Put dispatch and measurements ahead of long source excerpts in prompts.
    kernel_name = kernel_name or next((x["callee"] for x in ctx.get("selection", [])
                                       if x["op"] == "kernel.launch"), "")
    if body.get("variant") and var_dir:
        item = variants.load(var_dir, pf, body["variant"])
        if kernel_name and item["name"] != kernel_name:
            raise ValueError("Selected variant belongs to another kernel")
        kernel_name = item["name"]
        ctx["variant"] = {key: item[key] for key in ("id", "name", "settings", "parameters",
                          "label", "parent", "mode", "scope", "affected", "sourceHash", "fileHash")}
        ctx["variant"]["diff"] = item["diff"][:1600]
    if command and cmd and cmd.kind == "command":
        d = analysis.dispatch(pf, command, body.get("tokens", 1), kernel_name, body.get("config"))
        selected = [s for s in d["sites"] if s["id"] in node_ids]
        ctx["dispatch"] = dict(tokens=d["tokens"], config=d["config"], counts=d["counts"],
                               sites=(selected or d["sites"])[:4])
    if kernel_name:
        if var_dir:
            recent = next((r for r in roofline.history(var_dir, path, kernel_name)
                           if r["status"] == "complete"), None)
            if recent:
                run = roofline.read(var_dir, recent["id"])
                ctx["roofline"] = dict(id=recent["id"], batch=run["batch"], reference=run["reference"],
                    note="Saved workload measurements. Check source and inputs before comparing. Potential is an estimate.",
                    measurements=[m for m in run["measurements"] if m["kernel"] == kernel_name][:6])
        k = pf.by_name(kernel_name)
        if var_dir and k and k.kind == "kernel" and k.end_line > k.line:
            info = variants.describe(var_dir, pf, kernel_name)
            description = {key: info[key] for key in ("family", "parameters", "generator", "status",
                           "message", "revision", "settings", "options", "hash", "base", "derived")}
            description["origins"] = [{k: v for k, v in o.items() if k != "regions"}
                                      for o in info["origins"]]
            description["siteCount"] = len(info["sites"])
            description["sites"] = info["sites"][:6]
            description["comparisons"] = [{k: v for k, v in row.items() if k != "argInfo"}
                for row in info["comparisons"] if not body.get("variant") or
                row["variant"] == body["variant"]][:5]
            description["variants"] = info["variants"][:8]
            ctx["generation"] = description
            if body.get("variant"):
                ctx["variant"]["stale"] = item["fileHash"] != info["fileHash"]
                ctx["variant"]["source"] = item["source"][:16000]
        if k is not None:
            access = kernel_buffer_access(k)
            ctx["kernel"] = {
                "name": k.name,
                "line": k.line,
                "endLine": k.end_line,
                "workloadArgs": [{"name": n, "type": t}
                                 for n, t in k.workload_args],
                "launchArgs": [{"name": n, "type": t}
                               for n, t in k.launch_args],
                "bufferAccess": {a: sorted(m) for a, m in access.items()},
                "statementCount": len(k.statements),
            }
            # include device body source (bounded)
            try:
                with open(path, "r", encoding="utf-8",
                          errors="replace") as f:
                    lines = f.readlines()
                span = definition_source(lines, k).splitlines(keepends=True)
                if len(span) > 400:
                    span = span[:200] + ["// ... truncated ...\n"] + span[-200:]
                ctx["kernel"]["source"] = "".join(span)
            except OSError:
                pass

    sr = body.get("sourceRange")
    if sr and len(sr) == 2:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            start, end = max(1, int(sr[0])), min(len(lines), int(sr[1]))
            ctx["sourceRange"] = {
                "start": start, "end": end,
                "text": "".join(lines[start - 1:end]),
            }
        except (OSError, ValueError):
            pass

    ctx["question"] = body.get("question", "")
    return ctx




def prompt(body, cache, var_dir):
    """Snapshot the user's selection when they send, even if they navigate away."""
    message = body.get("message")
    if not isinstance(message, str) or not 1 <= len(message.strip()) <= 8000:
        raise ValueError("Enter a question of up to 8000 characters.")
    history = body.get("history", [])
    if not isinstance(history, list):
        raise ValueError("Invalid conversation")
    turns = []
    for item in history[-8:]:
        if (not isinstance(item, dict) or item.get("role") not in ("user", "assistant")
                or not isinstance(item.get("content"), str)):
            raise ValueError("Invalid conversation message")
        turns.append(dict(role=item["role"], content=item["content"][:4000]))
    ctx = build_context(body.get("context", {}), cache, var_dir)
    ctx.pop("question", None)
    if len(json.dumps(ctx)) > 120000:
        raise ValueError("Selection too large. Select fewer launches or a smaller source range.")
    return {"question": message.strip(), "history": turns, "context": ctx}
