"""Plan checked workload sweeps on the CPU and measure them on one device."""
import json
from pathlib import Path
import re
import shutil
import tempfile
import time
import uuid

import analysis
import bench
import modules

SCRATCH = Path(__file__).resolve().parents[1] / ".synagent/scratch/roofline"
CALIBRATION = Path(__file__).with_name("calibration.loom")


def positive(value, name, maximum=2**63 - 1):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer from 1 to {maximum}")
    return value


def traffic(args):
    """One read/write of each dense extent. Allocations alone do not count as traffic."""
    total = 0
    for a in args:
        if a["kind"] != "buffer":
            continue
        modes = set(a["access"])
        if not a["minimum"] or not modes or modes - {"read", "write", "readwrite"}:
            return None
        total += a["minimum"] * (2 if "readwrite" in modes else len(modes))
    return total or None


def _cost_key(it):
    ordinal = it.get("configuration_ordinal", it.get("benchmark_sample_index"))
    return it["benchmark"] + "/" + str(ordinal)


def _domain(work, result):
    path = Path(work, "domain.json")
    tool = bench._run_tool([bench.LOOM_BENCH, result["modulePath"], "--dry-run",
                            "--measure=dispatch_complete", f"--output={path}"], str(work))
    if tool["returncode"] or not path.is_file():
        raise ValueError("Cannot plan dispatches. " + tool["stderr"][:700])
    items = json.loads(path.read_text())["work_items"]
    if not 1 <= len(items) <= 128:
        raise ValueError("Choose a benchmark with 1–128 samples or trials")
    return list(dict.fromkeys(_cost_key(it) for it in items))


def _stage(body, cache, project, work):
    batch = positive(body.get("batch", 32), "Batch size", 64)
    file = body["file"]
    authored = body.get("mode") == "authored"
    if body.get("mode", "launch") not in ("launch", "authored"):
        raise ValueError("Choose launch or authored")
    plan = dict(file=file, root=project.root, command=body.get("command"), batch=batch,
                assumptions=str(body.get("assumptions", ""))[:500],
                authored=authored, name=str(body.get("name") or Path(file).stem)[:100],
                ringTargetBytes=134217728,
                rows=[], issues=[])
    if authored:
        if body.get("workloads") or body.get("nodeIds"):
            raise ValueError("Authored modules supply their own workload domain")
        result = bench.prepare(dict(body, name="authored"), cache, work, project=project)
        plan["rows"].append(dict(id="authored", cases=result["cases"], digest=result["digest"],
                                 costKeys=_domain(work, result),
                                 state="authored", label=Path(file).name))
        return plan

    workloads = body.get("workloads")
    nodes = body.get("nodeIds")
    if (not isinstance(workloads, list) or not workloads or not isinstance(nodes, list)
            or not nodes or not all(isinstance(n, str) for n in nodes)
            or len(set(nodes)) != len(nodes) or len(workloads) * len(nodes) > 32):
        raise ValueError("Select distinct launches and supply 1–32 workload and launch pairs")
    pf = cache.get(file)
    sources = {}
    snapshots = set()
    for i, point in enumerate(workloads):
        if not isinstance(point, dict) or set(point) - {"tokens", "params", "bufferBytes", "config", "label"}:
            raise ValueError("Each workload needs tokens and optional params, bufferBytes, config or label")
        tokens = positive(point.get("tokens"), "Tokens", 8192)
        overrides = {}
        for key in ("params", "bufferBytes", "config"):
            overrides[key] = {**body.get(key, {}), **point.get(key, {})}
        d = analysis.dispatch(pf, body["command"], tokens, config=overrides["config"], resolve_inputs=True)
        sites = {s["id"]: s for s in d["sites"]}
        for node in nodes:
            site = sites.get(node)
            if not site or not any(st.index == int(node[1:]) and st.op == "kernel.launch"
                                   for st in pf.by_name(body["command"]).statements):
                raise ValueError(f"Select a kernel launch in this command ({node})")
            name = site["kernel"]
            key = f"w{i+1}-{node}"
            row = dict(id=key, point=i, tokens=tokens, kernel=name, line=site["line"],
                       config=d["config"], label=str(point.get("label") or
                           ("1 token" if tokens == 1 else f"{tokens} tokens"))[:80],
                       state=site["state"], conditions=site["conditions"])
            plan["rows"].append(row)
            if site["state"] == "inactive":
                continue
            if site["state"] == "unknown":
                if body.get("isolated") is not True:
                    plan["issues"].append(f"{key} · unresolved guard. Set config or test in isolation.")
                    continue
                row["state"] = "isolated"
            if name not in sources:
                sources[name] = modules.link(project, file, [name], bench.LOOM_LINK)
            request = dict(file=file, name=key, command=body["command"], nodeIds=[node],
                           tokens=tokens, **overrides)
            # Both modules use the exact same linked definitions and input shapes.
            def build(mode):
                return bench.prepare(dict(request, mode=mode), cache, work, project=project,
                                     linked_source=sources[name], resolved_inputs=site["values"])
            verify = build("verify")
            row.update(digest=verify["digest"], args=verify["argInfo"], bytes=traffic(verify["argInfo"]),
                       source=verify["linked"]["sources"][name])
            plan["issues"].extend(f"{key} · {issue}" for issue in verify["issues"])
            for a in row["args"]:
                if a["kind"] in ("workload", "scalar") and a["type"] == "index":
                    if type(a["value"]) is not int or a["value"] < int(a["kind"] == "workload"):
                        plan["issues"].append(f"{key} · invalid index {a['arg']}")
            signature = (node, row["digest"])
            if signature in snapshots:
                row["repeated"] = True
            snapshots.add(signature)
            if not plan["issues"]:
                Path(verify["modulePath"]).with_name("verify.loom").write_text(verify["moduleSource"])
                row["capture"] = build("capture")["digest"]
    if not snapshots and not plan["issues"]:
        plan["issues"].append("No selected launches are active at these workloads")
    return plan


def prepare(body, cache, project):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
        plan = _stage(body, cache, project, tmp)
        if not plan["issues"]:
            plan["id"] = uuid.uuid4().hex
            Path(tmp, "plan.json").write_text(json.dumps(plan))
            Path(tmp, "request.json").write_text(json.dumps(body))
            Path(tmp).rename(SCRATCH / plan["id"])
        return plan


def _identity(report):
    spec = report["device"]["device_spec"]
    identity = spec["identity"]
    return dict(name=identity["display_name"], fingerprint=spec["fingerprint"],
                units=spec.get("dispatch", {}).get("execution", {}).get("unit_count"),
                ordinal=identity.get("logical_ordinal"))


def _items(result, batch):
    if not result.get("passed") or not result.get("timings"):
        detail = result.get("testError") or result.get("benchError") or str(result.get("testSummary"))
        raise ValueError("Checks or timing failed. " + detail[:650])
    for it in result["benchReport"]["work_items"]:
        m = it["measurement"]
        score = m["timing_interpretation"]
        if (it["correctness"]["state"] != "passed" or it["policy"]["measure"] != "dispatch_complete"
                or score["score"] != "operation_timing_ns" or score["score_time_domain"] != "host_wall"
                or m["logical_operations_per_batch"] != batch or not m["operation_timing_ns"]["p50"]):
            raise ValueError("Expected checked dispatch completion at the requested batch size")
        yield it


def _calibrate(work, batch):
    source = CALIBRATION.read_text()
    suite = bench._store(work, "reference", "authored", source, [], [])
    result = bench.run(suite, None, work, dispatch_batch=batch)
    times = {it["benchmark"]: it["measurement"]["operation_timing_ns"]["p50"]
             for it in _items(result, batch)}
    return dict(device=_identity(result["benchReport"]), digest=suite["digest"], p50Ns=times,
                bandwidthGBs=2 * 64 * 1024**2 / times["copy_rate"],
                fp32TFLOPs=2 * 8 * 512 * 65536 / times["fp32_rate"] / 1000,
                dispatchNs=times["tiny_time"])


def estimate(ns, byte_count, flops, rates):
    """Decimal GB/s and TFLOP/s. The empirical envelope can be exceeded."""
    floors = {"Dispatch": rates["dispatchNs"]}
    model = dict(bytes=byte_count, flops=flops, floorsNs=floors)
    if byte_count:
        floors["Memory"] = byte_count / rates["bandwidthGBs"]
        model["effectiveGBs"] = byte_count / ns
    if flops:
        floors["FP32"] = flops / (1000 * rates["fp32TFLOPs"])
        model["effectiveTFLOPs"] = flops / ns / 1000
    if flops and byte_count:
        model["intensity"] = flops / byte_count
    if not (byte_count or flops):
        return model
    bound = max(floors, key=floors.get)
    floor = floors[bound]
    model.update(bound=bound, floorNs=floor, efficiency=floor / ns,
                 partial=not (flops and byte_count))
    if floor <= ns:
        model.update(gapNs=ns-floor, potential=ns/floor)
    else:
        model["aboveReference"] = True
    return model


def _result(row, it, rates, costs):
    m = it["measurement"]
    stats = m["operation_timing_ns"]
    data = it.get("data_cache", {})
    replay = it.get("profile_replay", {}).get("dispatch_timing", {}).get("dispatch_distribution", {})
    # A replay records another execution. Never subtract it from the host score.
    device_ns = None
    if (replay.get("complete") and replay.get("comparable")
            and m["physical_dispatches_per_logical_operation"] == 1):
        device_ns = replay.get("duration_ns", {}).get("p50")
    config = it.get("configuration_ordinal")
    sample = it.get("benchmark_sample_index")
    cost_key = row["id"]
    if cost_key == "authored":
        cost_key = _cost_key(it)
    cost = costs.get(cost_key, costs.get(row["id"], {}))
    byte_count = cost.get("bytes", row.get("bytes"))
    label = row["label"]
    if row["id"] == "authored":
        label = f"Config {config} · trial {it['trial_ordinal']}" if config is not None else f"Sample {sample}"
    return dict(id=row["id"], label=label, costKey=cost_key, benchmark=it["benchmark"],
                kernel=row.get("kernel"), line=row.get("line"), tokens=row.get("tokens"),
                config=config, trial=it.get("trial_ordinal"), sample=sample,
                parameters=it.get("sample", {}).get("parameters"), p50Ns=stats["p50"],
                p90Ns=stats.get("p90"), meanNs=stats["mean"], batches=stats["count"],
                dispatches=m["physical_dispatches_per_logical_operation"],
                replayP50Ns=device_ns, ringBytes=data.get("binding_range_ring_bytes"),
                ringTargetMet=data.get("ring_byte_target_met"),
                warnings=m["timing_interpretation"].get("warnings", []),
                trafficBasis="supplied" if "bytes" in cost else "dense views" if byte_count else "unknown",
                model=estimate(stats["p50"], byte_count, cost.get("flops"), rates))


def _id(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{32}", value):
        raise ValueError("Invalid sweep ID")
    return value


def _save(work, report):
    tmp = work / "result.new"
    tmp.write_text(json.dumps(report, allow_nan=False))
    tmp.replace(work / "result.json")


def read(var, ident):
    path = Path(var, "roofline", _id(ident), "result.json")
    if not path.is_file():
        raise ValueError("Unknown sweep")
    return json.loads(path.read_text())


def history(var, file=None, kernel=None):
    rows = []
    for path in Path(var, "roofline").glob("*/result.json"):
        r = json.loads(path.read_text())
        if file and file != r["file"] and not any(a.get("source") == file for a in r["rows"]):
            continue
        if kernel and not any(a.get("kernel") == kernel for a in r["rows"]):
            continue
        rows.append({k: r.get(k) for k in ("id", "name", "file", "started", "status", "command", "batch")})
    return sorted(rows, key=lambda x: x["started"], reverse=True)


@bench._exclusive
def run(var, ident, costs=None):
    src = SCRATCH / _id(ident)
    if not (src / "plan.json").is_file():
        raise ValueError("Prepare a fresh sweep. This plan has expired or already ran.")
    plan = json.loads((src / "plan.json").read_text())
    if costs is None:
        costs = {}
    if not isinstance(costs, dict):
        raise ValueError("Expected costs keyed by row ID")
    keys = {r["id"] for r in plan["rows"] if r["state"] != "inactive"}
    for row in plan["rows"]:
        keys.update(row.get("costKeys", []))
    for key, cost in costs.items():
        if key not in keys or not isinstance(cost, dict) or set(cost) - {"bytes", "flops"}:
            raise ValueError("Supply bytes or flops per prepared row")
        for field, value in cost.items():
            positive(value, field)
    work = Path(var, "roofline", ident)
    work.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(src, work)
    # The prepared modules moved from disposable staging to run history.
    for metadata in work.glob("bench/*/prepared.json"):
        info = json.loads(metadata.read_text())
        info.update(modulePath=str(metadata.parent / "module.loom"), goldenDir=str(metadata.parent / "golden"))
        metadata.write_text(json.dumps(info))
    plan.update(started=time.time(), status="running", measurements=[], costs=costs)
    _save(work, plan)
    try:
        batch = plan["batch"]
        rates = plan["reference"] = _calibrate(work, batch)
        _save(work, plan)
        for row in plan["rows"]:
            if row["state"] == "inactive":
                continue
            key = row["id"]
            suite = work / "bench" / key
            if not plan["authored"]:
                capture = bench.run(dict(suite=key, mode="capture", digest=row["capture"]), None, work)
                if not capture["passed"]:
                    raise ValueError(f"{key} reference capture failed. " + str(capture.get("testError", ""))[:400])
                metadata = json.loads((suite / "prepared.json").read_text())
                bench._store(work, key, "verify", (suite / "verify.loom").read_text(),
                             metadata["cases"], row["args"], metadata["linked"])
            mode = "authored" if plan["authored"] else "verify"
            result = bench.run(dict(suite=key, mode=mode, digest=row["digest"]), None, work,
                               dispatch_batch=batch)
            items = list(_items(result, batch))
            if _identity(result["benchReport"]) != rates["device"]:
                raise ValueError("Device changed since calibration")
            for item in items:
                measurement = _result(row, item, rates, costs)
                measurement["runId"] = result["runId"]
                plan["measurements"].append(measurement)
            _save(work, plan)
        plan["status"] = "complete"
    except Exception as exc:
        plan.update(status="failed", error=str(exc)[:1000])
    plan["finished"] = time.time()
    _save(work, plan)
    return plan
