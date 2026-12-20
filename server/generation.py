"""Reproduce individual kernel definitions with the bundled Loom starter.

A package supplies data only. Each invocation gets its own settings. The
adapter never executes a script from a selected directory or alters the
process environment. Output keeps the selected symbol for isolated A/B tests.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from starter import formats, gen_flash2, gen_flash2s, gen_gdn, gen_gemm, gen_llm

REVISION = "f98493445fd37f8757c7d62a94949aff24d9a711"
_MV = re.compile(r"g_mv_(\w+?)_k(\d{1,6})(?:_(swiglu|pair))?"
                 r"(?:_t(\d{1,2}))?(_q8)?(?:_r(\d{1,2}))?")
_GEMM = re.compile(r"g_gemm_(\w+?)_(store|swiglu|acc)(?:_m(128|256))?")
_GDN = {"g_gdn_conv", "g_gdn_conv_commit", "g_gdn_qk_norm",
        "g_gdn_norm_gate", "g_gdn_recurrence"}
_TILE = {64: gen_gemm.gemm, 128: gen_gemm.gemm_big, 256: gen_gemm.gemm_big256}
_ROWS = [1, 2, 4, 8, 16, 32]
_GROUPS = [1, 2, 4, 8, 16]


def _hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


@lru_cache(maxsize=2)
def _lines(path, stamp):
    return path.read_bytes().decode("utf-8").splitlines(keepends=True)


def _source(pf, name):
    from ir_parser import definition_source
    kernel = pf.by_name(name)
    if not kernel or kernel.kind != "kernel" or kernel.end_line <= kernel.line:
        raise ValueError(f"No kernel body for @{name}")
    path = Path(pf.path)
    st = path.stat()
    lines = _lines(path, (st.st_ino, st.st_size, st.st_mtime_ns))
    return definition_source(lines, kernel)


def _config(pf):
    folder = Path(pf.path).resolve().parent
    if folder.name in ("program", "programs"):
        folder = folder.parent
    path = folder / "llm_config.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 4_000_000:
        return {}
    cfg = json.loads(path.read_bytes())
    if not isinstance(cfg, dict):
        raise ValueError("Invalid llm_config.json")
    return cfg


def _dim(mapping, key, upper=1024):
    value = mapping.get(key)
    if type(value) is not int or not 1 <= value <= upper:
        raise ValueError(f"Expected {key} in 1…{upper} in llm_config.json")
    return value


def _origin(file, function, line):
    return dict(file=file + ".py", function=function, line=line)


def _settings(options, defaults, overrides):
    if not isinstance(overrides, dict):
        raise ValueError("Expected generator settings as an object")
    for key, value in overrides.items():
        if type(value) is not int or value not in options.get(key, ()):
            raise ValueError(f"Invalid {key}. Allowed values are {options.get(key, [])}")
    return {**defaults, **overrides}


def _mv(match, changes):
    fmt, size, fused, group, iq, rows = match.groups()
    k = int(size)
    if fmt not in formats.FMT or not k or k > 65536 or k % formats.SB[fmt]:
        raise ValueError("Unsupported weight format or misaligned K")
    if iq and (k > 32768 or fmt not in {"q4_k", "q5_k", "q6_k", "q8_0"}):
        raise ValueError("No matching Q8 activation decoder for this geometry")
    if fused == "pair" and not iq:
        raise ValueError("Paired projections require Q8 activations")
    defaults = dict(R=int(rows or 16), TG=int(group or 1))
    options = dict(R=_ROWS, TG=_GROUPS)
    if iq:
        options["MV_CHUNK"] = _GROUPS
        defaults["MV_CHUNK"] = 16
        if fused:
            options["MV_BFLY_PERM"] = [0, 1]
            defaults["MV_BFLY_PERM"] = 1
    s = _settings(options, defaults, {**defaults, **changes})
    r, tg = s["R"], s["TG"]
    waves = min(32, (k + 1023) // 1024)
    if waves * r * tg * (2 if fused else 1) * 4 > 65536:
        raise ValueError("This combination requires more than 64 KiB of workgroup memory")
    origins = [_origin("gen_llm", "mv", 835)]
    if iq:
        origins.extend(_origin("gen_llm", f, line) for f, line in (
            ("iq_decode", 687), ("iq_dot", 700), ("bfly_store", 799)))
    if k > 32768:
        origins.append(_origin("gen_llm", "mv_wide", 1040))
    regions = {}
    text = gen_llm.mv(fmt, k, R=r, TG=tg, swiglu=fused == "swiglu",
                      pair=fused == "pair", iq=bool(iq), suffix=f"_r{r}" if r != 16 else "",
                      chunk=s.get("MV_CHUNK", 16), perm=s.get("MV_BFLY_PERM", 1),
                      regions=regions)
    for origin in origins:
        origin["regions"] = regions.get(origin["function"], [])
    return text, options, s, origins, {"n": r}


def _gemm(match, changes):
    fmt, mode, size = match.groups()
    if fmt not in gen_gemm.FMT:
        raise ValueError("Unsupported GEMM format")
    options = dict(M=[64] if fmt in gen_gemm.HELPER else list(_TILE),
                   GEMM_N_FASTEST=[0, 1], GEMM_SKIP_PADDING=[0, 1])
    # Some formats have a 64-row implementation under the _m128 alias.
    defaults = dict(M=64 if fmt in gen_gemm.HELPER else int(size or 64),
                    GEMM_N_FASTEST=1, GEMM_SKIP_PADDING=1)
    s = _settings(options, defaults, changes)
    m = s["M"]
    fn = _TILE[m]
    text = fn(fmt, mode)
    origins = [_origin("gen_gemm", fn.__name__, {64: 280, 128: 435, 256: 654}[m]),
               _origin("gen_gemm", "dequant16", 37)]
    if s["GEMM_SKIP_PADDING"]:
        text = gen_gemm.skip_padding(text)
        origins.append(_origin("gen_gemm", "skip_padding", 1144))
    if s["GEMM_N_FASTEST"]:
        text = gen_gemm.n_fastest(text)
        origins.append(_origin("gen_gemm", "n_fastest", 1170))
    return text, options, s, origins, dict(
        rows=m, n=64 if m == 64 or mode == "swiglu" else 128,
        k=max(64, gen_gemm.FMT[fmt]["block_values"]))


def _gdn(name, cfg, changes):
    geometry = cfg.get("gdn")
    if not isinstance(geometry, dict) or not isinstance(cfg.get("recurrent_layers"), list):
        raise ValueError("Missing recurrent geometry in llm_config.json")
    for key in ("k_heads", "v_heads", "head_k", "head_v"):
        _dim(geometry, key, 512)
    _dim(geometry, "conv_kernel", 32)
    eps = cfg.get("rms_eps")
    if type(eps) not in (int, float) or not 0 < eps <= 1:
        raise ValueError("Invalid rms_eps in llm_config.json")
    options, defaults = {}, {}
    if name == "g_gdn_conv":
        options = dict(GDN_CONV_UNROLL=[1, 2, 4, 8])
        defaults = dict(GDN_CONV_UNROLL=4)
    if name == "g_gdn_recurrence":
        options = dict(GDN_ROW_LANES=[0, 4, 8, 16, 32], GDN_COLS=[2, 4, 8])
        defaults = dict(GDN_ROW_LANES=8, GDN_COLS=4)
    s = _settings(options, defaults, changes)
    flags = {key: str(value) for key, value in s.items()}
    if cfg.get("draft"):
        flags["LLM_DRAFT"] = "1"
    origins = [_origin("gen_gdn", "gdn_kernels", 105)]
    if name == "g_gdn_recurrence":
        rl = gen_gdn._row_lanes(geometry["head_k"], geometry["head_v"], flags)
        if changes and not rl and s["GDN_ROW_LANES"]:
            raise ValueError("Row lanes and columns do not divide this head geometry")
        origins.append(_origin("gen_gdn", "_recurrence_rows", 560) if rl else
                       _origin("gen_gdn", "_prefetch_recurrence", 750))
    text = gen_gdn.gdn_kernels(cfg, eps, flags)
    start = text.index(f'kernel.def export("{name}")')
    return text[start:text.index("\n}\n", start) + 3], options, s, origins, {}


def _attention(name, cfg, changes):
    heads, dim = _dim(cfg, "heads"), _dim(cfg, "head_dim")
    if name == "g_split_qgate":
        _settings({}, {}, changes)
        return (gen_gdn.split_qgate(heads, dim), {}, {},
                [_origin("gen_gdn", "split_qgate", 859)], {})
    kv = _dim(cfg, "kv_heads")
    _dim(cfg, "layers", 4096)
    if cfg.get("sliding_window"):
        _dim(cfg, "sliding_window", 2**31 - 1)
    if dim not in (64, 128, 256) or heads % kv or not 1 <= heads // kv <= 32:
        raise ValueError("Unsupported attention geometry")
    split = dim == 256 and not cfg.get("attn_sinks") and heads // kv >= 4
    options = {"FLASH2_SPLIT": [0, 1]} if split else {}
    s = _settings(options, {"FLASH2_SPLIT": 1} if split else {}, changes)
    if s.get("FLASH2_SPLIT"):
        text = gen_flash2s.emit(cfg)
        origins = [_origin("gen_flash2s", "split attention", 23)]
    else:
        text = gen_flash2.emit(cfg)
        origins = [_origin("gen_flash2", "attention", 27)]
    return text, options, s, origins, {"tokens": 16}


def derive_live(base_name, source):
    """Regenerate a guarded copy from a selected, possibly edited, base."""
    if not re.fullmatch(r"\w+", base_name) or not gen_llm._TOKEN_ROW.search(source):
        raise ValueError("The live-row rewrite requires a token-indexed workgroup")
    try:
        return gen_llm.live_skip_kernel(source, base_name)[0]
    except (AssertionError, ValueError) as error:
        raise ValueError("The base does not match the live-row rewrite") from error


def _emit(pf, name, changes, cfg):
    if not isinstance(changes, dict):
        raise ValueError("Expected generator settings as an object")
    base = None
    if mv := _MV.fullmatch(name):
        result = _mv(mv, changes)
    elif gemm := _GEMM.fullmatch(name):
        result = _gemm(gemm, changes)
    elif name.endswith("_lv"):
        _settings({}, {}, changes)
        base = name[:-3]
        text = derive_live(base, _source(pf, base))
        result = text, {}, {}, [_origin("gen_llm", "live_skip_kernel", 1605)], {}
    elif name in _GDN:
        result = _gdn(name, cfg, changes)
    elif name in {"g_split_qgate", "g_attention_flash2"}:
        result = _attention(name, cfg, changes)
    else:
        return None
    text, options, settings, origins, multiples = result
    text = text[text.index("kernel.def "):]
    header = re.match(r'kernel.def export\("(\w+)"\) @\1\(', text)
    if not header:
        raise ValueError("Unexpected generated kernel signature")
    # Keep the original symbol even when a different specialization is chosen.
    text = f'kernel.def export("{name}") @{name}(' + text[header.end():]
    stamp = cfg.get("generator")
    package_rev = stamp.get("skills_commit", "") if isinstance(stamp, dict) else ""
    return dict(source=text, options=options, settings=settings, provenance=dict(
        generator=origins[0]["file"] + ":" + origins[0]["function"],
        revision=REVISION, packageRevision=package_rev, origins=origins,
        base=base, multiples=multiples, symbol=name, emittedSymbol=header[1],
        emittedSHA256=_hash(text), originalSHA256=_hash(_source(pf, name))))


def generate(pf, name, settings):
    """Return one candidate and a source map. The caller owns persistence."""
    try:
        result = _emit(pf, name, settings, _config(pf))
    except (AssertionError, StopIteration, KeyError) as error:
        raise ValueError("This geometry does not fit the pinned starter") from error
    if not result:
        raise ValueError(f"No matching generator for @{name}")
    return result


def inspect(pf, name):
    """Compare default emission against the selected span, without writing it."""
    empty = dict(status="unknown", generator="", revision="", origins=[], base=None,
                 settings={}, options={}, diff="", canGenerate=False, multiples={},
                 message="No matching starter recipe")
    try:
        cfg = _config(pf)
        result = _emit(pf, name, {}, cfg)
    except (OSError, ValueError, AssertionError, StopIteration, KeyError) as error:
        return {**empty, "status": "unavailable", "message": str(error) or
                "This geometry does not fit the pinned starter"}
    if not result:
        if re.search(r"_(?:[trm]\d+|q8)(?:_|$)", name):
            return {**empty, "status": "inferred", "message": "Family inferred from symbol only"}
        return empty
    provenance = result["provenance"]
    status = "derived" if provenance["base"] else "verified"
    message = ("Matches the live-row rewrite of @" + provenance["base"]
               if provenance["base"] else "Matches the pinned generator byte for byte")
    diff = ""
    if provenance["originalSHA256"] != provenance["emittedSHA256"]:
        status = "modified"
        message = "Differs from starter output. Review the diff before using a candidate."
        diff = "".join(difflib.unified_diff(
            result["source"].splitlines(True), _source(pf, name).splitlines(True),
            fromfile="generated/" + name, tofile="loaded/" + name, n=2))
    if provenance["packageRevision"] and provenance["packageRevision"] != REVISION:
        message += " The package records another generator revision."
    return {**provenance, "status": status, "message": message,
            "settings": result["settings"], "options": result["options"],
            "diff": diff, "canGenerate": True}
