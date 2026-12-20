#!/usr/bin/env python3
"""Sweep all kernels: port of the JS run-factorization with instrumentation.

For each kernel, rebuilds the context tree from regionIds, applies the same
fold set, and runs the same sig-candidate + verification logic as
static/graph.js. Reports per kernel:
  - root rendered-unit estimate (what the user sees at L0)
  - runs found (with labels)
  - sig-periodic candidates that FAILED verification, with the reason
  - remaining direct stmts per context (potential missed repetition)
"""
import json, re, os, sys
from collections import defaultdict

FOLD = {'index.constant', 'scalar.constant', 'vector.splat', 'vector.splati',
        'vector.splatf', 'index.assume', 'scalar.assume', 'scf.yield',
        'func.return'}
CONST_OPS = {'index.constant', 'scalar.constant', 'vector.splat',
             'vector.splati', 'vector.splatf'}
INLINE_MAX = 3

def strip_refs(t):
    return re.sub(r'%[\w.]+', '', t or '')

def const_value(text):
    # JS .match() is unanchored; use re.search to match that behavior
    m = re.search(r'=\s*\S+\s+(-?[\d.]+|true|false)\s*(.*)$', text or '')
    if not m:
        return None
    v = 1.0 if m.group(1) == 'true' else 0.0 if m.group(1) == 'false' \
        else float(m.group(1))
    return (v, m.group(2))

class KG:
    def __init__(self, d):
        self.d = d
        self.nodes = {n['id']: n for n in d['nodes']}
        self.visible = {n['id'] for n in d['nodes']
                        if n['op'] not in FOLD and n['kind'] != 'config'}
        self.refdef = {}
        for n in d['nodes']:
            if n['kind'] == 'config':
                continue
            for r in n.get('results', []):
                self.refdef[r] = n['id']
        self.refuses = defaultdict(list)
        for n in d['nodes']:
            for o in n.get('operands', []):
                self.refuses[o].append(n['id'])
        self.workload = {a['name'] for a in d.get('workloadArgs', [])}
        self.launch = {a['name'] for a in d.get('launchArgs', [])}
        self._sig = {}

    def sig(self, n):
        if n['id'] in self._sig:
            return self._sig[n['id']]
        if n['op'] in CONST_OPS:
            cv = const_value(n['text'])
            s = n['op'] + '|#' + (cv[1] if cv else strip_refs(n['text']))
        else:
            s = n['op'] + '|' + strip_refs(n['text'])
        self._sig[n['id']] = s
        return s

    def contexts(self):
        """path-tuple -> list of direct visible stmt ids (line order)."""
        ctx = defaultdict(list)
        for n in self.d['nodes']:
            if n['id'] not in self.visible:
                continue
            ctx[tuple(n.get('regionIds') or [])].append(n['id'])
        for k in ctx:
            ctx[k].sort(key=lambda i: self.nodes[i]['line'])
        return ctx

def find_runs(kg, ids, collect_failures=None, depth=0):
    """Port of findRun+factorList. Returns (remaining_ids, runs, failures)."""
    runs = []
    failures = collect_failures if collect_failures is not None else []
    def factor(lst, depth):
        best = find_best(kg, lst, failures, depth)
        if not best:
            return lst, []
        start, period, copies, cover, range_seq, carries = best
        before = lst[:start]
        after = lst[start + cover:]
        b_rem, b_runs = factor(before, depth + 1)
        a_rem, a_runs = factor(after, depth + 1)
        member = lst[start:start + cover]
        copy0 = lst[start:start + period]
        # sub-runs inside copy 0
        c0_rem, c0_runs = factor(copy0, depth + 1)
        runs.append({'start_line': kg.nodes[copy0[0]]['line'],
                     'period': period, 'copies': copies,
                     'range': range_seq, 'subruns': len(c0_runs),
                     'copy0_remaining': len(c0_rem),
                     'carries': carries})
        return b_rem + a_rem, b_runs + runs + a_runs + c0_runs
    rem, rs = factor(ids, depth)
    return rem, rs, failures

def find_best(kg, lst, failures, depth):
    pos = {sid: i for i, sid in enumerate(lst)}
    M = len(lst)
    if M < 4:
        return None
    sigs = [kg.sig(kg.nodes[i]) for i in lst]
    cands = []
    for p in range(1, M // 2 + 1):
        i = 0
        while i < M - p:
            if sigs[i] == sigs[i + p]:
                j = i
                while j < M - p and sigs[j] == sigs[j + p]:
                    j += 1
                # align start to a whole number of periods (a match-run may
                # begin mid-copy and shadow the aligned run inside it)
                s = j - p * ((j - i) // p)
                L = j + p - s
                if L % p == 0 and L // p >= 2 and L >= 4:
                    cands.append((s, p, L // p, L))
                i = j
            else:
                i += 1
    if not cands:
        return None
    cands.sort(key=lambda c: (-c[3], c[1]))
    best = None
    for (start, period, max_copies, cover) in cands:
        state = {'slots': {}, 'varying': [], 'carries': {}}
        ver = make_verifier(kg, lst, start, period, max_copies)
        copies = 1
        fail_reason = None
        for m in range(1, max_copies):
            ok, reason = ver(m, state)
            if ok:
                copies = m + 1
            else:
                fail_reason = reason
                break
        if copies < 2:
            if fail_reason and cover >= 6 and failures is not None:
                failures.append({'line': kg.nodes[lst[start]]['line'],
                                 'period': period, 'maxCopies': max_copies,
                                 'cover': cover, 'reason': fail_reason,
                                 'depth': depth})
            continue
        # distinct progressions among varying const slots
        progs = {}
        for (slot, v0, step) in state.get('varying', []):
            progs[(v0, step)] = progs.get((v0, step), 0) + 1
        range_seq = None
        canonical = False
        if progs:
            ordered = sorted(progs.items(),
                             key=lambda kv: (kv[0][1] != 1,
                                             kv[0][0] not in (0, 1),
                                             -kv[1], kv[0][0]))
            range_seq = ordered[0][0]
            canonical = (range_seq[1] == 1 and range_seq[0] in (0, 1))
        # canonical index series (0..n-1 / 1..n) may be short; other runs
        # need more copies and coverage before we collapse them
        min_copies = 2 if canonical else 3
        min_cover = 4 if canonical else 6
        # carried (recurrence) runs need >=3 copies even when a canonical
        # const series is present: a 2-link chain is a plain dependency,
        # not evidence of a loop (e.g. butterfly shuffle pairs)
        if state.get('carries'):
            min_copies = max(min_copies, 3)
        if copies < min_copies:
            continue
        if copies * period < min_cover:
            if failures is not None and cover >= 6:
                failures.append({'line': kg.nodes[lst[start]]['line'],
                                 'period': period, 'maxCopies': max_copies,
                                 'cover': cover,
                                 'reason': f'below minCover {min_cover} '
                                           f'(verified {copies} copies)',
                                 'depth': depth})
            continue
        # carry safety: intermediate carried values must not escape the run
        carries = state.get('carries', {})
        if carries:
            safe = True
            for slot, def_off in carries.items():
                k, j = map(int, slot.split(':'))
                for jj in range(copies - 1):
                    consumer = kg.nodes[lst[start + (jj + 1) * period + k]]
                    ref = consumer['operands'][j]
                    lo = start + jj * period
                    hi = start + (jj + 2) * period
                    for u in kg.refuses.get(ref, []):
                        up = pos.get(u)
                        if up is None or not (lo <= up < hi):
                            safe = False
                            break
                    if not safe:
                        break
                if not safe:
                    break
            if not safe:
                if failures is not None and cover >= 6:
                    failures.append({'line': kg.nodes[lst[start]]['line'],
                                     'period': period, 'maxCopies': max_copies,
                                     'cover': cover,
                                     'reason': 'carried value escapes the run',
                                     'depth': depth})
                continue
        c = copies * period
        if (best is None or c > best[3] or
                (c == best[3] and copies > best[2]) or
                (c == best[3] and copies == best[2] and period < best[1])):
            best = (start, period, copies, c, range_seq,
                    dict(state.get('carries', {})))
    return best

def make_verifier(kg, lst, start, period, max_copies):
    pos = {sid: i for i, sid in enumerate(lst)}
    span_end = start + max_copies * period

    def classify(ref):
        d = kg.refdef.get(ref)
        if d is None:
            return ('block', None)
        dp = pos.get(d)
        if dp is not None and start <= dp < span_end:
            return ('inrun', dp)
        nd = kg.nodes[d]
        if nd['op'] in CONST_OPS:
            cv = const_value(nd['text'])
            if cv is None:
                return ('mappable', None)   # unparseable const: transparent
            return ('const', (nd['op'], cv[0], cv[1]))
        return ('mappable', None)

    def check_slot(state, slot, v0, vm, m):
        if v0 is None or vm is None:
            return False, 'const value unparseable'
        s = state['slots'].get(slot)
        if m == 1:
            step = vm - v0
            import os
            if step < 0 and not os.environ.get('ALLOW_DESC'):
                return False, (f'descending const series at slot {slot} '
                               f'({v0} -> {vm}) — not a loop index')
            state['slots'][slot] = (v0, step)
            if step != 0:
                state.setdefault('varying', []).append((slot, v0, step))
            return True, None
        if s is None:
            return False, f'slot {slot} first seen at copy {m}'
        if vm != s[0] + m * s[1]:
            return False, (f'const slot {slot} breaks progression: copy {m} '
                           f'has {vm}, expected {s[0] + m * s[1]}')
        return True, None

    def verify(m, state):
        cmap = {}
        # phase 1: identify carry slots — copy m consumes a def of copy m-1
        # where copy 0 consumes an external/const init (loop-carried dep)
        carry_slots = {}
        for k in range(period):
            a = kg.nodes[lst[start + k]]
            b = kg.nodes[lst[start + m * period + k]]
            oa, ob = a.get('operands', []), b.get('operands', [])
            if len(oa) != len(ob):
                continue
            for j, (x, y) in enumerate(zip(oa, ob)):
                cx, cy = classify(x), classify(y)
                if (cy[0] == 'inrun' and cx[0] != 'inrun'
                        and not os.environ.get('NO_CARRIES')):
                    offB = cy[1] - start - m * period
                    if -period <= offB < 0:
                        carry_slots[(k, j)] = offB + period
        for k in range(period):
            a = kg.nodes[lst[start + k]]
            b = kg.nodes[lst[start + m * period + k]]
            if a['op'] != b['op']:
                return False, f'op mismatch at offset {k}: {a["op"]} vs {b["op"]}'
            aC, bC = a['op'] in CONST_OPS, b['op'] in CONST_OPS
            if aC != bC:
                return False, f'const-ness mismatch at offset {k}'
            if aC:
                ca, cb = const_value(a['text']), const_value(b['text'])
                if ca and cb:
                    if ca[1] != cb[1]:
                        return False, f'const rest mismatch at offset {k}'
                    ok, why = check_slot(state, f's{k}', ca[0], cb[0], m)
                    if not ok:
                        return False, why
                elif strip_refs(a['text']) != strip_refs(b['text']):
                    return False, f'const text mismatch at offset {k}'
            elif strip_refs(a['text']) != strip_refs(b['text']):
                return False, (f'text mismatch at offset {k}: '
                               f'{strip_refs(a["text"])[:60]!r} vs '
                               f'{strip_refs(b["text"])[:60]!r}')
            ra, rb = a.get('results', []), b.get('results', [])
            oa, ob = a.get('operands', []), b.get('operands', [])
            if len(ra) != len(rb) or len(oa) != len(ob):
                return False, f'arity mismatch at offset {k}'
            for x, y in zip(ra, rb):
                if x in cmap and cmap[x] != y:
                    return False, f'result renaming conflict at offset {k}'
                cmap[x] = y
            for j, (x, y) in enumerate(zip(oa, ob)):
                if (k, j) in carry_slots:
                    # loop-carried slot: copy 0 uses the init ref, copy m
                    # uses copy m-1's def; the mapping must be consistent
                    slot = f'{k}:{j}'
                    def_off = carry_slots[(k, j)]
                    if m == 1:
                        state.setdefault('carries', {})[slot] = def_off
                    elif state.get('carries', {}).get(slot) != def_off:
                        return False, (f'carry mapping inconsistent at '
                                       f'offset {k} operand {j}')
                    continue
                if x in cmap:
                    if cmap[x] != y:
                        return False, (f'operand renaming conflict at offset '
                                       f'{k}: {x} vs {y}')
                    continue
                cx, cy = classify(x), classify(y)
                if cx[0] == 'inrun' or cy[0] == 'inrun':
                    if cx[0] != 'inrun' or cy[0] != 'inrun':
                        return False, (f'inrun/external mismatch at offset '
                                       f'{k} operand {j}: {x} vs {y}')
                    offA = cx[1] - start
                    offB = cy[1] - start - m * period
                    if not (0 <= offA < period and 0 <= offB < period):
                        return False, (f'inrun offset out of copy at offset '
                                       f'{k} operand {j}')
                    if offA != offB:
                        return False, (f'inrun positional mismatch at offset '
                                       f'{k} operand {j}: {offA} vs {offB}')
                    cmap[x] = y
                elif cx[0] == 'const' or cy[0] == 'const':
                    if cx[0] != 'const' or cy[0] != 'const':
                        return False, (f'const class mismatch at offset {k} '
                                       f'operand {j}')
                    if cx[1][0] != cy[1][0] or cx[1][2] != cy[1][2]:
                        return False, (f'const kind/rest mismatch at offset '
                                       f'{k} operand {j}')
                    ok, why = check_slot(state, f'{k}:{j}', cx[1][1],
                                         cy[1][1], m)
                    if not ok:
                        return False, why
                elif cx[0] == 'block' or cy[0] == 'block':
                    if x != y:
                        return False, (f'block arg differs at offset {k} '
                                       f'operand {j}: {x} vs {y}')
                else:
                    cmap[x] = y
        return True, None
    return verify

def main():
    files = sorted(os.listdir('var/kernels'))
    rows = []
    all_failures = defaultdict(list)
    for fn in files:
        name = fn[:-5]
        d = json.load(open(f'var/kernels/{fn}'))
        kg = KG(d)
        ctx = kg.contexts()
        root = ctx.get((), [])
        failures = []
        rem, runs, _ = find_runs(kg, root, failures, 0)
        # count rendered root units: remaining stmts + child contexts
        # (children = contexts whose path is root + 1 element)
        children = [p for p in ctx if len(p) == 1]
        # approximate: each child context = 1 unit unless tiny (inlined)
        units = len(rem) + len(runs)
        for p in children:
            n = len(ctx[p])
            units += 1 if n > INLINE_MAX else n
        total_visible = len(kg.visible)
        rows.append((name, total_visible, len(root), len(rem), len(runs),
                     units, len(failures)))
        for f in failures:
            all_failures[name].append(f)
        # also analyze deeper contexts for missed runs
        for p, ids in ctx.items():
            if not p or len(ids) < 4:
                continue
            f2 = []
            find_runs(kg, ids, f2, len(p))
            for f in f2:
                f['ctx'] = '/'.join(p)[-60:]
                all_failures[name].append(f)
    rows.sort(key=lambda r: -r[5])
    print(f'{"kernel":42s} {"vis":>5s} {"root":>5s} {"rem":>4s} {"runs":>4s} '
          f'{"units":>5s} {"fail":>4s}')
    for r in rows[:35]:
        print(f'{r[0]:42s} {r[1]:5d} {r[2]:5d} {r[3]:4d} {r[4]:4d} '
              f'{r[5]:5d} {r[6]:4d}')
    print()
    print('=== verification failure reasons (top) ===')
    reasons = defaultdict(int)
    examples = {}
    for name, fs in all_failures.items():
        for f in fs:
            key = re.sub(r'\d+', 'N', f['reason'])[:90]
            reasons[key] += 1
            examples.setdefault(key, (name, f))
    for k, c in sorted(reasons.items(), key=lambda x: -x[1])[:15]:
        name, f = examples[k]
        print(f'{c:4d}x  {k}')
        print(f'       e.g. {name} line {f["line"]} p={f["period"]} '
              f'copies<={f["maxCopies"]} cover={f["cover"]}')

if __name__ == '__main__':
    main()
