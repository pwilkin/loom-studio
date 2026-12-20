import json, os, sys, importlib
sys.path.insert(0, 'tests')
import sweep

names = sys.argv[1:]
for name in names:
    d = json.load(open(f'var/kernels/{name}.json'))
    kg = sweep.KG(d)
    ctx = kg.contexts()
    print(f'=== {name} ===')
    for p, ids in sorted(ctx.items(), key=lambda kv: (len(kv[0]), kv[0])):
        if len(ids) < 4: continue
        rem, runs, _ = sweep.find_runs(kg, ids, [], len(p))
        if runs:
            print(f'  ctx {"/".join(p) or "ROOT"} ({len(ids)} stmts -> {len(rem)} rem):')
            for r in runs:
                print(f'    line {r["start_line"]} p={r["period"]} copies={r["copies"]} '
                      f'range={r["range"]} sub={r["subruns"]} c0rem={r["copy0_remaining"]}')
