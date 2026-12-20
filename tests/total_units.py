import json, os, sys
sys.path.insert(0, 'tests')
import sweep

out = {}
for fn in sorted(os.listdir('var/kernels')):
    name = fn[:-5]
    d = json.load(open(f'var/kernels/{fn}'))
    kg = sweep.KG(d)
    ctx = kg.contexts()
    tot = 0
    for p, ids in ctx.items():
        if not ids: continue
        rem, runs, _ = sweep.find_runs(kg, ids, [], len(p))
        tot += len(rem) + len(runs)
    out[name] = tot
json.dump(out, open(sys.argv[1], 'w'))
print('TOTAL', sum(out.values()))
