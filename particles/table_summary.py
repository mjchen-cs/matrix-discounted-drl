"""Prints the final table. The non-normal adapted rows come from kappa_chain.jsonl and kappa_maze.jsonl (same settings)."""
import json, collections, numpy as np
R = collections.defaultdict(dict)
for fn in ('table_energy', 'table_adapted', 'table_maxslice', 'kappa_chain', 'kappa_maze'):
    for x in map(json.loads, open(fn + '.jsonl')):
        if x['seed'] >= 100 or (fn.startswith('kappa') and (x['method'] != 'adapted' or x['m'] != 'all')): continue
        R[x['env'], x['gamma'], x['method']][x['seed']] = (x['w2'], x['lr'], x['floor'])
se = lambda v: v.std(ddof=1) / len(v) ** .5
for (e, g, m), v in sorted(R.items()):
    w = np.array([v[s][0] for s in sorted(v)]); en = R[e, g, 'energy']; d = np.array([v[s][0] - en[s][0] for s in sorted(v)])
    print(e, g, m, 'lr', {a[1] for a in v.values()}, 'n', len(w), '%.4f +- %.4f' % (w.mean(), se(w)), 'ref %.3f' % np.mean([a[2] for a in v.values()]), 'minus energy %.4f +- %.4f' % (d.mean(), se(d)))
