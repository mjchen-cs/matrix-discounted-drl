"""Prints the early configuration (rate-optimal kappa, 4 shared powers) from main.jsonl."""
import json, collections
import numpy as np
D = collections.defaultdict(list)
for f in ('main.jsonl',):
    for x in map(json.loads, open(f)): D[f[:4], x['env'], x['gamma'], x['regime'], x['steps'], x['method']].append((x['w2'], x['floor']))
keys = sorted({k[:5] for k in D})
for k in keys:
    fl = np.mean([v[1] for m in ('adapted', 'energy', 'maxslice') for v in D[(*k, m)]])
    print(*k, 'floor %.3f |' % fl, ' '.join('%s %.3f±%.3f' % (m, np.mean([v[0] for v in D[(*k, m)]]), np.std([v[0] for v in D[(*k, m)]], ddof=1) / len(D[(*k, m)]) ** .5) for m in ('adapted', 'energy', 'maxslice')), 'n', len(D[(*k, 'energy')]))
