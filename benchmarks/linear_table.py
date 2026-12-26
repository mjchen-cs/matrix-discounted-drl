"""Table of the linear critics. Usage: python linear_table.py OUTDIR (writes linear_table.tex)."""
import sys, json, os, collections, numpy as np
from bench import TASKS, GAMMAS, COORDS, KAPPA
NAME = dict(lunar='LunarLander', mountaincar='MountainCar', hopper='Hopper', reacher='Reacher', cheetah='HalfCheetah')
T = collections.defaultdict(list)
for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'linear_bench.jsonl')): x = json.loads(l); T[x['loss'], x['task'], x['gamma'], x['coords']].append((x['radius'], x['norm'], x['real']))
with open(sys.argv[1] + '/linear_table.tex', 'w') as f:
    f.write('\\begin{tabular}{@{}llccccccc@{}}\\toprule\n&& \\multicolumn{2}{c}{Energy, original} & \\multicolumn{2}{c}{Energy, balanced} & \\multicolumn{2}{c}{Energy, standardized} & Adapted\\\\\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(l){9-9}\nTask & $\\Gamma$ & unstable & radius & unstable & radius & unstable & radius & radius\\\\\\midrule\n')
    for t in TASKS:
        for g in GAMMAS:
            E = [np.array(T['energy', t, g, c]) for c in COORDS]; A = np.concatenate([T['adapted', t, g, c] for c in COORDS]); assert all(len(e) == 50 for e in E) and len(A) == 15
            f.write('%s & %s' % (NAME[t] if g == GAMMAS[0] else '', g) + ''.join(' & $%d\\%%$ & %.3f' % (round(100 * (e[:, 0] > 1).mean()), e[:, 0].max()) for e in E) + ' & %.3f\\\\\n' % A[:, 0].max())
    f.write('\\bottomrule\\end{tabular}\n')
E_ = {k: np.array(v) for k, v in T.items()}
print('adapted: max radius %.4f max norm %.4f bound %.4f' % (max(v[:, 0].max() for k, v in E_.items() if k[0] == 'adapted'), max(v[:, 1].max() for k, v in E_.items() if k[0] == 'adapted'), KAPPA ** .5))
for c in COORDS:
    for g in GAMMAS: v = np.concatenate([E_['energy', t, g, c] for t in TASKS]); print('energy', c, g, 'unstable %d/%d' % ((v[:, 0] > 1).sum(), len(v)), 'real>1: %d' % (v[:, 2] > 1).sum(), 'norm>1: %d' % (v[:, 1] > 1).sum(), 'max norm %.3f' % v[:, 1].max())
