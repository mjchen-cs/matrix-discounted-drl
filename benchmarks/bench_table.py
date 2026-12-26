"""Table of the MO-Gymnasium runs. Usage: python bench_table.py OUTDIR (writes bench_table.tex and prints a summary)."""
import sys, collections, numpy as np
from bench import rows, TASKS, GAMMAS, LOSSES, COORDS, TUNE, EVAL, LRS, load, threshold

T = collections.defaultdict(dict)
for x in rows(): T[x['task'], x['gamma'], x['loss'], x['coords'], x['lr']][x['seed']] = x['w2'] / x['ref']
NAME = dict(lunar='LunarLander', mountaincar='MountainCar', hopper='Hopper', reacher='Reacher', cheetah='HalfCheetah'); R = {}
for t in TASKS:
    for g in GAMMAS:
        for l in LOSSES:
            for c in COORDS:
                lr = min(LRS, key=lambda v: np.mean([T[t, g, l, c, v][s] for s in TUNE])); v = [T[t, g, l, c, lr][s] for s in EVAL]; R[t, g, l, c] = np.mean(v), np.std(v, ddof=1) / len(v) ** .5
with open(sys.argv[1] + '/bench_table.tex', 'w') as f:
    f.write('\\begin{tabular}{@{}llccccccc@{}}\\toprule\n&&& \\multicolumn{3}{c}{Energy} & \\multicolumn{3}{c@{}}{Adapted (ours)}\\\\\\cmidrule(lr){4-6}\\cmidrule(l){7-9}\nTask & $\\Gamma$ & $r(\\Gamma)^2$ & original & balanced & standardized & original & balanced & standardized\\\\\\midrule\n')
    for t in TASKS:
        for g in GAMMAS:
            f.write('%s & %s & %.2f' % (NAME[t] if g == GAMMAS[0] else '', g, threshold(load(t, g)['G']) ** 2) + ''.join(' & $%.2f\\pm%.2f$' % R[t, g, l, c] for l in LOSSES for c in COORDS) + '\\\\\n')
    f.write('\\bottomrule\\end{tabular}\n')
for l in LOSSES:
    for c in COORDS: v = [R[t, g, l, c][0] for t in TASKS for g in GAMMAS]; print(l, c, 'median %.2f worst %.2f above 1.5: %d' % (np.median(v), max(v), sum(x > 1.5 for x in v)))
for c in COORDS: v = [R[t, g, 'adapted', c][0] / R[t, g, 'energy', c][0] for t in TASKS for g in GAMMAS]; print(c, 'adapted/energy', np.round(v, 2), 'geometric mean %.2f' % np.exp(np.mean(np.log(v))))
