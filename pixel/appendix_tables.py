"""Appendix tables from the stored runs: control_lr.tex and pixel_seeds.tex. Usage: python appendix_tables.py OUTDIR"""
import collections, json, os, sys
import numpy as np
out = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); load = lambda f: [json.loads(l) for l in open(os.path.join(here, f), encoding='utf-8')]
M = {'adapted': 'Adapted', 'energy': 'Energy', 'maxslice': 'Max-sliced'}; LR = {1e-6: '1\\mathrm{e}{-6}', 3e-6: '3\\mathrm{e}{-6}', 1e-5: '1\\mathrm{e}{-5}', 3e-5: '3\\mathrm{e}{-5}', 1e-4: '1\\mathrm{e}{-4}', 3e-4: '3\\mathrm{e}{-4}', 1e-3: '0.001'}

T = collections.defaultdict(list)
for x in load('control.jsonl'):
    if x['gamma'] == 'shear' and x['seed'] >= 100: T[x['method'], x['coords'], x['lr']].append(100 * (x['J_tail'] - x['ref_random']) / (x['ref_greedy'] - x['ref_random']))
t = '\\begin{tabular}{@{}l%s@{}}\\toprule\nMethod & %s\\\\\\midrule\n' % ('c' * len(LR), ' & '.join('$%s$' % v for v in LR.values()))
for m in M:
    for c in ('original', 'adjusted'):
        v = {l: np.mean(T[m, c, l]) for l in LR if (m, c, l) in T}; b = max(v, key=v.get)
        t += '%s, %s & ' % (M[m], c) + ' & '.join('--' if l not in v else ('$\\mathbf{%.0f}$' if l == b else '$%.0f$') % v[l] for l in LR) + '\\\\\n'
open(out + '/control_lr.tex', 'w').write(t + '\\bottomrule\n\\end{tabular}\n')

L = load('results.jsonl'); T = collections.defaultdict(lambda: collections.defaultdict(list))
for x in L:
    if x['seed'] >= 100: T[x['gamma'], x['method'], x['coords']][x['lr']].append(x['w2'])
t = '\\begin{tabular}{@{}llccccccc@{}}\\toprule\n$\\Gamma$ & Method & Rate & Seed 0 & Seed 1 & Seed 2 & Seed 3 & Seed 4 & Mean\\\\\\midrule\n'
for g, gn in (('scalar', 'scalar'), ('diagonal', 'diagonal'), ('nonnormal', 'non-normal')):
    for m in M:
        for c in ('balanced', 'original'):
            if (g, m, c) not in T: continue
            b = min(T[g, m, c], key=lambda l: np.mean(T[g, m, c][l])); v = {x['seed']: x['w2'] for x in L if (x['gamma'], x['method'], x['coords'], x['lr']) == (g, m, c, b) and x['seed'] < 100}; assert len(v) == 5
            t += '%s & %s, %s & $%s$ & ' % (gn, M[m], c, LR[b]) + ' & '.join('%.3g' % v[s] if v[s] >= 1 else '%.4f' % v[s] if v[s] < .1 else '%.3f' % v[s] for s in range(5)) + ' & %.3g\\\\\n' % np.mean(list(v.values()))
    if g != 'nonnormal': t += '\\midrule\n'
open(out + '/pixel_seeds.tex', 'w').write(t + '\\bottomrule\n\\end{tabular}\n')
