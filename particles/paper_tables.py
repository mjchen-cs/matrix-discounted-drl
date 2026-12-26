"""Writes the learning-rate tables (scale_lr.tex) and the divergence table rows (diverge_rows.tex). Usage: python paper_tables.py OUTDIR"""
import json, sys, collections, numpy as np
names = {'adapted': 'Adapted, balanced', 'adapted-raw': 'Adapted, original', 'energy': 'Energy, balanced', 'energy-raw': 'Energy, original', 'maxslice': 'Max-sliced, balanced', 'maxslice-raw': 'Max-sliced, original'}
f = lambda v: ('%.0f' % v if v >= 100 else '%.1f' % v if v >= 10 else '%.2f' % v if v >= 1 else ('%.3f' % v).lstrip('0'))
gl = {'scalar': 'scalar', 'diagonal': 'diagonal', 'nonnormal': 'non-normal'}; t = ''
for env, cols, cap in (('chain', (1e-4, 3e-4, .001, .003, .01, .03, .1, .3, 1., 3.), '10-state chain'), ('maze', (3e-5, 1e-4, 3e-4, .001, .003, .01, .03, .1), '$7\\times7$ maze with a neural critic')):
    D = collections.defaultdict(list)
    for x in map(json.loads, open('scale_%s.jsonl' % env)):
        if x['seed'] >= 100: D[x['gamma'], x['method'], x['lr']].append(x['w2'])
    assert all(len(v) >= 2 for v in D.values()) and {k[2] for k in D} <= set(cols), {k[2] for k in D}
    t += '\\begin{table}[h]\\centering\\small\\setlength{\\tabcolsep}{4pt}\n\\caption{%s: mean error on the two tuning seeds for each learning rate. Bold marks the chosen value.}\\label{tab:lr%s}\n\\vskip 0.1in\n\\begin{tabular}{@{}ll%s@{}}\\toprule\n$\\Gamma$ & Method & %s\\\\\\midrule\n' % (cap[0].upper() + cap[1:], '' if env == 'chain' else 'm', 'c' * len(cols), ' & '.join('$%g$' % c if c >= .001 else '$%s$' % {3e-5: '3\\mathrm{e}{-5}', 1e-4: '1\\mathrm{e}{-4}', 3e-4: '3\\mathrm{e}{-4}'}[c] for c in cols))
    for g in gl:
        for m in names:
            row = {c: np.mean(D[g, m, c]) for c in cols if D.get((g, m, c))}
            if row: b = min(row, key=row.get); t += gl[g] + ' & ' + names[m] + ' & ' + ' & '.join(('\\textbf{%s}' % f(row[c]) if c == b else f(row[c])) if c in row else '--' for c in cols) + '\\\\\n'
        if g != 'nonnormal': t += '\\midrule\n'
    t += '\\bottomrule\n\\end{tabular}\\end{table}\n'
L = {(x['method'], x['lr'], x['steps']): x['w2'] for x in map(json.loads, open('diverge.jsonl')) if x['seed'] == 200}; d = ''
for m, n in (('energy-raw', 'Energy'), ('maxslice-raw', 'Max-sliced'), ('adapted-raw', 'Adapted')):
    for lr in sorted({k[1] for k in L if k[0] == m}): d += '%s & $%s$ & %s\\\\\n' % (n, {3e-5: '3\\times10^{-5}', 1e-4: '10^{-4}', 3e-4: '3\\times10^{-4}', 1e-3: '10^{-3}'}[lr], ' & '.join(f(L[m, lr, k]) for k in (500, 1000, 2000, 4000)))
open(sys.argv[1] + '/scale_lr.tex', 'w').write(t); open(sys.argv[1] + '/diverge_rows.tex', 'w').write(d)
