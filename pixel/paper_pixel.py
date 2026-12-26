"""Writes pixel_table.tex (pixel columns of the main table) and pixel_lr.tex from results.jsonl. Usage: python paper_pixel.py OUTDIR"""
import collections, json, os, sys
import numpy as np
out = sys.argv[1]; L = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results.jsonl'))]
T, E = collections.defaultdict(list), collections.defaultdict(list)
for x in L: (T if x['seed'] >= 100 else E)[x['gamma'], x['method'], x['coords'], x['lr']].append(x)
f = lambda v: '%.0f' % v if v >= 100 else '%.1f' % v if v >= 10 else '%.2f' % v if v >= 1 else ('%.3f' % v).lstrip('0')
lrs = sorted({k[3] for k in T}); M = {'adapted': 'Adapted', 'energy': 'Energy', 'maxslice': 'Max-sliced'}; GN = {'scalar': 'scalar', 'diagonal': 'diagonal', 'nonnormal': 'non-normal'}
best = {}
for k in T: c = k[:3]; best[c] = min((l for l in lrs if (*c, l) in T), key=lambda l: np.mean([x['w2'] for x in T[(*c, l)]]))
ref = {g: np.mean([x['ref'] for k, v in E.items() if k[0] == g for x in v]) for g in GN}
def cell(c):
    if c not in best: return '--'
    v = np.array([x['w2'] for x in E[(*c, best[c])]]); assert len(v) == 5, (c, len(v)); m, s = v.mean(), v.std(ddof=1) / 5 ** .5; d = 1 if m >= 10 else 4 if m < .05 else 3; g = lambda y: ('%.*f' % (d, y)).lstrip('0') if y < 1 else '%.*f' % (d if y >= 10 else 2, y)
    se = '%.1f' % s if m >= 10 else ('%.2f' % s).lstrip('0') if m >= 1 else ('%.*f' % (4 if m < .05 else 3, s)).lstrip('0'); t = '%s\\pm%s' % (g(m), se); return '$\\mathbf{%s}$' % t if m > 3 * ref[g_of(c)] else '$%s$' % t
g_of = lambda c: c[0]
rows = [(m, co) for m in M for co in ('balanced', 'original')]; t = ''
for g in GN: t += GN[g].capitalize() + ' & ' + ' & '.join('as energy' if g == 'scalar' and m == 'adapted' and co == 'balanced' else cell((g, m, co)) for m, co in rows) + ' & %s\\\\\n' % f(ref[g])
open(out + '/pixel_table.tex', 'w').write(t); print(t)
name = lambda l: '$%s$' % ('0.001' if l == 1e-3 else '%d\\mathrm{e}{%d}' % (round(l / 10 ** np.floor(np.log10(l) + 1e-9)), np.floor(np.log10(l) + 1e-9))); t = '\\begin{tabular}{@{}ll%s@{}}\\toprule\n$\\Gamma$ & Method & %s\\\\\\midrule\n' % ('c' * len(lrs), ' & '.join(map(name, lrs)))
for g in GN:
    for m, co in rows:
        c = (g, m, co)
        if c in best: t += '%s & %s, %s & ' % (GN[g], M[m], co) + ' & '.join('--' if (*c, l) not in T else ('\\textbf{%s}' if l == best[c] else '%s') % f(np.mean([x['w2'] for x in T[(*c, l)]])) for l in lrs) + '\\\\\n'
    if g != 'nonnormal': t += '\\midrule\n'
open(out + '/pixel_lr.tex', 'w').write(t + '\\bottomrule\n\\end{tabular}\n')
