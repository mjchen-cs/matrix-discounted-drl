"""Appendix tables: linear_td.tex, paired.tex and coords.tex from the stored runs. Usage: python appendix_tables.py OUTDIR"""
import collections, json, sys
import numpy as np
out = sys.argv[1]; read = lambda f: [json.loads(l) for l in open(f)]; se = lambda v: np.std(v, ddof=1) / len(v) ** .5

t = '\\begin{tabular}{@{}ccccccc@{}}\\toprule\n & & & \\multicolumn{2}{c}{Largest radius} & \\multicolumn{2}{c}{Problems with radius above 1}\\\\\n$c$ & $\\kappa$ & Bound $\\sqrt\\kappa$ & Energy & Adapted & Energy & Adapted\\\\\\midrule\n'
for x in json.load(open('linear_td.json'))['freq']: t += '%g & %.3f & %.3f & %.3f & %.3f & %d of %d & %d of %d\\\\\n' % (x['c'], x['kappa'], x['bound'], x['energy_max'], x['adapted_max'], round(x['energy_frac_expansive'] * x['n']), x['n'], round(x['adapted_frac_expansive'] * x['n']), x['n'])
open(out + '/linear_td.tex', 'w').write(t + '\\bottomrule\n\\end{tabular}\n')

# adapted (balanced) minus energy, same seeds; energy in balanced and in original coordinates
t = '\\begin{tabular}{@{}lccc@{}}\\toprule\nTask, $\\Gamma$ & Seeds & Against energy, balanced & Against energy, original\\\\\\midrule\n'
for env, name in (('chain', 'Chain'), ('maze', 'Maze')):
    L = read('scale_%s.jsonl' % env); T = collections.defaultdict(lambda: collections.defaultdict(list)); R = collections.defaultdict(dict)
    for x in L:
        if x['seed'] >= 100: T[x['gamma'], x['method']][x['lr']].append(x['w2'])
    best = {k: min(v, key=lambda l: np.mean(v[l])) for k, v in T.items()}
    for x in L:
        if x['seed'] < 100 and x['lr'] == best[x['gamma'], x['method']]: R[x['gamma'], x['method']][x['seed']] = x['w2']
    for g, gn in (('diagonal', 'diagonal'), ('nonnormal', 'non-normal')):
        a = R[g, 'adapted']; cells = []
        for m in ('energy', 'energy-raw'):
            assert set(a) == set(R[g, m]); d = [a[s] - R[g, m][s] for s in sorted(a)]; k = 1 if abs(np.mean(d)) >= 10 else 2 if abs(np.mean(d)) >= .3 else 3; cells.append('$%.*f\\pm%.*f$' % (k, np.mean(d), k, se(d)))
        t += '%s, %s & %d & %s\\\\\n' % (name, gn, len(a), ' & '.join(cells))
open(out + '/paired.tex', 'w').write(t + '\\bottomrule\n\\end{tabular}\n')

def scaled(G, eps=.01):
    """Similar matrix with the superdiagonal shrunk to eps by a diagonal change of coordinates; diagonal matrices are unchanged."""
    c = np.diag(G, 1).max(); t = (c / eps) ** np.arange(len(G)) if c else np.ones(len(G)); return G * t[:, None] / t
up = lambda d: np.diag(np.ones(d - 1), 1); lip2 = lambda G: np.linalg.norm(G, 2) ** (len(G) + 1) / abs(np.linalg.det(G)); f = lambda v: '%.3g' % v
def balance(G): b = np.linalg.solve(np.eye(len(G)) - abs(G), np.ones(len(G))); return G * b / b[:, None]
C = [('$0.9I$, any $d$', .9 * np.eye(4)), ('$0.8I+0.8N$, $d=4$', .8 * np.eye(4) + .8 * up(4)), ('$0.8I+0.8N$, $d=5$', .8 * np.eye(5) + .8 * up(5)), ('$0.8I+0.4N$, $d=10$', .8 * np.eye(10) + .4 * up(10)),
     ('$\\diag(0.95,\\dots,0.3)$, $d=4$', np.diag(np.linspace(.95, .3, 4))), ('$\\diag(0.95,\\dots,0.3)$, $d=10$', np.diag(np.linspace(.95, .3, 10)))]
t = '\\begin{tabular}{@{}lcccccc@{}}\\toprule\n & & & \\multicolumn{3}{c}{Squared constant in coordinates} & \\\\\n$\\Gamma$ & $\\norm\\Gamma$ & $r(\\Gamma)^2$ & original & balanced & scaled & Coordinates exist\\\\\\midrule\n'
for n, G in C:
    rho = max(abs(np.diag(G))); r2 = rho ** (len(G) + 1) / abs(np.linalg.det(G)); H = scaled(G); assert np.linalg.norm(H, 2) <= rho + .01 + 1e-9, n
    t += '%s & %.2f & %s & %s & %s & %s & %s\\\\\n' % (n, np.linalg.norm(G, 2), f(r2), f(lip2(G)), f(lip2(balance(G))), f(lip2(H)), 'yes' if r2 < 1 else 'no')
open(out + '/coords.tex', 'w').write(t + '\\bottomrule\n\\end{tabular}\n')
