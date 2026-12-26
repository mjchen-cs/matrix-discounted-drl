"""Final one-sample table. Every method: lr from {.01,.03,.1,.3} on seeds 100-101, then 10 fresh seeds (0-9).
Adapted metric: all powers, kappa=.99. For scalar Gamma it is a constant multiple of the energy distance, so it is not run separately."""
import os; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys, json, time, collections
import numpy as np
from multiprocessing import Pool
import particle_td as pt, metrics

pt.default_kappa = lambda G: .99
pt.adapted_grad_sampled = lambda Z, Y, pw, rng: metrics.adapted_grad(Z, Y, pw)
def f(job): return pt.run(job)

if __name__ == '__main__':
    methods = sys.argv[1].split(','); out = open('table_%s.jsonl' % sys.argv[1].replace(',', '_'), 'w'); t = time.time()
    cells = [(e, g, m) for e in ('chain', 'maze') for g in ('scalar', 'diagonal', 'nonnormal') for m in methods if not (m == 'adapted' and g == 'scalar')]
    if len(sys.argv) > 2 and sys.argv[2] != "all": cells = [c for c in cells if c[1] == sys.argv[2]]
    D = collections.defaultdict(list)
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 2) as p:
        for r in p.imap_unordered(f, [(e, g, 'one-sample', m, lr, s, 2000, 32) for e, g, m in cells for lr in (.01, .03, .1, .3) for s in (100, 101)]):
            D[r['env'], r['gamma'], r['method'], r['lr']].append(r['w2']); out.write(json.dumps(r) + '\n'); out.flush()
        best = {c: min((.01, .03, .1, .3), key=lambda l: np.mean(D[(*c, l)])) for c in cells}; F = collections.defaultdict(list)
        for r in p.imap_unordered(f, [(c[0], c[1], 'one-sample', c[2], best[c], s, 2000, 32) for c in cells for s in range(10)]):
            F[r['env'], r['gamma'], r['method']].append((r['seed'], r['w2'], r['floor'])); out.write(json.dumps(r) + '\n'); out.flush()
    for c in cells:
        v = np.array(sorted(F[c])); print(*c, 'lr', best[c], '%.4f +- %.4f' % (v[:, 1].mean(), v[:, 1].std(ddof=1) / 10 ** .5), 'ref %.4f' % v[:, 2].mean())
    print(round(time.time() - t), 's')
