"""Fresh-seed evaluation of the adapted metric with all powers and a larger kappa, non-normal Gamma, one-sample targets.
Learning rates are chosen on seeds 100-101 only: chain from kappa_tune.jsonl, maze from the 'tune' mode here."""
import os; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys, json, time, collections
import numpy as np
from multiprocessing import Pool
import particle_td as pt, metrics

BASE = metrics.default_kappa
def f(job):
    env, method, kappa, m, lr, seed = job
    pt.default_kappa = (lambda G: kappa) if kappa else BASE
    pt.adapted_grad_sampled = (lambda Z, Y, pw, rng: metrics.adapted_grad(Z, Y, pw)) if m == 'all' else (lambda Z, Y, pw, rng: metrics.adapted_grad_sampled(Z, Y, pw, rng, m))
    return {**pt.run((env, 'nonnormal', 'one-sample', method, lr, seed, 2000, 32)), 'kappa': kappa, 'm': m}

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'tune': jobs = [('maze', a, k, m, lr, s) for a, k, m in (('energy', None, 4), ('adapted', .99, 'all')) for lr in (.01, .03, .1, .3) for s in (100, 101)]
    elif mode == 'chain': jobs = [('chain', a, k, m, .3, s) for a, k, m, n in (('energy', None, 4, 10), ('adapted', .99, 'all', 10), ('adapted', .99, 16, 10)) for s in range(n)]
    else: jobs = [('maze', a, k, m, float(lr), s) for (a, k, m), lr in zip((('energy', None, 4), ('adapted', .99, 'all'), ('adapted', .99, 16)), sys.argv[2].split(',')) for s in range(10)]
    t = time.time(); D = collections.defaultdict(list)
    with Pool(4) as p, open('kappa_%s.jsonl' % ('maze_tune' if mode == 'tune' else mode), 'w') as out:
        for r in p.imap_unordered(f, jobs, chunksize=1):
            out.write(json.dumps(r) + '\n'); out.flush(); D[r['env'], r['method'], r['kappa'], r['m'], r['lr']].append((r['w2'], r['floor']))
    for k, v in sorted(D.items(), key=str):
        v = np.array(v); print(k, 'w2 %.4f +- %.4f ref %.3f n %d' % (v[:, 0].mean(), v[:, 0].std(ddof=1) / len(v) ** .5, v[:, 1].mean(), len(v)))
    print(round(time.time() - t), 's')
