"""Particle TD on the chain with non-normal Gamma: effect of kappa and of sampling the powers."""
import os; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys, json, time
from multiprocessing import Pool
import particle_td as pt, metrics

def f(job):
    method, kappa, exact, lr, seed, steps = job
    if kappa: pt.default_kappa = lambda G: kappa
    pt.adapted_grad_sampled = (lambda Z, Y, pw, rng: metrics.adapted_grad(Z, Y, pw)) if exact else metrics.adapted_grad_sampled
    r = pt.run(('chain', 'nonnormal', 'one-sample', method, lr, seed, steps, 32))
    return {**r, 'kappa': kappa, 'exact': exact, 'steps': steps}

if __name__ == '__main__':
    jobs = [(m, k, e, lr, s, 2000) for m, k, e in (('energy', None, 0), ('adapted', .97, 0), ('adapted', .99, 0), ('adapted', .97, 1), ('adapted', .99, 1)) for lr in (.1, .3) for s in (100, 101)]
    t = time.time()
    with Pool(4) as p, open('kappa_tune.jsonl', 'w') as out:
        for r in p.imap(f, jobs, chunksize=1):
            out.write(json.dumps(r) + '\n'); out.flush()
            print(r['method'], r['kappa'], r['exact'], r['lr'], r['seed'], round(r['w2'], 2), 'ref', round(r['floor'], 2), round(time.time() - t), flush=True)
