"""Does the neural critic diverge under the energy distance in original coordinates? Error against training length, constant ratio of
seeds and learning rates; adapted metric in the same coordinates for comparison. Non-normal Gamma, maze."""
import json, sys
import multiprocessing as mp
import numpy as np
from scale import *

def f(job):
    m, lr, steps, seed = job; Z = np.array(make_maze(m, 'nonnormal', steps=steps)(lr, jax.random.PRNGKey(seed)), float)
    P = mc_maze_pool('nonnormal'); rng = np.random.default_rng(0)
    return dict(method=m, lr=lr, steps=steps, seed=seed, w2=float(np.mean([w2(Z, P[rng.integers(20000, size=len(Z))]) for _ in range(4)])), mean=Z.mean(0).round(3).tolist(), true=P.mean(0).round(3).tolist())
if __name__ == '__main__':
    jobs = [('energy-raw', lr, n, 200) for lr in (3e-5, 1e-4, 3e-4, 1e-3) for n in (500, 1000, 2000, 4000)] + [('adapted-raw', lr, n, 200) for lr in (3e-4,) for n in (500, 1000, 2000, 4000)]
    with mp.get_context('spawn').Pool(4) as p, open('diverge.jsonl', 'a') as o:
        for r in p.imap(f, jobs, chunksize=1): o.write(json.dumps(r) + '\n'); o.flush(); print(r['method'], r['lr'], r['steps'], round(r['w2'], 2), r['mean'], flush=True)
