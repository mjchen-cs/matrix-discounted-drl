"""Tabular particle TD on a chain (after Rowland et al. 2019) and a small two-goal maze."""
import sys, json, itertools
import numpy as np
from multiprocessing import Pool
from scipy.optimize import linear_sum_assignment
from metrics import *

def chain(K=5, p=.9):
    """States 0..K-2 (K-1 terminal); reward = one-hot of the entered state."""
    n = K - 1; P = np.zeros((n, n + 1))
    for i in range(n): P[i, i + 1] += p; P[i, 0] += 1 - p
    def rew(s, s2, rng):
        r = np.zeros((len(s), K)); r[np.arange(len(s)), np.where(s2 == n, K - 1, s2)] = 1; return r
    return P, rew, K

def maze():
    """3x4 grid, start top-middle, two exclusive goals; uniform random policy; reward ranges as in Maze-Exclusive."""
    H, Wd = 3, 4; goals = {(2, 0): 0, (2, 3): 1}; walls = {(1, 1)}
    cells = [(0, 1)] + [c for c in itertools.product(range(H), range(Wd)) if c not in goals and c not in walls and c != (0, 1)]
    ix = {c: i for i, c in enumerate(cells)}; n = len(cells); P = np.zeros((n, n + 2))
    for c in cells:
        for a in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            t = (c[0] + a[0], c[1] + a[1])
            if not (0 <= t[0] < H and 0 <= t[1] < Wd) or t in walls: t = c
            P[ix[c], n + goals[t] if t in goals else ix[t]] += .25
    def rew(s, s2, rng):
        r = np.zeros((len(s), 2)); a, b = s2 == n, s2 == n + 1
        r[a, 0] = rng.uniform(.2, .6, a.sum()); r[b, 1] = rng.uniform(.4, .9, b.sum()); return r
    return P, rew, 2

def gammas(d):
    N = np.diag(np.ones(d - 1), 1)
    return {'scalar': .9 * np.eye(d), 'diagonal': np.diag(np.linspace(.95, .3, d)), 'nonnormal': .8 * np.eye(d) + .8 * N}

def step(P, s, rng):
    return (rng.random(len(s))[:, None] > P[s].cumsum(1)[:, :-1]).sum(1)

def monte_carlo(P, rew, G, d, n, rng):
    s = np.zeros(n, int); out = np.zeros((n, d)); M = np.eye(d); live = np.ones(n, bool)
    for t in range(400):
        s2 = step(P, s, rng); r = rew(s, s2, rng) * live[:, None]; out += r @ M.T
        live &= s2 < len(P); s = np.where(live, s2, 0); M = M @ G
        if not live.any(): break
    return out

def w2(A, B):
    C = ((A[:, None] - B[None]) ** 2).sum(-1); i, j = linear_sum_assignment(C); return np.sqrt(C[i, j].mean())

def run(job):
    env, gname, regime, method, lr, seed, steps, N = job
    rng = np.random.default_rng(seed); P, rew, d = chain() if env == 'chain' else maze()
    G = gammas(d)[gname]; n = len(P); pw = powers(G, default_kappa(G))
    Z = rng.normal(0, .08, size=(n, N, d)); m = np.zeros_like(Z); v = np.zeros_like(Z)
    Zpad = lambda: np.concatenate([Z, np.zeros((P.shape[1] - n, N, d))])
    for t in range(1, steps + 1):
        if regime == 'one-sample':                       # one successor per state
            s = np.arange(n); s2 = step(P, s, rng); r = rew(s, s2, rng); Y = r[:, None] + Zpad()[s2] @ G.T
        else:                                            # near-exact: independent successor per target particle
            s = np.repeat(np.arange(n), N); s2 = step(P, s, rng); r = rew(s, s2, rng)
            Y = (r + Zpad()[s2, rng.integers(N, size=len(s))] @ G.T).reshape(n, N, d)
        g = {'energy': lambda: energy_grad(Z, Y), 'adapted': lambda: adapted_grad_sampled(Z, Y, pw, rng),
             'maxslice': lambda: maxslice_grad(Z, Y, rng)}[method]()
        m = .9 * m + .1 * g; v = .999 * v + .001 * g ** 2
        a = lr * (.02 + .98 * .5 * (1 + np.cos(np.pi * t / steps)))
        Z = Z - a * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-10)
    ref = np.random.default_rng(10 ** 6 + seed); mc = lambda: monte_carlo(P, rew, G, d, N, ref)
    return dict(env=env, gamma=gname, regime=regime, method=method, lr=lr, seed=seed, J=len(pw),
                w2=float(np.mean([w2(Z[0], mc()) for _ in range(8)])), floor=float(np.mean([w2(mc(), mc()) for _ in range(8)])))

if __name__ == '__main__':
    steps, N, seeds, lrs = int(sys.argv[1]), int(sys.argv[2]), range(*map(int, sys.argv[3].split(':'))), [float(x) for x in sys.argv[4].split(',')]
    envs = sys.argv[6].split(',') if len(sys.argv) > 6 else ['chain', 'maze']
    jobs = [(e, g, r, m, lr, s, steps, N) for e in envs for g in ('scalar', 'diagonal', 'nonnormal') for r in ('near-exact', 'one-sample')
            for m in ('adapted', 'energy', 'maxslice') for lr in lrs for s in seeds]
    with Pool(4) as p, open(sys.argv[5], 'w') as f:
        for x in p.imap_unordered(run, jobs): f.write(json.dumps(x) + '\n'); f.flush()
