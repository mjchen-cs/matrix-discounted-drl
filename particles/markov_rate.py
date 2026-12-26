"""Tabular TD along a single trajectory (chain restarted at state 0), same exact error computation as rate_and_projection.py."""
import os; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import json, sys, time
import numpy as np
from multiprocessing import Pool
from metrics import default_kappa
from particle_td import chain, gammas

def one(job):
    name, sampling, seed, T = job; G = gammas(5)[name]; K = 5; nf, J = 6, 60
    P, rew, _ = chain(K); n = len(P); kap = default_kappa(G)
    orb = [np.random.default_rng(0).normal(size=(nf, K))]
    for j in range(J): orb.append(orb[-1] @ G)
    O = np.stack(orb); w = kap ** -np.arange(J + 1.)
    R = np.stack([rew(np.full(n + 1, s), np.arange(n + 1), None) for s in range(n)]); E = np.exp(1j * np.einsum('jfd,sud->jfsu', O, R))
    true = np.ones((J + 1, nf, n + 1), complex)
    for j in range(J - 1, -1, -1): true[j, :, :n] = np.einsum('su,fsu,fu->fs', P, E[j], true[j + 1])
    Q = P[:, :n].copy(); Q[:, 0] += P[:, n]; d = np.linalg.matrix_power(Q, 5000)[0]
    lam = np.sort(abs(np.linalg.eigvals(Q)))[-2]
    mu = 2 * d.min() * (1 - kap ** .5); t0 = max(2, 2 / mu); marks = np.unique(np.geomspace(100, T, 16).astype(int)); err = []
    rng = np.random.default_rng(seed); V = rng.random(T); C = P.cumsum(1)[:, :-1]; S = rng.choice(n, T, p=d); s = S[0]
    chi = np.ones_like(true); k = 0
    for t in range(T):
        if sampling == 'iid': s = S[t]
        s2 = int((V[t] > C[s]).sum()); a = 2 / (mu * (t + t0))
        chi[:-1, :, s] += a * (E[:-1, :, s, s2] * chi[1:, :, s2] - chi[:-1, :, s])
        s = s2 if s2 < n else 0
        if t + 1 == marks[k]: err.append(float((w[:-1, None, None] * abs(chi - true)[:-1, :, :n] ** 2).sum())); k += 1
    return name, sampling, marks.tolist(), err, float(lam), t0

if __name__ == '__main__':
    T = 100000; t = time.time(); res = {}
    with Pool(4) as p: out = p.map(one, [(g, m, s, T) for g in ('scalar', 'nonnormal') for m in ('iid', 'trajectory') for s in range(16)], chunksize=1)
    for g in ('scalar', 'nonnormal'):
        for m in ('iid', 'trajectory'):
            X = [o for o in out if o[0] == g and o[1] == m]; M = np.array(X[0][2]); e = np.mean([o[3] for o in X], 0); h = M > T / 100
            res[g + '_' + m] = dict(T=X[0][2], err=e.tolist(), slope=float(np.polyfit(np.log(M[h]), np.log(e[h]), 1)[0]), second_eig=X[0][4], seeds=16)
            print(g, m, 'slope %.3f' % res[g + '_' + m]['slope'], 'first %.3g last %.3g' % (e[0], e[-1]), 'lam2 %.3f t0 %.1f' % X[0][4:])
    json.dump(res, open('markov_rate.json', 'w'), indent=1); print(round(time.time() - t), 's')
