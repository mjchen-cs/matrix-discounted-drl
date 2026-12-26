"""(1) 1/T rate of mixture TD, computed exactly on characteristic-function orbits. (2) projected dynamic programming."""
import json
import numpy as np
from metrics import *
from particle_td import chain, step

def rate(G, seeds=20, T=200000, nf=6, J=60):
    K = len(G); P, rew, _ = chain(K); n = len(P); kap = default_kappa(G)
    U = np.random.default_rng(0).normal(size=(nf, K)); orb = [U]
    for j in range(J): orb.append(orb[-1] @ G)                     # row u -> (Gamma^T u)
    O = np.stack(orb); w = kap ** -np.arange(J + 1.)               # frequencies (J+1, nf, d)
    R = np.stack([rew(np.full(n + 1, s), np.arange(n + 1), None) for s in range(n)])
    E = np.exp(1j * np.einsum('jfd,sud->jfsu', O, R))              # e^{i u.r}
    true = np.ones((J + 1, nf, n + 1), complex)
    # chi_s(u_j) = sum_s' P e^{iu_j r} chi_s'(u_{j+1}); boundary chi=1 at the tiny last frequency
    for j in range(J - 1, -1, -1): true[j, :, :n] = np.einsum('su,fsu,fu->fs', P, E[j], true[j + 1])
    d = np.full(n, 1 / n)
    # stationary law of the chain restarted at 0
    Q = P[:, :n].copy(); Q[:, 0] += P[:, n]
    for _ in range(5000): d = d @ Q
    mu = 2 * d.min() * (1 - kap ** .5); t0 = 2 / mu
    marks = np.unique(np.geomspace(100, T, 16).astype(int)); err = np.zeros((seeds, len(marks)))
    for sd in range(seeds):
        rng = np.random.default_rng(sd); chi = np.ones_like(true); S = rng.choice(n, T, p=d); S2 = step(P, S, rng); k = 0
        for t in range(T):
            s, s2 = S[t], S2[t]; a = 2 / (mu * (t + t0))
            chi[:-1, :, s] += a * (E[:-1, :, s, s2] * chi[1:, :, s2] - chi[:-1, :, s])
            if t + 1 == marks[k]:
                err[sd, k] = (w[:-1, None, None] * abs(chi - true)[:-1, :, :n] ** 2).sum(); k += 1
    m = err.mean(0); h = marks > T / 30
    return dict(T=marks.tolist(), err=m.tolist(), slope=float(np.polyfit(np.log(marks[h]), np.log(m[h]), 1)[0]), t0=t0)

def projection():
    X = np.array([[-2.32, 1.26], [-2.53, -.98], [-1.64, -.06], [-.33, -.02], [.26, .94], [1.4, -1.43]]); G = np.array([[.8, 5.], [0, .8]])
    n = len(X); B = np.vstack([np.eye(n - 1), -np.ones(n - 1)])
    def op(pw):
        k = lambda A, C: -sum(c * np.sqrt((((A @ M.T)[:, None] - (C @ M.T)[None]) ** 2).sum(-1)) for c, M in pw)
        return np.linalg.solve(B.T @ k(X, X) @ B, B.T @ k(X, X @ G.T) @ B)
    out = {}
    for nm, pw in (('energy', [(1., np.eye(2))]), ('adapted', powers(G, default_kappa(G), 1e-10))):
        A = op(pw); x = np.ones(n - 1); tr = [np.linalg.norm(np.linalg.matrix_power(A, k) @ x) for k in range(61)]
        out[nm] = dict(radius=float(spectral_radius(A)), trace=[float(t) for t in tr])
    out['bound'] = float(default_kappa(G) ** .5); return out

if __name__ == '__main__':
    N = np.diag(np.ones(4), 1); res = dict(projection=projection())
    for nm, G in (('scalar', .9 * np.eye(5)), ('nonnormal', .8 * np.eye(5) + .8 * N)): res['rate_' + nm] = rate(G, seeds=8, T=100000)
    json.dump(res, open('rate_projection.json', 'w'), indent=1)
    print({k: (v['slope'], v['t0'], v['err'][0], v['err'][-1]) for k, v in res.items() if 'rate' in k}, {k: v['radius'] if isinstance(v, dict) else v for k, v in res['projection'].items()})
