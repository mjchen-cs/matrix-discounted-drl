"""Finite-sample rate of linear TD under the adapted metric (Theorem 6.4): random 4-state problems with rewards and shared features.
Usage: python linear_rate.py (writes linear_rate.json)."""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import json, numpy as np
from multiprocessing import Pool
from metrics import powers
from linear_td import problem, kern, kappa_opt

T, SEEDS = int(os.environ.get("T", 4 * 10 ** 6)), 20; MARKS = np.unique(np.geomspace(100, T, 16).astype(int))

def run(job):
    c, pseed = job; G = np.array([[.9, c], [0, .9]]); k = kappa_opt(G); pw = powers(G, k, 1e-8, 1500); rng = np.random.default_rng(pseed)
    P, d, X, V = problem(rng, G); n, m = len(d), V.shape[2]; R = rng.uniform(-1, 1, (n, 2)); Z0 = np.zeros((1, 2)); q = 1 - k ** .5
    K = kern(X, X, pw); g = np.einsum('sam,ab,sbn->smn', V, K, V); V = V / np.linalg.eigvalsh(g)[:, -1].max() ** .5; g = np.einsum('sam,ab,sbn->smn', V, K, V)   # |v_x(s)| <= |x|
    C = np.stack([np.einsum('am,ab,tbn->tmn', V[s], kern(X, R[s] + X @ G.T, pw), V) for s in range(n)])             # <v_i(s), Law(r_s + Gamma .) v_k(s')>
    b = np.stack([V[s].T @ (kern(X, R[s][None], pw) - kern(X, Z0, pw))[:, 0] for s in range(n)])                        # eta_0 = delta_0
    A = np.einsum('s,smn->mn', d, g) - np.einsum('s,st,stmn->mn', d, P, C); th = np.linalg.solve(A, d @ b); w = np.linalg.eigvalsh(np.einsum('s,smn->mn', d, g))[0]; nu = w * q; t0 = 16 / (w * q * q)
    def var():                                                                                                          # sigma^2 = E |delta(theta_hat)|^2 by expanding the squared norm over atoms
        o = 0.
        for s in range(n):
            for t in range(n):
                x = np.concatenate([R[s] + X @ G.T, R[s][None], X, Z0]); u = np.concatenate([V[t] @ th, [1.], -V[s] @ th, [-1.]]); o += d[s] * P[s, t] * u @ kern(x, x, pw) @ u
        return float(o)
    sig = var(); x0 = float(th @ th); err = np.zeros((SEEDS, len(MARKS))); g2 = np.random.default_rng(10 ** 6 + pseed); x = np.zeros((SEEDS, m)); cp = P.cumsum(1); cp[:, -1] = 1; H = np.einsum('s,smn->mn', d, g); avg = np.zeros_like(x); xa = np.zeros_like(x); a = T ** -.5
    for i in range(T):
        s = g2.choice(n, SEEDS, p=d); t = (g2.random(SEEDS)[:, None] > cp[s]).sum(1); D = C[s, t] - g[s]; f = lambda x: b[s] + np.einsum('amn,an->am', D, x)
        x = x + 2 / (nu * (i + t0)) * f(x); avg += xa / T; xa = xa + a * f(xa)
        for j in np.flatnonzero(MARKS == i + 1): err[:, j] = ((x - th) ** 2).sum(1)
    e = avg - th
    return dict(c=c, problem=pseed, kappa=float(k), t0=float(t0), sigma2=sig, x0=x0, T=MARKS.tolist(), err=err.mean(0).tolist(), bound=(max(8 * sig / nu ** 2, t0 * x0) / (MARKS + t0)).tolist(), avg=float(np.einsum('am,mn,an->a', e, H, e).mean()), avg_bound=(x0 + 2 * sig) / (q * T ** .5), avg_applies=bool(T >= 64 / q ** 2))

if __name__ == '__main__':
    with Pool(4) as p: out = p.map(run, [(c, s) for c in (0., 2.) for s in range(4)], 1)
    json.dump(out, open('linear_rate.json', 'w'))
    for o in out:
        t, e = np.array(o['T']), np.array(o['err']); h = t > max(o['t0'], T / 30); print({k: round(o[k], 4) for k in ('c', 'problem', 'kappa', 't0', 'sigma2', 'x0', 'avg', 'avg_bound')}, o['avg_applies'], 'err %.3g -> %.3g' % (e[0], e[-1]), 'max err/bound %.3g' % (e / o['bound']).max(), 'slope', round(np.polyfit(np.log(t[h] + o['t0']), np.log(e[h]), 1)[0], 3) if h.sum() > 2 else None)
