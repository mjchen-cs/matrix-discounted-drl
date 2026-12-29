"""Linear TD along one trajectory under the adapted metric (Theorem 6.4(iv)): the problems of linear_rate.py with Markov sampling.
Usage: python linear_markov.py (writes linear_markov.json)."""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import json, numpy as np
from multiprocessing import Pool
from metrics import powers
from linear_td import problem, kern, kappa_opt

T, SEEDS = int(os.environ.get("T", 4 * 10 ** 6)), 20; MARKS = np.unique(np.geomspace(100, T, 16).astype(int))

def run(job):
    c, pseed = job; G = np.array([[.9, c], [0, .9]]); k = kappa_opt(G); pw = powers(G, k, 1e-8, 1500); rng = np.random.default_rng(pseed)
    P, d, X, V = problem(rng, G); n, m = len(d), V.shape[2]; R = rng.uniform(-1, 1, (n, 2)); Z0 = np.zeros((1, 2)); q = 1 - k ** .5
    K = kern(X, X, pw); g = np.einsum('sam,ab,sbn->smn', V, K, V); V = V / np.linalg.eigvalsh(g)[:, -1].max() ** .5; g = np.einsum('sam,ab,sbn->smn', V, K, V)
    C = np.stack([np.einsum('am,ab,tbn->tmn', V[s], kern(X, R[s] + X @ G.T, pw), V) for s in range(n)])
    b = np.stack([V[s].T @ (kern(X, R[s][None], pw) - kern(X, Z0, pw))[:, 0] for s in range(n)])
    H = np.einsum('s,smn->mn', d, g); A = H - np.einsum('s,st,stmn->mn', d, P, C); th = np.linalg.solve(A, d @ b); w = np.linalg.eigvalsh(H)[0]; nu = w * q; t0 = 16 / (w * q * q)
    B2 = 0.                                                                             # sup over transitions of |delta(theta_hat)|^2
    for s in range(n):
        for t in range(n):
            x = np.concatenate([R[s] + X @ G.T, R[s][None], X, Z0]); u = np.concatenate([V[t] @ th, [1.], -V[s] @ th, [-1.]]); B2 = max(B2, float(u @ kern(x, x, pw) @ u))
    tau, Q = 1, P.copy()                                                                # total variation distance to d at most 1 / (17 T)
    while abs(Q - d).sum(1).max() / 2 > 1 / (17 * T): Q = Q @ P; tau += 1
    x0 = float(th @ th); a = 1 / (17 * (tau * T) ** .5); g2 = np.random.default_rng(2 * 10 ** 6 + pseed); cp = P.cumsum(1); cp[:, -1] = 1
    x = np.zeros((SEEDS, m)); xa = np.zeros_like(x); avg = np.zeros_like(x); err = np.zeros((SEEDS, len(MARKS))); s = g2.choice(n, SEEDS, p=d)
    for i in range(T):
        t = (g2.random(SEEDS)[:, None] > cp[s]).sum(1); D = C[s, t] - g[s]; f = lambda y: b[s] + np.einsum('amn,an->am', D, y)
        x = x + 2 / (nu * (i + t0)) * f(x); avg += xa / T; xa = xa + a * f(xa); s = t
        for j in np.flatnonzero(MARKS == i + 1): err[:, j] = ((x - th) ** 2).sum(1)
    e = avg - th
    return dict(c=c, problem=pseed, tau=tau, second_eig=float(np.sort(abs(np.linalg.eigvals(P)))[-2]), t0=float(t0), t0_theorem=1088 * tau / nu ** 2, B2=B2, x0=x0, T=MARKS.tolist(), err=err.mean(0).tolist(),
                avg=float(np.einsum('am,mn,an->a', e, H, e).mean()), avg_start=float(th @ H @ th), avg_bound=34 * (x0 + B2) / q * (tau / T) ** .5)

if __name__ == '__main__':
    with Pool(4) as p: out = p.map(run, [(c, s) for c in (0., 2.) for s in range(4)], 1)
    json.dump(out, open('linear_markov.json', 'w'))
    for o in out: print({k: float('%.4g' % o[k]) for k in ('c', 'problem', 'tau', 'second_eig', 't0', 't0_theorem', 'B2', 'x0', 'avg', 'avg_start', 'avg_bound')}, 'err %.3g -> %.3g' % (o['err'][0], o['err'][-1]))
