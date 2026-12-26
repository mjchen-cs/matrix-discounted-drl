"""On-policy projected distributional TD with linear (signed-measure) function approximation shared across states.
Compares the energy metric with the adapted metric: spectral radius of the projected Bellman operator, and sampled TD."""
import json, sys
import numpy as np
from multiprocessing import Pool
from metrics import spectral_radius, powers

def kappa_opt(G):
    """Minimise S(kappa)/(1-sqrt(kappa))^2 numerically, S = sum kappa^-j ||G^j||."""
    r = spectral_radius(G); n = np.array([np.linalg.norm(np.linalg.matrix_power(G, j), 2) for j in range(1500)])
    ks = r + (1 - r) * np.linspace(.03, .97, 95); f = [(n * k ** -np.arange(1500.)).sum() / (1 - k ** .5) ** 2 for k in ks]
    return ks[int(np.argmin(f))]

def kern(A, C, pw):
    return -sum(c * np.sqrt((((A @ M.T)[:, None] - (C @ M.T)[None]) ** 2).sum(-1)) for c, M in pw)

def problem(rng, G, nS=4, nA=5, m=6):
    """Random ergodic chain, random atoms, random m-dim subspace of zero-mass signed measures over (state, atom)."""
    P = rng.dirichlet(np.full(nS, .5), nS); d = np.full(nS, 1 / nS)
    for _ in range(3000): d = d @ P
    d /= d.sum(); X = rng.normal(size=(nA, 2)) * [10 ** rng.uniform(-1, 1), 1]
    V = rng.normal(size=(nS, nA, m)); V -= V.mean(1, keepdims=True)
    return P, d, X, V

def matrices(P, d, X, V, G, pw, R=None):
    """A = <V,V>_d, C = <V, T V>_d (homogeneous part; rewards shift atoms and do not enter C when R=0)."""
    K, KG = kern(X, X, pw), kern(X, X @ G.T, pw)
    A = np.einsum('s,sam,ab,sbn->mn', d, V, K, V, optimize=True)
    C = np.einsum('s,st,sam,ab,tbn->mn', d, P, V, KG, V, optimize=True)
    return A, C

def freq(job):
    c, seed, n = job; rng = np.random.default_rng(seed); G = np.array([[.9, c], [0, .9]]); k = kappa_opt(G)
    plain, ad = [(1., np.eye(2))], powers(G, k, 1e-8, 1500); e, a = [], []
    for _ in range(n):
        pb = problem(rng, G)
        for pw, o in ((plain, e), (ad, a)): A, C = matrices(*pb, G, pw); o.append(spectral_radius(np.linalg.solve(A, C)))
    return dict(c=c, kappa=float(k), bound=float(k ** .5), energy=e, adapted=a)

def sampled(c=2., T=60000, seeds=8):
    """Sampled TD on a problem where the energy metric is expansive; zero rewards, so the fixed point is the zero coefficient."""
    G = np.array([[.9, c], [0, .9]]); k = kappa_opt(G); rng = np.random.default_rng(0); best = None
    pws = dict(energy=[(1., np.eye(2))], adapted=powers(G, k, 1e-8, 1500))
    for _ in range(300):
        pb = problem(rng, G); A, C = matrices(*pb, G, pws['energy'])
        r = np.linalg.eigvals(np.linalg.solve(A, C)).real.max()
        if best is None or r > best[0]: best = (r, pb)
    P, d, X, V = best[1]; out = dict(real_part=float(best[0]))
    for nm, pw in pws.items():
        A, C = matrices(P, d, X, V, G, pw); K, KG = kern(X, X, pw), kern(X, X @ G.T, pw)
        L = np.linalg.cholesky(np.linalg.inv(A)); W = V @ L                      # orthonormal features in this metric
        a = np.einsum('sam,ab,sbn->smn', W, K, W); b = np.einsum('sam,ab,tbn->stmn', W, KG, W)
        tr = []
        for sd in range(seeds):
            g = np.random.default_rng(sd); th = np.linalg.solve(L, np.ones(V.shape[2])); n0 = np.sqrt(((V @ (L @ th)) ** 2).sum())
            S = g.choice(len(d), T, p=d); U = g.random(T); cp = P.cumsum(1); t_ = []
            for t in range(T):
                s = S[t]; s2 = min(int((U[t] > cp[s]).sum()), len(d) - 1)
                th = th + .02 * (b[s, s2] @ th - a[s] @ th)
                if t % 500 == 0:
                    t_.append(float(np.sqrt(((V @ (L @ th)) ** 2).sum()) / n0))
                    if t_[-1] > 1e8: break
            tr.append(t_)
        out[nm] = tr
    return out

if __name__ == '__main__':
    cs = [0., .5, 1., 2., 4., 8.]
    with Pool(4) as p: R = p.map(freq, [(c, s, 100) for c in cs for s in range(4)], chunksize=1)
    out = []
    for c in cs:
        r = [x for x in R if x['c'] == c]; e = np.concatenate([x['energy'] for x in r]); a = np.concatenate([x['adapted'] for x in r])
        out.append(dict(c=c, kappa=r[0]['kappa'], bound=r[0]['bound'], n=len(e), energy_frac_expansive=float((e > 1).mean()), energy_max=float(e.max()), adapted_frac_expansive=float((a > 1).mean()), adapted_max=float(a.max())))
        print(out[-1])
    s = sampled(); print('real part', s['real_part'], {k: [round(t[-1], 6) if t[-1] < 1e6 else '%.1e' % t[-1] for t in s[k]] for k in ('energy', 'adapted')}, [len(t) for t in s['energy']])
    json.dump(dict(freq=out, sampled=s), open('linear_td.json', 'w'))
