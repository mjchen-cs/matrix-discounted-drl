"""Is r(Gamma) = 1 the point where projected Bellman steps start to expand? (d = 2, beta = 1)

Over all one-parameter linear classes {delta_0 + theta h}, h a zero-mass signed measure on a fixed set of atoms, the
largest factor of one projected Bellman step is the top eigenvalue of a symmetric generalised eigenvalue problem.
It is a lower bound on the supremum over all classes, and it uses only distances between atoms, not the formula for r.
Usage: python threshold.py  (writes threshold.json, about a minute on 4 cores)"""
import json, os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np
from scipy.linalg import eigh
from metrics import spectral_radius


def atoms(n1, n2, hi1, hi2):
    a = np.geomspace(1, hi1, n1); b = np.geomspace(1, hi2, n2)
    a = np.r_[-a[::-1], 0, a]; b = np.r_[-b[::-1], 0, b]
    return np.stack(np.meshgrid(a, b, indexing='ij'), -1).reshape(-1, 2)


def gram(x, y):
    """Inner products of delta_x - delta_0 and delta_y - delta_0 in the Hilbert space of the energy distance."""
    return np.linalg.norm(x, axis=1)[:, None] + np.linalg.norm(y, axis=1)[None] - np.sqrt(((x[:, None] - y[None]) ** 2).sum(-1))


def top(A, C):
    """Top eigenvalue of the pencil (sym C, A) after scaling A to unit diagonal."""
    s = 1 / np.sqrt(np.diag(A)); A = A * s[:, None] * s + 1e-10 * np.eye(len(A)); C = C * s[:, None] * s   # the ridge only lowers the value
    return float(eigh((C + C.T) / 2, A, eigvals_only=True, subset_by_index=[len(A) - 1] * 2)[0])


def factor(G, x):
    """max <h, Gamma_# h> / <h, h> over signed measures h on the atoms x and the origin, energy distance."""
    x = x[np.linalg.norm(x, axis=1) > 0]; return top(gram(x, x), gram(x, x @ G.T))


def factor_even(g, n1, n2, kappa=None, J=0):
    """The same for Gamma = diag(g) and h symmetric under both reflections, which allows finer grids.
    One symmetrised atom per point of the closed quadrant. Adapted metric with powers 0..J if kappa is given."""
    q = np.stack(np.meshgrid(np.r_[0, np.geomspace(1, 10, n1)], np.r_[0, np.geomspace(1, 1000, n2)], indexing='ij'), -1).reshape(-1, 2)[1:]
    g = np.asarray(g); A = C = 0.
    for j in range(J + 1):
        w = .25 if kappa is None else .25 * kappa ** -j; y = q * g ** j
        for f in ((1, 1), (1, -1), (-1, 1), (-1, -1)): A = A + w * gram(y, y * f); C = C + w * gram(y, y * g * f)
    return len(q), top(A, C)


def r(G): return float((spectral_radius(G) ** 3 / abs(np.linalg.det(G))) ** .5)


def lyap(G, eps=.004):
    """Coordinates with ||P G P^-1|| <= (1 + eps) rho(G)."""
    q = (1 + eps) * spectral_radius(G); M = np.eye(2); T = np.eye(2)
    for _ in range(4000):
        T = T @ G / q; M = M + T.T @ T
    return np.linalg.cholesky(M).T


GRIDS = {'small': (5, 15), 'medium': (10, 40), 'large': (20, 120)}


def sweep(a):
    g1, g2, name = a; n, f = factor_even((g1, g2), *GRIDS[name])
    out = dict(g1=g1, g2=g2, grid=name, atoms=n, r=r(np.diag([g1, g2])), energy=f)
    if name == 'medium':
        kappa = (1 + g1) / 2; J = int(np.ceil(np.log(1e-6) / np.log(g1 / kappa)))
        out.update(kappa=kappa, adapted=factor_even((g1, g2), *GRIDS[name], kappa, J)[1])
    return out


def rand(seed):
    g = np.random.default_rng(seed); l1 = g.uniform(.6, .97); l2 = l1 * g.uniform(.3, 1) * g.choice([-1, 1])
    G = np.array([[l1, g.uniform(-3, 3)], [0, l2]])        # a rotation would not change any distance
    P = lyap(G); H = P @ G @ np.linalg.inv(P)
    w, V = np.linalg.eigh(H.T @ H); R = V[:, ::-1]      # first axis: least contracted direction
    x = atoms(9, 36, 10., 1000.) @ R.T
    return dict(seed=seed, G=G.tolist(), r=r(G), norm=float((np.linalg.norm(H, 2) ** 3 / abs(np.linalg.det(H))) ** .5), energy=factor(H, x))


if __name__ == '__main__':
    with Pool() as p:
        S = p.map(sweep, [(.9, g2, n) for n in GRIDS for g2 in np.round(np.arange(.3, .901, .05), 3).tolist()], 1)
        R = p.map(rand, range(100), 1)
    json.dump(dict(sweep=S, random=R), open('threshold.json', 'w'))
    for s in S: print({k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()})
    for s in sorted(R, key=lambda s: s['r'])[::4]: print({k: round(s[k], 3) for k in ('r', 'norm', 'energy')})
    print('false alarms / misses at 1:', sum(s['energy'] > 1 >= s['r'] for s in R), sum(s['energy'] <= 1 < s['r'] for s in R), 'of', len(R), 'r>1:', sum(s['r'] > 1 for s in R))
