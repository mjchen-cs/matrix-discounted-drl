"""One policy evaluation problem on which linear TD with the energy distance is unstable in every coordinate system tried (d = 2, beta = 1).

Chain with one state per reference matrix Q_i (chosen greedily among 33 candidates), zero reward, features only for the own state: eta(s) = delta_0 + theta_s h_s.
The chain stays in its state with probability 1 - EPS and otherwise jumps to a uniform state, so it is ergodic with uniform law.
h_i is the signed measure on fixed atoms with the largest factor <h, Gamma_# h> / <h, h> in coordinates Q_i.
Then the spectral radius of the projected Bellman operator is computed under D_{0,P} for many other P, and under the adapted metric.
Usage: python one_problem.py  (writes one_problem.json, a few minutes on 4 cores)"""
import json, os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from multiprocessing import Pool
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from threshold import r

G = np.diag([.95, .3]); KAPPA, EPS, K = .975, .01, 100.; J = int(np.ceil(np.log(1e-4) / np.log(.95 / KAPPA)))


def gram(x, y):
    """Inner products of delta_x - delta_0 and delta_y - delta_0 in the Hilbert space of the energy distance."""
    return np.linalg.norm(x, axis=1)[:, None] + np.linalg.norm(y, axis=1)[None] - cdist(x, y)


def coords(c, a):
    """Symmetric P with condition number c. Every invertible P gives the same distance as one of these, up to a constant."""
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); return R @ np.diag([c ** .5, c ** -.5]) @ R.T


def atoms(P):
    """Grid aligned with the singular vectors of the discount in coordinates P, mapped back to the original coordinates."""
    H = P @ G @ np.linalg.inv(P); w, V = np.linalg.eigh(H.T @ H); a = np.geomspace(1, 10, 6); b = np.geomspace(1, 1000, 22)
    a, b = np.r_[-a[::-1], 0, a], np.r_[-b[::-1], 0, b]; x = np.stack(np.meshgrid(a, b, indexing='ij'), -1).reshape(-1, 2)
    x = x[abs(x).sum(1) > 0]; return x @ V[:, ::-1].T @ np.linalg.inv(P).T


def worst(P):
    x = atoms(P); A = gram(x @ P.T, x @ P.T); C = gram(x @ P.T, x @ G.T @ P.T); s = 1 / np.sqrt(np.diag(A)); A = A * s[:, None] * s + 1e-10 * np.eye(len(A)); C = C * s[:, None] * s
    w, v = eigh((C + C.T) / 2, A, subset_by_index=[len(A) - 1] * 2); return x, s * v[:, 0], float(w[0])


def radius(job):
    """Spectral radius of the projected operator, and largest real part of the mean TD matrix with uniform state law."""
    P, H, adapted = job; n = len(H); N = np.zeros(n); M = np.zeros((n, n)); T = (1 - EPS) * np.eye(n) + EPS / n
    for j in range(J + 1 if adapted else 1):
        g = P @ np.linalg.matrix_power(G, j)
        for i, (x, v) in enumerate(H):
            N[i] += KAPPA ** -j * v @ gram(x @ g.T, x @ g.T) @ v
            for k, (y, u) in enumerate(H): M[i, k] += KAPPA ** -j * v @ gram(x @ g.T, y @ (g @ G).T) @ u
    e = np.linalg.eigvals(M * T / N[:, None]); return float(max(abs(e))), float(max(e.real))


def diagonal(job):
    """Factor <h_i, Gamma_# h_i> / <h_i, h_i> of every candidate state under D_{0,P}."""
    P, H = job; g = P @ G; return [float(v @ gram(x @ P.T, x @ g.T) @ v / (v @ gram(x @ P.T, x @ P.T) @ v)) for x, v in H]


if __name__ == '__main__':
    cand = [(c, a) for c in np.geomspace(1, K, 5) for a in (np.linspace(0, np.pi, 8, endpoint=False) if c > 1 else [0.])]
    rng = np.random.default_rng(0); test = [(float(K ** u), float(a)) for u, a in rng.uniform([0, 0], [1, np.pi], (200, 2))]
    cover = [(float(c), float(a)) for c in np.geomspace(1, K, 9) for a in np.linspace(0, np.pi, 16, endpoint=False)]   # used to choose the states
    with Pool(4) as p:
        H = p.map(worst, [coords(*q) for q in cand]); print('r %.3f, %d candidates, factors %.3f to %.3f' % (r(G), len(cand), min(h[2] for h in H), max(h[2] for h in H)), flush=True)
        H = [h[:2] for h in H]; F = np.array(p.map(diagonal, [(coords(*q), H) for q in cover], 4)); S = []
        while len(S) < len(H) and (not S or F[:, S].max(1).min() < 1.05):                 # greedy: raise the smallest factor over the cover
            S.append(max((i for i in range(len(H)) if i not in S), key=lambda i: np.minimum(F[:, S + [i]].max(1), 1.05).sum()))
        print('states', len(S), [cand[i] for i in S], 'smallest factor over the cover %.3f' % F[:, S].max(1).min(), flush=True)
        H = [H[i] for i in S]; E = p.map(radius, [(coords(*q), H, False) for q in test], 4); A = p.map(radius, [(coords(*q), H, True) for q in test[:20]], 1)
    print('energy: radius min %.3f max %.3f, real part min %.3f' % (min(e[0] for e in E), max(e[0] for e in E), min(e[1] for e in E)), ' adapted: max %.3f' % max(a[0] for a in A), 'bound %.3f' % KAPPA ** .5)
    json.dump(dict(gamma=np.diag(G).tolist(), r=r(G), kappa=KAPPA, eps=EPS, K=K, states=len(S), test=test, energy=E, adapted=A), open('one_problem.json', 'w'))
