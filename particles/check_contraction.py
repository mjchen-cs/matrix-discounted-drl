"""Largest observed one-step ratio D^2(G#mu, G#nu) / D^2(mu, nu) over random pairs of empirical laws (beta = 1)."""
import json, numpy as np
from metrics import powers
def dist2(X, Y):
    d = lambda A, B: np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)).mean(); return 2 * d(X, Y) - d(X, X) - d(Y, Y)
def D2(X, Y, pw): return sum(c * dist2(X @ P.T, Y @ P.T) for c, P in pw)
rng = np.random.default_rng(0); out = []
for name, G, kappa in (('diag(.95,.05)', np.diag([.95, .05]), .975), ('[[.9,2],[0,.9]]', np.array([[.9, 2.], [0, .9]]), .95), ('.8I+.8N, d=5', .8 * np.eye(5) + .8 * np.diag(np.ones(4), 1), .95)):
    pw = powers(G, kappa, 1e-12, 1500); one = [(1., np.eye(len(G)))]; a, e = [], []
    for t in range(150):
        d = len(G); s = 10 ** rng.uniform(-1.5, 1.5, d); c = s * rng.normal(size=(12, d)); X = c + rng.normal(size=(12, d)) * s * .3
        Y = (c if t % 2 else s * rng.normal(size=(12, d))) + 10 ** rng.uniform(-1.5, .5) * rng.normal(size=(1 if t % 3 else 12, d))
        a.append(D2(X @ G.T, Y @ G.T, pw) / D2(X, Y, pw)); e.append(dist2(X @ G.T, Y @ G.T) / dist2(X, Y))
    out.append(dict(gamma=name, norm=float(np.linalg.norm(G, 2)), kappa=kappa, adapted=max(a), energy=max(e))); print(out[-1])
json.dump(out, open('contraction.json', 'w'), indent=1)
