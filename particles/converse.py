"""Check of Theorem 5.3 on random discrete laws. (i) A contracting metric that dominates the energy distance dominates the adapted metric.
(ii) A contracting energy distance equals the series over the powers of Gamma with base N. Usage: python converse.py (writes converse.json)."""
import json, numpy as np

def e2(X, a, Y, b):
    """Squared energy distance (beta = 1) of sum a_i delta_{X_i} and sum b_i delta_{Y_i}."""
    Z = np.concatenate([X, Y]); w = np.concatenate([a, -b]); return -w @ np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)) @ w

rng = np.random.default_rng(0); out = []
for _ in range(200):
    d = int(rng.integers(2, 5))
    while True:                                                                          # random non-normal Gamma whose energy distance contracts
        M = np.eye(d) + rng.uniform(0, .4) * rng.normal(size=(d, d)); G = M / np.linalg.norm(M, 2) * rng.uniform(.3, .95); k0 = np.linalg.norm(G, 2) ** (d + 1) / abs(np.linalg.det(G))
        if k0 < .98: break
    k = k0 + (1 - k0) * rng.uniform(.2, .8); X, Y = rng.normal(size=(2, 6, d)) * 10 ** rng.uniform(-1, 1, (2, 1, d)); a, b = rng.dirichlet(np.ones(6), 2)
    J = int(np.ceil(np.log(1e-10) / np.log(k0 / k))); D = []; Pj = np.eye(d)
    for j in range(J + 2): D.append(e2(X @ Pj.T, a, Y @ Pj.T, b)); Pj = G @ Pj
    D = np.array(D); N = D[:-1] - D[1:] / k; w = k ** -np.arange(J + 1.)
    out.append(dict(d=d, k0=k0, k=k, series=float((w * N).sum() / D[0]), base=float(N[0] / D[0]), lower=1 - k0 / k, minimal=float((w * D[:-1]).sum() * (1 - k0 / k) / D[0])))
json.dump(out, open('converse.json', 'w')); f = lambda key: [o[key] for o in out]
print('max |series/D^2 - 1| %.2e' % max(abs(s - 1) for s in f('series')), 'min (N/D^2 - lower) %.3g' % min(o['base'] - o['lower'] for o in out), 'max N/D^2 %.3f' % max(f('base')), 'max adapted/bound %.3f' % max(f('minimal')), 'k0 range %.2f-%.2f' % (min(f('k0')), max(f('k0'))))
