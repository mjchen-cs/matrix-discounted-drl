"""Linear critics on the MO-Gymnasium tasks: is the projected Bellman operator stable?

The critic is eta(s) = nu_0 + sum_ik theta_ik phi_i(s) (delta_{x_k} - delta_{x_0}) with random Fourier features phi and atoms x_k drawn from Monte Carlo
returns. For given features and atoms the operator is a matrix, computed from T consecutive on-policy transitions without any training or tuning.
Episodes that are cut without a terminal state continue in the first state of the next episode. Then the next states follow exactly the same empirical
law as the states, as the theory requires, and the adapted metric must give a norm of at most sqrt(KAPPA), which checks the numerics.
M features, K atoms, DRAWS random draws per problem, the same draws for all losses and coordinates.
Usage: python linear_bench.py (writes linear_bench.jsonl)."""
import os; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import json, sys, time, multiprocessing as mp, numpy as np
from bench import load, scale, TASKS, GAMMAS, COORDS, KAPPA
M, K, T, DRAWS, DRAWS_ADAPTED = 32, 32, 4000, 50, 5
HERE = os.path.dirname(os.path.abspath(__file__))

def kernel(x, y, pw):
    """<delta_x - delta_{x_0}, delta_y - .> up to terms that vanish for zero mass: minus the weighted sum of distances. x (K, d), y (..., K, d)."""
    out = 0.
    for w, W in pw:
        a, b = x @ W.T, y @ W.T; out = out - w * np.sqrt(np.maximum((a ** 2).sum(-1)[:, None] + (b ** 2).sum(-1)[..., None, :] - 2 * np.einsum('kd,...ld->...kl', a, b), 0))
    return out

def draw(D, seed):
    g = np.random.default_rng(seed); d = D['s'].shape[1]; W = g.normal(size=(M - 1, d)) / d ** .5; c = g.uniform(0, 2 * np.pi, M - 1)
    phi = lambda s: np.concatenate([np.ones((len(s), 1)), 2 ** .5 * np.cos(s @ W.T + c)], 1); Z = D['Z'].reshape(-1, D['Z'].shape[-1]); return phi, Z[g.choice(len(Z), K, replace=False)]

def run(job):
    task, gname, coords, loss, seeds = job; D = load(task, gname); G = D['G']; P = np.diag(1 / scale(D, coords)); out = []
    if loss == 'energy': pw = [(1., P)]
    else:                                                                                 # adapted metric in coordinates P: powers of P G P^-1 after P
        pw, W, tot, w = [], P, 0., 1.
        while True:
            n = w * np.linalg.norm(W @ np.linalg.inv(P), 2); tot += n; pw.append((w, W)); W = W @ G; w /= KAPPA
            if len(pw) > 3 and n < 1e-3 * tot: break
    B = np.concatenate([-np.ones((1, K - 1)), np.eye(K - 1)])                             # delta_{x_k} - delta_{x_0}
    s, r, live = D['s'][:T], D['r'][:T].astype(float), D['live'][:T]; s2 = np.roll(s, -1, 0); same = (abs(s2 - D['s2'][:T]).max(1) < 1e-6)   # next row: the successor, or a restart
    assert same[live > 0].mean() > .95
    for seed in seeds:
        phi, x = draw(D, seed); f, f2 = phi(s), phi(s2) * live[:, None]; A = np.kron(f.T @ f / T, B.T @ kernel(x, x, pw) @ B); C = 0.
        for i in range(0, T, 500):
            j = slice(i, i + 500); k = kernel(x, r[j, None] + x @ G.T, pw); C = C + np.einsum('ti,tj,tkl->ikjl', f[j], f2[j], np.einsum('ak,tab,bl->tkl', B, k, B, optimize=True), optimize=True) / T
        C = C.reshape(A.shape); q = 1 / np.sqrt(np.diag(A)); A, C = A * q[:, None] * q, C * q[:, None] * q; w, V = np.linalg.eigh(A); keep = w > 1e-10 * w[-1]; H = V[:, keep] / np.sqrt(w[keep])
        O = H.T @ C @ H; e = np.linalg.eigvals(O); out.append(dict(task=task, gamma=gname, coords=coords, loss=loss, seed=seed, radius=float(abs(e).max()), real=float(e.real.max()), norm=float(np.linalg.norm(O, 2)), numrange=float(np.linalg.eigvalsh((O + O.T) / 2)[-1]), rank=int(keep.sum()), powers=len(pw)))
    return out

if __name__ == '__main__':
    J = [(t, g, c, 'energy', range(i, i + 10)) for t in TASKS for g in GAMMAS for c in COORDS for i in range(0, DRAWS, 10)] + [(t, g, c, 'adapted', [i]) for t in TASKS for g in GAMMAS for c in COORDS for i in range(DRAWS_ADAPTED)]
    f = os.path.join(HERE, 'linear_bench.jsonl'); done = {(x['task'], x['gamma'], x['coords'], x['loss'], x['seed']) for x in map(json.loads, open(f))} if os.path.exists(f) else set()
    J = [j for j in J if (*j[:4], j[4][0]) not in done]
    with mp.get_context('spawn').Pool(4) as p:
        for R in p.imap_unordered(run, J, 1):
            with open(f, 'a') as h: h.writelines(json.dumps(x) + '\n' for x in R)
