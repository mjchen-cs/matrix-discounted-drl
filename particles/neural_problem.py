"""A problem with r(Gamma) > 1 on which a neural critic diverges under the energy distance in every coordinate system tried (d = 2, beta = 1).

Ring of 16 states, lazy random walk, Gamma = diag(.95, .3). The critic is eta(s) = delta_0 + sum_i phi_i(s) h_i, where phi is a two-layer MLP of the
position and h_1..h_4 are fixed signed measures, the worst ones of one_problem.py for four diagonal reference matrices. All network weights are trained by
semi-gradient TD on transitions sampled from 32 parallel trajectories. With zero reward the true law is delta_0, which the critic represents with phi = 0.
Usage: python neural_problem.py  (writes neural_problem.json)"""
import json, os, sys
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
import multiprocessing as mp
import numpy as np
from one_problem import G, KAPPA, J, K, coords, gram, worst

REF = [(10., np.pi / 2), (10. ** 1.5, np.pi / 2), (10. ** .5, 0.), (10., 0.)]; N = 16; STEPS = int(os.environ.get('STEPS', 10000)); LOG = 40
RATES = dict(adam=(1e-2, 1e-3, 1e-4), sgd=(.1, .01, .001))
REWARD = np.stack([np.sin(2 * np.pi * np.arange(N) / N), np.cos(2 * np.pi * np.arange(N) / N)], 1)


def dictionary():
    H = [worst(coords(*q))[:2] for q in REF]
    return [(x, v / np.sqrt(v @ gram(x, x) @ v)) for x, v in H]                       # unit norm in the original coordinates


def matrices(job):
    """A = <h_i, h_k>, C[s] = <h_i, law of r(s) + Gamma h_k>, b[s] = <h_i, delta_r(s) - delta_0> in coordinates P."""
    P, H, adapted, reward = job; m = len(H); R = REWARD * reward; ns = N if reward else 1; A = np.zeros((m, m)); C = np.zeros((ns, m, m)); b = np.zeros((ns, m)); w = np.concatenate([np.full(len(x), i) for i, (x, _) in enumerate(H)])
    X = np.concatenate([x for x, _ in H]); V = np.zeros((len(X), m)); V[np.arange(len(X)), w] = np.concatenate([v for _, v in H])
    for j in range(J + 1 if adapted else 1):
        g = P @ np.linalg.matrix_power(G, j); c = KAPPA ** -j; Y = X @ g.T; A += c * V.T @ gram(Y, Y) @ V
        for s in range(ns):
            C[s] += c * V.T @ gram(Y, (X @ G.T + R[s]) @ g.T) @ V
            e = c * V.T @ gram(Y, R[s][None] @ g.T); b[s] += e[:, 0]; C[s] -= e * V.sum(0)           # the h_i have their remaining mass at 0, which moves to r(s)
    return A, np.broadcast_to(C, (N, m, m)), np.broadcast_to(b, (N, m))


def train(job):
    import jax, jax.numpy as jnp, optax
    A, C, b, opt, lr, seed = job; z = np.trace(A) / len(A); A, C, b = (jnp.array(q / z, jnp.float32) for q in (A, C, b)); m = len(A)
    t = 2 * np.pi * np.arange(N) / N; X = jnp.array(np.stack([np.cos(t), np.sin(t)], 1), jnp.float32); k = jax.random.split(jax.random.PRNGKey(seed), 5); W = 128
    p = dict(a=jax.random.normal(k[0], (2, W)), b=jax.random.normal(k[1], (W, W)) * (2 / W) ** .5, c=jax.random.normal(k[2], (W, m)) * .1 / W ** .5, d=jnp.zeros(W), e=jnp.zeros(W), f=jnp.zeros(m))
    net = lambda p, x: jax.nn.relu(jax.nn.relu(x @ p['a'] + p['d']) @ p['b'] + p['e']) @ p['c'] + p['f']
    o = optax.adam(lr) if opt == 'adam' else optax.sgd(lr); s0 = jax.random.randint(k[3], (32,), 0, N)

    def step(c, q):
        p, st, s = c; u = jax.random.uniform(q, (32,)); s2 = (s + jnp.where(u < .25, 1, jnp.where(u < .5, -1, 0))) % N; y = net(p, X[s2])
        f, back = jax.vjp(lambda p: net(p, X[s]), p); g = f @ A - jnp.einsum('sij,sj->si', C[s], y) - b[s]; up, st = o.update(back(g / 32)[0], st); return (optax.apply_updates(p, up), st, s2), None

    def chunk(c, q): c, _ = jax.lax.scan(step, c, jax.random.split(q, STEPS // LOG)); return c, net(c[0], X)
    F = jax.jit(lambda c, q: jax.lax.scan(chunk, c, q))((p, o.init(p), s0), jax.random.split(k[4], LOG))[1]; return np.concatenate([np.array(net(p, X))[None], np.array(F, float)])


def growth(A, C):
    """Largest real part of an eigenvalue of the projected Bellman operator (above one means that the mean linear TD update is unstable)."""
    return float(np.linalg.eigvals(np.linalg.solve(A, C[0])).real.max()), float(np.linalg.eigvals(C[0] - A).real.max() / np.trace(A) * len(A))


if __name__ == '__main__':
    old = json.load(open('one_problem.json')); test = [coords(*q) for q in old['test']]; B = np.diag(1 / np.linalg.solve(np.eye(2) - G, np.ones(2)))
    names = ['original', 'balanced'] + ['random%d' % i for i in range(20)]; PS = [np.eye(2), B] + test[:20]
    with mp.get_context('spawn').Pool(4) as p:
        H = dictionary(); M = p.map(matrices, [(P, H, False, 0.) for P in PS + test[20:]], 4); g = np.array([growth(*q[:2]) for q in M]); print('energy: smallest real part %.3f, smallest growth rate %.4f over %d coordinate systems' % (*g.min(0), len(g)), flush=True)
        MA = p.map(matrices, [(P, H, True, 0.) for P in PS], 1); ga = np.array([growth(*q[:2]) for q in MA]); print('adapted: largest real part %.3f, growth %.4f' % tuple(ga.max(0)), flush=True)
        jobs = [(me, n, o, lr, s, q) for me, L in (('energy', M[:22]), ('adapted', MA)) for n, q in zip(names, L) for o in RATES for lr in RATES[o] for s in range(3)]
        out = p.map(train, [(*q, o, lr, s) for me, n, o, lr, s, q in jobs], 4)
    rows = [dict(method=j[0], coords=j[1], opt=j[2], lr=j[3], seed=j[4], rms=[float(v) for v in np.sqrt((F ** 2).mean((1, 2)))]) for j, F in zip(jobs, out)]
    json.dump(dict(gamma=np.diag(G).tolist(), ref=REF, real_part=g[:, 0].tolist(), rate=g[:, 1].tolist(), real_part_adapted=ga[:, 0].tolist(), steps=STEPS, rows=rows), open('neural_problem.json', 'w'))
    for me in ('energy', 'adapted'):
        for o in RATES:
            for lr in RATES[o]:
                r = np.array([(x['rms'][-1] if np.isfinite(x['rms'][-1]) else 1e30) / x['rms'][0] for x in rows if (x['method'], x['opt'], x['lr']) == (me, o, lr)]); print(me, o, lr, 'final/initial rms: min %.3g median %.3g max %.3g' % (r.min(), np.median(r), r.max()), 'n', len(r))
