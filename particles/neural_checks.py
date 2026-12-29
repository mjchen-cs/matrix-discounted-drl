"""Two variations of neural_problem.py. reward: a reward on the unit circle, so that the true law is not a point mass; the error is the distance of phi to
the fixed point of the projected operator. learned: the signed measures are trained too, starting from the four fixed ones.
Usage: python neural_checks.py reward|learned  (writes neural_checks_<name>.json)"""
import sys
from neural_problem import *
from scipy.linalg import block_diag

T = np.array([[.5 * (i == j) + .25 * ((i - j) % N in (1, N - 1)) for j in range(N)] for i in range(N)])


def fixed_point(A, C, b):
    m = len(A); M = np.kron(np.eye(N), A) - np.einsum('st,sij->sitj', T, C).reshape(N * m, N * m); return np.linalg.solve(M, b.reshape(-1)).reshape(N, m)


def learned(job):
    import jax, jax.numpy as jnp, optax
    name, P, H, adapted, lr, steps = job; m = len(H); X = np.concatenate([x for x, _ in H]); n = len(X); V = np.zeros((n, m)); V[np.arange(n), np.concatenate([np.full(len(x), i) for i, (x, _) in enumerate(H)])] = np.concatenate([v for _, v in H])
    A = np.zeros((n, n)); C = np.zeros((n, n))
    for j in range(J + 1 if adapted else 1): g = P @ np.linalg.matrix_power(G, j); Y = X @ g.T; A += KAPPA ** -j * gram(Y, Y); C += KAPPA ** -j * gram(Y, X @ G.T @ g.T)
    z = np.trace(V.T @ A @ V) / m; c = np.sqrt((V ** 2).sum(0).mean() / n); A, C = (jnp.array(q / z, jnp.float32) for q in (A, C)); V0 = jnp.array(V, jnp.float32)
    t = 2 * np.pi * np.arange(N) / N; S = jnp.array(np.stack([np.cos(t), np.sin(t)], 1), jnp.float32); k = jax.random.split(jax.random.PRNGKey(0), 5); W = 128
    p = dict(a=jax.random.normal(k[0], (2, W)), b=jax.random.normal(k[1], (W, W)) * (2 / W) ** .5, c=jax.random.normal(k[2], (W, m)) * .1 / W ** .5, d=jnp.zeros(W), e=jnp.zeros(W), f=jnp.zeros(m), u=jnp.zeros((n, m)))
    net = lambda p, x: (jax.nn.relu(jax.nn.relu(x @ p['a'] + p['d']) @ p['b'] + p['e']) @ p['c'] + p['f']) @ (V0 + c * p['u']).T
    o = optax.adam(lr); st = o.init(p); s = jax.random.randint(k[3], (32,), 0, N)

    @jax.jit
    def step(p, st, s, q):
        u = jax.random.uniform(q, (32,)); s2 = (s + jnp.where(u < .25, 1, jnp.where(u < .5, -1, 0))) % N; y = net(p, S[s2]); f, back = jax.vjp(lambda p: net(p, S[s]), p)
        up, st = o.update(back((f @ A - y @ C.T) / 32)[0], st); return optax.apply_updates(p, up), st, s2
    norm = jax.jit(lambda p: jnp.sqrt(jnp.einsum('si,ij,sj->', net(p, S), A, net(p, S)) / N)); L = [float(norm(p))]
    for i, q in enumerate(jax.random.split(k[4], steps)):
        p, st, s = step(p, st, s, q)
        if (i + 1) % (steps // 20) == 0: L.append(float(norm(p)))
    return dict(coords=name, method='adapted' if adapted else 'energy', lr=lr, norm=L)


if __name__ == '__main__':
    B = np.diag(1 / np.linalg.solve(np.eye(2) - G, np.ones(2))); test = [coords(*q) for q in json.load(open('one_problem.json'))['test']]; PS = dict(original=np.eye(2), balanced=B, random0=test[0], random1=test[1]); H = dictionary()
    with mp.get_context('spawn').Pool(4) as p:
        if sys.argv[1] == 'learned':
            jobs = [(n, P, H, a, lr, 3000) for a in (False, True) for n, P in PS.items() for lr in (1e-3, 1e-4)]; out = p.map(learned, jobs, 1)
            for r in out: print(r['method'], r['coords'], r['lr'], 'norm', np.array2string(np.array(r['norm'])[[0, 1, 5, 10, 20]], precision=3), flush=True)
        else:
            keys = [('energy', n) for n in PS] + [('adapted', n) for n in ('original', 'balanced')]; M = p.map(matrices, [(PS[n], H, me == 'adapted', 1.) for me, n in keys], 1); F = [fixed_point(*q) for q in M]
            jobs = [(k, o, lr, s) for k in range(len(keys)) for o in RATES for lr in RATES[o] for s in range(2)]; res = p.map(train, [(*M[k], o, lr, s) for k, o, lr, s in jobs], 2); out = []
            for (k, o, lr, s), f in zip(jobs, res): e = np.sqrt(((f - F[k]) ** 2).mean((1, 2))); out.append(dict(method=keys[k][0], coords=keys[k][1], opt=o, lr=lr, seed=s, err=e.tolist())); print(*keys[k], o, lr, s, 'error %.3g -> %.3g' % (e[0], e[-1]), flush=True)
    json.dump(out, open('neural_checks_%s.json' % sys.argv[1], 'w'))
