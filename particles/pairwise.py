"""Adapted-metric gradient at the cost of the energy distance: every particle pair samples its own power of Gamma.
Row n uses a randomly shifted systematic sample of powers over the columns, shared by the target and self terms, so the
estimate is unbiased and stratified. Cost O(N^2 d + J N d^2) per state."""
import os; os.environ.setdefault('XLA_FLAGS', '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
import sys, json, time
import numpy as np, jax, jax.numpy as jnp
from metrics import powers

def prepare(G, kappa):
    pw = powers(G, kappa); W = np.stack([P for _, P in pw]); c = np.array([w for w, _ in pw])
    q = c * np.array([np.linalg.norm(P, 2) for P in W]); q /= q.sum()
    return jnp.array(W, jnp.float32), jnp.array(c / q, jnp.float32), jnp.array(np.cumsum(q), jnp.float32), jnp.array(c, jnp.float32)

unit = lambda x: x / jnp.sqrt((x ** 2).sum(-1, keepdims=True) + 1e-18)

def energy_grad(Z, Y):
    """Z, Y: (N, d) for one state."""
    return 2 * (unit(Z[:, None] - Y[None]).mean(1) - unit(Z[:, None] - Z[None]).mean(1)) / len(Z)

def full_grad(Z, Y, prep):
    W, _, _, c = prep
    return jnp.einsum('j,jna,jab->nb', c, jax.vmap(lambda M: energy_grad(Z @ M.T, Y @ M.T))(W), W)

def pair_grad(Z, Y, prep, key):
    W, iq, cq, _ = prep; N, d = Z.shape; k1, k2 = jax.random.split(key)
    u = (jnp.arange(N)[None] + jax.random.uniform(k1, (N, 1))) / N
    u = jax.vmap(jax.random.permutation)(jax.random.split(k2, N), u)                 # stratified over columns, per row
    j = jnp.minimum(jnp.searchsorted(cq, u), len(cq) - 1)                              # (N, N)
    ZW, YW = jnp.einsum('jab,nb->jna', W, Z), jnp.einsum('jab,nb->jna', W, Y)
    n, k = jnp.arange(N)[:, None], jnp.arange(N)[None]; A = ZW[j, n]
    g = (unit(A - YW[j, k]) - unit(A - ZW[j, k])) * iq[j][..., None]
    acc = jnp.zeros((len(cq), N, d), Z.dtype).at[j, n].add(g)
    return 2 * jnp.einsum('jna,jab->nb', acc, W) / N / N

if __name__ == '__main__':
    d = 5; G = .8 * np.eye(d) + .8 * np.diag(np.ones(d - 1), 1); prep = prepare(G, .99); rng = np.random.default_rng(0)
    Z = jnp.array(rng.normal(size=(32, d)), jnp.float32); Y = jnp.array(rng.normal(size=(32, d)) + 1, jnp.float32)
    f = full_grad(Z, Y, prep); K = jax.random.split(jax.random.PRNGKey(0), 20000)
    S = jax.jit(lambda K: jax.lax.map(lambda k: pair_grad(Z, Y, prep, k), K, batch_size=100))(K)
    print('J', len(prep[0]), 'bias max z', float(abs((S.mean(0) - f) / (S.std(0) / len(K) ** .5)).max()), 'over', f.size, 'entries; rel. noise', float(jnp.sqrt(((S - f) ** 2).sum((1, 2)).mean() / (f ** 2).sum())))
    from metrics import adapted_grad_sampled; pw = powers(G, .99); r = np.random.default_rng(1)
    for m in (4, 16):
        s = np.stack([adapted_grad_sampled(np.array(Z)[None], np.array(Y)[None], pw, r, m)[0] for _ in range(1000)]); print('m', m, 'rel. noise', np.sqrt(((s - np.array(f)) ** 2).sum((1, 2)).mean() / (np.array(f) ** 2).sum()))
    for N in (32, 128, 500):
        Z = jnp.array(rng.normal(size=(9, N, d)), jnp.float32); Y = Z + 1; o = []
        for h in (jax.vmap(energy_grad), jax.vmap(lambda a, b: full_grad(a, b, prep)), jax.vmap(lambda a, b: pair_grad(a, b, prep, jax.random.PRNGKey(0)))):
            h = jax.jit(h); h(Z, Y).block_until_ready(); t = time.time(); [h(Z, Y).block_until_ready() for _ in range(3)]; o.append((time.time() - t) / 3 * 1e3)
        print('N', N, 'ms energy %.1f full %.1f pair %.1f' % tuple(o), flush=True)
