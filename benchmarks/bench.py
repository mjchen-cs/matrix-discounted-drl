"""Particle critics on MO-Gymnasium tasks with discounts for which no coordinates carry a guarantee (r(Gamma) > 1).
The network, its output scale and the optimiser are the same for all losses. Only the loss and the coordinates it is computed in change.
Usage: python bench.py [seconds]. Tunes on seeds 100-101, evaluates on seeds 0-4, appends to bench.jsonl and skips finished runs."""
import os; os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys, json, time, functools, collections; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'particles'))
import multiprocessing as mp, numpy as np, jax, jax.numpy as jnp, optax
from pairwise import prepare
from scale import grads, w2

GAMMA0 = float(os.environ.get('GAMMA0', .95)); KAPPA, N, STEPS, BATCH, WIDTH = .995, 32, 6000, 32, 128
TASKS, GAMMAS, LOSSES, COORDS = ('lunar', 'mountaincar', 'hopper', 'reacher', 'cheetah'), ('horizons', 'taylor'), ('energy', 'adapted'), ('original', 'balanced', 'standardized')
LRS = (1e-3, 3e-3, 1e-2); TUNE, EVAL = (100, 101), range(5)

def discount(name, d):
    """horizons: one discount per reward, effective horizons 1/(1-gamma) log-spaced from 33 to 2 steps.
    taylor: Taylor coefficients c_k = (1/k!) d^k Z / d gamma^k of the return of the summed reward, order 3, 2, 1, 0. They satisfy
    c_k = c_{k-1}' + gamma c_k' and give the return at nearby discounts."""
    if name == 'horizons': return np.diag(1 - 1 / np.geomspace(1 / .03, 2, d))
    return GAMMA0 * np.eye(4) + np.diag(np.ones(3), 1)
rewards = lambda name, r: r if name == 'horizons' else r.sum(-1, keepdims=True) * np.array([0, 0, 0, 1], np.float32)
def threshold(G): return (max(abs(np.linalg.eigvals(G))) ** (len(G) + 1) / abs(np.linalg.det(G))) ** .5

@functools.lru_cache(None)
def load(task, gname):
    D = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', task + '.npz')); r = rewards(gname, D['r']); R = rewards(gname, D['R']); G = discount(gname, r.shape[1]); Z = np.zeros(R.shape[:2] + R.shape[3:])
    for t in reversed(range(R.shape[2])): Z = R[:, :, t] + Z @ G.T
    m, s = D['s'].mean(0), D['s'].std(0) + 1e-6; f = lambda x: np.clip((x - m) / s, -5, 5).astype(np.float32)
    return dict(s=f(D['s']), s2=f(D['s2']), r=r.astype(np.float32), live=1 - D['term'].astype(np.float32), s0=f(D['s0']), Z=Z, G=G, std=np.maximum(Z.std(1), .05 * abs(Z.mean(1))).mean(0))   # scale of the return: its standard deviation, at least 5% of its mean, averaged over start states

def scale(D, coords):
    G = D['G']; return {'original': np.ones(len(G)), 'balanced': np.linalg.solve(np.eye(len(G)) - abs(G), np.ones(len(G))), 'standardized': D['std']}[coords]

@functools.lru_cache(None)
def trainer(task, gname, loss, coords):
    D = load(task, gname); d = len(D['G']); b = scale(D, coords); g = grads(loss, prepare(D['G'] * b / b[:, None], KAPPA)); G, out, ib = (jnp.array(x, jnp.float32) for x in (D['G'], D['std'], 1 / b))
    s, s2, r, live, s0 = (jnp.array(D[k]) for k in ('s', 's2', 'r', 'live', 's0')); dims = [s.shape[1], WIDTH, WIDTH]
    def init(key):
        ks = jax.random.split(key, 4); return dict(W=[jax.random.normal(k, (a, c)) / a ** .5 for k, a, c in zip(ks, dims, dims[1:])], b=[jnp.zeros(WIDTH)] * 2, out=jax.random.normal(ks[2], (WIDTH, N * d)) * .1 / WIDTH ** .5, bo=jax.random.normal(ks[3], (N * d,)))
    def net(p, x):
        for W, c in zip(p['W'], p['b']): x = x @ W + c; x = (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5); x = jax.nn.silu(x)
        return (x @ p['out'] + p['bo']).reshape(*x.shape[:-1], N, d) * out
    def train(lr, key):
        opt = optax.adam(optax.cosine_decay_schedule(1., STEPS, .02)); k0, key = jax.random.split(key); p = init(k0)
        def step(c, k):
            p, st = c; k1, k2 = jax.random.split(k); i = jax.random.randint(k1, (BATCH,), 0, len(s))
            Y = r[i][:, None] + live[i][:, None, None] * (net(p, s2[i]) @ G.T); Z, back = jax.vjp(lambda p: net(p, s[i]), p)
            up, st = opt.update(back(g(Z * ib, Y * ib, jax.random.split(k2, BATCH)) * ib / BATCH)[0], st); return (jax.tree.map(lambda a, u: a + lr * u, p, up), st), None
        return net(jax.lax.scan(step, (p, opt.init(p)), jax.random.split(key, STEPS))[0][0], s0)
    return jax.jit(train)

def run(job):
    task, gname, loss, coords, lr, seed = job; t = time.time(); D = load(task, gname); Z = np.array(trainer(task, gname, loss, coords)(lr, jax.random.PRNGKey(seed)), float); rng = np.random.default_rng(10 ** 6 + seed); e, f = [], []
    for z, M in zip(Z, D['Z']):                                                            # W2 after dividing each component by its standard deviation
        for _ in range(8): a, c = (M[rng.choice(len(M), N, replace=False)] / D['std'] for _ in range(2)); e.append(w2(z / D['std'], a) if np.isfinite(z).all() else np.inf); f.append(w2(a, c))
    return dict(task=task, gamma=gname, loss=loss, coords=coords, lr=lr, seed=seed, Z=[float('%.4g' % v) for v in (Z / D['std']).ravel()], w2=float(np.mean(e)), ref=float(np.mean(f)), sec=round(time.time() - t, 1))

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bench.jsonl')
rows = lambda: [json.loads(l) for l in open(FILE)] if os.path.exists(FILE) else []
CELLS = [(t, g, l, c) for t in TASKS for g in GAMMAS for l in LOSSES for c in COORDS]
def pending():
    L = rows(); done = {(x['task'], x['gamma'], x['loss'], x['coords'], x['lr'], x['seed']) for x in L}; T = collections.defaultdict(list); out = []
    for x in L:
        if x['seed'] in TUNE: T[x['task'], x['gamma'], x['loss'], x['coords'], x['lr']].append(x['w2'])
    for c in CELLS:
        todo = [(*c, lr, s) for lr in LRS for s in TUNE if (*c, lr, s) not in done]
        out += todo or [(*c, l, s) for l in [min(LRS, key=lambda l: np.mean(T[(*c, l)]))] for s in EVAL if (*c, l, s) not in done]
    return out

if __name__ == '__main__':
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9; t0 = time.time()
    with mp.get_context('spawn').Pool(4) as pool:
        while (J := pending()) and time.time() - t0 < budget:
            for r in pool.imap_unordered(run, J, chunksize=2):
                with open(FILE, 'a') as f: f.write(json.dumps(r) + '\n')
                if time.time() - t0 > budget: pool.terminate(); sys.exit()
