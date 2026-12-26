"""Larger experiments in JAX: chain of length 10 with 64 particles, and a 7x7 four-reward maze with a neural critic.
Usage: python scale.py <chain|maze> [seconds]. Tunes each method on seeds 100-101, evaluates on fresh seeds, appends each
finished run to scale_<env>.jsonl and skips runs already there, so it can be stopped and restarted."""
import os; os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys, json, time, functools, collections
import multiprocessing as mp
import numpy as np, jax, jax.numpy as jnp, optax
from pairwise import prepare, energy_grad, pair_grad, full_grad
from scipy.optimize import linear_sum_assignment

KAPPA = float(os.environ.get('KAPPA', .99))
def gamma(name, d):
    off = np.diag(np.ones(d - 1), 1)
    return {'scalar': .9 * np.eye(d), 'diagonal': np.diag(np.linspace(.95, .3, d)), 'nonnormal': .8 * np.eye(d) + (.4 if d == 10 else .8) * off}[name]

def balance(G, method=''):
    if method.endswith('-raw'): return np.ones(len(G))               # baseline trained in the original coordinates
    """b = (I - |G|)^-1 1 solves |G| b = b - 1 < b, so diag(1/b) G diag(b) has sup-norm < 1: the discount becomes a contraction in
    the balanced coordinates x_i / b_i. Every method is trained in these coordinates."""
    b = np.linalg.solve(np.eye(len(G)) - abs(G), np.ones(len(G))); assert (b > 0).all(); return b

def maxslice_grad(Z, Y, key, n_dir=64):
    U = jax.random.normal(key, (n_dir, Z.shape[1])); U /= jnp.linalg.norm(U, axis=1, keepdims=True)
    def dist(u):
        z, y = Z @ u, Y @ u; m = lambda a, b: abs(a[:, None] - b[None]).mean(); return 2 * m(z, y) - m(z, z) - m(y, y)
    u = U[jnp.argmax(jax.vmap(dist)(U))]; return energy_grad((Z @ u)[:, None], (Y @ u)[:, None]) * u

def grads(method, prep):
    method = method.removesuffix('-raw')
    if method == 'energy': f = lambda Z, Y, k: energy_grad(Z, Y)
    elif method == 'maxslice': f = maxslice_grad
    elif method == 'adapted-full': f = lambda Z, Y, k: full_grad(Z, Y, prep)
    else: f = lambda Z, Y, k: pair_grad(Z, Y, prep, k)
    return jax.vmap(f)

def w2(A, B):
    C = ((A[:, None] - B[None]) ** 2).sum(-1); i, j = linear_sum_assignment(C); return float(np.sqrt(C[i, j].mean()))

# ---- chain ----
def make_chain(method, gname, N=64, K=10, steps=3000):
    b = balance(gamma(gname, K), method); Gb = gamma(gname, K) * b / b[:, None]; G = jnp.array(Gb, jnp.float32); g = grads(method, prepare(Gb, KAPPA)); n = K - 1; ib = jnp.array(1 / b, jnp.float32)
    def train(lr, key):
        opt = optax.adam(optax.cosine_decay_schedule(1., steps, .02)); k0, key = jax.random.split(key)
        Z = .01 * jax.random.normal(k0, (n, N, K)); st = opt.init(Z)
        def step(c, k):
            Z, st = c; k1, k2 = jax.random.split(k); fwd = jax.random.uniform(k1, (n,)) < .9
            s2 = jnp.where(fwd, jnp.arange(n) + 1, 0); Zp = jnp.concatenate([Z, jnp.zeros((1, N, K))])
            Y = (jnp.eye(K)[s2] * ib)[:, None] + Zp[s2] @ G.T
            up, st = opt.update(g(Z, Y, jax.random.split(k2, n)), st); return (Z + lr * up, st), None
        return jax.lax.scan(step, (Z, st), jax.random.split(key, steps))[0][0][0]
    return jax.jit(train)

def mc_chain(gname, n, rng, K=10):
    G = gamma(gname, K); s = np.zeros(n, int); out = np.zeros((n, K)); M = np.eye(K); live = np.ones(n, bool)
    for t in range(300):
        s2 = np.where(rng.random(n) < .9, s + 1, 0); out += (np.eye(K)[s2] * live[:, None]) @ M.T
        live &= s2 < K - 1; s = np.where(live, s2, 0); M = M @ G
        if not live.any(): break
    return out

# ---- maze: 7x7, four one-time reward cells with the reward ranges of Maze-MultiReward, uniform policy ----
WALL = np.zeros((7, 7), bool); WALL[1, 1:3] = WALL[1, 4:6] = WALL[3, 1] = WALL[3, 3] = WALL[3, 5] = WALL[5, 1:3] = WALL[5, 4:6] = True
GOAL = np.array([[2, 1], [2, 5], [4, 1], [4, 5]]); LO, HI = np.array([.2, .8, .3, .5]), np.array([.4, 1., .5, .7]); START = np.array([3, 2])
MOVE = np.array([[0, 1], [0, -1], [1, 0], [-1, 0]])

def env_step(pos, left, key):
    """pos (2,), left (4,) = reward still available. Returns new pos, new left, reward. No termination; discount makes the return finite."""
    k1, k2 = jax.random.split(key); q = pos + jnp.array(MOVE)[jax.random.randint(k1, (), 0, 4)]
    ok = (q >= 0).all() & (q < 7).all(); q = jnp.where(ok, q, pos); q = jnp.where(jnp.array(WALL)[q[0], q[1]], pos, q)
    hit = (jnp.array(GOAL) == q).all(1) * left; r = hit * jax.random.uniform(k2, (4,), minval=jnp.array(LO), maxval=jnp.array(HI))
    return q, left - hit, r

def obs(pos, left):
    img = jnp.zeros((7, 7, 6)).at[pos[0], pos[1], 0].set(1.).at[:, :, 5].set(jnp.array(WALL, jnp.float32))
    return img.at[GOAL[:, 0], GOAL[:, 1], 1 + jnp.arange(4)].set(left).reshape(-1)

def make_maze(method, gname, N=64, steps=4000, envs=32, width=256):
    d = 4; b = balance(gamma(gname, d), method); Gb = gamma(gname, d) * b / b[:, None]; G = jnp.array(Gb, jnp.float32); g = grads(method, prepare(Gb, KAPPA)); dims = [294, width, width]; ib = jnp.array(1 / b, jnp.float32)
    def init(key):
        ks = jax.random.split(key, 3); W = [jax.random.normal(k, (a, b)) / a ** .5 for k, a, b in zip(ks, dims, dims[1:])]
        return dict(W=W, b=[jnp.zeros(width)] * 2, out=jax.random.normal(ks[2], (width, N * d)) * .1 / width ** .5, bo=.02 * jax.random.normal(ks[2], (N * d,)))
    def net(p, x):
        for W, b in zip(p['W'], p['b']):
            x = x @ W + b; x = (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5); x = jax.nn.silu(x)
        return (x @ p['out'] + p['bo']).reshape(*x.shape[:-1], N, d)
    vstep, vobs = jax.vmap(env_step), jax.vmap(obs)
    def train(lr, key):
        opt = optax.adam(optax.cosine_decay_schedule(1., steps, .02)); k0, key = jax.random.split(key); p = init(k0); st = opt.init(p)
        pos0, left0 = jnp.tile(jnp.array(START), (envs, 1)), jnp.ones((envs, 4))
        def step(c, k):
            p, st, pos, left = c; k1, k2, k3 = jax.random.split(k, 3)
            q, l2, r = vstep(pos, left, jax.random.split(k1, envs)); Y = (r * ib)[:, None] + net(p, vobs(q, l2)) @ G.T
            Z, back = jax.vjp(lambda p: net(p, vobs(pos, left)), p); up, st = opt.update(back(g(Z, Y, jax.random.split(k2, envs)) / envs)[0], st)
            p = jax.tree.map(lambda a, u: a + lr * u, p, up)
            new = jax.random.uniform(k3, (envs,)) < .02                                   # restart the behaviour rollout, not a terminal
            return (p, st, jnp.where(new[:, None], pos0, q), jnp.where(new[:, None], left0, l2)), None
        p = jax.lax.scan(step, (p, st, pos0, left0), jax.random.split(key, steps))[0][0]; return net(p, obs(jnp.array(START), jnp.ones(4)))
    return jax.jit(train)

@functools.lru_cache(None)
def mc_maze_pool(gname, n=20000, H=200):
    G = jnp.array(gamma(gname, 4), jnp.float32)
    def one(key):
        def f(c, k): pos, left, M, R = c; q, l, r = env_step(pos, left, k); return (q, l, M @ G, R + M @ r), None
        return jax.lax.scan(f, (jnp.array(START), jnp.ones(4), jnp.eye(4), jnp.zeros(4)), jax.random.split(key, H))[0][3]
    return np.array(jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(12345), n)))

@functools.lru_cache(None)
def trainer(env, method, gname): return (make_chain if env == 'chain' else make_maze)(method, gname)

def run(job):
    env, gname, method, lr, seed = job; t = time.time(); B = gamma(gname, 10 if env == 'chain' else 4); b = balance(B, method); Z = np.array(trainer(env, method, gname)(lr, jax.random.PRNGKey(seed)), float) * b; b = balance(B)
    rng = np.random.default_rng(10 ** 6 + seed); n = len(Z)
    mc = (lambda: mc_chain(gname, n, rng)) if env == 'chain' else (lambda: mc_maze_pool(gname)[rng.integers(20000, size=n)])
    S = [mc() for _ in range(16)]; e = lambda s: (float(np.mean([w2(Z / s, x / s) for x in S[:8]])), float(np.mean([w2(x / s, y / s) for x, y in zip(S[:8], S[8:])])))
    (raw, ref), (bal, bref) = e(1.), e(b); return dict(env=env, gamma=gname, method=method, lr=lr, seed=seed, kappa=KAPPA, w2=raw, ref=ref, w2_bal=bal, ref_bal=bref, sec=round(time.time() - t, 1))

LRS = {'chain': (.0003, .001, .003, .01), 'maze': (1e-4, 3e-4, 1e-3)}; NSEED = {'chain': 10, 'maze': 6}
# grids extended where the best rate sat on the edge
EXTRA = {('chain', 'diagonal', 'energy'): (.03, .1), ('chain', 'diagonal', 'adapted'): (.03,), ('chain', 'diagonal', 'maxslice'): (.03,), ('chain', 'nonnormal', 'maxslice'): (.0001,),
         ('maze', 'diagonal', 'energy'): (3e-3, 1e-2, 3e-2, 1e-1), ('maze', 'diagonal', 'maxslice'): (3e-5,), ('maze', 'nonnormal', 'maxslice'): (3e-5,), ('maze', 'nonnormal', 'energy'): (3e-3,), ('maze', 'scalar', 'energy'): (3e-3,), ('maze', 'diagonal', 'adapted'): (3e-3,)}
RAW = {'chain': (.003, .01, .03, .1, .3), 'maze': (3e-4, 1e-3, 3e-3, 1e-2)}
grid = lambda env, c: RAW[env] + ((1., 3.) if env == 'chain' and c[0] == 'nonnormal' else (1e-4,) if env == 'maze' else ()) if c[1].endswith('-raw') else LRS[env] + EXTRA.get((env, *c), ())
CELLS = [(g, m) for g in ('nonnormal', 'diagonal', 'scalar') for m in ('adapted', 'energy', 'maxslice') if (g, m) != ('scalar', 'adapted')] + [(g, m) for g in ('diagonal', 'nonnormal') for m in ('energy-raw', 'maxslice-raw', 'adapted-raw')]
def load(env):
    fn = 'scale_%s.jsonl' % env; return [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []
def best_lr(env):
    T = collections.defaultdict(list)
    for x in load(env):
        if x['seed'] >= 100: T[x['gamma'], x['method'], x['lr']].append(x['w2'])
    return {c: min(grid(env, c), key=lambda l: np.nan_to_num(np.mean(T[(*c, l)]), nan=1e9) if T[(*c, l)] else 1e9) for c in CELLS}
def pending(env):
    L = load(env); done = {(x['gamma'], x['method'], x['lr'], x['seed']) for x in L}; T = collections.defaultdict(list)
    for x in L:
        if x['seed'] >= 100: T[x['gamma'], x['method'], x['lr']].append(x['w2'])
    tune = [(env, g, m, lr, s) for g, m in CELLS for lr in grid(env, (g, m)) for s in (100, 101) if (g, m, lr, s) not in done]
    if tune: return tune
    best = best_lr(env)
    return [(env, g, m, best[g, m], s) for g, m in CELLS for s in range(NSEED[env]) if (g, m, best[g, m], s) not in done]
def summary(env):
    R = collections.defaultdict(dict); B = best_lr(env)
    for x in load(env):
        if x['seed'] < 100 and x['lr'] == B[x['gamma'], x['method']]: R[x['gamma'], x['method']][x['seed']] = x
    se = lambda v: np.std(v, ddof=1) / len(v) ** .5
    for (g, m), v in sorted(R.items()):
        w = [v[s]['w2'] for s in sorted(v)]; e = R[g, 'energy']; d = [v[s]['w2'] - e[s]['w2'] for s in sorted(v) if s in e]
        if len(w) > 1 and len(d) > 1: print(env, g, m, 'lr', {x['lr'] for x in v.values()}, 'n', len(w), '%.4g +- %.2g' % (np.mean(w), se(w)), 'ref %.4g' % np.mean([x['ref'] for x in v.values()]), 'minus energy %.3g +- %.2g' % (np.mean(d), se(d)), 'sec %.0f' % np.mean([x['sec'] for x in v.values()]))

if __name__ == '__main__':
    env, budget = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1e9; t0 = time.time()
    with mp.get_context('spawn').Pool(4) as pool:
        while (J := pending(env)) and time.time() - t0 < budget:
            for r in pool.imap_unordered(run, J[:8 if budget < 1e9 else None], chunksize=1):
                with open('scale_%s.jsonl' % env, 'a') as f: f.write(json.dumps(r) + '\n')
    print(len(pending(env)), 'pending'); summary(env)
