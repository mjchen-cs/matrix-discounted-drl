"""Pixel maze with a convolutional critic: adapted metric, energy distance and max-slicing under matrix discounts.

python pixel_maze.py            tune, evaluate and summarise (can be stopped and restarted at any time)
python pixel_maze.py --check    test the GPU and estimate the total running time
python pixel_maze.py --summary  print the results so far
Every finished run is one line in results.jsonl. Nothing is written outside this folder."""
import argparse, collections, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__)); RESULTS = os.path.join(HERE, 'results.jsonl')
KAPPA, D = .99, 4

# ---------------- maze: 7x7, four one-time rewards, uniform random policy ----------------
WALL = np.zeros((7, 7), bool); WALL[1, 1:3] = WALL[1, 4:6] = WALL[3, 1] = WALL[3, 3] = WALL[3, 5] = WALL[5, 1:3] = WALL[5, 4:6] = True
GOAL = np.array([[2, 1], [2, 5], [4, 1], [4, 5]]); LO, HI = np.array([.2, .8, .3, .5]), np.array([.4, 1., .5, .7]); START = 3 * 7 + 2
COLOR = np.array([[255, 140, 0], [40, 90, 255], [0, 170, 60], [220, 30, 30]], np.uint8)

def tables(dev, pixels):
    """Transition table, goal index per cell, and one image per (cell, set of remaining rewards)."""
    nxt = np.zeros((49, 4), int); goal = np.full(49, -1)
    for i, g in enumerate(GOAL): goal[g[0] * 7 + g[1]] = i
    for c in range(49):
        for a, m in enumerate(((0, 1), (0, -1), (1, 0), (-1, 0))):
            y, x = c // 7 + m[0], c % 7 + m[1]; nxt[c, a] = y * 7 + x if 0 <= y < 7 and 0 <= x < 7 and not WALL[y, x] else c
    if pixels:
        cell = 12; img = np.full((49, 16, 7, 7, 3), 255, np.uint8); img[:, :, WALL] = 60
        for left in range(16):
            for i, g in enumerate(GOAL):
                if left >> i & 1: img[:, left, g[0], g[1]] = COLOR[i]
        img = img.repeat(cell, 2).repeat(cell, 3)
        for c in range(49):
            y, x = c // 7 * cell, c % 7 * cell; img[c, :, y + 3:y + 9, x + 3:x + 9] = 0            # agent: a black square, reward colour stays visible around it
        obs = torch.tensor(img, device=dev).permute(0, 1, 4, 2, 3).contiguous()
    else:
        img = np.zeros((49, 16, 7, 7, 6), np.float32); img[..., 5] = WALL
        for c in range(49): img[c, :, c // 7, c % 7, 0] = 1
        for left in range(16):
            for i, g in enumerate(GOAL): img[:, left, g[0], g[1], 1 + i] = left >> i & 1
        obs = torch.tensor(img.reshape(49, 16, -1), device=dev)
    return torch.tensor(nxt, device=dev), torch.tensor(goal, device=dev), obs

def env_step(pos, left, T, gen):
    """left is a bit mask of rewards that can still be collected."""
    nxt, goal, _ = T; n = len(pos); dev = pos.device; q = nxt[pos, torch.randint(4, (n,), generator=gen, device=dev)]; g = goal[q]; bit = 1 << g.clamp(min=0)
    hit = (g >= 0) & (left & bit > 0); lo, hi = torch.tensor(LO, device=dev, dtype=torch.float32), torch.tensor(HI, device=dev, dtype=torch.float32); k = g.clamp(min=0)
    r = torch.zeros(n, D, device=dev); r[torch.arange(n, device=dev), k] = hit * (lo[k] + (hi - lo)[k] * torch.rand(n, generator=gen, device=dev))
    return q, torch.where(hit, left & ~bit, left), r

def discount(name):
    return {'scalar': .9 * np.eye(D), 'diagonal': np.diag(np.linspace(.95, .3, D)), 'nonnormal': .8 * np.eye(D) + .8 * np.diag(np.ones(D - 1), 1)}[name]

def balance(G, coords):
    """b = (I - |G|)^-1 1; training happens in x_i / b_i. 'original' keeps b = 1."""
    return np.linalg.solve(np.eye(D) - abs(G), np.ones(D)) if coords == 'balanced' else np.ones(D)

@torch.no_grad()
def returns(gname, T, dev, n=20000, H=200):
    gen = torch.Generator(dev).manual_seed(12345); G = torch.tensor(discount(gname), dtype=torch.float32, device=dev); M = torch.eye(D, device=dev)
    pos, left, R = torch.full((n,), START, device=dev), torch.full((n,), 15, device=dev), torch.zeros(n, D, device=dev)
    for _ in range(H): pos, left, r = env_step(pos, left, T, gen); R += r @ M.T; M = M @ G
    return R.double().cpu().numpy()

# ---------------- gradients of the three losses with respect to the particles Z (B, N, D) ----------------
def unit(x): return x / (x.square().sum(-1, keepdim=True) + 1e-18).sqrt()
def energy_grad(Z, Y): N = Z.shape[1]; return 2 * (unit(Z[:, :, None] - Y[:, None]).mean(2) - unit(Z[:, :, None] - Z[:, None]).mean(2)) / N

class Adapted:
    """One power of the discount per particle pair, stratified over columns; unbiased for the truncated series."""
    def __init__(s, G, dev, tol=1e-2):
        W, w, P, tot = [], [], np.eye(D), 0.
        for j in range(400):
            c = KAPPA ** -j * np.linalg.norm(P, 2); tot += c; W.append(P); w.append(KAPPA ** -j)
            if j > 2 and c < tol * tot: break
            P = G @ P
        W, w = np.stack(W), np.array(w); q = w * np.array([np.linalg.norm(P, 2) for P in W]); q /= q.sum(); t = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)
        s.W, s.iq, s.cq = t(W), t(w / q), t(np.cumsum(q))
    def __call__(s, Z, Y, gen):
        B, N, _ = Z.shape; dev = Z.device; J = len(s.W); perm = torch.rand(B, N, N, generator=gen, device=dev).argsort(-1)
        j = torch.searchsorted(s.cq, (perm + torch.rand(B, N, 1, generator=gen, device=dev)) / N).clamp(max=J - 1)                  # (B, N, N)
        ZW, YW = (torch.einsum('jab,bnb->bjna'.replace('bnb', 'cnb').replace('bjna', 'cjna'), s.W, X) for X in (Z, Y))
        b = torch.arange(B, device=dev)[:, None, None]; n = torch.arange(N, device=dev)[None, :, None]; k = torch.arange(N, device=dev)[None, None]
        A = ZW[b, j, n]; g = (unit(A - YW[b, j, k]) - unit(A - ZW[b, j, k])) * s.iq[j][..., None]
        acc = torch.zeros(B, N, J, D, device=dev).scatter_add_(2, j[..., None].expand(-1, -1, -1, D), g)
        return 2 * torch.einsum('bnja,jac->bnc', acc, s.W) / N / N

def maxslice_grad(Z, Y, gen, n_dir=64):
    B, N, _ = Z.shape; U = torch.randn(B, n_dir, D, generator=gen, device=Z.device); U = U / U.norm(dim=-1, keepdim=True)
    z, y = Z @ U.transpose(1, 2), Y @ U.transpose(1, 2)                                                                             # (B, N, dirs)
    v, o = torch.cat([z, y], 1).sort(1); s = torch.where(o < N, 1., -1.).cumsum(1) / N; dist = (s[:, :-1] ** 2 * v.diff(dim=1)).sum(1)   # Cramer distance
    u = U[torch.arange(B, device=Z.device), dist.argmax(1)]; zz, yy = (Z * u[:, None]).sum(-1, keepdim=True), (Y * u[:, None]).sum(-1, keepdim=True)
    return energy_grad(zz, yy) * u[:, None]

# ---------------- critics ----------------
class ChannelNorm(nn.Module):
    def __init__(s, c): super().__init__(); s.n = nn.LayerNorm(c)
    def forward(s, x): return s.n(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

class Critic(nn.Module):
    def __init__(s, N, pixels):
        super().__init__(); s.N, s.pixels = N, pixels; act = nn.SiLU
        if pixels: s.f = nn.Sequential(nn.Conv2d(3, 32, 8, 4), ChannelNorm(32), act(), nn.Conv2d(32, 64, 4, 2), ChannelNorm(64), act(), nn.Conv2d(64, 64, 3, 1), ChannelNorm(64), act(),
                                       nn.Flatten(), nn.Linear(3136, 512), nn.LayerNorm(512), act()); h = 512
        else: s.f = nn.Sequential(nn.Linear(294, 256), nn.LayerNorm(256), act(), nn.Linear(256, 256), nn.LayerNorm(256), act()); h = 256
        s.out = nn.Linear(h, N * D); nn.init.normal_(s.out.weight, std=.1 / h ** .5); nn.init.normal_(s.out.bias, std=.02)
    def forward(s, x): return s.out(s.f(x.float() / 255 if s.pixels else x)).view(-1, s.N, D)

def w2(A, B): C = ((A[:, None] - B[None]) ** 2).sum(-1); i, j = linear_sum_assignment(C); return float(np.sqrt(C[i, j].mean()))

_pool = {}
def train(gname, method, coords, lr, seed, a, steps=None, log=True):
    dev, steps = a.device, steps or a.steps; torch.manual_seed(seed); gen = torch.Generator(dev).manual_seed(seed); T = a.tables; G0 = discount(gname)
    if gname not in _pool: _pool[gname] = returns(gname, T, dev)
    b = balance(G0, coords); Gb = G0 * b / b[:, None]; G = torch.tensor(Gb, dtype=torch.float32, device=dev); ib = torch.tensor(1 / b, dtype=torch.float32, device=dev)
    net = Critic(a.particles, a.obs == 'pixel').to(dev); opt = torch.optim.Adam(net.parameters(), lr=lr, fused=dev.type == 'cuda'); ad = Adapted(Gb, dev)
    grad = {'energy': lambda Z, Y: energy_grad(Z, Y), 'maxslice': lambda Z, Y: maxslice_grad(Z, Y, gen), 'adapted': lambda Z, Y: ad(Z, Y, gen)}[method]
    pos, left = torch.full((a.envs,), START, device=dev), torch.full((a.envs,), 15, device=dev); obs = T[2]; curve, t0 = [], time.time()
    rng = np.random.default_rng(10 ** 6 + seed); P = _pool[gname]; mc = lambda: P[rng.integers(len(P), size=a.particles)]
    marks = sorted({int(round(steps * f)) for f in (.0125, .025, .05, .1, .2, .4, .7, 1.)})
    def error(k):
        with torch.no_grad(): Z = net(obs[START, 15][None])[0].double().cpu().numpy() * b
        return float(np.mean([w2(Z, mc()) for _ in range(k)])) if np.isfinite(Z).all() and abs(Z).max() < 1e100 else float('inf')
    for t in range(1, steps + 1):
        for g in opt.param_groups: g['lr'] = lr * (.02 + .98 * .5 * (1 + np.cos(np.pi * (t - 1) / steps)))
        q, l2, r = env_step(pos, left, T, gen)
        with torch.no_grad(): Y = (r * ib)[:, None] + net(obs[q, l2]) @ G.T
        Z = net(obs[pos, left])
        with torch.no_grad(): g = grad(Z.detach(), Y) / a.envs
        opt.zero_grad(set_to_none=True); Z.backward(g); opt.step()
        new = torch.rand(a.envs, generator=gen, device=dev) < .02; pos, left = torch.where(new, START, q), torch.where(new, 15, l2)       # restart of the behaviour rollout, not a terminal
        if log and t in marks:
            curve.append((t, round(error(4), 5)))
            if not np.isfinite(curve[-1][1]): break
    return dict(gamma=gname, method=method, coords=coords, lr=lr, seed=seed, w2=error(8), ref=float(np.mean([w2(mc(), mc()) for _ in range(8)])), curve=curve, steps=steps, envs=a.envs,
                particles=a.particles, obs=a.obs, sec=round(time.time() - t0, 1), torch=torch.__version__)

# ---------------- schedule: tune on seeds 100-101, evaluate on fresh seeds ----------------
CELLS = [(g, m, c) for g in ('nonnormal', 'diagonal') for m in ('adapted', 'energy', 'maxslice') for c in ('original', 'balanced')] + [('scalar', 'energy', 'balanced'), ('scalar', 'maxslice', 'balanced')]
LRS, LOWER = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3), (1e-6, 3e-6)              # LOWER is added for every method whose best rate is the smallest one in LRS
def load(a):
    if not os.path.exists(RESULTS): return []
    out = []
    for l in open(RESULTS, encoding='utf-8'):
        try: x = json.loads(l)
        except ValueError: continue                                            # a line cut off by a hard stop is simply run again
        if (x['steps'], x['envs'], x['particles'], x['obs']) == (a.steps, a.envs, a.particles, a.obs): out.append(x)
    return out
def jobs(a):
    L = load(a); done = {(x['gamma'], x['method'], x['coords'], x['lr'], x['seed']) for x in L}; T = collections.defaultdict(list)
    for x in L:
        if x['seed'] >= 100: T[x['gamma'], x['method'], x['coords'], x['lr']].append(x['w2'])
    tune = [(*c, lr, s) for c in CELLS for lr in LRS for s in (100, 101) if (*c, lr, s) not in done]
    if tune: return tune, len(CELLS) * a.seeds
    pick = lambda c, L: min(L, key=lambda l: np.mean(T[(*c, l)])); edge = [c for c in CELLS if pick(c, LRS) == min(LRS)]
    tune = [(*c, lr, s) for c in edge for lr in LOWER for s in (100, 101) if (*c, lr, s) not in done]
    if tune: return tune, len(edge) * a.seeds
    best = {c: pick(c, LRS + LOWER if c in edge else LRS) for c in CELLS}; return [(*c, best[c], s) for c in CELLS for s in range(a.seeds) if (*c, best[c], s) not in done], 0
def summary(a):
    R = collections.defaultdict(list); [R[x['gamma'], x['method'], x['coords'], x['lr'], x['seed'] >= 100].append(x) for x in load(a)]
    lines = ['%-10s %-9s %-9s lr %-7g %-5s n %2d  W2 %10.4g +- %-8.2g ref %.4g' % (*k[:4], 'tune' if k[4] else 'final', len(v), np.mean([x['w2'] for x in v]), np.std([x['w2'] for x in v], ddof=1) / len(v) ** .5 if len(v) > 1 else 0, np.mean([x['ref'] for x in v])) for k, v in sorted(R.items(), key=lambda t: (t[0][4], t[0]))]
    text = '\n'.join(lines); open(os.path.join(HERE, 'summary.txt'), 'w', encoding='utf-8').write(text + '\n'); print(text)

def main():
    p = argparse.ArgumentParser(); p.add_argument('--check', action='store_true'); p.add_argument('--summary', action='store_true'); p.add_argument('--obs', default='pixel', choices=('pixel', 'symbolic'))
    p.add_argument('--steps', type=int, default=20000); p.add_argument('--envs', type=int, default=64); p.add_argument('--particles', type=int, default=200); p.add_argument('--seeds', type=int, default=5); p.add_argument('--cpu', action='store_true')
    a = p.parse_args()
    if a.summary: return summary(a)
    if not a.cpu and not torch.cuda.is_available(): raise SystemExit('No usable CUDA GPU. torch %s' % torch.__version__)
    a.device = torch.device('cpu' if a.cpu else 'cuda'); torch.backends.cudnn.benchmark = True; torch.set_float32_matmul_precision('high'); a.tables = tables(a.device, a.obs == 'pixel')
    if os.name == 'nt':
        import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # keep Windows awake while this program runs; ends with the program
    if not a.cpu: print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__)
    if a.check:
        cost = {}
        for m in ('adapted', 'energy', 'maxslice'):
            train('nonnormal', m, 'balanced', 1e-4, 0, a, steps=20, log=False); t = time.time(); train('nonnormal', m, 'balanced', 1e-4, 0, a, steps=200, log=False); cost[m] = (time.time() - t) / 200; print('%-9s %.1f ms per step' % (m, cost[m] * 1e3))
        total = sum(cost[m] * a.steps * (len(LRS) * 2 + a.seeds) for _, m, _ in CELLS) / 3600
        print('Estimated total time: %.1f hours' % total + ('' if a.cpu else ' | peak GPU memory %.1f GB' % (torch.cuda.max_memory_allocated() / 2 ** 30))); return
    t0, k = time.time(), 0
    while True:
        J, later = jobs(a)
        if not J: break
        x = train(*J[0], a); k += 1
        with open(RESULTS, 'a', encoding='utf-8') as f: f.write(json.dumps(x) + '\n')
        rest = len(J) - 1 + later; print('%s  %-9s %-8s %-8s lr %-6g seed %-3d  W2 %9.4g (ref %.3g)  %4.0fs | %d runs left, about %.1f h' % (time.strftime('%H:%M'), *J[0], x['w2'], x['ref'], x['sec'], rest, rest * (time.time() - t0) / k / 3600), flush=True)
    summary(a); print('All runs finished.')
if __name__ == '__main__': main()
