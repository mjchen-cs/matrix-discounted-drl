"""Control on the pixel maze: one distributional critic per action, greedy with respect to the summed mean return.

python pixel_control.py            tune, evaluate and summarise (can be stopped and restarted at any time)
python pixel_control.py --check    test the GPU and estimate the total running time
python pixel_control.py --summary  print the results so far
Uses pixel_maze.py from this folder. Every finished run is one line in control.jsonl.
Policy values are exact: the maze has 49 x 16 states, so the greedy policy of the network is read off on all of them and solved by dynamic programming."""
import argparse, collections, json, os, time
import numpy as np, torch
from scipy.linalg import sqrtm
import pixel_maze as pm
from pixel_maze import D, LO, HI, START

HERE = os.path.dirname(os.path.abspath(__file__)); RESULTS = os.path.join(HERE, 'control.jsonl'); W = np.ones(D)

def discount(name):
    """shear and transfer have columns that sum to 0.9, so the summed return is an ordinary return with discount 0.9 and the optimal policy does not depend on how value moves between components."""
    if name == 'shear': return .9 * (np.eye(D) + 2 * np.outer([1, 1, -1, -1], [1, -1, 1, -1]) / 4)                       # one eigenvalue 0.9, norm 2.17
    if name == 'transfer': G = .5 * np.eye(D) + .5 * np.diag(np.ones(D - 1), 1); G[0, 0] = 1.; return .9 * G             # half of each component moves to the previous one at every step
    return np.diag(np.linspace(.95, .3, D))
def coordinates(G, coords):
    """'adjusted': P with |P G P^-1| at most rho + 0.1 (1 - rho), from the Lyapunov series; determinant one."""
    if coords == 'original': return np.eye(D)
    rho = max(abs(np.linalg.eigvals(G))); s = rho + .1 * (1 - rho); X, M = np.zeros((D, D)), np.eye(D)
    for _ in range(5000): X += M.T @ M; M = M @ G / s
    P = np.real(sqrtm(X)); return P / np.linalg.det(P) ** (1 / D)

class Model:
    """Exact dynamics with mean rewards. States are 16 * cell + mask of remaining rewards."""
    def __init__(s, T):
        nxt, goal = T[0].cpu().numpy(), T[1].cpu().numpy(); s.next, s.r = np.zeros((784, 4), int), np.zeros((784, 4, D))
        for c in range(49):
            for left in range(16):
                for a in range(4):
                    q = nxt[c, a]; g = goal[q]; l = left
                    if g >= 0 and left >> g & 1: s.r[c * 16 + left, a, g] = (LO[g] + HI[g]) / 2; l = left & ~(1 << g)
                    s.next[c * 16 + left, a] = q * 16 + l
        s.start = START * 16 + 15
    def evaluate(s, pi, G, H=400):
        """pi: (784, 4) action probabilities. Returns the vector value of the start state."""
        V = np.zeros((784, D))
        for _ in range(H): V = np.einsum('sa,sad->sd', pi, s.r + V[s.next] @ G.T)
        return V[s.start]
    def references(s, G, H=400):
        rand = W @ s.evaluate(np.full((784, 4), .25), G)
        w = [W]                                                              # best value over all policies, which may depend on time: backward induction with weights w' G^t
        for _ in range(H): w.append(w[-1] @ G)
        V = np.zeros(784)
        for t in range(H, -1, -1): V = (s.r @ w[t] + V[s.next]).max(1)
        Q = np.zeros((784, 4, D))            # expected Q-iteration, the fixed point that all methods aim at
        for k in range(1000): Q = s.r + Q[s.next, (Q[s.next] @ W).argmax(-1)] @ G.T
        return dict(random=float(rand), best=float(V[s.start]), greedy=float(W @ s.evaluate(np.eye(4)[(Q @ W).argmax(1)], G)))

class QCritic(pm.Critic):
    def __init__(s, N, pixels):
        super().__init__(N, pixels); h = s.out.in_features; s.out = torch.nn.Linear(h, 4 * N * D); torch.nn.init.normal_(s.out.weight, std=.1 / h ** .5); torch.nn.init.normal_(s.out.bias, std=.02)
    def forward(s, x): return s.out(s.f(x.float() / 255 if s.pixels else x)).view(-1, 4, s.N, D)

def step(pos, left, act, T, gen):
    nxt, goal, _ = T; dev = pos.device; n = len(pos); q = nxt[pos, act]; g = goal[q]; k = g.clamp(min=0); bit = 1 << k; hit = (g >= 0) & (left & bit > 0)
    lo, hi = torch.tensor(LO, device=dev, dtype=torch.float32), torch.tensor(HI, device=dev, dtype=torch.float32); r = torch.zeros(n, D, device=dev)
    r[torch.arange(n, device=dev), k] = hit * (lo[k] + (hi - lo)[k] * torch.rand(n, generator=gen, device=dev)); return q, torch.where(hit, left & ~bit, left), r

def train(gname, method, coords, lr, seed, a, steps=None, log=True):
    dev, steps = a.device, steps or a.steps; torch.manual_seed(seed); gen = torch.Generator(dev).manual_seed(seed); T = a.tables; G0 = discount(gname); ref = a.model.references(G0) if log else None
    P = coordinates(G0, coords); Pi = np.linalg.inv(P); Gb = P @ G0 @ Pi; f32 = lambda x: torch.tensor(x, dtype=torch.float32, device=dev); G, PT, wb = f32(Gb), f32(P.T), f32(W @ Pi)
    net = QCritic(a.particles, a.obs == 'pixel').to(dev); opt = torch.optim.Adam(net.parameters(), lr=lr, fused=dev.type == 'cuda'); ad = pm.Adapted(Gb, dev)
    grad = {'energy': pm.energy_grad, 'maxslice': lambda Z, Y: pm.maxslice_grad(Z, Y, gen), 'adapted': lambda Z, Y: ad(Z, Y, gen)}[method]
    n = a.envs; I = torch.arange(n, device=dev); pos, left = torch.full((n,), START, device=dev), torch.full((n,), 15, device=dev); obs = T[2]; curve, t0 = [], time.time()
    marks = sorted({int(round(steps * f)) for f in (.0125, .025, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.)}); cells = torch.arange(784, device=dev)
    def policy():
        with torch.no_grad(): Q = torch.cat([net(obs[c // 16, c % 16]).mean(2) @ wb for c in cells.split(196)])
        return Q
    def dist(pi):                                                              # W2 between the predicted return law of the greedy action at the start and simulated returns of the greedy policy
        g2 = torch.Generator(dev).manual_seed(777); m = 4 * a.particles; p, l, R, M = torch.full((m,), START, device=dev), torch.full((m,), 15, device=dev), torch.zeros(m, D, device=dev), torch.eye(D, device=dev); Gt = torch.tensor(G0, dtype=torch.float32, device=dev)
        for _ in range(200): p, l, r = step(p, l, pi[p * 16 + l], T, g2); R += r @ M.T; M = M @ Gt
        with torch.no_grad(): Z = net(obs[START, 15][None])[0, pi[START * 16 + 15]].double().cpu().numpy() @ Pi.T
        R = R.double().cpu().numpy(); return (float(np.mean([pm.w2(Z, x) for x in np.split(R, 4)])) if np.isfinite(Z).all() and abs(Z).max() < 1e100 else float('inf')), float(np.mean([pm.w2(R[:a.particles], x) for x in np.split(R, 4)[1:]]))
    for t in range(1, steps + 1):
        for g in opt.param_groups: g['lr'] = lr * (.02 + .98 * .5 * (1 + np.cos(np.pi * (t - 1) / steps)))
        eps = max(.1, 1 - .9 * t / (.3 * steps)); Z = net(obs[pos, left])
        with torch.no_grad():
            act = torch.where(torch.rand(n, generator=gen, device=dev) < eps, torch.randint(4, (n,), generator=gen, device=dev), (Z.mean(2) @ wb).argmax(1)); q, l2, r = step(pos, left, act, T, gen)
            Z2 = net(obs[q, l2]); Y = (r @ PT)[:, None] + Z2[I, (Z2.mean(2) @ wb).argmax(1)] @ G.T; Za = Z[I, act]; g = grad(Za, Y) / n
        opt.zero_grad(set_to_none=True); Z[I, act].backward(g); opt.step()
        new = torch.rand(n, generator=gen, device=dev) < .02; pos, left = torch.where(new, START, q), torch.where(new, 15, l2)
        if log and t in marks:
            Q = policy(); pi = Q.argmax(1); J = float(W @ a.model.evaluate(np.eye(4)[pi.cpu().numpy()], G0)); start = float(Q[START * 16 + 15].max()); curve.append((t, round(J, 5), round(start, 4) if np.isfinite(start) else None))
    if not log: return
    d, r = dist(pi); tail = [c[1] for c in curve[-4:]]                        # value of the policy over the last 30% of training
    return dict(gamma=gname, method=method, coords=coords, lr=lr, seed=seed, J=curve[-1][1], J_tail=float(np.mean(tail)), J_min_tail=min(tail), predicted=curve[-1][2], w2=d, w2_ref=r, **{'ref_' + k: v for k, v in ref.items()}, curve=curve, steps=steps, envs=a.envs, particles=a.particles, obs=a.obs, sec=round(time.time() - t0, 1), torch=torch.__version__)

CELLS = [(g, m, c) for g in ('shear', 'transfer', 'diagonal') for m in ('adapted', 'energy', 'maxslice') for c in ('original', 'adjusted')]
LRS, LOWER, UPPER = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3), (1e-6, 3e-6), (3e-3,)
def load(a):
    if not os.path.exists(RESULTS): return []
    out = []
    for l in open(RESULTS, encoding='utf-8'):
        try: x = json.loads(l)
        except ValueError: continue
        if (x['steps'], x['envs'], x['particles'], x['obs']) == (a.steps, a.envs, a.particles, a.obs): out.append(x)
    return out
def jobs(a):
    """One discount after the other, so that the results for a discount are complete before the next one starts."""
    gammas = [g for g in dict.fromkeys(c[0] for c in CELLS) if a.gamma in ('all', g)]
    for i, g in enumerate(gammas):
        C = [c for c in CELLS if c[0] == g]; J, later = jobs_for(C, a)
        if J: return J, later + sum(c[0] in gammas[i + 1:] for c in CELLS) * (2 * len(LRS) + a.seeds)
    return [], 0
def jobs_for(CELLS, a):
    """The learning rate is chosen by the average value of the policy over the last 30% of training on seeds 100 and 101. If the best rate is at the edge of the grid, the grid is extended."""
    L = load(a); done = {(x['gamma'], x['method'], x['coords'], x['lr'], x['seed']) for x in L}; S = collections.defaultdict(list)
    for x in L:
        if x['seed'] >= 100: S[x['gamma'], x['method'], x['coords'], x['lr']].append(x['J_tail'])
    todo = lambda c, R: [(*c, lr, s) for lr in R for s in (100, 101) if (*c, lr, s) not in done]
    J = [j for c in CELLS for j in todo(c, LRS)]
    if J: return J, len(CELLS) * a.seeds
    pick = lambda c, R: max(R, key=lambda l: np.mean(S[(*c, l)])); grid = {}
    for c in CELLS: b = pick(c, LRS); grid[c] = LRS + (LOWER if b == LRS[0] else UPPER if b == LRS[-1] else ())
    J = [j for c in CELLS for j in todo(c, grid[c])]
    if J: return J, len(CELLS) * a.seeds
    return [(*c, pick(c, grid[c]), s) for c in CELLS for s in range(a.seeds) if (*c, pick(c, grid[c]), s) not in done], 0
def summary(a):
    R = collections.defaultdict(list); [R[x['gamma'], x['method'], x['coords'], x['lr'], x['seed'] >= 100].append(x) for x in load(a)]; lines = ['score: 0 = random policy, 100 = expected Q-iteration']
    for k, v in sorted(R.items(), key=lambda t: (t[0][4], t[0])):
        s = lambda f: np.array([100 * (x[f] - x['ref_random']) / (x['ref_greedy'] - x['ref_random']) for x in v]); y = s('J_tail'); lines.append('%-10s %-9s %-9s lr %-7g %-5s n %2d  score %7.1f +- %-6.1f worst %7.1f  W2 %9.3g (ref %.3g)' % (*k[:4], 'tune' if k[4] else 'final', len(v), y.mean(), y.std(ddof=1) / len(y) ** .5 if len(y) > 1 else 0, s('J_min_tail').min(), np.mean([x['w2'] for x in v]), np.mean([x['w2_ref'] for x in v])))
    text = '\n'.join(lines); open(os.path.join(HERE, 'control_summary.txt'), 'w', encoding='utf-8').write(text + '\n'); print(text)

def main():
    p = argparse.ArgumentParser(); p.add_argument('--check', action='store_true'); p.add_argument('--summary', action='store_true'); p.add_argument('--obs', default='pixel', choices=('pixel', 'symbolic'))
    p.add_argument('--steps', type=int, default=15000); p.add_argument('--envs', type=int, default=64); p.add_argument('--particles', type=int, default=200); p.add_argument('--seeds', type=int, default=5); p.add_argument('--cpu', action='store_true'); p.add_argument('--gamma', default='all', choices=('all', 'shear', 'transfer', 'diagonal')); a = p.parse_args()
    if a.summary: return summary(a)
    if not a.cpu and not torch.cuda.is_available(): raise SystemExit('No usable CUDA GPU. torch %s' % torch.__version__)
    a.device = torch.device('cpu' if a.cpu else 'cuda'); torch.backends.cudnn.benchmark = True; torch.set_float32_matmul_precision('high'); a.tables = pm.tables(a.device, a.obs == 'pixel'); a.model = Model(a.tables)
    if os.name == 'nt':
        import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # keep Windows awake while this program runs; ends with the program
    if not a.cpu: print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__)
    if a.check:
        cost = {}
        for m in ('adapted', 'energy', 'maxslice'): train('shear', m, 'adjusted', 1e-4, 0, a, steps=20, log=False); t = time.time(); train('shear', m, 'adjusted', 1e-4, 0, a, steps=200, log=False); cost[m] = (time.time() - t) / 200; print('%-9s %.1f ms per step' % (m, cost[m] * 1e3))
        a.cpu or print('Peak GPU memory of this program: %.1f GB' % (torch.cuda.max_memory_reserved() / 2 ** 30)); print('Estimated total time: %.1f hours' % (sum(cost[m] * a.steps * (len(LRS) * 2 + a.seeds) for g, m, _ in CELLS if a.gamma in ('all', g)) / 3600)); return
    t0, k = time.time(), 0
    while True:
        J, later = jobs(a)
        if not J: break
        x = train(*J[0], a); k += 1
        with open(RESULTS, 'a', encoding='utf-8') as f: f.write(json.dumps(x) + '\n')
        rest = len(J) - 1 + later; print('%s  %-9s %-8s %-8s lr %-6g seed %-3d  score %6.1f  W2 %9.3g  %4.0fs | %d runs left, about %.1f h' % (time.strftime('%H:%M'), *J[0], 100 * (x['J_tail'] - x['ref_random']) / (x['ref_greedy'] - x['ref_random']), x['w2'], x['sec'], rest, rest * (time.time() - t0) / k / 3600), flush=True)
    summary(a); print('All runs finished.')
if __name__ == '__main__': main()
