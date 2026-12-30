"""Checks for the optimal rate of tabular TD: exact leading term, variance identity, lower-bound instance, simulation.

Laws are represented by characteristic functions on the frequencies (Gamma^T)^j u, j <= J, on which the Bellman update is exact.
The energy distance is a weighted sum over u (beta = 1), the adapted metric adds the powers with weights kappa^-j.
Usage: python optimal_rate.py [simulate]   (writes optimal_rate.json)
"""
import json, os, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))


class Problem:
    """Outcome o of state s: probability p[s, o], reward r[s, o], next state n[s, o]."""
    def __init__(self, G, kappa, u, w, p, r, n):
        self.p, self.n, self.kappa, S = p, n, kappa, len(p); J = 1
        M = [np.eye(len(G))]
        while np.linalg.norm(M[-1], 2) * np.abs(u).max() * np.abs(r).max() / (1 - max(abs(np.linalg.eigvals(G)))) > 1e-7: M.append(G @ M[-1])
        U = np.array([u @ m for m in M]); self.J = len(M); self.W = w * kappa ** -np.arange(self.J)[:, None]; self.w0 = w
        self.ph = np.exp(1j * np.einsum('jud,sod->soju', U, r))
        self.P = np.zeros((S, S)); np.add.at(self.P, (np.arange(S)[:, None].repeat(p.shape[1], 1), n), p)
        a = np.linalg.eig(self.P.T); d = np.real(a[1][:, np.argmin(abs(a[0] - 1))]); self.d = d / d.sum()
        self.eta = self.solve(np.zeros((S,) + self.W.shape), last=1.)

    def push(self, x, j): return np.einsum('so,sou,sou->su', self.p, self.ph[:, :, j], x[self.n])

    def solve(self, y, last=0.):
        """x = y + (linear part of the Bellman operator) x."""
        x = np.zeros(y.shape, complex); nxt = np.full((len(y), y.shape[-1]), last, complex)
        for j in range(self.J - 1, -1, -1): nxt = x[:, j] = y[:, j] + self.push(nxt, j)
        return x

    def sq(self, x): return (np.abs(x) ** 2 * self.W).sum((-1, -2))

    def delta(self, s, o):
        e = np.concatenate([self.eta[self.n[s, o]][1:], np.ones((1, self.W.shape[1]))]); return self.ph[s, o] * e - self.eta[s]

    def report(self):
        S, O = self.p.shape; D = [[self.delta(s, o) for o in range(O)] for s in range(S)]; I = np.eye(S)
        sig = np.array([sum(self.p[s, o] * self.sq(D[s][o]) for o in range(O)) for s in range(S)]); lead = 0
        for s in range(S):
            for o in range(O):
                if self.p[s, o] > 0: y = np.zeros((S,) + self.W.shape, complex); y[s] = D[s][o]; lead += self.p[s, o] / self.d[s] * (self.d @ self.sq(self.solve(y)))
        q = 1 - np.abs(self.eta) ** 2; v = (q * self.W).sum((1, 2)); v0 = (q[:, 0] * self.w0).sum(1); k = self.kappa
        g = np.linalg.solve(I - k * self.P, sig); identity = v + k * np.linalg.solve(I - k * self.P, self.P @ v0)
        bound = 2 * S * (v.max() + k * v0.max() / (1 - k)) / (1 - k ** .5)
        return dict(lead=lead, bound=bound, identity_error=float(abs(g / identity - 1).max()))


def line(n=400, lo=1e-4, hi=1e4):
    """Quadrature on the line: sum w |phi - phi'|^2 is the energy distance with beta = 1."""
    t = np.linspace(np.log(lo), np.log(hi), n); u = np.exp(t); return u[:, None], 2 / np.pi * (t[1] - t[0]) / u


def hard(rho, m=4, eps=0., delta=None):
    """The lower-bound problem: m noisy states, two hubs m and m+1, scalar discount rho."""
    kappa = (1 + rho) / 2; h = 1 - rho; delta = delta or (1 - kappa) / 100; S = m + 2; p = np.zeros((S, m + 1)); r = np.zeros((S, m + 1, 1)); n = np.zeros((S, m + 1), int)
    for i in range(m):
        e = eps * (-1) ** i; p[i, :3] = 1 - h, h * (.5 + e), h * (.5 - e); n[i, :3] = i, m, m + 1; r[i, 1:3, 0] = 1, -1
    for i in (m, m + 1): p[i, 0] = 1 - delta; n[i, 0] = i; p[i, 1:] = delta / m; n[i, 1:] = range(m); r[i, :, 0] = 1 if i == m else -1
    u, w = line(); return Problem(np.array([[rho]]), kappa, u, w, p, r, n)


def random_problem(rng, S=6, rho=.8, kappa=None, nu=24):
    G = np.diag([rho, .3 * rho]) if rng.random() < .5 else np.array([[rho, 2 * rng.random()], [0, .4 * rho]]); kappa = kappa or (1 + rho) / 2
    u = rng.normal(size=(nu, 2)); u *= (np.exp(rng.uniform(-3, 2, nu)) / np.linalg.norm(u, axis=1))[:, None]; w = np.linalg.norm(u, axis=1) ** -1. / nu
    P = rng.dirichlet(np.ones(S) * .5, S); r = rng.uniform(-1, 1, (S, S, 2)) / 2 ** .5
    return Problem(G, kappa, u, w, P, r, np.tile(np.arange(S), (S, 1)))


def simulate(q, T, runs, rng, trajectory, c=10.):
    """Plain TD with constant step c T^(-2/3). Mean squared error of the average of the last T/2 iterates, times T."""
    S, O = q.p.shape; a = min(.5, c * T ** (-2 / 3)); one = np.ones((runs, 1, q.W.shape[1])); x = np.ones((runs, S) + q.W.shape, complex); avg = np.zeros_like(x); R = np.arange(runs); C = q.p.cumsum(1)
    s = rng.choice(S, runs, p=q.d)
    for t in range(T):
        if t >= T // 2: avg += x
        o = np.minimum((rng.random(runs)[:, None] > C[s]).sum(1), O - 1); nxt = q.n[s, o]
        x[R, s] = (1 - a) * x[R, s] + a * q.ph[s, o] * np.concatenate([x[R, nxt][:, 1:], one], 1)
        s = nxt if trajectory else rng.choice(S, runs, p=q.d)
    e = (np.abs(avg / (T - T // 2) - q.eta) ** 2 * q.W).sum((2, 3)) @ q.d; return T * e.mean(), T * e.std() / runs ** .5


def one_simulation(job):
    seed, T, trajectory = job; q = random_problem(np.random.default_rng(10 + seed), S=5, rho=.7, nu=16); L = q.report()
    m, se = simulate(q, T, 200, np.random.default_rng([seed, T, trajectory]), trajectory)
    return dict(seed=seed, T=T, trajectory=trajectory, error=m, se=se, lead=2 * L['lead'], bound=2 * L['bound'], d_min=q.d.min())


if __name__ == '__main__':
    f = os.path.join(here, 'optimal_rate.json'); out = json.load(open(f)) if os.path.exists(f) else {}
    rng = np.random.default_rng(0); R = [random_problem(rng, S=int(rng.integers(3, 9)), rho=rng.uniform(.3, .95)).report() for _ in range(100)]
    out['random'] = dict(identity_error=max(x['identity_error'] for x in R), largest_ratio=max(x['lead'] / x['bound'] for x in R)); print(out['random'])
    out['hard'] = []
    for rho in (.3, .5, .7, .8, .9, .95, .98, .99):
        x = hard(rho).report(); k = (1 + rho) / 2; V = k / (k - rho) / (1 - rho) ** 2; x = dict(rho=rho, lead=x['lead'] / 6 / V, bound=x['bound'] / 6 / V, identity_error=x['identity_error']); out['hard'].append(x); print(x, flush=True)
    if 'simulate' in sys.argv:
        from multiprocessing import Pool
        jobs = [(seed, T, tr) for T in (100000, 10000) for seed in range(3) for tr in (False, True)]
        with Pool(4) as pool: out['simulation'] = sorted(pool.imap(one_simulation, jobs), key=lambda x: (x['trajectory'], x['seed'], x['T']))
        for x in out['simulation']: print(x)
    json.dump(out, open(f, 'w'))
