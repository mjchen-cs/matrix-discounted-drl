"""Transitions and Monte Carlo returns of the uniform policy on MO-Gymnasium tasks.
Usage: python collect.py [task ...]. Writes data/<task>.npz with on-policy transitions and, for four start states, reward sequences."""
import sys, os, warnings; warnings.filterwarnings('ignore')
import multiprocessing as mp, numpy as np

TASKS = {'lunar': 'mo-lunar-lander-v3', 'reacher': 'mo-reacher-v5', 'mountaincar': 'mo-mountaincar-v0', 'hopper': 'mo-hopper-v5', 'cheetah': 'mo-halfcheetah-v5'}
STARTS, ROLLOUTS, HORIZON, TRANSITIONS = 4, 1024, 400, 200_000   # 0.97^400 = 5e-6

def rollouts(job):
    """Full trajectories without a time limit, cut at HORIZON. `starts` fixes the initial state, otherwise it is random."""
    import gymnasium, mo_gymnasium, warnings; warnings.filterwarnings('ignore'); gymnasium.logger.min_level = 40
    task, start, n, seed = job; env = mo_gymnasium.make(TASKS[task]).unwrapped; env.action_space.seed(seed); out = []; total = 0; k = 0
    while (total < n if start is None else k < n):
        s, _ = env.reset(seed=seed * 100_003 + k if start is None else start); k += 1; ep = []
        for _ in range(HORIZON):
            s2, r, term, _, _ = env.step(env.action_space.sample()); ep.append((s, r, s2, term)); s = s2; total += 1
            if term: break
        out.append([np.array(x, np.float32) for x in zip(*ep)])
    if start is None: return [np.concatenate(x) for x in zip(*out)]
    R = np.zeros((n, HORIZON, out[0][1].shape[1]), np.float32)
    for i, e in enumerate(out): R[i, :len(e[1])] = e[1]
    return out[0][0][0], R, max(abs(e[0][0] - out[0][0][0]).max() for e in out)

if __name__ == '__main__':
    os.makedirs('data', exist_ok=True)
    with mp.get_context('spawn').Pool(4) as pool:
        for task in sys.argv[1:] or TASKS:
            T = pool.map(rollouts, [(task, None, TRANSITIONS // 4, 1 + i) for i in range(4)]); T = [np.concatenate(x) for x in zip(*T)]
            M = pool.map(rollouts, [(task, i, ROLLOUTS // 4, 50 + 4 * i + j) for i in range(STARTS) for j in range(4)], chunksize=1)
            assert max(m[2] for m in M) == 0                                             # same start state in every rollout
            s0 = np.stack([M[4 * i][0] for i in range(STARTS)]); R = np.stack([np.concatenate([M[4 * i + j][1] for j in range(4)]) for i in range(STARTS)])
            np.savez_compressed('data/%s.npz' % task, s=T[0], r=T[1], s2=T[2], term=T[3], s0=s0, R=R); print(task, T[0].shape, R.shape, 'terminal rate %.4f' % T[3].mean(), flush=True)
