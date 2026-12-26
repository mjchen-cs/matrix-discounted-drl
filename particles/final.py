"""Final runs: learning rate chosen per cell on tuning seeds 100-101 (tune.jsonl), evaluated on fresh seeds."""
import json, collections
import numpy as np
from multiprocessing import Pool
from particle_td import run

def best_lr(path='tune.jsonl'):
    D = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(path):
        x = json.loads(l); D[x['env'], x['gamma'], x['regime'], x['method']][x['lr']].append(x['w2'])
    return {k: min(v, key=lambda a: np.mean(v[a])) for k, v in D.items()}

if __name__ == '__main__':
    jobs = sorted(((*k, lr, s, 2000, 32) for k, lr in best_lr().items() for s in range(10)), key=lambda j: j[5])
    with Pool(4) as p, open('main.jsonl', 'w') as f:
        for x in p.imap(run, jobs): f.write(json.dumps({**x, 'steps': 2000}) + '\n'); f.flush()
