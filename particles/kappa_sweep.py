"""Ablation of kappa on the 5-state chain with non-normal Gamma, all powers, evaluation seeds 0-9. None is the rate-optimal kappa*.
Tuning runs (seeds 100-101, learning rates 0.1 and 0.3) prefer 0.3 for every kappa. Those for None, 0.97 and 0.99 are in
kappa_ablate.jsonl and kappa_tune.jsonl, and the evaluation runs for 0.99 are in kappa_chain.jsonl.
Appends to kappa_sweep.jsonl and skips finished runs."""
import json, os
from multiprocessing import Pool
import numpy as np
from kappa_final import f

if __name__ == '__main__':
    L = [json.loads(l) for l in open('kappa_sweep.jsonl')] if os.path.exists('kappa_sweep.jsonl') else []
    done = {(x['kappa'], x['lr'], x['seed']) for x in L}
    jobs = [(k, lr, s) for k in (.88, .93) for lr in (.1, .3) for s in (100, 101)] + [(k, .3, s) for s in range(10) for k in (None, .88, .93, .97)]
    with Pool(4) as p, open('kappa_sweep.jsonl', 'a') as o:
        for r in p.imap_unordered(f, [('chain', 'adapted', k, 'all', lr, s) for k, lr, s in jobs if (k, lr, s) not in done], chunksize=1): o.write(json.dumps(r) + '\n'); o.flush(); L.append(r)
    for k in (None, .88, .93, .97): v = [x['w2'] for x in L if x['kappa'] == k and x['seed'] < 100]; print(k, len(v), round(np.mean(v), 2), round(np.std(v, ddof=1) / len(v) ** .5, 2))
