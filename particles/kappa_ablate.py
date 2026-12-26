"""Tuning-seed ablation: all powers with the rate-optimal kappa."""
import json
from multiprocessing import Pool
from kappa_final import f
if __name__ == '__main__':
    with Pool(4) as p, open('kappa_ablate.jsonl', 'w') as o:
        for r in p.map(f, [('chain', 'adapted', None, 'all', lr, s) for lr in (.1, .3) for s in (100, 101)], chunksize=1): o.write(json.dumps(r) + '\n'); print(r['lr'], r['seed'], r['J'], round(r['w2'], 2))
