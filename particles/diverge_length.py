"""Error against training length: neural critic, symbolic maze, non-normal Gamma, original coordinates. Runs seeds 200-202 at one learning rate, appends to diverge.jsonl."""
import json, collections
import multiprocessing as mp
import numpy as np
from diverge import f
def main():
    L = [json.loads(l) for l in open('diverge.jsonl')]; done = {(x['method'], x['lr'], x['steps'], x['seed']) for x in L}
    jobs = [j for j in [(m, 3e-4, n, s) for s in (200, 201, 202) for n in (500, 1000, 2000, 4000) for m in ('energy-raw', 'maxslice-raw', 'adapted-raw')] if j not in done]
    with mp.get_context('spawn').Pool(4) as p, open('diverge.jsonl', 'a') as o:
        for r in p.imap_unordered(f, jobs, chunksize=1): o.write(json.dumps(r) + '\n'); o.flush(); L.append(r)
    for m in ('energy-raw', 'maxslice-raw', 'adapted-raw'):
        D = collections.defaultdict(list); [D[x['steps']].append(x['w2']) for x in L if x['method'] == m and x['lr'] == 3e-4 and x['seed'] >= 200]
        print(m, [(k, len(D[k]), round(np.mean(D[k]), 2), round(min(D[k]), 2), round(max(D[k]), 2)) for k in sorted(D)])
if __name__ == '__main__': main()
