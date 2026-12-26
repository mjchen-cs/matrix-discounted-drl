"""Appendix figures: fig_obs.pdf and fig_control.pdf from the stored runs. Usage: python appendix_figures.py OUTDIR"""
import collections, json, os, sys
import numpy as np, torch, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import pixel_maze as pm

INK, MUT, GRID = '#0b0b0b', '#52514e', '#e1e0d9'
COLOR = {'adapted': '#2a78d6', 'energy': '#eb6834', 'maxslice': '#1baf7a'}; NAME = {'adapted': 'Adapted (ours)', 'energy': 'Energy', 'maxslice': 'Max-sliced'}
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.linewidth': .8, 'grid.linestyle': '--', 'xtick.direction': 'in', 'ytick.direction': 'in', 'pdf.fonttype': 42})
out = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__))
load = lambda f: [json.loads(l) for l in open(os.path.join(here, f), encoding='utf-8')]

obs = pm.tables(torch.device('cpu'), True)[2]; fig, ax = plt.subplots(1, 3, figsize=(5.4, 2.1))
for a, (cell, left, t) in zip(ax, ((pm.START, 15, 'start, all rewards left'), (2 * 7 + 1, 14, 'first reward collected'), (3 * 7 + 4, 6, 'two rewards left'))):
    a.imshow(obs[cell, left].permute(1, 2, 0).numpy(), interpolation='nearest'); a.set_title(t, fontsize=8); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(True); s.set_color(MUT)
fig.tight_layout(pad=.4); fig.savefig(out + '/fig_obs.pdf')

def curves(rows, key, score, axes, titles, styles, best):
    """rows: evaluation runs. One line per method and coordinate system: mean over seeds, band from the lowest to the highest seed."""
    D = collections.defaultdict(list); [D[key(x)].append(x) for x in rows]
    for a, g in zip(axes, titles):
        a.grid(color=GRID, lw=.5); a.set_axisbelow(True); a.set_title(titles[g], fontsize=8)
        for (gg, m, c, lr), v in sorted(D.items()):
            if gg != g or best[gg, m, c] != lr: continue
            assert len(v) == 5, (gg, m, c, lr, len(v))
            t = [p[0] for p in v[0]['curve']]; y = np.array([[score(x, p) for p in x['curve']] for x in v])
            a.plot(t, y.mean(0), color=COLOR[m], lw=1.6, ls=styles[c]); a.fill_between(t, y.min(0), y.max(0), color=COLOR[m], alpha=.12, lw=0)

def legend(fig, second):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COLOR[m], lw=2, label=NAME[m]) for m in COLOR] + [Line2D([], [], color=MUT, lw=1.4, ls=s, label=l) for l, s in (('original coordinates', '-'), (second, '--'))]
    fig.legend(handles=h, ncol=5, loc='lower center', frameon=False, fontsize=7.5)

def chosen(rows, val, pick):
    T = collections.defaultdict(lambda: collections.defaultdict(list)); [T[x['gamma'], x['method'], x['coords']][x['lr']].append(x[val]) for x in rows if x['seed'] >= 100]
    return {c: pick(v, key=lambda l: np.mean(v[l])) for c, v in T.items()}

key = lambda x: (x['gamma'], x['method'], x['coords'], x['lr'])
L = [x for x in load('control.jsonl') if x['gamma'] == 'shear']; fig, ax = plt.subplots(1, 3, figsize=(6.7, 2.5), sharey=True); best = chosen(L, 'J_tail', max)
sc = lambda x, p: 100 * (p[1] - x['ref_random']) / (x['ref_greedy'] - x['ref_random'])
for a, m in zip(ax, COLOR):
    curves([x for x in L if x['seed'] < 100 and x['method'] == m], key, sc, [a], {'shear': NAME[m]}, {'original': '-', 'adjusted': '--'}, best); a.set_xlabel('training steps'); a.axhline(100, color=INK, lw=.8, ls=':'); a.set_xticks([0, 5000, 10000, 15000], ['0', '5k', '10k', '15k'])
ax[0].set_ylabel('score'); legend(fig, 'adjusted coordinates'); fig.tight_layout(pad=.4, rect=(0, .09, 1, 1)); fig.savefig(out + '/fig_control.pdf')
