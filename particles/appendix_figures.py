"""Appendix figures: fig_region.pdf (when coordinates suffice, d = 2) and fig_markov.pdf. Usage: python appendix_figures.py OUTDIR"""
import json, sys
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

BLUE, SEC, INK, MUT, GRID = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e1e0d9'
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.linewidth': .8, 'grid.linestyle': '--', 'xtick.direction': 'in', 'ytick.direction': 'in', 'pdf.fonttype': 42})
out = sys.argv[1]

# region: Gamma = diag(g1, g2) with g2 <= g1; coordinates exist iff g2 > g1^(1 + beta)
fig, a = plt.subplots(figsize=(3.6, 2.9)); g = np.linspace(0, 1, 400)
a.fill_between(g, g ** 2, g, color=BLUE, alpha=.18, lw=0)
for beta, ls in ((.5, ':'), (1., '-'), (1.99, '--')):
    a.plot(g, g ** (1 + beta), color=BLUE, lw=1.6, ls=ls, label={.5: '$\\beta=0.5$', 1.: '$\\beta=1$', 1.99: '$\\beta\\to2$'}[beta])
a.plot(g, g, color=MUT, lw=.8)
a.text(.47, .53, 'equal horizons', rotation=38, color=MUT, fontsize=7, ha='center')
a.text(.76, .17, 'no coordinates\nfor any $\\beta$', color=INK, fontsize=7, ha='center')
a.set(xlabel='larger discount $\\gamma_1$', ylabel='smaller discount $\\gamma_2$', xlim=(0, 1), ylim=(0, 1)); a.legend(frameon=False, fontsize=7, loc='upper left')
fig.tight_layout(pad=.4); fig.savefig(out + '/fig_region.pdf')

D = json.load(open('markov_rate.json')); fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3))
for a, k, t in zip(ax, ('scalar', 'nonnormal'), ('$\\Gamma=0.9I$', '$\\Gamma=0.8I+0.8N$')):
    a.grid(color=GRID, lw=.5); a.set_axisbelow(True)
    for m, c, l in (('iid', BLUE, 'independent samples'), ('trajectory', SEC, 'one trajectory')):
        x = D[k + '_' + m]; a.loglog(x['T'], x['err'], color=c, lw=2, marker='o', ms=3, label='%s, slope $%.2f$' % (l, x['slope']))
    a.set_title(t, fontsize=8); a.set(xlabel='TD steps $T$', ylabel='mean error $e_T$'); a.legend(frameon=False, fontsize=7, loc='lower left')
fig.tight_layout(pad=.4, w_pad=1.5); fig.savefig(out + '/fig_markov.pdf')

# neural critic on the constructed problem: fixed signed measures (22 coordinate systems, 3 seeds) and trained ones (4 systems)
D, L = json.load(open('neural_problem.json')), json.load(open('neural_checks_learned.json')); fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3))
for r in D['rows']:
    if (r['opt'], r['lr']) == ('adam', 1e-3): ax[0].semilogy(np.linspace(0, D['steps'], len(r['rms'])), r['rms'], color=dict(energy=SEC, adapted=BLUE)[r['method']], lw=.6, alpha=.6)
for r in L:
    if r['lr'] == 1e-3: ax[1].semilogy(np.linspace(0, 3000, len(r['norm'])), r['norm'], color=dict(energy=SEC, adapted=BLUE)[r['method']], lw=1.2)
for a, t, y in zip(ax, ('fixed signed measures', 'trained signed measures'), ('rms of $\\phi$', 'error norm')):
    a.grid(color=GRID, lw=.5); a.set_axisbelow(True); a.set_title(t, fontsize=8); a.set(xlabel='training steps', ylabel=y)
    a.plot([], [], color=SEC, label='Energy'); a.plot([], [], color=BLUE, label='Adapted (ours)')
ax[0].legend(frameon=False, fontsize=7, loc='center right'); fig.tight_layout(pad=.4, w_pad=1.5); fig.savefig(out + '/fig_neural.pdf')
