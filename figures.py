"""All figures of the main text from the stored results. Usage: python figures.py OUTDIR [teaser overview theory curves ablation]"""
import collections, json, os, sys
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

out = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__))
C = {'adapted': '#2a78d6', 'energy': '#eb6834', 'maxslice': '#1baf7a'}
NAME = {'adapted': 'Adapted (ours)', 'energy': 'Energy', 'maxslice': 'Max-sliced'}
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.titlesize': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'legend.fontsize': 7.5, 'axes.linewidth': .8, 'axes.grid': True, 'grid.color': '#d9d9d9', 'grid.linewidth': .5, 'grid.linestyle': '--', 'axes.axisbelow': True,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'lines.linewidth': 1.5, 'pdf.fonttype': 42})
rd = lambda f: json.load(open(os.path.join(here, f)))
rl = lambda f: [json.loads(l) for l in open(os.path.join(here, f), encoding='utf-8')]
save = lambda fig, n: fig.savefig(os.path.join(out, n + '.pdf'), bbox_inches='tight', pad_inches=.02)
pix = rl('pixel/results.jsonl')
ref = lambda g: np.mean([x['ref'] for x in pix if x['gamma'] == g and x['seed'] < 100])


def energy2(X, Y):
    d = lambda A, B: np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)).mean(); return 2 * d(X, Y) - d(X, X) - d(Y, Y)


def teaser():
    fig, ax = plt.subplots(1, 2, figsize=(3.35, 1.75), gridspec_kw=dict(width_ratios=[1, 1.15]))
    a = ax[0]; g = np.random.default_rng(0); s = 6 * g.normal(size=70); X = np.c_[0 * s, s]; Y = np.c_[0 * s + 1, 6 * g.normal(size=70)]
    a.plot(X[:, 0] + .07 * g.normal(size=70), X[:, 1], 'o', ms=2.2, mew=0, color='#7a5195', alpha=.6); a.plot(Y[:, 0] + .07 * g.normal(size=70), Y[:, 1], 'o', ms=2.2, mew=0, color='#e0a100', alpha=.7)
    a.plot([2.6], [0], 'o', ms=5, color='#7a5195'); a.plot([3.1], [0], 'o', ms=5, color='#e0a100')
    a.add_patch(FancyArrowPatch((1.35, 0), (2.4, 0), arrowstyle='-|>', mutation_scale=9, color='k', lw=1)); a.text(1.87, 1.6, '$\\Gamma$', ha='center', fontsize=10)
    g = np.linspace(-4, 4, 1600); w = np.exp(-g * g / 2); w /= w.sum(); q = lambda o: w @ np.hypot(o, 6 * (g[:, None] - g[None])) @ w; b = 2 * (q(1.) - q(0.)); print('squared energy distance before, after:', round(b, 3), 1.)
    a.text(.5, 19.5, '$D_0^2=%.2f$' % b, ha='center'); a.text(2.85, 3.2, '$D_0^2=1$', ha='center'); a.set(xlim=(-.5, 3.75), ylim=(-19, 26), xticks=[], yticks=[]); a.grid(False); a.set_title('(a) Effect of a discount')
    a = ax[1]; D = collections.defaultdict(list)
    for x in pix:
        if x['gamma'] == 'nonnormal' and x['coords'] == 'original' and x['lr'] == 1e-4 and x['seed'] >= 100: D[x['method']].append([p[1] for p in x['curve']]); t = [p[0] for p in x['curve']]
    for m in ('energy', 'maxslice', 'adapted'): assert len(D[m]) == 2; a.loglog(t, np.mean(D[m], 0), color=C[m], marker='o', ms=2.5, label=NAME[m])
    a.axhline(ref('nonnormal'), color='k', lw=.8, ls=':'); a.set(xlabel='Training steps', ylabel='$W_2$ error', ylim=(.3, 3e5)); a.legend(loc='upper left', frameon=False, handlelength=1.4, labelspacing=.2, borderaxespad=.2); a.set_title('(b) Training from pixels')
    fig.tight_layout(pad=.3, w_pad=.6); save(fig, 'fig_teaser')


def overview():
    fig = plt.figure(figsize=(6.9, 1.8)); gs = fig.add_gridspec(1, 3, width_ratios=[1.45, .95, 1.6], wspace=.26)
    a = fig.add_subplot(gs[0]); a.axis('off'); a.set(xlim=(-.1, 10.1), ylim=(-.4, 10)); a.set_title('(a) Which metric for a given $\\Gamma$?')
    def box(x, y, w, h, t, fc, ec): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05,rounding_size=.35', fc=fc, ec=ec, lw=.9)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=6.8, linespacing=1.15)
    def arr(p, q, t='', dx=0, dy=0): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, color='#444444', lw=.9)); a.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, t, fontsize=7, ha='center', va='center', style='italic')
    box(.1, 7.4, 3.3, 2, '$\\rho(\\Gamma)<1$ ?', '#f2f2f2', '#666666'); box(.1, 3.7, 3.3, 2, '$r(\\Gamma)<1$ ?', '#f2f2f2', '#666666')
    box(4.9, 7.4, 5, 2, 'no contraction\n(Corollary 5.2)', '#fbe3e0', '#c0392b'); box(4.9, 3.7, 5, 2, 'energy distance\nof $PZ$ (Theorem 4.2)', '#fdebdf', C['energy']); box(.1, 0, 9.8, 2, 'adapted metric $D_\\Gamma$, valid in both cases\n(Theorem 5.1)', '#e2edfa', C['adapted'])
    arr((3.55, 8.4), (4.8, 8.4), 'no', dy=.7); arr((1.75, 7.25), (1.75, 5.85), 'yes', dx=.8); arr((3.55, 4.7), (4.8, 4.7), 'yes', dy=.7); arr((1.75, 3.55), (1.75, 2.15), 'no', dx=.7)
    a = fig.add_subplot(gs[1]); g = np.linspace(0, 1, 300); a.fill_between(g, g ** 2, g, color=C['energy'], alpha=.28, lw=0); a.fill_between(g, 0, g ** 2, color=C['adapted'], alpha=.22, lw=0); a.plot(g, g ** 2, color='k', lw=1.2); a.plot(g, g, color='#666666', lw=.8)
    a.text(.93, .37, '$D_\\Gamma$\nonly', ha='right', va='center', fontsize=7.5); a.annotate('energy in\nsome $P$', (.55, .42), (.05, .68), fontsize=7.5, arrowprops=dict(arrowstyle='-', lw=.7)); a.text(.4, .05, '$r(\\Gamma)=1$', fontsize=7.5)
    a.set(xlim=(0, 1), ylim=(0, 1), xlabel='$\\gamma_1$', ylabel='$\\gamma_2$', xticks=[0, .5, 1], yticks=[0, .5, 1]); a.set_title('(b) $\\Gamma=\\mathrm{diag}(\\gamma_1,\\gamma_2)$'); a.set_aspect('equal')
    a = fig.add_subplot(gs[2]); a.axis('off'); a.set(xlim=(-1.2, 13.2), ylim=(-3.3, 3.6)); a.set_title('(c) $D_\\Gamma$ compares two laws under all powers of $\\Gamma$')
    G = np.array([[.8, .55], [0, .55]]); r = np.random.default_rng(3); n = 60; X = r.normal(size=(n, 2)) * [.35, .8]; Y = X[r.permutation(n)] + [.75, .15]; M = np.eye(2)
    for j in range(4):
        for Z, c in ((X, '#7a5195'), (Y, '#e0a100')): q = Z @ M.T; a.plot(q[:, 0] + 3.9 * j, q[:, 1], 'o', ms=2, mew=0, alpha=.7, color=c)
        a.text(3.9 * j + .35, -3.1, ('$D_0^2$', '$+\\;\\kappa^{-1}D_0^2$', '$+\\;\\kappa^{-2}D_0^2$', '$+\\;\\kappa^{-3}D_0^2+\\cdots$')[j], ha='center', fontsize=7)
        if j < 3: a.add_patch(FancyArrowPatch((3.9 * j + 1.4, 2.6), (3.9 * j + 2.9, 2.6), arrowstyle='-|>', mutation_scale=7, color='#444444', lw=.9)); a.text(3.9 * j + 2.15, 2.85, '$\\Gamma$', ha='center', fontsize=8)
        M = M @ G
    save(fig, 'fig_overview')


def theory():
    P, T = rd('particles/rate_projection.json'), rd('particles/threshold.json'); fig, ax = plt.subplots(1, 4, figsize=(6.9, 1.75)); a = ax[0]
    for k, c, l in (('rate_scalar', '#555555', '$\\Gamma=0.9I$'), ('rate_nonnormal', C['adapted'], 'non-normal $\\Gamma$')): t, e = np.array(P[k]['T']), np.array(P[k]['err']); a.loglog(t, e / e[0], color=c, marker='o', ms=2.5, label=l)
    a.loglog([3e3, 1e5], [6e-1, 1.8e-2], color='k', lw=.8, ls='--'); a.text(6e3, 4.5e-1, 'slope $-1$', fontsize=7.5); a.set(xlabel='TD steps $T$', ylabel='Relative error'); a.legend(frameon=False, loc='lower left', handlelength=1.2, borderaxespad=.1); a.set_title('(a) Tabular TD')
    a = ax[1]
    for k in ('energy', 'adapted'): y = np.array(P['projection'][k]['trace']); a.semilogy(y / y[0], color=C[k], label=NAME[k])
    a.set(xlabel='Iteration', ylabel='Coefficient error'); a.legend(frameon=False, loc='upper left', handlelength=1.2, borderaxespad=.1); a.set_ylim(top=1e8); a.set_title('(b) Projected iteration')
    a = ax[2]; S = T['sweep']; g = np.linspace(.3, .9, 200); a.axhline(1, color='k', lw=.8, ls='--'); a.plot(g, (.81 / g) ** .5, color='k', lw=1.2, label='$r(\\Gamma)$')
    for n, m, al in (('small', 'v', .35), ('medium', 's', .6), ('large', 'o', 1.)): x = [s for s in S if s['grid'] == n]; a.plot([s['g2'] for s in x], [s['energy'] for s in x], m, color=C['energy'], ms=2.8, alpha=al, mew=0, label='%d atoms' % x[0]['atoms'])
    x = [s for s in S if 'adapted' in s]; a.plot([s['g2'] for s in x], [s['adapted'] for s in x], 'D', color=C['adapted'], ms=2.5, mew=0); a.text(.31, .87, 'adapted', fontsize=7.5)
    a.legend(frameon=False, loc='upper right', handlelength=1, labelspacing=.15, borderaxespad=.1, handletextpad=.4); a.set(xlabel='$\\gamma_2$', ylabel='Expansion factor', ylim=(.82, 1.75)); a.set_title('(c) $\\Gamma=\\mathrm{diag}(0.9,\\gamma_2)$')
    a = ax[3]; R = T['random']; a.plot([.75, 1.7], [.75, 1.7], color='k', lw=1.2); a.axhline(1, color='k', lw=.8, ls='--'); a.axvline(1, color='k', lw=.8, ls='--'); a.plot([s['r'] for s in R], [s['energy'] for s in R], 'o', color=C['energy'], ms=2.8, mew=0, alpha=.8)
    a.set(xlabel='$r(\\Gamma)$', ylabel='Expansion factor', xlim=(.75, 1.7), ylim=(.72, 1.7)); a.set_title('(d) 100 random $\\Gamma$'); fig.tight_layout(pad=.3, w_pad=.7); save(fig, 'fig_theory')


def chosen(rows):
    T = collections.defaultdict(lambda: collections.defaultdict(list)); [T[x['gamma'], x['method'], x['coords']][x['lr']].append(x['w2']) for x in rows if x['seed'] >= 100]; return {c: min(v, key=lambda l: np.mean(v[l])) for c, v in T.items()}


def curves():
    fig, ax = plt.subplots(1, 4, figsize=(6.9, 1.85)); a = ax[0]; L = rl('particles/diverge.jsonl')
    for m in C:
        D = collections.defaultdict(list); [D[x['steps']].append(x['w2']) for x in L if x['method'] == m + '-raw' and x['lr'] == 3e-4 and x['seed'] >= 200]
        n = sorted(D); y = np.array([D[k] for k in n]); assert y.shape == (4, 3); a.loglog(n, y.mean(1), color=C[m], marker='o', ms=2.5); a.fill_between(n, y.min(1), y.max(1), color=C[m], alpha=.18, lw=0)
    a.axhline(1.13, color='k', lw=.8, ls=':'); a.set_xticks([500, 1000, 2000, 4000], ['500', '1k', '2k', '4k']); a.minorticks_off(); a.set_title('(a) Symbolic, non-normal'); a.set_ylabel('$W_2$ error'); best = chosen(pix)
    for a, g, t in zip(ax[1:], ('scalar', 'diagonal', 'nonnormal'), ('(b) Pixels, scalar', '(c) Pixels, diagonal', '(d) Pixels, non-normal')):
        D = collections.defaultdict(list); [D[x['method'], x['coords']].append(x['curve']) for x in pix if x['gamma'] == g and x['seed'] < 100 and x['lr'] == best[g, x['method'], x['coords']]]
        for (m, c), v in sorted(D.items()):
            assert len(v) == 5; v = np.array(v); a.loglog(v[0, :, 0], v[:, :, 1].mean(0), color=C[m], ls='-' if c == 'original' or g == 'scalar' else '--'); a.fill_between(v[0, :, 0], v[:, :, 1].min(0), v[:, :, 1].max(0), color=C[m], alpha=.13, lw=0)
        a.axhline(ref(g), color='k', lw=.8, ls=':'); a.set_title(t)
    for a in ax: a.set_xlabel('Training steps')
    h = [Line2D([], [], color=C[m], lw=2, label=NAME[m]) for m in C] + [Line2D([], [], color='#444444', ls=s, label=l) for l, s in (('original coordinates', '-'), ('balanced coordinates', '--'), ('Monte Carlo reference', ':'))]
    fig.legend(handles=h, ncol=6, loc='upper center', frameon=False, columnspacing=1.2, handlelength=1.6, bbox_to_anchor=(.5, 1.03)); fig.tight_layout(pad=.3, w_pad=.5, rect=(0, 0, 1, .93)); save(fig, 'fig_results')


def ablation():
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 1.6)); a = ax[0]; T = collections.defaultdict(list)
    for x in pix:
        if x['gamma'] == 'nonnormal' and x['coords'] == 'original' and x['seed'] >= 100: T[x['method'], x['lr']].append(x['w2'])
    for m in C: l = sorted(k[1] for k in T if k[0] == m); assert all(len(T[m, v]) == 2 for v in l); a.loglog(l, [np.mean(T[m, v]) for v in l], color=C[m], marker='o', ms=3, label=NAME[m])
    a.axhline(ref('nonnormal'), color='k', lw=.8, ls=':'); a.set(xlabel='Learning rate', ylabel='$W_2$ error'); a.legend(frameon=False, loc='upper left', handlelength=1.2, borderaxespad=.1, labelspacing=.2); a.set_title('(a) Learning rate')
    a = ax[1]; K = collections.defaultdict(dict); star = .8 ** (2 / 3)
    for x in rl('particles/kappa_sweep.jsonl') + rl('particles/kappa_chain.jsonl'):
        if x['method'] == 'adapted' and x['m'] == 'all' and x['seed'] < 100: K[x['kappa'] or star][x['seed']] = x['w2']
    E = np.array([x['w2'] for x in rl('particles/kappa_chain.jsonl') if x['method'] == 'energy']); k = sorted(K); assert len(E) == 10 and all(len(K[v]) == 10 for v in k), {v: len(K[v]) for v in k}
    y = np.array([[K[v][s] for s in range(10)] for v in k]); a.errorbar(k, y.mean(1), y.std(1, ddof=1) / 10 ** .5, color=C['adapted'], marker='o', ms=3, capsize=2, label=NAME['adapted']); a.axhline(E.mean(), color=C['energy'], label=NAME['energy'])
    print({round(v, 3): (round(r.mean(), 2), round(r.std(ddof=1) / 10 ** .5, 2)) for v, r in zip(k, y)}, 'energy', round(E.mean(), 2)); a.set(xlabel='$\\kappa$', ylabel='$W_2$ error'); a.legend(frameon=False, loc='upper right', handlelength=1.2, borderaxespad=.1); a.set_title('(b) Weight $\\kappa$')
    a = ax[2]; x = np.arange(3); u, v = (1.6, 2.9, 5.5), (6.5, 32, 60)                 # measured by particles/pairwise.py
    for d, h, c, l in ((-.19, u, C['adapted'], 'Algorithm 1'), (.19, v, '#a9a9a9', 'all powers')):
        a.bar(x + d, h, .34, color=c, label=l)
        for i in range(3): a.text(x[i] + d, h[i] * 1.08, '%g' % h[i], ha='center', fontsize=7)
    a.axhline(1, color=C['energy'], lw=1.2); a.set_yscale('log'); a.set(ylim=(.8, 200), xlabel='Particles', ylabel='Relative time'); a.set_xticks(x, ['32', '128', '500']); a.grid(False, axis='x'); a.legend(frameon=False, loc='upper left', ncol=2, handlelength=1.2, borderaxespad=.1, columnspacing=1); a.set_title('(c) Cost of one gradient')
    fig.tight_layout(pad=.3, w_pad=1.2); save(fig, 'fig_ablation')


if __name__ == '__main__':
    for f in [globals()[n] for n in sys.argv[2:]] or (teaser, overview, theory, curves, ablation): f()
