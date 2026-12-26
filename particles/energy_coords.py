"""Checks for the theorem on coordinates: exact Lipschitz constant of Gamma# under the energy distance, r = sqrt(rho^(d+beta)/|det|), and a one-parameter class that diverges."""
import numpy as np
from scipy import integrate
N4 = np.diag(np.ones(3), 1); N10 = np.diag(np.ones(9), 1); N5 = np.diag(np.ones(4), 1)
C = {'maze diagonal': np.diag(np.linspace(.95, .3, 4)), 'maze non-normal': .8*np.eye(4)+.8*N4, 'small chain non-normal': .8*np.eye(5)+.8*N5, 'chain10 diagonal': np.diag(np.linspace(.95, .3, 10)), 'chain10 non-normal': .8*np.eye(10)+.4*N10, 'scalar .9, d=4': .9*np.eye(4)}
def bal(G): b = np.linalg.solve(np.eye(len(G))-abs(G), np.ones(len(G))); return G*b/b[:, None]
def lip2(G, b=1.): return np.linalg.norm(G, 2)**(len(G)+b)/abs(np.linalg.det(G))
for k, G in C.items():
    d = len(G); r = max(abs(np.linalg.eigvals(G))) if 'non' not in k else .8
    print('%-24s r^2 %.3g  L^2 original %.3g balanced %.3g | r^2 for beta->2 %.3g' % (k, r**(d+1)/abs(np.linalg.det(G)), lip2(G), lip2(bal(G)), r**(d+2)/abs(np.linalg.det(G))))
# d=2: (1) energy_distance ratio of explicit mixtures against L^2 in the spectral form
def ratio(G, v, w, beta=1., n=1200):
    """bump at +-v of width w; Rayleigh quotients |A f|^2/|f|^2 by quadrature in log-polar coordinates"""
    t = np.linspace(-np.pi, np.pi, 2*n, endpoint=False); s = np.linspace(-9, 9, n); T, S = np.meshgrid(t, s); R = np.exp(S); U = np.stack([R*np.cos(T), R*np.sin(T)], -1); J = R**(-beta)
    f = lambda X: np.exp(-((X-v)**2).sum(-1)/2/w**2)+np.exp(-((X+v)**2).sum(-1)/2/w**2); F, A = f(U), f(U@G); return (A*A*J).sum()/(F*F*J).sum()
for G in (np.diag([.9, .6]), np.array([[.8, .5], [0, .7]])):
    v = np.linalg.svd(G.T)[0][:, 0]
    print('d=2 L^2 = %.4f, quotients for shrinking bumps' % lip2(G), [round(ratio(G, v, w), 4) for w in (.3, .1, .05, .03)])
# (2) d=2, diag(.95,.5): r^2 = .95^3/.475 = 1.805. One direction h with <h, A h> > |h|^2 and the resulting scalar iteration
G = np.diag([.95, .5]); r2 = .95**3/.475
def form(K, w, beta=1., n=1500):
    """h_hat = sum_{k<K} c_k * bump around +-(.95^k, 0), anisotropic so that A maps bumps near each other"""
    t = np.linspace(-np.pi, np.pi, 4*n, endpoint=False); s = np.linspace(-8, 3, n); T, S = np.meshgrid(t, s); R = np.exp(S); x, y = R*np.cos(T), R*np.sin(T); J = R**(-beta)
    f = lambda x, y: np.exp(-(np.log(abs(x)+1e-300)/(K*.05))**2/2)*abs(x)**p*np.exp(-(y/(w*abs(x)+1e-300))**2/2)      # even, smooth away from x = 0
    F, A = f(x, y), f(x*.95, y*.5); return (F*A*J).sum()/(F*F*J).sum()
best = 0
for K in (10, 20, 40):
    for w in (.1, .3, 1.):
        for p in (.5, 1., 1.5, 2.): v = form(K, w); best = max(best, v); 
print('diag(.95,.5): r = %.4f, best <h,Ah>/<h,h> found = %.4f' % (r2**.5, best))
