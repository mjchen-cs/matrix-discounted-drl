"""Theorem on coordinates, part (iii): search for an explicit direction h with <h, A h> > |h|^2 for Gamma = diag(.95, .5)."""
import numpy as np
from scipy.optimize import minimize
# h_hat(x,y) = |x|^p exp(-(log|x|/s)^2/2) exp(-(y/(w|x|))^2/2); G = diag(.95,.5), beta = 1; coordinates x=e^a, y=x*z -> |u|^-3 du = e^{-a}(1+z^2)^{-3/2} da dz
def q(th, n=2001, g=(.95, .5)):
    p, s, w = th[0], np.exp(th[1]), np.exp(th[2]); a = np.linspace(-12*s-abs(p)*s*s*3, 12*s+abs(p)*s*s*3, n)[:, None]; z = np.sinh(np.linspace(-8, 8, n))[None]; dz = np.cosh(np.linspace(-8, 8, n))[None]
    f = lambda a, z: p*a-(a/s)**2/2-(z/w)**2/2
    J = -a-1.5*np.log1p(z*z)+np.log(dz); A = f(a+np.log(g[0]), z*g[1]/g[0]); F = f(a, z); m = (2*F+J).max(); return np.exp(F+A+J-m).sum()/np.exp(2*F+J-m).sum()
r = minimize(lambda t: -q(t, 401), [1., 0., -1.], method='Nelder-Mead', options=dict(maxiter=300)); print(r.x, 'n=1001', q(r.x, 1001), 'n=3001', q(r.x, 3001), 'r', (.95**3/.475)**.5)
for t in ([.5, 0., -2.], [.5, 1., -3.], [.5, 1., -5.]): print(t, q(t, 1501), q(t, 3001))
