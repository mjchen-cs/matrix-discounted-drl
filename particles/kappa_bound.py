"""The kappa that minimises the bound factor S/(1-sqrt(kappa))^2 for the non-normal discount of the 5-state chain, beta = 1."""
import numpy as np

G = .8 * np.eye(5) + .8 * np.eye(5, k=1)
n, M = [], np.eye(5)
for _ in range(2500): n.append(np.linalg.norm(M, 2)); M = G @ M
n = np.array(n); j = np.arange(len(n))
factor = lambda k: np.exp(np.log(n) - j * np.log(k)).sum() / (1 - np.sqrt(k)) ** 2
grid = np.linspace(.82, .995, 351); f = np.array([factor(k) for k in grid]); i = f.argmin(); k0 = .8 ** (2 / 3)
print('minimiser %.3f, factor %.3g; at rho^(2/3) = %.3f the factor is %.3g, ratio %.1f' % (grid[i], f[i], k0, factor(k0), factor(k0) / f[i]))
