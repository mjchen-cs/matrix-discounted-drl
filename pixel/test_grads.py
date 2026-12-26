"""Checks the PyTorch gradients against the NumPy reference: unbiased sampled powers, energy gradient, sorted Cramer distance."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'particles'))
import numpy as np, torch, pixel_maze as pm
g = torch.Generator().manual_seed(0); Z = torch.randn(2, 24, 4, generator=g); Y = torch.randn(2, 24, 4, generator=g) + 1; G = pm.discount('nonnormal'); A = pm.Adapted(G, torch.device('cpu'))
from metrics import powers, adapted_grad, energy_grad
assert abs(energy_grad(Z.numpy().astype(float), Y.numpy().astype(float)) - pm.energy_grad(Z, Y).numpy()).max() < 1e-6
f = adapted_grad(Z.numpy().astype(float), Y.numpy().astype(float), powers(G, .99)); S = torch.stack([A(Z, Y, g) for _ in range(6000)]); z = (S.mean(0).numpy() - f) / (S.std(0).numpy() / 6000 ** .5)
print('J', len(A.W), 'unbiased: max |z|', abs(z).max(), 'of', z.size, 'rms z', (z ** 2).mean() ** .5)
u = torch.randn(1, 1, 4); u /= u.norm(); z1, y1 = (Z[:1] * u).sum(-1), (Y[:1] * u).sum(-1); v, o = torch.cat([z1, y1], 1).sort(1); s = torch.where(o < 24, 1., -1.).cumsum(1) / 24
d = lambda a, b: (a[0][:, None] - b[0][None]).abs().mean(); print('cramer', float(2 * (s[:, :-1] ** 2 * v.diff(dim=1)).sum()), 'energy', float(2 * d(z1, y1) - d(z1, z1) - d(y1, y1)))
