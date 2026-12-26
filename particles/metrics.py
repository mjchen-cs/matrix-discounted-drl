"""Adapted metric D_Gamma^2 = sum_j kappa^-j D_0^2(Gamma^j ., Gamma^j .), D_0 = energy distance (beta=1)."""
import numpy as np

def spectral_radius(G):
    return max(abs(np.linalg.eigvals(G)))

def default_kappa(G):
    return spectral_radius(G) ** (2 / 3)          # minimiser of the rate constant, beta=1

def powers(G, kappa, tol=1e-2, jmax=400):
    """List of (weight, Gamma^j), truncated once kappa^-j ||Gamma^j|| < tol * running sum."""
    out, P, tot = [], np.eye(len(G)), 0.0
    for j in range(jmax):
        w = kappa ** (-j) * np.linalg.norm(P, 2)
        tot += w
        out.append((kappa ** (-j), P.copy()))
        if j > 2 and w < tol * tot:
            break
        P = G @ P
    return out

def energy_grad(Z, Y, eps=1e-9):
    """Gradient of the energy distance^2 in particles Z. Shapes: (..., N, d), (..., M, d)."""
    def pull(A, B):
        diff = A[..., :, None, :] - B[..., None, :, :]
        return (diff / (np.sqrt((diff ** 2).sum(-1, keepdims=True)) + eps)).mean(-2)
    return 2 * (pull(Z, Y) - pull(Z, Z)) / Z.shape[-2]

def adapted_grad(Z, Y, pw):
    W = np.stack([P for _, P in pw]); c = np.array([w for w, _ in pw])
    ZW = np.einsum('jab,snb->jsna', W, Z); YW = np.einsum('jab,snb->jsna', W, Y)
    return np.einsum('j,jsna,jab->snb', c, energy_grad(ZW, YW), W)

def adapted_grad_sampled(Z, Y, pw, rng, m=4):
    """Unbiased estimate of adapted_grad from m sampled powers; cost independent of the truncation level."""
    q = np.array([w * np.linalg.norm(P, 2) for w, P in pw]); q /= q.sum()
    ids = rng.choice(len(pw), m, p=q)
    return adapted_grad(Z, Y, [(pw[i][0] / (m * q[i]), pw[i][1]) for i in ids])

def maxslice_grad(Z, Y, rng, n_dir=64):
    """Max-sliced Cramer: best of n_dir random directions (per state)."""
    U = rng.normal(size=(n_dir, Z.shape[-1])); U /= np.linalg.norm(U, axis=1, keepdims=True)
    z = np.moveaxis(Z @ U.T, -1, 0)[..., None]; y = np.moveaxis(Y @ U.T, -1, 0)[..., None]
    m = lambda a, b: np.abs(a - np.swapaxes(b, -1, -2)).mean((-1, -2))
    best = (2 * m(z, y) - m(z, z) - m(y, y)).argmax(0)
    u = U[best]                                     # (S, d)
    zz = np.einsum('snd,sd->sn', Z, u)[..., None]; yy = np.einsum('snd,sd->sn', Y, u)[..., None]
    return energy_grad(zz, yy) * u[:, None, :]
