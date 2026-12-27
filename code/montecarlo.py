"""Seeded Monte Carlo with the Dumitriu-Edelman tridiagonal models (beta = 1, 2, 4)."""
import numpy as np
from scipy.linalg import eigvalsh_tridiagonal


def sample(beta, N, samples, seed):
    rng = np.random.default_rng(seed)
    d = rng.standard_normal((samples, N))
    off = np.sqrt(rng.chisquare(beta * np.arange(N - 1, 0, -1), size=(samples, N - 1)) / 2)
    lam = np.empty((samples, N))
    for i in range(samples):
        lam[i] = eigvalsh_tridiagonal(d[i], off[i])
    return lam * np.sqrt(2.0 / (beta * N))


def variance(lam, t):
    """Estimate and standard error of Var sum exp(i t lambda)."""
    z = np.exp(1j * t * lam).sum(axis=1)
    d = np.abs(z - z.mean()) ** 2
    n = len(z)
    return d.sum() / (n - 1), d.std(ddof=1) / np.sqrt(n)
