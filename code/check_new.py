"""Numerical tests of the estimates that bound the error term, the large-time tail and
the separation of the two Hermite projections."""
import numpy as np
from scipy.special import erf
from ensembles import GOE, GSE, Basis

print("(a) max over tau of |<eps phi_k, G phi_l>| * M^(1/6), k,l in {M-1,M}")


def eps_on_grid(k, x, phi):
    """eps phi_k on the grid, from eps phi_{j+1} = (sqrt(j/2) eps phi_{j-1} - phi_j)/sqrt((j+1)/2)."""
    if k % 2:
        cur, j = np.zeros_like(x), -1
    else:
        cur, j = np.pi ** -0.25 * np.sqrt(np.pi / 2) * erf(x / np.sqrt(2)), 0
    while j < k:
        prev = cur if j >= 0 else 0.0
        cur = (np.sqrt((j + 1) / 2) * prev - phi[j + 1]) / np.sqrt((j + 2) / 2)
        j += 2
    return cur


for M in (16, 64, 256, 1024, 4096):
    taus = np.linspace(0, 2.6 * np.sqrt(2 * M), 1001)
    b = Basis(M + 1, M + 1, taus[-1])
    x = b.x
    left = np.array([eps_on_grid(k, x, b.phi) for k in (M - 1, M)])
    best = 0.0
    for chunk in np.array_split(taus, 10):
        phase = np.exp(1j * np.outer(x, chunk))
        for l in (M - 1, M):
            vals = (left * (b.phi[l] * b.h)) @ phase
            best = max(best, np.abs(vals).max())
    print("   M=%5d  %.4f" % (M, best * M ** (1 / 6)), flush=True)

print("(b) symplectic ensemble: max over t of |V - Lambda/2 - Re(i tau T1/4)| / N^(2/3)")
for N in (9, 32, 128, 512):
    ex = GSE(N, 7 * N + 2)
    ss = np.concatenate([np.linspace(0.02, 7, 71 if N <= 128 else 15), [1.9, 2.0, 2.1]])
    err = [abs(p["V"] - p["lead"]) / N ** (2 / 3) for p in (ex.parts(s * N) for s in ss)]
    print("   N=%4d  %.4f" % (N, max(err)), flush=True)

print("(c) separation: max over |tau| >= 3 sqrt(2M) of tr(PQ) exp(tau^2/20)")
for M in (1, 2, 8, 32, 128):
    tau0 = 3 * np.sqrt(2 * M)
    b = Basis(M, M, 1.3 * tau0)
    vals = []
    for tau in np.linspace(tau0, 1.3 * tau0, 7):
        tr = np.sum(np.abs(b.G(tau)) ** 2)
        vals.append((tr, tr * np.exp(tau ** 2 / 20)))
    print("   M=%4d  largest tr(PQ)=%.2e  (rounding floor ~1e-28)" % (M, max(v[0] for v in vals)), flush=True)
