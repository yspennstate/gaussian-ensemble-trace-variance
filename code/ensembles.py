"""Exact finite-N variances of Tr exp(itH) for GOE, GUE, GSE.

Normalisation: eigenvalue density proportional to |Delta|^beta exp(-(beta N/4) sum lambda^2);
for beta=4 every Kramers pair is counted once.  All formulas are exact; the only numerical
errors are quadrature (trapezoidal rule, spectrally accurate here) and, for beta=1, the
truncation of a rapidly converging Hermite series.
"""
import numpy as np
from scipy.integrate import quad


def hermite_functions(count, x):
    """phi_0..phi_{count-1} on the points x, rescaled in the recursion to avoid underflow."""
    out = np.zeros((count, x.size))
    logs = -0.5 * x * x - 0.25 * np.log(np.pi)
    prev, cur = np.zeros_like(x), np.ones_like(x)
    for k in range(count):
        out[k] = cur * np.exp(logs)
        nxt = np.sqrt(2.0 / (k + 1)) * x * cur - np.sqrt(k / (k + 1.0)) * prev
        prev, cur = cur, nxt
        big = np.abs(cur) > 1e50
        if big.any():
            prev[big] *= 1e-50
            cur[big] *= 1e-50
            logs[big] += 50 * np.log(10.0)
    return out


class Basis:
    """Matrix elements G_{jk} = <phi_j, e^{i tau x} phi_k>, j < rows, k < cols, |tau| <= taumax."""

    def __init__(self, cols, rows, taumax):
        rows = max(rows, cols)
        L = np.sqrt(2 * cols + 1) + 9.0
        freq = np.sqrt(2 * rows + 1) + np.sqrt(2 * cols + 1) + taumax + 14.0
        h = 2 * np.pi / freq
        n = int(np.ceil(L / h))
        self.x = h * np.arange(-n, n + 1)
        self.h = h
        self.phi = hermite_functions(rows, self.x)
        self.right = self.phi[:cols].T * h
        self.rows, self.cols = rows, cols

    def G(self, tau):
        c = self.phi @ (np.cos(tau * self.x)[:, None] * self.right)
        s = self.phi @ (np.sin(tau * self.x)[:, None] * self.right)
        return c + 1j * s


def eps_matrix(K):
    """E_{kl} = int phi_k (eps phi_l), from the closed formula of the lemma on eps."""
    m = K // 2
    beta = np.ones(m + 1)
    for l in range(1, m + 1):
        beta[l] = beta[l - 1] * np.sqrt(l / (l + 0.5))
    E = np.zeros((K, K))
    for q in range(m):                      # l = 2q+1
        l = 2 * q + 1
        i = np.arange(q + 1)
        col = -beta[q] / (beta[i] * np.sqrt(i + 0.5))
        E[2 * i, l] = col
        E[l, 2 * i] = -col
    return E


def d_matrix(rows, cols):
    """<phi_j, D phi_k>."""
    D = np.zeros((rows, cols))
    for k in range(cols):
        if k >= 1 and k - 1 < rows:
            D[k - 1, k] = np.sqrt(k / 2)
        if k + 1 < rows:
            D[k + 1, k] = -np.sqrt((k + 1) / 2)
    return D


def rows_needed(M, tau):
    return int((np.sqrt(2 * M + 1) + abs(tau)) ** 2 / 2 * 1.12) + 90


# ---------------------------------------------------------------- beta = 2
class GUE:
    def __init__(self, N, tmax):
        self.N = N
        self.b = Basis(N, N, tmax * np.sqrt(2.0 / N))

    def var(self, t):
        G = self.b.G(t * np.sqrt(2.0 / self.N))
        return self.N - np.sum(np.abs(G) ** 2)


# ---------------------------------------------------------------- beta = 4
class GSE:
    """M = 2N Hermite functions, tau = t / sqrt(N)."""

    def __init__(self, N, tmax):
        self.N, self.M = N, 2 * N
        self.b = Basis(self.M + 1, self.M + 1, tmax / np.sqrt(N))
        self.D = d_matrix(self.M + 1, self.M + 1)
        self.E = eps_matrix(self.M)

    def var(self, t):
        M, D, E = self.M, self.D, self.E
        G = self.b.G(t / np.sqrt(self.N))
        A = G[:M, :] @ D[:, :M] + D[:M, :] @ G[:, :M]
        X = E @ A
        Y = E @ (np.conj(G[:M, :]) @ D[:, :M] + D[:M, :] @ np.conj(G[:, :M]))
        return self.N - np.sum(X * Y.T).real / 8

    def parts(self, t):
        """Lambda, T1 and the pieces of the identity for the symplectic ensemble."""
        N, M, E = self.N, self.M, self.E
        tau = t / np.sqrt(N)
        c = np.sqrt(N)
        G = self.b.G(tau)
        Gh = G[:M, :M]
        Gs = np.conj(Gh)
        u = np.zeros(M)
        u[M - 1] = 1.0
        w = E @ u
        g = G[:M, M]
        gs = np.conj(g)
        Lam = M - np.sum(np.abs(Gh) ** 2)
        T1 = np.sum(E * (Gh @ Gs).T)
        gw = g @ w
        B = 2 * (gs @ Gh @ w) + g @ Gs @ w - (E @ g) @ Gs @ u
        lead = Lam / 2 + (1j * tau * T1 / 4).real
        V = lead - c * c * abs(gw) ** 2 / 4 - (c * B / 4)
        return dict(Lambda=Lam, T1=T1, lead=lead, V=V.real, imag=V.imag)


# ---------------------------------------------------------------- beta = 1
class GOE:
    def __init__(self, N, tmax):
        self.N = N
        tau = tmax * np.sqrt(2.0 / N)
        self.K = rows_needed(N, tau)
        self.b = Basis(N, self.K, tau)
        self.E = eps_matrix(self.K)

    def var(self, t):
        return self._even(t) if self.N % 2 == 0 else self._odd(t)

    def _even(self, t):
        N, E = self.N, self.E
        G = self.b.G(t * np.sqrt(2.0 / N))          # K x N
        D = np.linalg.inv(E[:N, :N])                # = P D P
        EG = E @ np.conj(G)
        Gp = G.copy()
        Gp[:N] = 0                                  # (1-P) G
        X = Gp.T @ E @ np.conj(Gp)                  # [G eps_perp G*]
        P1 = D @ (E[:N, :] @ G)                     # Pi G
        P2 = D @ EG[:N, :]                          # Pi G*
        return N + np.sum(D * X.T).real - np.sum(P1 * P2.T).real

    def _odd(self, t):
        """Second derivative of (1/2) log det of the bordered de Bruijn matrix."""
        N, E = self.N, self.E
        tau = t * np.sqrt(2.0 / N)
        G = self.b.G(tau)
        Gc = np.conj(G)
        phi0 = hermite_functions(self.K, np.array([0.0, tau]))
        k = np.arange(N)
        one = np.sqrt(2 * np.pi) * np.real((-1j) ** k) * phi0[:N, 0]       # int phi_j
        fg = np.sqrt(2 * np.pi) * (1j) ** k * phi0[:N, 1]                  # int G phi_j
        def bordered(A, b):
            Z = np.zeros((N + 1, N + 1), complex)
            Z[:N, :N] = A
            Z[:N, N] = b
            Z[N, :N] = -b
            return Z
        M1 = E[:N, :N]
        def first(F):   # [G eps + eps G]
            a = F.T @ E[:, :N]          # <G phi_j, eps phi_k>
            return a - a.T              # <phi_j, eps G phi_k> = -<eps phi_j, G phi_k>
        X = G.T @ E @ Gc
        B0 = bordered(M1, one)
        B1 = bordered(first(G), fg)
        B2 = bordered(first(Gc), np.conj(fg))
        B12 = bordered(2 * M1 + X - X.T, one)
        Bi = np.linalg.inv(B0)
        return 0.5 * (np.trace(Bi @ B12) - np.trace(Bi @ B1 @ Bi @ B2)).real

    def parts(self, t):
        """Even N: the five terms of V = 2 Lambda + tau J - a1^2 - 3 a2 - a3."""
        N, E, K = self.N, self.E, self.K
        M = N
        tau = t * np.sqrt(2.0 / N)
        c = np.sqrt(M / 2)
        G = self.b.G(tau)
        Gh = G[:M]
        gam = np.conj(G).copy()
        gam[:M] = 0                                     # gamma_j = (1-P) G* phi_j
        Lam = np.sum(np.abs(gam) ** 2)
        J = (1j * np.sum(np.conj(gam) * (E @ gam))).real
        wp = E[:, M]                                     # <phi_k, eps phi_M>
        u = M - 1
        a1 = c * (wp @ G[:, u])
        a2 = c * (wp @ (G @ np.conj(Gh[:, u])))
        tail = np.conj(G[:, u]).copy()
        tail[:M] = 0
        # G phi_M = sum_k <phi_k, G phi_M> phi_k
        x = self.b.x
        col = self.b.phi @ (np.exp(1j * tau * x) * self.b.phi[M]) * self.b.h
        col[:M] = 0
        a3 = c * (col @ (E @ tail))
        V = 2 * Lam + tau * J - a1 ** 2 - 3 * a2 - a3
        return dict(Lambda=Lam, J=J, a1=a1, a2=a2, a3=a3, V=V.real, imag=V.imag)


# ---------------------------------------------------------------- limits
def K_form(beta, u):
    """Sine-kernel form factor K_beta(u), u = time / local Heisenberg time."""
    if beta == 2:
        return min(u, 1.0)
    if beta == 4:
        if u >= 2:
            return 1.0
        if u == 1:
            return 0.5              # K_4 diverges here; one point does not affect the integral
        return u / 2 - (u / 4) * np.log(abs(1 - u))
    if u <= 1:
        return 2 * u - u * np.log1p(2 * u)
    return 2 - u * np.log((2 * u + 1) / (2 * u - 1))


def F(beta, s):
    """int rho(E) K_beta(s / sqrt(4-E^2)) dE  (E = 2 cos theta)."""
    s = abs(s)
    if s == 0:
        return 0.0
    f = lambda th: np.sin(th) ** 2 * K_form(beta, s / (2 * np.sin(th))) if th > 0 else 0.0
    pts = {0.0, np.pi / 2}
    for r in (s / 2, s / 4):
        if r < 1:
            pts.add(float(np.arcsin(r)))
    pts = sorted(pts)
    return 4 / np.pi * sum(quad(f, a, b, limit=400, epsabs=1e-12)[0] for a, b in zip(pts[:-1], pts[1:]))


def F2_closed(s):
    s = abs(s)
    if s >= 2:
        return 1.0
    return 2 / np.pi * np.arcsin(s / 2) + s * np.sqrt(4 - s * s) / (2 * np.pi)
