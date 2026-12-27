"""Direct tests of formulas as stated in the paper:
(1) the odd-size orthogonal identity V_N(t) = V_M(t_M) + Xi_0 + Xi_1 + Xi_2 (N = M+1);
(2) the derivative formulas for the diagonals m_1 and m_4."""
import numpy as np
from ensembles import GOE, Basis, hermite_functions, eps_matrix

print("(1) odd-size identity against the bordered de Bruijn determinant")
for N in (3, 9, 33, 101):
    M = N - 1
    ts = [0.7, 0.25 * N, 1.0 * N, 2.3 * N, 3.5 * N]
    big = GOE(N, max(ts))                       # K Hermite rows, N columns
    E, K = big.E, big.K
    even = GOE(M, max(ts))
    D = np.linalg.inv(E[:M, :M])
    c, worst = np.sqrt(M / 2), 0.0
    for t in ts:
        tau = t * np.sqrt(2.0 / N)
        G = big.b.G(tau)                        # G[k, j] = <phi_k, G phi_j>, j < N = M+1
        Gs = np.conj(G)
        def z_of(F):
            return F[:, :M].T @ E[:, M] - E[:, :M].T @ F[:, M]
        def A_of(F):
            a = F[:, :M].T @ E[:, :M]
            return a - a.T
        z, zs = z_of(G), z_of(Gs)
        k = np.arange(M)
        at = hermite_functions(N, np.array([0.0, tau]))
        intG = np.sqrt(2 * np.pi) * (1j) ** k * at[:M, 1]
        ell = (np.sqrt(2 * np.pi) * (-1j) ** M * at[M, 0]).real
        theta = at[M, 1] / at[M, 0]
        zeta = z[M - 1]
        x0 = 1 - theta ** 2
        x1 = 2 / ell * (1j * tau * (zs @ intG)).real - 2 * c * (Gs[:, M - 1] @ (E @ G[:, M])).real
        x2 = c * ((A_of(Gs) @ D @ z)[M - 1] + (A_of(G) @ D @ zs)[M - 1]) - c * c * zeta ** 2
        lhs = big.var(t)
        rhs = even.var(t * np.sqrt(M / N)) + x0 + x1 + x2
        worst = max(worst, abs(lhs - rhs) / N)
    print("   N=%4d  max |difference|/N = %.2e" % (N, worst), flush=True)

print("(2) derivative formulas for m_1 and m_4 against central differences")
for M, tau in ((4, 0.7), (16, 3.0), (64, 9.0)):
    L = np.sqrt(2 * M + 1) + tau + 9
    y = np.linspace(-L, L, 6001)
    h = y[1] - y[0]
    P_rows = hermite_functions(M + 1, y)                 # phi_k(y)
    T_rows = hermite_functions(M + 1, y - tau)           # (T phi_k)(y)
    phi, tphi = P_rows[:M], T_rows[:M]
    S = (phi * h) @ tphi.T                               # S[j,k] = <phi_j, T phi_k>
    c = np.sqrt(M / 2)
    u, up, tu, tup = P_rows[M - 1], P_rows[M], T_rows[M - 1], T_rows[M]
    proj = lambda f: (phi.T @ ((phi * h) @ f))           # P f
    Q = lambda f: (tphi.T @ ((tphi * h) @ f))            # Q f
    perp = lambda f: f - proj(f)
    QP = tphi - S.T @ phi                                # P^perp T phi_k
    m1 = np.sum(QP ** 2, axis=0)
    m4 = np.sum(phi ** 2, axis=0) - np.sum((S.T @ phi) ** 2, axis=0)
    d1 = 2 * c * (up * perp(Q(u)) + u * perp(Q(up)) - perp(tup) * perp(tu))
    d4 = 2 * c * (proj(tup) * proj(tu) - up * proj(u - Q(u)) - u * proj(up - Q(up)))
    for name, m, d in (("m_1", m1, d1), ("m_4", m4, d4)):
        num = (m[:-4] - 8 * m[1:-3] + 8 * m[3:-1] - m[4:]) / (12 * h)
        print("   M=%3d tau=%.1f %s: max error %.2e, max |derivative| %.3f" % (
            M, tau, name, np.max(np.abs(num - d[2:-2])), np.max(np.abs(d))))
