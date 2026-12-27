"""(1) finite-N formulas against Monte Carlo; (2) the decompositions used in the proofs."""
import numpy as np
from ensembles import GOE, GUE, GSE
from montecarlo import sample, variance

cls = {1: GOE, 2: GUE, 4: GSE}
print("(1) exact formula vs Monte Carlo (seed 20261227)")
for beta in (1, 2, 4):
    for N, S in ((1, 200000), (2, 200000), (3, 200000), (8, 100000), (9, 100000), (32, 40000)):
        lam = sample(beta, N, S, 20261227 + 100 * beta + N)
        ts = [0.7, 0.5 * N + 0.3, 1.7 * N + 0.5]
        ex = cls[beta](N, max(ts))
        for t in ts:
            v, se = variance(lam, t)
            e = ex.var(t)
            print("beta=%d N=%2d t=%6.2f exact=%10.5f mc=%10.5f se=%.5f z=%+.2f" % (beta, N, t, e, v, se, (v - e) / se), flush=True)

print("(2) even-N orthogonal identity V = 2 Lambda + tau J - a1^2 - 3 a2 - a3")
worst = 0
for N in (2, 4, 16, 64, 128):
    ex = GOE(N, 3.5 * N + 2)
    for t in (1.0, 0.5 * N, 1.0 * N, 2.0 * N, 3.5 * N):
        p = ex.parts(t)
        worst = max(worst, abs(p["V"] - ex.var(t)) / N)
print("   max |difference|/N = %.2e" % worst)
print("(3) symplectic identity against N - tr(E A E A*)/8")
worst = 0
for N in (1, 2, 9, 32, 128):
    ex = GSE(N, 7 * N + 2)
    for t in (1.0, 0.5 * N, 1.0 * N, 2.0 * N, 7.0 * N):
        worst = max(worst, abs(ex.parts(t)["V"] - ex.var(t)) / N)
print("   max |difference|/N = %.2e" % worst)
