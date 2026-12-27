"""Orthogonal ensemble: the principal-value term at large times and the bound C min(|t|,N).
Usage: python3 check_goe_tail.py [N ...]"""
import sys
import numpy as np
from ensembles import GOE

sizes = [int(a) for a in sys.argv[1:]] or [2, 16, 64, 3, 17, 65]
print("(d) orthogonal ensemble: |tau J| / N for t >= 3N, and max of V/min(t,N)")
for N in [n for n in sizes if n % 2 == 0]:
    ex = GOE(N, 6 * N + 2)
    tail = max(abs(t * np.sqrt(2 / N) * ex.parts(t)["J"]) / N for t in (3 * N, 4 * N, 6 * N))
    ts = np.unique(np.concatenate([np.linspace(0.25, 3, 12), np.linspace(0.05, 6, 80 if N < 200 else 30) * N]))
    r = [ex.var(t) / min(t, N) for t in ts]
    print("   N=%4d  |tau J|/N<=%.4f   max V/min(t,N)=%.4f at t/N=%.3f   V(6N)/N=%.4f" % (
        N, tail, max(r), ts[int(np.argmax(r))] / N, ex.var(6 * N) / N), flush=True)
for N in [n for n in sizes if n % 2 == 1]:
    ex = GOE(N, 6 * N + 2)
    ts = np.unique(np.concatenate([np.linspace(0.25, 3, 12), np.linspace(0.05, 6, 80) * N]))
    r = [ex.var(t) / min(t, N) for t in ts]
    print("   N=%4d (odd)  max V/min(t,N)=%.4f at t/N=%.3f   V(6N)/N=%.4f" % (
        N, max(r), ts[int(np.argmax(r))] / N, ex.var(6 * N) / N), flush=True)
