"""Data for the figures.  Usage: python3 figdata.py PART   (the cusp part takes the longest, several minutes).
Parts: curves_gue curves_gse "curves_goe t|8|32|128" mc limits cusp error sup_gue sup_gse sup_goe"""
import sys
import numpy as np
from ensembles import GOE, GUE, GSE, F, F2_closed
from montecarlo import sample, variance

CLS = {"goe": GOE, "gue": GUE, "gse": GSE}
part = sys.argv[1]
out = {}


def evaluate(ex, ts):
    return np.array([ex.var(t) for t in ts])


if part.startswith("curves_"):
    name = part.split("_")[1]
    which = sys.argv[2] if len(sys.argv) > 2 else "all"
    for N in (4, 16, 64) if which in ("all", "t") else ():   # variance against t (log scale)
        ts = np.unique(np.concatenate([np.geomspace(0.1, 4 * N, 90), np.linspace(N, 3 * N, 30)]))
        ex = CLS[name](N, ts.max())
        out["t%d" % N], out["v%d" % N] = ts, evaluate(ex, ts)
    sizes = (8, 32, 128) if which == "all" else (() if which == "t" else (int(which),))
    for N in sizes:                            # rescaled variance V(sN)/N
        ss = np.unique(np.concatenate([np.linspace(0, 3.5, 106 if N < 100 else 57)[1:], [1.9, 2.0, 2.1],
                                       np.linspace(1.85, 2.05, 81) if name != "goe" else []]))
        ex = CLS[name](N, ss.max() * N)
        out["s%d" % N], out["r%d" % N] = ss, evaluate(ex, ss * N) / N
elif part == "mc":
    N, S = 16, 20000
    ts = np.array([0.3, 0.8, 2.0, 5.0, 12.0, 24.0, 30.0, 40.0, 55.0])
    for beta in (1, 2, 4):
        lam = sample(beta, N, S, 7000 + beta)
        res = np.array([variance(lam, t) for t in ts])
        out["v%d" % beta], out["se%d" % beta] = res[:, 0], res[:, 1]
    out["t"] = ts
    out["samples"] = S
elif part == "limits":
    s = np.unique(np.concatenate([np.linspace(0, 3.5, 351), np.linspace(1.9, 2.1, 201)]))
    out["s"] = s
    for beta in (1, 2, 4):
        out["F%d" % beta] = np.array([F(beta, v) for v in s])
    print("max |F_2 quadrature - closed form| =", max(abs(F(2, v) - F2_closed(v)) for v in s))
    print("F_4(2) =", F(4, 2.0), " F_1(2) =", F(1, 2.0))
elif part == "cusp":
    # fine enough for straight segments to follow the N = 512 oscillations below s = 2
    ss = np.unique(np.round(np.concatenate([np.linspace(1.5, 2.6, 111), np.linspace(1.85, 2.02, 171)]), 6))
    out["s"] = ss
    out["F4"] = np.array([F(4, v) for v in ss])
    for N in (32, 128, 512):
        grid = ss
        ex = GSE(N, grid.max() * N)
        out["s%d" % N], out["r%d" % N] = grid, evaluate(ex, grid * N) / N
elif part == "error":
    Ns = np.array([8, 16, 32, 64, 128, 256, 512, 1024])
    out["N"] = Ns
    F42 = F(4, 2.0)
    out["gse"] = np.array([F42 - GSE(N, 2 * N).var(2 * N) / N for N in Ns])
    out["gue"] = np.array([1 - GUE(N, 2 * N).var(2 * N) / N for N in Ns])
    for i, N in enumerate(Ns):
        print("N=%5d  GSE F-V/N=%.6f  x N^(1/3)=%.5f   GUE 1-V/N=%.3e  x N=%.4f" % (
            N, out["gse"][i], out["gse"][i] * N ** (1 / 3), out["gue"][i], out["gue"][i] * N))
    print("F_4(2)=", F42)
elif part.startswith("sup_"):
    name = part.split("_")[1]
    Ns = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32] + {"gue": [48, 64, 96, 128], "gse": [48, 64], "goe": []}[name]
    sup = []
    for N in Ns:
        ts = np.unique(np.concatenate([np.linspace(0.05, 4, 80), np.linspace(0, 3 * N, 61)[1:],
                                       np.linspace(1.6 * N, 2.3 * N, 43), np.linspace(1.85 * N, 2.02 * N, 69)]))
        ex = CLS[name](N, ts.max())
        r = evaluate(ex, ts) / ts
        sup.append(r.max())
        print("N=%3d sup V/t = %.5f at t=%.3f (t/N=%.3f)" % (N, r.max(), ts[r.argmax()], ts[r.argmax()] / N), flush=True)
        out["N"], out["sup"] = np.array(Ns[:len(sup)]), np.array(sup)
        np.savez("data/%s.npz" % part, **out)
suffix = "_" + sys.argv[2] if len(sys.argv) > 2 else ""
np.savez("data/%s%s.npz" % (part, suffix), **out)
