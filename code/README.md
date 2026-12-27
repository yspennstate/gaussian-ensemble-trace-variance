# Code

Python 3 with NumPy, SciPy and Matplotlib. Run every command from this folder. All matrices are simulated.

Checks of identities and formulas (each prints its results):

    python3 check_identities.py       # exact formulas against Monte Carlo, the two determinant identities
    python3 check_paper_formulas.py   # odd-size identity and the derivative formulas
    python3 check_new.py              # auxiliary bounds used in the proofs
    python3 check_goe_tail.py         # orthogonal ensemble at large times

Data and figures (the figures are written to ../figures):

    mkdir -p data ../figures
    for part in curves_gue curves_gse mc limits cusp error sup_gue sup_gse sup_goe; do python3 figdata.py $part; done
    for part in t 8 32 128; do python3 figdata.py curves_goe $part; done
    python3 makefigs.py

The `limits` part prints the value of the symplectic limit at s = 2, the `error` part the distances to the limit, and the `sup_*` parts the largest values of V/t. On Apple silicon NumPy 2.0 may print spurious floating-point warnings from matrix products.
