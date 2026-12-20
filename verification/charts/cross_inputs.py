"""Audit the terminal tests of B.6 for both frozen inputs on the square.

This extends charts/generic.py. Uses the supplied exact resource contraction.
The source traces use explicit complex Pauli matrices over rational numbers.
"""
from pathlib import Path
import json
import sys
from zipfile import ZipFile

import sympy as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT / "charts" / "dense"))
import exact_resources as er


def check(H):
    edges, labels = (s.split() for s in er.SPECS["square"][:2])
    raw, den, _ = er.compute(H, edges, labels)
    J = sp.Matrix([[2*sp.Rational(v,den) for v in M[0]] for M in raw.values()]+[[1]*13])
    F = [1,2,11,12]
    P = sorted(set(range(13))-set(F))
    K = sp.eye(13)[:,F]-sp.eye(13)[:,P]*J[:,P].inv()*J[:,F]
    det = K[[5,6],:2].det()
    assert det != 0
    S = {"I":sp.eye(2),"X":sp.Matrix([[0,1],[1,0]]),
         "Y":sp.Matrix([[0,-sp.I],[sp.I,0]]),"Z":sp.diag(1,-1)}
    V = sp.Matrix(er.T.tolist())/4
    # Multiply separately over the real and imaginary rationals before
    # introducing the imaginary unit to keep symbolic expressions small.
    h_r = sp.Matrix(32,32,lambda i,j:sp.Rational(float(H[4,i,j].real)))
    h_i = sp.Matrix(32,32,lambda i,j:sp.Rational(float(H[4,i,j].imag)))
    W_r, W_i = -h_i*V, h_r*V
    g = {}
    for p in "IXZ":
        for q in "IXYZ":
            obs = sp.kronecker_product(S[p],S[q],sp.eye(8))
            O = V.T * obs
            O_r, O_i = O.applyfunc(sp.re), O.applyfunc(sp.im)
            overlap = (O_r*W_r-O_i*W_i) + sp.I*(O_i*W_r+O_r*W_i)
            g[p,q] = sp.Matrix([sp.re(sp.expand(sp.trace(overlap*S[j]))) for j in "XYZ"])
    out = {"det_K56":str(det),"approx_det_K56":float(det)}
    for p, subset in [("Z","YZ"),("X","XY")]:
        def A(label, letters):
            return sum((g[label,q]*g[label,q].T for q in letters), sp.zeros(3))
        L = A(p,subset)
        B = A(p,"IXYZ").row_join(L).col_join(L.row_join(L+A("I",subset)))
        minors = [B[:i,:i].det() for i in range(1,7)]
        assert min(minors)>0
        out[p] = {"positive_leading_minors":list(map(str,minors)),
                  "approx_det_B":float(minors[-1])}
    return out


if __name__=="__main__":
    with ZipFile(er.ARCHIVE) as z:
        report = {k:check(er.readH(k,z)) for k in er.SPECS}
    for name,d in report.items():
        print(name,d["approx_det_K56"],d["Z"]["approx_det_B"],d["X"]["approx_det_B"])
    report["status"]="PASS"
    (HERE/"cross_results.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")

