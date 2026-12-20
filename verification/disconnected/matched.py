"""Prove disconnected identities and matched-point bounds over the rationals.

Inputs for proof: two frozen H arrays and the centre coordinates below.
Numerical-network matrices are optional cross-checks, never proof inputs.
"""
from pathlib import Path
from itertools import product
import json
import numpy as np
import sympy as sp
R=sp.Rational
RADIUS=R(1,10**9)
HERE=Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Enable assertions.")
THRESHOLDS = { # strict lower bounds for Z and minimum over all unit source axes
    "D0_35":("1.5427e-6","8.72e-7"), "D1_35":("8.8221e-6","3.5189e-6"),
    "D1_5":("2.4222e-6","6.40e-7"),
    "bridge":("1.03649e-5","4.4277e-6"), "square":("2.4222e-6","6.40e-7")}

def inf(m):
    return max(sum(abs(x) for x in row) for row in m.tolist())

def quantitative(G,den,x,p,thresholds):
    # G is the unscaled 39x39 response. Uniform interval over the pivot ball.
    H=sp.Matrix(G.tolist())/den
    assert H==H.T and H[:3,:]==sp.zeros(3,39)
    v=sp.kronecker_product(x,sp.eye(3))
    W=v.T*H*v
    J=H*v
    e=sp.zeros(3)
    r=RADIUS
    for a,b in product(range(3),repeat=2):
        e[a,b]=r*sum(abs(J[3*i+a,b])+abs(J[3*i+b,a]) for i in p)
        e[a,b]+=r**2*sum(abs(H[3*i+a,3*j+b]) for i in p for j in p)
    correction=inf(e)
    zmin=W[2,2]-e[2,2]
    z,axis=map(R,thresholds)
    D=W-(axis+correction)*sp.eye(3)
    minors=[D[:i,:i].det() for i in (1,2,3)]
    print("  Z lower",float(zmin),"axis claim",float(axis),"matrix margin cost",float(correction))
    assert zmin>z and min(minors)>0
    return {"centre_bloch_exact":[[str(q) for q in row] for row in W.tolist()],
            "Z_lower_exact":str(zmin),"Z_strict":str(z),"axis_strict":str(axis),
            "op_error_upper":str(correction),"shifted_leading_minors":list(map(str,minors))}

def run(graph, cert, joint):
    assert cert["physical_input_digest"]==joint["input_sha256"] and joint["maximum_integer_residual"]==0
    root=cert["point"]
    assert R(root["radius"])==R(joint["pivot_radius"])==RADIUS
    x=sp.Matrix(root["centre_nums"])/root["centre_den"]
    p=root["pivots"]
    assert p==joint["pivots"]
    den=cert["site4"]["den"]
    response=cert["site4"]["numerators"]
    g={k:np.array(row,dtype=object) for k,row in response.items()}
    if graph=="bridge":
        g["W"]=g["C35"]-g["C235"]
        terms=("D0_35","D1_35")
    else:
        g["W"]=g["C5"]-g["C25"]
        terms=("D1_5",)
    assert np.array_equal(sum(g[k] for k in terms),g["W"])
    assert {n.replace("D_","D") for n in joint["XYZ"]}==set(terms)|{"W"}
    for name,row in joint["XYZ"].items():
        key=name.replace("D_","D")
        other=np.array([[int(x) for x in line] for line in row["numerators"]],dtype=object)
        assert other.shape==(39,39) and np.array_equal(other*den,g[key]*int(row["denominator"]))
    bounds={k:quantitative(g[k],den,x,p,THRESHOLDS[k if k!="W" else graph])
            for k in terms+("W",)}
    return {"exact_identity_terms":terms,"strict_bounds":bounds}

if __name__=="__main__":
    cert=json.loads((HERE.parent/"charts"/"certificate.json").read_text(encoding="utf8"))
    joint=json.loads((HERE/"exact_joint.json").read_text(encoding="utf8"))
    assert joint["status"]=="PASS"
    report={g:run(g,cert[g],joint[g]) for g in ("bridge","square")}
    (HERE/"matched.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print("PASS. Independent joint contraction, separated roots and Bloch bounds.")
