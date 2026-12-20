"""The bridge requires five regional losses for global reference identification.

Only the affine normalisation is imposed. Four-edge forests already
fail to isolate locally by extension to a five-edge forest. Every other
four-list restricts to one or two crossing ellipses on the affine plane
supported on indices 0, 7 and 8. Each of these lists has a nonzero
solution on this plane. Finally an explicit five-list removes them all.
Uses exact integer regional Grams after recovery/design.py.
"""
from pathlib import Path
from collections import Counter
from itertools import combinations
import json
import sympy as sp

HERE=Path(__file__).resolve().parent


def is_forest(edges):
    """Delete pendant edges until empty, or until a cycle remains."""
    edges=list(edges)
    while edges:
        degree=Counter(t for e in edges for t in e)
        kept=[e for e in edges if all(degree[t]>1 for t in e)]
        if len(kept)==len(edges):
            return False
        edges=kept
    return True


def main():
    if not __debug__:
        raise ValueError("Assertions must be enabled")
    d=json.loads((HERE/"exact.json").read_bytes())["bridge"]
    design=json.loads((HERE/"design.json").read_bytes())
    assert design["status"]=="PASS"
    assert design['bridge']['direct_rank_certificate']['mask_sha256']==d['panels']['regular']['pass_mask_sha256']
    den=int(d["denominator"])
    R={u:sp.Matrix([[int(z) for z in line] for line in d["gram_numerators"]["ci_"+u]]) for u in d["regions"]}
    parts=d["panels"]["test_graph"]["components"]
    edges={u:tuple(c if len(c)==2 else ["*",*c]) for u,c in parts.items()}
    K=[0,7,8]
    T=sp.Matrix([[-1,-1],[1,0],[0,1]])
    # The restriction is t^T B t + 2 b t in x=e0+T t, measured from e0.
    labels={}
    forms={}
    for u,M in R.items():
        A=M[K,K]
        B=T.T*A*T
        b=A[0,:]*T
        if B.is_zero_matrix and b.is_zero_matrix:
            labels[u]=None
            continue
        assert B==B.T and B[0,0]>0 and B.det()>0 and any(b)
        match=next((k for k,f in forms.items() if f==(B,b)),None)
        if match is None:
            forms[u]=(B,b)
            match=u
        labels[u]=match
    assert len(forms)==7
    # A single regular ellipse through zero has nonzero points.
    # Pairwise independence gives a sign change of the second quadratic
    # along the first ellipse at zero. Following the rest of this closed
    # curve forces another common point.
    minima=min((M[0,0]/den for M,b in forms.values()))
    detmin=min(M.det()/den**2 for M,b in forms.values())
    grad_min=min(abs(sp.Matrix.vstack(a,b).det())/den**2
                 for (_,a),(_,b) in combinations(forms.values(),2))
    assert grad_min>sp.Rational("0.00019")
    count=Counter()
    patterns=Counter()
    for choice in combinations(R,4):
        if is_forest(edges[u] for u in choice):
            count["forest"]+=1
            continue
        key=tuple(sorted({labels[u] for u in choice}-{None}))
        assert len(key) in (1,2)
        count[str(len(key))+"_ellipses"]+=1
        patterns[" ".join(key)]+=1
    assert count["forest"]==10335 and sum(patterns.values())==291
    assert sum(count.values())==sp.binomial(24,4)
    # The upper bound reuses the exact positive block of the 124 contrast.
    H=R["12"]+R["4"]-R["124"]
    ix=[i for i in range(13) if i not in K]
    assert H[K,:].is_zero_matrix
    B=H[ix,ix]-den*sp.Rational("0.007")*sp.eye(10)
    while B.rows:
        assert B[0,0]>0
        B=B[1:,1:]-B[1:,0]*B[0,1:]/B[0,0]
    # The 4 and 35 Grams have common diagonal within each block.
    F=[R[u][K,K] for u in ("4","35")]
    assert all(len(set(M.diagonal()))==1 for M in F)
    Q=sp.Matrix([[M[i,i]+M[j,j]-2*M[i,j] for i,j in combinations(range(3),2)] for M in F])
    basis=Q.nullspace()
    assert len(basis)==1 and all(basis[0])
    z=basis[0]
    w=sp.Matrix([1/z[i] for i in (2,1,0)])
    assert sum(w)
    w/=sum(w)
    A=R["5"][K,K]
    assert all((w.T*M*w)[0]==M[0,0] for M in F)
    changes=[((v.T*A*v)[0]-A[0,0])/den for v in (sp.eye(3)[:,1],sp.eye(3)[:,2],w)]
    assert min(changes)>sp.Rational("0.1")
    result=dict(status="PASS",minimum_global_bridge=5,
        exhibit=["12","4","124","35","5"],four_lists=dict(count),
        labels=labels,patterns=dict(patterns),
        minimum_first_minor=str(minima),minimum_second_minor=str(detmin),
        minimum_abs_half_gradient_det=str(grad_min),
        distances=[[str(t/den) for t in row] for row in Q.tolist()],
        fourth_candidate=[str(q) for q in w],
        kappa5_shifts=[str(q) for q in changes])
    (HERE/"design_minimum.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("PASS",dict(count),"restricted patterns",len(patterns))


if __name__=="__main__":
    main()
