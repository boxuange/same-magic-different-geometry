"""Bell-basis source response and original matched-point enclosures."""
import numpy as np
import sympy as sp
from exact_resources import local_dictionary, propagate, fold

R=sp.Rational
if not __debug__:
    raise RuntimeError("Enable assertions")
from centres import CENTRES, PIVOTS
RADIUS=R(1,10**9)

def inf(m):
    return max(sum(abs(x) for x in row) for row in m.tolist())

def banach(graph,grams,den):
    scale,nums=CENTRES[graph]
    x=sp.Matrix([R(i,scale) for i in nums])
    G=[sp.Matrix(g)/den for g in grams.values()]
    assert len(G)==8 and all(g==g.T for g in G)
    p=PIVOTS[graph]
    assert any(x[i]!=0 for i in range(1,13) if i not in p)
    f=sp.Matrix([(x.T*g*x)[0]-g[0,0] for g in G]+[sum(x)-1])
    J=sp.Matrix([[2*(g*x)[i] for i in p] for g in G]+[[1]*9])
    A=J.inv()
    assert A*J==sp.eye(9)
    h=inf(A*f)
    L=2*max(sum(abs(g[i,j]) for i in p for j in p) for g in G)
    q=inf(A)*L*RADIUS
    print(graph,"h",float(h),"inv",float(inf(A)),"L",float(L),"q",float(q))
    assert 0 <= q < 1 and h+q*RADIUS < RADIUS
    return x,{"centre_den":scale,"centre_nums":nums,"pivots":p,"radius":str(RADIUS),
              "inverse_norm":str(inf(A)),"h":str(h),"L":str(L),"q":str(q),
              "self_map_bound":str(h+q*RADIUS),
              "exact_checks":"invertible pivot, contraction and self-map, nontrivial free coordinate"}

def source_gram(edges,u,full,amps,site=4):
    # <dPsi | (P^T)_Rsite tensor O_MQ | Psi0> + c.c., all decoded O.
    # Pull O back through the full circuit. The logical transpose on R4
    # becomes multiplication on the right by P on pre-circuit m_site.
    # Iterate only Bell labels with nonzero tangent amplitudes.
    assert str(site) not in u
    wire="m"+str(site)
    patch,loc=local_dictionary(edges,u,full)
    wires=["m"+v for v in u]+["e"+e for e in edges if len(set(e)&set(u))==1]
    rows={}
    for label,vec in amps.items():
        for axis,d in enumerate((1,3,2)):   # X, Y=iXZ, Z
            key=list(label)
            key[site]^=d
            op=loc.get(tuple(key))
            if op is None:
                continue
            out,s1=propagate(dict(zip(wires,op)),patch)
            pre,s2=propagate(out,full,True)
            a=pre.get(wire,0)
            pre[wire]=a^d
            s3= -1 if ((a&2) and (d&1)) else 1
            check,s4=fold(pre)
            assert check==label
            exponent=(op.count(3)+int(d==3))%4
            sign=s1*s2*s3*s4*(-1)**(exponent//2)
            value=2*sign*vec[exponent%2,:]
            if np.any(value):
                # Neither matter-only nor matter-cut interaction contributes.
                assert not any(op[:len(u)]) and any(op[len(u):])
                if op not in rows:
                    rows[op]=np.zeros((13,3),dtype=object)
                assert not any(rows[op][:,axis])
                rows[op][:,axis]=value
    F=np.array([v.ravel() for v in rows.values()],dtype=object).reshape(-1,39)
    return -(F.T@F)
