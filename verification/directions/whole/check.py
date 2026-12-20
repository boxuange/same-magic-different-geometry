"""Exact square single-source test on full-port, square, peelable regions.

Only the frozen Hermitian payload and code conventions in ../../charts are inputs.
No trial root, archived Gram, directional search or floating minimizer enters
the certificates. Run python -B whole/check.py without -O.
"""
from pathlib import Path
from itertools import combinations, product
import json, sys
from zipfile import ZipFile

import numpy as np
import sympy as sp

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"charts"))
from theorem import er, pd, jac, e0, blend, CHART, chart, local_paulis, pack

if not __debug__:
    raise RuntimeError("Enable Python assertions.")
Q=sp.Rational
VTX=set("012345")
EDGES=er.SPECS["square"][0].split()
F=[1,2,11,12]
P=sorted(set(range(13))-set(F))
EP=sp.eye(13)[:,P]

def peel(X):
    left=VTX.copy()
    order=""
    while X&left:
        v=next((v for v in sorted(X&left)
                if sum(v in e and set(e)<=left for e in EDGES)<=2),None)
        if v is None:
            return None
        order+=v
        left.remove(v)
    return order

def cut(u,edges=EDGES):
    return [int(len(set(e)&set(u))==1) for e in edges]

def regions():
    orders={}
    for k in range(1,6):
        for v in combinations("01235",k):
            u="".join(v)
            ports=sum(5-sum(i in e for e in EDGES) for i in u)
            a,b=peel(set(u)),peel(VTX-set(u))
            if a and b and ports==sum(cut(u))+len(u):
                orders[u]=[a,b]
    assert list(orders)=="0 1 5 03 05 12 15 25 023 025 035 123 235".split()
    return orders

def response(u,full,amps):
    # Pull the regional Pauli and transposed reference Pauli back to a
    # single Bell label, including the phases of Hermitian Pauli strings.
    # Here mixed matter-cut terms may survive. Remove only matter-only rows.
    patch,loc=er.local_dictionary(EDGES,u,full)
    wires=["m"+v for v in u]+["e"+e for e in EDGES if len(set(e)&set(u))==1]
    rows={}
    for label,vec in amps.items():
        for axis,d in enumerate((1,3,2)):
            key=list(label)
            key[4]^=d
            op=loc.get(tuple(key))
            if op is None or not any(op[len(u):]):
                continue
            out,s1=er.propagate(dict(zip(wires,op)),patch)
            pre,s2=er.propagate(out,full,True)
            a=pre.get("m4",0)
            pre["m4"]=a^d
            s3=-1 if ((a&2) and (d&1)) else 1
            check,s4=er.fold(pre)
            assert check==label
            exp=(op.count(3)+int(d==3))%4
            sign=s1*s2*s3*s4*(-1)**(exp//2)
            value=2*sign*vec[exp%2,:]
            if np.any(value):
                M=rows.setdefault(op,np.zeros((13,3),dtype=object))
                assert not any(M[:,axis])
                M[:,axis]=value
    L=np.array([v.ravel() for v in rows.values()],dtype=object).reshape(-1,39)
    counts=[len(rows),sum(any(op[:len(u)]) for op in rows)]
    return -(L.T@L),counts

def columns(U):
    # Null basis columns -A,-B,-A',P,E,Q. U order is fixed above.
    def vec(plus,minus):
        return sp.Matrix([int(u in plus.split())-int(u in minus.split()) for u in U])
    return sp.Matrix.hstack(vec("05","0 5"),vec("15","1 5"),vec("025","0 25"),
                            vec("035","5 03"),vec("1 123","0 023"),
                            vec("1 12 235","0 25 023"))

def witness(K,G,H):
    # Lift x-e0=Vv, v=(y,u). Rational multiplier, rounded outward only in
    # the final positive-definiteness verification, not in the model.
    V=K.row_join(EP)
    J=jac(G,e0)
    A=[V.T*m*V for m in blend((J*EP).inv(),G)]
    # Matrix preconditioner 4 (I+<A_i,A_j>/600)^{-1}, rational rounded.
    flat=sp.Matrix([list(m) for m in A])
    pre=4*(sp.eye(9)+flat*flat.T/600).inv()
    M=pre.applyfunc(lambda t:Q(sp.floor(t*10**5+Q(1,2)),10**5))
    testM=pd(M)
    Winv=sp.diag(sp.eye(4),4*sp.eye(9))
    r,c=Q(".0009"),Q("1.6")
    rho2=r**2*(1+c*c/4)
    cost=sum((A[i]*Winv*b for i,b in enumerate(blend(M,A))),sp.zeros(13))
    penalty=sp.diag(sp.zeros(4),M)-rho2*cost
    assert penalty==penalty.T
    Z=sp.kronecker_product(V,sp.eye(3))
    Y=Z.T*H*Z+sp.kronecker_product(penalty,sp.eye(3))
    eps=Q(".00178")
    assert Y==Y.T
    scale=10**9
    # Floor errors are <1/scale per entry and <39/scale in operator norm.
    lower=Y.applyfunc(lambda a:sp.floor(a*scale))-(39+scale*eps)*sp.eye(39)
    assert lower==lower.T
    check=pd(lower)
    return {"r":str(r),"c":str(c),"rho_sq":str(rho2),"multiplier":pack(M),
            "multiplier_LDL":testM,"scale":scale,"bound":str(eps),
            "rounded_lower_LDL":check}

def classes(N):
    # A support I allows kernel vectors N a with N[complement] a=0.
    # It is reference compatible exactly if target a = P+Q always vanishes.
    # Class representatives are constraints sufficient for a fit on I.
    target=sp.Matrix([[0,0,0,1,0,1]])
    groups=[sp.Matrix(rows) for rows in [
        [[1,0,0,0,0,0],[0,1,0,0,0,0],[0,0,1,0,0,0],[0,0,0,0,1,0]],
        [[0,0,1,0,0,0],[0,1,0,-1,0,1]],
        [[1,0,-1,-1,-1,1]],
        [[-1,1,0,0,1,0],[0,1,-1,-1,0,1]]]]
    # Class R+D uses A'=A, hence its first minus third coefficients cancel.
    maximal=[]
    counts=[0]*4
    for mask in sorted(range(1<<N.rows),key=int.bit_count):
        if any((m&mask)==m for m,_ in maximal):
            continue
        I=[i for i in range(N.rows) if mask>>i&1]
        B=N[I,:]
        if B.col_join(target).rank()!=B.rank():
            continue
        null=B.nullspace()
        Z=sp.Matrix.hstack(*null).T if null else sp.zeros(0,6)
        kind=next(i for i,g in enumerate(groups) if g.col_join(Z).rank()==g.rank())
        counts[kind]+=1
        maximal.append((mask,kind))
    assert len(maximal)==41 and counts==[38,1,1,1]
    return {"maximal_excluded_row_masks":maximal,"class_counts":counts}

def blind(K,T,A,B,D,R):
    assert not any(A[:3,:]) and not any(B[:3,:]) and not any(R[:3,:]) and not any(D[:3,:])
    # Axis n = T^{-1} e_Z (normalisation is immaterial for zeros).
    n=T.inv()[:,2]
    I=sp.kronecker_product(sp.eye(13),n)
    a=I.T*A*I
    b=I.T*B*I
    assert a==sp.eye(13)[:,11]*sp.eye(13)[11,:]
    assert b==sp.eye(13)[:,1]*sp.eye(13)[1,:]
    X=sp.kronecker_product(K,sp.eye(3)[:,0])
    Y=I*K
    tests={}
    for key,m,v,w in [
        ("I",Y.T*D*Y,[0,0,0,1],[0,1,0,0]),
        ("II",Y.T*(R+B)*Y,[1,0,0,0],[-1,-2,0,10]),
        ("III",X.T*(R+D)*X,[1,0,0,0],[0,0,0,1])]:
        pos=(sp.Matrix(v).T*m*sp.Matrix(v))[0]
        neg=(sp.Matrix(w).T*m*sp.Matrix(w))[0]
        assert pos>0>neg
        tests[key]={"positive":v,"negative":w,"values":[str(pos),str(neg)]}
    # For class IV take X source, y=t(a,b,-.17,-1), solve two quadratics
    # at t=0 after dividing by t^2 and invoke the implicit function theorem.
    blocks=[X.T*h*X for h in (D+A-B,R+B-A)]
    q=sp.Matrix([Q(".45530355"),Q("-.57589044"),Q("-.17"),-1])
    inv=sp.Matrix([list(2*(m*q)[:2,0]) for m in blocks]).inv()
    step=inv*sp.Matrix([(q.T*m*q)[0] for m in blocks])
    r=Q("1e-6")
    merged=[inv[i,0]*blocks[0]+inv[i,1]*blocks[1] for i in range(2)]
    h=max(abs(v) for v in step)
    lip=2*r*max(sum(abs(i) for i in m[:2,:2]) for m in merged)
    assert h+lip*r<r and lip<1
    tests["IV"]={"centre":pack(q),"radius":str(r),"initial_step":str(h),
                 "lip":str(lip),"image":str(h+lip*r)}
    return tests

def run():
    orders=regions()
    U=list(orders)
    N=columns(U)
    design=sp.Matrix([cut(u)for u in U])
    extra=sp.Matrix([cut(u,["35"])for u in U])
    angle=sp.Matrix([int(set("35")<=set(u))for u in U])
    assert N.rank()==6 and design.rank()==7 and not any(design.T*N)
    assert (N.T*angle)==sp.Matrix([0,0,0,1,0,1]) and N.T*extra==-2*N.T*angle
    with ZipFile(er.ARCHIVE) as z:
        h=er.readH("square",z)
    full=er.circuit(EDGES,"235",True)+sum((er.circuit(EDGES,v,True)for v in "014"),[])
    amps,d=er.build_amplitudes(h,full)
    C,counts={},{}
    for u in U:
        C[u],counts[u]=response(u,full,amps)
    def gram(col):
        return sp.Matrix(sum(int(a)*C[u] for a,u in zip(col,U) if a).tolist())/d**2
    A,B,Ap,PP,D,QQ=[gram(N[:,j]) for j in range(6)]
    A,B,Ap=-A,-B,-Ap
    assert A==Ap
    R=PP-QQ
    assert not any(R[:3,:])
    ref=pd(-PP[:3,:3],".0285")
    for u in U:
        c3,c5=C["03"][:3,:3],C["5"][:3,:3]
        joint=C["235"][:3,:3]-c3-c5
        assert np.array_equal(C[u][:3,:3],int("3" in u)*c3+int("5" in u)*c5+int(set("35")<=set(u))*joint)
    H=R+Q(3,2)*D+100*(A+B)
    v=N[:,3]-N[:,5]+Q(3,2)*N[:,4]-100*(N[:,0]+N[:,1])
    assert not any(design.T*v) and not any(extra.T*v) and not any(H[:3,:])
    print("Full region tests passed",counts,flush=True)
    raw,den,_=er.compute(h,EDGES,er.SPECS["square"][1].split())
    G=[sp.Matrix(m)/den for m in raw.values()]
    chart_cert=chart("square",G,sp.Matrix(raw["full_nl"])/den)
    K=sp.Matrix(chart_cert["K"]).applyfunc(Q)
    rows=local_paulis(h,4)
    T=sp.Matrix([rows[(0,p)] for p in (1,3,2)])
    assert T.det()
    M1=T[1:,:].T*T[1:,:]
    M2=T[:2,:].T*T[:2,:]
    for j,m in [(1,B),(11,A)]:
        assert m==sp.diag(sp.zeros(3*j),M1,M2,sp.zeros(39-3*j-6))
    print("Starting multiplier check",flush=True)
    cert=witness(K,G,H)
    print("Positive multiplier proof passed",flush=True)
    data={"edges":EDGES,"orders":orders,"rows":U,"counts":counts,"null":pack(N),
          "coefficients":pack(v),"contrast_squared_norm":str((v.T*v)[0]),
          "ref_positive":ref,"certificate":cert,
          "raw_den":d*d,"rows_raw":{k:m.tolist() for k,m in C.items()},
          "classes":classes(N),"blind":blind(K,T,A,B,D,R),"status":"PASS"}
    (HERE/"check.json").write_text(json.dumps(data,default=int,indent=1)+"\n",encoding="utf8")
    print("PASS. All pure-edge families and single-source augmented test.",flush=True)

if __name__=="__main__":
    run()
