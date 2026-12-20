"""Exact, reproducible regular-level and disconnected-response certificates.

Run python -B theorem.py. Proof inputs: the two tensors in dense/inputs.zip,
literal rational enclosures of the historical points, and the hard-coded
rational nodes in continuation.py. No floating-point roots or Gram approximations.
"""
from itertools import product
from pathlib import Path
from zipfile import ZipFile
import sys, json
import numpy as np
import sympy as s

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"dense"))
import exact_resources as er
import certify as global_bell

if not __debug__:
    raise RuntimeError("Run without -O")
Q=s.Rational
eye=s.eye(13)
e0=eye[:,0]
CHART={
 "bridge":([2,5,6,12],"0.003","0.21",(55,25,47)),
 "square":([1,2,11,12],"0.0009","1.6",(659,203,174))
}
def sq(X):
    return sum((a*a for a in X),Q(0))
def norm2(tensors):
    return sum(sq(m) for m in tensors)
def upper(q2):
    # Outward bound (integer square root, absolute mesh 10^-12).
    from math import isqrt
    v=Q(q2)*10**24
    return Q(1+isqrt(int(v.p)//int(v.q)),10**12)
def pd(A,lower=0):
    assert A==A.T
    A=A-Q(lower)*s.eye(A.rows)
    # Rational LDL pivots. Their first k products are the leading minors.
    piv=[]
    while A.rows:
        p=A[0,0]
        assert p>0, (p,A.rows)
        piv.append(str(p))
        A=A[1:,1:]-A[1:,0]*A[0,1:]/p
    return {"strict_lower":str(lower),"LDL":piv}
def pack(A):
    return [[str(x) for x in row] for row in A.tolist()]
def jac(G,x):
    return s.Matrix([list(2*g*x) for g in G]+[[1]*13])
def f(G,x):
    return s.Matrix([(x.T*g*x)[0]-g[0,0] for g in G]+[sum(x)-1])
def blend(R,G):
    return [sum((R[i,j]*g for j,g in enumerate(G)),s.zeros(13)) for i in range(R.rows)]
def triple(A,K,E,limits):
    vals=[norm2([L.T*m*R for m in A]) for L,R in ((K,K),(K,E),(E,E))]
    assert all(u<n*n for u,n in zip(vals,limits))
    return {"squared":list(map(str,vals)),"strict_upper":limits}

def chart(graph,G,gnl):
    F,r,c,limits=CHART[graph]
    r,c=map(Q,(r,c))
    P=sorted(set(range(13))-set(F))
    E=eye[:,P]
    J=jac(G,e0)
    R=(J*E).inv()
    K=eye[:,F]-E*R*J[:,F]
    assert R*J*E==s.eye(9) and J*K==s.zeros(9,4) and K[F,:]==s.eye(4)
    A=blend(R,G)
    cert={"F":F,"P":P,"r":str(r),"c":str(c),"K":pack(K),
          "J_pivot_det":str((J*E).det()),"G_NL":pd(gnl,1),
          "bounds":triple(A,K,E,limits)}
    a,b,d=limits
    image=r*(a+2*b*c+d*c*c)
    q=2*r*(b+c*d)
    assert image<c and q<1
    cert["image_factor"],cert["contraction"]=map(str,(image,q))
    L=2*r*(a+b*c)/(1-q)
    cert["u_Lipschitz"]=str(L)
    if graph=="bridge":
        for i,active,lim in [(0,[5,6,11,12],(109,54,85)),(1,[1,2,9,10],(61,32,58))]:
            ka=K[active,:]
            T=ka.inv()*E[active,:]
            A1=blend(T*R,G)
            a1,b1,d1=lim
            eta=r*(a1+2*b1*c+d1*c*c)
            lip=2*r*(a1+b1*c+(b1+c*d1)*L)
            assert eta<1 and lip<1
            cert["projection_"+str(i)]={"active":active,"K_active_det":str(ka.det()),
                "bounds":triple(A1,K,E,lim),"eta":str(eta),"Lipschitz_error":str(lip)}
    print(graph,"r",r,"image factor",float(image),"q",float(q),flush=True)
    return cert

def regions(graph,site):
    if graph=="bridge":
        return "0 1 35 035 135 235".split(),"35"
    if site==4:
        return "0 1 5 05 15 25".split(),"5"
    return "0 1 4 04 14".split(),"4"

def cut_checks(edges,reg,B):
    # All assignments of the six tensors, open ports fixed, unit costs.
    V=set("012345")
    leaves={u:5-sum(u in e for e in edges) for u in V}
    def cut(X):
        return s.Matrix([int(len(X&set(e))==1) for e in edges])
    def peel(X):
        Y=V.copy()
        order=""
        while X&Y:
            v=next(v for v in sorted(X&Y) if sum(v in e and set(e)<=Y for e in edges)<=2)
            Y.remove(v)
            order+=v
        return order
    result={}
    for u in reg:
        X=set(u)
        assert sum(leaves[v] for v in X)==len(X)+sum(cut(X))
        gap=100
        for bits in product((0,1),repeat=6):
            Y={str(i) for i,b in enumerate(bits) if b}
            if X!=Y:
                diff=sum(cut(Y))-sum(cut(X))+sum(leaves[v] for v in X^Y)
                assert diff>=len(X^Y)
                gap=min(gap,diff)
        assert gap==1
        result[u]=[peel(X),peel(V-X),int(gap)]
    for v in "01":
        assert cut(set(v+B))==cut(set(v))+cut(set(B))
    return result

def responses(graph,site,h,edges,full,amps,den):
    reg,B=regions(graph,site)
    cuts=cut_checks(edges,reg,B)
    C={u:s.Matrix(global_bell.source_gram(edges,u,full,amps,site).tolist())/den for u in reg}
    D={i:C[i]+C[B]-C[i+B] for i in "01"}
    assert all(v==v.T and v[:3,:]==s.zeros(3,39) for v in D.values())
    if graph=="bridge":
        assert D["0"]+D["1"]==C["35"]-C["235"]
    elif site==4:
        assert D["1"]==C["5"]-C["25"]
    # Reference fit on precisely the listed rows (separate coefficients per source).
    weights={"45":C[B][:3,:3]}
    for u in reg:
        assert C[u][:3,:3]==sum((w for e,w in weights.items() if len(set(e)&set(u))==1),s.zeros(3))
    matrices={"C"+k:v for k,v in C.items()}
    matrices.update({"D"+k+"_"+B:v for k,v in D.items()})
    matrices["Dsum"]=D["0"]+D["1"]
    details={"cuts":cuts,"den":den,"numerators":{k:(v*den).applyfunc(s.Integer).tolist() for k,v in matrices.items()}}
    assert all(s.Matrix(details["numerators"][k])/den==m for k,m in matrices.items())
    return D,details

def local_paulis(h,site):
    # Independent local trace: expand Gamma for the two incident ports.
    # Digit 3 is real XZ with external phase i. Tensor port order is fixed.
    m=h[site]
    d=max(float(z).as_integer_ratio()[1] for z in m.view(np.float64).flat)
    def lift(a):
        return np.vectorize(lambda z:int(Q(*float(z).as_integer_ratio())*d),otypes=[object])(a)
    kr,ki=-lift(m.imag)@er.T,lift(m.real)@er.T
    rows={}
    for col,a in enumerate((1,3,2)):
        re,im=[(k@er.P[a]@er.T.T).reshape(4,8,4,8).trace(axis1=1,axis2=3) for k in (kr,ki)]
        if a==3:
            re,im=-im,re
        re,im=re+re.T,im-im.T
        for p in product(range(4),repeat=2):
            k=p.count(3)
            v=int(np.trace(er.word(p)@(im if k%2 else re)))
            rows.setdefault(p,[]).append(Q(v if k in (0,3) else -v,32*d))
    assert not any(rows[0,0])
    return rows

def bridge_check(D,h,K):
    # Independent local reconstruction with explicit real P -> C P C^T tables.
    row=local_paulis(h,4)
    lookup={(sig*er.word(p)).tobytes():(sig,p) for p in product(range(4),repeat=4) for sig in (1,-1)}
    features={i:{} for i in "01"}
    for j,route in enumerate(er.ROUTES):
        order=np.arange(16)
        if route is not None:
            u,v=route
            order^=((order>>(3-u))&1)<<(3-v)
        for p,b in row.items():
            word=er.word((0,0)+p)
            sig,q=lookup[word[np.ix_(order,order)].tobytes()]
            phase=p.count(3)-q.count(3)
            assert phase%2==0 and not (q[0] and q[1])
            if q[0] or q[1]:
                i="1" if q[0] else "0"
                z=features[i].setdefault(q,s.zeros(1,39))
                z[:,3*j:3*j+3]+=sig*((-1)**((phase//2)%2))*s.Matrix([b])
    out={}
    for i,active,mu in [("0",[5,6,11,12],"0.00116"),("1",[1,2,9,10],"0.00158")]:
        F=s.Matrix.vstack(*features[i].values())
        ix=[3*j+t for j in active for t in range(3)]
        assert F.T*F==D[i] and not any(F[:,sorted(set(range(39))-set(ix))])
        B=D[i][ix,ix]
        L=s.kronecker_product(K[active,:],s.eye(3))
        out[i]={"active":active,"block":pack(B),"all_axes":pd(B,".0126"),
                "Z":pd(B[2::3,2::3],".0366"),"pulled":pd(L.T*B*L,mu)}
    return out

def square_check(D4,D5,h):
    blocks={}
    result={}
    for site,D in [(4,D4),(5,D5)]:
        rows=local_paulis(h,site)
        C=s.Matrix([rows[(0,p) if site==4 else (p,0)] for p in (1,3,2)])
        assert C.det()!=0
        A=C[1:,:].T*C[1:,:]
        B=C[:2,:].T*C[:2,:]
        assert A.rank()==B.rank()==2
        blocks[site]=A,B
        for v,routes in [("0",(11,12)),("1",(1,2))]:
            expected=s.zeros(39)
            for j,m in zip(routes,(A,B)):
                expected[3*j:3*j+3,3*j:3*j+3]=m
            assert D[v]==expected
        result[str(site)]={"C":pack(C),"A":pack(A),"B":pack(B),"det":str(C.det()),
                           "A_Z":str(A[2,2]),"B_Z":str(B[2,2])}
    A,B=blocks[4]
    assert min(A[2,2],B[2,2])>Q(".0046")
    result["sum4"]=pd(A+B,".0034")
    for key,L,M in [("A",A,B),("B",B,A)]:
        v=L.nullspace()[0]
        quot=(v.T*M*v)[0]/sq(v)
        assert 0<quot<Q(".0084")
        result["kernel_"+key]={"line":pack(v),"quotient":str(quot)}
    for name,m,t in zip(("A","B"),blocks[4],blocks[5]):
        result["combined_"+name]=pd(m+t,".0041")
        assert (m+t)[2,2]>Q(".01257")
    return result

def run(graph,z):
    spec=er.SPECS[graph]
    edges=spec[0].split()
    h=er.readH(graph,z)
    raw,den,_=er.compute(h,edges,spec[1].split())
    assert len(raw)==8
    G=[s.Matrix(m)/den for m in raw.values()]
    assert all(g==g.T for g in G)
    full=er.circuit(edges,"235",True)+sum((er.circuit(edges,v,True) for v in "014"),[])
    amps,d=er.build_amplitudes(h,full)
    assert d*d==den
    certificate={"physical_input_digest":spec[-1],"den":den,"grams":raw,
                 "chart":chart(graph,G,s.Matrix(raw["full_nl"])/den)}
    K=s.Matrix(certificate["chart"]["K"]).applyfunc(Q)
    D4,certificate["site4"]=responses(graph,4,h,edges,full,amps,den)
    if graph=="bridge":
        certificate["local"]=bridge_check(D4,h,K)
    else:
        D5,certificate["site5"]=responses(graph,5,h,edges,full,amps,den)
        certificate["local"]=square_check(D4,D5,h)
    centre,cert=global_bell.banach(graph,raw,den)
    certificate["point"]=cert
    from continuation import fan
    certificate["continuation"]=fan(graph,G,centre,cert,CHART[graph][0],jac,f,blend,norm2,sq,upper)
    return certificate

if __name__=="__main__":
    with ZipFile(er.ARCHIVE) as archive:
        output={g:run(g,archive) for g in CHART}
    (ROOT/"certificate.json").write_text(json.dumps(output,default=int,indent=1)+"\n",encoding="utf8")
    print("PASS. Exact graph, quotient, Bloch, chart and continuation tests.")
