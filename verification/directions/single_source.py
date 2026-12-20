"""Exact certificate for arbitrary site-4 Bloch axes and port-resolved square regions.
Use after ../charts/theorem.py. Only integer and rational comparisons are proof inputs.
"""
from pathlib import Path
from itertools import product
import sys,json
from zipfile import ZipFile
import sympy as s
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"charts"))
import theorem as t
from theorem import er,Q,pack,pd,eye,sq,upper
if not __debug__:raise RuntimeError("Enable assertions")
I=s.eye(3)
def matrix(rows):
    return s.Matrix(rows).applyfunc(Q)
def diagblock(T):
    return T[2::3,2::3]
def spectral(H,threshold):
    # Exact inertia via positive Schur pivots. If a pivot is nonpositive
    # the minimum eigenvalue cannot be strictly above the proposed shift.
    A=H-threshold*I
    while A.rows:
        p=A[0,0]
        if p<=0:return False
        A=A[1:,1:]-A[1:,0]*A[0,1:]/p
    return True

def interval(G,point):
    x=s.Matrix(point["centre_nums"])/point["centre_den"]
    P=point["pivots"]
    r=Q("1e-11")
    assert r<Q(point["radius"]) and Q(point["h"])+r*Q(point["q"])<r
    assert G==G.T and G.shape==(39,39)
    V=s.kronecker_product(x,I)
    H=V.T*G*V
    B=G*V
    def val(a,b):
        return r*sum(abs(B[3*i+a,b]+B[3*i+b,a]) for i in P)+r*r*sum(
            abs(G[3*i+a,3*j+b]) for i in P for j in P)
    D=s.Matrix(3,3,val)
    chi=max(sum(D[i,:]) for i in range(3))
    lo,hi=Q(0),Q(1)
    assert spectral(H,lo) and not spectral(H,hi)
    for _ in range(75):
        m=(lo+hi)/2
        if spectral(H,m):lo=m
        else:hi=m
    lower=Q(s.floor((lo-chi)*10**16),10**16)
    higher=Q(s.ceiling((hi+chi)*10**16),10**16)
    assert lower>0 and spectral(H,lower+chi) and not spectral(H,higher-chi)
    return dict(min_axis_lower=str(lower),min_axis_upper=str(higher),
                pivot_max_radius=str(r),centre=pack(H),delta=pack(D),chi=str(chi))

def cut_and_peel(edges,u):
    # 'a' means the FIRST open leg of vertex 3; no matter attached.
    V=set('012345')
    ports=[(i,"p"+i+str(k)) for i in sorted(V) for k in range(5-sum(i in e for e in edges))]
    assert len(ports)==16
    X=set(u)&V
    leaves={p for i,p in ports if i in X}
    if "a" in u:leaves.add("p30")
    def cut(Y):
        return [int(len(set(e)&Y)==1) for e in edges]+[int((i in Y)!=(l in leaves)) for i,l in ports]
    def peel(side,target):
        fixed=set()
        order=""
        while side-fixed:
            for i in sorted(side-fixed):
                n=sum(i==v and p in target for v,p in ports)+sum(i in e and bool(set(e)&fixed) for e in edges)
                if n>=3:break
            else:raise ValueError("invalid peel",u)
            order+=i
            fixed.add(i)
        return order
    a=peel(X,leaves)
    b=peel(V-X,{p for _,p in ports}-leaves)
    c=cut(X)
    assert len(leaves)==len(X)+sum(c)
    gaps=[]
    for bits in product((False,True),repeat=6):
        Y={str(i) for i,k in enumerate(bits) if k}
        if Y==X:continue
        diff=sum(cut(Y))-sum(c)
        assert diff>=len(X^Y)
        gaps.append(diff)
    return dict(ports=sorted(leaves),peels=(a,b),cut=c,minimum=sum(c),gap=min(gaps))

def all_paulis(edges,full,amps,den,region):
    """Pull every regional basis operator through the physical network.
    Neither the source selection rule nor the local erasure table is assumed.
    Return the negative Gram after subtracting the matter marginal.
    """
    u=region.replace("a","")
    patch=er.circuit(edges,u)
    wires=["m"+v for v in u]+["e"+e for e in edges if len(set(e)&set(u))==1]
    if "a" in region:wires.append("p30")
    rows={}
    seen=set()
    for op in product(range(4),repeat=len(wires)):
        phys,s1=er.propagate(dict(zip(wires,op)),patch)
        pre,s2=er.propagate(phys,full,True)
        base,_=er.fold(pre)
        assert base not in seen
        seen.add(base)
        for i,digit in enumerate([1,3,2]):
            a=pre.get("m4",0)
            key=pre.copy()
            key["m4"]=a^digit
            s3=-1 if (a&2 and digit&1) else 1
            label,s4=er.fold(key)
            assert any(label) # baseline is independent of all three axes
            if label not in amps:continue
            exp=(op.count(3)+int(digit==3))%4
            v=amps[label][exp%2,:]
            if not any(v):continue
            # In these particular regions all nonzero source amplitudes
            # have cut support only. No matter term is discarded on input.
            assert not any(op[:len(u)]) and any(op[len(u):])
            sign=s1*s2*s3*s4*(-1)**(exp//2)
            row=rows.setdefault(op,[0]*39)
            for j,num in enumerate(v):
                row[3*j+i]=int(2*sign*num)
    F=s.Matrix(list(rows.values())) if rows else s.zeros(0,39)
    return -F.T*F/(den**2), ["".join("IXZY"[k] for k in op) for op in rows]

def tensor_test(edges,full):
    # Source site 4 is not touched by U3. Only nontrivial input columns on
    # q1 or q2 are listed, with the Hermitian Pauli phases restored.
    gate=full[0]
    assert gate[:3]==(3,["q1","q2","m3"],["e23","p30","p31"])
    table={}
    for u,v in product(range(4),repeat=2):
        if u==v==0:continue
        inp=(u,v,0)
        dst,sg=er.dictionary(gate[-1],False)[inp]
        delta=inp.count(3)-dst.count(3)
        assert delta%2==0
        sg*=(-1)**((delta//2)%2)
        name=lambda p:"".join("IXZY"[k] for k in p)
        if not dst[2]:
            assert (name(inp),name(dst),sg) in [("ZZI","XXI",1),("XXI","YYI",1),("YYI","ZZI",1)]
        table[name(inp)]=("+" if sg==1 else "-")+name(dst)
    print("U3",table)
    return table

def weighted_bound(K,U,R0,G,H,m0,d0,claim):
    # The multiplier exploits u_i=-v^T A_i v. Evaluate with exact
    # rationals and leave an operator-norm reserve for entrywise flooring.
    V=K.row_join(U)
    W_inv=s.diag(s.eye(4),4*s.eye(9))
    rho2=Q(".0009")**2*(1+Q("1.6")**2/4)
    forms=[V.T*h*V for h in t.blend(R0,G)]
    flat=s.Matrix([list(h) for h in forms])
    W=Q(m0)*(s.eye(9)+flat*flat.T/d0).inv()
    M=W.applyfunc(lambda q:Q(s.floor(q*10**8+Q(1,2)),10**8))
    proofM=pd(M)
    cost=sum((a*W_inv*b for a,b in zip(forms,t.blend(M,forms))),s.zeros(13))
    penalty=s.diag(s.zeros(4),M)-rho2*cost
    S=s.kronecker_product(V,I)
    assert H==H.T and not any(H[:3,:])
    Y=S.T*H*S+s.kronecker_product(penalty,I)
    assert Y==Y.T
    scale=10**11
    B=Y.applyfunc(lambda x:s.floor(x*scale))-(39+scale*Q(claim))*s.eye(39)
    test=pd(B)
    return dict(m0=m0,d0=d0,M=pack(M),positive_M=proofM,scale=scale,claim=claim,
                rho_squared=str(rho2),positive_lower=test)

def square(d,H,g):
    edges=er.SPECS["square"][0].split()
    full=er.circuit(edges,"235",True)+sum((er.circuit(edges,v,True) for v in "014"),[])
    amps,den=er.build_amplitudes(H,full)
    assert den**2==d["den"]
    tab=tensor_test(edges,full)
    cuts={}
    signatures={}
    # Also audit the site-4 rows of the original square patch list.
    for key in ["a","25a","25","12","235","05","15","0","1","5"]:
        cuts[key]=cut_and_peel(edges,key)
        G,signatures[key]=all_paulis(edges,full,amps,den,key)
        if "C"+key in g:assert g["C"+key]==G
        g["C"+key]=G
    for i,j in (("0","5"),("1","5"),("25","a")):
        assert s.Matrix(cuts[i]["cut"])+s.Matrix(cuts[j]["cut"])==s.Matrix(cuts[i+j]["cut"])
    assert all(g["C"+i]==s.zeros(39) for i in ["a","0","1","12"])
    # Across all the listed rows, reference responses fit just edges 45,34.
    w45=g["C5"][:3,:3]
    w34=g["C235"][:3,:3]-w45
    for key,meta in cuts.items():
        fit=meta["cut"][edges.index("45")]*w45+meta["cut"][edges.index("34")]*w34
        assert g["C"+key][:3,:3]==fit
    D=g["C25"]+g["Ca"]-g["C25a"]
    E=g["D0_5"]
    W=g["D1_5"]
    assert W==g["C5"]-g["C25"]
    # A second construction uses only the three local source traces at 4.
    local=t.local_paulis(H,4)
    def v(p,q):
        return s.Matrix(local["IXZY".index(p),"IXZY".index(q)])
    T=s.Matrix.vstack(*(v("I",p).T for p in "XYZ"))
    A=T[1:,:].T*T[1:,:]
    B=T[:2,:].T*T[:2,:]
    assert T==matrix(d["local"]["4"]["C"]) and T.det()!=0
    nA=T.inv()[:,0]; nB=T.inv()[:,2]
    assert A*nA==s.zeros(3,1) and B*nB==s.zeros(3,1)
    R=s.Matrix([[0,0,1],[0,1,0],[-1,0,0]])
    assert R.T*R==I and R.det()==1
    rotation=[pd(P+R.T*P*R,".0223") for P in (A,B)]
    for P in (A,B):
        assert P.rank()==2
        # The positive eigenvalues are those of the relevant 2x2 row Gram.
    positive=[pd(M*M.T,".0234") for M in [T[1:,:],T[:2,:]]]
    check=s.zeros(39)
    blocks={}
    for p,letters,i,j,C in [("Z","YZ",5,11,A),("X","XY",6,12,B)]:
        for q in "IXYZ":
            z=s.zeros(39,1)
            z[3*i:3*i+3,0]=v(p,q)
            if q in letters:z[3*j:3*j+3,0]=v(p,q)
            check+=z*z.T
        ix=[3*k+l for k in (i,j) for l in range(3)]
        block=(D+E)[ix,ix]
        blocks[p]=dict(B=pack(block),pivots=pd(block,".000217"))
    assert D==check
    assert E==s.diag(s.zeros(33),A,B)
    assert W==s.diag(s.zeros(3),A,B,s.zeros(30))
    # Rebuild the contraction data from all eight physical Grams.
    G=[s.Matrix(m)/d["den"] for m in d["grams"].values()]
    assert d["chart"]["F"]==[1,2,11,12]
    F=d["chart"]["F"];P=d["chart"]["P"]
    U=eye[:,P]
    J=t.jac(G,t.e0)
    R0=(J*U).inv()
    K=eye[:,F]-U*R0*J[:,F]
    assert K==matrix(d["chart"]["K"])
    M=K[[5,6],:]
    selected=t.blend(R0[[P.index(5),P.index(6)],:],G)
    bounds=t.triple(selected,K,U,(109,38,31))
    r,c=Q(d["chart"]["r"]),Q(d["chart"]["c"])
    eta=r*(109+2*c*38+31*c*c)
    assert eta<Q(".28")
    mu=Q(".0004")
    h=Q(".000217")
    alpha=Q(".0034")
    lam=Q(".000094")
    certificates=[]
    for z in [0,1]:
        L=s.diag(alpha*z,alpha*(1-z),h,h)+(h*mu/(h+mu))*M.T*M
        certificates.append(pd(L,lam+mu*Q(".28")**2))
    assert (r,c)==(Q(".0009"),Q("1.6")) and M[:,:2].det()!=0
    pair=weighted_bound(K,U,R0,G,D+E,".009",6000,".0000097")
    triple=weighted_bound(K,U,R0,G,D+E+W,".15",5000,".00049")
    assert not any(D[:3,:]) and D[33:36,33:36].rank()==2
    # Exact contrast on distinct measured rows.
    rows={"0":1,"1":1,"5":2,"05":-1,"15":-1,"25":1,"a":1,"25a":-1}
    assert sum((q*s.Matrix(cuts[u]["cut"]) for u,q in rows.items()),s.zeros(23,1))==s.zeros(23,1)
    assert sum(q*q for q in rows.values())==11
    port={"C25a":g["C25a"],"Ca":g["Ca"],"C25":g["C25"],"D":D}
    nums={k:(m*d["den"]).applyfunc(s.Integer).tolist() for k,m in port.items()}
    assert all(s.Matrix(nums[k])/d["den"]==m for k,m in port.items())
    return {"A":pack(A),"B":pack(B),"A_plus_B":pd(A+B,alpha),"axes":[pack(nA),pack(nB)],
            "positive_subspaces":positive,"rotation":rotation,"ports":cuts,"labels":signatures,
            "U3":tab,"blocks":blocks,"numerators":nums,"den":d["den"],"M":pack(M),
            "estimates":bounds,"eta":str(eta),"mu":str(mu),"strict_bound":str(lam),
            "elementary_pivots":certificates,"contrast":rows,"pair":pair,"triple":triple,
            "derivative_minor":str(M[:,:2].det()),
            "supplemented_point":interval(E+W+D,d["point"])}

def run():
    data=json.loads((ROOT.parent/"charts/certificate.json").read_text(encoding="utf8"))
    out={}
    with ZipFile(er.ARCHIVE) as z:
        for graph,d in data.items():
            h=er.readH(graph,z)
            g={k:s.Matrix(v)/d["site4"]["den"] for k,v in d["site4"]["numerators"].items()}
            w=g["Dsum"] if graph=="bridge" else g["D1_5"]
            assert w==(g["C35"]-g["C235"] if graph=="bridge" else g["C5"]-g["C25"])
            out[graph]={"original":interval(w,d["point"]),"both":interval(g["Dsum"],d["point"])}
            if graph=="square":
                out["terminal"]=square(d,h,g)
            print(graph)
            for k in ("original","both"):
                print(k,[float(Q(out[graph][k][key])) for key in ["min_axis_lower","min_axis_upper"]])
    out["status"]="PASS"
    (ROOT/"single_source.json").write_text(json.dumps(out,indent=1,default=int)+"\n",encoding="utf8")
    print("PASS. All exact Bloch, cut, port, and full-ball certificates.")
if __name__=="__main__":run()
