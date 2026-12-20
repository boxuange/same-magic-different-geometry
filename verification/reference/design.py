"""Check all shared coefficient identities and strict inequalities over Q.
Reads only the outputs of exact.py. All weights below are in Hessian units.
"""
from itertools import combinations_with_replacement
from exact import HERE, V, ORIG, block, neighbors, cut, ZERO, pack, Q, sp, json


def mat(x):
    return sp.Matrix([[Q(v) for v in row] for row in x])


def minors(A):
    return [A[:i,:i].det() for i in (1,2,3)]


def min_cert(A, digits=13):
    # Bisection by exact leading principal minors, no eigenvalue solver.
    assert A==A.T
    lo,hi = 0,10**digits
    while hi-lo>1:
        mid = (lo+hi)//2
        if min(minors(A-Q(mid,10**digits)*sp.eye(3)))>0:
            lo = mid
        else:
            hi = mid
    x,y = Q(lo,10**digits),Q(hi,10**digits)
    left,right = [minors(A-t*sp.eye(3)) for t in (x,y)]
    assert min(left)>0>=min(right) and lo>0
    return dict(interval=[str(x),str(y)],lower_minors=list(map(str,left)),
                upper_minors=list(map(str,right)))


def read(g):
    data = json.loads((HERE/(g+".json")).read_text(encoding="utf8"))
    E = data["edges"]
    R = data["regional"]
    G = {k:mat(m) for k,m in data["grams"].items()}
    C = {}
    for u,r in R.items():
        m = mat(r["C"])
        ext = r["exterior"]
        assert m==m.T and m.shape==(3*len(ext),)*2
        for i in ext:
            for j in ext:
                C[u,i,j] = block(ext,m,i,j)
    return E, R, G, C


def check(g):
    E,R,G,C = read(g)
    B = g=="bridge"
    base = ORIG[g]
    joint = ["4:35"]
    tri = [i+":"+t.replace(i,"") for t in ("012","345") for i in t]
    keys = [k for k in G if len(k)==3]
    assert len(keys)==14
    seen = sorted({i+":"+neighbors(E,i,u) for u,r in R.items()
                   for i in r["exterior"] if len(neighbors(E,i,u))==2})
    hub = [k for k in seen if k[0] in "23"]
    safe = [u for u in R if not R[u]["exposed_hubs"]]
    assert (len(R),len(safe),len(seen),len(hub))==((24,16,8,4) if B else (20,14,10,6))
    lifts = {}
    weights = {k:-G[k] for k in keys}
    for k in seen:
        i,s = k.split(":")
        us = [u for u in R if i not in u and neighbors(E,i,u)==s]
        u = us[0]
        D = -C[u,i,i]-sum((G[i+":"+a] for a in s),ZERO)
        weights[k] = -D
        record = dict(regions=us,positive_loss=pack(D),zz=str(D[2,2]),**min_cert(D))
        if k in hub:
            j, = [t for t in neighbors(E,i) if t not in s]
            M = C[u,i,j]
            assert M.det()!=0
            assert len({neighbors(E,j,v) for v in us})==1
            assert all(C[v,i,j]==M for v in us)
            record.update(other=j,mixed_ij=pack(M),mixed_determinant=str(M.det()))
            weights["m"+k] = C[u,min(i,j),max(i,j)]
        else:
            assert D==G[k]
        lifts[k] = record

    def design(U,corners=(),mix=(),alias=False):
        obs = [(u,i,j) for u in U for i,j in combinations_with_replacement(R[u]["exterior"],2)]
        cols = keys+list(corners)+["m"+k for k in mix]
        def entry(u,i,j,k):
            if k.startswith("m"):
                t,s = k[1:].split(":")
                return int(i!=j and t in (i,j) and neighbors(E,t,u)==s and
                           (j if i==t else i) in neighbors(E,t))
            return int(i==j==k[0] and set(k[2:])<=set(u))
        D = sp.Matrix([[entry(*row,k) for k in cols] for row in obs])
        Y = sp.Matrix([list(C[o]) for o in obs])
        A,piv = D.rref()
        rank = len(piv)
        assert A.rank()==rank
        W = sp.Matrix([list(weights.get(k,ZERO)) for k in cols])
        if alias:
            W[cols.index("4:3"),:] = sp.Matrix([list(-G["4:3"]-G["4:35"])])
        gaps = Y-D*W
        if gaps.is_zero_matrix:
            eta2 = sp.Integer(0)
        else:
            F = D[:,piv]
            err = Y-F*((F.T*F).inv()*(F.T*Y))
            assert (D.T*err).is_zero_matrix
            eta2 = err[:,8].dot(err[:,8])
        return dict(observations=len(obs),rank=rank,eta_Z_squared=str(eta2),
                    exact_shared_solution=bool(gaps.is_zero_matrix),
                    component_count=sum(6 if i==j else 9 for u,i,j in obs))

    reports = {}
    if B:
        reports["original"] = design(base,tri)
        reports["pure_edges"] = design(base)
        assert Q(reports["pure_edges"]["eta_Z_squared"])==sum(G[k][2,2]**2 for k in ("0:12","1:02"))/3
        accepted = safe
        mask = tri
        assert C["35","4","4"]==C["235","4","4"]
    else:
        reports["original"] = design(base,alias=True)
        reports["plus03"] = design(base+["03"])
        reports["plus03_repaired"] = design(base+["03"],joint)
        assert Q(reports["plus03"]["eta_Z_squared"])==Q(2,5)*G["4:35"][2,2]**2
        accepted = base+["05","14"]
        mask = []
        assert C["5","4","4"]==C["25","4","4"]
        reports["maximal_with_one_joint"] = design(accepted+["03"],joint)
    reports["maximal_original"] = design(accepted,mask,alias=not B)
    reports["safe_with_pairs"] = design(safe,seen)
    reports["whole_with_mixed"] = design(list(R),seen,hub)
    assert reports["whole_with_mixed"]["rank"]==len(weights)
    assert reports["original"]["rank"]==(16 if B else 14)
    assert reports["original"]["observations"]==(106 if B else 96)
    assert all(r["exact_shared_solution"] for n,r in reports.items() if n not in ("pure_edges","plus03"))

    # Each excluded patch violates a relation using only original rows
    # and that patch. In all directions the indicated loss is positive.
    forbidden = {}
    for u in sorted(set(R)-set(accepted)):
        if u=="03":
            i,both,a,b = "4","235","03","5"
        else:
            i = next(iter(R[u]["exposed_hubs"]),None)
            if i is None:
                i, = [v for v in R[u]["exterior"] if len(neighbors(E,v,u))==2]
            both = u
            a,b = [next(z for z in base if i not in z and neighbors(E,i,z)==v)
                   for v in neighbors(E,i,u)]
        s = neighbors(E,i,both)
        assert len(s)==2 and (not B or i+":"+s not in tri)
        assert sorted(neighbors(E,i,a)+neighbors(E,i,b))==list(s)
        assert len(neighbors(E,i,a))==len(neighbors(E,i,b))==1
        k = i+":"+s
        assert C[both,i,i]-C[a,i,i]-C[b,i,i]==weights[k]
        assert {a,b,both}-set(base)=={u}
        forbidden[u] = dict(site=i,both=both,singletons=[a,b],certificate=k)
    out = dict(designs=reports,maximal_original=accepted,safe=safe,excluded=forbidden,
               weights_Hessian_units={k:pack(m) for k,m in weights.items()},pair_tests=lifts)
    if not B:
        L = G["4:35"]
        test = minors(L-Q(".0285")*sp.eye(3))
        assert min(test)>0
        U4 = [u for u in base+["03"] if "4" not in u]
        incidence = sp.Matrix([[int(e in cut(E,u)) for e in E] for u in U4])
        eta = sp.Matrix([int(set("35")<=set(u)) for u in U4])
        z = sp.Matrix([-1,1,0,1,1,-1,1])/2
        assert incidence.det()!=0 and incidence*z==eta
        assert all(C[u,"4","4"]==-sum((G["4:"+j] for j in neighbors(E,"4",u)),ZERO)-
                   (incidence*z)[r]*L for r,u in enumerate(U4))
        identities = [(["035"],["03","5"]),(["1","12","235"],["0","25","023"])]
        for plus,minus in identities:
            assert all(sum(e in cut(E,u) for u in plus)==sum(e in cut(E,u) for u in minus) for e in E)
            assert sum((C[u,"4","4"] for u in plus),ZERO)-sum((C[u,"4","4"] for u in minus),ZERO)==-L
        out.update(minors_at_0285=list(map(str,test)),
                   remote=dict(rows=U4,order=E,incidence=[list(map(int,r)) for r in incidence.tolist()],
                               determinant=str(incidence.det()),weights=list(map(str,z))))
    return out


if __name__=="__main__":
    result = {g:check(g) for g in ORIG}
    for g,a in result.items():
        for n,r in a["designs"].items():
            print(g,n,r["observations"],r["component_count"],r["rank"],float(Q(r["eta_Z_squared"]))**.5)
        print(g,a["excluded"])
    (HERE/"design.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
