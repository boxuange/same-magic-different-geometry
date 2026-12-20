"""Exact region-choice and reference-identification certificates.

Inputs are the integer matrices rebuilt in recovery/exact.py and the
source-4 response forms rebuilt in charts/theorem.py. No decimal number
is used to decide a sign, rank, nonzero polynomial or solution count.
"""
from pathlib import Path
import json
from collections import Counter
from itertools import combinations
from hashlib import sha256
import sympy as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P = 2147483647
SPECS = {
    "bridge": ("01 12 02 23 34 45 35", "12 02 34 35 235", [2,5,6,12]),
    "square": ("01 12 23 03 34 45 25", "25 12 34 03 235", [1,2,11,12])
}


def regions_from_edges(edges):
    # For a patch with k logical vertices, the square-map requirement is
    # #open = k + #cut. Check that both sides peel by independent recursion.
    V = set("012345")
    adj = {v:{w for e in edges if v in e for w in e if w!=v} for v in V}

    def peel(side, peeled=frozenset()):
        if not side:
            return True
        return any(peel(side-{v},peeled|{v}) for v in side if len(adj[v]-peeled)<=2)

    def components(side):
        todo = set(side)
        result = []
        while todo:
            cur = {min(todo)}
            while True:
                new = cur | {w for v in cur for w in adj[v] if w in todo}
                if new == cur:
                    break
                cur = new
            todo -= cur
            result.append("".join(sorted(cur)))
        return result

    out = {}
    for n in range(1,7):
        for tup in combinations(sorted(V),n):
            s = set(tup)
            if sum(5-len(adj[v]) for v in s) != n + sum(len(adj[v]-s) for v in s):
                continue
            if not (peel(s) and peel(V-s)):
                # Exclusion by local dimension: a degree-three component
                # alone has four inputs but only two physical output qubits.
                assert any(len(adj[v])==3 and not (adj[v] & s) for v in s)
                continue
            out["".join(tup)] = components(s)
    return out


def add_modular_row(row, basis):
    """Incremental Gaussian elimination over a second prime, without projection."""
    w = [int(a)%P for a in row]
    for j,u in basis:
        if w[j]:
            c=w[j]
            w=[(x-c*y)%P for x,y in zip(w,u)]
    try:
        j = next(k for k,a in enumerate(w) if a)
    except StopIteration:
        return basis
    scale = pow(w[j],-1,P)
    return basis+[(j,[(x*scale)%P for x in w])]


def incidence_rank(codes):
    """Rank over F_2 of the reduced incidence types via bit elimination."""
    basis={}
    for c in codes:
        while c:
            j=c.bit_length()-1
            if j not in basis:
                basis[j]=c
                break
            c ^= basis[j]
    return len(basis)


def panel_check(g,base,R,parts,columns):
    # The auxiliary graph restricted to non-root edges must be bipartite.
    connected=[u for u,a in parts.items() if len(a)==1]
    assert len(connected)==12
    colour={}
    for _ in range(len(connected)):
        for a in parts.values():
            if len(a)==2 and (a[0] in colour or a[1] in colour):
                i=0 if a[0] in colour else 1
                colour[a[1-i]]=1-colour[a[i]]
        if len(colour)<len(connected):
            colour[next(u for u in connected if u not in colour)]=0
    for u,a in parts.items():
        assert len(a)==1 or (len(a)==2 and colour[a[0]]!=colour[a[1]])
        assert R[u][0,:]==sum((R[t][0,:] for t in a),sp.zeros(1,13))
    # The bit rows give an upper bound in characteristic zero because the
    # bipartite sign change turns them into (signed) incidence vectors.
    bits={u:sum(1<<connected.index(t) for t in a) for u,a in parts.items()}
    B=[]
    for line in base[:,columns].tolist():
        B=add_modular_row(line,B)
    assert len(B)==4
    masks=bytearray()
    counts=Counter()
    allrows={u:list(R[u][0,columns]) for u in R}

    def visit(prefix, start, reduced):
        if len(prefix)==5:
            r=len(reduced)
            assert r==4+incidence_rank(bits[u] for u in prefix)
            counts[r]+=1
            masks.append(r==9)
            return
        for j in range(start,len(parts)-4+len(prefix)):
            u=names[j]
            visit(prefix+[u],j+1,add_modular_row(allrows[u],reduced))

    names=list(parts)
    visit([],0,B)
    return dict(rank_counts=dict(sorted(counts.items())),mask_sha256=sha256(masks).hexdigest())


def exact_inertia(B):
    # Positive, negative, zero counts via rational symmetric elimination.
    assert B==B.T
    signs=[]
    while B.rows:
        assert B[0,0]!=0
        signs.append(1 if B[0,0]>0 else -1)
        B=B[1:,1:]-B[1:,0]*B[0,1:]/B[0,0]
    return [signs.count(1),signs.count(-1)]


def nonzero_subspace(B,lower):
    active=[i for i in range(13) if any(B[i,:])]
    C=B[active,active]-sp.eye(len(active))*lower
    assert exact_inertia(C)==[len(active),0]
    return [i for i in range(13) if i not in active]


def two_more(R, J, original):
    # Test intrinsic rank of each pair using the full tangent space. Then
    # reconstruct the dependency from the integer rows, without assuming
    # which original observations are involved in the relation.
    remaining=[u for u in R if u not in original]
    T=sp.Matrix.hstack(*J.nullspace())
    assert T.cols==4
    assert all(any(R[u][0,:]*T) for u in remaining)
    assert J.col_join(sp.Matrix([R[k][0,:].tolist()[0] for k in "0145"])).rank()==13
    kinds=Counter()
    detail={}
    Q=J.T
    for u,v in combinations(remaining,2):
        E=sp.Matrix.vstack(R[u][0,:],R[v][0,:])*T
        if E.rank()==2:
            kinds["two_regular"]+=1
        else:
            assert E[0,:]==E[1,:]
            weights=Q.gauss_jordan_solve((R[u][0,:]-R[v][0,:]).T)[0]
            assert not any(weights[:4,:])
            H=R[u]-R[v]-sum((weights[j+4]*R[t] for j,t in enumerate(original)),sp.zeros(13))
            assert not any(H[0,:])
            U=T*sp.Matrix.hstack(*E.nullspace())
            assert U.cols==3
            pos,neg=exact_inertia(U.T*H*U)
            kind="isolates" if pos*neg==0 else "indefinite"
            kinds[kind]+=1
            detail[u+" "+v]=[pos,neg]
    return dict(counts=dict(kinds),restricted_inertia=detail)

def three_loss_test(g,R,H,M,site4,den):
    # Only kappa_12, kappa_4 and kappa_124 are matched to their reference
    # values. The sum-to-one constraint always applies here.
    lower=sp.Rational(7 if g=="bridge" else 14,1000)
    K=nonzero_subspace(H,den*lower)
    result=dict(zero_coordinates_of_matrix=K,strict_lower_bound=str(lower))
    if g=="bridge":
        assert K==[0,7,8]
        # Confirm both defects vanish on this whole kernel, not only at e0.
        c=site4["numerators"]
        ix=[3*i+k for i in K for k in range(3)]
        for row in ["0","1"]:
            defect=sp.Matrix(c["C"+row])+sp.Matrix(c["C35"])-sp.Matrix(c["C"+row+"35"])
            assert not any(defect[ix,:])
            assert not any(sp.Matrix(c["C"+row])[ix,:])
        # Adding the fixed magic diagnostics, expand each quadratic as its
        # common diagonal minus the pairwise distance matrix coefficients.
        allm=[M[k] for k in ("total","full_nl","ci_4","syndrome","ci_12","ci_124")]
        assert all(len({B[i,i] for i in K})==1 for B in allm)
        matrix=sp.Matrix([[B[i,i]+B[j,j]-2*B[i,j] for i,j in combinations(K,2)] for B in allm[:3]])
        determinant=matrix.det()/sp.Integer(den)**3
        assert sp.Rational("0.13269")<determinant<sp.Rational("0.13270")
        result.update(bridge_defects_zero_on_kernel=True,
                      scaled_distance_determinant=str(determinant),

                      with_fixed_diagnostics_solutions=["e0","e7","e8"])
        # The three regional losses by themselves do not isolate the
        # reference on the bridge. On the affine kernel kappa_12 is constant
        # and the remaining single constraint has a nonzero gradient.
        assert len(set(R["12"][K,K]))==1
        assert R["4"][0,7]!=R["4"][0,0]
        # Every five-region panel containing the 12,4,124 triangle is
        # locally isolating once the three baseline diagnostics are fixed.
        # How many also remove the two remote CNOTs?
        extras=sorted(set(R)-{"12","4","124"})
        survive=Counter(sum(all(R[u][i,i]==R[u][0,0] for u in pair)
                            for i in (7,8)) for pair in combinations(extras,2))
        assert survive=={0:165,2:45}
        result["number_of_panels_by_number_of_surviving_remote_routes"]=dict(survive)
        # Change one component: 12,5,125. This triple, with total and
        # nonlocal magic fixed, isolates e0 on the entire affine space.
        H5=R["12"]+R["5"]-R["125"]
        assert nonzero_subspace(H5,sp.Rational(42,1000)*den)==K
        active=[k for k in range(13) if k not in K]
        shift=500*H5[active,active]-21*den*sp.eye(10)
        minors=[shift[:k,:k].det(method="domain-ge") for k in range(1,11)]
        assert all(t>0 for t in minors)
        # The first two rows determine (x0*x7,x0*x8,x7*x8) up to scale.
        Z=matrix[:2,:].nullspace()
        assert len(Z)==1 and all(Z[0])
        z=Z[0]
        candidate=sp.Matrix([1/z[i] for i in (2,1,0)])
        assert sum(candidate)
        candidate /= sum(candidate)
        # Zero products give the three basis directions. Nonzero products
        # force the single affine candidate above. Only e0 fits kappa_5.
        A=R["5"][K,K]
        tests=[sp.eye(3)[:,1],sp.eye(3)[:,2],candidate]
        departures=[((w.T*A*w)[0]-A[0,0])/den for w in tests]
        assert min(departures)>sp.Rational(1,10)
        result["alternative_bridge_triple"]={
            "patches":["12","5","125"],"other_constraints":["affine","total","full_nl"],
            "gap_active_minimum_strictly_greater_than":".042",
            "active_indices":active,"integer_shifted_minors":[str(t) for t in minors],
            "candidate_0_7_8":[str(t) for t in candidate],
            "null_products":[str(t) for t in z],
            "distance_matrix":[[str(t/den) for t in row] for row in matrix.tolist()],
            "kappa_5_shifts_e7_e8_candidate":list(map(str,departures)),
            "only_solution":"e0"}
    else:
        assert K==[0,6]
        # x=e0+t(e6-e0). Each recovery coefficient gives a quadratic with
        # one root at 0, but the nonzero roots are incompatible.
        z=[]
        for u in ["4","12"]:
            A=R[u]
            b=2*(A[0,6]-A[0,0])
            a=A[6,6]+A[0,0]-2*A[0,6]
            assert a>0 and b<0
            z.append(-b/a)
            result[u]=dict(linear=str(b/den),quadratic=str(a/den),nonzero_root=str(-b/a))
        assert sp.Rational(".6947")<z[0]<sp.Rational(".6948")
        assert sp.Rational(".5381")<z[1]<sp.Rational(".5382")
        result.update(regional_only_solutions=["e0"])
        assert len(list(combinations(set(R)-{"12","4","124"},2)))==136
        result["number_of_panels_by_number_of_surviving_remote_routes"]={0:136}
    return result


def triangle_lists(base, R, parts):
    """Check the enlarged tangent system for every five-list with a triangle.

    Matching all three regional values gives x^T H x = 0. As H is
    positive semidefinite this gives H x = 0. On their common null space
    only the gradients of the five losses and four baseline rows remain.
    A modular full rank is conclusive. Every lower rank is recomputed
    over Q, without a modular inference of singularity.
    """
    circuits = {}
    forms = {}
    for u,c in parts.items():
        if len(c) != 2:
            continue
        a,b = c
        H = R[a]+R[b]-R[u]
        assert H == H.T and not any(H[:,0])
        T = H
        while T.rows:
            assert T[0,0]>=0
            if not T[0,0]:
                assert not any(T[0,:])
                T=T[1:,1:]
            else:
                T=T[1:,1:]-T[1:,0]*T[0,1:]/T[0,0]
        circuits[u]={a,b,u}
        forms[u]=H
    rows={u:list(R[u][0,:]) for u in R}
    counters=Counter()
    histogram=Counter()
    digest=sha256()
    kernels={}
    for subset in combinations(R,5):
        tri=tuple(u for u,e in circuits.items() if e.issubset(subset))
        if not tri:continue
        jac=base.tolist()+[rows[u] for u in subset]
        def rank(seq):
            if seq not in kernels:
                H=sp.Matrix.vstack(*(forms[u] for u in seq))
                space=sp.Matrix.hstack(*H.nullspace())
                scale=sp.ilcm(*(z.q for z in space))
                kernels[seq]=space*scale
            Q=kernels[seq]
            A=sp.Matrix(jac)*Q
            mod=[]
            for r in A.tolist():
                mod=add_modular_row(r,mod)
            return 13 if len(mod)==Q.cols else 13-Q.cols+A.rank()
        ranks=[rank((u,)) for u in tri]
        joint=rank(tri) if len(tri)>1 else ranks[0]
        counters['lists_with_triangle']+=1
        counters['one_triangle_proves_isolation']+=int(max(ranks)==13)
        counters['combined_triangles_prove_isolation']+=int(joint==13)
        histogram[f"{len(tri)} triangles, augmented rank {joint}"]+=1
        digest.update((",".join(subset)+" "+str(joint)+"\n").encode())
    return dict(**counters,rank_histogram=dict(histogram),digest=digest.hexdigest())


def regional_only(g,M,comps):
    """Local isolation without matching any non-regional measurements."""
    A=sp.ones(1,13)
    rows={k:M[k][0,:] for k in M}
    n=3 if g=='bridge' else 2
    triangles={frozenset([u,*c]):u for u,c in comps.items() if len(c)==2}
    count=0
    for choice in combinations(M,n):
        J=sp.Matrix.vstack(A,*[rows[k] for k in choice])
        if frozenset(choice) in triangles:
            assert J.rank()==3
        else:
            reduced=[]
            for r in J.tolist():
                reduced=add_modular_row(r,reduced)
            assert len(reduced)==1+n
            count+=1
    out=dict(forests_of_size_n=count,n=n,triangles={})
    # In the bridge graph the only 3-cycles are root + a component edge.
    # The non-root edges are bipartite by the preceding check. Each H was
    # already proved PSD, so we can restrict exactly to its affine kernel.
    for u,c in comps.items():
        if len(c)!=2 or (g=='square' and u!='124'):continue
        a,b=c
        H=M[a]+M[b]-M[u]
        N=sp.Matrix.hstack(*H.nullspace())
        T=N*sp.Matrix.hstack(*(A*N).nullspace())
        assert (A*T).is_zero_matrix and T.cols==N.cols-1
        if g=='square':
            assert T.cols==1 and (rows[a]*T).rank()==1
            out['exhibit']=[a,b,u]
            continue
        constant=[]
        grads=[]
        for t in [a,b]:
            if (rows[t]*T).is_zero_matrix:
                assert (T.T*M[t]*T).is_zero_matrix
                constant.append(t)
            else:
                grads.append(rows[t]*T)
        rank=sp.Matrix.vstack(*grads).rank()
        assert rank==len(grads)<T.cols
        out['triangles'][u]=dict(pair=c,kernel_affine_dimension=T.cols,constant=constant,
                                  remaining_gradient_rank=rank,solution_dimension=T.cols-rank)
        if u=='124':
            J=sp.Matrix.vstack(rows['4'],rows['5'])*T
            assert J.rank()==T.cols==2
            out['exhibit']=['12','4','124','5']
            out['restricted_jacobian_half_determinant_numerator']=str(J.det())
    out['minimum_local']=len(out['exhibit'])
    return out


def check(g,data,site4):
    edges,original,free=SPECS[g]
    parts=regions_from_edges(edges.split())
    original=original.split()
    assert list(parts)==data["regions"] and data["nominal"]==original
    den=int(data["denominator"])
    M={k:sp.Matrix([[int(z) for z in row] for row in A])
       for k,A in data["gram_numerators"].items() if not k.startswith("contrast")}
    R={name:M["ci_"+name] for name in parts}
    base_names=["total","syndrome","full_nl"]
    base=sp.Matrix([[1]*13]+[list(M[k][0,:]) for k in base_names])
    J=base.col_join(sp.Matrix([list(R[u][0,:]) for u in original]))
    cols=[i for i in range(13) if i not in free]
    direct=panel_check(g,base,R,parts,cols)
    if g=="square":
        assert panel_check(g,base,R,parts,[i for i in range(13) if i not in [5,6,11,12]])==direct
    assert direct["mask_sha256"]==data["panels"]["regular"]["pass_mask_sha256"]
    assert sum(direct["rank_counts"].values())==(42504 if g=="bridge" else 15504)
    H=R["12"]+R["4"]-R["124"]
    other="35" if g=="bridge" else "5"
    Hg=sum((R[j]+R[other]-R[j+other] for j in "01"),sp.zeros(13))
    hg_lower=sp.Rational(114 if g=="bridge" else 77,1000)
    assert set(nonzero_subspace(Hg,den*hg_lower)).isdisjoint(free)
    counts=triangle_lists(base,R,parts)
    assert counts['lists_with_triangle']==(2492 if g=='bridge' else 1076)
    assert counts['combined_triangles_prove_isolation']==(1660 if g=='bridge' else 544)
    return dict(direct_rank_certificate=direct, original_additions=two_more(R,J,original),
                redesigned_test=three_loss_test(g,R,H,M,site4,den),
                regional_only=regional_only(g,R,parts),triangle_lists=counts)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required.")
    exact=json.loads((HERE/'exact.json').read_bytes())
    charts=json.loads((ROOT/'charts'/'certificate.json').read_bytes())
    out=dict(modulus=P)
    for g in SPECS:
        out[g]=check(g,exact[g],charts[g]['site4'])
        print(g,out[g]["direct_rank_certificate"],out[g]["triangle_lists"],flush=True)
    out["status"]="PASS"
    (HERE/"design.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
