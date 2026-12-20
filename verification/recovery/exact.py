"""Exact recovery tests. Run python -B recovery/exact.py from verification/.

Inputs are the two binary64 generator payloads and the code conventions.
Regional Gram matrices, all panel tests, the 13-row determinants and all
strict inequalities are rebuilt over the integers or rationals. No previous
output is read. No floating-point tolerance decides rank or positivity.
"""
from hashlib import sha256
from itertools import combinations, permutations
from math import comb, gcd, lcm
from pathlib import Path
import sys
import json
import time
from zipfile import ZipFile

import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"charts"/"dense"))
import exact_resources as er

F = {"bridge": (2,5,6,12), "square": (1,2,11,12)}
SUPPORT = {"bridge": [1,2,4,5,6,9,10,11,12], "square": [1,2,3,5,10,11,12]}
SINGLE = "0 1 4 5".split()
FIXED = ("total","syndrome","full_nl")
V = "012345"


def patches(edges):
    """All square patch maps with isometric complement, in size-lex order."""
    def peel(side):
        left=set(V)
        order=[]
        while left & side:
            v=next((x for x in sorted(left & side)
                    if sum(x in e and set(e)<=left for e in edges)<=2),None)
            if v is None:
                return None
            order.append(v)
            left.remove(v)
        return "".join(order)
    accepted={}
    rejected=[]
    degree={v:sum(v in e for e in edges) for v in V}
    for k in range(1,7):
        for subset in combinations(V,k):
            u="".join(subset)
            sel=set(u)
            cut=sum(len(sel & set(e))==1 for e in edges)
            if sum(5-degree[v] for v in u)!=k+cut:
                continue
            a,b=peel(sel),peel(set(V)-sel)
            if a and b:
                accepted[u]=[a,b]
            else:
                # An isolated degree-three vertex maps four input bits to two outputs.
                assert any(degree[v]==3 and all(not set(e)<=sel for e in edges if v in e)
                           for v in u)
                rejected.append(u)
    assert rejected==(["013","245"] if "02" in edges else [])
    return accepted


def integral_column(column):
    q=lcm(*(int(a.q) for a in column))
    z=[int(a*q) for a in column]
    d=gcd(*z) or 1
    return [x//d for x in z]


def projected(J,C,deleted):
    """Eliminate the fixed four rows before testing any region combinations."""
    P=[i for i in range(13) if i not in deleted]
    N=sp.Matrix.hstack(*J[:,P].nullspace())
    assert N.shape==(len(P),len(P)-4)
    A=C[:,P]*N
    return sp.Matrix([integral_column(A[:,j]) for j in range(A.cols)]).T


def pivots(J,C,deleted,blocks):
    B=projected(J,C,deleted)
    assert B.cols==5
    # A nonzero residue certifies a nonzero determinant in Z. The 120 terms
    # of each determinant are accumulated only after modular reduction.
    # All signed int64 operations fit: (p-1)^2 and 120(p-1) are below 2^63.
    p=1_000_000_007
    values=np.asarray([[int(x)%p for x in row] for row in B.tolist()],dtype=np.int64)
    samples=values[np.asarray(blocks)]
    accum=np.zeros(len(blocks),dtype=np.int64)
    for perm in permutations(range(5)):
        sign=(-1)**sum(perm[i]>perm[j] for i,j in combinations(range(5),2))
        prod=samples[:,0,perm[0]]
        for j in range(1,5):
            prod=(prod*samples[:,j,perm[j]])%p
        accum+=sign*prod
    passed=(accum%p)!=0
    undecided=np.flatnonzero(~passed)
    for i in undecided:
        A=B[list(blocks[i]),:]
        passed[i]=A.det(method="domain-ge")!=0
    return passed,dict(deleted=list(deleted),modulus=p,exact_fallbacks=len(undecided),
                       tested=len(blocks),passed=int(passed.sum()),pass_mask_sha256=digest(passed))


def digest(mask):
    return sha256(mask.astype("uint8").tobytes()).hexdigest()


def components(u,edges):
    todo=set(u)
    found=[]
    while todo:
        atom={min(todo)}
        todo-=atom
        while True:
            more={v for v in todo if any(v in e and atom & set(e) for e in edges)}
            if not more:
                break
            atom |= more
            todo -= more
        found.append("".join(sorted(atom)))
    return found


def graph_of_tests(g,C,regions):
    """Represent the component rows by oriented incidence minus a root column."""
    edges=er.SPECS[g][0].split()
    parts={u:components(u,edges) for u in regions}
    names=[u for u in regions if parts[u]==[u]]
    assert len(names)==12
    flip={"bridge":["4","5","34","35"],"square":["4","5","25","34"]}[g]
    orient=sp.diag(*[(-1 if v in flip else 1) for v in names])
    connected=C[[regions.index(u) for u in names],:]
    links=[]
    for i,u in enumerate(regions):
        row=sp.Matrix([[int(v in parts[u]) for v in names]])
        assert 1<=len(parts[u])==sum(row)<=2
        # Exact derivative of kappa_A + kappa_B - kappa_AB at e0 is zero.
        assert row*connected==C[i,:]
        a=row*orient
        # The omitted root entry is fixed by row sum zero.
        incidence=list(a)+[-sum(a)]
        assert sorted(incidence)==[-1]+[0]*11+[1]
        links.append((incidence.index(-1),incidence.index(1)))
    return dict(vertices=names+["*"],components=parts,negated_columns=flip,
                links_in_region_order=links)


def forest_rank(links,block):
    # The number of successful component mergers is the incidence rank.
    parent=list(range(13))
    def root(i):
        while i!=parent[i]:
            i=parent[i]
        return i
    count=0
    for i in block:
        a,b=links[i]
        u,v=root(a),root(b)
        if u!=v:
            parent[u]=v
            count+=1
    return count


def panels(g,J,C,regions):
    blocks=list(combinations(range(len(regions)),5))
    assert len(blocks)==comb(len(regions),5)
    passed,base=pivots(J,C,F[g],blocks)
    results={"chart_minor":base}
    # Successful pivots imply regularity. Direct exact elimination settles
    # the remaining cases even if their free coordinate choices must change.
    projected_all=projected(J,C,[])
    ranks=np.full(len(blocks),9)
    for i in np.flatnonzero(~passed):
        A=projected_all[list(blocks[i]),:]
        ranks[i]=4+sp.polys.matrices.DomainMatrix.from_Matrix(A).rank()
    representation=graph_of_tests(g,C,regions)
    links=representation["links_in_region_order"]
    incidence=np.array([forest_rank(links,blk) for blk in blocks])
    assert np.array_equal(ranks,4+incidence)
    regular=ranks==9
    assert np.array_equal(passed,regular)
    histogram={k:int(np.sum(ranks==k)) for k in (7,8,9)}
    assert sum(histogram.values())==len(blocks)
    results["test_graph"]=representation
    results["component_rank_histogram"]={k-4:v for k,v in histogram.items()}
    results["all_ranks_match"]=True
    results["regular"]=dict(tested=len(blocks),passed=int(regular.sum()),
                            pass_mask_sha256=digest(regular),rank_histogram=histogram)
    if g=="square":
        # The second determinant tests the linear map from chart coordinates
        # to x_{5,6,11,12}. It suffices for the single-terminal response.
        good,second=pivots(J,C,[5,6,11,12],blocks)
        assert np.array_equal(good,regular)
        results["response_minor"]=second
        passed &= good
    results.update(sufficient=int(passed.sum()),sufficient_sha256=digest(passed))
    assert results["sufficient"]=={"bridge":39200,"square":14216}[g]
    return results


def determinant(A):
    return A.det(method="domain-ge")


def contrast(g,G,den):
    """Sylvester test for the shifted nonzero block of the recovery contrast."""
    b="35" if g=="bridge" else "5"
    c=sp.Rational(".114" if g=="bridge" else ".077")
    I=SUPPORT[g]
    A=sum((G["ci_"+i]+G["ci_"+b]-G["ci_"+i+b] for i in "01"),sp.zeros(13))
    assert A==A.T and 0 not in I and set(F[g])<=set(I)
    assert all(A[i,j]==0 for i in range(13) if i not in I for j in range(13))
    P=A.extract(I,I)
    B=c.q*P-c.p*den*sp.eye(len(I))
    minors=[determinant(B[:j,:j]) for j in range(1,B.rows+1)]
    assert min(minors)>0
    return A,dict(second_component=b,support=I,lower=str(c),
                  integer_shifted_minors=list(map(str,minors)))


def additions(g,G,den,regions,original,nominal,scan):
    """All one- and two-region extensions of the paper's five observations.

    On the original chart use the exact tangent map K, with x_F=y. A new
    row is independent precisely when its restriction to K is nonzero.
    For a dependent pair the difference of the two recovery contrasts gives
    the second-order compatibility test. See the supplement for its meaning.
    """
    Fg=list(F[g])
    eye=sp.eye(13)
    E=eye[:,[k for k in range(13) if k not in Fg]]
    K=eye[:,Fg]-E*(nominal*E).inv()*nominal*eye[:,Fg]
    remaining=[u for u in regions if u not in original]
    projected_rows={u:G["ci_"+u][0,:]*K for u in remaining}
    assert all(any(r) for r in projected_rows.values())
    parts=scan["test_graph"]["components"]
    assert all(parts[u]==[u] for u in original)
    def extra(u):
        return set(parts[u])-set(original)
    def gap(u):
        return sum((G["ci_"+k] for k in parts[u]),sp.zeros(13))-G["ci_"+u]
    def leading(A):
        return [determinant(A[:k,:k]) for k in range(1,A.rows+1)]
    # Use full projected rows (no restriction to a normalised nullspace)
    # for each triangle. The strict bounds concern the tangent quadratic
    # terms only. The special pair below has an ambient bound as well.
    minimum=sp.Rational(".006" if g=="bridge" else ".013")
    trials=[]
    regular=[]
    for u,v in combinations(remaining,2):
        a,b=projected_rows[u],projected_rows[v]
        pivot=next(i for i,z in enumerate(a) if z)
        dependent=all(a[pivot]*b[i]==b[pivot]*a[i] for i in range(4))
        assert dependent==(extra(u)==extra(v))
        if not dependent:
            regular.append([u,v])
            continue
        assert a==b and len(extra(u))==1 and len(parts[v])==2
        H=gap(v)-gap(u)
        assert H[0,:]==sp.zeros(1,13)
        A=(K.T*H*K)/den
        if len(parts[u])==1:
            minors=leading(A-minimum*sp.eye(4))
            assert min(minors)>0
            result=dict(kind="triangle",tangent_lower=str(minimum),
                        shifted_minors=list(map(str,minors)))
        else:
            # Nullspace of the first additional gradient on y-space.
            T=sp.Matrix.hstack(*a.nullspace())
            assert T.shape==(4,3)
            minors=[sp.Integer(1)]+leading(T.T*A*T)
            assert all(minors)
            negative=sum(1 for l,r in zip(minors,minors[1:]) if l*r<0)
            assert 0<negative<3
            result=dict(kind="four_cycle",negative=negative,positive=3-negative,
                        leading_minors=list(map(str,minors[1:])))
        trials.append(dict(regions=[u,v],**result))
    assert len(regular)==(159 if g=="bridge" else 101)
    assert sum(x["kind"]=="triangle" for x in trials)==(8 if g=="bridge" else 4)
    # The special triangle {12,4,124} has a strictly positive R on
    # a coordinate block containing all four free coordinates.
    assert "12" in original and set(parts["124"])=={"12","4"}
    H=gap("124")
    supp=[1,2,3,4,5,6,9,10,11,12] if g=="bridge" else [1,2,3,4,5,7,8,9,10,11,12]
    assert set(Fg)<=set(supp)
    assert all(H[i,j]==0 for i in range(13) if i not in supp for j in range(13))
    c=sp.Rational(".007" if g=="bridge" else ".014")
    minors=leading(c.q*H.extract(supp,supp)-c.p*den*sp.eye(len(supp)))
    assert min(minors)>0
    return H,dict(single_rank_10=remaining,rank_11_pairs=regular,
                  rank_10_pairs=trials,special=dict(regions=["4","124"],
                  support=supp,lower=str(c),integer_shifted_minors=list(map(str,minors))))


def certify(graph):
    if not __debug__:
        raise RuntimeError("Run without -O or -OO.")
    edges=er.SPECS[graph][0].split()
    original=er.SPECS[graph][1].split()
    accepted=patches(edges)
    regions=list(accepted)
    with ZipFile(er.ARCHIVE) as z:
        h=er.readH(graph,z)
    raw,den,_=er.compute(h,edges,regions)
    G={name:sp.Matrix(rows) for name,rows in raw.items()}
    assert all(B==B.T for B in G.values())
    # Each quadratic derivative equals twice this integer row divided by den.
    J=sp.Matrix([[1]*13]+[raw[k][0] for k in FIXED])
    C=sp.Matrix([raw["ci_"+u][0] for u in regions])
    scan=panels(graph,J,C,regions)
    full=J.col_join(C[[regions.index(u) for u in original+SINGLE],:])
    det=determinant(full)
    assert det!=0
    nominal=full[:9,:]
    free=F[graph]
    P=[j for j in range(13) if j not in free]
    minor=determinant(nominal[:,P])
    assert minor!=0
    # Every subset of added rows is independent modulo the nominal rows.
    # For each triple we also give a nonzero tangent with its free coordinates.
    curves=[]
    for missing in range(4):
        added=[j for j in range(4) if j!=missing]
        rows=full[list(range(9))+[9+j for j in added],:]
        kernel=rows.nullspace()
        assert len(kernel)==1
        tangent=sp.Matrix(integral_column(kernel[0]))
        assert rows*tangent==sp.zeros(12,1)
        assert (full[9+missing,:]*tangent)[0]!=0
        assert any(tangent[i] for i in free)
        curves.append(dict(added=[SINGLE[j] for j in added],omitted=SINGLE[missing],
                           primitive_integer_tangent=[str(x) for x in tangent]))
    H,bounds=contrast(graph,G,den)
    raw["contrast"]=H.tolist()
    H124,pairs=additions(graph,G,den,regions,original,nominal,scan)
    raw["contrast_124"]=H124.tolist()
    return dict(regions=regions,peeling=accepted,denominator=str(den),
                gram_numerators={k:[list(map(str,row)) for row in M] for k,M in raw.items()},
                panels=scan,nominal=original,free=list(free),singletons=SINGLE,
                integer_determinant=str(det),jacobian_determinant=str(det*sp.Rational(2,den)**12),
                nominal_pivot_determinant=str(minor*sp.Rational(2,den)**8),
                curves=curves,contrast=bounds,additions=pairs)


if __name__=="__main__":
    start=time.perf_counter()
    result={}
    for graph in F:
        result[graph]=certify(graph)
        print(graph,result[graph]["panels"]["regular"],flush=True)
    result["status"]="PASS"
    (HERE/"exact.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("PASS recovery/exact.py",round(time.perf_counter()-start,2),"s")
