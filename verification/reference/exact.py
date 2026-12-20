"""Exact EE certificate. Run with Python assertions enabled.
Only the two frozen Hermitian arrays and the code conventions are inputs.
Two paths: local 32-dimensional port traces, and a full Choi contraction.
"""
from itertools import combinations, product
from pathlib import Path
from zipfile import ZipFile
import json
import sys
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"charts"/"dense"))
import exact_resources as er

if not __debug__:
    raise RuntimeError("Use Python without -O.")
ORIG = {"bridge": "0 1 4 5 12 02 34 35 235".split(),
        "square": "0 5 25 12 34 235 4 1".split()}
V = "012345"
AX = (1, 3, 2)  # XYZ, with Y=iXZ
ZERO = sp.zeros(3)
Q = sp.Rational


def subsets(x):
    for k in range(1, len(x)+1):
        yield from combinations(x, k)


def peel(E, side):
    left = set(V)
    order = ""
    while left & set(side):
        x = next((v for v in sorted(left & set(side))
                  if sum(v in e and set(e) <= left for e in E) <= 2), None)
        if x is None:
            return None
        order += x
        left.remove(x)
    return order


def cut(E, u):
    return [e for e in E if len(set(u) & set(e)) == 1]


def neighbors(E, i, u=V):
    return "".join(j for j in V if j in u and "".join(sorted(i+j)) in E)


def regions(E):
    for i in V:
        assert peel(E, set(V)-{i})  # the insertion can be left until last
    assert not set(neighbors(E, "2")) & set(neighbors(E, "3"))
    out, rejected = {}, []
    for t in subsets(V):
        u = "".join(t)
        if sum(5-len(neighbors(E,i)) for i in u) != len(u)+len(cut(E,u)):
            continue
        p, q = peel(E, u), peel(E, set(V)-set(u))
        if p and q:
            hubs = [i for i in "23" if i not in u and len(neighbors(E,i,u))>1]
            out[u] = dict(orders=[p,q], exposed_hubs=hubs)
        else:
            # A degree-three vertex isolated in the patch would have
            # four decoder input qubits but only two physical outputs.
            assert any(not neighbors(E,i,u) and len(neighbors(E,i))==3 for i in u)
            rejected.append(u)
    assert rejected == (["013","245"] if "02" in E else [])
    return out


def local(E, h):
    # Integer evaluation with T=4V5 and D*H integral over Gaussian integers.
    D = max(float(x).as_integer_ratio()[1] for x in h.view(np.float64).flat)
    scale = np.vectorize(lambda x: int(x.as_integer_ratio()[0]) *
                         (D//x.as_integer_ratio()[1]), otypes=[object])
    T = er.T
    assert np.array_equal(T.T @ T, 16*np.eye(2, dtype=int))
    for tri in combinations(range(6), 3):
        R = er.blocks(T, tri+tuple(k for k in range(6) if k not in tri))
        assert np.array_equal(R.T@R, 4*np.eye(8,dtype=int))
    parts = (-scale(h.imag)@T, scale(h.real)@T)
    grams, coeff, normal, derivative = {}, {}, {}, {}
    for i in V:
        ports = [e.replace(i,"") for e in E if i in e]
        for b in subsets(sorted(ports)):
            name = i+":"+"".join(b)
            mat = []
            coeff[name] = {}
            for digits in product(AX, repeat=len(b)):
                p = dict(zip(b, digits))
                op = [p.get(j,0) for j in ports]+[0]*(5-len(ports))
                # V5^dag P K has phase i^(#Y_P), denominator 16D.
                L = T.T @ er.word(op)
                halves = [L@x[int(i)] for x in parts]
                row, base = [], []
                for a in (0,)+AX:
                    k = (op.count(3)+int(a==3)) % 4
                    val = (1,-1,-1,1)[k]*int((halves[k%2]@er.P[a]).trace())
                    row.append(Q(val,16*D))
                    base.append(Q((1,0,-1,0)[k]*int((L@T@er.P[a]).trace()),32))
                normal[i,tuple(op)] = base
                derivative[i,tuple(op)] = row
                mat.append(row[1:])
                coeff[name]["".join("IXZY"[x] for x in digits)] = list(map(str,row[1:]))
            L = sp.Matrix(mat)
            grams[name] = L.T*L
    def get(table,i,labels):
        ports = [e.replace(i,"") for e in E if i in e]
        op = tuple(labels.get(j,0) for j in ports)+(0,)*(5-len(ports))
        return sp.Matrix([table[i,op]])
    def exposed(i,u):
        # Surviving two-vertex path on an uncut bond. Each hub leg
        # terminates in a different connected component.
        a,b = neighbors(E,i,u)
        j, = [v for v in neighbors(E,i) if v not in u]
        vis = neighbors(E,j,u)
        assert len(vis)<=1
        seen={a}
        while True:
            nxt = seen | {v for t in seen for v in neighbors(E,t,u)}
            if nxt == seen:
                break
            seen = nxt
        assert b not in seen
        assert len(set(u)-seen) <= 2
        if len(set(u)-seen)==2:
            assert "".join(sorted(set(u)-seen)) in E
        loss, mixed = sp.zeros(3), sp.zeros(3)
        for p,q in product(AX,repeat=2):
            here = get(derivative,i,{a:p,b:q})
            for r in ((0,)+AX if vis else (0,)):
                c = here[:,1:] if r==0 else sp.zeros(1,3)
                for w in AX:
                    t = get(normal,i,{a:p,b:q,j:w})[:,1:]
                    if w==3:
                        t = -t
                    h2 = get(derivative,j,{i:w,vis:r})
                    c += h2[0]*t
                    if r==0:
                        mixed -= here[0]*(t.T*h2[:,1:])
                loss += c.T*c
        return j,loss,mixed
    return grams, coeff, exposed


def global_response(E, u, full, amp, den):
    patch, loc = er.local_dictionary(E, u, full)
    names = ["m"+v for v in u]+["e"+e for e in cut(E,u)]
    ext = "".join(i for i in V if i not in u)
    def pull(sources):
        # Coefficient of an arbitrary Hermitian decoded Pauli, including
        # matter, times a transposed logical-reference Pauli in the Choi bra.
        rows = {}
        for label, vec in amp.items():
            key = list(label)
            for i,t in sources:
                key[int(i)] ^= t
            op = loc.get(tuple(key))
            if op is None:
                continue
            out,s1 = er.propagate(dict(zip(names,op)),patch)
            pre,s2 = er.propagate(out,full,True)
            s3 = 1
            for i,t in sources:
                r = pre.get("m"+i,0)
                pre["m"+i] = r^t
                if (r & 2) and (t & 1):
                    s3 *= -1
            check,s4 = er.fold(pre)
            assert check == label
            k = (op.count(3)+sum(t==3 for i,t in sources)) % 4
            val = 2*s1*s2*s3*s4*(-1)**(k//2)*int(vec[k%2])
            if val:
                assert op not in rows and any(op)
                rows[op] = val
        return rows
    def inner(x, y):
        # Pauli orthogonality. Matter-only rows cancel between the entropies.
        return -sum(v*y.get(op,0) for op,v in x.items() if any(op[len(u):]))
    X0 = pull([])
    src = list(product(ext, AX))
    X = [pull([a]) for a in src]
    A = sp.Matrix(len(X),len(X),lambda j,k:inner(X[j],X[k]))
    B = sp.zeros(len(X))
    n2 = 0
    for j,k in combinations(range(len(X)),2):
        if src[j][0] != src[k][0]:
            tmp = pull([src[j],src[k]])
            n2 += len(tmp)
            B[j,k] = B[k,j] = inner(tmp,X0)
    nm = sum(any(op[:len(u)]) for x in X for op in x)
    for j,k in combinations(range(len(X)),2):
        if src[j][0] != src[k][0]:
            assert A[j,k] == 0
    return ext, (A+B)/den**2, dict(X0_rows=len(X0), Xi_rows=sum(map(len,X)),
                                   Xi_with_matter=nm, Xij_rows=n2)


def pack(m):
    return [list(map(str,r)) for r in m.tolist()]


def block(ext, C, i, j=None):
    r,c = 3*ext.index(i),3*ext.index(j or i)
    return C[r:r+3,c:c+3]


def port_prediction(E, G, i, u):
    return -sum((G[i+":"+"".join(b)] for b in subsets(neighbors(E,i,u))), ZERO)


def calculate(graph):
    E = er.SPECS[graph][0].split()
    with ZipFile(er.ARCHIVE) as z:
        h = er.readH(graph,z)
    G, coeff, exposed = local(E,h)
    full = er.circuit(E,"235",True)+sum((er.circuit(E,v,True) for v in "014"),[])
    amps,d = er.build_amplitudes(h,full)
    amp = {label:a[:,0] for label,a in amps.items() if any(a[:,0])}
    R = regions(E)
    assert set(ORIG[graph]) <= set(R)
    C = {}
    for u,r in R.items():
        ext,m,stats = global_response(E,u,full,amp,d)
        r.update(exterior=ext, C=pack(m), **stats)
        C[u] = {i:block(ext,m,i) for i in ext}
        pairs = [i+j for i,j in combinations(ext,2) if block(ext,m,i,j)!=ZERO]
        deviations = [i for i in ext if port_prediction(E,G,i,u)!=C[u][i]]
        if not r["exposed_hubs"]:
            assert not deviations and not pairs and not stats["Xij_rows"] and not stats["Xi_with_matter"]
        else:
            assert pairs and deviations == r["exposed_hubs"]
            i, = deviations
            j,loss,mixed = exposed(i,u)
            assert pairs == ["".join(sorted(i+j))]
            assert mixed == block(ext,m,i,j) and mixed.det()!=0
            assert C[u][i] == -loss-sum((G[i+":"+a] for a in neighbors(E,i,u)),ZERO)
            assert stats["Xi_with_matter"]==0
        r["mixed_pairs"] = pairs
        print(graph,u,ext,pairs,deviations,flush=True)
    return E,G,R,C,coeff


if __name__ == "__main__":
    for graph in ORIG:
        E,G,R,C,coeff = calculate(graph)
        data = dict(edges=E, original=ORIG[graph], sha256=er.SPECS[graph][-1],
                    regional=R, port_traces=coeff, grams={k:pack(m) for k,m in G.items()})
        (HERE/(graph+".json")).write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
