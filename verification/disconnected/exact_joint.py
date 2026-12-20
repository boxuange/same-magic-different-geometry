"""Exact direct check of the disconnected identities, independent of Pauli filters.

Python 3.10+ and NumPy. Run without -O. Only writes exact_joint.json next to
this file. The universal part uses the integer tensor, graph and routes below.
The two specializations to the frozen generators read the local verification ZIP.
No project physics routines or precomputed erasure rules are used.

Rows are labelled by j in [0,12] and a matrix unit E_ab on the two cut
legs of vertex 4. Its one-sided insertion, after tracing M4, is J=E_ab on
the complement half. Both cut halves are routed with the given CNOT. Ordinary
tracing, then decoding, is computed separately on 01 and 235. The resulting
joint Hilbert-Schmidt Gram includes ALL pairs among the 208 complex basis
directions. This calculation does not assume a Bell transpose identity.
"""
from pathlib import Path
from itertools import combinations, product
from hashlib import sha256
from fractions import Fraction as Q
from io import BytesIO
from zipfile import ZipFile
import json
import numpy as np

if not __debug__:
    raise RuntimeError("Use Python without -O for verification")
HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(HERE.parent/"charts"/"dense"))
from centres import CENTRES, PIVOTS
ARCHIVE = HERE.parent / "charts" / "dense" / "inputs.zip"
PREFIX = "Majic_Minimal_Public_Proof_S39_S50_S56_S59/"
GRAPHS = {"bridge": "01 12 02 23 34 45 35", "square": "01 12 23 03 34 45 25"}
ROUTES = [None, (0,3), (3,0), (0,1), (1,0), (1,2), (2,1),
          (2,3), (3,2), (0,2), (2,0), (1,3), (3,1)]
EYE = lambda n: np.eye(n, dtype=np.int64)


def tensor():
    """Signed codewords from the stabilizer action on computational labels."""
    col = EYE(32)[:, 0].copy()
    for word in ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"):
        flip = int("".join(str(int(s == "X")) for s in word), 2)
        sign = int("".join(str(int(s == "Z")) for s in word), 2)
        for k, x in enumerate(col.copy()):
            col[k ^ flip] += x * (-1)**((k & sign).bit_count())
    t = np.stack((col, col[::-1]), axis=1)
    assert np.array_equal(t.T @ t, 16*EYE(2)) and np.max(abs(t)) == 1
    for cut in combinations(range(6), 3):
        perm = cut + tuple(i for i in range(6) if i not in cut)
        flat = t.reshape((2,)*6).transpose(perm).reshape(8, 8)
        assert np.array_equal(flat.T @ flat, 4*EYE(8))
    return t


def peel(edges, vertices, last=""):
    """Perfectness proves a scalar Gram whenever such an order exists."""
    remaining, order = set("012345"), ""
    todo = set(vertices) - set(last)
    while todo:
        eligible = [v for v in todo if sum(v in e and set(e) <= remaining for e in edges) <= 2]
        assert eligible, (edges, vertices, last)
        v = min(eligible)
        order += v
        todo.remove(v)
        remaining.remove(v)
    return order


def patch(edges, label, t):
    """Exterior-index by matter-and-cut-index matrix of <=3 integer tensors."""
    if not label:
        return EYE(1), 1, [], []
    args, outside, logical = [], [], []
    for v in label:
        legs = [k for k, e in enumerate(edges) if v in e]
        for port in range(5-len(legs)):
            legs.append(13 + len(outside))
            outside.append((v, port))
        logical.append(7+int(v))
        args.extend((t.reshape((2,)*6), legs + logical[-1:]))
    cut = [i for i, e in enumerate(edges) if len(set(e) & set(label)) == 1]
    p = np.einsum(*args, list(range(13, 13+len(outside))) + logical + cut)
    p = p.reshape(1 << len(outside), -1)
    assert len(label) <= 3 and np.max(abs(p)) <= 8
    g = p.T @ p
    factor = int(g[0, 0])
    assert factor > 0 and np.array_equal(g, factor*EYE(len(g)))
    return p, factor, outside, cut


def unit_gram(edges, t, large, small):
    """Compute d_out times the HS Gram of the reduced channel on E_ij.

    Insert I_m/m on the input matter. Block the physical rows into traced
    and retained legs BEFORE applying the output patch decoder. No hypothesis
    on the surviving cut support or on complement partners enters this step.
    """
    p, lp, op, cp = patch(edges, large, t)
    q, lq, oq, cq = patch(edges, small, t)
    n, m = 1 << len(cp), 1 << len(large)
    d, f = 1 << len(oq), 1 << len(small)
    assert q.shape == (d, d)
    if small == large:
        # V^T V=I on both sides, so the output is exactly I_m/m tensor E_ij.
        return n * EYE(n*n)
    if not small:
        # Contracting an isometry with its adjoint gives the trace.
        return np.outer(EYE(n).ravel(), EYE(n).ravel())
    order = [a for a in op if a not in oq] + oq
    axes = [op.index(a) for a in order] + [len(op)]
    blocks = p.reshape((2,)*len(op)+(p.shape[1],)).transpose(axes).reshape(-1,d,m*n)
    k = q.T @ blocks
    assert np.array_equal(sum(h.T @ h for h in k), lp*lq*EYE(n*m))
    k = k.reshape(-1,d,m,n)
    # k entries bounded by 32*8*8. At most 16*8 terms in this double layer.
    assert d <= 32 and len(k)*m <= 128 and int(abs(k).max()) <= 2048
    out = np.einsum("sumi,svmj->ijuv", k, k, optimize=True)
    norm = lp*lq*m
    assert np.array_equal(np.trace(out, axis1=2, axis2=3), norm * EYE(n))
    assert np.array_equal(out.transpose(1,0,3,2), out)
    matter = np.trace(out.reshape(n,n,f,d//f,f,d//f), axis1=3, axis2=5)
    assert np.array_equal(f*matter, norm * EYE(n)[:,:,None,None]*EYE(f))
    assert not np.any(d*out % norm)
    scaled = (d*out // norm).reshape(n*n,d*d)
    assert abs(scaled).max() <= d
    g = scaled @ scaled.T
    assert not np.any(g % d)
    return g // d


def routed_terms():
    """Direct joint ket-bra expansion. No reduction rule on 235 is assumed.

    Bell ket and bra each contribute 1/4. Index ell labels the left two
    pairs, b the ket input of J, a its output. On the bra use an independent
    four-bit string h. Trace the two right complement legs after routing.
    The entries below are joint input matrix-unit labels with weight 1/16.
    """
    labels_l, labels_u = [], []
    for gate in ROUTES:
        w = np.arange(16)
        if gate:
            c, t = gate
            w = w ^ (((w >> (3-c)) & 1) << (3-t))
        assert sorted(w.tolist()) == list(range(16))
        for a, b in product(range(4), repeat=2):
            ll, uu = [], []
            for ell, h in product(range(4), range(16)):
                u, bar, bra = w[4*ell+b], w[4*ell+a], w[h]
                if bar % 4 == bra % 4:
                    ll.append((bar//4)*4 + bra//4)
                    uu.append(u*16 + bra)
            assert len(ll) == 16
            labels_l.append(ll)
            labels_u.append(uu)
    return np.array(labels_l), np.array(labels_u)


def joint(ga, gb, terms):
    """For one-sided outputs Y, compute 256 d Tr[Y_r^T Y_s].

    Also check Y_jab^T = Y_jba by testing its squared HS error. This
    allows arbitrary complex J and includes the adjoint cross terms.
    """
    la, lb = terms
    dim = len(la)
    assert dim == 208
    assert abs(ga).max() <= 256 and abs(gb).max() <= 256
    # At most 16^2 products of two integers bounded by 256 in each entry.
    ta = (la%4)*4 + la//4
    tb = (lb%16)*16 + lb//16
    flip = np.arange(dim).reshape(13,4,4).transpose(0,2,1).ravel()
    h = np.empty((dim,dim), dtype=np.int64)
    for i in range(dim):
        kernel = ga[la[i]].T @ gb[lb[i]]
        h[i] = kernel[la,lb].sum(axis=1)
        assert np.array_equal(kernel[ta,tb].sum(axis=1), h[i,flip])
    assert np.array_equal(h, h.T)
    # The trace of each one-sided output is delta_ab/4. The matter
    # marginal is that trace times the maximally mixed matter state.
    tr4 = np.tile(EYE(4).ravel(),13)
    assert np.array_equal(((la//4 == la%4) & (lb//16 == lb%16)).sum(axis=1), 4*tr4)
    # J=I produces the baseline. Trace=1 and d Tr[rho^2]=1 imply rho=I/d.
    baseline = h.reshape(13,16,13,16)[:,tr4[:16] == 1].sum(axis=1)
    assert np.all(baseline == 64*tr4[:16])
    centered = h - 16*np.outer(tr4,tr4)
    assert not np.any(centered.reshape(208,13,4,4).trace(axis1=2,axis2=3))
    return centered


def geometry_check(edges, name, left, right):
    def row(label):
        u = set(label)
        r = [int(len(set(e) & u) == 1) for e in edges]
        if name == "bridge":
            for tri in ("012","345"):
                r += [int(v not in u and set(tri)-{v} <= u) for v in tri]
        return np.array(r)
    assert np.array_equal(row(left) + row(right), row(left+right))


def universal(name, t):
    edges = GRAPHS[name].split()
    for v in "012345":
        assert len(peel(edges, "012345", v)) == 5
    p, lp, _, cp = patch(edges, "235", t)
    q, lq, _, cq = patch(edges, "01", t)
    r, lr, _, cr = patch(edges, "4", t)
    assert cq+cr == cp and cr == [4,5]
    assert (lp,lq,lr) == (64,32,4) and lp*lq*lr*16 == 131072
    assert p.shape == (128,128) and q.shape == (64,16) and r.shape == (8,8)
    # Site 4 is fully traced for all tested regions. Its ordinary logical
    # source is zero on the two cuts, including for the imaginary Pauli Y.
    rr = r.reshape(8,2,4)
    for sigma in (np.array([[0,1],[1,0]]), np.array([[0,-1],[1,0]]), np.diag([1,-1])):
        assert not np.any(np.einsum("ema,mn,enb->ab", rr, sigma, rr))

    labels = ("0","1","35","235","035","135") if name == "bridge" else ("1","5","25","15")
    terms = routed_terms()
    h, orders, cache = {}, {}, {}
    def table(large, small):
        if (large, small) not in cache:
            cache[large, small] = unit_gram(edges, t, large, small)
        return cache[large, small]
    for u in labels:
        v = "".join(s for s in "012345" if s not in u)
        orders[u] = [peel(edges, u), peel(edges, v)]
        left = "".join(s for s in u if s in "01")
        right = "".join(s for s in u if s in "235")
        assert left+right == u
        if left and right:
            geometry_check(edges, name, left, right)
        h[u] = joint(table("01", left), table("235", right), terms)
    if name == "bridge":
        pieces = {"D_0_35": h["035"]-h["0"]-h["35"], "D_1_35": h["135"]-h["1"]-h["35"]}
        witness = h["235"]-h["35"]
    else:
        pieces = {"D_1_5": h["15"]-h["1"]-h["5"]}
        witness = h["25"]-h["5"]
    defect = sum(pieces.values()) - witness
    assert not np.any(defect)
    for v in pieces.values():
        assert not np.any(v[:16,:]) and np.any(v)
    report = dict(peeling_orders_region_then_complement=orders, dimension=len(witness),
                  entries_checked=int(witness.size), maximum_integer_residual=int(abs(defect).max()),
                  scale=256, convention="Matrices represent 256 times the normalized centered HS Gram.",
                  reference_route_block_zero=True,
                  integer_gram_sha256={k:sha256(v.astype("<i8").tobytes()).hexdigest()
                                       for k,v in {**pieces,"W":witness}.items()})
    return pieces, witness, report


def local_insertions(t, h):
    """J = Tr_M[(P4^T K_reshaped)(sigma/2 tensor I4)] on the ket.

    P4 is the integer local patch. K=iH T/4. Relative to the normalized
    one-vertex map P4/2 the physical variation is 2 K_reshaped. All
    arithmetic involving frozen binary64 values below uses Python integers.
    """
    assert h.shape == (32,32) and np.array_equal(h,h.conj().T)
    scale = max(Q(float(x)).denominator for x in np.r_[h.real.ravel(),h.imag.ravel()])
    def scaled(mat):
        return np.array([int(Q(float(x))*scale) for x in mat.flat],dtype=object).reshape(32,32)
    # Original port order: right bonds 34,45, then three exterior legs.
    patch4 = t.reshape(4,8,2).transpose(1,2,0).reshape(8,8).astype(object)
    def rotate(mat):
        return (patch4.T @ (mat @ t).reshape(4,8,2).transpose(1,2,0).reshape(8,8)).reshape(2,4,2,4)
    r, i = rotate(-scaled(h.imag)), rotate(scaled(h.real))
    ans = {}
    for name in "XYZ":
        def contract(a):
            if name == "X":
                return a[0,:,1,:] + a[1,:,0,:]
            if name == "Y":
                return a[0,:,1,:] - a[1,:,0,:]
            return a[0,:,0,:] - a[1,:,1,:]
        real, imag = contract(r), contract(i)
        if name == "Y":
            real, imag = -imag, real
        real, imag = real+real.T, imag-imag.T
        assert real.trace() == 0 and imag.trace() == 0
        ans[name] = (real.ravel(),imag.ravel())
    return ans, 8*scale


def scalar_gram(h, z, den):
    g = h.reshape(13,16,13,16).transpose(0,2,1,3).astype(object)
    b = sum((g @ row) @ row for row in z)
    assert np.array_equal(b,b.T) and not np.any(b[0])
    return np.array([[Q(int(r),256*den*den) for r in v] for v in b],dtype=object)


def lower(b, center, piv, radius):
    v = b @ center
    at_center = center @ v
    loss = 2*radius*sum(abs(v[i]) for i in piv) + radius**2*sum(abs(b[i,j]) for i in piv for j in piv)
    raw = at_center-loss
    if len(np.nonzero(b)[0]) == 2 and b[1,1]>0 and b[2,2]>0:
        assert 1 not in piv and 2 in piv and abs(center[2]) > radius
        raw = b[1,1]*center[1]**2+b[2,2]*(abs(center[2])-radius)**2
    assert raw > 0
    return {"center_fraction":str(at_center), "center_approx":float(at_center),
            "lower_fraction":str(raw), "lower_approx":float(raw)}


def bloch_gram(h, ins, den):
    """Full 39 x 39 Gram in (route, axis) order via exact Python integers."""
    g = h.reshape(13,16,13,16).transpose(0,2,1,3).astype(object)
    factors = [np.stack([ins[axis][i] for axis in "XYZ"]) for i in (0,1)]
    values = sum((u @ g) @ u.T for u in factors).transpose(0,2,1,3).reshape(39,39)
    assert np.array_equal(values,values.T)
    assert not np.any(values[:3])
    return np.array([[Q(int(x),256*den*den) for x in row] for row in values],dtype=object)


def matrix_record(b):
    d = max(x.denominator for x in b.flat)
    assert all(d % x.denominator == 0 for x in b.flat)
    return {"numerators":[[str(int(x*d)) for x in row] for row in b],"denominator":str(d)}


def positive3(a, strict):
    """All principal minors of a symmetric 3x3 matrix."""
    assert np.array_equal(a,a.T)
    minors = [a[j,j] for j in range(3)]
    minors += [a[i,i]*a[j,j]-a[i,j]**2 for i,j in combinations(range(3),2)]
    minors.append(sum(a[0,i]*(a[1,(i+1)%3]*a[2,(i+2)%3] -
                                a[2,(i+1)%3]*a[1,(i+2)%3]) for i in range(3)))
    assert min(minors) > 0 if strict else min(minors) >= 0
    return minors


def uniform_bound(name, key, gram, x, piv, r):
    """Uniform Bloch-axis lower bounds on the original pivot balls.

    Write M(x)=sum_jk x_j x_k A_jk. On the bridge, bound |M(x+u)-M(x)|
    entrywise by a symmetric matrix and use its largest row sum. On the
    square the only moving term is x_2^2 A_22, with A_22 PSD.
    """
    a = gram.reshape(13,3,13,3).transpose(0,2,1,3)
    if name == "bridge":
        lower = Q({"D_0_35":"8.32e-7","D_1_35":"3.467e-6","W":"4.344e-6"}[key])
        ac = sum(x[j]*a[:,j] for j in range(13))
        center = sum(x[i]*ac[i] for i in range(13))
        delta = r*sum(abs(ac[i]+ac[i].T) for i in piv)
        delta += r*r*sum(abs(a[i,j]) for i in piv for j in piv)
        assert np.array_equal(delta,delta.T)
        penalty = max(delta.sum(axis=1))
        certified = center - EYE(3)*penalty
        info = {"method":"symmetric absolute row-sum error", "penalty_fraction":str(penalty)}
    else:
        lower = Q("6.3e-7")
        assert all(not np.any(a[i,j]) for i,j in product(range(13),repeat=2)
                   if (i,j) not in ((1,1),(2,2)))
        positive3(a[2,2],strict=False)
        assert 1 not in piv and 2 in piv and abs(x[2]) > r
        certified = x[1]**2*a[1,1] + (abs(x[2])-r)**2*a[2,2]
        info = {"method":"two diagonal route blocks and PSD moving coefficient"}
    minors = positive3(certified-EYE(3)*lower,strict=True)
    info.update(strict_uniform_lower_fraction=str(lower),strict_uniform_lower_approx=float(lower),
                shifted_positive_principal_minors=[str(v) for v in minors])
    return info


def frozen(name, t, pieces, witness, z):
    file, digest = {
        "bridge": ("S50/bridge_weighted_H_binary64.npy", "a3e7a046c69ef67d40a061d93509193f33acfec5e99f0d10eccd6a5841476e42"),
        "square": ("S56/s55_frozen_binary64_weighted_H.npy", "aa04469f3b4ed724d7f1af44036aa04f48224e99c33860bcc1d94e7968ded690")}[name]
    h = np.load(BytesIO(z.read(PREFIX + file)),allow_pickle=False)
    scale, nums = CENTRES[name]
    centers={"paper": [Q(n,scale) for n in nums]}
    piv,radius=PIVOTS[name], Q(1,10**9)
    assert h.shape == (6,32,32) and sha256(h.astype("<c16").tobytes()).hexdigest() == digest
    ins, den = local_insertions(t,h[4])
    centers = {k:np.array([Q(x) for x in row],dtype=object) for k,row in centers.items()}
    results, axes = {}, {}
    for key, mat in {**pieces,"W":witness}.items():
        b = scalar_gram(mat,ins["Z"],den)
        full = bloch_gram(mat,ins,den)
        assert np.array_equal(b,full[2::3,2::3])
        results[key] = matrix_record(b)
        results[key]["bounds"] = {k:lower(b,c,piv,radius) for k,c in centers.items()}
        axes[key] = matrix_record(full)
        axes[key]["bounds"] = {k:uniform_bound(name,key,full,c,piv,radius) for k,c in centers.items()}
        print(name,key,"Z center/lower",results[key]["bounds"]["paper"]["center_approx"],
              results[key]["bounds"]["paper"]["lower_approx"],
              "all-axis strict >",axes[key]["bounds"]["paper"]["strict_uniform_lower_approx"])
    return dict(input_sha256=digest, Z=results, XYZ=axes, pivot_radius=str(radius), pivots=piv)


def main():
    t = tensor()
    report = {"scope": "Exact joint channel and centered HS Gram. Resource existence on "
                       "the stated pivot balls requires the separate resource certificates.",
              "basis_order": "16*j + 4*a + b, J=E_ab acting on the ket, in complementary cut order",
              "XYZ_order":"route 0..12 then X,Y,Z", "routes":ROUTES}
    with ZipFile(ARCHIVE) as z:
        for name in GRAPHS:
            pieces, witness, data = universal(name,t)
            data.update(frozen(name,t,pieces,witness,z))
            report[name] = data
    report["status"] = "PASS"
    (HERE/"exact_joint.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("PASS two 208 x 208 centered Gram identities and both exact Bloch witnesses.")


if __name__ == "__main__":
    main()
