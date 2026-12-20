"""Finite-strength control experiment for a single exterior logical source.

The two paths share the dense physical code, route tangents, subsystem
decoders and the two selected controls and axes. Path 1 takes the polar
factor of the raw trial and uses a spectral Hessian plus a five-point
entropy stencil. Path 2 constructs the tangent-Gram polar factor, rebuilds
the partial traces in a different order, uses product decoders, and
differentiates the matrix-log power series without diagonalizing any state.
No response Gram is used to form a finite-strength measurement.

From verification/ run python -B finite/check.py after the dense resource,
angle, whole-vertex and terminal response stages. Writes finite/check.json.
"""
from pathlib import Path
import json
import os
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "2"
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIRECTIONS = ROOT/"directions"
sys.path.insert(0, str(DIRECTIONS/"numerical"))
from direct import net
import polar
import port

STEPS = (.002, .001, .0005, .00025)
ORDER = 14
PAIRS = (("0", "5"), ("1", "5"), ("25", "a"))
COLUMNS = ["D0", "D1", "Da", "D0+D1+Da"]
METHODS = ("spectral", "series", "stencil")
E0 = np.eye(13)[0]
GRAPH = "square"


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def defects(c):
    parts = [c[u]+c[v]-c[u+v] for u,v in PAIRS]
    return np.array(parts+[sum(parts)])


def spectral_measurement(w, axes, dims, dec, stats):
    """Physical source eigenspaces, log divided differences, and entropy stencil."""
    blocks = polar.regional_states(w, GRAPH, dims, False)
    blocks.update(port.states(w))
    table = {}
    for label, n in axes.items():
        c = {}
        _, spin = np.linalg.eigh(np.tensordot(n,polar.PAULI,axes=1))
        for name, g in blocks.items():
            D = dec[name]
            m = 2**len(name)
            q = len(D)//m
            half = np.eye(len(D))/(2*len(D))
            # Project the deviations, not O(1) states, onto the two
            # eigenvectors. Exactly equal identity terms cancel analytically
            # in the derivative, even for a slightly nonunit floating spinor.
            h = g.copy()
            h[0,:,0,:] -= half
            h[1,:,1,:] -= half
            minus,plus = [np.einsum("a,aibj,b->ij",psi,h,psi.conj()) for psi in spin.T]
            r = 2*half + D@(minus+plus)@D.T
            x = D@(plus-minus)@D.T

            def matter(matrix):
                return matrix.reshape(m,q,m,q).trace(axis1=1,axis2=3)

            def entropy(t):
                return polar.fe.proto_offset(r+t*x,name,stats)

            zero = entropy(0.)

            def step(t):
                return (entropy(t)+entropy(-t)-2*zero)/(t*t)

            value = polar.hessian(r,x)-polar.hessian(matter(r),matter(x))
            stencil = (4*step(polar.H/2)-step(polar.H))/3
            c[name] = np.array([value,stencil])
        # The strings in the spectral path label the decoded matter dimension.
        c["25a"], c["a"] = c.pop("U2"), c.pop("")
        table[label] = defects(c)
    return table


def independent_traces(w, dec):
    """Compute the three joint states, then the individual physical marginals.

    3a is the first open wire of vertex 3, and logical wire 4 follows 0123.
    Each index pair of the physical density retains both source amplitudes.
    """
    sites = "012ab45"
    shape = (8, 8, 4, 2, 2, 8, 8, 16, 2, 2)
    blocks = {}
    for left, right in PAIRS:
        u = left+right
        d1, d2 = len(dec[left]), len(dec[right])
        ids = [sites.index(i) for i in u]+[8]
        order = ids+[j for j in range(10) if j not in ids]
        a = w.reshape(shape).transpose(order).reshape(2*d1*d2, -1)
        p = (a@a.conj().T/64).reshape(d1*d2, 2, d1*d2, 2)
        del a
        blocks[u] = p
        rho = p.reshape(d1,d2,2,d1,d2,2)
        blocks[left] = rho.trace(axis1=1, axis2=4)
        margin = rho.trace(axis1=0, axis2=3)
        if right in blocks:
            require(np.max(abs(blocks[right]-margin)) < 1e-12, "Inconsistent site-5 marginal")
        blocks[right] = margin
    return blocks


def log_series(rho, source, stats):
    """Hessian for rho+t*source by differentiating log(I+E), E=d*rho-I.

    L_k is the derivative of E^k in direction source. The omitted terms in
    -d Tr[source sum_k (-1)^(k+1) L_k/k] have absolute sum bounded by
    d ||source||_F^2 q^ORDER/(1-q) for q>=||E||_2, q<1. This is a truncation
    estimate, not a bound on the floating arithmetic.
    """
    d = len(rho)
    stats["trace_error"] = max(stats["trace_error"], abs(rho.trace()-1), abs(source.trace()))
    stats["hermiticity_error"] = max(stats["hermiticity_error"], net.maximum(rho-rho.conj().T),
                                     net.maximum(source-source.conj().T))
    rho = (rho+rho.conj().T)/2
    source = (source+source.conj().T)/2
    E = d*rho - np.eye(d)
    q = float(np.linalg.norm(E, ord=np.inf))
    stats["max_row_sum_norm"] = max(stats["max_row_sum_norm"], q)
    require(q < 1, "Series outside unit disk")
    power = E
    derivative = source
    acc = source.copy()
    for k in range(2, ORDER+1):
        derivative = E@derivative + source@power
        acc += ((-1)**(k+1)/k)*derivative
        power = E@power
    error = d*float(np.vdot(source,source).real)*q**ORDER/(1-q)
    return -d*float(np.vdot(source,acc).real), error


def series_measurement(w, axes, dec, stats):
    """Direct Bloch matrix contraction, with separately decoded factors."""
    blocks = independent_traces(w,dec)
    table = {}
    for label, n in axes.items():
        a,b,c = n
        op = np.array([[c,a-1j*b],[a+1j*b,-c]])
        values, errors = {}, {}
        for name, raw in blocks.items():
            D = dec[name]
            m = 2**len(name.replace("a",""))
            q = len(D)//m

            def reduce(operator, scalar):
                # Extract the trace and traceless logical parts before
                # combining them, so that the large common diagonal never
                # needs to be multiplied by a small source component.
                und = (scalar*(raw[:,0,:,0]+raw[:,1,:,1])
                       + operator[0,0]*(raw[:,0,:,0]-raw[:,1,:,1])
                       + operator[0,1]*raw[:,0,:,1]+operator[1,0]*raw[:,1,:,0])
                r = D@und@D.conj().T
                matter = r.reshape(m,q,m,q).trace(axis1=1,axis2=3)
                return r,matter

            rho, rm = reduce(np.zeros((2,2)),1.)
            x, xm = reduce(op,0.)
            full, e = log_series(rho,x,stats)
            matter, f = log_series(rm,xm,stats)
            values[name], errors[name] = full-matter,e+f
        table[label] = defects(values)
        err = sum(errors[u]+errors[v]+errors[u+v] for u,v in PAIRS)
        stats["max_estimated_series_tail_normalized"] = max(
            stats["max_estimated_series_tail_normalized"],err/stats["current_eps"]**2)
    return table


def predicted(x,n):
    """Leading coefficients from dense matrices, evaluated after all finite data."""
    with np.load(DIRECTIONS/"port.npz",allow_pickle=False) as p:
        term = p["25"]+p["a"]-p["25a"]
    with np.load(DIRECTIONS/"whole/dense.npz",allow_pickle=False) as c:
        matrices = [c[i]+c["5"]-c[i+"5"] for i in "01"]+[term]
    # Reference and constant-linear terms vanish exactly on these three contrasts.
    require(max(net.maximum(m[:3]) for m in matrices)<1e-13, "reference leakage")
    vector = np.kron(x-E0,n)
    vals = [vector@m@vector for m in matrices]
    return np.array(vals+[sum(vals)])


def run_control(v, tangent, axes, dims, dec, products, stats):
    """Both signs of each strength and all methods at a fixed control."""
    require(net.maximum(tangent.conj().T@v + v.T@tangent) < 1e-12, "tangency")
    lam,U = np.linalg.eigh(tangent.conj().T@tangent)
    table = {k:{m:[] for m in METHODS} for k in axes}
    for eps in STEPS:
        stats["current_eps"] = eps
        # Path 2 uses (I + eps^2 A^* A)^(-1/2), with the identity kept
        # separate to avoid subtracting two nearly equal numbers.
        root = np.sqrt(1 + eps**2*lam)
        correction = (U*(-eps**2*lam/(root*(root+1))))@U.conj().T
        signed = {}
        for sign in (1,-1):
            z1,err1 = polar.fe.polar(v,tangent,sign*eps)
            first = spectral_measurement(z1,axes,dims,dec,stats)
            trial = v + sign*eps*tangent
            z2 = trial + trial@correction
            del trial
            err2 = net.maximum(z2.conj().T@z2-np.eye(64))
            stats["polar_isometry_error"] = max(stats["polar_isometry_error"],err1,err2)
            stats["polar_difference"] = max(stats["polar_difference"],net.maximum(z1-z2))
            del z1
            second = series_measurement(z2,axes,products,stats)
            del z2
            signed[sign] = {}
            for k in axes:
                # Last index of first[k] distinguishes the exact spectral
                # formula and the five-point finite source difference.
                row = dict(spectral=first[k][:,0]/eps**2, series=second[k]/eps**2,
                           stencil=first[k][:,1]/eps**2)
                signed[sign][k] = row
                for m in ("series","stencil"):
                    field = "max_spectral_vs_"+m
                    stats[field] = max(stats[field],net.maximum(row["spectral"]-row[m]))
        for k in axes:
            for m in METHODS:
                plus,minus = signed[1][k][m],signed[-1][k][m]
                table[k][m].append(dict(eps=eps,plus=plus.tolist(),minus=minus.tolist(),
                                        even=((plus+minus)/2).tolist(),odd=((plus-minus)/2).tolist()))
    del stats["current_eps"]
    return table


def compare(ref, matched, leading):
    out = {}
    for method in METHODS:
        bg = np.array([r["even"] for r in ref[method]])
        obs = np.array([r["even"] for r in matched[method]])
        delta = obs-bg
        # Apply to all adjacent h,h/2 pairs. Each row is ordered by decreasing h.
        ext = (4*delta[1:]-delta[:-1])/3
        uncorrected = (4*obs[1:]-obs[:-1])/3
        for case in (ref[method],matched[method]):
            for row in case:
                reconstructed = np.array(row["even"])+np.array(row["odd"])
                require(net.maximum(reconstructed-row["plus"])<1e-19,"parity split")
        out[method] = dict(even_difference=delta.tolist(),
                           richardson_difference=ext.tolist(),
                           richardson_matched=uncorrected.tolist(),
                           even_total_error=(delta[:,-1]-leading[-1]).tolist(),
                           richardson_total_error=(ext[:,-1]-leading[-1]).tolist(),
                           raw_port_relative_errors=(obs[:,2]/leading[2]-1).tolist())
        if method != "stencil":
            require(net.maximum(ext[-1]-leading) < 5e-14,"reference-corrected extrapolation")
            require(net.maximum(uncorrected[-1]-leading) < 5e-14,"matched extrapolation")
            # Numerical O(h^2) check for both the finite reference and the
            # remaining error in the background-subtracted total.
            for series in (bg[:,-1],delta[:,-1]-leading[-1]):
                ratios = series[:-1]/series[1:]
                require(bool(np.all((ratios>3.8)&(ratios<4.2))),"even convergence rate")
        else:
            require(net.maximum(ext[-1]-leading) < 5e-11,"entropy-stencil extrapolation")
    return out


def main():
    stats = dict(trace_error=0.,hermiticity_error=0.,min_d_times_eigenvalue=1.,
                 max_row_sum_norm=0.,max_estimated_series_tail_normalized=0.,
                 polar_isometry_error=0.,polar_difference=0.,max_spectral_vs_series=0.,
                 max_spectral_vs_stencil=0.)
    T = net.tensor()
    edges = net.EDGES[GRAPH]
    v,ref,corr = net.build(edges,T,net.inputs(GRAPH)[0])
    require(corr<1e-12,"physical tangent correction")
    route = net.RouteDecoder(edges,T)
    decoded = route.transform(ref)
    dims = list(net.sizes(edges).values())
    # Separate patch construction for the spectral path.
    dec = {u:net.patch(edges,T,u)[0] for u in ("0","1","5","05","15","25")}
    dec.update({"U2":np.kron(dec["25"],np.eye(2)), "":np.eye(2)})
    # Factor the joint decoders independently and put matter legs first.
    products = {u:dec[u] for u in ("0","1","5","25")}
    products["a"] = np.eye(2)
    for left,right in PAIRS:
        m = 2**len(left)
        n = 2**len(right.replace("a",""))
        dl,dr = len(products[left]),len(products[right])
        D = np.kron(products[left],products[right])
        products[left+right] = D.reshape(m,dl//m,n,dr//n,-1).transpose(
            0,2,1,3,4).reshape(dl*dr,-1)
    seams = json.loads((DIRECTIONS/"numerical/axes.json").read_bytes())[GRAPH]["seams"]
    controls = {k:np.array(seams[k]["x"]) for k in "AB"}
    axes = {k:np.array(seams[k]["kernel"]) for k in "AB"}
    for axis in axes.values():
        require(abs(axis@axis-1)<1e-12,"nonunit direction")
    with np.load(ROOT/"charts/dense/square_resources.npz",allow_pickle=False) as g:
        grams = np.stack(list(g.values()))
    backgrounds = run_control(v,ref,axes,dims,dec,products,stats)
    del ref
    print("reference done",flush=True)
    results = {}
    for label in "AB":
        x = controls[label]
        residual = net.maximum(np.r_[(grams@x)@x-grams[:,0,0],x.sum()-1])
        require(residual<1e-12,"resource match")
        work = np.zeros_like(decoded)
        for c,p in zip(x,route.perms):
            if c:
                work += c*decoded[p]
        tangent = route.transform(work,True)
        del work
        matched = run_control(v,tangent,{label:axes[label]},dims,dec,products,stats)[label]
        del tangent
        results[label] = dict(reference=backgrounds[label],matched=matched,n=axes[label].tolist(),
                              x=x.tolist(),y=x[[1,2,11,12]].tolist(),constraint_error=residual)
        print(label,"done",flush=True)
    for label in "AB":
        values = results[label]
        leading = predicted(controls[label],axes[label])
        require(leading[2]>1e-9 and net.maximum(leading[:2])<1e-20,"seam target")
        values["leading"] = leading.tolist()
        values["comparison"] = compare(values["reference"],values["matched"],leading)
    for method in METHODS:
        score = lambda key, i: results["A"][key][method][i]["plus"][-1]
        require(score("matched",0)<score("reference",0),"positive-strength ordering at .002")
        require(score("matched",1)>score("reference",1),"positive-strength ordering at .001")
    for field in ("trace_error","hermiticity_error","polar_isometry_error","polar_difference"):
        require(stats[field]<1e-11,field)
    require(stats["max_spectral_vs_series"]<5e-14,"method disagreement")
    require(stats["max_spectral_vs_stencil"]<5e-11,"stencil disagreement")
    report = dict(status="PASS", columns=COLUMNS, methods=list(METHODS), stats=stats,
                  absolute_strength=list(STEPS), series_order=ORDER, source_step=polar.H,
                  units="source Hessian in nats divided by epsilon squared", **results)
    print(stats,flush=True)
    (HERE/"check.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

