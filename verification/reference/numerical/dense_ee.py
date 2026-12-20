"""Full physical-leg floating-point check of the two reference EE designs.

Run with python -B numerical/dense_ee.py from reference/.  The only
project import builds the two encoders from the local five-qubit tensors and
the frozen input file. No fitted, local-port or exact Hessian data are read.
"""
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path
import hashlib
import io
import json
import sys
import zipfile

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / "charts" / "dense"))
import numerical_network as net
import numpy as np


REGIONS = {"bridge": "0 1 4 5 12 02 34 35 235".split(),
           "square": "0 5 25 12 34 235 4 1 03".split()}
EXTRA = {"bridge": "04 05 14 15 023 024 025 034 035 123 124 125 134 135 234".split(),
         "square": "04 05 14 15 023 025 035 123 124 134 234".split()}
PAULI = np.array([np.eye(2), [[0,1],[1,0]], [[0,-1j],[1j,0]], np.diag([1,-1])])
PAIRS = np.array([np.kron(x,y) for x,y in product(PAULI, repeat=2)]).reshape(16,16)


def fold(encoder, dims, region, i, j):
    """Group two logical bits with the regional physical output.

    Row order is (bit i, bit j, physical region). The columns index *all*
    remaining logical bits and the physical complement. The logical row
    pair is only an intermediate index and is not part of the EE region.
    """
    d = int(np.prod([dims[int(v)] for v in region]))
    first = [6+int(i), 6+int(j)] + [int(v) for v in region]
    order = first + [k for k in range(12) if k not in first]
    return encoder.reshape(dims+[2]*6).transpose(order).reshape(4*d, -1)


def pair_blocks(v, a, dims, region, i, j):
    """All 16 Pauli input contractions for a given exterior pair."""
    rows = fold(v, dims, region, i, j)
    d = len(rows)//4
    # Full undeformed joint Gram checks source independence through second
    # order, including off-diagonal logical matrix units.
    baseline = net.maximum((d/16)*(rows @ rows.T) - np.eye(4*d))
    linear = fold(a.real, dims, region, i, j) @ rows.T
    linear = linear + 1j*(fold(a.imag, dims, region, i, j) @ rows.T)
    linear = linear.reshape(4,d,4,d).transpose(0,2,1,3).reshape(16,d*d)
    # A P V^dagger/64 with P = sigma_alpha x sigma_beta on the pair.
    x = (PAIRS @ linear).reshape(4,4,d,d)/64
    return x + x.conj().swapaxes(-1,-2), baseline


def matter(x, D, dm):
    dq = len(D)//dm
    return (D @ x @ D.T).reshape(*x.shape[:-2],dm,dq,dm,dq).trace(axis1=-3,axis2=-1)


def region_data(v, a, edges, tensor, u):
    ext = "".join(i for i in net.FULL if i not in u)
    dims = list(net.sizes(edges).values())
    D, patch_error = net.patch(edges, tensor, u)
    _, complement_error = net.patch(edges, tensor, ext)
    d, dm = len(D), 2**len(u)
    net.require(D.shape == (d,d), "decoder shape")
    first, second = {}, {}
    base_err = repeat_err = trace_err = 0.
    for i,j in combinations(ext,2):
        blocks, err = pair_blocks(v, a, dims, u, i, j)
        base_err = max(base_err, err)
        trace_err = max(trace_err, net.maximum(blocks.trace(axis1=-2,axis2=-1)))
        for key, x in (("", blocks[0,0]), (i, blocks[1:,0]), (j, blocks[0,1:])):
            if key in first:
                repeat_err = max(repeat_err, net.maximum(x-first[key]))
            else:
                first[key] = x.copy()
        second[i,j] = blocks[1:,1:].copy()
    x0 = first[""]
    m0 = matter(x0, D, dm)
    xs = np.concatenate([first[i] for i in ext])
    ms = matter(xs, D, dm)
    X, M = xs.reshape(len(xs),-1), ms.reshape(len(ms),-1)
    gram = -d * (X @ X.conj().T) + dm * (M @ M.conj().T)
    correction = np.zeros_like(gram)
    xij_norm = mij_norm = 0.
    for (i,j), x in second.items():
        m = matter(x, D, dm)
        xij_norm = max(xij_norm, float(np.linalg.norm(x, axis=(-1,-2)).max()))
        mij_norm = max(mij_norm, float(np.linalg.norm(m, axis=(-1,-2)).max()))
        p, q = 3*ext.index(i), 3*ext.index(j)
        part = (-d * np.einsum("abij,ji->ab",x,x0)
                + dm * np.einsum("abij,ji->ab",m,m0))
        correction[p:p+3,q:q+3] = part
        correction[q:q+3,p:p+3] = part.T
    C = gram + correction
    mixed = np.repeat(list(ext),3)
    mask = mixed[:,None] != mixed[None,:]
    stats = dict(external=ext, physical_dimension=d, patch_error=patch_error,
                 complement_error=complement_error, pair_baseline_error=base_err,
                 repeated_X_error=repeat_err, trace_error=trace_err,
                 max_Mi_fro=float(np.linalg.norm(ms,axis=(-1,-2)).max()),
                 max_Xij_fro=xij_norm, max_Mij_fro=mij_norm,
                 mixed_gram_abs_max=net.maximum(gram[mask]),
                 mixed_correction_abs_max=net.maximum(correction[mask]),
                 mixed_C_abs_max=net.maximum(C[mask]),
                 imaginary_error=net.maximum(C.imag), symmetry_error=net.maximum(C-C.T))
    for key,value in stats.items():
        if key.endswith("_error"):
            net.require(value < net.TOL, f"{u} {key} = {value}")
    print(f"  {u:3s} d={d:3d} outside={ext} mixed={stats['mixed_C_abs_max']:.3g} "
          f"max ||Xij||={xij_norm:.3g}", flush=True)
    return stats, C.real, gram.real, correction.real


def neighbours(edges, i):
    return "".join(sorted(e.replace(i, "") for e in edges if i in e))


def cut_design(edges, keys, corners, directed):
    """Hessian design, including the zero columns of crossing mixed terms."""
    rows = []
    for u,i,j in keys:
        row = []
        for e in edges:
            p,q = e
            cut = len(set(e) & set(u)) == 1
            row.extend([2*int(cut and i==j==p), 2*int(cut and i==j==q),
                        int(cut and {i,j}=={p,q})])
        row.extend(2*int(i==j==k and set(s) <= set(u)) for k,s in corners)
        row.extend(int({i,j}=={k,l} and set(neighbours(edges,k))-set(u)=={l})
                   for k,l in directed)
        rows.append(row)
    return np.array(rows)


def block(C, u, i, j):
    ext = "".join(q for q in net.FULL if q not in u)
    p,q = 3*ext.index(i),3*ext.index(j)
    return C[u][p:p+3,q:q+3]


def fit(graph, C, regions, model, label, matrices):
    edges = net.EDGES[graph]
    keys = [(u,i,j) for u in regions
            for i,j in combinations_with_replacement([q for q in net.FULL if q not in u],2)]
    corners, directed = [], []
    if model == "triangles":
        corners = [(i,t.replace(i,"")) for t in ("012","345") for i in t]
    elif model == "joint4":
        corners = [("4","35")]
    elif model == "all_joint":
        # Includes all products of at least two neighbour membership flags.
        # Together with endpoint columns these span every g_i(S), g_i(empty)=0.
        for i in net.FULL:
            s = neighbours(edges, i)
            corners.extend((i,"".join(q)) for k in range(2,len(s)+1) for q in combinations(s,k))
    elif model == "pairs_and_mixed":
        for i in net.FULL:
            s = neighbours(edges, i)
            corners.extend((i,"".join(q)) for q in combinations(s,2))
            if len(s) == 3:
                directed.extend((i,j) for j in s)
    elif model != "edges":
        raise ValueError(model)
    D = cut_design(edges, keys, corners, directed)
    y = np.stack([block(C,*k).ravel() for k in keys])
    w, _, rank, _ = np.linalg.lstsq(D,y,rcond=None)
    R = y - D @ w
    diagonal = np.array([i==j for u,i,j in keys])
    reported = {f"{u}:{i}{j}": float(z) for (u,i,j),z in zip(keys,R[:,8]) if abs(z)>net.TOL}
    prefix = f"{graph}_{label}_{model}"
    for key,data in (("design",D), ("keys",np.array(keys)), ("observed",y),
                     ("coefficients",w), ("residual",R)):
        matrices[f"{prefix}_{key}"] = data
    return dict(shape=list(D.shape), rank=int(rank), corners=corners, directed=directed,
                eta_Z=float(np.linalg.norm(R[:,8])),
                nonzero_Z_residuals=reported,
                residual_norm_by_component=np.linalg.norm(R,axis=0).reshape(3,3).tolist(),
                residual_fro=float(np.linalg.norm(R)),
                diagonal_residual_fro=float(np.linalg.norm(R[diagonal])),
                mixed_residual_fro=float(np.linalg.norm(R[~diagonal])),
                normal_equation_abs_max=net.maximum(D.T @ R))


def analyse(graph,C,matrices):
    regions = REGIONS[graph]
    tests = ([("original",regions,["edges","triangles"])] if graph=="bridge"
             else [("original",regions[:-1],["edges"]),
                   ("plus03",regions,["edges","joint4"])])
    basic = "triangles" if graph=="bridge" else "joint4"
    for u in EXTRA[graph]:
        tests.append(("add"+u,regions+[u],[basic,"all_joint"]))
    edges = net.EDGES[graph]
    all_u = regions+EXTRA[graph]
    regular = [u for u in all_u if all(len(set(neighbours(edges,i))&set(u))<2
               for i in net.FULL if i not in u and len(neighbours(edges,i))==3)]
    tests.append(("regular",regular,["edges",basic,"all_joint"]))
    tests.append(("extended",all_u,["edges",basic,"all_joint","pairs_and_mixed"]))
    fits = {name:{model:fit(graph,C,uu,model,name,matrices) for model in models}
            for name,uu,models in tests}
    result = {"fits":fits, "regular_regions":regular,
              "other_regions":[u for u in all_u if u not in regular]}
    original = fits["original"]["triangles" if graph=="bridge" else "edges"]
    net.require(original["residual_fro"] < net.TOL, "original design")
    net.require((original["shape"],original["rank"]) ==
                (([106,27],16) if graph=="bridge" else ([96,21],14)), "original rank")
    net.require(fits["regular"]["all_joint"]["residual_fro"] < net.TOL, "regular fit")
    net.require(fits["extended"]["pairs_and_mixed"]["rank"] ==
                (26 if graph=="bridge" else 30), "extended rank")
    net.require(fits["extended"]["pairs_and_mixed"]["residual_fro"] < net.TOL, "extended fit")
    if graph=="square":
        q = {u:block(C,u,"4","4") for u in ("5","25","03","235")}
        delta = q["235"]-q["5"]-q["03"]
        defic = np.linalg.eigvalsh(-delta)
        eta = fits["plus03"]["edges"]["eta_Z"]
        net.require(net.maximum(q["5"]-q["25"]) < net.TOL, "site 4 duplicate")
        net.require(min(defic)>net.TOL, "deficit positivity")
        net.require(abs(eta-np.sqrt(2./5.)*abs(delta[2,2]))<net.TOL, "Z least squares")
        net.require(fits["plus03"]["joint4"]["residual_fro"] < net.TOL, "joint term")
        result["site4"] = dict(blocks={u:b.tolist() for u,b in q.items()},
                               delta=delta.tolist(), minus_delta_eigenvalues=defic.tolist(),
                               repeated_5_25_abs_max=net.maximum(q["5"]-q["25"]),
                               eta_Z_closed_form=float(abs(delta[2,2])*np.sqrt(2./5.)))
    return result


def run_graph(graph, matrices):
    t = net.tensor()
    edges = net.EDGES[graph]
    entry = ("S50/bridge_weighted_H_binary64.npy" if graph=="bridge"
             else "S56/s55_frozen_binary64_weighted_H.npy")
    with zipfile.ZipFile(net.ARCHIVE) as archive:
        h = np.load(io.BytesIO(archive.read(net.PREFIX+entry)), allow_pickle=False)
    net.require(hashlib.sha256(h.astype("<c16").tobytes()).hexdigest()==net.DIGEST[graph],
                "generator input hash")
    net.require(net.maximum(h-h.conj().transpose(0,2,1)) == 0., "Hermitian generators")
    v, a, err = net.build(edges, t, h)
    print(graph, flush=True)
    C, stats, extra = {}, {}, {}
    for u in REGIONS[graph]+EXTRA[graph]:
        st, C[u], gram, correction = region_data(v,a,edges,t,u)
        for key,x in (("C",C[u]),("gram",gram),("correction",correction)):
            matrices[f"{graph}_{key}{u}"] = x
        if u in EXTRA[graph]:
            extra[u] = st
            st["nonzero_mixed"] = {i+j:block(C,u,i,j).tolist()
                 for i,j in combinations(st["external"],2) if net.maximum(block(C,u,i,j))>net.TOL}
            st["mixed_singular_values"] = {k:np.linalg.svd(x,compute_uv=False).tolist()
                                          for k,x in st["nonzero_mixed"].items()}
        else:
            stats[u] = st
            for key in ("mixed_C_abs_max","max_Xij_fro","max_Mi_fro"):
                net.require(st[key]<net.TOL,graph+u+" "+key)
    report = analyse(graph, C, matrices)
    report.update(H_sha256=net.DIGEST[graph], stiefel_correction_abs_max=err,
                  regions=stats, additional_regions=extra)
    for label, fits in report["fits"].items():
        for model, rec in fits.items():
            print(f"  {label:10s} {model:12s} rank={rec['rank']:2d} "
                  f"eta_Z={rec['eta_Z']:.9g} ||R_XYZ||={rec['residual_fro']:.9g}", flush=True)
    return report


def main():
    matrices = {}
    data = {"numpy":np.__version__, "opt_einsum":net.oe.__version__, "tolerance":net.TOL,
            "units":"nats", "site_order":"ascending exterior vertex, then XYZ",
            "block_columns":"XX XY XZ YX YY YZ ZX ZY ZZ"}
    for graph in REGIONS:
        data[graph] = run_graph(graph, matrices)
    np.savez_compressed(OUT/"dense_ee.npz", **matrices)
    (OUT/"dense_ee.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
