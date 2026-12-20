"""Independent local continuation using only reconstructed physical resource Grams
and separate full-boundary partial traces. No exact certificates or centres.

Run python -B solve.py. All control indices start at zero.
"""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "dense"
RADIUS = {"bridge": 0.003, "square": 0.0009}
SLOPE = {"bridge": 0.21, "square": 1.6}
FREE = {"bridge": [2, 5, 6, 12], "square": [1, 2, 11, 12]}
PAIR = {"bridge": [("0", "35"), ("1", "35")], "square": [("0", "5"), ("1", "5")]}
GRAMS = {"bridge": "12 02 34 35 235", "square": "25 12 34 03 235"}
SEED = 730021
E0 = np.eye(13)[0]
PROBES = {"bridge": {"corner": [1, -1, 1, -1]},
          "square": {"corner": [1, -1, 1, -1], "old_zero": [0, 0, 1, -1],
                     "rank_two": [1, 0, -1, 0]}}


def require(condition, name):
    if not condition:
        raise RuntimeError(name)


def sup(a):
    return float(np.max(np.abs(a)))


def resources(graph, inputs):
    regions = GRAMS[graph]
    names = ["total", "full_nl", "syndrome"] + ["ci_"+s for s in regions.split()]
    raw = (inputs / (graph+"_resources.npz")).read_bytes()
    with np.load(BytesIO(raw), allow_pickle=False) as a:
        g = np.stack([a[n] for n in names])
    require(g.shape == (8, 13, 13) and sup(g - g.transpose(0, 2, 1)) == 0, "resource Grams")
    return g, names, sha256(raw).hexdigest()


def responses(graph, inputs):
    # Start from C^U, never from any preassembled D, W or exact Gram.
    with np.load(inputs / "numerical_network.npz", allow_pickle=False) as a:
        C = {k.split("_C")[1]: a[k] for k in a.files if k.startswith(graph+"_C")}
    pair = {l+"_"+r: C[l]+C[r]-C[l+r] for l, r in PAIR[graph]}
    pair["sum"] = sum(pair.values())
    nested = C["35"]-C["235"] if graph == "bridge" else C["5"]-C["25"]
    err = sup(nested - pair["sum" if graph == "bridge" else "1_5"])
    require(err < 1e-12, "independent nested response")
    if graph=="square":
        with np.load(inputs/"site5.npz", allow_pickle=False) as a:
            c = {k.split("_C")[1]: a[k] for k in a.files if k.startswith("square_C")}
        pair["joint"] = pair["sum"]+sum(c[l]+c["4"]-c[l+"4"] for l in "01")
    return {k: m.reshape(13, 3, 13, 3) for k, m in pair.items()}, err


def jac(g, x):
    return np.vstack([2*(g @ x), np.ones(13)])


def residual(g, d):
    # Expanded differences evaluated in displacement variables. We also
    # recompute each full quadratic with x = e0 + d after convergence.
    return np.r_[(g @ d) @ (2*E0+d), np.sum(d)]


def solve(g, f, y, subdivisions=4):
    """Pin the four free coordinates along a straight path. Newton correct
    the remaining nine displacements at every step, starting at the last root.
    """
    p = sorted(set(range(13))-set(f))
    d = np.zeros(13)
    count = 0
    for i in range(1, subdivisions+1):
        d[f] = (i/subdivisions)*y
        for step in range(12):
            delta = np.linalg.solve(jac(g, E0+d)[:, p], residual(g, d))
            d[p] -= delta
            count += 1
            if sup(delta) < 1e-16:
                break
        else:
            raise ArithmeticError(f"Newton failed at {y}")
    return d, count


def bloch(m, x):
    a = np.einsum("i,iajb,j->ab", x, m, x)
    return (a+a.T)*0.5


def half_hessian(g, free, m, radius):
    # Finite differences of the measured Z response along solutions. Remove
    # the constant contribution by a central stencil. Off-diagonals use
    # [q(ei+ej)-q(ei-ej)]/4 with q(v) = v^T H v.
    z = m[:, 2, :, 2]
    def at(h):
        def q(direction):
            x1 = E0+solve(g, free, h*direction)[0]
            x2 = E0+solve(g, free, -h*direction)[0]
            return (x1@z@x1+x2@z@x2-2*z[0,0])/(2*h*h)
        e = np.eye(4)
        a = np.diag([q(v) for v in e])
        for i in range(4):
            for j in range(i):
                a[i,j] = a[j,i] = (q(e[i]+e[j])-q(e[i]-e[j]))/4
        return a
    return (4*at(radius/32)-at(radius/16))/3


def analyse(graph, inputs):
    g, names, digest = resources(graph, inputs)
    matrices, nested_error = responses(graph, inputs)
    radius, free = RADIUS[graph], FREE[graph]
    p = sorted(set(range(13))-set(free))
    j = jac(g, E0)
    k = np.eye(13)[:, free]
    k[p] = -np.linalg.solve(j[:, p], j[:, free])
    # An orthonormal, coordinate-free null basis from the full SVD.
    _, s, right = np.linalg.svd(j, full_matrices=True)
    tangent = right[9:].T
    require(s[-1] > 1e-4 and sup(j@tangent) < 1e-12 and sup(j@k) < 1e-12, "regularity at e0")
    summary = {}
    ranks = {a: Counter() for a in matrices}
    for label, m in matrices.items():
        z = m[:, 2, :, 2]
        analytic = k.T @ z @ k
        fd = half_hessian(g, free, m, radius)
        summary[label] = {
            "reference_Bloch_abs_max": sup(bloch(m, E0)),
            "Z_pullback_eigenvalues": np.linalg.eigvalsh(analytic).tolist(),
            "Z_orthonormal_tangent_eigenvalues": np.linalg.eigvalsh(tangent.T@z@tangent).tolist(),
            "Z_finite_difference_half_Hessian": fd.tolist(),
            "Z_half_Hessian_difference_max": sup(analytic-fd),
            "minimum_Z_over_y_squared": np.inf,
            "minimum_axis_over_y_squared": np.inf}
        require(sup(analytic-fd) < 1e-7, label+" Hessian")
    rng = np.random.default_rng(SEED)
    grid = np.array(list(product([-.5, -.25, 0., .25, .5], repeat=4)))
    rnd = rng.normal(size=(512,4))
    rnd /= np.linalg.norm(rnd,axis=1,keepdims=True)
    rnd[:256] *= rng.random(size=(256,1))**0.25
    tests = np.concatenate([grid, rnd])
    max_residual = np.zeros(9)
    min_s = min_pivot = np.inf
    max_its = max_remainder = max_centered = max_retry = max_slope = 0.
    strata = Counter()
    for i, unit in enumerate(tests):
        y = radius*unit
        require(np.linalg.norm(y) <= radius*(1+1e-14), "sample radius")
        d, n = solve(g, free, y)
        x = E0+d
        max_its = max(max_its, n)
        # No continuation, solve again from scratch and compare roots.
        max_retry = max(max_retry, sup(d-solve(g, free, y, 1)[0]))
        absolute = np.r_[(g @ x) @ x - g[:,0,0], np.sum(x)-1]
        max_residual = np.maximum(max_residual, np.abs(absolute))
        require(sup(residual(g,d)) < 1e-13 and sup(d[free]-y)==0, "Newton root")
        jx = jac(g, x)
        min_s = min(min_s, float(np.linalg.svd(jx, compute_uv=False)[-1]))
        min_pivot = min(min_pivot, float(np.linalg.svd(jx[:,p], compute_uv=False)[-1]))
        if y@y > 0:
            rem = float(np.linalg.norm(d-k@y))
            max_remainder = max(max_remainder, rem/(y@y))
            max_slope = max(max_slope, rem/np.linalg.norm(y))
        for label, m in matrices.items():
            b = bloch(m, x)
            b0 = bloch(m, d)
            max_centered = max(max_centered, sup(b-b0))
            eig = np.linalg.eigvalsh(b)
            require(eig[0] > -1e-13, "negative Bloch response")
            if i < len(grid):
                # The smallest nonzero grid eigenvalue is well above 1e-13.
                rank = int(np.count_nonzero(eig > 1e-13))
                ranks[label][rank] += 1
                if graph == "square" and label!="joint":
                    axes = {"1_5": y[:2], "0_5": y[2:], "sum": y}[label]
                    occupied = int(any(axes[::2])) + int(any(axes[1::2]))
                    expected = [0,2,3][occupied]
                    if label == "sum":
                        strata[(int(any(y[:2])),int(any(y[2:])))] += 1
                else:
                    expected = 3 if y@y > 0 else 0
                require(rank == expected, f"rank at {graph} {label} {y} found {eig}")
            if y@y > 0 and (graph=="bridge" or label in ("sum", "joint")):
                # Direct x, no reference subtraction or clipping.
                for key, value in [("minimum_Z_over_y_squared",b[2,2]),
                                   ("minimum_axis_over_y_squared",eig[0])]:
                    summary[label][key] = min(summary[label][key], float(value/(y@y)))
    for label in summary:
        s0 = summary[label]
        s0["grid_Bloch_rank_counts"] = dict(sorted(ranks[label].items()))
        if graph == "square" and label not in ("sum", "joint"):
            for key in ("minimum_Z_over_y_squared", "minimum_axis_over_y_squared"):
                del s0[key]
    require(sup(max_residual) < 2e-12 and min_s > 1e-4 and min_pivot > 1e-4, "sampled regularity")
    require(max_retry < 1e-12 and max_centered < 1e-13, "independent root or reference check")
    require(max_slope < SLOPE[graph], "root inside certified tube")
    require(summary["sum"]["minimum_Z_over_y_squared"] > 1e-3, "punctured Z")
    if graph=="bridge":
        require(summary["sum"]["minimum_axis_over_y_squared"] > 1e-3, "bridge all axes")
    else:
        require(summary["joint"]["minimum_axis_over_y_squared"] > .004, "square joint axes")
    probes = {}
    for label, vec in PROBES[graph].items():
        y = radius*np.array(vec)/2
        x = E0+solve(g,free,y)[0]
        probes[label] = {"y":y.tolist(), "x": x.tolist(),
                         "D_Z": {n:float(bloch(m,x)[2,2]) for n,m in matrices.items()}}
        for key in ("sum","joint"):
            if key in matrices:
                eig = np.linalg.eigvalsh(bloch(matrices[key],x))
                probes[label][key+"_Bloch_eigenvalues"] = eig.tolist()
    # Symmetric averages eliminate the cubic term on the nonlinear graph.
    ray = np.array([1., -.7, .4, -.8])/2
    ratios = []
    for level in range(6):
        t = radius/(2**level)
        ev = [bloch(matrices["sum"], E0+solve(g, free, sign*t*ray)[0])[2,2] for sign in [1., -1.]]
        # Subtract only the observed constant (roundoff) before fitting the power.
        q = np.mean(ev)-bloch(matrices["sum"],E0)[2,2]
        ratios.append({"t":t,"even_Z_minus_origin":float(q),"coefficient":float(q/t**2)})
        if level:
            ratios[-1]["log2_ratio"] = float(np.log2(ratios[-2]["even_Z_minus_origin"]/q))
    pred = bloch(matrices["sum"], k@ray)[2,2]
    require(abs(ratios[-1]["log2_ratio"]-2)<1e-4 and
            abs(ratios[-1]["coefficient"]/pred-1)<1e-4, "quadratic scaling")
    print(graph, len(tests), "max residual",sup(max_residual),"min singular",min_s,
          "Z min ratio",summary["sum"]["minimum_Z_over_y_squared"], "grid ranks", ranks)
    return {"resource_npz_sha256": digest, "constraint_order": names+["normalization"],
            "free": free, "radius": radius, "grid": len(grid), "random": len(rnd),
            "max_absolute_residual_per_constraint":max_residual.tolist(),
            "origin_singular_values":s.tolist(),
            "sample_min_singular_value":min_s, "sample_min_pivot_singular_value":min_pivot,
            "max_total_Newton_iterations_four_substeps":max_its, "one_step_vs_four_steps_max": max_retry,
            "max_displacement_minus_tangent_over_y_squared":max_remainder,
            "max_displacement_minus_tangent_over_y":max_slope,
            "nested_vs_disconnected_max":nested_error, "direct_vs_displacement_max":max_centered,
            "measurements":summary, "probes":probes, "scaling_ray":ray.tolist(),
            "even_Z_scaling":ratios, "predicted_even_Z_coefficient":float(pred),
            "square_grid_nonzero_1_5_and_0_5":{str(k):v for k,v in sorted(strata.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    args = parser.parse_args()
    out = {"scope":"Floating diagnostics only. Eight reconstructed resource Grams and raw regional C matrices.",
           "numpy": np.__version__, "seed":SEED, "grid_levels":[-.5,-.25,0.,.25,.5],
           "grid_rank_threshold":1e-13, "substeps":4}
    for name in FREE:
        out[name] = analyse(name, args.inputs)
    out["status"] = "PASS"
    (HERE/"solve.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
