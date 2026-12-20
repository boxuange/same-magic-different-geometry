"""Finite-entropy verification at independently continued chart points.
Run python -B entropy.py. Uses the local physical contraction and density
routines from ../dense, never a tangent response to *generate* the entropies.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import json
# Import the physical code before loading NumPy to limit BLAS threads.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"dense"))
import numerical_network as net
import finite_entropy as fe
import numpy as np
import solve

STEPS = (0.002, 0.001, 0.0005)
SELECT = {"bridge": ["corner"], "square": ["corner", "old_zero", "rank_two"]}


def measure(graph, label, x, v, a, dims, dec):
    stats = {"trace_error":0., "hermiticity_error":0., "polar_error":0.,
             "min_d_times_eigenvalue":1., "source_step_difference_max":0.}
    steps = []
    pairs = solve.PAIR[graph]
    for eps in STEPS:
        even = {l+"_"+r:0. for l,r in pairs}
        for sign in (-1, 1):
            y, err = fe.polar(v, a, sign*eps)
            stats["polar_error"] = max(stats["polar_error"],err)
            for l,r in pairs:
                q, gap = fe.pair_curvature(y, l, r, dims, dec, stats)
                even[l+"_"+r] += q/(2*eps*eps)
                key = "source_step_difference_max"
                stats[key] = max(stats[key], gap/(eps*eps))
            del y
        even["sum"] = sum(even.values())
        step = {"epsilon":eps, "even_scaled":even}
        if steps:
            step["extrapolated"] = {k:(4*even[k]-steps[-1]["even_scaled"][k])/3 for k in even}
        steps.append(step)
    # Compare only after all direct entropy calculations are complete.
    mats, _ = solve.responses(graph, solve.INPUTS)
    target = {k:float(solve.bloch(mats[k],x)[2,2]) for k in even}
    errors = {k:abs(target[k]-steps[-1]["extrapolated"][k]) for k in even}
    solve.require(max(stats[k] for k in ("trace_error","hermiticity_error","polar_error")) < 1e-10,
                  "finite-density normalization")
    solve.require(max(errors.values()) < 5e-11, "finite entropy error")
    solve.require(errors["sum"] < .02*target["sum"], "summed relative error")
    print(graph, label, "target", target, "errors", errors, flush=True)
    return {"x": x.tolist(), "checks":stats, "steps":steps, "target_Z":target, "absolute_errors":errors}


def run(graph):
    g = solve.resources(graph, solve.INPUTS)[0]
    t, edges = net.tensor(), net.EDGES[graph]
    h = net.inputs(graph)[0]
    v, a = net.build(edges,t,h)[:2]
    dims = list(net.sizes(edges).values())
    dec = {u: net.patch(edges,t,u)[0] for l,r in solve.PAIR[graph] for u in (l,r,l+r)}
    route = net.RouteDecoder(edges,t)
    decoded = route.transform(a)
    del a
    out = {}
    for label in SELECT[graph]:
        y = solve.RADIUS[graph]*np.array(solve.PROBES[graph][label])/2
        z, _ = solve.solve(g, solve.FREE[graph], y)
        x = solve.E0+z
        solve.require(solve.sup((g@x)@x-g[:,0,0]) < 1e-12 and abs(x.sum()-1)<1e-12, "continued root")
        routed = np.zeros_like(decoded)
        for c, perm in zip(x, route.perms):
            routed += c*decoded[perm]
        tangent = route.transform(routed, reverse=True)
        del routed
        out[label] = measure(graph, label, x, v, tangent, dims, dec)
        del tangent
    return out


if __name__ == "__main__":
    report = {"scope":"Physical finite encoding, site 4, Z source. Leading response only.",
              "source_h": fe.SOURCE_STEP, "steps": STEPS}
    for graph in SELECT:
        report[graph] = run(graph)
    report["status"] = "PASS"
    Path(__file__).with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
