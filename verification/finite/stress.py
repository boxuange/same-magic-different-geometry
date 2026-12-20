"""Search for weak responses by constrained optimization on the two charts.

Run python -B finite/stress.py after reconstructing the dense matrices.
Uses NumPy and SciPy. These are numerical diagnostics, not lower bounds or
a global minimization proof. No exact certificate or stored Newton iterate
enters the solver. Each of the four tests starts from the same seed.
"""
from pathlib import Path
import json
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEED = 20261219
STARTS = 32


def arrays(k):
    with np.load(ROOT/k, allow_pickle=False) as data:
        return dict(data)


def build(graph, test):
    ref = arrays(f"charts/dense/{graph}_resources.npz")
    regions = {"square": "25 12 34 03 235", "bridge": "12 02 34 35 235"}
    names = ["total", "syndrome", "full_nl"] + ["ci_"+u for u in regions[graph].split()]
    G = np.stack([ref[name] for name in names])
    if graph == "bridge":
        C = arrays("charts/dense/numerical_network.npz")
        H = [C["bridge_C0"] + C["bridge_C1"] + 2*C["bridge_C35"]
             - C["bridge_C035"] - C["bridge_C135"]]
        return G, np.stack(H), .003, [2, 5, 6, 12], .21
    V = arrays("directions/whole/dense.npz")
    if test == "six":
        H = [2*V["5"] - V["05"] - V["25"],
             V["03"] - V["023"], V["123"] - V["03"]]
    else:
        ports = arrays("directions/port.npz")
        combined = ports["25"] + ports["a"] - ports["25a"] + V["0"] + V["5"] - V["05"]
        if test == "triple":
            combined += V["1"] + V["5"] - V["15"]
        H = [combined]
    return G, np.stack(H), .0009, [1, 2, 11, 12], 1.6


def stress(graph, test, bound):
    G, H, radius, free, tube = build(graph, test)
    H = 0.5*(H + H.transpose(0, 2, 1))
    # The full contrasts annihilate e0 tensor n. Verify before centering.
    leakage = float(np.max(abs(H[:, :3])))
    if leakage >= 1e-13:
        raise ArithmeticError("Unexpected constant or linear term")
    row = np.eye(13)
    e = row[0]
    pivot = [i for i in range(13) if i not in free]
    J = np.vstack([2*G[:, 0], np.ones(13)])
    R = np.linalg.inv(J[:, pivot])
    K = row[:, free] - row[:, pivot] @ R @ J[:, free]
    # Unknowns are d=(x-e0)/||y||, Bloch vector n, a=||y||/radius,
    # and the scaled upper envelope b of one or three response ratios.
    scale = 1.e3 if graph == "square" else 10.

    def eq(z):
        d, n, a = z[:13], z[13:16], z[16]
        return np.r_[R @ (J @ d + np.r_[radius*a*((G@d)@d), 0.]),
                     d[free]@d[free]-1, n@n-1]

    def deq(z):
        d, n, a = z[:13], z[13:16], z[16]
        jac = np.zeros((11, 18))
        jac[:9, :13] = R @ (J + 2*radius*a*np.vstack([G@d, np.zeros(13)]))
        jac[:9, 16] = radius*(R[:, :8]@((G@d)@d))
        jac[9, free] = 2*d[free]
        jac[10, 13:16] = 2*n
        return jac

    def ratios(z):
        dn = np.outer(z[:13], z[13:16]).ravel()
        return (H@dn)@dn

    def ep(z):
        return z[17]-scale*ratios(z)

    def dep(z):
        d, n = z[:13], z[13:16]
        grad = -2*scale*(H @ np.outer(d, n).ravel()).reshape(-1, 13, 3)
        jac = np.zeros((len(H), 18))
        jac[:, :13] = grad @ n
        jac[:, 13:16] = d @ grad
        jac[:, 17] = 1.
        return jac

    rng = np.random.default_rng(SEED)
    answers, trials = [], []
    for trial in range(STARTS):
        v, n = rng.normal(size=4), rng.normal(size=3)
        z = np.r_[K@(v/np.linalg.norm(v)), n/np.linalg.norm(n), rng.random(), 0.]
        z[-1] = scale*np.max(ratios(z))
        sol = minimize(lambda u: u[-1], z, jac=lambda u: np.eye(18)[-1],
                       method="SLSQP",
                       bounds=[(None, None)]*16+[(.0001, 1.), (None, None)],
                       constraints=[dict(type="eq", fun=eq, jac=deq),
                                    dict(type="ineq", fun=ep, jac=dep)],
                       options=dict(maxiter=240, ftol=2e-12))
        info = dict(index=trial, status=int(sol.status), iterations=int(sol.nit), accepted=False)
        trials.append(info)
        if not sol.success or not np.all(np.isfinite(sol.x)):
            continue
        if np.max(abs(eq(sol.x))) > 1.e-9 or np.min(ep(sol.x)) < -1.e-9:
            info["reason"] = "residual"
            continue
        d = sol.x[:13]
        if np.linalg.norm(d - K@d[free]) > tube + 1.e-9:
            info["reason"] = "outside the certified transverse ball"
            continue
        vals = ratios(sol.x)
        best = float(vals.max())
        if not best > bound:
            raise ArithmeticError(f"Inspect candidate {graph} {test} {trial}: {best}")
        info.update(accepted=True, observed=best)
        answers.append((best, trial, sol.x, vals))
    if not answers:
        raise ArithmeticError(f"No feasible solution in {graph} {test}")
    best, trial, z, vals = min(answers, key=lambda a: a[0])
    d, n, a = z[:13], z[13:16], z[16]
    x = e+radius*a*d
    residual = np.r_[(G@x)@x-G[:, 0, 0], x.sum()-1]
    if np.max(abs(residual)) > 1e-12:
        raise ArithmeticError("Unscaled resource constraints")
    return dict(strict_bound_in_article=bound, starts=STARTS,
                converged=sum(t['status']==0 for t in trials), accepted=len(answers),
                seed=SEED, best_start=trial, smallest_observed=best, reference_leakage=leakage,
                ratios=vals.tolist(), y=x[free].tolist(), x=x.tolist(), n=n.tolist(),
                relative_radius=float(a), transverse_ratio=float(np.linalg.norm(d-K@d[free])),
                transverse_limit=tube, maximum_resource_error=float(max(abs(residual))),
                maximum_scaled_error=float(max(abs(eq(z)))), trials=trials)


if __name__ == "__main__":
    report = dict(numpy=np.__version__, scipy=scipy.__version__, method="SLSQP",
                  relative_radius_interval=[.0001,1.], ftol=2e-12, maxiter=240)
    for graph, name, limit in [("bridge", "sum", .0126), ("square", "triple", .00049),
                               ("square", "pair", .0000097), ("square", "six", 1e-7)]:
        data = stress(graph, name, limit)
        report[graph+"_"+name] = data
        print(graph, name, data["converged"], data["accepted"], data["smallest_observed"], flush=True)
    report["status"] = "PASS"
    (HERE/"stress.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n", encoding="utf8")

