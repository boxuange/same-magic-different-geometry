"""Dense spot checks of the six-row single-axis neighbourhood obstruction.

The axis set includes the least sensitive eigendirection of U at each
nonzero grid point, as well as independent random directions. The proof
for all directions is separately evaluated by neighbourhood.py.
"""
from itertools import product
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"charts"/"numerical"))
import solve


def test():
    with np.load(ROOT/"directions"/"whole"/"dense.npz",allow_pickle=False) as f:
        C = {k: f[k] for k in ("5","05","25","03","023","123")}
    U = 2*C["5"]-C["05"]-C["25"]
    V = C["03"]-C["023"]
    W = C["123"]-C["03"]
    # Subtract the zero reference rows after checking that they vanish to
    # numerical precision. This avoids cancellation at the smallest scales.
    ref = max(solve.sup(m[:3]) for m in (U,V,W))
    assert ref < 1.e-12
    g = solve.resources("square",solve.INPUTS)[0]
    free = solve.FREE["square"]
    rng = np.random.default_rng(730088)
    axes = rng.normal(size=(256,3))
    axes /= np.linalg.norm(axes,axis=1,keepdims=True)
    metrics = []
    errors = []
    for unit in product([-.5,-.25,0,.25,.5],repeat=4):
        y = np.array(unit)*solve.RADIUS["square"]
        if not np.any(y):
            continue
        z,_ = solve.solve(g,free,y)
        errors.append(solve.sup(solve.residual(g,z)))
        blocks = np.stack([solve.bloch(m.reshape(13,3,13,3),z) for m in (U,V,W)])/(y@y)
        directions = np.vstack([axes, np.linalg.eigh(blocks[0])[1][:,0]])
        vals = np.einsum("pa,xab,pb->px",directions,blocks,directions)
        metrics.append(float(vals.max(axis=1).min()))
    assert min(metrics) > 1.e-7 and max(errors) < 1.e-12
    return dict(seed=730088, samples=len(metrics), axes_per_sample=len(axes)+1,
                max_reference_error=ref, min_sample_max_UVW_per_y2=min(metrics),
                max_constraint_residual=max(errors), status="PASS")


if __name__=="__main__":
    data = test()
    (ROOT/"test_neighbourhood.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(data)

