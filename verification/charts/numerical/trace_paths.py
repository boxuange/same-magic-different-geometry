"""Independent continuation to the prescribed centres. No rational predictor nodes."""
from pathlib import Path
import json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"dense"))
import numerical_network as net
import numpy as np
import solve

def run(graph):
    g=solve.resources(graph,solve.INPUTS)[0]
    ms=solve.responses(graph,solve.INPUTS)[0]
    center=net.inputs(graph)[1]
    F=solve.FREE[graph]
    P=sorted(set(range(13))-set(F))
    axes=np.eye(4)
    # Central ray plus axial and diagonal displacements on a radius 5e-6 sphere.
    vecs=np.vstack([np.zeros(4),axes,-axes,2*np.array(list(solve.product([-.25,.25],repeat=4)))])
    N=128
    residual=retry=endpoint=0.
    min_pivot=min_z=min_axis=1e5
    result=[]
    for j,w in enumerate(vecs):
        y=center[F]+5e-6*w
        d=np.zeros(13)
        rows=[]
        for k in range(1,N+1):
            t=k/N
            # Independent tangent predictor evaluated at the previous solution.
            mat=solve.jac(g,solve.E0+d)
            d[P]-=np.linalg.solve(mat[:,P],mat[:,F]@y/N)
            d[F]=t*y
            for it in range(20):
                dx=np.linalg.solve(solve.jac(g,solve.E0+d)[:,P],solve.residual(g,d))
                d[P]-=dx
                if solve.sup(dx)<5e-16: break
            else:
                raise ArithmeticError("path failed")
            x=solve.E0+d
            residual=max(residual,solve.sup(np.r_[(g@x)@x-g[:,0,0],x.sum()-1]))
            m=solve.jac(g,x)[:,P]
            sigma=np.linalg.svd(m,compute_uv=False)[-1]
            min_pivot=min(min_pivot,float(sigma))
            # Use site 4 alone throughout the rays. All four coordinates stay active.
            measures=[solve.bloch(ms[name],x) for name in ms if name not in ("joint","sum")]
            H=sum(measures)
            axis=min(np.linalg.eigvalsh(B)[0] for B in measures)
            min_z=min(min_z,float(H[2,2]/(d[F]@d[F])))
            min_axis=min(min_axis,float(axis/(d[F]@d[F])))
            if k%16==0 or k==1:
                rows.append([t,float(sigma),float(H[2,2]),float(axis)])
            if k==1:
                retry=max(retry,solve.sup(d-solve.solve(g,F,t*y)[0]))
        if not j:
            endpoint=solve.sup(x-center)
        result.append({"offset_units":w.tolist(),"x_end":x.tolist(),"rows":rows})
    print(graph,"steps",len(vecs)*N,"endpoint",endpoint,"residual",residual,
          "pivot",min_pivot,"min individual axis ratio",min_axis)
    assert endpoint<1e-8 and min_pivot>1e-5 and residual<1e-12 and retry<1e-13 and min_axis>0
    return dict(steps_per_ray=N,number_of_rays=len(vecs),offset_radius=5e-6,
                max_residual=residual,max_first_step_difference=retry,central_endpoint_error=endpoint,
                min_pivot_singular=min_pivot,min_Z_ratio=min_z,min_individual_axis_ratio=min_axis,
                columns=["t","smallest_pivot_singular","site4_sum_Z","smaller_individual_axis_min"],
                rays=result)

if __name__=="__main__":
    data={g:run(g) for g in solve.FREE}
    data["status"]="PASS"
    Path(__file__).with_suffix(".json").write_text(json.dumps(data,indent=1)+"\n",encoding="utf8")
