"""Consistency checks called after the exact and numerical stages of verify.py."""
from pathlib import Path
import sys, json
from fractions import Fraction
import numpy as np
ROOT=Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Enable Python assertions.")
def read(p):
    return json.loads((ROOT/p).read_text(encoding="utf8"))
def check():
    sys.path.insert(0,str(ROOT/"numerical"))
    import solve
    exact=read("certificate.json")
    both=read("generic.json")
    for h in exact:
        for g in exact:
            assert Fraction(both[h][g]["pivot_det"])!=0
        assert both[h][h]["pivot_det"]==exact[h]["chart"]["J_pivot_det"]
    paths=read("numerical/trace_paths.json")
    num=read("numerical/solve.json")
    dense=read("dense/numerical_network.json")
    entropy=read("numerical/entropy.json")
    assert all(u["status"]=="PASS" for u in [dense,paths,num,entropy])
    out={}
    for graph,D in exact.items():
        assert dense[graph]["H_sha256"]==D["physical_input_digest"]
        grams,names,_=solve.resources(graph,solve.INPUTS)
        assert set(D["grams"])==set(names)
        def matrix(m,d):
            return np.array(m,float)/float(d)
        gramerr={n:solve.sup(g-matrix(D["grams"][n],D["den"])) for n,g in zip(names,grams)}
        assert max(gramerr.values())<1e-11
        tests={}
        for site,file in [(4,"numerical_network"),(5,"site5")]:
            if site==5 and graph=="bridge":continue
            rec=D["site"+str(site)]
            with np.load(ROOT/"dense"/(file+".npz"),allow_pickle=False) as raw:
                for k,m in rec["numerators"].items():
                    v=raw[graph+"_"+k]
                    err=solve.sup(v-matrix(m,rec["den"]))
                    assert err<1e-11 and v.shape==(39,39)
                    tests["site"+str(site)+"_"+k]=err
        assert num[graph]["free"]==D["chart"]["F"]==solve.FREE[graph]
        assert num[graph]["radius"]==float(Fraction(D["chart"]["r"]))==solve.RADIUS[graph]
        assert num[graph]["max_displacement_minus_tangent_over_y"]<float(Fraction(D["chart"]["c"]))
        study=num[graph]["measurements"]
        stable=study["sum" if graph=="bridge" else "joint"]
        assert stable["grid_Bloch_rank_counts"]=={"0":1,"3":624}
        assert stable["minimum_axis_over_y_squared"]>(.0126 if graph=="bridge" else .0041)
        assert study["sum"]["minimum_Z_over_y_squared"]>(.0366 if graph=="bridge" else .0046)
        if graph=="square":
            assert study["sum"]["grid_Bloch_rank_counts"]=={"0":1,"2":48,"3":576}
        exact_root_err=0.
        for point in num[graph]["probes"].values():
            x=np.array(point["x"])
            for m in D["grams"].values():
                G=matrix(m,D["den"])
                exact_root_err=max(exact_root_err,abs(float(x@G@x-G[0,0])))
        assert exact_root_err<1e-11
        assert max(paths[graph]["max_residual"],max(num[graph]["max_absolute_residual_per_constraint"]))<1e-12
        em=max(max(p["absolute_errors"].values()) for p in entropy[graph].values())
        assert em<5e-11
        out[graph]={"dense_response_abs_errors":tests,"dense_resource_abs_errors":gramerr,
                    "physical_residual_on_numerical_probes":exact_root_err,"max_entropy_error":em}
        print(graph,"max errors in resources, responses, probe constraints, entropy",
              max(gramerr.values()),max(tests.values()),exact_root_err,em)
    out["status"]="PASS"
    (ROOT/"comparison.json").write_text(json.dumps(out,indent=1)+"\n",encoding="utf8")
if __name__=="__main__":
    check()
