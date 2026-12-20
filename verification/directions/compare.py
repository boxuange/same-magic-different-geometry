"""Consistency checks called after the exact and numerical stages of verify.py."""
from pathlib import Path
import sys, json
from fractions import Fraction
import numpy as np
ROOT=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError("Run without -O or -OO.")
def load(file):
    return json.loads((ROOT/file).read_text(encoding="utf8"))
def sup(x):
    return float(np.max(np.abs(x)))
def as_float(t):
    return float(Fraction(t))
def compare():
    d=load("single_source.json")
    exact=load("../charts/certificate.json")
    terminal=d["terminal"]
    port=load("port_numeric.json")
    polar=load("numerical/polar.json")
    port_entropy=load("numerical/port.json")
    axes=load("numerical/axes.json")
    whole=load("whole/check.json")
    wh_num=load("whole/numeric.json")
    assert all(k["status"]=="PASS" for k in (d,port,polar,port_entropy,axes,whole,wh_num))
    report={}
    with np.load(ROOT/"numerical/direct.npz",allow_pickle=False) as archive:
        for g in ("bridge","square"):
            row=exact[g]["site4"]
            target=row["numerators"]
            bound=d[g]["original"]
            lo,hi=map(as_float,(bound["min_axis_lower"],bound["min_axis_upper"]))
            point=axes[g]["nominal"]["W"]["eigenvalues"][0]
            assert hi>lo>0 and lo-2e-13<point<hi+2e-13
            errors={}
            for i in "01":
                name="D"+i+("_35" if g=="bridge" else "_5")
                errors[name]=sup(np.array(target[name],float)/float(row["den"])-archive[g+"_"+i])
            assert max(errors.values())<1e-12
            report[g]=dict(original_bracket=[lo,hi],numerical_original_minimum=point,
                           maximum_entry_error=errors)
    with np.load(ROOT/"port.npz",allow_pickle=False) as old:
        delta={k:sup(old[k.removeprefix("C")]-np.array(m,float)/float(terminal["den"]))
            for k,m in terminal["numerators"].items()}
        assert max(delta.values())<1e-12
    report["port_entries"]=delta
    assert port["grid_ranks"]==port["grid_ranks_two"]==[1,0,0,624]
    assert port["minimum_all_axes_per_y2"]>as_float(terminal["triple"]["claim"])
    assert port["minimum_two_per_y2"]>as_float(terminal["pair"]["claim"])
    for i,label in enumerate(("A","B")):
        z=port["blind_tests"][4*i]
        pol=port_entropy[label]
        assert sup(np.array(z["x"])-pol["x"])<1e-10
        assert abs(abs(np.dot(z["axis"],pol["n"]))-1)<1e-12
        null=np.array([as_float(r[0]) for r in terminal["axes"][i]])
        assert abs(abs(np.dot(z["axis"],null/np.linalg.norm(null)))-1)<1e-12
        assert abs(z["old"])<1e-16 and z["D25a"]>0
        diff=abs(np.array(pol["extrapolated"])-z["D25a"])
        assert max(diff)<1e-10
        report[label]=dict(old=z["old"],terminal=z["D25a"],polar_errors=diff.tolist())
    assert whole["classes"]["class_counts"]==[38,1,1,1]
    assert wh_num["min_H_axis_per_y2"]>as_float(whole["certificate"]["bound"])
    with np.load(ROOT/"whole/dense.npz",allow_pickle=False) as dat:
        gaps={k:sup(dat[k]-np.array(m,float)/float(whole["raw_den"])) for k,m in whole["rows_raw"].items()}
        assert max(gaps.values())<1e-12
    report["whole_matrix_max_error"]=max(gaps.values())
    report["polar_max_error"]=max(max(m["error"]) for g in exact for z in polar[g].values()
        for case in z["probes"].values() for m in case["comparisons"].values())
    assert report["polar_max_error"]<1e-10
    report["status"]="PASS"
    (ROOT/"comparison.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report,indent=1))
if __name__=="__main__":
    compare()
