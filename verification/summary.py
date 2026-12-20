"""Cross-check fresh calculations and condense the independently generated results.

This module is called at the end of verify.py in the clean working tree.
It compares exact values as rationals. Decimal copies in reports aid reading.
"""
from pathlib import Path
import hashlib
import json
import math
import platform
import sys
from zipfile import ZipFile

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parent
Q = sp.Rational


def read(file):
    return json.loads((ROOT/file).read_text(encoding="utf8"))


def exact():
    c = read("charts/certificate.json")
    generic = read("charts/generic.json")
    j = read("disconnected/exact_joint.json")
    point = read("disconnected/matched.json")
    axes = read("directions/single_source.json")
    whole = read("directions/whole/check.json")
    neighbourhood = read("neighbourhood.json")
    ref = read("reference/design.json")
    assert all(x["status"]=="PASS" for x in (j,axes,whole,neighbourhood))
    result = {}
    for g in ("bridge","square"):
        d = c[g]
        local = read(f"reference/{g}.json")
        assert local["sha256"] == j[g]["input_sha256"] == d["physical_input_digest"]
        assert j[g]["dimension"]==208 and j[g]["maximum_integer_residual"]==0
        assert Q(generic[g][g]["pivot_det"])==Q(d["chart"]["J_pivot_det"])
        for other in c:
            assert Q(generic[g][other]["pivot_det"])!=0
        chart = d["chart"]
        assert Q(chart["image_factor"])<Q(chart["c"]) and Q(chart["contraction"])<1
        assert Q(d["point"]["self_map_bound"])<Q(d["point"]["radius"])
        assert all(Q(s["q"])<1 and Q(s["image_over_r"])<1 for s in d["continuation"]["segments"])
        # Compare each site-4 or site-5 projection with the independently
        # contracted complete all-source table at the reference control.
        n = 0
        for site in ("4","5"):
            if "site"+site not in d:
                continue
            block = d["site"+site]
            for key,data in block["numerators"].items():
                if not key.startswith("C"):
                    continue
                u = key[1:]
                r = local["regional"][u]
                index = 3*r["exterior"].index(site)
                target = sp.Matrix([[Q(v) for v in row] for row in r["C"]])
                assert sp.Matrix(data)[:3,:3]/block["den"]==target[index:index+3,index:index+3]
                n += 1
        if g=="square":
            for u,data in whole["rows_raw"].items():
                r = local["regional"][u]
                idx = 3*r["exterior"].index("4")
                target = sp.Matrix([[Q(v) for v in row] for row in r["C"]])
                assert sp.Matrix(data)[:3,:3]/whole["raw_den"]==target[idx:idx+3,idx:idx+3]
                if "C"+u in d["site4"]["numerators"]:
                    assert (sp.Matrix(data)/whole["raw_den"] ==
                            sp.Matrix(d["site4"]["numerators"]["C"+u])/d["site4"]["den"])
                n += 1
            assert set(neighbourhood["rows"]) <= set(ref[g]["safe"])
        interval = axes[g]["original"]
        bracket = [interval["min_axis_"+side] for side in ("lower","upper")]
        assert Q(bracket[1])>Q(bracket[0])>Q(point[g]["strict_bounds"]["W"]["axis_strict"])
        designs = {key: {k: rec[k] for k in ("observations","rank","component_count")}
                   for key,rec in ref[g]["designs"].items()}
        for key,rec in designs.items():
            squared = Q(ref[g]["designs"][key]["eta_Z_squared"])
            rec["eta_Z"] = math.sqrt(float(squared))
            assert (squared==0)==bool(ref[g]["designs"][key]["exact_shared_solution"])
        result[g] = {
            "generator_sha256":local["sha256"], "chart_free":chart["F"], "chart_radius":chart["r"],
            "contraction":chart["contraction"], "path_segments":len(d["continuation"]["segments"]),
            "reference_resources":{k:a[0][0]/d["den"] for k,a in d["grams"].items()},
            "joint_entry_checks":j[g]["entries_checked"], "joint_residual":j[g]["maximum_integer_residual"],
            "matched_W_Z_lower":point[g]["strict_bounds"]["W"]["Z_strict"],
            "matched_W_minimum_interval":bracket,
            "matched_W_minimum_interval_decimal":[float(Q(x)) for x in bracket],
            "fixed_source_reference_comparisons":n, "reference_patch_count":len(local["regional"]),
            "maximal_original":ref[g]["maximal_original"], "designs":designs}
    joint = ref["square"]["pair_tests"]["4:35"]
    assert Q(joint["interval"][0]) > Q(".0285")
    assert (Q(ref["square"]["designs"]["plus03"]["eta_Z_squared"]) ==
            Q(2,5)*Q(joint["zz"])**2)
    terminal = axes["terminal"]
    assert Q(terminal["triple"]["claim"])==Q(".00049")
    assert Q(neighbourhood["delta"])==Q("1e-7") and whole["classes"]["class_counts"]==[38,1,1,1]
    result["square_more"] = {
        "negative_of_joint_contrast_min_interval":joint["interval"],
        "joint_contrast_Z":str(-Q(joint["zz"])),
        "site4_neighbourhood_bound":neighbourhood["delta"],
        "site4_terminal_triple_bound":terminal["triple"]["claim"],
        "site4_terminal_pair_bound":terminal["pair"]["claim"],
        "whole_site4_augmented_bound":whole["certificate"]["bound"],
        "whole_site4_sublists":2**len(whole["rows"]),
        "maximal_compatible_by_class":whole["classes"]["class_counts"]}
    extra = read("recovery/exact.json")
    tied = read("degenerate/exact.json")
    cross = read("charts/cross_results.json")
    assert all(o["status"]=="PASS" for o in [extra,tied,cross])
    for g in ("bridge","square"):
        d = extra[g]
        assert set(d["regions"])==set(read(f"reference/{g}.json")["regional"])
        assert int(d["denominator"])==int(c[g]["den"])
        for k,raw in c[g]["grams"].items():
            assert d["gram_numerators"][k]==[list(map(str,row)) for row in raw]
        assert Q(d["nominal_pivot_determinant"])==Q(c[g]["chart"]["J_pivot_det"])
        assert Q(d["jacobian_determinant"])!=0
        assert len(d["curves"])==4
        panel=d["panels"]
        assert panel["sufficient_sha256"]==panel["regular"]["pass_mask_sha256"]
        assert panel["component_rank_histogram"]=={str(int(k)-4):n for k,n in panel["regular"]["rank_histogram"].items()}
        gap=d["contrast"]
        assert min(map(int,gap["integer_shifted_minors"]))>0
        assert Q(gap["lower"])==Q(".114" if g=="bridge" else ".077")
        assert set(d["free"])<=set(gap["support"])
        add = d["additions"]
        assert len(add["single_rank_10"])==len(d["regions"])-5
        assert len(add["rank_11_pairs"])+len(add["rank_10_pairs"])==math.comb(len(d["regions"])-5,2)
        assert min(map(int,add["special"]["integer_shifted_minors"]))>0
        result[g].update(two_measurement_bound=add["special"]["lower"],
                         rank_eleven_pairs=len(add["rank_11_pairs"]),
                         rank_ten_pairs=len(add["rank_10_pairs"]),recovery_lists=panel["regular"], gap_support=gap["support"],
                         gap_bound=gap["lower"], full_jacobian_rank=13,
                         background_multiplicities={k:r["tied_at_zero"] for k,r in tied[g]["rows"].items()},
                         tied_assignments=tied[g]["verified_assignments"],
                         square_cross_input_K56=cross[g]["det_K56"])
    design=read("recovery/design.json")
    split=read("recovery/split.json")
    product=read("recovery/product.json")
    nonzero=read("finite/nonzero.json")
    assert all(d["status"]=="PASS" for d in (design,split,product,nonzero))
    for j,g in enumerate(("bridge","square")):
        masks=design[g]["direct_rank_certificate"]
        assert masks["mask_sha256"]==extra[g]["panels"]["regular"]["pass_mask_sha256"]
        assert design[g]["regional_only"]["minimum_local"]==(4,3)[j]
        assert len(tied[g]["single_qubit_bits"])==16 and set(tied[g]["single_qubit_bits"].values())=={1}
        assert Q(product[g]["exact_constant"])>Q(product[g]["lower"])>0
        ranks={k:[split[g][k][item]["rank"] for item in ("2*110","111","joint_gain","sum")]
               for k in ("contrast","contrast_124")}
        assert ranks["contrast"]==([0,0,9,9],[0,0,7,7])[j]
        assert ranks["contrast_124"]==([0,4,10,10],[0,4,11,11])[j]
        result[g].update(recovery_ranks=ranks, product_lower=product[g]["lower"],
                         redesign=design[g]["redesigned_test"],
                         triangle_lists=design[g]["triangle_lists"],
                         regional_only=design[g]["regional_only"],
                         terminal_bits=tied[g]["single_qubit_bits"])
    for p,r in nonzero["primes"].items():
        assert r["total"][2]==0 and r["total"][4] and r["total"][6]
        assert r["Richardson_gradient_e4"]==(-r["total"][6]*pow(4,-1,int(p)))%int(p)
    minimal=read("recovery/design_minimum.json")
    assert minimal["status"]=="PASS" and minimal["minimum_global_bridge"]==5
    result["bridge"]["regional_global"]=minimal
    result["bias_certificates"]=nonzero["primes"]
    result["tied_domain"]=tied["domain"]
    return result


def numerical(data):
    compare = read("charts/comparison.json")
    resource = read("charts/dense/resources.json")
    cont = read("charts/numerical/trace_paths.json")
    sample = read("charts/numerical/solve.json")
    rows = read("reference/comparison.json")
    axes = read("directions/comparison.json")
    test = read("test_neighbourhood.json")
    ports = read("directions/port_numeric.json")
    assert all(x["status"]=="PASS" for x in (compare,resource,cont,sample,axes,test,ports))
    result = {}
    for graph in ("bridge","square"):
        c,s,r = compare[graph],sample[graph],rows[graph]
        assert resource[graph]["input_sha256"]==data[graph]["generator_sha256"]
        assert r["upper_triangle_entries"]==data[graph]["designs"]["whole_with_mixed"]["component_count"]
        assert set(c["dense_resource_abs_errors"]) == set(data[graph]["reference_resources"])
        assert len(c["dense_resource_abs_errors"])==8
        result[graph]={
            "max_resource_gram_abs_error":max(c["dense_resource_abs_errors"].values()),
            "max_truncated_bell_norm":resource[graph]["max_discarded_vector_norm"],
            "max_response_gram_abs_error":max(c["dense_response_abs_errors"].values()),
            "max_chart_entropy_error":c["max_entropy_error"],
            "max_ray_constraint_error":cont[graph]["max_residual"],
            "ray_count":cont[graph]["number_of_rays"],"ray_steps":cont[graph]["steps_per_ray"],
            "grid":s["grid"],"random":s["random"],
            "max_sample_constraint_error":max(s["max_absolute_residual_per_constraint"]),
            "sample_minima":{key:m["minimum_axis_over_y_squared"] for key,m in s["measurements"].items()
                              if "minimum_axis_over_y_squared" in m},
            "grid_ranks_site4":s["measurements"]["sum"]["grid_Bloch_rank_counts"],
            "matched_W_minimum":axes[graph]["numerical_original_minimum"],
            "reference":{k:r[k] for k in ("upper_triangle_entries","dense_max","spectral_max","finite_difference_max")}}
    result["square_more"] = {"neighbourhood":test,
                             "whole_rows_max_error":axes["whole_matrix_max_error"],
                             "terminal_max_gram_error":max(axes["port_entries"].values()),
                             "terminal_triple_sample_minimum":ports["minimum_all_axes_per_y2"],
                             "terminal_pair_sample_minimum":ports["minimum_two_per_y2"]}
    result["max_bloch_polar_error"] = axes["polar_max_error"]
    new=read("recovery/dense.json")
    finite=read("finite/check.json")
    stress=read("finite/stress.json")
    tied=read("degenerate/numeric.json")
    balance=read("balance.json")
    assert all(t["status"]=="PASS" for t in [new,finite,stress,tied,balance])
    for g in ("bridge","square"):
        x=new[g]
        assert x["panels"]["sufficient_sha256"]==data[g]["recovery_lists"]["pass_mask_sha256"]
        assert x["contrast_support"]==data[g]["gap_support"]
        assert x["contrast_eigenvalues"][0]>float(Q(data[g]["gap_bound"]))
        assert data[g]["background_multiplicities"]=={k:y["background_multiplicity"] for k,y in tied[g]["rows"].items()}
        result[g].update(all_kappa_max_error=x["max_recovery_error"],
                         gap_matrix_error=x["matrix_errors"]["contrast"],
                         gap_minimum_active=x["contrast_eigenvalues"][0],
                         tied_tests=tied[g]["optimisations"],tied_error=tied[g]["maximum_cost_error"])
        result[g]["gap_pair_error"]=x["matrix_errors"]["contrast_124"]
    taylor=read("finite/taylor.json")
    assert taylor["status"]=="PASS"
    result["reference_taylor"]={g:{k:taylor[g]["reference"][k] for k in ("max_locality_error","max_quadratic_or_cubic_error","quartic_eigenvalues")} for g in ("bridge","square")}
    result["balance"]=balance["checks"]
    result["finite_methods"]=finite["stats"]
    result["finite_totals"]={}
    for k in "AB":
        f=finite[k]
        result["finite_totals"][k]=dict(leading=f["leading"][-1], data=[
            dict(eps=r["eps"], plus_reference=r["plus"][-1], plus_matched=m["plus"][-1],
                 even_reference=r["even"][-1], even_matched=m["even"][-1],
                 even_difference=m["even"][-1]-r["even"][-1])
            for r,m in zip(f["reference"]["spectral"],f["matched"]["spectral"])])
    for key,name in (("recovery_design","recovery/design_dense"),("plane_intersections","recovery/design_intersections"),("physical_split","recovery/dense_split"),
                     ("output_dimension","recovery/channel_dimension"),("bilateral","finite/bilateral")):
        fresh=read(name+".json")
        assert fresh["status"]=="PASS"
        result[key]=fresh
    for g in ("bridge","square"):
        assert tied[g]["singleton_max_error"]<1e-12
        result[g]["singleton_flow_checks"]=tied[g]["singleton_checks"]
    result["optimisation"]={k:{a:stress[k][a] for a in ("starts","converged","accepted","smallest_observed","maximum_resource_error")}
                            for k in ("bridge_sum","square_triple","square_pair","square_six")}
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    mode = "--exact" in sys.argv
    archive = ROOT/"charts"/"dense"/"inputs.zip"
    with ZipFile(archive) as z:
        assert len(z.namelist())==2 and all(n.endswith(".npy") for n in z.namelist())
    values = {"mode":"exact" if mode else "full",
              "versions":{"python":platform.python_version(),"numpy":np.__version__,"sympy":sp.__version__},
              "input_zip_sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),
              "certificates":exact()}
    if not mode:
        import opt_einsum, scipy
        values["versions"]["scipy"]=scipy.__version__
        values["versions"]["opt_einsum"]=opt_einsum.__version__
        values["numerical"]=numerical(values["certificates"])
    values["status"]="PASS"
    name = "report_exact.json" if mode else "report.json"
    (ROOT/name).write_text(json.dumps(values,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("PASS",name)

