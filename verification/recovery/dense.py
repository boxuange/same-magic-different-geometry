"""Independent physical reconstruction and recovery-region robustness tests.

Run python -B recovery/dense.py from the verification directory. Read only
Python sources and the two frozen NPY inputs. All floating-point quantities
and the complete lists of passing subsets are computed before invoking the
exact implementation for a cross-check. Thresholds here are diagnostics.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "2"
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"charts"/"dense"))
import resources as physical
from resources import net

F = {"bridge": (2,5,6,12), "square": (1,2,11,12)}
SINGLE = "0 1 4 5".split()
THRESHOLD = 1.e-11


def candidates(edges,t):
    """Numerical enumeration by direct tensor contractions, without peeling."""
    dims=net.sizes(edges)
    good=[]
    rejected=[]
    worst=0.
    for size in range(1,7):
        for vertices in combinations("012345",size):
            u="".join(vertices)
            ncut=sum(len(set(e)&set(u))==1 for e in edges)
            dim=int(np.prod([dims[x] for x in u]))
            if dim != 2**(size+ncut):
                continue
            p=net.contract(edges,[t]*6,u)
            assert p.shape==(dim,dim)
            gram=p.T@p
            err=net.maximum(gram/np.mean(gram.diagonal())-np.eye(dim))
            if err>1.e-10:
                rejected.append(dict(region=u,defect=err))
                continue
            other="".join(x for x in "012345" if x not in u)
            comp,cerr=net.patch(edges,t,other)
            del comp
            worst=max(worst,err,cerr)
            good.append(u)
    return good,rejected,worst


def grams(graph):
    """Cache the 13 raw physical derivatives. Process one patch at a time."""
    t,edges=net.tensor(),net.EDGES[graph]
    regions,rejected,worst=candidates(edges,t)
    assert len(regions)==(24 if graph=="bridge" else 20)
    V,A,corr=net.build(edges,t,net.inputs(graph)[0])
    assert corr < 1.e-12
    route=net.RouteDecoder(edges,t)
    decoded=route.transform(A)
    del A
    full,mats,missing=physical.magic(decoded[p] for p in route.perms)
    data=[route.transform(decoded[p],True) for p in route.perms]
    del decoded
    discrepancy=max(abs(float(np.vdot(x,x).real)/64-full[j,j]) for j,x in enumerate(data))
    assert discrepancy < 1.e-12
    for u in regions:
        r=physical.Regional(edges,t,u,V)
        for j,a in enumerate(data):
            r.append(j,a)
        mat=r.loss(full)
        assert net.maximum(mat-mat.T)<1.e-12
        mats["ci_"+u]=(mat+mat.T)/2
        del r
        print(graph,"dense recovery matrix",u,flush=True)
    assert min(np.linalg.eigvalsh(np.stack(list(mats.values())))[:,0])>-1.e-11
    return regions,mats,dict(discarded_bell_norm=missing,max_norm_discrepancy=discrepancy,
                    max_patch_error=worst,excluded_after_dimension_test=rejected)


def spectral_test(rows,free,subsets):
    """Row-normalised 9 by 9 minors or the rectangular 9 by 13 Jacobians."""
    cols=[i for i in range(13) if i not in free]
    reduced=rows[:,cols]
    reduced=reduced/np.linalg.norm(reduced,axis=1,keepdims=True)
    batch=np.hstack([np.broadcast_to(np.arange(4),(len(subsets),4)),4+subsets])
    s=np.linalg.svd(reduced[batch],compute_uv=False)
    smallest=s[:,-1]
    ranks=np.sum(s>THRESHOLD,axis=1)
    mask=smallest>THRESHOLD
    return mask,dict(deleted=list(free),tested=len(mask),passed=int(mask.sum()),
                     rank_histogram={int(k):int(np.sum(ranks==k)) for k in np.unique(ranks)},
                     largest_subthreshold=float(np.max(s[s<=THRESHOLD])),
                     smallest_superthreshold=float(np.min(s[s>THRESHOLD])),
                     pass_mask_sha256=sha256(mask.astype("uint8").tobytes()).hexdigest(),
                     max_failed_singular=float(max(smallest[~mask],default=0.)),
                     min_passed_singular=float(min(smallest[mask])))


def curves(graph,mats,H):
    """Trace each one-dimensional level set, using an arclength hyperplane.

    Solve directly for the displacement z to avoid subtracting nearly equal
    reference values. The original contraction tube and the strict recovery
    bound are checked at both signs of each prescribed hyperplane displacement.
    """
    base=["total","syndrome","full_nl"]+["ci_"+u for u in physical.REGIONS[graph]]
    J=np.vstack([np.ones(13)]+[2*mats[k][0] for k in base])
    fr=list(F[graph])
    piv=[j for j in range(13) if j not in fr]
    K=np.eye(13)[:,fr]-np.eye(13)[:,piv]@np.linalg.solve(J[:,piv],J[:,fr])
    radius,tube,lower=(.003,.21,.114) if graph=="bridge" else (.0009,1.6,.077)
    results=[]
    for omitted in SINGLE:
        names=base+["ci_"+u for u in SINGLE if u!=omitted]
        G=np.stack([mats[k] for k in names])
        J12=np.vstack([np.ones(13),2*G[:,0,:]])
        unit=np.linalg.svd(J12,full_matrices=True)[2][-1]
        unit*=np.sign(unit[np.argmax(abs(unit))])
        points=[]
        for step in (-1.e-4,-3.e-5,-1.e-5,1.e-5,3.e-5,1.e-4):
            z=step*unit
            for _ in range(10):
                linear=G@z
                residual=np.r_[J12@z+np.r_[0.,linear@z],unit@z-step]
                M=np.vstack([J12[0],J12[1:]+2*linear,unit])
                z=z-np.linalg.solve(M,residual)
            y=z[fr]
            yn=np.linalg.norm(y)
            correction=np.linalg.norm(z-K@y)/yn
            x=z+np.eye(13)[0]
            check=np.r_[x.sum()-1,(G@x)@x-G[:,0,0]]
            # Centre the dense H by removing numerical noise in row/column
            # zero. The raw quadratic evaluation is kept as an extra check.
            ratio=(z@H@z)/yn**2
            raw=(x@H@x)/yn**2
            assert abs(unit@z-step)<1.e-12 and net.maximum(check)<1.e-12
            assert 0.<yn<radius and correction<tube and min(ratio,raw)>lower
            points.append(dict(step=step,x=x.tolist(),free_norm=float(yn),
                               correction_per_free_norm=float(correction),
                               constraint_max=net.maximum(check),
                               R_per_y2=float(ratio),raw_R_per_y2=float(raw)))
        results.append(dict(omitted=omitted,unit_tangent=unit.tolist(),samples=points))
    return results


def additions(g,regions,mats,J):
    """Rank and second-order tests from the dense Jacobian alone."""
    original=physical.REGIONS[g]
    free=list(F[g])
    piv=[j for j in range(13) if j not in free]
    K=np.eye(13)[:,free]-np.eye(13)[:,piv]@np.linalg.solve(J[:,piv],J[:,free])
    base=np.stack([mats[k] for k in ["total","syndrome","full_nl"]+["ci_"+u for u in original]])
    remaining=[u for u in regions if u not in original]
    new={u:2*mats["ci_"+u][0] for u in remaining}
    single={u:float(np.linalg.svd(np.vstack((J,new[u])),compute_uv=False)[-1]) for u in remaining}
    assert min(single.values())>THRESHOLD
    regular=[]
    trials=[]
    for u,v in combinations(remaining,2):
        both=np.vstack((J,new[u],new[v]))
        sv=np.linalg.svd(both,compute_uv=False)
        if sv[-1]>THRESHOLD:
            regular.append([u,v])
            continue
        assert sv[-2]>THRESHOLD
        # Reconstruct the linear dependence independently. The two added
        # rows have the same restriction to K, up to roundoff.
        multipliers=np.linalg.lstsq(J.T,new[u]-new[v],rcond=None)[0]
        error=net.maximum(multipliers@J-new[u]+new[v])
        assert error<1.e-11
        H=mats["ci_"+u]-mats["ci_"+v]-np.einsum("k,kij->ij",multipliers[1:],base)
        A=K.T@H@K
        eig=np.linalg.eigvalsh(A)
        if eig[0]>THRESHOLD:
            assert eig[0]>(.006 if g=="bridge" else .013)
            result=dict(kind="triangle",tangent_eigenvalues=eig.tolist())
        else:
            _,_,vh=np.linalg.svd((new[u]@K)[None,:],full_matrices=True)
            restricted=np.linalg.eigvalsh(vh[1:]@A@vh[1:].T)
            assert restricted[0]<-THRESHOLD and restricted[-1]>THRESHOLD
            assert np.min(abs(restricted))>THRESHOLD
            result=dict(kind="four_cycle",negative=int(np.sum(restricted<0)),
                        restricted_eigenvalues=restricted.tolist())
        trials.append(dict(regions=[u,v],gradient_error=error,**result))
    H124=mats["ci_12"]+mats["ci_4"]-mats["ci_124"]
    active=np.flatnonzero(np.max(abs(H124),axis=1)>1.e-10)
    values=np.linalg.eigvalsh(H124[np.ix_(active,active)])
    assert values[0]>(.007 if g=="bridge" else .014)
    return H124,dict(single_smallest_singular=single,rank_11_pairs=regular,
                     rank_10_pairs=trials,special=dict(support=active.tolist(),
                     contrast_eigenvalues=values.tolist()))


def analyse(g,regions,mats):
    original=physical.REGIONS[g]
    base=np.vstack([np.ones(13)]+[2*mats[k][0] for k in ("total","syndrome","full_nl")])
    rec={u:2*mats["ci_"+u][0] for u in regions}
    rows=np.vstack([base]+list(rec.values()))
    blocks=np.array(list(combinations(range(len(regions)),5)))
    passes,first=spectral_test(rows,F[g],blocks)
    panels={"threshold":THRESHOLD,"chart_minor":first}
    _,detail=spectral_test(rows,(),blocks)
    panels["regular"]=detail
    if g=="square":
        second,detail=spectral_test(rows,(5,6,11,12),blocks)
        panels["response_minor"]=detail
        passes &= second
    panels["sufficient"]=int(passes.sum())
    panels["sufficient_sha256"]=sha256(passes.astype("uint8").tobytes()).hexdigest()
    J=np.vstack([base]+[rec[u] for u in original+SINGLE])
    J0=J[:9]
    s=np.linalg.svd(J,compute_uv=False)
    assert s[-1]>1.e-6
    ranked=[]
    for j in range(5):
        for subset in combinations(SINGLE,j):
            Js=np.vstack([J0]+[rec[u] for u in subset])
            sigma=np.linalg.svd(Js,compute_uv=False)
            assert sigma[-1]>1.e-6
            ranked.append(dict(added=list(subset),rank=len(sigma),minimum_singular=float(sigma[-1])))
    right="35" if g=="bridge" else "5"
    H=sum(mats["ci_"+i]+mats["ci_"+right]-mats["ci_"+i+right] for i in "01")
    active=np.flatnonzero(np.max(np.abs(H),axis=1)>1.e-10)
    eig=np.linalg.eigvalsh(H[np.ix_(active,active)])
    assert eig[0]>(.114 if g=="bridge" else .077)
    print(g,panels,flush=True)
    H124,pairs=additions(g,regions,mats,J0)
    out=dict(regions=regions,nominal=original,panels=panels,singletons=ranked,
             curves=curves(g,mats,H),
             additions=pairs,
             singular_values=s.tolist(),condition_number=float(s[0]/s[-1]),
             contrast_support=active.tolist(),contrast_eigenvalues=eig.tolist())
    return out,H,H124


def run():
    if not __debug__:
        raise RuntimeError("Run without -O or -OO.")
    start=time.perf_counter()
    outputs={}
    archive={}
    for graph in F:
        regions,mats,diagnostics=grams(graph)
        summary,H,H124=analyse(graph,regions,mats)
        outputs[graph]=dict(**diagnostics,**summary)
        archive[graph+"_contrast"]=H
        archive[graph+"_contrast_124"]=H124
        archive.update({graph+"_"+k:a for k,a in mats.items()})
    np.savez_compressed(HERE/"dense.npz",**archive)
    # Import the exact code only after the floating reconstruction is complete.
    from exact import certify
    for g in F:
        cert=certify(g)
        out=outputs[g]
        assert cert["regions"]==out["regions"]
        assert cert["panels"]["regular"]["rank_histogram"]==out["panels"]["regular"]["rank_histogram"]
        assert cert["panels"]["sufficient_sha256"]==out["panels"]["sufficient_sha256"]
        for kind in ("chart_minor","response_minor","regular"):
            if kind in out["panels"]:
                assert cert["panels"][kind]["pass_mask_sha256"]==out["panels"][kind]["pass_mask_sha256"]
        assert cert["contrast"]["support"]==out["contrast_support"]
        s,t=cert["additions"],out["additions"]
        assert s["special"]["support"]==t["special"]["support"]
        assert s["single_rank_10"]==list(t["single_smallest_singular"])
        assert s["rank_11_pairs"]==t["rank_11_pairs"]
        assert len(s["rank_10_pairs"])==len(t["rank_10_pairs"])
        for a,b in zip(s["rank_10_pairs"],t["rank_10_pairs"]):
            assert a["regions"]==b["regions"] and a["kind"]==b["kind"]
            if a["kind"]=="four_cycle":
                assert a["negative"]==b["negative"]
        denominator=int(cert["denominator"])
        errors={}
        for k,raw in cert["gram_numerators"].items():
            ref=np.array([[int(x)/denominator for x in row] for row in raw])
            errors[k]=net.maximum(ref-archive[g+"_"+k])
        out["matrix_errors"]=errors
        out["max_recovery_error"]=max(v for k,v in errors.items() if k.startswith("ci_"))
        out["max_gram_error"]=max(errors.values())
        assert max(errors.values())<1.e-12
        print(g,"largest Gram discrepancy",out["max_gram_error"],flush=True)
    outputs["status"]="PASS"
    (HERE/"dense.json").write_text(json.dumps(outputs,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("PASS recovery/dense.py",round(time.perf_counter()-start,2),"s",flush=True)


if __name__=="__main__":
    run()
