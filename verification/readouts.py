"""Reconstruct Supplement S16 from archived or freshly generated physical data.
After verify.py --keep run python -B readouts.py. No dependencies outside Python.
The stored numerical measurements are rounded binary64 values. Fractions here
give exact linear combinations of their stored values, not interval enclosures.
"""
from pathlib import Path
from fractions import Fraction as Q
import json

ROOT = Path(__file__).resolve().parent


def readouts(files):
    # Re-evaluate the leading column at the actual matched displacements, using
    # integer response forms rather than the finite-strength entropy routine.
    chart = json.loads(files["charts/certificate.json"])
    term = json.loads(files["directions/single_source.json"])["terminal"]
    paired = json.loads(files["finite/bilateral.json"])
    def leading(key, s):
        case=paired[key]
        table=chart[case["graph"]]["site4"]
        mats=[table["numerators"]["Dsum"]]
        if key!="bridge":
            assert table["den"]==term["den"]
            mats.append(term["numerators"]["D"])
        z=[Q(x)*Q(t) for x in case["controls"][str(s)]["x"] for t in case["axis"]]
        return sum(Q(int(e),int(table["den"]))*z[i]*z[j] for m in mats for i,row in enumerate(m) for j,e in enumerate(row) if int(e))
    configurations = [("bridge",.0015,7),("A",.00045,9),("B",.00045,9),("A",1.e-6,14)]
    computed=[]
    for key,s,n in configurations:
        entry=paired[key]["bilateral"][str(s)]["0.002"]
        lead=float((leading(key,s)+leading(key,-s))/2)
        computed.append([x*10**n for x in [entry["B"],entry["rich"],lead]])
    # Linear maps of *unscaled* Hessian determinations, in units of 1/eps**2.
    # Order within a triplet is positive displacement, negative, reference.
    triplet = [Q(1,2), Q(1,2), Q(-1)]
    even = [x/2 for x in triplet]*2
    rich = [-x/3 for x in even]+[x*16/3 for x in even]
    assert [len(row) for row in (triplet,even,rich)] == [3,6,12]
    norms = [sum(map(abs,row)) for row in (triplet,even,rich)]
    assert norms == [2,2,Q(34,3)]
    # Exhaustive unit-box vertices verify the deterministic amplification.
    from itertools import product
    for row,norm in zip((triplet,even,rich),norms):
        assert sum(row)==0
        assert max(sum(x*y for x,y in zip(row,c)) for c in product((-1,1),repeat=len(row)))==norm
    checks=extrap=0
    maxerr=0
    for key in ('bridge','A','B'):
        u=paired[key]
        for s,table in u["bilateral"].items():
            def unscaled(h,sign):
                readings=[u["single"][x][h] for x in (s,"-"+s)]+[u["reference"][h]]
                # Scale T back to F at the full or half strength.
                return [Q(t[sign])*Q(h)**2 for t in readings]
            for h,raw in table.items():
                def both(t):
                    return unscaled(t,"plus")+unscaled(t,"minus")
                def check(row,values,name):
                    result=sum(a*b for a,b in zip(row,values,strict=True))/Q(h)**2
                    assert result>0
                    return float(abs(result-Q(raw[name])))
                maxerr=max(maxerr,check(triplet,unscaled(h,"plus"),"signed_delta"),
                           check(triplet,unscaled(h,"minus"),"other_delta"),check(even,both(h),"B"))
                checks+=1
                if "rich" in raw:
                    half=str(float(h)*.5)
                    assert Q(half)*2==Q(h)
                    maxerr=max(maxerr,check(rich,both(h)+both(half),"rich"))
                    extrap+=1
    assert (checks,extrap)==(13,8) and maxerr<1e-16
    return dict(status="PASS", paired=checks, extrapolated=extrap,
                max_abs_recombination_error=maxerr, determinations=[3,6,12],
                raw_error_factors=list(map(str,norms)), configurations=configurations,
                bilateral_table_in_display_units=computed)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    names=("charts/certificate.json","directions/single_source.json","finite/bilateral.json")
    result=readouts({k:(ROOT/k).read_bytes() for k in names})
    data=json.dumps(result,indent=2,allow_nan=False)+"\n"
    (ROOT/"readouts.json").write_bytes(data.encode("utf8"))
    print(data)

