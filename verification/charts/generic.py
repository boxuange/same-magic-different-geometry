"""Exact cross-input examples for the generic local result.

Both graphs are tested on each of the two fixed six-matrix arrays. No
continuation or original chart radius is claimed for permuted inputs.
"""
from zipfile import ZipFile
import json
import sympy as s
from theorem import er, ROOT, Q, e0, CHART, pd, jac, responses, local_paulis

def test(graph,h):
    e,regs,*_=er.SPECS[graph]
    edges=e.split()
    raw,den,_=er.compute(h,edges,regs.split())
    F=CHART[graph][0]
    P=sorted(set(range(13))-set(F))
    J=jac([s.Matrix(m)/den for m in raw.values()],e0)
    determinant=J[:,P].det()
    assert determinant
    C={"pivot_det":str(determinant),"G_nl":pd(s.Matrix(raw["full_nl"])/den)}
    full=er.circuit(edges,"235",True)+sum((er.circuit(edges,v,True) for v in "014"),[])
    amps,d=er.build_amplitudes(h,full)
    assert d*d==den
    D4,_=responses(graph,4,h,edges,full,amps,den)
    if graph=="bridge":
        K=s.eye(13)[:,F]-s.eye(13)[:,P]*J[:,P].inv()*J[:,F]
        for i,I in [("0",[5,6,11,12]),("1",[1,2,9,10])]:
            keep=[3*j+t for j in I for t in range(3)]
            assert not any(D4[i][:,sorted(set(range(39))-set(keep))])
            C["B"+i]=pd(D4[i][keep,keep])
            det=K[I,:].det()
            assert det
            C["projection_det_"+i]=str(det)
    else:
        D5,_=responses(graph,5,h,edges,full,amps,den)
        for site,D in [(4,D4),(5,D5)]:
            rows=local_paulis(h,site)
            T=s.Matrix([rows[(0,p) if site==4 else (p,0)] for p in (1,3,2)])
            assert T.det()
            C["det_T"+str(site)]=str(T.det())
            A=T[1:,:].T*T[1:,:]
            B=T[:2,:].T*T[:2,:]
            for i,j in [("0",11),("1",1)]:
                M=s.zeros(39)
                M[3*j:3*j+6,3*j:3*j+6]=s.diag(A,B)
                assert D[i]==M
        for j in (1,2):
            ix=slice(3*j,3*j+3)
            M=D4["1"][ix,ix]+D5["1"][ix,ix]
            C["combined_"+str(j)]=pd(M)
            assert D4["1"][3*j+2,3*j+2]>0
            C["Z_"+str(j)]=str(D4["1"][3*j+2,3*j+2])
    return C

if __name__=="__main__":
    result={}
    with ZipFile(er.ARCHIVE) as z:
        for source in er.SPECS:
            h=er.readH(source,z)
            result[source]={}
            for graph in er.SPECS:
                cert=test(graph,h)
                print("H from",source,"graph",graph,"pivot det",float(Q(cert["pivot_det"])),flush=True)
                result[source][graph]=cert
    (ROOT/"generic.json").write_text(json.dumps(result,indent=1)+"\n",encoding="utf8")
    print("PASS. Both physical input arrays work on both topologies for the local qualitative result.")
