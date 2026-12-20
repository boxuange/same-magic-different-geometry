"""Direct physical connected-density calculation for a logical source at vertex 4.
Run with python -B direct.py. This script writes only to this directory.
The parent package supplies the dense tensor contraction and original arrays.
"""
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/"charts"
sys.path.insert(0,str(BASE/"dense"))
import numerical_network as net
import numpy as np

PAULI=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
TRIAD=np.array([[1,2,2],[2,1,-2],[2,-2,1]],float)/3
net.require(net.maximum(TRIAD@TRIAD.T-np.eye(3))<1e-14,"bad triad")
SIGMA=np.einsum("ra,akl->rkl",TRIAD,PAULI)
PART={"bridge":"35","square":"5"}

def partial_matter(y,dm1,dm2,d1,d2):
    q1,q2=d1//dm1,d2//dm2
    z=y.reshape(-1,dm1,q1,dm2,q2,dm1,q1,dm2,q2)
    return z.trace(axis1=4,axis2=8).trace(axis1=2,axis2=5).reshape(-1,dm1*dm2,dm1*dm2)

def source_rows(a,dims,union):
    # Zoom in on site 4 by moving its bit first. No source-selection formula.
    d=int(np.prod([dims[int(v)] for v in union]))
    return net.boundary_rows(a,dims,union).transpose(2,0,1,3).reshape(2*d,-1)

def remove_marginals(y,dl,dr):
    # Correlation component of a traceless matrix in product-frame order.
    a=y.reshape(-1,dl,dr,dl,dr)
    l=a.trace(axis1=2,axis2=4)
    r=a.trace(axis1=1,axis2=3)
    return y-np.kron(l,np.eye(dr)/dr)-np.kron(np.eye(dl)/dl,r)

def build(graph):
    t=net.tensor()
    edges=net.EDGES[graph]
    h,_=net.inputs(graph)
    v,a,stiefel=net.build(edges,t,h)
    dims=list(net.sizes(edges).values())
    decode=net.RouteDecoder(edges,t)
    decoded=decode.transform(a)
    del a
    right=PART[graph]
    env={}
    work={}
    trace=baseline=0.
    for left in "01":
        union=left+right
        cols=source_rows(v,dims,union)
        baseline=max(baseline,net.maximum((len(cols)/64)*(cols@cols.T)-np.eye(len(cols))))
        D1=net.patch(edges,t,left)[0]
        D2=net.patch(edges,t,right)[0]
        env[left]=(np.ascontiguousarray(cols.T),np.kron(D1,D2),len(D1),len(D2))
        work[left]=[]
    del v
    for p in decode.perms:
        a=decode.transform(decoded[p],True)
        for left in "01":
            vT,D,dl,dr=env[left]
            d=dl*dr
            cross=source_rows(a,dims,left+right)@vT
            raw=np.einsum("rkl,kilj->rij",SIGMA,cross.reshape(2,d,2,d))/64
            raw+=raw.conj().transpose(0,2,1)
            y=D@raw@D.T
            trace=max(trace,net.maximum(y.trace(axis1=1,axis2=2)))
            # The union decoder here is the direct product of the two decoders.
            # Orthogonality of the two discarded marginal subspaces turns the
            # three-term entropy defect into a difference of squared norms.
            z=remove_marginals(y,dl,dr)
            w=partial_matter(z,2,2**len(right),dl,dr)
            work[left].append((TRIAD.T@z.reshape(3,-1),TRIAD.T@w.reshape(3,-1)))
        del a
    out={}
    stats=dict(input_sha256=net.DIGEST[graph],baseline=float(baseline),stiefel=stiefel,trace=trace)
    for left in "01":
        _,D,dl,dr=env[left]
        z,w=[np.vstack(p) for p in zip(*work[left])]
        stats["max_matter_"+left]=net.maximum(w)
        m=dl*dr*(z@z.conj().T).real-2**(1+len(right))*(w@w.conj().T).real
        out[left]=(m+m.T)*.5
    out["sum"]=out["0"]+out["1"]
    out["W"]=out["sum"] if graph=="bridge" else out["1"]
    stats["reference_max"]=net.maximum(out["sum"][:3,:3])
    if (BASE/"dense"/"numerical_network.npz").is_file():
        with np.load(BASE/"dense"/"numerical_network.npz",allow_pickle=False) as store:
            old="35 235" if graph=="bridge" else "5 25"
            small,big=old.split()
            stats["reference_dense_nested_39x39"]=net.maximum(
                out["W"]-(store[graph+"_C"+small]-store[graph+"_C"+big]))
            for i in "01":
                direct=store[graph+"_C"+i]+store[graph+"_C"+right]-store[graph+"_C"+i+right]
                stats["reference_dense_D"+i]=net.maximum(out[i]-direct)
    net.require(max(v for k,v in stats.items() if k!="input_sha256")<1e-11,"dense check")
    return out,stats

def main():
    data={}
    report={"basis_for_source":TRIAD.tolist(),"order":"13 routes x XYZ", "site":4}
    for g in PART:
        grams,report[g]=build(g)
        print(g,report[g],flush=True)
        data.update({g+"_"+key:m for key,m in grams.items()})
    np.savez_compressed(HERE/"direct.npz",**data)
    report["status"]="PASS"
    (HERE/"direct.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":main()
