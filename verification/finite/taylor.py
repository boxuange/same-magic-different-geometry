"""Taylor coefficients through fourth order from the physical Choi derivatives.

No finite-strength differences are used for construction. Reuse the frozen
tensor, graph and route builder, then compute the polar expansion, reductions
and three entropy Hessian coefficients explicitly. Compare with check.json
only at the end. No source directions are sampled in the reference checks.
"""
from pathlib import Path
import json
import os
import sys
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "2"
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/"charts"/"dense"))
import numerical_network as net

PAIRS = {"bridge":(("0","35"),("1","35")),
         "square":(("0","5"),("1","5"),("25","a"))}
SIGMA = np.array(([[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]))
KINDS = ("reference","A","B")


def rows(z,graph,u):
    # Keep outputs in the requested order, then the source input,
    # then all traced degrees of freedom. The reference is maximally mixed.
    if graph=="bridge":
        names="012345"
        dims=(8,8,4,4,8,8)
    else:
        names="012ab45"
        dims=(8,8,4,2,2,8,8)
    ids=[names.index(i) for i in u]+[len(names)+1]
    others=[i for i in range(len(names)+3) if i not in ids]
    d=2*int(np.prod([dims[i] for i in ids[:-1]]))
    return z.reshape(dims+(16,2,2)).transpose(ids+others).reshape(d,-1)


def reduced_jet(terms, graph, u):
    # Coefficients without factorials. Coefficient zero checks the background.
    a,b,c,d=[rows(z,graph,u) for z in terms]
    raw=a@a.conj().T/64
    net.require(net.maximum(len(a)*raw-np.eye(len(a)))<1.e-12,"undeformed Choi marginal")
    def herm(t):
        return t+t.conj().T
    data=np.stack((herm(b@a.conj().T),
                   herm(c@a.conj().T)+b@b.conj().T,
                   herm(d@a.conj().T+c@b.conj().T)))/64
    q=len(a)//2
    return data.reshape(3,q,2,q,2)


def coefficients(r):
    # X[j] multiplies eps^(j+1) in the source-free state. Y[j,k] is
    # the corresponding source derivative for k = X,Y,Z.
    return (r[:,:,0,:,0]+r[:,:,1,:,1],np.einsum("tiaJb,kab->tkiJ",r,SIGMA))


def gram(a,b):
    m=(a.reshape(3,-1).conj()@b.reshape(3,-1).T).real
    return (m+m.T)/2


def entropy(x,y):
    # Coefficients of -Tr[(d_t rho) Dlog_rho(d_t rho)] at eps^2, eps^3,
    # eps^4, polarized over the three source components.
    d=x.shape[-1]
    a,b,_=x
    p,q,r=y
    ap=a@p
    second=-d*gram(p,p)
    third=-2*d*gram(p,q)+d**2*gram(ap,p)
    fourth=(-d*(2*gram(p,r)+gram(q,q))
            +d**2*(gram(b@p,p)+2*gram(ap,q))
            -d**3/3*(2*gram(ap,ap)+gram(ap,p@a)))
    return np.stack((second,third,fourth))


def proto(x,y,D,m):
    # Entropy of the total region does not require a change of frame.
    q=len(D)//m
    def trace(z):
        w=D@z@D.conj().T
        return w.reshape(z.shape[:-2]+(m,q,m,q)).trace(axis1=-3,axis2=-1)
    return entropy(x,y)-entropy(trace(x),trace(y))


def matrices(v,tangent,graph,dec,label):
    gram_a=tangent.conj().T@tangent
    net.require(net.maximum(tangent.conj().T@v+v.T@tangent)<1.e-12,"tangency")
    terms=(v,tangent,-.5*(v@gram_a),-.5*(tangent@gram_a))
    result={}
    locality=0.
    for left,right in PAIRS[graph]:
        both=left+right
        sa,sb=len(dec[left]),len(dec[right])
        jt=reduced_jet(terms,graph,both)
        viewed=jt.reshape(3,sa,sb,2,sa,sb,2)
        marg={left:viewed.trace(axis1=2,axis2=5),right:viewed.trace(axis1=1,axis2=4),both:jt}
        h={}
        derivatives={}
        for u,matrix in marg.items():
            x,y=coefficients(matrix)
            net.require(net.maximum(x.trace(axis1=-1,axis2=-2))<1e-11,"state trace")
            net.require(net.maximum(y.trace(axis1=-1,axis2=-2))<1e-11,"source trace")
            derivatives[u]=y[0]
            h[u]=proto(x,y,dec[u],2**len(u.replace("a","")))
        result[both]=h[left]+h[right]-h[both]
        if label=="reference":
            if right=="a":
                pred=np.kron(derivatives[left],np.eye(sb)/sb)
            else:
                pred=np.kron(np.eye(sa)/sa,derivatives[right])
            locality=max(locality,net.maximum(derivatives[both]-pred))
    result["total"]=sum(result.values())
    out={"matrices":{k:w.tolist() for k,w in result.items()}}
    if label=="reference":
        out["max_locality_error"]=locality
        out["max_quadratic_or_cubic_error"]=max(net.maximum(w[:2]) for w in result.values())
        out["quartic_eigenvalues"]={k:np.linalg.eigvalsh(w[2]).tolist() for k,w in result.items()}
        net.require(locality<1e-12 and out["max_quadratic_or_cubic_error"]<1e-12,
                    "reference source support")
    return out


def build(graph):
    t=net.tensor()
    edges=net.EDGES[graph]
    v,ref,corr=net.build(edges,t,net.inputs(graph)[0])
    net.require(corr<1e-12,"physical tangent correction")
    names={u for l,r in PAIRS[graph] for u in (l,r,l+r)}
    dec={u:net.patch(edges,t,u)[0] for u in names if "a" not in u}
    if graph=="square":
        dec["a"]=np.eye(2)
        dec["25a"]=np.kron(dec["25"],dec["a"])
    out={"reference":matrices(v,ref,graph,dec,"reference")}
    if graph=="square":
        axes=json.loads((ROOT/"directions/numerical/axes.json").read_bytes())["square"]["seams"]
        routes=net.RouteDecoder(edges,t)
        decoded=routes.transform(ref)
        del ref
        for label in KINDS[1:]:
            work=np.zeros_like(decoded)
            for c,p in zip(axes[label]["x"],routes.perms):
                if c:
                    work+=c*decoded[p]
            tangent=routes.transform(work,True)
            del work
            out[label]=matrices(v,tangent,graph,dec,label)
            del tangent
    return out


def compare(square):
    # A finite experiment with both signs independently estimates the
    # odd and next even terms. Use the series implementation of check.py.
    finite=json.loads((HERE/"check.json").read_bytes())
    for k in ("A","B"):
        n=np.array(finite[k]["n"])
        for label in ("reference",k):
            case="reference" if label=="reference" else "matched"
            rows=finite[k][case]["series"]
            eps=np.array([r["eps"] for r in rows])
            even=np.array([r["even"] for r in rows])
            odd=np.array([r["odd"] for r in rows])
            mats=square[label]["matrices"]
            vals=np.stack([n@np.array(mats[u])@n for u in ("05","15","25a","total")],axis=1)
            target=np.zeros(4) if label=="reference" else np.array(finite[k]["leading"])
            err2=net.maximum(vals[0]-target)
            # Two even and two odd data sets at h,h/2 isolate the cubic
            # and quartic terms. Richardson extrapolation removes h^2.
            ratio=odd/eps[:,None]
            cum=(even[:-1]-even[1:])/(eps[:-1,None]**2-eps[1:,None]**2)
            cubic=(4*ratio[1]-ratio[0])/3
            quartic=(4*cum[1]-cum[0])/3
            err3=net.maximum(vals[1]-cubic)
            err4=net.maximum(vals[2]-quartic)
            print(k,case,vals[:,-1],err2,err3,err4,flush=True)
            net.require(err2<1.e-13 and err3<1.e-9 and err4<1.e-7,"Taylor coefficients")
            square[label]["axis_"+k]=dict(values=vals.tolist(),cubic_estimate=cubic.tolist(),
                quartic_estimate=quartic.tolist(),comparison_errors=[err2,err3,err4])


if __name__=="__main__":
    report={"coefficients":["epsilon^2","epsilon^3","epsilon^4"],
            "axes":["X","Y","Z"],"square_axis_columns":["D0","D1","Da","total"]}
    for graph in PAIRS:
        report[graph]=build(graph)
        print(graph,report[graph]["reference"]["quartic_eigenvalues"],flush=True)
    compare(report["square"])
    report["status"]="PASS"
    (HERE/"taylor.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")

