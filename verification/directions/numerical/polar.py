"""Numerical finite polar/entropy tests with non-Z sources at site 4.

Run after axes.py. The finite-density construction does not use a tangent
response, erasure identity or Gram. Targets are retrieved afterwards.
"""
from direct import HERE,net,np,json,PART,PAULI,source_rows
import axes
import finite_entropy as fe

STEPS=(.002,.001,.0005)
H=.5

def regional_states(v,graph,dims,include_nested):
    # Form all four blocks of a finite encoding by explicit partial trace.
    right=PART[graph]
    groups={"0"+right:["0"+right,"0",right],"1"+right:["1"+right,"1"]}
    if include_nested:
        large="235" if graph=="bridge" else "25"
        groups[large]=[large]
    out={}
    for both,keys in groups.items():
        vals=source_rows(v,dims,both)
        d=vals.shape[0]//2
        gram=(vals@vals.conj().T/64).reshape(2,d,2,d)
        out[both]=gram
        for u in keys[1:]:
            l=dims[int(both[0])]
            q=d//l
            r=gram.reshape(2,l,q,2,l,q)
            out[u]=r.trace(axis1=2,axis2=5) if u==both[0] else r.trace(axis1=1,axis2=4)
    return out

def hessian(r,x):
    # The affine dependence on source strength t gives S''=-tr[X Dlog_r(X)].
    # Use log1p to avoid cancellation, including the exact diagonal limit.
    eig,vec=np.linalg.eigh((r+r.conj().T)/2)
    net.require(eig[0]>0,"rank")
    m=vec.conj().T@x@vec
    diff=eig[:,None]-eig[None,:]
    kernel=np.broadcast_to(1/eig[None,:],diff.shape).copy()
    np.divide(np.log1p(diff/eig[None,:]),diff,out=kernel,where=diff!=0)
    return -float(np.sum(kernel*np.abs(m)**2))

def curvature(blocks,n,dec,stats):
    # Diagonalize the actual n.sigma inserted on the logical input. Each
    # normalized source eigenstate appears with probability (1+-t)/2.
    sig=n@PAULI.reshape(3,-1)
    vals,spinors=np.linalg.eigh(sig.reshape(2,2))
    net.require(net.maximum(vals-[-1.,1.])<1e-12,"source normalization")
    out={}
    for u,m in blocks.items():
        D=dec[u]
        minus,plus=[D@np.einsum("a,aibj,b->ij",w,m,w.conj())@D.T for w in spinors.T]
        r=minus+plus
        x=plus-minus
        dm=2**len(u)
        dq=len(D)//dm
        def matter(y):
            return y.reshape(dm,dq,dm,dq).trace(axis1=1,axis2=3)
        curv=hessian(r,x)-hessian(matter(r),matter(x))
        def P(t):
            return fe.proto_offset(r+t*x,u,stats)
        p0=P(0.)
        def step(h):
            return (P(h)+P(-h)-2*p0)/h**2
        stencil=(4*step(H/2)-step(H))/3
        out[u]=np.array([curv,stencil])
    return out

def run(graph,report):
    t=net.tensor()
    edges=net.EDGES[graph]
    h=net.inputs(graph)[0]
    v,a,_=net.build(edges,t,h)
    dims=list(net.sizes(edges).values())
    route=net.RouteDecoder(edges,t)
    decoded=route.transform(a)
    del a
    right=PART[graph]
    large="235" if graph=="bridge" else "25"
    dec={u:net.patch(edges,t,u)[0] for u in [large,right,"0","1","0"+right,"1"+right]}
    nominal=report["nominal"]
    ax={"W":np.array(nominal["W"]["minimizer"])}
    if graph=="square":
        ax["sum"]=np.array(nominal["sum"]["minimizer"])
    cases=[("prior",np.array(nominal["x"]),ax)]
    if graph=="square":
        R=np.array(report["seams"]["R"])
        for kind in ("A","B"):
            case=report["seams"][kind]
            k=np.array(case["kernel"])
            q=np.array(case["angular_tangent"])
            cases.append((kind,np.array(case["x"]),{"null":k,"rotated":R@k,"RY":axes.RY@k,
                        "tilted":np.cos(.4)*k+np.sin(.4)*q}))
    results={}
    for kind,x,probes in cases:
        err={"trace_error":0.,"hermiticity_error":0.,"min_d_times_eigenvalue":1.,
             "polar_error":0.}
        work=np.zeros_like(decoded)
        for c,p in zip(x,route.perms):
            work+=c*decoded[p]
        tangent=route.transform(work,True)
        del work
        items={label:{"n":axis.tolist(),"steps":[]} for label,axis in probes.items()}
        for eps in STEPS:
            even={label:{} for label in probes}
            for sign in (-1,1):
                z,test=fe.polar(v,tangent,sign*eps)
                err["polar_error"]=max(err["polar_error"],test)
                blocks=regional_states(z,graph,dims,kind=="prior")
                del z
                for label,axis in probes.items():
                    val=curvature(blocks,axis,dec,err)
                    d={i:val[i]+val[right]-val[i+right] for i in "01"}
                    d["sum"]=d["0"]+d["1"]
                    if kind=="prior":d["W"]=val[right]-val[large]
                    for k,row in d.items():
                        even[label][k]=even[label].get(k,0.)+row/(2*eps**2)
            for label,item in items.items():
                item["steps"].append({k:row.tolist() for k,row in even[label].items()})
        del tangent
        # Targets are used for comparison after the nonlinear experiment.
        mats,_=axes.data(graph)
        for label,item in items.items():
            n=probes[label]
            first,mid,last=item["steps"]
            summary={}
            for k in last:
                target=float(n@axes.bloch(mats[k],x)@n)
                ext=(4*np.array(last[k])-np.array(mid[k]))/3
                estimates=np.array([first[k],mid[k],last[k]])
                error=np.abs(ext-target)
                summary[k]={"target":target,"extrapolated":ext.tolist(),
                            "error":error.tolist(),"stencil_vs_hessian":float(net.maximum(estimates[:,0]-estimates[:,1]))}
                net.require(error[0]<5e-11 and error[1]<1e-10,"entropy extrapolation")
            item["comparisons"]=summary
            key="W" if label=="W" else "sum"
            print(graph,kind,label,summary[key],flush=True)
        net.require(max(err[k] for k in ["trace_error","hermiticity_error","polar_error"])<1e-10,"density")
        results[kind]={"x":x.tolist(),"checks":err,"probes":items}
    return results

if __name__=="__main__":
    prior=json.loads((HERE/"axes.json").read_text(encoding="utf8"))
    out={"scope":"Numerical single-site source, actual finite encoding and entropy.",
         "columns":["Frechet Hessian","five-point source stencil"],"absolute_epsilon":STEPS,
         "source_steps":[H,H/2],"normalization":"even in epsilon, divided by epsilon^2, natural logs",
         "extrapolation":"(4*last-penultimate)/3"}
    for graph in PART:
        out[graph]=run(graph,prior[graph])
    out["status"]="PASS"
    (HERE/"polar.json").write_text(json.dumps(out,allow_nan=False,indent=2)+"\n",encoding="utf8")
