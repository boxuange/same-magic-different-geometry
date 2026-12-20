"""Direct finite polar test of the square union 25 and p30, site-4 source.
Physical order at p30 is the first of the two open legs of vertex 3.
Inputs to the two experiments are the independently determined seam controls
and minimizing directions in axes.json. No regional response matrix is read.
"""
from direct import HERE,net,np,json
from polar import curvature,fe,STEPS

def rows(v):
    # Legs: 0,1,2,3a,3b,4,5,logical0123,logical4,logical5.
    return v.reshape(8,8,4,2,2,8,8,16,2,2).transpose(8,2,6,3,0,1,4,5,7,9).reshape(128,-1)

def states(v):
    y=rows(v)
    g=(y@y.conj().T/64).reshape(2,64,2,64)
    # In curvature(), len(key) counts matter qubits. Both '25' and 'U2'
    # have two matter qubits. The single port has no matter and uses ''.
    mat=g.reshape(2,32,2,2,32,2)
    return {"U2":g,"25":mat.trace(axis1=2,axis2=5),"":mat.trace(axis1=1,axis2=4)}

def run():
    graph="square"
    t=net.tensor()
    edges=net.EDGES[graph]
    h=net.inputs(graph)[0]
    v,a,_=net.build(edges,t,h)
    route=net.RouteDecoder(edges,t)
    decoded=route.transform(a)
    del a
    d=net.patch(edges,t,"25")[0]
    dec={"25":d,"":np.eye(2),"U2":np.kron(d,np.eye(2))}
    start=states(v)
    baseline={key:net.maximum(2*len(dec[key])*block.reshape(2*len(dec[key]),-1)-np.eye(2*len(dec[key])))
              for key,block in start.items()}
    net.require(max(baseline.values())<1e-12,"baseline source")
    seams=json.loads((HERE/"axes.json").read_text(encoding="utf8"))["square"]["seams"]
    out={"baseline_error":baseline,"absolute_epsilon":STEPS,
         "columns":["Frechet Hessian","five-point stencil"],"union":"vertex2,vertex5,first external port of vertex3",
         "source":"logical site 4","normalization":"even curvature per epsilon squared in nats"}
    for kind in ("A","B"):
        case=seams[kind]
        x=np.array(case["x"])
        n=np.array(case["kernel"])
        err={"trace_error":0.,"hermiticity_error":0.,"min_d_times_eigenvalue":1.,
             "polar_error":0.}
        work=np.zeros_like(decoded)
        for c,p in zip(x,route.perms):
            work+=c*decoded[p]
        tangent=route.transform(work,True)
        del work
        steps=[]
        for eps in STEPS:
            even=np.zeros(2)
            for sign in (-1,1):
                z,test=fe.polar(v,tangent,sign*eps)
                err["polar_error"]=max(err["polar_error"],test)
                C=curvature(states(z),n,dec,err)
                del z
                even+=(C["25"]+C[""]-C["U2"])/(2*eps**2)
            steps.append(even)
        del tangent
        ext=(4*steps[-1]-steps[-2])/3
        net.require(max(err[k] for k in ["trace_error","hermiticity_error","polar_error"])<1e-10,"density")
        net.require(min(ext)>1e-9 and abs(ext[0]-ext[1])<1e-10,"single-port extrapolation")
        out[kind]=dict(x=x.tolist(),n=n.tolist(),checks=err,steps=np.array(steps).tolist(),
                       extrapolated=ext.tolist())
        print(kind,"steps",steps,"extrapolation",ext.tolist(),flush=True)
    out["status"]="PASS"
    return out

if __name__=="__main__":
    (HERE/"port.json").write_text(json.dumps(run(),indent=2,allow_nan=False)+"\n",encoding="utf8")
