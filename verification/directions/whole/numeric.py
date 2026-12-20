"""Independent dense physical check for the 13 whole regions.
Run python -B whole/numeric.py.  Use --stored to reuse the physical arrays.
"""
from pathlib import Path
import sys, json
from itertools import product
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/"charts"
sys.path.insert(0,str(BASE/"dense"))
import numerical_network as net
import numpy as np
sys.path.insert(0,str(BASE/"numerical"))
import solve

PLAN={"025":["025","25","05","0","5"],"035":["035","03"],"023":["023"],
      "123":["123","12","1"],"235":["235"],"15":["15"]}
PAULI=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
def source_first(a,dims,u):
    y=net.boundary_rows(a,dims,u)
    return y.transpose(2,0,1,3).reshape(2*len(y),-1)
def dense():
    t=net.tensor()
    edges=net.EDGES["square"]
    h=net.inputs("square")[0]
    v,a,_=net.build(edges,t,h)
    dec=net.RouteDecoder(edges,t)
    dims=list(net.sizes(edges).values())
    D={u:net.patch(edges,t,u)[0] for parts in PLAN.values() for u in parts}
    env={u:source_first(v,dims,u).copy() for u in PLAN}
    for b in env.values():
        assert net.maximum((len(b)/64)*(b@b.T)-np.eye(len(b)))<1e-12
    prepared=dec.transform(a)
    del a,v
    data={u:[] for u in D}
    for j,p in enumerate(dec.perms):
        trial=dec.transform(prepared[p],True)
        for u,parts in PLAN.items():
            d=len(D[u])
            m=source_first(trial,dims,u)@env[u].T
            raw=np.einsum("aij,ikjl->akl",PAULI,m.reshape(2,d,2,d))/64
            raw+=raw.conj().transpose(0,2,1)
            for w in parts:
                reduced=raw if u==w else net.partial(raw,u,w,dims)
                x=D[w]@reduced@D[w].T
                dm=2**len(w)
                dq=len(D[w])//dm
                matter=x.reshape(3,dm,dq,dm,dq).trace(axis1=2,axis2=4)
                data[w].append((x.reshape(3,-1),matter.reshape(3,-1)))
        del trial
        print("whole regions",j+1,flush=True)
    out={}
    for u,parts in data.items():
        X,m=map(np.vstack,zip(*parts))
        out[u]=-len(D[u])*(X@X.conj().T).real+2**len(u)*(m@m.conj().T).real
    np.savez_compressed(HERE/"dense.npz",**out)
    return out


def numerical(C):
    # Assemble the contrasts explicitly, without using the rational proof.
    A=C["0"]+C["5"]-C["05"]
    B=C["1"]+C["5"]-C["15"]
    D=C["123"]-C["023"]+C["1"]-C["0"]
    R=C["035"]-C["5"]-C["03"]+C["0"]-C["1"]-C["12"]+C["25"]+C["023"]-C["235"]
    H=R+1.5*D+100*(A+B)
    assert net.maximum(H[:3,:])<2e-13
    g=solve.resources("square",BASE/"dense")[0]
    F=solve.FREE["square"]
    P=sorted(set(range(13))-set(F))
    G=H.reshape(13,3,13,3)
    rng=np.random.default_rng(711)
    grid=np.array(list(product([-.5,-.25,0.,.25,.5],repeat=4)))
    sphere=rng.normal(size=(512,4))
    sphere/=np.linalg.norm(sphere,axis=1)[:,None]
    sphere[:256]*=rng.random(size=(256,1))**.25
    ratio=np.inf
    resid=0.
    for y in .0009*np.vstack([grid,sphere]):
        if y@y==0:continue
        d=solve.solve(g,F,y)[0]
        x=solve.E0+d
        eig=np.linalg.eigvalsh(solve.bloch(G,x))
        ratio=min(ratio,float(eig[0]/(y@y)))
        resid=max(resid,solve.sup(np.r_[(g@x)@x-g[:,0,0],x.sum()-1]))
    assert ratio>.00178 and resid<1e-12
    # Select the direction invisible to the x2^2 block.
    n=np.linalg.eigh(B[6:9,6:9])[1][:,0]
    X=np.array([1.,0.,0.])
    tests={}
    t=.00005
    def probe(axis,forms,z):
        # Each tested form has the reference in its exact kernel. Evaluate
        # via the displacement to avoid numerical cancellation at tiny t.
        d=solve.solve(g,F,t*z)[0]
        x=solve.E0+d
        Z=np.kron(np.eye(13),axis)
        J=solve.jac(g,x)
        K=np.eye(13)[:,F]
        K[P,:]=-np.linalg.solve(J[:,P],J[:,F])
        m=np.array([Z@f@Z.T for f in forms])
        vals=(m@d)@d/t**2
        dvals=2*(m@d)@K/t
        return vals,dvals,x
    for case,ax,forms,p,q in [
        ("I",n,[A,B,D],[0,0,0,1],[0,1,0,0]),
        ("II",n,[A,R+B],[1,0,0,0],[-1,-2,0,10]),
        ("III",X,[R+D],[1,0,0,0],[0,0,0,1])]:
        p,q=np.array(p,float),np.array(q,float)
        assert probe(ax,forms,p)[0][-1]>0>probe(ax,forms,q)[0][-1]
        for _ in range(52):
            z=(p+q)/2
            vals,_,x=probe(ax,forms,z)
            if vals[-1]>0:p=z
            else:q=z
        assert net.maximum(vals)<1e-11 and net.maximum(x-solve.E0)>1e-7
        tests[case]=dict(axis=ax.tolist(),y=(t*z).tolist(),constraints_per_t2=vals.tolist())
    z=np.array([.455,-.576,-.17,-1.])
    for _ in range(12):
        vals,dvals,x=probe(X,[D+A-B,R+B-A],z)
        if net.maximum(vals)<1e-13:break
        z[:2]-=np.linalg.solve(dvals[:,:2],vals)
    assert net.maximum(vals)<1e-11 and net.maximum(x-solve.E0)>1e-7
    tests["IV"]=dict(axis=X.tolist(),y=(t*z).tolist(),constraints_per_t2=vals.tolist())
    return {"nonzero_samples":len(grid)+len(sphere)-1,"min_H_axis_per_y2":ratio,
            "max_resource_residual":resid,"t":t,"blind_tests":tests}

def run():
    if "--stored" in sys.argv:
        with np.load(HERE/"dense.npz",allow_pickle=False) as d:
            C={key:d[key] for key in d.files}
    else:
        C=dense()
    out=numerical(C)
    exact=json.loads((HERE/"check.json").read_text(encoding="utf8"))
    assert set(C)==set(exact["rows"])
    errors={u:net.maximum(C[u]-np.array(a,float)/float(exact["raw_den"]))
            for u,a in exact["rows_raw"].items()}
    assert max(errors.values())<1e-12
    out.update({"status":"PASS","regional_matrix_errors":errors})
    (HERE/"numeric.json").write_text(json.dumps(out,indent=1)+"\n",encoding="utf8")
    print("Whole-region numerical checks passed",max(errors.values()),out["min_H_axis_per_y2"])

if __name__=="__main__":
    run()
