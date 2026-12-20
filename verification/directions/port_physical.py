"""Physical 16-qubit calculation of the new square single-terminal test.
The tensor contraction and original data are shared with the base package.
All target responses here are calculated from physical partial traces.
"""
from pathlib import Path
import json,sys
from itertools import product
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"charts"/"dense"))
import numerical_network as net
import numpy as np
sys.path.insert(0,str(ROOT/"numerical"))
import axes

def as_rows(op):
    # 0:3 at vertex 0, 3:6 at 1, 6:8 at 2, 8:10 at 3, 10:13 at 4, 13:16 at 5.
    # Group outputs as 25, first leg of 3, rest. Input qubit 4 first.
    keep=[6,7,13,14,15,8]
    order=[16+4]+keep+[i for i in range(22) if i not in keep+[20]]
    return op.reshape([2]*22).transpose(order).reshape(128,-1)

def component(x,dm):
    d=x.shape[1]
    m=x.reshape(3,dm,d//dm,dm,d//dm).trace(axis1=2,axis2=4)
    return x.reshape(3,-1),m.reshape(3,-1)

def direct():
    g="square"
    h,_=net.inputs(g)
    edges=net.EDGES[g]
    t=net.tensor()
    v,a,_=net.build(edges,t,h)
    decoder=net.RouteDecoder(edges,t)
    D=net.patch(edges,t,"25")[0]
    Dall=np.kron(D,np.eye(2))
    inp=as_rows(v)
    err=net.maximum(2*(inp@inp.T)-np.eye(128))
    assert err<1e-12
    decoded=decoder.transform(a)
    del v,a
    store={k:[] for k in ("25","a","25a")}
    for p in decoder.perms:
        trial=decoder.transform(decoded[p],True)
        w=(as_rows(trial)@inp.T/64).reshape(2,64,2,64)
        del trial
        raw=np.stack((w[0,:,1,:]+w[1,:,0,:],1j*(w[1,:,0,:]-w[0,:,1,:]),w[0,:,0,:]-w[1,:,1,:]))
        raw+=raw.conj().transpose(0,2,1)
        t2=raw.reshape(3,32,2,32,2)
        store["25"].append(component(D@t2.trace(axis1=2,axis2=4)@D.T,4))
        store["a"].append(component(t2.trace(axis1=1,axis2=3),1))
        store["25a"].append(component(Dall@raw@Dall.T,4))
    matrices={}
    for s,parts in store.items():
        X,M=map(np.vstack,zip(*parts))
        assert net.maximum(M)<1e-12
        matrices[s]=-int(np.sqrt(X.shape[1]))*(X@X.conj().T).real+int(np.sqrt(M.shape[1]))*(M@M.conj().T).real
    matrices["D"]=matrices["25"]+matrices["a"]-matrices["25a"]
    print("terminal baseline",err,"reference",net.maximum(matrices["D"][:3,:3]),flush=True)
    np.savez_compressed(ROOT/"port.npz",**matrices)
    return matrices

def check(m):
    base,g=axes.data("square")
    A,B,kZ,kX,_=axes.blocks(base["sum"])
    S=base["sum"]+m["D"]
    two=base["0"]+m["D"]
    grid=list(product([-.5,-.25,0.,.25,.5],repeat=4))
    rng=np.random.default_rng(401256)
    vec=rng.standard_normal((1024,4))
    vec/=np.linalg.norm(vec,axis=1)[:,None]
    vec[512:]*=rng.random((512,1))**.25
    rate=100.
    rate2=100.
    maxerr=0.
    ranks=np.zeros(4,int)
    ranks2=np.zeros(4,int)
    for i,u in enumerate(np.vstack([grid,vec])):
        y=.0009*u
        x,err=axes.local("square",g,y)
        maxerr=max(maxerr,err)
        H=axes.bloch(S,x)
        eig=np.linalg.eigvalsh(H)
        eig2=np.linalg.eigvalsh(axes.bloch(two,x))
        if i<len(grid):
            ranks[int(sum(eig>1e-13))]+=1
            ranks2[int(sum(eig2>1e-13))]+=1
        if y@y:
            rate=min(rate,float(eig[0]/(y@y)))
            rate2=min(rate2,float(eig2[0]/(y@y)))
    assert list(ranks)==list(ranks2)==[1,0,0,624] and rate>.00049 and rate2>.0000097
    tests=[]
    for n,mask in [(kZ,[0,2]),(kX,[1,3])]:
        for direction in [[1,-1],[1,1],[1,0],[0,1]]:
            y=np.zeros(4)
            y[mask]=np.array(direction)*.00045
            x,err=axes.local("square",g,y)
            h=axes.bloch(base["sum"],x)
            gap=axes.bloch(m["D"],x)
            vals=np.linalg.eigvalsh(h+gap)
            assert abs(n@h@n)<1e-14 and n@gap@n>0 and vals[0]>.000094*(y@y)
            tests.append({"axis":n.tolist(),"y":y.tolist(),"x":x.tolist(),
                          "old":float(n@h@n),"D25a":float(n@gap@n),"new_eig":vals.tolist()})
    print("new test",len(grid)+len(vec),"samples",rate,ranks,maxerr)
    out=dict(status="PASS",minimum_all_axes_per_y2=rate,max_residual=maxerr,
             minimum_two_per_y2=rate2,grid_ranks_two=ranks2.tolist(),
             grid_ranks=ranks.tolist(),random_count=len(vec),blind_tests=tests)
    (ROOT/"port_numeric.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    if "--stored" in sys.argv:
        with np.load(ROOT/"port.npz",allow_pickle=False) as archive:check(dict(archive))
    else:check(direct())
