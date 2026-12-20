"""Independent finite Choi-state check of the recovery-loss decomposition.
No tensor-network routines, fitted controls, archived Grams or frozen operators.
Nine bits in order R_A, M_A, R_B, M_B, Q_A, Q_B, F_A, F_B, spectator.
A random isometry variation acts on the seven non-reference bits.
"""
from pathlib import Path
from itertools import product
import json
import numpy as np

P=[np.eye(2),np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
bell=np.eye(2).ravel()/np.sqrt(2)
env=np.kron(np.kron(bell,bell).reshape(2,2,2,2).transpose(0,2,1,3).ravel(),[1.,0.])
base=np.kron(np.kron(bell,bell),env).astype(complex)
wires={"A":[1,4],"B":[3,5],"AB":[1,3,4,5]}
ref={"A":[0,1],"B":[2,3],"AB":[0,1,2,3]}
phys=[1,3,4,5,6,7,8]

def arrange(x,j):
    order=j+[i for i in range(9) if i not in j]
    return x.reshape([2]*9).transpose(order).reshape(2**len(j),-1),np.argsort(order)

def act(H,x,j):
    Y,reverse=arrange(x,j)
    return (H@Y).reshape([2]*9).transpose(reverse).ravel()

def double(x,s):
    X,reverse=arrange(x,ref[s])
    Y=arrange(base,ref[s])[0]
    # Baseline Y is a rank-one unit vector in coefficient-matrix form.
    U=Y@Y.conj().T
    Z=X-U@X
    return (Z-(Z@Y.conj().T)@Y).reshape([2]*9).transpose(reverse).ravel()

def kron(letters):
    z=1
    for t in letters:z=np.kron(z,P[t])
    return z

def interactions(s):
    k=len(wires[s])//2
    hs=[kron(t) for t in product(range(4),repeat=2*k) if any(t[:k]) and any(t[k:])]
    cols=np.array([1j*act(H,base,wires[s]) for H in hs])
    assert np.max(np.abs((cols.conj()@cols.T).real-np.eye(len(hs)))) < 1e-13
    return cols,np.array(hs)

def unit(z,U,r):
    return (U*np.exp(1j*z*r))@U.conj().T

def eig(H):
    r,U=np.linalg.eigh(H)
    return U,r

def sample(rng,basis):
    M=rng.normal(size=(128,128))+1j*rng.normal(size=(128,128))
    H=(M+M.conj().T)/np.sqrt(512)
    tangent=1j*act(H,base,phys)
    loss,updates,unitaries={},{},{}
    for s,(cols,hs) in basis.items():
        # Real least squares in an explicitly verified orthonormal frame.
        coeff=-(cols.conj()@double(tangent,s)).real
        updates[s]=coeff@cols
        loss[s]=float(np.linalg.norm(double(tangent+updates[s],s))**2)
        unitaries[s]=eig(np.einsum("a,aij->ij",coeff,hs))
    v=tangent+updates["A"]+updates["B"]
    d=double(v,"AB")
    bonus=float(np.linalg.norm((basis["AB"][0].conj()@d).real)**2)
    # Direct orthogonal tensor projections, independent of loss subtraction.
    p=np.eye(4)-np.outer(bell,bell)
    z=np.einsum("ij,kl,jlt->ikt",p,p,v.reshape(4,4,-1)).reshape(16,-1)
    v110=(z@env.conj())[:,None]*env
    w0=float(np.linalg.norm(v110)**2)
    w1=float(np.linalg.norm(z-v110)**2)
    target=loss["A"]+loss["B"]-loss["AB"]
    error=abs(target-2*w0-w1-bonus)
    assert error<2e-13 and min(target,bonus,w0,w1)>0
    # Evaluate nonlinear isometries and the three recovering paths at finite z.
    ev=eig(H)
    def one(t):
        x=act(unit(t,*ev),base,phys)
        paths={s:act(unit(t,*unitaries[s]),x,wires[s]) for s in wires}
        paths["product"]=act(unit(t,*unitaries["B"]),paths["A"],wires["B"])
        def entropy(y,j):
            X=arrange(y,j)[0]
            vals=np.linalg.svd(X,compute_uv=False)**2
            vals=vals[vals>0]
            return float(-vals@np.log(vals))
        def L(y,s):
            return len(s)*np.log(2)-entropy(y,ref[s][1::2])+entropy(y,ref[s])
        gap=L(paths["A"],"A")+L(paths["B"],"B")-L(paths["AB"],"AB")
        y=paths["product"]
        def mutual(i,j):
            return entropy(y,i)+entropy(y,j)-entropy(y,i+j)
        delta=mutual([0,1],[2,3])-mutual([1],[3])
        prod=L(paths["A"],"A")+L(paths["B"],"B")-L(y,"AB")
        assert delta>=-1e-13
        return np.array([gap,prod]), abs(prod-delta)
    coeffs=[]
    e_MI=0.
    for t in [.008,.004,.002,.001]:
        a,e1=one(t)
        b,e2=one(-t)
        e_MI=max(e_MI,e1,e2)
        coeffs.append((a+b)/(2*t*t))
    # Remove the analytic order-t^2 term before dividing by the log slope.
    slopes=np.diff(coeffs,axis=0)/np.log(4)
    estimates=(4*slopes[-1]-slopes[-2])/3
    finite_err=float(np.max(abs(estimates-[target,2*w0+w1])))
    assert e_MI<1e-12 and finite_err<1e-5
    return dict(loss=loss,gap=target,v110_sq=w0,v111_sq=w1,bonus=bonus,
                projection_error=error,mutual_error=e_MI,log_slopes=slopes.tolist(),
                extrapolated=estimates.tolist(),finite_max_error=finite_err)

def scope_pair():
    """Two perfect matter channels with distinct auxiliary responses.
    The spectator/auxiliary isometry is a 32 by 2 matrix. The matter identity
    is factored out. Verify the Clifford relation and compute the Hessians.
    """
    gate=np.eye(4)[[0,1,3,2]]
    pair=np.kron(np.eye(2),np.kron(gate,gate))
    phi=np.eye(4).ravel()/2
    def encoder(z,t):
        cols=[np.kron(np.eye(2)[i],np.kron(np.eye(4)+(-1)**i*t*z,np.eye(4))@phi)
              for i in range(2)]
        return np.stack(cols,axis=1)/np.sqrt(1+t*t)
    def slopes(A):
        X=(A@P[3]@A.T/2).reshape(2,4,4,2,4,4)
        Q=X.trace(axis1=0,axis2=3).trace(axis1=1,axis2=3)
        t=Q.reshape(2,2,2,2)
        return [float(-len(m)*np.vdot(m,m).real) for m in
                [t.trace(axis1=1,axis2=3),t.trace(axis1=0,axis2=2),Q]]
    rows=[]
    for e in (.05,.10,.2):
        a,b=[encoder(kron(k),e) for k in ((0,3),(3,3))]
        assert np.max(abs(a.T@a-np.eye(2)))<1e-14 and np.max(abs(pair@a-b))<1e-14
        c=np.array([slopes(x) for x in (a,b)])
        scale=e**2/(1+e**2)**2
        assert np.max(abs(c/scale-[[0,-4,-4],[0,0,-4]]))<1e-12
        rows.append(dict(eps=e,source_hessians=c.tolist()))
    return rows

if __name__=="__main__":
    if not __debug__: raise ValueError("Enable assertions")
    seed=710039
    rng=np.random.default_rng(seed)
    basis={s:interactions(s) for s in wires}
    rows=[sample(rng,basis) for _ in range(12)]
    checks={k:max(r[k] for r in rows) for k in ("projection_error","mutual_error","finite_max_error")}
    out=dict(scope_pair=scope_pair(),seed=seed,checks=checks,instances=rows,status="PASS")
    Path(__file__).with_suffix(".json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(checks)

