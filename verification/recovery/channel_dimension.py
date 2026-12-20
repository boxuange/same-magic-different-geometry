"""Output-dimension example and a tangent check for the all-channel result.
No manuscript code or numerical inputs needed.
"""
import json
from pathlib import Path
import numpy as np

def entropy(a,axes):
    order=list(axes)+[j for j in range(a.ndim) if j not in axes]
    c=np.transpose(a,order).reshape(int(np.prod([a.shape[j] for j in axes])),-1)
    p=np.linalg.svd(c,compute_uv=False)**2
    p=p[p>0]
    return -np.dot(p,np.log(p))

def example():
    Z=np.diag([1.,-1.])
    phi=np.eye(2)/np.sqrt(2)
    x=np.einsum("rm,qf->rmqf",phi,phi)
    v=np.einsum("ma,qb,rabf->rmqf",Z,Z,x)
    assert abs(np.vdot(v,v)-1)<1.e-12
    out=[]
    for e in (0.1,0.03,0.01,0.003,0.001):
        psi=(x+e*v)/np.sqrt(1+e**2)
        assert np.allclose(np.einsum("rmqf,smqf->rs",psi,psi.conj()),np.eye(2)/2)
        def loss(keep):
            return np.log(2)-entropy(psi,keep)+entropy(psi,[0]+keep)
        a,b=loss([1]),loss([1,2])
        h=lambda p:-p*np.log(p)-(1-p)*np.log1p(-p)
        assert abs(a-h(e**2/(1+e**2)))<1.e-13
        assert abs(b-(np.log(2)-h(.5+e/(1+e**2))))<1.e-13
        out.append(dict(e=e,unoptimised_trace=a,identity_mq=b,larger_output_scaled=b/e**2))
    return out

def tangent(m,q,rng):
    # Create a Choi tangent from an isometry. Apply arbitrary Stinespring
    # generators on a fixed output M with E of dimension m**2 q.
    f=q+1
    psi=np.zeros((m,m,q,f),complex)
    psi[:,:,:,:q]=np.einsum('rm,qf->rmqf',np.eye(m),np.eye(q))/np.sqrt(m*q)
    def hermitian(d):
        z=(rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)))/np.sqrt(4*d)
        return z+z.conj().T
    v=1j*(psi.reshape(m,-1)@hermitian(m*q*f).T).reshape(psi.shape)
    def solve(e):
        a=np.zeros((m,m,e,f),complex)
        b=np.zeros_like(a)
        a[:,:,:q]=psi;b[:,:,:q]=v
        def project(w):
            X=w.reshape(m*m,e*f)
            Z=a.reshape(m*m,e*f)
            return ((np.eye(m*m)-Z@Z.conj().T)@X@(np.eye(e*f)-Z.conj().T@Z)).ravel()
        def vec(w):
            z=project(w)
            return np.r_[z.real,z.imag]
        columns=[]
        for j in range(m*e):
            for k in range(j+1):
                if j%e>=q and k%e>=q: continue
                for phase in ([1.] if k==j else [1.,1j]):
                    H=np.zeros((m*e,m*e),complex)
                    H[j,k]=phase
                    H[k,j]=np.conjugate(phase)
                    columns.append(vec(1j*(a.reshape(m,m*e,f).transpose(0,2,1)@H.T).transpose(0,2,1)))
        J=np.asarray(columns).T
        J[:,np.linalg.norm(J,axis=0)<1.e-13]=0
        y=vec(b)
        c,_,rank,_=np.linalg.lstsq(J,y,rcond=1.e-11)
        assert rank==(m*m-1)*(q*q-1+2*q*(e-q))
        return float(np.linalg.norm(y-J@c)**2),int(rank)
    original=solve(q)
    expanded=solve(m*m*q)
    assert abs(original[0]-expanded[0])<1.e-12
    return dict(m=m,q=q,unitary_coefficient_rank=original,
                stinespring_coefficient_rank=expanded,absolute_difference=abs(original[0]-expanded[0]))
if __name__=='__main__':
    if not __debug__: raise RuntimeError("Enable assertions")
    rng=np.random.default_rng(87341)
    result=dict(seed=87341,changing_dimension=example(),
                fixed_output=[tangent(m,q,rng) for m,q in [(2,1),(2,2),(2,3),(3,2)]])
    result["status"]="PASS"
    print("PASS channel tangent and output-dimension checks")
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')

