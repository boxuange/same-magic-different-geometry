"""Independent numerical check of global identification on the bridge.

All sets of four regional losses are tested from the dense physical Grams.
Regular sets use a transverse Newton solve, with a nonzero tangent displacement
held fixed. Rank-deficient sets use one ellipse and, when needed, a scalar
bracket on the rest of that ellipse. The five-loss check instead uses a
rational parametrisation of the first ellipse to enumerate candidate roots.
Only the concluding comparison reads the exact design certificate.
"""
from pathlib import Path
from itertools import combinations
from collections import Counter
from fractions import Fraction
import json,os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from scipy.optimize import brentq

HERE=Path(__file__).resolve().parent
E=np.eye(13)[0]
U=np.eye(13)[:,[7,8]]-E[:,None]
TOL=1e-10


def restricted(A):
    return U.T@A@U,U.T@A@E


def residual(A,x):
    linear=np.abs(np.sum(x,axis=1)-1)
    costs=np.einsum('bi,bkij,bj->bk',x,A,x)-A[:,:,0,0]
    return np.maximum(linear,np.max(abs(costs),axis=1))


def transverse(A,V):
    # V contains the first five right singular vectors of the Jacobian,
    # plus eight orthonormal tangent rows. Correction lies in its row space.
    normal=V[:,:5,:]
    x=E+1e-4*V[:,5,:]
    for j in range(5):
        right=np.einsum('bkij,bj->bki',A,x)
        f=np.einsum('bki,bi->bk',right,x)-A[:,:,0,0]
        r=np.column_stack((x.sum(axis=1)-1,f))
        if np.max(abs(r))<1e-14:break
        J=np.concatenate([np.ones((len(x),1,13)),2*right],axis=1)
        D=J@normal.transpose(0,2,1)
        adjust=np.linalg.solve(D,r[:,:,None])[:,:,0]
        x-=np.einsum('bi,bij->bj',adjust,normal)
    err=abs(np.einsum('bi,bi->b',x-E,V[:,5,:])-1e-4)
    assert err.max()<1e-13
    return x


def directions(M):
    B,b=restricted(M)
    a,Q=np.linalg.eigh(B)
    assert a.min()>0 and np.linalg.norm(b)>1e-6
    L=(Q/np.sqrt(a))@Q.T
    v=L@b
    # The first ellipse is parameterised by
    # w = u sin(theta)+v0(1-cos(theta)), starting at zero.
    return L@np.array([-v[1],v[0]]),-L@v


def closed_curve(A):
    distinct=[]
    for M in A:
        B,b=restricted(M)
        if max(np.linalg.norm(B),np.linalg.norm(b))<TOL:continue
        if any(np.linalg.norm(B-C)+np.linalg.norm(b-c)<TOL for _,C,c in distinct):
            continue
        distinct.append((M,B,b))
    assert 1<=len(distinct)<=2
    M,_,b=distinct[0]
    u,w=directions(M)
    def xy(t):return u*np.sin(t)+2*w*np.sin(t/2)**2
    if len(distinct)==1:
        return E+U@xy(np.pi),1
    _,C,c=distinct[1]
    assert abs(np.linalg.det(np.stack((b,c))))>1.9e-4
    def gap(t):
        y=xy(t)
        return (y@C+2*c)@y
    left=1e-6
    right=2*np.pi-left
    assert gap(left)*gap(right)<0
    theta=brentq(gap,left,right,xtol=1e-14)
    return E+U@xy(theta),2


def find_witnesses(R):
    names=list(R)
    G=np.stack(list(R.values()))
    labels=np.array(list(combinations(range(len(R)),4)))
    stats=Counter()
    by_type={}
    cases=[]
    for start in range(0,len(labels),384):
        group=labels[start:start+384]
        A=G[group]
        J=np.concatenate([np.ones((len(A),1,13)),2*A[:,:,0,:]],axis=1)
        J/=np.linalg.norm(J,axis=2)[:,:,None]
        _,s,V=np.linalg.svd(J,full_matrices=True)
        rank=np.sum(s>TOL,axis=1)
        assert np.all(rank>=4)
        regular=rank==5
        X=np.zeros((len(group),13))
        kinds=['forest']*len(group)
        if regular.any():X[regular]=transverse(A[regular],V[regular])
        for i in np.flatnonzero(~regular):
            X[i],number=closed_curve(A[i])
            kinds[i]=str(number)+'_ellipses'
        errs=residual(A,X)
        lengths=np.linalg.norm(X-E,axis=1)
        assert errs.max()<TOL and lengths.min()>1e-6
        for ids,k,d,r,x in zip(group,kinds,lengths,errs,X):
            stats[k]+=1
            b=by_type.setdefault(k,dict(min_distance=1.e100,max_residual=-1))
            b['min_distance']=min(b['min_distance'],float(d))
            item=dict(regions=[names[j] for j in ids],x=x.tolist(),residual=float(r))
            if r>b['max_residual']:b.update(max_residual=float(r),witness=item)
            if k!='forest':cases.append(item)
    return dict(test_counts=dict(stats),diagnostics=by_type,nonforest_witnesses=cases)


def five(R):
    H=R['12']+R['4']-R['124']
    lam,W=np.linalg.eigh(H)
    mask=lam<TOL
    space=W[:,mask]@W[:,mask].T
    assert np.max(abs(space-np.diag([1. if j in (0,7,8) else 0. for j in range(13)])))<TOL
    # q=tan(theta/2), t=(a q+b q^2)/(1+q^2). Substitute in the other
    # ellipse and divide out the trivial q=0 solution.
    a,b=map(lambda x:2*x,directions(R['4']))
    B,g=restricted(R['35'])
    polynomial=np.array([2*g@a,a@B@a+2*g@b,2*a@B@b+2*g@a,b@B@b+2*g@b])
    assert abs(polynomial[-1])>TOL
    roots=np.roots(polynomial[::-1])
    assert max(abs(roots.imag))<TOL
    X=np.array([E+U@((a*z+b*z*z)/(1+z*z)) for z in roots.real])
    # Discover the roots first. Order e7, e8 and the extra root for comparison.
    ix=[int(np.argmin(np.linalg.norm(X-np.eye(13)[j],axis=1))) for j in (7,8)]
    assert len(set(ix))==2
    X=X[ix+[j for j in range(3) if j not in ix]]
    G=np.stack([R[k] for k in ('4','12','124','35')])
    r=residual(np.repeat(G[None],3,axis=0),X)
    delta=np.einsum('bi,ij,bj->b',X,R['5'],X)-R['5'][0,0]
    assert max(r)<TOL and min(delta)>.1
    return dict(min_positive=float(min(lam[~mask])),polynomial=polynomial.tolist(),
                candidates_0_7_8=X[:,[0,7,8]].tolist(),root_residuals=r.tolist(),
                kappa5_shifts=delta.tolist())


def main():
    if not __debug__:raise ValueError('Assertions required')
    with np.load(HERE/'dense.npz') as archive:
        R={k[len("bridge_ci_"):]:archive[k] for k in archive if k.startswith('bridge_ci_')}
    out=find_witnesses(R)
    t=out["five"]=five(R)
    x=json.loads((HERE/"design_minimum.json").read_bytes())
    assert out["test_counts"]==x['four_lists']
    tofloat=lambda a:list(map(lambda s:float(Fraction(s)),a))
    K=np.array([[0.,1.,0.],[0.,0.,1.],tofloat(x['fourth_candidate'])])
    t['candidate_error']=float(np.max(abs(K-t['candidates_0_7_8'])))
    t['shift_error']=float(np.max(abs(np.array(t['kappa5_shifts'])-tofloat(x['kappa5_shifts']))))
    assert max(t['candidate_error'],t['shift_error'])<TOL
    out['status']='PASS'
    (HERE/'design_intersections.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('PASS',out['test_counts'],t)


if __name__=="__main__":
    main()
