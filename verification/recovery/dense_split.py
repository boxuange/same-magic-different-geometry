"""Reconstruct the three projected terms of the recovery identity on both codes.
Independent physical contractions with explicit decoded matter projections.
Run after recovery/split.py and charts/dense/resources.py.
"""
from pathlib import Path
import os,sys,json
for key in 'MKL_NUM_THREADS OPENBLAS_NUM_THREADS OMP_NUM_THREADS BLIS_NUM_THREADS'.split():
    os.environ[key]='2'
ROOT=Path(__file__).resolve().parent
V=ROOT.parent
sys.path.insert(0,str(V/'charts'/'dense'))
import numerical_network as net
import numpy as np

def row_gram(M):
    X=M.reshape(len(M),-1)
    return (X@X.conj().T).real


def matched_probes(g,product_gram):
    # Fit the eight physical constraints in the displacement variables.
    with np.load(V/'charts'/'dense'/(g+'_resources.npz'),allow_pickle=False) as data:
        G=np.stack(list(data.values()))
    assert G.shape==(8,13,13)
    free,r,c,lower=([2,5,6,12],.003,.21,.0034) if g=='bridge' else ([1,2,11,12],.0009,1.6,.0000023)
    pivot=[i for i in range(13) if i not in free]
    base=np.eye(13)[0]
    J=np.vstack((np.ones(13),2*G[:,0,:]))
    K=np.eye(13)[:,free]-np.eye(13)[:,pivot]@np.linalg.solve(J[:,pivot],J[:,free])
    rng=np.random.default_rng(791431)
    axes=np.vstack([np.eye(4),-np.eye(4),rng.normal(size=(32,4))])
    axes/=np.linalg.norm(axes,axis=1)[:,None]
    samples=[]
    for u in axes:
        for radius in [.25*r,.95*r]:
            y=radius*u
            d=K@y
            for it in range(25):
                F=J@d+np.r_[0.,G@d@d]
                solve=J+np.vstack([np.zeros(13),2*G@d])
                step=np.linalg.solve(solve[:,pivot],F)
                d[pivot]-=step
                if max(abs(step))<1.e-16:break
            x=base+d
            residual=max(max(abs((G@x)@x-G[:,0,0])),abs(x.sum()-1))
            tube=np.linalg.norm(d-K@y)/radius
            assert tube<c and residual<1.e-12
            ratio=d@product_gram@d/radius**2
            assert ratio>lower
            samples.append((ratio,x,y,residual,tube))
    # Use a fixed control for the entropy check; no optimisation over directions.
    _,x,y,_,_=samples[1]
    stats=dict(seed=791431,count=len(samples),radii=[.25*r,.95*r],
               max_residual=max(t[3] for t in samples),max_tube_ratio=max(t[4] for t in samples),
               min_ratio=min(t[0] for t in samples),max_ratio=max(t[0] for t in samples),
               x=x.tolist(),y=y.tolist())
    return x,stats

def entropy_probe(g,v,routes,edges,t,terms):
    # The product test uses the actual decoded state for 12 and 4.
    # Contract the full polar encoder and retain both logical references.
    product=terms[0]+terms[1]
    x,stats=matched_probes(g,product)
    dims=list(net.sizes(edges).values())
    dec=np.kron(net.patch(edges,t,'12')[0],net.patch(edges,t,'4')[0])
    def decode(w):
        a=w.reshape(dims+[64]).transpose(1,2,4,0,3,5,6).reshape(len(dec),-1)
        return (dec@a).reshape(4,8,2,4,-1,64).transpose(0,2,1,3,4,5).reshape(-1,64)
    def bell(m):
        q=np.arange(m)
        return np.stack([(np.eye(m)[q^a]*np.array([(-1)**((int(i)&b).bit_count()) for i in q])[:,None]).ravel()
                         for a in q for b in range(m)])/np.sqrt(m)
    U=np.kron(bell(4),bell(2))
    def flatten(w):
        # Initial axes m_A,m_B,environment,r0,r12,r3,r4,r5.
        a=w.reshape(4,2,-1,2,4,2,2,2).transpose(0,4,1,6,2,3,5,7).reshape(64,-1)
        return U@a
    V0=decode(v)
    A=decode(8*(x@routes))
    lam,F=np.linalg.eigh(A.conj().T@A)
    eta=flatten(V0/8)
    assert np.linalg.norm(eta[1:])<1.e-12
    tangent=flatten(A/8).reshape(16,4,-1)[1:,1:,:].reshape(45,-1)
    both=float(np.linalg.norm(tangent)**2)
    proj=float(np.linalg.norm(tangent@eta[0].conj())**2)
    direct=both+proj
    del tangent,eta
    projected=float(x@product@x)
    assert abs(direct-projected)<2.e-12 and direct>0
    def entropy_pure(r):
        p=np.linalg.eigvalsh(r)[:-1]
        assert min(p)>-1.e-13
        p=p[p>0]
        return -(1-p.sum())*np.log1p(-p.sum())-p@np.log(p)
    def mixed_deficit(r):
        # log(d)-S(r), with the vanishing linear trace term removed.
        d=len(r)
        z=np.linalg.eigvalsh(d*r-np.eye(d))
        assert min(z)>-1
        return np.mean((1+z)*np.log1p(z)-z)
    def observe(e):
        B=(F/np.sqrt(1+e*e*lam))@F.conj().T
        w=flatten((V0+e*A)@B/8)
        rho=w@w.conj().T
        assert abs(np.trace(rho)-1)<1.e-12
        z=rho.reshape(16,4,16,4)
        ua,ub=z.trace(axis1=1,axis2=3),z.trace(axis1=0,axis2=2)
        RM=entropy_pure(ua)+entropy_pure(ub)-entropy_pure(rho)
        M=np.einsum('aibjcidj->abcd',(U.T@rho@U).reshape(4,4,2,2,4,4,2,2))
        ma,mb=M.trace(axis1=1,axis2=3),M.trace(axis1=0,axis2=2)
        mutual=mixed_deficit(M.reshape(8,8))-mixed_deficit(ma)-mixed_deficit(mb)
        assert RM-mutual>=-1.e-14
        return float(RM-mutual)
    steps=np.array([.008,.004,.002,.001,.0005])
    vals=np.array([[observe(e),observe(-e)] for e in steps])
    slopes=np.diff(vals.mean(axis=1)/steps**2)/np.log(4.)
    est=(4*slopes[1:]-slopes[:-1])/3
    # Twice use factor 4, eliminating both e^2 log(e^2) and e^2 terms
    # in the slope. A finite diagnostic, not a rigorous error enclosure.
    twice=(4*est[1:]-est[:-1])/3
    assert abs(twice[-1]-direct)<2.e-9
    stats.update(bell_both=both,bell_110=proj,product_coefficient=direct,
                 projection_error=abs(direct-projected),steps=steps.tolist(),
                 plus_minus=vals.tolist(),slopes=slopes.tolist(),extrapolated=est.tolist(),
                 twice_extrapolated=twice.tolist(),final_absolute_error=abs(twice[-1]-direct))
    print(g,'finite product observables',direct,slopes,est,flush=True)
    return stats


def compute(g):
    edges=net.EDGES[g]
    h=net.inputs(g)[0]
    t=net.tensor()
    v,a,_=net.build(edges,t,h)
    frame=net.RouteDecoder(edges,t)
    decoded=frame.transform(a)
    del a
    routes=np.empty((13,v.size),dtype=complex)
    for j,perm in enumerate(frame.perms):
        routes[j]=frame.transform(decoded[perm],True).ravel()/8
    del decoded
    full=row_gram(routes)
    dims=list(net.sizes(edges).values())+[2]*6
    def partial(u):
        idx=[int(i) for i in u]
        order=idx+[i+6 for i in idx]+[i for i in range(12) if i%6 not in idx]
        d=int(np.prod([dims[i] for i in idx]));m=2**len(idx);q=d//m
        view=lambda y:y.reshape(dims).transpose(order).reshape(d,-1)
        decoder=net.patch(edges,t,u)[0]
        base=decoder@view(v)/8
        assert np.max(np.abs(base@base.T*d-np.eye(d)))<1.e-12
        post=np.empty((13,q,base.shape[1]//m),complex)
        matter=np.empty((13,m,m),complex)
        anti=np.empty((13,d,d),complex)
        for j,r in enumerate(routes):
            z=decoder@view(r)
            # Contract the matter Bell bra. This is the joint "on-ray" projection.
            post[j]=np.einsum('iqik->qk',z.reshape(m,q,m,-1))/np.sqrt(m)
            # Matter-only traceless and joint traceless anti-Hermitian components.
            L=d*(z@base.T)
            p=L.reshape(m,q,m,q)
            x=np.einsum('iaja->ij',p)/q
            y=np.einsum('iaib->ab',p)/m
            pure_m=x-np.eye(m)*np.trace(x)/m
            matter[j]=pure_m/np.sqrt(m)
            mix=L-np.kron(pure_m,np.eye(q))-np.kron(np.eye(m),y)
            anti[j]=(mix-mix.conj().T)/(2*np.sqrt(d))
        return np.asarray([row_gram(post),row_gram(matter),row_gram(anti)])
    B='35' if g=='bridge' else '5'
    pairs=[('0',B),('1',B),('12','4')]
    all_u=sorted(set(u for a,b in pairs for u in [a,b,a+b]))
    parts={u:partial(u) for u in all_u}
    def decompose(a,b):
        # Inclusion-exclusion on the two commuting matter rays,
        # then subtract the purely logical and purely local interactions.
        both,logical,bonus=parts[a+b]-parts[a]-parts[b]
        return np.asarray([2*logical,full+both-logical,bonus])
    terms={'contrast':decompose(*pairs[0])+decompose(*pairs[1]),
            'contrast_124':decompose(*pairs[2])}
    return terms,entropy_probe(g,v,routes,edges,t,terms['contrast_124'])

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    reference=json.loads((ROOT/'split.json').read_bytes())
    report={}
    for g in ['bridge','square']:
        result,probe=compute(g)
        report[g]={'product':probe}
        for key,terms in result.items():
            def matrix(k):
                row=reference[g][key][k]['numerators']
                return np.array(row,dtype=float)/float(reference[g]['denominator'])
            error={k:float(np.max(abs(term-matrix(k))))
                   for k,term in zip(('2*110','111','joint_gain','sum'),[*terms,terms.sum(axis=0)])}
            print(g,key,error)
            assert max(error.values())<1.e-12
            report[g][key]=error
    report['status']='PASS'
    (ROOT/'dense_split.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
