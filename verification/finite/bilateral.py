"""Independent polarity and bilateral measurements on physical encoders.

Shares the input network, routing, patch decoders, fitted axes and dense
resource matrices.  Independently solve the chart for both signs.  Use a
Sylvester equation for the polar derivative and Gauss-Legendre quadrature
of the resolvent formula for the logarithm. No other finite-strength
routine is imported.  Only AFTER computing all measurements, compare
overlapping cases against check.json.  The real signs at particular
strengths are floating diagnostics.  For the nonzero exact gradients see
nonzero.py.
"""
from pathlib import Path
import sys, os, json
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='2'
import scipy.linalg as la
import numpy as np
from numpy.polynomial.legendre import leggauss

if not __debug__:
    raise RuntimeError('Enable assertions for this test.')
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'charts'/'dense'))
import numerical_network as net

def adj(z):
    return z.T.conj()

def herm(z):
    return (z+adj(z))/2

def maxabs(z):
    return float(np.max(np.abs(z)))

e0=np.eye(13)[0]

def experiment(graph, label, ray, n, steps, probes):
    free=[1,2,11,12] if graph=='square' else [2,5,6,12]
    piv=sorted(set(range(13))-set(free))
    tube=1.6 if graph=='square' else .21
    radius=.0009 if graph=='square' else .003
    with np.load(root/'charts'/'dense'/(graph+'_resources.npz')) as arch:
        G=np.stack(list(arch.values()))
    J=np.vstack([2*G[:,0],np.ones(13)])
    k=np.zeros(13)
    k[free]=ray
    k[piv]=la.solve(J[:,piv], -J[:,free]@ray)
    assert maxabs(J@k)<1.e-12
    n=np.asarray(n,dtype=float)
    n/=np.linalg.norm(n)
    pairs=[('0','5'),('1','5'),('25','a')] if graph=='square' else [('0','35'),('1','35')]
    T=net.tensor()
    edges=net.EDGES[graph]
    v,A,corr=net.build(edges,T,net.inputs(graph)[0])
    assert corr<1.e-13
    decoder=net.RouteDecoder(edges,T)
    D0=decoder.transform(A)
    dec={u:net.patch(edges,T,u)[0] for a,b in pairs for u in (a,b,a+b) if 'a' not in u}
    if graph=='square':
        dec['a']=np.eye(2)
        dec['25a']=np.kron(dec['25'],dec['a'])
    controls={}
    sigma=np.array([[n[2],n[0]-1j*n[1]],[n[0]+1j*n[1],-n[2]]])
    assert maxabs(sigma@sigma-np.eye(2))<1e-13

    def displacement(s):
        d=s*k
        for _ in range(25):
            rhs=np.r_[(G@d)@d,0.]
            d[piv]=s*k[piv]-la.solve(J[:,piv],rhs)
        assert maxabs(np.r_[(G@d)@(2*e0+d),d.sum()])<2e-17
        assert np.linalg.norm(d-s*k)<=tube*abs(s)*np.sqrt(2) and np.linalg.norm(d[free])<=radius
        controls[s]=dict(x=(e0+d).tolist(), residual=float(maxabs(np.r_[(G@d)@(2*e0+d),d.sum()])))
        return d

    # Quadrature in t in [0,1]. The second column differentiates the result in s.
    def nodes(r):
        x,w=leggauss(r)
        return list(zip((1+x)/2,w/2))

    Q=[nodes(8),nodes(16)]
    def entropy(a,b,da,db):
        d=len(a)
        Id=np.eye(d)
        E=d*a-Id
        rows=[]
        for rule in Q:
            f=g=0.
            for t,c in rule:
                H=Id+t*E
                z=la.solve(H,b,assume_a='pos',check_finite=False)
                f+=float(c*np.trace(z@z).real)
                if da is not None:
                    dz=la.solve(H,db-t*d*da@z,assume_a='pos',check_finite=False)
                    g+=float(2*c*np.trace(dz@z).real)
            rows.append((-d*f,-d*g))
        return np.array(rows)

    def route(vec):
        z=np.zeros_like(D0)
        for c,p in zip(vec,decoder.perms):
            if c: z+=c*D0[p]
        return decoder.transform(z,True)

    def one_polar(A,e,Ad):
        # Differentiating W=(V+e A) H^{-1}.  Solve H dH+dH H=e^2(A^*dA+dA^*A).
        H=herm(la.sqrtm(np.eye(64)+e*e*(adj(A)@A)))
        B=la.inv(H)
        W=(v+e*A)@B
        assert maxabs(adj(W)@W-np.eye(64))<1.e-12
        if Ad is None: return W,None
        dH=herm(la.solve_sylvester(H,H,2*e*e*herm(adj(A)@Ad)))
        dW=(e*Ad-W@dH)@B
        assert maxabs(herm(adj(W)@dW))<1.e-12
        return W,dW

    def moment(W,dW,pair):
        # Construct the physical states and derivatives by contracting the
        # source on the right of each 64-column encoder before the trace.
        # Full vertex 3 retains both open legs a,b on the bridge.
        ids=['012ab45'.index(j) for j in pair.replace('3','ab')]
        order=ids+[j for j in range(8) if j not in ids]
        def rows(z):
            return z.reshape(8,8,4,2,2,8,8,64).transpose(order).reshape(len(dec[pair]),-1)
        def act(z):
            return z@np.kron(np.eye(16),np.kron(sigma,np.eye(2)))
        a=rows(W)
        b=rows(act(W))
        r=herm(a@adj(a))/64
        x=herm(b@adj(a))/64
        if dW is None: return r,x,None,None
        da=rows(dW)
        dr=herm(da@adj(a))/32
        dx=herm(da@adj(b))/32
        return r,x,dr,dx

    def proto(u,states):
        m=2**len(u.replace('a',''))
        D=dec[u]
        q=len(D)//m
        def matter(z):
            if z is None: return None
            return (D@z@adj(D)).reshape(m,q,m,q).trace(axis1=1,axis2=3)
        return entropy(*states)-entropy(*(matter(z) for z in states))

    def contrast(W,dW):
        out=[]
        for a,b in pairs:
            joint=moment(W,dW,a+b)
            r,t=len(dec[a]),len(dec[b])
            def margin(i):
                return tuple(None if z is None else z.reshape(r,t,r,t).trace(axis1=i,axis2=i+2) for z in joint)
            out.append(proto(a,margin(1))+proto(b,margin(0))-proto(a+b,joint))
        return sum(out)

    def scan(s,strengths,derivative=False):
        d=displacement(s)
        Am=A+route(d) if s else A
        Ad=route(k) if derivative else None
        assert not derivative or s==0
        result={}
        for h in strengths:
            z=np.stack([contrast(*one_polar(Am,e,Ad))/e**2 for e in [h,-h]])
            row={name:float(value) for name,value in zip(
                ['plus','minus','even','gradient_plus','gradient_minus','gradient_even'],
                [z[0,1,0],z[1,1,0],np.mean(z[:,1,0]),z[0,1,1],z[1,1,1],np.mean(z[:,1,1])])}
            row['max_rule_difference']=maxabs(z[:,0]-z[:,1])
            if s != 0.:
                row['B']=row['even']-ref[h]['even']
                row['signed_delta']=row['plus']-ref[h]['plus']
                row['other_delta']=row['minus']-ref[h]['minus']
            result[h]=row
            if not derivative:
                for name in ['gradient_plus','gradient_minus','gradient_even']: del row[name]
        return result

    ref=scan(0.,steps,label=='A')
    rows={}
    for h in steps:
        if label=='A' and h/2 in steps:
            ge=ref[h]['gradient_even']
            ref[h]['linear_even']=ge/h**2
            ref[h]['linear_odd']=(ref[h]['gradient_plus']-ge)/h
            ref[h]['linear_rich']=(4*ref[h/2]['gradient_even']-ge)/3/h**4
    for magnitude,hs in probes:
        for s in (magnitude,-magnitude):
            table=rows[s]=scan(s,hs)
            for h in hs:
                if h/2 in hs:
                    table[h]['rich']=(4*table[h/2]['B']-table[h]['B'])/3
    both={}
    for s,hs in probes:
        both[s]={}
        for h in hs:
            avg={k:(rows[s][h][k]+rows[-s][h][k])/2 for k in ('B','rich','signed_delta','other_delta') if k in rows[s][h]}
            both[s][h]=avg
            assert avg['B']>0 and avg.get('rich',1)>0
        print(graph,label,s,both[s],flush=True)
    dif=max(z['max_rule_difference'] for table in (ref,*rows.values()) for z in table.values())
    assert dif<1.e-12
    if label=='A':
        pos,neg=rows[1e-6],rows[-1e-6]
        assert pos[.002]['B']<-2.5e-14 and pos[.001]['B']>7.e-15
        assert neg[.002]['B']>6.5e-14
        assert neg[.064]['rich']<-6.e-13 and pos[.064]['rich']>6.e-13
    return dict(graph=graph,axis=n.tolist(),ray=ray,k=k.tolist(),reference=ref,controls=controls,
                single=rows,bilateral=both,max_rule_difference=dif)

def main():
    seams=json.loads((root/'directions/numerical/axes.json').read_bytes())['square']['seams']
    common=(.002,.001)
    out={}
    out['A']=experiment('square','A',[1,0,-1,0],seams['A']['kernel'],
                        (.064,.032,.016,.008,.004,.002,.001),
                        [(.00045,(.008,.004,.002,.001)),(1e-6,(.064,.032,.004,.002,.001))])
    out['B']=experiment('square','B',[0,1,0,-1],seams['B']['kernel'],common,[(.00045,common)])
    out['bridge']=experiment('bridge','bridge',[1,0,-1,0],[1,-2,3],common,[(.0015,common)])
    other=json.loads((here/'check.json').read_bytes())
    err=[]
    for key in 'AB':
        for side,table in [('reference',out[key]['reference']),('matched',out[key]['single'][.00045])]:
            for line in other[key][side]['spectral']:
                h=line['eps']
                if h in table:
                    err.extend(abs(table[h][name]-line[name][-1]) for name in ('plus','minus','even'))
    out['spectral_comparisons']=len(err)
    out['max_spectral_difference']=max(err)
    assert len(err)==24 and max(err)<1.e-13
    out['status']='PASS'
    (here/'bilateral.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('PASS: bilateral controls, direct Hessians, reference gradients, sign reversals.')

if __name__=='__main__':
    main()
