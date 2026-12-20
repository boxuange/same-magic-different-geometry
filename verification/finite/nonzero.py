"""Nonvanishing of the bias coefficients at square k_A by two prime reductions.

Run after recovery/exact.py and reference/exact.py.  Requires only NumPy
and the Python standard library.  Rebuilds the encoder from the six frozen
Hermitian generators.  No previously generated finite-strength data enter.

At y=s(1,0,-1,0), compute the s derivative at zero of the unscaled source
entropy-Hessian contrast through order six.  The two signs of i represent
direct and conjugated amplitudes separately; transposition is applied only
after taking the appropriate conjugate reduction.  A nonzero residue
certifies nonvanishing, not a sign over the reals.
"""
import io
import json
import os
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '2'
import numpy as np

here = Path(__file__).resolve().parent
root = here.parent
if not __debug__:
    raise RuntimeError("Enable assertions for the finite-field certificate.")

# Every binary64 matrix multiplication below accumulates integers exactly.
# Even at p=41 the absolute partial sums of a reduced product are at most
# 65536*(p-1)^2; a jet has at most 12 such summands before reduction.
# Raw network contractions have <=128 bond assignments per entry and
# <=16*(p-1) per product before multiplying by the normalisation.
# The only unreduced bundles (e.g. a 64x64 decoder sandwich followed by
# a trace) are also bounded by 64^3*(p-1)^3. No BLAS solve or eigensystem
# is used. All rational inversions are performed in the prime field.
with ZipFile(root/'charts'/'dense'/'inputs.zip') as archive:
    files = [n for n in archive.namelist() if n.endswith('/s55_frozen_binary64_weighted_H.npy')]
    assert len(files) == 1
    rawH = np.load(io.BytesIO(archive.read(files[0])), allow_pickle=False)
assert rawH.shape == (6, 32, 32)
assert sha256(rawH.astype('<c16').tobytes()).hexdigest() == 'aa04469f3b4ed724d7f1af44036aa04f48224e99c33860bcc1d94e7968ded690'
assert np.array_equal(rawH, rawH.conj().transpose(0, 2, 1))
reco = json.loads((root/'recovery'/'exact.json').read_bytes())['square']
coef = json.loads((root/'reference'/'square.json').read_bytes())['port_traces']['4:5']

# Unnormalised (4 V_5). Apply successive I+g to |00000>, then XXXXX.
def tensor():
    w = np.eye(32)[0]
    for word in ('XZZXI', 'IXZZX', 'XIXZZ', 'ZXIXZ'):
        op = np.array([[1.]])
        for c in word:
            op = np.kron(op, {'X':np.fliplr(np.eye(2)), 'Z':np.diag([1,-1]), 'I':np.eye(2)}[c])
        w += op @ w
    out = np.column_stack([w, w[::-1]])
    assert np.array_equal(out.T @ out, 16*np.eye(2))
    return out

T = tensor()
edges = '01 12 23 03 34 45 25'.split()

def contract(tensors, region='012345'):
    # Fuse open legs at each vertex into one unconstrained output index.
    terms, outputs, matter, dim = [], [], [], 1
    for u in region:
        i = int(u)
        ports = [a for a,e in enumerate(edges) if u in e]
        size = 2**(5-len(ports))
        dim *= size
        terms.extend([tensors[i].reshape([2]*len(ports)+[size,2]), ports+[10+i,20+i]])
        outputs.append(10+i)
        matter.append(20+i)
    cut = [a for a,e in enumerate(edges) if sum(x in region for x in e)==1]
    return np.einsum(*terms, outputs+matter+cut, optimize='greedy').reshape(dim,-1)

# Decoded order is 235,0,1,4. The unpreparation of bond 01 commutes
# with all routes and its inverse cancels. Bit 0 denotes the leading bit.
def permutations():
    out = []
    for pair in ('', *'03 30 01 10 12 21 23 32 02 20 13 31'.split()):
        perm = np.arange(65536)
        if pair:
            u, v = map(int,pair)
            for ports in ([3,4,5,6], [12,9,14,15]):
                perm ^= ((perm >> (15-ports[u])) & 1) << (15-ports[v])
        out.append(perm)
    return out

perms = permutations()
rawV = contract([T]*6)
assert np.array_equal(rawV.T @ rawV, 131072*np.eye(64))

def certificate(P):
    assert P in (17,41)
    assert 12*65536*(P-1)**2 < 2**53 and 64**3*(P-1)**3 < 2**53
    def inv(x): return pow(int(x),-1,P)

    def resid(x):
        x=Fraction(x)
        return x.numerator*inv(x.denominator)%P

    def root_of(x):
        return next(i for i in range(P) if (i*i-x)%P==0)
    imag=root_of(-1)
    sqrt2=root_of(2)

    def norm(scale):
        u=int(scale)
        assert u==scale and u>0 and u & (u-1)==0
        return pow(sqrt2,1-u.bit_length(),P)

    def reduce(x):
        # All inputs to reduce are integer sums/products. Largest matrix inner
        # dimension is 65536 with each factor in [0,P-1], P<=41. For the raw
        # code contraction the absolute bound is 128 bond assignments times
        # 16*(P-1), since only one tensor differs from {-1,0,1}.
        assert np.max(np.abs(x))<2**50 and np.all(np.equal(x,np.rint(x)))
        return x%P


    def derivative_chart():
        names=['total','syndrome','full_nl']+['ci_'+u for u in reco['nominal']]
        J=np.array([[int(t)%P for t in reco['gram_numerators'][u][0]] for u in names]+[[1]*13],dtype='int64')
        assert int(reco['denominator'])%P
        free=[1,2,11,12]
        piv=sorted(set(range(13))-set(free))
        d=np.zeros(13,dtype='int64')
        d[free]=[1,0,-1,0]
        rows=np.column_stack((J[:,piv],-J@d))%P
        for i in range(9):
            m=next(j for j in range(i,9) if rows[j,i])
            rows[[i,m]]=rows[[m,i]]
            rows[i]=rows[i]*inv(rows[i,i])%P
            col=rows[:,i].copy()
            col[i]=0
            rows=(rows-col[:,None]*rows[i])%P
        d[piv]=rows[:,-1]
        assert np.all(J@d%P==0)
        return d%P
    dk=derivative_chart()
    axis=np.cross(*np.array([[resid(z) for z in coef[i]] for i in 'YZ']))%P
    squared=int(axis@axis%P)
    assert squared
    x,y,z=map(int,axis)
    sig=np.array([[z,x-imag*y],[x+imag*y,-z]],dtype=float)%P
    sigma=np.kron(np.eye(16),np.kron(sig,np.eye(2)))
    assert np.array_equal(sigma@sigma%P,np.eye(64)*squared)


    def patch(u):
        w=contract([T]*6,u)
        gram=w.T@w
        assert np.array_equal(gram,np.eye(len(gram))*gram[0,0])
        return reduce(w.T*norm(gram[0,0]))

    dec={u:patch(u) for u in ('0','1','4','5','05','15','25','235')}
    dec['a']=np.eye(2)
    dec['25a']=np.kron(dec['25'],np.eye(2))

    def route(A):
        shape=(128,8,8,8,64)
        order=(2,3,5,0,1,4,6)
        dims=(8,8,4,4,8,8,64)
        def apply(w,rev):
            for i,u in enumerate(('235','0','1','4')):
                d=dec[u].T if rev else dec[u]
                w=np.moveaxis(np.tensordot(d,w,axes=(1,i)),0,i)%P
            return w
        f=apply(A.reshape(dims).transpose(order).reshape(shape),False).reshape(-1,64)
        df=sum(c*f[p] for p,c in zip(perms,dk) if c)%P
        dr=apply(df.reshape(shape),True)
        return dr.reshape([dims[i] for i in order]).transpose(np.argsort(order)).reshape(-1,64)
    V=reduce(rawV*norm(131072))
    assert np.array_equal((V.T@V)%P,np.eye(64))

    def tangent(sign):
        A=np.zeros_like(V)
        for i in range(6):
            h=rawH[i]
            L=np.vectorize(resid)(h.real)
            M=np.vectorize(resid)(h.imag)
            B=((sign*imag*L-M)%P)@T
            factors=[T]*6
            factors[i]=B
            A+=contract(factors)
        A=reduce(A*norm(131072))
        return A,route(A)

    def jets():
        Ap,dp=tangent(1)
        Am,dm=tangent(-1)
        assert np.all((V.T@Ap+Am.T@V)%P==0)
        assert np.all((V.T@dp+dm.T@V)%P==0)
        G=reduce(Am.T@Ap)
        dG=reduce(dm.T@Ap+Am.T@dp)
        def build(A,dA,g,dg):
            # (I+eps²G)^(-1/2) through order 4.
            w={}
            for k,H,Hd in [(0,np.eye(64),np.zeros((64,64))),
                           (2,-inv(2)*g%P,-inv(2)*dg%P),
                           (4,3*inv(8)*(g@g)%P,3*inv(8)*(dg@g+g@dg)%P)]:
                w[k,0]=reduce(V@H).astype('uint8')
                w[k+1,0]=reduce(A@H).astype('uint8')
                if k: w[k,1]=reduce(V@Hd).astype('uint8')
                w[k+1,1]=reduce(A@Hd+dA@H).astype('uint8')
            return w
        return build(Ap,dp,G,dG),build(Am,dm,G.T,dG.T)
    wp,wm=jets()
    print('jets',P,dk,axis,squared,flush=True)

    def joint(pair):
        # Each returned entry has key (power of epsilon, s-derivative flag, t power).
        ids=['012ab45'.index(q) for q in pair]
        order=ids+[j for j in range(8) if j not in ids]
        d=len(dec[pair])
        def raw(A):
            return A.reshape(8,8,4,2,2,8,8,64).transpose(order).reshape(d,-1).astype(float)
        bra={u:raw(a).T for u,a in wm.items()}
        out={}
        for (i,r),A in wp.items():
            for t in (0,1):
                a=raw(A if not t else (A.astype(float)@sigma)%P)
                for (j,b),v in bra.items():
                    if r+b>1 or i+j>5: continue
                    key=i+j,r+b,t
                    out[key]=out.get(key,0)+a@v
        out={k:reduce(m)*inv(64)%P for k,m in out.items()}
        assert np.array_equal(out.pop((0,0,0))*d%P,np.eye(d))
        assert not np.any(out.pop((0,0,1)))
        assert all(np.trace(m)%P==0 for m in out.values())
        return out


    def entropy_s_deriv(states):
        # E=d rho-I, S_s= -Tr(E_s log(I+E))/d by trace preservation.
        # Extract t^2 and multiply by 2. No constant E, so powers up to 5 suffice.
        d=len(next(iter(states.values())))
        es={(a,t):v*d%P for (a,r,t),v in states.items() if r==1}
        e={(a,t):v*d%P for (a,r,t),v in states.items() if r==0}
        power=e
        f=np.zeros(7,dtype='int64')
        for j in range(1,6):
            mul=2*(-1)**j*inv(j)*inv(d)*inv(squared)%P
            for (b,u),q in power.items():
                for (a,t),w in es.items():
                    if a+b<=6 and t+u==2:
                        f[a+b]+=mul*int(np.sum(w*q.T))
            if j<5:
                prod={}
                for (a,t),w in e.items():
                    for (b,u),q in power.items():
                        if a+b<=5 and t+u<=2:
                            idx=a+b,t+u
                            prod[idx]=prod.get(idx,0)+w@q
                power={k:reduce(v) for k,v in prod.items()}
        return f%P


    def proto(u,states):
        m=2**len(u.replace('a',''))
        d=dec[u]
        q=len(d)//m
        rm={k:(d@a@d.T).reshape(m,q,m,q).trace(axis1=1,axis2=3)%P for k,a in states.items()}
        return (entropy_s_deriv(states)-entropy_s_deriv(rm))%P


    def pair(a,b):
        jt=joint(a+b)
        r,t=len(dec[a]),len(dec[b])
        def marg(i):
            return {k:w.reshape(r,t,r,t).trace(axis1=i,axis2=i+2)%P for k,w in jt.items()}
        return (proto(a,marg(1))+proto(b,marg(0))-proto(a+b,jt))%P

    vals={}
    for a,b in [('0','5'),('1','5'),('25','a')]:
        vals[a+b]=pair(a,b)
        assert vals[a+b][2]==0
        print(a+b,vals[a+b],flush=True)
    tot=sum(vals.values())%P
    print('total',tot,flush=True)
    assert tot.tolist()=={17:[0,0,0,0,11,8,15],41:[0,0,0,20,13,17,37]}[P]
    assert tot[4] and tot[6] and not tot[2]
    return dict(p=P, i=imag, sqrt2=sqrt2, direction=dk.tolist(), axis=axis.tolist(),
                axis_squared=squared,
                raw_hessian_s_derivative_by_order={k:v.tolist() for k,v in vals.items()},
                total=tot.tolist(), Richardson_gradient_e4=int(-tot[6]*inv(4)%P))


if __name__ == '__main__':
    records = {p:certificate(p) for p in (17,41)}
    output = dict(status='PASS', graph='square', axis='k_A', ray=[1,0,-1,0],
                  orders=list(range(7)), primes=records)
    (here/'nonzero.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf8')
    print('PASS: nonzero linear shifts in both even and Richardson measurements.')
