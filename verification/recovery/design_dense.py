"""Check identification with dense physical recovery and response matrices.

Only the last routine reads the exact design certificates. Near-zero
decisions and generalised eigenvalues here are numerical diagnostics.
"""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import json,itertools
from fractions import Fraction
from hashlib import sha256

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
TOL=1e-10
def measure(g,mat,D):
    regions=[name[3:] for name in mat if name.startswith("ci_")]
    if g=='bridge':
        free=[2,5,6,12]
        orig=['12','02','34','35','235']
    else:
        free=[1,2,11,12]
        orig=['25','12','34','03','235']
    G=mat['total']/4
    assert np.linalg.eigvalsh(G).min()>0
    Z=D[2::3,2::3]
    passed=[]
    singular=[]
    J=np.array([np.ones(13)]+[mat[k][0] for k in ['total','syndrome','full_nl']+['ci_'+u for u in regions]])
    J/=np.linalg.norm(J,axis=1)[:,None]
    panels=np.array(list(itertools.combinations(range(len(regions)),5)))
    all_ids=np.column_stack((np.tile(np.arange(4),(len(panels),1)),panels+4))
    out=[]
    worst=0.
    for start in range(0,len(panels),512):
        ids=all_ids[start:start+512]
        W=J[ids]
        l,s,v=np.linalg.svd(W,full_matrices=True)
        regular=s[:,-1]>1.e-9
        passed.extend(regular.tolist())
        singular.extend(s[regular,-1].tolist())
        if not regular.any(): continue
        ix=np.flatnonzero(regular)
        Q=v[regular,9:,:]
        proj=W[regular]@Q.transpose(0,2,1)
        worst=max(worst,abs(proj).max())
        # Row basis on the tangent space orthonormal in the projected Choi metric.
        F=Q@G@Q.transpose(0,2,1)
        Q=np.linalg.solve(np.linalg.cholesky(F),Q)
        T=Q@Z@Q.transpose(0,2,1)
        val,U=np.linalg.eigh(T)
        directions=np.einsum('bi,bij->bj',U[:,:,0],Q)
        # Both conditioning and fit ratio are invariant to row rescaling at this stage.
        Ksize=1/np.linalg.svd(v[regular,9:,:][:,:,free],compute_uv=False)[:,-1]
        for j,i in enumerate(ix):
            labels=[regions[k] for k in panels[start+i]]
            out.append((labels,float(val[j,0]),float(Ksize[j]),directions[j].tolist()))
    assert min(t[1] for t in out)>0 and worst<TOL
    nom=next(a for a in out if set(a[0])==set(orig))
    def stats(k):
        a=min(out,key=lambda x:x[k]);b=max(out,key=lambda x:x[k])
        return dict(minimum=a[k],min_list=a[0],median=float(np.median([q[k] for q in out])),
                    maximum=b[k],max_list=b[0],original=nom[k],original_percentile=sum(x[k]<=nom[k] for x in out)/len(out))
    least=min(out,key=lambda x:x[1])
    return dict(regular=len(out),max_null_residual=float(worst),
                regular_mask=sha256(bytes(passed)).hexdigest(),singular_ratio=max(singular)/min(singular),
                free_to_ambient_norm=stats(2),Z_contrast_per_choi_squared=stats(1),
                weakest_Z_tangent=least[3],original=orig)

def bridge(M):
    # Alternative elimination in the affine plane of the kernel.
    # p=x7+2*x8, q=x8/p. At p!=0 each equation becomes l(q)+p b(q)=0.
    # The resultant l1 b2-l2 b1 is cubic. Its leading coefficient excludes
    # a nonzero solution along the omitted line p=0.
    K=[0,7,8]
    V=np.array([[-1,1],[1,-2],[0,1]])
    equations=[]
    for name in ('total','full_nl'):
        A=M[name][np.ix_(K,K)]
        B=V.T@A@V
        assert np.linalg.eigvalsh(B).min()>0
        equations.append((2*A[0]@V,np.array([B[0,0],2*B[0,1],B[1,1]])))
    (l,b),(m,c)=equations
    coeff=np.convolve(l,c)-np.convolve(m,b)
    assert abs(coeff[-1])>1e-4
    q=np.roots(coeff[::-1])
    assert len(q)==3 and np.max(abs(q.imag))<TOL
    cand=[]
    for z in sorted(q.real):
        v=np.array([1.,z])
        p=-(l@v)/np.polyval(b[::-1],z)
        cand.append(np.array([1.,0.,0.])+p*V@v)
    cand=np.stack(cand)[[0,2,1]]
    def delta(name):
        A=M[name][np.ix_(K,K)]
        return np.einsum('ij,jk,ik->i',cand,A,cand)-A[0,0]
    residual=float(max(abs(delta(k)).max() for k in ['total','full_nl']))
    assert residual<1e-10
    assert min(delta('ci_5'))>.1
    assert max(abs(delta('ci_4')[:2]))<1e-10<abs(delta('ci_4')[2])
    return dict(resultant=coeff.tolist(),candidates=cand.tolist(),maximum_residual=residual,
                kappa5_shifts=delta('ci_5').tolist(),kappa4_shifts=delta('ci_4').tolist())


def square(M):
    # Recover the two restricted quadratics by sampling t=0,+1,-1.
    out={}
    for u in ('4','12'):
        A=M["ci_"+u]
        def val(t):
            x=np.eye(13)[0]*(1-t)+np.eye(13)[6]*t
            return x@A@x-A[0,0]
        poly=np.polynomial.polynomial.polyfit([-1,0,1],[val(t) for t in [-1,0,1]],2)
        roots=np.polynomial.polynomial.polyroots(poly)
        assert np.max(abs(roots.imag))<TOL and abs(roots[0])<TOL
        out[u]=float(roots[1].real)
    assert abs(out['4']-out['12'])>.15
    return out


def triangles(g,M):
    R={k[3:]:v for k,v in M.items() if k.startswith('ci_')}
    # Infer the triangles directly from first-row addition, independently
    # of the exact combinatorial construction.
    triples={}
    summaries={}
    for a,b in itertools.combinations(R,2):
        if set(a)&set(b):continue
        u=''.join(sorted(a+b))
        if u not in R:continue
        H=R[a]+R[b]-R[u]
        if np.max(abs(H[0]))>TOL:continue
        assert u not in triples
        lam,V=np.linalg.eigh(H)
        assert lam.min()>-TOL
        null=V[:,lam<TOL]
        if u in ('124','125'):
            ix=np.where(np.diag(null@null.T)>.5)[0]
            assert np.max(abs(null@null.T-np.diag(np.isin(np.arange(13),ix).astype(float))))<TOL
            assert list(ix)==([0,7,8] if g=='bridge' else [0,6])
        triples[u]=({u,a,b},V[:,lam>TOL].T)
        _,_,Q=np.linalg.svd(null.sum(axis=0)[None,:])
        P=null@Q[1:].T
        grads=np.stack([R[k][0]@P for k in (a,b)])
        rank=np.linalg.matrix_rank(grads,tol=TOL)
        for k in (a,b):
            if max(abs(R[k][0]@P))<TOL:
                assert np.max(abs(P.T@R[k]@P))<TOL
        summaries[u]=dict(min_positive=float(lam[lam>TOL].min()),
                         solution_dimension=int(P.shape[1]-rank),kernel_affine_dimension=P.shape[1])
        if u=='124' and g=='bridge':
            s=np.linalg.svd(np.stack([R[k][0]@P for k in ('4','5')]),compute_uv=False)
            assert s[-1]>TOL
            summaries[u]['augmented_min_singular']=float(s[-1])
    grad=[np.ones(13)]+[M[k][0] for k in ('total','full_nl','syndrome')]
    digest=sha256()
    n=single=joint=0
    for subset in itertools.combinations(R,5):
        extra=[h for e,h in triples.values() if e.issubset(subset)]
        if not extra:continue
        n+=1
        J=np.stack(grad+[R[k][0] for k in subset])
        J=J/np.linalg.norm(J,axis=1)[:,None]
        rank=int(np.linalg.matrix_rank(np.vstack([J,*extra]),tol=TOL))
        joint+=int(rank==13)
        if len(extra)==1:
            single+=int(rank==13)
        else:
            single+=int(any(np.linalg.matrix_rank(np.vstack([J,h]),tol=TOL)==13 for h in extra))
        digest.update((",".join(subset)+" "+str(rank)+"\n").encode())
    return dict(digest=digest.hexdigest(),lists_with_triangle=n,one_triangle_proves_isolation=single,
                combined_triangles_prove_isolation=joint,blocks=summaries)


def compare(out):
    exact=json.loads((HERE/'design.json').read_bytes())
    f=lambda s:float(Fraction(s))
    for g in ('bridge','square'):
        x,d=exact[g],out[g]
        assert d['regular_mask']==x['direct_rank_certificate']['mask_sha256']
        q=d['triangle_lists']
        for k in ('digest','lists_with_triangle','one_triangle_proves_isolation','combined_triangles_prove_isolation'):
            assert q[k]==x['triangle_lists'][k]
        for u,t in x['regional_only']['triangles'].items():
            for key in ('kernel_affine_dimension','solution_dimension'):
                assert q['blocks'][u][key]==t[key]
        assert q['blocks']['124']['min_positive']>f(x['redesigned_test']['strict_lower_bound'])
    s=exact['square']['redesigned_test']
    u=out['square']
    u['max_root_error']=max(abs(u['roots'][k]-f(s[k]['nonzero_root'])) for k in ['4','12'])
    b=exact['bridge']['redesigned_test']['alternative_bridge_triple']
    d=out['bridge']
    assert d['triangle_lists']['blocks']['125']['min_positive']>.042
    E=np.array([[0.,1.,0.],[0.,0.,1.],[f(z) for z in b['candidate_0_7_8']]])
    d['max_candidate_error']=float(np.max(abs(E-d['elimination']['candidates'])))
    d['max_kappa5_error']=float(np.max(abs(np.array([f(z) for z in b['kappa_5_shifts_e7_e8_candidate']])-d['elimination']['kappa5_shifts'])))
    assert max(d['max_candidate_error'],d['max_kappa5_error'],u['max_root_error'])<TOL


def main():
    if not __debug__:raise ValueError('Enable assertions')
    out={}
    with np.load(HERE/'dense.npz') as raw,np.load(ROOT/'charts/dense/numerical_network.npz') as site,np.load(ROOT/'directions/port.npz') as extra:
        for g in ('bridge','square'):
            M={k[len(g)+1:]:raw[k] for k in raw if k.startswith(g+'_')}
            D=site[g+'_Dsum'].copy()
            if g=='square':D+=extra['D']
            data=measure(g,M,D)
            data['triangle_lists']=triangles(g,M)
            if g=='bridge':data['elimination']=bridge(M)
            else:data['roots']=square(M)
            out[g]=data
    compare(out)
    out['status']='PASS'
    (HERE/'design_dense.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('PASS recovery/design_dense.py')


if __name__=='__main__':
    main()
