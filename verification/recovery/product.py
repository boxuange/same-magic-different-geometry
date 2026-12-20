"""Separation by fixed product recovery on both four-dimensional charts.
Use the integer matrices in recovery/exact.json and recovery/split.json.
Verify the contraction bounds again and certify the restricted block
spectrum and its control on the nonlinear chart by rational elimination.
"""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
import json
import numpy as np
import sympy as sp
Q=sp.Rational

def certify(g):
    report=json.loads((ROOT/'exact.json').read_bytes())[g]
    dec=json.loads((ROOT/'split.json').read_bytes())[g]
    assert int(dec['denominator'])==int(report['denominator'])
    terms=dec['contrast_124']
    assert terms['2*110']['rank']==0
    assert dec['contrast']['2*110']['rank']==dec['contrast']['111']['rank']==0
    D=[1,2,9,10]
    F=report['free']
    P=[j for j in range(13) if j not in F]
    E=sp.eye(13)[:,P]
    L=sp.eye(13)[D,:]
    den=int(report['denominator'])
    names=['total','syndrome','full_nl']+['ci_'+u for u in report['nominal']]
    G=[sp.Matrix([[int(x) for x in row] for row in report['gram_numerators'][k]])/den for k in names]
    J=(2*sp.Matrix.vstack(*[M[0,:] for M in G])).col_join(sp.ones(1,13))
    R=J[:,P].inv()
    K=sp.eye(13)[:,F]-E*R*J[:,F]
    assert J*K==sp.zeros(9,4) and K[F,:]==sp.eye(4)
    W=L*K
    C=sp.Matrix([[int(x) for x in row] for row in terms['111']['numerators']])/den
    assert C==L.T*C[D,D]*L
    if g=='bridge':
        r,c,sigma,lamb=map(Q,['.003','.21','.27','.078'])
        abc=[55,25,47]
        new_abc=[58,31,55]
        lower=Q('.0034')
    else:
        r,c,sigma,lamb=map(Q,['.0009','1.6','.071','.059'])
        abc=[659,203,174]
        new_abc=[385,121,94]
        lower=Q('.0000023')
    def ldlsigns(H):
        assert H==H.T
        pivots=[]
        while H.rows:
            x=H[0,0]
            assert x>0
            pivots.append(float(x))
            H=H[1:,1:]-H[1:,0]*H[0,1:]/x
        return pivots
    s_test=ldlsigns(W.T*W-sigma**2*sp.eye(4))
    c_test=ldlsigns(C[D,D]-lamb*sp.eye(4))
    projected=W.inv()*L*E
    new_tests=[]
    for (left,right),bound,tighter in zip(((K,K),(K,E),(E,E)),abc,new_abc):
        # B_i as a row vector of matrix entries, then flatten the transformed list.
        blocks=sp.Matrix.vstack(*[(left.T*M*right).reshape(1,left.cols*right.cols) for M in G])
        blocks=R[:,:8]*blocks
        assert sum(e*e for e in blocks)<bound**2
        A=projected*blocks
        new_tests.append(ldlsigns(tighter**2*sp.eye(4)-A*A.T))
    def factor(h):
        a,b,d=h
        return r*(a+2*c*b+c*c*d)
    m=factor(abc)
    q=2*r*(abc[1]+c*abc[2])
    assert m<c and q<1
    mnew=factor(new_abc)
    val=lamb*(sigma*(1-mnew))**2
    assert mnew<1 and val>lower>0
    return dict(free=F,support=D,original=[str(r),str(c),*abc],new=new_abc,
                m=float(m),q=float(q),mnew=float(mnew),sigma=str(sigma),lamb=str(lamb),
                exact_constant=str(val),lower=str(lower),ldl_pivots_display_only=[s_test,c_test,*new_tests],
                tangent_minimum=float(np.linalg.eigvalsh(np.asarray(K.T*C*K,dtype=float))[0]))
if __name__=='__main__':
    if not __debug__:raise ValueError("Python assertions must be enabled")
    ans={g:certify(g) for g in ('bridge','square')}
    ans['status']='PASS'
    print('PASS fixed product bounds',ans['bridge']['lower'],ans['square']['lower'])
    (ROOT/'product.json').write_text(json.dumps(ans,indent=2)+'\n',encoding='utf8')

