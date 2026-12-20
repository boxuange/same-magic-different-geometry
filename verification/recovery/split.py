"""Split the two physical recovery contrasts into their three contributions.

Read the frozen arrays and reuse the low-level Clifford propagation.
Construct the sector masks without calling the recovery loss routines.
Compare each sum with the independently assembled loss difference in
recovery/exact.json. Eigenvalues are diagnostics. All algebraic checks
and shifted integer minors use exact inputs.
"""
import sys,json
from pathlib import Path
import zipfile
import numpy as np
import sympy as sp
ROOT=Path(__file__).resolve().parent
V=ROOT.parent
sys.path.insert(0,str(V/'charts'/'dense'))
import exact_resources as er
def graph(g):
    edges=er.SPECS[g][0].split()
    with zipfile.ZipFile(er.ARCHIVE) as z:h=er.readH(g,z)
    global_gates=er.circuit(edges,'235',True)+sum((er.circuit(edges,x,True) for x in '014'),[])
    amps,den=er.build_amplitudes(h,global_gates)
    def split(A,B):
        U=A+B
        n=len(U)
        patch,loc=er.local_dictionary(edges,U,global_gates)
        cuts=[e for e in edges if len(set(e)&set(U))==1]
        assert not any(set(e)&set(A) and set(e)&set(B) for e in edges)
        def localA(e):return bool(set(e)&set(A))
        parts=np.zeros((3,13,13),dtype=object)
        for lab,rows in amps.items():
            global_state=er.propagate(dict(zip(er.CAN,lab)),global_gates)[0]
            decoded=er.propagate(global_state,patch,True)[0]
            a=any(decoded.get('m'+v,0) for v in A)
            b=any(decoded.get('m'+v,0) for v in B)
            q=loc.get(lab)
            c=q is None or any(q[n:])
            if a and b:parts[int(c)]+=rows.T@rows*(1 if c else 2)
            if q is not None and (a or b) and c:
                # Remove the optimal single-region generator subspaces,
                # picking up exactly the surviving cross interactions.
                qa=any(t for e,t in zip(cuts,q[n:]) if localA(e))
                qb=any(t for e,t in zip(cuts,q[n:]) if not localA(e))
                if (a and qb) or (b and qa):
                    hit=rows[1^int(q.count(3)%2)]
                    parts[2]+=np.outer(hit,hit)
        return parts
    B='35' if g=='bridge' else '5'
    contrasts={'contrast':split('0',B)+split('1',B),'contrast_124':split('12','4')}
    expected=json.loads((V/'recovery'/'exact.json').read_bytes())[g]
    assert int(expected['denominator'])==den**2
    data={'denominator':str(den**2)}
    for name,parts in contrasts.items():
        H=parts.sum(axis=0)
        ref=np.array([[int(x) for x in t] for t in expected['gram_numerators'][name]],dtype=object)
        assert (H==ref).all()
        result={}
        for item,M in zip(('2*110','111','joint_gain','sum'),[*parts,H]):
            cols=[i for i in range(13) if M[i,i]]
            rank=sp.Matrix(M).rank()
            assert rank==len(cols)
            assert all(not M[j,:].any() for j in range(13) if j not in cols)
            target={"bridge":(9,10),"square":(7,11)}[g][int(name=="contrast_124")]
            assert rank=={'2*110':0,'111':4 if name=='contrast_124' else 0,
                         'joint_gain':target,'sum':target}[item]
            ev=np.linalg.eigvalsh(np.asarray(M,dtype=float)/float(den**2))
            result[item]=dict(support=cols,rank=rank,trace=float(sum(ev)),
                              min_active_eigenvalue=float(ev[-rank]) if rank else None,
                              numerators=[[str(int(x)) for x in row] for row in M])
            if item=='joint_gain':
                lower=sp.Rational({'bridge':{'contrast':114,'contrast_124':7},'square':{'contrast':77,'contrast_124':14}}[g][name],1000)
                assert set(expected['free'])<=set(cols)
                A=lower.q*sp.Matrix(M).extract(cols,cols)-lower.p*den**2*sp.eye(len(cols))
                minors=[A[:k,:k].det() for k in range(1,1+len(cols))]
                assert min(minors)>0
                result[item]['shift']=str(lower)
                result[item]['shifted_integer_minors']=[str(x) for x in minors]
        data[name]=result
    return data
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    report={g:graph(g) for g in ('bridge','square')}
    report['status']='PASS'
    print('PASS integer identities and shifted principal minors')
    (ROOT/'split.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')

