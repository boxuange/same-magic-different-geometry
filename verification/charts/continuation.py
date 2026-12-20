"""Rational straight-line predictors, with a uniform four-dimensional set of ends."""
import sympy as s
Q=s.Rational
# Square intermediate pivot predictors in increasing pivot order, denominator 10^15.
NODES=[
 ("1/4",[1000074380951211,-484917123144,-1103471309222,384395207301,889072832288,-3384021239129,-1252337497110,-62006263119,5598588211504]),
 ("1/2",[1000052320628139,-388965826106,-3047351874635,983004150324,2035779678723,-6050981450056,-2171680159763,1034589733047,8872652661487]),
 ("3/4",[1000063062987194,372787602821,-5834784864053,2019387577127,3234125695546,-7415074132394,-3216721389894,3181269270694,9574998564698]),
 ("7/8",[1000136429161515,1164070607671,-7733069269507,2845048778846,3812190050951,-7355387779931,-3826244851237,4736381217966,8529475280755]),
 ("15/16",[1000215263012367,1778093378288,-8955924877888,3418948658765,4091042918804,-7005469479853,-4129820678977,5725662645797,7336018562371]),
 ("31/32",[1000276520853537,2199784500951,-9713559191159,3787881598864,4227988322286,-6684155373930,-4264799442015,6324607771638,6402005570824])]
RADII={"bridge":[1000],"square":[1000,1000,1400,700,350,150,400]}
DELTA=Q(5,10**6)

def fan(graph,G,centre,old,F,jac,f,blend,norm2,sq,upper):
    P=sorted(set(range(13))-set(F))
    E=s.eye(13)[:,P]
    V=s.eye(13)[:,F]
    y=V.T*centre
    assert min(abs(a) for a in y)>DELTA
    nodes=[(s.Integer(0),s.eye(13)[:,0])]
    if graph=="square":
        nodes+=[(Q(t),E*s.Matrix(p)/10**15+V*y*Q(t)) for t,p in NODES]
    nodes.append((s.Integer(1),centre))
    assert len(nodes)==len(RADII[graph])+1
    logs=[]
    for (ta,a),(tb,b),size in zip(nodes,nodes[1:],RADII[graph]):
        assert ta<tb and V.T*a==ta*y and V.T*b==tb*y
        r=Q(size,10**6)
        m=(a+b)/2
        R=(jac(G,m)*E).inv()
        assert R*jac(G,m)*E==s.eye(9)
        H=blend(R,G)
        z=b-a
        h0=max(upper(sq(R*f(G,v))) for v in (a,b))
        curvature=upper(sum((z.T*g*z)[0]**2 for g in H))/4
        beta=upper(norm2([z.T*g*E for g in H]))
        L=max(upper(sq(R*jac(G,v)*V)) for v in (a,b))
        d=upper(norm2([E.T*g*E for g in H]))
        k=upper(norm2([V.T*g*E for g in H]))
        l=upper(norm2([V.T*g*V for g in H]))
        h=h0+curvature+DELTA*(L+l*DELTA)
        B=beta+2*k*DELTA
        image=h+B*r+d*r*r
        q=B+2*d*r
        print(" ",ta,tb,"r",float(r),"image/r",float(image/r),"q",float(q),flush=True)
        assert image<r and q<1
        row=dict(ta=ta,tb=tb,r=r,h0=h0,curvature=curvature,beta=beta,L=L,d=d,k=k,l=l,
                 h=h,B=B,image=image,q=q,image_over_r=image/r)
        logs.append({key:str(val) for key,val in row.items()})
    # At the exact old point y_star, the change in the four coordinates has
    # norm <= 2 r_old. The change in the other nine has norm <= 3 r_old.
    assert 2*Q(old["radius"])<DELTA and 3*Q(old["radius"])<r
    return {"delta":str(DELTA),"direction":list(map(str,y)),"segments":logs}
