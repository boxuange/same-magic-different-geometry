"""Extrema, rank drops and angular/control tests at fixed site 4.
Run after direct.py. Only frozen archive, raw numerical matrices and local
tensor contraction helpers are used. No interval/exact certificate is imported.
"""
from direct import HERE,BASE,net,np,json
from itertools import product,permutations
from collections import Counter

FREE={"bridge":[2,5,6,12],"square":[1,2,11,12]}
PSTAR={"bridge":[0,1,4,6,7,9,10,11,12],"square":[0,2,3,4,5,6,7,8,9]}
GRAMS={"bridge":"12 02 34 35 235","square":"25 12 34 03 235"}
RADIUS={"bridge":.003,"square":.0009}
E0=np.eye(13)[0]
SEED=730044
RY=np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
def data(graph):
    with np.load(HERE/"direct.npz",allow_pickle=False) as f:
        mats={k:f[graph+"_"+k] for k in ("W","sum","1","0")}
    names=GRAMS[graph]
    with np.load(BASE/"dense"/(graph+"_resources.npz"),allow_pickle=False) as f:
        g=np.stack([f[k] for k in ["total","full_nl","syndrome"]+["ci_"+s for s in names.split()]])
    return mats,g

def solve(g,p,start):
    d=start-E0
    for iteration in range(20):
        J=np.vstack((2*g@(E0+d),np.ones(13)))
        res=np.r_[(g@d)@(2*E0+d),d.sum()]
        dz=np.linalg.solve(J[:,p],res)
        d[p]-=dz
        if net.maximum(dz)<2e-16:break
    else:raise ArithmeticError("Newton did not converge")
    x=E0+d
    err=net.maximum(np.r_[(g@x)@x-g[:,0,0],x.sum()-1])
    net.require(err<1e-12,"Newton residual")
    return x,err

def local(graph,g,y):
    z=E0.copy()
    z[FREE[graph]]=y
    return solve(g,sorted(set(range(13))-set(FREE[graph])),z)

def bloch(m,x):
    K=np.kron(x[:,None],np.eye(3))
    h=K.T@m@K
    return (h+h.T)*.5

def eig(h):
    d,u=np.linalg.eigh(h)
    n=u[:,0]
    return d,n if n[np.argmax(abs(n))]>0 else -n

def unit(x):
    return x/np.linalg.norm(x)

def combined(m,R):
    return m+R.T@m@R

def blocks(m):
    a,b=m[3:6,3:6],m[6:9,6:9]
    ka,kb=eig(a)[1],eig(b)[1]
    v=unit(np.cross(ka,kb))
    x,y,z=v
    R=np.outer(v,v)+np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    net.require(net.maximum(R.T@R-np.eye(3))<1e-12 and abs(np.linalg.det(R)-1)<1e-12,"rotation")
    return a,b,ka,kb,R

def fibonacci(n):
    k=np.arange(n)
    z=1-2*(k+.5)/n
    a=np.pi*(3-np.sqrt(5))*k
    xy=np.sqrt(1-z*z)
    return np.array([xy*np.cos(a),xy*np.sin(a),z]).T

def nominal(graph,mats,g):
    bar=net.inputs(graph)[1]
    x,err=solve(g,PSTAR[graph],bar)
    out={"x":x.tolist(),"centre_x":bar.tolist(),"constraint_error":err,
         "max_displacement_from_prescribed_centre":net.maximum(x-bar)}
    trial=fibonacci(65536)
    for k in ("W","sum","1","0"):
        m=mats[k]
        h=bloch(m,x)
        d,n=eig(h)
        search=np.einsum("ni,ij,nj->n",trial,h,trial)
        hb=bloch(m,bar)
        net.require(d[0]>0 and search.min()>=d[0]-1e-15 and
                    (search.min()-d[0])/d[0]<.01,"extrema")
        out[k]={"H":h.tolist(),"eigenvalues":d.tolist(),"minimizer":n.tolist(),
                "fibonacci_axis_count":len(trial),"fibonacci_minimum":float(search.min()),
                "fibonacci_best_axis":trial[np.argmin(search)].tolist(),
                "prescribed_minimum":float(np.linalg.eigvalsh(hb)[0])}
    print(graph,"prior W",out["W"]["eigenvalues"],out["W"]["minimizer"],"sum",out["sum"]["eigenvalues"])
    return out

def sample(graph,mats,g):
    rng=np.random.default_rng(SEED)
    grid=np.array(list(product([-.5,-.25,0,.25,.5],repeat=4)))
    extra=rng.normal(size=(512,4))
    extra/=np.linalg.norm(extra,axis=1,keepdims=True)
    extra[256:]*=rng.random(size=(256,1))**.25
    ys=RADIUS[graph]*np.vstack((grid,extra))
    trial=fibonacci(1024)
    kinds=["W","sum"]
    if graph=="square":
        a,b,ka,kb,R=blocks(mats["sum"])
        kinds+=["same_site_two_axes","same_site_RY"]
    counts={k:Counter() for k in kinds}
    minima={k:1e5 for k in kinds}
    gap=err=max_formula=0.
    for i,y in enumerate(ys):
        x,error=local(graph,g,y)
        err=max(err,error)
        for k in kinds:
            dual=k.startswith("same_site_")
            h=bloch(mats["sum" if dual else k],x)
            if dual:
                rotation=RY if k=="same_site_RY" else R
                h=combined(h,rotation)
            if graph=="square":
                z=y[:2] if k=="W" else y
                alpha,beta=(z[j::2]@z[j::2] for j in (0,1))
                H=alpha*a+beta*b
                if dual:
                    H=combined(H,rotation)
                max_formula=max(max_formula,net.maximum(H-h))
                expected=3 if dual and y@y>0 else [0,2,3][int(alpha>0)+int(beta>0)]
            else:expected=3 if y@y>0 else 0
            val=np.linalg.eigvalsh(h)
            if i<len(grid):
                rank=int(np.count_nonzero(val>1e-13))
                net.require(rank==expected,"grid rank")
                counts[k][rank]+=1
            if y@y>0:
                test=np.einsum("ni,ij,nj->n",trial,h,trial)
                net.require(test.min()>=val[0]-1e-18,"sphere sample")
                minima[k]=min(minima[k],float(val[0]/(y@y)))
                gap=max(gap,float((test.min()-val[0])/(y@y)))
    net.require(max_formula<1e-18,"square block independence")
    if graph=="bridge":net.require(minima["sum"]>.0126,"bridge axes")
    else:net.require(minima["same_site_two_axes"]>.0234 and minima["same_site_RY"]>.0223,"same-site axes")
    print(graph,"grid",counts,"minimum ratios",minima,"constraint error",err)
    return dict(grid=len(grid),random=len(extra),radius=RADIUS[graph],constraint_error=err,
        min_axis_over_y_squared=minima,grid_rank_counts={k:dict(sorted(v.items())) for k,v in counts.items()},
        max_square_block_error=max_formula,axis_samples_per_nonzero=len(trial),
        max_sphere_search_gap_over_y_squared=gap)

def seams(m,g):
    a,b,ka,kb,R=blocks(m)
    cliffords=[]
    for p in permutations(range(3)):
        for signs in product([1.,-1.],repeat=3):
            Q=np.eye(3)[list(p)]*np.array(signs)[:,None]
            if np.linalg.det(Q)<0:continue
            lo=[float(np.linalg.eigvalsh(combined(M,Q))[0]) for M in (a,b)]
            cliffords.append({"Q":Q.tolist(),"block_minima":lo,"minimum":min(lo)})
    cliffords.sort(key=lambda row:row["minimum"],reverse=True)
    net.require(len(cliffords)==24 and net.maximum(cliffords[0]["Q"]-RY)<1e-12
                or len(cliffords)==24 and net.maximum(cliffords[1]["Q"]-RY)<1e-12,"Clifford scan")
    out={"R":R.tolist(),"R_eigenvalues_A":np.linalg.eigvalsh(combined(a,R)).tolist(),
         "R_eigenvalues_B":np.linalg.eigvalsh(combined(b,R)).tolist(),
         "RY":RY.tolist(),"Clifford_scan":cliffords}
    for key,k,M,N,basis in [("A",ka,a,b,np.array([1.,0,-1,0])),("B",kb,b,a,np.array([0.,1,0,-1]))]:
        y=.00045*basis
        cross=np.array([0.,1,0,1]) if key=="A" else np.array([1.,0,1,0])
        x,err=local("square",g,y)
        h=bloch(m,x)
        d,n=eig(h)
        axis_error=np.linalg.norm(np.cross(k,n))
        net.require(abs(d[0])<1e-19 and axis_error<1e-9,"seam direction")
        u=np.linalg.eigh(M)[1][:,1]
        angles=[]
        for j in range(9):
            t=2.**(-j-1)
            v=np.cos(t)*k+np.sin(t)*u
            hval=float(v@h@v)
            ratio=hval/((y@y)*np.sin(t)**2)
            net.require(abs(ratio-np.linalg.eigvalsh(M)[1])<1e-9,"angular scaling")
            angles.append([t,hval,ratio])
        controls=[]
        for j in range(9):
            t=2.**(-j-1)
            w=y+.00045*t*cross
            z,res=local("square",g,w)
            h1=bloch(m,z)
            e=np.linalg.eigvalsh(h1)[0]
            net.require(e>0,"seam lift")
            controls.append([t,float(e),float(e/((y@y)*t*t)),res])
        slope=float(k@N@k)
        net.require(abs(controls[-1][2]/slope-1)<1e-4,"control scaling")
        out[key]=dict(y=y.tolist(),x=x.tolist(),constraint_error=err,kernel=k.tolist(),
            eigenvalues_block=np.linalg.eigvalsh(M).tolist(),eigenvalues_at_y=d.tolist(),
            seam_angular_error=float(axis_error),kernel_value=float(k@h@k),Z=float(h[2,2]),
            rotated_value=float((R@k)@h@(R@k)),RY_value=float((RY@k)@h@(RY@k)),angular_tangent=u.tolist(),angles=angles,
            cross=cross.tolist(),controls=controls,limit_cross_slope=slope)
        print("seam",key,"n",k,"Dsum",d,"rotated value",out[key]["rotated_value"],"cross",slope)
    print("Rotation",R,out["R_eigenvalues_A"],out["R_eigenvalues_B"])
    return out

if __name__=="__main__":
    report={"scope":"Numerical single-site Bloch tests. Two-axis option uses n and Rn separately.",
            "seed":SEED,"angle_columns":["theta","S","S/(|y|^2 sin^2 theta)"],
            "control_columns":["t","lambda_min","lambda_min/(|y0|^2 t^2)","constraint_error"]}
    for graph in FREE:
        mats,g=data(graph)
        report[graph]=dict(nominal=nominal(graph,mats,g),local=sample(graph,mats,g))
    report["square"]["seams"]=seams(mats["sum"],g)
    report["status"]="PASS"
    (HERE/"axes.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n",encoding="utf8")
