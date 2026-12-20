"""Recreate the six 600 dpi PNG figures from the supplied results or after verify.py --keep. Requires Matplotlib 3.7+."""
from pathlib import Path
from fractions import Fraction
import argparse, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Circle
from matplotlib.lines import Line2D
import numpy as np
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("--out",type=Path,default=root/"plots")
dst=parser.parse_args().out
dst.mkdir(parents=True,exist_ok=True)
ink="#132E46";green="#00786C";rust="#AE482B";grey="#668198"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,
 "text.color":ink,"axes.labelcolor":ink,"axes.titleweight":"bold",
 "xtick.color":ink,"ytick.color":ink,"axes.edgecolor":"#AABBC9"})
E=["01 12 02 23 34 45 35".split(),"01 12 23 03 34 45 25".split()]
coords=[[(0,1.35),(0,0),(1.22,.675),(2.72,.675),(3.94,1.35),(3.94,0)],
        [(0,1.35),(0,0),(1.97,0),(1.97,1.35),(3.94,1.35),(3.94,0)]]
f,axs=plt.subplots(1,2,figsize=(6.9,2.26))
f.subplots_adjust(left=.015,right=.985,wspace=.075,top=.835,bottom=.195)
for k,(ax,title) in enumerate(zip(axs,["(a)   Triangle bridge","(b)   Shared-edge squares"])):
    xy=coords[k]
    ax.set_aspect("equal"); ax.set_xlim(-.49,4.43); ax.set_ylim(-.42,1.84)
    ax.axis("off"); ax.set_title(title,loc="left",size=10.3)
    cuts=[e for e in E[k] if len(set(e)&set("235"))==1]
    for edge in E[k]:
        i,j=map(int,edge); cut=edge in cuts
        ax.plot(*zip(xy[i],xy[j]),lw=1.6 if cut else 1.35,ls="--" if cut else "-",
                color=green if cut else ink,zorder=1)
        if cut:
            r=cuts.index(edge)
            u,v=np.mean([xy[i],xy[j]],axis=0)
            ax.text(u,v,rf"$q_{r}$",ha="center",va="center",size=9.5,color=green,
                    bbox=dict(boxstyle="round,pad=.05",facecolor="white",edgecolor="none"))
    for i,(x,y) in enumerate(xy):
        fill=rust if i==4 else (green if str(i) in "235" else "#edf2f6")
        ax.add_patch(Circle((x,y),.213,fc=fill,ec=ink if fill=="#edf2f6" else fill,lw=1.1,zorder=3))
        ax.text(x,y,str(i),ha="center",va="center",weight="bold",color=ink if fill=="#edf2f6" else "white",zorder=4)
legends=[Line2D([],[],ls="",marker="o",color=green,label="Decoded patch 235"),
         Line2D([],[],ls="",marker="o",color=rust,label="Logical source 4"),
         Line2D([],[],ls="--",color=green,label="Cut bond")]
f.legend(handles=legends,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.5,-.014))
f.savefig(dst/"networks.png",dpi=600, facecolor="white", transparent=False, metadata={"Software": "Matplotlib"})
plt.close(f)

data=json.loads((root/"reference"/"square.json").read_text(encoding="utf8"))
val={k:float(Fraction(data["grams"]["4:"+k][-1][-1])) for k in ("3","5","35")}
s,t,j=[val[k] for k in ("3","5","35")]
f,(a,b)=plt.subplots(1,2,figsize=(6.9,2.65),gridspec_kw=dict(width_ratios=[1,1.1]))
f.subplots_adjust(left=.097,right=.97,wspace=.37,top=.809,bottom=.209)
for ax in (a,b):ax.spines[['top','right']].set_visible(False)
a.set_title("(a)   Site 4, square reference",loc="left",fontsize=9.9,pad=12)
for i,(v,label,c) in enumerate(zip([[t,0,t],[0,s,s],[0,0,j]],["45","34","Joint"],[ink,green,rust])):
    a.bar(range(3),v,bottom=([0,0,s+t] if i==2 else ([t,0,t] if i==1 else None)),width=.67,
          label=label,color=c,ec="white",lw=.4,hatch=["","///","..."][i])
a.set_xticks([0,1,2],["5 or 25","03","235"])
a.set_ylim(0,.096); a.set_ylabel(r"$-C^U_{44}(Z)$")
a.legend(frameon=False,loc="upper left",fontsize=8.8,handlelength=1.3)
b.set_title("(b)   Joint response by source axis",loc="left",fontsize=9.9,pad=12)
M=np.array([[float(Fraction(z)) for z in r] for r in data["grams"]["4:35"]])
angle=np.linspace(0,180,361)
q=np.deg2rad(angle)
for i,(lab,color,sty) in enumerate([("XZ",green,"-"),("YZ",ink,"--")]):
    n=np.zeros((len(q),3)); n[:,2]=np.cos(q); n[:,i]=np.sin(q)
    y=np.einsum("ij,jk,ik->i",n,M,n)
    b.plot(angle,y,c=color,label=lab,lw=1.75,ls=sty)
b.axhline(np.linalg.eigvalsh(M)[0],color=rust,ls=":",lw=1.8,label="Minimum")
b.set_ylim(0,.36); b.set_xlim(0,180); b.set_xticks([0,45,90,135,180])
b.set_xlabel(r"Angle from $Z$ (degrees)"); b.set_ylabel(r"$-\Delta(n)$")
b.legend(loc="upper left",frameon=False,fontsize=8.4,handlelength=1.5)
f.savefig(dst/"joint.png",dpi=600, facecolor="white", transparent=False, metadata={"Software": "Matplotlib"})
plt.close(f)

sys.path.insert(0,str(root/"directions"/"numerical"))
import axes
m,g=axes.data("square")
with np.load(root/"directions"/"port.npz",allow_pickle=False) as f:D=f["D"]
data=[]
for angle in np.linspace(0,90,181):
    a,b=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    y=.00045*np.array([a,b,-a,-b])
    x,_=axes.local("square",g,y)
    data.append([angle]+[np.linalg.eigvalsh(axes.bloch(h,x))[0]*1000/(y@y)
                          for h in (m["sum"],D+m["sum"],D+m["0"])])
q,s,j,p=np.array(data).T
assert j.min()>.49 and p.min()>.0097
fig,(a,b)=plt.subplots(1,2,figsize=(7.25,2.84),layout="constrained",gridspec_kw={"width_ratios":[.88,1.16]})
for ax,title in [(a,"(a)   One extra boundary qubit"),(b,"(b)   Minimum over the Bloch sphere")]:
    ax.set_title(title,loc="left",color=ink,fontsize=10.5,pad=9)
a.set_aspect("equal")
a.set_xlim(-.64,3.12);a.set_ylim(-.71,2.35);a.axis("off")
xy={0:(0,1.18),1:(0,0),2:(1.22,0),3:(1.22,1.18),4:(2.44,1.18),5:(2.44,0)}
a.add_patch(FancyBboxPatch((.87,-.34),1.92,.68,boxstyle="round,pad=.02,rounding_size=.19",lw=1,edgecolor=green,facecolor="#D9F1EC"))
for line in axes.net.EDGES["square"]:
    t1,t2=[xy[int(i)] for i in line]
    a.plot(*zip(t1,t2),lw=1.5,c=ink,zorder=1)
for i,(u,v) in xy.items():
    a.add_patch(Circle((u,v),.206,facecolor=(green if i in (2,5) else rust if i==4 else "#F0F4F7"),
                       edgecolor=(green if i in (2,5) else rust if i==4 else ink),lw=1.3,zorder=3))
    a.text(u,v,str(i),ha="center",va="center",weight="bold",color="white" if i in (2,4,5) else ink,zorder=4)
for x,tag,col in [(.89,"a",green),(1.55,"b",grey)]:
    a.plot([1.22,x],[1.18,1.9],color=col,lw=1.55,zorder=1)
    a.plot(x,1.9,"o",mfc=col if tag=="a" else "white",ms=7,mec=col,mew=1.25)
    a.text(x,2.15,r"$"+tag+"$",color=col,ha="center",va="center",size=11)
a.text(2.44,1.72,r"$n\cdot\sigma_4$",color=rust,ha="center",size=10.5)
a.text(1.83,-.56,r"Region $25$",ha="center",va="center",color=green)
a.text(.60,.21,r"$12$",ha="center",size=8.5,color=grey)
a.text(1.42,.63,r"$23$",ha="center",size=8.5,color=grey)
a.text(2.64,.63,r"$45$",ha="center",size=8.5,color=grey)
a.text(.58,1.38,r"$03$",ha="center",size=8.5,color=grey)
a.text(1.87,1.38,r"$34$",ha="center",size=8.5,color=grey)
b.spines[['top','right']].set_visible(False)
b.set_xlim(0,90);b.set_ylim(-.45,13.5);b.set_xticks([0,15,30,45,60,75,90])
b.set_yticks([0,3,6,9,12]);b.grid(axis="y",alpha=.22)
b.plot(q,j,color=green,lw=2.2);b.plot(q,p,color=ink,ls=(0,(4,2)),lw=1.7)
b.plot(q,s,color=rust,lw=2.1)
b.scatter([0,90],[0,0],s=25,c=rust,clip_on=False,zorder=3)
b.text(46,12.2,r"$D_0+D_1+D_a$",color=green,ha="center")
b.text(42,6.7,r"$D_0+D_a$",color=ink,ha="center")
b.text(46,2.45,r"$D_0+D_1$",color=rust,ha="center")
b.set_ylabel(r"$10^3\,\lambda_{\min}/\Vert y\Vert^2$")
b.set_xlabel(r"Control angle $\theta$ (degrees)")
fig.savefig(dst/"terminal.png",dpi=600, facecolor="white", transparent=False, metadata={"Software": "Matplotlib"})
np.savetxt(dst/"slice.csv",data,delimiter=",",header="degrees,S4,S4_plus_Da,D0_plus_Da",comments="")

plt.close(fig)
# Region 12 and its two additions. The line is sampled on the local level set.
def chart_axes(b):
    b.spines[['top','right']].set_visible(False)
    b.grid(axis="y",alpha=.21)
    b.tick_params(labelsize=8.7)
    b.set_axisbelow(True)

fig,(a,b)=plt.subplots(1,2,figsize=(7.25,2.85),gridspec_kw={"width_ratios":[1,1.26]})
fig.subplots_adjust(left=.035,right=.97,top=.82,bottom=.22,wspace=.37)
a.set_title("(a)   A cycle of measurements",loc="left",size=10.1,pad=12)
b.set_title("(b)   Recovery loss along a level set",loc="left",size=10.1,pad=12)
a.set_xlim(-1.57,1.57);a.set_ylim(-.64,1.65); a.set_aspect('equal');a.axis('off')
nodes={'12':(-1,0),'4':(1,0),'*':(0,1.32)}
for k,l,lab,color,xy,style in [('12','*','12',ink,(-.87,.78),'-'),('4','*','4',green,(.83,.78),'-'),('12','4','124',rust,(0,.22),'--')]:
    a.plot(*zip(nodes[k],nodes[l]),c=color,lw=2,ls=style)
    a.text(*xy,r"$\kappa_{"+lab+"}$",color=color,size=11,ha="center",va='center')
for k,(x,y) in nodes.items():
    a.add_patch(Circle((x,y),.20,fc=ink if k=='*' else '#E8F3F2',ec=ink,lw=1.25,zorder=3))
    a.text(x,y,r"$\star$" if k=='*' else k,size=14 if k=='*' else 9,weight='bold',color='white' if k=='*' else ink,ha="center",va='center',zorder=4)
a.text(0,-.50,r"$R_*=\kappa_{12}+\kappa_4-\kappa_{124}$",ha='center',size=10.7)
chart_axes(b)
arr=np.linspace(-1,1,121)
sample=[arr]
with np.load(root/"recovery"/"dense.npz",allow_pickle=False) as q:
    for graph,col,style,label in [('bridge',ink,"-","Bridge"),('square',green,"--","Square")]:
        _,G=axes.data(graph)
        H=q[graph+"_contrast_124"].copy()
        assert max(abs(H[0]))<1.e-12
        vals=[]
        for t in arr:
            y=axes.RADIUS[graph]*t*np.array([1,0,-1,0])/np.sqrt(2)
            x,err=axes.local(graph,G,y)
            assert err<1.e-12
            z=x-axes.E0
            assert np.linalg.norm(z)<=7.61*axes.RADIUS[graph]+1.e-12
            vals.append(z@H@z/axes.RADIUS[graph]**2)
        sample.append(vals)
        b.plot(arr,vals,color=col,lw=2.,ls=style,label=label)
np.savetxt(dst/"recovery_slice.csv",np.array(sample).T,delimiter=",",header="s,bridge_Rstar_over_r2,square_Rstar_over_r2",comments="")
b.set_xlim(-1,1);b.set_xticks([-1,-.5,0,.5,1])
b.set_xlabel(r"Signed displacement  $s$")
b.set_ylabel(r"$R_*\,/\,r_g^2$")
b.legend(frameon=False,loc="upper center",fontsize=8.7)
fig.savefig(dst/"resolution.png",dpi=600, facecolor="white", transparent=False, metadata={"Software": "Matplotlib"})
plt.close(fig)

# Background and matched responses at finite strengths. No fitted curves.
report=json.loads((root/"finite"/"check.json").read_text(encoding="utf8"))
fig,(a,b)=plt.subplots(1,2,figsize=(7.25,2.82))
fig.subplots_adjust(left=.094,right=.974,top=.816,bottom=.23,wspace=.36)
for ax,title in [(a,"(a)   Opposite strengths, axis A"),(b,"(b)   Relative error after subtraction")]:
    ax.set_title(title,loc="left",size=10.1,pad=12)
    chart_axes(ax);ax.set_xlabel(r"Strength  $10^3\,|\epsilon|$")
    ax.set_xlim(.15,2.1);ax.set_xticks([.25,.5,1,1.5,2],['.25','.5','1','1.5','2'])
ts=1.e3*np.array(report["absolute_strength"])
taylor=json.loads((root/"finite"/"taylor.json").read_text(encoding="utf8"))["square"]
for name,col,marker in [('A',green,'o'),('B',ink,'s')]:
    aa=report[name]
    num=lambda key,tag: 1.e9*np.array([row[tag][-1] for row in aa[key]["spectral"]])
    diff=lambda tag:num("matched",tag)-num("reference",tag)
    if name=='A':
        a.axhline(0,lw=.9,c=grey)
        for tag,clr,mk,lab in [('minus',ink,'^',r"$-\epsilon$"),('plus',rust,'o',r"$+\epsilon$")]:
            a.plot(ts,diff(tag),marker=mk,ms=4.8,c=clr,lw=1.55,label=lab)
        a.set_ylabel(r"$10^9\,\Delta T$   (axis A)")
        a.set_yticks([-2,0,4,8,12]); a.set_ylim(-3.4,13.)
        a.legend(frameon=False,loc="upper left",ncol=2,fontsize=8.7,columnspacing=1,handlelength=1.2)
    target=aa["leading"][-1]*1.e9
    slope=taylor[name]["axis_"+name]["values"][2][-1]-taylor["reference"]["axis_"+name]["values"][2][-1]
    mesh=np.linspace(.15,2.02,101)
    b.plot(mesh,slope*mesh**2*1.e6/target,c=col,ls='--',lw=1.35)
    b.plot(ts,1.e3*(diff("even")/target-1),ls="none",c=col,marker=marker,ms=5,markerfacecolor="white",mew=1.4)
    b.text(1.05,-3.25 if name=="A" else 2.95,"Axis "+name,color=col,size=9.2)
b.set_ylabel(r"$10^3\,(B_\epsilon/S_{\mathrm{sq}}-1)$")
b.set_ylim(-5.5,4.8);b.set_yticks([-4,-2,0,2,4])
fig.savefig(dst/"finite.png",dpi=600, facecolor="white", transparent=False, metadata={"Software": "Matplotlib"})
plt.close(fig)

# Intersections from direct physical recovery matrices on the support 0,7,8.
from numpy.polynomial import Polynomial
with np.load(root/'recovery'/'dense.npz') as data:
    T=np.array([[-1.,-1.],[1.,0.],[0.,1.]])
    I=[0,7,8]
    ell={}
    for name in ('4','5','35'):
        gram=data['bridge_ci_'+name][np.ix_(I,I)]
        ell[name]=(T.T@gram@T, T.T@gram[:,0])

def crossing(name):
    def linear(k):
        return Polynomial(ell[k][1])
    def quadratic(k):
        M=ell[k][0]
        return Polynomial((M[0,0],2*M[0,1],M[1,1]))
    poly=linear('4')*quadratic(name)-linear(name)*quadratic('4')
    slopes=poly.trim(tol=1e-12).roots()
    pts=[[0.,0.]]
    for z in slopes:
        if abs(z.imag)<1e-6:
            pts.append(-2*linear('4')(z.real)/quadratic('4')(z.real)*np.array([1,z.real]))
    if name=='35':  # x7=0 is a vertical direction excluded by the slope coordinate.
        pts.append([0.,1.])
    pts=np.asarray(pts)
    assert len(pts)==(4 if name=='35' else 2)
    for key in ('4',name):
        H,b=ell[key]
        assert np.max(np.abs(((pts@H+2*b)*pts).sum(axis=1)))<1e-9
    return pts
theta=np.linspace(0.,2*np.pi,1000)
circle=np.array([np.cos(theta),np.sin(theta)])
fig,axes=plt.subplots(1,2,figsize=(6.9,3.1))
fig.subplots_adjust(left=.086,right=.987,top=.845,bottom=.16,wspace=.29)
for ax,name,title in zip(axes,['5','35'],['(a)   Local isolation','(b)   Four candidates']):
    chart_axes(ax)
    ax.set_title(title,loc='left',size=10.2,pad=10)
    ax.set_xlabel(r'$x_7$',labelpad=1.3)
    ax.set_ylabel(r'$x_8$',labelpad=0)
    for k,col,style in [('4',green,'-'),(name,ink,'--')]:
        H,b=ell[k]
        centre=-np.linalg.solve(H,b)
        w,U=np.linalg.eigh(H)
        out=centre[:,None]+U@(np.sqrt((centre@H@centre)/w)[:,None]*circle)
        ax.plot(*out,c=col,ls=style,lw=1.55,label=r'$\kappa_{'+k+'}$')
    pts=crossing(name)
    ax.plot(*pts[1:].T,'o',mec=ink,mew=1.2,mfc='white',ms=5.7,zorder=5)
    ax.plot(0.,0.,'o',mec='white',mew=.6,mfc=rust,ms=7.,zorder=6)
    ax.legend(loc='lower left',frameon=False,fontsize=8.7,handlelength=1.6,
              borderaxespad=.2,handletextpad=.45,labelspacing=.2)
    ax.set_aspect('equal',adjustable='datalim')
fig.savefig(dst/'ellipse.png',dpi=600, facecolor="white", transparent=False, metadata={"Software": "Matplotlib"})
plt.close(fig)
