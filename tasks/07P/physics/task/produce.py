"""Material-coordinate surfaces. y is along the fibre, x,z in the transverse plane.
A mesh is a sequence of grids (rows,columns,xyz), with linear vertex reflectance.
"""
import numpy as np
from math import pi
TAU=2*pi
X=np.array([.506,.884])
YS=-.078
YB=-.439
ZR=.953
ZB=.948
ZD=.940
XR=np.array([.471,.495,.517,.543,.807,.832,.856,.878,.595,.940])
L=np.array([.181,.177,.182,.180,.184,.181,.178,.182,.180,.182])
ROOT=np.array([.054,.045,.038,.048,.042,.055,.049,.037,.014,.012])
R=np.array([.0071,.0064,.0077,.0068,.0074,.006,.0072,.0067,.0192,.0201])
TAIL=np.array([.048,.041])
def taper(i,u):
    # More shoulder than tip. The shoulder and the fibrous butt continue into
    # the waste cuts. Each origin has a different waist, slope and node spacing.
    slope=np.where(i<8,.117+.073*np.sin(i*2.39),.112+.037*np.cos(i*3.46))
    return (1+slope*np.clip(.52-u,-.57,.57)
            +.014*np.sin((14+i%4)*u+2.7*i)+.008*np.cos((32-i)*u+1.8*i))

def grain_field(i,u,a):
    # Material-fixed vascular bundles with variable width and lateral wander.
    phase=a+.028*np.sin(6*u+i+2*a)+.013*np.sin(12*u-4*a+i)
    return (.55*np.sin(17*phase+i)+.30*np.sin(11*phase+3*i+u)
            +.22*np.cos(23*phase-7*a+5*u)+.14*np.sin(86*u+7*a+i))
# Deterministic cultivar variation throughout all internal and exterior surfaces.
def profile(i,y,a):
    u=y/L[i]+.5
    if i<8:
        x=.00165*np.sin(5*u+i*1.74)+.0012*(u-.5)
        z=.00063*np.cos(5*u+i*.9)
        r=R[i]*(1.03-.19*u+.045*np.sin(9*u+2*i)+.021*np.sin(28*u+i))
        r*=np.sqrt(np.clip((1-u)*6.7,0,1))*.98+.02
        r=r*(1+.03*np.cos(3*a+i)+.011*np.cos(17*a+u*2)+.013*np.sin(7*a-4*u))
    else:
        x=.00115*np.sin(5*u+i*1.45)
        z=.00069*np.sin(6*u+i)
        r=R[i]*(1.01-.228*u+.025*np.sin(9*u+i)+.009*np.sin(51*u+i))
        r*=np.maximum(.03,1-.90*np.maximum(0,(u-1)*L[i]/TAIL[i-8])**1.4)
        r*=np.sqrt(np.clip(1-.95*(np.minimum(u,0)*L[i]/ROOT[i])**2,0,1))
        r=r*(1+.02*np.sin(a*3+u+i)+.012*np.sin(a*7-4*u)+.006*np.cos(19*a+u*2))
    return x,z,r*taper(i,u)

def grid(y,a):return np.broadcast_arrays(np.asarray(y)[:,None],np.asarray(a)[None,:])
def xyz(i,y,a,f=1.,extra=0.):
    x,z,r=profile(i,y,a)
    return np.stack(np.broadcast_arrays(x+(r*f+extra)*np.cos(a),y,z+(r*f+extra)*np.sin(a)),axis=-1)
def rgb(c,t):return np.clip(np.asarray(c)*np.asarray(t)[...,None],.002,1)
def angle(k): return k*TAU/8+.148
def outer(i,y,a,skin=False):
    u=y/L[i]+.5
    if i<8:
        c=(.7+.45*np.sin(8*u+i)**2)[...,None]*np.array([.132,.284,.036])*(1-.30*u[...,None])
        wood=np.clip(-u*5.6+.14+.094*np.sin(9*a+u*4),0,1)[...,None]
        c=c*(1-wood)+np.array([.62,.59,.358])*wood
        c=c*(1-.46*np.clip((u[...,None]-.81)*6,0,1))
        return rgb(c,.95+.207*grain_field(i,u,a)+.043*np.sin(4*a+23*u+i))
    grain=np.sin(217*u+.9*np.sin(5*a+i)+i)
    if skin:
        scar=np.clip((grain-.7)*4,0,1)*np.maximum(0,np.sin(a*3-33*u))
        return rgb([.684,.142,.021],.86+.12*np.sin(a*9+u*12)+.06*grain-.53*scar)
    return rgb([.94,.218,.024],.94+.048*grain+.148*grain_field(i,u,a))
def core_limit(i,u,a):
    return .418+.035*np.sin(4*a+u*5+i)+.023*np.sin(a*9+u*3)+.038*np.cos(5*u+2*i)
def tissue(i,y,a,f):
    u=y/L[i]+.5
    if i<8:
        vein=np.cos(17*a+i+3*u+f*6)*np.cos(29*f+i)
        return rgb([.668,.764,.342],1-.32*f+.22*vein+.09*grain_field(i,u,a)*f)
    b=np.clip((f-core_limit(i,u,a))*24+.5,0,1)[...,None]
    fiber=f+.019*np.sin(6*u+5*a+i)+.009*np.sin(17*u-3*a)
    return rgb((1-b)*[.996,.443,.095]+b*[.964,.174,.012],
        .96+.124*np.cos(fiber*48+i)+.084*np.sin(a*23+f*4+i)
        +.057*np.sin(82*u+f*11+i)+.061*np.sin(fiber*81+6*a))
def surface(i,kind,k=0):
    """Construct all closed tissues at reset, including hidden paired fracture surfaces."""
    lo=-L[i]/2; hi=-lo
    if kind in ('heel','wood'):hi=lo;lo-=ROOT[i]
    if kind=='tail':lo=hi;hi+=TAIL[i-8]
    sector=kind in ('baton','peel')
    a=np.linspace(angle(k),angle(k+1),10) if sector else np.linspace(0,TAU,57)
    ys=np.linspace(lo,hi,67 if kind in ('baton','spear','peel') else 20)
    y,t=grid(ys,a)
    skin=kind in ('peel','heel','tail')
    edge=.00054 if kind=='peel' else 0.
    p=xyz(i,y,t,extra=edge)
    g=[(p,outer(i,y,t,skin))]
    if kind=='peel':
        g.append((xyz(i,y,t)[:,::-1],outer(i,y,t,True)[:,::-1]*1.12))
        for s in (0,-1):
            for q in [np.stack([g[0][0][s],g[1][0][s,::-1]]),np.stack([g[0][0][:,s],g[1][0][:,-1-s]])]:
                g.append((q,rgb([.72,.16,.024],np.ones(q.shape[:2]))))
        return g
    for end in [lo,hi]:
        f,t=grid(np.linspace(.00001,1,14),a)
        y=np.full_like(f,end)
        # A common undulating plane and radiating bundles on either side of the knife.
        q=xyz(i,y,t,f)
        q[...,1]+=.000145*np.sin(19*t+f*7+i)*np.sin(pi*f)
        g.append((q,tissue(i,y,t,f)))
    if kind=='baton':
        for phi in (a[0],a[-1]):
            y,f=grid(ys,np.linspace(.00001,1,19))
            t=np.full_like(y,phi)
            q=xyz(i,y,t,f)
            q[...,1]+=.000145*np.sin(19*t+f*7+i)*np.sin(pi*f)
            g.append((q,tissue(i,y,t,f)))
    rng=np.random.default_rng(232+i)
    if kind=='spear':
        # Helical overlapping bracts, each a tapered keel with a contrasting margin.
        for j in range(54):
            tip=j>=9
            u=.827+(j-9)/45*.167 if tip else .055+.083*j+rng.uniform(-.018,.018)
            a0=j*2.39996+i+rng.uniform(-.14,.14)
            h=min(rng.uniform(.005,.012) if tip else rng.uniform(.009,.017),(.999-u)*L[i])
            v,w=grid(np.linspace(0,1,8),np.linspace(-1,1,8))
            t=a0+(.58 if tip else .37)*w*(1-v**1.8)+.12*v
            y=(u-.5)*L[i]+v*h
            e=(.00178 if tip else .00082)*(1-w*w)*np.sin(v*2.46)*rng.uniform(.83,1.12)+.000018
            c=np.array([.108,.202,.043]) if tip else np.array([.25,.365,.067])
            c=c*rng.uniform(.69,1.26)
            c=rgb(c,.92+.12*np.cos(w*7)+.43*w*w)
            if tip:c=c*(1-.50*v[...,None])+np.array([.075,.013,.06])*v[...,None]
            g.append((xyz(i,y,t,extra=e),c))
    if kind in ('wood','heel','tail'):
        for j in range(29+i%7 if i<8 else 9):
            a0=rng.uniform(0,TAU)
            b=rng.uniform(.11,.96) if i<8 else rng.uniform(.1,.92)
            end=hi if kind=='tail' else lo
            base=xyz(i,np.asarray(end),np.asarray(a0),b)
            v,w=grid(np.linspace(0,1,6),np.linspace(0,TAU,7))
            r=(rng.uniform(.00013,.00037) if i<8 else .00056)*(1.05-v)
            bend=rng.uniform(-.0011,.0011)*v**1.7
            q=base+np.stack([r*np.cos(w)+bend*np.cos(j),(v*rng.uniform(.001,.0044)-.00015)*(1 if kind=='tail' else -1),r*np.sin(w)+bend*np.sin(j)],-1)
            g.append((q,rgb([.63,.59,.316] if i<8 else [.289,.128,.026],rng.uniform(.63,1.1)-.22*v)))
    return g

def peel_curve(i,k,p,s):
    # Inextensible ribbon drawn onto the return spring of a ring peeler.
    # s is removed length. Feed emerges behind the edge. Pitch clears previous turn.
    phi=angle(k+.5); radial=np.array([np.cos(phi),0,np.sin(phi)])
    h=np.maximum(0,s-L[i]/2-p[:,1])
    cut=min(L[i]/2,s-L[i]/2)
    base=xyz(i,np.asarray(cut),np.asarray(phi),extra=.00024)
    theta=h/.0079
    r=.0097-.00015*theta
    c=base+np.outer(.0097-r*np.cos(theta),radial)
    c[:,1]-=r*np.sin(theta)+.002*np.minimum(theta,1)
    center=xyz(i,p[:,1],np.full(len(h),phi),extra=.00024)
    diff=p-center
    b=diff@radial
    c+=diff+np.outer(b*(np.cos(theta)-1),radial)
    c[:,1]-=b*np.sin(theta)
    return np.where((h>0)[:,None],c,p)

def flatten(grids):
    n=0;pp=[];cc=[];ff=[]
    for p,c in grids:
        a,b=p.shape[:2];idx=np.arange(a*b).reshape(a,b)[:-1,:-1].ravel()+n
        ff.append(idx[:,None]+[0,1,b+1,b])
        pp.append(p.reshape(-1,3));cc.append(c.reshape(-1,3));n+=a*b
    return np.concatenate(pp),np.concatenate(cc),np.concatenate(ff).astype('i')
