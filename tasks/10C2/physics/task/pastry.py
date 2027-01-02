"""Persistent material coordinates for fracture, crust and dressing."""
from functools import lru_cache
from .mechanics import *

def interp(a,x,y):
    i=np.floor(x).astype(int); j=np.floor(y).astype(int)
    u=x-i; v=y-j
    i=i%a.shape[1]; j=j%a.shape[0]
    ii=(i+1)%a.shape[1]; jj=(j+1)%a.shape[0]
    return (1-v)*((1-u)*a[j,i]+u*a[j,ii])+v*((1-u)*a[jj,i]+u*a[jj,ii])

@lru_cache(100)
def noise(seed):
    return np.random.default_rng(seed).standard_normal((93,93))

def field(seed,x,y,scale):
    return interp(noise(seed),x/scale,y/scale)

def section(seed,x,y):
    # Coarse fracture, embedded vesicles of different diameters and
    # raised thin lips. Isotropic material noise, independent of mesh rings.
    rough=1.12*field(seed,x,y,6.3)+.57*field(seed+1,x,y,2.25)+.26*field(seed+2,x,y,.72)
    pore=np.zeros_like(x); lip=pore.copy()
    for j,spacing in enumerate([5.7,2.47,1.3]):
        u=x/spacing; v=(y+.18*x)/spacing
        ix=np.floor(u).astype(int); iy=np.floor(v).astype(int)
        rng=noise(seed+3+j)
        dx=u-ix-.5-.168*np.tanh(rng[iy,ix])
        dy=v-iy-.5-.18*np.tanh(rng[iy+19,ix+19])
        a=.24+.13*np.tanh(rng[iy+12,ix+7])
        d2=(dx*dx*.85+dy*dy*1.42)/a**2
        amount=np.clip(rng[iy+27,ix+23]+(.27 if j else -.17),0,1)
        pore+=amount*np.exp(-d2**1.55)*(.42*spacing)
        lip+=amount*np.exp(-((d2-1.34)/.56)**2)*(.073*spacing)
    return rough+lip,pore

@lru_cache(8)
def anatomy(i):
    # Square to disc mapping eliminates centre fans. Rim vertices also
    # provide the boundary for the contiguous side mesh.
    n=97
    v,u=np.mgrid[-1:1:complex(n),-1:1:complex(n)]
    x=u*np.sqrt(1-.5*v*v); y=v*np.sqrt(1-.5*u*u)
    a=np.arctan2(y,x)
    w=np.hypot(x,y)
    rim=np.r_[0:n-1,n-1:n*(n-1):n,n*n-1:n*(n-1):-1,n*(n-1):0:-n]
    ar=a.ravel()[rim]
    seed=842+i*17
    phase=1.74*i+.81
    def form(t):
        return np.sin(3*t+phase)+.72*np.cos(4*t+phase*3)+.49*np.sin(7*t-2*phase)+.34*np.cos(12*t+phase)
    def radius(t,h):
        # Local vents and overhanging, irregular laminae. No periodic ribs.
        xx=np.cos(t)*27; yy=np.sin(t)*27
        s=(t+pi)*27
        m=field(seed+9,xx+8*h,yy-9*h,4.1)
        br=field(seed+10,xx+13*h,yy+9*h,2.25)
        z=h*54
        bulge=1.43*np.sin(3.9*h+.73*m)+1.13*m+.5*br
        broken=0.
        gen=np.random.default_rng(seed)
        for j in range(6):
            mid=gen.uniform(6,50)
            winding=mid+2.45*np.cos(t*(j%3+2)+phase+j)+1.05*br+.34*m
            cut=z-winding
            active=np.clip(.53+.62*np.sin((j%4+1)*t+j*3.64+phase)+.48*m,.0,1.)
            broken+=active*np.exp(-(cut/1.14)**2)
            bulge+=active*(1.7*np.exp(-((cut-1.8)/1.44)**2)-3.24*np.exp(-(cut/1.05)**2))
        return (form(t)*(.89+.3*h)+bulge-1.53*(2*h-1)**6), broken
    R,_=radius(a,.49); Rt,_=radius(a,1.)
    X=x*(27.4+w*R); Y=y*(27.4+w*R)
    fracture,void=section(seed,X,Y)
    xt=x*(27.4+w*Rt); yt=y*(27.4+w*Rt)
    splits=np.maximum(0,field(seed+7,xt,yt,4.6)-.9)
    browning=field(seed+8,xt,yt,6.6)+.43*field(seed+11,xt,yt,1.43)
    top=(4.5*(1-w**3)+.9*browning+1.9*x*cos(phase)+2.75*y*sin(phase)
         -2.31*splits+.38*field(seed+6,xt,yt,1.72)-.69)
    shells=[]
    for upper in (0,1):
        u=np.linspace(0,1,35)[:,None]
        h=.49+.51*u if upper else .49*u
        profile,crack=radius(ar,h)
        zz=54*h
        rnd=np.random.default_rng(seed+upper)
        grain=rnd.normal(0,.27,profile.shape)
        # Interrupted pockets on the walls from exposed alveoli.
        pits=np.clip(rnd.normal(-1.65,.83,profile.shape),0,1.4)
        taper=np.sin(pi*u)
        profile+=(grain-1.57*pits)*taper
        zchip=rnd.normal(0,.31,profile.shape)*taper
        tone=1-.48*crack-.58*pits+.18*grain+.06*field(seed+5,27*np.sin(ar)+zz,27*np.cos(ar),3.6)
        shells.append((u,h,profile,zchip,tone,crack))
    return Obj(x=x,y=y,w=w,a=ar,rim=rim,R=R,Rt=Rt,fracture=fracture,void=void,
               crown=top,brown=browning,splits=splits,shells=shells,phase=phase,seed=seed)

def surface(p,upper):
    a=anatomy(p.index)
    # Pores recede into both halves. Fracture peaks and valleys match.
    return p.h*.49+p.rise*(a.fracture+(.8 if upper else -1)*a.void)

def limit(p):
    return p.h+p.rise*anatomy(p.index).crown.max()

def cut_profile(p,upper,x,y):
    a=anatomy(p.index)
    # Invert the disc coordinates to interpolate the same torn surface
    # used for the renderer and its measured thermal points.
    sign=-1 if upper else 1
    X=sign*x;Y=y
    def inv(x,y):
        v=2+x*x-y*y
        return np.sign(x)*np.sqrt(np.maximum(0,.5*(v-np.sqrt(np.maximum(0,v*v-8*x*x)))))
    r=p.r
    def query(g):
        return interp(g,(u+1)*48,(v+1)*48)
    for _ in range(3):
        u,v=inv(X/r,Y/r).clip(-1,1),inv(Y/r,X/r).clip(-1,1)
        r=p.r+query(a.w*a.R)*p.rise
    z=query(surface(p,upper))
    return (limit(p)-z if upper else z), np.hypot(x,y)<(r-1)
