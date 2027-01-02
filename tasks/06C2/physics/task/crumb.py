"""Cells and lamellae in the baked paste. Geometry is evaluated in material space."""
import numpy as np
from functools import lru_cache

def cells(x,y,seed):
    # Irregular sub-mm steam pockets. Each pore has a sunken centre and raised lip.
    u=x/.00136+seed
    v=y/.00112+.27*np.sin(u*1.7)
    a=np.floor(u)
    b=np.floor(v)
    rand=np.sin(a*17.1+b*25.3+seed)*43758.54%1
    j=np.cos(a*113.12-b*5.9+seed)*7245.37%1
    d=((u-a-.28-.44*rand)**2+(v-b-.28-.44*j)**2)/(.015+.051*j)
    return (np.exp(-d)-.24*np.exp(-((d-1.92)/.9)**2))*(.15+.85*rand)

def chips(s,k,origin,V,rad,c,T,seed):
    from .surface import xyz,faces
    n=len(V)
    rng=np.random.default_rng(seed)
    rad=np.broadcast_to(rad,(n,3))
    phi=rng.uniform(-np.pi,np.pi,(n,1,1))
    a=np.arange(9)[None,None,:]*2*np.pi/9
    rib=rng.uniform(.49,1.4,(n,1,9))
    waist=np.array([0,.88,1,.78,.21,0])[None,:,None]
    x=rad[:,None,0,None]*waist*rib*np.cos(a)
    y=rad[:,None,1,None]*waist*rib*np.sin(a)
    z=rad[:,None,2,None]*(np.array([-1.,-.91,-.47,.26,.76,.95])[None,:,None]+
            waist*rng.uniform(-.31,.34,(n,1,9))+.5*(x/rad[:,None,0,None])**2)
    v=xyz(x*np.cos(phi)-y*np.sin(phi),x*np.sin(phi)+y*np.cos(phi),z)
    C=np.broadcast_to(c,(n,3))[:,None,None,:]*rng.uniform(.62,1.22,(n,6,9,1))
    s.add(k,origin+V[:,None,None,:]+v,faces(6,9)+np.arange(n)[:,None,None]*54,C,
          np.broadcast_to(T,(n,))[:,None,None])

def flecks(s,k,o,v,y,h,sign,t0,seed):
    rng=np.random.default_rng(seed)
    m=610
    i=rng.integers(0,len(v),m)
    j=rng.integers(0,len(v[0]),m)
    r=rng.uniform([.00024,.00023,.00005],[.00118,.00103,.00038],(m,3))
    col=np.array([.72,.38,.125])*rng.uniform(.47,1.18,(m,1))
    chips(s,k+'shards',o,v[i,j],r,col,t0,seed+431)

@lru_cache(maxsize=8)
def skin(m,seed,kind):
    from .surface import xyz,faces
    rng=np.random.default_rng(seed+419)
    nt,na=14,24
    a=np.arange(na)[None,None,:]*2*np.pi/na
    t=np.linspace(-np.pi/2,np.pi/2,nt)[None,:,None]
    phi=rng.uniform(-np.pi,np.pi,(m,1,1))
    unit=xyz(np.cos(t)*np.cos(a),np.cos(t)*np.sin(a),np.sin(t))
    power=[.93,.71,.46,.78,.60][kind]
    unit=np.sign(unit)*np.abs(unit)**power
    x,y,z=unit.transpose(3,0,1,2)
    # Broad dents, local skin wrinkles, variable cheek thickness, rolled corners.
    ripple=np.cos(t)*np.sin(6*a+phi+1.4*np.sin(3*t+phi))*np.sin(4*t+phi)
    furrow=np.cos(t)**2*np.cos(9*a-2*t+phi)
    bend=np.sin(phi)*.14
    scale=1+.081*np.sin(3*a+phi)*np.cos(t)**2+.056*z*np.sin(phi)
    scale+=([.143,.10,.026,.068,.09][kind]*ripple+.028*furrow)
    x,y,z=scale*x+bend*z,scale*y,scale*z+.081*np.cos(phi)*x
    v=xyz(x*np.cos(phi)-y*np.sin(phi),x*np.sin(phi)+y*np.cos(phi),z)
    shade=1+.21*ripple+.091*furrow+.11*z
    tint=None
    if kind==2:tint=np.clip(5*(y-.70)+.31*furrow,0.,1.)[...,None]
    if kind==3:tint=1+.18*np.cos(11*a+1.8*z)[...,None]
    return v,faces(nt,na)+np.arange(m)[:,None,None]*nt*na,shade,tint

def morsels(s,k,centres,r,colour,T,seed,kind):
    from .surface import ramp
    v,f,shade,tint=skin(len(centres),seed,kind)
    col=ramp(colour[:,None,None,:],shade)
    if kind==2:col+=(np.array([.52,.119,.026])-col)*tint
    if kind==3:col*=tint
    s.add(k,centres[:,None,None,:]+v*r[:,None,None,:],f,
          col,T[:,None,None],'pulp' if kind in (2,3,4) else 'raisin')

def pierce(p,x,y,v,f,cap,o):
    # Punch holes only in the material actually loaded. The compacted rim
    # moves with the pierced shell, including after the tool is removed.
    probe=getattr(p,'probe',None)
    if not cap or probe is None or not probe.peak.any():return v,f
    r2=tine_distance2(probe,v[...,0]+p.crack,v[...,1])
    v[...,2]-=np.exp(-r2/.0000025)*min(.00155,.6*probe.peak.max())
    if probe.holes is not None:
        remove=r2.ravel()[f].mean(axis=1)<.001**2
        f=f[~remove]
    return v,f

def tine_distance2(probe,x,y):
    holes=probe.holes
    if holes is None:
        from .fork import OFFSETS
        dx,dy=probe.last_indent
        holes=np.column_stack((np.full(4,dx),OFFSETS+dy))
    return np.min((x[...,None]-holes[:,0])**2+(y[...,None]-holes[:,1])**2,axis=-1)
