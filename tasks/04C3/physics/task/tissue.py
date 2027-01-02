"""Persistent fields in tissue coordinates. No time- or action-keyed textures."""
import numpy as np
from functools import lru_cache

def noise(x,y,seed,n,m,wrap=False):
    # Cubic interpolation on a random lattice. The first coordinate follows
    # muscle bundles or the longitudinal axis of the fruit.
    a=np.random.default_rng(seed).uniform(-1,1,(n+1,m+1))
    u=np.clip(x*n,0,n-.000001)
    v=(y%1)*m if wrap else np.clip(y*m,0,m-.000001)
    if wrap:a[:,-1]=a[:,0]
    i=u.astype(int);j=v.astype(int)
    u=u-i;v=v-j
    u=u*u*(3-2*u);v=v*v*(3-2*v)
    return ((1-u)*((1-v)*a[i,j]+v*a[i,j+1])+u*((1-v)*a[i+1,j]+v*a[i+1,j+1]))

@lru_cache(None)
def mince(i):
    # Natural curl, varying extrusion diameter, fibres and intramuscular fat.
    rng=np.random.default_rng(4123+i)
    n=145
    def val():return rng.uniform(-1,1,(n,1,1))
    t=np.linspace(0,1,22)[None,:,None]
    th=np.linspace(0,2*np.pi,10)[None,None,:]
    phase=val()*np.pi
    theta=val()*np.pi
    # Short, tangled lengths occupy each measured sixth of the raw charge.
    # Sample centres inside an irregular elliptical heap, not on a lattice.
    r0=rng.random((n,1,1))**.45
    cx=.0148*r0*np.cos(theta)+.0019*np.sin(2*i+1)
    cy=.0171*r0*np.sin(theta)+.0018*np.cos(3*i+.71)
    cz=.0083*val()*(1-.34*r0*r0)+.0018*(1-r0)-.0001
    curl=np.sin((7+val()*5)*t+phase)
    k=np.sin(t*(16+val()*7)+val()*np.pi+.7*curl)
    cap=np.minimum(1,(np.minimum(t,1-t)*13)**.57)
    r=(.00130+.00043*val())*(1+.13*k+.14*np.sin(2*th+phase+2*curl)+
       .093*np.sin(3*th+1.3*k+phase)+.094*np.cos(th+37*t+phase))*cap
    streak=.36*val()+.35*np.sin(t*17+phase+np.cos(th+curl))+.17*k+.21*np.sin(3*th-11*t+phase)
    fat=np.clip((streak-.18)*2.35,0,1)
    turn=val()*np.pi
    along=(t-.5)*(.018+.008*val())+.0011*curl
    sideways=.00245*curl+.00073*k
    x=cx+along*np.cos(turn)-sideways*np.sin(turn)
    y=cy+along*np.sin(turn)+sideways*np.cos(turn)
    z=cz+.00165*np.cos(t*(9+val()*4)+phase)+.00064*k+.0044*val()*(t-.5)
    return t,th,phase,r,x,y,z,curl,k,fat,val(),val(),turn

@lru_cache(None)
def clot(i):
    # Voronoi edges in slightly warped, periodic surface coordinates mark
    # cracks between uneven grains. They deepen as the gel loses water.
    u,v=np.meshgrid(np.linspace(0,1,95),np.linspace(0,1,136),indexing='ij')
    base=9102+i*17
    wav=noise(u,v,base,12,19,True)
    pore=noise(u,v,base+1,41,69,True)
    lump=noise(u,v,base+2,7,11,True)
    x=u*11+.38*wav+.13*pore
    y=v*19+.45*lump+.16*pore
    a=np.floor(x).astype(int);b=np.floor(y).astype(int)
    seeds=np.random.default_rng(base+3).uniform(.06,.94,(16,19,3))
    d1=np.full_like(x,20);d2=d1.copy();grain=d1.copy()
    for k in (-1,0,1):
        for l in (-1,0,1):
            point=seeds[(a+k)%16,(b+l)%19]
            d=(x-a-k-point[...,0])**2+(y-b-l-point[...,1])**2
            grain=np.where(d<d1,point[...,2],grain)
            d2=np.where(d<d1,d1,np.minimum(d,d2))
            d1=np.minimum(d,d1)
    crack=np.exp(-7.8*(np.sqrt(d2)-np.sqrt(d1)))*np.clip(1.2+.9*wav+.55*pore,0,1)
    return u,v*2*np.pi,wav,pore,lump,grain,crack
